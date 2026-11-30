"""Convert the Vestibular-Schwannoma-SEG contrast T1 series to NIfTI and its tumor RTSTRUCT to a mask.

    uv run python scripts/vs_seg/convert.py <dicom dir> <mapping csv> <out dir>

Reads `<dicom dir>/<SeriesInstanceUID>.zip` (one NBIA download per series) and writes, for each
patient whose T1 series is in the dicom dir, `<out>/<patient>/<patient>_T1c.nii.gz` and its dcm2niix
JSON sidecar (dcm2niix), and `<out>/<patient>/<patient>_tumor.nii.gz`: the RTSTRUCT's tumor
contours filled on the T1 grid (uint8, 1 = tumor). Existing outputs are skipped.

The tumor structure is named `TV` (tumor volume) or `AN` (acoustic neuroma) in most RTSTRUCTs, and
`tv`, `an`, `Rt AN`, `tumour` or `TvT1` in a few. Two name it `Men` (VS-SEG-063 and -073), where
it is the only tumor structure, beside the cochlea; crossMoDA 2022's labels for these two cases
match it exactly. Other structures are the cochlea, the skull, a meningioma (`Men` in VS-SEG-174),
and tumor volumes from follow-up scans (`Vol 2y`, `Vol2016`, ...), which are not used.

The contours are closed polygons on the axial T1 slices, in DICOM patient coordinates (LPS mm). Each
is mapped to voxel indices with the NIfTI affine (RAS), checked to lie on a slice, and filled there;
contours on the same slice combine by even-odd (a contour inside another is a hole).
"""

import argparse
import shutil
import subprocess
import tempfile
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pydicom
from skimage.draw import polygon

TUMOR_ROIS = {"tv", "an", "rt an", "tumour", "tvt1"}  # lowercased
TUMOR_ROI_OF = {"VS-SEG-063": "Men", "VS-SEG-073": "Men"}
LPS_TO_RAS = np.diag([-1.0, -1.0, 1.0])


def series_uids(mapping_csv: Path) -> pd.DataFrame:
    """Per patient, the T1 image and T1 RTSTRUCT series UIDs, from the collection's mapping CSV."""
    mapping = pd.read_csv(mapping_csv)
    parts = mapping["Classic Directory Name"].str.split("/")
    mapping = mapping.assign(patient=parts.str[0], uid=parts.str[2])
    kinds = {"T1 image": "t1", "T1 RTSTRUCT": "rtstruct"}
    mapping = mapping[mapping["Modality"].isin(kinds)].assign(kind=lambda m: m.Modality.map(kinds))
    return mapping.pivot(index="patient", columns="kind", values="uid")


def dcm2niix(zip_path: Path, out_stem: Path) -> None:
    with tempfile.TemporaryDirectory() as tmp:
        dicom_dir, nifti_dir = Path(tmp) / "dicom", Path(tmp) / "nifti"
        nifti_dir.mkdir()
        with zipfile.ZipFile(zip_path) as archive:
            archive.extractall(dicom_dir)
        result = subprocess.run(
            [
                "dcm2niix",
                "-z",
                "y",
                "-b",
                "y",
                "-ba",
                "n",
                "-f",
                "image",
                "-o",
                nifti_dir,
                dicom_dir,
            ],
            capture_output=True,
            text=True,
        )
        outputs = sorted(path.name for path in nifti_dir.iterdir())
        assert outputs == ["image.json", "image.nii.gz"], f"{zip_path}: {outputs}; {result.stdout}"
        assert nib.load(nifti_dir / "image.nii.gz").ndim == 3, f"{zip_path}: not 3D"
        out_stem.parent.mkdir(parents=True, exist_ok=True)
        for suffix in [".json", ".nii.gz"]:
            partial = out_stem.with_name(out_stem.name + suffix + ".part")
            shutil.copyfile(nifti_dir / f"image{suffix}", partial)
            partial.replace(out_stem.with_name(out_stem.name + suffix))


def tumor_mask(
    rtstruct_zip: Path, t1_uid: str, image: nib.Nifti1Image, roi_name: str | None
) -> np.ndarray:
    with zipfile.ZipFile(rtstruct_zip) as archive:
        (name,) = [n for n in archive.namelist() if n.endswith(".dcm")]
        with archive.open(name) as f:
            rt = pydicom.dcmread(f)
    referenced = {
        series.SeriesInstanceUID
        for frame in rt.ReferencedFrameOfReferenceSequence
        for study in frame.RTReferencedStudySequence
        for series in study.RTReferencedSeriesSequence
    }
    assert referenced == {t1_uid}, f"{rtstruct_zip}: references {referenced}, not the T1"
    if roi_name is None:
        is_tumor = [r.ROIName.strip().lower() in TUMOR_ROIS for r in rt.StructureSetROISequence]
    else:
        is_tumor = [r.ROIName == roi_name for r in rt.StructureSetROISequence]
    numbers = [r.ROINumber for r, t in zip(rt.StructureSetROISequence, is_tumor) if t]
    assert len(numbers) == 1, f"{rtstruct_zip}: {len(numbers)} tumor structures"
    (number,) = numbers
    (roi,) = [c for c in rt.ROIContourSequence if c.ReferencedROINumber == number]

    to_voxel = np.linalg.inv(image.affine)
    mask = np.zeros(image.shape, dtype=bool)
    for contour in roi.ContourSequence:
        assert contour.ContourGeometricType == "CLOSED_PLANAR", contour.ContourGeometricType
        points = np.asarray(contour.ContourData, dtype=float).reshape(-1, 3) @ LPS_TO_RAS
        ijk = points @ to_voxel[:3, :3].T + to_voxel[:3, 3]
        k = np.round(ijk[:, 2])
        assert np.ptp(k) == 0 and np.abs(ijk[:, 2] - k).max() < 0.1, f"{rtstruct_zip}: off-slice"
        assert 0 <= k[0] < image.shape[2], f"{rtstruct_zip}: contour outside the image"
        rows, cols = polygon(ijk[:, 0], ijk[:, 1], image.shape[:2])
        mask[rows, cols, int(k[0])] ^= True
    assert mask.any(), f"{rtstruct_zip}: empty tumor mask"
    return mask


def convert_patient(patient: str, uids: pd.Series, dicom_dir: Path, out_dir: Path) -> str:
    stem = out_dir / patient / f"{patient}_T1c"
    mask_path = out_dir / patient / f"{patient}_tumor.nii.gz"
    if mask_path.exists():
        return "skipped"
    if not stem.with_name(stem.name + ".nii.gz").exists():
        dcm2niix(dicom_dir / f"{uids.t1}.zip", stem)
    image = nib.load(stem.with_name(stem.name + ".nii.gz"))
    rtstruct = dicom_dir / f"{uids.rtstruct}.zip"
    mask = tumor_mask(rtstruct, uids.t1, image, TUMOR_ROI_OF.get(patient))
    partial = mask_path.with_name(mask_path.name + ".part.nii.gz")
    nib.Nifti1Image(mask.astype(np.uint8), image.affine).to_filename(partial)
    partial.replace(mask_path)
    return "ok"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dicom_dir", type=Path)
    parser.add_argument("mapping_csv", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--jobs", type=int, default=8)
    args = parser.parse_args()

    uids = series_uids(args.mapping_csv)
    available = uids[[(args.dicom_dir / f"{uid}.zip").exists() for uid in uids.t1]]
    print(f"{len(uids)} patients, {len(available)} with their T1 series downloaded")
    with ProcessPoolExecutor(args.jobs) as pool:
        futures = {
            patient: pool.submit(convert_patient, patient, row, args.dicom_dir, args.out_dir)
            for patient, row in available.iterrows()
        }
        failed = []
        for patient, future in futures.items():
            try:
                future.result()
            except Exception as error:  # report every failure, then stop
                failed.append(patient)
                print(f"{patient}: {error}")
    assert not failed, f"{len(failed)} patients failed: {failed}"


if __name__ == "__main__":
    main()
