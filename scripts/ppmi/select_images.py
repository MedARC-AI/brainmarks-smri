"""Choose the PPMI images to convert: one baseline T1w per participant.

    uv run python scripts/ppmi/select_images.py <dir of IDA zips> <IDA collection CSV> \
        <Curated Data Cut xlsx>

Writes scripts/ppmi/tables/selected_images.tsv: the LONI image IDs to download from IDA and convert.
Scan dates are left out (they are DUA data); convert.py reads them from the zips.

- Inputs: the series in the IDA zips (`PPMI/<PATNO>/<description>/<datetime>/I<image id>/*.dcm`),
  one DICOM header per series, the CSV that IDA exports for a collection of the images (columns
  Image Data ID, Subject, Visit), which gives each image's visit code (the zips don't), and the
  Curated Data Cut.
- Participants: those in the Curated Data Cut; the rest (112 with a T1w) have no clinical data.
- Session: the baseline visit BL, or the screening visit SC when BL has no usable scan. The study
  tables use the same codes.
- T1w: 3 T only (the large majority; the 1.5 T and 0.7 T scans are almost all from phase 1;
  series without a field strength are dropped too). Drop series tagged 2D, reformats
  (`_MPR_COR`, `_MPR_TRA`) and coverage under 140 mm. Prefer distortion-corrected series (no
  `_ND` in the name or ND in the image type), then the later acquisition (a rescan or repeat),
  then the lowest image ID.
"""

import argparse
import io
import re
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pydicom

OUT = Path(__file__).parent / "tables" / "selected_images.tsv"
SERIES_PATH = re.compile(r"PPMI/(\d+)/([^/]+)/([\d-]+)_[\d_.]+/I(\d+)/([^/]+\.dcm)")
SESSIONS = {"BL": "bl", "SC": "bl"}
UNCORRECTED = re.compile(r"_ND(?:_|$)", re.IGNORECASE)
REFORMAT = re.compile(r"_MPR_(?:COR|TRA)", re.IGNORECASE)
MIN_COVERAGE_MM = 140
# Series that fail to convert (see convert.py): split into many volumes with uneven slice spacing
# (I473104, I475669, I488186, I498932, I557573), two volumes stacked as 4D (I224177), the same
# image stored twice (I1678078, I1678671, I1681010), a stray b-value file (I1196825).
EXCLUDE = {
    "I473104", "I475669", "I488186", "I498932", "I557573", "I224177",
    "I1678078", "I1678671", "I1681010", "I1196825",
}  # fmt: skip


def list_series(zip_dir: Path, image_ids: set[str]) -> pd.DataFrame:
    """One row per series of `image_ids` in the zips: participant, description, zip, files."""
    files = []
    for zip_path in sorted(zip_dir.glob("*.zip")):
        with zipfile.ZipFile(zip_path) as archive:
            for name in archive.namelist():
                match = SERIES_PATH.fullmatch(name)
                if match and f"I{match[4]}" in image_ids:
                    patno, folder, _, image_number, _ = match.groups()
                    files.append((f"I{image_number}", patno, folder, zip_path.name, name))
    files = pd.DataFrame(files, columns=["image_id", "patno", "folder", "zip", "member"])
    series = files.groupby("image_id").agg(
        patno=("patno", "first"),
        folder=("folder", "first"),
        zip=("zip", "first"),
        member=("member", "min"),
        n_files=("member", "size"),
        n_zips=("zip", "nunique"),
    )
    assert (series.n_zips == 1).all(), "a series is split across zips"
    return series.reset_index()


def read_header(archive: zipfile.ZipFile, member: str, n_files: int) -> dict:
    header = pydicom.dcmread(io.BytesIO(archive.read(member)), stop_before_pixels=True)
    # One file per slice, or one multi-frame file (single-slice files may say NumberOfFrames 1).
    n_slices = n_files if n_files > 1 else int(getattr(header, "NumberOfFrames", None) or 1)
    # Enhanced (multi-frame) DICOM keeps the voxel size in the shared or per-frame groups.
    measures = header
    for groups in ["SharedFunctionalGroupsSequence", "PerFrameFunctionalGroupsSequence"]:
        if groups in header and "PixelMeasuresSequence" in header[groups][0]:
            measures = header[groups][0].PixelMeasuresSequence[0]
    spacing = float(getattr(measures, "SpacingBetweenSlices", None) or measures.SliceThickness)
    row_mm, column_mm = (float(value) for value in measures.PixelSpacing)
    extents = [header.Rows * row_mm, header.Columns * column_mm, n_slices * spacing]
    return {
        "acquisition_type": str(getattr(header, "MRAcquisitionType", "") or ""),
        "field_strength": float(getattr(header, "MagneticFieldStrength", None) or np.nan),
        "manufacturer": str(getattr(header, "Manufacturer", "") or ""),
        # SeriesTime is unreliable here (some exports rewrote it); AcquisitionTime is the scan.
        "acquisition_time": str(getattr(header, "AcquisitionTime", "") or ""),
        "image_type": list(getattr(header, "ImageType", []) or []),
        "coverage_mm": min(extents),
    }


def read_headers(series: pd.DataFrame, zip_dir: Path) -> pd.DataFrame:
    """Acquisition type, field strength, manufacturer, acquisition time, image type, extent."""

    def read_zip(group: pd.DataFrame) -> list[dict]:
        with zipfile.ZipFile(zip_dir / group.zip.iloc[0]) as archive:
            rows = []
            for row in group.itertuples():
                rows.append(
                    {"image_id": row.image_id, **read_header(archive, row.member, row.n_files)}
                )
            return rows

    with ThreadPoolExecutor(8) as pool:
        results = pool.map(read_zip, [group for _, group in series.groupby("zip")])
    headers = pd.DataFrame([row for rows in results for row in rows])
    # Some headers give the field in gauss (7000, 15000).
    tesla = headers.field_strength.where(headers.field_strength < 100, headers.field_strength / 1e4)
    headers["field_strength"] = tesla.round(1)
    return series.merge(headers, on="image_id", how="left")


def add_sessions(series: pd.DataFrame) -> pd.DataFrame:
    """Session per series from its visit code (BL and SC both map to bl; rank prefers BL)."""
    series = series[series.visit.isin(list(SESSIONS))].copy()
    series["session_id"] = series.visit.map(SESSIONS)
    return series


def rank(series: pd.DataFrame) -> pd.DataFrame:
    """Sort the usable series so that the first of each session is the pick."""
    # Some 3D series lack the MRAcquisitionType tag, so only an explicit 2D tag drops one.
    usable = (
        (series.field_strength == 3.0)
        & (series.coverage_mm >= MIN_COVERAGE_MM)
        & (series.acquisition_type != "2D")
        & ~series.folder.str.contains(REFORMAT)
        & ~series.image_id.isin(EXCLUDE)
    )
    series = series[usable].copy()
    named_uncorrected = series.folder.str.contains(UNCORRECTED)
    typed_uncorrected = series.image_type.apply(lambda image_type: "ND" in image_type)
    series["uncorrected"] = named_uncorrected | typed_uncorrected
    series["later_first"] = -pd.to_numeric(series.acquisition_time, errors="coerce")
    series["image_number"] = series.image_id.str[1:].astype(int)
    series["screening"] = series.visit == "SC"
    order = ["screening", "uncorrected", "later_first", "image_number"]
    return series.sort_values(["patno", "session_id", *order])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip_dir", type=Path)
    parser.add_argument("collection", type=Path)
    parser.add_argument("curated", type=Path)
    args = parser.parse_args()

    curated = pd.read_excel(args.curated, sheet_name=0, usecols=["PATNO"], dtype=str)
    collection = pd.read_csv(args.collection, dtype=str)
    collection = collection[collection.Subject.isin(set(curated.PATNO))]
    visits = collection.set_index("Image Data ID").Visit
    series = list_series(args.zip_dir, set(visits.index))
    series["visit"] = series.image_id.map(visits)
    print(
        f"{len(series)} of {len(visits)} collection series (curated participants) are in the zips"
    )

    series = add_sessions(read_headers(series, args.zip_dir))
    picks = rank(series).groupby(["patno", "session_id"]).head(1).copy()
    picks["participant_id"] = "sub-" + picks.patno
    picks["modality"] = "T1w"
    picks["desc"] = None
    columns = [
        "participant_id", "session_id", "modality", "desc", "image_id", "patno", "visit",
        "folder", "acquisition_type", "field_strength", "manufacturer",
    ]  # fmt: skip
    picks = picks[columns].rename(columns={"folder": "series_description"})
    picks = picks.sort_values(["participant_id", "session_id"])
    assert not picks.duplicated(["participant_id", "session_id"]).any()
    OUT.parent.mkdir(exist_ok=True)
    picks.to_csv(OUT, sep="\t", index=False, na_rep="n/a", lineterminator="\n")
    print(picks.session_id.value_counts().sort_index().to_string())


if __name__ == "__main__":
    main()
