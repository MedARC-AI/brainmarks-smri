"""Build the benchmark tables for the WMH Segmentation Challenge (DataverseNL, version 1.0) from
datasets/wmh2017/source/.

    uv run python scripts/wmh2017/build_tables.py

Table layout: `README_hf.md`.

- 170 subjects (sub-000 .. sub-169, the release's subject numbers), one session each
  (session_id '1'), from three sites and five scanners. Subject folders are
  `{training,test}/<site>[/<scanner>]/<number>/`.
- Images: the original (defaced) 2D/3D FLAIR, the 3D T1 (T1w) and the 3D T1 resampled onto the
  FLAIR grid (T1w, desc `space-FLAIR`). Masks: the reference WMH segmentation on the FLAIR grid
  (`wmh`: 0 background, 1 WMH, 2 other pathology), the two extra observers' segmentations of the
  training subjects (`wmh_o3`, `wmh_o4`) and the defacing masks (`deface_*`).
- No age or sex in the release (n/a).
- WMH volume and count (26-connected components) are computed from label 1 of the reference.
- Official split (`official_split`): the challenge's training (60) and test (110) sets.
- Dev/test is the official split: training -> dev, test -> test.
"""

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

from brainmarks_smri.utils import tables

NAME = "wmh2017"
ROOT = tables.dataset_dir(NAME)
SOURCE = ROOT / "source"
OFFICIAL = {"training": "train", "test": "test"}
# subject folder's parent (relative to training/ or test/) -> (site, scanner)
SCANNERS = {
    "Utrecht": ("Utrecht", "Philips Achieva 3T"),
    "Singapore": ("Singapore", "Siemens TrioTim 3T"),
    "Amsterdam/GE3T": ("Amsterdam", "GE Signa HDxt 3T"),
    "Amsterdam/GE1T5": ("Amsterdam", "GE Signa HDxt 1.5T"),
    "Amsterdam/Philips_VU .PETMR_01.": ("Amsterdam", "Philips Ingenuity 3T"),
}
# file in the subject folder -> (modality, desc)
FILES = {
    "orig/FLAIR.nii.gz": ("FLAIR", None),
    "orig/3DT1.nii.gz": ("T1w", None),
    "orig/T1.nii.gz": ("T1w", "space-FLAIR"),
    "wmh.nii.gz": ("mask", "wmh"),
    "orig/3DT1_mask.nii.gz": ("mask", "deface_3DT1"),
    "orig/FLAIR_mask.nii.gz": ("mask", "deface_FLAIR"),
    "orig/T1_mask.nii.gz": ("mask", "deface_T1"),
}
OBSERVERS = {"o3": "wmh_o3", "o4": "wmh_o4"}


def subject_folders() -> pd.DataFrame:
    """One row per subject: participant_id, official split, site, scanner and folder."""
    rows = []
    for folder in sorted(SOURCE.glob("t*/**/wmh.nii.gz")):
        folder = folder.parent
        official_folder, *group, number = folder.relative_to(SOURCE).parts
        site, scanner = SCANNERS["/".join(group)]
        participant = f"sub-{int(number):03d}"
        rows.append((participant, OFFICIAL[official_folder], site, scanner, folder))
    columns = ["participant_id", "official_split", "site", "scanner", "folder"]
    return pd.DataFrame(rows, columns=columns)


def images(subjects: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for subject in subjects.itertuples():
        for file_name, (modality, desc) in FILES.items():
            path = subject.folder / file_name
            if path.exists():
                rows.append((subject.participant_id, "1", modality, desc, path))
        relative_folder = subject.folder.relative_to(SOURCE)
        for observer, desc in OBSERVERS.items():
            observer_folder = SOURCE / "additional_annotations" / f"observer_{observer}"
            path = observer_folder / relative_folder / "result.nii.gz"
            if path.exists():
                rows.append((subject.participant_id, "1", "mask", desc, path))
    img = pd.DataFrame(rows, columns=tables.IMAGE_COLUMNS)
    img["path"] = [str(path.relative_to(ROOT)) for path in img.path]
    return img


def check_on_flair_grid(flair: nib.Nifti1Image, path: str) -> None:
    image = nib.load(ROOT / path)
    assert image.shape == flair.shape, f"{path}: not on the FLAIR grid"
    assert np.allclose(image.affine, flair.affine, atol=1e-3), f"{path}: affine"


def wmh_measures(
    flair_path: str, wmh_path: str, observer_paths: list[str]
) -> tuple[float, int, float]:
    """WMH volume (ml) and count, and other pathology volume (ml), after checking the masks."""
    flair = nib.load(ROOT / flair_path)
    for path in [wmh_path, *observer_paths]:
        check_on_flair_grid(flair, path)
        values = np.unique(np.asarray(nib.load(ROOT / path).dataobj))
        assert set(values) <= {0, 1, 2}, f"{path}: labels"
    labels = np.asarray(nib.load(ROOT / wmh_path).dataobj)
    wmh = labels == 1
    voxel_ml = float(np.prod(flair.header.get_zooms()[:3])) / 1000
    count = ndimage.label(wmh, np.ones((3, 3, 3), dtype=bool))[1]
    other_volume = float((labels == 2).sum()) * voxel_ml
    return float(wmh.sum()) * voxel_ml, int(count), other_volume


def samples(subjects: pd.DataFrame, img: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    s = subjects[["participant_id"]].copy()
    s["session_id"] = "1"
    s["age"] = pd.NA
    s["sex"] = pd.NA
    s["site"] = subjects.site
    s["scanner"] = subjects.scanner
    s["official_split"] = subjects.official_split

    flair = img[img.modality == "FLAIR"].set_index("participant_id").path
    wmh = img[img.desc == "wmh"].set_index("participant_id").path
    observers = img[img.desc.isin(OBSERVERS.values())].groupby("participant_id").path.apply(list)
    measures = [wmh_measures(flair[p], wmh[p], observers.get(p, [])) for p in s.participant_id]
    volumes, counts, other_volumes = zip(*measures)
    s["wmh_volume"] = np.round(volumes, 3)
    s["wmh_count"] = counts
    s["other_pathology_volume"] = np.round(other_volumes, 3)

    columns = {
        "age": {"Description": "Not in the release (all n/a).", "Units": "years"},
        "sex": {"Description": "Not in the release (all n/a)."},
        "site": {
            "Description": "Acquisition site.",
            "Levels": {
                "Utrecht": "UMC Utrecht",
                "Singapore": "NUHS Singapore",
                "Amsterdam": "VU Amsterdam",
            },
        },
        "scanner": {
            "Description": "Scanner (the release's site and scanner folders).",
            "Levels": {scanner: folder for folder, (_, scanner) in SCANNERS.items()},
        },
        "official_split": {
            "Description": "Official challenge split.",
            "Levels": {"train": "training", "test": "test"},
        },
        "wmh_volume": {
            "Description": "Volume of the WMH (label 1) in the reference segmentation.",
            "Units": "ml",
            "Source": "wmh.nii.gz",
        },
        "wmh_count": {
            "Description": "Number of WMH: 26-connected components of label 1.",
            "Source": "wmh.nii.gz",
        },
        "other_pathology_volume": {
            "Description": "Volume of the other pathology (label 2), ignored by the challenge.",
            "Units": "ml",
            "Source": "wmh.nii.gz",
        },
    }
    return s, columns


def main() -> None:
    subjects = subject_folders()
    assert len(subjects) == 170 and subjects.participant_id.is_unique
    assert subjects.official_split.value_counts().to_dict() == {"test": 110, "train": 60}
    img = images(subjects)
    observer_masks = img[img.desc.isin(OBSERVERS.values())]
    assert len(observer_masks) == 120, "two extra observers for each training subject"
    assert len(img[img.desc == "deface_FLAIR"]) == 70, "FLAIR defacing masks (Amsterdam)"

    smp, columns = samples(subjects, img)
    assert (smp.wmh_count > 0).all()

    splits = pd.DataFrame(
        {
            "participant_id": smp.participant_id,
            "split": smp.official_split.map({"train": "dev", "test": "test"}),
        }
    )
    tables.write(NAME, img, smp, columns, splits)
    targets = ["scanner", "official_split", "wmh_volume", "wmh_count"]
    print(tables.summary_table(smp, splits, targets))


if __name__ == "__main__":
    main()
