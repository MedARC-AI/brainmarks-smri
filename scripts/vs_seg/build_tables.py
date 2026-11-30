"""Build the benchmark tables for Vestibular-Schwannoma-SEG (TCIA, Version 2) from
datasets/vs_seg/source/.

    uv run python scripts/vs_seg/build_tables.py

Table layout: `README_hf.md`.

- 235 patients (VS-SEG-001 .. VS-SEG-242; the other 7 have no T1 series on TCIA), one session each
  (session_id '1'): the contrast T1 (MPRAGE) of the Gamma Knife planning MRI, from one center.
- Images: the contrast T1 and its tumor mask, on the same grid (0/1), from scripts/vs_seg/convert.py.
- Age and sex from the T1 sidecars. The tumor volume is computed from the mask.
- No official split. Dev/test 50/50 by participant, stratified by tumor volume tertile.
"""

import json

import nibabel as nib
import numpy as np
import pandas as pd

from brainmarks_smri.utils import tables

NAME = "vs_seg"
ROOT = tables.dataset_dir(NAME)
SOURCE = ROOT / "source"
N_PATIENTS = 235


def images() -> pd.DataFrame:
    rows = []
    for t1c in sorted(SOURCE.glob("VS-SEG-*/VS-SEG-*_T1c.nii.gz")):
        patient = t1c.parent.name
        mask = t1c.with_name(f"{patient}_tumor.nii.gz")
        assert mask.exists(), f"{patient}: no tumor mask"
        for modality, desc, path in [("T1c", None, t1c), ("mask", "tumor", mask)]:
            rows.append((patient, "1", modality, desc, str(path.relative_to(ROOT))))
    return pd.DataFrame(rows, columns=tables.IMAGE_COLUMNS)


def tumor_volume(t1c_path: str, mask_path: str) -> float:
    """Tumor volume (ml), after checking the mask grid and labels."""
    t1c = nib.load(ROOT / t1c_path)
    mask_image = nib.load(ROOT / mask_path)
    assert mask_image.shape == t1c.shape, f"{mask_path}: not on the T1 grid"
    assert np.allclose(mask_image.affine, t1c.affine, atol=1e-3), f"{mask_path}: affine"
    values = np.asarray(mask_image.dataobj)
    assert set(np.unique(values)) == {0, 1}, f"{mask_path}: labels"
    voxel_ml = float(np.prod(t1c.header.get_zooms()[:3])) / 1000
    return float(values.sum()) * voxel_ml


def samples(img: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    paths = img.pivot(index="participant_id", columns="modality", values="path")
    s = pd.DataFrame({"participant_id": paths.index, "session_id": "1"})
    sidecars = [
        json.loads((ROOT / path.replace(".nii.gz", ".json")).read_text()) for path in paths.T1c
    ]
    s["age"] = [sidecar.get("PatientAge") for sidecar in sidecars]
    s["sex"] = [sidecar.get("PatientSex") for sidecar in sidecars]
    s["site"] = pd.NA
    s["vs_tumor_volume"] = np.round(
        [tumor_volume(t, m) for t, m in zip(paths.T1c, paths["mask"])], 3
    )
    columns = {
        "site": {
            "Description": "Single center (Queen Square Radiosurgery Centre, London), so n/a."
        },
        "vs_tumor_volume": {
            "Description": "Volume of the vestibular schwannoma mask (the RTSTRUCT's TV contours).",
            "Units": "ml",
            "Source": "T1 RTSTRUCT",
        },
    }
    return s, columns


def main() -> None:
    img = images()
    smp, columns = samples(img)
    assert len(smp) == N_PATIENTS and (smp.vs_tumor_volume > 0).all()
    assert smp.sex.isin(["F", "M"]).all() and smp.age.notna().all(), "missing age or sex"

    participants = smp.set_index("participant_id")
    strata = pd.qcut(participants.vs_tumor_volume, 3, labels=["low", "mid", "high"])
    splits = tables.make_splits(strata)
    tables.write(NAME, img, smp, columns, splits)
    print(tables.summary_table(smp, splits, ["vs_tumor_volume"]))


if __name__ == "__main__":
    main()
