"""Build the benchmark tables for ISLES 2022 (Zenodo 10.5281/zenodo.7960856) from
datasets/isles22/source/.

    uv run python scripts/isles22/build_tables.py

Table layout: `README_hf.md`.

- 250 training cases, one session each (ses-0001): DWI (b1000), ADC and FLAIR, all skull-stripped
  and in native space. The lesion mask (derivatives/, `_msk`) is modality `mask`, desc `lesion`,
  on the DWI/ADC grid; FLAIR is on its own grid.
- 47 masks are int16 with a scale factor, so the lesion reads as 0.9999999998, not 1. The lesion
  volume counts voxels > 0. 3 masks are empty.
- Site from center_ids.xlsx (centers 1 and 2). Sex and weight are in participants.tsv for 144
  cases (all center 1, the ones with JSON sidecars), age for 125 of them; n/a for the rest.
- No public official split (the 150 challenge test cases are not released). Dev/test 50/50 by
  participant, stratified by site x lesion volume tertile.
"""

import json

import nibabel as nib
import numpy as np
import pandas as pd

from brainmarks_smri.utils import tables

NAME = "isles22"
ROOT = tables.dataset_dir(NAME)
SOURCE = ROOT / "source"
MODALITIES = {"dwi": "DWI", "adc": "ADC", "FLAIR": "FLAIR"}
N_CASES = 250


def images() -> pd.DataFrame:
    raw = tables.bids_images(SOURCE, ROOT)
    assert set(raw.modality) == set(MODALITIES) and raw.desc.isna().all()
    raw["modality"] = raw.modality.map(MODALITIES)
    masks = tables.bids_images(SOURCE / "derivatives", ROOT)
    assert set(masks.modality) == {"msk"} and masks.desc.isna().all()
    masks["modality"] = "mask"
    masks["desc"] = "lesion"
    images = pd.concat([raw, masks], ignore_index=True)
    assert (images.groupby("participant_id").size() == 4).all()
    return images


def lesion_volume(dwi_path: str, mask_path: str) -> float:
    """Lesion volume (ml), after checking that the mask is on the DWI grid."""
    dwi = nib.load(ROOT / dwi_path)
    mask_image = nib.load(ROOT / mask_path)
    assert mask_image.shape == dwi.shape, f"{mask_path}: not on the DWI grid"
    assert np.allclose(mask_image.affine, dwi.affine, atol=1e-3), f"{mask_path}: affine"
    values = np.asarray(mask_image.dataobj)
    assert np.all((values == 0) | np.isclose(values, 1)), f"{mask_path}: labels"
    voxel_ml = float(np.prod(dwi.header.get_zooms()[:3])) / 1000
    return float((values > 0).sum()) * voxel_ml


def scanner_model(dwi_path: str) -> str | None:
    """ManufacturerModelName from the DWI sidecar (present for 144 cases)."""
    sidecar = ROOT / dwi_path.replace(".nii.gz", ".json")
    if not sidecar.exists():
        return None
    return json.loads(sidecar.read_text()).get("ManufacturerModelName")


def samples(img: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    paths = img.pivot(index="participant_id", columns="modality", values="path")
    meta = pd.read_csv(SOURCE / "participants.tsv", sep="\t", na_values="n/a")
    meta = meta.set_index("participant_id").reindex(paths.index)
    centers = pd.read_excel(SOURCE / "center_ids.xlsx").set_index("case").center
    assert set(centers.index) == set(paths.index)

    s = pd.DataFrame({"participant_id": paths.index, "session_id": "0001"})
    s["age"] = pd.to_numeric(meta.age.str.removesuffix("Y")).values
    s["sex"] = meta.sex.values
    s["site"] = centers.reindex(paths.index).astype(str).values
    s["weight"] = meta.weight.values
    s["scanner_model"] = [scanner_model(path) for path in paths.DWI]
    s["lesion_volume"] = np.round(
        [lesion_volume(dwi, mask) for dwi, mask in zip(paths.DWI, paths["mask"])], 3
    )
    columns = {
        "site": {
            "Description": "Stroke center, as coded by the source.",
            "Source": "center_ids.xlsx",
            "Levels": {
                "1": "University Hospital of the Technical University Munich, Germany",
                "2": "University Hospital of Bern, Switzerland",
            },
        },
        "weight": {"Description": "Body weight.", "Units": "kg", "Source": "weight"},
        "scanner_model": {
            "Description": "Scanner model (from the DWI JSON sidecar, present for 144 cases).",
            "Source": "sub-*_dwi.json ManufacturerModelName",
        },
        "lesion_volume": {
            "Description": "Volume of the acute ischemic lesion mask (target region).",
            "Units": "ml",
            "Source": "derivatives/sub-*/ses-0001/*_msk.nii.gz",
        },
    }
    return s, columns


def main() -> None:
    img = images()
    smp, columns = samples(img)
    assert len(smp) == N_CASES and smp.participant_id.is_unique
    assert smp.sex.dropna().isin(["F", "M"]).all() and smp.sex.notna().sum() == 144
    assert smp.age.notna().sum() == 125 and smp.weight.notna().sum() == 144

    participants = smp.set_index("participant_id")
    volume_tertile = pd.qcut(participants.lesion_volume, 3, labels=["low", "mid", "high"])
    strata = participants.site + "_" + volume_tertile.astype(str)
    splits = tables.make_splits(strata)
    tables.write(NAME, img, smp, columns, splits, track_samples=False)
    print(tables.summary_table(smp, splits, ["lesion_volume"]))


if __name__ == "__main__":
    main()
