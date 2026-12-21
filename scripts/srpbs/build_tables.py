"""Build the benchmark tables for SRPBS Open from datasets/srpbs/source/.

    uv run python scripts/srpbs/build_tables.py

Table layout: `README_hf.md`.

- 1410 participants from 11 sites, one session each (session_id '1') with one defaced T1w
  (`data/sub-*/t1/defaced_mprage.nii.gz`, gzipped at download).
- participants.tsv codes sex (1/2), handedness (0/1/2) and diagnosis (`diag`, 0-8 and 99) as
  numbers; they are mapped to labels here.
- The per-site supplementary tables (sup*.tsv), MRI protocols, MRIQC and face-masking QC tables
  stay in source/ and are not merged.
- No official split. Dev/test 50/50 by participant, stratified by diagnosis x site.
"""

import nibabel as nib
import pandas as pd

from brainmarks_smri.utils import tables

NAME = "srpbs"
ROOT = tables.dataset_dir(NAME)
SOURCE = ROOT / "source" / "SRPBS_OPEN"
SITES = {"SWA", "HUH", "HRC", "HKH", "COI", "KUT", "KTT", "UTO", "ATT", "ATV", "CIN"}
DIAGNOSES = {
    0: "CONTROL",
    1: "ASD",
    2: "MDD",
    3: "OCD",
    4: "SCHZ",
    5: "PAIN",
    6: "STROKE",
    7: "BIPOLAR",
    8: "DYSTHYMIA",
    99: "OTHER",
}
# Counts of the unrestricted dataset in Tanaka et al. (2021), Table 4.
PAPER_COUNTS = {
    "CONTROL": 791,
    "MDD": 255,
    "SCHZ": 147,
    "ASD": 125,
    "BIPOLAR": 41,
    "PAIN": 24,
    "OTHER": 23,
    "DYSTHYMIA": 4,
}
SEX = {1: "M", 2: "F"}
# README.txt defines only 1 and 2; code 0 (61 participants) is kept as is.
HANDEDNESS = {1: "right", 2: "left", 0: "0"}


def images() -> pd.DataFrame:
    rows = []
    for path in sorted(SOURCE.glob("data/sub-*/t1/*.nii.gz")):
        participant = path.parts[-3]
        rows.append((participant, "1", "T1w", None, str(path.relative_to(ROOT))))
    return pd.DataFrame(rows, columns=tables.IMAGE_COLUMNS)


def mapped(values: pd.Series, levels: dict[int, str]) -> pd.Series:
    unknown = set(values.dropna()) - set(levels)
    assert not unknown, f"unknown codes in {values.name}: {sorted(unknown)}"
    return values.map(levels)


def samples(img: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    meta = pd.read_csv(SOURCE / "participants.tsv", sep="\t")
    assert meta.participant_id.str.fullmatch(r"sub-\d{4}").all()

    s = pd.DataFrame({"participant_id": meta.participant_id, "session_id": "1"})
    s["age"] = meta.age.astype(float)
    s["sex"] = mapped(meta.sex, SEX)
    s["site"] = meta.site
    s["diagnosis"] = mapped(meta.diag, DIAGNOSES)
    s["handedness"] = mapped(meta.hand, HANDEDNESS)
    s["protocol"] = meta.protocol.astype("Int64")
    t1_paths = img.set_index("participant_id").path
    s["t1_shape"] = [
        "x".join(str(n) for n in nib.load(ROOT / t1_paths[p]).shape) for p in s.participant_id
    ]

    columns = {
        "diagnosis": {
            "Description": "Diagnostic group (target).",
            "Source": "diag",
            "Levels": {
                "CONTROL": "healthy control",
                "ASD": "autism spectrum disorder",
                "MDD": "major depressive disorder",
                "OCD": "obsessive-compulsive disorder",
                "SCHZ": "schizophrenia spectrum disorder",
                "PAIN": "chronic pain",
                "STROKE": "stroke",
                "BIPOLAR": "bipolar disorder",
                "DYSTHYMIA": "dysthymia",
                "OTHER": "other disorder",
            },
        },
        "handedness": {
            "Description": "Dominant hand.",
            "Source": "hand",
            "Levels": {"right": "right", "left": "left", "0": "code 0, not defined in README.txt"},
        },
        "protocol": {
            "Description": "Scanner protocol number (columns of MRI_protocols_T1w.tsv).",
            "Source": "protocol",
        },
        "t1_shape": {
            "Description": "T1w image grid (voxels). Some sites have both cropped and full grids.",
            "Source": "defaced_mprage.nii.gz header",
        },
    }
    return s, columns


def main() -> None:
    img = images()
    assert img.participant_id.is_unique and len(img) == 1410
    smp, columns = samples(img)
    assert smp.participant_id.is_unique and len(smp) == 1410
    assert set(smp.site) == SITES
    assert smp.diagnosis.value_counts().to_dict() == PAPER_COUNTS
    smp = smp[smp.participant_id.isin(img.participant_id)].reset_index(drop=True)

    participants = smp.set_index("participant_id")
    splits = tables.make_splits(participants.diagnosis + "_" + participants.site)
    tables.write(NAME, img, smp, columns, splits, track_samples=False)
    print(tables.summary_table(smp, splits, ["diagnosis"]))
    print()
    print(pd.crosstab(smp.site, smp.diagnosis, margins=True).to_markdown())


if __name__ == "__main__":
    main()
