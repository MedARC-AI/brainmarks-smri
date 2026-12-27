"""Build the benchmark tables for PPMI from datasets/ppmi/source/.

    uv run python scripts/ppmi/build_tables.py

Table layout: `README_hf.md`.

- Participants: PPMI PATNO (sub-3000). One session, bl: the baseline visit BL, or the screening
  visit SC when BL has no scan. One T1w each; image choice: select_images.py.
- Targets come from the Curated Data Cut (20261130), joined on the session's visit code. Codes are
  kept as in the cut and documented with its data dictionary; cohort and sex are decoded.
  Participant-level values (cohort, site, sex, ...) are the first non-null value over the
  participant's rows, in visit order.
- Age at scan: the cut's age at the visit, else the baseline age plus the time since the baseline
  visit (the cut's visit dates are month and year).
- Conversion: for scans not already diagnosed PD, DLB or MSA, years to the first later visit with
  one of them as the most likely diagnosis; and years of diagnostic follow-up, so tasks can set
  their own horizon.
- FreeSurfer 7 volumes, thickness and area, and MRIQC metrics, from PPMI's own processing of a
  baseline T1w (not always the series we picked).
- No official split. Dev/test 50/50 by participant, stratified by cohort x enrollment phase x site.
"""

import json

import numpy as np
import pandas as pd

from brainmarks_smri.utils import tables

NAME = "ppmi"
ROOT = tables.dataset_dir(NAME)
SOURCE = ROOT / "source"
STUDY = SOURCE / "study"
CURATED = STUDY / "PPMI_Curated_Data_Cut_Public_20261130.xlsx"
SESSION_VISITS = {"bl": "BL"}
COHORTS = {1: "PD", 2: "HC", 3: "SWEDD", 4: "Prodromal"}
SYNUCLEINOPATHY = {1: "PD", 5: "DLB", 11: "MSA"}  # PRIMDIAG codes

# Curated Data Cut variable -> samples.tsv column. Participant-level variables first.
PARTICIPANT_VARIABLES = {
    "COHORT": "cohort",
    "subgroup": "subgroup",
    "analytic_subgroup": "analytic_subgroup",
    "enroll_phase": "enroll_phase",
    "EDUCYRS": "education",
    "race": "race",
    "HISPLAT": "hispanic",
    "handed": "handedness",
    "fampd_bin": "family_history_pd",
    "agediag": "age_at_pd_diagnosis",
    "duration_yrs": "pd_duration_at_enrollment",
    "APOE": "apoe_genotype",
    "APOE_e4": "apoe4",
    "GP2_proxy_PGS": "prs_gp2",
    "META5_proxy_PGS": "prs_meta5",
}
VISIT_VARIABLES = {
    "PRIMDIAG": "dx",
    "Clinical_Stage": "clinical_stage",
    "NSD_STAGE": "nsd_stage",
    "BMI": "bmi",
    "PDTRTMNT": "pd_treated",
    "LEDD": "ledd",
    "upsit": "upsit",
    "upsit_pctl": "upsit_percentile",
    "moca": "moca",
    "rem": "rbdsq",
    "ess": "epworth",
    "gds": "gds",
    "stai": "stai",
    "scopa": "scopa_aut",
    "bjlot": "benton_jlo",
    "hvlt_immediaterecall": "hvlt_immediate",
    "hvlt_retention": "hvlt_retention",
    "lns": "letter_number",
    "SDMTOTAL": "symbol_digit",
    "VLTANIM": "semantic_fluency",
    "lexical": "lexical_fluency",
    "quip": "quip",
    "orthostasis": "orthostasis",
    "updrs1_score": "updrs1",
    "updrs2_score": "updrs2",
    "updrs3_score": "updrs3",
    "updrs3_score_on": "updrs3_on",
    "updrs4_score": "updrs4",
    "updrs_totscore": "updrs_total",
    "hy": "hoehn_yahr",
    "hy_on": "hoehn_yahr_on",
    "pigd": "pigd",
    "td_pigd": "td_pigd",
    "MSEADLG": "schwab_england_adl",
    "CSFSAA": "csf_saa",
    "abeta": "csf_abeta42",
    "tau": "csf_tau",
    "ptau": "csf_ptau",
    "asyn": "csf_asyn",
    "NFL_CSF": "csf_nfl",
    "hemohi": "csf_high_hemoglobin",
    "nfl_serum": "serum_nfl",
    "urate": "serum_urate",
    "ptau217_plasma": "plasma_ptau217",
    "MIA_CAUDATE_L": "datscan_caudate_l",
    "MIA_CAUDATE_R": "datscan_caudate_r",
    "MIA_CAUDATE_BILAT": "datscan_caudate",
    "MIA_PUTAMEN_L": "datscan_putamen_l",
    "MIA_PUTAMEN_R": "datscan_putamen_r",
    "MIA_PUTAMEN_BILAT": "datscan_putamen",
    "MIA_STRIATUM_L": "datscan_striatum_l",
    "MIA_STRIATUM_R": "datscan_striatum_r",
    "MIA_STRIATUM_BILAT": "datscan_striatum",
    "MIA_LOWPUT_EXPECTED": "datscan_lowest_putamen_expected",
    "Stage_D": "datscan_deficit",
}
# Variables the data dictionary leaves undescribed.
EXTRA_DESCRIPTIONS = {
    "MIA_LOWPUT_EXPECTED": "Lowest putamen DaTscan SBR as a fraction of its age/sex expected value.",
}
FREESURFER_TABLES = {
    "FS7_ASEG_VOL_22Dec2026.csv.gz": ("fs_vol_", "FreeSurfer 7 (PPMI) aseg volume or measure"),
    "FS7_APARC_CTH_22Dec2026.csv.gz": ("fs_thick_", "FreeSurfer 7 (PPMI) cortical thickness"),
    "FS7_APARC_SA_22Dec2026.csv.gz": ("fs_area_", "FreeSurfer 7 (PPMI) cortical surface area"),
    "MRIQC_22Dec2026.csv.gz": ("qc_", "MRIQC image quality metric"),
}


def month_date(values: pd.Series) -> pd.Series:
    """MM/YYYY -> the middle of that month."""
    return pd.to_datetime(values, format="%m/%Y") + pd.Timedelta(days=14)


def read_dictionary() -> tuple[dict[str, str], dict[str, dict[str, str]]]:
    """Description and code levels of each Curated Data Cut variable."""
    dictionary = pd.read_excel(CURATED, sheet_name="Data dictionary", dtype=str)
    dictionary["Variable"] = dictionary.Variable.ffill()
    descriptions = dictionary.dropna(subset=["Description"]).groupby("Variable").Description.first()
    descriptions = {**descriptions.str.strip().to_dict(), **EXTRA_DESCRIPTIONS}
    coded = dictionary.dropna(subset=["Code", "Decode"])
    coded = coded[~coded.Code.isin(["-", "."])]
    levels = {
        variable: dict(zip(rows.Code.str.strip(), rows.Decode.str.strip()))
        for variable, rows in coded.groupby("Variable")
    }
    return descriptions, levels


def scanner(selected: pd.DataFrame) -> pd.DataFrame:
    """Field strength, manufacturer and model of each T1w, from its dcm2niix sidecar."""
    rows = []
    for row in selected.itertuples():
        stem = f"{row.participant_id}_ses-{row.session_id}_T1w"
        sidecar = SOURCE / row.participant_id / f"ses-{row.session_id}" / "anat" / f"{stem}.json"
        # Some sidecars carry raw control characters copied from DICOM text fields.
        fields = json.loads(sidecar.read_text(), strict=False)
        rows.append(
            {
                "field_strength": fields.get("MagneticFieldStrength"),
                "manufacturer": fields.get("Manufacturer"),
                "scanner_model": fields.get("ManufacturersModelName"),
            }
        )
    scanners = pd.DataFrame(rows, index=selected.index)
    # Some sidecars give the field in gauss (7000, 15000).
    tesla = scanners.field_strength.astype(float)
    scanners["field_strength"] = tesla.where(tesla < 100, tesla / 1e4)
    return scanners


def conversion(sessions: pd.DataFrame, curated: pd.DataFrame) -> pd.DataFrame:
    """Years from each scan to the first later PD/DLB/MSA diagnosis, and diagnostic follow-up."""
    visits = curated.dropna(subset=["PRIMDIAG", "visit_date"])[["patno", "visit_date", "PRIMDIAG"]]
    visits = visits.assign(date=month_date(visits.visit_date))
    merged = sessions[["patno", "session_id", "scan_date"]].merge(visits, on="patno")
    merged["years"] = (merged.date - merged.scan_date).dt.days / 365.25
    # Visit dates are month-level; a visit in the scan's month is the same visit, not a later one.
    later = merged[merged.years > 0.1]
    keys = ["patno", "session_id"]
    followup = later.groupby(keys).years.max().rename("dx_followup_years")
    converted = later[later.PRIMDIAG.isin(list(SYNUCLEINOPATHY))].sort_values("years")
    first = converted.groupby(keys).head(1).set_index(keys)
    sessions = sessions.join(followup, on=keys)
    sessions = sessions.join(first.years.rename("years_to_conversion"), on=keys)
    sessions = sessions.join(first.PRIMDIAG.map(SYNUCLEINOPATHY).rename("conversion_dx"), on=keys)
    # Already diagnosed at the scan: nothing to convert to.
    diagnosed = sessions.dx.isin(list(SYNUCLEINOPATHY))
    sessions.loc[diagnosed, ["years_to_conversion", "conversion_dx"]] = np.nan
    sessions["dx_followup_years"] = sessions.dx_followup_years.round(2)
    sessions["years_to_conversion"] = sessions.years_to_conversion.round(2)
    return sessions


def freesurfer(sessions: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict]]:
    """FreeSurfer 7 and MRIQC tables, joined to the bl sessions."""
    docs = {}
    for file_name, (prefix, text) in FREESURFER_TABLES.items():
        table = pd.read_csv(STUDY / file_name)
        assert (table.EVENT_ID == "BL").all() and not table.PATNO.duplicated().any()
        measures = table.drop(columns=["PATNO", "EVENT_ID"])
        renamed = {column: prefix + column.lower() for column in measures.columns}
        table = table.rename(columns=renamed).assign(session_id="bl")
        table["patno"] = table.PATNO.astype(str)
        sessions = sessions.merge(
            table[["patno", "session_id", *renamed.values()]],
            on=["patno", "session_id"],
            how="left",
        )
        source = file_name.split("_22Dec2026")[0]
        for column, name in renamed.items():
            docs[name] = {
                "Description": f"{text}: {column}.",
                "Source": f"{source} {column}",
            }
    return sessions, docs


def samples() -> tuple[pd.DataFrame, dict[str, dict]]:
    selected = pd.read_csv(ROOT / "tables" / "selected_images.tsv", sep="\t", dtype=str)
    dates = pd.read_csv(SOURCE / "image_dates.tsv", sep="\t")
    selected = selected.merge(dates, on="image_id", validate="one_to_one")
    s = selected[["participant_id", "session_id", "patno", "visit", "acq_date"]].copy()
    s = s.rename(columns={"acq_date": "scan_date"})
    s["t1w_series"] = selected.series_description
    s["scan_date"] = pd.to_datetime(s.scan_date)
    s = s.join(scanner(selected))

    all_visits = pd.read_excel(CURATED, sheet_name=0).copy()
    all_visits["patno"] = all_visits.PATNO.astype(str)
    curated = all_visits[all_visits.EVENT_ID.isin(list(SESSION_VISITS.values()))]
    assert not curated.duplicated(["patno", "EVENT_ID"]).any()
    first = curated.sort_values("YEAR").groupby("patno").first()  # first non-null per column
    s["site"] = s.patno.map(first.SITE).astype("Int64")
    s["sex"] = s.patno.map(first.SEX).map({0: "F", 1: "M"})
    for variable, column in PARTICIPANT_VARIABLES.items():
        s[column] = s.patno.map(first[variable])
    s["cohort"] = s.cohort.map(COHORTS)

    visit_rows = curated.set_index(["patno", "EVENT_ID"])
    keys = pd.MultiIndex.from_arrays([s.patno, s.session_id.map(SESSION_VISITS)])
    visit_values = visit_rows.reindex(keys)
    for variable, column in VISIT_VARIABLES.items():
        s[column] = visit_values[variable].to_numpy()
    s["dx"] = s.dx.map(lambda code: code if pd.isna(code) else int(code))

    # Age at scan: the cut's age at the visit, else baseline age plus time since baseline.
    baseline = curated[curated.EVENT_ID == "BL"].set_index("patno")
    baseline_age = s.patno.map(baseline.age_at_visit)
    baseline_date = s.patno.map(month_date(baseline.visit_date))
    fallback_age = baseline_age + (s.scan_date - baseline_date).dt.days / 365.25
    s["age"] = visit_values.age_at_visit.to_numpy()
    s["age"] = s.age.fillna(fallback_age).round(1)

    s = conversion(s, all_visits)
    s, fs_docs = freesurfer(s)
    s["scan_date"] = s.scan_date.dt.strftime("%Y-%m-%d")

    descriptions, levels = read_dictionary()
    columns = {
        "patno": {"Description": "PPMI participant number (PATNO).", "Source": "PATNO"},
        "visit": {"Description": "PPMI visit code of the scan (SC: screening, used as bl)."},
        "scan_date": {"Description": "Date of the T1w scan.", "Source": "IDA acquisition date"},
        "t1w_series": {"Description": "IDA series description of the T1w."},
        "field_strength": {"Description": "Field strength of the T1w.", "Units": "T"},
        "manufacturer": {"Description": "Scanner manufacturer.", "Source": "DICOM Manufacturer"},
        "scanner_model": {"Description": "Scanner model.", "Source": "DICOM ManufacturerModelName"},
    }
    for variable, column in {**PARTICIPANT_VARIABLES, **VISIT_VARIABLES}.items():
        doc = {
            "Description": descriptions[variable] + ".",
            "Source": f"Curated Data Cut {variable}",
        }
        if variable == "COHORT":
            doc["Levels"] = {name: name for name in COHORTS.values()}
        elif variable in levels:
            doc["Levels"] = levels[variable]
        columns[column] = doc
    columns["dx"]["Description"] = "Most likely primary diagnosis at the visit (PRIMDIAG code)."
    columns.update(
        {
            "years_to_conversion": {
                "Description": "Years from the scan to the first later visit with PD, DLB or MSA "
                "as the most likely diagnosis (n/a: none, or already diagnosed at the scan).",
                "Source": "Curated Data Cut PRIMDIAG",
                "Units": "years",
            },
            "conversion_dx": {
                "Description": "That diagnosis.",
                "Source": "Curated Data Cut PRIMDIAG",
                "Levels": {name: name for name in SYNUCLEINOPATHY.values()},
            },
            "dx_followup_years": {
                "Description": "Years from the scan to the last later visit with a diagnosis.",
                "Source": "Curated Data Cut PRIMDIAG",
                "Units": "years",
            },
            **fs_docs,
        }
    )
    s = s[["participant_id", "session_id", "age", "sex", "site", *columns]]
    return s, columns


def main() -> None:
    img = tables.bids_images(SOURCE, ROOT)
    smp, columns = samples()
    assert len(img) == len(smp), f"{len(img)} images, {len(smp)} sessions (one T1w each)"
    assert not smp.duplicated(["participant_id", "session_id"]).any()
    assert smp.sex.notna().all() and smp.cohort.notna().all()
    assert smp.age.between(18, 100).all(), smp.age.describe()

    first = (
        smp.sort_values("session_id").drop_duplicates("participant_id").set_index("participant_id")
    )
    strata = first.cohort + " " + first.enroll_phase.astype(str) + " " + first.site.astype(str)
    splits = tables.make_splits(strata)
    tables.write(NAME, img, smp, columns, splits, track_samples=False)
    print(tables.summary_table(smp, splits, ["cohort", "enroll_phase"]))


if __name__ == "__main__":
    main()
