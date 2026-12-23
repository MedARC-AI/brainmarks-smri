# PPMI

Parkinson's Progression Markers Initiative: a longitudinal study of people with early Parkinson's disease (PD), healthy controls, and people at risk (prodromal: hyposmia, REM sleep behavior disorder, LRRK2/GBA carriers), at about 50 sites, from 2010 (phase 1) and 2020 (phase 2). We use the baseline 3 T T1w MRI, with cohort, diagnosis and later conversion, DaTscan SPECT, clinical scales, CSF and plasma markers, and PPMI's FreeSurfer 7 and MRIQC outputs as targets.

- **Homepage:** <https://www.ppmi-info.org/>
- **Source:** LONI Image and Data Archive (IDA, <https://ida.loni.usc.edu/>), after an approved PPMI data access application. The images in `tables/selected_images.tsv` are searched by image ID, added to a collection and downloaded as DICOM zips of "Original" series ("Advanced Download"), then converted to NIfTI with `dcm2niix` v1.0.20260724 (`-z y -b y -ba y`). Study data: the Curated Data Cut and four tables of the full tabular download (FS7_ASEG_VOL, FS7_APARC_CTH, FS7_APARC_SA, MRIQC).
- **Version:** Curated Data Cut 20261130; tabular files dated 22Dec2026. The images are pinned by their LONI image IDs, listed in `tables/selected_images.tsv`, chosen from all 8,564 3D T1w images on IDA (2026-12-22).
- **DOI:** none.
- **License:** PPMI Data Use Agreement: research use only, no redistribution, and the PPMI acknowledgement and publication policy apply.
- **Citation:** Marek, K., Chowdhury, S., Siderowf, A., et al. (2018). The Parkinson's progression markers initiative (PPMI) – establishing a PD biomarker cohort. *Annals of Clinical and Translational Neurology*, 5(12), 1460-1477. Publications must also include the PPMI acknowledgement from the data use agreement.
- **Code:** [`scripts/ppmi/`](https://github.com/MedARC-AI/brainmarks-smri/tree/main/scripts/ppmi) chooses the images, converts them and builds `tables/`.

## Samples

One sample per participant: the baseline visit (bl), or the screening visit when baseline has no scan (51). Participants missing from the Curated Data Cut are left out. There is no official split. Dev/test is 50/50 by participant, stratified by cohort, enrollment phase and site.

| split | participants | age | female | sites | cohort | enroll_phase |
|---|---|---|---|---|---|---|
| dev | 1749 | 65.4 ± 8.5 | 48% | 53 | HC 114 / PD 527 / Prodromal 1086 / SWEDD 22 | 1 362 / 2 1387 |
| test | 1744 | 66.1 ± 8.0 | 45% | 53 | HC 112 / PD 534 / Prodromal 1076 / SWEDD 22 | 1 359 / 2 1385 |
| total | 3493 | 65.8 ± 8.2 | 46% | 53 | HC 226 / PD 1061 / Prodromal 2162 / SWEDD 44 | 1 721 / 2 2772 |

## Contents

`source/` (39 GB):

- `sub-<PATNO>/ses-bl/anat/`: one T1w per participant with its `dcm2niix` JSON sidecar (3,493 images; Siemens 2,587, GE 594, Philips 312).
- `image_dates.tsv`: the acquisition date of each image.
- `study/`: the Curated Data Cut (with its data dictionary) and the four tabular files.

`tables/` (derived from `source/`):

- `selected_images.tsv`: the LONI image ID, visit code, series description, field strength and manufacturer of every image (input to the download, not derived).
- `images.tsv`: one T1w per participant.
- `samples.tsv` + `samples.json`: demographics, cohort and subgroup, site, enrollment phase, diagnosis and years to conversion (PD, DLB or MSA), MDS-UPDRS, Hoehn and Yahr, MoCA and other cognitive tests, smell test (UPSIT), sleep and autonomic scales, CSF α-synuclein SAA and other CSF and blood markers, APOE and polygenic scores, DaTscan binding ratios, and FreeSurfer 7 and MRIQC measures. Values come from the Curated Data Cut row of the baseline visit, with its codes.
- `splits.tsv`: dev or test per participant.

## Image choice

Per participant, we keep 3 T series only and drop series tagged 2D, reformats (`_MPR_COR`, `_MPR_TRA`) and series covering under 140 mm. Then we prefer the baseline visit over screening, distortion-corrected series (no `_ND`), the later acquisition (a rescan or repeat), and the lowest image ID, in that order.

## Excluded

- Follow-up visits: no task uses them.
- 1.5 T and 0.7 T scans (about 480 participants, almost all phase 1) and the few series without a field strength in their header.
- Neuromelanin (2D GRE-MT): a thin oblique slab (16 slices of 1.5 mm through the midbrain, 3-5 repeats), not a whole-brain image, and phase 2 only.
- FLAIR: 2D axial with 5-7 mm slices in phase 1 and 3D in phase 2, so the protocol tracks the phase; no task uses it.
- DTI, resting-state fMRI and other series, DaTscan and PET images.
- A few participants whose only usable T1w fails to convert (two volumes stacked, the same image stored twice, or an extra b-value file).

## Notes

- Phase 1 used site protocols (including some 2 mm axial SPGR at 3 T); phase 2 uses a harmonized 3D T1w protocol.
- Some DICOM exports rewrote SeriesTime, so image choice uses AcquisitionTime.
- PPMI's FreeSurfer and MRIQC outputs come from a baseline T1w that is not always the series chosen here.
- `dcm2niix` output depends on its version: `source.sha256` matches only with v1.0.20260724.
