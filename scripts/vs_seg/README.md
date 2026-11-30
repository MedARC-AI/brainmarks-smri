# Vestibular-Schwannoma-SEG: vestibular schwannoma

Gamma Knife radiosurgery planning MRI of 242 consecutive patients with a single sporadic vestibular schwannoma, treated 2012–2018 at one center (Queen Square Radiosurgery Centre, London, per the paper), on 1.5 T Siemens Avanto (231 of the 235 we use; 4 on 3 T Siemens). We use the contrast T1 for vestibular schwannoma segmentation.

- **Homepage:** <https://www.cancerimagingarchive.net/collection/vestibular-schwannoma-seg/>
- **Source:** TCIA collection [Vestibular-Schwannoma-SEG](https://www.cancerimagingarchive.net/collection/vestibular-schwannoma-seg/), DICOM only. We download single series over the public NBIA REST API (`getImage?SeriesInstanceUID=`, no account): each patient's contrast T1 and the RTSTRUCT drawn on it, picked with the collection's directory mapping CSV. [`convert.py`](convert.py) converts the T1 to NIfTI with dcm2niix and fills the RTSTRUCT's tumor contours on the T1 grid; the DICOM is then deleted.
- **Version:** collection version 2 (2021-03-17).
- **DOI:** [10.7937/TCIA.9YTJ-5Q73](https://doi.org/10.7937/TCIA.9YTJ-5Q73)
- **License:** CC BY 4.0. Use must follow the [TCIA Data Usage Policy](https://www.cancerimagingarchive.net/data-usage-policies-and-restrictions/), and the dataset must be cited.
- **Citation:** Shapey, J., Kujawa, A., Dorent, R., Wang, G., Bisdas, S., Dimitriadis, A., Grishchuk, D., Paddick, I., Kitchen, N., Bradford, R., Saeed, S., Ourselin, S., Vercauteren, T. (2021). Segmentation of Vestibular Schwannoma from Magnetic Resonance Imaging: An Open Annotated Dataset and Baseline Algorithm (Version 2) [dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/TCIA.9YTJ-5Q73. Paper: Shapey, J., et al. (2021). Segmentation of vestibular schwannoma from MRI, an open annotated dataset and baseline algorithm. *Scientific Data*, 8, 286. https://doi.org/10.1038/s41597-021-01064-w
- **Code:** [`scripts/vs_seg/`](https://github.com/MedARC-AI/brainmarks-smri/tree/main/scripts/vs_seg) downloads and converts `source/` and builds `tables/`, `derivatives/` and `shards/`.

## Samples

One sample per patient (235), each with a contrast T1 and a tumor mask. Dev/test is 50/50 by participant, stratified by tumor volume tertile; there is no official split.

| split | participants | age | female | vs_tumor_volume |
|---|---|---|---|---|
| dev | 118 | 55.5 ± 12.7 | 60% | 2.2 ± 2.0 |
| test | 117 | 55.5 ± 12.7 | 62% | 2.3 ± 2.2 |
| total | 235 | 55.5 ± 12.7 | 61% | 2.3 ± 2.1 |

## Contents

`source/` (706 files, 8.9 GB):

- `DirectoryNamesMappingModality.csv`: the collection's series list (patient, study, series UID and kind: T1/T2 image, RTSTRUCT, RTPLAN, RTDOSE).
- `VS-SEG-<n>/VS-SEG-<n>_T1c.nii.gz` + `.json`: the contrast T1 (3D, 512 × 512 × 120 at 0.41 × 0.41 × 1.5 mm, or 512 × 512 × 160 at 1 mm slices in 17) and its dcm2niix sidecar, with age and sex.
- `VS-SEG-<n>/VS-SEG-<n>_tumor.nii.gz`: the tumor mask on the T1 grid, 0/1.

`tables/` (derived from `source/`):

- `images.tsv`: the contrast T1 and the tumor mask (modality `mask`, desc `tumor`).
- `samples.tsv` + `samples.json`: age and sex (from the T1 sidecars) and the tumor volume (ml). `site` is n/a (one center).
- `splits.tsv`: dev or test per participant.

## Excluded

- 7 patients (VS-SEG-095, -111, -117, -135, -154, -188, -199): their T1 series are in the mapping CSV but no longer served by NBIA.
- The T2 images (3D CISS or TSE) and the RTSTRUCT drawn on them, and the RTPLAN and RTDOSE series: no task uses them.
- The other RTSTRUCT structures: the cochlea, the skull, a meningioma (VS-SEG-174) and the tumor volumes from follow-up scans (`Vol 2y`, `Vol2016`, ...).
- The JSON contours and registration matrices from the collection page: the JSON has the original contour lines, not aligned with the T1 slices; the RTSTRUCT has the planning software's (Leksell GammaPlan) interpolation of them onto the T1 slices, which we fill.

## Notes

- The tumor structure is `TV` or `AN` in most RTSTRUCTs, with a few variants (`tv`, `an`, `Rt AN`, `tumour`, `TvT1`), and `Men` in VS-SEG-063 and -073, where it is the only tumor structure. crossMoDA 2022 re-released 105 of these patients with tumor labels: for the 102 matched by image, its tumor labels agree with our masks (Dice ≥ 0.99, most identical), including 063 and 073.
- The tumor sits in the internal auditory canal and the cerebellopontine angle, partly outside SynthStrip's brain mask: 31% of tumor voxels on average, all of it in 7 patients, and up to 9.4 mm from the mask. So the dataset widens the brain mask by 10 mm within the head (`brain_mask_margin` in `datasets.py`). The derivatives keep the plain SynthStrip mask, so the MNI registration and its QC are unchanged.
