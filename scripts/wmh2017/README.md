# WMH 2017

Brain MRI (3D T1 and FLAIR) of 170 subjects from three hospitals (UMC Utrecht, NUHS Singapore and VU Amsterdam) on five scanners, released for the MICCAI 2017 White Matter Hyperintensity (WMH) Segmentation Challenge. We use it for WMH segmentation on FLAIR.

- **Homepage:** <https://wmh.isi.uu.nl/>
- **Source:** DataverseNL dataset [10.34894/AECRSD](https://doi.org/10.34894/AECRSD). Files are downloaded one by one from the Dataverse API (`/api/access/datafile/<id>`, no account) with `curl` and checked against the SHA-1 that Dataverse lists for each.
- **Version:** Dataverse version 1.0 (2022-12-21), the only version as of 2026-12-21.
- **DOI:** [10.34894/AECRSD](https://doi.org/10.34894/AECRSD)
- **License:** CC BY-NC 4.0
- **Citation:** Kuijf, H. J., et al. (2019). Standardized Assessment of Automatic Segmentation of White Matter Hyperintensities and Results of the WMH Segmentation Challenge. *IEEE Transactions on Medical Imaging*, 38(11), 2556–2568. [doi:10.1109/TMI.2019.2905770](https://doi.org/10.1109/TMI.2019.2905770). Data: Kuijf, H., Biesbroek, M., de Bresser, J., Heinen, R., Chen, C., van der Flier, W., Barkhof, F., Viergever, M., Biessels, G. J. (2022). Data of the White Matter Hyperintensity (WMH) Segmentation Challenge. DataverseNL, V1. [doi:10.34894/AECRSD](https://doi.org/10.34894/AECRSD)
- **Code:** [`scripts/wmh2017/`](https://github.com/MedARC-AI/brainmarks-smri/tree/main/scripts/wmh2017) re-downloads `source/` and rebuilds `tables/`.

## Samples

One sample per subject (170), each with a FLAIR, a 3D T1 and the reference WMH segmentation. Every subject has WMH. The official split (`official_split`) is the challenge's training (60) and test (110) sets; the test set adds two scanners that are not in training. Dev/test is the official split: training is dev, test is test.

| split | participants | age | female | sites | scanner | official_split | wmh_volume | wmh_count |
|---|---|---|---|---|---|---|---|---|
| dev | 60 | n/a | n/a | 3 | GE Signa HDxt 3T 20 / Philips Achieva 3T 20 / Siemens TrioTim 3T 20 | train 60 | 17.6 ± 17.4 | 61.3 ± 32.9 |
| test | 110 | n/a | n/a | 3 | GE Signa HDxt 1.5T 10 / GE Signa HDxt 3T 30 / Philips Achieva 3T 30 / Philips Ingenuity 3T 10 / Siemens TrioTim 3T 30 | test 110 | 16.5 ± 23.6 | 63.1 ± 35.9 |
| total | 170 | n/a | n/a | 3 | GE Signa HDxt 1.5T 10 / GE Signa HDxt 3T 50 / Philips Achieva 3T 50 / Philips Ingenuity 3T 10 / Siemens TrioTim 3T 50 | test 110 / train 60 | 16.9 ± 21.6 | 62.5 ± 34.8 |

## Contents

`source/` (1,281 files, 2.4 GB): the release without the `pre/` folders.

- `readme.pdf`: the challenge website as of December 2022 (data, scanners, sequence parameters, rating criteria).
- `{training,test}/<site>[/<scanner>]/<n>/`, one folder per subject (`n` = 0–169):
  - `wmh.nii.gz`: the reference segmentation on the FLAIR grid: 0 background, 1 WMH, 2 other pathology (a rough, dilated mask that the challenge ignores).
  - `orig/FLAIR.nii.gz`: the FLAIR, axial, 3 mm slices (2D in Utrecht and Singapore; 3D in Amsterdam, resampled to 3 mm by the organizers).
  - `orig/3DT1.nii.gz`: the defaced 3D T1, ~1 mm; `orig/3DT1_mask.nii.gz`: the defacing mask.
  - `orig/T1.nii.gz`: the 3D T1 registered (elastix) and resampled onto the FLAIR grid; `orig/reg_3DT1_to_FLAIR.txt`: the elastix transform.
  - Amsterdam only: `orig/FLAIR_mask.nii.gz` and `orig/T1_mask.nii.gz`, soft (0–1) defacing masks on the FLAIR grid.

| site | scanner | folder | training | test |
|---|---|---|---|---|
| UMC Utrecht | Philips Achieva 3T | `Utrecht` | 20 | 30 |
| NUHS Singapore | Siemens TrioTim 3T | `Singapore` | 20 | 30 |
| VU Amsterdam | GE Signa HDxt 3T | `Amsterdam/GE3T` | 20 | 30 |
| VU Amsterdam | GE Signa HDxt 1.5T | `Amsterdam/GE1T5` | 0 | 10 |
| VU Amsterdam | Philips Ingenuity 3T | `Amsterdam/Philips_VU .PETMR_01.` | 0 | 10 |

- `additional_annotations/observer_{o3,o4}/training/.../result.nii.gz`: WMH segmentations of the 60 training subjects by two more observers, 0/1, on the FLAIR grid.

`tables/` (derived from `source/`):

- `images.tsv`: FLAIR, 3D T1 (T1w), the T1 on the FLAIR grid (T1w, desc `space-FLAIR`), and masks: the reference (`wmh`), the extra observers (`wmh_o3`, `wmh_o4`) and the defacing masks (`deface_3DT1`, `deface_FLAIR`, `deface_T1`).
- `samples.tsv` + `samples.json`: site, scanner, official split, and the WMH volume (ml) and count (26-connected components) of label 1, and the label 2 volume. No age or sex in the release.
- `splits.tsv`: dev or test per participant.

## Excluded

- The `pre/` folders (6.4 GB): bias-field corrected (SPM12) float copies of `3DT1`, `FLAIR` and `T1`.

## Notes

- The images are defaced, not skull-stripped.
- `readme.pdf` still lists the original challenge terms (no redistribution, use only for the challenge). The 2022 Dataverse release replaces them with CC BY-NC 4.0.
- The test segmentations were released with the data in 2022; the first challenge rounds kept them hidden.
- One scanner folder name has a space and a trailing dot (`Philips_VU .PETMR_01.`), as released.
- The segmentations are stored as float32 with integer values.
