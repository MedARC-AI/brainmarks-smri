# SRPBS Open

SRPBS Multi-disorder MRI Dataset (unrestricted): 1,410 adults scanned at 11 sites in Japan (3T), healthy controls and patients with schizophrenia spectrum disorder, major depression, autism, bipolar disorder, chronic pain and others. Each has a face-masked T1w and a resting-state fMRI. We use the T1w scans for schizophrenia vs control and depression vs control classification.

- **Homepage:** <https://bicr-resource.atr.jp/srpbsopen/>
- **Source:** one archive, `SRPBS_OPEN.tar.gz` (80,929,129,859 bytes), from the DecNef Project Brain Data Repository (ATR) after a free registration, or from Synapse ([syn25522859](https://www.synapse.org/#!Synapse:syn25522859), any Synapse account) with the `synapse` client. Both serve the same file. We extract only the T1w images and the metadata, and gzip the images (`gzip -n`).
- **Version:** Synapse syn25522859 version 4 (2022-08-10; the ATR page lists a TSV update on 2022-04-22). MD5 `3b5b3746c3a68e8cd86870288dab9a94`, as published on both sites.
- **DOI:** [10.7303/syn22317081](https://doi.org/10.7303/syn22317081) (Synapse); [10.1038/s41597-021-01004-8](https://doi.org/10.1038/s41597-021-01004-8) (paper)
- **License:** DecNef Project Brain Data Repository terms of use: no commercial use, no copying or redistribution. Each user must register.
- **Citation:** Tanaka, S. C., Yamashita, A., Yahata, N., et al. (2021). A multi-site, multi-disorder resting-state magnetic resonance image database. *Scientific Data*, 8, 227. Publications must also acknowledge the repository: "Data used in the preparation of this work were obtained from the DecNef Project Brain Data Repository (https://bicr-resource.atr.jp/srpbsopen/) gathered by a consortium as part of the Japanese Strategic Research Program for the Promotion of Brain Science (SRPBS) supported by the Japanese Advanced Research and Development Programs for Medical Innovation (AMED)."
- **Code:** [`scripts/srpbs/`](https://github.com/MedARC-AI/brainmarks-smri/tree/main/scripts/srpbs) re-downloads `source/` and rebuilds `tables/`.

## Samples

One sample per participant (1,410), each with one T1w. There is no official split. Dev/test is 50/50 by participant, stratified by diagnosis and site.

| split | participants | age | female | sites | diagnosis |
|---|---|---|---|---|---|
| dev | 704 | 38.3 ± 13.6 | 41% | 11 | ASD 62 / BIPOLAR 21 / CONTROL 397 / DYSTHYMIA 2 / MDD 126 / OTHER 11 / PAIN 12 / SCHZ 73 |
| test | 706 | 38.5 ± 13.6 | 44% | 11 | ASD 63 / BIPOLAR 20 / CONTROL 394 / DYSTHYMIA 2 / MDD 129 / OTHER 12 / PAIN 12 / SCHZ 74 |
| total | 1410 | 38.4 ± 13.6 | 43% | 11 | ASD 125 / BIPOLAR 41 / CONTROL 791 / DYSTHYMIA 4 / MDD 255 / OTHER 23 / PAIN 24 / SCHZ 147 |

| site   |   ASD |   BIPOLAR |   CONTROL |   DYSTHYMIA |   MDD |   OTHER |   PAIN |   SCHZ |   All |
|:-------|------:|----------:|----------:|------------:|------:|--------:|-------:|-------:|------:|
| ATT    |     0 |         0 |        13 |           0 |     0 |       0 |      0 |      0 |    13 |
| ATV    |     0 |         0 |        39 |           0 |     0 |       0 |      0 |      0 |    39 |
| CIN    |     0 |         0 |        39 |           0 |     0 |       0 |     24 |      0 |    63 |
| COI    |     0 |         0 |       124 |           0 |    71 |       0 |      0 |      0 |   195 |
| HKH    |     0 |         0 |        29 |           0 |    33 |       0 |      0 |      0 |    62 |
| HRC    |     0 |         0 |        49 |           0 |    16 |       0 |      0 |      0 |    65 |
| HUH    |     0 |         0 |        67 |           0 |    57 |       0 |      0 |      0 |   124 |
| KTT    |     0 |         0 |        75 |           0 |     0 |       0 |      0 |     47 |   122 |
| KUT    |     0 |         0 |       159 |           0 |    16 |       0 |      0 |     45 |   220 |
| SWA    |   115 |         0 |       101 |           0 |     0 |       0 |      0 |     19 |   235 |
| UTO    |    10 |        41 |        96 |           4 |    62 |      23 |      0 |     36 |   272 |
| All    |   125 |        41 |       791 |           4 |   255 |      23 |     24 |    147 |  1410 |

## Contents

`source/SRPBS_OPEN/`: the release without the fMRI (1,425 files, 17 GB):

- `data/sub-<NNNN>/t1/defaced_mprage.nii.gz`: face-masked T1w (uncompressed `.nii` in the release).
- `participants.tsv`: site, scanner protocol, age, sex, handedness, diagnosis and clinical rating scales.
- `sup*.tsv`: extra clinical scales for each site.
- `MRI_protocols_T1w.tsv`, `MRI_protocols_rsMRI.tsv`: scanner parameters per protocol.
- `group_T1w.tsv`, `group_bold.tsv`: MRIQC metrics. `deface_QC.tsv`: face-masking quality ratings.
- `README.txt`.

`tables/` (derived from `source/`):

- `images.tsv`: T1w.
- `samples.tsv` + `samples.json`: diagnosis (target), age, sex, site, handedness, scanner protocol and T1w image grid (`t1_shape`). The clinical scales are not merged.
- `splits.tsv`: dev or test per participant.

## Excluded

- `data/sub-*/rsfmri/`: resting-state fMRI, one file per volume.
- `data/sub-*/fmap/`: field maps (some participants).

## Notes

- Diagnoses are made per site (DSM-IV-TR or DSM-5). `SCHZ` is schizophrenia spectrum disorder. Sites differ in which disorders they recruited, so diagnosis and site are confounded: SWA has all but 10 of the ASD patients, and UTO all bipolar, dysthymia and other patients.
- The paper rated the face-masking of 1,344 scans as successful, 60 as normal and 6 as doubtful (part of the brain missing or part of the face left).
- The T1w image grid differs within some sites, and with diagnosis: at COI, HKH and HUH, most full field-of-view scans are depression patients (COI 7 of 7 off the main grid, HKH 24 of 24 on 224 × 320 × 320, HUH 36 of 60 on 256 × 256 × 180), while the other scans are cropped to variable shapes.
- `hand` uses codes 1 (right) and 2 (left) per `README.txt`, plus an undefined code 0 (61 participants), kept as `0`; 8 are missing.
- This is the subset of the restricted SRPBS Multi-disorder MRI Dataset (1,627 participants) who consented to public sharing.
