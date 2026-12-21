# ISLES 2022

The public training set of the Ischemic Stroke Lesion Segmentation challenge 2022: clinical MRI of 250 patients with acute to subacute ischemic stroke, from two stroke centers (TU Munich and Bern). We use the DWI (b1000) for acute ischemic lesion segmentation.

- **Homepage:** <https://isles22.grand-challenge.org/>
- **Source:** Zenodo record [7960856](https://zenodo.org/records/7960856): one zip of the BIDS release (`ISLES-2022.zip`, 1.7 GB) and `center_ids.xlsx`. Downloaded with `curl` and checked against the record's MD5. The zip is the same file as in the earlier open version 2.3 (record 7153326). Versions 1.0 to 2.2 are restricted.
- **Version:** Zenodo version 2.3.1 (zip sha256 `f374895e…7ad45d6b`).
- **DOI:** [10.5281/zenodo.7960856](https://doi.org/10.5281/zenodo.7960856)
- **License:** CC BY 4.0, with the terms of use in the release's `LICENSE` file (no redistribution without the written agreement of the ISLES'22 team).
- **Citation:** Hernandez Petzsche, M. R., de la Rosa, E., Hanning, U., et al. (2022). ISLES 2022: A multi-center magnetic resonance imaging stroke lesion segmentation dataset. *Scientific Data*, 9, 762. [doi:10.1038/s41597-022-01875-5](https://doi.org/10.1038/s41597-022-01875-5). The Zenodo record also asks for: de la Rosa, E., et al. (2025). DeepISLES: a clinically validated ischemic stroke segmentation model from the ISLES'22 challenge. *Nature Communications*, 16, 7357.
- **Code:** [`scripts/isles22/`](https://github.com/MedARC-AI/brainmarks-smri/tree/main/scripts/isles22) re-downloads `source/` and rebuilds `tables/`.

## Samples

One sample per case (250), each with DWI, ADC, FLAIR and a lesion mask. The 150 challenge test cases are not public, so there is no official split. Dev/test is 50/50 by participant, stratified by center × lesion volume tertile.

| split | participants | age | female | sites | lesion_volume |
|---|---|---|---|---|---|
| dev | 125 | 70.5 ± 13.9 | 51% | 2 | 19.4 ± 30.6 |
| test | 125 | 74.2 ± 11.9 | 60% | 2 | 27.4 ± 58.9 |
| total | 250 | 72.3 ± 13.0 | 56% | 2 | 23.4 ± 47.0 |

## Contents

`source/`: the release without the snapshot PNGs (1437 files, 1.7 GB):

- `sub-strokecase<nnnn>/ses-0001/dwi/`: DWI (b1000, `_dwi`) and ADC (`_adc`) on the same grid (615 MB).
- `sub-strokecase<nnnn>/ses-0001/anat/`: FLAIR (1.1 GB), on its own grid.
- JSON sidecars with DICOM header fields for 144 cases (center 1 only).
- `derivatives/sub-*/ses-0001/*_msk.nii.gz`: the expert lesion masks, on the DWI/ADC grid.
- `participants.tsv` (sex, age, weight), `center_ids.xlsx` (center 1 or 2 per case), `dataset_description.json`, `README`, `LICENSE`.

`tables/` (derived from `source/`):

- `images.tsv`: DWI, ADC, FLAIR, and the lesion mask (modality `mask`, desc `lesion`).
- `samples.tsv` + `samples.json`: lesion volume (ml), center (`site`), age, sex, weight, and the scanner model from the DWI sidecars.
- `splits.tsv`: dev or test per participant.

## Excluded

- `derivatives/*/*_snp.png`: 250 lesion overlay snapshots (58 MB), for viewing only.
- Two macOS `.DS_Store` files.

## Notes

- All images are skull-stripped and in native space. The organizers stripped FLAIR with HD-BET and applied the mask to DWI and ADC after a FLAIR-to-DWI registration. The background is zero, except in the DWI of `sub-strokecase0046`, where it is a constant −0.001 from the int16 scaling.
- Center 1 (198 cases; 3T Philips Achieva/Ingenia, Siemens Verio): DWI resliced by the organizers to 2 × 2 mm in-plane, mostly 2 mm slices; FLAIR mostly 3D (152 of 198). Center 2 (52 cases): DWI with 4.8 mm slices and 2D FLAIR with 4.8–9.6 mm slices. Center 3 (Hamburg) is only in the hidden test set.
- 47 masks are int16 with a scale factor, so the lesion value reads as 0.9999999998, not 1. Treat any value > 0 as lesion. 22 masks are float, the rest uint16.
- 3 masks are empty (`sub-strokecase0150`, `-0151`, `-0170`).
- `participants.tsv` has sex and weight for the 144 center 1 cases with sidecars. Of those, 19 have no age. The other 106 rows are all n/a.
- The release `README` says three centers, but the public cases come from two (paper and `center_ids.xlsx`).
