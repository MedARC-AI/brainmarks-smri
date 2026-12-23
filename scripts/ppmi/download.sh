#!/usr/bin/env bash
# Build datasets/ppmi/source/ from your own PPMI download (LONI IDA). See README.md.
# Not redistributable: apply for PPMI access, then download from IDA
#   - the DICOM series listed in selected_images.tsv (image IDs), as zips, into one folder;
#   - Study Data: the Curated Data Cut (PPMI_Curated_Data_Cut_Public_20261130.xlsx) and, from
#     the full tabular download, FS7_ASEG_VOL, FS7_APARC_CTH, FS7_APARC_SA and MRIQC (22Dec2026),
#     all into one folder;
# and run
#   PPMI_ZIPS=<folder of zips> PPMI_STUDY=<folder of study files> bash scripts/ppmi/download.sh
set -euo pipefail
source "$(dirname "$0")/../lib.sh"

NAME=ppmi
OUT=$DATA_ROOT/$NAME

[[ -d "${PPMI_ZIPS:-}" ]] || die "set PPMI_ZIPS to the folder of IDA image zips"
[[ -d "${PPMI_STUDY:-}" ]] || die "set PPMI_STUDY to the folder of PPMI study files"
mkdir -p "$OUT/source/study" "$OUT/tables"
# Study files as downloaded from IDA on 2026-12-22 and 2026-12-23.
while read -r sha file; do
    path=$(find "$PPMI_STUDY" -name "$file" -print -quit)
    [[ -n "$path" ]] || die "$file not found under PPMI_STUDY"
    echo "$sha  $path" | sha256sum -c --quiet || die "$file: checksum mismatch"
    cp "$path" "$OUT/source/study/$file"
done << 'EOF'
39c8ca14f09999628e284f3035c4fd822705c7b1c542f9b7fdc05927875d64c6 PPMI_Curated_Data_Cut_Public_20261130.xlsx
f09ee47423344fd8057763e16a713a858eaa33eb08a7ac5ec48252d764ba8dce FS7_ASEG_VOL_22Dec2026.csv.gz
45d2799b4f3c46d3c07ffcf243b93f138387d623c32b71e38b73e48ee1f70f26 FS7_APARC_CTH_22Dec2026.csv.gz
755c072a52cb3face042feac7443d6830fd8da613c95cc9c36a9bf35b9f99b94 FS7_APARC_SA_22Dec2026.csv.gz
db3fe4418e3a9470b0aa4e368e67a14db1ad892e27f12d6e9499986f6aff39f0 MRIQC_22Dec2026.csv.gz
EOF
# The images: one baseline T1w per participant, chosen by select_images.py.
cp "$(dirname "$0")/tables/selected_images.tsv" "$OUT/tables/"
uv run -q --project "$REPO" --inexact python "$(dirname "$0")/convert.py" \
    "$PPMI_ZIPS" "$OUT/tables/selected_images.tsv" "$OUT/source" --jobs "${JOBS:-8}"
write_manifest "$NAME"
