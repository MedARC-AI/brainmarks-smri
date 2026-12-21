#!/usr/bin/env bash
# Download Vestibular-Schwannoma-SEG (TCIA, Version 2, 2021/03/17) into datasets/vs_seg/: from
# NBIA (public, no account), only each patient's contrast T1 series and the RTSTRUCT drawn on it,
# converted to NIfTI with scripts/vs_seg/convert.py. The DICOM is deleted after conversion. See
# README.md.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"

NAME=vs_seg
OUT=$DATA_ROOT/$NAME
URL=https://www.cancerimagingarchive.net/wp-content/uploads
API=https://services.cancerimagingarchive.net/nbia-api/services/v1
MAPPING=$OUT/source/DirectoryNamesMappingModality.csv

check_budget $((16 * 10**9))

mkdir -p "$OUT/source" "$OUT/dicom"
[[ -e $MAPPING ]] || curl -fsSL --retry 3 -o "$MAPPING" "$URL/DirectoryNamesMappingModality.csv"

# The T1 image and T1 RTSTRUCT series of the mapping that NBIA still serves (7 patients' T1 series
# are no longer in the collection).
curl -fsSL --retry 3 "$API/getSeries?Collection=Vestibular-Schwannoma-SEG" |
    jq -r '.[].SeriesInstanceUID' | sort > "$OUT/dicom/served.txt"
tr -d "\r" < "$MAPPING" | awk -F, '$3 == "T1 image" || $3 == "T1 RTSTRUCT" { split($2, p, "/"); print p[3] }' |
    sort | comm -12 - "$OUT/dicom/served.txt" > "$OUT/dicom/series.txt"
[[ -s $OUT/dicom/series.txt ]] || die "no series selected"
echo "$(wc -l < "$OUT/dicom/series.txt") series to download"

# One zip per series; complete zips are skipped on a re-run.
get_series() {
    local zip=$OUT/dicom/$1.zip
    [[ -e $zip ]] && return
    curl -fsSL --retry 5 -o "$zip.part" "$API/getImage?SeriesInstanceUID=$1" && mv "$zip.part" "$zip"
}
export -f get_series
export OUT API
xargs -P 8 -I{} bash -c 'get_series {}' < "$OUT/dicom/series.txt"

uv run --project "$REPO" --inexact python "$REPO/scripts/vs_seg/convert.py" \
    "$OUT/dicom" "$MAPPING" "$OUT/source"
rm -r "$OUT/dicom"
write_manifest "$NAME"
