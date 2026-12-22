#!/usr/bin/env bash
# Download the WMH Segmentation Challenge data (DataverseNL doi:10.34894/AECRSD, version 1.0) into
# datasets/wmh2017/. Files come one by one from the Dataverse API, checked against its SHA-1.
# See README.md.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"

NAME=wmh2017
OUT=$DATA_ROOT/$NAME
API=https://dataverse.nl/api
DOI=doi:10.34894/AECRSD

check_budget $((3 * 10**9))
mkdir -p "$OUT/source"

# get_file "<file id> <sha1> <path>": skips files that are already there.
get_file() {
    local id sha1 path file
    read -r id sha1 path <<< "$1"
    file=$OUT/source/$path
    [[ -e $file ]] && return
    mkdir -p "$(dirname "$file")"
    curl -fsSL --retry 5 -o "$file.part" "$API/access/datafile/$id"
    echo "$sha1  $file.part" | sha1sum -c --quiet || die "$path: SHA-1 mismatch"
    mv "$file.part" "$file"
}
export -f get_file die
export OUT API

# Every file of version 1.0 except the bias-corrected copies in the pre/ folders.
curl -fsS --retry 5 "$API/datasets/:persistentId/versions/1.0/files?persistentId=$DOI" |
    jq -r '.data[] | select(.directoryLabel // "" | endswith("/pre") | not)
        | "\(.dataFile.id) \(.dataFile.checksum.value) \(.directoryLabel // ".")/\(.label)"' |
    xargs -d '\n' -P 8 -n 1 bash -c 'get_file "$1"' _
write_manifest "$NAME"
