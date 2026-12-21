#!/usr/bin/env bash
# Download ISLES 2022 (Zenodo 10.5281/zenodo.7960856, version 2.3.1) into datasets/isles22/.
# See README.md.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"

NAME=isles22
OUT=$DATA_ROOT/$NAME
RECORD=https://zenodo.org/api/records/7960856/files
ZIP_SHA256=f374895e383f725ddd280db41ef36ed975277c33de0e587a631ca7ea7ad45d6b
CENTERS_MD5=173438275ea63e1df62793940feaa638

check_budget $((4 * 10**9))
if [[ ! -d "$OUT/source" ]]; then
    mkdir -p "$OUT/archive"
    zip=$OUT/archive/ISLES-2022.zip
    if ! echo "$ZIP_SHA256  $zip" | sha256sum -c --quiet 2> /dev/null; then
        curl -fL -C - --retry 5 -sS -o "$zip" "$RECORD/ISLES-2022.zip/content"
        echo "$ZIP_SHA256  $zip" | sha256sum -c --quiet || die "ISLES-2022.zip: checksum mismatch"
    fi
    rm -rf "$OUT/.tmp-source"
    # Everything except the lesion snapshot PNGs (derivatives/*_snp.png) and macOS .DS_Store files.
    unzip -q "$zip" -d "$OUT/.tmp-source" -x '*_snp.png' '*.DS_Store'
    mv "$OUT/.tmp-source/ISLES-2022" "$OUT/source"
    rm -r "$OUT/.tmp-source" "$OUT/archive"
fi
# The center of each case, added in version 2.3.1.
centers=$OUT/source/center_ids.xlsx
if [[ ! -f $centers ]]; then
    curl -fL --retry 5 -sS -o "$centers.part" "$RECORD/center_ids.xlsx/content"
    echo "$CENTERS_MD5  $centers.part" | md5sum -c --quiet || die "center_ids.xlsx: checksum mismatch"
    mv "$centers.part" "$centers"
fi
write_manifest "$NAME"
