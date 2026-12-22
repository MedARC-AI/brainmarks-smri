#!/usr/bin/env bash
# Build SRPBS Open (SRPBS_OPEN.tar.gz, Synapse syn25522859 version 4, 2022-08-10) in
# datasets/srpbs/. See README.md. Not redistributable: register yourself, then either
# - download SRPBS_OPEN.tar.gz from the ATR site in a browser, put it in datasets/srpbs/download/
#   (or set SRPBS_ARCHIVE=<path>) and run this script, or
# - run SYNAPSE_AUTH_TOKEN=<token> bash scripts/srpbs/download.sh to fetch it from Synapse.
set -euo pipefail
source "$(dirname "$0")/../lib.sh"

NAME=srpbs
OUT=$DATA_ROOT/$NAME
ARCHIVE=${SRPBS_ARCHIVE:-$OUT/download/SRPBS_OPEN.tar.gz}
# Published on the ATR download page and on Synapse (version 4): both serve the same file.
MD5=3b5b3746c3a68e8cd86870288dab9a94

if [[ ! -d "$OUT/source" ]]; then
    if [[ ! -f "$ARCHIVE" ]]; then
        [[ -n "${SYNAPSE_AUTH_TOKEN:-}" ]] ||
            die "put SRPBS_OPEN.tar.gz in $OUT/download/, or set SRPBS_ARCHIVE or SYNAPSE_AUTH_TOKEN"
        check_budget $((81 * 10**9 + 80 * 10**9))
        mkdir -p "$(dirname "$ARCHIVE")"
        uvx --from synapseclient==4.15.0 synapse get syn25522859 --version 4 \
            --downloadLocation "$(dirname "$ARCHIVE")" --manifest suppress
    fi
    echo "$MD5  $ARCHIVE" | md5sum -c --quiet || die "$ARCHIVE: checksum mismatch"
    check_budget $((80 * 10**9))
    # Structural only: the resting-state fMRI (rsfmri/) and field maps (fmap/) are not extracted.
    rm -rf "$OUT/.tmp-source"
    mkdir -p "$OUT/.tmp-source"
    tar -xzf "$ARCHIVE" -C "$OUT/.tmp-source" --exclude='*/rsfmri' --exclude='*/fmap'
    # The T1w images are uncompressed .nii; gzip them (no name or time in the header, so the
    # output is reproducible).
    find "$OUT/.tmp-source" -name '*.nii' -print0 | xargs -0 -P "$(nproc)" -n 16 gzip -n
    mv "$OUT/.tmp-source" "$OUT/source"
    rm "$ARCHIVE"
fi
write_manifest "$NAME"
