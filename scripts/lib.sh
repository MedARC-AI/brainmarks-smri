# Shared helpers for the dataset download scripts. Source from scripts/<name>/download.sh.

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
DATA_ROOT=${BRAINMARKS_SMRI_DATA:-$REPO/datasets}

die() { echo "error: $*" >&2; exit 1; }

# check_budget <bytes>: refuse to download unless the volume keeps 200 GB free afterwards.
check_budget() {
    local need=$1 avail
    avail=$(df -B1 --output=avail "$DATA_ROOT" | tail -1)
    (( avail - need >= 200 * 10**9 )) || die "budget: less than 200 GB would be left free"
}

# write_manifest <name>: sha256 of every file under datasets/<name>/source/, written to
# datasets/<name>/tables/source.sha256 (check with `cd datasets/<name> && sha256sum -c tables/source.sha256`)
# and copied to scripts/<name>/tables/ so it's tracked in git. A `git diff` there flags any
# change in what a download produces.
write_manifest() {
    local dir=$DATA_ROOT/$1
    mkdir -p "$dir/tables" "$REPO/scripts/$1/tables"
    (cd "$dir" && find source -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum) > "$dir/tables/source.sha256"
    cp "$dir/tables/source.sha256" "$REPO/scripts/$1/tables/source.sha256"
}
