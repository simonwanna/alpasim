#!/usr/bin/env bash
# Source from launchers. The checkout can live anywhere; environments stay put.
EXP_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
if [[ -f "$EXP_ROOT/.local/paths.env" ]]; then
    source "$EXP_ROOT/.local/paths.env"
fi
: "${PROJECT_ROOT:?Set PROJECT_ROOT to the existing project storage root, or use .local/paths.env}"
[[ "$PROJECT_ROOT" = /* && -d "$PROJECT_ROOT" ]] || { echo 'PROJECT_ROOT must be an existing absolute directory' >&2; return 2; }
RUN_USER=$(id -un)
APPS_ROOT=${APPS_ROOT:-$PROJECT_ROOT/apps}
ASSETS_ROOT=${ASSETS_ROOT:-$PROJECT_ROOT/shared}
OUTPUT_ROOT=${OUTPUT_ROOT:-$PROJECT_ROOT/outputs}
CONTAINER_IMAGE=${CONTAINER_IMAGE:-$APPS_ROOT/pytorch-arm64.sif}
OMNIRE_APP=${OMNIRE_APP:-$APPS_ROOT/omnire}
PANDASET_DIR=${PANDASET_DIR:-$ASSETS_ROOT/data/pandaset}
for path in "$EXP_ROOT" "$PROJECT_ROOT" "$APPS_ROOT" "$ASSETS_ROOT" "$OUTPUT_ROOT" "$CONTAINER_IMAGE" "$OMNIRE_APP" "$PANDASET_DIR"; do
    [[ "$path" = /* && "$path" != *:* && "$path" != *,* && "$path" != *$'\n'* ]] || { echo 'Paths must be absolute and cannot contain colon, comma or newline (container bind syntax)' >&2; return 2; }
done
for name in OMNIRE_SCENE OMNIRE_CHECKPOINT; do
    path=${!name:-}
    if [[ -n "$path" ]]; then
        [[ "$path" = /* && "$path" != *:* && "$path" != *,* && "$path" != *$'\n'* ]] || { echo "$name must be an absolute path without container bind delimiters" >&2; return 2; }
    fi
done
new_output() {
    local app_name=$1 label=$2 stamp
    [[ "$app_name" =~ ^[a-z0-9-]+$ ]] || return 2
    stamp=$(date +%F/%H-%M-%S%z)
    out="$OUTPUT_ROOT/$app_name/$stamp"
    mkdir -p -- "$(dirname -- "$out")"
    mkdir -m 2770 -- "$out" || return
    printf '%s\n' "$label" > "$out/label.txt"
    git -C "$EXP_ROOT" rev-parse HEAD > "$out/parent-revision.txt" 2>/dev/null || true
}
