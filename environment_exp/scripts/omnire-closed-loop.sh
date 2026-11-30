#!/usr/bin/env bash
# Native AlpaSim closed loop with the OmniRe renderer and Alpamayo 2, inside an
# existing GPU allocation. Existing environments, checkpoints and the saved
# OmniRe reconstruction only: no installs, downloads or training.
# Usage: OMNIRE_SCENE=... OMNIRE_CHECKPOINT=... bash scripts/omnire-closed-loop.sh [--steps N] [--instruction TEXT]
# Extra arguments go to adapters/omnire/closed_loop.py (see --help there).
set -euo pipefail
: "${SLURM_JOB_ID:?Run inside your GPU allocation}"
: "${CUDA_VISIBLE_DEVICES:?No allocated GPU visible}"
[[ $(uname -m) == aarch64 ]] || { echo 'Run on the allocated ARM GPU node' >&2; exit 1; }
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.sh"
: "${OMNIRE_SCENE:?Set OMNIRE_SCENE to the reconstruction run folder}"
: "${OMNIRE_CHECKPOINT:?Set OMNIRE_CHECKPOINT to the reconstruction run folder}"
alpasim="$EXP_ROOT/.."
policy_venv="$APPS_ROOT/alpamayo2-super/.venv"
checkpoint="$ASSETS_ROOT/alpasim/alpamayo2/checkpoint"
hf_home="$ASSETS_ROOT/alpasim/alpamayo2/hf-cache"
cache="$ASSETS_ROOT/alpasim/alpamayo2/cache/$RUN_USER/omnire-loop"
[[ -d "$hf_home" ]] || { echo "Missing input: $hf_home" >&2; exit 2; }
for path in "$CONTAINER_IMAGE" "$policy_venv/pyvenv.cfg" \
    "$APPS_ROOT/alpasim/.venv/pyvenv.cfg" "$alpasim/tools/apptainer/apptainer_exec.py" \
    "$OMNIRE_CHECKPOINT/checkpoint_final.pth" "$checkpoint/config.json"; do
    [[ -f "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
# Alpamayo's camera slots are 120-degree f-theta lenses; PandaSet's front camera
# is 52 degrees. Default: the reconstruction's own (pinhole) lenses. OMNIRE_LENSES
# may name a scene USDZ or lenses.json with the wide-lens calibration.
lens_args=()
if [[ -n ${OMNIRE_LENSES:-} ]]; then
    [[ -f "$OMNIRE_LENSES" ]] || { echo "Missing lens calibration: $OMNIRE_LENSES" >&2; exit 2; }
    lens_args=(--lenses "$OMNIRE_LENSES")
fi
umask 007
new_output omnire closed-loop
git -C "$alpasim" rev-parse HEAD > "$out/alpasim-revision.txt" 2>/dev/null || true
mkdir -p "$cache"
echo "OUTPUT: $out"
echo "Renderer, controller, Alpamayo 2 driver and runtime; 60 min limit. Stop with Ctrl-C."
set +e
python3 -I "$EXP_ROOT/adapters/omnire/closed_loop.py" \
    --project "$PROJECT_ROOT" --exp-root "$EXP_ROOT" --alpasim "$alpasim" \
    --image "$CONTAINER_IMAGE" --output "$out" --cache "$cache" \
    --checkpoint "$checkpoint" --policy-venv "$policy_venv" --policy-hf-home "$hf_home" \
    "${lens_args[@]}" "$@" 2>&1 | tee "$out/closed-loop.log"
result=${PIPESTATUS[0]}
printf '%s\n' "$result" > "$out/exit-status.txt"
echo "Exit status: $result; OUTPUT: $out"
exit "$result"
