#!/usr/bin/env bash
set -euo pipefail
: "${SLURM_JOB_ID:?Run in your existing GPU allocation}"
: "${CUDA_VISIBLE_DEVICES:?No allocated GPU visible}"
[[ $(uname -m) == aarch64 ]] || { echo 'Run on the allocated ARM GPU node'; exit 1; }
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.sh"
preset=${OMNIRE_PRESET:-pilot}
case "$preset" in
    pilot) limit=7200 ;;
    reconstruction) limit=14100 ;;
    *) echo 'OMNIRE_PRESET must be pilot or reconstruction' >&2; exit 2 ;;
esac
sequence=${PANDASET_SEQUENCE:-001}
[[ "$sequence" =~ ^[0-9]{3}$ ]] || { echo 'PANDASET_SEQUENCE must be a three-digit id' >&2; exit 2; }
proj=$PROJECT_ROOT
app=$OMNIRE_APP
image=$CONTAINER_IMAGE
cache="$ASSETS_ROOT/omnire/cache/$RUN_USER"
models="$ASSETS_ROOT/omnire/models"
gpu=${CUDA_VISIBLE_DEVICES%%,*}
[[ -n "$gpu" && "$gpu" != -1 ]]
[[ -f "$app/.venv/pyvenv.cfg" && -f "$app/base-constraints.txt" && -f "$image" ]]
[[ -d "$PANDASET_DIR/$sequence/annotations/cuboids" ]] || { echo "Missing PandaSet $sequence" >&2; exit 2; }
[[ $(git -C "$EXP_ROOT/third_party/omnire" rev-parse HEAD) == e59bda4fa681f829dbb1d65f0de582b0f633c450 ]]
umask 002
mkdir -p -m 2770 "$cache" "$models"
if [[ -n ${OMNIRE_RUN_OUTPUT:-} ]]; then
    out=$OMNIRE_RUN_OUTPUT
    [[ "$out" = /* && "$out" != *:* && "$out" != *,* && "$out" != *$'\n'* ]] || { echo 'Invalid run output path' >&2; exit 2; }
    mkdir -m 2770 -- "$out"  # Refuse existing runs, including batch re-execution.
    printf 'omnire-%s\n' "$preset" > "$out/label.txt"
else
    new_output omnire "omnire-$preset"
fi
echo "OUTPUT: $out"
printf 'PandaSet %s; preset: %s; limit: %s seconds. Stop with Ctrl-C; logs and GPU watts are saved here.\n' "$sequence" "$preset" "$limit"
cp -- "$EXP_ROOT/adapters/omnire-reconstruct.py" "$out/pilot.py"
cp -- "$EXP_ROOT/adapters/omnire-reconstruct-requirements.txt" "$out/requirements.txt"
nvidia-smi -i "$gpu" \
 --query-gpu=timestamp,utilization.gpu,memory.used,memory.total,power.draw,power.limit \
 --format=csv --loop=2 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
sleep 1
kill -0 "$monitor"
set +e
timeout --signal=INT --kill-after=30s "${limit}s" apptainer exec --nv --cleanenv \
 --bind "$app:/workspace/omnire" --bind "$EXP_ROOT/third_party/omnire:/repo/omnire:ro" --bind "$cache:/cache" --bind "$models:/models" \
 --bind "$out:/output" --bind "$PANDASET_DIR:/data:ro" \
 --env "CUDA_VISIBLE_DEVICES=$gpu" --env "OMNIRE_PRESET=$preset" --env "OMNIRE_SEQUENCE=$sequence" --env "INSTALL_DEPS=${INSTALL_DEPS:-0}" "$image" bash -s <<'RUN' 2>&1 | tee "$out/run.log"
set -euo pipefail
umask 002
export PATH=/workspace/omnire/.venv/bin:$PATH
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2
export TORCH_CUDA_ARCH_LIST=9.0 FORCE_CUDA=1
export TMPDIR=/cache/tmp PIP_CACHE_DIR=/cache/pip XDG_CACHE_HOME=/cache/xdg
export TORCH_EXTENSIONS_DIR=/cache/torch-extensions CUDA_CACHE_PATH=/cache/cuda
export HF_HOME=/models/huggingface TORCH_HOME=/models/torch
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_XET=1
if [[ ${OMNIRE_PRESET:-pilot} == reconstruction ]]; then
    export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
fi
export PIP_CONSTRAINT=/workspace/omnire/base-constraints.txt
export PIP_DISABLE_PIP_VERSION_CHECK=1
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" \
 "$CUDA_CACHE_PATH" "$HF_HOME" "$TORCH_HOME"
cd /output
stage() {
    label=$1; shift
    echo "START: $label (details: $label.log)"
    "$@" > "$label.log" 2>&1 &
    task_pid=$!
    while kill -0 "$task_pid" 2>/dev/null; do
        sleep 10
        if kill -0 "$task_pid" 2>/dev/null; then
            echo "[$(date +%H:%M:%S)] $label running"
        fi
    done
    if wait "$task_pid"; then
        echo "PASS: $label"
    else
        result=$?
        echo "FAILED: $label (exit $result); last log lines:"
        tail -n 45 "$label.log"
        return "$result"
    fi
}
cp /workspace/omnire/base-constraints.txt base-constraints.txt
python -m pip freeze > packages-before.txt
if [[ ${INSTALL_DEPS:-0} == 1 ]]; then
stage python-packages python -m pip install -r requirements.txt
stage pytorch3d python -m pip install --no-deps --no-build-isolation \
 'git+https://github.com/facebookresearch/pytorch3d.git@978cd99221b9e0a6a568f1d427854d73363265cf'
stage nvdiffrast python -m pip install --no-deps --no-build-isolation \
 'git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae'
stage pandaset-sdk python -m pip install --no-deps --no-build-isolation \
 'git+https://github.com/ziyc/pandaset-devkit.git@0c10f2b03bc00b9c77950f86e478e271edba2c00#subdirectory=python'
fi
python -m pip freeze > packages.txt
stage native-check python -u pilot.py check
stage preprocess python -u pilot.py preprocess
stage sky-masks python -u pilot.py masks
stage training python -u pilot.py train
echo "PASS: PandaSet$OMNIRE_SEQUENCE ${OMNIRE_PRESET:-pilot} completed. Open index.html or previews/*.png."
RUN
result=${PIPESTATUS[0]}
printf '%s\n' "$result" > "$out/exit-status.txt"
printf '\nExit status: %s\nOUTPUT: %s\nPreviews: %s/previews\n' "$result" "$out" "$out"
exit "$result"
