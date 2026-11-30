#!/usr/bin/env bash
# One-GPU dry OmniRe <-> AlpaSim RGB RPC test; existing environments only.
# --actors runs the actor-override test; --replay [TRACK] renders the recorded
# front-camera path with recorded/hidden/shifted/stopped variants of one actor.
# --export writes and checks the AlpaSim scene artifact (scene/*.usdz, rig.json).
# --camera-preview UP_M [PITCH_DEG] renders every camera recorded, raised UP_M
# and (with PITCH_DEG) raised and tilted down, at three frames, as image sheets.
# --slot-preview renders every served lens slot (needs OMNIRE_LENSES) at three frames,
# on the recorded path and with the rig shifted 1 and 2 m to either side, as image sheets.
# --serve PORT runs the service for AlpaSim (--actors requested) until stopped;
# omnire-closed-loop.sh uses it with OMNIRE_RENDERER_OUTPUT set.
# With --export/--serve, OMNIRE_PEDESTRIAN_AHEAD=METRES (and optional
# OMNIRE_PEDESTRIAN=TRACK, OMNIRE_PEDESTRIAN_MOTION=standing|backing) puts a
# pedestrian on the ego path ahead of the handover.
# OMNIRE_LENSES=/path/to/nvidia-scene.usdz (or a converted clip's lenses.json) reports NVIDIA's 120-degree f-theta
# lenses for Alpamayo's camera slots (--serve) and saves lens previews (--export);
# OMNIRE_LENS_MOUNT=nvidia also points them as NVIDIA's cameras are mounted.
# OMNIRE_FTHETA_TILING=legacy|blended (default blended) chooses how f-theta lenses are assembled from tiles.
# With --serve, OMNIRE_PRECIPITATION=rainy|snowy,COUNT,SEED,FALL_MPS (closed_loop.py
# --particles) adds WeatherEdit particles from the pinned third_party/weatheredit to every render.
set -euo pipefail
shopt -s extglob
track= port= camera_up= camera_pitch=
case "${1:-}" in
    '') test=smoke label=renderer-rpc-smoke limit=20m ;;
    --actors) test=actor-smoke label=renderer-actor-smoke limit=20m ;;
    --replay) test=replay label=renderer-actor-replay limit=45m track=${2:-} ;;
    --export) test=export label=scene-export limit=10m ;;
    --camera-preview) test=camera-preview label=renderer-camera-preview limit=20m camera_up=${2:-} camera_pitch=${3:-0} ;;
    --slot-preview) test=slot-preview label=renderer-slot-preview limit=30m ;;
    --serve) test=serve label=renderer-serve limit=${OMNIRE_SERVE_LIMIT:-60m} port=${2:-} ;;
    *) echo 'Usage: omnire-renderer-smoke.sh [--actors | --replay [TRACK] | --export | --camera-preview UP_M [PITCH_DEG] | --slot-preview | --serve PORT]' >&2; exit 2 ;;
esac
if [[ $test == camera-preview ]]; then
    for value in "$camera_up" "$camera_pitch"; do
        [[ "$value" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || { echo 'Camera offsets must be numbers, e.g. --camera-preview 0.5 3' >&2; exit 2; }
    done
fi
[[ $test != slot-preview || -n ${OMNIRE_LENSES:-} ]] || { echo '--slot-preview needs OMNIRE_LENSES' >&2; exit 2; }
if [[ $test == serve ]]; then
    [[ "$port" =~ ^[0-9]+$ ]] && (( port >= 1024 && port <= 65535 )) || { echo 'Invalid port' >&2; exit 2; }
    [[ "$limit" =~ ^[0-9]+m$ ]] || { echo 'OMNIRE_SERVE_LIMIT must be minutes, e.g. 60m' >&2; exit 2; }
fi
[[ "$track" =~ ^[a-z]*-?[0-9]*$ ]] || { echo 'Invalid track id' >&2; exit 2; }
ahead=${OMNIRE_PEDESTRIAN_AHEAD:-} pedestrian=${OMNIRE_PEDESTRIAN:-} motion=${OMNIRE_PEDESTRIAN_MOTION:-}
lenses=${OMNIRE_LENSES:-}
mount=${OMNIRE_LENS_MOUNT:-}
tiling=${OMNIRE_FTHETA_TILING:-}
[[ "$tiling" =~ ^(legacy|blended)?$ ]] || { echo 'OMNIRE_FTHETA_TILING must be legacy or blended' >&2; exit 2; }
lens_bind=()
precipitation=${OMNIRE_PRECIPITATION:-} weather_bind=()
if [[ -n "$precipitation" ]]; then
    [[ "$precipitation" =~ ^(rainy|snowy),[1-9][0-9]*,[0-9]+,[0-9]+(\.[0-9]+)?$ ]] ||
        { echo 'OMNIRE_PRECIPITATION must be rainy|snowy,COUNT,SEED,FALL_MPS' >&2; exit 2; }
    [[ $test == serve ]] || { echo 'OMNIRE_PRECIPITATION needs --serve' >&2; exit 2; }
fi
[[ "$mount" =~ ^(pandaset|nvidia)?$ ]] || { echo 'OMNIRE_LENS_MOUNT must be pandaset or nvidia' >&2; exit 2; }
[[ -z "$mount" || -n "$lenses" ]] || { echo 'OMNIRE_LENS_MOUNT needs OMNIRE_LENSES' >&2; exit 2; }
if [[ -n "$lenses" ]]; then
    [[ "$lenses" = /*.@(usdz|json) && -f "$lenses" && "$lenses" != *:* && "$lenses" != *,* ]] || { echo "OMNIRE_LENSES must be an existing .usdz or lenses.json: $lenses" >&2; exit 2; }
    lens_bind=(--bind "$lenses:/lenses.${lenses##*.}:ro")
fi
if [[ -n "$ahead$pedestrian$motion" ]]; then
    [[ "$motion" =~ ^(standing|backing)?$ ]] || { echo 'OMNIRE_PEDESTRIAN_MOTION must be standing or backing' >&2; exit 2; }
    [[ $test == serve || $test == export ]] || { echo 'OMNIRE_PEDESTRIAN_AHEAD needs --serve or --export' >&2; exit 2; }
    [[ "$ahead" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo 'OMNIRE_PEDESTRIAN_AHEAD must be metres, e.g. 15' >&2; exit 2; }
    [[ "$pedestrian" =~ ^(deformable-[0-9]+)?$ ]] || { echo 'OMNIRE_PEDESTRIAN must be a deformable-NNN track' >&2; exit 2; }
fi
: "${SLURM_JOB_ID:?Run inside your GPU allocation}"
: "${CUDA_VISIBLE_DEVICES:?No allocated GPU visible}"
source "$(dirname -- "${BASH_SOURCE[0]}")/paths.sh"
scene=${OMNIRE_SCENE:?Set OMNIRE_SCENE to the saved pilot containing source/ and processed/}
checkpoint=${OMNIRE_CHECKPOINT:?Set OMNIRE_CHECKPOINT to the saved pilot checkpoint folder}
gpu=${CUDA_VISIBLE_DEVICES%%,*}
processed=("$scene"/processed/[0-9][0-9][0-9])
[[ ${#processed[@]} == 1 && -d "${processed[0]}" ]] || { echo "Expected one PandaSet sequence in $scene/processed" >&2; exit 2; }
raw="$PANDASET_DIR/${processed[0]##*/}"
[[ -n "$gpu" && "$gpu" != -1 ]]
for path in "$CONTAINER_IMAGE" "$OMNIRE_APP/.venv/pyvenv.cfg" \
    "$PROJECT_ROOT/apps/alpasim/.venv/pyvenv.cfg" "$checkpoint/config.yaml" \
    "$checkpoint/checkpoint_final.pth" "$raw/camera/front_camera/timestamps.json"; do
    [[ -f "$path" ]] || { echo "Missing input: $path" >&2; exit 2; }
done
[[ -d "$scene/source" && -d "$checkpoint/previews" ]]
umask 007
cache="$ASSETS_ROOT/omnire/cache/$RUN_USER"
models="$ASSETS_ROOT/omnire/models"
mkdir -p "$cache"
if [[ -n ${OMNIRE_RENDERER_OUTPUT:-} ]]; then
    out=$OMNIRE_RENDERER_OUTPUT
    [[ "$out" = /* && "$out" != *:* && "$out" != *,* && "$out" != *$'\n'* ]] || { echo 'Invalid renderer output path' >&2; exit 2; }
    mkdir -m 2770 -- "$out"  # Never reuse an existing folder.
    printf '%s\n' "$label" > "$out/label.txt"
else
    new_output omnire "$label"
fi
cp -- "$EXP_ROOT/adapters/omnire/backend.py" "$EXP_ROOT/adapters/omnire/service.py" \
    "$EXP_ROOT/adapters/omnire/scene.py" "$out/"
if [[ -n "$precipitation" ]]; then
    # The worker loads particles.py beside backend.py; WeatherEdit's source is hash-checked there.
    cp -- "$EXP_ROOT/adapters/omnire/particles.py" "$out/"
    [[ -f "$EXP_ROOT/third_party/weatheredit/LICENSE" ]] ||
        { echo 'Missing third_party/weatheredit; run git submodule update --init --recursive' >&2; exit 2; }
    weather_bind=(--bind "$EXP_ROOT/third_party/weatheredit:/weatheredit:ro")
fi
printf '%s\n' "$scene" "$checkpoint" "$raw" > "$out/inputs.txt"
echo "OUTPUT: $out"
echo "One GPU; no training/installations; ${limit} limit. Stop with Ctrl-C."
nvidia-smi -i "$gpu" --query-gpu=timestamp,utilization.gpu,memory.used,power.draw \
    --format=csv --loop=2 > "$out/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
set +e
timeout --signal=INT --kill-after=30s "$limit" apptainer exec --nv --cleanenv \
    --bind "$PROJECT_ROOT/apps/alpasim:/workspace/apps/alpasim:ro" \
    --bind "$OMNIRE_APP:/workspace/omnire:ro" \
    --bind "$scene/source:/source:ro" --bind "$scene/processed:/processed:ro" \
    --bind "$checkpoint:/checkpoint:ro" --bind "$raw:/raw:ro" \
    --bind "$EXP_ROOT/..:/alpasim:ro" "${lens_bind[@]}" "${weather_bind[@]}" \
    --bind "$out:/output" --bind "$cache:/cache" --bind "$models:/models:ro" \
    --env "CUDA_VISIBLE_DEVICES=$gpu" --env "OMNIRE_TEST=$test" --env "OMNIRE_TRACK=$track" --env "OMNIRE_PORT=$port" \
    --env "OMNIRE_PEDESTRIAN_AHEAD=$ahead" --env "OMNIRE_PEDESTRIAN=$pedestrian" \
    --env "OMNIRE_PEDESTRIAN_MOTION=$motion" --env "OMNIRE_LENSES=${lenses:+/lenses.${lenses##*.}}" --env "OMNIRE_LENS_MOUNT=$mount" --env "OMNIRE_FTHETA_TILING=$tiling" \
    --env "OMNIRE_CAMERA_UP=$camera_up" --env "OMNIRE_CAMERA_PITCH=$camera_pitch" \
    --env "OMNIRE_PRECIPITATION=$precipitation" "$CONTAINER_IMAGE" bash -s <<'RUN' 2>&1 | tee "$out/run.log"
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MAX_JOBS=2 TORCH_CUDA_ARCH_LIST=9.0
export TMPDIR=/cache/tmp XDG_CACHE_HOME=/cache/xdg TORCH_EXTENSIONS_DIR=/cache/torch-extensions CUDA_CACHE_PATH=/cache/cuda
export HF_HOME=/models/huggingface TORCH_HOME=/models/torch HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
mkdir -p "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$CUDA_CACHE_PATH"
cd /output
exec /workspace/apps/alpasim/.venv/bin/python -I /output/service.py \
    --worker-python /workspace/omnire/.venv/bin/python \
    --source /source --checkpoint /checkpoint --processed /processed --raw /raw \
    --alpasim-source /alpasim \
    --output /output $(if [[ $OMNIRE_TEST == serve ]]; then echo --actors requested --port "$OMNIRE_PORT"; else echo "--$OMNIRE_TEST"; fi) \
    ${OMNIRE_TRACK:+--track "$OMNIRE_TRACK"} \
    ${OMNIRE_PEDESTRIAN_AHEAD:+--pedestrian-ahead "$OMNIRE_PEDESTRIAN_AHEAD"} \
    ${OMNIRE_PEDESTRIAN:+--pedestrian "$OMNIRE_PEDESTRIAN"} \
    ${OMNIRE_PEDESTRIAN_MOTION:+--pedestrian-motion "$OMNIRE_PEDESTRIAN_MOTION"} \
    ${OMNIRE_LENSES:+--lenses "$OMNIRE_LENSES"} \
    ${OMNIRE_LENS_MOUNT:+--lens-mount "$OMNIRE_LENS_MOUNT"} \
    ${OMNIRE_FTHETA_TILING:+--ftheta-tiling "$OMNIRE_FTHETA_TILING"} \
    ${OMNIRE_CAMERA_UP:+--camera-up-m "$OMNIRE_CAMERA_UP" --camera-pitch-down-deg "$OMNIRE_CAMERA_PITCH"} \
    ${OMNIRE_PRECIPITATION:+--weatheredit /weatheredit --precipitation "$OMNIRE_PRECIPITATION"}
RUN
result=${PIPESTATUS[0]}
printf '%s\n' "$result" > "$out/exit-status.txt"
echo "Exit status: $result; OUTPUT: $out"
exit "$result"
