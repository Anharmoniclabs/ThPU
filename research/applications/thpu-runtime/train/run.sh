#!/usr/bin/env bash
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runtime_src=$(dirname "$here")
profile=${THPU_TRAIN_PROFILE:-pilot}
case "$profile" in
  replies) ;;
  chat7b)
    if [[ ${1:-} == --plan ]]; then exec python3 "$here/chat7b.py" --plan; fi
    python3 "$here/chat7b.py"
    drive=${THPU_DRIVE:-gdrive:AnharmonicLabs/ThPU-Training}
    ;;
  pilot) drive=${THPU_DRIVE:-gdrive:AnharmonicLabs/ThPU-Training/knowledge-code-v1} ;;
  *) echo "Unknown ThPU training profile: $profile" >&2; exit 2 ;;
esac
if [[ "$profile" != replies ]]; then
  if ! command -v rclone >/dev/null || ! rclone listremotes | grep -Fxq "${drive%%:*}:"; then
    echo "Connect Google Drive first: sudo apt-get update && sudo apt-get install -y rclone; then rclone config (new remote: gdrive, type: drive)." >&2
    exit 2
  fi
  rclone mkdir "$drive"
  rclone lsf --max-depth 1 "$drive" >/dev/null
fi
lib=${THPU_STRUCTURED_LIB:-}
if [[ -z "$lib" ]]; then
  lib=$(find "$HOME/.local/share/thpu-cloud" -type f -path '*/rft/libthpu_structured_tiles.so' ! -path '*/tmp*/*' -print 2>/dev/null | sort | tail -1 || true)
fi
if [[ -z "$lib" || ! -f "$lib" ]]; then
  compute=$(find "$HOME/.local/share/thpu-cloud" -type f -path '*/rft/libthpu_compute.so' ! -path '*/tmp*/*' -print 2>/dev/null | sort | tail -1 || true)
  if [[ -z "$compute" ]]; then
    echo "Initialize ThPU with /usr/bin/python3 .devcontainer/thpu-cloud.py start --fabric 180 in your ThPU checkout first." >&2
    exit 2
  fi
  native="$HOME/.local/share/thpu-train/native"
  mkdir -p "$native"
  ln -sfn "$compute" "$native/libthpu_compute.so"
  lib="$native/libthpu_structured_tiles.so"
  python3 "$runtime_src/fabric180/build_structured.py" --compute "$compute" --out "$lib"
fi
venv="$HOME/.local/share/thpu-train/venv"
if [[ ! -x "$venv/bin/python" ]]; then python3 -m venv "$venv"; fi
py="$venv/bin/python"
if ! "$py" -c 'import torch,numpy,pyarrow,huggingface_hub' 2>/dev/null; then
  "$py" -m pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch==2.7.1
  "$py" -m pip install --no-cache-dir numpy==2.2.6 pyarrow==20.0.0 huggingface_hub==0.33.4
fi
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=3
if [[ "$profile" == replies ]]; then
  exec "$py" -u "$here/boost.py" --lib "$lib" "$@"
fi
exec "$py" -u "$here/train.py" --drive "$drive" --lib "$lib" "$@" --profile "$profile"
