#!/usr/bin/env bash
# One node, one torchrun process per GPU. Never select the local OpenGL fallback.
set -euo pipefail
cd "$(dirname "$0")/../.."
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
# Avoid indexing a Mesa device when both Mesa and NVIDIA EGL vendors are installed.
vendor=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [[ -r "$vendor" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-$vendor}"
fi
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
ulimit -c 0
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node="${GPUS:-1}" \
    --module stage1.capture.server "$@"
