#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
case "${1:-}" in
    generate|train|evaluate|compare|wrist) module="stage2.supervised_$1"; shift ;;
    *) echo "usage: bash scripts/stage2/supervised.sh {generate|train|evaluate|compare|wrist} [options]" >&2; exit 2 ;;
esac
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
vendor=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
if [[ -r "$vendor" ]]; then
    export __EGL_VENDOR_LIBRARY_FILENAMES="${__EGL_VENDOR_LIBRARY_FILENAMES:-$vendor}"
fi
export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
if [[ "${GPUS:-1}" == 1 ]]; then
    exec "${PYTHON:-python}" -m "$module" "$@"
fi
exec "${PYTHON:-python}" -m torch.distributed.run --standalone --nproc-per-node="$GPUS" --module "$module" "$@"
