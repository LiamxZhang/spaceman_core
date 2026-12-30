#!/usr/bin/env bash
# CPU dynamics and NVIDIA EGL rasterization on the local workstation.
set -euo pipefail
cd "$(dirname "$0")/../.."
lib=/usr/lib/x86_64-linux-gnu
export LD_PRELOAD="$lib/libGLdispatch.so.0:$lib/libEGL.so.1:$lib/libOpenGL.so.0:$lib/libGL.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PYOPENGL_PLATFORM=egl EGL_PLATFORM=surfaceless CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
ulimit -c 0
exec "${PYTHON:-python}" -Bu -m stage2.validate "$@"
