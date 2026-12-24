#!/usr/bin/env bash
# Launch an isolated EGL worker on the project's Ubuntu/NVIDIA workstation.
set -eu
cd "$(dirname "$0")/../.."
lib=/usr/lib/x86_64-linux-gnu
export LD_PRELOAD="$lib/libGLdispatch.so.0:$lib/libEGL.so.1:$lib/libOpenGL.so.0:$lib/libGL.so.1${LD_PRELOAD:+:$LD_PRELOAD}"
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export PYOPENGL_PLATFORM=egl
export PYTHONPATH="src${PYTHONPATH:+:$PYTHONPATH}"
ulimit -c 0
exec "${PYTHON:-python}" -B -u -X faulthandler src/stage1/capture/checks.py "$@"
