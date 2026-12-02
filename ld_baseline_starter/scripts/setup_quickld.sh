#!/usr/bin/env bash
set -euo pipefail
# Run from this starter directory. Requires git, make and a supported Linux toolchain.
# Builds both the BLIS (CPU) and OpenCL (GPU) kernels. The GPU build uses the
# CUDA toolkit's OpenCL headers/loader from $CUDA_HOME (default /usr/local/cuda).
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
# quickLD is a git submodule; fetch it if it has not been checked out yet.
if [[ ! -e quickLD/.git ]]; then git submodule update --init quickLD; fi
cd quickLD
# Local fixes: GPU thread task range, x32 MDF loading for odd word counts,
# kernel lookup relative to the executable, CUDA OpenCL auto-detection.
if git apply --check "$root/patches/quickld-gpu-fixes.patch" 2>/dev/null; then
    git apply "$root/patches/quickld-gpu-fixes.patch"
fi
./install_blis
./config install full
./test_run full blis
