#!/usr/bin/env bash
set -euo pipefail
# Run from this starter directory. Requires git, make and a supported Linux toolchain.
# quickLD is a git submodule; fetch it if it has not been checked out yet.
if [[ ! -e quickLD/.git ]]; then git submodule update --init quickLD; fi
cd quickLD
./install_blis
./config install blis
./test_run full blis
