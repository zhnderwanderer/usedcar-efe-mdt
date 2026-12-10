#!/usr/bin/env bash
# Source after changing to the project root.
PYTHON="${PYTHON:-.venv/bin/python}"
if [[ "$(uname -s)" == Darwin ]]; then
  omp_dir="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"] + "/sklearn/.dylibs")')"
  export DYLD_LIBRARY_PATH="$omp_dir${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}"
fi
export MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

