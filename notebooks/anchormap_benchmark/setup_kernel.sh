#!/usr/bin/env bash
# Install an isolated environment and register a kernel for existing Jupyter frontends.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
venv="${IMSTE_BENCH_VENV:-$HOME/.venvs/imste-benchmark}"
python="${IMSTE_BENCH_PYTHON:-python3.12}"
kernel_env=()
if [[ "$(uname -s)" == Darwin && "$(uname -m)" == arm64 ]]; then
    if ! command -v brew >/dev/null || ! omp_prefix="$(brew --prefix libomp)" ||
       [[ ! -f "$omp_prefix/lib/libomp.dylib" ]]; then
        echo 'Install OpenMP first: brew install libomp' >&2
        exit 1
    fi
    kernel_env=(--env DYLD_LIBRARY_PATH "$omp_prefix/lib${DYLD_LIBRARY_PATH:+:$DYLD_LIBRARY_PATH}")
fi
if [[ ! -x "$venv/bin/python" ]]; then
    "$python" -m venv "$venv"
fi
"$venv/bin/python" -m pip install -e "$root[notebook]" -r "$root/notebooks/anchormap_benchmark/requirements.txt"
"$venv/bin/python" -m ipykernel install --user --name imste-benchmark \
    --display-name "Python 3.12 (IMSTE Benchmark)" ${kernel_env[@]+"${kernel_env[@]}"}
