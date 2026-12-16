# Source from anywhere: . env.sh   (fetch_upstream.sh and the scripts in reproduce/ source it)
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
export REPO_ROOT
export PY="${PY:-$REPO_ROOT/.venv/bin/python}"                      # Python 3.13.17 + requirements.lock
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"           # ringbudget, for the report and the examples
export RUNS="$REPO_ROOT/runs"                                        # every re-run writes here (git-ignored)
# One BLAS/OpenMP thread per process.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
fresh() { rm -rf "${RUNS:?}/${1:?}"; mkdir -p "$RUNS/$1"; echo "$RUNS/$1"; }
need_upstream() { [ -d "$REPO_ROOT/results" ] && [ -d "$REPO_ROOT/figures" ] && [ -d "$REPO_ROOT/logs" ] \
  || { echo "run ./fetch_upstream.sh first (the results, figures and logs of release data-v1)" >&2; exit 1; }; }
