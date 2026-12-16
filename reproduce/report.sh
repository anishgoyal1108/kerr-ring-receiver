#!/usr/bin/env bash
# Every number and results figure of the report again: the tests, then s01 to s09 in order.
#   reproduce/report.sh --quick    the nonlinear runs are read from the fetched release, the rest is computed again (a few minutes)
#   reproduce/report.sh            the nonlinear runs from scratch as well (roughly 2.5 h on 16 cores)
#   reproduce/report.sh --resume   the same, keeping the batches a stopped run left behind
# WORKERS=<n> sets the number of processes of the nonlinear runs (default: all cores, at most 16).
# Everything is written to runs/report/. What each script prints is compared with its log in the fetched release line by
# line, and each figure with the fetched one.
set -euo pipefail; . "$(dirname "$0")/../env.sh"; need_upstream
MODE="${1:-}"
case "$MODE" in ""|--quick|--resume) ;; *) echo "unknown mode $MODE (use --quick or --resume)" >&2; exit 1 ;; esac
if [ "$MODE" = --resume ]; then OUT="$RUNS/report"; mkdir -p "$OUT"; else OUT=$(fresh report); fi
export RESULTS="$OUT/results" FIGURES="$OUT/figures"
mkdir -p "$OUT/logs" "$RESULTS"
CORES=$(nproc); WORKERS="${WORKERS:-$((CORES < 16 ? CORES : 16))}"
cd "$REPO_ROOT"; "$PY" -m pytest -q -p no:cacheprovider 2>&1 | tee "$OUT/tests.log" | tail -2
[ "$MODE" = --quick ] && cp -r results/ensembles results/two_line "$RESULTS/"
differ=0
for s in s01_single_line s02_solvers s03_ensembles s04_kick_bias s05_two_line_check s06_budgets s07_device_numbers \
         s08_comb_background s09_figures; do
  args=()
  case "$s" in s03_ensembles|s05_two_line_check) args=(--workers "$WORKERS") ;; esac
  "$PY" "$s.py" "${args[@]}" > "$OUT/logs/$s.log"
  if diff "logs/$s.log" "$OUT/logs/$s.log" > "$OUT/logs/$s.diff"; then
    echo "$s: all $(wc -l < "logs/$s.log") lines as in the release"
  else echo "$s: DIFFERS from the release, see runs/report/logs/$s.diff"; differ=$((differ + 1)); fi
done
for f in figures/*.png; do
  cmp -s "$f" "$OUT/$f" && echo "$f byte-identical" || echo "$f differs"
done
[ "$differ" = 0 ] && echo "every log as in the release" || { echo "$differ logs differ from the release"; exit 1; }
