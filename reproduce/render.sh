#!/usr/bin/env bash
# The report from its source: report/Main.qmd to report/goyal_789p_advanced_problem.pdf. Needs Quarto and XeLaTeX.
# The results figures come from the fetched release; the other figures and the listings run while it renders.
set -euo pipefail; . "$(dirname "$0")/../env.sh"; need_upstream
for f in states shots entanglement budget helstrom; do cp "$REPO_ROOT/figures/$f.pdf" "$REPO_ROOT/report/img/"; done
cd "$REPO_ROOT/report"; QUARTO_PYTHON="$PY" quarto render Main.qmd
