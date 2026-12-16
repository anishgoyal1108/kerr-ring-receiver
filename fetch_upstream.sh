#!/usr/bin/env bash
# The results, figures and logs (results/, figures/, logs/) from this repo's release data-v1: the assets in data-v1.sha256
# not yet in release/, sha256 checked, then the paths the release owns are removed and results.zip is unpacked over the
# repo root, so renamed files never stack.
#   ./fetch_upstream.sh             what every step needs
#   ./fetch_upstream.sh --reports   also release reports-v1 (the rendered report), the same way
# The downloads go through `gh`, which needs `gh auth login` with access to this repo.
# Test hook: RELEASE_DIR=<dir> takes the assets from <dir> (hard-linked when possible, else copied) instead of downloading.
set -euo pipefail; . "$(dirname "$0")/env.sh"
REL_DIR="${RELEASE_DIR:-}"; unset RELEASE_DIR
REPO=https://github.com/anishgoyal1108/kerr-ring-receiver
REPORTS=0
for arg in "$@"; do
  case "$arg" in
    --reports) REPORTS=1 ;;
    *) echo "unknown option $arg (use --reports)" >&2; exit 1 ;;
  esac
done

release() {   # release <tag> <zip> <paths it owns...>: assets checked against <tag>.sha256, then unpacked
  local tag=$1 zip=$2; shift 2
  local manifest="$REPO_ROOT/$tag.sha256"
  mkdir -p "$REPO_ROOT/release"
  (
    cd "$REPO_ROOT/release"
    for f in $(awk '{print $2}' "$manifest"); do
      grep " $f\$" "$manifest" | sha256sum --quiet -c - > /dev/null 2>&1 && continue
      rm -f "$f"
      if [ -n "$REL_DIR" ]; then ln "$REL_DIR/$f" . 2>/dev/null || cp "$REL_DIR/$f" .
      else gh release download "$tag" -R "$REPO" -p "$f"; fi
    done
    sha256sum -c "$manifest" | sed 's/^/  /'
  )
  for path in "$@"; do rm -rf "${REPO_ROOT:?}/$path"; done
  unzip -qoDD "$REPO_ROOT/release/$zip" -d "$REPO_ROOT"
  echo "release $tag: $(unzip -Z1 "$REPO_ROOT/release/$zip" | wc -l) files unpacked"
}

release data-v1 results.zip results figures logs
if [ "$REPORTS" = 1 ]; then release reports-v1 reports.zip report/goyal_789p_advanced_problem.pdf; fi
