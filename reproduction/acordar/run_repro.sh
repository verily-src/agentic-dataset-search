#!/usr/bin/env bash
# Reproduces the ACORDAR 2.0 baselines. Nothing is indexed or trained.
#
#   vendor the repo at PIN -> check its run files against the paper's
#   published results -> replay them as baseline runs
#
# Rerunning appends another set of runs under results/runs.
#
# Usage: reproduction/acordar/run_repro.sh
#   AGENT_EXPERIMENT  The agent experiment whose queries the baselines rank
#                     (default: acordar, or pilot_acordar for the pilot).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ADS="$(cd "$HERE/../.." && pwd)"                 # agentic_dataset_search root
VENDOR="$ADS/reproduction/vendor/acordar"
PIN="d8f0600"                                     # nju-websoft/ACORDAR-2

echo "=== vendor ACORDAR-2 @ $PIN ==="
if [ ! -d "$VENDOR/.git" ]; then
  git clone https://github.com/nju-websoft/ACORDAR-2.git "$VENDOR"
  ( cd "$VENDOR" && git checkout "$PIN" )
else
  echo "already vendored ($( cd "$VENDOR" && git rev-parse --short HEAD ))"
fi

echo "=== normalize: resolve the upstream merge conflict in the BM25 run files (take HEAD side) ==="
# The published BM25*.txt hold an unresolved git conflict that duplicates
# every ranking. -i.bak works with both BSD and GNU sed.
for f in "$VENDOR"/Baselines/*/BM25*.txt; do
  grep -q '^<<<<<<<' "$f" || continue
  sed -i.bak -e '/^<<<<<<</d' -e '/^=======/,/^>>>>>>>/d' "$f"
  rm -f "$f.bak"
  echo "resolved ${f#"$VENDOR"/}"
done

cd "$ADS"
echo "=== faithfulness check against Tables 3 and 8 ==="
PYTHONPATH="$ADS" python -m reproduction.acordar.faithfulness

echo "=== log baseline runs over the agent's queries ==="
PYTHONPATH="$ADS" python -m reproduction.acordar.baseline_runs
