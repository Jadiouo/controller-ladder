#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
# spike18a formal run (resumable: episodes already on disk are skipped).
# Order: (1) CAL, all methods, both SUBF  (2) integrity gate on CAL (stops here if it fails)  (3) NEW block, primary methods (adapt, oracle)  (4) NEW block, second set (R0, R1)  (5) analysis, once.
set -euo pipefail
R="$(cd "$(dirname "$0")/.." && pwd)"; cd "$R"; mkdir -p .scratch/s18a
loglines() { if [ -f results/.test_access.log ]; then wc -l < results/.test_access.log; else echo 0; fi; }   # the access log is not part of this export
LOG0=$(loglines); echo "test_access.log lines before: $LOG0"
run() { # run <subf> <methods> <seeds>   (one process per SUBF, 4 workers)
  ${WRAP:-} .venv/bin/python spike18a/run18a.py --subf "$1" --methods "$2" --seeds "$3" --nw 4 >> ".scratch/s18a/formal_$3.log" 2>> ".scratch/s18a/formal_$3.err"
}
for S in 4 1; do run $S adapt,oracle,R0,R1 cal; done
.venv/bin/python spike18a/analyze18a.py --ep-dir .scratch/s18a/ep --out-dir .scratch/s18a/cal_check > /dev/null
.venv/bin/python - <<'PY'
import json, sys; d = json.load(open('.scratch/s18a/cal_check/summary.json'))['integrity']; print('integrity:', d)
sys.exit(0 if len(d) == 2 and all(v['ok'] for v in d.values()) else 1)
PY
for S in 4 1; do run $S adapt,oracle new; done
for S in 4 1; do run $S R0,R1 new; done
.venv/bin/python spike18a/analyze18a.py
echo "test_access.log lines after: $(loglines) (before: $LOG0)"
