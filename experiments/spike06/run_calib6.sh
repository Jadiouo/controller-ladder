#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
# step 2: CMA-ES retune of T-robust and T-adapt on the new distribution, CAL only. 1 worker each (2 total), equal budget (pop 10, 8 generations + start = 81 evals each).
cd "$(dirname "$0")/.."
${WRAP:-} bash -c '
.venv/bin/python experiments/spike06/calib6.py robust --gens 8 --workers 1 --warm results/spike05/robust.json > results/spike06/calib_robust.log 2>&1 &
.venv/bin/python experiments/spike06/calib6.py adapt --gens 8 --workers 1 --warm results/spike05/adapt.json > results/spike06/calib_adapt.log 2>&1 &
wait'
