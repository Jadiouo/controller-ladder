#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
# T-robust and T-adapt CMA-ES in parallel (2 workers each), calibration seeds only.
cd "$(dirname "$0")/.."
${WRAP:-} bash -c '
.venv/bin/python experiments/spike05/calib_classical.py robust --cap 120 --pop 10 --gens 20 --workers 2 > results/spike05/calib_robust.log 2>&1 &
.venv/bin/python experiments/spike05/calib_classical.py adapt --cap 120 --pop 10 --gens 20 --workers 2 > results/spike05/calib_adapt.log 2>&1 &
wait'
