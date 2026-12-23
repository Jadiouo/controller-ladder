#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
cd "$(dirname "$0")/.."
H="${WRAP:-} .venv/bin/python"
$H experiments/spike05/calib_final.py > results/spike05/calib_final.log 2>&1
for v in dr hist; do $H experiments/spike05/run_rl5.py --variant $v --seeds 0,1,2 --steps 3000000 > results/spike05/run_rl_$v.log 2>&1; done
