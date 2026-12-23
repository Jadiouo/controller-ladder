#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
# one heavy job at a time, 2 torch threads, CPU only. Run from repo root.
cd "$(dirname "$0")/.."
H="${WRAP:-} .venv/bin/python"
[ -s results/spike03b/calib.json ] || $H experiments/spike03b/calib.py > results/spike03b/calib.log 2>&1
$H experiments/spike03b/run_bc.py --cond nominal --seeds 0 > results/spike03b/run_bc_nominal.log 2>&1
for c in restitution mass sensing; do
  $H experiments/spike03b/run_bc.py --cond $c > results/spike03b/run_bc_$c.log 2>&1
  $H experiments/spike03b/run_rl.py --cond $c --seeds 0,1,2 --steps 3000000 > results/spike03b/run_rl_$c.log 2>&1
done
$H experiments/spike03b/ctrl_teacher.py > results/spike03b/ctrl_teacher.log 2>&1
.venv/bin/python experiments/spike03b/report.py > /dev/null
