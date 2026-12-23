#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
# sequential driver (one heavy process at a time). Run from repo root.
cd ./
LIM="${WRAP:-}"
for W in W0 W1 W2 W3 W4; do
  $LIM .venv/bin/python experiments/spike02/run_bc.py --w $W --seeds 10 >> results/spike02/run_bc_$W.log 2>&1
done
for W in W0 W1 W2 W3 W4; do
  $LIM .venv/bin/python experiments/spike02/run_rl.py --w $W --seeds 0,1,2,3,4 --steps 2000000 >> results/spike02/run_rl_$W.log 2>&1
done
echo ALLDONE > results/spike02/ALLDONE
