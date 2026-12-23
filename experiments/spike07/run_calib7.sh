#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
cd "$(dirname "$0")/.."
${WRAP:-} .venv/bin/python experiments/spike07/calib7.py robust --gens 8 --workers 4 --warm results/spike06/robust.json > results/spike07/calib_robust.log 2>&1
