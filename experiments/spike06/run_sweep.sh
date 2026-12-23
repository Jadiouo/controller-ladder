#!/bin/bash
# WRAP (optional): command prefix put in front of each job, e.g. a lock or resource-limit wrapper; unset = run directly.
cd "$(dirname "$0")/.."
H="${WRAP:-} .venv/bin/python"
$H experiments/spike06/sweep_dist.py "$@"
