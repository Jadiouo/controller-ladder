#!/usr/bin/env bash
# spike16a stage queue. Resumable: every stage skips finished outputs. Run from anywhere; changes to the repo root.
cd "$(dirname "$0")/../.."
PY=.venv-gpu/bin/python
for t in catch toss push_t; do $PY experiments/spike16a/s16.py cal $t || echo "FAIL cal $t"; done
for t in catch toss push_t; do $PY experiments/spike16a/s16.py gate $t || echo "FAIL gate $t"; $PY experiments/spike16a/s16.py real $t || echo "FAIL real $t"; done
echo QUEUE_DONE
