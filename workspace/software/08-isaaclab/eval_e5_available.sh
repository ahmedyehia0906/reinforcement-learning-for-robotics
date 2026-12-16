#!/bin/bash
# Evaluate every finished E5 run that is not in the result files yet (idempotent). Needs the MuJoCo Python.
cd "$(dirname "$0")"
export PYTHONUTF8=1
PY=/c/Users/ahmed/bala2/venv-train/Scripts/python.exe
ARGS=""
for d in runs/isaac/e5_*; do
  [ -f "$d/DONE" ] && ARGS="$ARGS $(basename $d)=$d/actor.h"
done
[ -z "$ARGS" ] && exit 0
$PY eval_mujoco_isaac.py --jobs 2 --out results/mujoco_eval_e5.json $ARGS
$PY eval_mujoco_isaac.py --jobs 2 --stress --out results/mujoco_stress_e5.json $ARGS
