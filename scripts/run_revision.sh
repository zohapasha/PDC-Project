#!/usr/bin/env bash
# Reruns every synthetic experiment (generator version 2) plus the revision experiments.
#   phase 1: accuracy / bytes, seeds in parallel (E1, E7, E9 at 10 seeds for paired stats)
#   phase 2: E12 concurrency (spawns processes; serial)
#   phase 3: timed experiments, serial, on an otherwise idle machine
# E8 (Neo4j sink) needs a running Neo4j container and is not included.
set -e
PY=${PY:-.venv/Scripts/python.exe}
[ -x "$PY" ] || PY=.venv/bin/python
JOBS=${JOBS:-10}
mkdir -p results/logs
run() { echo "== $(date '+%H:%M:%S') $*"; $PY scripts/run_experiment.py "$@"; }

# phase 1
run configs/e1_accuracy.yaml configs/e1_accuracy_hard.yaml configs/e7_cross.yaml \
    configs/e9_radius.yaml configs/e9_radius_hard.yaml --seeds 0-9 --jobs $JOBS --fresh
run configs/e5_bytes.yaml configs/e6_noise.yaml configs/e11_structure.yaml \
    configs/e11_structure_hard.yaml configs/e15_walking.yaml configs/e15_walking_hard.yaml \
    --seeds 0-4 --jobs $JOBS --fresh
# phase 2
run configs/e12_concurrency.yaml configs/e12_concurrency_hard.yaml --seeds 0-2 --fresh
# phase 3 (timed)
run configs/e3_corrections.yaml configs/e2_incremental.yaml configs/e4_weak.yaml \
    configs/e4_strong.yaml --seeds 0-4 --fresh
run configs/e13_freshness.yaml configs/e14_outage.yaml --seeds 0-2 --fresh
run configs/e16_efficiency.yaml --seeds 0 --fresh
echo "== $(date '+%H:%M:%S') figures and tables"
$PY scripts/make_figures.py
$PY scripts/revision_tables.py
echo "== $(date '+%H:%M:%S') done"
