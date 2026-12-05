#!/usr/bin/env bash
# Submit the full real-data analysis with dependencies (CPU only; no GPU needed).
# Prerequisites on the cluster (see README §3): the project bundle unpacked (code + data/derived + data/metadata +
# artifacts/<run_id>), an env built from requirements-lock.txt, and job lists made by
#   python scripts/make_job_lists.py --config configs/core.yaml --perm-chunk 2
# Usage:
#   PD_EEG_VENV=/path/to/env [SLURM_ACCOUNT=...] [SLURM_PARTITION=...] [PD_EEG_MODULES="python/3.12"] [MAXPAR=100] \
#     bash scripts/slurm/submit_all.sh configs/core.yaml
# Times/memory come from reports/compute_plan.md (single-core benchmark, 2026-12-05) with ~3x headroom.
set -euo pipefail
CFG=${1:-configs/core.yaml}
: "${PD_EEG_VENV:?set PD_EEG_VENV to the environment built from requirements-lock.txt}"
export PD_EEG_VENV PD_EEG_ROOT="${PD_EEG_ROOT:-$PWD}" PD_EEG_MODULES="${PD_EEG_MODULES:-}"
EXTRA=()
[ -n "${SLURM_ACCOUNT:-}" ] && EXTRA+=(--account="$SLURM_ACCOUNT")
[ -n "${SLURM_PARTITION:-}" ] && EXTRA+=(--partition="$SLURM_PARTITION")
mkdir -p logs/slurm
sub() { # name joblist mem time [dependency ids joined by :]
  local n; n=$(wc -l < "$2"); local dep=()
  [ -n "${5:-}" ] && dep=(--dependency="afterok:$5")
  sbatch --parsable "${EXTRA[@]}" "${dep[@]}" --job-name="pd_$1" --array=1-"$n"%"${MAXPAR:-100}" \
    --export=ALL,JOBLIST="$2" --mem="$3" --time="$4" scripts/slurm/array.sbatch
}
P=$(sub predict jobs/predict.txt 4G 01:00:00)                 # longest benchmark job ~2 min
PB=$(sub baselines jobs/predict_baselines.txt 4G 01:00:00)
R=$(sub rashomon jobs/rashomon.txt 6G 02:00:00 "$P")           # channel-MLP screening ~19 min
E=$(sub explain jobs/explain.txt 6G 02:00:00 "$R")              # channel-EN explain ~7 min
B=$(sub bootstrap jobs/bootstrap_refits.txt 6G 06:00:00 "$E")   # not benchmarked: generous
H=$(sub h1 jobs/permute_prediction.txt 4G 01:30:00 "$P")        # 2 shuffles x ~9 min
X=$(sub expnull jobs/permute_explanations.txt 6G 04:00:00 "$R") # 2 shuffles x ~45 min
F=$(sbatch --parsable "${EXTRA[@]}" --dependency="afterok:$E:$B:$H:$X:$PB" --job-name=pd_final --mem=16G --time=12:00:00 \
     --export=ALL,JOBLIST=jobs/final.txt --array=1-5%1 scripts/slurm/array.sbatch)
echo "submitted: predict=$P baselines=$PB rashomon=$R explain=$E bootstrap=$B h1=$H expnull=$X final=$F"
echo "monitor: squeue -u \$USER ; failures: grep -l Traceback logs/slurm/*.out ; re-submit is safe (finished partitions skip)"
