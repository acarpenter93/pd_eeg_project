#!/usr/bin/env bash
# Generic array runner: executes line $SLURM_ARRAY_TASK_ID (1-based) of $JOBLIST.
# Submit:  sbatch --array=1-$(wc -l < jobs/predict.txt)%64 --export=ALL,JOBLIST=jobs/predict.txt --cpus-per-task=1 --mem=8G --time=04:00:00 scripts/slurm/array.sbatch
#SBATCH --job-name=pd_eeg
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=04:00:00
set -euo pipefail
mkdir -p logs
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1   # one parallelisation layer only
# source /path/to/venv/bin/activate   # <-- edit: activate the locked environment
cmd=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBLIST:?set JOBLIST}")
echo "[$(date)] $cmd"
eval "$cmd"
