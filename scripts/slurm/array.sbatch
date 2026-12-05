#!/usr/bin/env bash
# Generic array runner: executes line $SLURM_ARRAY_TASK_ID (1-based) of $JOBLIST from the project root.
# Normally submitted by scripts/slurm/submit_all.sh. Required environment (exported by submit_all.sh):
#   JOBLIST      jobs/<stage>.txt
#   PD_EEG_VENV  path to the virtualenv/conda env created from requirements-lock.txt (python >= 3.11)
#   PD_EEG_ROOT  project root on the cluster (defaults to the submit directory)
# Optional: PD_EEG_MODULES  space-separated `module load` list (e.g. "python/3.12")
#SBATCH --job-name=pd_eeg
#SBATCH --output=logs/slurm/%x_%A_%a.out
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=04:00:00
set -euo pipefail
cd "${PD_EEG_ROOT:-${SLURM_SUBMIT_DIR:-.}}"
mkdir -p logs/slurm
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1   # one parallelisation layer only
if [ -n "${PD_EEG_MODULES:-}" ]; then module load ${PD_EEG_MODULES}; fi
if [ -f "${PD_EEG_VENV:?set PD_EEG_VENV}/bin/activate" ]; then
  source "${PD_EEG_VENV}/bin/activate"                          # venv
else
  export PATH="${PD_EEG_VENV}/bin:${PATH}"                      # conda prefix env
fi
cmd=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "${JOBLIST:?set JOBLIST}")
echo "[$(date)] host=$(hostname) task=${SLURM_ARRAY_TASK_ID} :: $cmd"
eval "$cmd"
echo "[$(date)] done"
