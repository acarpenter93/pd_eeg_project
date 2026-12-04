#!/usr/bin/env bash
# Submit the full real-data analysis with dependencies. Edit resources to your cluster. No GPU needed (scikit-learn, CPU only).
# Prerequisite (run once, interactively or as single jobs):  doctor, audit, preprocess (see jobs/preprocess.txt), features,
#   freeze-protocol, splits, then:  python scripts/make_job_lists.py --config configs/core.yaml
set -euo pipefail
CFG=${1:-configs/core.yaml}
sub() { # name joblist mem time [dependency]
  local n=$(wc -l < "$2"); local dep=${5:+--dependency=afterok:$5}
  sbatch --parsable --job-name="$1" --array=1-"$n"%${MAXPAR:-100} --export=ALL,JOBLIST="$2" --mem="$3" --time="$4" $dep scripts/slurm/array.sbatch
}
P=$(sub predict jobs/predict.txt 8G 06:00:00)
PB=$(sub baselines jobs/predict_baselines.txt 4G 01:00:00)
R=$(sub rashomon jobs/rashomon.txt 12G 24:00:00 "$P")          # MLP library = ~360 candidates x inner folds per partition: raise --time for mlp
E=$(sub explain jobs/explain.txt 12G 12:00:00 "$R")
B=$(sub bootstrap jobs/bootstrap_refits.txt 12G 24:00:00 "$E")
H=$(sub h1 jobs/permute_prediction.txt 8G 48:00:00 "$P")       # independent of rashomon/explain
X=$(sub expnull jobs/permute_explanations.txt 12G 72:00:00 "$R")
sbatch --dependency=afterok:$E:$B:$H:$X:$PB --mem=16G --time=12:00:00 --export=ALL,JOBLIST=jobs/final.txt --array=1-5%1 scripts/slurm/array.sbatch
