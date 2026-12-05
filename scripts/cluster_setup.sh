#!/usr/bin/env bash
# Run ON THE CLUSTER (by a person, in an interactive shell) after copying bundle/ there:
#   scp bundle/* <netid>@login.cs.duke.edu:~/pd_eeg_bundle/
#   ssh <netid>@login.cs.duke.edu
#   cd ~/pd_eeg_bundle && git clone -q pd_eeg_code.bundle pd_eeg_project && bash pd_eeg_project/scripts/cluster_setup.sh
# Env overrides: BUNDLE_DIR (default: dir holding the bundle files), DEST (default ./pd_eeg_project), PY (python >= 3.11)
set -euo pipefail
BUNDLE_DIR=${BUNDLE_DIR:-$(pwd)}
DEST=${DEST:-$BUNDLE_DIR/pd_eeg_project}
cd "$BUNDLE_DIR"
sha256sum -c SHA256SUMS
[ -d "$DEST/.git" ] || git clone -q pd_eeg_code.bundle "$DEST"
cd "$DEST" && git checkout -q main
tar -xf "$BUNDLE_DIR/pd_eeg_data.tar"
PY=${PY:-$(command -v python3.12 || command -v python3.11 || command -v python3)}
"$PY" -c 'import sys; assert sys.version_info >= (3, 11), sys.version' || { echo "need python>=3.11 (module avail python / conda)"; exit 1; }
[ -d .venv ] || "$PY" -m venv .venv
.venv/bin/pip install -q --upgrade pip
.venv/bin/pip install -q -r requirements-lock.txt && .venv/bin/pip install -q -e . --no-deps
.venv/bin/python -m pytest -q -p no:warnings tests | tail -3
.venv/bin/python scripts/make_job_lists.py --config configs/core.yaml --perm-chunk 2
echo; echo "partitions available to you:"; sinfo -s 2>/dev/null || true
echo; echo "Next (pick a CPU partition from above):"
echo "  cd $DEST && PD_EEG_VENV=$DEST/.venv SLURM_PARTITION=<partition> bash scripts/slurm/submit_all.sh configs/core.yaml"
