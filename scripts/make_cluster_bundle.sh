#!/usr/bin/env bash
# Package the frozen run for a cluster. Writes to ${OUT:-bundle/}:
#   pd_eeg_code.bundle   git bundle of all commits (clone with: git clone pd_eeg_code.bundle pd_eeg_project)
#   pd_eeg_data.tar      data/derived/<profile>, data/metadata/<profile> (incl. untracked participant tables),
#                        artifacts/<run_id> (frozen manifest + splits), raw PD rest EEG (needed by ica-sensitivity)
#   SHA256SUMS
# Usage: RUN_ID=full_1bc25b03 bash scripts/make_cluster_bundle.sh
# On the cluster:  git clone pd_eeg_code.bundle pd_eeg_project && tar -xf pd_eeg_data.tar -C pd_eeg_project
#                  && (cd pd_eeg_project && sha256sum -c ../SHA256SUMS-data 2>/dev/null || true)
set -euo pipefail
RUN_ID=${RUN_ID:?set RUN_ID (e.g. full_1bc25b03)}
PROFILE=${RUN_ID%%_*}
OUT=${OUT:-bundle}
[ -z "$(git status --porcelain --untracked-files=no)" ] || { echo "commit first: working tree has tracked changes"; exit 1; }
[ -f "artifacts/$RUN_ID/run_manifest.json" ] || { echo "artifacts/$RUN_ID/run_manifest.json missing (freeze first)"; exit 1; }
mkdir -p "$OUT"
git bundle create "$OUT/pd_eeg_code.bundle" --all
tar -cf "$OUT/pd_eeg_data.tar" \
  "data/derived/$PROFILE" "data/metadata/$PROFILE" "artifacts/$RUN_ID" \
  data/raw/ds007526/dataset_description.json data/raw/ds007526/participants.tsv data/raw/ds007526/participants.json \
  data/raw/ds007526/README.md data/raw/ds007526/sourcedata data/raw/ds007526/sub-*
(cd "$OUT" && sha256sum pd_eeg_code.bundle pd_eeg_data.tar > SHA256SUMS)
ls -lh "$OUT"
echo "frozen commit: $(python -c "import json;print(json.load(open('artifacts/$RUN_ID/run_manifest.json'))['code']['git_commit'])" 2>/dev/null || echo see run_manifest.json)"
