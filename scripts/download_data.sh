#!/usr/bin/env bash
# Acquire OpenNeuro ds007526 (guide section 2). Requires: pip install datalad  +  git-annex.
# Verify the snapshot tag BEFORE trusting that the working tree is snapshot 1.0.2.
set -euo pipefail
DEST=${1:-data/raw/ds007526}
datalad clone https://github.com/OpenNeuroDatasets/ds007526 "$DEST"
git -C "$DEST" tag --list
echo ">>> Check that a tag matching snapshot 1.0.2 exists, then:  git -C $DEST checkout <tag>"
echo ">>> Fetch metadata first:"
echo "    datalad -C $DEST get README* dataset_description.json participants.tsv participants.json sourcedata/clinical_data"
echo ">>> Then select PD rest recordings (after audit) and fetch only those, INCLUDING companion files (.fdt etc.):"
echo "    datalad -C $DEST get sub-*/*/eeg/*task-rest*"
echo ">>> Finally record accession, snapshot, commit, retrieval date, paths, sizes and SHA-256 in data/metadata/full/source_manifest.json"
git -C "$DEST" rev-parse HEAD
