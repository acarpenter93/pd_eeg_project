#!/usr/bin/env python
"""Write data/metadata/<profile>/source_manifest.json: accession, snapshot, repo commit, retrieval date, selected paths, sizes, SHA-256.
Run after datalad has fetched the files you actually use (README, participants.tsv, clinical tables, selected rest recordings)."""
import argparse, json, subprocess, time
from pathlib import Path
from pd_eeg.audit import find_recordings
from pd_eeg.config import load_config, metadata_dir
from pd_eeg.utils import file_sha256

p = argparse.ArgumentParser(); p.add_argument("--config", default="configs/core.yaml"); p.add_argument("--doi", default=None)
p.add_argument("--git-root", default=None, help="git clone of the dataset at the snapshot tag (default: raw_root if it is itself a git repo, else <raw_root>_git)")
p.add_argument("--method", default="openneuro-py download --tag <snapshot> (scripts/download_data_openneuro.py), SHA-256 verified against git-annex keys")
a = p.parse_args(); cfg = load_config(a.config); root = Path(cfg["data"]["raw_root"])
groot = Path(a.git_root) if a.git_root else (root if (root / ".git").exists() else Path(str(root) + "_git"))
# never fall through to an enclosing repository (e.g. this project): require groot/.git
def git(*x):
    if not (groot / ".git").exists(): return None
    try: return subprocess.run(["git", "-C", str(groot), *x], capture_output=True, text=True).stdout.strip() or None
    except Exception: return None
paths = [q for q in [root / "README.md", root / "dataset_description.json", root / "participants.tsv", root / "participants.json"] if q.exists()]
paths += sorted((root / "sourcedata").glob("**/*.tsv")) + sorted((root / "sourcedata").glob("**/*.json")) + list(find_recordings(cfg))
files = []
for q in paths:
    try: files.append(dict(path=q.relative_to(root).as_posix(), bytes=q.stat().st_size, sha256=file_sha256(q)))
    except OSError as e: files.append(dict(path=q.relative_to(root).as_posix(), error=str(e)))
dd = json.loads((root / "dataset_description.json").read_text(encoding="utf-8-sig")) if (root / "dataset_description.json").exists() else {}
man = dict(accession=cfg["data"]["accession"], requested_snapshot=cfg["data"]["requested_snapshot"], doi=a.doi or dd.get("DatasetDOI"),
           acquisition_method=a.method, git_mirror_path=groot.as_posix(),
           repository_commit=git("rev-parse", "HEAD"), tags_at_head=git("tag", "--points-at", "HEAD"),
           retrieval_date=time.strftime("%Y-%m-%d"), n_files=len(files), files=files)
out = metadata_dir(cfg) / "source_manifest.json"; out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(man, indent=2)); print("wrote", out, "-", len(files), "files")
