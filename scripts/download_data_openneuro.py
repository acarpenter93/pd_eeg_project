"""Acquire OpenNeuro ds007526 snapshot 1.0.2 without datalad/git-annex (e.g. on Windows).

Uses OpenNeuro's documented snapshot downloader (`openneuro-py --tag`), which serves the files of that exact
snapshot, plus a git clone of the GitHub mirror at the same tag for provenance. Every downloaded annexed file is
verified against the SHA-256 + size encoded in its git-annex key (SHA256E-s<size>--<sha256>).

Selection is by documented group only (participants.tsv `group == PD`); outcomes are never read here.

  python scripts/download_data_openneuro.py            # metadata + PD rest recordings (+ sidecars)
  python scripts/download_data_openneuro.py --verify   # only re-verify what is on disk
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

TAG = "1.0.2"
DS = "ds007526"
MIRROR = f"https://github.com/OpenNeuroDatasets/{DS}"
KEY_RE = re.compile(r"SHA256E-s(\d+)--([0-9a-f]{64})")


def annex_key(git_root: Path, rel: str):
    """(size, sha256) from the annex pointer of `rel` in a non-symlink checkout, or None if the file is in git."""
    p = git_root / rel
    txt = p.read_bytes()[:400].decode("utf-8", "ignore")
    m = KEY_RE.search(txt)
    return (int(m.group(1)), m.group(2)) if m else None


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw/ds007526")
    ap.add_argument("--git", default="data/raw/ds007526_git")
    ap.add_argument("--verify", action="store_true")
    a = ap.parse_args()
    dest, gitr = Path(a.dest), Path(a.git)
    if not gitr.exists():
        subprocess.run(["git", "-c", "core.symlinks=false", "clone", "--branch", TAG, MIRROR, str(gitr)], check=True)
    head = subprocess.run(["git", "-C", str(gitr), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    tag = subprocess.run(["git", "-C", str(gitr), "rev-parse", f"{TAG}^{{commit}}"], capture_output=True, text=True, check=True).stdout.strip()
    if head != tag:
        print(f"git mirror HEAD {head} != tag {TAG} ({tag}); refusing", file=sys.stderr)
        return 2
    part = pd.read_csv(gitr / "participants.tsv", sep="\t")
    pd_ids = sorted(part.loc[part["group"] == "PD", "participant_id"].astype(str))
    want = []  # relative paths of annexed PD rest recordings
    for pid in pd_ids:
        want += [str(p.relative_to(gitr)).replace("\\", "/") for p in (gitr / pid / "eeg").glob(f"{pid}_task-rest_eeg.*")]
    if not a.verify:
        inc = ["README.md", "CHANGES", "dataset_description.json", "participants.tsv", "participants.json", "datacite.yml",
               "sourcedata"]
        for pid in pd_ids:
            inc += [f"{pid}/{pid}_scans.tsv", f"{pid}/eeg/{pid}_space-CapTrak_*", f"{pid}/eeg/{pid}_task-rest_*"]
        cmd = ["openneuro-py", "download", "--dataset", DS, "--tag", TAG, "--target-dir", str(dest)]
        for i in inc:
            cmd += ["--include", i]
        print(f"downloading metadata + {len(pd_ids)} PD rest recordings (snapshot {TAG}) ...", flush=True)
        subprocess.run(cmd, check=True)
    bad = n_annex = 0
    for rel in want:
        k = annex_key(gitr, rel)
        f = dest / rel
        if k is None:
            continue
        n_annex += 1
        if not f.exists():
            print("MISSING", rel); bad += 1; continue
        size, h = k
        if f.stat().st_size != size or sha256(f) != h:
            print("CHECKSUM MISMATCH", rel); bad += 1
    print(f"verified {n_annex - bad}/{n_annex} annexed PD rest files against git-annex SHA-256 keys (mirror commit {head})")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
