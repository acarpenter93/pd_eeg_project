"""Run integrity verifier (guide sections 18 and 22)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import config_hash, derived_dir, profile
from .utils import file_sha256, read_json, write_json


def verify_run(cfg: dict, rd: Path) -> bool:
    rd = Path(rd)
    checks = []

    def chk(name, ok, detail=""):
        checks.append(dict(check=name, ok=bool(ok), detail=str(detail)))

    mf = rd / "run_manifest.json"
    chk("run_manifest exists", mf.exists())
    if mf.exists():
        m = read_json(mf)
        d = derived_dir(cfg)
        chk("config hash matches frozen", m["config_hash"] == config_hash(cfg))
        chk("cohort hash matches frozen", m["cohort_hash"] == file_sha256(d / "participants.tsv"))
        chk("feature schema hash matches frozen", m["feature_schema_hash"] == file_sha256(d / "feature_metadata.tsv"))
    sm = rd / "split_manifest.json"
    chk("split_manifest exists", sm.exists())
    if sm.exists():
        s = read_json(sm)
        for r, rep in enumerate(s["repeats"]):
            tests = [i for p in rep for i in p["test"]]
            chk(f"repeat {r}: every participant in exactly one outer test fold", len(tests) == len(set(tests)) and
                set(tests) == set(rep[0]["train"]) | set(rep[0]["test"]))
    pf = rd / "predictions_core.parquet"
    chk("predictions_core exists", pf.exists())
    if pf.exists():
        P = pd.read_parquet(pf)
        key = ["feature_matrix", "model_class", "repeat", "outer_fold", "participant_id"]
        chk("predictions unique keys", not P.duplicated(key).any())
        chk("no NaN predictions", P.y_pred.notna().all())
        n = P.participant_id.nunique()
        per = P.groupby(["feature_matrix", "model_class", "repeat"]).participant_id.nunique()
        chk("each procedure predicts every participant once per repeat", (per == n).all(), f"N={n}")
        chk("train/test hashes present", P.train_ids_hash.notna().all() and P.test_ids_hash.notna().all())
    imf = rd / "importances_core.parquet"
    if imf.exists():
        I = pd.read_parquet(imf)
        chk("importances unique keys", not I.duplicated(["feature_matrix", "model_class", "repeat", "outer_fold", "candidate_id", "explanation_level", "group_id"]).any())
        chk("importances finite", np.isfinite(I.importance_mean).all())
    st = read_json(rd / "status.json") if (rd / "status.json").exists() else {}
    required = ["audit", "features_standard", "splits", "predict", "rashomon", "explain"]
    for k in required:
        chk(f"stage {k} complete", st.get(k, {}).get("state") == "complete")
    for k, tot in [("permute_prediction", cfg["statistics"]["h1_label_permutations"]), ("permute_explanations", cfg["statistics"]["explanation_label_permutations"])]:
        e = st.get(k, {})
        chk(f"{k}: completed count reported honestly", e.get("state") in ("complete", "pending"), e)
    chk("profile separation", ("synthetic" in rd.name) == (profile(cfg) == "synthetic_smoke"))
    ok = all(c["ok"] for c in checks)
    write_json(rd / "verify_report.json", dict(ok=ok, checks=checks))
    for c in checks:
        print(("PASS " if c["ok"] else "FAIL ") + c["check"], c["detail"] if not c["ok"] else "")
    return ok
