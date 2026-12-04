"""Command-line interface: every stage accepts --config/--run-id and is independently runnable on a cluster."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .config import (config_hash, default_run_id, derived_dir, load_config, metadata_dir, profile, real_data_blockers, run_dir)
from .utils import Status, file_sha256, hash_obj, read_json, set_blas_threads, write_json


# ------------------------------------------------------------------ helpers
def code_version() -> dict:
    import subprocess

    h = hashlib.sha256()
    for p in sorted(Path(__file__).parent.glob("*.py")):
        h.update(p.read_bytes())
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5).stdout.strip() or None
    except Exception:
        commit = None
    return dict(package_version=__version__, source_hash=h.hexdigest()[:16], git_commit=commit)


def setup(args):
    cfg = load_config(args.config)
    set_blas_threads(1)
    rid = getattr(args, "run_id", None) or default_run_id(cfg)
    rd = run_dir(cfg, rid)
    rd.mkdir(parents=True, exist_ok=True)
    return cfg, rid, rd, Status(rd)


def need_real_ok(cfg):
    b = real_data_blockers(cfg)
    if b:
        sys.exit("BLOCKED: unresolved dataset semantics in config (" + ", ".join(b) + "). Run `python -m pd_eeg discover` and fill configs/core.yaml.")


def flt(args) -> dict:
    d = {}
    if getattr(args, "matrix", None):
        d["matrices"] = args.matrix
    if getattr(args, "model_class", None):
        d["classes"] = args.model_class
    if getattr(args, "outer_repeat", None) is not None:
        d["repeats"] = args.outer_repeat
    if getattr(args, "outer_fold", None) is not None:
        d["folds"] = args.outer_fold
    return d


def get_ctx_man(cfg):
    from .context import load_context
    from . import jobs

    ctx = load_context(cfg)
    man = jobs.get_manifest(cfg, ctx)
    return ctx, man


def check_manifest(cfg, rd):
    """Prevent silent edits under an existing run id."""
    mf = rd / "run_manifest.json"
    if not mf.exists():
        return None
    m = read_json(mf)
    d = derived_dir(cfg)
    cur = dict(config_hash=config_hash(cfg),
               cohort_hash=file_sha256(d / "participants.tsv") if (d / "participants.tsv").exists() else None,
               feature_schema_hash=file_sha256(d / "feature_metadata.tsv") if (d / "feature_metadata.tsv").exists() else None)
    bad = [k for k, v in cur.items() if m.get(k) != v]
    if bad:
        sys.exit(f"run {rd.name}: frozen protocol mismatch in {bad}. Use a new --run-id; silent edits are not allowed.")
    return m


# ------------------------------------------------------------------ commands
def cmd_doctor(args):
    import importlib

    out = {}
    for mod in ["numpy", "scipy", "pandas", "pyarrow", "sklearn", "mne", "mne_bids", "matplotlib", "seaborn", "joblib", "yaml", "threadpoolctl", "pytest"]:
        try:
            out[mod] = getattr(importlib.import_module(mod), "__version__", "ok")
        except ImportError:
            out[mod] = "MISSING"
    try:
        import fooof
        out["fooof(optional)"] = fooof.__version__
    except ImportError:
        out["fooof(optional)"] = "absent (core unaffected)"
    out["python"] = sys.version.split()[0]
    du = shutil.disk_usage(".")
    out["disk_free_gb"] = round(du.free / 1e9, 1)
    if args.config:
        cfg = load_config(args.config)
        out["config_hash"] = config_hash(cfg)[:12]
        out["real_data_blockers"] = real_data_blockers(cfg)
        root = Path(cfg["data"]["raw_root"])
        out["raw_root_exists"] = root.exists()
        if root.exists():
            from .audit import find_recordings
            from .preprocess import read_recording

            rec = next(iter(find_recordings(cfg)), None)
            if rec is None:
                out["first_recording_readable"] = "no recordings found"
            else:
                try:
                    r = read_recording(rec, cfg)
                    out["first_recording_readable"] = f"ok ({len(r.ch_names)} channels, {r.info['sfreq']} Hz) -- NOTE: git-annex placeholders fail here"
                except Exception as e:
                    out["first_recording_readable"] = f"FAILED: {type(e).__name__}: {str(e)[:200]}"
        out["optional_extension_enabled"] = cfg["extensions"]["neuroscience_constrained"]
    print(json.dumps(out, indent=2))
    sys.exit(1 if "MISSING" in out.values() else 0)


def cmd_synthetic(args):
    from .synthetic import make_synthetic_dataset

    df = make_synthetic_dataset(args.output, args.participants, args.seed)
    print(f"wrote {len(df)} synthetic participants (SYNTHETIC; software testing only) to {args.output}")


def cmd_discover(args):
    from .audit import discover

    cfg = load_config(args.config)
    txt = discover(cfg)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/discover.md").write_text(txt)
    print(txt[:6000])


def cmd_audit(args):
    from .audit import run_audit

    cfg, rid, rd, st = setup(args)
    rep = run_audit(cfg)
    st.set("audit", "complete", n_included_pre_qc=rep["n_included_pre_qc"])
    print(json.dumps(rep, indent=2, default=str)[:3000])


def cmd_preprocess(args):
    from .data_stages import preprocess_stage

    cfg, rid, rd, st = setup(args)
    need_real_ok(cfg)
    q = preprocess_stage(cfg, args.variant, args.limit, args.participant)
    st.set(f"preprocess_{args.variant}", "complete", n=len(q), n_failed=int(q.failure.notna().sum()))
    print(q.failure.value_counts(dropna=False))


def cmd_features(args):
    from .data_stages import features_stage

    cfg, rid, rd, st = setup(args)
    coh = features_stage(cfg, args.variant)
    st.set(f"features_{args.variant}", "complete", n=len(coh))
    print(f"final cohort N={len(coh)}")


def cmd_qc_plots(args):
    from .qc_plots import make_qc_plots

    cfg, rid, rd, st = setup(args)
    status = make_qc_plots(cfg, args.variant)
    failed = {k: v for k, v in status.items() if v != "done"}
    st.set(f"qc_plots_{args.variant}", "complete" if not any(str(v).startswith("FAILED") for v in failed.values()) else "failed",
           n_done=sum(v == "done" for v in status.values()), not_done=failed)
    print(json.dumps(status, indent=2))


def cmd_freeze(args):
    cfg, rid, rd, st = setup(args)
    need_real_ok(cfg)
    d = derived_dir(cfg)
    for need in ["participants.tsv", "feature_metadata.tsv", "region_assignment.tsv"]:
        if not (d / need).exists():
            sys.exit(f"cannot freeze: {d / need} missing (run audit, preprocess, features first)")
    if profile(cfg) != "synthetic_smoke" and not (metadata_dir(cfg) / "column_mapping.yaml").exists():
        sys.exit("cannot freeze: data/metadata/<profile>/column_mapping.yaml missing (document the resolved column mapping)")
    old = check_manifest(cfg, rd)
    src = metadata_dir(cfg) / "source_manifest.json"
    m = dict(run_id=rid, profile=profile(cfg), config_hash=config_hash(cfg),
             cohort_hash=file_sha256(d / "participants.tsv"), feature_schema_hash=file_sha256(d / "feature_metadata.tsv"),
             source_manifest_hash=file_sha256(src) if src.exists() else None, code=code_version(), seed=cfg["project"]["seed"],
             frozen_at=time.strftime("%Y-%m-%dT%H:%M:%S"),
             inventory=dict(core=["core_prediction", "core_incremental", "core_rashomon", "core_grouping", "core_h4",
                                  "h1_permutations", "explanation_null", "bootstrap_refits", "ica_sensitivity"],
                            optional_enabled=cfg["extensions"]["neuroscience_constrained"]))
    if old is None:
        write_json(rd / "run_manifest.json", m)
    st.set("freeze_protocol", "complete")
    print("protocol frozen:", rd / "run_manifest.json")


def cmd_splits(args):
    from . import jobs

    cfg, rid, rd, st = setup(args)
    ctx, man = get_ctx_man(cfg)
    jobs.save_manifest(cfg, ctx, rd, man)
    ov = set()
    for rep in man["repeats"]:
        for p in rep:
            assert not (set(p["train"]) & set(p["test"]))
            for i in p["inner"]:
                assert not (set(i["train"]) & set(i["val"])) and set(i["train"]) | set(i["val"]) == set(p["train"])
            ov.add(len(p["test"]))
    st.set("splits", "complete", N=ctx.n, outer_folds=man["outer_folds"], repeats=len(man["repeats"]))
    print(f"N={ctx.n}; {len(man['repeats'])} repeats x {man['outer_folds']} folds; split_manifest.json written")


def _stage(args, name, fn):
    cfg, rid, rd, st = setup(args)
    if profile(cfg) != "synthetic_smoke":
        need_real_ok(cfg)
    check_manifest(cfg, rd)
    ctx, man = get_ctx_man(cfg)
    st.set(name, "running")
    t = time.time()
    try:
        n = fn(cfg, ctx, man, rd, rid)
    except BaseException as e:
        st.set(name, "failed", error=f"{type(e).__name__}: {e}")
        raise
    partial = bool(flt(args))
    st.set(name, "pending" if partial else "complete", jobs_run=n, partial_filter=flt(args) or None, seconds=round(time.time() - t, 1))
    print(f"{name}: {n} job(s) done in {time.time() - t:.1f}s")


def cmd_predict(args):
    from . import jobs
    _stage(args, "predict", lambda cfg, ctx, man, rd, rid: jobs.run_predict(cfg, ctx, man, rd, rid, only_extra=args.baselines_only, **flt(args)))


def cmd_rashomon(args):
    from . import jobs
    _stage(args, "rashomon", lambda cfg, ctx, man, rd, rid: jobs.run_rashomon(cfg, ctx, man, rd, **flt(args)))


def cmd_explain(args):
    from . import jobs
    _stage(args, "explain", lambda cfg, ctx, man, rd, rid: jobs.run_explain(cfg, ctx, man, rd, rid, **flt(args)))


def cmd_stability(args):
    from . import jobs
    from .sensitivity import explanation_bootstrap

    def fn(cfg, ctx, man, rd, rid):
        stt = Status(rd)
        for stage, r in jobs.completion_report(cfg, ctx, man, rd).items():
            stt.set(stage, "complete" if r["missing"] == 0 else "pending", **r)
        jobs.aggregate(cfg, ctx, man, rd, rid)
        jobs.incremental_table(rd, cfg)
        if (rd / "permutations" / "h1").exists() and list((rd / "permutations" / "h1").glob("p*.json")):
            jobs.collect_h1(cfg, rd)
        jobs.collect_explanation_null(cfg, rd)
        if args.bootstrap:
            for cls in cfg["models"]["classes"]:
                explanation_bootstrap(cfg, ctx, rd, B=args.bootstrap_draws, cls=cls)
        return 1
    _stage(args, "stability", fn)


def cmd_bootstrap_refits(args):
    from .sensitivity import bootstrap_refits_stage
    _stage(args, "bootstrap_refits", lambda cfg, ctx, man, rd, rid: bootstrap_refits_stage(cfg, ctx, man, rd, rid, **flt(args)) and 1)


def cmd_permute_prediction(args):
    from . import jobs

    cfg, rid, rd, st = setup(args)
    check_manifest(cfg, rd)
    ctx, _ = get_ctx_man(cfg)
    ids = _perm_ids(args, cfg["statistics"]["h1_label_permutations"])
    for pid in ids:
        r = jobs.run_h1_permutation(cfg, ctx, rd, rid, pid)
        print(f"h1 permutation {pid}: T={r['T']:.4f} ({r['seconds']:.0f}s)")
    done = len(list((rd / "permutations" / "h1").glob("p*.json")))
    st.set("permute_prediction", "complete" if done >= cfg["statistics"]["h1_label_permutations"] else "pending", completed=done,
           intended=cfg["statistics"]["h1_label_permutations"])


def cmd_permute_explanations(args):
    from . import jobs

    cfg, rid, rd, st = setup(args)
    check_manifest(cfg, rd)
    ctx, _ = get_ctx_man(cfg)
    for pid in _perm_ids(args, cfg["statistics"]["explanation_label_permutations"]):
        jobs.run_explanation_null(cfg, ctx, rd, rid, pid)
        print(f"explanation null {pid} done")
    done = len(list((rd / "permutations" / "explanation").glob("p*.parquet")))
    st.set("permute_explanations", "complete" if done >= cfg["statistics"]["explanation_label_permutations"] else "pending", completed=done,
           intended=cfg["statistics"]["explanation_label_permutations"])


def _perm_ids(args, total):
    if args.permutation_id is not None:
        return args.permutation_id
    lo, hi = (args.permutation_start or 0), (args.permutation_end if args.permutation_end is not None else total)
    return list(range(lo, min(hi, total)))


def cmd_ica(args):
    from .sensitivity import ica_sensitivity_stage

    cfg, rid, rd, st = setup(args)
    check_manifest(cfg, rd)
    rep = ica_sensitivity_stage(cfg, rd, rid)
    write_json(rd / "ica_report.json", rep)
    st.set("ica_sensitivity", "complete" if rep.get("status") == "complete" else "failed", **{k: v for k, v in rep.items() if k != "paired_difference"})
    print(json.dumps(rep, indent=2, default=str))


def cmd_biomarkers(args):
    from .biomarkers import compute_biomarkers, feasibility

    cfg, rid, rd, st = setup(args)
    df = compute_biomarkers(cfg)
    bad = feasibility(df)
    st.set("biomarkers", "failed" if bad else "complete", infeasible=bad)
    print(df.describe())


def cmd_neuro(args):
    from .neuro_compare import neuroscience_compare

    cfg, rid, rd, st = setup(args)
    res = neuroscience_compare(cfg, rd, rid)
    st.set("neuroscience_compare", "complete" if res["status"] == "complete" else "failed")
    print(res)


def cmd_figures(args):
    from .figures import make_all_figures

    cfg, rid, rd, st = setup(args)
    ctx, man = get_ctx_man(cfg)
    n = make_all_figures(cfg, ctx, man, rd)
    st.set("figures", "complete", n_figures=n)


def cmd_report(args):
    from .report import write_report

    cfg, rid, rd, st = setup(args)
    p = write_report(cfg, rd, rid)
    st.set("report", "complete")
    print("report:", p)


def cmd_verify(args):
    from .verify import verify_run

    cfg, rid, rd, st = setup(args)
    ok = verify_run(cfg, rd)
    sys.exit(0 if ok else 1)


def cmd_benchmark(args):
    from .benchmark import benchmark

    cfg, rid, rd, st = setup(args)
    benchmark(cfg, rd, rid)


def cmd_run_all(args):
    """Whole workflow (intended for the synthetic smoke profile; the real profile is run stage-by-stage / on the cluster)."""
    from . import jobs
    from .audit import run_audit
    from .data_stages import features_stage, preprocess_stage
    from .sensitivity import bootstrap_refits_stage, explanation_bootstrap, ica_sensitivity_stage
    from .synthetic import make_synthetic_dataset
    from .figures import make_all_figures
    from .report import write_report
    from .verify import verify_run

    cfg, rid, rd, st = setup(args)
    if profile(cfg) == "synthetic_smoke":
        root = Path(cfg["data"]["raw_root"])
        if not (root / "participants.tsv").exists():
            make_synthetic_dataset(root, 36, cfg["project"]["seed"])
    else:
        need_real_ok(cfg)
    t0 = time.time()
    run_audit(cfg); st.set("audit", "complete")
    preprocess_stage(cfg); st.set("preprocess_standard", "complete")
    features_stage(cfg); st.set("features_standard", "complete")
    from .qc_plots import make_qc_plots
    make_qc_plots(cfg, "standard"); st.set("qc_plots_standard", "complete")
    args.run_id = rid
    cmd_freeze(args)
    ctx, man = get_ctx_man(cfg)
    jobs.save_manifest(cfg, ctx, rd, man); st.set("splits", "complete")
    jobs.run_predict(cfg, ctx, man, rd, rid); st.set("predict", "complete")
    jobs.run_rashomon(cfg, ctx, man, rd); st.set("rashomon", "complete")
    jobs.run_explain(cfg, ctx, man, rd, rid); st.set("explain", "complete")
    bootstrap_refits_stage(cfg, ctx, man, rd, rid); st.set("bootstrap_refits", "complete")
    for pid in range(cfg["statistics"]["h1_label_permutations"]):
        jobs.run_h1_permutation(cfg, ctx, rd, rid, pid)
    st.set("permute_prediction", "complete")
    for pid in range(cfg["statistics"]["explanation_label_permutations"]):
        jobs.run_explanation_null(cfg, ctx, rd, rid, pid)
    st.set("permute_explanations", "complete")
    jobs.aggregate(cfg, ctx, man, rd, rid); jobs.incremental_table(rd, cfg)
    jobs.collect_h1(cfg, rd); jobs.collect_explanation_null(cfg, rd)
    for cls in cfg["models"]["classes"]:
        explanation_bootstrap(cfg, ctx, rd, B=cfg["statistics"]["bootstrap_replicates"], cls=cls)
    st.set("stability", "complete")
    rep = ica_sensitivity_stage(cfg, rd, rid); write_json(rd / "ica_report.json", rep)
    st.set("ica_sensitivity", "complete" if rep.get("status") == "complete" else "failed")
    make_all_figures(cfg, ctx, man, rd); st.set("figures", "complete")
    write_report(cfg, rd, rid); st.set("report", "complete")
    ok = verify_run(cfg, rd)
    print(f"run-all finished in {time.time() - t0:.0f}s; verify_run={'OK' if ok else 'FAILED'}")
    sys.exit(0 if ok else 1)


# ------------------------------------------------------------------ parser
def main(argv=None):
    p = argparse.ArgumentParser(prog="pd_eeg", description="Parkinson's EEG severity prediction and explanation-stability (Rashomon) pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add(name, fn, help, opts=()):
        sp = sub.add_parser(name, help=help)
        sp.add_argument("--config", default="configs/core.yaml")
        sp.add_argument("--run-id", default=None)
        sp.add_argument("--resume", action="store_true", help="accepted for clarity; all stages resume automatically from completed partition files")
        if "filters" in opts:
            sp.add_argument("--outer-repeat", type=int, nargs="+", default=None)
            sp.add_argument("--outer-fold", type=int, nargs="+", default=None)
            sp.add_argument("--matrix", nargs="+", choices=["channel", "region", "band"], default=None)
            sp.add_argument("--model-class", nargs="+", choices=["elastic_net", "tree", "mlp"], default=None)
        if "perm" in opts:
            sp.add_argument("--permutation-id", type=int, nargs="+", default=None)
            sp.add_argument("--permutation-start", type=int, default=None)
            sp.add_argument("--permutation-end", type=int, default=None)
        if "variant" in opts:
            sp.add_argument("--variant", default="standard", choices=["standard", "ica"])
            sp.add_argument("--limit", type=int, default=None)
            sp.add_argument("--participant", default=None)
        sp.set_defaults(fn=fn)
        return sp

    d = add("doctor", cmd_doctor, "check environment, data readability, disk, optional-dependency isolation")
    s = add("synthetic-data", cmd_synthetic, "write SYNTHETIC EEG/clinical data for software tests")
    s.add_argument("--output", default="data/synthetic"); s.add_argument("--participants", type=int, default=36); s.add_argument("--seed", type=int, default=20261203)
    add("discover", cmd_discover, "summarise dataset files/columns to resolve null config fields")
    add("audit", cmd_audit, "dataset inventory, clinical join, target resolution")
    add("preprocess", cmd_preprocess, "label-blind cleaning, QC, per-epoch PSD cache", ("variant",))
    add("features", cmd_features, "feature matrices (channel/region/band) and cohort table", ("variant",))
    add("qc-plots", cmd_qc_plots, "raw-vs-clean PSD (3 target-blind examples + all failures) and sensor/region map", ("variant",))
    add("freeze-protocol", cmd_freeze, "verify mappings, hash settings, freeze run manifest")
    add("splits", cmd_splits, "nested participant-level partitions")
    s = add("predict", cmd_predict, "nested-CV prediction + baselines", ("filters",))
    s.add_argument("--baselines-only", action="store_true", help="only covariate ridge / covariate EN / covariates+channel EN jobs")
    add("rashomon", cmd_rashomon, "candidate libraries, screening, memberships", ("filters",))
    add("explain", cmd_explain, "explanation subsets, refits, grouped permutation importance", ("filters",))
    s = add("stability", cmd_stability, "aggregate tables, stability, H4, metrics, permutation collection")
    s.add_argument("--bootstrap", action="store_true", help="also run the conditional explanation bootstrap")
    s.add_argument("--bootstrap-draws", type=int, default=None)
    add("bootstrap-refits", cmd_bootstrap_refits, "bootstrap-refit sensitivity (separately labelled)", ("filters",))
    add("permute-prediction", cmd_permute_prediction, "H1 participant-label permutations", ("perm",))
    add("permute-explanations", cmd_permute_explanations, "shuffled-label explanation reference", ("perm",))
    add("ica-sensitivity", cmd_ica, "ICA sensitivity on the shared cohort")
    add("biomarkers", cmd_biomarkers, "OPTIONAL: extract biomarker panel")
    add("neuroscience-compare", cmd_neuro, "OPTIONAL: constrained vs unrestricted comparison")
    add("figures", cmd_figures, "figures + exported figure data")
    add("report", cmd_report, "result-driven report from saved tables")
    add("verify-run", cmd_verify, "integrity checks on a run directory")
    add("benchmark", cmd_benchmark, "time one outer fold / H1 shuffle / explanation shuffle -> reports/compute_plan.md")
    add("run-all", cmd_run_all, "complete workflow (smoke profile)")
    args = p.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
