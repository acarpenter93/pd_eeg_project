"""Result-driven report generated ONLY from saved tables (no hand-typed numbers). Guide section 19."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .config import metadata_dir, profile
from .utils import read_json


def _t(df, cols=None, n=40, fmt="{:.3f}"):
    if df is None or len(df) == 0:
        return "_not available_\n"
    d = df[cols] if cols else df
    return d.head(n).to_markdown(index=False, floatfmt=".3f") + "\n"


def _read(rd, name, tsv=False):
    p = Path(rd) / name
    if not p.exists():
        return None
    return pd.read_csv(p, sep="\t") if tsv else pd.read_parquet(p)


def write_report(cfg, rd, rid) -> Path:
    rd = Path(rd)
    synth = profile(cfg) == "synthetic_smoke"
    L = []
    a = L.append
    a(f"# Parkinson's EEG motor-severity prediction and explanation stability — report ({rid})\n")
    if synth:
        a("> **SYNTHETIC SMOKE RUN.** Every number below comes from simulated EEG used only to verify the software. "
          "None of it is a scientific result and none of it may be cited.\n")
    st = read_json(rd / "status.json") if (rd / "status.json").exists() else {}
    a("## 1. Execution status (completed vs pending)\n")
    a(pd.DataFrame([dict(stage=k, state=v.get("state"), detail={x: y for x, y in v.items() if x != "state"}) for k, v in st.items()]).to_markdown(index=False) + "\n")
    a("`implemented`: yes · `tested_synthetic`: " + ("yes (this run)" if synth else "see HANDOFF.md") + " · `executed_real`: " + ("no (synthetic profile)" if synth else "see status table") + "\n")
    # data
    a("## 2. Dataset, target and exclusions\n")
    md = metadata_dir(cfg)
    jr = md / "clinical_join_report.json"
    if jr.exists():
        j = read_json(jr)
        a(f"- target: `{cfg['data']['target_column']}` ({cfg['data']['target_instrument']}); definition: {cfg['data']['target_definition']}")
        a(f"- inventoried {j['n_inventoried']}, PD {j['n_pd']}, included pre-QC {j['n_included_pre_qc']}; exclusions: {j['exclusion_counts']}")
        a(f"- missing covariates among included: {j['missing_covariates']}")
    q = md / "recordings_qc_standard.tsv"
    if q.exists():
        qd = pd.read_csv(q, sep="\t")
        a(f"- QC: {int(qd.failure.isna().sum())} passed, {int(qd.failure.notna().sum())} excluded; reasons: {qd.failure.value_counts().to_dict()}\n")
    a("## 3. Leakage protections implemented\n")
    a("Participant-level splits only (one supervised row per person); imputation, missing indicators, variance filter, scalers and "
      "target standardisation fitted inside every training subset; MLP early stopping uses a separate stopping subset of the fitting "
      "participants; candidate membership uses inner-CV losses of outer-training participants only; permutation tests rebuild strata, splits, "
      "tuning and models under the shuffled target (see tests/).\n")
    # prediction
    M = _read(rd, "metrics_summary_core.tsv", True)
    a("## 4. Predictive performance (held-out participants)\n")
    if M is not None:
        a(_t(M, ["feature_matrix", "model_class", "MAE", "MAE_ci_low", "MAE_ci_high", "MAE_mean_baseline", "MAE_median_baseline",
                 "skill_vs_mean", "skill_mean_ci_low", "skill_mean_ci_high", "skill_vs_median", "spearman_mean", "r2_mean", "n_participants"]))
        eeg = M[M.feature_matrix.isin(["channel", "region", "band"])]
        best = eeg.sort_values("skill_vs_mean", ascending=False).iloc[0] if len(eeg) else None
        if best is not None:
            if best.skill_mean_ci_low <= 0:
                a("**No EEG model is distinguishable from the training-mean baseline (95% conditional CI includes 0 skill). Explanations below "
                  "must not be interpreted as signal-bearing.**\n")
            else:
                a(f"Best EEG procedure: {best.feature_matrix}/{best.model_class}, skill vs mean baseline {best.skill_vs_mean:.3f} "
                  f"(95% CI {best.skill_mean_ci_low:.3f}–{best.skill_mean_ci_high:.3f}; conditional on the fitted CV models).\n")
    rv = _read(rd, "range_violations_core.tsv", True)
    a("### Instrument-range violations of held-out predictions (not clipped)\n")
    a(_t(rv, ["feature_matrix", "model_class", "n_predictions", "n_below_min", "n_above_max", "frac_out_of_range",
              "n_participants_ever_out", "min_prediction", "max_prediction"]) if rv is not None else "_not available_\n")
    inc = _read(rd, "incremental_value_core.tsv", True)
    a("### Matched incremental value of EEG over covariates (Elastic Net)\n")
    a(_t(inc))
    h1 = rd / "h1_result.json"
    a("## 5. H1 participant-label permutation test\n")
    if h1.exists():
        r = read_json(h1)
        a(f"T_observed = {r['T_observed']:.4f}; completed permutations {r['n_permutations_completed']} of {r['n_permutations_intended']}"
          f"{' (INTERIM)' if r['interim'] else ''}; p = {r['p_value']}. Scope: {r['scope']}, repeats {r['repeats']}, baseline {r['baseline']}.\n")
    else:
        a("_pending_\n")
    R = _read(rd, "rashomon_summary_core.parquet")
    a("## 6. Sampled Rashomon sets (cross-validation-screened; not exhaustive)\n")
    if R is not None:
        g = R.groupby(["feature_matrix", "model_class", "regime", "epsilon"]).agg(attempted=("attempted", "median"), failed=("failed", "sum"),
                                                                                retained=("retained", "median"), accept_att=("accept_frac_attempted", "median"),
                                                                                distinct_oof=("distinct_oof_vectors_1e6", "median")).reset_index()
        a(_t(g[g.epsilon == cfg["rashomon"]["epsilon_main"]]))
        a(f"Weak-signal gate: {int(R.drop_duplicates(['feature_matrix','model_class','repeat','outer_fold']).null_like.sum())} of "
          f"{len(R.drop_duplicates(['feature_matrix','model_class','repeat','outer_fold']))} partitions flagged `null_like` "
          f"(best inner-CV skill < {cfg['rashomon']['weak_signal_min_skill']}).\n")
    S = _read(rd, "stability_core.parquet")
    a("## 7. Grouped explanation stability (H2/H3)\n")
    if S is not None:
        d = S[(S.regime == "full") & (S.member_type == "local") & (S.epsilon == cfg["rashomon"]["epsilon_main"]) & (S.cap == cfg["rashomon"]["explanation_model_cap"])]
        g = d.groupby(["feature_matrix", "model_class", "level"]).agg(d=("d", "first"), k=("k", "first"), J_obs=("J_obs", "median"), J_adj=("J_adj", "median"),
                                                                      J_adj_iqr_lo=("J_adj", lambda x: x.quantile(.25)), J_adj_iqr_hi=("J_adj", lambda x: x.quantile(.75)),
                                                                      spearman=("spearman_mean", "median"), range_norm=("range_width_norm_median", "median"),
                                                                      valid_pair_frac=("valid_pair_frac", "median"), n_core=("n_core", "median")).reset_index()
        a(_t(g))
        a("Medians/IQRs are descriptive distributions over outer partitions (not independent replicates). Group counts differ by level, so raw "
          "overlap is shown beside the chance-adjusted value.\n")
    eb = [x for x in sorted(rd.glob("explanation_bootstrap_core.tsv"))]
    if eb:
        a("### Conditional evaluation-participant bootstrap (frozen sets, donors and groups; not full model-search uncertainty)\n")
        a(_t(pd.read_csv(eb[0], sep="\t")))
    N = _read(rd, "explanation_null_comparison.tsv", True)
    a("### Shuffled-label reference\n")
    if N is not None and len(N):
        a(_t(N[N.metric.isin(["J_adj", "n_core", "range_width_norm_median"])]))
        a(f"Completed null shuffles per cell: {int(N.n_null_permutations.max())} of {int(N.n_intended.max())} intended. Noise may also yield trivially stable all-zero explanations; see `undefined_null_rate`.\n")
    else:
        a("_pending_\n")
    pe = _read(rd, "primary_ensemble_importance_summary_core.tsv", True)
    a("### Supplementary: primary 5-seed MLP ensemble (explained on its own; excluded from all set statistics)\n")
    a(_t(pe[pe.explanation_level.isin(["region", "band"])] if pe is not None else None,
         ["feature_matrix", "explanation_level", "group_id", "n_partitions", "median_importance", "min_importance", "max_importance",
          "frac_partitions_important"]))
    sp = _read(rd, "substitute_pairs_core.parquet")
    a("### Descriptive substitute pairs (native Elastic-Net selection; training data only)\n")
    if sp is not None and len(sp):
        agg = {k: (k, "mean") for k in ["same_band", "same_region", "same_channel", "neighbouring_sensors"] if k in sp}
        a(_t(sp.assign(**{k: sp[k].astype(float) for k in agg}).groupby("feature_matrix").agg(n_pairs=("feature_a", "size"), **agg).reset_index()))
        a("Neighbouring sensors come from the saved montage adjacency graph (`sensor_adjacency.tsv`, amendment A16). Relative-power "
          "features are compositional (sum to 1 per channel), so substitute pairs among them are expected.\n")
    else:
        a("_not available_\n")
    a("Native outputs: Elastic-Net coefficients in standardized and score units per original feature unit "
      "(`native_elastic_net_summary_core.tsv`; partition `native.parquet`), readable tree rules with original-unit thresholds "
      "(`tree_rules_core.jsonl`).\n")
    a("## 8. H4 compatibility of MLP explanations with the Elastic-Net sampled interval\n")
    a("Definition: for each group, the interval is [min, max] of common grouped-permutation importance over explained Elastic Net models in the "
      "*global-performance subset*; **coordinate coverage** = fraction of groups with the MLP value inside; **all-coordinate containment** = every group "
      "inside. A featurewise envelope is not a joint region. Reported with cap/performance context.\n")
    H = _read(rd, "h4_coverage_core.parquet")
    if H is not None and "median_coverage" in H:
        a(_t(H[H.interval == "minmax"].groupby(["feature_matrix", "level"]).agg(evaluable=("evaluable", "mean"), median_coverage=("median_coverage", "median"),
                                                                                  frac_all_containment=("frac_all_containment", "mean"), n_en=("n_en", "median"),
                                                                                  n_mlp=("n_mlp", "median")).reset_index()))
    else:
        a("_not evaluable / pending (e.g. no MLP in the global-performance subset)._\n")
    a("## 9. Robustness\n")
    for name, title in [("ica_comparison_metrics.tsv", "ICA sensitivity: prediction (shared cohort)"), ("ica_comparison_stability.tsv", "ICA sensitivity: stability")]:
        d = _read(rd, name, True)
        a(f"### {title}\n" + _t(d))
    bs = _read(rd, "stability_bootstrap_refits.parquet")
    a("### Bootstrap-refit sensitivity (separately labelled; training perturbation)\n")
    a(_t(bs.groupby(["model_class", "level"]).agg(J_adj=("J_adj", "median"), n_models=("n_models", "median")).reset_index()) if bs is not None else "_pending_\n")
    if (rd / "optional_D_constrained_vs_unrestricted.tsv").exists():
        a("## 10. Optional neuroscience-constrained extension\n" + _t(pd.read_csv(rd / "optional_D_constrained_vs_unrestricted.tsv", sep="\t")))
    a("## 11. Deviations from the original implementation guide\n")
    dv = Path("reports/deviations.md")
    a(dv.read_text() if dv.exists() else "_see reports/deviations.md_")
    a("\n## 12. Interpretation limits\n")
    a("Predictive associations only; stable explanations are not clinically validated; weak prediction limits any explanation; permutation importance "
      "with correlated predictors is not a causal intervention; no claim that clinicians can trust any feature.\n")
    a("## 13. Reproducibility\n")
    a("Run `python -m pd_eeg verify-run --config <config> --run-id " + rid + "`; see README.md and HANDOFF.md for commands, seeds and hashes.\n")
    out = Path("reports") / f"final_report_{rid}.md"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(L))
    return out
