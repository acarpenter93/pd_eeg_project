import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from pd_eeg.analysis import metrics_table
from pd_eeg.explain import grouped_permutation, permutation_bank, select_subset
from pd_eeg.predict import repeated_cv_metrics
from pd_eeg.rashomon import membership_flags
from pd_eeg.stability import (adjusted_jaccard, h4_coverage, important_flags, jaccard, pairwise_agreement, spearman_safe, top_set)
from pd_eeg.statistics import h1_skill, permutation_pvalue


class Rec:
    """Frozen 'model' that records the matrices it is asked to predict."""
    def __init__(self, f): self.f, self.seen = f, []
    def predict(self, X): self.seen.append(X.copy()); return self.f(X)


def test_rashomon_membership_boundaries_and_monotone():
    L = np.array([1.0, 1.05, 1.0500001, 1.10, np.nan, 2.0])
    m05 = membership_flags(L, 1.0, 0.05)
    assert m05.tolist() == [True, True, False, False, False, False]    # exact boundary included, nan excluded
    prev = np.zeros(len(L), bool)
    for e in (0.025, 0.05, 0.10, 0.15, 1.5):
        cur = membership_flags(L, 1.0, e)
        assert (cur | ~prev).all()                                     # nested as epsilon grows
        prev = cur


def test_grouped_permutation_same_rows_and_untouched_columns():
    n, p = 12, 6
    X = np.arange(n * p, dtype=float).reshape(n, p)
    y = np.zeros(n)
    rec = Rec(lambda X: X[:, 0])
    perm = permutation_bank(1, "e", "m", 0, 0, "l", 4, n)
    grouped_permutation({"m": rec}, X, y, {"g": [0, 2, 3]}, perm)
    Xs = rec.seen[1]                                                   # stacked R*n rows (call 0 is the unpermuted baseline)
    for k in range(4):
        blk = Xs[k * n:(k + 1) * n]
        for c in (0, 2, 3):
            assert np.array_equal(blk[:, c], X[perm[k], c])
        # identical row permutation across every column of the group (rows stay intact)
        assert np.array_equal(blk[:, [0, 2, 3]], X[perm[k]][:, [0, 2, 3]])
        for c in (1, 4, 5):
            assert np.array_equal(blk[:, c], X[:, c])


def test_importance_sign_informative_positive_and_negatives_kept():
    rng = np.random.default_rng(0)
    n = 60
    x0 = rng.standard_normal(n); x1 = rng.standard_normal(n)
    y = 3 * x0
    X = np.c_[x0, x1]
    m = Rec(lambda X: 3 * X[:, 0])
    perm = permutation_bank(1, "e", "m", 0, 0, "l", 30, n)
    d, sd, base = grouped_permutation({"m": m}, X, y, {"informative": [0], "noise": [1]}, perm)
    imp = d.mean(2)[0]
    assert imp[0] > 0 and abs(imp[1]) < 1e-12
    # a model that predicts the WRONG thing can improve on permutation -> negative importance must be preserved (not clipped)
    yb = np.array([10., 0, 0, 0]); Xb = np.array([[0.], [0], [0], [10.]])
    mb = Rec(lambda X: X[:, 0]); pb = permutation_bank(1, "e", "m", 0, 0, "l2", 3000, 4)
    db, _, _ = grouped_permutation({"m": mb}, Xb, yb, {"g": [0]}, pb)
    assert db.mean() < 0


def test_grouped_not_equal_sum_of_atomic_for_interaction():
    rng = np.random.default_rng(0)
    n = 200
    X = rng.choice([-1., 1.], size=(n, 2)); y = X[:, 0] * X[:, 1]
    m = Rec(lambda X: X[:, 0] * X[:, 1])
    perm = permutation_bank(1, "e", "m", 0, 0, "l", 300, n)
    d, _, _ = grouped_permutation({"m": m}, X, y, {"a": [0], "b": [1], "ab": [0, 1]}, perm)
    imp = d.mean(2)[0]
    assert abs(imp[2] - (imp[0] + imp[1])) > 0.05                     # joint permutation of a group != sum of atomic importances


def test_metric_edge_cases():
    assert np.isnan(jaccard(frozenset(), frozenset()))                # empty-empty undefined
    assert jaccard(frozenset(), frozenset({1})) == 0.0
    assert np.isnan(spearman_safe([1, 1, 1], [1, 2, 3]))              # constant vector -> undefined, never 1
    assert top_set(np.array([0., -1., 0.]), 3) == frozenset()         # all-nonpositive -> empty top set
    assert np.isnan(adjusted_jaccard(0.5, 1.0))
    r = pairwise_agreement(np.zeros((4, 5)), 2, 100, 100, 0)
    assert np.isnan(r["J_obs"]) and r["valid_pair_frac"] == 0.0       # two all-zero explanations are NOT perfectly stable
    assert important_flags(np.array([1.0]), np.array([1.0]), 0.0, 0.01).tolist() == [False]   # Monte-Carlo stability check fails
    assert important_flags(np.array([1.0]), np.array([0.1]), 0.0, 0.01).tolist() == [True]    # both criteria met
    P = pd.DataFrame(dict(participant_id=["a", "b"], repeat=0, y_true=[1., 1.], y_pred=[1., 1.], training_mean_prediction=1.0, training_median_prediction=1.0))
    met = repeated_cv_metrics(P)
    assert np.isnan(met["skill_vs_mean"])                             # zero denominator stays undefined
    assert len(select_subset(pd.DataFrame(dict(candidate_id=[], loss=[])), {}, 5)) == 0


def test_repeated_cv_metrics_hand_worked():
    # participant a: errors 2 (repeat0), 4 (repeat1) -> mean 3 ; b: errors 1, 1 -> mean 1 ; MAE = 2 (NOT using averaged predictions)
    rows = []
    for r, (pa, pb) in enumerate([(8., 11.), (6., 9.)]):
        rows += [dict(participant_id="a", repeat=r, y_true=10., y_pred=pa, training_mean_prediction=0., training_median_prediction=0.),
                 dict(participant_id="b", repeat=r, y_true=10., y_pred=pb, training_mean_prediction=0., training_median_prediction=0.)]
    m = repeated_cv_metrics(pd.DataFrame(rows))
    assert m["MAE"] == pytest.approx(2.0)
    assert m["MAE"] != pytest.approx(np.mean([abs(10 - 7.), abs(10 - 10.)]))   # averaging predictions would give 1.5
    assert m["RMSE"] == pytest.approx(np.sqrt(np.mean([(2**2 + 4**2) / 2, (1 + 1) / 2])))


def test_h4_coverage_vs_containment():
    en = np.array([[0.0] * 5, [1.0] * 5])
    mlp = np.array([[0.5, 0.5, 0.5, 0.5, 2.0]])                      # 4 of 5 coordinates inside
    r = h4_coverage(en, mlp, 1.0)
    assert r["coverage"][0] == pytest.approx(0.8) and not r["containment"][0]
    assert r["distance"][0] == pytest.approx(0.2)
    assert not h4_coverage(en[:0], mlp, 1.0)["evaluable"]


def test_permutation_pvalue_and_max_statistic():
    assert permutation_pvalue(0.5, [0.1, 0.2, 0.9, 0.5]) == pytest.approx((1 + 2) / 5)
    assert permutation_pvalue(2.0, [0.1] * 9) == pytest.approx(1 / 10)  # +1 correction: never 0
    P = pd.DataFrame([dict(feature_matrix=m, model_class="elastic_net", repeat=0, participant_id=pid, y_true=10., y_pred=10. - e,
                           training_mean_prediction=0., training_median_prediction=0.)
                      for m, e in (("channel", 5.), ("band", 2.)) for pid in "ab"])
    st = h1_skill(P, dict(classes=["elastic_net"], matrices=["channel", "band"]), 1, baseline="mean")
    assert st["T"] == pytest.approx(max(1 - 5 / 10, 1 - 2 / 10)) and st["n_procedures"] == 2


def test_h1_shuffled_target_changes_strata_and_models(cfg, tmp_path):
    from pd_eeg.jobs import get_manifest, shuffled_target
    from conftest import make_ctx
    ctx = make_ctx(cfg)
    yp = shuffled_target(ctx, "h1y", 0)
    assert sorted(yp) == sorted(ctx.y) and not np.array_equal(yp, ctx.y)
    m0, m1 = get_manifest(cfg, ctx), get_manifest(cfg, ctx, y=yp)
    assert m0["repeats"][0][0]["test"] != m1["repeats"][0][0]["test"]


def test_resume_does_not_duplicate_rows(cfg, tmp_path):
    from pd_eeg.jobs import get_manifest
    from pd_eeg.predict import predict_partition
    from conftest import make_ctx
    ctx = make_ctx(cfg); man = get_manifest(cfg, ctx)
    d = tmp_path / "p"
    a = predict_partition(ctx, "channel", "elastic_net", 0, 0, ctx.y, man, d, "rid", "t")
    b = predict_partition(ctx, "channel", "elastic_net", 0, 0, ctx.y, man, d, "rid", "t")
    pd.testing.assert_frame_equal(a, b)
    assert not a.duplicated(["participant_id"]).any()


def test_optional_isolation_core_imports_without_fooof():
    code = ("import sys; sys.modules['fooof']=None; import pd_eeg.cli, pd_eeg.jobs, pd_eeg.report, pd_eeg.figures; "
            "assert 'pd_eeg.biomarkers' not in sys.modules; print('ok')")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and "ok" in r.stdout, r.stderr


def test_optional_spectral_fit_known_exponent_and_peakless_missing():
    pytest.importorskip("fooof")
    from pd_eeg.biomarkers import fit_spectrum
    f = np.arange(1, 45.01, 0.25)
    g = 0.8 * np.exp(-0.5 * ((f - 10) / 1.2) ** 2)
    r = fit_spectrum(f, 10 ** (-10 - 1.5 * np.log10(f) + g))
    assert r["exponent"] == pytest.approx(1.5, abs=0.1) and r["paf_hz"] == pytest.approx(10.0, abs=0.3)
    r0 = fit_spectrum(f, 10 ** (-10 - 1.5 * np.log10(f)))
    assert np.isnan(r0["paf_hz"]) and r0["paf_hz"] != 0.0            # no peak -> missing, not 0 Hz


def test_frozen_protocol_prevents_silent_edits(tmp_path, monkeypatch, cfg):
    from pd_eeg import cli
    rd = tmp_path / "run"; rd.mkdir()
    (rd / "run_manifest.json").write_text(json.dumps(dict(config_hash="other", cohort_hash=None, feature_schema_hash=None)))
    with pytest.raises(SystemExit):
        cli.check_manifest(cfg, rd)
