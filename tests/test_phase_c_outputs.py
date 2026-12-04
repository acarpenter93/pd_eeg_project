"""Phase C components: adjacency graph, neighbour annotation, native exports, range/ensemble tables, QC plots."""
import copy
import json
import re

import numpy as np
import pandas as pd
import pytest

from pd_eeg.analysis import primary_ensemble_summary, range_violation_table, sensor_relation
from pd_eeg.features import neighbour_set, sensor_adjacency
from pd_eeg.models import fit_en_path, fit_tree
from pd_eeg.qc_plots import make_qc_plots, select_examples


# ------------------------------------------------------------------ adjacency
def test_adjacency_uses_geometry_not_numbering():
    # E1..E4 on a line, numbered out of spatial order (E1 E3 E2 E4); unequal gaps 1.0/1.1/1.2 cm avoid ties
    pos = {"E1": [0.000, 0, 0], "E3": [0.010, 0, 0], "E2": [0.021, 0, 0], "E4": [0.033, 0, 0]}
    adj = sensor_adjacency(["E1", "E2", "E3", "E4"], pos, k=1)
    nb = neighbour_set(adj)
    assert frozenset(("E1", "E3")) in nb and frozenset(("E3", "E2")) in nb and frozenset(("E2", "E4")) in nb
    assert frozenset(("E1", "E2")) not in nb                    # consecutive numbers, not neighbours
    assert (adj.distance_m > 0).all()
    assert len(adj) == len(nb)                                  # each undirected edge once


def test_adjacency_symmetric_and_validates():
    rng = np.random.default_rng(0)
    names = [f"c{i}" for i in range(20)]
    pos = {n: rng.normal(size=3).tolist() for n in names}
    adj = sensor_adjacency(names, pos, k=3)
    deg = pd.concat([adj.channel_a, adj.channel_b]).value_counts()
    assert deg.min() >= 3                                       # union of kNN: everyone keeps its own k neighbours
    with pytest.raises(RuntimeError):
        sensor_adjacency(names, {**pos, "c0": [np.nan, 0, 0]}, k=3)
    with pytest.raises(ValueError):
        sensor_adjacency(names, pos, k=20)
    assert sensor_adjacency(names, None, k=3).empty


def test_sensor_relation_flags():
    nb = {frozenset(("Fz", "FCz"))}
    same, neigh = sensor_relation(["Fz", "Fz", "Fz", None], ["FCz", "Fz", "Oz", "Fz"], nb)
    assert same[:3] == [False, True, False] and np.isnan(same[3])
    assert neigh[:3] == [True, False, False] and np.isnan(neigh[3])
    _, unknown = sensor_relation(["Fz"], ["Oz"], None)
    assert np.isnan(unknown[0])                                  # no graph -> unknown, never guessed


# ------------------------------------------------------------------ native exports
def test_en_coefficients_in_score_units_reproduce_predictions(cfg):
    rng = np.random.default_rng(1)
    n = 60
    X = np.c_[rng.normal(-12, 0.5, n), rng.normal(0.2, 0.05, n), rng.normal(5, 3, n)]   # very different feature scales
    y = 20 + 6 * (X[:, 0] + 12) / 0.5 - 30 * (X[:, 1] - 0.2) + rng.normal(0, 1, n)
    m = fit_en_path(X, y, [1e-3], 0.5, cfg)[0]
    tab = m.native_table(["a", "b", "c"])
    assert tab["abs_share"].sum() == pytest.approx(1.0)
    base = m.predict(X[:5])
    for j in range(3):
        Xp = X[:5].copy(); Xp[:, j] += 1.0                      # one ORIGINAL unit
        np.testing.assert_allclose(m.predict(Xp) - base, tab["coef_score_units"][j], rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(tab["x_sd"], X.std(axis=0), rtol=1e-10)


def test_tree_rules_original_unit_thresholds(cfg):
    rng = np.random.default_rng(2)
    n = 80
    X = np.c_[rng.uniform(90, 110, n), rng.normal(0, 1, n)]
    y = np.where(X[:, 0] > 100.0, 40.0, 10.0)
    m = fit_tree(X, y, dict(max_depth=1, min_samples_leaf=5, ccp_alpha=0.0, max_features=1.0), 0, cfg)
    txt = m.tree_rules(["eeg__Fz__alpha__logabs", "eeg__Oz__beta__rel"])
    thr = float(re.search(r"if eeg__Fz__alpha__logabs <= ([-0-9.e+]+):", txt).group(1))
    lo, hi = X[X[:, 0] <= 100, 0].max(), X[X[:, 0] > 100, 0].min()
    assert lo <= thr <= hi                                      # threshold in ORIGINAL units, between the two classes
    leaves = [float(v) for v in re.findall(r"predict ([-0-9.]+)", txt)]
    assert sorted(leaves) == pytest.approx([10.0, 40.0])        # leaf predictions in score units
    assert np.isnan(m.native_table(["a", "b"])["x_sd"]).all()   # unscaled tree: no fake SD reported


# ------------------------------------------------------------------ tables
def test_range_violation_table():
    P = pd.DataFrame(dict(feature_matrix="channel", model_class="mlp", participant_id=["a", "b", "c", "a"],
                          y_pred=[-3.0, 50.0, 140.0, 10.0]))
    P["out_of_instrument_range"] = (P.y_pred < 0) | (P.y_pred > 132)
    t = range_violation_table(P, [0, 132]).iloc[0]
    assert (t.n_below_min, t.n_above_max, t.n_participants_ever_out) == (1, 1, 2)
    assert t.frac_out_of_range == pytest.approx(0.5) and not t.clipped


def test_primary_ensemble_summary_only_uses_ensemble_rows(cfg):
    rows = []
    for cid, val in [("PRIMARY_ENSEMBLE", 2.0), ("m1", 9.0), ("m2", -9.0)]:
        for f in range(3):
            rows.append(dict(candidate_id=cid, feature_matrix="channel", repeat=0, outer_fold=f, explanation_level="band",
                             group_id="alpha", importance_mean=val, permutation_se=0.1, model_test_mae=5.0, mean_baseline_test_mae=6.0))
    per, s = primary_ensemble_summary(pd.DataFrame(rows), cfg)
    assert len(per) == 3 and len(s) == 1
    assert s.median_importance.iloc[0] == pytest.approx(2.0) and s.frac_partitions_important.iloc[0] == 1.0


# ------------------------------------------------------------------ QC plots
def test_qc_example_selection_is_deterministic_and_keeps_all_failures():
    recs = [dict(participant_id=p, failure=f) for p, f in
            [("sub-009", None), ("sub-002", "units"), ("sub-001", None), ("sub-005", None), ("sub-003", None), ("sub-007", "dur")]]
    sel = select_examples(recs, 3)
    assert sel == [("sub-001", "example"), ("sub-003", "example"), ("sub-005", "example"),
                   ("sub-002", "failure"), ("sub-007", "failure")]


def test_qc_plots_written(tmp_path, monkeypatch, cfg):
    c = copy.deepcopy(cfg)
    c["project"]["profile"] = "fixture"
    monkeypatch.chdir(tmp_path)
    q = tmp_path / "data/metadata/fixture/qc_standard"
    q.mkdir(parents=True)
    f = list(np.arange(1, 46, 0.5))
    for pid, fail in [("sub-001", None), ("sub-002", "too_few_eeg_channels")]:
        rec = dict(participant_id=pid, failure=fail, runs=[dict(psd_raw=(f, [1e-11] * len(f)))],
                   psd_clean=None if fail else (f, [1e-12] * len(f)))
        (q / f"{pid}.json").write_text(json.dumps(rec))
    st = make_qc_plots(c, "standard")
    assert st["psd_sub-001"] == "done" and st["psd_sub-002"] == "done"
    assert st["sensor_regions"].startswith("skipped")           # features not built in this fixture
    out = tmp_path / "figures/qc_fixture_standard"
    assert (out / "psd_raw_vs_clean_sub-001.png").exists() and (out / "data/psd_raw_vs_clean_sub-002.csv").exists()
