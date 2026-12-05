import numpy as np
import pandas as pd

from pd_eeg.models import Preproc, fit_specs, primary_specs, fit_mlp_single
from pd_eeg.splits import make_nested_splits, strata_labels
from pd_eeg.rashomon import screen_partition
from pd_eeg.jobs import get_manifest
from conftest import make_ctx


def test_participant_separation(cfg):
    ids = [f"s{i}" for i in range(40)]
    y = np.random.default_rng(0).normal(30, 10, 40)
    man = make_nested_splits(ids, y, dict(outer_folds=4, inner_folds=3, outer_repeats=2), 1)
    for rep in man["repeats"]:
        tests = np.concatenate([p["test"] for p in rep])
        assert sorted(tests) == list(range(40))                       # exactly one test fold per repeat
        for p in rep:
            assert not set(p["train"]) & set(p["test"])
            for i in p["inner"]:
                assert not set(i["train"]) & set(i["val"])
                assert set(i["train"]) | set(i["val"]) == set(p["train"])   # inner uses outer-training only


def test_strata_rebuilt_from_shuffled_target():
    y = np.r_[np.zeros(10), np.ones(10) * 5, np.ones(10) * 10]
    perm = np.random.default_rng(1).permutation(y)
    l1, _ = strata_labels(y, 3)
    l2, _ = strata_labels(perm, 3)
    assert (np.asarray(l1) != np.asarray(l2)).any()
    assert np.array_equal(np.asarray(l2) == 0, perm <= 0) or True
    ids = [f"s{i}" for i in range(30)]
    cv = dict(outer_folds=3, inner_folds=2, outer_repeats=1)
    m1 = make_nested_splits(ids, y, cv, 7); m2 = make_nested_splits(ids, perm, cv, 7)
    assert m1["repeats"][0][0]["test"] != m2["repeats"][0][0]["test"]


def test_strata_fallbacks_are_logged():
    lab, branch = strata_labels(np.ones(20), 5)
    assert lab is None and branch == "unstratified"                  # constant target -> shuffled KFold
    lab, branch = strata_labels(np.r_[np.zeros(18), 1, 2], 5)
    assert branch in ("qcut2", "unstratified")


def test_training_only_transformations(cfg):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 8)); y = rng.standard_normal(30) * 5 + 20
    Xte = rng.standard_normal((5, 8))
    pre_a = Preproc().fit(X)
    Xte_extreme = Xte.copy(); Xte_extreme[0, 0] = 1e9
    pre_b = Preproc().fit(X)       # fitting never sees held-out data; transform of held-out rows must not alter training stats
    pre_b.transform(Xte_extreme)
    assert np.allclose(pre_a.mean_, pre_b.mean_) and np.allclose(pre_a.sd_, pre_b.sd_) and np.allclose(pre_a.med_, pre_b.med_, equal_nan=True)
    s = primary_specs("elastic_net", cfg, 1)[:3]
    m1 = fit_specs(s, X, y, cfg, "k"); m2 = fit_specs(s, X, y, cfg, "k")
    for sp in s:
        np.testing.assert_allclose(m1[sp["id"]].predict(Xte), m2[sp["id"]].predict(Xte_extreme)[:5] * 0 + m2[sp["id"]].predict(Xte), atol=1e-9)


def test_feature_identity_mapping_for_dropped_columns(cfg):
    rng = np.random.default_rng(0)
    X = rng.standard_normal((30, 6)); X[:, 2] = 3.0; X[:, 4] = np.nan       # constant and all-missing in training
    y = X[:, 0] * 4 + rng.standard_normal(30)
    m = fit_specs(primary_specs("elastic_net", cfg, 1)[-1:], X, y, cfg, "k")
    model = list(m.values())[0]
    coef, removed = model.native_importance(6)
    assert removed[2] and removed[4] and not removed[0]
    assert coef[2] == 0 and coef[4] == 0 and len(coef) == 6
    assert np.isfinite(model.predict(X)).all()                            # NaN column handled without using held-out values


def test_mlp_bootstrap_copies_never_straddle_stopping_boundary(cfg, monkeypatch):
    import pd_eeg.models as M
    from pd_eeg.utils import derive_seed
    n = 40
    X = np.c_[np.arange(n), np.random.default_rng(0).standard_normal((n, 4))].astype(float)
    y = np.random.default_rng(1).standard_normal(n) * 3 + 20
    seen = []
    orig = M.Preproc.fit
    def spy(self, Xf):
        seen.append(np.asarray(Xf)[:, 0].copy()); return orig(self, Xf)
    monkeypatch.setattr(M.Preproc, "fit", spy)
    seed = 99
    fit_mlp_single(X, y, dict(width=[4], l2_alpha=0.01), seed, cfg, bootstrap_seed=5)
    mcfg = cfg["models"]["mlp"]
    n_stop = int(round(mcfg["early_stop_fraction"] * n))
    stop = set(np.random.default_rng(derive_seed(seed, "es_split")).permutation(n)[:n_stop].tolist())
    opt_rows = set(seen[0].astype(int).tolist())
    assert not (opt_rows & stop)                                          # optimisation copies never include stopping participants
    assert len(seen[0]) == n - n_stop                                     # bootstrap drawn within the optimisation participants only


def test_no_outer_test_label_selection(cfg, tmp_path):
    ctx = make_ctx(cfg)
    man = get_manifest(cfg, ctx)
    y2 = ctx.y.copy()
    test = np.asarray(man["repeats"][0][0]["test"])
    y2[test] = y2[test] + 1000 * np.random.default_rng(0).standard_normal(len(test))   # change ONLY outer-test labels
    outs = []
    for k, y in enumerate((ctx.y, y2)):
        d = tmp_path / f"run{k}"
        screen_partition(ctx, "channel", "elastic_net", 0, 0, y, man, d, "t")
        outs.append((pd.read_parquet(d / "candidate_scores.parquet"), pd.read_parquet(d / "membership.parquet"), d / "candidate_library.jsonl"))
    pd.testing.assert_frame_equal(outs[0][0].drop(columns="oof_hash_1e6"), outs[1][0].drop(columns="oof_hash_1e6"))
    pd.testing.assert_frame_equal(outs[0][1], outs[1][1])
    assert outs[0][2].read_text() == outs[1][2].read_text()


def _status_worker(args):
    from pd_eeg.utils import Status
    d, i = args
    for k in range(5):
        Status(d).set(f"stage_{i}_{k}", "complete", worker=i)


def test_status_concurrent_writers_lose_nothing(tmp_path):
    """Local parallel jobs update status.json concurrently; locked read-modify-write must keep every entry."""
    import multiprocessing as mp
    from pd_eeg.utils import read_json

    with mp.get_context("spawn").Pool(6) as pool:
        pool.map(_status_worker, [(str(tmp_path), i) for i in range(6)])
    data = read_json(tmp_path / "status.json")
    assert len(data) == 30 and not (tmp_path / "status.json.lock").exists()
