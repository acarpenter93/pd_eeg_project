"""Estimators, training-fold-only preprocessing, candidate libraries (guide sections 10-11).

Every transformation (imputation, missing indicators, variance filter, scaling, target standardisation) is fitted
on the data passed to fit() only, and the fitted model keeps a mapping back to the full feature schema.
"""
from __future__ import annotations

import itertools
import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import enet_path
from sklearn.neural_network import MLPRegressor
from sklearn.tree import DecisionTreeRegressor

from .utils import derive_seed, hash_obj

warnings.filterwarnings("ignore", category=ConvergenceWarning, module="sklearn")


# ------------------------------------------------------------------ preprocessing
class Preproc:
    """Median imputation, missing indicators (covariate columns only), zero-variance filter, optional scaling.

    Covariate columns can be penalty-relaxed by multiplying their standardised values (cov_boost > 1)."""

    def __init__(self, cov_mask=None, cov_boost: float = 1.0, scale: bool = True):
        self.cov_mask = cov_mask
        self.cov_boost = cov_boost
        self.scale = scale

    def fit(self, X):
        X = np.asarray(X, float)
        p = X.shape[1]
        cm = np.zeros(p, bool) if self.cov_mask is None else np.asarray(self.cov_mask, bool)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            med = np.nanmedian(X, axis=0)
        nanm = np.isnan(X)
        self.med_ = med
        self.ind_cols_ = np.where(cm & nanm.any(0))[0]
        ext = self._extend(X)
        orig = np.r_[np.arange(p), -np.ones(len(self.ind_cols_), int)]
        is_cov = np.r_[cm, np.ones(len(self.ind_cols_), bool)]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sd = ext.std(axis=0)
        keep = np.isfinite(sd) & (sd > 1e-12)
        self.keep_ = keep
        self.kept_orig_ = orig[keep]
        self.mean_ = ext[:, keep].mean(0)
        self.sd_ = np.where(sd[keep] > 0, sd[keep], 1.0) if self.scale else np.ones(keep.sum())
        self.boost_ = np.where(is_cov[keep], self.cov_boost, 1.0)
        self.n_in_ = p
        return self

    def _extend(self, X):
        Xi = np.where(np.isnan(X), self.med_, X)
        return np.hstack([Xi, np.isnan(X[:, self.ind_cols_]).astype(float)])

    def transform(self, X):
        X = np.asarray(X, float)
        Z = self._extend(X)[:, self.keep_]
        return (Z - self.mean_) / self.sd_ * self.boost_


# ------------------------------------------------------------------ heads / models
class LinearHead:
    def __init__(self, coef, intercept=0.0):
        self.coef_ = np.asarray(coef, float)
        self.intercept_ = float(intercept)

    def predict(self, Z):
        return Z @ self.coef_ + self.intercept_


class Model:
    """Preprocessing + head, predicting in ORIGINAL score units."""

    def __init__(self, pre, ymu, ysd, head, kind, info=None):
        self.pre, self.ymu, self.ysd, self.head, self.kind = pre, ymu, ysd, head, kind
        self.info = info or {}

    def predict(self, X):
        return self.head.predict(self.pre.transform(X)) * self.ysd + self.ymu

    def native_importance(self, p: int):
        """Per-original-feature native importance (zeros for removed features) and a removed mask."""
        out = np.zeros(p)
        orig = self.pre.kept_orig_
        valid = orig >= 0
        if self.kind == "elastic_net":
            out[orig[valid]] = self.head.coef_[valid]
        elif self.kind == "tree":
            out[orig[valid]] = self.head.feature_importances_[valid]
        else:
            return None, None
        removed = np.ones(p, bool)
        removed[orig[valid]] = False
        return out, removed

    def native_table(self, names: list[str]) -> dict | None:
        """Guide 12 native outputs per ORIGINAL feature. Elastic Net: signed/absolute standardized coefficient,
        absolute share (sums to 1 when any coefficient is nonzero), training-fold SD and offset of the feature, and the
        coefficient in score units per original feature unit = coef * boost / x_sd * ysd. Tree: impurity importance."""
        p = len(names)
        v, removed = self.native_importance(p)
        if v is None:
            return None
        orig = self.pre.kept_orig_
        valid = orig >= 0
        x_sd = np.full(p, np.nan); boost = np.full(p, np.nan); x_mean = np.full(p, np.nan)
        if self.pre.scale:  # unscaled (tree) preprocessing stores sd_=1, which is not a feature SD
            x_sd[orig[valid]] = self.pre.sd_[valid]
        boost[orig[valid]] = self.pre.boost_[valid]
        x_mean[orig[valid]] = self.pre.mean_[valid]
        out = dict(feature_id=list(names), value=v, removed=removed, ysd=self.ysd, x_sd=x_sd, x_mean=x_mean, cov_boost=boost)
        if self.kind == "elastic_net":
            a = np.abs(v)
            out["abs_value"] = a
            out["abs_share"] = a / a.sum() if a.sum() > 0 else np.zeros(p)
            out["coef_score_units"] = np.where(removed, 0.0, v * np.nan_to_num(boost) / np.where(removed, 1.0, x_sd) * self.ysd)
        return out

    def tree_rules(self, names: list[str]) -> str:
        """Readable decision rules with ORIGINAL-unit thresholds and leaf predictions in score units.

        Trees are fit on centred (unscaled) features: z = (x - mean) * boost, so x_threshold = t / boost + mean."""
        if self.kind != "tree":
            raise ValueError("tree_rules only for tree models")
        t = self.head.tree_
        orig = self.pre.kept_orig_
        nind = 0
        labels, mean, boost = [], self.pre.mean_, self.pre.boost_
        for j, o in enumerate(orig):
            if o >= 0:
                labels.append(names[o])
            else:
                labels.append(f"missing_indicator_{nind}"); nind += 1
        lines = []

        def walk(node, depth):
            ind = "|   " * depth
            if t.children_left[node] == t.children_right[node]:
                val = float(t.value[node].ravel()[0]) * self.ysd + self.ymu
                lines.append(f"{ind}predict {val:.3f} (score units; n_train={int(t.n_node_samples[node])})")
                return
            j = int(t.feature[node])
            thr = float(t.threshold[node]) / boost[j] + mean[j]
            lines.append(f"{ind}if {labels[j]} <= {thr:.6g}:")
            walk(t.children_left[node], depth + 1)
            lines.append(f"{ind}else:  # {labels[j]} > {thr:.6g}")
            walk(t.children_right[node], depth + 1)

        if not len(orig):
            return f"predict {self.ymu + float(t.value[0].ravel()[0]) * self.ysd:.3f} (constant: no usable features)"
        walk(0, 0)
        return "\n".join(lines)


class EnsembleModel:
    """Mean of member predictions (the primary predictive MLP). Not interchangeable with one member."""

    def __init__(self, members):
        self.members = members
        self.kind = "mlp_ensemble"
        self.info = {"epochs": [m.info.get("epochs") for m in members]}

    def predict(self, X):
        return np.mean([m.predict(X) for m in self.members], axis=0)

    def native_importance(self, p):
        return None, None


def _ystd(y):
    mu, sd = float(np.mean(y)), float(np.std(y))
    return mu, (sd if sd > 1e-12 else 1.0)


# ------------------------------------------------------------------ fitters
def fit_en_path(X, y, alphas, l1_ratio, cfg, cov_mask=None, boost=1.0):
    """One preprocessing fit + one coordinate-descent path -> a Model per alpha (same solutions as ElasticNet)."""
    en = cfg["models"]["elastic_net"]
    pre = Preproc(cov_mask, boost).fit(X)
    Z = pre.transform(X)
    mu, sd = _ystd(y)
    ys = (y - mu) / sd
    order = np.argsort(alphas)[::-1]
    a_sorted = np.asarray(alphas)[order]
    if Z.shape[1] == 0:
        coefs = np.zeros((0, len(a_sorted)))
        gaps = np.zeros(len(a_sorted))
    else:
        with warnings.catch_warnings(record=True) as wl:
            warnings.simplefilter("always")
            _, coefs, gaps = enet_path(Z, ys, l1_ratio=l1_ratio, alphas=a_sorted, max_iter=en["max_iter"], tol=en["tol"], check_input=True)
        conv_warn = any(issubclass(w.category, ConvergenceWarning) for w in wl)
    models = [None] * len(a_sorted)
    for j, oi in enumerate(order):
        models[oi] = Model(pre, mu, sd, LinearHead(coefs[:, j], 0.0), "elastic_net",
                           dict(alpha=float(a_sorted[j]), l1_ratio=l1_ratio, converged=not (Z.shape[1] and conv_warn)))
    return models


def fit_tree(X, y, params, seed, cfg, cov_mask=None, boost=1.0):
    pre = Preproc(cov_mask, boost, scale=False).fit(X)
    Z = pre.transform(X)
    mu, sd = _ystd(y)
    est = DecisionTreeRegressor(max_depth=params["max_depth"], min_samples_leaf=params["min_samples_leaf"],
                                ccp_alpha=params["ccp_alpha"], max_features=params["max_features"], random_state=seed)
    est.fit(Z if Z.shape[1] else np.zeros((len(y), 1)), (y - mu) / sd)
    return Model(pre, mu, sd, est, "tree", dict(n_leaves=int(est.get_n_leaves())))


def fit_mlp_single(X, y, params, seed, cfg, cov_mask=None, boost=1.0, bootstrap_seed=None):
    """One MLP with validation-MAE early stopping that never fits scalers on the stopping subset (guide 10.3).

    1. split the FITTING participants 80/20 (optimisation / stopping) using only this subset;
    2. fit preprocessing and target scaler on optimisation rows only; (bootstrap copies, if any, are drawn from the
       optimisation participants only so copies never straddle the boundary);
    3. train epoch-by-epoch (partial_fit) and track original-unit stopping MAE; keep the best epoch count;
    4. reinitialise and train a FRESH pipeline on all fitting participants for exactly that many epochs.
    Small-sample fallback (by sample count only): fixed `fallback_epochs`, no early stopping."""
    m = cfg["models"]["mlp"]
    n = len(y)
    rng = np.random.default_rng(derive_seed(seed, "es_split"))
    n_stop = int(round(m["early_stop_fraction"] * n))
    fallback = (n_stop < m["min_stop_participants"]) or (n - n_stop < m["min_opt_participants"])

    def draw_boot(idx, tag):
        if bootstrap_seed is None:
            return idx
        r = np.random.default_rng(derive_seed(bootstrap_seed, tag))
        return idx[r.integers(0, len(idx), len(idx))]

    def build(idx_rows):
        pre = Preproc(cov_mask, boost).fit(X[idx_rows])
        mu, sd = _ystd(y[idx_rows])
        net = MLPRegressor(hidden_layer_sizes=tuple(params["width"]), activation="relu", solver="adam", alpha=params["l2_alpha"],
                           learning_rate_init=m["learning_rate"], batch_size=min(m["batch_size"], len(idx_rows)), shuffle=True,
                           early_stopping=False, random_state=seed, max_iter=1)
        return pre, mu, sd, net

    def epochs(pre, mu, sd, net, rows, n_ep, stop_eval=None):
        Z = pre.transform(X[rows])
        if Z.shape[1] == 0:
            return 0, None
        ys = (y[rows] - mu) / sd
        best, best_ep, wait, hist = np.inf, 0, 0, []
        for ep in range(1, n_ep + 1):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                net.partial_fit(Z, ys)
            if stop_eval is not None:
                mae = stop_eval(pre, mu, sd, net)
                if mae < best - m["min_delta"]:
                    best, best_ep, wait = mae, ep, 0
                else:
                    wait += 1
                    if wait >= m["patience"]:
                        break
        return best_ep, best

    all_idx = np.arange(n)
    info = dict(fallback=bool(fallback))
    if fallback:
        n_ep = m["fallback_epochs"]
    else:
        perm = rng.permutation(n)
        stop_idx, opt_idx = np.sort(perm[:n_stop]), np.sort(perm[n_stop:])
        rows = draw_boot(opt_idx, "opt")
        pre, mu, sd, net = build(rows)

        def stop_eval(pre_, mu_, sd_, net_):
            pred = net_.predict(pre_.transform(X[stop_idx])) * sd_ + mu_
            return float(np.mean(np.abs(y[stop_idx] - pred)))

        best_ep, best = epochs(pre, mu, sd, net, rows, m["max_epochs"], stop_eval)
        n_ep = max(best_ep, 1)
        info["stop_mae"] = best
    rows = draw_boot(all_idx, "final")
    pre, mu, sd, net = build(rows)
    epochs(pre, mu, sd, net, rows, n_ep, None)
    if not hasattr(net, "coefs_"):  # all features removed: constant model
        return Model(pre, mu, sd, LinearHead(np.zeros(0), 0.0), "mlp", dict(epochs=0, **info))
    info["epochs"] = int(n_ep)
    return Model(pre, mu, sd, net, "mlp", info)


def fit_mlp(X, y, params, seeds, cfg, cov_mask=None, boost=1.0, bootstrap_seed=None):
    ms = [fit_mlp_single(X, y, params, s, cfg, cov_mask, boost, bootstrap_seed) for s in seeds]
    return ms[0] if len(ms) == 1 else EnsembleModel(ms)


# ------------------------------------------------------------------ candidate specs
def make_spec(cls, params, seeds=(0,), boot=-1, regime="full", boot_seed=None):
    core = dict(cls=cls, params=params, seeds=list(seeds), boot=boot, regime=regime)
    sid = f"{cls}-{hash_obj(core)[:12]}"
    return dict(id=sid, **core, boot_seed=boot_seed)


def _logspace(d):
    return np.logspace(d["start"], d["stop"], d["num"])


def _dedupe(specs):
    seen, out = set(), []
    for s in specs:
        k = (s["cls"], hash_obj(s["params"]), tuple(s["seeds"]), s["boot"], s["regime"])
        if k not in seen:
            seen.add(k)
            out.append(s)
    return out


def primary_specs(cls, cfg, master):
    """The fixed predictive tuning budget (60 base-learner fits per inner split for every class)."""
    m = cfg["models"]
    if cls == "elastic_net":
        return [make_spec(cls, dict(alpha=float(f"{a:.10g}"), l1_ratio=l), regime="primary")
                for a in _logspace(m["elastic_net"]["alphas"]) for l in m["elastic_net"]["l1_ratios"]]
    if cls == "tree":
        t = m["tree"]
        return [make_spec(cls, dict(max_depth=d, min_samples_leaf=l, ccp_alpha=c, max_features=f),
                          seeds=(derive_seed(master, "tree", d, l, c, f),), regime="primary")
                for d, l, c, f in itertools.product(t["max_depth"], t["min_samples_leaf"], t["ccp_alpha"], t["max_features"])]
    mc = m["mlp"]
    out = []
    for w, a in itertools.product(mc["widths"], mc["l2_alpha"]):
        seeds = [derive_seed(master, "mlp_ens", tuple(w), a, k) for k in range(mc["ensemble_seeds"])]
        out.append(make_spec(cls, dict(width=list(w), l2_alpha=a), seeds=seeds, regime="primary"))
    return out


def extended_specs(cls, cfg, master):
    """Extended 'full-regime' candidate library for multiplicity analysis (guide 11.1)."""
    L = cfg["library"]
    m = cfg["models"]
    if cls == "elastic_net":
        al = _logspace(L["elastic_net"]["alphas"])
        l1 = np.linspace(L["elastic_net"]["l1_ratios"]["start"], L["elastic_net"]["l1_ratios"]["stop"], L["elastic_net"]["l1_ratios"]["num"])
        extra = [make_spec(cls, dict(alpha=float(f"{a:.10g}"), l1_ratio=float(f"{l:.10g}")), regime="full") for a in al for l in l1]
        prim = [dict(s, regime="full") for s in primary_specs(cls, cfg, master)]
        prim = [make_spec(cls, s["params"], s["seeds"], regime="full") for s in prim]
        return _dedupe(prim + extra)
    if cls == "tree":
        t, tl = m["tree"], L["tree"]
        prod = list(itertools.product(t["max_depth"], t["min_samples_leaf"], t["ccp_alpha"], tl["max_features"], range(tl["seeds"])))
        rng = np.random.default_rng(derive_seed(master, "treelib"))
        pick = rng.choice(len(prod), size=min(tl["sample_size"], len(prod)), replace=False)
        extra = [make_spec(cls, dict(max_depth=d, min_samples_leaf=l, ccp_alpha=c, max_features=f),
                           seeds=(derive_seed(master, "treeseed", d, l, c, f, s),), regime="full")
                 for d, l, c, f, s in (prod[i] for i in sorted(pick))]
        prim = [make_spec(cls, s["params"], s["seeds"], regime="full") for s in primary_specs(cls, cfg, master)]
        return _dedupe(prim + extra)
    mc = m["mlp"]
    out = []
    for w, a in itertools.product(mc["widths"], mc["l2_alpha"]):
        for k in range(L["mlp"]["seeds"]):
            out.append(make_spec(cls, dict(width=list(w), l2_alpha=a), seeds=(derive_seed(master, "mlp_lib", tuple(w), a, k),), regime="full"))
    return out


def structural_key(spec):
    p = dict(spec["params"])
    return hash_obj(p)


def boot_specs(cls, top_specs, n_recipes, master, tag):
    """Bootstrap/seed recipes of the top structural settings (symmetric diversity regime)."""
    out = []
    for s in top_specs:
        for b in range(n_recipes):
            bs = derive_seed(master, "bootrecipe", tag, structural_key(s), b)
            seeds = (bs,) if cls != "elastic_net" else (0,)
            out.append(make_spec(cls, s["params"], seeds=seeds, boot=b, regime=tag, boot_seed=bs))
    return out


def complexity_key(spec):
    """Smaller = simpler (used only for numerical ties): EN larger alpha; tree shallower/larger leaves; MLP smaller."""
    p = spec["params"]
    if spec["cls"] == "elastic_net":
        return (-p["alpha"], -p["l1_ratio"])
    if spec["cls"] == "tree":
        return (p["max_depth"], -p["min_samples_leaf"], -p["ccp_alpha"], p["max_features"])
    return (sum(p["width"]), -p["l2_alpha"])


def fit_specs(specs, X, y, cfg, split_key, cov_mask=None, boost=1.0):
    """Fit many specs on (X,y). EN specs sharing (l1, bootstrap) share one preprocessing fit and one path.
    Returns {spec_id: Model | Exception}."""
    out = {}
    groups = {}
    n = len(y)
    for s in specs:
        if s["cls"] == "elastic_net":
            groups.setdefault((s["params"]["l1_ratio"], s["boot"], s["boot_seed"]), []).append(s)
    for (l1, boot, bseed), ss in groups.items():
        try:
            if boot >= 0:
                r = np.random.default_rng(derive_seed(bseed, split_key))
                idx = r.integers(0, n, n)
            else:
                idx = np.arange(n)
            ms = fit_en_path(X[idx], y[idx], [s["params"]["alpha"] for s in ss], l1, cfg, cov_mask, boost)
            for s, m in zip(ss, ms):
                out[s["id"]] = m
        except Exception as e:  # recorded as a failed candidate, never silently valid
            for s in ss:
                out[s["id"]] = e
    for s in specs:
        if s["cls"] == "elastic_net":
            continue
        try:
            bseed = None if s["boot"] < 0 else derive_seed(s["boot_seed"], split_key)
            if s["cls"] == "tree":
                if s["boot"] >= 0:
                    idx = np.random.default_rng(bseed).integers(0, n, n)
                else:
                    idx = np.arange(n)
                out[s["id"]] = fit_tree(X[idx], y[idx], s["params"], s["seeds"][0], cfg, cov_mask, boost)
            else:
                out[s["id"]] = fit_mlp(X, y, s["params"], s["seeds"], cfg, cov_mask, boost, bootstrap_seed=bseed)
        except Exception as e:
            out[s["id"]] = e
    return out
