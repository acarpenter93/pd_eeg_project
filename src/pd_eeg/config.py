"""Config loading (with `extends`), validation, hashing, paths, profile separation."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .utils import hash_obj

REQUIRED_REAL = ["group_column", "pd_group_value", "target_column", "target_definition",
                 "target_instrument", "clinical_table", "clinical_join_keys"]


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(path) -> dict:
    path = Path(path)
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    if "extends" in cfg:
        base = load_config(path.parent / cfg.pop("extends"))
        cfg = _merge(base, cfg)
    cfg["_path"] = str(path)
    validate_config(cfg)
    return cfg


def validate_config(cfg: dict) -> None:
    assert cfg["project"]["seed"] == int(cfg["project"]["seed"])
    cv = cfg["cv"]
    assert cv["outer_folds"] >= 2 and cv["inner_folds"] >= 2 and cv["outer_repeats"] >= 1
    r = cfg["rashomon"]
    assert r["epsilon_main"] in r["epsilon_sweep"], "epsilon_main must be in the sweep"
    assert all(e > 0 for e in r["epsilon_sweep"])
    p = cfg["preprocessing"]
    assert p["epoch_overlap_seconds"] < p["epoch_seconds"]
    assert abs(p["epoch_seconds"] * p["target_sfreq_hz"] - round(p["epoch_seconds"] * p["target_sfreq_hz"])) < 1e-9
    bands = cfg["features"]["bands"]
    edges = sorted(bands.values())
    for a, b in zip(edges[:-1], edges[1:]):
        assert abs(a[1] - b[0]) < 1e-9, "bands must tile contiguously"
    assert edges[0][0] >= p["highpass_hz"] - 1e-9 and edges[-1][1] <= p["lowpass_hz"] + 1e-9
    assert set(cfg["models"]["classes"]) <= {"elastic_net", "tree", "mlp"}
    assert set(cfg["models"]["matrices"]) <= {"channel", "region", "band"}
    ext = cfg["extensions"]
    assert not ext["walking_transfer"] and not ext["personalization"], "out of scope"


def real_data_blockers(cfg: dict) -> list[str]:
    """Unknown semantics stay null and block dependent real-data stages."""
    if cfg["project"]["profile"] == "synthetic_smoke":
        return []
    d = cfg["data"]
    return [k for k in REQUIRED_REAL if d.get(k) in (None, "", [])]


def config_hash(cfg: dict) -> str:
    c = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return hash_obj(c)


def profile(cfg: dict) -> str:
    return cfg["project"]["profile"]


def derived_dir(cfg: dict, variant: str = "standard") -> Path:
    return Path("data/derived") / profile(cfg) / variant


def metadata_dir(cfg: dict) -> Path:
    return Path("data/metadata") / profile(cfg)


def run_dir(cfg: dict, run_id: str | None = None) -> Path:
    rid = run_id or default_run_id(cfg)
    return Path("artifacts") / rid


def default_run_id(cfg: dict) -> str:
    return f"{profile(cfg)}_{config_hash(cfg)[:8]}"
