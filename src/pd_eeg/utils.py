"""Seeds, hashing, atomic IO, status tracking."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd


def derive_seed(master: int, *ids) -> int:
    """Stable 32-bit child seed from explicit identifiers (never Python hash())."""
    s = "|".join(str(i) for i in (master,) + tuple(ids))
    return int.from_bytes(hashlib.sha256(s.encode()).digest()[:4], "big")


def rng_for(master: int, *ids) -> np.random.Generator:
    return np.random.default_rng(derive_seed(master, *ids))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def hash_obj(obj) -> str:
    return sha256_bytes(json.dumps(obj, sort_keys=True, default=str).encode())


def hash_ids(ids) -> str:
    return sha256_bytes("\n".join(sorted(map(str, ids))).encode())[:16]


def hash_array(a: np.ndarray, decimals: int | None = None) -> str:
    a = np.asarray(a, dtype=float)
    if decimals is not None:
        a = np.round(a, decimals)
    return sha256_bytes(np.ascontiguousarray(a).tobytes())[:16]


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_write_bytes(path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path, obj) -> None:
    atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=True, default=_json_default).encode())


def read_json(path):
    with open(path) as fh:
        return json.load(fh)


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def write_parquet(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    os.replace(tmp, path)


def write_tsv(df: pd.DataFrame, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, sep="\t", index=False)
    os.replace(tmp, path)


def assert_unique_keys(df: pd.DataFrame, keys: list[str], name: str = "table") -> None:
    dup = df.duplicated(keys, keep=False)
    if dup.any():
        raise AssertionError(f"{name}: {int(dup.sum())} rows violate unique key {keys}")


# ---------------------------------------------------------------- status tracking
class Status:
    """status.json: pending/running/complete/failed/not_applicable per stage + implemented flags."""

    VALID = {"pending", "running", "complete", "failed", "not_applicable"}

    def __init__(self, run_dir):
        self.path = Path(run_dir) / "status.json"
        self.data = read_json(self.path) if self.path.exists() else {}

    def set(self, stage: str, state: str, **extra) -> None:
        assert state in self.VALID, state
        if self.path.exists():  # re-read: other processes / Status objects may have updated other stages
            self.data = read_json(self.path)
        self.data[stage] = {"state": state, **extra}
        write_json(self.path, self.data)

    def get(self, stage: str) -> str:
        if self.path.exists():
            self.data = read_json(self.path)
        return self.data.get(stage, {}).get("state", "pending")


def set_blas_threads(n: int = 1) -> None:
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[var] = str(n)
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(n)
    except Exception:  # pragma: no cover
        pass
