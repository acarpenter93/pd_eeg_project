import numpy as np
import pandas as pd
import pytest

from pd_eeg.config import load_config
from pd_eeg.context import Ctx


@pytest.fixture(scope="session")
def cfg():
    return load_config("configs/smoke.yaml")


def make_ctx(cfg, n=36, p=12, seed=0, informative=(0,)):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, p))
    y = 30 + 8 * X[:, list(informative)].sum(1) + rng.standard_normal(n) * 2
    names = [f"eeg__ch{i // 6}__{['delta','theta','alpha','low_beta','high_beta','gamma'][i % 6]}__logabs" for i in range(p)]
    meta = pd.DataFrame(dict(matrix="channel", feature_id=names, representation="log10_absolute",
                             channel=[f"ch{i // 6}" for i in range(p)], region=["frontal" if i < 6 else "central" for i in range(p)],
                             band=[['delta','theta','alpha','low_beta','high_beta','gamma'][i % 6] for i in range(p)]))
    ids = np.array([f"sub-{i:03d}" for i in range(n)])
    return Ctx(cfg, 123, "standard", ids, y, {"channel": (X, names)}, meta, None, [])


@pytest.fixture()
def ctx(cfg):
    return make_ctx(cfg)
