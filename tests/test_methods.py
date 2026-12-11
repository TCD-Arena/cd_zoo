"""Edge cases of single wrappers (fast, no downloads)."""
import numpy as np
import pandas as pd
import pytest
from omegaconf import OmegaConf

from methods.var import run_var


def _var_cfg(**kw):
    return OmegaConf.merge(OmegaConf.load("config/method/var.yaml"), kw)


def _series(seed=0, T=400):
    """x0 -> x1 at lag 1."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, 3))
    X[1:, 1] += 0.8 * X[:-1, 0]
    return pd.DataFrame(X)


@pytest.mark.parametrize("base_on", ["coefficients", "p_values"])
def test_var_base_on(base_on):
    X = _series()
    for data in (X, X.to_numpy().T):                          # DataFrame (time, vars), ndarray (vars, time)
        lagged, instant = run_var(data, _var_cfg(base_on=base_on))
        assert instant is None and lagged.shape == (3, 3, 3) and np.isfinite(lagged).all()
        assert lagged[1, 0, 0] == lagged.max()                # [effect, cause, lag - 1]
    if base_on == "p_values":
        assert lagged.min() >= 0 and lagged.max() <= 1


def test_var_rejects_unknown_base_on():
    with pytest.raises(ValueError, match="base_on"):
        run_var(_series(), _var_cfg(base_on="pvalues"))


@pytest.mark.parametrize("T, windows", [(500, None), (1000, 1), (1200, 2), (1800, 3)])
def test_cp_windows_of_long_series(T, windows):
    torch = pytest.importorskip("torch")
    from methods.causal_pretraining import reshape_long_ts

    sample, corr = reshape_long_ts(torch.zeros(1, T, 5), torch.zeros(1, 5, 15))
    assert sample.shape == ((1, T, 5) if windows is None else (windows, 600, 5))
    assert corr.shape[0] == sample.shape[0]


def test_varma_lingam_fallback_has_all_lags():
    from methods.varma_lingam import run_varma_lingam

    cfg = OmegaConf.load("config/method/varma_lingam.yaml")
    lagged, instant = run_varma_lingam(pd.DataFrame(np.ones((5, 3))), cfg)   # constant data: the fit fails
    assert lagged.shape == (3, 3, cfg.order[0]) and instant.shape == (3, 3)


def test_lingam_criterion_defaults_are_null():
    for name in ("varlingam", "varma_lingam"):
        assert OmegaConf.load(f"config/method/{name}.yaml").criterion is None
