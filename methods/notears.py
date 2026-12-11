import networkx as nx
import numpy as np


def run_notears(data_sample, cfg):
    """
    NOTEARS (Zheng et al., NeurIPS 2018) for i.i.d. observational data: linear
    SEM with least-squares loss, L1 penalty and the smooth acyclicity constraint
    ``h(W) = tr(exp(W∘W)) - d = 0``, solved by augmented Lagrangian.

    Implementation: the causalnex 0.12.1 implementation vendored in
    ``methods/causalnex_structure`` (the same code base as ``dynotears``), via
    ``from_numpy_lasso(X, beta=lambda1)``. The returned graph has edge weights
    ``W[cause, effect]`` (``x_j = sum_k W[k, j] x_k``), so ``|W|`` is
    **transposed** to cd_zoo's ``[effect, cause]``. As for DAGMA, the data are
    used on their original scale by default; NOTEARS is known to exploit
    marginal-variance ordering (Reisach et al., 2021), so ``standardize=True``
    is the scale-free variant.

    Parameters
    ----------
    data_sample : pandas.DataFrame ``(N_obs, n_vars)`` or np.ndarray ``(n_vars, N_obs)``
    cfg : OmegaConf with ``lambda1`` (L1 penalty, default 0.1 as in the
        paper), ``max_iter``, ``h_tol``, ``w_threshold`` and ``standardize``.

    Returns
    -------
    ``(pred, None)`` with ``pred[effect, cause] = |W|``.
    """
    X = data_sample.T if isinstance(data_sample, np.ndarray) else data_sample.values
    X = np.asarray(X, dtype=float)
    n_vars = X.shape[1]
    try:
        from methods.causalnex_structure.notears import from_numpy, from_numpy_lasso

        if getattr(cfg, "standardize", False):
            X = (X - X.mean(0)) / np.where(X.std(0) > 0, X.std(0), 1.0)
        lambda1 = float(getattr(cfg, "lambda1", 0.1))
        kw = {
            "max_iter": int(getattr(cfg, "max_iter", 100)),
            "h_tol": float(getattr(cfg, "h_tol", 1e-8)),
            "w_threshold": float(getattr(cfg, "w_threshold", 0.0)),
        }
        sm = from_numpy_lasso(X, beta=lambda1, **kw) if lambda1 > 0 else from_numpy(X, **kw)
        W = nx.to_numpy_array(sm, nodelist=list(range(n_vars)), weight="weight")  # [cause, effect]
        pred = np.abs(W).T
        np.fill_diagonal(pred, 0.0)
    except Exception as e:
        print(f"NOTEARS failed, predicting zeros: {e}")
        pred = np.zeros((n_vars, n_vars))

    if np.isnan(pred).sum() > 0:
        print("NAN predicted. replacing with 0")
        pred = np.zeros(pred.shape)

    return pred, None
