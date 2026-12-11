"""
FoundCause (Blöbaum, Balasubramanian & Kasiviswanathan, 2026; arXiv:2606.17516)
for i.i.d. observational data with possible latent confounders.

A pretrained transformer (139M parameters, trained on synthetic SCMs with
2-50 variables and 100-600 samples, including latent confounders, measurement
error and missing values) maps a data matrix ``X (N, D)`` to directed edge
probabilities and a symmetric hidden-confounder score matrix. The official
``predict`` averages ``n_runs`` passes over random column permutations and
90% row subsets (deterministic seeds). NaN entries are treated as missing.

``probabilities[i, j]`` is P(``i -> j``), i.e. ``[cause, effect]`` orientation
(the README: "1 means row i causes column j"), so the prediction is transposed
to cd_zoo's ``[effect, cause]`` convention.

The model code is vendored unchanged in ``methods/foundcause_src`` (Apache-2.0);
the checkpoint (556 MB) is downloaded from the GitHub release on first use.
``foundcause_predict`` returns the full output, including the confounder
matrix ``C``, for experiments on latent confounding.
"""

import os
import urllib.request

import numpy as np

from tools.paths import resolve_repo_path

_CKPT_URL = ("https://github.com/amazon-science/foundcause/releases/download/"
             "checkpoint-2026-11/checkpoint.pt")
_MODEL_CACHE = {}


def _device(cfg):
    import torch

    name = getattr(cfg, "device", None)
    if name in (None, "auto"):
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def weight_files(cfg):
    """The pretrained weight files this config uses (downloaded if missing); their
    content is part of the method hash (``tools.tools.method_description``)."""
    cache_dir = resolve_repo_path(getattr(cfg, "cache_dir", "methods/foundcause_weights"))
    path = os.path.join(cache_dir, "checkpoint.pt")
    if not os.path.exists(path):
        os.makedirs(cache_dir, exist_ok=True)
        print(f"[FoundCause] downloading checkpoint (556 MB) -> {path}")
        urllib.request.urlretrieve(_CKPT_URL, path + ".part")
        os.replace(path + ".part", path)
    return [path]


def _get_model(cfg):
    """Load (once) and cache the pretrained FoundCause model."""
    import torch

    from methods.foundcause_src.foundcause import CausalDiscoveryTransformer, ModelConfig

    path = weight_files(cfg)[0]
    device = _device(cfg)
    key = (path, str(device))
    if key not in _MODEL_CACHE:
        model = CausalDiscoveryTransformer(ModelConfig())
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        model.to(device).eval()
        _MODEL_CACHE[key] = model
    return _MODEL_CACHE[key], device


def foundcause_predict(X, cfg):
    """Full FoundCause output for ``X (N, D)``: dict with ``probabilities``
    ``[cause, effect]``, binary ``adjacency``, confounder scores ``C`` (symmetric),
    ``agreement``; see ``methods/foundcause_src/foundcause.py::predict``."""
    from methods.foundcause_src.foundcause import predict

    model, device = _get_model(cfg)
    return predict(
        model,
        np.asarray(X, dtype=np.float32),
        device,
        temperature=float(getattr(cfg, "temperature", 1.0)),
        n_runs=int(getattr(cfg, "n_runs", 10)),
        max_samples=int(getattr(cfg, "max_samples", 5000)),
    )


def run_foundcause(data_sample, cfg):
    """
    Parameters
    ----------
    data_sample : pandas.DataFrame ``(N_obs, n_vars)`` or np.ndarray ``(n_vars, N_obs)``
    cfg : OmegaConf with ``n_runs``, ``max_samples``, ``temperature``,
        ``device`` and ``cache_dir``.

    Returns
    -------
    ``(pred, None)`` with ``pred[effect, cause]`` the edge probabilities.
    """
    X = data_sample.T if isinstance(data_sample, np.ndarray) else data_sample.values
    n_vars = X.shape[1]
    try:
        probs = np.asarray(foundcause_predict(X, cfg)["probabilities"])  # [cause, effect]
        pred = probs.T
    except Exception as e:
        print(f"FoundCause failed, predicting zeros: {e}")
        pred = np.zeros((n_vars, n_vars))

    if np.isnan(pred).sum() > 0:
        print("NAN predicted. replacing with 0")
        pred = np.zeros(pred.shape)

    return pred, None
