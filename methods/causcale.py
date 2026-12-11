"""
CauScale (Peng et al., ICML 2026; arXiv:2602.08629) for i.i.d. data.

A pretrained two-stream axial transformer: a data stream attends over samples
and variables of the standardized data, a graph stream over a precision-matrix
"graph prior" of the variables; a top layer classifies every unordered pair
into {no edge, i -> j, j -> i}. Trained on synthetic graphs with 10-500 nodes
(linear and NN mechanisms, observational + interventional samples).

The upstream repository ships no license file (the HuggingFace model card says
Apache-2.0), so no code is vendored: the repo is cloned at a pinned commit into
``cache_dir`` on first use and only its plain-PyTorch ``src/model/modules.py``
is imported (no Lightning / torchmetrics). This file re-implements the
official inference path (``src/data/dataset.py`` + ``CauScale.symmetrize`` +
``config/inference.yaml``):

1. graph prior: precision matrix of ``feature_sample_size`` (500) rows drawn
   with seed 42 (``pinv(cov)`` for < 100 variables, Ledoit-Wolf otherwise),
   on the raw data;
2. rows thinned with step ``N // sample_size`` (``sample_size`` = 1000 in the
   official script), then standardized; intervention indicators all zero;
3. for each pair ``i < j`` the top layer sees ``[h_ij, h_ji]`` and outputs
   softmax probabilities of (none, ``label[i, j]``, ``label[j, i]``).

The checkpoint's label matrix is ``[cause, effect]`` (``label[i, j] = 1`` iff
``i -> j``; verified empirically, see docs/methods.md); the prediction is returned
transposed in cd_zoo's ``[effect, cause]`` convention.
"""

import argparse
import importlib.util
import os
import subprocess

import numpy as np

from tools.paths import resolve_repo_path

_REPO = "https://github.com/OpenCausaLab/CauScale"
_COMMIT = "9d4766bbe5efd118f9ae696545956e89ca8e4e4d"
_HF_REPO = "OpenCausaLab/causcale-model"
_CHECKPOINTS = {
    "synthetic": "synthetic/auprc=0.905_migrated.ckpt",
    "sergio": "sergio/auprc=0.703_migrated.ckpt",
}
# Architecture of the released checkpoints, as in the official config/inference.yaml
# (other values are the defaults of src/args.py).
_ARCH = {"embed_dim": 128, "n_heads": 16, "ffn_embed_dim": 512, "transformer_num_layers": 10,
             "dropout": 0.1, "scale_data_cols": True, "scale_graph_cols": False,
             "scale_graph_rows": False, "attn_shape": "hnij", "head_dim": -1,
             "disable_reduction_unit": False}
_MODEL_CACHE = {}


def _modules(cache_dir):
    repo = os.path.join(cache_dir, "repo")
    if not os.path.exists(os.path.join(repo, "src", "model", "modules.py")):
        os.makedirs(cache_dir, exist_ok=True)
        print(f"[CauScale] cloning {_REPO}@{_COMMIT[:7]} -> {repo}")
        subprocess.run(["git", "clone", "-q", _REPO, repo], check=True)
        subprocess.run(["git", "-C", repo, "checkout", "-q", _COMMIT], check=True)
    spec = importlib.util.spec_from_file_location(
        "causcale_modules", os.path.join(repo, "src", "model", "modules.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def weight_files(cfg):
    """The pretrained weight files this config uses (downloaded if missing); their
    content is part of the method hash (``tools.tools.method_description``)."""
    from huggingface_hub import hf_hub_download

    cache_dir = resolve_repo_path(getattr(cfg, "cache_dir", "methods/causcale_weights"))
    return [hf_hub_download(_HF_REPO, _CHECKPOINTS[getattr(cfg, "checkpoint", "synthetic")], local_dir=cache_dir)]


def _get_model(cfg):
    import torch
    import torch.nn as nn

    cache_dir = resolve_repo_path(getattr(cfg, "cache_dir", "methods/causcale_weights"))
    which = getattr(cfg, "checkpoint", "synthetic")
    device = getattr(cfg, "device", None)
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    key = (cache_dir, which, device)
    if key not in _MODEL_CACHE:
        m = _modules(cache_dir)
        args = argparse.Namespace(**_ARCH)
        net = nn.ModuleDict({
            "encoder": m.TwoStreamEncoder(args),
            "top_layer": m.TopLayer(embed_dim=2 * args.embed_dim, output_dim=3),
        })
        path = weight_files(cfg)[0]
        # Lightning checkpoint: tensors plus an argparse.Namespace of hyperparameters,
        # loaded without arbitrary unpickling.
        torch.serialization.add_safe_globals([argparse.Namespace])
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        net.load_state_dict(ckpt["state_dict"], strict=True)
        _MODEL_CACHE[key] = (net.to(device).eval(), device)
    return _MODEL_CACHE[key]


def _graph_prior(X, n_rows, seed=42):
    """Official ``compute_features`` on ``n_rows`` rows drawn without replacement."""
    from sklearn.covariance import LedoitWolf

    idx = np.random.RandomState(seed).choice(len(X), min(n_rows, len(X)), replace=False)
    x = np.clip(np.nan_to_num(X[idx].T), -1e6, 1e6)  # (vars, samples)
    if x.shape[0] < 100:
        return np.linalg.pinv(np.cov(x), rcond=1e-10)
    return LedoitWolf().fit(x.T).get_precision()


def causcale_probabilities(X, cfg):
    """Edge probabilities ``[cause, effect]`` for ``X (N, D)``."""
    import torch
    import torch.nn.functional as F

    net, device = _get_model(cfg)
    X = np.asarray(X, dtype=np.float64)
    n, d = X.shape
    feats = _graph_prior(X, int(getattr(cfg, "feature_sample_size", 500)))

    step = max(1, n // int(getattr(cfg, "sample_size", 1000)))
    data = X[::step]
    std = data.std(0, keepdims=True)
    data = (data - data.mean(0, keepdims=True)) / np.where(std == 0, 1.0, std)

    batch = {
        "data": torch.tensor(data, dtype=torch.float32, device=device)[None],
        "interv": torch.zeros((1, *data.shape), dtype=torch.float32, device=device),
        "feats": torch.tensor(feats, dtype=torch.float32, device=device)[None],
    }
    with torch.no_grad():
        h = net["encoder"](batch)[0]                      # (d, d, embed)
        iu, ju = np.triu_indices(d, 1)
        logits = net["top_layer"](torch.cat([h[iu, ju], h[ju, iu]], dim=-1))
        p = F.softmax(logits, dim=-1).cpu().numpy()       # (pairs, 3): none, i->j, j->i
    probs = np.zeros((d, d))
    probs[iu, ju] = p[:, 1]
    probs[ju, iu] = p[:, 2]
    return probs


def run_causcale(data_sample, cfg):
    """
    Parameters
    ----------
    data_sample : pandas.DataFrame ``(N_obs, n_vars)`` or np.ndarray ``(n_vars, N_obs)``
    cfg : OmegaConf with ``checkpoint`` (``synthetic`` | ``sergio``),
        ``sample_size``, ``feature_sample_size``, ``device`` and ``cache_dir``.

    Returns
    -------
    ``(pred, None)`` with ``pred[effect, cause]`` the edge probabilities.
    """
    X = data_sample.T if isinstance(data_sample, np.ndarray) else data_sample.values
    n_vars = X.shape[1]
    try:
        pred = causcale_probabilities(X, cfg).T  # -> [effect, cause]
    except Exception as e:
        print(f"CauScale failed, predicting zeros: {e}")
        pred = np.zeros((n_vars, n_vars))

    if np.isnan(pred).sum() > 0:
        print("NAN predicted. replacing with 0")
        pred = np.zeros(pred.shape)

    return pred, None
