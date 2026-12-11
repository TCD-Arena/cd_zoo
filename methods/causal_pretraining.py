import hashlib
import os
import urllib.request
import zipfile

import lightning.pytorch as pl
import numpy as np
import pandas as pd
import torch

from methods.cp_models.gru import gru
from methods.cp_models.informer import transformer
from tools.paths import resolve_repo_path

# Inference-only version of Causal Pretraining (Stein et al. 2024,
# https://github.com/Gideon-Stein/CausalPretraining).

# The pretrained checkpoints are published in the CausalRivers experiments release
# (the zip also holds fine-tuned weights, which are not extracted).
_WEIGHTS_URL = "https://github.com/CausalRivers/experiments/releases/download/weights/cp_models.zip"
_SHA256 = {
    "transformer.ckpt": "dbba1004c2cd537cd2b28e57ed8c4dba6a3c14cb8106c78a9986895d5554689c",
    "unidirectional.ckpt": "2e8ddbe5d16f5d66b5f135cde4da8b8674a0bfec165d684fc94cdaa2a0fe109f",
}
_MODEL_CACHE = {}


def _download_weights(weight_dir):
    """Fetch both pretrained checkpoints (zip of 67 MB) into weight_dir and verify them."""
    os.makedirs(weight_dir, exist_ok=True)
    zip_path = os.path.join(weight_dir, "cp_models.zip.part")
    print(f"[CP] downloading pretrained weights -> {weight_dir}")
    urllib.request.urlretrieve(_WEIGHTS_URL, zip_path)
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name, sha in _SHA256.items():
                data = zf.read(f"pretrained_weights/{name}")
                if hashlib.sha256(data).hexdigest() != sha:
                    raise RuntimeError(f"[CP] checksum mismatch for {name}")
                with open(os.path.join(weight_dir, name), "wb") as f:
                    f.write(data)
    finally:
        os.remove(zip_path)


def weight_files(cfg):
    """The pretrained weight files this config uses (downloaded if missing); their
    content is part of the method hash (``tools.tools.method_description``)."""
    weight_dir = resolve_repo_path(cfg.weight_path)
    path = os.path.join(weight_dir, cfg.architecture + ".ckpt")
    if not os.path.exists(path) and cfg.architecture + ".ckpt" in _SHA256:
        _download_weights(weight_dir)
    return [path]


def _get_model(cfg, device):
    path = weight_files(cfg)[0]
    key = (path, device)
    if key not in _MODEL_CACHE:
        model = Architecture_PL.load_from_checkpoint(path, weights_only=False)  # own checkpoint
        _MODEL_CACHE[key] = model.model.eval().to(device)
    return _MODEL_CACHE[key]


def run_causal_pretraining(X,cfg):
    # cd_zoo convention: ndarray is (vars, time), DataFrame is (time, vars).
    # Normalise to a (time, vars) DataFrame *before* any shape check.
    if cfg.batch_aggregation not in ("mean", "max"):
        raise ValueError(f"batch_aggregation must be 'mean' or 'max', got '{cfg.batch_aggregation}'")
    if isinstance(X, np.ndarray):
        X = pd.DataFrame(X.T)
    n_vars = X.shape[1]

    # Wrapper to catch this case as it isnt possible as of right now.
    if n_vars > 5:
        print("RETURN NULL MODEL as we have more than 5 variables")
        return np.zeros((n_vars, n_vars, 3)), None

    # Trained with min-max normalization per variable
    X = (X - X.min()) / (X.max() - X.min())
    X = X.values

    device = "cuda" if torch.cuda.is_available() else "cpu"
    M = _get_model(cfg, device)

    sample_prep = pad(torch.Tensor(X).unsqueeze(0).to(device))
    #Has to be provided.
    corr = lagged_batch_corr(sample_prep, 3)
    # sometimes there is a constant ts which results in nan corr. replace this with 0
    corr = torch.nan_to_num(corr,nan=0)
    sample_prep, corr = reshape_long_ts(sample_prep, corr)
    pred =[]
    for x in range(0,corr.shape[0], cfg.batch_size):
        batch = (sample_prep[x:x+cfg.batch_size], corr[x:x+cfg.batch_size])
        output = torch.sigmoid(M(batch)).to("cpu").detach().numpy()
        # Sometimes this is an issue as with constant values this can produce overflow. catch this here.
        if np.isnan(output).sum() > 0:
            print("ISSUE, divergence of output? Possible but should be rare!")
            output = np.zeros(output.shape)
        pred.append(output)
    pred = np.concatenate(pred,axis=0)
    # fewer than 5 variables were padded with noise columns: keep the real ones
    pred = pred[:, :n_vars, :n_vars, :]

    # aggregate over the 600-step windows of a long series
    pred = pred.mean(axis=0) if cfg.batch_aggregation == "mean" else pred.max(axis=0)

    # reverse to put the first lag first
    pred = np.flip(pred, axis=2)
    return pred, None #  No instant available



#### Helpers ____________________________________


def reshape_long_ts(sample, corr):
    """
    # This speeds up the process and prevents overflow of the transformer
    """
    if (sample.shape[1] > 600):
        # we run multiple subsets of the data as batch and mean over the result.
        # (the remainder is dropped; n_windows * 600 also covers lengths that are a multiple of 600)
        n_windows = sample.shape[1] // 600
        sample = sample[:, : n_windows * 600, :]
        sample = sample.reshape((n_windows, 600, sample.shape[2]))
        corr = corr.repeat(len(sample),1,1)
    return sample,corr


def pad(sample_prep):
    """
    Cp weights are for 5 variables.
    """
    if sample_prep.shape[2] != 5:
        # seeded noise columns on the input's device (deterministic predictions)
        gen = torch.Generator().manual_seed(0)
        noise = torch.normal(0, 0.1, (len(sample_prep[0]), 5 - sample_prep.shape[2]), generator=gen)
        sample_prep = torch.concat(
            [sample_prep[0, :, :], noise.to(sample_prep.device)], axis=1
        )
        sample_prep = sample_prep.unsqueeze(0)
    return sample_prep



class Architecture_PL(pl.LightningModule):
    def __init__(
        self,
        n_vars=3,
        max_lags=3,
        trans_max_ts_length=600,
        mlp_max_ts_length=600,
        model_type="unidirectional",
        corr_input=True,
        loss_type="ce",
        val_metric="ME",
        regression_head=False,
        link_thresholds=(0.25, 0.5, 0.75),
        corr_regularization=False,
        distinguish_mode=False,
        full_representation_mode=False,
        optimizer_lr=1e-4,
        weight_decay=0.01,
        d_model=32,
        n_heads=2,
        num_encoder_layers=2,
        d_ff=128,
        dropout=0.05,
        distil=True,
        # gru specifics
        gruU_hidden_size1=10,
        gruU_hidden_size2=10,
        gruU_hidden_size3=10,
        gruU_num_layers=10,
    ):
        super().__init__()
        # Inference-only: the constructor keeps the full training signature so the
        # checkpoint's saved hyperparameters load, but only builds the model.
        self.save_hyperparameters(logger=False)
        self.model_type = model_type

        if self.model_type == "unidirectional":
            self.model = gru(
                max_lags=max_lags,
                n_vars=n_vars,
                hidden_size1=gruU_hidden_size1,
                hidden_size2=gruU_hidden_size2,
                hidden_size3=gruU_hidden_size3,
                num_layers=gruU_num_layers,
                corr_input=corr_input,
                regression_head=regression_head,
                direction=model_type,
            )

        elif self.model_type == "transformer":
            self.model = transformer(
                n_vars=n_vars,
                d_model=d_model,
                max_lags=max_lags,
                n_heads=n_heads,
                num_encoder_layers=num_encoder_layers,
                d_ff=d_ff,
                dropout=dropout,
                distil=distil,
                max_length=trans_max_ts_length,
                regression_head=regression_head,
                corr_input=corr_input,
            )
        else:
            raise ValueError(f"Unknown model_type: {model_type}")


def lagged_batch_corr(points, max_lags):
    # calculates the autocovariance matrix with a batch dimension
    # lagged variables are concated in the same dimension.
    # input (B, time, var)
    # roll to calculate lagged cov:
    # We dont use the batched component here so might be uneccesary complicated..


    B, N, D = points.size()

    # we roll the data and add it together to have the lagged versions in the table
    stack = torch.concat(
        [torch.roll(points, x, dims=1) for x in range(max_lags + 1)], dim=2
    )

    mean = stack.mean(dim=1).unsqueeze(1)
    std = stack.std(dim=1).unsqueeze(1)
    diffs = (stack - mean).reshape(B * N, D * (max_lags + 1))

    prods = torch.bmm(diffs.unsqueeze(2), diffs.unsqueeze(1)).reshape(
        B, N, D * (max_lags + 1), D * (max_lags + 1)
    )

    bcov = prods.sum(dim=1) / (N - 1)  # Unbiased estimate
    # make correlation out of it by dividing by the product of the stds
    corr = bcov / (
        std.repeat(1, D * (max_lags + 1), 1).reshape(
            std.shape[0], D * (max_lags + 1), D * (max_lags + 1)
        )
        * std.permute((0, 2, 1))
    )
    # we can remove backwards in time links. (keep only the original values)
    return corr[:, :D, D:]  # (B, D, D)
