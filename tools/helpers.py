import numpy as np
import pandas as pd

import pickle
from pathlib import Path

from causal_benchmarks import CausalDataset
import matplotlib.pyplot as plt
import matplotlib as mpl



def simple_sample_display(sample_data):
    fig, axs = plt.subplots(len(sample_data.columns),1)
    cmap = mpl.colormaps['plasma']
    # Take colors at regular intervals spanning the colormap.
    for n,s in enumerate(sample_data.columns):
        axs[n].set_ylabel(s, fontstyle="normal", fontsize=8,rotation=45)
        rgba = cmap(1/(n+1))
        axs[n].plot(sample_data[s].values, linewidth=2, color=rgba)
        axs[n].get_xaxis().set_ticks([])
        axs[n].get_yaxis().set_ticks([])
    axs[n].get_yaxis().set_ticks([])
    axs[n].set_xlabel("Timesteps")
    plt.show()

def basic_preprocess(test_data, cfg):
    for i, sample in enumerate(test_data):
        if cfg.remove_trailing_nans:
            sample = remove_trailing_nans(sample)
        if cfg.normalize:
            sample = (sample - sample.mean()) / sample.std()
        if cfg.cut_at is not None:
            sample = sample[: cfg.cut_at]
        test_data[i] = sample
    return test_data


def remove_trailing_nans(sample_prep):
    """
    Removes samples until the last non-nan value.
    """
    check_trailing_nans = np.where(sample_prep.isnull().values.any(axis=1) == 0)[0]
    if not len(check_trailing_nans) == 0:  # A ts is completely 0:
        sample_prep = sample_prep[
            check_trailing_nans.min() : check_trailing_nans.max() + 1
        ]
    else:
        sample_prep = sample_prep.fillna(value=0)
    assert sample_prep.isnull().sum().max() == 0, "Check nans!"
    return sample_prep


# --------------------------------------------------------------------------- #
# Local file formats -> causal_benchmarks.CausalDataset                        #
# --------------------------------------------------------------------------- #
# cd_zoo writes graphs as [effect, cause]; CausalDataset.true_graph is
# [cause, effect] (true_graph[i, j] = 1 means i -> j), so labels are transposed
# here. Scoring is done by causal_benchmarks from these objects.
def _dataset(name, data, summary=None, lagged=None, instant=None, source=None):
    """``summary`` / ``instant``: ``[effect, cause]``; ``lagged``: ``[effect, cause, lag]``."""
    meta = {"source_url": source, "license": None}
    parts = []
    if summary is not None:
        parts.append(np.asarray(summary) != 0)
    if lagged is not None:
        lagged = np.asarray(lagged) != 0
        meta["lagged_graph"] = lagged.transpose(1, 0, 2).astype(np.int8)     # (cause, effect, lag)
        parts.append(lagged.any(axis=2))
    if instant is not None:
        instant = np.asarray(instant) != 0
        meta["instantaneous_graph"] = instant.T.astype(np.int8)              # (cause, effect)
        parts.append(instant)
    if not parts:
        raise ValueError(f"'{name}' has no label")
    graph = np.any(parts, axis=0).T.astype(int)                              # a link in any label
    data = data.rename(columns=str)
    return CausalDataset(name=name, domain="timeseries", origin="synthetic", data=data,
                         true_graph=graph, var_names=list(data.columns), metadata=meta)


def _select(items, sample):
    if sample is None or int(sample) < 0:
        return items
    return items[int(sample): int(sample) + 1]


def load_split_csv(path, sample=None, index_col=0):
    """Split format: one sample per file set in the folder ``path``.

    * ``<i>_data.csv``: rows = time steps, columns = variables;
    * ``<i>_label.csv``: summary graph ``[effect, cause]`` (non-zero = link);
    * optional ``<i>_lagged_label.npy``: per-lag graph ``[effect, cause, lag]``
      (lags ``1..L``) and ``<i>_instant_label.csv``: instantaneous graph
      ``[effect, cause]``. With them the per-lag and instantaneous graphs are
      scored as well; the summary label may then be left out.

    ``sample``: load only the sample at this position. Returns a list of
    :class:`causal_benchmarks.CausalDataset`.
    """
    folder = Path(path)
    stems = sorted((f.name[: -len("_data.csv")] for f in folder.glob("*_data.csv")),
                   key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0, s))
    if not stems:
        raise FileNotFoundError(f"No '<i>_data.csv' file in '{folder}'")
    out = []
    for stem in _select(stems, sample):
        data = pd.read_csv(folder / f"{stem}_data.csv", index_col=index_col)  # (time, vars)
        files = {k: folder / f"{stem}_{k}" for k in ("label.csv", "lagged_label.npy", "instant_label.csv")}
        summary = (pd.read_csv(files["label.csv"], index_col=0).values
                   if files["label.csv"].exists() else None)
        lagged = np.load(files["lagged_label.npy"]) if files["lagged_label.npy"].exists() else None
        instant = (pd.read_csv(files["instant_label.csv"], index_col=0).values
                   if files["instant_label.csv"].exists() else None)
        out.append(_dataset(f"{folder.name}_{stem}", data, summary, lagged, instant, source=str(folder)))
    return out


def load_joint_csv(path, sample=None, index_col=0):
    """Joint format: the folder ``path`` holds ``data.csv`` (one column per
    variable, named by node id, over a shared time index) and ``labels.p`` (a
    pickled list of NetworkX DiGraphs, one per sample, edges ``cause ->
    effect``). Each sample uses the columns of its graph's nodes.

    ``sample``: load only the sample at this position; ``index_col``: the
    index column of ``data.csv`` (``None``: there is none). Returns a list of
    :class:`causal_benchmarks.CausalDataset`.
    """
    folder = Path(path)
    with open(folder / "labels.p", "rb") as fh:
        graphs = _select(pickle.load(fh), sample)
    data = pd.read_csv(folder / "data.csv", index_col=index_col)
    data = data.rename(columns=str)
    out = []
    for k, graph in enumerate(graphs):
        nodes = sorted(graph.nodes)
        summary = np.zeros((len(nodes), len(nodes)))                         # [effect, cause]
        for c, cause in enumerate(nodes):
            for e, effect in enumerate(nodes):
                summary[e, c] = (cause, effect) in graph.edges
        out.append(_dataset(f"{folder.name}_{k}", data[[str(n) for n in nodes]], summary, source=str(folder)))
    return out

