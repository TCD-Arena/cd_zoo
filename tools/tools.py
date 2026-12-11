import hashlib
import importlib
import json
import os
import subprocess

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from tools.paths import ROOT

#: Name under which this repository identifies itself in a method description.
LIBRARY = "cd_zoo"

def make_human_readable(out, d):
    """
    Transforms matrix to pd.DataFrame format specified by d
    """
    out = pd.DataFrame(out, columns=d.columns, index=d.columns)
    out = pd.concat([pd.concat([out], keys=["Cause"], axis=1)], keys=["Effect"])
    return out


def to_prediction(lagged, instant=None):
    """
    Turn what a cd_zoo method returns into the ``causal_benchmarks.Prediction`` the
    scorer reads.

    cd_zoo methods write ``[effect, cause]``; a ``Prediction`` is ``[cause, effect]``
    like the ground truth, so every array is transposed here. A 3-D ``lagged``
    (``[effect, cause, lag]``, lags ``1..L``) becomes ``Prediction.lagged``, a 2-D one
    (a summary graph) ``Prediction.summary``, and ``instant`` becomes ``Prediction.inst``.
    All values are scores (higher = more likely an edge), so binary outputs are cast to
    float. ``Prediction`` rejects non-finite values and wrong shapes.
    """
    from causal_benchmarks import Prediction

    lagged = np.asarray(lagged, dtype=float)
    fields = {}
    if lagged.ndim == 3:
        fields["lagged"] = lagged.transpose(1, 0, 2)
    elif lagged.ndim == 2:
        fields["summary"] = lagged.T
    else:
        raise ValueError(f"a method must return a (V, V) or (V, V, L) array, got shape {lagged.shape}")
    if instant is not None:
        fields["inst"] = np.asarray(instant, dtype=float).T
    return Prediction(**fields)


#: Config keys that only say where files are stored. They are recorded, but not hashed:
#: the content of the weight files is hashed instead.
LOCATION_KEYS = ("cache_dir", "weight_path")


def _code_version():
    """Git commit of this checkout. ``dirty``: there are uncommitted changes to tracked
    files, so the commit alone does not identify the code; ``diff`` is then a hash of
    these changes. All ``None`` if cd_zoo is not its own git checkout."""
    out = {"commit": None, "dirty": None, "diff": None}
    try:
        def git(*args):
            return subprocess.run(["git", "-C", ROOT, *args], capture_output=True, text=True,
                                  check=True, timeout=30).stdout
        if git("rev-parse", "--show-toplevel").strip() == ROOT:        # not some enclosing repository
            out["commit"] = git("rev-parse", "HEAD").strip()
            diff = git("diff", "HEAD")
            out["dirty"] = bool(diff)
            out["diff"] = hashlib.sha256(diff.encode()).hexdigest()[:16] if diff else None
    except (OSError, subprocess.SubprocessError):
        pass
    return out


_FILE_HASHES = {}


def _file_hash(path):
    """SHA-256 of a file (cached per path, size and modification time)."""
    path = os.path.realpath(path)
    stat = os.stat(path)
    key = (path, stat.st_size, stat.st_mtime_ns)
    if key not in _FILE_HASHES:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        _FILE_HASHES[key] = h.hexdigest()
    return _FILE_HASHES[key]


def _weights(name, config):
    """``{file name: SHA-256}`` of the pretrained weights a method setting uses: the
    files its module lists in ``weight_files(cfg)`` (downloaded if missing). Empty for
    methods without pretrained weights."""
    from tools.method_loader import METHOD_REGISTRY

    if name not in METHOD_REGISTRY:
        return {}
    module = importlib.import_module(METHOD_REGISTRY[name][0])
    if not hasattr(module, "weight_files"):
        return {}
    files = module.weight_files(OmegaConf.create(config))
    return {os.path.basename(f): _file_hash(f) for f in files}


def _without_locations(config):
    if isinstance(config, dict):
        return {k: _without_locations(v) for k, v in config.items() if k not in LOCATION_KEYS}
    return config


def method_description(method_cfg):
    """
    What ran, in the format of ``causal_benchmarks.MethodOutput.method``: a dict of plain
    values with

    * ``"origin"``: ``{"library": "cd_zoo", "commit": ..., "dirty": ..., "diff": ...}``,
      the git state of this checkout (see :func:`_code_version`);
    * ``"name"``: the method name (the key of ``METHOD_REGISTRY``);
    * ``"config"``: the resolved method config (``config/method/<name>.yaml`` with the
      command-line overrides and the ``${ci_test}`` interpolation filled in), without
      ``name``. For ``unrolled``, ``base_cfg`` is the complete config of the base method
      (its own yaml file merged with the overrides), since that is what runs;
    * ``"weights"``: ``{file name: SHA-256}`` of the pretrained weights the setting uses
      (for ``unrolled``: those of the base method), ``{}`` for methods without. Missing
      weights are downloaded here.
    """
    config = (OmegaConf.to_container(method_cfg, resolve=True) if OmegaConf.is_config(method_cfg)
              else dict(method_cfg))
    name = config.pop("name")
    weights_of = (name, config)
    if name == "unrolled":
        base = OmegaConf.load(os.path.join(ROOT, "config", "method", f"{config['base']}.yaml"))
        merged = OmegaConf.merge(base, OmegaConf.create(config.get("base_cfg") or {}))
        config["base_cfg"] = OmegaConf.to_container(merged, resolve=True)
        weights_of = (config["base"], config["base_cfg"])
    config = json.loads(json.dumps(config, default=str))        # plain, YAML-friendly values
    return {"origin": {"library": LIBRARY, **_code_version()}, "name": name, "config": config,
            "weights": _weights(*weights_of)}


def method_hash(method):
    """
    SHA-256 of everything in a method description (:func:`method_description`) that
    determines the predictions: the library (``cd_zoo``) and its code version (git commit,
    and the hash of uncommitted changes if there are any), the method name, its config
    and the content of its pretrained weights. Config keys that only say where files are
    stored (:data:`LOCATION_KEYS`) are left out, so moving the weights does not change
    the hash. A new commit of cd_zoo gives every method a new hash.
    """
    origin = method["origin"]
    identity = {"library": origin["library"], "commit": origin.get("commit"), "diff": origin.get("diff"),
                "name": method["name"], "config": _without_locations(method["config"]),
                "weights": method.get("weights") or {}}
    return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()


def _n_vars(sample):
    """cd_zoo convention: a DataFrame is (time, vars), an ndarray (vars, time)."""
    return sample.shape[1] if isinstance(sample, pd.DataFrame) else sample.shape[0]


def benchmarking(X, cfg, method_to_test, dataset_names=None):
    """
    Run a method on every sample of the data loader's output.

    Returns ``(output, failed)``. ``output`` is a ``causal_benchmarks.MethodOutput``, the
    object the causal-benchmarks bridge expects from a method library: ``output.predictions``
    holds one ``causal_benchmarks.Prediction`` per sample (see :func:`to_prediction`; the
    samples may differ in their number of variables), ``output.method`` what ran
    (:func:`method_description`: library and commit, method name, config, weights) and
    ``output.method_hash`` the hash of it (:func:`method_hash`). ``failed`` lists the positions
    of the samples on which the method raised an error or returned an invalid output. Such a
    sample is reported and gets an all-zero prediction of the same kind as the successful ones
    (lagged with the same number of lags or summary, with or without an instantaneous graph),
    so one bad sample does not abort the run. If the
    method fails on every sample (e.g. a wrong setting), the first error is raised.
    ``dataset_names`` (one per sample) is passed on to the ``MethodOutput``; the bridge
    needs it to store a run (``Benchmark.save``).
    """
    from causal_benchmarks import MethodOutput

    method = method_description(cfg.method)
    predictions, failed, first_error = [None] * len(X), [], None
    template = None                                   # (number of lags or None, has instant)
    for x, sample in enumerate(X):
        if cfg.verbose > 0:
            print(x, "/", len(X))
        try:
            lagged, instant = method_to_test(sample, cfg.method)
            predictions[x] = to_prediction(lagged, instant)
        except Exception as e:
            print(f"WARNING: method failed on sample {x}, predicting zeros: {type(e).__name__}: {e}")
            failed.append(x)
            first_error = first_error or e
            continue
        if template is None:
            lagged = np.asarray(lagged)
            template = (lagged.shape[2] if lagged.ndim == 3 else None, instant is not None)
    if failed and template is None:
        raise first_error
    for x in failed:
        v = _n_vars(X[x])
        n_lags, has_instant = template
        predictions[x] = to_prediction(np.zeros((v, v) if n_lags is None else (v, v, n_lags)),
                                       np.zeros((v, v)) if has_instant else None)
    return MethodOutput(predictions, method=method, method_hash=method_hash(method),
                        dataset_names=dataset_names), failed
