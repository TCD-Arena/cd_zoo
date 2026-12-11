"""Run cd_zoo causal-discovery methods on `causal-benchmarks` datasets: the bridge
between the two packages. (For your own CSV files see example_run.py.)

cd_zoo runs the method; ``causal_benchmarks`` loads the data and does all the
scoring (:func:`causal_benchmarks.metrics.score_datasets`). The script hands over
one ``causal_benchmarks.Prediction`` per dataset, built from what the method
returned (``tools.tools.to_prediction``): ``pred[effect, cause, lag]`` becomes
``Prediction.lagged``, a summary graph ``pred[effect, cause]`` becomes
``Prediction.summary`` and the instantaneous graph, if the method has one,
``Prediction.inst``, all transposed to the scorer's ``[cause, effect]`` layout.

What is scored (see the Scoring section of the causal-benchmarks README):

* ``SG``: the summary graph (a link at any lag, lag 0 included), every
  dataset;
* ``LSG``: the summary graph of the lags from 1 on, for methods with a
  per-lag output;
* ``LAGGED`` and ``INST``: the per-lag and the instantaneous graph, for datasets
  that carry those labels (``tcd_arena``).

cd_zoo includes both **time-series** methods (VAR, PCMCI+, DYNOTEARS, VarLiNGAM,
``lcm``, ``sdci``, …) and **i.i.d.** methods (``lingam``, ``pc``, ``ges``, ``ica_lingam``, ``dagma``, ``notears``, ``avici``, ``cdfm``, ``arrow``, ``tabcausal``, ``foundcause``, ``causcale``).
Pointing a *time-series* method at an i.i.d. benchmark is not meaningful;
conversely, the i.i.d. methods are the right choice for i.i.d. benchmarks
(``domain == "iid"``).

Examples
--------
    # one method on one benchmark entry
    python run_methods_on_causal_benchmarks.py dataset=lorenz96 method=var

    # sweep methods × datasets with Hydra multirun
    python run_methods_on_causal_benchmarks.py --multirun \
        dataset=netsim,kuramoto,lorenz96 method=var,dynotears,pcmciplus,lcm,sdci

    # TCD-Arena: one scenario of the release (downloaded once), or a local folder
    python run_methods_on_causal_benchmarks.py dataset=tcd_arena method=pcmciplus \
        +dataset_kwargs.violation=obs_shock +dataset_kwargs.level=5
    python run_methods_on_causal_benchmarks.py dataset=tcd_arena method=var \
        +dataset_kwargs.data_dir=sample_datasets/no_violation_small +dataset_kwargs.run=0
"""
import datetime
import pickle
from pathlib import Path

from omegaconf import DictConfig, OmegaConf

import hydra

from causal_benchmarks.metrics import score_datasets
from tools.tools import benchmarking
from tools.method_loader import load_cd_method, method_domain

from causal_benchmarks import load_dataset


@hydra.main(version_base=None, config_path="config",
            config_name="predict_causal_benchmarks.yaml")
def main(cfg: DictConfig):
    start = datetime.datetime.now()
    print(f"Method: {cfg.method.name}  |  Dataset: {cfg.dataset}")

    cd_method = load_cd_method(cfg.method.name)

    # Load the benchmark entry (a list[CausalDataset]).
    dataset_kwargs = OmegaConf.to_container(cfg.dataset_kwargs, resolve=True)
    datasets = load_dataset(cfg.dataset, **dataset_kwargs)

    # Keep datasets that have a ground-truth graph and 2-D (T x N) tabular data.
    usable = [ds for ds in datasets
              if ds.true_graph is not None and ds.data.ndim == 2]
    if not usable:
        raise ValueError(
            f"No usable (2-D, has-ground-truth) datasets in '{cfg.dataset}'. "
            "Pick a time-series entry with a ground-truth graph.")

    data_domains = {ds.domain for ds in usable}
    if data_domains != {method_domain(cfg.method.name)}:
        kind = {"iid": "an i.i.d.", "timeseries": "a time-series"}[method_domain(cfg.method.name)]
        print(f"WARNING: '{cfg.method.name}' is {kind} method, the data is "
              f"{' and '.join(sorted(data_domains))}; the results are not meaningful.")

    samples = [ds.data for ds in usable]                       # DataFrame T x N
    if cfg.restrict_to_n_steps > 0:
        samples = [s.iloc[:cfg.restrict_to_n_steps] for s in samples]
    sizes = sorted({ds.n_nodes for ds in usable})
    print(f"{len(usable)} datasets, N={sizes[0]}" + (f"..{sizes[-1]}" if len(sizes) > 1 else "")
          + f", T={samples[0].shape[0]}")

    # One causal_benchmarks.Prediction per dataset, already in [cause, effect] layout.
    t0 = datetime.datetime.now()
    predictions, failed = benchmarking(samples, cfg, cd_method)
    inference_time = datetime.datetime.now() - t0

    # All scoring happens in causal_benchmarks, with the scorer's own settings.
    final = score_datasets(usable, predictions)
    print(final)
    if failed:
        print(f"WARNING: the method failed on {len(failed)} of {len(usable)} datasets (scored as all-zero): {failed}")

    # ---- save ------------------------------------------------------------- #
    run_id = "_".join([cfg.dataset] + [f"{k}={v}" for k, v in sorted(dataset_kwargs.items())])
    run_id = run_id.replace("/", "-").replace(" ", "")      # e.g. data_dir=... is a path
    # one folder per run (run_name = Hydra job number), so runs that differ only in
    # method settings do not overwrite each other; config.yaml records the settings
    p = (Path(cfg.save_path) / "causal_benchmarks" / run_id / cfg.method.name
         / (str(cfg.run_name if cfg.run_name is not None else 0)
            + datetime.datetime.now().strftime("_%Y-%m-%d_%H-%M-%S-%f")))
    p.mkdir(parents=True, exist_ok=True)

    final.loc["runtime"] = inference_time            # the method only, without loading and scoring
    final.loc["failed_samples"] = len(failed)        # datasets the method failed on (all-zero prediction)
    final.loc["dataset"] = run_id
    final.loc["method"] = cfg.method.name
    final.to_csv(p / "scoring.csv")
    with open(p / "config.yaml", "w") as f:
        OmegaConf.save(cfg, f)
    if cfg.save_predictions:
        # one causal_benchmarks.Prediction per dataset, [cause, effect] layout
        with open(p / "preds.p", "wb") as f:
            pickle.dump(predictions, f)

    print(f"Saved results to: {p}")
    print("Done", datetime.datetime.now() - start)


if __name__ == "__main__":
    main()
