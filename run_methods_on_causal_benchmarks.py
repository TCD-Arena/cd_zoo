"""Run cd_zoo causal-discovery methods on `causal-benchmarks` datasets: the bridge
between the two packages. (For your own CSV files see example_run.py.)

The run follows the bridge of ``causal_benchmarks`` (``causal_benchmarks.runs``):

1. ``causal_benchmarks`` loads and preprocesses the data (``BenchmarkConfig.load()``)
   and hands over a ``Benchmark``: the datasets with their fingerprint (a hash of the
   data and labels) and the hash of the dataset and preprocessing settings.
2. cd_zoo runs the method and returns a ``causal_benchmarks.MethodOutput``
   (``tools.tools.benchmarking``): one ``Prediction`` per dataset, the method
   description (library ``cd_zoo`` and its git commit, method name, method config,
   hashes of the pretrained weights) and the hash of it.
   A method's ``pred[effect, cause, lag]`` becomes ``Prediction.lagged``, a summary
   graph ``pred[effect, cause]`` ``Prediction.summary`` and the instantaneous graph,
   if the method has one, ``Prediction.inst``, all transposed to ``[cause, effect]``.
3. ``causal_benchmarks`` scores and stores the run (``Benchmark.save``) in
   ``<save_path>/<data fingerprint>/<method>-<method hash>/``: ``run.yaml`` (config,
   hashes, method description, code version), ``predictions.npz`` and
   ``scores_<scoring hash>.csv``. cd_zoo adds ``cd_zoo_run.yaml`` (runtime, the
   datasets the method failed on, the full Hydra config).

The same data and method setting land in the same folder. If the predictions of a
second run differ from the stored ones, the run did not reproduce: the script warns,
prints the new table and keeps the stored run, unless ``overwrite=true`` (replace it);
``skip_existing=true`` does not run the method again if the run is stored: its stored
predictions are scored with the ``scoring`` settings if that table is not stored yet (the
scoring settings are no part of the folder). A new cd_zoo commit is a new method hash.

What is scored (see the Scoring section of the causal-benchmarks README):

* ``SG``: the summary graph (a link at any lag, lag 0 included), every
  dataset;
* ``LSG``: the summary graph of the lags from 1 on, for methods with a
  per-lag output;
* ``LAGGED`` and ``INST``: the per-lag and the instantaneous graph, for datasets
  that carry those labels (``tcd_arena``).

cd_zoo includes both **time-series** methods (VAR, PCMCI+, DYNOTEARS, VarLiNGAM,
``lcm``, ``sdci``, …) and **i.i.d.** methods (``lingam``, ``pc``, ``ges``, ``ica_lingam``,
``dagma``, ``notears``, ``avici``, ``cdfm``, ``arrow``, ``tabcausal``, ``foundcause``, ``causcale``).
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

    # preprocessing is done by causal_benchmarks, so that it is part of the data fingerprint
    python run_methods_on_causal_benchmarks.py dataset=lorenz96 method=var \
        'preprocessing=[standardize,{name: window, length: 500}]'
"""
import datetime

import hydra
from causal_benchmarks import BenchmarkConfig, load_run
from omegaconf import DictConfig, OmegaConf

from tools.method_loader import load_cd_method, method_domain
from tools.tools import benchmarking, method_description, method_hash


@hydra.main(version_base=None, config_path="config",
            config_name="predict_causal_benchmarks.yaml")
def main(cfg: DictConfig):
    start = datetime.datetime.now()
    print(f"Method: {cfg.method.name}  |  Dataset: {cfg.dataset}")

    cd_method = load_cd_method(cfg.method.name)

    # ---- 1. causal_benchmarks: data, preprocessing, fingerprint ------------- #
    dataset_kwargs = OmegaConf.to_container(cfg.dataset_kwargs, resolve=True)
    preprocessing = list(OmegaConf.to_container(cfg.preprocessing, resolve=True))
    if cfg.restrict_to_n_steps > 0:               # first, on the data as loaded
        preprocessing.insert(0, {"name": "window", "length": int(cfg.restrict_to_n_steps), "where": "first"})
    scoring = OmegaConf.to_container(cfg.scoring, resolve=True) or {}
    benchmark = BenchmarkConfig(datasets=[{"name": cfg.dataset, **dataset_kwargs}],
                                preprocessing=preprocessing, scoring=scoring).load()

    # Every dataset needs a ground-truth graph and 2-D (T x N) tabular data: the
    # fingerprint covers all loaded datasets, so none can be left out.
    unusable = [ds.name for ds in benchmark.datasets if ds.true_graph is None or ds.data.ndim != 2]
    if unusable or not len(benchmark):
        raise ValueError(
            f"'{cfg.dataset}' has {len(unusable)} of {len(benchmark)} datasets without a ground-truth "
            f"graph or without 2-D data (e.g. {unusable[:3]}). Pick an entry with a ground-truth graph.")

    data_domains = {ds.domain for ds in benchmark.datasets}
    if data_domains != {method_domain(cfg.method.name)}:
        kind = {"iid": "an i.i.d.", "timeseries": "a time-series"}[method_domain(cfg.method.name)]
        print(f"WARNING: '{cfg.method.name}' is {kind} method, the data is "
              f"{' and '.join(sorted(data_domains))}; the results are not meaningful.")

    sizes = sorted({ds.n_nodes for ds in benchmark.datasets})
    print(f"{len(benchmark)} datasets, N={sizes[0]}" + (f"..{sizes[-1]}" if len(sizes) > 1 else "")
          + f", T={benchmark.datasets[0].data.shape[0]}")
    print(f"Data fingerprint: {benchmark.fingerprint[:16]}  |  dataset + preprocessing hash: {benchmark.config_hash}")

    method = method_description(cfg.method)
    folder = benchmark.run_dir(cfg.save_path, method, method_hash(method))
    stored = (folder / "run.yaml").exists()
    if stored and cfg.skip_existing:
        # no new method run; score the stored predictions if this scoring setting is new
        run = load_run(folder)
        table = benchmark.score(run.output)
        if table.attrs["scoring_hash"] not in run.scores:
            benchmark.save(run.output, cfg.save_path)
            print(table)
            print(f"Already stored, not run again; added the table of these scoring settings: {folder}")
        else:
            print(run.scores[table.attrs["scoring_hash"]])
            print(f"Already stored, skipped: {folder}")
        return

    # ---- 2. cd_zoo: run the method -> MethodOutput --------------------------- #
    # (copies: a method must not change the data the fingerprint was taken from)
    samples = [ds.data.copy() for ds in benchmark.datasets]              # DataFrame T x N
    t0 = datetime.datetime.now()
    output, failed = benchmarking(samples, cfg, cd_method,
                                   dataset_names=[ds.name for ds in benchmark.datasets])
    runtime = datetime.datetime.now() - t0
    print(f"Method hash: {output.method_hash[:16]}")

    # ---- 3. causal_benchmarks: score and store ------------------------------- #
    # Scored with cfg.scoring (empty: the scorer's defaults). If the folder holds a run with other
    # predictions, the run did not reproduce: the bridge refuses to store it (unless
    # overwrite=true), which is reported as a warning here and the stored run is kept.
    try:
        folder = benchmark.save(output, cfg.save_path, overwrite=cfg.overwrite)
    except ValueError as err:
        if "did not reproduce" not in str(err):
            raise
        print(benchmark.score(output))
        print(f"WARNING: {err}\nThe stored run is kept and the table above (the new predictions) "
              "is not stored; overwrite=true replaces the stored run.")
        return
    run = load_run(folder)
    scoring_hash = max(run.record["scoring"], key=lambda h: run.record["scoring"][h]["scored"])
    print(run.scores[scoring_hash])                    # the table just stored
    if failed:
        print(f"WARNING: the method failed on {len(failed)} of {len(benchmark)} datasets "
              f"(scored as all-zero): {failed}")

    # what the bridge does not record: runtime, failures, the complete Hydra config
    OmegaConf.save(OmegaConf.create({
        "runtime_seconds": runtime.total_seconds(),        # the method only, without loading and scoring
        "failed_samples": failed,                          # positions of the datasets with an all-zero prediction
        "finished": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "hydra_config": OmegaConf.to_container(cfg, resolve=True),
    }), folder / "cd_zoo_run.yaml")

    print(("Reproduced the stored run: " if stored else "Saved results to: ") + str(folder))
    print("Done", datetime.datetime.now() - start)


if __name__ == "__main__":
    main()
