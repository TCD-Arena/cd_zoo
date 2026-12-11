"""End to end: both scripts run a method and produce a score table."""
import subprocess
import sys
from pathlib import Path

import pytest
import yaml
from causal_benchmarks import Prediction, load_run

ROOT = Path(__file__).resolve().parents[1]
TCD_FOLDER = ["dataset=tcd_arena", "+dataset_kwargs.data_dir=sample_datasets/no_violation_small",
              "+dataset_kwargs.run=0", "+dataset_kwargs.max_systems=5"]


def _call(tmp_path, script, *overrides, fails=False):
    cmd = [sys.executable, script, "verbose=0", f"hydra.run.dir={tmp_path}/hydra", *overrides]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert (done.returncode != 0) == fails, done.stdout[-2000:] + done.stderr[-2000:]
    return done.stdout + done.stderr


def _run(tmp_path, *overrides, **kw):
    """The causal-benchmarks bridge: returns (score table, output, stored run)."""
    out = _call(tmp_path, "run_methods_on_causal_benchmarks.py", f"save_path={tmp_path}/out", *overrides, **kw)
    folders = [p.parent for p in (tmp_path / "out").rglob("run.yaml")]
    assert len(folders) == 1
    run = load_run(folders[0])
    assert len(run.scores) == 1
    return next(iter(run.scores.values())), out, run


def _printed(out: str, row: str) -> float:
    line = next(ln for ln in out.splitlines() if ln.startswith(row))
    return float(line.split()[-1])


@pytest.mark.parametrize("overrides", [[], ["loading_mode=joint", "data_path=sample_datasets/joint_format/"],
                                       ["only_single_sample_index=3", "data_preprocess.normalize=false"]],
                         ids=["split", "joint", "one_sample"])
def test_example_run_on_own_files(tmp_path, overrides):
    out = _call(tmp_path, "example_run.py", "method=var", *overrides)
    assert _printed(out, "AUROC graph") > 0.99                # linear VAR data: VAR recovers it
    assert _printed(out, "n_graphs") == (1 if "only_single_sample_index=3" in overrides else 10)


@pytest.mark.parametrize("case", [["dataset=lorenz96"], TCD_FOLDER], ids=["generated", "tcd_arena_folder"])
def test_var_on_benchmark_entries(tmp_path, case):
    table, _out, _ = _run(tmp_path, "method=var", *case)
    assert "SG" in table.columns
    assert {"AUROC graph", "nSHD graph", "AUROC Joint", "n_graphs"} <= set(table.index)
    assert 0.5 < float(table.loc["AUROC graph", "SG"]) <= 1
    if case is TCD_FOLDER:                                    # per-lag labels: the window graph too
        assert "LAGGED" in table.columns and float(table.loc["AUROC graph", "LAGGED"]) > 0.95


def test_stored_run_follows_the_bridge(tmp_path):
    from tools.tools import method_hash

    table, out, run = _run(tmp_path, "method=varlingam", *TCD_FOLDER)
    assert list(table.columns) == ["SG", "LSG", "LAGGED", "INST"]

    # <save_path>/<data fingerprint>/<method>-<method hash>/, as causal_benchmarks lays it out
    record = run.record
    assert run.path.name == f"varlingam-{record['method_hash'][:16]}"
    assert run.path.parent.name == record["fingerprint"][:16] and record["fingerprint"][:16] in out
    assert {p.name for p in run.path.iterdir()} == {"run.yaml", "predictions.npz", "cd_zoo_run.yaml",
                                                    f"scores_{next(iter(run.scores))}.csv"}
    # data side: what was loaded and how it was preprocessed
    assert record["benchmark"]["datasets"] == [{"name": "tcd_arena", "data_dir": "sample_datasets/no_violation_small",
                                                "run": 0, "max_systems": 5}]
    assert record["benchmark"]["preprocessing"] == [] and record["config_hash"] and record["n_datasets"] == 5
    # method side: library, name, config and the hash of them
    method = record["method"]
    assert method["origin"]["library"] == "cd_zoo" and method["name"] == "varlingam"
    assert method["config"] == {"max_lag": 3, "criterion": None, "prune": True} and method["weights"] == {}
    assert method["origin"]["commit"] and "diff" in method["origin"]
    assert record["method_hash"] == method_hash(method) and len(record["method_hash"]) == 64
    # the predictions
    predictions = run.output.predictions
    assert len(predictions) == 5 and all(isinstance(p, Prediction) for p in predictions)
    assert predictions[0].lagged.shape[:2] == predictions[0].inst.shape == (5, 5)
    # what cd_zoo adds
    extra = yaml.safe_load((run.path / "cd_zoo_run.yaml").read_text())
    assert extra["failed_samples"] == [] and extra["runtime_seconds"] > 0
    assert extra["hydra_config"]["method"]["name"] == "varlingam"

    # the same data and method again: same folder, reproduced; or skipped
    _table, out, again = _run(tmp_path, "method=varlingam", *TCD_FOLDER)
    assert "Reproduced the stored run" in out and again.record["prediction_hash"] == record["prediction_hash"]
    _table, out, _ = _run(tmp_path, "method=varlingam", "skip_existing=true", *TCD_FOLDER)
    assert "Already stored, skipped" in out

    # stored predictions that differ from the new ones: a warning, the stored run is kept
    record_path = run.path / "run.yaml"
    record_path.write_text(record_path.read_text().replace(record["prediction_hash"], "f" * 64))
    _table, out, kept = _run(tmp_path, "method=varlingam", *TCD_FOLDER)
    assert "WARNING" in out and "did not reproduce" in out and "AUROC graph" in out
    assert kept.record["prediction_hash"] == "f" * 64
    _table, out, replaced = _run(tmp_path, "method=varlingam", "overwrite=true", *TCD_FOLDER)
    assert "WARNING" not in out and replaced.record["prediction_hash"] == record["prediction_hash"]


def test_other_method_settings_and_preprocessing_are_other_runs(tmp_path):
    def stored(*overrides):
        _call(tmp_path, "run_methods_on_causal_benchmarks.py", f"save_path={tmp_path}/out",
              "method=var", "dataset=lorenz96", *overrides)
        return {str(p.parent.relative_to(tmp_path / "out")) for p in (tmp_path / "out").rglob("run.yaml")}

    first = stored()
    second = stored("method.max_lag=2") - first                       # other method hash, same data
    assert len(second) == 1 and next(iter(second)).split("/")[0] == next(iter(first)).split("/")[0]
    third = stored("restrict_to_n_steps=300") - first - second        # other data fingerprint, same method
    assert len(third) == 1 and next(iter(third)).split("/")[1] == next(iter(first)).split("/")[1]
    record = yaml.safe_load((tmp_path / "out" / next(iter(third)) / "run.yaml").read_text())
    assert record["benchmark"]["preprocessing"] == [{"name": "window", "length": 300, "where": "first"}]
    fourth = stored("preprocessing=[standardize]") - first - second - third
    assert len(fourth) == 1


def test_scoring_settings_add_a_table_to_the_stored_run(tmp_path):
    def call(*overrides):
        return _call(tmp_path, "run_methods_on_causal_benchmarks.py", f"save_path={tmp_path}/out",
                     "method=var", "dataset=lorenz96", *overrides)

    call()
    out = call("skip_existing=true", "+scoring.summary_aggregation=mean")   # not run again, scored again
    assert "added the table of these scoring settings" in out
    (folder,) = [p.parent for p in (tmp_path / "out").rglob("run.yaml")]
    run = load_run(folder)
    assert sorted(t.attrs["scoring"]["summary_aggregation"] for t in run.scores.values()) == ["max", "mean"]
    assert "Already stored, skipped" in call("skip_existing=true", "+scoring.summary_aggregation=mean")


def test_domain_mismatch_is_reported(tmp_path):
    _table, out, _ = _run(tmp_path, "method=lingam", "dataset=lorenz96")
    assert "WARNING" in out and "i.i.d." in out
