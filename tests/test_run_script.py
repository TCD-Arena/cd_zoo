"""End to end: both scripts run a method and produce a score table."""
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
TCD_FOLDER = ["dataset=tcd_arena", "+dataset_kwargs.data_dir=sample_datasets/no_violation_small",
              "+dataset_kwargs.run=0", "+dataset_kwargs.max_systems=5"]


def _call(tmp_path, script, *overrides):
    cmd = [sys.executable, script, "verbose=0", f"hydra.run.dir={tmp_path}/hydra", *overrides]
    done = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    return done.stdout


def _run(tmp_path, *overrides):
    """The causal-benchmarks bridge: returns (saved table, stdout, result folder)."""
    out = _call(tmp_path, "run_methods_on_causal_benchmarks.py", f"save_path={tmp_path}/out", *overrides)
    tables = list((tmp_path / "out").rglob("scoring.csv"))
    assert len(tables) == 1
    return pd.read_csv(tables[0], index_col=0), out, tables[0].parent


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
    table, _out, folder = _run(tmp_path, "method=var", *case)
    assert "SG_max" in table.columns and (folder / "config.yaml").is_file()
    assert {"AUROC graph", "nSHD graph", "AUROC Joint", "n_graphs", "runtime", "method"} <= set(table.index)
    assert 0.5 < float(table.loc["AUROC graph", "SG_max"]) <= 1
    if case is TCD_FOLDER:                                    # per-lag labels: the window graph too
        assert "WCG" in table.columns and float(table.loc["AUROC graph", "WCG"]) > 0.95


def test_instantaneous_view_and_saved_predictions(tmp_path):
    table, _out, folder = _run(tmp_path, "method=varlingam", "save_predictions=true", *TCD_FOLDER)
    assert list(table.columns) == ["SG_max", "WCG", "INST"] and (folder / "preds.p").is_file()


def test_domain_mismatch_is_reported(tmp_path):
    _table, out, _folder = _run(tmp_path, "method=lingam", "dataset=lorenz96")
    assert "WARNING" in out and "i.i.d." in out
