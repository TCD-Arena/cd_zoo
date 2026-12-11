"""The local file formats load as CausalDataset objects with the right orientation."""
import numpy as np
import pandas as pd
import pytest

from tools.helpers import basic_preprocess, load_joint_csv, load_split_csv


def test_split_and_joint_samples_hold_the_same_data():
    split = load_split_csv("sample_datasets/split_format")
    joint = load_joint_csv("sample_datasets/joint_format")
    assert len(split) == len(joint) == 10
    for a, b in zip(split, joint, strict=True):
        assert a.data.shape == b.data.shape == (1000, 5)
        assert np.allclose(a.data.to_numpy(), b.data.to_numpy())
        assert np.array_equal(a.true_graph, b.true_graph)
        assert a.domain == "timeseries" and "lagged_graph" not in a.metadata


def test_split_labels_are_transposed_to_cause_effect():
    ds = load_split_csv("sample_datasets/split_format", sample=0)
    assert len(ds) == 1
    label = pd.read_csv("sample_datasets/split_format/0_label.csv", index_col=0).values   # [effect, cause]
    assert np.array_equal(ds[0].true_graph, label.T.astype(int))
    assert len(load_joint_csv("sample_datasets/joint_format", sample=3)) == 1


def test_split_format_with_lagged_and_instantaneous_labels(tmp_path):
    rng = np.random.default_rng(0)
    lagged = np.zeros((3, 3, 2))
    lagged[1, 0, 1] = 1                    # 0 -> 1 at lag 2
    lagged[2, 2, 0] = 1                    # self-link of 2
    instant = np.zeros((3, 3))
    instant[0, 2] = 1                      # 2 -> 0 at lag 0
    for i in (0, 1, 10):
        pd.DataFrame(rng.normal(size=(20, 3))).to_csv(tmp_path / f"{i}_data.csv")
        np.save(tmp_path / f"{i}_lagged_label.npy", lagged)
        pd.DataFrame(instant).to_csv(tmp_path / f"{i}_instant_label.csv")
    out = load_split_csv(tmp_path)
    assert [ds.name.rsplit("_", 1)[1] for ds in out] == ["0", "1", "10"]          # numeric order
    ds = out[0]
    assert ds.metadata["lagged_graph"].shape == (3, 3, 2) and ds.metadata["lagged_graph"][0, 1, 1] == 1
    assert ds.metadata["instantaneous_graph"][2, 0] == 1
    # the summary graph is the union, in [cause, effect]; a self-link stays
    assert ds.true_graph.tolist() == [[0, 1, 0], [0, 0, 0], [1, 0, 1]]
    with pytest.raises(FileNotFoundError):
        load_split_csv(tmp_path / "missing")


def test_preprocess():
    cfg = type("Cfg", (), {"remove_trailing_nans": True, "normalize": True, "cut_at": 5})
    frame = pd.DataFrame({"a": [1.0, 2, 3, 4, 5, 6, np.nan], "b": [2.0, 1, 4, 3, 6, 5, np.nan]})
    out = basic_preprocess([frame], cfg)[0]
    assert out.shape == (5, 2) and not out.isna().any().any()
