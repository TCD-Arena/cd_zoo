"""Method outputs ([effect, cause]) become causal_benchmarks.Prediction ([cause, effect])."""
import numpy as np
import pytest
from causal_benchmarks import Prediction

from tools.tools import to_prediction


def test_lagged_and_instant_are_transposed():
    lagged = np.zeros((3, 3, 2))
    lagged[2, 0, 1] = 0.7                                     # 0 -> 2 at lag 2, [effect, cause, lag]
    instant = np.zeros((3, 3))
    instant[1, 0] = 0.4                                       # 0 -> 1 at lag 0
    pred = to_prediction(lagged, instant)
    assert isinstance(pred, Prediction) and pred.summary is None
    assert pred.lagged.shape == (3, 3, 2) and pred.lagged[0, 2, 1] == 0.7
    assert pred.inst[0, 1] == 0.4


def test_summary_graph_and_binary_output():
    out = np.zeros((3, 3), dtype=bool)
    out[2, 0] = True                                          # 0 -> 2
    pred = to_prediction(out, None)
    assert pred.lagged is None and pred.inst is None
    assert pred.summary.dtype == np.float64 and pred.summary[0, 2] == 1.0


def test_invalid_output_is_rejected():
    with pytest.raises(ValueError):
        to_prediction(np.full((3, 3), np.nan))
    with pytest.raises(ValueError):
        to_prediction(np.zeros(3))


def _cfg():
    from omegaconf import OmegaConf
    return OmegaConf.create({"verbose": 0, "method": {}})


def test_benchmarking_survives_a_failing_sample():
    import pandas as pd

    from tools.tools import benchmarking

    def method(sample, cfg):                                  # fails on the 4-variable sample
        v = sample.shape[1]
        if v == 4:
            raise RuntimeError("boom")
        return np.ones((v, v, 2)), np.ones((v, v))

    samples = [pd.DataFrame(np.zeros((10, v))) for v in (3, 4, 5)]
    predictions, failed = benchmarking(samples, _cfg(), method)
    assert failed == [1] and predictions[0].lagged.shape == (3, 3, 2)
    assert predictions[1].lagged.shape == (4, 4, 2) and predictions[1].inst.shape == (4, 4)
    assert not predictions[1].lagged.any() and not predictions[1].inst.any()


def test_benchmarking_raises_when_every_sample_fails():
    import pandas as pd

    from tools.tools import benchmarking

    def method(sample, cfg):
        raise ValueError("wrong setting")

    with pytest.raises(ValueError, match="wrong setting"):
        benchmarking([pd.DataFrame(np.zeros((10, 3)))] * 2, _cfg(), method)
