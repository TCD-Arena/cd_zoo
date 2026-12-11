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
    return OmegaConf.create({"verbose": 0, "method": {"name": "dummy", "max_lag": 2}})


def test_benchmarking_survives_a_failing_sample():
    import pandas as pd

    from tools.tools import benchmarking

    def method(sample, cfg):                                  # fails on the 4-variable sample
        v = sample.shape[1]
        if v == 4:
            raise RuntimeError("boom")
        return np.ones((v, v, 2)), np.ones((v, v))

    samples = [pd.DataFrame(np.zeros((10, v))) for v in (3, 4, 5)]
    output, failed = benchmarking(samples, _cfg(), method)
    predictions = output.predictions
    assert failed == [1] and predictions[0].lagged.shape == (3, 3, 2)
    assert predictions[1].lagged.shape == (4, 4, 2) and predictions[1].inst.shape == (4, 4)
    assert not predictions[1].lagged.any() and not predictions[1].inst.any()


def test_benchmarking_counts_a_nan_output_as_failed():
    import pandas as pd

    from tools.tools import benchmarking

    def method(sample, cfg):                                  # NaN on the 4-variable sample
        v = sample.shape[1]
        return np.full((v, v), np.nan if v == 4 else 1.0), None

    output, failed = benchmarking([pd.DataFrame(np.zeros((10, v))) for v in (3, 4)], _cfg(), method)
    assert failed == [1] and not output.predictions[1].summary.any()


def test_benchmarking_raises_when_every_sample_fails():
    import pandas as pd

    from tools.tools import benchmarking

    def method(sample, cfg):
        raise ValueError("wrong setting")

    with pytest.raises(ValueError, match="wrong setting"):
        benchmarking([pd.DataFrame(np.zeros((10, 3)))] * 2, _cfg(), method)


def _method_cfg(name, *overrides):
    """The method config as the scripts compose it."""
    from validate_methods import method_cfg

    return method_cfg(name, {"overrides": list(overrides)})


def test_benchmarking_returns_a_method_output():
    import pandas as pd
    from causal_benchmarks import MethodOutput

    from tools.tools import benchmarking, method_hash

    output, failed = benchmarking([pd.DataFrame(np.zeros((10, 3)))], _cfg(),
                                  lambda sample, cfg: (np.ones((3, 3, 2)), None))
    assert isinstance(output, MethodOutput) and not failed and len(output.predictions) == 1
    assert output.method["origin"]["library"] == "cd_zoo"
    assert set(output.method["origin"]) == {"library", "commit", "dirty", "diff"}
    assert output.method["name"] == "dummy" and output.method["config"] == {"max_lag": 2}
    assert output.method["weights"] == {}
    assert output.method_hash == method_hash(output.method) and len(output.method_hash) == 64


def test_method_hash_covers_library_commit_name_config_and_weights():
    from tools.tools import method_description, method_hash

    var = method_description(_method_cfg("var"))
    assert var["name"] == "var"
    assert var["config"] == {"max_lag": 3, "absolute_coefficients": True, "base_on": "coefficients"}
    assert var["weights"] == {}                                                          # no pretrained weights
    # ${ci_test} is resolved, so the CI test is part of the config
    assert method_description(_method_cfg("pcmci"))["config"]["ci_test"]["_target_"].endswith("ParCorr")

    h = method_hash(var)
    assert h == method_hash(method_description(_method_cfg("var")))                      # stable
    assert h != method_hash(method_description(_method_cfg("var", "max_lag=5")))         # config
    assert h != method_hash({**var, "name": "other"})                                    # method name
    assert h != method_hash({**var, "origin": {**var["origin"], "library": "other_zoo"}})  # library
    assert h != method_hash({**var, "origin": {**var["origin"], "commit": "x"}})         # commit
    assert h != method_hash({**var, "origin": {**var["origin"], "diff": "x"}})           # uncommitted changes
    assert h != method_hash({**var, "weights": {"model.pt": "abc"}})                     # weights


def test_weights_are_hashed_by_content_not_by_location(tmp_path):
    import hashlib
    import shutil

    from tools.tools import method_description, method_hash

    source = pytest.importorskip("pathlib").Path("methods/sdci_weights/springs_region_5_2_states_latest.pth.tar")
    if not source.exists():
        pytest.skip("SDCI checkpoint not downloaded")
    here = method_description(_method_cfg("sdci"))
    assert here["weights"] == {source.name: hashlib.sha256(source.read_bytes()).hexdigest()}
    assert here["config"] == {"cache_dir": "methods/sdci_weights"}                       # recorded

    shutil.copy(source, tmp_path / source.name)                                          # the same file elsewhere
    moved = method_description(_method_cfg("sdci", f"cache_dir={tmp_path}"))
    assert moved["config"] != here["config"] and method_hash(moved) == method_hash(here)

    (tmp_path / source.name).write_bytes(b"other weights")
    assert method_hash(method_description(_method_cfg("sdci", f"cache_dir={tmp_path}"))) != method_hash(here)


def test_unrolled_description_holds_the_base_config():
    from tools.tools import method_description, method_hash

    plain = method_description(_method_cfg("unrolled", "base=notears"))
    assert plain["config"]["base_cfg"]["lambda1"] == 0.1 and plain["config"]["base_cfg"]["name"] == "notears"
    from omegaconf import OmegaConf

    cfg = OmegaConf.merge(OmegaConf.to_container(_method_cfg("unrolled", "base=notears")),
                          {"base_cfg": {"lambda1": 0.2}})
    changed = method_description(cfg)
    assert changed["config"]["base_cfg"]["lambda1"] == 0.2 and method_hash(plain) != method_hash(changed)
