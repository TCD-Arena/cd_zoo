import numpy as np
import pandas as pd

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


def _n_vars(sample):
    """cd_zoo convention: a DataFrame is (time, vars), an ndarray (vars, time)."""
    return sample.shape[1] if isinstance(sample, pd.DataFrame) else sample.shape[0]


def benchmarking(X, cfg, method_to_test):
    """
    Run a method on every sample of the data loader's output.

    Returns ``(predictions, failed)``: one ``causal_benchmarks.Prediction`` per sample
    (see :func:`to_prediction`; the samples may differ in their number of variables) and
    the positions of the samples on which the method raised an error or returned an
    invalid output. Such a sample is reported and gets an all-zero prediction of the same
    kind as the successful ones (lagged with the same number of lags or summary, with or
    without an instantaneous graph), so one bad sample does not abort the run. If the
    method fails on every sample (e.g. a wrong setting), the first error is raised.
    """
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
    return predictions, failed
