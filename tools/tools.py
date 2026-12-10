import numpy as np
import pandas as pd

def make_human_readable(out, d):
    """
    Transforms matrix to pd.DataFrame format specified by d
    """
    out = pd.DataFrame(out, columns=d.columns, index=d.columns)
    out = pd.concat([pd.concat([out], keys=["Cause"], axis=1)], keys=["Effect"])
    return out


def benchmarking(X, cfg, method_to_test):
    """
    Takes in the output of the data loader and perform the predictions with a specified method.
    If anything else should happen with the data beforehand we should perform this here.
    """
    ll = []
    il = []
    for x, sample in enumerate(X):
        if cfg.verbose > 0:
            print(x, "/", len(X))
        lagged, instant = method_to_test(sample, cfg.method) 
        ll.append(lagged)
        il.append(instant)
    return np.array(ll), np.array(il) if isinstance(instant, np.ndarray) else None
