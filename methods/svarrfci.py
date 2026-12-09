import numpy as np
import pandas as pd
from hydra.utils import instantiate
from stopit import threading_timeoutable as timeoutable
from tigramite import data_processing as pp

from methods.svar_tools import SVARRFCI


# Adapted from https://github.com/jakobrunge/neurips2020 (GPL-3.0)
def run_svarrfci(data_sample, cfg):
    # cd_zoo convention: ndarray is (vars, time), DataFrame is (time, vars).
    X = data_sample.to_numpy() if isinstance(data_sample, pd.DataFrame) else np.asarray(data_sample).T
    T, n_vars = X.shape

    def zero_prediction():
        pred = np.zeros((n_vars, n_vars, cfg.max_lag + 1))
        return pred[:, :, 1:], pred[:, :, 0]

    try:  # catch internal errors in extreme cases (e.g. very short time series with high lag)
        dataframe = pp.DataFrame(X, datatime=np.arange(T), var_names=np.arange(n_vars),
                                 data_type=np.zeros_like(X))
        model = SVARRFCI(dataframe=dataframe, cond_ind_test=instantiate(cfg.ci_test))

        @timeoutable()
        def run_with_timeout():
            model.run_svarrfci(tau_max=cfg.max_lag)
            return True

        # SVAR-RFCI occasionally freezes forever on very short series (a backend dies
        # silently), so short series run under a timeout and predict 0 if it is hit.
        if T < 10:
            print("Working with short ts, applying timeout wrapper.")
            if not run_with_timeout(timeout=5):
                print("SVAR-RFCI timeout hit, returning 0 prediction")
                return zero_prediction()
        else:
            model.run_svarrfci(tau_max=cfg.max_lag)

        pred = model._dict_to_matrix(model.pval_max, model.tau_max, model.N)
        pred = np.swapaxes(pred, 0, 1)  # -> [effect, cause, lag]
        # reverse as these are p values.
        pred = 1 - pred
        if np.isnan(pred).sum() > 0:
            print("ISSUE detected, prediction set to 0")
            pred = np.zeros(pred.shape)
        return pred[:, :, 1:], pred[:, :, 0]
    except Exception as e:
        print("Error in SVAR-RFCI: ", e)
        return zero_prediction()
