import lingam
import numpy as np


def run_varlingam(data_sample, cfg):

    if isinstance(data_sample, np.ndarray):
        data_sample = data_sample.T

    model = lingam.VARLiNGAM(lags=cfg.max_lag, criterion=cfg.criterion, prune=cfg.prune)
    model.fit(data_sample)
    # -> [effect, cause, lag]; lag 0 is the instantaneous graph
    pred = np.transpose(model.adjacency_matrices_, axes=[1,2,0])

    pred = np.abs(pred)
    return pred[:,:,1:], pred[:,:,0]
