"""Run a causal discovery method on your own files (split or joint CSV format).

A small, self-contained example: load the samples, optionally preprocess them,
run the method on each and print the scores. The file formats are described in
the README (Supported Data Formats).

For benchmark datasets (TCD-Arena, CausalRivers, ...) use
run_methods_on_causal_benchmarks.py, which also saves the results. Scoring is
done by causal_benchmarks.metrics in both scripts.

    python example_run.py method=var                                   # split format (default)
    python example_run.py method=var loading_mode=joint data_path=sample_datasets/joint_format/
"""
import hydra
import numpy as np
from omegaconf import DictConfig

from causal_benchmarks.metrics import score_datasets
from tools.helpers import basic_preprocess, load_joint_csv, load_split_csv
from tools.method_loader import load_cd_method
from tools.tools import benchmarking


@hydra.main(version_base=None, config_path="config", config_name="example_run.yaml")
def main(cfg: DictConfig):
    print(cfg.method)

    # Load the causal discovery method
    cd_method = load_cd_method(cfg.method.name)

    # Load the samples (data + ground-truth graph each). Two formats:
    if cfg.loading_mode == "single":
        print("Split format: one file pair per sample.")
        datasets = load_split_csv(cfg.data_path, sample=cfg.only_single_sample_index, index_col=cfg.index_col)
    elif cfg.loading_mode == "joint":
        print("Joint format: data.csv + labels.p.")
        datasets = load_joint_csv(cfg.data_path, sample=cfg.only_single_sample_index, index_col=cfg.index_col)
    else:
        raise ValueError(f"loading_mode must be 'single' or 'joint', got '{cfg.loading_mode}'")

    # Optional: drop NaN edges, standardize, cut (config/data_preprocess/basic.yaml)
    samples = basic_preprocess([ds.data for ds in datasets], cfg.data_preprocess)

    # Run the method on every sample: lagged [effect, cause, lag] and, if the
    # method has one, an instantaneous graph [effect, cause]
    lagged, instant = benchmarking(samples, cfg, cd_method)

    # Score against the labels. The summary graph is always scored; the per-lag
    # and instantaneous graphs too if the samples carry those labels.
    out = score_datasets(datasets, lagged, instant if isinstance(instant, np.ndarray) else None,
                         orientation="effect_cause")
    print(out)


if __name__ == "__main__":
    main()
