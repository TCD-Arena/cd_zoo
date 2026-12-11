"""Run a causal discovery method on your own files (split or joint CSV format).

A small, self-contained example: load the samples, optionally preprocess them,
run the method on each and print the scores. The file formats are described in
the README (Supported Data Formats).

For benchmark datasets (TCD-Arena, CausalRivers, ...) use
run_methods_on_causal_benchmarks.py, which goes through the causal_benchmarks bridge
(data fingerprint, stored runs). Scoring is done by causal_benchmarks in both scripts.

    python example_run.py method=var                                   # split format (default)
    python example_run.py method=var loading_mode=joint data_path=sample_datasets/joint_format/
"""
import hydra
from causal_benchmarks.metrics import score_datasets
from omegaconf import DictConfig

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

    # Run the method on every sample. A method returns lagged [effect, cause, lag] and,
    # if it has one, an instantaneous graph [effect, cause]; benchmarking() turns each
    # result into a causal_benchmarks.Prediction ([cause, effect], like the labels) and
    # returns them as a causal_benchmarks.MethodOutput, together with the description of
    # the method (library and commit, name, config, weight hashes) and the hash of it
    output, failed = benchmarking(samples, cfg, cd_method)
    print(f"Method hash: {output.method_hash[:16]}")
    if failed:
        print(f"WARNING: the method failed on {len(failed)} of {len(samples)} samples (scored as all-zero): {failed}")

    # Score against the labels. The summary graph is always scored; the per-lag
    # and instantaneous graphs too if the samples carry those labels.
    out = score_datasets(datasets, output.predictions)
    print(out)


if __name__ == "__main__":
    main()
