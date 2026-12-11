# cd_zoo sample datasets

Small self-contained test sets for quickly exercising the causal-discovery zoo
without downloading external data.

## Time-series sets (linear VAR)

The linear samples are generated via "SYNTH_data_gen" and represent a randomly
sampled linear VAR process in all format cases.

| Folder | Format | Loader | X shape | Notes |
|--------|--------|--------|---------|-------|
| `split_format/` | 10× CSV pairs (`_data.csv` + `_label.csv`) | `load_split_csv` (`example_run.py`) | (1000, 5) per file | rows=timesteps, cols=vars; label is (5,5) `[Effect, Cause]` |
| `joint_format/` | `data.csv` + `labels.p` | `load_joint_csv` (`example_run.py`) | (1000, 50) | same data, concatenated |
| `no_violation_small/` | 2 run subdirs (`0/`, `1/`) of `.npy` | `causal-benchmarks` `tcd_arena` entry with `data_dir=` (`run_methods_on_causal_benchmarks.py`) | (20, 5, 250) / (20, 5, 1000) | TCD-Arena generator (see each run's `config.yaml`); stationary (no change points) |

Run e.g.:
```bash
python example_run.py method=var                              # split_format (default)
python run_methods_on_causal_benchmarks.py dataset=tcd_arena method=pcmciplus \
    +dataset_kwargs.data_dir=sample_datasets/no_violation_small   # TCD-Arena numpy format
```
