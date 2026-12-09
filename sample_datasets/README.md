# cd_zoo sample datasets

Small self-contained test sets for quickly exercising the causal-discovery zoo
without downloading external data.

## Time-series sets (linear VAR)

The linear samples are generated via "SYNTH_data_gen" and represent a randomly
sampled linear VAR process in all format cases.

| Folder | Format | Loader | X shape | Notes |
|--------|--------|--------|---------|-------|
| `split_format/` | 10× CSV pairs (`_data.csv` + `_label.csv`) | `load_single_samples` (`example_run.py`) | (5000, 5) per file | rows=timesteps, cols=vars; label is (5,5) `[Effect, Cause]` |
| `joint_format/` | `data.csv` + `labels.p` | `load_joint_samples` (`example_run.py`) | (5000, 50) | same data, concatenated |
| `no_violation_small/` | 10 regime subdirs (`0/`..`9/`) of `.npy` | `load_numpy_ds` (`benchmark.py`) | (100, 5, 250) | CausalRivers generator; stationary (no change points) |

Run e.g.:
```bash
python example_run.py method=var                              # split_format (default)
python benchmark.py ds_name=no_violation_small method=pcmciplus  # numpy format
```
