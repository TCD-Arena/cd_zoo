# Causal Discovery Zoo
This is a collection of Causal Discovery methods for time-series it is part of the TCD-Arena package.
While this repo can be used in a standalone manner, if you want to work in the TCD-arena framework, please refer to the main repository.

---

## 📑 Table of Contents
- [Overview](#-overview)
- [Methods Overview](#-current-causal-discovery-methods-overview)
- [Repository Structure](#-repository-structure)
- [Installation & Setup](#-installation--setup)
- [Supported Data Formats](#-supported-data-formats)
- [Quick Start](#-quick-start)
- [General Workflow](#-general-workflow)
- [Survey of Amortized Methods](docs/amortized_survey.md)
- [Contributing](#-contributing)
- [Citation](#-citation)
- [License](#-license)
- [Detailed Method Descriptions](#-detailed-method-descriptions)

---

## 📋 Overview

This repository puts causal discovery methods behind one interface and runs them on data in
several formats. It focuses on **time-series** methods and also includes **i.i.d.**
(non-time-series) methods. Scoring is not part of cd_zoo: predictions are scored by the
[`causal-benchmarks`](https://github.com/Gideon-Stein/CD_benchmarks) package, which also
provides the benchmark datasets.

1. **33 causal discovery methods**: implementations and wrappers around state-of-the-art
   algorithms with one interface, `run_<name>(data, cfg) -> (lagged, instant)`
2. **Several data formats**: your own CSV files (split or joint), TCD-Arena numpy folders,
   and every dataset of `causal-benchmarks`
3. **Hydra configuration**: one config file per method, command-line overrides and multirun
   sweeps over methods, hyperparameters and datasets
4. **Method validation**: `validate_methods.py` checks every wrapper on small synthetic data
   with known graphs

**Key Features:**
- ✅ Classical (VAR, VARLiNGAM, PC, LiNGAM, GES, DAGMA, LPCMCI, oCSE) and deep learning methods (AVICI, Causal Pretraining, LCM, ...)
- ✅ **Time-series** (VAR, PCMCI+, LPCMCI, DYNOTEARS, LCM, SDCI, oCSE, …) and **i.i.d.** (LiNGAM, PC, GES, NOTEARS, DAGMA, AVICI, CDFM, Arrow, TabCausal, FoundCause, CauScale) causal discovery
- ✅ Methods return lagged and instantaneous links separately, as scores (not thresholded graphs)
- ✅ Easy integration of new methods via the standard interface
- ✅ Runs the TCD-Arena benchmark through the `tcd_arena` entry of `causal-benchmarks`


## 🎯 Current Causal Discovery Methods Overview

| Method | Script Method Name | Type | Deep Learning | Instantaneous | Window Graph | Summary Graph | Publication |
|:-------|:-------------------|:-----|:--------------|:--------------|:-------------|:-------------|:------------|
| **Direct Cross-Correlation** | direct_crosscorr | Heuristic | ❌ | ❌ | ✅ | ✅ | Simple Correlation |
| **VAR** | var | Granger | ❌ | ❌ | ✅ | ✅ | [Stock & Watson (2001)](https://www.princeton.edu/~mwatson/papers/Stock_Watson_JEP_2001.pdf) |
| **VAR-LINGAM** | varlingam | Granger + Noise | ❌ | ✅ | ✅ | ✅ | [Hyvärinen et al. (2010)](https://onlinelibrary.wiley.com/doi/full/10.1111/j.1468-0084.2012.00710) |
| **DYNOTEARS** | dynotears | Score | ❌ | ✅ | ✅ | ✅ | [Pamfil et al. (2020)](https://arxiv.org/abs/2002.00498) |
| **PCMCI** | pcmci | Constraint | ❌ | ❌ | ✅ | ✅ | [Runge et al. (2019)](https://www.science.org/doi/10.1126/sciadv.aau4996) |
| **PCMCI+** | pcmciplus | Constraint | ❌ | ✅ | ✅ | ✅ | [Runge (2020)](https://arxiv.org/abs/2003.03685) |
| **FPCMCI**  | fpcmci | Constraint | ❌ | ✅  | ✅ | ✅ | [Castri et al.(2023)](https://proceedings.mlr.press/v213/castri23a.html) |
| **Causal Pretraining** | cp | Amortized | ✅ | ❌ | ✅ | ✅ | [Stein et al. (2024)](https://arxiv.org/abs/2402.09305) |
| **LCM** | lcm | Amortized | ✅ | ❌ | ✅ | ✅ | [Kougioulis et al. (2026)](https://arxiv.org/abs/2602.18662) |
| **SDCI** | sdci | Amortized | ✅ | ❌ | ❌ | ✅ | [Balsells-Rodas et al. (2025)](https://arxiv.org/abs/2110.06257) |
| **NTS-NOTEARS** | ntsnotears | Score | ✅ | ✅ | ✅ | ✅ | [Sun et al. (2021)](https://arxiv.org/abs/2109.04286) |
| **SVAR-RFCI** | svarrfci | Constraint | ❌ | ✅ | ✅ | ✅ | [Colombo et al. (2012)](https://www.jmlr.org/papers/v13/colombo12a.html) |
| **LPCMCI** | lpcmci | Constraint | ❌ | ✅ | ✅ | ✅ | [Gerhardus & Runge (2020)](https://proceedings.neurips.cc/paper/2020/hash/d8c8e63e31935c9118141b1e4c7eff3b-Abstract.html) |
| **VARMA-LiNGAM** | varma_lingam | FCM | ❌ | ✅ | ✅ | ✅ | [Hyvärinen et al. (2010)](https://www.jmlr.org/papers/v11/hyvarinen10a.html) |
| **oCSE** | ocse | Info-theoretic | ❌ | ✅ | ✅ | ✅ | [Slote et al. (2025)](https://arxiv.org/abs/2501.13365) |
| **Cross-Correlation Peak** | crosscorr | Heuristic | ❌ | ❌ | ❌ | ✅ | [Stein et al. (2025)](https://arxiv.org/abs/2503.17452) |
| **Physical Principle** | physical | Heuristic | ❌ | ❌ | ❌ | ✅ |  [Stein et al. (2025)](https://arxiv.org/abs/2503.17452) |
| **CrossCorr + Physical** | combo | Heuristic | ❌ | ❌ | ❌ | ✅ |  [Stein et al. (2025)](https://arxiv.org/abs/2503.17452) |
| **CDMI** | cdmi | Granger | ✅ | ❌ | ❌ | ✅ | [Ahmad et al. (2022)](https://arxiv.org/abs/2207.04055) |
| **SVAR-FCI** | svarfci | Constraint | ❌ | ✅ | ✅ | ✅ | [Malinsky & Spirtes (2018)](http://proceedings.mlr.press/v92/malinsky18a) |
| **DirectLiNGAM** *(i.i.d.)* | lingam | FCM (Noise) | ❌ | ❌ | ❌ | ✅ | [Shimizu et al. (2011)](https://www.jmlr.org/papers/v12/shimizu11a.html) |
| **PC** *(i.i.d.)* | pc | Constraint | ❌ | ❌ | ❌ | ✅ | [Spirtes et al. (2000)](http://www.mitpressjournals.org/doi/book/10.7551/mitpress/1754.001.0001) |
| **AVICI** *(i.i.d.)* | avici | Amortized | ✅ | ❌ | ❌ | ✅ | [Lorch et al. (2022)](https://arxiv.org/abs/2205.12934) |
| **CDFM** *(i.i.d.)* | cdfm | Amortized | ✅ | ❌ | ❌ | ✅ | [Qiao et al. (2026)](https://arxiv.org/abs/2607.11508) |
| **Arrow** *(i.i.d.)* | arrow | Amortized | ✅ | ❌ | ❌ | ✅ | [Thompson et al. (2026)](https://arxiv.org/abs/2605.07204) |
| **TabCausal** *(i.i.d.)* | tabcausal | Amortized | ✅ | ❌ | ❌ | ✅ | [Li et al. (2026)](https://huggingface.co/LAMDA-Tabular/TabCausal) |
| **FoundCause** *(i.i.d.)* | foundcause | Amortized | ✅ | ❌ | ❌ | ✅ | [Blöbaum et al. (2026)](https://arxiv.org/abs/2606.17516) |
| **CauScale** *(i.i.d.)* | causcale | Amortized | ✅ | ❌ | ❌ | ✅ | [Peng et al. (2026)](https://arxiv.org/abs/2602.08629) |
| **GES** *(i.i.d.)* | ges | Score-based | ❌ | ❌ | ❌ | ✅ | [Chickering (2002)](https://www.jmlr.org/papers/v3/chickering02a.html) |
| **ICA-LiNGAM** *(i.i.d.)* | ica_lingam | FCM | ❌ | ❌ | ❌ | ✅ | [Shimizu et al. (2006)](https://www.jmlr.org/papers/v7/shimizu06a.html) |
| **DAGMA** *(i.i.d.)* | dagma | Continuous-opt | ❌ | ❌ | ❌ | ✅ | [Bello et al. (2022)](https://arxiv.org/abs/2209.08037) |
| **NOTEARS** *(i.i.d.)* | notears | Continuous-opt | ❌ | ❌ | ❌ | ✅ | [Zheng et al. (2018)](https://arxiv.org/abs/1803.01422) |
| **Unrolled i.i.d. method** | unrolled | Wrapper (any i.i.d. method) | depends on `base` | ✅ | ✅ | ✅ | runs `method.base` on the time-unrolled series |

> **Note on i.i.d. methods.** `lingam`, `pc`, `ges`, `ica_lingam`, `dagma`, `notears`, `avici`, `cdfm`, `arrow`, `tabcausal`, `foundcause`, and `causcale` operate on **i.i.d.** (non-time-series) data: each sample is an `(n_vars × n_obs)` matrix and they return a single **summary graph** `[effect, cause]` (no lag dimension, no separate instantaneous channel). Unlike the time-series methods above, they are meaningfully applicable to i.i.d. benchmarks. **DirectLiNGAM** and **ICA-LiNGAM** require non-Gaussian noise for full DAG identifiability; **PC** and **GES** return a CPDAG (undirected edges where orientation is not identifiable); **NOTEARS** and **DAGMA** are continuous-optimization methods (DAGMA is the NOTEARS successor); **AVICI**, **CDFM**, **Arrow**, **TabCausal**, **FoundCause**, and **CauScale** are pretrained amortized foundation models that run a single forward pass (FoundCause additionally scores latent confounders). To run any of them on time series, use `method=unrolled method.base=<i.i.d. method>`, which applies the base method to the time-unrolled series and returns lagged and instantaneous scores.
>
> **Note on amortized time-series methods (LCM, SDCI).** These are pretrained neural networks that map a multivariate time series directly to a causal graph in a single forward pass (no per-dataset fitting). **LCM** outputs a lagged adjacency `pred[effect, cause, lag]` (supports up to 12 variables, 3 lags, 500 timesteps); **SDCI** outputs a summary graph only `[effect, cause]` (the released springs *region* checkpoint was trained on 2-D particle simulations with 4 features per node, so 1-D benchmark series are expanded to 4 features via discrete derivatives — an out-of-distribution setting where absolute accuracy is expected to be modest).




## 📁 Repository Structure

```
cd_zoo/
├── run_methods_on_causal_benchmarks.py # Bridge to `causal-benchmarks`: run methods on its entries (TCD-Arena, CausalRivers, ...)
├── example_run.py                    # Example script for your own files (split / joint CSV)
├── simple_usage.ipynb                # Trivial tutorial notebook
├── methods/                          # Causal discovery method implementations
│   ├── var.py         # Classical time series methods
│   ├──...
├── config/                           # Hydra configuration files
│   ├── predict_causal_benchmarks.yaml # Configuration of run_methods_on_causal_benchmarks.py
│   ├── example_run.yaml              # Configuration of example_run.py
│   ├── method/                       # Method-specific configurations
│   ├── ci_test/                      # Conditional independence test configurations
│   └── data_preprocess/              # Data preprocessing configurations
├── tools/                            # Utility functions (scoring lives in `causal_benchmarks.metrics`)
│   ├── tools.py                      # Core utilities
│   ├── method_loader.py              # Method registry (and which methods are i.i.d.)
│   ├── paths.py                      # Resolves weight / cache paths relative to the repo
│   └── helpers.py                    # Loaders for the local file formats, preprocessing
├── tests/                            # pytest suite (registry, formats, end-to-end runs)
├── sample_datasets/                  # Example datasets in different formats
│   ├── split_format/                 # Per-sample file format
│   ├── joint_format/                 # Batch processing format
│   └── no_violation_small/           # TCD-Arena format
├── pyproject.toml, uv.lock           # uv environment (all methods except CDMI and FPCMCI)
├── validate_methods.py               # Behavioural validation of every method
├── validation_results/               # Latest validation output
├── docs/provenance.md               # Where code, weights and default hyperparameters come from
├── docs/amortized_survey.md         # Survey of installable amortized methods
├── envs/cd_zoo_cdmi.yml              # Conda environment for CDMI (not in the uv environment)
```

## 🔧 Installation & Setup

### uv environment (recommended)

One [uv](https://docs.astral.sh/uv/) environment (`pyproject.toml` + `uv.lock`, Python 3.11) runs all methods except CDMI and FPCMCI:

```bash
# cd_zoo needs the causal-benchmarks package (scoring + datasets) in the folder next to it
git clone https://github.com/Gideon-Stein/CD_benchmarks causal_benchmarks
git clone https://github.com/TCD-Arena/cd_zoo
cd cd_zoo
uv sync                         # all methods except AVICI
uv sync --extra avici           # + AVICI (JAX)
uv run pytest                   # quick checks: registry, data formats, end-to-end runs (~10 s)
uv run python validate_methods.py   # behaviour of every method (slow)
```

Notes on the pins (see comments in `pyproject.toml`): `numpy<2` (AVICI, LCM, TabCausal),
`scipy<=1.13.1` (lingam), `setuptools<81` (`pkg_resources` for tigramite's SVAR tools and
LCM's pytorch-lightning 2.0.8), `jax<0.6` (dm-haiku in AVICI) and `pyarrow 11` (AVICI imports
`pyarrow.plasma`). LCM, Arrow and TabCausal are installed from pinned git commits.
NOTEARS and DYNOTEARS use code vendored from causalnex 0.12.1 (`methods/causalnex_structure`,
Apache-2.0), because causalnex pins numpy<1.24 and pandas<2. Pretrained checkpoints are
downloaded on first use into `methods/<method>_weights/` (CP: `methods/cp_models/pretrained_weights/`;
all git-ignored). Weight and cache paths in `config/method/*.yaml` are relative to the cd_zoo
root, so the scripts work from any directory.

### Method-Specific Environments
CDMI and FPCMCI are not part of the uv environment. For FPCMCI, follow the instructions at
https://github.com/lcastri/causalflow; for CDMI use `envs/cd_zoo_cdmi.yml`.

### Validating methods

`validate_methods.py` checks that each method behaves correctly on small synthetic data with
known graphs (generated on the fly, seeded): output contract, no silent zero fallback,
summary-graph AUROC, orientation (vs. the transposed prediction), lag indexing, the
instantaneous channel, false positives on graphs without links, determinism, and (for LCM)
the authors' own published example. Known failure modes are reported as `INFO`, e.g. LiNGAM
orientation under Gaussian noise, SDCI (springs-only checkpoint) and LCM on generic VAR data
(it recovers pairs only moderately, fails on autocorrelated series and misplaces lags, while
reproducing its official example exactly). Amortized i.i.d. models learn noise-specific
orientation cues: AVICI reverses orientations under uniform noise and Arrow under
Laplace/t3 noise, so each is checked on a noise type its prior covers and the other is
reported as `orientation_alt`. Instantaneous links are checked directed (`instant`) and with
direction ignored (`instant_skeleton`). PCMCI+ and LPCMCI score a contemporaneous pair with one
symmetric CI test (`1 - p`), so i→j and j→i tie (directed AUROC 0.912 with a perfect skeleton).
Their wrappers therefore break the tie with tigramite's `graph` output (`orient_contemp: true`,
`methods/pcmciplus.py:orient_instantaneous`): a lag-0 direction the graph rules out (mark
starting with `<`) is set to 0, while unoriented (`o-o`), conflicting (`x-x`) and absent marks
keep both scores. This only removes directions, never links, and leaves lagged scores
untouched; which pairs get oriented depends on the CI significance level α.
Methods are registered in `SPECS` at the top of the script.

**Latest results:** [`validation_results/summary.md`](validation_results/summary.md) (all
values, generated by the script; raw rows in `validation_results/validation.csv`). In short,
all methods pass; the scores check the wiring and do not rank the methods:

| | Methods | Result |
|---|---|---|
| Time series | VAR, VAR-LiNGAM, PCMCI+, LPCMCI, DYNOTEARS, NTS-NOTEARS, CP, `direct_crosscorr`, unrolled CDFM/Arrow/TabCausal/FoundCause/CauScale | graph, orientation and lags recovered (AUROC ≥ 0.98), no false links on unlinked data |
| Time series, weak models | LCM, SDCI | wrapper correct (LCM reproduces its official example), structure checks reported as INFO |
| i.i.d. | PC, GES, DirectLiNGAM, NOTEARS, DAGMA, AVICI, CDFM, Arrow, TabCausal, FoundCause, CauScale | graph AUROC 0.88–1.00, correct orientation; AVICI and Arrow reverse it under the other noise type |

```bash
# full run, refreshing the saved results
uv run python validate_methods.py --csv validation_results/validation.csv \
    --summary validation_results/summary.md
uv run python validate_methods.py --methods var pc --reps 5       # a quick subset
uv run python validate_methods.py --summary-from validation_results/validation.csv \
    --summary validation_results/summary.md                     # rebuild tables only
```

## 📊 Supported Data Formats

cd_zoo reads data in four ways. `example_run.py` reads two CSV formats for your own data
(split and joint). `run_methods_on_causal_benchmarks.py`, the bridge to `causal-benchmarks`,
reads TCD-Arena numpy folders (`tcd_arena` with `data_dir=`) and every registered dataset
of that package (see [Causal-Benchmarks Integration](#causal-benchmarks-integration)). All
four are loaded into the same dataset objects and scored by `causal-benchmarks`.

### Format 1: Split Files (Per-Sample Processing)
**Structure**: Individual files for each sample
- **Time Series File**: `<i>_data.csv`, rows = time steps, columns = variables
- **Labels File**: `<i>_label.csv`, boolean adjacency matrix `[effect, cause]` (summary graph)
- **Optional**: `<i>_lagged_label.npy`, per-lag graph `[effect, cause, lag]`, and `<i>_instant_label.csv`, instantaneous graph `[effect, cause]`; with them the per-lag (`WCG`) and instantaneous (`INST`) graphs are scored too
- **Run**: `python example_run.py data_path=<folder>/` (`loading_mode=single`, the default)
- **Use Case**: Individual sample analysis, debugging, small-scale experiments
- **Example**: `sample_datasets/split_format/`

**Directory structure:**
```
split_format/
├── 0_data.csv
├── 0_label.csv
├── 1_data.csv
└── 1_label.csv
```

### Format 2: Joint Files (Batch Processing)
**Structure**: Combined files for multiple samples
- **Time Series CSV**: one column per variable (named by node id) over a shared time index
- **Labels Pickle**: list of NetworkX graphs (one per sample); each sample uses the columns of its graph's nodes
- **Run**: `python example_run.py loading_mode=joint data_path=<folder>/`
- **Use Case**: Multi-sample processing, efficient batch evaluation
- **Example**: `sample_datasets/joint_format/`

**Files:**
```
joint_format/
├── data.csv      # All samples combined
└── labels.p   # List of NetworkX graphs
```

### Format 3: TCD-Arena Structure (Large-Scale Benchmarking)
**Structure**: Hierarchical folder organization for systematic evaluation
- **Directory hierarchy**: `main_folder/violation_type/data_regime_and_level/files`
- **Data structure**: Numpy arrays for efficient batch processing + config
- **Use Case**: Large-scale benchmarking across multiple data regimes and violation types
- **Example**: `sample_datasets/no_violation_small/`, read by the `tcd_arena` entry of `causal-benchmarks`

**Directory structure** (`dataset=tcd_arena +dataset_kwargs.data_dir=<scenario folder>` loads every run in it; `+dataset_kwargs.run=<n>` picks one):
```
tcd_arena_format/
├── no_violation_small/          # violation type + size (e.g. small graphs, no violations)
│   ├── 0/                       # one dataset instance (violation level + data regime)
│   │   ├── X.npy                # time series: (n_samples, n_vars, n_timesteps)
│   │   ├── Y.npy                # lagged graphs: (n_samples, n_vars, n_vars, max_lag) [effect, cause, lag]
│   │   ├── instant_links.npy    # instantaneous graphs: (n_samples, n_vars, n_vars), optional
│   │   ├── resample_statistics.npy  # generator statistics (not read by cd_zoo)
│   │   └── config.yaml          # generator parameters (not read by cd_zoo)
│   ├── 1/
│   └── ...
└── other_violation_size/
    └── ...
```
For assumption-violation datasets, `Y.npy` and `instant_links.npy` carry an extra
dimension after `n_samples` (graph changes during generation); the ground truth
is the union over it.


## 🚀 Quick Start

### Three Ways to Get Started

#### 1. Trivial Tutorial
```bash
jupyter notebook simple_usage.ipynb
```
You can explore basic usage with guided examples in the notebook.

#### 2. Simple Example Run (your own files)
```bash
# Run with custom method and dataset
python example_run.py \
    loading_mode="joint" \
    data_path="sample_datasets/joint_format/" \
    method=var \
    data_preprocess.normalize=False
```

Supported loading modes:
- `loading_mode="single"`: Load individual sample files
- `loading_mode="joint"`: Load batch files (CSV + pickle)

`example_run.py` prints the score table; it does not save results.

#### 3. Benchmark Datasets (TCD-Arena, CausalRivers, ...)
```bash
# One scenario of the TCD-Arena release (downloaded once by causal-benchmarks) ...
python run_methods_on_causal_benchmarks.py dataset=tcd_arena method=var \
    +dataset_kwargs.violation=obs_shock +dataset_kwargs.level=5

# ... or a local folder in TCD-Arena format (one run of it)
python run_methods_on_causal_benchmarks.py dataset=tcd_arena method=var \
    +dataset_kwargs.data_dir=/path/to/scenario/folder +dataset_kwargs.run=0
```

To sweep, use Hydra multirun (`-m`) with comma-separated values, e.g.
`python run_methods_on_causal_benchmarks.py -m dataset=tcd_arena method=var,pcmciplus method.max_lag=1,3,5 +dataset_kwargs.violation=obs_shock`.


## 📂 General Workflow

1. **Load** the data (split, joint or TCD-Arena format, or a `causal-benchmarks` entry) and,
   in `example_run.py`, drop trailing NaNs, standardize and cut it (`config/data_preprocess/basic.yaml`).
2. **Run** the method chosen with `method=<name>` (`tools/method_loader.py`); its
   hyperparameters come from `config/method/<name>.yaml` and can be overridden on the
   command line or swept with Hydra multirun. Every method has the interface
   `run_<name>(data, cfg) -> (lagged, instant)`: `data` is an ndarray `(vars, time)` or a
   DataFrame `(time, vars)`; `lagged` is `[effect, cause, lag]` (or a summary graph
   `[effect, cause]` for i.i.d. methods), `instant` is `[effect, cause]` or `None`.
3. **Score**: cd_zoo does no scoring itself. It hands the predictions to
   `causal_benchmarks.metrics.score_datasets`, which builds the labels and scores up to
   three views: `SG_max` (summary graph: a link at any lag, lag 0 included; lagged
   predictions are collapsed with the max over lags), and for datasets with such labels
   `WCG` (window graph, per lag) and `INST` (instantaneous graph). Each view is judged in two ways: per graph, every graph
   with its own best threshold (`AUROC graph`, `nAUPRC graph`, `Max F1 graph`,
   `nSHD graph`, averaged over the graphs), and jointly, with one threshold for all
   graphs (`AUROC Joint`, `Max F1 Joint`, `nSHD Joint`, their thresholds and the
   precision / recall / false-positive rate at them). Thresholds are exact, so the
   numbers depend only on the order of a method's scores. See the Scoring section of the
   `causal-benchmarks` README.
4. **Save** `scoring.csv`, the resolved `config.yaml` and optionally the predictions
   (`run_methods_on_causal_benchmarks.py`; `example_run.py` prints the table).

### Configuration

Options are set as `key=value` on the command line. Both scripts share `method` (its
hyperparameters are `method.<name>=...`, see `config/method/<method>.yaml`), `ci_test`
(conditional-independence test of the constraint-based methods, `config/ci_test/`) and
`verbose` (print progress per sample).

`run_methods_on_causal_benchmarks.py` (`config/predict_causal_benchmarks.yaml`):

| Option | Default | Meaning |
|---|---|---|
| `dataset` | `lorenz96` | name of a `causal-benchmarks` entry |
| `dataset_kwargs` | `{}` | arguments of the entry's loader, added with `+dataset_kwargs.<key>=<value>`; e.g. for `tcd_arena`: `data_dir`, `run`, `violation`, `size`, `level`, `max_systems` |
| `restrict_to_n_steps` | `-1` | use only the first N time steps of every series |
| `include_instantaneous` | `True` | count a method's instantaneous prediction as lag 0 of the summary graph |
| `remove_self_loops` | `False` | score without self-links (the diagonal) |
| `save_path` | `causal_benchmarks_results/` | results folder |
| `save_predictions` | `False` | also save the raw predictions (`preds.p`) |

`example_run.py` (`config/example_run.yaml`):

| Option | Default | Meaning |
|---|---|---|
| `loading_mode` | `single` | `single` (split format) or `joint` |
| `data_path` | `sample_datasets/split_format/` | folder with the files |
| `index_col` | `0` | index column of the data CSV |
| `only_single_sample_index` | `-1` | run only the sample at this position (`-1`: all) |
| `data_preprocess.remove_trailing_nans` | `true` | drop the rows before the first and after the last row without NaNs |
| `data_preprocess.normalize` | `true` | standardize every variable |
| `data_preprocess.cut_at` | `50000` | keep at most this many time steps |

### CausalRivers

CausalRivers runs through the `causal-benchmarks` package (next section), which loads the
graphs and discharge series from a local CausalRivers checkout:

```bash
# once: clone CausalRivers next to cd_zoo, fetch the data and generate the graph sets
git clone https://github.com/CausalRivers/causalrivers ../causalrivers
cd ../causalrivers
wget https://github.com/CausalRivers/benchmark/releases/download/First_release/product.zip
unzip product.zip && rm product.zip
uv run --project ../cd_zoo python 0_generate_datasets.py   # all graph sets (needs hydra + networkx only)
cd ../cd_zoo

# VAR on the paper's confounder_3 / East Germany set, processed as in the paper
python run_methods_on_causal_benchmarks.py dataset=causalrivers_paper \
    +dataset_kwargs.dataset=confounder_3 +dataset_kwargs.resolution=6h +dataset_kwargs.scale=false \
    remove_self_loops=true method=var method.max_lag=3
```

The `causalrivers_paper` entry processes the data exactly as the paper's experiments
(`CausalRivers/experiments`): `scale` is the paper's `normalize`, `resolution` its
resolution, and the whole series is used. Self-links are dropped before scoring, as in
the paper. With these settings VAR reproduces the paper's exported AUROCs exactly
(joint and per-sample, all 40 grid points of `confounder_3` and `root_cause_3`).
The `1_random_*` graph sets are sampled without a seed, so a fresh generation differs
from the paper's; the other sets are deterministic. The loader finds the checkout at `../causalrivers` or via `CAUSALRIVERS_REPO`.
`causalrivers_saxony_512` is the fixed Saxony test set used by Tessera.


### Causal-Benchmarks Integration

The suite integrates with the [`causal-benchmarks`](https://github.com/Gideon-Stein/CD_benchmarks) package
(a sibling project exposing ~190 causal-discovery benchmark datasets with
ground-truth graphs through a single `CausalDataset` interface). Because
`causal-benchmarks` is pip-installable and returns ready-to-use objects
(`.data` DataFrame + `.true_graph` adjacency), **no preparation/export step is
needed** — data is loaded in-process, cd_zoo runs the method (`benchmarking()`), and
`causal_benchmarks.metrics.score_datasets` does all the scoring:

```bash
# run one method on one benchmark entry
python run_methods_on_causal_benchmarks.py dataset=lorenz96 method=var

# sweep methods × datasets with Hydra multirun
python run_methods_on_causal_benchmarks.py --multirun \
    dataset=netsim,tcd_arena,kuramoto,lorenz96 method=var,direct_crosscorr
```

Notes:
- `dataset_kwargs` are passed to the entry's loader (add keys with `+dataset_kwargs.<key>=...`);
  they are part of the results folder name.
- Results go to `causal_benchmarks_results/causal_benchmarks/<dataset>[_<kwargs>]/<method>/<job>_<timestamp>/`
  (`scoring.csv`, `config.yaml`, and with `save_predictions=true` a `preds.p` holding
  `{n_nodes: (lagged, instant)}`).
- `remove_self_loops=true` scores without the diagonal (default `false`). `true_graph`
  never contains self-links. For `tcd_arena` they are taken from its per-lag labels, so
  they are scored correctly. For entries whose source system has self-links that no label
  shows (`ds.n_self_links`: CausalTime, NetSim, ...) the scorer warns, because a predicted
  self-link then counts as a false positive.
- Lagged predictions are collapsed to the summary graph with the max over lags (`SG_max`).
  A method's instantaneous prediction counts as lag 0 (`include_instantaneous=true`, the
  default), since the summary ground truth includes same-time links.
- `tcd_arena` also gets `WCG` (per lag) and `INST` (instantaneous) columns, from the
  per-lag and instantaneous labels of the entry.
- Match method and data: time-series methods for time-series entries, i.i.d. methods for
  i.i.d. entries (`causal_benchmarks.list_datasets()` has a `domain` column). The script
  warns when a time-series method is pointed at i.i.d. data.
- Collections with variable *N* (e.g. `netsim`, `tcs`, `causal_audit`) give one table:
  the methods run per node count, the scorer handles graphs of different size.
- **Orientation**: `causal-benchmarks` stores `adj[i,j]=1` ⟺ *i causes j*
  (`[cause, effect]`); cd_zoo methods write `[effect, cause]`, which the script tells the
  scorer (`orientation="effect_cause"`; verified: VAR-LiNGAM on the 800 baseline systems
  of `tcd_arena` → summary AUROC 0.98, with the wrong orientation 0.59).


---

## 🔎 Survey of Amortized Methods

[`docs/amortized_survey.md`](docs/amortized_survey.md) records which amortized causal-discovery
methods ship installable code and pretrained weights, and which of them are in cd_zoo.

---

## 🤝 Contributing

We welcome contributions to the Causal Discovery Zoo! Here's how you can help:

### 🔧 Development Status
- Full Release 1.0
- We are committed to adding more methods in the same manner in the future. 

### 🔧 Adding a New Method

1. Create method implementation in `methods/your_method.py`
2. Implement the standard interface: `def run_your_method(data_sample, cfg)`
3. Add a configuration file in `config/method/your_method.yaml`
4. Add it to `METHOD_REGISTRY` in `tools/method_loader.py` (and to `IID_METHODS` if it is an i.i.d. method)
5. Register it in `SPECS` in `validate_methods.py` and check that `uv run python validate_methods.py --methods your_method` passes
6. Add it to the methods table and the detailed descriptions in this README; `uv run pytest` checks that registry, configs and table agree


## 📄 Citation

When you use specific methods, please also cite the original papers listed in the methods table above.
If you use the Causal Discovery Zoo in your research, please cite the TCD-Arena paper:


```bibtex
@inproceedings{
stein2026tcdarena,
title={{TCD}-Arena: Assessing Robustness of Time Series Causal Discovery Methods Against Assumption Violations},
author={Gideon Stein and Niklas Penzel and Tristan Piater and Joachim Denzler},
booktitle={The Fourteenth International Conference on Learning Representations},
year={2026},
url={https://openreview.net/forum?id=MtdrOCLAGY}
}
```

---

## 📜 License

This project is part of the TCD-Arena release. Please refer to the main repository for licensing information.
The licences of the vendored code and of the method packages are listed in
[`docs/provenance.md`](docs/provenance.md); cd_zoo vendors GPL-3.0 code (`methods/svar_tools.py`).

---


# 📖 Detailed Method Descriptions

*The following sections provide detailed mathematical descriptions and implementation details for each causal discovery method.*


## Cross-correlation-Peak
Naive strategy that directs edges by looking for the lag that maximizes the cross-correlation between two time series:

$$  \underset{k \in {-k, \dots, k}}{\text{argmax}}  \hat{\rho}{X,Y}(k) = \frac{\frac{1}{n}\sum{t=1}^{n-|k|} (X_t - \bar{X})(Y_{t+k} - \bar{Y})}{s_X s_Y} ] $$

if $k$ is positive $X \rightarrow Y$ is infered. If k is negative $X \leftarrow Y$ is inferred.

Naive strategy. Has no guarantees to work.


**HPS**: 

    - max_lag: maximum lag that is evaluated in both directions.
    - filter_mode: As the method only directs each edge,an additional filter can be applied that, for each parent, selects the strongest correlation as the only child 


-----

## Physical principle
A simple var model is fitted to the time series process:

$$\mathbf{Y}_t = \mathbf{c} + \sum_{i=1}^p \mathbf{A}_i \mathbf{Y}_{t-i} + \boldsymbol{\varepsilon}_t$$

Naive strategy that simply directs all edges via the mean of the time series: 

$ x_1 \rightarrow x_2 \text{ if } \bar{x}_1 > \bar{x}_2 \text{ else } x_1 \leftarrow x_2 $


**HPS**: 

    - reverse_physical: Principle can be reversed.
    - filter_mode: : As the method only directs each edge,an additional filter can be applied that, for each parent, selects either the largest mean or the next closest mean.

-----

## Cross Correlation Peak + Reverse Physical
Combines both naive principles and only considers the union over the links

$$ \text{CrossCorr } \cup   \text{ Phsyical}$$

**HPS**: 

    - max_lag: maximum lag that is evaluated in both directions.
    - reverse_physical: Principle can be reversed.
    - filter_mode: Applies one of the three filters after the union operator.

-----

## Direct Cross Correlation

Attempts to recover the window causal graph by simply thresholding the lagged-cross-correlation Tensor.


$$ \text{Causal Strength}_{X \rightarrow Y, k}  = \frac{\frac{1}{n}\sum{t=1}^{n-|k|} (X_t - \bar{X})(Y_{t-k} - \bar{Y})}{s_X s_Y} $$



**HPS**: 

    - max_lag: maximum lag that is evaluated in both directions.

-----

## VAR
A simple var model is fitted to the time series process:

$$\mathbf{Y}_t = \mathbf{c} + \sum_{i=1}^p \mathbf{A}_i \mathbf{Y}_{t-i} + \boldsymbol{\varepsilon}_t$$

Now we either use the coefficients directly ($\mathbf{A}$) or rely on p-values of the fitted model.


**HPS**: 

    - max_lag: the order of the model
    - base_on: Whether to base decisions on 'coefficients' or 'pvalues'
    - absolute_coefficients: Whether or not to consider the absolute values of the coefficients.
-----


## Varlingam

VAR model for lagged effects + Lingam for instantanous effects.  

$$x(t) = \sum_{\tau=0}^{k} B_\tau x(t - \tau) + e(t)$$


**Key assumptions**:

- linearity
- non gaussian error
- acyclicity


**HPS**: 

    - max_lag: the order of the model (can be disabled by setting criterion)
    - criterion: Model selection criterion ('aic', 'fpe', 'hqic', 'bic', or None). If set, automatically searches for best lag.
    - prune: Whether to prune weak edges from the causal graph

-----

## Dynotears

Reformulates the structure as an optimization problem that can be solved via standard solvers by adding the aciclicity constraint via augmented lagrangian.


$$\min_{W, A} \, f(W, A) \quad \text{s.t.} \quad W \text{ is acyclic}, \tag{5}$$
$$f(W, A) = \ell(W, A) + \lambda_W \| W \|_1 + \lambda_A \| A \|_1.$$
$$\ell(W, A) = \frac{1}{2n} \| X - XW - YA \|_F^2.$$

$$F(W, A) = f(W, A) + \frac{\lambda}{2} h(W)^2 + \alpha h(W) \tag{7}$$

$$\begin{equation}
h(W) = \text{tr}\left( e^{W W^\top} \right) - d \quad \text{s.t.} \quad h(W) = 0 \iff W \text{ is acyclic}. \tag{8}
\end{equation}$$




**HPS**: 

    - max_lag: the order of the model
    - lambda_w: l1 loss for instantaneous coefficients
    - lambda_a: l1 loss for lagged coefficients
    - max_iter: number of dual ascent steps
    - h_tol: breaks earlier if acyclicity constraint is satisfied (tolerance for h(W))




-----

## PCMCI
PCMCI combines the PC algorithm with momentary conditional independence (MCI) testing.

**Algorithm**:
1. **Condition-selection step**: For each variable, identify potential parents $\widehat{\mathcal{P}}$ using iterative conditional independence tests (variant of PC1).
2. **MCI step**: Test conditional independence between variables given their selected conditions to remove false positives caused by autocorrelation.

For variables $X_t$ and $Y_{t-\tau}$, test:
$$X_t \perp\!\!\!\perp Y_{t-\tau} \mid \widehat{\mathcal{P}}(X_t) \setminus \{Y_{t-\tau}\}, \widehat{\mathcal{P}}(Y_{t-\tau})$$

**Key innovation**: Restores well-calibrated false positive rates and improves statistical power in highly autocorrelated time series.


**HPS**: 

    - max_lag: the order of the model
    - ci_test: Conditional independence test that is used.

----
## PCMCI+
Extends PCMCI to discover both lagged and contemporaneous (instantaneous) causal relationships.

**Algorithm**:
1. **Lagged discovery**: Apply PCMCI to identify lagged parents $\mathcal{P}^-(X_t)$
2. **Contemporaneous discovery**: For same-time variables, test:

$$X_t \perp\!\!\!\perp Y_t \mid \mathcal{P}^-(X_t), \mathcal{P}^-(Y_t), \mathcal{S}$$

where $\mathcal{S}$ is a separating set of contemporaneous variables.

3. **Orientation**: Orient contemporaneous links using conditional independence tests and orientation rules to ensure acyclicity within each time slice.

**Key innovation**: Handles both lagged and instantaneous causal effects while maintaining computational efficiency.

**HPS**: 

    - max_lag: the order of the model
    - ci_test: Conditional independence test that is used
    - reset_lagged_links: Whether to reset lagged links during orientation
    - contemp_collider_rule: Rule for resolving contemporaneous colliders ('majority', 'conservative', 'contemporary')
-----

## FPCMCI
Filtered PCMCI. Uses Transfer Entropy to filter out variables before applying PCMCI


**HPS**: 

    - max_lag: the order of the model
    - ci_test: Conditional independence test that is used (e.g., 'parcorr', 'robust_parcorr')

-----


## Causal Discovery using Model Invariance (CDMI)

CDMI uses Deep-Ar for Granger causality testing with knockoff-based variable selection.

**Algorithm**:
1. **Fit predictive model**: Train neural network $\hat{f}$ to predict $X_t$ from lagged variables:

$$\hat{X}_t = \hat{f}(X_{t-1}, X_{t-2}, \ldots, X_{t-p})$$

2. **Generate knockoffs**: Create knockoff variables $\tilde{X}$ that preserve the conditional distribution structure

3. **Test for causality**: For each variable $Y$, compute test statistic based on prediction improvement:

$$T_Y = \text{Importance}(Y) - \text{Importance}(\tilde{Y})$$

4. **Threshold**: Variables with $T_Y > \lambda$ are identified as causes

**Key innovation**: Combines deep learning's expressiveness with rigorous statistical guarantees via knockoff framework.


**HPS**: 

    - batch_size: Batch size for training
    - freq: Frequency parameter (required by gluonts)
    - device: Device to run on ('cpu' or 'cuda')
    - learning_rate: Learning rate for training
    - epochs: Number of training epochs
    - num_layers: Number of LSTM layers
    - num_cells: Number of LSTM cells per layer
    - dropout_rate: Dropout rate
    - context_length: Length of context window
    - num_samples: Number of samples for prediction
    - intervention_type: Type of intervention ('knockoff')
    - error_metric: Error metric for evaluation ('mae')
    - significance_test: Statistical test ('kolmo')
    - mean_std: Mean standard deviation threshold
    - step_size: Step size for windowing
    - prediction_length: Length of prediction horizon
    - normalize_effect_strength: Whether to normalize effect strengths
    - select_automatic_data_split: Whether to automatically split data
    - training_length: Length of training data
    - num_windows: Number of windows for training
    - use_cached_model: Whether to use cached model
    - save_intermediate: Whether to save intermediate results

-----
## Causal Pretraining
A Direct mapping from Time series to Window causal graph that is learned in a supervised manner from synthetic data samples. It is parameterized by an arbitrary neural network.

A direct mapping from Time Series (TS) to a Causal Graph learned via supervised learning on massive synthetic datasets. Parameterized by a neural network (e.g., Transformer).
$$ f(\mathbf{X}_{t-p:t}) \rightarrow \mathbf{A} \in [0,1]^{d \times d} $$

**Weights**: both pretrained checkpoints (5 variables, 3 lags) are downloaded on first use from the
`CausalRivers/experiments` release (`cp_models.zip`, 67 MB; checked against SHA-256) into
`methods/cp_models/pretrained_weights/`. Series with more than 5 variables get a zero prediction.


**HPS**: 

    - batch_size: Batch size (only relevant for very long time series)
    - architecture: 'transformer' or unidirectional architecture
    - weight_path: Directory of the pretrained weights (relative to the cd_zoo root)
    - batch_aggregation: How to aggregate causal estimations over batch dimension (e.g., 'mean', only relevant if time series is longer than 600)



-----


-----
## NTSNOTEARS

Nonlinear Time Series NOTEARS extends DYNOTEARS by replacing linear relationships with neural networks to capture nonlinear temporal dependencies.

**Model**: For each variable $X_t^i$:

$$X_t^i = \sum_{j=1}^d f_{ij}(X_t^j) + \sum_{j=1}^d \sum_{\tau=1}^p g_{ij}^\tau(X_{t-\tau}^j) + \varepsilon_t^i$$

where:
- $f_{ij}$: Neural network modeling instantaneous effects (subject to acyclicity)
- $g_{ij}^\tau$: 1D CNN modeling lagged effects at lag $\tau$

**Optimization**: Same acyclicity constraint as DYNOTEARS, but applied **only** to the contemporaneous network weights $W_f$:
$$\min_{f, g} \, \mathcal{L}(f, g) + \lambda h(W_f) \quad \text{s.t.} \quad h(W_f) = 0$$
where $W_f$ is a matrix representing the $L_2$ norms of the first layers of the contemporaneous neural networks $f_{ij}$. Lagged networks $g$ are unconstrained since time prevents cyclic dependencies.

**Key innovation**: Captures nonlinear relationships while maintaining differentiability for efficient optimization.



**HPS**: 

    - max_lag: the order of the model
    - seed: Random seed for reproducibility
    - h_tol: Tolerance for acyclicity constraint
    - rho_max: Maximum value for augmented Lagrangian penalty parameter
    - lambda1: L1 regularization weight for instantaneous effects
    - lambda2: L1 regularization weight for lagged effects

-----

## SVAR-FCI

Structural VAR with Fast Causal Inference (SVAR-FCI) extends the FCI algorithm to time series data with potential latent confounders.

**Model**: Assumes a structural VAR with latent variables:

$$X_t = \sum_{\tau=1}^p B_\tau X_{t-\tau} + \Gamma L_t + \varepsilon_t$$

where $L_t$ represents unobserved confounders.

**Algorithm**:
1. **Adjacency search**: Build skeleton graph using conditional independence tests on time series
2. **Orientation**: Apply orientation rules considering possible latent confounders
3. **Output**: Returns Partial Ancestral Graph (PAG) with edges:
   - $\rightarrow$: Direct causal effect
   - $\leftrightarrow$: Latent confounder
   - $\circ$: Ambiguous orientation

**Key assumption**: Causal sufficiency not required—can handle hidden confounders.

**HPS**:

    - max_lag: Maximum time lag to consider
    - ci_test: Conditional independence test
    - alpha: Significance level for independence tests

-----

## SVAR-RFCI

Really Fast Causal Inference for Structural VAR (SVAR-RFCI) is a computationally efficient variant of SVAR-FCI.

**Key difference from SVAR-FCI**: Uses more aggressive conditional independence test ordering to reduce computational cost while maintaining correctness guarantees.

**Computational improvement**: 
- SVAR-FCI: Tests all possible separating sets up to maximum size
- SVAR-RFCI: Uses heuristics to prioritize likely separating sets

**Trade-off**: Faster runtime with same asymptotic correctness but may require more data for finite-sample accuracy.

**Output**: Same PAG structure as SVAR-FCI with uncertainty about edge orientations in presence of latent confounders.

**HPS**:

    - max_lag: Maximum time lag to consider
    - ci_test: Conditional independence test  
    - alpha: Significance level for independence tests

-----


## LPCMCI

Latent PCMCI (LPCMCI) is a constraint-based causal discovery method for time series that handles **latent/hidden confounders** (Gerhardus & Runge, NeurIPS 2020). Unlike PCMCI / PCMCI+, which assume causal sufficiency (no hidden common causes), LPCMCI relaxes this assumption and outputs a **partial ancestral graph (PAG)** that can represent: directed edges (`-->`), bidirected edges (`<->` indicating latent confounders), and circle marks (`o` indicating orientation uncertainty).

**Key innovation**: LPCMCI identifies that the root cause of poor recall of FCI-type methods on autocorrelated time series is low conditional-independence test effect size. It recovers recall by including causal parents in the conditioning sets early — during edge removal — combined with novel orientation rules that already operate during the skeleton phase.

**Implementation**: wraps `tigramite.lpcmci.LPCMCI` (tigramite is already a cd_zoo dependency). The API mirrors the PCMCI+ wrapper exactly: construct a tigramite DataFrame, instantiate `LPCMCI(dataframe, cond_ind_test)`, call `run_lpcmci(tau_max=...)`. The continuous edge-score matrix is derived from `pval_max_matrix` (max p-value across all CI tests per link), reversed as `1 - p` — the **same convention as PCMCI+ / SVAR-FCI**.

**When to use**: LPCMCI is the method of choice when hidden confounders are suspected and the causal-sufficiency assumption may be violated. If causal sufficiency holds, PCMCI+ is more powerful (fewer uncertainty marks). LPCMCI is the observational fallback for the interventional CAnDOIT method.

**HPS**:

    - max_lag: Maximum time lag to consider (default 3)
    - pc_alpha: Significance level for CI tests (default 0.05)
    - ci_test: Conditional independence test (Hydra group, e.g. ParCorr)

-----


## VARMA-LiNGAM

VARMA-LiNGAM is a structural vector autoregressive moving-average model estimated using non-Gaussianity (Hyvärinen, Zhang, Shimizu & Hoyer, JMLR 2010). It extends **VAR-LiNGAM** by adding a moving-average (MA) component, allowing it to model both autoregressive and moving-average noise structure.

**Model**: `x(t) = B·x(t) + Σᵢ Aᵢ·x(t-i) + e(t) + Σⱼ Mⱼ·e(t-j)` where B is the instantaneous effect matrix, Aᵢ are AR coefficients, and Mⱼ are MA coefficients (effects of past noise terms — not edges between observed variables).

**Implementation**: wraps `lingam.VARMALiNGAM` (the `lingam` package, already a cd_zoo dependency). The API mirrors the VAR-LiNGAM wrapper: `VARMALiNGAM(order=(p,q), criterion=..., prune=...).fit(X)` → `.adjacency_matrices_`. The property returns a **tuple of two** arrays `(psis, omegas)`: `psis[0]` is the instantaneous effect matrix B (lag 0), `psis[1:]` are the lagged AR coefficients; `omegas` are the MA coefficients (ignored for structure scoring since they represent noise-term effects, not observed-variable edges). Only `psis` is used, transposed to `[effect, cause, lag]` — the same convention as VAR-LiNGAM (verified empirically: AUROC 1.0 on a known VAR, no additional transpose needed).

**Note**: VARMA coefficient estimation (via statsmodels) is considerably slower than plain VAR. The noise must be non-Gaussian for full identifiability of the instantaneous effects.

**HPS**:

    - order: (AR order, MA order) tuple (default [3, 1])
    - criterion: Lag-order selection criterion ('aic'/'fpe'/'hqic'/'bic'/None)
    - prune: Whether to prune weak edges via LASSO (default True)

-----


## oCSE

Optimal Causation Entropy (oCSE) is an information-theoretic causal discovery method for time series (Slote, Fish & Bollt, 2025). It is **training-free** (classical — no neural network, no pretrained weights) and discovers causal networks using conditional mutual information (CMI).

**Algorithm**: Two-phase approach — (1) **forward selection**: iteratively add predictors that maximise conditional mutual information with the target; (2) **backward elimination**: remove predictors that lose significance when conditioned on the remaining set. The causal rule: variable X causes Y if knowing X(t) significantly improves prediction of Y(t+1), even when controlling for all other relevant variables. Supports Gaussian, kNN, KDE, geometric-kNN, and Poisson entropic estimators.

**Implementation**: wraps `causationentropy.discover_network` (installed by `uv sync`). The function takes a `(T, n_vars)` DataFrame and returns a `networkx.MultiDiGraph` whose directed edges `(cause, effect)` carry `cmi` (conditional mutual information = edge strength), `p_value`, and `lag` attributes. The wrapper converts this into a continuous `[effect, cause, lag]` score matrix scored by CMI, split into lagged and instantaneous channels.

**Note**: The permutation testing phase (`n_shuffles` iterations per edge) can be computationally intensive; `n_shuffles` defaults to 50 (reduced from the package default) for speed.

**HPS**:

    - max_lag: Maximum time lag (default 3)
    - method: Discovery algorithm ('standard'/'alternative'/'information_lasso'/'lasso')
    - information: Entropic estimator ('gaussian'/'knn'/'kde'/'geometric_knn'/'poisson')
    - n_shuffles: Permutation-test iterations (default 50)
    - alpha_forward / alpha_backward: Significance thresholds (default 0.05)

-----

## DirectLiNGAM (i.i.d.)

DirectLiNGAM (Direct Linear Non-Gaussian Acyclic Model) estimates a linear structural equation model from **i.i.d.** observational data under the assumption of **non-Gaussian** noise [Shimizu et al. 2011]. Unlike constraint-based methods, LiNGAM is *fully identifiable*: given non-Gaussian noise it recovers the exact DAG (not just the Markov-equivalence class).

**Implementation**: wraps `lingam.DirectLiNGAM` (the same library used by `varlingam`, here without the VAR lag structure). Returns `|B|` where `B[effect, cause]` is the estimated structural coefficient matrix — matching cd_zoo's `[effect, cause]` convention directly.

**Identifiability**: with (near-)Gaussian noise the orientation of edges is **not identifiable** and some directions may be estimated arbitrarily; use this method when the data is believed to be non-Gaussian, or treat orientation results on Gaussian data with caution.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - random_state: Random seed for the estimation

-----

## PC (i.i.d.)

The PC algorithm [Spirtes, Glymour & Scheines 2000] is a **constraint-based** method that learns a causal graph by testing conditional independencies (CI) between variables and combining them into a CPDAG (Completed Partially Directed Acyclic Graph). Edges whose direction is not determined by colliders / background knowledge remain **undirected**.

**Implementation**: wraps `causallearn.search.ConstraintBased.PC.pc`. The learned CPDAG is converted to a continuous `[effect, cause]` score matrix: a directed edge `i → j` scores `1.0` at `[effect=j, cause=i]`, an undirected edge `i – j` scores `0.5` in both directions (genuine uncertainty), and an absent edge scores `0.0`.

**CI test**: the default `fisherz` (partial correlation) assumes **linear-Gaussian** relationships and is fast. For nonlinear data use e.g. `kci` or `rcit` (slower). PC's output is a CPDAG: edges that are not oriented by colliders remain undirected, which is the correct representation of the Markov-equivalence class.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - alpha: Significance level for the conditional-independence tests
    - indep_test: CI test name (e.g. `fisherz`, `kci`, `rcit`)

-----

## AVICI (i.i.d.)

AVICI (Amortized Variational Inference for Causal Inference) [Lorch et al. 2022] is a **deep-learning / amortized** method: a neural network is trained once on synthetic SCMs and, at inference time, maps a data matrix directly to a `[d, d]` matrix of per-edge posterior probabilities in a single forward pass (seconds on CPU). The default checkpoint `scm-v0` is a general-purpose model trained on a broad prior of linear & nonlinear SCMs with Gaussian / Laplace / Cauchy noise and up to 100 nodes.

**Implementation**: wraps `avici.load_pretrained(download=...)` + `model(x)`. The model is loaded once and **cached at module level** (the checkpoint download + JAX graph construction are expensive) and reused across samples. AVICI outputs `g_prob[i, j]` = P(edge `i → j`) in `[cause, effect]` orientation, so the prediction is **transposed** to cd_zoo's `[effect, cause]` convention before returning.

**Installation**: AVICI is JAX-based and an optional extra: `uv sync --extra avici`. Its training-only dependencies (`tensorflow`, `tensorflow-datasets`, the `pyarrow==10.0.1` pin) are overridden in `pyproject.toml`; they are not needed for pretrained inference. The model checkpoints are downloaded from HuggingFace on first use (~60 MB, cached).

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - download: Pretrained checkpoint name (`scm-v0` general-purpose, `neurips-linear`, `neurips-rff`, `neurips-grn`)

-----

## LCM

LCM (Large Causal Models) [Kougioulis et al. 2026] is an **amortized** temporal-structure-discovery method: a transformer-style network pretrained on a diverse mixture of synthetic and realistic time-series generators, then applied zero-shot to new data in a single forward pass. It scales to larger variable counts than earlier amortized TS methods and is competitive with classical baselines, particularly in out-of-distribution settings.

**Implementation**: wraps `lcm_pytorch` (pip-installable from GitHub). The 2.5M-parameter checkpoint is downloaded from Google Drive on first use and **cached at module level**. The model ingests a standardized time series and a lagged cross-correlation feature, and emits a lagged adjacency `pred[effect, cause, lag]`. The lag axis is **flipped** (`np.flip(axis=2)`) because the model emits lags in descending order (index 0 = highest lag) whereas cd_zoo expects ascending order (index 0 = lag 1) — identical to the convention used by the `cp` method. Orientation matches cd_zoo directly (**no transpose**). Self-loops are zeroed per lag slice. Supports up to 12 variables, 3 lags and 500 timesteps.

**Installation**: installed by `uv sync` (`lcm-pytorch`, pinned git commit of `kougioulis/LCM`). The checkpoint (~40 MB) is downloaded with `gdown` on first use and cached under `methods/lcm_weights/`.

**Output**: lagged adjacency `pred[effect, cause, lag]` (no separate instantaneous channel).

**HPS**:

    - checkpoint_size: Model size (`2.5M`; larger sizes may be released)
    - cache_dir: Directory for the downloaded checkpoint

-----

## SDCI

SDCI (Causal Discovery from Conditionally Stationary Time Series) [Balsells-Rodas et al. 2025, ICML] is an **amortized** temporal-structure-discovery method built on an NRI-style MLP edge encoder. The encoder maps a multivariate time series directly to a matrix of per-edge posterior probabilities over (hidden) regime states, yielding a **summary** causal graph in one forward pass.

**Implementation**: vendors the *minimal* model code (MLP encoder + `create_rel_rec_send` + `my_softmax`) needed for a single encoder forward pass — the state-encoder/decoder (only used for variational reconstruction during training) are not loaded, and the `torch_scatter` dependency (required only by the unused `att`/`rnn` edge encoders) is avoided entirely. The released springs *region* checkpoint is downloaded from Google Drive and **cached at module level**. The encoder weights are independent of the node count (per-node/per-edge MLPs), so the model generalises to any number of variables — only `rel_rec`/`rel_send` (rebuilt at runtime) depend on `num_atoms`.

  The checkpoint was trained on 2-D particle simulations with 4 features per node (`[x, y, vx, vy]`) over 80 timesteps. 1-D benchmark series are expanded to 4 features via discrete derivatives (position / velocity / acceleration / jerk), each normalised to `[-1, 1]`, and truncated to 80 steps — an **out-of-distribution** setting, so absolute accuracy on arbitrary benchmarks is expected to be modest. Edge probabilities are aggregated over regime states (max) to `[effect, cause]` (receiver = effect, sender = cause), matching cd_zoo's convention directly (**no transpose**).

**Installation**: no pip package; the model code is vendored in `methods/sdci.py`. Requires `torch` + `gdown`. The checkpoint (~4 MB) is cached under `methods/sdci_weights/`.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - cache_dir: Directory for the downloaded checkpoint

-----

## CDFM (i.i.d.)

CDFM (Causal Discovery Foundation Model) [Qiao et al. 2026] is a pretrained foundation model for **zero-shot** causal discovery from observational tabular data. Given a data matrix `X (N, D)`, it predicts the causal graph `G (D, D)` in a single forward pass. It is pretrained on a massive, highly diverse space of synthetic structural causal models and generalizes zero-shot to any sample size `N` and variable count `D`, outperforming baselines across 15 mechanism families and on real-world benchmarks.

**Implementation**: wraps `cdfm-base` (pip-installable, `from cdfm import CDFM`). The model is loaded once via `CDFM.from_pretrained('DMIRLAB/CDFM')` and **cached at module level** (the checkpoint download from HuggingFace is expensive) and reused across samples. CDFM **auto-standardizes** inputs and handles missing values / categorical columns internally. Its `predict` returns `probabilities[i, j]` = P(edge `i -> j`) in `[cause, effect]` orientation, so the prediction is **transposed** to cd_zoo's `[effect, cause]` convention before returning — the same convention as AVICI. (Verified empirically: transposed gives AUROC 0.89 on a known linear-Laplace SCM with a collider, as-is gives ~0.21; 0.76 on the real Sachs benchmark.)

**Installation**: installed by `uv sync` (`cdfm-base`). The checkpoint is downloaded from HuggingFace on first use and cached in the default HF cache.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - repo_id: HuggingFace repo id (default `DMIRLAB/CDFM`)

-----

## Arrow (i.i.d.)

Arrow [Thompson et al. 2026] is a **zero-shot** foundation model for causal discovery on observational tabular data. It factorizes a DAG into an undirected skeleton and a topological order (guaranteeing acyclicity by construction), uses a transformer to contextualize variables within and across observations, then predicts skeleton edge probabilities and node-order scores that together define a graph. It is trained on diverse synthetic SCMs and matches or outperforms existing methods at substantially lower inference cost.

**Implementation**: wraps `arrowfm` (pip-installable from GitHub, `from arrowfm import ArrowPredictor`). The model is loaded once via `ArrowPredictor()` (which auto-fetches the checkpoint from HuggingFace) and **cached at module level**. Arrow **standardizes** inputs internally. The wrapper calls `predict_parameters(x)` to obtain the raw edge-probability tensor `p_hat` (rather than the decoded binary adjacency), which is what `score` needs for AUROC. `p_hat` is in `[cause, effect]` orientation — i.e. `p_hat[i, j]` is the probability of the directed edge `i -> j` — following directly from the architecture: `p_hat[i,j] = a[i,j] * m[i,j]` where `a` is the symmetric skeleton probability and `m[i,j] = sigmoid(s[i]-s[j])` is the probability node `i` precedes node `j` in topological order (the `decode_dag` decoder uses the same indexing). cd_zoo scores in `[effect, cause]`, so the prediction is **transposed** (`.T`) before scoring. (Verified empirically on linear SCMs with uniform noise and known random DAGs: transposed gives AUROC 1.000 on every sample; as-is gives ~0.25 — worse than chance, the signature of a transposition error. On the real Sachs benchmark, `p_hat` `[cause, effect]` compared against causal-benchmarks' `[cause, effect]` GT directly gives AUROC 0.66.)

**Installation**: installed by `uv sync` (`arrowfm`, pinned git commit). The checkpoint is auto-fetched from HuggingFace on first use and cached in the default HF cache.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - (none; the model is loaded from the released checkpoint)

-----

## TabCausal (i.i.d.)

TabCausal [Li et al. 2026] is a **zero-shot** foundation model for causal discovery on observational tabular data. It uses an axial transformer that alternates attention over variables and over observations, predicts directed-edge logits via a bilinear head, and is trained on a large, diverse distribution of synthetic SCMs spanning many graph families, mechanisms, and sample sizes. It generalises zero-shot to unseen node counts, sample sizes, and SCM families, and supports an optional intervention-indicator channel (unused here, as cd_zoo feeds purely observational data).

**Implementation**: wraps the `tabcausal` package (`from tabcausal import TabCausalPredictor`). The predictor is loaded once via `TabCausalPredictor(checkpoint_path)` (checkpoint auto-fetched from HuggingFace via `hf_hub_download`) and **cached at module level**. TabCausal **standardizes** each variable within-graph internally. The cd_zoo wrapper builds the two-channel input `[observations, variables, 2]` (value + zero intervention flag) from the `(n_obs × n_vars)` table, calls `predict_proba`, and transposes the result. TabCausal's `predict_proba` returns `probabilities[i, j]` = P(edge `i -> j`) in `[cause, effect]` orientation, so the prediction is **transposed** to `[effect, cause]` — the same convention as AVICI and CDFM. (Verified empirically: transposed gives AUROC 1.0 on a known linear collider-chain SCM, as-is gives ~0.52; 0.74 on the real Sachs benchmark.)

**Installation**: installed by `uv sync` (`tabcausal`, pinned git commit of `LAMDA-Tabular/TabCausal`). The checkpoint is auto-fetched from HuggingFace on first use and cached in the default HF cache.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - `repo_id` (default `LAMDA-Tabular/TabCausal`)
    - `checkpoint` (default `checkpoints/tabcausal-base.pt`)
    - `device` (default auto)

-----

## GES (i.i.d.)

GES (Greedy Equivalence Search) [Chickering 2002] is a **score-based** causal discovery algorithm for i.i.d. observational data. Rather than performing conditional-independence tests (as PC does), GES searches over the space of CPDAGs (Markov equivalence classes of DAGs) by greedily adding edges in a forward phase and then deleting edges in a backward phase, each step maximising a decomposable score. With the default BIC score it assumes (near-)linear-Gaussian relationships; causal-learn also provides cross-validated and marginal-general score variants for non-Gaussian / nonlinear data. Like PC, GES returns a CPDAG: edges whose orientation is not determined by the score alone remain undirected.

**Implementation**: wraps `causallearn.search.ScoreBased.GES.ges` (causal-learn is already a dependency of cd_zoo, used by the PC method). The function returns a dict whose `'G'` entry is a causal-learn `GeneralGraph` whose `.graph` attribute encodes the learned CPDAG with the standard endpoint convention (`-1` tail, `1` arrowhead) — **exactly the same format PC produces**. The prediction is therefore derived with the **same `_cpdag_to_scores` helper** as PC (imported from `methods.pc` rather than duplicated): directed edges score `1.0`, undirected edges `0.5`, absent edges `0.0`, in `[effect, cause]` orientation (no transpose).

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - `score_func` (default `local_score_BIC`; alternatives: `local_score_CV_general`, `local_score_marginal_general`)
    - `maxP` (default `null` = no cap on number of parents)

-----

## ICA-LiNGAM (i.i.d.)

ICA-LiNGAM [Shimizu et al. 2006] is the original **LiNGAM** estimator for i.i.d. observational data: a linear non-Gaussian acyclic model estimated via Independent Component Analysis. It first separates the data into independent components using ICA and then permutes them into a causal ordering. Like DirectLiNGAM it is fully identifiable (recovers the exact DAG, not just the Markov-equivalence class) only when the noise is non-Gaussian, but it can be more brittle for large variable counts and is best suited to smaller graphs.

**Implementation**: wraps `lingam.ICALiNGAM` (the `lingam` package, already a dependency of cd_zoo via the DirectLiNGAM method). The API is **identical to DirectLiNGAM** — `ICALiNGAM().fit(X)` then `.adjacency_matrix_` — so the wrapper mirrors `methods.lingam` exactly. The absolute value `|adjacency_matrix_|` is returned as the per-edge score. `adjacency_matrix_` is stored in companion form `B[effect, cause]` (coefficient of the cause in the effect's structural equation), matching cd_zoo's `[effect, cause]` convention — **no transpose** is applied (same orientation as DirectLiNGAM; verified empirically: AUROC 1.0 as-is on a known linear non-Gaussian collider-chain SCM).

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - `random_state` (default `0`)

-----

## DAGMA (i.i.d.)

DAGMA (DAGs via M-matrices and a Log-Determinant acyclicity characterization) [Bello, Aragam, Ravikumar 2022] is a **continuous-optimization** causal discovery method for i.i.d. observational data. Like NOTEARS it replaces the combinatorial acyclicity constraint with a smooth, differentiable surrogate, but DAGMA uses a log-determinant formulation `h(W) = -log det(sI − W∘W) + d·log s` (over M-matrices) that has better-conditioned gradients, is about an order of magnitude faster than NOTEARS, and is better at detecting large cycles. It fits a weighted adjacency matrix `W` by a path-following sequence of unconstrained problems solved with accelerated gradient descent.

**Implementation**: wraps `dagma.linear.DagmaLinear`. The API is `DagmaLinear(loss_type).fit(X, lambda1)` → `.W_est`, a weighted weight matrix. DAGMA follows the NOTEARS convention where the reconstruction loss is `||X − X @ W||²`, i.e. `x_j = Σ_k W[k, j] · x_k`; thus `W[k, j]` is the coefficient of cause `x_k` in the equation of effect `x_j` — i.e. `W[cause, effect]`. cd_zoo scores in the `[effect, cause]` convention, so the prediction is **transposed** (`|W_est|.T`) before returning. (Note this is the opposite of DirectLiNGAM, whose `adjacency_matrix_` is already `[effect, cause]`. Verified empirically: transposed gives AUROC 1.0 on a known linear collider-chain SCM, as-is gives ~0.30.) Self-loops on the diagonal are zeroed, and the tqdm progress bar is silenced by temporarily patching DAGMA's module-level `tqdm` name.

**Installation**: installed by `uv sync` (`dagma`).

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - `loss_type` (default `l2` for continuous data; use `logistic` for binary)
    - `lambda1` (default `0.02`, the L1 sparsity penalty)
    - `w_threshold` (default `0.0`; if >0, hard-threshold small weights before scoring)

-----


## NOTEARS (i.i.d.)

NOTEARS [Zheng et al. 2018] learns a linear SEM with a least-squares loss and an L1 penalty under the smooth acyclicity constraint `h(W) = tr(exp(W∘W)) − d = 0`, solved by an augmented Lagrangian.

**Implementation**: the causalnex 0.12.1 implementation vendored in `methods/causalnex_structure` (same code base as DYNOTEARS), via `from_numpy_lasso(X, beta=lambda1)` (`from_numpy` if `lambda1 = 0`). Edge weights are `W[cause, effect]`, so `|W|` is **transposed** to `[effect, cause]`; the diagonal is zeroed. NOTEARS is known to exploit marginal-variance ordering (Reisach et al. 2021); `standardize=True` gives the scale-free variant.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - `lambda1` (default `0.1`, L1 penalty; `0` = unpenalised NOTEARS)
    - `max_iter` (default `100`), `h_tol` (default `1e-8`)
    - `w_threshold` (default `0.0`; >0 prunes small weights before scoring)
    - `standardize` (default `False`)

-----


## Unrolled (any i.i.d. method on time series)

`unrolled` runs any i.i.d. method on a time series. The series is turned into a window matrix whose columns are the variables at offsets `t, t−1, …, t−L` (`T − L` rows, `D·(L+1)` columns), the base method is run on it, and its graph is read back: edges `X_{j,t−l} → X_{i,t}` become `lagged[i, j, l−1]` and edges `X_{j,t} → X_{i,t}` the instantaneous graph. Edges into lagged columns or backwards in time are discarded. Rows overlap and the series is autocorrelated, so the i.i.d. assumption of the base method is violated by design.

**Output**: lagged graph `[effect, cause, lag]` and, with `instantaneous=True`, the instantaneous graph.

**HPS**:

    - `base`: the wrapped i.i.d. method (avici, arrow, cdfm, tabcausal, foundcause, causcale, lingam, ica_lingam, pc, ges, dagma, notears)
    - `max_lag` (default `3`)
    - `standardize` (default `True`; z-score every unrolled column)
    - `instantaneous` (default `True`)
    - `base_cfg`: overrides for the base method's own config

-----


## FoundCause (i.i.d.)

FoundCause [Blöbaum et al. 2026] is a pretrained transformer (139M parameters) for **zero-shot** causal discovery from observational data **with latent confounders**. It is trained on synthetic SCMs with 2-50 variables and 100-600 samples whose prior includes hidden confounders, measurement error and missing values, and outputs directed edge probabilities plus a symmetric hidden-confounder score matrix.

**Implementation**: the inference-only model file `foundcause.py` is vendored unchanged in `methods/foundcause_src` (Apache-2.0); the checkpoint (556 MB) is downloaded from the `checkpoint-2026-11` GitHub release on first use and loaded with `weights_only=True`. The wrapper calls the official `predict`, which averages `n_runs` passes over random column permutations and 90% row subsets (fixed seeds); NaN entries are treated as missing. `probabilities[i, j]` = P(`i -> j`) is `[cause, effect]`, so it is **transposed**. `foundcause_predict(X, cfg)` returns the full output including the confounder matrix `C`. (Verified empirically: AUROC 0.97 on random 10-node linear SCMs with uniform noise, 0.75 if not transposed; 0.68 on Sachs, all 7466 rows.) Slow on CPU (~80 s for 10 variables × 1000 rows); use a GPU.

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - n_runs: permutation-averaged passes (default 10)
    - max_samples: row cap per pass (default 5000)
    - temperature: logit scaling (default 1.0)
    - device: auto | cpu | cuda
    - cache_dir: Directory for the downloaded checkpoint

-----

## CauScale (i.i.d.)

CauScale [Peng et al. 2026] is a pretrained two-stream axial transformer for **zero-shot** causal discovery on large graphs (trained on 10-500 nodes, linear and NN mechanisms). A data stream attends over samples and variables, a graph stream over a precision-matrix "graph prior", and a top layer classifies every unordered pair into {no edge, `i -> j`, `j -> i`}.

**Implementation**: the upstream repository has no license file (the HuggingFace model card states Apache-2.0), so no code is vendored: on first use the repo is cloned at a pinned commit into `cache_dir` and only its plain-PyTorch `src/model/modules.py` is imported (no Lightning/torchmetrics pins). `methods/causcale.py` re-implements the official inference path: precision matrix of 500 rows drawn with seed 42 (`pinv(cov)` below 100 variables, Ledoit-Wolf above), rows thinned with step `N // 1000` and standardized, intervention indicators zero, pair probabilities from the 3-way softmax. The HuggingFace checkpoint is loaded with `weights_only=True` (only `argparse.Namespace` allow-listed). Probabilities are `[cause, effect]` and **transposed**. (Verified empirically: AUROC 0.94 on random 10-node linear SCMs with uniform noise, 0.63 if not transposed; 0.60 on Sachs.)

**Output**: single summary graph `[effect, cause]` (no lags, no separate instantaneous channel).

**HPS**:

    - checkpoint: synthetic (default) | sergio (gene-expression model)
    - sample_size: rows are thinned with step N // sample_size (default 1000)
    - feature_sample_size: rows for the precision-matrix prior (default 500)
    - device: auto | cpu | cuda
    - cache_dir: Directory for the repo clone and checkpoint
