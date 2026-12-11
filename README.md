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
- [Detailed Method Descriptions](docs/methods.md)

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
| **FPCMCI** ⚠️ *(stale)* | fpcmci | Constraint | ❌ | ✅  | ✅ | ✅ | [Castri et al.(2023)](https://proceedings.mlr.press/v213/castri23a.html) |
| **Causal Pretraining** | cp | Amortized | ✅ | ❌ | ✅ | ✅ | [Stein et al. (2024)](https://arxiv.org/abs/2402.09305) |
| **LCM** | lcm | Amortized | ✅ | ❌ | ✅ | ✅ | [Kougioulis et al. (2026)](https://arxiv.org/abs/2602.18662) |
| **SDCI** | sdci | Amortized | ✅ | ❌ | ❌ | ✅ | [Balsells-Rodas et al. (2025)](https://arxiv.org/abs/2110.06257) |
| **NTS-NOTEARS** | ntsnotears | Score | ✅ | ✅ | ✅ | ✅ | [Sun et al. (2021)](https://arxiv.org/abs/2109.04286) |
| **SVAR-RFCI** | svarrfci | Constraint | ❌ | ✅ | ✅ | ✅ | [Colombo et al. (2012)](https://www.jmlr.org/papers/v13/colombo12a.html) |
| **LPCMCI** | lpcmci | Constraint | ❌ | ✅ | ✅ | ✅ | [Gerhardus & Runge (2020)](https://proceedings.neurips.cc/paper/2020/hash/d8c8e63e31935c9118141b1e4c7eff3b-Abstract.html) |
| **VARMA-LiNGAM** | varma_lingam | FCM | ❌ | ✅ | ✅ | ✅ | [Hyvärinen et al. (2010)](https://www.jmlr.org/papers/v11/hyvarinen10a.html) |
| **oCSE** | ocse | Info-theoretic | ❌ | ✅ | ✅ | ✅ | [Slote et al. (2026)](https://arxiv.org/abs/2601.13365) |
| **Cross-Correlation Peak** ⚠️ *(stale)* | crosscorr | Heuristic | ❌ | ❌ | ❌ | ✅ | [Stein et al. (2025)](https://arxiv.org/abs/2503.17452) |
| **Physical Principle** ⚠️ *(stale)* | physical | Heuristic | ❌ | ❌ | ❌ | ✅ |  [Stein et al. (2025)](https://arxiv.org/abs/2503.17452) |
| **CrossCorr + Physical** ⚠️ *(stale)* | combo | Heuristic | ❌ | ❌ | ❌ | ✅ |  [Stein et al. (2025)](https://arxiv.org/abs/2503.17452) |
| **CDMI** ⚠️ *(stale)* | cdmi | Granger | ✅ | ❌ | ❌ | ✅ | [Ahmad et al. (2022)](https://arxiv.org/abs/2207.04055) |
| **SVAR-FCI** ⚠️ *(stale)* | svarfci | Constraint | ❌ | ✅ | ✅ | ✅ | [Malinsky & Spirtes (2018)](http://proceedings.mlr.press/v92/malinsky18a) |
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
>
> **Note on stale methods (⚠️).** The code of `cdmi`, `fpcmci`, `svarfci`, `crosscorr`, `physical` and `combo` is kept, but they are not validated and not maintained; loading one prints a warning with the reason (`STALE_METHODS` in `tools/method_loader.py`). `cdmi` (mxnet/gluonts) and `fpcmci` (causalflow) have no working environment. `svarfci` did not finish a single 5-variable series within 25 minutes. The CausalRivers heuristics `crosscorr`, `physical` and `combo` run, but return binary graphs built for river data and fail the checks of `validate_methods.py`.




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
├── docs/methods.md                  # Detailed description and hyperparameters of every method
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
uv run pytest                   # quick checks: registry, data formats, end-to-end runs (~20 s)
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
CDMI and FPCMCI are not part of the uv environment and are stale (not validated, see the note
under the methods table). For FPCMCI, follow the instructions at
https://github.com/lcastri/causalflow; for CDMI, `envs/cd_zoo_cdmi.yml` is the last known
conda environment (untested).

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
Methods are registered in `SPECS` at the top of the script. Stale methods (`STALE_METHODS` in
`tools/method_loader.py`) are not validated; every other registered method has an entry.
oCSE's instantaneous channel stays empty on the test data and is reported as `INFO`.

**Latest results:** [`validation_results/summary.md`](validation_results/summary.md) (all
values, generated by the script; raw rows in `validation_results/validation.csv`). In short,
all 32 validated methods pass (run of 2026-12-11); the scores check the wiring and do not rank
the methods:

| | Methods | Result |
|---|---|---|
| Time series | VAR, VAR-LiNGAM, VARMA-LiNGAM, PCMCI, PCMCI+, LPCMCI, SVAR-RFCI, DYNOTEARS, NTS-NOTEARS, oCSE, CP, `direct_crosscorr`, unrolled CDFM/Arrow/TabCausal/FoundCause/CauScale | graph, orientation and lags recovered (graph and lag AUROC ≥ 0.95), no false links on unlinked data; oCSE returns no instantaneous links on the test data (INFO) |
| Time series, weak models | LCM, SDCI | wrapper correct (LCM reproduces its official example), structure checks reported as INFO |
| Time series, unrolled AVICI | `unrolled` with `base=avici` | graph and lags recovered (AUROC 0.95 / 0.91); the instantaneous checks are INFO, because the test data has uniform noise, under which AVICI reverses orientations |
| i.i.d. | PC, GES, DirectLiNGAM, ICA-LiNGAM, NOTEARS, DAGMA, AVICI, CDFM, Arrow, TabCausal, FoundCause, CauScale | graph AUROC 0.88–1.00, correct orientation; AVICI and Arrow reverse it under the other noise type |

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
- **Optional**: `<i>_lagged_label.npy`, per-lag graph `[effect, cause, lag]`, and `<i>_instant_label.csv`, instantaneous graph `[effect, cause]`; with them the per-lag (`LAGGED`) and instantaneous (`INST`) graphs are scored too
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
│   │   ├── Y.npy                # lagged graphs: (n_samples, [n_segments,] n_vars, n_vars, max_lag) [effect, cause, lag]
│   │   ├── instant_links.npy    # instantaneous graphs: (n_samples, [n_segments,] n_vars, n_vars), optional
│   │   ├── resample_statistics.npy  # generator statistics (not read by cd_zoo)
│   │   └── config.yaml          # generator parameters (not read by cd_zoo)
│   ├── 1/
│   └── ...
└── other_violation_size/
    └── ...
```
The TCD-Arena generator writes `Y.npy` and `instant_links.npy` with a segment axis after
`n_samples`: one graph per segment of the series, so its length is 1 unless the graph
changes during generation (as in the bundled sample, `Y.npy` is `(20, 1, 5, 5, 3)`). The
ground truth is the union over the segments; files without this axis are read as well.


## 🚀 Quick Start

### Three Ways to Get Started

#### 1. Trivial Tutorial
```bash
uv run --with notebook jupyter notebook simple_usage.ipynb
```
Jupyter is not part of the uv environment, so `--with notebook` adds it for this call.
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
3. **Score**: cd_zoo does no scoring itself. It turns every result into a
   `causal_benchmarks.Prediction` (`tools.tools.to_prediction`: `lagged`, `inst` or
   `summary`, transposed to the scorer's `[cause, effect]` layout) and hands them to
   `causal-benchmarks` (`Benchmark.save` in the bridge script, `metrics.score_datasets` in
   `example_run.py`; the same scorer), which builds the labels and scores up to
   four views: `SG` (summary graph: a link at any lag, lag 0 included; lagged
   predictions are collapsed with the max over lags), `LSG` (the same for the
   lags from 1 on, for methods with a per-lag output), and for datasets with such labels
   `LAGGED` (window graph, per lag) and `INST` (instantaneous graph). Each view is judged in two ways: per graph, every graph
   with its own best threshold (`AUROC graph`, `nAUPRC graph`, `Max F1 graph`,
   `nSHD graph`, averaged over the graphs), and jointly, with one threshold for all
   graphs (`AUROC Joint`, `Max F1 Joint`, `nSHD Joint`, their thresholds and the
   precision / recall / false-positive rate at them). Thresholds are exact, so the
   numbers depend only on the order of a method's scores. See the Scoring section of the
   `causal-benchmarks` README.
   `benchmarking()` returns the predictions as a `causal_benchmarks.MethodOutput`, the object
   the `causal-benchmarks` bridge expects from a method library: next to the predictions it
   holds `method` and `method_hash` (`tools.tools.method_description`, `method_hash`).
   `method` has `origin` (the library `cd_zoo`, its git commit and, if there are uncommitted
   changes, a hash of them), `name` (the method name), `config` (the resolved method config)
   and `weights` (file name and SHA-256 of the pretrained weights the setting uses; missing
   weights are downloaded for this). `method_hash` is a SHA-256 over all of it, except the
   config keys that only say where files are stored (`cache_dir`, `weight_path`): the content
   of the weights is hashed, not their location. A new cd_zoo commit therefore gives every
   method a new hash.
4. **Save**: `run_methods_on_causal_benchmarks.py` hands the `MethodOutput` back to
   `causal-benchmarks`, which scores and stores the run (`Benchmark.save`, see
   [Causal-Benchmarks Integration](#causal-benchmarks-integration)); `example_run.py` prints
   the table. If a method raises an error on a sample or returns NaN, the sample is reported,
   scored with an all-zero prediction and listed under `failed_samples` in `cd_zoo_run.yaml`;
   a method that fails on every sample stops the run with its error. The wrappers do not
   catch errors themselves, so every failure shows up there (e.g. CP on more than 5
   variables).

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
| `preprocessing` | `[]` | preprocessing steps of `causal-benchmarks` (`standardize`, `minmax`, `window`, `aggregate`, `interpolate`, `dropna`, `astype`), applied in order, e.g. `'preprocessing=[standardize,{name: window, length: 500}]'` |
| `restrict_to_n_steps` | `-1` | use only the first N time steps of every series; shortcut for a first step `{name: window, length: N, where: first}` (a shorter series is an error) |
| `save_path` | `causal_benchmarks_results/` | results folder |
| `overwrite` | `false` | replace a stored run whose predictions differ from the new ones (default: warn that the run did not reproduce and keep the stored run) |
| `scoring` | `{}` | scoring settings of `causal-benchmarks` (`include_diagonal`, `summary_aggregation`: `max`/`sum`/`mean`, `exclude_metrics`, `exclude_graph_types`), e.g. `+scoring.summary_aggregation=mean`; empty = its defaults. Each setting is stored as its own `scores_<scoring hash>.csv` next to the same predictions |
| `skip_existing` | `false` | do not run a method whose run is already stored; its stored predictions are scored with `scoring` if that table is not stored yet |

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
    method=var method.max_lag=3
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
needed**. The script follows the bridge of `causal-benchmarks` (`causal_benchmarks.runs`):

1. `causal-benchmarks` loads and preprocesses the data (`BenchmarkConfig.load()`) and hands
   over the datasets with their **fingerprint** (a hash of the data and labels the method
   sees) and the hash of the dataset and preprocessing settings;
2. cd_zoo runs the method (`benchmarking()`) and returns a `MethodOutput`: the predictions,
   the method description (library `cd_zoo` and its commit, method name, method config,
   hashes of the pretrained weights) and the **method hash** over it;
3. `causal-benchmarks` scores the predictions and stores the run (`Benchmark.save`).

```bash
# run one method on one benchmark entry
python run_methods_on_causal_benchmarks.py dataset=lorenz96 method=var

# sweep methods × datasets with Hydra multirun
python run_methods_on_causal_benchmarks.py --multirun \
    dataset=netsim,tcd_arena,kuramoto,lorenz96 method=var,direct_crosscorr
```

Notes:
- `dataset_kwargs` are passed to the entry's loader (add keys with `+dataset_kwargs.<key>=...`).
- Preprocessing (`preprocessing=[...]`, `restrict_to_n_steps`) is done by `causal-benchmarks`,
  so the fingerprint describes the data the method saw.
- A run is stored in `causal_benchmarks_results/<data fingerprint>/<method>-<method hash>/`:
  `run.yaml` (dataset and preprocessing settings, fingerprint, method description and hash,
  prediction hash, code versions, scoring settings), `predictions.npz` (one
  `causal_benchmarks.Prediction` per dataset, `[cause, effect]`) and `scores_<scoring hash>.csv`.
  cd_zoo adds `cd_zoo_run.yaml`: the runtime of the method, the datasets it failed on and the
  full Hydra config. `causal_benchmarks.load_run(folder)` reads a run and
  `causal_benchmarks.collect_runs("causal_benchmarks_results")` gives one row per stored table.
- The same data and method setting (same cd_zoo commit, config and weights) land in the same
  folder. Running it again compares the new predictions with the stored ones. If they differ,
  the run did not reproduce: the script prints a warning with the largest difference and the
  new score table, and keeps the stored run. `overwrite=true` replaces the stored run,
  `skip_existing=true` skips the method instead of running it again (useful in sweeps).
  After a new cd_zoo commit every method has a new hash, so its runs go to new folders.
- Scoring settings (self-links, how the lags are combined into the summary graph, which
  metrics and views are computed) belong to the scorer and are not cd_zoo options; the
  script uses the scorer's defaults, which leave the diagonal out and combine
  the lags with the max. See the Scoring section of the `causal-benchmarks` README.
- Lagged predictions are collapsed to the summary graph with the max over lags (`SG`).
  A method's instantaneous prediction counts as lag 0, since the summary ground truth
  includes same-time links; `LSG` is the summary graph of the lags from 1 on.
- `tcd_arena` also gets `LAGGED` (per lag) and `INST` (instantaneous) columns, from the
  per-lag and instantaneous labels of the entry.
- Match method and data: time-series methods for time-series entries, i.i.d. methods for
  i.i.d. entries (`causal_benchmarks.list_datasets()` has a `domain` column). The script
  warns when a time-series method is pointed at i.i.d. data.
- Collections with variable *N* (e.g. `netsim`, `tcs`, `causal_audit`) give one table:
  one `Prediction` per dataset, the scorer handles graphs of different size.
- **Orientation**: `causal-benchmarks` stores `adj[i,j]=1` ⟺ *i causes j*
  (`[cause, effect]`), and a `Prediction` uses the same layout; cd_zoo methods write
  `[effect, cause]`, so `to_prediction` transposes their output (verified: VAR-LiNGAM on the 800 baseline systems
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
5. If it uses pretrained weights, add `weight_files(cfg)` to its module: it returns the weight files (downloading them if missing), whose content enters the method hash
6. Register it in `SPECS` in `validate_methods.py` and check that `uv run python validate_methods.py --methods your_method` passes (a method without a passing validation belongs in `STALE_METHODS`)
7. Add it to the methods table in this README and describe it in `docs/methods.md`; `uv run pytest` checks that registry, configs and table agree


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

## 📖 Detailed Method Descriptions

Mathematical descriptions, implementation notes and hyperparameters of every method are in
[`docs/methods.md`](docs/methods.md).
