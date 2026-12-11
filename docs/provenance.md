# Provenance of code, weights and hyperparameters

Where every method's code, pretrained weights and default hyperparameters come from.
**unknown** marks what is not documented anywhere we could check (as of 2026-12-09).
Licences were read from the upstream repositories and the installed package metadata;
this is a record, not legal advice.

## cd_zoo's own licence

**unknown (not decided).** The repository vendors GPL-3.0 code (`methods/svar_tools.py`)
and depends on GPL-3.0 packages (tigramite, causalflow), so a released cd_zoo has to carry
a GPL-3.0-compatible licence. Two sources have no licence file: gCause (basis of CDMI) and
the SDCI repository (see below).

## 1. Code

Vendored code lives in this repository; packages are pinned in `pyproject.toml` / `uv.lock`
(git sources at the commits listed there).

| Method(s) | Code | Source | Version | Licence | Changes |
|---|---|---|---|---|---|
| `var` | package `statsmodels` | statsmodels | 0.15.0 | BSD-3-Clause | wrapper |
| `varlingam`, `varma_lingam`, `lingam`, `ica_lingam` | package `lingam` | cdt15/lingam | 1.13.0 | MIT | wrapper |
| `pcmci`, `pcmciplus`, `lpcmci` | package `tigramite` | jakobrunge/tigramite | 5.2.10.1 | GPL-3.0 | wrapper; lag-0 orientation from tigramite's graph (`orient_contemp`) is ours |
| `svarfci`, `svarrfci` | vendored `methods/svar_tools.py` | jakobrunge/neurips2020 (`svarfci.py`, `svarrfci.py`) | commit unknown | GPL-3.0 | unknown (no record of changes) |
| `dynotears`, `notears` | vendored `methods/causalnex_structure/` | mckinsey/causalnex | 0.12.1 | Apache-2.0 | intra-package imports made relative (see its README) |
| `ntsnotears` | vendored `methods/ntsnotears_tools.py` | xiangyu-sun-789/NTS-NOTEARS | commit unknown | Apache-2.0 | "adapted"; details unknown; unit-variance assert turned into a warning |
| `fpcmci` | package `causalflow` (separate environment) | lcastri/causalflow | unknown | GPL-3.0 | wrapper |
| `cdmi` | `methods/cdmi.py`, `methods/cdmi_tools.py` | own re-implementation of wasimahmadpk/gCause (CDMI) | — | gCause: no licence file | re-implementation |
| `cp` | `methods/causal_pretraining.py`, `methods/cp_models/gru.py` | Gideon-Stein/CausalPretraining (own) | unknown | no licence file | inference only |
| `cp` (transformer) | `methods/cp_models/informer.py` | martinwhl/Informer-PyTorch-Lightning | commit unknown | Apache-2.0 | adapted (sparse attention removed, per its header) |
| `crosscorr`, `physical`, `combo`, `direct_crosscorr` | `methods/baseline_methods.py` | CausalRivers baselines (own) | — | CausalRivers repo: no licence file | — |
| `pc`, `ges` | package `causal-learn` | py-why/causal-learn | 0.1.4.8 | MIT | wrapper |
| `dagma` | package `dagma` | kevinsbello/dagma | 1.1.1 | Apache-2.0 | wrapper; silences its progress bar |
| `ocse` | package `causationentropy` | unknown (PyPI) | 1.1.0 | MIT | wrapper |
| `avici` | package `avici` (optional extra) | larslorch/avici | 1.0.7 | MIT | wrapper |
| `cdfm` | package `cdfm-base` | DMIRLAB-Group/CDFM | 0.1.0 | Apache-2.0 | wrapper |
| `arrow` | package `arrowfm` (git) | ryan-thompson/arrowfm | `3f9a22ce667a` | MIT | wrapper |
| `tabcausal` | package `tabcausal` (git) | LAMDA-Tabular/TabCausal | `70d009c7fc10` | unknown (no licence file or metadata) | wrapper |
| `lcm` | package `lcm-pytorch` (git) | kougioulis/LCM | `3b350f80b1a8` | Apache-2.0 | wrapper; window averaging and lag-axis flip are ours |
| `sdci` | vendored model parts in `methods/sdci.py` | charlio23/SDCI (parts from ethanfetaya/NRI and loeweX/AmortizedCausalDiscovery) | commit unknown | SDCI: no licence file; NRI / ACD: MIT | only the MLP-encoder path |
| `foundcause` | vendored `methods/foundcause_src/` | amazon-science/foundcause | `d937cbfcb1db` | Apache-2.0 | unchanged (see its README) |
| `causcale` | cloned at runtime, not vendored | OpenCausaLab/CauScale | `9d4766bbe5ef` | no licence file (model card: Apache-2.0) | inference path re-implemented in `methods/causcale.py` |
| `unrolled` | `methods/unrolled.py` | ours | — | — | — |

Other runtime dependencies with a licence worth noting: `stopit` (SVAR-FCI/RFCI timeouts)
declares GPLv3 in its licence field and MIT in its classifiers, so its licence is unclear.

## 2. Pretrained weights

All are downloaded on first use and git-ignored.

| Method | Source | Checkpoint | Integrity check |
|---|---|---|---|
| `cp` | GitHub release CausalRivers/experiments `weights/cp_models.zip` | `pretrained_weights/{transformer,unidirectional}.ckpt` | SHA-256 |
| `lcm` | Google Drive (ids from the LCM README, "Pretrained Models") | `LCM_<size>.ckpt`, default 2.5M | none |
| `sdci` | Google Drive id `1TpHG9nmK2VDXplZGoGxLpFOpITwMhAOd` (from the SDCI repository; exact location unknown) | `springs_region_5_2_states_latest.pth.tar` | SHA-256 on download; loaded with `weights_only=True` |
| `avici` | Hugging Face `larslorch/avici` | `scm-v0` | none |
| `cdfm` | Hugging Face `DMIRLAB/CDFM` | package default | none |
| `arrow` | Hugging Face `ryan-thompson/arrowfm-base` | package default | none |
| `tabcausal` | Hugging Face `LAMDA-Tabular/TabCausal` | `checkpoints/tabcausal-base.pt` | none |
| `foundcause` | GitHub release amazon-science/foundcause `checkpoint-2026-11` | `checkpoint.pt` | none |
| `causcale` | Hugging Face `OpenCausaLab/causcale-model` | `synthetic/auprc=0.905_migrated.ckpt` | code pinned to a commit |

Licences of the weights themselves: unknown unless the model card states one (CauScale: Apache-2.0).

## 3. Hyperparameter defaults (`config/method/*.yaml`)

**TCD-Arena grid** = the search space of the TCD-Arena experiments (the sweep script,
`scripts/run_all_methods_on_data_release.sh`, was removed in December 2026; the grid of each
method is in the table). There, `max_lag` came from the dataset folder name: `big` 2/4/6,
`small` 1/3/5, `tiny` 1/2/3, `large` 3 (CP is fixed at 3), and NTS-NOTEARS ran on the first
33 systems of each run. The nonlinear CI test GPDC was run for `pcmci` and `pcmciplus`
(`reset_lagged_links` ∈ {True, False}) with `max_lag=3` on `nl_rbf_small` and `nl_comp_small`.
**ours** = a choice made in cd_zoo, with the reason given.

| Method | Default | Source |
|---|---|---|
| `direct_crosscorr` | `max_lag=3` | TCD-Arena grid (no other hyperparameters) |
| `var` | `max_lag=3`, `base_on=coefficients`, `absolute_coefficients=True` | TCD-Arena grid: `base_on` ∈ {coefficients, p_values}; `absolute_coefficients` fixed |
| `varlingam` | `max_lag=3`, `criterion=None`, `prune=True` | TCD-Arena grid: `prune` ∈ {True, False}; `criterion=None` (fixed lag) ours |
| `pcmci` | `max_lag=3`, `ci_test=ParCorr` | TCD-Arena grid: `ci_test` ∈ {ParCorr, RobustParCorr}; `pc_alpha` chosen by tigramite (`None`), 0.01 for RegressionCI |
| `pcmciplus` | as `pcmci`, `contemp_collider_rule=majority`, `reset_lagged_links=False`, `orient_contemp=True` | TCD-Arena grid: `reset_lagged_links` ∈ {True, False}; `contemp_collider_rule`: tigramite default; `orient_contemp` ours (breaks the symmetric lag-0 p-value tie, decided 2026-12-08) |
| `lpcmci` | `max_lag=3`, `pc_alpha=0.05`, `orient_contemp=True` | `max_lag`: unknown; `pc_alpha`: tigramite default; `orient_contemp` ours (as PCMCI+) |
| `dynotears` | `max_lag=3`, `lambda_w=0.1`, `lambda_a=0.1`, `max_iter=100`, `h_tol=1e-8` | TCD-Arena grid: `lambda_w`, `lambda_a` ∈ {0.1, 0.3}, `max_iter` ∈ {100, 40}, `h_tol` ∈ {1e-8, 1e-5}; origin of the grid values unknown |
| `ntsnotears` | `max_lag=3`, `h_tol=1e-60`, `rho_max=1e16`, `lambda1=0.005`, `lambda2=0.01`, `seed=42` | TCD-Arena grid: `h_tol` ∈ {1e-60, 1e-10}, `rho_max` ∈ {1e16, 1e18}, `lambda1` ∈ {0.005, 0.001}, `lambda2` ∈ {0.01, 0.001}; origin of the values unknown; `w_threshold=0` ours (threshold-free scoring) |
| `svarfci` | `max_lag=5`, `ci_test=ParCorr` | unknown (not in the TCD-Arena grid) |
| `svarrfci` | `max_lag=3`, `ci_test=ParCorr` | TCD-Arena grid: `ci_test` ∈ {ParCorr, RobustParCorr} |
| `fpcmci` | `max_lag=3`, `ci_test=parcorr` | TCD-Arena grid: `ci_test` ∈ {parcorr, robust_parcorr} |
| `cp` | `architecture=transformer`, `batch_size=16`, `batch_aggregation=mean` | TCD-Arena grid: `architecture` ∈ {transformer, unidirectional}; the rest unknown |
| `cdmi` | all values in `cdmi.yaml` | unknown |
| `crosscorr`, `physical`, `combo` | `max_lag=5`, `filter_mode=none`, `reverse_physical=False` | CausalRivers baselines (CausalRivers paper); exact defaults unknown |
| `varma_lingam` | `order=(3, 1)`, `criterion=None`, `prune=True` | `order`: unknown; `criterion`, `prune` as VARLiNGAM |
| `ocse` | `max_lag=3`, `n_shuffles=50`, `method=standard`, `information=gaussian`, `alpha_forward=alpha_backward=0.05` | `max_lag`: unknown (package default 5); `n_shuffles` ours (speed; package default 200); the rest package defaults |
| `lcm` | `model_size=2.5M`, `window_average=True` | `model_size`: smallest released checkpoint, reason unknown; `window_average` ours (official code truncates to the first 500 steps) |
| `sdci` | — | the only released springs checkpoint |
| `pc` | `alpha=0.05`, `indep_test=fisherz` | causal-learn defaults |
| `ges` | `score_func=local_score_BIC`, `maxP=None` | causal-learn defaults |
| `lingam`, `ica_lingam` | `random_state=0` | ours (deterministic runs) |
| `dagma` | `loss_type=l2`, `lambda1=0.02`, `w_threshold=0.0` | `lambda1`: unknown (package default 0.03); `w_threshold` ours (package default 0.3; threshold-free scoring) |
| `notears` | `lambda1=0.1`, `max_iter=100`, `h_tol=1e-8`, `w_threshold=0.0`, `standardize=False` | `lambda1`: Zheng et al. 2018; `max_iter`, `h_tol`: causalnex defaults; `w_threshold` ours (threshold-free scoring) |
| `avici` | `download=scm-v0` | authors' general-purpose checkpoint |
| `cdfm`, `arrow`, `tabcausal` | released checkpoints | authors' defaults |
| `foundcause` | `n_runs=10`, `max_samples=5000`, `temperature=1.0` | authors' official defaults |
| `causcale` | `checkpoint=synthetic`, `sample_size=1000`, `feature_sample_size=500` | authors' official inference script |
| `unrolled` | `max_lag=3`, `standardize=True`, `instantaneous=True` | ours |

Methods that threshold their output (`w_threshold`) run with the threshold at 0 so that the
scores stay continuous for threshold-free metrics such as AUROC.

**CausalRivers.** The CausalRivers paper's VAR grid (resolution, normalisation, `max_lag` 3/5,
absolute coefficients on/off) is reproduced exactly with the `causalrivers_paper` entry of
causal-benchmarks (README, "CausalRivers"). Reference values:
`CausalRivers/experiments`, `grid_export_exp1/var_.csv`.
