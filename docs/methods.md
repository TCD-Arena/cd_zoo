# Detailed Method Descriptions

Mathematical descriptions, implementation notes and hyperparameters (**HPS**, the keys of
`config/method/<name>.yaml`) of every method in cd_zoo. The overview table, with the script
names and the stale methods, is in the [README](../README.md#-current-causal-discovery-methods-overview);
where code, weights and defaults come from is in [provenance.md](provenance.md).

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
Naive strategy that simply directs all edges via the mean of the time series: 

$ x_1 \rightarrow x_2 \text{ if } \bar{x}_1 > \bar{x}_2 \text{ else } x_1 \leftarrow x_2 $


**HPS**: 

    - reverse_physical: Principle can be reversed.
    - filter_mode: : As the method only directs each edge,an additional filter can be applied that, for each parent, selects either the largest mean or the next closest mean.

-----

## Cross Correlation Peak + Reverse Physical
Combines both naive principles and keeps only the links that both of them predict (their intersection)

$$ \text{CrossCorr } \cap   \text{ Physical}$$

**HPS**: 

    - max_lag: maximum lag that is evaluated in both directions.
    - reverse_physical: Principle can be reversed.
    - filter_mode: Applies one of the three filters after the intersection.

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
    - base_on: Whether to return the fitted 'coefficients' or their 'p_values' (as 1 - p) as link scores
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
    - criterion: Model selection criterion ('aic', 'fpe', 'hqic', 'bic' or null). If set, the best lag up to max_lag is searched for; null (default) fits with max_lag.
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
    - contemp_collider_rule: Rule for resolving contemporaneous colliders ('majority', 'conservative', 'none')
    - orient_contemp: Set lag-0 directions that tigramite's graph rules out to 0 (default true); false keeps the symmetric 1 - p scores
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
A direct mapping from Time Series (TS) to a Causal Graph learned via supervised learning on massive synthetic datasets. Parameterized by a neural network (e.g., Transformer).
$$ f(\mathbf{X}_{t-p:t}) \rightarrow \mathbf{A} \in [0,1]^{d \times d} $$

**Weights**: both pretrained checkpoints (5 variables, 3 lags) are downloaded on first use from the
`CausalRivers/experiments` release (`cp_models.zip`, 67 MB; checked against SHA-256) into
`methods/cp_models/pretrained_weights/`. Series with more than 5 variables raise an error (a failed sample in a benchmark run).


**HPS**: 

    - batch_size: Batch size (only relevant for very long time series)
    - architecture: 'transformer' or unidirectional architecture
    - weight_path: Directory of the pretrained weights (relative to the cd_zoo root)
    - batch_aggregation: How to aggregate the estimates of the 600-step windows of a longer series ('mean' or 'max')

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
    - orient_contemp: Set lag-0 directions that the PAG rules out to 0 (default true), as for PCMCI+

-----


## VARMA-LiNGAM

VARMA-LiNGAM is a structural vector autoregressive moving-average model estimated using non-Gaussianity (Hyvärinen, Zhang, Shimizu & Hoyer, JMLR 2010). It extends **VAR-LiNGAM** by adding a moving-average (MA) component, allowing it to model both autoregressive and moving-average noise structure.

**Model**: `x(t) = B·x(t) + Σᵢ Aᵢ·x(t-i) + e(t) + Σⱼ Mⱼ·e(t-j)` where B is the instantaneous effect matrix, Aᵢ are AR coefficients, and Mⱼ are MA coefficients (effects of past noise terms — not edges between observed variables).

**Implementation**: wraps `lingam.VARMALiNGAM` (the `lingam` package, already a cd_zoo dependency). The API mirrors the VAR-LiNGAM wrapper: `VARMALiNGAM(order=(p,q), criterion=..., prune=...).fit(X)` → `.adjacency_matrices_`. The property returns a **tuple of two** arrays `(psis, omegas)`: `psis[0]` is the instantaneous effect matrix B (lag 0), `psis[1:]` are the lagged AR coefficients; `omegas` are the MA coefficients (ignored for structure scoring since they represent noise-term effects, not observed-variable edges). Only `psis` is used, transposed to `[effect, cause, lag]` — the same convention as VAR-LiNGAM (verified empirically: AUROC 1.0 on a known VAR, no additional transpose needed).

**Note**: VARMA coefficient estimation (via statsmodels) is considerably slower than plain VAR. The noise must be non-Gaussian for full identifiability of the instantaneous effects.

**HPS**:

    - order: (AR order, MA order) tuple (default [3, 1])
    - criterion: Order selection criterion ('aic'/'bic'/'hqic' or null; null (default) fits with `order`)
    - prune: Whether to prune weak edges via LASSO (default True)

-----


## oCSE

Optimal Causation Entropy (oCSE) is an information-theoretic causal discovery method for time series (Slote, Fish & Bollt, 2026). It is **training-free** (classical — no neural network, no pretrained weights) and discovers causal networks using conditional mutual information (CMI).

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

**Implementation**: wraps `lcm_pytorch` (pip-installable from GitHub). The checkpoint chosen with `model_size` (default: 2.5M parameters) is downloaded from Google Drive on first use and **cached at module level**. The model ingests the time series, min-max normalised to [0, 1] as in the official evaluation code, and a lagged cross-correlation feature, and emits a lagged adjacency `pred[effect, cause, lag]`. The lag axis is **flipped** (`np.flip(axis=2)`) because the model emits lags in descending order (index 0 = highest lag) whereas cd_zoo expects ascending order (index 0 = lag 1) — identical to the convention used by the `cp` method. Orientation matches cd_zoo directly (**no transpose**). Self-loops are zeroed per lag slice. Supports up to 12 variables, 3 lags and 500 timesteps: narrower inputs are padded with seeded low-variance noise columns, shorter series are used as they are, and longer ones are split into 500-step windows whose predictions are averaged (`window_average`).

**Installation**: installed by `uv sync` (`lcm-pytorch`, pinned git commit of `kougioulis/LCM`). The checkpoint (~40 MB for the default `2.5M` model) is downloaded with `gdown` on first use and cached under `methods/lcm_weights/`.

**Output**: lagged adjacency `pred[effect, cause, lag]` (no separate instantaneous channel).

**HPS**:

    - model_size: Released checkpoint (`2.5M` (default), `9.4M`, `12.2M` or `24M`)
    - window_average: Average the predictions over the 500-step windows of a longer series (default true); false uses only the first 500 steps, as the official code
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

**Implementation**: wraps `arrowfm` (pip-installable from GitHub, `from arrowfm import ArrowPredictor`). The model is loaded once via `ArrowPredictor()` (which auto-fetches the checkpoint from HuggingFace) and **cached at module level**. Arrow **standardizes** inputs internally. The wrapper calls `predict_parameters(x)` to obtain the raw edge-probability tensor `p_hat` (rather than the decoded binary adjacency), since threshold-free metrics such as AUROC need scores. `p_hat` is in `[cause, effect]` orientation — i.e. `p_hat[i, j]` is the probability of the directed edge `i -> j` — following directly from the architecture: `p_hat[i,j] = a[i,j] * m[i,j]` where `a` is the symmetric skeleton probability and `m[i,j] = sigmoid(s[i]-s[j])` is the probability node `i` precedes node `j` in topological order (the `decode_dag` decoder uses the same indexing). cd_zoo scores in `[effect, cause]`, so the prediction is **transposed** (`.T`) before scoring. (Verified empirically on linear SCMs with uniform noise and known random DAGs: transposed gives AUROC 1.000 on every sample; as-is gives ~0.25 — worse than chance, the signature of a transposition error. On the real Sachs benchmark, `p_hat` `[cause, effect]` compared against causal-benchmarks' `[cause, effect]` GT directly gives AUROC 0.66.)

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
