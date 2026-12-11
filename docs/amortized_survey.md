# Survey: Installable Amortized Causal Discovery Methods

This page surveys the **amortized / end-to-end causal-discovery** literature
(as reviewed in the accompanying thesis, Ch. 02-06) and records, for each
method, whether it ships **publicly-installable code *and pretrained model
weights*** so that zero-shot inference can be run without retraining. This is
the relevant criterion for adding a method to a discovery *zoo*: training-only
repositories or papers-without-code cannot be evaluated out of the box.

A method is marked ✅ **installable** only if a user can run pretrained
inference in a single forward pass. 🟡 means pretrained weights exist but are
not pip-installable / non-Python / unconfirmed. ❌ means training-only or no
public code. Methods already integrated into cd_zoo are tagged
**(in cd_zoo)**.

### A. Ready-to-run (pip / git-install + pretrained weights)

| Method | Year | Task | Data | Install | Repo / weights |
|:-------|:----|:-----|:-----|:--------|:----------------|
| **AVICI** | 2022 | Structure | i.i.d. | `pip install avici` | [HF](https://huggingface.co/larslorch/avici) **(in cd_zoo)** |
| **Causal Pretraining** | 2024 | Structure | TS | repo `Gideon-Stein/CausalPretraining` | weights in the `CausalRivers/experiments` GitHub release **(in cd_zoo as `cp`)** |
| **Arrow** | 2026 | Structure | i.i.d. | `pip install git+https://github.com/ryan-thompson/arrowfm` | [repo](https://github.com/ryan-thompson/arrowfm) (HF auto-fetch) **(in cd_zoo)** |
| **CDFM** | 2026 | Structure | i.i.d. | `pip install cdfm-base` | [repo](https://github.com/DMIRLAB-Group/CDFM) · [HF](https://huggingface.co/DMIRLAB/CDFM) **(in cd_zoo)** |
| **FoundCause** | 2026 | Structure (+ confounders) | i.i.d. | repo `amazon-science/foundcause` | GitHub release `checkpoint-2026-11` **(in cd_zoo)** |
| **TabCausal** | 2026 | Structure | i.i.d. | repo `LAMDA-Tabular/TabCausal` | `checkpoints/` · [HF](https://huggingface.co/LAMDA-Tabular/TabCausal) **(in cd_zoo)** |
| **TCD-DL** | 2025 | Structure (ancestors) | i.i.d. | repo `snu-mllab/Targeted-Cause-Discovery` | `ckpt/` + `inference.py` |
| **CauScale** | 2026 | Structure (≤1000 nodes) | i.i.d. | repo `OpenCausaLab/CauScale` | [HF](https://huggingface.co/OpenCausaLab/causcale-model) weights **(in cd_zoo)** |
| **LCM** | 2026 | Structure | TS | repo `kougioulis/LCM` | pre-trained weights + `pip install` **(in cd_zoo)** |
| **SDCI** | 2025 | Structure | TS | repo `charlio23/SDCI` | model + scripts (ICML'25) **(in cd_zoo)** |
| **CausalPFN** | 2025 | **Effect** | i.i.d. | `pip install causalpfn` | [repo](https://github.com/vdblm/CausalPFN) · [HF](https://huggingface.co/vdblm/causalpfn) |
| **CC-PFN** | 2026 | **Effect** (continuous tx) | i.i.d. | repo `layer6ai-labs/CCPFN-inference` | weights + HF + pip |

> **Note on AVICI's data regime.** AVICI (Lorch et al., 2022) is an **i.i.d.**
> cross-sectional structure-discovery method (each dataset is an `(n × d)` sample
> matrix → DAG), *not* a time-series method, despite some secondary sources
> mislabeling it. It is already integrated in cd_zoo as the `avici` method.

### B. Pretrained weights exist, but not cleanly pip-installable

| Method | Year | Task | Data | Repo | Caveat |
|:-------|:----|:-----|:-----|:-----|:-------|
| **DAG-EQ** (Li) | 2020 | Structure | i.i.d. | `lihebi/DAG-EQ` | pre-trained `.bson` for d=10..400, but **Julia/Flux** (no pip) |
| **SEA** (Wu) | 2024 | Structure | i.i.d. | `rmwu/sea-reproduce` | 3 `.ckpt` + `inference.py`, but pinned `torch==1.13`/`lightning==1.9` (own env); shell/argparse API; runs classical algos on subsets |
| **SLdisco** (Petersen) | 2023 | Structure | i.i.d. | `annennenne/sldisco` | 21 `.h5` weights, but **no inference code** (weights + pre-computed GES outputs only); all models fixed **N=6** nodes; TF/Keras `.h5` |
| **do-PFN** | 2025 | Effect | i.i.d. | `jr2021/Do-PFN` | code + `.pkl` training data; pretrained weights unconfirmed |
| **Javurek CSA-PFN** | 2026 | Effect (sensitivity) | i.i.d. | HF `arunkatika/csa-pfn-msm` | weights on HF, no PyPI package |
| **CausalTimePrior** | 2026 | — (data generator) | TS | `thummd/CausalTimePrior` | prior/data sampler, not a pretrained model |

### C. Code released, but training-only (no pretrained weights)

| Method | Year | Task | Data | Repo | Note |
|:-------|:----|:-----|:-----|:-----|:-----|
| **ACD** (Löwe) | 2022 | Structure | TS | `loeweX/AmortizedCausalDiscovery` | training + data generators, no weights |
| **NRI** (Kipf) | 2018 | Structure | TS | `ethanfetaya/NRI` | training-only; needs PyTorch 0.2 / Py2.7 |
| **TD2C** (Paldino) | 2025 | Structure (lagged, pairwise) | TS | `gmpal/TD2C-PP` | weights not available, needs retraining: MIT code + generator, no trained classifier (random forest over MI descriptors; ~15 core-h to rebuild with the paper's settings) |
| **Lopez-Paz** | 2015 | Structure (pairwise) | i.i.d. | `lopezpaz/causation_learning_theory` | training code + LaTeX, no weights |
| **CausalFM** (Ma) | 2025 | Effect | i.i.d. | `yccm/CausalFM-toolkit` | `from_pretrained` expects local `.pth`; none distributed |

### D. No public code / code not found

The following reviewed methods had **no installable public release** at the time
of writing: **CSIvA** (Ke 2022), **Dhir 2025** (meta-learning Bayesian), **SiCL**
(Zhang 2025), **DAG-FM** (Chen 2026), **Sypniewski 2025**, **TabOrder** (Xu
2026), **CInA** (Zhang 2023), **Mahajan 2026**, **TabPFN-CFM** (Zhu 2026, GSK
industry), **Bellot 2026**, and **PTCD** (Ouyang 2026). **PTCD** is confirmed to
have **no public code or weights** — its only code link is an anonymous
peer-review repo (`anonymous.4open.science/r/PTCD-D4E3`); the paper was
"Submitted to" (not accepted at) NeurIPS 2026, and the prominent
`yiming-l21/PTCD` / `zjutangk/PTCD` GitHub repos are unrelated namesake
collisions. A few further candidates remain with *unverified* weight status
(Reuter `ArikReuter/Graphs4CausalFoundationModels`; MACE-TNP `ACEsuit/mace`;
Thumm PFN `thummd/continuous-time-causal-pfn`; ACTIVA/CIR-ACTIVA
`sa-and/cir-activa`). **DCD-PFN** (Guan 2026, arXiv:2606.21212) has no public
code; the same group's `GuanZhengkang/StablePFN` (KDD'26), previously listed
here as DCD-PFN, is a stable-*prediction* model whose checkpoints are regressors
that score the Markov boundary of a single target, not a graph-discovery model.

### Takeaways

- **12** of the ~40 reviewed amortized methods are ready to run out of the box
  with pretrained weights; of these, **9 are already in cd_zoo** (AVICI, Causal
  Pretraining, LCM, SDCI, CDFM, Arrow, TabCausal, FoundCause, CauScale); the
  remaining structure method, TCD-DL, predicts the ancestors of a target rather
  than a graph.
- The recent (2025–2026) PFN wave has markedly improved code/weight releases
  compared with the early methods (Lopez-Paz 2015, NRI 2018, ACD 2022), which
  shipped training code only.
- The i.i.d. structure-discovery ecosystem is far richer than the time-series
  one: the installable **time-series** structure methods LCM and SDCI are now in
  cd_zoo (alongside the in-zoo Causal Pretraining). The time-series amortized
  field is effectively exhausted: every TS structure-discovery method with
  pretrained weights (CP, LCM, SDCI) is already integrated; the only remaining
  candidate, **PTCD** (Ouyang 2026, scales to 40 nodes, 0.85 AUROC on
  CausalRivers), has **no released code or weights** (anonymous peer-review repo
  only), and **ACD** (Löwe 2022) and **TD2C** (Paldino 2025) are training-only. A handful of i.i.d.
  structure methods with weights remain non-integrable for hard reasons: **DAG-EQ**
  (Julia/Flux), **SLdisco** (no inference code, fixed N=6), **SEA** (torch 1.13
  pin, own env).
- Effect-estimation methods (CausalPFN, CC-PFN) are pip-installable but
  target **treatment-effect** estimation, not graph structure, and so are not
  direct cd_zoo candidates.
