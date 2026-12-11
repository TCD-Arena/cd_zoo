"""Behavioural validation of cd_zoo methods on small synthetic data with known graphs.

Every check is run on data generated on the fly (seeded, no downloads) whose
graph the method should recover under its own assumptions, so a failure points
to a wrapper bug (orientation, lag indexing, channel mix-up, silent fallback)
rather than to a hard benchmark.

Scenarios
---------
ts_lagged   linear VAR(3), 5 variables, T=1000, Gaussian noise, AR(1) self-terms,
            5 cross links at random lags 1..3 (only lagged effects)
ts_inst     as ts_lagged plus 3 instantaneous edges, uniform (non-Gaussian) noise
ts_null     5 independent AR(1) series (no cross links)
iid_ng      linear SCM, 6 variables, n=1000, random DAG, Laplace noise by default
            (``iid_noise`` in SPECS; see the note on noise types below)
iid_gauss   the same with Gaussian noise (orientation not identifiable)
iid_null    6 independent variables

Note on noise types: amortized models learn orientation cues from the noise
families of their prior, and these can invert outside it. With our wrappers
matching the official decoders, AVICI (prior: Gaussian/Laplace/Cauchy) orients
Laplace data correctly but uniform data wrongly, while Arrow orients uniform and
skewed noise correctly but reverses Laplace/t3 data (also with its own
``predict_adjacency``). Each i.i.d. method is therefore checked on a non-Gaussian
noise its prior covers (``iid_noise``), and its orientation under the other
noise type is reported as INFO (``orientation_alt``).

Checks (off-diagonal entries only; labels in cd_zoo's [effect, cause] order)
------
contract     output shapes, finite values, no wrapper error message
nonzero      prediction is not identically zero
summary      AUROC of the summary graph (max over lags) >= threshold
orientation  summary AUROC minus AUROC of the transposed prediction >= margin
orientation_alt  (i.i.d., INFO) the same under the other non-Gaussian noise type
lag          AUROC over (effect, cause, lag) entries >= threshold (window-graph methods)
lag_argmax   share of true links whose highest-scoring lag is the true lag
instant      AUROC of the instantaneous channel on ts_inst (methods with one), directed
instant_skeleton  the same with direction ignored (symmetrised scores, each pair
             counted once): constraint-based methods score a contemporaneous pair
             with one symmetric CI test, so only the skeleton is checkable there
skeleton     AUROC of the symmetrised graph on iid_gauss
null         share of null-scenario entries scoring above the median true-edge
             score on the matching signal scenario <= threshold
determinism  two runs on the same data give identical output
reference    (some methods) reproduces the authors' own published example
expected     known failure modes reported as information, e.g. LiNGAM orientation
             under Gaussian noise (never fails the run); checks listed under a
             method's ``info`` in SPECS are likewise reported as INFO

Usage (from the repo root, inside the uv environment)::

    uv run python validate_methods.py                       # all registered methods
    uv run python validate_methods.py --methods var pc      # a subset
    uv run python validate_methods.py --reps 5 --csv out.csv

Exit code 1 if any check fails. Add a method by adding an entry to ``SPECS``.
Methods in ``STALE_METHODS`` (tools/method_loader.py) have no entry: their code is kept,
but they have no working environment or do not pass these checks.
"""
import argparse
import contextlib
import io
import os
import sys
import time

import numpy as np
import pandas as pd
from causal_benchmarks.metrics import ranking_metrics

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from tools.method_loader import STALE_METHODS, load_cd_method  # noqa: E402

N_TS, T_TS, MAX_LAG = 5, 1000, 3
N_IID, N_OBS = 6, 1000

# --------------------------------------------------------------------------- #
# Method registry: capabilities + thresholds (defaults in DEFAULT_THRESHOLDS)  #
# --------------------------------------------------------------------------- #
DEFAULT_THRESHOLDS = {"summary": 0.85, "orientation": 0.10, "lag": 0.85, "lag_argmax": 0.70,
                          "instant": 0.80, "instant_skeleton": 0.85,
                          "skeleton": 0.85, "null": 0.10}

SPECS = {
    # time series. window: per-lag output is meaningful; instant: has an instantaneous channel
    "var":              {"kind": "ts", "window": True,  "instant": False},
    "varlingam":        {"kind": "ts", "window": True,  "instant": True},
    # PCMCI+/LPCMCI: lag-0 scores are 1 - p of a symmetric CI test (i->j and j->i tie);
    # the wrappers break the tie with tigramite's graph (orient_contemp, see
    # methods/pcmciplus.py:orient_instantaneous). Without it: directed AUROC 0.912.
    "pcmciplus":        {"kind": "ts", "window": True,  "instant": True},
    "dynotears":        {"kind": "ts", "window": True,  "instant": True},
    # lagged |cross-correlation|: autocorrelation spreads a link over neighbouring lags
    "direct_crosscorr": {"kind": "ts", "window": True,  "instant": False,
                             "thresholds": {"lag": 0.75, "lag_argmax": 0.5, "summary": 0.8}},
    "lpcmci":           {"kind": "ts", "window": True,  "instant": True},
    # 1.5-5 min per fit at T=1000, so a single replicate per scenario
    "ntsnotears":       {"kind": "ts", "window": True,  "instant": True, "reps": 1},
    # amortized time series (pretrained); CP is limited to <= 5 variables
    "cp":               {"kind": "ts", "window": True,  "instant": False},
    # LCM: the wrapper reproduces the official evaluation path and illustrative example
    # (``reference`` check), but on generic VAR data the released model recovers pairs
    # only moderately, fails with autocorrelated series and misplaces lags, so the
    # structure checks are information only
    "lcm":              {"kind": "ts", "window": True,  "instant": False, "reference": "lcm",
                             "info": ["summary", "orientation", "lag", "lag_argmax", "null"]},
    # the only released SDCI checkpoint is the springs model (2-D particles, 80 steps):
    # out of distribution here, so structure checks are information only
    "sdci":             {"kind": "ts", "window": False, "instant": False,
                             "info": ["summary", "orientation", "null"]},
    "pcmci":            {"kind": "ts", "window": True,  "instant": False},
    "svarrfci":         {"kind": "ts", "window": True,  "instant": True},
    # about 1 min per fit at T=1000 (10 min for the default 3 replicates)
    "varma_lingam":     {"kind": "ts", "window": True,  "instant": True},
    # the lag-0 channel of the wrapper stays all-zero on ts_inst (causationentropy returns
    # no lag-0 edges there), so the instantaneous checks are information only
    "ocse":             {"kind": "ts", "window": True,  "instant": True,
                             "info": ["instant", "instant_skeleton"]},
    # i.i.d.
    # Gaussian noise: the causal order is not identifiable, and pruning along a wrong
    # order also drops true edges, so the skeleton degrades too
    "lingam":           {"kind": "iid", "expected": ["gauss_orientation"],
                             "thresholds": {"skeleton": 0.75}},
    "pc":               {"kind": "iid"},
    "ges":              {"kind": "iid"},
    "ica_lingam":       {"kind": "iid"},
    "notears":          {"kind": "iid"},
    "dagma":            {"kind": "iid"},
    # amortized i.i.d. (pretrained)
    "avici":            {"kind": "iid"},
    "cdfm":             {"kind": "iid"},
    # Arrow reverses orientations under symmetric heavy-tailed noise (see module docstring)
    "arrow":            {"kind": "iid", "iid_noise": "uniform"},
    "tabcausal":        {"kind": "iid"},
    "foundcause":       {"kind": "iid"},
    "causcale":         {"kind": "iid"},
    # time-unrolled i.i.d. foundation models (candidates for the TS table)
    # AVICI: ts_inst has uniform noise, under which AVICI reverses orientations (see
    # orientation_alt); the unrolling wrapper itself passes with the other five bases
    "unrolled_avici": {"kind": "ts", "window": True, "instant": True, "config": "unrolled",
                             "overrides": ["base=avici"],
                             "info": ["instant", "instant_skeleton", "lag_argmax"]},
    "unrolled_cdfm": {"kind": "ts", "window": True, "instant": True, "config": "unrolled",
                             "overrides": ["base=cdfm"]},
    "unrolled_arrow": {"kind": "ts", "window": True, "instant": True, "config": "unrolled",
                             "overrides": ["base=arrow"]},
    "unrolled_tabcausal": {"kind": "ts", "window": True, "instant": True, "config": "unrolled",
                             "overrides": ["base=tabcausal"]},
    "unrolled_foundcause": {"kind": "ts", "window": True, "instant": True, "config": "unrolled",
                             "overrides": ["base=foundcause"]},
    "unrolled_causcale": {"kind": "ts", "window": True, "instant": True, "config": "unrolled",
                             "overrides": ["base=causcale"]},
}

# --------------------------------------------------------------------------- #
# Synthetic data                                                              #
# --------------------------------------------------------------------------- #


def _random_dag(n, n_edges, rng):
    """Strictly lower-triangular in a random order: B[effect, cause] != 0."""
    order = rng.permutation(n)
    pairs = [(order[j], order[i]) for i in range(n) for j in range(i + 1, n)]  # (effect, cause)
    B = np.zeros((n, n))
    for k in rng.choice(len(pairs), size=min(n_edges, len(pairs)), replace=False):
        e, c = pairs[k]
        B[e, c] = rng.choice([-1, 1]) * rng.uniform(0.5, 0.8)
    return B


def make_ts(kind, seed):
    """Returns (X (T, n), lagged truth [effect, cause, lag], instant truth [effect, cause])."""
    rng = np.random.default_rng(seed)
    n = N_TS
    for _ in range(100):
        A = np.zeros((MAX_LAG, n, n))  # A[l][effect, cause] for lag l+1
        for i in range(n):
            A[0, i, i] = 0.3
        if kind != "ts_null":
            off = [(e, c) for e in range(n) for c in range(n) if e != c]
            for k in rng.choice(len(off), size=5, replace=False):
                e, c = off[k]
                A[rng.integers(MAX_LAG), e, c] = rng.choice([-1, 1]) * rng.uniform(0.4, 0.7)
        comp = np.zeros((n * MAX_LAG, n * MAX_LAG))
        comp[:n] = np.concatenate(list(A), axis=1)
        comp[n:, :-n] = np.eye(n * (MAX_LAG - 1))
        if np.max(np.abs(np.linalg.eigvals(comp))) < 0.9:
            break
    B = _random_dag(n, 3, rng) if kind == "ts_inst" else np.zeros((n, n))
    mix = np.linalg.inv(np.eye(n) - B)
    burn = 200
    E = (rng.uniform(-np.sqrt(3), np.sqrt(3), (T_TS + burn, n)) if kind == "ts_inst"
         else rng.standard_normal((T_TS + burn, n)))
    X = np.zeros((T_TS + burn, n))
    for t in range(MAX_LAG, T_TS + burn):
        lagged = sum(A[k] @ X[t - k - 1] for k in range(MAX_LAG))
        X[t] = mix @ (lagged + E[t])
    lag_truth = np.moveaxis(A != 0, 0, -1)  # [effect, cause, lag]
    return X[burn:], lag_truth, B != 0


def make_iid(kind, seed, noise="laplace"):
    """Returns (X (N, n), truth [effect, cause]); ``noise`` (laplace|uniform) for non-Gaussian kinds."""
    rng = np.random.default_rng(seed)
    n = N_IID
    B = np.zeros((n, n)) if kind == "iid_null" else _random_dag(n, 7, rng) * 1.5
    scale = rng.uniform(0.5, 1.5, n)
    if kind == "iid_gauss":
        E = rng.standard_normal((N_OBS, n))
    elif noise == "uniform":
        E = rng.uniform(-np.sqrt(3), np.sqrt(3), (N_OBS, n))
    else:
        E = rng.laplace(0, 1 / np.sqrt(2), (N_OBS, n))
    E = E * scale
    X = E @ np.linalg.inv(np.eye(n) - B).T  # x = B x + e
    return X, B != 0


def reference_lcm(fn, cfg):
    """LCM's official illustrative example (V1 -lag1-> V2, V1 -lag3-> V3, V2 -lag2-> V3);
    the authors' notebook reports AUROC 1.0 for it."""
    scores = []
    for s in range(5):
        rng = np.random.default_rng(s)
        def sh(x, k):
            return np.concatenate([np.zeros(k), x[:-k]])
        v1 = rng.normal(size=500)
        v2 = 3 * sh(v1, 1) + rng.normal(size=500)
        v3 = sh(v2, 2) + 5 * sh(v1, 3) + rng.normal(size=500)
        truth = np.zeros((3, 3, 3), bool)
        truth[1, 0, 0] = truth[2, 0, 2] = truth[2, 1, 1] = True  # [effect, cause, lag-1]
        pred = np.asarray(run(fn, cfg, np.stack([v1, v2, v3], 1))[0])
        m3 = np.repeat(_offdiag(3)[..., None], 3, -1)
        scores.append(auroc(truth, pred, m3))
    return float(np.mean(scores)), 0.95


REFERENCES = {"lcm": reference_lcm}

# --------------------------------------------------------------------------- #
# Running methods                                                             #
# --------------------------------------------------------------------------- #

def method_cfg(name, spec=None):
    """Compose the method config exactly as the hydra entry points do (resolves ${ci_test})."""
    from hydra import compose, initialize_config_dir

    spec = spec or {}
    config = spec.get("config", name)
    overrides = [f"method={config}"] + [f"method.{o}" for o in spec.get("overrides", [])]
    with initialize_config_dir(config_dir=os.path.join(ROOT, "config"), version_base=None):
        cfg = compose(config_name="predict_causal_benchmarks", overrides=overrides)
    return cfg.method


def run(fn, cfg, X):
    """Run on a (T, n) DataFrame; capture stdout to detect reported problems. A wrapper that
    fails raises; validate_method() then reports the method as crashed."""
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        lagged, instant = fn(pd.DataFrame(X), cfg)
    out = buf.getvalue()
    err = [line for line in out.splitlines() if "fail" in line.lower() or "error" in line.lower()
           or "exception" in line.lower() or "nan predicted" in line.lower()]
    lagged = None if lagged is None else np.asarray(lagged, dtype=float)
    instant = None if instant is None else np.asarray(instant, dtype=float)
    return lagged, instant, err


def _offdiag(n):
    return ~np.eye(n, dtype=bool)


def auroc(truth, pred, mask):
    # the shared scorer of causal_benchmarks; nan with a single class
    return float(ranking_metrics(pred[mask].ravel(), truth[mask].ravel())["auroc"][0])


def summary_of(lagged):
    return lagged if lagged.ndim == 2 else np.abs(lagged).max(axis=-1)


# --------------------------------------------------------------------------- #
# Checks                                                                      #
# --------------------------------------------------------------------------- #

class Report:
    def __init__(self):
        self.rows = []

    def add(self, method, scenario, check, value, threshold, ok, note=""):
        status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append({"method": method, "scenario": scenario, "check": check,
                              "value": value, "threshold": threshold, "status": status, "note": note})


def validate_method(name, spec, reps, rep):
    th = {**DEFAULT_THRESHOLDS, **spec.get("thresholds", {})}
    fn, cfg = load_cd_method(spec.get("config", name)), method_cfg(name, spec)
    is_ts = spec["kind"] == "ts"
    n = N_TS if is_ts else N_IID
    off = _offdiag(n)
    scen = ["ts_lagged", "ts_inst", "ts_null"] if is_ts else ["iid_ng", "iid_gauss", "iid_null"]
    reps = spec.get("reps", reps)
    outs, errors, t0 = {s: [] for s in scen}, [], time.time()

    # ---- run all replicates, check the output contract ---- #
    for s in scen:
        for r in range(reps):
            data = make_ts(s, 1000 + r) if is_ts else make_iid(s, 2000 + r, spec.get("iid_noise", "laplace"))
            lagged, instant, err = run(fn, cfg, data[0])
            errors += [f"{s}#{r}: {e}" for e in err]
            outs[s].append((data, lagged, instant))

    shape_ok, finite_ok, zero_runs = True, True, []
    for s in scen:
        for r, (_, lagged, instant) in enumerate(outs[s]):
            if lagged is None:
                shape_ok = False
                continue
            want = (n, n, MAX_LAG) if (is_ts and spec["window"]) else None
            if want and lagged.shape != want and not (lagged.ndim == 3 and lagged.shape[:2] == (n, n)):
                shape_ok = False
            if not want and lagged.shape[:2] != (n, n):
                shape_ok = False
            if is_ts and spec.get("instant") and (instant is None or instant.shape != (n, n)):
                shape_ok = False
            finite_ok &= bool(np.isfinite(lagged).all()) and (instant is None or bool(np.isfinite(instant).all()))
            if not s.endswith("null") and not np.any(lagged):
                zero_runs.append(f"{s}#{r}")
    rep.add(name, "all", "contract", "", "", shape_ok and finite_ok and not errors,
            "; ".join(errors[:3]) or ("" if shape_ok else "unexpected output shape")
            or ("" if finite_ok else "non-finite values"))
    rep.add(name, "signal", "nonzero", f"{len(zero_runs)} all-zero", "0", not zero_runs, ", ".join(zero_runs[:4]))

    # ---- structure recovery ---- #
    sig = "ts_lagged" if is_ts else "iid_ng"
    s_auc, s_auc_t, l_auc, l_arg, true_scores = [], [], [], [], []
    for data, lagged, _ in outs[sig]:
        truth = data[1].any(-1) if is_ts else data[1]
        pred = summary_of(lagged)
        s_auc.append(auroc(truth, pred, off))
        s_auc_t.append(auroc(truth, pred.T, off))
        true_scores.append(pred[off & truth])
        if is_ts and spec["window"] and lagged.ndim == 3:
            lt = data[1][..., :lagged.shape[-1]]
            m3 = np.repeat(off[..., None], lt.shape[-1], axis=-1)
            l_auc.append(auroc(lt, np.abs(lagged), m3))
            e_idx, c_idx, l_idx = np.nonzero(lt & m3)
            best = np.abs(lagged)[e_idx, c_idx].argmax(-1)
            l_arg.append(np.mean(best == l_idx))
    v = np.nanmean(s_auc)
    rep.add(name, sig, "summary", round(v, 3), th["summary"], v >= th["summary"])
    m = v - np.nanmean(s_auc_t)
    rep.add(name, sig, "orientation", round(m, 3), th["orientation"], m >= th["orientation"],
            f"transposed AUROC {np.nanmean(s_auc_t):.3f}")
    if l_auc:
        v = np.nanmean(l_auc)
        rep.add(name, sig, "lag", round(v, 3), th["lag"], v >= th["lag"])
        v = np.mean(l_arg)
        rep.add(name, sig, "lag_argmax", round(v, 3), th["lag_argmax"], v >= th["lag_argmax"])

    if is_ts:
        if spec.get("instant"):
            v = np.nanmean([auroc(d[2], np.abs(i), off) for d, _, i in outs["ts_inst"] if i is not None])
            rep.add(name, "ts_inst", "instant", round(v, 3), th["instant"], v >= th["instant"])
            upper = np.triu(np.ones_like(off), k=1).astype(bool)
            v = np.nanmean([auroc(d[2] | d[2].T, np.maximum(np.abs(i), np.abs(i).T), upper)
                            for d, _, i in outs["ts_inst"] if i is not None])
            rep.add(name, "ts_inst", "instant_skeleton", round(v, 3), th["instant_skeleton"],
                    v >= th["instant_skeleton"])
        else:
            none_ok = all(i is None for _, _, i in outs["ts_inst"])
            rep.add(name, "ts_inst", "instant", "None" if none_ok else "array", "None", none_ok,
                    "no instantaneous channel expected")
    else:
        sk = [auroc(d[1] | d[1].T, np.maximum(summary_of(p), summary_of(p).T), off) for d, p, _ in outs["iid_gauss"]]
        v = np.nanmean(sk)
        rep.add(name, "iid_gauss", "skeleton", round(v, 3), th["skeleton"], v >= th["skeleton"])
        alt = "uniform" if spec.get("iid_noise", "laplace") == "laplace" else "laplace"
        margins = []
        for r in range(reps):
            X, G = make_iid("iid_ng", 2000 + r, alt)
            p = summary_of(run(fn, cfg, X)[0])
            margins.append(auroc(G, p, off) - auroc(G, p.T, off))
        rep.add(name, f"iid_ng[{alt}]", "orientation_alt", round(float(np.nanmean(margins)), 3), "", None,
                f"orientation margin under {alt} noise (negative = reversed)")
        if "gauss_orientation" in spec.get("expected", []):
            g = np.nanmean([auroc(d[1], summary_of(p), off) - auroc(d[1], summary_of(p).T, off)
                            for d, p, _ in outs["iid_gauss"]])
            rep.add(name, "iid_gauss", "expected", round(g, 3), "", None,
                    "orientation margin under Gaussian noise; expected near 0 (not identifiable)")

    # ---- null: nothing should score like a true edge ---- #
    ref = np.median(np.concatenate(true_scores)) if np.concatenate(true_scores).size else np.inf
    nulls = np.concatenate([summary_of(p)[off] for _, p, _ in outs[scen[2]]])
    v = float(np.mean(nulls >= ref)) if np.isfinite(ref) and ref > 0 else 0.0
    rep.add(name, scen[2], "null", round(v, 3), th["null"], v <= th["null"],
            f"share >= median true-edge score ({ref:.3g})")

    # ---- determinism ---- #
    X0 = outs[sig][0][0][0]
    a, ai, _ = run(fn, cfg, X0)
    b, bi, _ = run(fn, cfg, X0)
    same = np.allclose(a, b, equal_nan=True) and (ai is None or np.allclose(ai, bi, equal_nan=True))
    rep.add(name, sig, "determinism", "", "", same)

    if spec.get("reference"):
        v, t = REFERENCES[spec["reference"]](fn, cfg)
        rep.add(name, "official_example", "reference", round(v, 3), t, v >= t,
                "authors' own example; guards the wrapper")

    # checks a method is not expected to pass (see SPECS) are reported as INFO
    for row in rep.rows:
        if row["method"] == name and row["check"] in spec.get("info", []) and row["status"] != "INFO":
            row["note"] = f"[expected, was {row['status']}] " + row["note"]
            row["status"] = "INFO"
    return time.time() - t0


# --------------------------------------------------------------------------- #
# Markdown summary                                                            #
# --------------------------------------------------------------------------- #

# (column header, scenario label, check) per table; scenario label is for the legend
_TS_COLS = [("Graph AUROC", "ts_lagged", "summary"), ("Orientation", "ts_lagged", "orientation"),
            ("Lag AUROC", "ts_lagged", "lag"), ("Correct lag", "ts_lagged", "lag_argmax"),
            ("Same-time AUROC", "ts_inst", "instant"),
            ("Same-time, undirected", "ts_inst", "instant_skeleton"), ("Null FP", "ts_null", "null")]
_IID_COLS = [("Graph AUROC", "iid_ng", "summary"), ("Orientation", "iid_ng", "orientation"),
             ("Orientation, other noise", "iid_ng (other noise)", "orientation_alt"),
             ("Skeleton AUROC", "iid_gauss", "skeleton"), ("Null FP", "iid_null", "null")]


def _cell(rows):
    if rows.empty:
        return "–"
    r = rows.iloc[0]
    try:
        txt = f"{float(r['value']):.2f}"
    except (TypeError, ValueError):
        txt = "–"  # e.g. "None": the method has no such channel
    if r["status"] == "FAIL":
        txt += " ✗"
    elif r["status"] == "INFO" and r["check"] != "orientation_alt":
        txt += " ⓘ"
    return txt


def _table(df, methods, cols, reps):
    head = ["Method"] + [c[0] for c in cols] + ["Checks", "Reference"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for m in methods:
        d = df[df.method == m]
        gated = d[d.status != "INFO"]
        n_info = int(((d.status == "INFO") & (d.check != "orientation_alt")).sum())
        checks = f"{(gated.status == 'PASS').sum()}/{len(gated)}" + (f" (+{n_info} ⓘ)" if n_info else "")
        ref = _cell(d[d.check == "reference"])
        r = SPECS.get(m, {}).get("reps", reps)
        label = f"`{m}`" + (f" ({r} rep)" if r != reps else "")
        lines.append("| " + " | ".join([label] + [_cell(d[d.check == c[2]]) for c in cols]
                                       + [checks, ref]) + " |")
    return "\n".join(lines)


def write_summary(df, path, reps):
    """Write the validation results as markdown tables (one per method family)."""
    df = df.copy()
    df["value"] = df["value"].astype(object)
    known = [m for m in SPECS if m in set(df.method)] + sorted(set(df.method) - set(SPECS))
    ts = [m for m in known if SPECS.get(m, {}).get("kind") == "ts"]
    iid = [m for m in known if SPECS.get(m, {}).get("kind") == "iid"]
    n_fail = int((df.status == "FAIL").sum())
    out = [
        "# Method validation results",
        "",
        "Generated by `validate_methods.py` (do not edit by hand). Small synthetic data with",
        "known graphs, generated on the fly; see the script's docstring for the scenarios and",
        "checks. These scores verify that each wrapper is wired correctly. They are not",
        "benchmark results and do not rank the methods.",
        "",
        f"- Generated: {time.strftime('%Y-%m-%d')}; {len(known)} methods; "
        f"{'all checks pass' if n_fail == 0 else f'**{n_fail} failing checks**'}",
        f"- Each value is the mean over {reps} seeded replicates of the scenario its column "
        "comes from (fewer where noted after the method name).",
        "- ✗ failed check; ⓘ known model behaviour reported as information "
        "(listed under `info` in `SPECS`), not counted in *Checks*.",
        "- *Orientation* is the AUROC margin over the transposed prediction (positive = arrows "
        "point the right way). *Null FP* is the share of scores on unlinked data at or above "
        "the median true-link score (lower is better). *Reference* is the method's own "
        "published example, where one exists.",
        "",
        "## Time-series methods",
        "",
        "Columns from: " + "; ".join(f"{c[0]} = `{c[1]}`" for c in _TS_COLS) + ".",
        "",
        _table(df, ts, _TS_COLS, reps),
        "",
        "## i.i.d. methods",
        "",
        "Columns from: " + "; ".join(f"{c[0]} = `{c[1]}`" for c in _IID_COLS) + ". "
        "*Orientation, other noise* is information only (amortized models can reverse "
        "orientations outside the noise families of their prior).",
        "",
        _table(df, iid, _IID_COLS, reps),
        "",
    ]
    fails = df[df.status == "FAIL"]
    if not fails.empty:
        out += ["## Failing checks", "", fails.to_markdown(index=False), ""]
    out += ["## Stale methods (not validated)", "",
            "The code is kept, but these methods have no working environment or do not pass "
            "this script (`STALE_METHODS` in `tools/method_loader.py`).", "",
            "| Method | Reason |", "|---|---|"]
    out += [f"| `{m}` | {why} |" for m, why in STALE_METHODS.items()] + [""]
    with open(path, "w") as f:
        f.write("\n".join(out))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--methods", nargs="*", default=list(SPECS))
    ap.add_argument("--reps", type=int, default=3, help="replicates per scenario")
    ap.add_argument("--csv", default=None, help="write the full table here")
    ap.add_argument("--summary", default=None, help="write markdown summary tables here")
    ap.add_argument("--summary-from", default=None, metavar="CSV",
                    help="only rebuild --summary from an existing --csv file (runs nothing)")
    args = ap.parse_args()

    if args.summary_from:
        if not args.summary:
            sys.exit("--summary-from needs --summary")
        # keep_default_na=False: the check 'null' and the value 'None' must stay strings
        write_summary(pd.read_csv(args.summary_from, keep_default_na=False, dtype=str),
                      args.summary, args.reps)
        print(f"wrote {args.summary}")
        return

    stale = [m for m in args.methods if m in STALE_METHODS]
    if stale:
        sys.exit("Stale methods are not validated (see STALE_METHODS in tools/method_loader.py): "
                 + "; ".join(f"{m}: {STALE_METHODS[m]}" for m in stale))
    unknown = [m for m in args.methods if m not in SPECS]
    if unknown:
        sys.exit(f"No validation spec for {unknown}; registered: {sorted(SPECS)}")

    import warnings
    warnings.filterwarnings("ignore")
    rep = Report()
    for name in args.methods:
        try:
            dt = validate_method(name, SPECS[name], args.reps, rep)
            print(f"[{name}] done in {dt:.1f}s", flush=True)
        except Exception as e:  # import errors and errors raised by the wrapper
            rep.add(name, "all", "contract", "", "", False, f"crashed: {type(e).__name__}: {e}")
            print(f"[{name}] crashed: {type(e).__name__}: {e}", flush=True)

    df = pd.DataFrame(rep.rows)
    with pd.option_context("display.max_rows", None, "display.width", 200, "display.max_colwidth", 70):
        print(df.to_string(index=False))
    per = df[df.status != "INFO"].groupby("method").status.apply(lambda s: f"{(s == 'PASS').sum()}/{len(s)}")
    print("\nPassed checks per method:\n" + per.to_string())
    if args.csv:
        df.to_csv(args.csv, index=False)
    if args.summary:
        write_summary(df, args.summary, args.reps)
    sys.exit(1 if (df.status == "FAIL").any() else 0)


if __name__ == "__main__":
    main()
