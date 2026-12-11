"""Centralized method loader for causal discovery methods."""
import warnings

#: Methods for i.i.d. data (rows are independent samples); all others expect a
#: time series. Keep in sync with METHOD_REGISTRY below (tests/test_registry.py).
IID_METHODS = frozenset({
    "lingam", "pc", "ges", "ica_lingam", "dagma", "notears",
    "avici", "cdfm", "arrow", "tabcausal", "foundcause", "causcale",
})


def method_domain(method_name: str) -> str:
    """``"iid"`` or ``"timeseries"``."""
    return "iid" if method_name in IID_METHODS else "timeseries"


METHOD_REGISTRY = {
    "direct_crosscorr": ("methods.baseline_methods", "cross_corr_for_window_causal_graph"),
    "var": ("methods.var", "run_var"),
    "varlingam": ("methods.varlingam", "run_varlingam"),
    "pcmci": ("methods.pcmci", "run_pcmci"),
    "pcmciplus": ("methods.pcmciplus", "run_pcmciplus"),
    "dynotears": ("methods.dynotears", "run_dynotears"),
    "ntsnotears": ("methods.ntsnotears", "run_ntsnotears"),
    "svarrfci": ("methods.svarrfci", "run_svarrfci"),
    "cp": ("methods.causal_pretraining", "run_causal_pretraining"),
    "fpcmci": ("methods.fpcmci", "run_fpcmci"),
    # CausalRivers baselines, CDMI (separate environment) and SVAR-FCI
    "physical": ("methods.baseline_methods", "remove_edges_via_mean_values"),
    "combo": ("methods.baseline_methods", "combo_baseline"),
    "crosscorr": ("methods.baseline_methods", "cross_correlation_for_causal_discovery"),
    "cdmi": ("methods.cdmi", "run_cdmi"),
    "svarfci": ("methods.svarfci", "run_svarfci"),
    # i.i.d. (non-time-series) methods
    "lingam": ("methods.lingam", "run_lingam"),
    "pc": ("methods.pc", "run_pc"),
    "avici": ("methods.avici", "run_avici"),
    "cdfm": ("methods.cdfm", "run_cdfm"),
    "arrow": ("methods.arrow", "run_arrow"),
    "tabcausal": ("methods.tabcausal", "run_tabcausal"),
    "foundcause": ("methods.foundcause", "run_foundcause"),
    "causcale": ("methods.causcale", "run_causcale"),
    "ges": ("methods.ges", "run_ges"),
    "ica_lingam": ("methods.ica_lingam", "run_ica_lingam"),
    "dagma": ("methods.dagma", "run_dagma"),
    "notears": ("methods.notears", "run_notears"),
    "lpcmci": ("methods.lpcmci", "run_lpcmci"),
    "varma_lingam": ("methods.varma_lingam", "run_varma_lingam"),
    "ocse": ("methods.ocse", "run_ocse"),
    # amortized temporal structure discovery (pretrained)
    "lcm": ("methods.lcm", "run_lcm"),
    "sdci": ("methods.sdci", "run_sdci"),
    # any i.i.d. method on a time series via time-unrolling (method.base=<iid method>)
    "unrolled": ("methods.unrolled", "run_unrolled"),

}


# Stale methods: the code is kept, but the method has no working environment or does not
# pass validate_methods.py. They are not validated and not maintained; loading one warns.
STALE_METHODS = {
    "cdmi": "needs mxnet/gluonts, which are not in the uv environment; no maintained environment",
    "fpcmci": "needs causalflow, which is not in the uv environment",
    "svarfci": "did not finish one 5-variable, 1000-step series within 25 minutes (default max_lag=5)",
    "crosscorr": "CausalRivers heuristic with binary output; fails the graph and null checks of validate_methods.py",
    "physical": ("CausalRivers heuristic (orders variables by their mean); "
                 "fails the graph and orientation checks of validate_methods.py"),
    "combo": ("CausalRivers heuristic (crosscorr + physical); "
              "fails the graph and orientation checks of validate_methods.py"),
}


def load_cd_method(method_name: str):
    """
    Centralized method loader for causal discovery methods.

    Args:
        method_name: Name of the method to load

    Returns:
        The causal discovery method function

    Raises:
        ValueError: If method_name is not in the registry
    """
    if method_name not in METHOD_REGISTRY:
        available_methods = sorted(METHOD_REGISTRY.keys())
        raise ValueError(
            f"Invalid method: '{method_name}'. "
            f"Available methods: {available_methods}"
        )

    if method_name in STALE_METHODS:
        warnings.warn(
            f"'{method_name}' is a stale cd_zoo method (not validated, not maintained): "
            f"{STALE_METHODS[method_name]}",
            stacklevel=2,
        )
    module_path, function_name = METHOD_REGISTRY[method_name]
    module = __import__(module_path, fromlist=[function_name])
    return getattr(module, function_name)
