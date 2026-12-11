"""The method registry, the method configs and the README list the same methods."""
import re
from pathlib import Path

from tools.method_loader import IID_METHODS, METHOD_REGISTRY, STALE_METHODS, method_domain

ROOT = Path(__file__).resolve().parents[1]


def test_every_method_has_a_config_and_vice_versa():
    configs = {p.stem for p in (ROOT / "config" / "method").glob("*.yaml")}
    assert configs == set(METHOD_REGISTRY)


def test_every_method_module_exists():
    for name, (module, _function) in METHOD_REGISTRY.items():
        assert (ROOT / (module.replace(".", "/") + ".py")).is_file(), name


def test_iid_methods_are_registered():
    assert set(METHOD_REGISTRY) >= IID_METHODS
    assert method_domain("pc") == "iid" and method_domain("var") == "timeseries"


def test_readme_table_matches_the_registry():
    readme = (ROOT / "README.md").read_text()
    table = readme.split("## 🎯 Current Causal Discovery Methods Overview")[1].split("\n> ")[0]
    rows = [[c.strip() for c in line.split("|")[1:-1]] for line in table.splitlines()
            if line.startswith("| **")]
    assert {row[1] for row in rows} == set(METHOD_REGISTRY)
    assert {row[1] for row in rows if "(i.i.d.)" in row[0]} == set(IID_METHODS)
    assert {row[1] for row in rows if "(stale)" in row[0]} == set(STALE_METHODS)
    count = int(re.search(r"\*\*(\d+) causal discovery methods\*\*", readme).group(1))
    assert count == len(METHOD_REGISTRY)


def test_every_method_is_validated_or_stale():
    from validate_methods import SPECS

    validated = {spec.get("config", name) for name, spec in SPECS.items()}
    assert set(STALE_METHODS) <= set(METHOD_REGISTRY)
    assert not validated & set(STALE_METHODS)
    assert validated | set(STALE_METHODS) == set(METHOD_REGISTRY)


def test_loading_a_stale_method_warns():
    import pytest

    from tools.method_loader import load_cd_method

    with pytest.warns(UserWarning, match="stale"):
        load_cd_method("crosscorr")
