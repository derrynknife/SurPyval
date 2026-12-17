"""The release run's subsets for Python 3.11 and 3.13 (DECISIONS.md, 17 Dec
2026): the committed list of long tests is the one its script writes, and
the conformance sample keeps one parametrisation of each test per case."""

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _module(path, name):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_committed_list_is_what_the_script_writes():
    script = _module("scripts/long_tests.py", "_long_tests")
    with open(ROOT / ".github" / "test_durations.json") as f:
        durations = json.load(f)
    committed = (ROOT / ".github" / "long_tests.txt").read_text()
    assert committed == script.render(
        durations
    ), "regenerate it: python scripts/long_tests.py > .github/long_tests.txt"


def test_the_list_leaves_out_conformance_and_short_tests():
    script = _module("scripts/long_tests.py", "_long_tests")
    durations = {
        "surpyval/tests/a.py::test_long": 61.0,
        "surpyval/tests/a.py::test_short": 59.0,
        "surpyval/tests/conformance/test_x.py::test_long[c]": 500.0,
    }
    assert script.long_tests(durations) == ["surpyval/tests/a.py::test_long"]


def _item(nodeid, param_id=None, case=None):
    callspec = None
    if param_id is not None:
        params = {} if case is None else {"case": SimpleNamespace(name=case)}
        callspec = SimpleNamespace(id=param_id, params=params)
    return SimpleNamespace(nodeid=nodeid, callspec=callspec)


def _root_conftest(config):
    """The root conftest pytest loaded (not imported again: it patches
    doctest and faulthandler as it loads)."""
    for plugin in config.pluginmanager.get_plugins():
        if hasattr(plugin, "_sampled_out"):
            return plugin
    raise AssertionError("the root conftest is not loaded")


def test_the_sample_keeps_one_parametrisation_per_test_and_case(
    pytestconfig,
):
    conftest = _root_conftest(pytestconfig)
    base = "surpyval/tests/conformance/test_x.py::test_a"
    items = [
        _item(f"{base}[{c}-{k}]", f"{c}-{k}", c)
        for c in ("Weibull", "Gamma")
        for k in range(5)
    ]
    items.append(_item(f"{base}[no-case]", "no-case"))
    items.append(_item("surpyval/tests/conformance/test_x.py::test_plain"))
    items.append(_item("surpyval/tests/test_y.py::test_b[W-1]", "W-1", "W"))
    out = conftest._sampled_out(items)
    kept = [i.nodeid for i in items if i.nodeid not in out]
    # one per case, and everything without a case or outside conformance
    assert sum("[Weibull-" in i for i in kept) == 1
    assert sum("[Gamma-" in i for i in kept) == 1
    assert f"{base}[no-case]" in kept
    assert "surpyval/tests/conformance/test_x.py::test_plain" in kept
    assert "surpyval/tests/test_y.py::test_b[W-1]" in kept
    # the choice depends on the ids alone, not their order
    assert conftest._sampled_out(items[::-1]) == out


def test_a_missing_list_is_an_error(tmp_path, pytestconfig):
    conftest = _root_conftest(pytestconfig)
    with pytest.raises(pytest.UsageError, match="--skip-listed"):
        conftest._listed(tmp_path / "missing.txt")
