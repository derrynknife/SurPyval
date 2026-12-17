"""The mutation runs' pytest plugin (``scripts/mutation/mutmut_plugin.py``)
empties, before every test, every cache the conformance suite keeps of a
fit or of a result computed from one: a cached result lets a mutant go
untried by the tests that would catch it."""

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
PLUGIN = ROOT / "scripts" / "mutation" / "mutmut_plugin.py"

pytestmark = pytest.mark.skipif(
    not PLUGIN.exists(),
    reason="the plugin ships with the repository only",
)


def _plugin():
    spec = importlib.util.spec_from_file_location("_mutmut_plugin", PLUGIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_setup_hook_empties_every_shared_cache():
    from surpyval.tests.conformance import registry, shared
    from surpyval.tests.conformance import test_options as options

    case = registry.CASE_BY_NAME["Exponential"]
    spec = case.bounds[0]
    # fill each cache: a shared fit (and its fingerprint), a unit's
    # results, a probe's fit
    shared.shared_fit(case)
    options.UNIT_RESULTS.get(
        (case.name, spec.name), options._unit_plan((case.name, spec.name))[0]
    )
    options._probe_fit(case, spec.method)
    assert registry._fitted.cache_info().currsize
    assert shared._PRINTS and shared._HANDED
    assert len(options.UNIT_RESULTS) and options._PROBE_FIT

    _plugin().pytest_runtest_setup(item=None)

    assert registry._fitted.cache_info().currsize == 0
    assert not shared._PRINTS and not shared._HANDED
    assert len(options.UNIT_RESULTS) == 0 and not options._PROBE_FIT
