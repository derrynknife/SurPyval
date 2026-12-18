"""Configuration of the conformance suite (see ``registry.py``).

``-m "not slow"`` runs this directory quickly (a local check); the
properties marked ``slow`` (refits of the less common variants, whose
fast counterparts already run) are left to the full suite, which the
release run's Python 3.12 parts run (``.github/workflows/actions.yml``).

Every test also fails if a raw numerical warning leaks out of the
package while it runs (a numpy "divide by zero", an overflow inside
autograd; principle 22). ``leaks.py`` says what counts as a leak and
why the check reads the call stack rather than using
``filterwarnings``; its ``KNOWN_LEAKS`` are the leaks not fixed yet,
which ``test_warnings.py`` reproduces as strict xfails.
"""

import sys

import numpy as np
import pytest

from surpyval.tests.conformance import leaks


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: a conformance check left out of the quick local run "
        "(-m 'not slow'); the full suite runs it",
    )


@pytest.fixture(autouse=True)
def _restore_global_rng():
    # The seed properties seed the global stream; put it back as found.
    state = np.random.get_state()
    yield
    np.random.set_state(state)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    # Around the test body only, so a leak is the test's failure (an
    # xfail mark applies to it) and not an error in a fixture.
    with leaks.watch() as found:
        result = yield
    leaks.fail_on_new(found)
    shared = sys.modules.get("surpyval.tests.conformance.shared")
    if shared is not None:
        changed = shared.check_shared_fits()
        if changed:
            pytest.fail(
                f"the test changed the shared fit of {changed}: the next "
                "test of the process would see it changed (shared.py). "
                "Work on a copy, or on shared.fresh_fit(case)",
                pytrace=False,
            )
    return result


def _unit_of(item):
    """The (case, bound) unit of a test of ``test_options.py`` that reads
    a unit's results (``shared.UnitResults``), or ``None``."""
    spec = getattr(item, "callspec", None)
    if spec is None or item.module.__name__ != OPTIONS:
        return None
    case, bound = spec.params.get("case"), spec.params.get("spec")
    if case is None or bound is None:
        return None
    return (case.name, bound.name)


OPTIONS = "surpyval.tests.conformance.test_options"


def pytest_runtest_teardown(item, nextitem):
    """Forget a unit's results once its last test in this process has
    run (in the order of the process's collection, which is the order a
    worker runs a unit's tests in under --dist loadgroup)."""
    unit = _unit_of(item)
    if unit is None:
        return
    last = getattr(item.session, "_last_of_unit", None)
    if last is None:
        last = {}
        for other in item.session.items:
            u = _unit_of(other)
            if u is not None:
                last[u] = other.nodeid
        item.session._last_of_unit = last
    if last.get(unit) == item.nodeid:
        sys.modules[OPTIONS].UNIT_RESULTS.release(unit)
