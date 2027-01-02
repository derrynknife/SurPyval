"""Fitted registry models and the results computed from them, shared
between the tests of one process, so that each is made once.

Two caches, each keyed by everything that determines what it holds:

- :func:`shared_fit`: the case's model fitted to its fixture, one per
  case and process (``registry.fitted``'s), with a guard: a test that
  changes it fails (:func:`check_shared_fits`, run after every
  conformance test by the suite's ``conftest.py``). Its fingerprint
  (:func:`fingerprint`) covers the parameters and every public array,
  number or string the model stores (its data among them), not its
  private caches: a bound's search keeps what it found on the model, and
  that is allowed (its values are the bound's to check).
- :class:`UnitResults`: the results of one *unit* of tests (in
  ``test_options.py``, the property tests of one (case, bound) pair: one
  parametrize id, ``_shared_unit`` in the root ``conftest.py``). The
  first request of a unit computes every result the unit's tests can
  ask for, in a fixed order, on a fit of its own
  (:func:`fresh_fit`), and keeps each result, or the exception its
  computation raised, until the unit's last test has run. So a result
  is the one call a test would have made, made once; one that raises
  fails every test that asks for it; and no result depends on which
  tests ran before (a likelihood-ratio search starts from what earlier
  searches on the same model left, so a shared model would make the
  last bits of a bound depend on the order of the tests).

Under ``-n ... --dist loadgroup`` a unit's tests all run in one worker,
one after the other, so its results are computed once. Under another
split a worker that runs a unit's tests apart computes the unit again,
from a fit of its own in the same order: the same values, in more time.
"""

import hashlib
import numbers
import sys

import numpy as np

from surpyval.tests.conformance.leaks import quiet
from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted

# ---------------------------------------------------------------------------
# The shared fits, and their guard
# ---------------------------------------------------------------------------
_PRINTS: dict = {}  # case name -> fingerprint when first handed out
_HANDED: set = set()  # case names handed out since the last check


def _digest(h, value, depth=0):
    """Feed ``value`` to the hash ``h``, where it is data (an array, a
    number, a string, or a tuple / list / dict of them); skip anything
    else (a function, a fitted sub-model, a cache object)."""
    if value is None or isinstance(value, (bool, str, numbers.Number)):
        h.update(repr(value).encode())
        return True
    if isinstance(value, np.ndarray):
        if value.dtype == object:
            if depth > 2:
                return False
            for v in value.ravel():
                _digest(h, v, depth + 1)
            return True
        h.update(str(value.dtype).encode() + repr(value.shape).encode())
        h.update(np.ascontiguousarray(value).tobytes())
        return True
    if isinstance(value, (tuple, list)) and depth <= 2:
        for v in value:
            _digest(h, v, depth + 1)
        return True
    if isinstance(value, dict) and depth <= 2:
        for k in sorted(value, key=repr):
            h.update(repr(k).encode())
            _digest(h, value[k], depth + 1)
        return True
    return False


def fingerprint(model):
    """A digest of ``model``'s parameters and of every public attribute
    holding data (see :func:`_digest`); private attributes (caches) are
    left out."""
    h = hashlib.sha256()
    h.update(type(model).__qualname__.encode())
    params = getattr(model, "params", None)
    if params is not None and not callable(params):
        h.update(b"params")
        _digest(h, np.asarray(params, dtype=object))
    # (what a fit leaves until it is asked for: asking changes nothing)
    getattr(model, "fitting_info", None)
    for name in sorted(getattr(model, "__dict__", {})):
        if name.startswith("_"):
            continue
        h.update(name.encode())
        _digest(h, model.__dict__[name])
    return h.hexdigest()


def shared_fit(case):
    """The case's model fitted to its fixture, shared by every test of
    the process (``registry.fitted``'s). A test must not change it:
    :func:`check_shared_fits` fails the test that did."""
    model = fitted(case)
    if case.name not in _PRINTS:
        _PRINTS[case.name] = fingerprint(model)
    _HANDED.add(case.name)
    return model


def check_shared_fits():
    """The cases whose shared fit changed since it was first handed out,
    among those handed out since the last check (then forgotten, so the
    next test is not blamed)."""
    changed = [
        name
        for name in sorted(_HANDED)
        if fingerprint(fitted(CASE_BY_NAME[name])) != _PRINTS[name]
    ]
    _HANDED.clear()
    for name in changed:
        # (so the tests after this one compare against what it is now)
        _PRINTS[name] = fingerprint(fitted(CASE_BY_NAME[name]))
    return changed


# ---------------------------------------------------------------------------
# A fit of a unit's own
# ---------------------------------------------------------------------------
def fresh_fit(case):
    """A fit of the case to its fixture that no other test has used, made
    for the caller as ``registry.fitted`` makes the shared one, so it
    carries no search state, whatever ran before.

    It is a new fit, not a copy of one: a copy goes through the model's
    ``__getstate__``, which leaves out what pickling drops (a frailty
    model's profile of its variance, a process model's likelihood, a
    renewal model's search floor), and so loses what some bounds need;
    and a function a fit keeps (a posterior's density) still reads the
    fit it was made on. A fit of every case takes about a minute in all
    (``test_fresh_fit_is_the_shared_fit_made_again`` checks each case)."""
    with quiet():
        return case.fit(case.data())


# ---------------------------------------------------------------------------
# The results of a unit
# ---------------------------------------------------------------------------
class _Raised:
    """An exception a computation raised, kept to raise again."""

    def __init__(self, error):
        self.error = error


class UnitResults:
    """Results of the units of tests, each computed once (see the module's
    docstring).

    ``plan(unit)`` lists, in the order they are computed, the keys of
    every result the unit's tests can ask for; ``compute(unit, model,
    key)`` computes one on the unit's own fit, ``model``
    (:func:`fresh_fit` of ``case_of(unit)``). A unit is a hashable that
    names everything the results depend on besides their key (the case
    and the bound); a key names the rest (the side, the level, the
    function, the query)."""

    def __init__(self, plan, compute, case_of):
        self._plan = plan
        self._compute = compute
        self._case_of = case_of
        self._units: dict = {}

    def get(self, unit, key):
        """The result of ``key`` in ``unit``; the exception its
        computation raised is raised again, for every test that asks."""
        results = self._units.get(unit)
        if results is None:
            results = self._units[unit] = self._build(unit)
        if key not in results:
            raise AssertionError(
                f"{unit}: {key} is not in the unit's plan, so its result "
                "would depend on the tests run before it: add it to the "
                "plan"
            )
        value = results[key]
        if isinstance(value, _Raised):
            raise value.error
        return value

    def _build(self, unit):
        model = fresh_fit(self._case_of(unit))
        results = {}
        for key in self._plan(unit):
            if key in results:
                continue
            try:
                results[key] = self._compute(unit, model, key)
            except Exception as error:
                results[key] = _Raised(error)
        return results

    def release(self, unit):
        """Forget ``unit``'s results (its last test has run)."""
        self._units.pop(unit, None)

    def clear(self):
        """Forget every unit's results."""
        self._units.clear()

    def __len__(self):
        return len(self._units)


# ---------------------------------------------------------------------------
# Every cache, emptied
# ---------------------------------------------------------------------------
def function_caches(module):
    """The functions of ``module`` that keep what they return
    (``functools.cache``), by name."""
    return {
        name: value
        for name, value in vars(module).items()
        if callable(getattr(value, "cache_clear", None))
    }


def clear_caches():
    """Empty every cache of a fit, or of a result computed from one, that
    the conformance tests share: those of every function of this folder
    that keeps what it returns (``registry.fitted``'s and
    ``registry.reference``'s among them: :func:`function_caches` of each
    module loaded), the shared fits' fingerprints (:func:`shared_fit`), and,
    where ``test_options`` is loaded, its units' results (``UNIT_RESULTS``)
    and its probes' fit (``_PROBE_FIT``). A test run after it fits its
    models and computes its bounds afresh: the mutation runs' plugin
    (``scripts/mutation/mutmut_plugin.py``) calls it before every test,
    so each test reaches the code it checks."""
    folder = __name__.rpartition(".")[0] + "."
    for name, module in list(sys.modules.items()):
        if name.startswith(folder) and module is not None:
            for function in function_caches(module).values():
                function.cache_clear()
    _PRINTS.clear()
    _HANDED.clear()
    options = sys.modules.get(folder + "test_options")
    if options is not None:
        options.UNIT_RESULTS.clear()
        options._PROBE_FIT.clear()
