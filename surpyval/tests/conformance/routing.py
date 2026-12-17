"""Where a bound method's ``method=`` sends a call, without computing
the bound (``test_options.py``, property ``cb_method``).

Inside :func:`routing`, the entry points of the likelihood-ratio engine
raise :class:`Routed` the moment a call reaches them, carrying the kind
of bound the engine computes and the arguments it was given:

- the likelihood-ratio searches (``engine="lr"``): the critical value
  of the deviance (``surpyval._likelihood_ratio.search.critical_value``),
  a parameter's profile interval and one side of it
  (``LikelihoodRatioSearches._param_cb_lr`` and ``_lr_param_side``), the
  search for the extreme of a function over the region
  (``_PsiBoundSearch``) and a region's profile interval
  (``profile_bounds``).

The bootstrap's draws (``surpyval._bootstrap.bootstrap_draws``) are not
stopped: a probe's bootstrap is small (five refits) and what the bound
does after them (the percentile or BCa interval, its refusals and
errors) is part of what a probe checks, so they run for real. The block
records that the call reached them: ``"bootstrap"`` for a case resample
(:class:`Resampling`, the percentile and BCa intervals of
``method='bootstrap'`` and ``'bca'``), ``"parametric_bootstrap"`` for
data simulated from the fit (:class:`Simulation`). A BCa interval's
jackknife (``jackknife_fits``) runs in full too, and is recorded.

A call that reaches neither returns, or raises, as it would: the Wald
and exact bounds, the refusals, and the few bounds with an engine of
their own (``test_options.OWN_ENGINES``).

The entry points are imported by name into the modules that use them,
so each is replaced wherever a module of the package holds it, and put
back on leaving, including in a module first imported inside the block.
"""

import contextlib
import copy
import functools
import hashlib
import numbers
import sys

import numpy as np


class Routed(BaseException):
    """Raised by an engine's entry point inside :func:`routing`: the call
    has chosen its engine. (A ``BaseException``, so that no guard of the
    package that catches a failed step and goes on catches it.)

    ``engine`` is ``"lr"``, ``"bootstrap"`` or ``"parametric_bootstrap"``;
    ``detail`` the entry point and its plain arguments, which the
    spellings of one kind must give alike."""

    def __init__(self, engine, detail):
        super().__init__(engine, detail)
        self.engine = engine
        self.detail = detail


#: The engine each kind of bound must reach (the Wald and exact bounds
#: are computed in place, and reach none).
ENGINE_OF_KIND = {
    "lr": "lr",
    "bootstrap": "bootstrap",
    "bca": "bootstrap",
    "parametric_bootstrap": "parametric_bootstrap",
}


def _plain(value):
    """``value`` where it can be compared between two calls (a number, a
    string, ``None``), else its type's name."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    return type(value).__name__


#: The engines reached inside the innermost :func:`routing` block.
_REACHED: list = []


def _record(engine, detail):
    if _REACHED:
        _REACHED[-1].append((engine, detail))


def _lr_entry(name, original, positions, stop=True):
    def entry(*args, **kwargs):
        detail = (name,) + tuple(
            _plain(args[k]) for k in positions if k < len(args)
        )
        detail += tuple(sorted((k, _plain(v)) for k, v in kwargs.items()))
        if stop:
            raise Routed("lr", detail)
        _record("lr", detail)
        return original(*args, **kwargs)

    entry.__wrapped__ = original
    return entry


def _critical_value(original, stop=True):
    def entry(alpha_ci, bound):
        value = original(alpha_ci, bound)  # (its own checks of the level)
        detail = ("critical_value", _plain(alpha_ci), bound)
        if stop:
            raise Routed("lr", detail)
        _record("lr", detail)
        return value

    entry.__wrapped__ = original
    return entry


def _bootstrap_draws(original, stop=True):
    from surpyval._bootstrap import Simulation

    def record(rs, g, n_boot, random_state):
        simulated = isinstance(rs, Simulation)
        _record(
            "parametric_bootstrap" if simulated else "bootstrap",
            (
                "bootstrap_draws",
                type(rs).__name__,
                _plain(n_boot),
                _plain(random_state),
            ),
        )
        # The draws are made: what the bound does with them (the
        # percentile or BCa interval, the refits' warning) runs for real.
        return original(rs, g, n_boot, random_state)

    record.__wrapped__ = original
    return record


def _jackknife_fits(original, stop=True):
    def record(rs):
        """``jackknife_fits`` itself, every unit left out in turn,
        recorded."""
        _record("bootstrap", ("jackknife_fits",))
        return original(rs)

    record.__wrapped__ = original
    return record


def _module_entries():
    """(owner, attribute, replacement factory) of each engine entry."""
    from surpyval import _bootstrap
    from surpyval._likelihood_ratio import engine, profile, search

    searches = engine.LikelihoodRatioSearches
    return [
        (search, "critical_value", _critical_value),
        (_bootstrap, "bootstrap_draws", _bootstrap_draws),
        (_bootstrap, "jackknife_fits", _jackknife_fits),
        (
            profile,
            "profile_bounds",
            lambda f, stop: _lr_entry("profile_bounds", f, (2, 3), stop),
        ),
        (
            searches,
            "_param_cb_lr",
            lambda f, stop: _lr_entry("_param_cb_lr", f, (1, 2, 3), stop),
        ),
        (
            searches,
            "_lr_param_side",
            lambda f, stop: _lr_entry("_lr_param_side", f, (1, 2, 3), stop),
        ),
        (
            search._PsiBoundSearch,
            "__init__",
            lambda f, stop: _lr_entry("_PsiBoundSearch", f, (), stop),
        ),
    ]


def _package_modules():
    return [
        m
        for name, m in list(sys.modules.items())
        if m is not None
        and (name == "surpyval" or name.startswith("surpyval."))
        and not name.startswith("surpyval.tests")
    ]


@contextlib.contextmanager
def _swapped(entries):
    """Within the block, each ``(owner, attribute, make)`` of ``entries``
    is replaced by ``make(original)``, in its owner and wherever a module
    of the package holds it by name; put back on leaving, including in a
    module first imported inside the block."""
    swaps = []  # (original, replacement)
    for owner, attr, make in entries:
        original = owner.__dict__[attr]
        replacement = make(original)
        swaps.append((original, replacement))
        setattr(owner, attr, replacement)
    functions = {id(o): r for o, r in swaps if not hasattr(o, "__self__")}
    held = []
    for module in _package_modules():
        for attr, value in list(vars(module).items()):
            if id(value) in functions and callable(value):
                held.append((module, attr, value))
                setattr(module, attr, functions[id(value)])
    try:
        yield
    finally:
        back = {id(r): o for o, r in swaps}
        for owner, attr, _ in entries:
            value = owner.__dict__[attr]
            if id(value) in back:
                setattr(owner, attr, back[id(value)])
        for module, attr, value in held:
            setattr(module, attr, value)
        # (a module first imported inside the block took a replacement)
        for module in _package_modules():
            for attr, value in list(vars(module).items()):
                if id(value) in back:
                    setattr(module, attr, back[id(value)])


@contextlib.contextmanager
def routing(stop=True):
    """Within the block, a call that reaches the likelihood-ratio engine
    raises :class:`Routed`, and the bootstrap's draws are made and
    recorded (see the module's docstring). Yields the list of
    ``(engine, detail)`` the block's calls reached.

    With ``stop=False`` nothing is stopped: every call runs as it would,
    and the likelihood-ratio entries it reaches are recorded too (how
    ``test_options.method_contract_problems`` sees the engines of a
    bound method called for real, by a test outside the probes)."""
    entries = [
        (owner, attr, functools.partial(make, stop=stop))
        for owner, attr, make in _module_entries()
    ]
    reached: list = []
    with _swapped(entries):
        _REACHED.append(reached)
        try:
            yield reached
        finally:
            _REACHED.pop()


# ---------------------------------------------------------------------------
# A likelihood-ratio search made once, its answer given again
# ---------------------------------------------------------------------------
def _feed(h, value, depth=0):
    """Feed ``value`` to the hash ``h``: a number, string, array, or a
    tuple / list / dict of them as they are; any other object as its type
    and the numbers, strings and arrays it holds (one level down)."""
    if value is None or isinstance(value, (bool, str, numbers.Number)):
        h.update(repr(value).encode())
    elif isinstance(value, np.ndarray):
        h.update(str(value.dtype).encode() + repr(value.shape).encode())
        if value.dtype == object:
            for v in value.ravel():
                _feed(h, v, depth + 1)
        else:
            h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, (tuple, list)) and depth < 3:
        h.update(b"(")
        for v in value:
            _feed(h, v, depth + 1)
        h.update(b")")
    elif isinstance(value, dict) and depth < 3:
        for k in sorted(value, key=repr):
            h.update(repr(k).encode())
            _feed(h, value[k], depth + 1)
    else:
        h.update(type(value).__qualname__.encode())
        if depth <= 1:
            for k, v in sorted(getattr(value, "__dict__", {}).items()):
                if v is None or isinstance(
                    v, (bool, str, numbers.Number, np.ndarray)
                ):
                    h.update(k.encode())
                    _feed(h, v, depth + 1)


def _key(name, args, kwargs):
    h = hashlib.sha256(name.encode())
    _feed(h, list(args))
    _feed(h, dict(kwargs))
    if name == "_PsiBoundSearch.run":
        # (the function searched is a closure the object holds: its value
        # at the estimate tells two functions apart)
        search = args[0]
        try:
            _feed(h, float(search.psi_of(search.theta_of(search.u_hat))))
        except Exception:
            h.update(b"psi?")
    return h.hexdigest()


class Tape:
    """The likelihood-ratio searches one call made, to give their answers
    again to the calls after it (:func:`taped`).

    The first call inside :func:`taped` runs for real and records what
    each outermost search it reaches returns (or raises), keyed by the
    search and its arguments (:func:`_key`: the numbers, strings and
    arrays given, and those an object given holds). A later call that
    asks a search with the same key is given that answer without
    searching; any other search it asks runs for real. What a bound
    method does with a search's answer -- every step after it -- runs in
    every call, so two calls that should give the same bounds are
    compared by value at the cost of one search (``test_options``'
    spellings of a likelihood-ratio kind, and ``method=None`` against
    the default)."""

    def __init__(self):
        self.answers: dict = {}  # key -> ("return" | "raise", value)
        self.recorded = False
        self.complete = False
        self.replays = 0  # answers given again, over the later calls

    def _entry(self, name, original):
        tape = self

        def entry(*args, **kwargs):
            if _TAPE_DEPTH[-1]:
                return original(*args, **kwargs)
            key = _key(name, args, kwargs)
            state = _TAPE_STATE[-1]
            if state["replay"] and key in tape.answers:
                tape.replays += 1
                how, value = tape.answers[key]
                if how == "raise":
                    raise _copied(value)
                return _copied(value)
            _TAPE_DEPTH[-1] += 1
            try:
                value = original(*args, **kwargs)
            except Exception as error:
                if state["record"]:
                    tape.answers[key] = ("raise", _copied(error))
                raise
            finally:
                _TAPE_DEPTH[-1] -= 1
            if state["record"]:
                tape.answers[key] = ("return", _copied(value))
            return value

        entry.__wrapped__ = original
        return entry


def _copied(value):
    """A copy of a search's answer (the method may change what it is
    given in place), or the answer itself where it cannot be copied."""
    try:
        return copy.deepcopy(value)
    except Exception:
        return value


_TAPE_DEPTH: list = [0]
_TAPE_STATE: list = [{"record": False, "replay": False}]


def _tape_entries(tape):
    from surpyval._likelihood_ratio import engine, profile, search

    searches = engine.LikelihoodRatioSearches
    return [
        (owner, attr, functools.partial(tape._entry, name))
        for owner, attr, name in [
            (profile, "profile_bounds", "profile_bounds"),
            (searches, "_param_cb_lr", "_param_cb_lr"),
            (searches, "_lr_param_side", "_lr_param_side"),
            (search._PsiBoundSearch, "run", "_PsiBoundSearch.run"),
        ]
    ]


@contextlib.contextmanager
def taped(tape):
    """Within the block, the likelihood-ratio searches the call makes are
    recorded on ``tape`` where it is empty, and given again from it where
    it holds a complete recording (see :class:`Tape`). A first call that
    does not finish (it raised, or reached the time limit) leaves the
    tape unusable: the calls after it search for real."""
    record = not tape.recorded
    state = {"record": record, "replay": tape.complete and not record}
    tape.recorded = True
    _TAPE_STATE.append(state)
    _TAPE_DEPTH.append(0)
    finished = False
    try:
        with _swapped(_tape_entries(tape)):
            yield tape
        finished = True
    finally:
        _TAPE_DEPTH.pop()
        _TAPE_STATE.pop()
        if record:
            tape.complete = finished
