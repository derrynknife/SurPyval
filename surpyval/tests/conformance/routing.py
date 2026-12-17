"""Where a bound method's ``method=`` sends a call, without computing
the bound (``test_options.py``, property ``cb_method``).

Inside :func:`routing`, the entry points of the package's two engines
raise :class:`Routed` the moment a call reaches them, carrying the kind
of bound the engine computes and the arguments it was given:

- the likelihood-ratio searches (``engine="lr"``): the critical value
  of the deviance (``surpyval._likelihood_ratio.search.critical_value``),
  a parameter's profile interval and one side of it
  (``LikelihoodRatioSearches._param_cb_lr`` and ``_lr_param_side``), the
  search for the extreme of a function over the region
  (``_PsiBoundSearch``) and a region's profile interval
  (``profile_bounds``);
- the bootstrap's draws (``surpyval._bootstrap.bootstrap_draws``):
  ``engine="bootstrap"`` for a case resample (:class:`Resampling`, the
  percentile and BCa intervals of ``method='bootstrap'`` and ``'bca'``),
  ``"parametric_bootstrap"`` for data simulated from the fit
  (:class:`Simulation`). Before it stops, the draw checks its arguments
  as the real one does and makes one draw and one refit (and ``g`` of
  it), so a dispatcher that passes the engine what it cannot take still
  fails.

A call that reaches neither returns, or raises, as it would: the Wald
and exact bounds, the refusals, and the few bounds with an engine of
their own (``test_options.OWN_ENGINES``).

The entry points are imported by name into the modules that use them,
so each is replaced wherever a module of the package holds it, and put
back on leaving, including in a module first imported inside the block.
"""

import contextlib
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


def _lr_entry(name, original, positions):
    def stop(*args, **kwargs):
        detail = (name,) + tuple(
            _plain(args[k]) for k in positions if k < len(args)
        )
        detail += tuple(sorted((k, _plain(v)) for k, v in kwargs.items()))
        raise Routed("lr", detail)

    stop.__wrapped__ = original
    return stop


def _critical_value(original):
    def stop(alpha_ci, bound):
        original(alpha_ci, bound)  # (its own checks of the level)
        raise Routed("lr", ("critical_value", _plain(alpha_ci), bound))

    stop.__wrapped__ = original
    return stop


def _bootstrap_draws(original):
    from surpyval._bootstrap import Simulation, check_n_boot
    from surpyval.utils.no_maximum import NoFiniteMaximumError
    from surpyval.utils.rng import as_generator
    from surpyval.utils.warnings import ignoring_warnings

    def stop(rs, g, n_boot, random_state):
        simulated = isinstance(rs, Simulation)
        n = check_n_boot(n_boot)
        rng = as_generator(random_state)
        # One step of the loop, as bootstrap_draws makes it: a refit the
        # data cannot give is left out there, and so here; anything else
        # raised is the dispatcher's error.
        resample = None if simulated else rs.draw(rng)
        try:
            with ignoring_warnings(), np.errstate(all="ignore"):
                if simulated:
                    resample = rs.draw(rng)
                fit = rs.refit(resample)
                if g is not None:
                    g(fit)
        except NoFiniteMaximumError:
            pass
        except rs.errors:
            pass
        raise Routed(
            "parametric_bootstrap" if simulated else "bootstrap",
            ("bootstrap_draws", type(rs).__name__, n, _plain(random_state)),
        )

    stop.__wrapped__ = original
    return stop


def _module_entries():
    """(owner, attribute, replacement factory) of each engine entry."""
    from surpyval import _bootstrap
    from surpyval._likelihood_ratio import engine, profile, search

    searches = engine.LikelihoodRatioSearches
    return [
        (search, "critical_value", _critical_value),
        (_bootstrap, "bootstrap_draws", _bootstrap_draws),
        (
            profile,
            "profile_bounds",
            lambda f: _lr_entry("profile_bounds", f, (2, 3)),
        ),
        (
            searches,
            "_param_cb_lr",
            lambda f: _lr_entry("_param_cb_lr", f, (1, 2, 3)),
        ),
        (
            searches,
            "_lr_param_side",
            lambda f: _lr_entry("_lr_param_side", f, (1, 2, 3)),
        ),
        (
            search._PsiBoundSearch,
            "__init__",
            lambda f: _lr_entry("_PsiBoundSearch", f, ()),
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
def routing():
    """Within the block, a call that reaches an engine raises
    :class:`Routed` (see the module's docstring)."""
    swaps = []  # (original, replacement)
    for owner, attr, make in _module_entries():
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
        for owner, attr, _ in _module_entries():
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


def outcome(call, how):
    """What ``call(how)`` does inside :func:`routing`: ("routed", engine,
    detail), ("bounds", array) or ("refused", type name, message)."""
    try:
        with routing():
            result = call(how)
    except Routed as routed:
        return ("routed", routed.engine, routed.detail)
    except Exception as error:
        return ("refused", type(error).__name__, str(error))
    return ("bounds", np.asarray(result, float))
