"""Which engine a bound method's ``method=`` sends a call to
(``test_options.py``, property ``cb_method``).

:func:`routing` records each call of the engines' entry points, with the
kind of bound the engine computes and the arguments it was given:

- the likelihood-ratio searches (``"lr"``): the critical value of the
  deviance (``surpyval._likelihood_ratio.search.critical_value``), a
  parameter's profile interval and one side of it
  (``LikelihoodRatioSearches._param_cb_lr`` and ``_lr_param_side``), the
  search for the extreme of a function over the region
  (``_PsiBoundSearch``) and a region's profile interval
  (``profile_bounds``);
- the bootstrap's draws (``surpyval._bootstrap.bootstrap_draws``):
  ``"bootstrap"`` for a case resample (:class:`Resampling`, the percentile
  and BCa intervals of ``method='bootstrap'`` and ``'bca'``),
  ``"parametric_bootstrap"`` for data simulated from the fit
  (:class:`Simulation`); and a BCa interval's jackknife
  (``jackknife_fits``).

A call that reaches none is recorded nowhere: the Wald and exact bounds, the
refusals, and the few bounds with an engine of their own
(``test_options.OWN_ENGINES``).

The entry points are imported by name into the modules that use them,
so each is replaced wherever a module of the package holds it, and put
back on leaving, including in a module first imported inside the block.
"""

import contextlib
import sys

import numpy as np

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


def _lr_entry(name, positions=()):
    def make(original):
        def entry(*args, **kwargs):
            detail = (name,) + tuple(
                _plain(args[k]) for k in positions if k < len(args)
            )
            detail += tuple(sorted((k, _plain(v)) for k, v in kwargs.items()))
            _record("lr", detail)
            return original(*args, **kwargs)

        entry.__wrapped__ = original
        return entry

    return make


def _bootstrap_draws(original):
    from surpyval._bootstrap import Simulation

    def record(rs, g, n_boot, random_state, *more, **named):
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
        return original(rs, g, n_boot, random_state, *more, **named)

    record.__wrapped__ = original
    return record


def _jackknife_fits(original):
    def record(rs):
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
        (search, "critical_value", _lr_entry("critical_value", (0, 1))),
        (_bootstrap, "bootstrap_draws", _bootstrap_draws),
        (_bootstrap, "jackknife_fits", _jackknife_fits),
        (profile, "profile_bounds", _lr_entry("profile_bounds", (2, 3))),
        (searches, "_param_cb_lr", _lr_entry("_param_cb_lr", (1, 2, 3))),
        (searches, "_lr_param_side", _lr_entry("_lr_param_side", (1, 2, 3))),
        (search._PsiBoundSearch, "__init__", _lr_entry("_PsiBoundSearch")),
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
def routing():
    """Within the block, the engines record that they are reached (see the
    module's docstring). Yields the list of ``(engine, detail)`` of the
    block's calls."""
    reached: list = []
    with _swapped(_module_entries()):
        _REACHED.append(reached)
        try:
            yield reached
        finally:
            _REACHED.pop()
