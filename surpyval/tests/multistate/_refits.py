"""What a panel fit is given, read instead of fitted again.

A bootstrap test that fits the drawn subjects itself takes as long as the
bound that it checks. Here the bound's own refits are read (:func:`refits`),
each with what it was given, and :func:`asked` has what a fit by the user to
the same subjects is given, without making it: the two are compared
(:func:`assert_same_fit`), so that a refit of the wrong subjects, or with
other settings, fails the test as it did. That such a refit ends where the
user's fit ends is kept by the tests that fit every resample
(``test_parametric_panel_bootstrap.py``: the two-state and the first
illness-death test; ``test_panel_bounds.py``: all but the BCa one)."""

import contextlib
import dataclasses

import numpy as np

#: What the visits have for their words only: a resample's units have names of
#: their own
NAMES = ("ids", "labels")


def _own(cls):
    """The class and the name of the method that makes the fits of ``cls``,
    from checked visits (parametric models: ``_fit_panel``)."""
    name = "_fit_panel" if hasattr(cls, "_fit_panel") else "_fit"
    return next(c for c in cls.__mro__ if name in c.__dict__), name


@contextlib.contextmanager
def _patched(cls, make):
    owner, name = _own(cls)
    real = owner.__dict__[name]
    setattr(owner, name, classmethod(make(real.__func__)))
    try:
        yield
    finally:
        setattr(owner, name, real)


@contextlib.contextmanager
def refits(cls):
    """A list of ``(given, model)``, one of each fit of the class ``cls``
    made inside the block."""
    found = []

    def make(real):
        def kept(c, *given):
            model = real(c, *given)
            found.append((given, model))
            return model

        return kept

    with _patched(cls, make):
        yield found


class _Asked(Exception):
    """Raised in place of the fit."""


def asked(cls, fit):
    """What ``fit()``, a fit of the class ``cls``, gives its search."""

    def make(real):
        def stop(c, *given):
            raise _Asked(given)

        return stop

    with _patched(cls, make):
        try:
            fit()
        except _Asked as found:
            return found.args[0]
    raise AssertionError("no fit was asked for")


def assert_same_fit(given, wanted):
    """Both are given the same visits, digit for digit, in the same order,
    and the same settings."""
    (visits, *settings), (wanted_visits, *wanted_settings) = given, wanted
    # (no covariate with one coefficient for every move: None as the user
    # gives it, [] as a refit does)
    first, second = (
        [None if v == [] else v for v in w]
        for w in (settings, wanted_settings)
    )
    assert first == second
    for field in dataclasses.fields(visits):
        if field.name in NAMES:
            continue
        a, b = (getattr(v, field.name) for v in (visits, wanted_visits))
        if field.name == "tm":
            a, b = ((tm.states, tm.transitions) for tm in (a, b))
        if isinstance(a, np.ndarray):
            np.testing.assert_array_equal(a, b, strict=True)
        else:
            assert a == b, field.name


def assert_made_of(made, rows_of, draws, fit):
    """The refits ``made`` are, in order, of the subjects of each of the
    ``draws``, and each is given what a fit by the user to their visits,
    ``fit(rows_of(drawn))``, is given."""
    assert len(made) == len(draws)
    for (given, model), drawn in zip(made, draws):
        rows = rows_of(drawn)
        assert_same_fit(given, asked(type(model), lambda: fit(rows)))
