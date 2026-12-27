"""The likelihood-ratio search of a function, made once for each question.

The probes of ``method=`` (``test_options.py``, property ``cb_method``) ask
one fitted model for one bound under every name a kind goes by: ``"lr"``,
``"LR"``, ``"profile"``, ... Each is a call of its own, from the bound
method down, and each reached the same search with the same question, which
took nearly all of its time: ``GumbelLEV.mrl_cb`` searched for 4 s seven
times over.

Inside :func:`kept_searches` a search that is asked what one before it was
asked gives what that one gave. What is asked is every argument, to the
last bit, and the object that searches: the function searched is compared by
its code and by what it closes over (:func:`token`), so a name that led to
another function, level, side or time is searched for itself. All that the
bound method does before the search and with its answer runs every time.

A search stopped, or one that raised, is not kept.
"""

import contextlib
import functools
import types

import numpy as np


def token(value, held, _within=()):
    """A hashable that two values share only where a search cannot tell them
    apart: numbers and arrays by their bits, containers by their contents, a
    function by its code, its defaults and what it closes over. Anything
    else is itself alone, and is put in ``held``, so that no other object
    takes its ``id`` while the token is in use."""
    kind = type(value)
    if value is None or kind in (bool, int, str, bytes):
        return kind.__name__, value
    if kind is float or isinstance(value, np.generic):
        value = np.asarray(value)
    if isinstance(value, np.ndarray) and value.dtype != object:
        return "array", value.dtype.str, value.shape, value.tobytes()
    if id(value) in _within:
        return "within", _within.index(id(value))
    within = (*_within, id(value))
    if kind in (tuple, list):
        return kind.__name__, tuple(token(v, held, within) for v in value)
    if kind is dict:
        return "dict", tuple(
            (token(k, held, within), token(v, held, within))
            for k, v in value.items()
        )
    if kind is types.FunctionType:
        held.append(value.__code__)
        return (
            "function",
            id(value.__code__),
            token(value.__defaults__, held, within),
            token(value.__kwdefaults__, held, within),
            tuple(_cell(c, held, within) for c in value.__closure__ or ()),
        )
    if kind is types.MethodType:
        return (
            "method",
            token(value.__func__, held, within),
            token(value.__self__, held, within),
        )
    if kind is functools.partial:
        inside = (value.func, value.args, value.keywords)
        return "partial", token(inside, held, within)
    held.append(value)
    return "object", id(value)


def _cell(cell, held, within):
    try:
        return token(cell.cell_contents, held, within)
    except ValueError:  # (a cell with nothing in it yet)
        return ("empty",)


class Kept:
    """The answers of the searches of one fitted model."""

    def __init__(self):
        self.answers: dict = {}
        self.held: list = []


def _classes(base):
    """``base`` and every class under it."""
    out = [base]
    for sub in base.__subclasses__():
        out += [c for c in _classes(sub) if c not in out]
    return out


def _entry(owner, original, kept):
    @functools.wraps(original)
    def entry(self, *args, unsettled=None, **kwargs):
        # (``unsettled`` is told: the sides that did not settle are added to
        # it)
        params = np.asarray(self.params, dtype=float)
        question = (self, params, args, kwargs, unsettled is None)
        key = (owner, token(question, kept.held))
        if key not in kept.answers:
            sides: set = set()
            told = {} if unsettled is None else {"unsettled": sides}
            answer = original(self, *args, **kwargs, **told)
            kept.answers[key] = (tuple(answer), frozenset(sides))
        answer, sides = kept.answers[key]
        if unsettled is not None:
            unsettled |= sides
        return answer

    return entry


@contextlib.contextmanager
def kept_searches(kept):
    """Within the block, the searches for the likelihood-ratio bounds of a
    function (``LikelihoodRatioSearches._cb_lr_psi_bounds``, and each
    class's own) read ``kept`` first, and add to it."""
    from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches

    name = "_cb_lr_psi_bounds"
    owners = [
        (cls, cls.__dict__[name])
        for cls in _classes(LikelihoodRatioSearches)
        if name in cls.__dict__
    ]
    for cls, original in owners:
        setattr(cls, name, _entry(cls, original, kept))
    try:
        yield
    finally:
        for cls, original in owners:
            setattr(cls, name, original)
