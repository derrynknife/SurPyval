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

Some models make the object that searches, or one that the function closes
over, anew at each call (a ``LikelihoodRegion`` over the likelihood of
competing risks). Those of :data:`MADE_ANEW` are compared by what they hold
at the time they are asked, as a function is, so that a name that led to
another likelihood, cause or cost is searched for itself too. That is by
what the objects hold: what a likelihood reads from its module, or from a
context variable, is not seen.

So the names compared read one answer, and that a search gives the same
answer each time it is made is checked apart: with ``again``, one asked
before is made once more. (Where it differs, a third time: a first search can
differ in its last bit from the next ones, which find what it left on the
model. The two after it must be the same.) What fails is put in
:attr:`Kept.differed`, which the test of the spellings reads.

A search stopped, or one that raised, is not kept.
"""

import contextlib
import functools
import types

import numpy as np

#: The package's objects that a bound method makes anew at each call, and
#: that hold no more than what they were made with (and, under ``_lr_``, what
#: the searches left on them, which they find again; but a function there is
#: one that the model gave its searches, as the joint models'
#: ``_lr_edge_scale``, and is compared): classes, and modules for every class
#: of theirs.
MADE_ANEW = frozenset(
    {
        "surpyval.degradation._induced_lr.InducedFit",
        "surpyval.multistate._forward",
        "surpyval.multistate._interval",
        "surpyval.multistate._truncation",
        "surpyval.recurrent.parametric.release_time._Plan",
        "surpyval.univariate.competing_risks.regression._interval_likelihood"
        ".Searched",
        "surpyval.univariate.regression._likelihood_ratio.LikelihoodRegion",
    }
)


_FUNCTIONS = (types.FunctionType, types.MethodType, functools.partial)


class Held(list):
    """The objects that tokens in use name, kept so that no other takes
    their place; and the first token of each of :data:`MADE_ANEW`."""

    def __init__(self):
        super().__init__()
        self.seen: dict = {}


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
    if kind is list or issubclass(kind, tuple):
        # (a named tuple too: under its own name)
        return _name(kind), tuple(token(v, held, within) for v in value)
    if kind in (set, frozenset):
        return kind.__name__, frozenset(token(v, held, within) for v in value)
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
    if kind is object:
        # (a mark with nothing in it: a region's ``surv_data``)
        return ("mark",)
    if MADE_ANEW & {_name(kind), kind.__module__} and hasattr(
        value, "__dict__"
    ):
        # (one seen before is itself, whatever it has kept since)
        seen = getattr(held, "seen", {})
        if id(value) not in seen:
            own = {
                k: v
                for k, v in vars(value).items()
                if k[:4] != "_lr_" or isinstance(v, _FUNCTIONS)
            }
            seen[id(value)] = _name(kind), token(own, held, within)
            held.append(value)
        return seen[id(value)]
    held.append(value)
    return "object", id(value)


def _name(kind):
    return f"{kind.__module__}.{kind.__qualname__}"


def _cell(cell, held, within):
    try:
        return token(cell.cell_contents, held, within)
    except ValueError:  # (a cell with nothing in it yet)
        return ("empty",)


class Kept:
    """The answers of the searches of one fitted model."""

    def __init__(self):
        self.answers: dict = {}
        self.held = Held()
        #: The answers of the searches that gave two, asked the same
        self.differed: list = []


def _classes(base):
    """``base`` and every class under it."""
    out = [base]
    for sub in base.__subclasses__():
        out += [c for c in _classes(sub) if c not in out]
    return out


def _entry(owner, original, kept, again):
    @functools.wraps(original)
    def entry(self, *args, unsettled=None, **kwargs):
        # (``unsettled`` is told: the sides that did not settle are added to
        # it)
        params = np.asarray(self.params, dtype=float)
        question = (self, params, args, kwargs, unsettled is None)
        key = (owner, token(question, kept.held))

        def made():
            sides: set = set()
            told = {} if unsettled is None else {"unsettled": sides}
            answer = original(self, *args, **kwargs, **told)
            return tuple(answer), frozenset(sides)

        if key not in kept.answers:
            kept.answers[key] = made()
        elif again:
            second = made()
            if not _same(kept.answers[key], second):
                third = made()
                if not _same(second, third):
                    kept.differed.append((second, third))
            kept.answers[key] = second
        answer, sides = kept.answers[key]
        if unsettled is not None:
            unsettled |= sides
        return answer

    return entry


def _same(one, other):
    """Whether two answers are the same to the last bit."""
    return token(one[0], []) == token(other[0], []) and one[1] == other[1]


@contextlib.contextmanager
def kept_searches(kept, again=False):
    """Within the block, the searches for the likelihood-ratio bounds of a
    function (``LikelihoodRatioSearches._cb_lr_psi_bounds``, and each
    class's own) read ``kept`` first, and add to it; with ``again``, one that
    is there is made anew and compared (see the module's docstring)."""
    from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches

    name = "_cb_lr_psi_bounds"
    owners = [
        (cls, cls.__dict__[name])
        for cls in _classes(LikelihoodRatioSearches)
        if name in cls.__dict__
    ]
    for cls, original in owners:
        setattr(cls, name, _entry(cls, original, kept, again))
    try:
        yield
    finally:
        for cls, original in owners:
            setattr(cls, name, original)
