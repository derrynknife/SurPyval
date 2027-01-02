"""An answer at once from the engines that compute a bound, for the probes
of ``method=`` (``test_options.py``, property ``cb_method``).

What the probes ask of a bound method is whether it takes each kind of
bound, or refuses it by name, and whether each spelling of a kind asks its
engine the same question. The bounds themselves need not be worked out for
that, and some take minutes. Inside :func:`given_answers` the engines answer
at once, with an answer that is made up but follows from the question, so
that the same question has the same answer and another has another. All that
the bound method does before its engine and with the answer runs:

- a likelihood-ratio search (``LikelihoodRatioSearches._cb_lr_psi_bounds``
  and ``_lr_param_side``, and each class's own) gives the extremes of the
  function searched over three points, the estimate among them. How far the
  others are from it grows with the critical value and follows from the
  likelihood, so another likelihood, function, parameter, time, level or
  side has another answer. The region is not traced (``_lr_region``), nor is
  the answer checked (``check.side_confirmed`` and
  ``check.parameter_side_reason``; a panel model's own checks are in
  ``_panel_bounds``): it is no extreme of the region. The joint models' own
  way to an end (``joint._bounds._by_newton``, half a minute a call on a
  model of two markers and two causes) finds none, and leaves it to these
  searches;
- a bootstrap (``bootstrap_draws``) draws its resamples as it does, and is
  given two or three refits by turns, made for real (:class:`Refits`),
  beginning with one that the units drawn choose, so another function, level
  or side has another answer. So has another way to refit, which has refits
  of its own. (The seed and the number of refits are in what ``routing``
  records.) A jackknife (``jackknife_fits``) is these same refits.

These bounds are wrong, and are compared only with each other. A model keeps
what its searches found, so one asked in here is not to be read by a test of
the bounds (``test_options._probe_fit`` is the probes' own).

What the answers do not follow from is how a search is made (its scale on an
edge, its starts): the real calls are for that.
"""

import contextlib
import copy
import functools
import types
import zlib

import numpy as np

from surpyval.tests.conformance.routing import _swapped, routing

#: How far the points around the estimate are from it, as a share of the
#: estimate, at a critical value of 1.
_STEP = 0.01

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


def _classes(base):
    """``base`` and every class under it."""
    out = [base]
    for sub in base.__subclasses__():
        out += [c for c in _classes(sub) if c not in out]
    return out


class Refits:
    """The refits that the bootstraps of one unit's probes are given, made
    for real for each way of refitting (its function and what that closes
    over) when it is first asked for: two, each to the data less one unit
    (quick, and with a value of its own where a resample may have none) or,
    of a parametric bootstrap, to simulated data; and ``fit``, the unit's fit
    to the data, or a third where a refit is not a model as ``fit`` is."""

    def __init__(self, fit=None):
        self.held = Held()
        self._fit = fit
        self._made: dict = {}

    def of(self, rs, draws):
        """The refits of ``rs``, made by ``draws``, the engine's own."""
        key = token((type(rs), rs.refit), self.held)
        if key not in self._made:
            made: list = []

            def refit(resample):
                if len(made) == 2 and type(made[0]) is type(self._fit):
                    return self._fit
                made.append(rs.refit(resample))
                return made[-1]

            once = copy.copy(rs)
            once.refit = refit
            if hasattr(rs, "counts"):
                less = _less_one(rs)
                once.draw = lambda rng: next(less)
            fits = draws(once, None, 3, 0, point=True).fits
            self._made[key] = list({id(fit): fit for fit in fits}.values())
        return self._made[key]


def _less_one(rs):
    """The units of ``rs`` less the first, less the last, and less the one
    in the middle, each as the engine's jackknife leaves one out."""
    from surpyval._bootstrap import Resample

    counts = rs.counts
    units = np.flatnonzero(counts) if rs.units is None else rs.units
    units = np.unique(units)
    for k in (0, units.size - 1, units.size // 2):
        if rs.units is None:
            less = counts.copy()
            less[units[k]] -= 1
            drawn = np.repeat(np.arange(less.size), less)
        else:
            less = counts * (rs.units != units[k])
            drawn = np.setdiff1d(units, units[k])
        yield Resample(less, drawn)


@contextlib.contextmanager
def given_answers(refits=None):
    """Within the block, the engines answer at once (see the module's
    docstring). Yields the list of ``(engine, detail)`` that its calls
    reached, as :func:`routing.routing` does. ``refits`` (a :class:`Refits`)
    keeps those of a bootstrap from one block to the next."""
    from surpyval import _bootstrap
    from surpyval._likelihood_ratio import check
    from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches
    from surpyval.multistate import _panel_bounds
    from surpyval.univariate.joint import _bounds as _joint_bounds

    refits = Refits() if refits is None else refits
    draws = _bootstrap.bootstrap_draws

    def by_turns(made):
        """A ``refit`` that gives ``made`` one after another."""
        turn = None

        def refit(resample):
            nonlocal turn
            if turn is None:
                drawn = getattr(resample, "counts", resample)
                turn = zlib.crc32(np.asarray(drawn).tobytes())
            turn += 1
            return made[turn % len(made)]

        return refit

    def swap(owner, name, answer):
        def make(original):
            @functools.wraps(original)
            def answering(*args, **kwargs):
                return answer(original, *args, **kwargs)

            return answering

        return owner, name, make

    def resampled(original, rs, *args, **kwargs):
        made = refits.of(rs, draws)
        if not made:
            # (all three failed: so it goes for the bound)
            return original(rs, *args, **kwargs)
        rs = copy.copy(rs)
        rs.refit = by_turns(made)
        if not hasattr(rs, "counts"):
            # (no data set need be simulated)
            rs.draw = lambda rng: rng.integers(1000)
        return original(rs, *args, **kwargs)

    def left_out(original, rs):
        made = refits.of(rs, draws)
        return [(fit, 1.0) for fit in made] if made else original(rs)

    entries = [
        swap(_bootstrap, "bootstrap_draws", resampled),
        swap(_bootstrap, "jackknife_fits", left_out),
        swap(check, "side_confirmed", lambda *a, **k: True),
        swap(check, "parameter_side_reason", lambda *a, **k: None),
        # (a panel model's own searches: for a side that is open, of one
        # that is not, and for a point of the region further out)
        swap(_panel_bounds._Side, "_follow", lambda _, self: False),
        swap(_panel_bounds._Side, "beyond", lambda _, self, t: t),
        swap(_panel_bounds, "_further", lambda _, m, fit, est, out, *a: out),
        swap(_panel_bounds, "_further_stay", lambda _, m, found, *a: found),
        swap(_joint_bounds, "_by_newton", lambda *a, **k: None),
    ]
    for cls in _classes(LikelihoodRatioSearches):
        for name, answer in (
            ("_cb_lr_psi_bounds", _extremes),
            ("_lr_param_side", _moved),
            ("_lr_region", _no_region),
        ):
            if name in cls.__dict__:
                entries.append(swap(cls, name, answer))
    with _swapped(entries), routing() as reached:
        yield reached


def _no_region(original, self, free, crit):
    return [(None, None)] * len(free), [], None


def _tilt(self, theta):
    """A number from 1 to 2 that follows from the likelihood at ``theta``:
    its negative log-likelihood's fraction, to nine digits (a sum may be
    made in another order the next time)."""
    with np.errstate(all="ignore"):
        value = float(self._lr_raw_neg_ll(theta))
    return 1.0 + float(f"{value:.9g}") % 1.0 if np.isfinite(value) else 1.0


def _point(self, moved, crit, direction):
    """The estimate with the parameters ``moved`` taken to the side
    ``direction``, inside their limits: further for a larger ``crit``, and as
    far as the likelihood at the estimate, and then there, says
    (:func:`_tilt`)."""
    theta = np.array(self.params, dtype=float)
    limits = self._lr_limits()
    step = _STEP * float(np.sqrt(crit))
    point = theta
    for _ in range(2):
        step *= _tilt(self, point)
        point = theta.copy()
        for j in moved:
            lo, hi = (float(end) for end in limits[j])
            end, other = (hi, lo) if direction > 0 else (lo, hi)
            if np.isfinite(end):
                point[j] -= (end - theta[j]) * np.expm1(-step)
            elif np.isfinite(other):
                point[j] += (theta[j] - other) * step
            else:
                scale = max(abs(theta[j]), 0.1)
                point[j] += np.sign(direction) * scale * step
    return point


def _moved(original, self, idx, crit, direction):
    """One side of the interval on parameter ``idx`` (:func:`_point`)."""
    return float(_point(self, [idx], crit, direction)[idx])


def _extremes(
    original,
    self,
    psi_of,
    free,
    crit,
    want_lower,
    want_upper,
    *more,
    unsettled=None,
    **named,
):
    """The least and the largest of ``psi_of`` at the estimate and with
    the free parameters taken to either side (:func:`_point`)."""
    points = [np.array(self.params, dtype=float)] + [
        _point(self, free, crit, side) for side in (-1.0, 1.0)
    ]
    with np.errstate(all="ignore"):
        values = np.array([float(psi_of(point)) for point in points])
    values = values[np.isfinite(values)]
    if not values.size:
        return np.nan, np.nan
    return (
        float(values.min()) if want_lower else np.nan,
        float(values.max()) if want_upper else np.nan,
    )
