"""Likelihood-ratio bounds of the regressions beside an independent search.

::

    python research/quick_bounds/regression_bounds.py ask OUT.jsonl PART OF
    python research/quick_bounds/regression_bounds.py right OUT.jsonl PART OF
    python research/quick_bounds/regression_bounds.py table RIGHT ASKED...

(RIGHT and ASKED are files of cases, or folders of them;
``regression_right.jsonl`` is the furthest of three runs of ``right`` and
``regression_before.jsonl`` the shared search alone).

``ask`` fits each case and asks it for its bound by ``method="lr"``: the ends,
what was said, the seconds and the likelihoods taken. ``right`` finds the same
ends without the package's searches: from the model's likelihood and function
alone, over the region ``2 (nll - nll_hat) <= crit``, by rays in every
direction and SLSQP from the furthest of them, each end a point *inside* the
region (so the right end is at least as far out), then a search for a point of
the region past it. ``table`` sets them beside each other.

The data are those of ``research/reviews/two_versions_regressions.py`` (drawn
from the family and the number alone), and the cases are the first numbers of
each family whose bounds are left to the searches.
"""

import json
import os
import signal
import sys
import time
import warnings

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.stats import chi2

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "reviews"))
sys.path.insert(0, os.getcwd())
import two_versions_regressions as fits  # noqa: E402

LIMIT = 300  # seconds a bound
#: The family of the data, the baseline (None: the case's own) and how many
WANTED = (
    ("PH", None, 8),
    ("PH", "Gamma", 3),
    ("PO", None, 8),
    ("AFT", None, 6),
    ("AFT", "Gamma", 2),
    ("AH", None, 6),
    ("AcceleratedLife", "Gamma", 3),
    ("AcceleratedLife", None, 5),
    ("Distributional", None, 8),
    ("ZeroInflated", None, 7),
    ("MixtureCure", None, 7),
    ("PromotionTimeCure", None, 7),
    ("CoxPH", None, 5),
    ("IntervalCoxPH", None, 2),
    ("RoystonParmarPH", None, 3),
    ("RoystonParmarPO", None, 2),
)
#: Slow bounds of the package's own tests: the case of the conformance suite,
#: and what is asked at its second row of covariates
SUITE = (
    ("WeibullAH", "quantile_cb", 0.1),
    ("WeibullZeroInflated", "quantile_cb", 0.5),
    ("WeibullZeroInflated", "mean_cb", None),
    ("WeibullPO", "cb", 8.0),
    ("LogNormalDistributional", "cb", 2.0),
    ("WeibullDistributional", "mean_cb", None),
    ("WeibullMixtureCure", "quantile_cb", 0.1),
    ("WeibullPromotionTimeCure", "mean_cb", None),
    ("RoystonParmarPH", "param_cb", None),
    ("CoxPH[interval]", "param_cb", None),
)
ASKED = ("coef", "sf", "quantile", "mean", "baseline")
LEVELS = (0.05, 0.2, 0.01)
SIDES = ("two-sided", "two-sided", "lower", "upper")
TRIED = 40  # numbers of a family looked at for its cases


def drawn(family, base, number):
    """The fitter's names and data of a case."""
    os.environ.pop("BASELINE", None)
    if base is not None:
        os.environ["BASELINE"] = base
    source = {
        "ZeroInflated": "Distributional",
        "RoystonParmarPH": "PH",
        "RoystonParmarPO": "PO",
    }.get(family, family)
    label, how, data = fits.case(source, number)
    data = dict(data)
    data.pop("w", None)  # (a weighted fit has no likelihood-ratio bound)
    if family == "ZeroInflated":
        rng = np.random.default_rng([7, number])
        zero = (rng.random(len(data["c"])) < 0.2) & (data["c"] == 0)
        for name in ("tl", "tr"):
            data.pop(name, None)
        x = np.array(data["x"], dtype=float)
        x[zero] = 0.0
        data["x"] = x
    if family.startswith("Royston"):
        data.pop("held", None)
    return label.replace(source, family, 1), how, data


def fitted(sp, family, base, number):
    label, how, data = drawn(family, base, number)
    if family == "ZeroInflated":
        data.pop("held", None)
        fit = sp.ZeroInflated(getattr(sp, how[0])).fit
    elif family.startswith("Royston"):
        fit = sp.RoystonParmarRegression(
            df=2, scale="hazard" if family.endswith("PH") else "odds"
        ).fit
    else:
        fit, data, _ = fits.arguments(sp, family, how, data)
    import inspect

    takes = inspect.signature(fit).parameters
    data = {k: v for k, v in data.items() if k in takes}
    return label, data, fit(**data)


def question(model, data, turn):
    """What is asked of the ``turn``-th case: ``(name, arguments, level,
    side)``."""
    what = ASKED[turn % 5]
    alpha, side = LEVELS[turn % 3], SIDES[(turn // 2) % 4]
    names = list(model.parameter_names)
    k = getattr(model, "k_dist", 0)
    held = set(getattr(model, "fixed", None) or {})
    if not callable(getattr(model, "quantile_cb", None)) or not k:
        what = "coef"
    free = [n for n in names[k:] if n not in held]
    if what == "baseline" and k:
        free = [n for n in names[:k] if n not in held] or free
    at = float(np.median(np.ravel(data["x"])))
    row = np.atleast_2d(data["Z"])[:1]
    if at <= 0 and what == "sf":
        at = float(np.max(data["x"])) / 2
    if what in ("coef", "baseline"):
        return "param_cb", (free[turn % len(free)],), alpha, side
    if what == "sf":
        return "cb", (at, row), alpha, side
    if what == "quantile":
        return "quantile_cb", ((0.1, 0.5)[turn % 2], row), alpha, side
    return "mean_cb", (row,), alpha, side


def counted():
    """Count every likelihood (and gradient) the searches ask for."""
    from surpyval.univariate.regression import _likelihood_ratio as lr

    count = {"nll": 0, "grad": 0}
    plain = lr.LikelihoodRegion.__init__

    def init(self, neg_ll, *args, **kwargs):
        plain(self, neg_ll, *args, **kwargs)
        f, g = self.neg_ll, self.neg_ll_grad

        def neg_ll_counted(theta):
            count["nll"] += 1
            return f(theta)

        def grad_counted(theta):
            count["grad"] += 1
            return g(theta)

        self.neg_ll = neg_ll_counted
        self.neg_ll_grad = None if g is None else grad_counted

    lr.LikelihoodRegion.__init__ = init
    return count


def direct(model):
    """Whether the model's bounds are solved without the searches."""
    from surpyval.univariate.regression import _likelihood_ratio as lr

    if not hasattr(model, "_lr_searches"):
        return False
    return lr.lr_search(model, reported=False).solved() is not None


def cases(sp, part, of):
    """The cases of the ``part``-th of ``of`` parts, fitted."""
    only = os.environ.get("ONLY")  # (cases by name, a comma between)
    turn = 0
    for index, (family, base, many) in enumerate(WANTED):
        begins, turn = turn, turn + many
        if index % of != part:
            continue
        found = 0
        for number in range(TRIED):
            if found == many:
                break
            signal.alarm(60)
            try:
                label, data, model = fitted(sp, family, base, number)
                if direct(model):
                    continue
                asked = question(model, data, begins + found)
            except fits.TooLong:
                continue
            except Exception:  # (refused: the next number)
                continue
            finally:
                signal.alarm(0)
            found += 1
            name = f"{family}-{base or 'any'}-{number}"
            if only is None or name in only.split(","):
                yield name, label, model, asked


def suite(part, of):
    """The cases of ``SUITE`` of a part, two-sided at 95%."""
    from surpyval.tests.conformance import registry

    for index, (name, method, at) in enumerate(SUITE):
        if (index + len(WANTED)) % of != part:
            continue
        case = registry.CASE_BY_NAME[name]
        model = case.fit(case.data())
        row = np.atleast_2d(np.asarray(case.Z))[-1:]
        args = (row,) if at is None else (at, row)
        if method == "param_cb":
            args = (list(model.parameter_names)[-1],)
        yield f"suite-{name}-{method}", name, model, (
            method,
            args,
            0.05,
            "two-sided",
        )


def every(sp, part, of):
    """The cases of a part: the drawn ones (``SUITE_ONLY`` in the environment
    leaves them out), then the suite's."""
    if not os.environ.get("SUITE_ONLY"):
        yield from cases(sp, part, of)
    yield from suite(part, of)


def noted(count):
    """Count the ends asked of the quick search, and those it left, by its
    reason; none where the package has no quick search."""
    try:
        from surpyval._likelihood_ratio import engine, quick
    except ImportError:
        return
    plain = engine.extreme

    def extreme(*args, **kwargs):
        begun, before = time.perf_counter(), count["nll"]
        try:
            out = plain(*args, **kwargs)
            count["quick"] += 1
            return out
        except quick.NotQuick as why:
            said = str(why) or "no reason"
            count["left"][said] = count["left"].get(said, 0) + 1
            count["left_seconds"] += time.perf_counter() - begun
            count["left_nll"] += count["nll"] - before
            raise

    engine.extreme = extreme


def ask(sp, path, part, of):
    count = counted()
    zero = {"quick": 0, "left": {}, "left_seconds": 0.0, "left_nll": 0}
    count.update(zero)
    noted(count)
    if os.environ.get("QUICK") == "0":
        from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches

        LikelihoodRatioSearches._lr_quick = False
    with open(path, "w") as f:
        for name, label, model, (method, args, alpha, side) in every(
            sp, part, of
        ):
            count.update(nll=0, grad=0, **{**zero, "left": {}})
            out = {
                "case": name,
                "label": label,
                "asked": [method, str(args[0]), alpha, side],
                "k": len(model.parameter_names),
                "maximum": str(getattr(model, "maximum", None)),
            }
            begun = time.perf_counter()
            with warnings.catch_warnings(record=True) as said:
                warnings.simplefilter("always")
                signal.alarm(LIMIT)
                try:
                    ends = getattr(model, method)(
                        *args, alpha_ci=alpha, bound=side, method="lr"
                    )
                    out["ends"] = np.ravel(np.asarray(ends, float)).tolist()
                except fits.TooLong:
                    out["error"] = "too long"
                except Exception as e:
                    out["error"] = f"{type(e).__name__}: {e}"[:300]
                finally:
                    signal.alarm(0)
            out["seconds"] = time.perf_counter() - begun
            out["count"] = dict(count)
            out["warned"] = sorted({str(w.message) for w in said})
            f.write(json.dumps(out) + "\n")
            f.flush()


class Region:
    """The likelihood region of a model, in coordinates in which it is near a
    ball about the estimate, and a function on it."""

    def __init__(self, nll, params, bounds, held, of, crit, support=None):
        self.nll, self.of, self.crit = nll, of, crit
        self.support = support
        self.theta = np.array(params, dtype=float)
        self.free = [j for j in range(self.theta.size) if j not in held]
        self.ends = [bounds[j] for j in self.free]
        self.u0 = np.array(
            [self.to(j, self.theta[f]) for j, f in enumerate(self.free)]
        )
        self.nll0 = float(nll(self.theta))
        self.count = 0
        self.L = np.eye(self.u0.size)
        for _ in range(3):  # (the curvature, on steps of its own size)
            self.L = self.L @ self.whitening()

    def to(self, j, value):
        low, high = self.ends[j]
        if low is not None and high is not None:
            s = (value - low) / (high - low)
            return np.log(s / (1 - s))
        if low is not None:
            return np.log(value - low)
        if high is not None:
            return -np.log(high - value)
        return value

    def back(self, j, u):
        low, high = self.ends[j]
        if low is not None and high is not None:
            return low + (high - low) / (1 + np.exp(-u))
        if low is not None:
            return low + np.exp(u)
        if high is not None:
            return high - np.exp(-u)
        return u

    def at(self, w):
        u = self.u0 + self.L @ np.asarray(w, dtype=float)
        theta = self.theta.copy()
        for j, f in enumerate(self.free):
            theta[f] = self.back(j, u[j])
        return theta

    def deviance(self, w):
        self.count += 1
        theta = self.at(w)
        if self.support is not None and np.any(self.support(theta) < 0):
            return 1e8
        value = 2 * (float(self.nll(theta)) - self.nll0)
        return min(value, 1e8) if np.isfinite(value) else 1e8

    def value(self, w):
        try:
            value = float(self.of(self.at(w)))
        except (ValueError, ZeroDivisionError, OverflowError):
            return np.nan
        return value

    def whitening(self):
        """A factor whose image of the unit ball has a deviance near 1."""
        n = self.u0.size
        steps = np.eye(n)
        size = np.ones(n)
        for j in range(n):
            # (a step along each axis at which the deviance is near 1)
            s = 1.0
            for _ in range(60):
                d = max(
                    self.deviance(s * steps[j]), self.deviance(-s * steps[j])
                )
                if 0.3 < d < 3:
                    break
                s *= 0.5 if d >= 3 else 1.7
            size[j] = s
        H = np.empty((n, n))
        e = np.diag(size) * 0.3
        zero = self.deviance(np.zeros(n))
        for i in range(n):
            for j in range(i + 1):
                H[i, j] = H[j, i] = (
                    self.deviance(e[i] + e[j])
                    - self.deviance(e[i] - e[j])
                    - self.deviance(e[j] - e[i])
                    + self.deviance(-e[i] - e[j])
                ) / 4.0
        D = np.diag(1.0 / (0.3 * size))
        H = D @ H @ D / 2.0
        assert np.isfinite(zero)
        values, vectors = np.linalg.eigh((H + H.T) / 2)
        if not np.all(np.isfinite(values)) or values.max() <= 0:
            return np.diag(size)
        values = np.maximum(values, 1e-6 * values.max())
        return vectors @ np.diag(1.0 / np.sqrt(values))

    def crossing(self, d):
        """How far the region goes from the estimate along ``d``."""
        low, high = 0.0, np.sqrt(self.crit)
        while self.deviance(high * d) < self.crit:
            low, high = high, 1.6 * high
            if high > 1e4:
                return low, True
        r = brentq(lambda r: self.deviance(r * d) - self.crit, low, high)
        while self.deviance(r * d) > self.crit:
            r = low + (r - low) * (1 - 1e-9)
        return r, False

    def slope(self, f, w, h=1e-4):
        out = np.empty(w.size)
        for j in range(w.size):
            e = np.zeros(w.size)
            e[j] = h
            out[j] = (f(w + e) - f(w - e)) / (2 * h)
        return out if np.all(np.isfinite(out)) else np.zeros(w.size)

    def inside(self, w):
        """``w``, or where the line to it from the estimate leaves."""
        if self.deviance(w) <= self.crit * (1 + 1e-9):
            return w
        low, high = 0.0, 1.0
        for _ in range(50):
            mid = (low + high) / 2
            if self.deviance(mid * w) <= self.crit:
                low = mid
            else:
                high = mid
        return low * w

    def furthest(self, way):
        """``(value, w, open)``: the furthest point found of the region on the
        side ``way`` of the function."""
        n = self.u0.size
        rng = np.random.default_rng(5)
        rays = [s * e for e in np.eye(n) for s in (1.0, -1.0)]
        rays += [v / np.linalg.norm(v) for v in rng.normal(size=(12 * n, n))]
        g = self.slope(self.value, np.zeros(n))
        if np.any(g):
            rays.insert(0, way * g / np.linalg.norm(g))
        if n == 1:
            rays = rays[:3]
        ends, unended = [], False
        for d in rays:
            r, far = self.crossing(d)
            v = self.value(r * d)
            if v == way * np.inf:
                return v, r * d, far
            if np.isfinite(v):
                ends.append((way * v, tuple(r * d)))
                unended |= far and way * v > way * self.value(0 * d)
        if not ends:
            # (the function is at one end of its range all over the region)
            return self.value(np.zeros(n)), np.zeros(n), False
        ends.sort(reverse=True)
        best, w = ends[0][0], np.array(ends[0][1])
        if n == 1:
            return way * best, w, unended
        size = max(abs(best - way * self.value(np.zeros(n))), 1e-9)

        def climb(start):
            def f(w):
                v = way * self.value(w)
                return -v / size if np.isfinite(v) else 1e6

            def room(w):
                return (self.crit - self.deviance(w)) / self.crit

            found = minimize(
                f,
                start,
                jac=lambda w: self.slope(f, w),
                constraints={
                    "type": "ineq",
                    "fun": room,
                    "jac": lambda w: self.slope(room, w),
                },
                method="SLSQP",
                options={"maxiter": 60, "ftol": 1e-10},
            )
            if not np.all(np.isfinite(found.x)):
                return -np.inf, start
            w = self.inside(found.x)
            v = way * self.value(w)
            return (v, w) if np.isfinite(v) else (-np.inf, start)

        for _, start in ends[:6]:
            v, there = climb(np.array(start))
            if v > best:
                best, w = v, there
        self.outside = 0.0
        for turn in range(12):
            before = best
            starts = [w, w + 0.1 * rng.normal(size=n), 1.2 * w]
            for start in starts:
                v, there = climb(start)
                if v > best:
                    best, w = v, there
            v, there = self.past(way, best + 1e-3 * size, w)
            if v > best:
                best, w = v, there
            if best - before < 1e-7 * size:
                v, there, unended = self.march(way, best, w, size, unended)
                if way * v == np.inf:
                    return v, there, unended
                if way * v - best < 1e-7 * size:
                    break
                best, w = way * v, there  # (and on from the point found)
        return way * best, w, unended

    def march(self, way, best, w, size, unended):
        """On from the furthest point found, the function held past ever
        further levels and the lowest deviance followed there: whether it
        comes back into the region, or never leaves it. ``outside`` keeps the
        highest deviance on the way to a further point, as a multiple of the
        critical value: above 1, that point is in another piece."""
        step, level, there, highest = 1e-2 * size, best, w, 0.0
        last = np.inf
        for turn in range(45):
            level, step = level + step, 1.5 * step
            found, d = self.lowest(way, level, there)
            if found is None:
                break
            v = way * self.value(found)
            if v == np.inf and d < self.crit:
                return way * np.inf, found, True
            highest = max(highest, d / self.crit)
            if d < self.crit:
                self.outside = max(self.outside, highest)
                if v > best:
                    best, w = v, found
            elif d > 3 * self.crit and d > last:
                break
            there, last = found, d
        else:
            unended = unended or last < self.crit
        return way * best, w, unended

    def lowest(self, way, level, w):
        """The lowest deviance of the points whose function is at ``level`` or
        past it, from ``w`` on: ``(point, deviance)``."""
        size = max(abs(level), 1e-9)

        def beyond(w):
            v = way * self.value(w)
            if v == np.inf:
                return 1.0
            return (v - level) / size if np.isfinite(v) else -1e6

        g = self.slope(lambda w: way * self.value(w), w)
        starts = [w]
        if np.any(g):
            short = level - way * self.value(w)
            if np.isfinite(short):
                starts.append(w + short * g / (g @ g))
        out, least = None, np.inf
        for start in starts:
            found = minimize(
                lambda w: self.deviance(w) / self.crit,
                start,
                jac=lambda w: self.slope(self.deviance, w) / self.crit,
                constraints={
                    "type": "ineq",
                    "fun": beyond,
                    "jac": lambda w: self.slope(beyond, w),
                },
                method="SLSQP",
                options={"maxiter": 80, "ftol": 1e-12},
            )
            if np.all(np.isfinite(found.x)) and beyond(found.x) > -1e-9:
                d = self.deviance(found.x)
                if d < least:
                    out, least = found.x, d
        return out, least

    def past(self, way, level, w):
        """A point of the region whose function is past ``level``, if the
        lowest deviance there is inside it."""
        size = max(abs(level), 1e-9)

        def beyond(w):
            v = way * self.value(w)
            return (v - level) / size if np.isfinite(v) else -1e6

        found = minimize(
            lambda w: self.deviance(w) / self.crit,
            w,
            jac=lambda w: self.slope(self.deviance, w) / self.crit,
            constraints={
                "type": "ineq",
                "fun": beyond,
                "jac": lambda w: self.slope(beyond, w),
            },
            method="SLSQP",
            options={"maxiter": 60, "ftol": 1e-12},
        )
        if not np.all(np.isfinite(found.x)):
            return -np.inf, w
        there = self.inside(found.x)
        v = way * self.value(there)
        return (v, there) if np.isfinite(v) else (-np.inf, w)


def function(model, asked):
    """The searched region's pieces for a question: the region object of the
    package (its likelihood and estimate alone are read), the function in a
    coordinate without ends, and the way back from it."""
    from surpyval.univariate.regression import _likelihood_ratio as lr

    method, args, _, _ = asked
    names = list(model.parameter_names)
    if not hasattr(model, "_lr_searches"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if hasattr(model, "_lr_region"):
                region = model._lr_region()
            else:
                from surpyval.univariate.regression.proportional_hazards import (  # noqa: E501
                    _coefficient_bounds as cox,
                )

                region = cox.partial_likelihood_region(model)
        i = region.names.index(args[0])
        return region, lambda th: th[i], float
    coefficient = method == "param_cb"
    baseline = coefficient and names.index(args[0]) < model.k_dist
    region = lr.lr_search(model, reported=baseline)
    if coefficient:
        i = names.index(args[0])
        low, high = model._parameter_bounds()[i]
        if low is not None and high is not None:
            return (
                region,
                lambda th: np.log((th[i] - low) / (high - th[i])),
                lambda u: low + (high - low) / (1 + np.exp(-u)),
            )
        if low is not None:
            return (
                region,
                lambda th: np.log(th[i] - low),
                lambda u: low + np.exp(u),
            )
        return region, lambda th: th[i], float
    row = args[-1]
    row = np.asarray(
        model._centred(model._prepare_Z(row), region.center), dtype=float
    )
    row = np.atleast_2d(row)

    def H(t, theta):
        h = model.model.Hf(np.array([t]), row, *theta)
        return float(np.ravel(np.asarray(h, dtype=float))[0])

    additive = model._is_additive()
    if method == "cb":
        if additive:
            return region, lambda th: -H(args[0], th), lambda v: np.exp(v)
        return (
            region,
            lambda th: -np.log(H(args[0], th)),
            lambda v: np.exp(-np.exp(-v)),
        )
    if method == "quantile_cb":
        level = -np.log1p(-args[0])
        whole = not np.isfinite(model.distribution.support[0])
        start = float(np.median(np.ravel(model.data.x)))
        unit = float(np.std(np.ravel(model.data.x))) + 1e-9

        def t_of(y):
            return start + unit * y if whole else np.exp(y)

        y0 = 0.0 if whole else np.log(max(start, 1e-3 * unit))

        def quantile(theta):
            f = lambda y: H(t_of(y), theta) - level  # noqa: E731
            low, high, step = y0 - 1.0, y0 + 1.0, 1.0
            while not f(low) < 0:
                step *= 2
                low -= step
                if step > 600:
                    return -np.inf
            step = 1.0
            while not f(high) >= 0:
                step *= 2
                high += step
                if step > 600:
                    return np.inf
            return brentq(f, low, high, xtol=1e-13, rtol=1e-14)

        return region, quantile, t_of
    whole = not np.isfinite(model.distribution.support[0])

    def mean(theta):
        m = float(np.ravel(model._mean_at(row, theta))[0])
        return m if whole else np.log(m)

    return region, mean, (float if whole else np.exp)


def right(sp, path, part, of):
    with open(path, "w") as f:
        for name, label, model, asked in every(sp, part, of):
            method, args, alpha, side = asked
            level = alpha if side == "two-sided" else 2 * alpha
            crit = float(chi2.ppf(1 - level, 1))
            out = {"case": name, "label": label}
            begun = time.perf_counter()
            signal.alarm(LIMIT)
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                try:
                    search, of_theta, back = function(model, asked)
                    region = Region(
                        search.neg_ll,
                        search.params,
                        search._bounds,
                        search._held_idx,
                        of_theta,
                        crit,
                        search._lr_support(),
                    )
                    ways = {"lower": (-1,), "upper": (1,)}.get(side, (-1, 1))
                    zero = np.zeros(region.u0.size)
                    out["estimate"] = float(back(region.value(zero)))
                    out["ends"], out["open"], out["theta"] = [], [], []
                    for way in ways:
                        v, w, unended = region.furthest(way)
                        out["ends"].append(float(back(v)))
                        out["open"].append(bool(unended))
                        out["theta"].append(region.at(w).tolist())
                        out.setdefault("outside", []).append(
                            float(getattr(region, "outside", 0.0))
                        )
                        out.setdefault("deviance", []).append(
                            region.deviance(w) / crit
                        )
                    out["held"] = sorted(search._held_idx)
                    out["count"] = region.count
                except fits.TooLong:
                    out["error"] = "too long"
                except Exception as e:
                    out["error"] = f"{type(e).__name__}: {e}"[:300]
                finally:
                    signal.alarm(0)
            out["seconds"] = time.perf_counter() - begun
            f.write(json.dumps(out) + "\n")
            f.flush()


def read(folder):
    found = {}
    one = os.path.isfile(folder)
    for name in [folder] if one else sorted(os.listdir(folder)):
        for line in open(name if one else os.path.join(folder, name)):
            r = json.loads(line)
            found[r["case"]] = r
    return found


def table(right_dir, *asked_dirs):
    """Each end's distance from the right one, as a share of the right end's
    distance from the estimate: below 0 is short of it."""
    truth, runs = read(right_dir), [read(d) for d in asked_dirs]
    for case, r in truth.items():
        print(f"\n{case} [{r['label']}]")
        print(f"  right   {r.get('ends')} open {r.get('open')}", end="")
        print(f" from {r.get('estimate')} {r.get('error', '')}", end="")
        print(f" past {[round(v, 2) for v in r.get('outside', [])]}")
        for run in runs:
            a = run.get(case)
            if a is None:
                continue
            off = []
            if "ends" in a and "ends" in r:
                for got, end in zip(a["ends"], r["ends"]):
                    span = abs(end - r["estimate"])
                    way = np.sign(end - r["estimate"])
                    off.append(f"{way * (got - end) / span:+.2g}")
            print(
                f"  {a['asked'][0]} {a['asked'][2:]} {a.get('ends')} "
                f"{a.get('error', '')} off {off} {a['seconds']:.2f} s "
                f"{a['count']['nll']}+{a['count']['grad']} calls "
                f"said {[w[:110] for w in a['warned']]}"
            )


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(*sys.argv[2:])
    else:
        import surpyval

        warnings.simplefilter("ignore")
        signal.signal(signal.SIGALRM, fits.stop)
        doing = {"ask": ask, "right": right}[sys.argv[1]]
        doing(surpyval, sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
