"""Two versions of SurPyval on the same random data: the non-parametric side.

    PYTHONPATH=<checkout> python nonparametric.py run OUT.jsonl
        [--group G ...] [--seeds 0:40] [--part K/N] [--limit 60]
    python nonparametric.py compare OLD.jsonl NEW.jsonl [--show 3] [--all]

``run`` fits every case to each seed's data with whichever SurPyval is on the
path, asks each model for all that it can say (estimates, variances, bounds of
every kind, tests), and writes a line a fit: for each question the numbers or
the refusal, and the warnings it came with. It goes on where OUT ends. The
data are drawn by numpy alone, so that both versions get the same.

``compare`` counts the answers that are the same, and those that differ in a
way that the changelog of 0.37 tells of (``TOLD``: each rule names the entry
and the answers that it may touch), or that has been looked at and judged
(``JUDGED``: the reasons are in README.md). All else is listed, in groups of the same
case, question and kind of difference.
"""

import argparse
import json
import os
import re
import signal
import time
import warnings
import zlib

for _name in ("OMP", "OPENBLAS", "MKL"):
    os.environ.setdefault(f"{_name}_NUM_THREADS", "1")

import numpy as np

CASES = {}  # name -> (group, data and fit, questions)


def case(group, name, make, ask):
    CASES[name] = (group, make, ask)


# -- the data -----------------------------------------------------------------
class Draw:
    """The numbers of one seed: few units, some or an ordinary number, a unit
    of time, ties or none, and how many are still running."""

    def __init__(self, name, seed):
        self.rng = np.random.default_rng([37, zlib.crc32(name.encode()), seed])
        few = [(2, 7), (6, 14), (15, 40), (40, 90)][seed % 4]
        self.size = int(self.rng.integers(*few))
        self.unit = float(self.rng.choice([1.0, 1.0, 1e-3, 1e4]))
        self.ties = bool(self.rng.random() < 0.6)
        self.off = float(self.rng.choice([0.0, 0.2, 0.5, 0.8]))
        self.shape = float(self.rng.choice([0.7, 1.5, 3.0]))

    def round(self, t):
        t = np.asarray(t, dtype=float)
        return np.maximum(np.round(t) if self.ties else np.round(t, 3), 0.0)

    def lives(self, size=None):
        size = self.size if size is None else size
        return self.round(10 * self.rng.weibull(self.shape, size) + 0.5)

    def observed(self, life):
        """The ages and codes, some units withdrawn early."""
        stop = self.round(self.rng.uniform(0, 2 * np.median(life), life.size))
        gone = (self.rng.random(life.size) < self.off) & (stop < life)
        return np.where(gone, stop, life), gone.astype(int)

    def entry(self, x):
        """Entries at some ages before ``x``: none, some, or a late start."""
        part = self.rng.random(x.size) < 0.6
        return np.where(part, self.round(x * self.rng.random(x.size)), 0.0)

    def weights(self):
        w = self.rng.exponential(1.0, self.size).round(2) + 0.05
        return w * float(self.rng.choice([1.0, 10.0]))


def exact_rows(d, *extras):
    x, c = d.observed(d.lives())
    out = {"x": x * d.unit, "c": c}
    if "n" in extras:
        out["n"] = d.rng.integers(1, 4, d.size)
    if "w" in extras:
        out["w"] = d.weights()
    if "tl" in extras:
        low = np.minimum(d.entry(x), x - (0.5 if d.ties else 1e-3))
        out["tl"] = np.maximum(low, 0.0) * d.unit
    d.data = out
    return out


def every_row(d, *extras):
    """Failures at an age, found failed, failed in a range, still running,
    and windows."""
    life = d.lives()
    step = float(d.rng.choice([1.0, 2.0, 5.0]))
    low = np.floor(life / step) * step
    x, c = np.column_stack([low, low + step]), np.full(d.size, 2)
    kind = d.rng.random(d.size)
    seen = kind < float(d.rng.choice([0.0, 0.3, 0.7]))
    x[seen], c[seen] = life[seen, None], 0
    found = ~seen & ((low == 0) | (kind > 0.85))
    x[found, 0], c[found] = x[found, 1], -1
    gone = d.rng.random(d.size) < 0.6 * d.off
    x[gone] = d.round(life[gone] * d.rng.random(gone.sum()))[:, None]
    c[gone] = 1
    out = {"x": x * d.unit, "c": c}
    if "n" in extras:
        out["n"] = d.rng.integers(1, 3, d.size)
    lowest = np.where(c == -1, 0.0, x[:, 0])
    if "tl" in extras:
        part = d.rng.random(d.size) < 0.6
        tl = np.where(part, np.floor(lowest * d.rng.random(d.size)), 0.0)
        out["tl"] = tl * d.unit
    if "tr" in extras:
        part = d.rng.random(d.size) < 0.6
        tr = np.ceil(x[:, 1] * (1 + d.rng.random(d.size))) + 1
        out["tr"] = np.where(part, tr, np.inf) * d.unit
    d.data = out
    return out


def causes(d, *extras):
    k = int(d.rng.integers(2, 4))
    each = np.column_stack([d.lives() * (1 + 0.5 * j) for j in range(k)])
    x, c = d.observed(d.round(each.min(axis=1)))
    e = np.array(list("abc"), dtype=object)[each.argmin(axis=1)]
    out = {"x": x * d.unit, "e": np.where(c == 1, None, e), "c": c}
    if "n" in extras:
        out["n"] = d.rng.integers(1, 4, d.size)
    if "w" in extras:
        out["w"] = d.weights()
    if "tl" in extras:
        low = np.minimum(d.entry(x), x - (0.5 if d.ties else 1e-3))
        out["tl"] = np.maximum(low, 0.0) * d.unit
    if "range" in extras:
        wide = (c == 0) & (d.rng.random(d.size) < 0.6)
        floor = np.floor(x)
        both = np.column_stack([floor, floor + 1])
        out["x"] = np.where(wide[:, None], both, x[:, None]) * d.unit
        out["c"] = np.where(wide, 2, c)
    d.data = out
    return out


def covariates(d, size=None):
    size = d.size if size is None else size
    two = d.rng.integers(0, 2, size).astype(float)
    return np.column_stack([two, d.rng.normal(size=size).round(2)])[
        :, : int(d.rng.integers(1, 3))
    ]


# -- the questions ------------------------------------------------------------
def ages(model, d, x):
    """Some ages: before the first, at some of them, between, and past."""
    seen = np.unique(np.asarray(x, dtype=float)[np.isfinite(x)])
    some = seen[np.linspace(0, seen.size - 1, 6).astype(int)]
    return np.r_[0.0, some, 0.5 * (some[:-1] + some[1:]), 1.2 * seen[-1]]


def of_a_curve(d, x, bootstrap=True):
    """The questions to a non-parametric curve."""
    t, top = ages(None, d, x), float(np.nanmax(x[np.isfinite(x)]))
    tau = 0.7 * top
    ask = {k: (lambda m, k=k: getattr(m, k)) for k in ("x", "r", "d", "R")}
    ask["greenwood"] = lambda m: m.greenwood
    for on in ("sf", "ff", "Hf", "hf", "df"):
        ask[on] = lambda m, on=on: getattr(m, on)(t)
    ask["sf linear"] = lambda m: m.sf(t, interp="linear")
    for scale in ("log-log", "plain", "log", "logit", "arcsine", "peto"):
        ask["cb " + scale] = lambda m, s=scale: m.cb(t, bound_type=s)
    ask["cb rothman"] = lambda m: m.cb(t, bound_type="rothman")
    ask["cb Hf"] = lambda m: m.cb(t, on="Hf")
    ask["cb lower"] = lambda m: m.cb(t, bound="lower", alpha_ci=0.1)
    ask["cb t"] = lambda m: m.cb(t, dist="t")
    ask["cb linear"] = lambda m: m.cb(t, interp="linear")
    ask["cb lr"] = lambda m: m.cb(t, method="lr")
    ask["qf"] = lambda m: m.qf([0.1, 0.5, 0.9])
    ask["quantile_cb"] = lambda m: m.quantile_cb([0.1, 0.5, 0.9])
    ask["quantile_cb lr"] = lambda m: m.quantile_cb([0.1, 0.5], method="lr")
    ask["median_cb"] = lambda m: m.median_cb()
    ask["mean"] = lambda m: m.mean()
    ask["mean_cb"] = lambda m: m.mean_cb()
    ask["mean_cb lr"] = lambda m: m.mean_cb(tau, method="lr")
    ask["rmst"] = lambda m: m.rmst(tau)
    ask["mrl"] = lambda m: m.mrl(0.4 * top)
    ask["cs"] = lambda m: m.cs(0.2 * top, 0.3 * top)
    ask["cs_cb"] = lambda m: m.cs_cb(0.2 * top, 0.3 * top)
    ask["smoothed_hf"] = lambda m: m.smoothed_hf(t[1:4], bandwidth=0.3 * top)
    if bootstrap:
        many = {"method": "bootstrap", "n_boot": 40, "random_state": 1}
        ask["cb bootstrap"] = lambda m: m.cb(t, **many)
        ask["quantile_cb bootstrap"] = lambda m: m.quantile_cb(0.5, **many)
        ask["mean_cb bootstrap"] = lambda m: m.mean_cb(tau, **many)
    ask["saved"] = lambda m: type(m).from_dict(m.to_dict()).cb(t)
    return ask


def of_causes(d, x):
    t, top = ages(None, d, x), float(np.nanmax(x))
    ask = {}
    for k in ("x", "r", "d", "d_e"):
        ask[k] = lambda m, k=k: getattr(m, k)
    for on in ("sf", "ff", "Hf", "hf", "df"):
        ask[on] = lambda m, on=on: getattr(m, on)(t)
    for e in "abc":
        ask["cif " + e] = lambda m, e=e: m.cif(t, e)
        ask["iif " + e] = lambda m, e=e: m.iif(t, e)
        ask["sf " + e] = lambda m, e=e: m.sf(t, e)
        ask["cb " + e] = lambda m, e=e: m.cb(t, e)
        ask["rmtl " + e] = lambda m, e=e: m.rmtl(e, 0.7 * top)
    ask["cb plain"] = lambda m: m.cb(t, "a", bound_type="plain")
    ask["cb upper"] = lambda m: m.cb(t, "a", bound="upper")
    ask["cb sf"] = lambda m: m.cb(t, on="sf")
    ask["cb Hf"] = lambda m: m.cb(t, on="Hf")
    ask["cb lr"] = lambda m: m.cb(t, "a", method="lr")
    many = {"method": "bootstrap", "n_boot": 40, "random_state": 1}
    ask["cb bootstrap"] = lambda m: m.cb(t, "a", **many)
    ask["saved"] = lambda m: type(m).from_dict(m.to_dict()).cb(t, "a")
    return ask


def of_cox(d, x, Z, cluster=None, stratum=None, bootstrap=False):
    t, top = ages(None, d, x), float(np.nanmax(x))
    row = np.zeros((1, Z.shape[1])) + 0.5
    rows = np.repeat(row, t.size, axis=0)
    s = {} if stratum is None else {"stratum": stratum}
    ask = {"params": lambda m: m.params, "neg_ll": lambda m: m.neg_ll()}
    ask["maximum"] = lambda m: [str(m.maximum)]
    ask["standard_errors"] = lambda m: m.standard_errors()
    ask["covariance"] = lambda m: m.covariance()
    ask["p_values"] = lambda m: m.p_values
    ask["likelihood_ratio_test"] = lambda m: m.likelihood_ratio_test()
    ask["robust"] = lambda m: m.robust_covariance()
    if cluster is not None:
        ask["robust cluster"] = lambda m: m.robust_covariance(cluster)
    ask["concordance"] = lambda m: m.concordance()
    for on in ("sf", "ff", "Hf", "hf", "df"):
        ask[on] = lambda m, on=on: getattr(m, on)(t, rows, **s)
    ask["qf"] = lambda m: m.qf([0.2, 0.5], np.repeat(row, 2, axis=0), **s)
    ask["cb"] = lambda m: m.cb(t, rows, **s)
    ask["cb plain"] = lambda m: m.cb(t, rows, bound_type="plain", **s)
    ask["cb Hf"] = lambda m: m.cb(t, rows, on="Hf", bound="upper", **s)
    ask["quantile_cb"] = lambda m: m.quantile_cb(0.5, row, **s)
    ask["rmst"] = lambda m: m.rmst(0.7 * top, row, **s)
    ask["param_cb"] = lambda m: m.param_cb("coef_0")
    ask["param_cb lr"] = lambda m: m.param_cb("coef_0", method="lr")
    for kind in ("martingale", "deviance", "schoenfeld", "score", "dfbeta"):
        ask[kind] = lambda m, k=kind: m.compute_residuals(k)
    ask["scaled_schoenfeld"] = lambda m: m.compute_residuals(
        "scaled_schoenfeld"
    )
    if bootstrap:
        many = {"method": "bootstrap", "n_boot": 40, "random_state": 1}
        ask["cb bootstrap"] = lambda m: m.cb(t, rows, **many, **s)
        ask["param_cb bootstrap"] = lambda m: m.param_cb("coef_0", **many)
    ask["saved"] = lambda m: type(m).from_dict(m.to_dict()).sf(t, rows, **s)
    return ask


# -- the cases ----------------------------------------------------------------
def sp():
    import surpyval

    return surpyval


for _model in ("KaplanMeier", "NelsonAalen", "FlemingHarrington"):
    for _extra in ((), ("n",), ("tl",), ("w",), ("n", "tl"), ("w", "tl")):

        def _make(d, model=_model, extra=_extra):
            data = exact_rows(d, *extra)
            fit = lambda: getattr(sp(), model).fit(**data)  # noqa: E731
            return fit, of_a_curve(d, data["x"])

        case("curve", " ".join((_model, *_extra)), _make, None)

for _how in ("Kaplan-Meier", "Nelson-Aalen", "Fleming-Harrington"):
    for _extra in ((), ("n",), ("tl",), ("tr",), ("n", "tl", "tr")):

        def _make(d, how=_how, extra=_extra):
            data = every_row(d, *extra)

            def fit():
                return sp().Turnbull.fit(**data, turnbull_estimator=how)

            return fit, of_a_curve(d, data["x"], bootstrap=d.size < 14)

        case("turnbull", " ".join(("Turnbull", _how, *_extra)), _make, None)

for _how in ("Nelson-Aalen", "Kaplan-Meier"):
    for _extra in ((), ("n",), ("tl",), ("w",), ("w", "tl"), ("range",)):

        def _make(d, how=_how, extra=_extra):
            data = causes(d, *extra)

            def fit():
                return sp().CompetingRisks.fit(**data, how=how)

            return fit, of_causes(d, data["x"])

        case(
            "causes", " ".join(("CompetingRisks", _how, *_extra)), _make, None
        )

_TIES = ("efron", "breslow", "exact", "kalbfleisch-prentice")
_WITH = ((), ("n",), ("tl",), ("w",), ("strata",), ("tl", "strata"))
for _tie in _TIES:
    for _extra in _WITH:

        def _make(d, tie=_tie, extra=_extra):
            data = exact_rows(d, *(e for e in extra if e != "strata"))
            Z = covariates(d)
            s = None
            if "strata" in extra:
                data["strata"] = d.rng.integers(0, 2, d.size)
                s = 0
            cluster = d.rng.integers(0, max(d.size // 3, 2), d.size)
            ask = of_cox(d, data["x"], Z, cluster, s, tie == "efron")

            def fit():
                return sp().CoxPH.fit(Z=Z, tie_method=tie, **data)

            return fit, ask

        case("cox", " ".join(("CoxPH", _tie, *_extra)), _make, None)


def _pieces(d, weighted):
    """Units whose covariate changes at a few ages."""
    x, c = d.observed(np.maximum(d.lives(), 1.0))
    x = np.maximum(x, 0.5)
    rows = []
    for i in range(d.size):
        cuts = np.sort(d.rng.uniform(0, x[i], int(d.rng.integers(0, 3))))
        edge = np.r_[0.0, np.unique(cuts.round(2)), x[i]]
        edge = np.unique(edge[edge <= x[i]])
        w = float(d.rng.exponential() + 0.1)
        for lo, hi in zip(edge[:-1], edge[1:]):
            last = hi == x[i]
            rows.append((i, lo, hi, c[i] if last else 1, w))
    i, xl, xr, c, w = np.array(rows).T
    out = {"i": i.astype(int), "xl": xl * d.unit, "xr": xr * d.unit}
    out |= {"c": c.astype(int), "Z": covariates(d, len(rows))}
    d.data = out
    return out | ({"w": w} if weighted else {})


for _tie in ("efron", "breslow", "kalbfleisch-prentice"):
    for _weighted in (False, True):

        def _make(d, tie=_tie, weighted=_weighted):
            data = _pieces(d, weighted)
            ask = of_cox(d, data["xr"], data["Z"])
            top = float(data["xr"].max())
            path = np.zeros((2, data["Z"].shape[1]))
            path[1] = 1.0
            ask["sf_tvc"] = lambda m: m.sf_tvc(
                [0.3 * top, 0.7 * top], path, xl=[0.0, 0.5 * top]
            )

            def fit():
                return sp().CoxPH.fit_tvc(tie_method=tie, **data)

            return fit, ask

        name = ("CoxPH tvc", _tie) + (("w",) if _weighted else ())
        case("cox", " ".join(name), _make, None)

_LAWS = ("Weibull", "Exponential", "Normal", "LogNormal", "Gumbel", "Logistic")
_LAWS += ("LogLogistic", "GumbelLEV", "Rayleigh")
_POINTS = ("Nelson-Aalen", "Kaplan-Meier", "Fleming-Harrington", "Blom")
_POINTS += ("Median", "ECDF", "Mean", "Filliben", "Turnbull")


def _of_a_plot(d, x, points):
    t = ages(None, d, x)
    return {
        "params": lambda m: m.params,
        "gamma": lambda m: m.gamma,
        "sf": lambda m: m.sf(t),
        "plot": lambda m: {
            k: v
            for k, v in m.get_plot_data(heuristic=points).items()
            if k in ("x_", "F", "x_model", "cdf")
        },
    }


for _points in _POINTS:
    for _kind in ("", "n", "tl", "on y", "on x", "offset", "zeros kept"):

        def _make(d, points=_points, kind=_kind):
            law = _LAWS[int(d.rng.integers(len(_LAWS)))]
            if points == "Turnbull":
                data = every_row(d, "n")
            else:
                data = exact_rows(d, *(k for k in (kind,) if k in ("n", "tl")))
            more = {"on x": {"rr": "x"}, "zeros kept": {"on_d_is_0": True}}
            more = more.get(kind, {})
            if kind == "offset":
                law, more = "Weibull", {"offset": True}

            def fit():
                family = getattr(sp(), law)
                return family.fit(**data, how="MPP", heuristic=points, **more)

            return fit, _of_a_plot(d, data["x"], points)

        case("plot", f"MPP {_points} {_kind}".strip(), _make, None)


def _two_groups(d, *extras):
    data = exact_rows(d, *extras)
    data["Z"] = np.arange(d.size) % int(d.rng.integers(2, 4))
    return data


def _numbers(result):
    """The numbers of a result that is not a dictionary."""
    out = {}
    for k in dir(result):
        if k.startswith("_"):
            continue
        v = getattr(result, k)
        if isinstance(v, (int, float, np.ndarray, np.number)):
            out[k] = v
    return out


for _extra in ((), ("n",), ("tl",), ("w",)):

    def _make(d, extra=_extra):
        data = _two_groups(d, *extra)
        s = sp()
        top = float(data["x"].max())
        one = data["Z"] == 0
        rest = {k: v for k, v in data.items() if k != "Z"}

        def two(f, *args):
            pair = (
                s.KaplanMeier.fit(**{k: v[g] for k, v in rest.items()})
                for g in (one, ~one)
            )
            return f(*pair, *args)

        few = {"random_state": 1, "n_permutations": 199}
        perm = {k: v for k, v in data.items() if k in ("x", "Z", "c")}
        ask = {
            "logrank": lambda m: _numbers(s.logrank(**data)),
            "peto": lambda m: _numbers(
                s.logrank(**data, weighting="peto-peto")
            ),
            "fh": lambda m: _numbers(
                s.logrank(**data, weighting="fleming-harrington", rho=1)
            ),
            "trend": lambda m: _numbers(s.trend_logrank(**data)),
            "maxcombo": lambda m: _numbers(s.maxcombo_logrank(**data)),
            "pairwise": lambda m: _numbers(s.pairwise_logrank(**data)),
            "permutation": lambda m: _numbers(
                s.permutation_logrank(**perm, **few)
            ),
            "sf_diff": lambda m: two(s.sf_diff, 0.4 * top),
            "rmst_diff": lambda m: two(s.rmst_diff, 0.5 * top),
        }
        return (lambda: None), ask

    case("tests", " ".join(("tests", *_extra)), _make, None)

for _extra in ((), ("n",), ("w",), ("tl",)):

    def _make(d, extra=_extra):
        data = causes(d, *extra)
        s, g = sp(), np.arange(d.size) % 2
        Z = covariates(d)
        ask = {
            "gray": lambda m: _numbers(s.gray_test(group=g, event="a", **data))
        }
        kept = {}

        def fine(m):
            if "m" not in kept:
                kept["m"] = s.FineGray.fit(Z=Z, event="a", **data)
            return kept["m"]

        t = ages(None, d, data["x"])
        rows = np.repeat(np.zeros((1, Z.shape[1])) + 0.5, t.size, axis=0)
        ask["fine params"] = lambda m: fine(m).params
        ask["fine se"] = lambda m: fine(m).standard_errors()
        ask["fine cif"] = lambda m: fine(m).cif(t, rows)
        ask["fine cb"] = lambda m: fine(m).cb(t, rows)
        return (lambda: None), ask

    case("tests", " ".join(("Gray and Fine-Gray", *_extra)), _make, None)


# -- the run ------------------------------------------------------------------
class Late(Exception):
    pass


def _late(*_):
    raise Late("over the limit of time")


def plain(v):
    """What an answer is, in json: its numbers, by name where it has them."""
    if isinstance(v, dict) or hasattr(v, "to_dict") and hasattr(v, "columns"):
        v = v if isinstance(v, dict) else v.to_dict("list")
        return {str(k): plain(w) for k, w in v.items()}
    if v is None or isinstance(v, (str, bool)):
        return v
    a = np.asarray(v)
    if a.dtype.kind in "OUS":
        return [plain(w) if not np.isscalar(w) else str(w) for w in a.ravel()]
    a = np.asarray(a, dtype=float)
    return [repr(float(w)) for w in a.ravel()]


def pieces(low, high, w_low, w_high):
    """The innermost intervals: a left end of a row next to a right end.
    An end is its age and whether it is before it, at it or after it."""
    lefts = [(v, 0, -1) if v == h else (v, 1, -1) for v, h in zip(low, high)]
    rights = [(h, 0, 1) for h in high]
    lefts += [(v, 1, -1) for v in w_high if np.isfinite(v)]
    rights += [(v, 0, 1) for v in w_low if v > 0]
    ends = sorted(set(lefts) | set(rights))
    return [
        (u, v) for u, v in zip(ends[:-1], ends[1:]) if u[2] == -1 and v[2] == 1
    ]


def facts(data):
    """What the sample holds that the changelog speaks of: a row that says
    nothing of the life (a unit still running at 0, a range as wide as its
    window), one that says nothing beside the others (its range holds every
    age that its window holds and at which the others can have failed), a unit
    still running with an end to its window, and units withdrawn beside
    ranges."""
    x = np.asarray(data["x"] if "x" in data else data["xr"], dtype=float)
    low, high = (x, x) if x.ndim == 1 else (x[:, 0], x[:, 1])
    c = np.asarray(data["c"])
    tl = np.broadcast_to(np.asarray(data.get("tl", 0.0), float), low.shape)
    tr = np.broadcast_to(np.asarray(data.get("tr", np.inf), float), low.shape)
    tl, runs, found = np.maximum(tl, 0.0), c == 1, c == -1
    low = np.maximum(np.where(found, 0.0, low), tl)
    high = np.where(runs, tr, high)
    held = pieces(low, high, tl, tr)

    def holds(lo, hi, piece):
        (left, after, _), (right, _, _) = piece
        first = left >= lo if after or lo < hi else left == lo
        return first and right <= hi and not (left == lo < hi and not after)

    wide = (low <= tl) & (high >= tr) & (c != 0)
    silent = [
        k != 0 and all(holds(u, v, p) == holds(a, b, p) for p in held)
        for u, v, a, b, k in zip(low, high, tl, tr, c)
    ]
    out = []
    if wide.any():
        out.append("says nothing")
    elif any(silent):
        out.append("says nothing beside the others")
    if np.any(runs & np.isfinite(tr)):
        out.append("running in a window")
    if np.any(runs) and np.any((c == 2) | found):
        out.append("withdrawn beside ranges")
    return out


def heard(f, limit):
    # (a bound by the bootstrap where nothing else is, with no seed given)
    np.random.seed(1)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        signal.setitimer(signal.ITIMER_REAL, limit)
        try:
            out = plain(f())
        except Late:
            out = {"late": True}
        except Exception as e:
            out = {"raises": type(e).__name__, "text": str(e)[:600]}
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    texts = sorted({f"{w.category.__name__}: {w.message}"[:600] for w in said})
    return out, texts


def run(args):
    signal.signal(signal.SIGALRM, _late)
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {tuple(json.loads(line)["key"]) for line in f}
    a, b = (int(v) for v in args.seeds.split(":"))
    k, n = (int(v) for v in args.part.split("/"))
    todo = [
        (name, seed)
        for name, (group, _, _) in CASES.items()
        if not args.group or group in args.group
        for seed in range(a, b)
    ][k::n]
    with open(args.out, "a") as f:
        for name, seed in todo:
            if (name, seed) in done:
                continue
            start = time.time()
            d = Draw(name, seed)
            fit, ask = CASES[name][1](d)
            box = {}

            def model():
                box["m"] = fit()

            found, said = heard(model, args.limit)
            line = {"key": [name, seed], "fit": found, "said": said}
            line["answers"] = {}
            if found is None:
                m = box["m"]
                for q, f_ in ask.items():
                    one = heard(lambda: f_(m), args.limit)
                    line["answers"][q] = one
            line["seconds"] = round(time.time() - start, 2)
            f.write(json.dumps(line) + "\n")
            f.flush()


# -- the comparison -----------------------------------------------------------
def numbers(v):
    if isinstance(v, list):
        return [w for u in v for w in numbers(u)]
    if isinstance(v, dict):
        return [w for k in sorted(v) for w in numbers(v[k])]
    try:
        return [float(v)]
    except (TypeError, ValueError):
        return []


def differ(old, new, rel):
    """How two answers differ, or ``None``."""
    raised = [isinstance(v, dict) and "raises" in v for v in (old, new)]
    late = [isinstance(v, dict) and "late" in v for v in (old, new)]
    if any(late):
        return (
            None if all(late) else "late in " + ("old" if late[0] else "new")
        )
    if all(raised):
        if old["raises"] != new["raises"]:
            return f"raises {new['raises']} for {old['raises']}"
        return None if old["text"] == new["text"] else "another refusal text"
    if raised[1]:
        return f"NOW RAISES {new['raises']}"
    if raised[0]:
        return f"no longer raises {old['raises']}"
    a, b = numbers(old), numbers(new)
    if isinstance(old, dict) and set(old) != set(new):
        return "other names in the answer"
    if len(a) != len(b):
        return "another number of numbers"
    if not a:
        return None if old == new else "another text"
    a, b = np.array(a), np.array(b)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    with np.errstate(all="ignore"):
        gap = np.where(same, 0.0, np.abs(a - b))
        size = np.maximum(np.abs(a), np.abs(b))
        off = np.where(same, 0.0, gap / np.maximum(size, 1e-300))
    # (what is 0 but for the rounding is 0)
    big = np.nanmax(np.where(np.isfinite(a), np.abs(a), 0.0))
    off = np.where(gap <= 1e-13 * max(big, 1e-300), 0.0, off)
    if np.any(np.isnan(a) != np.isnan(b)):
        return (
            "nan for a number"
            if np.any(np.isnan(b) & ~np.isnan(a))
            else ("a number for nan")
        )
    if np.any(np.isinf(a) != np.isinf(b)):
        return "infinite for finite, or the other way"
    worst = float(np.nanmax(off, initial=0.0))
    if worst <= rel:
        return None
    return "numbers off by 1e%d" % int(np.ceil(np.log10(worst)))


def where(was, now):
    """The numbers that differ, the first few with their places."""
    a, b = numbers(was), numbers(now)
    if len(a) != len(b) or not a:
        return str(was), str(now)
    far = [
        k
        for k, (u, v) in enumerate(zip(a, b))
        if not (u == v or (u != u and v != v))
        and not (
            np.isfinite(u - v) and abs(u - v) <= 1e-9 * max(abs(u), abs(v))
        )
    ][:6]
    return tuple(", ".join(f"[{k}] {v[k]:.6g}" for k in far) for v in (a, b))


def words(text):
    return re.sub(r"[-+]?\d[\d.e+-]*", "#", text)


_BOUNDS = r"cb|rmst|quantile|median|mean|saved|rmtl|diff"
_MOVED = r"off|nan|infinite|raises|number|names"
#: What the changelog of 0.37 tells of: its entry, the cases, the questions
#: and the kinds of difference that it may touch, and a fact that the sample
#: must have or a text that the new warning or refusal must (or None).
TOLD = [
    (
        "MPP with on_d_is_0 and failures at one age is refused (#2350)",
        r"^MPP.*zeros kept",
        r"fit",
        r"RAISES NoFiniteMaximumError",
        None,
        r"it needs failures at 2 or more distinct times",
    ),
    (
        "JUDGED: Hf is infinite where the survival is 0, not -log(1e-16)",
        r"^CompetingRisks.*range",
        r"^Hf$",
        r"infinite|for nan|warnings",
        None,
        None,
    ),
    (
        "JUDGED: a warning in other words",
        r"^Turnbull.*\bt[lr]\b",
        r"fit",
        r"warnings",
        None,
        r"No finite maximum: the Turnbull|did not reach a verified maximum",
    ),
    (
        "weights: bounds at late ages (#2509)",
        r"^(KaplanMeier|NelsonAalen|FlemingHarrington|CompetingRisks .*|tests)"
        r".*\bw\b",
        _BOUNDS + "|greenwood",
        _MOVED,
        None,
        None,
    ),
    (
        "weights: Kaplan-Meier is 0 where nobody is left (#2509)",
        r"^(KaplanMeier|CompetingRisks Kaplan-Meier|tests).*\bw\b",
        r".",
        _MOVED,
        None,
        None,
    ),
    (
        "CompetingRisks.df (#2514)",
        r"^CompetingRisks",
        r"^df$",
        _MOVED,
        None,
        None,
    ),
    (
        "weighted Cox: bounds of curves (#2508)",
        r"^CoxPH.*\bw\b",
        r"^(cb|quantile_cb)",
        _MOVED + "|warnings",
        None,
        None,
    ),
    (
        "a row that says nothing (#2447)",
        r"^(Turnbull|MPP)",
        r".",
        _MOVED + "|text|warnings",
        "says nothing",
        None,
    ),
    (
        "JUDGED: a row that says nothing beside the others (#2447)",
        r"^(Turnbull|MPP Turnbull)",
        r".",
        _MOVED + "|warnings",
        "says nothing beside the others",
        None,
    ),
    (
        "JUDGED: the same in a resample of the bootstrap (#2447)",
        r"^Turnbull",
        r"bootstrap",
        _MOVED + "|warnings",
        None,
        None,
    ),
    (
        "still running in a window: a failure (#2441)",
        r"^Turnbull",
        r".",
        _MOVED + "|warnings",
        "running in a window",
        None,
    ),
    (
        "Turnbull: units withdrawn early (#2452)",
        r"^Turnbull (?!.*\bt[lr]\b)",
        _BOUNDS + "|greenwood",
        _MOVED,
        "withdrawn beside ranges",
        None,
    ),
    (
        "MPP with an offset looks over all of them (#2405)",
        r"^MPP.*offset",
        r".",
        _MOVED + "|warnings",
        None,
        None,
    ),
    (
        "the default plotting positions (#2511)",
        r"^MPP",
        r"fit",
        r"refusal text",
        None,
        r"default 'Fleming-Harrington'",
    ),
    (
        "the estimate is 0 before a later unit enters",
        r"^(KaplanMeier|CompetingRisks|Turnbull|tests)",
        r"fit|diff",
        r"warnings",
        None,
        r"reaches 0 at",
    ),
    (
        "one resample gives no bound (#2505)",
        r".",
        r"bootstrap",
        r"nan for a number|warnings",
        None,
        r"resample",
    ),
]
_COMPILED = [
    (
        name,
        *(p and re.compile(p) for p in rest[:3]),
        rest[3],
        rest[4] and re.compile(rest[4]),
    )
    for name, *rest in TOLD
]


def compare(args):
    both = []
    for path in (args.old, args.new):
        with open(path) as f:
            rows = (json.loads(line) for line in f)
            both.append({tuple(r["key"]): r for r in rows})
    old, new = both
    keys = [k for k in old if k in new]
    known = {}
    for key in keys:
        d = Draw(*key)
        CASES[key[0]][1](d)
        known[key] = facts(d.data)
    print(f"{len(keys)} fits in both; only in one: {len(set(old) ^ set(new))}")
    same, told, left = 0, {}, {}

    def note(key, q, kind, was, now, says=()):
        for name, cases, questions, kinds, fact, text in _COMPILED:
            if (
                not args.all
                and cases.search(key[0])
                and questions.search(q)
                and kinds.search(kind)
                and (fact is None or fact in known[key])
                and (text is None or text.search(str(now) + str(says)))
            ):
                told[name] = told.get(name, 0) + 1
                return
        left.setdefault((key[0], q, kind), []).append((key[1], was, now))

    for key in keys:
        a, b = old[key], new[key]
        rel = 1e-5 if key[0].startswith("MPP") else 1e-7
        pairs = [("fit", (a["fit"], a["said"]), (b["fit"], b["said"]))]
        pairs += [
            (q, a["answers"][q], b["answers"][q])
            for q in a["answers"]
            if q in b["answers"]
        ]
        for q, (was, said), (now, says) in pairs:
            kind = differ(was, now, rel)
            quiet = {words(t) for t in said} ^ {words(t) for t in says}
            if kind:
                note(key, q, kind, was, now, says)
            if quiet:
                gone = [t for t in said if words(t) in quiet]
                come = [t for t in says if words(t) in quiet]
                note(key, q, "warnings", gone, come)
            same += not kind and not quiet
    print(f"{same} answers the same, with the same warnings")
    spent = [sum(r[k]["seconds"] for k in keys) for r in both]
    print("seconds: {:.0f} and {:.0f}".format(*spent))
    for k in keys:
        if new[k]["seconds"] > max(5.0, 3 * old[k]["seconds"]):
            print("  slower:", *k, old[k]["seconds"], new[k]["seconds"])
    for name, many in sorted(told.items()):
        judged = name.startswith("JUDGED: ")
        text = name[8:] if judged else name
        print(f"{many:6d} {'judged' if judged else 'told of'}: {text}")
    print(f"{sum(map(len, left.values()))} others, {len(left)} kinds")
    for (name, q, kind), found in sorted(left.items()):
        print(f"\n{len(found):4d}  {name} | {q} | {kind}  seeds", end=" ")
        print(*[seed for seed, _, _ in found[:12]])
        for seed, was, now in found[: args.show]:
            if kind != "warnings":
                was, now = where(was, now)
            print(f"      {seed}: {str(was)[:args.wide]}")
            print(f"      {' ' * len(str(seed))}  {str(now)[:args.wide]}")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(required=True)
    r = sub.add_parser("run")
    r.add_argument("out")
    r.add_argument("--group", nargs="*")
    r.add_argument("--seeds", default="0:8")
    r.add_argument("--part", default="0/1")
    r.add_argument("--limit", type=float, default=60)
    r.set_defaults(go=run)
    c = sub.add_parser("compare")
    c.add_argument("old")
    c.add_argument("new")
    c.add_argument("--show", type=int, default=1)
    c.add_argument("--wide", type=int, default=300)
    c.add_argument("--all", action="store_true")
    c.set_defaults(go=compare)
    args = p.parse_args()
    args.go(args)


if __name__ == "__main__":
    main()
