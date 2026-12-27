"""A law of the user's own is fitted as one, whatever functions they wrote.

A fit reads the logarithms ``log_sf``, ``log_ff`` and ``log_df``. A subclass
that changed ``Hf`` and ``hf`` took those of the family over, and was fitted
as the family without a word (#2360). What is not written is now made from
what is, or refused where that does not settle the law."""

import copy
import functools
import pickle
from typing import Any
from unittest import mock

import autograd.numpy as np
import numpy as onp
import pytest
from scipy import optimize

import surpyval as sp
from surpyval import recurrent
from surpyval.utils.aliases import is_own

pytestmark = pytest.mark.filterwarnings("ignore")

ADDED = 0.04
PLAIN = ("Hf", "hf", "sf", "ff", "df")
LOGS = ("log_sf", "log_ff", "log_df")
SETTLE = [
    *(("Hf",), ("log_sf",), ("sf",), ("ff",), ("log_ff",), PLAIN, LOGS),
    *(("Hf", "hf"), ("sf", "df")),
]
DO_NOT = [("hf",), ("log_hf",), ("df",), ("log_df",), ("hf", "df")]


def _law(name) -> "dict[str, Any]":
    """The family's law with a constant hazard on top, each of its functions
    written from the two of the family alone."""
    family = getattr(sp, name)

    def Hf(x, *p):
        return family.Hf(x, *p) + ADDED * x

    def hf(x, *p):
        if not family.discrete:
            return family.hf(x, *p) + ADDED
        return -np.expm1(before(x, *p) - Hf(x, *p))

    def before(x, *p):
        if not family.discrete:
            return Hf(x, *p)
        first = x <= 1
        return np.where(first, 0.0, Hf(np.where(first, x, x - 1.0), *p))

    def log_df(x, *p):
        return np.log(hf(x, *p)) - before(x, *p)

    return {
        "Hf": Hf,
        "hf": hf,
        "sf": lambda x, *p: np.exp(-Hf(x, *p)),
        "ff": lambda x, *p: -np.expm1(-Hf(x, *p)),
        "df": lambda x, *p: np.exp(log_df(x, *p)),
        "log_sf": lambda x, *p: -Hf(x, *p),
        "log_ff": lambda x, *p: np.log(-np.expm1(-Hf(x, *p))),
        "log_df": log_df,
        "log_hf": lambda x, *p: np.log(hf(x, *p)),
    }


def _as_a_method(function):
    return lambda self, x, *p: function(x, *p)


def _made(family, functions, way):
    methods = {k: _as_a_method(f) for k, f in functions.items()}
    fresh: Any = type(family)
    called = () if hasattr(family, "cif") else ("Mine",)
    if way == "class":
        return type("Mine", (fresh,), methods)(*called)
    if way == "class, later":
        kind = type("Mine", (fresh,), {})
        law = kind(*called)
        for name, function in methods.items():
            setattr(kind, name, function)
        return law
    law = fresh(*called)
    for name, function in functions.items():
        setattr(law, name, function)
    return law


WAYS = ["class", "class, later", "object"]
RNG = onp.random.default_rng([2360, 77])
CHANCE, Z = RNG.random(40), RNG.normal(size=(40, 1))
C = (RNG.random(40) < 0.2).astype(int)
AT = {
    "Weibull": (9, 1.8),
    "Exponential": (0.1,),
    "LogNormal": (2, 0.6),
    "Geometric": (0.15,),
}


def _ages(name):
    return onp.asarray(getattr(sp, name).qf(CHANCE, *AT[name]), dtype=float)


@functools.cache
def _written_out(name):
    """The least negative log-likelihood of the law, by a separate search."""
    law, x = _law(name), _ages(name)
    bounds = getattr(sp, name).bounds

    def neg_ll(q):
        p = [
            (
                v
                if low is None
                else onp.exp(v) if high is None else 1 / (1 + onp.exp(-v))
            )
            for v, (low, high) in zip(q, bounds)
        ]
        with onp.errstate(all="ignore"):
            rows = onp.where(
                C == 0, law["log_df"](x, *p), law["log_sf"](x, *p)
            )
        total = -float(onp.sum(rows))
        return total if onp.isfinite(total) else 1e10

    start = [
        (
            v
            if low is None
            else onp.log(v) if high is None else onp.log(v / (1 - v))
        )
        for v, (low, high) in zip(AT[name], bounds)
    ]
    options = dict(maxiter=20000, maxfev=20000, xatol=1e-9, fatol=1e-12)
    return optimize.minimize(
        neg_ll, start, method="Nelder-Mead", options=options
    ).fun


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("written", SETTLE, ids="+".join)
@pytest.mark.parametrize("name", AT)
def test_any_functions_that_settle_a_law_give_its_fit(name, written, way):
    functions = {k: _law(name)[k] for k in written}
    law = _made(getattr(sp, name), functions, way)
    model = law.fit(_ages(name), c=C)
    assert model.neg_ll() == pytest.approx(_written_out(name), abs=1e-6)
    assert model.maximum == "not proven" and not is_own(law)
    # and each of its functions is of that law
    x, p = onp.array([1.0, 4.0, 9.0]), AT[name]
    for function in (*PLAIN, *LOGS):
        onp.testing.assert_allclose(
            getattr(law, function)(x, *p),
            _law(name)[function](x, *p),
            rtol=1e-9,
        )


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("written", DO_NOT, ids="+".join)
@pytest.mark.parametrize("name", ["Weibull", "Geometric"])
def test_functions_that_do_not_settle_it_are_refused(name, written, way):
    functions = {k: _law(name)[k] for k in written}
    law = _made(getattr(sp, name), functions, way)
    # (of ages alone a fit reads the density and nothing else)
    for c in (C, None):
        with pytest.raises(ValueError, match=r"def Hf\(self, x"):
            law.fit(_ages(name), c=c)


@functools.cache
def _whole(name, model):
    """The fit of the law with every function written."""
    return _fitted(model, _made(getattr(sp, name), _law(name), "class"), name)


def _fitted(model, law, name):
    x = _ages(name)
    if model == "Discretize":
        return sp.Discretize(law).fit(onp.ceil(x), c=C).neg_ll()
    if model == "PromotionTime":
        return sp.PromotionTime(law).fit(x, c=C).neg_ll()
    if model == "left and interval":
        c = onp.where(C == 1, 2, onp.where(CHANCE < 0.2, -1, 0))
        ends = onp.column_stack([x, x + 2.0 * C])
        return law.fit(ends, c=c).neg_ll()
    return getattr(sp, model)(law).fit(x, Z, c=C).neg_ll()


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("written", [("Hf",), PLAIN, ("hf",)], ids="+".join)
@pytest.mark.parametrize(
    "model",
    [
        *("PH", "AFT", "PO", "Distributional"),
        *("Discretize", "PromotionTime", "left and interval"),
    ],
)
def test_a_model_made_of_the_law_uses_all_of_it(model, written, way):
    functions = {k: _law("Weibull")[k] for k in written}
    law = _made(sp.Weibull, functions, way)
    if written == ("hf",):
        with pytest.raises(ValueError, match=r"def Hf\(self, x"):
            _fitted(model, law, "Weibull")
        return
    assert _fitted(model, law, "Weibull") == pytest.approx(
        _whole("Weibull", model), abs=1e-4
    )


@pytest.mark.parametrize("way", WAYS)
def test_what_is_found_from_the_law_is_its_own(way):
    # The mean, the quantiles and the likelihood-ratio bounds of a changed
    # copy were the plain Weibull's
    law = _made(sp.Weibull, {"Hf": _law("Weibull")["Hf"]}, way)
    model = law.fit(_ages("Weibull"), c=C)
    assert model.sf(model.qf([0.2, 0.5])) == pytest.approx([0.8, 0.5])
    grid = onp.linspace(0, 400, 400001)
    assert model.mean() == pytest.approx(
        onp.trapezoid(model.sf(grid), grid), rel=1e-6
    )
    whole = _made(sp.Weibull, _law("Weibull"), "class")
    model_of_all = whole.fit(_ages("Weibull"), c=C)
    onp.testing.assert_allclose(
        model.cb([5.0], method="lr"),
        model_of_all.cb([5.0], method="lr"),
        rtol=1e-4,
    )


def test_an_object_with_functions_put_on_it():
    Hf = functools.partial(_twice, 2.0)
    law = copy.copy(sp.Weibull)
    law.Hf = Hf
    assert law.name == "Weibull (changed)" and type(law) is not type(
        sp.Weibull
    )
    assert is_own(sp.Weibull) and sp.Weibull.name == "Weibull"
    for again in (copy.copy(law), copy.deepcopy(law), _pickled(law)):
        assert again.name == law.name and not is_own(again)
        assert again.sf(3.0, 10, 2) == law.sf(3.0, 10, 2)
        assert again.sf(3.0, 10, 2) == pytest.approx(onp.exp(-2 * 0.09))
    # (the name of ours cannot be given back to it)
    law.name = "Weibull"
    assert law.name == "Weibull (changed)"
    law.name = "Mine"
    assert law.name == "Mine"
    law.name = "Weibull"
    # a second one goes with the first, and both can be taken off
    law.hf = functools.partial(_twice_the_hazard, 2.0)
    assert law.log_df(3.0, 10, 2) == pytest.approx(onp.log(0.12) - 0.18)
    del law.hf, law.Hf
    assert type(law) is type(sp.Weibull) and law.name == "Weibull"
    assert is_own(law)
    with pytest.raises(AttributeError):
        del law.Hf


def _pickled(law):
    return pickle.loads(pickle.dumps(law))


def _twice(by, x, *p):
    return by * sp.Weibull.Hf(x, *p)


def _twice_the_hazard(by, x, *p):
    return by * sp.Weibull.hf(x, *p)


def test_a_slope_that_autograd_does_not_see_is_refused():
    def through_numpy(x, alpha, beta):
        return (onp.asarray(x) / alpha) ** beta

    def in_part(x, *p):
        return sp.Weibull.Hf(x, *p) + ADDED * onp.array(x)

    for Hf in (through_numpy, in_part):
        law = _made(sp.Weibull, {"Hf": Hf}, "class")
        for ask in (
            lambda d: d.fit([2, 5, 9, 13]),
            lambda d: d.hf([1, 3], 9, 2),
        ):
            with pytest.raises(ValueError, match="autograd.numpy"):
                ask(law)
    # a hazard of 0 is one all the same
    law = _made(sp.Weibull, {"Hf": sp.Weibull.Hf}, "class")
    assert law.hf([0.0], 10, 2).tolist() == [0.0]


def test_a_class_on_a_changed_class():
    Base: Any = type(_made(sp.Weibull, _law("Weibull"), "class"))

    class OnlyTheHazard(Base):
        def hf(self, x, *p):
            return super().hf(x, *p)

    class Doubled(Base):
        def Hf(self, x, *p):
            return 2 * super().Hf(x, *p)

    # (the user's own word for what is left stands)
    x = _ages("Weibull")
    fit = OnlyTheHazard("Mine").fit(x, c=C)
    assert fit.neg_ll() == pytest.approx(_written_out("Weibull"), abs=1e-6)
    # and a hazard from before that was changed does not
    law = Doubled("Mine")
    assert law.hf(4.0, 9, 2) == pytest.approx(2 * Base("Base").hf(4.0, 9, 2))
    assert law.log_df(4.0, 9, 2) == pytest.approx(
        onp.log(law.hf(4.0, 9, 2)) - law.Hf(4.0, 9, 2)
    )


PROCESSES = [
    *("HPP", "CrowAMSAA", "Duane", "CoxLewis", "GoelOkumoto"),
    *("MusaOkumoto", "YamadaDelayedS", "RayleighDefects", "InflectionS"),
]


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", PROCESSES)
def test_a_process_in_one_piece(name, way):
    family = getattr(recurrent, name)
    law = {
        "cif": lambda x, *p: family.cif(x, *p) + 0.08 * x,
        "iif": lambda x, *p: family.iif(x, *p) + 0.08,
        "log_iif": lambda x, *p: np.log(family.iif(x, *p) + 0.08),
    }
    rng = onp.random.default_rng([2360, 5])
    x = onp.append(onp.sort(rng.random(25) * 30), 30.0)
    c = onp.append(onp.zeros(25, dtype=int), 1)

    def fitted(written, way):
        functions = {k: law[k] for k in written}
        process = _made(family, functions, way)
        return process.fit(x, c=c).log_likelihood

    whole = fitted(tuple(law), "class")
    for written in (("cif",), ("cif", "iif"), ("cif", "log_iif")):
        assert fitted(written, way) == pytest.approx(whole, abs=1e-4)
    for written in (("iif",), ("log_iif",), ("iif", "log_iif")):
        with pytest.raises(ValueError, match=r"def cif\(self, x"):
            fitted(written, way)


# -- one function alone, of the same law -------------------------------------


def _weibull_hazard(x, alpha, beta):
    """SurPyval's hazard, by another formula."""
    return np.exp(np.log(beta) - beta * np.log(alpha) + (beta - 1) * np.log(x))


SAME = {
    "hf": _weibull_hazard,
    "log_hf": lambda x, a, b: np.log(_weibull_hazard(x, a, b)),
    "df": lambda x, a, b: _weibull_hazard(x, a, b) * np.exp(-((x / a) ** b)),
    "log_df": lambda x, a, b: np.log(_weibull_hazard(x, a, b)) - (x / a) ** b,
}


@pytest.mark.parametrize("way", WAYS)
@pytest.mark.parametrize("name", SAME)
def test_a_better_formula_of_the_same_law_is_fitted(name, way):
    law = _made(sp.Weibull, {name: SAME[name]}, way)
    x = _ages("Weibull")
    ours, model = sp.Weibull.fit(x, c=C), law.fit(x, c=C)
    assert model.neg_ll() == pytest.approx(ours.neg_ll(), abs=1e-7)
    assert model.params == pytest.approx(ours.params, rel=1e-4)
    assert model.qf(0.5) == pytest.approx(ours.qf(0.5), rel=1e-4)
    assert law.fit(x).neg_ll() == pytest.approx(
        sp.Weibull.fit(x).neg_ll(), abs=1e-7
    )
    for regression in ("PH", "AFT", "Distributional"):
        assert _fitted(regression, law, "Weibull") == pytest.approx(
            _fitted(regression, sp.Weibull, "Weibull"), abs=1e-6
        )


def test_a_law_that_is_nearly_the_same_is_refused():
    def hf(x, *p):
        return sp.Weibull.hf(x, *p) * (1 + 1e-5)

    def late(x, *p):
        # (at the ages of the data alone it is the family's)
        return sp.Weibull.hf(x, *p) + np.where(x > 1000, 1.0, 0.0)

    x = _ages("Weibull")
    with pytest.raises(ValueError, match=r"def Hf\(self, x"):
        _made(sp.Weibull, {"hf": hf}, "class").fit(x, c=C)
    law = _made(sp.Weibull, {"hf": late}, "class")
    assert law.fit(x, c=C).neg_ll() == pytest.approx(
        sp.Weibull.fit(x, c=C).neg_ll(), abs=1e-7
    )
    # each answer is asked anew, where it is wanted
    with pytest.raises(ValueError, match=r"hf at 2000 is 1.*def Hf\(self, x"):
        law.sf(2000.0, 1500, 1)


@pytest.mark.parametrize("name", ["hf", "log_hf", "df", "log_df"])
def test_a_change_between_the_ages_asked_for_is_seen(name):
    # None of the ages, nor the 10%, 50% and 90% ages, is where it is
    def hf(x, *p):
        return sp.Weibull.hf(x, *p) + np.where((x > 6.1) & (x < 7.4), 0.4, 0)

    law = {
        "hf": hf,
        "log_hf": lambda x, *p: np.log(hf(x, *p)),
        "df": lambda x, *p: hf(x, *p) * sp.Weibull.sf(x, *p),
        "log_df": lambda x, *p: np.log(hf(x, *p)) - sp.Weibull.Hf(x, *p),
    }
    x = 9 * onp.random.default_rng([9721, 1]).weibull(1.7, 200)
    x = x[(x < 6) | (x > 7.5)][:40]
    theirs = _made(sp.Weibull, {name: law[name]}, "class")
    with pytest.raises(ValueError, match=rf"{name} at [67]\.\d+ is .*def Hf"):
        theirs.fit(x)
    for ages in (x, x[:1], x[:0]):
        with pytest.raises(ValueError, match="def Hf"):
            theirs.sf(ages, 9, 1.7)
    with pytest.raises(ValueError, match="def Hf"):
        sp.Distributional(theirs).fit(x, _covariate(x))


def _covariate(x):
    return onp.random.default_rng([9721, 2]).normal(size=(x.size, 1))


def test_a_change_at_one_count_is_seen():
    def hf(x, p):
        return sp.Geometric.hf(x, p) + np.where(x == 7, 0.1, 0.0)

    law = _made(sp.Geometric, {"hf": hf}, "class")
    with pytest.raises(ValueError, match="hf at 7 is"):
        law.fit([1, 2, 3, 5, 9, 12, 20])


def test_a_change_of_the_rate_between_two_events_is_seen():
    def iif(x, a, b):
        rate = b / a * (x / a) ** (b - 1)
        return rate + np.where((x > 11) & (x < 13), 0.3, 0.0)

    law = _made(recurrent.CrowAMSAA, {"iif": iif}, "class")
    with pytest.raises(ValueError, match=r"iif at 1[12].*def cif"):
        law.fit([1, 4, 6, 9, 10, 14, 15, 17, 20])


def test_a_process_whose_rate_is_the_same_is_fitted():
    ours = recurrent.CrowAMSAA
    x = [1, 4, 6, 9, 10, 14, 15, 17, 20]

    def rate(x, alpha, beta):
        return np.exp(np.log(beta / alpha) + (beta - 1) * np.log(x / alpha))

    law = _made(ours, {"iif": rate}, "class")
    assert law.fit(x).params == pytest.approx(ours.fit(x).params, rel=1e-4)


def test_a_process_that_was_patched_is_the_plain_one_again():
    law: Any = recurrent.CrowAMSAA
    kind, x = type(law), [1, 4, 6, 9, 10, 14, 15, 17, 20]
    plain = law.fit(x)
    before = law.cif
    law.cif = lambda x, a, b: (x / a) ** b + 0.08 * x
    try:
        assert not is_own(law) and type(law) is not kind
        assert law.iif(5.0, 10, 2) == pytest.approx(0.18)
        assert law.fit(x).maximum != "verified"
    finally:
        law.cif = before
    assert type(law) is kind and is_own(law) and "cif" not in vars(law)
    assert law.fit(x).params.tolist() == plain.params.tolist()
    assert law.fit(x).maximum == plain.maximum


# -- an object with functions put on it --------------------------------------


# (written out: one that asks sp.Weibull asks itself where that is patched)
def _more(x, a, b):
    return (x / a) ** b + ADDED * x


def _more_hazard(x, a, b):
    return b / a * (x / a) ** (b - 1) + ADDED


def _is_the_plain_one(law, kind):
    x, p = onp.array([1.0, 5.0]), (10, 2)
    onp.testing.assert_allclose(law.sf(x, *p), onp.exp(-((x / 10) ** 2)))
    return (
        type(law) is kind
        and law.name == "Weibull"
        and is_own(law)
        and "hf" not in vars(law)
        and law.fit([4, 7, 9, 12, 15]).maximum == "verified"
    )


def _patched_by_hand(law):
    before = law.Hf, law.hf
    law.Hf, law.hf = _more, _more_hazard
    yield
    law.Hf, law.hf = before


def _patched_one_after_another(law):
    first = law.Hf
    law.Hf = _more
    second = law.hf
    law.hf = _more_hazard
    third = law.Hf
    law.Hf = _twice_ours
    law.Hf = third
    assert law.Hf(5.0, 10, 2) == pytest.approx(0.25 + 5 * ADDED)
    yield
    law.hf = second
    law.Hf = first


def _twice_ours(x, a, b):
    return 2 * (x / a) ** b


def _patched_by_deleting(law):
    law.Hf = _more
    yield
    del law.Hf


def _patched_by_pytest(law):
    # (pytest's own, not the fixture of these tests, which knows of this)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(law, "Hf", _more)
        patch.setattr(law, "hf", _more_hazard)
        yield


def _patched_by_mock(law):
    with mock.patch.object(law, "Hf", _more):
        with mock.patch.object(law, "hf", _more_hazard):
            yield


@pytest.mark.parametrize(
    "patched",
    [
        *(_patched_by_hand, _patched_one_after_another, _patched_by_deleting),
        *(_patched_by_pytest, _patched_by_mock),
    ],
)
@pytest.mark.parametrize("which", ["the shared one", "a copy"])
def test_a_patch_that_is_taken_back_leaves_the_plain_law(patched, which):
    law: Any = (
        sp.Weibull if which == "the shared one" else copy.copy(sp.Weibull)
    )
    kind = type(law)
    assert _is_the_plain_one(law, kind)
    steps = patched(law)
    next(steps)
    try:
        assert not is_own(law) and law.name == "Weibull (changed)"
        assert law.sf(5.0, 10, 2) == pytest.approx(onp.exp(-0.25 - 5 * ADDED))
    finally:
        assert next(steps, None) is None
    assert _is_the_plain_one(law, kind)


def test_only_a_function_of_the_law_changes_the_class():
    law: Any = copy.copy(sp.Weibull)
    kind = type(law)
    for name in ("qf", "mean", "moment", "random", "note", "bounds"):
        setattr(law, name, getattr(sp.Weibull, name, "a note"))
        assert type(law) is kind and law.name == "Weibull"
    law.sf = "no function"
    assert type(law) is kind
    # and the package puts none on its own
    for family in list(vars(sp).values()) + list(vars(recurrent).values()):
        assert getattr(family, "_functions_put_on", None) is None


def test_two_objects_changed_in_two_ways_share_nothing():
    one: Any = copy.copy(sp.Weibull)
    two: Any = copy.copy(sp.Weibull)
    one.Hf = _twice_ours
    two.Hf = _more
    three = copy.copy(one)
    three.hf = lambda x, a, b: 2 * b / a * (x / a) ** (b - 1)
    assert type(one) is not type(two) is not type(three)
    assert one.sf(5.0, 10, 2) == pytest.approx(onp.exp(-0.5))
    assert two.sf(5.0, 10, 2) == pytest.approx(onp.exp(-0.25 - 5 * ADDED))
    assert sp.Weibull.sf(5.0, 10, 2) == pytest.approx(onp.exp(-0.25))
    # (what is put on a copy does not reach what it is a copy of)
    assert set(one._functions_put_on[1]) == {"Hf"}
    assert set(three._functions_put_on[1]) == {"Hf", "hf"}


def test_both_kinds_are_copied_pickled_and_known_as_before():
    kind = type(sp.Weibull)
    changed: Any = copy.copy(sp.Weibull)
    changed.Hf = functools.partial(_twice, 2.0)
    x = [4, 7, 9, 12, 15]
    for law, ours in ((sp.Weibull, True), (changed, False)):
        for again in (copy.copy(law), copy.deepcopy(law), _pickled(law)):
            assert isinstance(again, kind) and is_own(again) is ours
            assert vars(again) == vars(law) or again.name == law.name
        model = law.fit(x)
        back = pickle.loads(pickle.dumps(model))
        assert isinstance(back.dist, kind)
        assert back.sf(5.0) == model.sf(5.0)
        assert copy.deepcopy(model).qf(0.5) == model.qf(0.5)
    model = sp.Weibull.fit(x)
    assert sp.from_dict(model.to_dict()).dist is sp.Weibull
    # a model of a changed law is saved under no name of ours
    with pytest.raises(ValueError, match="changed"):
        sp.from_dict(changed.fit(x).to_dict())
