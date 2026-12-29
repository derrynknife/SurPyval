"""A copy of one of the package's distributions whose functions were set on
the object, ``dist.log_sf = ...``, is a law of the user's own, as a subclass
with the same functions is: neither the theorems nor the quick ways of its
class are of it (``utils.aliases.has_functions_set``)."""

import copy
import warnings

import autograd.numpy as anp
import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._at_many import gives_many_at_once
from surpyval.univariate.parametric.fitters.concave import family_of
from surpyval.univariate.regression._closed_form_qf import has_closed_form
from surpyval.utils.aliases import has_functions_set, is_own
from surpyval.utils.fitter_repr import ToldApart

rng = np.random.default_rng(7)
Z = np.arange(24.0)[:, None] % 2
X = 10 * rng.weibull(2, 24) + 0.5
C = (np.arange(24) % 5 == 0).astype(int)


def _functions(law):
    """Those of ``law`` with half of its hazard."""

    def H(x, *p):
        return 0.5 * law.Hf(x, *p)

    def h(x, *p):
        return 0.5 * law.hf(x, *p)

    return {
        "Hf": H,
        "hf": h,
        "sf": lambda x, *p: anp.exp(-H(x, *p)),
        "ff": lambda x, *p: -anp.expm1(-H(x, *p)),
        "df": lambda x, *p: h(x, *p) * anp.exp(-H(x, *p)),
        "log_sf": lambda x, *p: -H(x, *p),
        "log_ff": lambda x, *p: anp.log(-anp.expm1(-H(x, *p))),
        "log_df": lambda x, *p: anp.log(h(x, *p)) - H(x, *p),
    }


def _on_the_object(law):
    out = copy.copy(law)
    for name, f in _functions(law).items():
        setattr(out, name, f)
    return out


def _as_a_subclass(law):
    functions = {
        name: (lambda f: lambda self, x, *p: f(x, *p))(f)
        for name, f in _functions(law).items()
    }
    kind = type("Mine", (type(law),), {**functions, "__module__": "mine"})
    out = copy.copy(law)
    out.__class__ = kind
    return out


CASES = {
    "one sample": lambda d: d.fit(X, c=C),
    "late entry": lambda d: d.fit(X, c=C, tl=0.3 * X),
    "a share": lambda d: d.fit(
        np.append(X, [40.0] * 8), c=np.append(C, [1] * 8), lfp=True
    ),
    "an offset": lambda d: d.fit(X + 20, c=C, offset=True),
    "PH": lambda d: sp.PH(d).fit(X, Z=Z, c=C),
    "PH, late entry": lambda d: sp.PH(d).fit(X, Z=Z, c=C, tl=0.3 * X),
    "AFT": lambda d: sp.AFT(d).fit(X, Z=Z, c=C),
    "PO": lambda d: sp.PO(d).fit(X, Z=Z, c=C),
}


def _answers(case, dist):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = CASES[case](dist)
        at = ([[1.0]],) if case[0] in "PA" else ()
        found = [
            model.params,
            model.sf([5.0, 12.0], *at),
            model.param_cb("beta", method="lr"),
            model.cb([8.0], *at, on="sf", method="lr"),
        ]
        if at:
            found += [
                model.qf([0.1, 0.6], *at),
                model.quantile_cb(0.2, *at, method="lr"),
            ]
    return [np.ravel(np.asarray(v, dtype=float)) for v in found]


@pytest.mark.parametrize("case", CASES)
def test_it_is_as_a_subclass_and_a_half_hazard_is_a_weibulls(case):
    """Half of a Weibull's hazard is a Weibull's, of another scale: the shape
    has the same bounds, and so has the survival, but where the scale has
    another part (an accelerated life's quantiles are the same too)."""
    ours = _answers(case, _on_the_object(sp.Weibull))
    theirs = _answers(case, _as_a_subclass(sp.Weibull))
    plain = _answers(case, sp.Weibull)
    for here, there in zip(ours, theirs):
        np.testing.assert_allclose(here, there, rtol=1e-4)
    for here, there in zip(ours[1:], plain[1:]):
        np.testing.assert_allclose(here, there, rtol=2e-3)


def test_who_is_ours():
    set_on = _on_the_object(sp.Weibull)
    assert has_functions_set(set_on)
    for law in (set_on, _as_a_subclass(sp.Weibull), sp.PromotionTime(set_on)):
        assert not is_own(law)
    assert family_of(set_on) == "" and not gives_many_at_once(set_on)
    assert not has_closed_form(sp.PH(set_on))
    # (one function is enough, and what is no function is none)
    one = copy.copy(sp.Weibull)
    one.note = lambda: "mine"
    assert is_own(one)
    # (the class's own put back, as pytest's ``MonkeyPatch`` does, and what
    # makes a fit or draws from the law)
    one.hf = one.hf
    one.fit = lambda *args, **kwargs: None
    one.random = lambda size, *params: None
    assert is_own(one)
    one.hf = lambda x, *params: sp.Weibull.hf(x, *params)
    assert not is_own(one)


def test_a_law_put_back_has_the_bounds_to_the_bit():
    law = copy.copy(sp.Weibull)
    x, Z = [3.0, 5.0, 6.5, 8.0, 12.0], [[0.0], [1.0], [0.5], [1.0], [0.0]]
    before = sp.PH(law).fit(x, Z=Z).param_cb("beta", method="lr")
    given = law.log_sf
    law.log_sf = lambda x, *params: None
    assert not is_own(law)
    law.log_sf = given
    assert is_own(law)
    after = sp.PH(law).fit(x, Z=Z).param_cb("beta", method="lr")
    np.testing.assert_array_equal(after, before)


def test_no_distribution_of_the_package_sets_its_own():
    laws = [
        v
        for v in vars(sp).values()
        if hasattr(v, "_validate_fit_inputs") and not isinstance(v, type)
    ]
    assert len(laws) > 20
    for law in laws:
        assert not has_functions_set(law), law
        assert not has_functions_set(copy.deepcopy(law)), law


def _twice(own):
    """The functions of the fitter ``own`` with twice its hazard."""

    def H(x, Z, *p):
        return 2.0 * own.Hf(x, Z, *p)

    def h(x, Z, *p):
        return 2.0 * own.hf(x, Z, *p)

    return {
        "Hf": H,
        "hf": h,
        "sf": lambda x, Z, *p: anp.exp(-H(x, Z, *p)),
        "ff": lambda x, Z, *p: -anp.expm1(-H(x, Z, *p)),
        "df": lambda x, Z, *p: h(x, Z, *p) * anp.exp(-H(x, Z, *p)),
        "log_sf": lambda x, Z, *p: -H(x, Z, *p),
        "log_df": lambda x, Z, *p: anp.log(h(x, Z, *p)) - H(x, Z, *p),
    }


@pytest.mark.parametrize("subclass", [False, True])
@pytest.mark.parametrize("kind", ["PH", "AFT", "PO"])
def test_functions_of_a_fitter(kind, subclass):
    """Its quantile is where its survival says, and not by the package's own
    formula; a proof about the package's own is not of it; and a path of
    covariates is taken by its functions."""
    own = getattr(sp, kind)(sp.Weibull)
    mine = copy.copy(own)
    if subclass:
        functions = {
            name: (lambda f: lambda self, *args: f(*args))(f)
            for name, f in _twice(own).items()
        }
        functions["__module__"] = "mine"
        mine.__class__ = type("Mine", (type(own),), functions)
    else:
        for name, f in _twice(own).items():
            setattr(mine, name, f)
    assert has_closed_form(own) and not has_closed_form(mine)
    x, z = np.arange(2.0, 14.0), np.tile([0.0, 1.0, 0.5], 4)[:, None]
    model, at = mine.fit(x, Z=z), [[0.5]]
    assert model.maximum == "not proven" and model.maximum_exists is None
    np.testing.assert_allclose(
        model.sf(model.qf([0.3], at), at), 0.7, rtol=1e-8
    )
    if kind == "AFT":
        # (its path is an age that the baseline is asked at)
        return
    path = model.sf_tvc([3.0, 9.0], [[0.5], [0.5]], xl=[0.0, 4.0])
    np.testing.assert_allclose(path, model.sf([3.0, 9.0], at), rtol=1e-10)


def test_no_fitter_of_the_package_sets_its_own():
    fitters = [v for v in vars(sp).values() if isinstance(v, ToldApart)]
    fitters += [f(sp.Weibull) for f in (sp.PH, sp.AFT, sp.PO, sp.AH)]
    assert len(fitters) > 30
    for fitter in fitters:
        assert not has_functions_set(fitter), fitter


@pytest.mark.parametrize("make", [_on_the_object, _as_a_subclass])
@pytest.mark.parametrize("name", ["Exponential", "Normal", "LogNormal"])
def test_a_closed_form_is_of_its_own_law(name, make):
    """The fit was the package's own answer, for half of its hazard: with no
    failure running, a log-likelihood 3.9 below the best."""
    law, x = getattr(sp, name), np.arange(2.0, 14.0)
    model = make(law).fit(x)
    best = model.neg_ll()
    for i in range(len(model.params)):
        for step in (0.99, 1.01):
            there = np.array(model.params)
            there[i] *= step
            other = make(law).from_params(there)
            assert -np.sum(np.log(other.df(x))) > best
    if name == "Exponential":
        # (half the hazard of twice the rate)
        rate = sp.Exponential.fit(x).params[0]
        np.testing.assert_allclose(model.params[0], 2 * rate, rtol=1e-5)
        with pytest.raises(ValueError, match="distribution of your own"):
            model.param_cb("lambda", method="exact")


def test_a_subclass_that_adds_nothing_to_the_law_keeps_the_closed_form():
    class Renamed(type(sp.Exponential)):
        pass

    law = copy.copy(sp.Exponential)
    law.__class__ = Renamed
    model = law.fit(np.arange(2.0, 14.0))
    assert model.optimizer == "closed-form"
