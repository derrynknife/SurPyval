"""Whether a GeneralizedGamma has a maximum on failures at known ages,
proven before the fit (``_generalized_gamma_maximum``), and what a fit does
with the answer. Seeds were fixed before the first run."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._generalized_gamma_maximum import (
    _D,
    decide,
)
from surpyval.univariate.parametric.distributions._cut_off_laws import (
    best_cut_off_law,
)
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    quiet_maximum_warnings,
)


def drawn(law, size, seed):
    rng = np.random.default_rng([20261227, size, seed])
    if law == "Weibull":
        return rng.weibull(1.5, size) * 100
    if law == "LogNormal":
        return np.exp(rng.normal(4, 0.5, size))
    x = np.empty(0)
    while len(x) < size:  # Normal ages, drawn again below 0
        v = 100 + 20 * rng.normal(size=size)
        x = np.r_[x, v[v > 0]]
    return x[:size]


def log_likelihood(x, params):
    data = sp.SurpyvalData(x)
    return -sp.GeneralizedGamma._neg_ll_func(data, *params, 0.0, 0.0, 1.0)


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "Normal"])
@pytest.mark.parametrize("size", [5, 10, 20, 30, 50])
def test_the_answer_on_samples_of_each_size(law, size):
    """Each "yes" names a member above the limit, by the family's own
    likelihood; each "no" is refused, and the fit made all the same stays
    below the limit."""
    seen = {True: 0, False: 0, None: 0}
    for seed in range(4):
        x = drawn(law, size, seed)
        answer = decide(x)
        seen[answer.exists] += 1
        limit = best_cut_off_law(sp.SurpyvalData(x), logs=True)
        if answer.exists:
            if answer.member is not None:
                assert log_likelihood(x, answer.member) > limit.log_likelihood
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model = sp.GeneralizedGamma.fit(x)
            assert model.maximum != "no finite maximum"
        elif answer.exists is False:
            with pytest.raises(NoFiniteMaximumError, match="nothing is wrong"):
                sp.GeneralizedGamma.fit(x)
            with quiet_maximum_warnings():
                model = sp.GeneralizedGamma.fit(x)
            assert model.maximum == "no finite maximum"
            assert -model.neg_ll() < limit.log_likelihood
    if size == 5:
        assert seen[False] >= 3
    if size == 50:
        assert seen[True] >= 3


def mirrored(v):
    """Ages whose logs are -1, -0.5, -v, v, 0.5 and 1: the Normal is the
    best member, and is level with the limit at v = 0.2187810..."""
    return np.exp([-1.0, -0.5, -v, v, 0.5, 1.0])


def test_near_a_tie():
    # The best member, the Normal, 1.7e-7 a unit below the limit: too near
    # to tell, so the fit is made as before
    tie = decide(mirrored(0.21882505980238395))
    assert tie.exists is None
    assert tie.best - tie.limit == pytest.approx(-1.686e-7, rel=1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.GeneralizedGamma.fit(mirrored(0.21882505980238395))
    # Either side of it, by more
    assert decide(mirrored(0.2187)).exists is True
    no = decide(mirrored(0.222))
    assert no.exists is False
    assert no.best < no.limit


@pytest.mark.parametrize("unit", [1e-6, 1.0, 1e6])
def test_the_unit_does_not_matter(unit):
    x = drawn("Weibull", 10, 1)
    answer = decide(x)
    other = decide(x * unit)
    assert other.exists == answer.exists
    assert other.limit == pytest.approx(answer.limit, abs=1e-12)
    if answer.exists is False:
        with pytest.raises(NoFiniteMaximumError) as refused:
            sp.GeneralizedGamma.fit(x * unit)
        cut = (
            x.max() * unit
            if "power law" in str(refused.value)
            else x.min() * unit
        )
        assert f"{cut:.6g}" in str(refused.value)


def test_counts_are_rows():
    x = drawn("LogNormal", 8, 2)
    n = np.array([1, 3, 1, 2, 1, 1, 4, 1])
    weighted, repeated = decide(x, n), decide(np.repeat(x, n))
    assert weighted.exists == repeated.exists
    assert weighted.limit == pytest.approx(repeated.limit, abs=1e-12)
    assert weighted.best == pytest.approx(repeated.best, abs=1e-12)


@pytest.mark.parametrize("where", [1e-3, 0.5, 1e3])
@pytest.mark.parametrize("law", ["Weibull", "LogNormal"])
def test_a_row_of_weight_0_is_left_out(law, where):
    # (the youngest and oldest ages are of the rows that count: a row of
    # weight 0 beyond them turned the answer, the second reading)
    for seed in range(4):
        x = drawn(law, 10, seed)
        for weight in (np.ones(10), np.arange(1.0, 11.0)):
            with_it = decide(
                np.r_[x, where * np.median(x)], np.r_[weight, 0.0]
            )
            assert with_it == decide(x, weight)


@pytest.mark.parametrize("units", [10**4, 10**5, 10**6])
def test_D_keeps_its_digits_with_an_age_far_out(units):
    """One age far out (sqrt(units) sd) and the rest together: at beta =
    1 / max y the largest tilt is 1 and D about 1 / (2 max y^2). As top +
    log(...) it lost top / D of its digits, 2e-11 at 1e5 units (the second
    reading); _D_ROUND is 1e-13. Exactly: two values, in 60 digits."""
    mp = pytest.importorskip("mpmath")
    w = np.array([units - 1.0, 1.0]) / units
    y = np.array([0.0, 1.0])
    y = y - np.sum(w * y)
    y = y / np.sqrt(np.sum(w * y * y))
    with mp.workdps(60):
        W = mp.fsum(mp.mpf(a) for a in w)
        mean = mp.fsum(mp.mpf(a) * mp.mpf(b) for a, b in zip(w, y)) / W
        for beta in (0.5 / y.max(), 1 / y.max(), 3 / y.max()):
            exact = mp.log(
                mp.fsum(
                    mp.mpf(a) * mp.exp(mp.mpf(beta) * (mp.mpf(b) - mean))
                    for a, b in zip(w, y)
                )
                / W
            )
            got = _D(y, w, np.array([beta]))[0]
            assert abs((got - exact) / exact) < 1e-14


def refused_sample():
    for seed in range(50):
        x = drawn("Weibull", 10, seed)
        if decide(x).exists is False:
            return x
    raise AssertionError("no sample of 10 without a maximum")


def test_the_refusal_says_what_to_do():
    x = refused_sample()
    with pytest.raises(NoFiniteMaximumError) as refused:
        sp.GeneralizedGamma.fit(x)
    said = str(refused.value)
    assert said.startswith("The GeneralizedGamma likelihood has no maximum")
    assert "which no GeneralizedGamma reaches" in said
    assert "with 10 failures" in said
    best = max(
        (-family.fit(x).neg_ll(), family.name)
        for family in (sp.Weibull, sp.LogNormal, sp.Gamma)
    )
    assert f"the {best[1]} fits these data best" in said
    assert f"{best[0]:.7g}" in said
    assert "fixed={'Q': ...}" in said


def test_what_still_fits():
    x = refused_sample()
    # Q fixed: a location and a scale over a log-concave density
    model = sp.GeneralizedGamma.fit(x, fixed={"Q": 1.0})
    assert model.maximum in PASSED_CHECKS
    weibull = sp.Weibull.fit(x)
    assert -model.neg_ll() == pytest.approx(-weibull.neg_ll(), abs=1e-6)
    # A unit still running: the proof is for failures alone
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.GeneralizedGamma.fit(np.r_[x, 2 * x.max()], c=np.r_[x * 0, 1])
    # fit_best passes it over, as other families without a maximum
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        chosen, table = sp.fit_best(x, return_table=True)
    assert chosen.dist.name != "GeneralizedGamma"
    row = table[table.iloc[:, 0] == "GeneralizedGamma"]
    assert "no finite maximum" in " ".join(str(v) for v in row.iloc[0])


def test_a_bootstrap_with_resamples_without_a_maximum():
    x = drawn("Weibull", 20, 3)
    assert decide(x).exists is True
    model = sp.GeneralizedGamma.fit(x)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bounds = model.cb(
            [50.0], method="bootstrap", n_boot=40, random_state=1, alpha_ci=0.2
        )
    assert np.all(np.isfinite(bounds))


def test_ages_close_together_for_their_size():
    """Seven failures at 1.7e9 (Unix times, say): log(x) lost the digits
    that tell them apart, and the answer was a wrong "no". A member is above
    the limit by 1.686e-6 a unit (the second reading, in ball arithmetic)."""
    x = 1.7e9 + np.array(
        [-3.4478149, -1.0881751, -0.8762527, -0.3748446]
        + [0.3465552, 0.7907715, 1.9357727]
    )
    answer = decide(x)
    assert answer.exists is True
    # (the best member found, at most the best there is)
    assert 1.6e-6 < answer.best - answer.limit <= 1.687e-6
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sp.GeneralizedGamma.fit(x)


@pytest.mark.parametrize("law", ["Weibull", "LogNormal", "Normal"])
def test_the_fit_is_never_below_the_member_the_proof_found(law):
    """On ages close together for their size the searches from the
    LogNormal and the Weibull stopped below the member that ``decide``
    names: 8 of 56 near 1.7e9 (the second reading), 16 of 16 of ours with a
    member. It is searched from too (``_start_above_fit``)."""
    seen = 0
    for seed in range(12):
        z = drawn(law, 10, seed)
        x = 1.7e9 * (1 + 1e-7 * (z - z.mean()) / z.std())
        answer = decide(x)
        if not answer.exists or answer.member is None:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sp.GeneralizedGamma.fit(x)
        member = log_likelihood(x, answer.member)
        assert model.log_likelihood >= member - 1e-9 * abs(member)
        seen += 1
        if seen == 2:
            break
    assert seen  # (at least one of the 12 has a member)


def squeezed(logs, width):
    """The same standardised log ages, about 21 and ``width`` wide: the
    answer can't change, as the question doesn't change with the location
    and scale of the logs."""
    return np.exp(21.0 + width * logs)


@pytest.mark.parametrize("width", [1e-3, 3e-6])
def test_squeezed_samples_are_never_refused_where_spread_ones_are_not(width):
    """A sample fitted or not decided at a width of 1 is never refused at a
    smaller one ("can't tell" is allowed, "no" isn't), and a refused one is
    refused or not decided."""
    for seed in range(60):
        rng = np.random.default_rng([20261228, seed])
        logs = rng.normal(size=int(rng.integers(4, 13)))
        logs = (logs - logs.mean()) / logs.std()
        wide, narrow = decide(squeezed(logs, 1.0)), decide(
            squeezed(logs, width)
        )
        if wide.exists is not False:
            assert narrow.exists is not False, seed
        else:
            assert narrow.exists is not True, seed
    # A near tie on the side with a maximum: "yes" spread out, and never
    # "no" squeezed
    v = 0.2187
    logs = np.array([-1.0, -0.5, -v, v, 0.5, 1.0])
    assert decide(squeezed(logs, 1.0)).exists is True
    assert decide(squeezed(logs, width)).exists is not False
