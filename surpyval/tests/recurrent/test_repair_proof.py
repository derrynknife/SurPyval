"""What is proven of the imperfect-repair models: which data have no maximum,
and that a fit is the maximum.

The likelihoods here are written out again, row by row, and looked over on a
grid that knows nothing of the package's cells. A grid can show that a proof is
wrong; it proves nothing. Seeds and sizes were set before the results were
seen.
"""

import warnings

import autograd.numpy as anp
import numpy as np
import pytest

from surpyval import (
    CustomDistribution,
    Exponential,
    Gamma,
    LogLogistic,
    LogNormal,
    Rayleigh,
    Weibull,
    WeibullPH,
)
from surpyval.datasets import load_g1_kaminskiy_krivtsov, load_mettas_and_zhao
from surpyval.recurrent import (
    ARA,
    ARI,
    HPP,
    CoxLewis,
    CrowAMSAA,
    Duane,
    GeneralizedOneRenewal,
    GeneralizedRenewal,
    ProportionalIntensityARA,
    ProportionalIntensityARI,
    ProportionalIntensityG1Renewal,
    ProportionalIntensityRenewal,
)
from surpyval.recurrent.renewal._ari_proof import check_fit as check_ari
from surpyval.recurrent.renewal._ari_proof import (
    has_maximum as ari_has_maximum,
)
from surpyval.recurrent.renewal._g1_proof import G1Problem
from surpyval.recurrent.renewal._repair_ceiling import (
    History,
    Profile,
    ceiling,
    limit_law,
    tail_ceiling,
    tail_way,
)
from surpyval.recurrent.renewal._repair_proof import (
    EndsOfRepair,
    OtherLife,
    RepairProblem,
    check_fit,
)
from surpyval.tests.utils.test_maximum_check import Halved
from surpyval.utils.no_maximum import (
    PASSED_CHECKS,
    NoFiniteMaximumError,
    fit_anyway,
)
from surpyval.utils.recurrent_utils import handle_xicn

MODELS = {
    "kijima i": (GeneralizedRenewal, {"kijima": "i"}),
    "kijima ii": (GeneralizedRenewal, {"kijima": "ii"}),
    "ara 1": (ARA, {"m": 1}),
    "ara 2": (ARA, {"m": 2}),
    "ara all": (ARA, {"m": np.inf}),
}


#: The shapes of the grid
B = np.geomspace(0.02, 300, 700)


def small_history(rng):
    """One to four items of up to six gaps, a third of the time of whole
    numbers: ``(gap, failed, item)``."""
    whole = rng.random() < 0.3
    gap, failed, item = [], [], []
    for k in range(rng.integers(1, 5)):
        rows = rng.integers(1, 7)
        x = 3 * rng.weibull(rng.uniform(0.6, 3), rows)
        gap += (np.ceil(x) if whole else x).tolist()
        failed += [True] * (rows - 1) + [bool(rng.random() < 0.4)]
        item += [k] * rows
    return np.array(gap), np.array(failed), np.array(item)


def ages(name, gap, item, q):
    """The age at the start of each gap, from the definitions."""
    out = np.zeros(gap.size)
    for k in np.unique(item):
        rows = np.flatnonzero(item == k)
        x = gap[rows]
        T = np.cumsum(x)
        for p in range(1, rows.size):
            if name == "kijima i":
                out[rows[p]] = q * T[p - 1]
            elif name == "kijima ii":
                out[rows[p]] = q * (out[rows[p - 1]] + x[p - 1])
            else:
                m = {"ara 1": 1, "ara 2": 2}.get(name, p)
                rho = 1 - q
                out[rows[p]] = T[p - 1] - rho * sum(
                    (1 - rho) ** j * T[p - 1 - j] for j in range(min(m, p))
                )
    return out


def highest(name, gap, failed, item, shapes=None):
    """The greatest log-likelihood on a grid of repairs and shapes, the scale
    at its best, and the greatest with ``q`` up to 100."""
    b = B if shapes is None else shapes
    b = np.atleast_1d(b)[:, None]
    if name.startswith("ara"):
        q = np.linspace(0, 1, 401)
    else:
        q = np.r_[0, np.geomspace(1e-5, 1e12, 700)]
    N, value = failed.sum(), []
    for each in q:
        v = ages(name, gap, item, each)
        end = v + gap
        top = end.max()
        with np.errstate(all="ignore"):
            ratio = np.log1p(gap / v)
            # (in this form, as a difference of powers has no digits left
            # where the age is far longer than the gap)
            grown = (end / top) ** b * -np.expm1(-b * ratio)
            row = (
                N * np.log(b[:, 0] * N / grown.sum(axis=1))
                + (b[:, 0] - 1) * np.log(end[failed] / top).sum()
                - N * np.log(top)
                - N
            )
        value.append(np.nanmax(row))
    value = np.array(value)
    return value.max(), value[q <= 100].max()


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("name", MODELS)
def test_fits_and_refusals_against_a_grid(name, seed):
    fitter, options = MODELS[name]
    rng = np.random.default_rng([91, seed])
    met = {"verified": 0, "refused": 0}
    for _ in range(8):
        gap, failed, item = small_history(rng)
        if failed.sum() < 2 or np.unique(gap[failed]).size < 2:
            continue
        if np.bincount(item).max() == 1:
            continue
        x = np.concatenate([np.cumsum(gap[item == k]) for k in set(item)])
        best, near = highest(name, gap, failed, item)
        try:
            model = fitter.fit(x, item, (~failed).astype(int), **options)
        except NoFiniteMaximumError as error:
            met["refused"] += 1
            if "same age" in str(error):
                # the likeliest shape is the grid's last
                less = highest(name, gap, failed, item, B[B < 100])[0]
                assert best > less
                continue
            # what runs off beats every ordinary repair
            assert best >= near - 1e-9
            assert not name.startswith("ara")
            continue
        if model.maximum == "local maximum":
            # an ordinary peak that the limit is above
            assert model.maximum_exists is False
            assert not name.startswith("ara")
            assert best >= model.log_likelihood - 1e-6
            continue
        assert model.maximum in ("verified", "not proven")
        if model.maximum == "verified":
            met["verified"] += 1
            assert 0 <= model.maximum_gap <= 1e-6
            assert best <= model.log_likelihood + 1e-6, (gap, failed, item)
    assert met["verified"] >= 3


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("kind", ["i", "ii"])
def test_the_tail_of_a_large_repair(kind, seed):
    """Past the q that a tail is bounded from, nothing on a fine grid is
    above the bound, and the best likelihood moves the way it is said to."""
    rng = np.random.default_rng([92, seed])
    ways = 0
    for _ in range(40):
        gap, failed, item = small_history(rng)
        if failed.sum() < 2:
            continue
        h = History(gap, failed, item, kind)
        law = limit_law(h)
        if law is None:
            continue
        p = Profile(h)
        for top in (5.0, 25.0, 150.0):
            value, _, _ = p.best_at(np.linspace(top, 4 * top, 9))
            assert value.max() <= tail_ceiling(h, law, top)
            way = tail_way(h, law, top)
            if way is not None:
                ways += 1
                step = np.diff(value) * (1 if way == "up" else -1)
                assert np.all(step > -1e-10)
                # (nearing the limit's value from below, or from above)
                side = (law.value - value) * (1 if way == "up" else -1)
                assert np.all(side > -1e-10)
    assert ways > 5


def test_the_limit_law_is_that_of_two_constant_rates():
    gap, item = np.array([2.0, 1, 4, 3, 5, 1]), np.array([0, 0, 0, 1, 1, 1])
    failed = np.array([1, 1, 0, 1, 1, 1], dtype=bool)
    h = History(gap, failed, item, "i")
    # two first gaps in 5, and three later failures in 11
    want = 2 * np.log(2 / 5) + 3 * np.log(3 / 11) - 5
    assert limit_law(h).value - h.shift == pytest.approx(want, rel=1e-12)


@pytest.mark.parametrize("kind", ["i", "ii", "ara"])
def test_a_ceiling_holds_whatever_it_is_asked(kind):
    """With no value to beat, the ceiling is the highest point of a grid."""
    rng = np.random.default_rng(93)
    name = {"i": "kijima i", "ii": "kijima ii", "ara": "ara 2"}[kind]
    for _ in range(6):
        gap, failed, item = small_history(rng)
        if failed.sum() < 2 or np.unique(gap[failed]).size < 2:
            continue
        h = History(gap, failed, item, kind, 2)
        with np.errstate(all="ignore"):
            found = ceiling(Profile(h), 0.0, -np.inf)
        b = np.geomspace(0.05, 200, 500)[:, None]
        for q in np.linspace(0, 1, 51):
            v = ages(name, gap, item, q)
            with np.errstate(all="ignore"):
                end, ratio = v + gap, np.log1p(gap / v)
                grown = (end / end.max()) ** b * -np.expm1(-b * ratio)
                N = failed.sum()
                value = (
                    N * np.log(b[:, 0] * N / grown.sum(axis=1))
                    + (b[:, 0] - 1) * np.log(end[failed] / end.max()).sum()
                    - N * np.log(end.max())
                    - N
                )
            assert np.nanmax(value) + h.shift <= found.top + 1e-12
        assert found.best <= found.top <= found.best + 1e-6


def test_two_peaks_and_the_higher_is_taken():
    """Renewal data with a second peak far out: the search used to settle on
    whichever its starts led to."""
    rng = np.random.default_rng(94)
    two = 0
    for _ in range(12):
        gap = rng.weibull(1.5, 5)
        x = np.cumsum(gap)
        failed, item = np.ones(5, dtype=bool), np.zeros(5, dtype=int)
        h = History(gap, failed, item, "ara", 2)
        q = np.linspace(-6, 0, 200)
        value = Profile(h).best_at(q)[0]
        inner = value[1:-1]
        ends = [value[0] > value[1], value[-1] > value[-2]]
        peaks = np.sum((inner > value[:-2]) & (inner > value[2:]))
        two += peaks + sum(ends) > 1
        model = ARA.fit(x, m=2)
        assert model.maximum == "verified"
        assert value.max() - h.shift <= model.log_likelihood + 1e-6
    assert two


def refusal(fitter, *args, **options):
    with pytest.raises(NoFiniteMaximumError) as caught:
        fitter.fit(*args, **options)
    return str(caught.value)


def test_one_age_for_every_failure():
    # Gaps of 0.3 and 0.2: with q = 1/3 the second failure is at age 0.3 too
    # (decimals, which no binary number is)
    for fitter, options in MODELS.values():
        said = refusal(fitter, [0.3, 0.5], **options)
        assert "every failure is at the same age" in said
    assert "q = 0.3333" in refusal(GeneralizedRenewal, [0.3, 0.5])
    assert "rho = 0.6667" in refusal(ARA, [0.3, 0.5])
    # an item watched to a higher age, and there is a maximum
    model = ARA.fit([0.3, 0.5, 0.7], i=[1, 1, 2], c=[0, 0, 1])
    assert model.maximum == "verified"
    # a Rayleigh's shape is known
    assert ARA.fit([0.3, 0.5], dist=Rayleigh).maximum == "verified"


def test_no_failure_after_a_repair():
    x, item, c = [3, 9, 5, 9, 1, 9], [1, 1, 2, 2, 3, 3], [0, 1] * 3
    # A rising hazard that the quiet time after the repairs contradicts: an
    # ordinary peak at perfect repair, below the limit
    with pytest.warns(UserWarning, match="A local maximum: a limit"):
        model = GeneralizedRenewal.fit(x, item, c)
    assert model.q < 1e-6 and model.maximum_exists is False
    # First gaps with a falling hazard: no peak at all
    said = refusal(GeneralizedRenewal, [0.1, 9, 1, 9, 100, 101], item, c)
    assert "no item failed again after a repair" in said
    model = ARA.fit(x, item, c)
    assert model.maximum == "verified"
    # They ran on for a moment only: the renewal process of a rising hazard
    x = [3, 3.1, 5, 5.1, 4, 4.1]
    for kijima in ("i", "ii"):
        model = GeneralizedRenewal.fit(x, item, c, kijima=kijima)
        assert model.maximum == "verified"
        # (q as near to its end as a likelihood within 1e-6 has it)
        assert model.q < 1e-6


@pytest.mark.parametrize("name", MODELS)
def test_a_failure_at_the_same_instant_leaves_no_highest_point(name):
    fitter, options = MODELS[name]
    x, item, c = [5, 5, 7, 9, 12, 14], [1, 1, 1, 2, 3, 2], [0, 0, 0, 0, 1, 0]
    model = fitter.fit(x, item, c, **options)
    assert model.maximum == "local maximum"
    assert "Maximum: local." in repr(model)
    again = type(model).from_dict(model.to_dict())
    assert again.maximum == "local maximum" and again._no_highest_point
    # A falling hazard, and a repair ever nearer to perfect
    perfect = [1 - 10.0**-k for k in (3, 6, 9, 12)]
    values = [
        -model._neg_ll([rho if "ara" in name else 1 - rho, 10.0, 0.5])
        for rho in perfect
    ]
    assert np.all(np.diff(values) > 3)
    assert (
        fitter.fit(x, item, c, dist=Rayleigh, **options).maximum == "verified"
    )


def test_a_fit_made_all_the_same_says_so():
    with fit_anyway(), pytest.warns(UserWarning, match="No finite maximum"):
        model = GeneralizedRenewal.fit(
            [0.1, 9, 1, 9, 100, 101], [1, 1, 2, 2, 3, 3], [0, 1] * 3
        )
    assert model.maximum == "no finite maximum" and model.maximum_gap is None


def test_larger_data_are_proven_on_request():
    rng = np.random.default_rng(95)
    gap = 5 * rng.weibull(1.8, (12, 6))
    x, item = gap.cumsum(axis=1).ravel(), np.repeat(np.arange(12), 6)
    c = np.tile([0, 0, 0, 0, 0, 1], 12)
    for fitter, options in MODELS.values():
        model = fitter.fit(x, item, c, **options)
        assert model.maximum == "not proven"
        answer, gap_, point = check_fit(model)
        assert answer.exists and gap_ <= 1e-6 and point is None
    # A point that is not the maximum: a better one is given
    near = GeneralizedRenewal.fit(x, item, c)
    near._mle = np.array([2.0, 5.0, 1.0])
    problem = check_fit(near)[1:]
    assert problem[0] is None or problem[0] <= 1e-6


# -- G1 ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "dist",
    [Weibull, Exponential, Rayleigh, LogNormal, LogLogistic],
    ids=lambda d: d.name,
)
def test_g1_is_a_regression_on_the_place(dist):
    rng = np.random.default_rng(96)
    place = np.tile(np.arange(4.0), 6)
    gap = 5 * 0.9**place * rng.weibull(1.6, 24)
    x, item = gap.reshape(6, 4).cumsum(axis=1).ravel(), np.repeat(range(6), 4)
    c = np.tile([0, 0, 0, 1], 6)
    model = GeneralizedOneRenewal.fit(x, item, c, dist=dist)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    again = type(model).from_dict(model.to_dict())
    assert again.maximum_gap == model.maximum_gap
    # Nothing near it, nor far from it, is higher
    for scale in (0.01, 0.3, 2.0):
        for _ in range(100):
            step = np.exp(scale * rng.normal(size=1 + model.model.params.size))
            at = np.r_[1 + model.q, model.model.params] * step
            if dist is LogNormal:
                at[1] = model.model.params[0] + scale * rng.normal()
            at[0] -= 1
            assert -model._neg_ll(at) <= model.log_likelihood + 1e-6


@pytest.mark.parametrize(
    "dist",
    [Weibull, Exponential, Rayleigh, LogNormal, LogLogistic, Gamma],
    ids=lambda d: d.name,
)
def test_g1_with_no_maximum(dist):
    # Every item fails once and runs on
    x, item, c = [3, 10, 5, 10, 9, 10], [1, 1, 2, 2, 3, 3], [0, 1] * 3
    assert "q runs off" in refusal(
        GeneralizedOneRenewal, x, item, c, dist=dist
    )
    # Gaps of 4, 2 and 1: one life, halved at every repair
    x = [4, 6, 7, 4, 6]
    item = [1, 1, 1, 2, 2]
    if dist in (Exponential, Rayleigh):
        model = GeneralizedOneRenewal.fit(x, item, dist=dist)
        assert model.maximum == "verified"
        return
    assert "concentrates on one time" in refusal(
        GeneralizedOneRenewal, x, item, dist=dist
    )


def test_no_warning_and_no_proof_in_a_bootstrap():
    """A bootstrap's refits need the estimates alone."""
    x, item = [3, 5, 9, 4, 6, 11, 2, 7, 12], [1] * 3 + [2] * 3 + [3] * 3
    model = GeneralizedOneRenewal.fit(x, item)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        low, high = model.param_cb(
            "q", method="bootstrap", n_boot=20, random_state=1
        )
    assert low < model.q < high


# -- with covariates --------------------------------------------------------


def two_groups(rng, items=6, rows=4):
    gap = 5 * rng.weibull(1.7, (items, rows))
    z = np.repeat(np.arange(items) % 2, rows)
    gap[1::2] *= 0.7
    c = np.tile([0] * (rows - 1) + [1], items)
    return gap.cumsum(axis=1).ravel(), z, np.repeat(range(items), rows), c


@pytest.mark.parametrize(
    "fitter, options, name",
    [
        (ProportionalIntensityRenewal, {"kijima": "i"}, "kijima i"),
        (ProportionalIntensityRenewal, {"kijima": "ii"}, "kijima ii"),
        (ProportionalIntensityARA, {"m": 2}, "ara 2"),
    ],
    ids=["kijima i", "kijima ii", "ara 2"],
)
def test_groups_each_with_a_scale(fitter, options, name):
    """A covariate that names two groups gives each a scale of its own, and
    the ceiling is over the sum of the two."""
    rng = np.random.default_rng(97)
    for _ in range(3):
        x, z, item, c = two_groups(rng, 4)
        model = fitter.fit(x, z, item, c, **options)
        assert model.maximum == "verified" and model.maximum_gap <= 1e-6
        # The groups' likelihoods at a common repair and shape, from the grid
        gap = np.concatenate(
            [np.diff(x[item == k], prepend=0) for k in range(4)]
        )
        top = -np.inf
        b = np.geomspace(0.2, 40, 400)[:, None]
        q = np.linspace(0, 1, 201)
        if "kijima" in name:
            q = np.r_[q, np.geomspace(1, 1e6, 200)]
        for each in q:
            v, total = ages(name, gap, item, each), 0.0
            for k in (0, 1):
                own = z == k
                end, start = (v + gap)[own], v[own]
                failed, T = c[own] == 0, end.max()
                with np.errstate(all="ignore"):
                    ratio = np.log1p(gap[own] / start)
                    grown = (end / T) ** b * -np.expm1(-b * ratio)
                    N = failed.sum()
                    total = total + (
                        N * np.log(b[:, 0] * N / grown.sum(axis=1))
                        + (b[:, 0] - 1) * np.log(end[failed] / T).sum()
                        - N * np.log(T)
                        - N
                    )
            top = max(top, np.nanmax(total))
        assert top <= model.log_likelihood + 1e-6
        again = type(model).from_dict(model.to_dict())
        assert again.maximum_gap == model.maximum_gap


def test_covariates_that_do_more_than_name_groups():
    rng = np.random.default_rng(98)
    x, _, item, c = two_groups(rng)
    z = np.repeat(rng.normal(size=6), 4)
    model = ProportionalIntensityARA.fit(x, z, item, c)
    assert model.maximum == "not proven" and model.maximum_gap is None


# -- ARI --------------------------------------------------------------------


def ari_grid(x, item, c, m, power, ratio=1.0):
    """The greatest ARI log-likelihood on a grid of ``rho`` and shapes, the
    scale at its best and each item's intensity times ``ratio``, from the
    definition: the intensity is 0 from where nothing is left of it."""
    ratio = np.broadcast_to(ratio, x.size)
    shapes = np.geomspace(0.1, 15, 120) if power else np.linspace(-1, 1, 121)
    top = -np.inf
    for rho in np.linspace(0, 1, 81):
        for b in shapes:
            if power:
                rate, total = lambda t: b * t ** (b - 1), lambda t: t**b
            else:
                rate = lambda t: np.exp(b * t)  # noqa: E731
                total = lambda t: np.expm1(b * t) / b if b else t  # noqa
            logs, grown, N = 0.0, 0.0, np.sum(c == 0)
            for k in np.unique(item):
                start, past = 0.0, []
                for r in np.flatnonzero(item == k):
                    n = int(min(m, len(past)))
                    R = rho * sum(
                        (1 - rho) ** j * past[-1 - j] for j in range(n)
                    )
                    end = x[r]
                    if c[r] == 0:
                        left = rate(end) - R
                        logs += np.log(left) if left > 0 else -np.inf
                        logs += np.log(ratio[r])
                    elif rate(end) < R:
                        at = R / b if power else R
                        zero = at ** (1 / (b - 1)) if power else np.log(at) / b
                        end = min(max(zero, start), end)
                    grown += ratio[r] * (
                        total(end) - total(start) - R * (end - start)
                    )
                    start = x[r]
                    past.append(rate(x[r]))
                if logs == -np.inf:
                    break
            if np.isfinite(logs):
                top = max(top, logs + N * np.log(N / grown) - N)
    return top


@pytest.mark.parametrize(
    "baseline, m",
    [(CrowAMSAA, 1), (Duane, 2), (CrowAMSAA, np.inf), (CoxLewis, 1)],
    ids=["crow 1", "duane 2", "crow all", "cox-lewis"],
)
def test_ari_is_proven_on_request(baseline, m):
    rng = np.random.default_rng([99, int(min(m, 3))])
    x = 2 * rng.weibull(0.8, (3, 4)).cumsum(axis=1).ravel()
    item, c = np.repeat(range(3), 4), np.tile([0, 0, 0, 1], 3)
    model = ARI.fit(x, item, c, baseline=baseline, m=m)
    assert model.maximum == "not proven"
    answer, gap, point = check_ari(model)
    assert answer.exists and gap <= 1e-6 and point is None
    top = ari_grid(x, item, c, m, baseline is not CoxLewis)
    assert model.log_likelihood - 1 < top <= model.log_likelihood + 1e-6


@pytest.mark.parametrize("groups", [True, False], ids=["groups", "a number"])
def test_ari_with_a_covariate_is_proven_on_request(groups):
    rng = np.random.default_rng(100)
    x = 2 * rng.weibull(0.8, (4, 4)).cumsum(axis=1).ravel()
    item, c = np.repeat(range(4), 4), np.tile([0, 0, 0, 1], 4)
    z = (
        (item % 2).astype(float)
        if groups
        else np.repeat(rng.normal(size=4), 4)
    )
    model = ProportionalIntensityARI.fit(x, z, item, c)
    answer, gap, _ = check_ari(model)
    assert answer.exists and gap <= 1e-6
    ratio = np.exp(z * model.coeffs[0])
    top = ari_grid(x, item, c, 1, True, ratio)
    assert model.log_likelihood - 1 < top <= model.log_likelihood + 1e-6


@pytest.mark.parametrize("baseline", [CrowAMSAA, Duane, CoxLewis])
def test_ari_has_no_maximum_with_every_failure_at_the_end(baseline):
    x, item, c = [9, 9, 9, 7], [1, 1, 2, 3], [0, 0, 0, 1]
    said = refusal(ARI, x, item, c, baseline=baseline)
    assert "every failure is at the last age" in said
    # one failure before it is enough
    model = ARI.fit(
        [9, 9, 8, 9], [1, 1, 2, 2], [0, 0, 0, 1], baseline=baseline
    )
    assert model.maximum in PASSED_CHECKS


# -- a covariate that does more than name groups ----------------------------


@pytest.mark.parametrize(
    "fitter, options, name",
    [
        (ProportionalIntensityRenewal, {"kijima": "i"}, "kijima i"),
        (ProportionalIntensityARA, {"m": 2}, "ara 2"),
    ],
    ids=["kijima i", "ara 2"],
)
def test_a_covariate_that_is_a_number_is_proven_on_request(
    fitter, options, name
):
    rng = np.random.default_rng(101)
    gap = 5 * rng.weibull(1.8, (5, 5))
    x, item = gap.cumsum(axis=1).ravel(), np.repeat(range(5), 5)
    c = np.tile([0, 0, 0, 0, 1], 5)
    z = np.repeat(rng.normal(size=5), 5)
    model = fitter.fit(x, z, item, c, **options)
    assert model.maximum == "not proven"
    answer, short, _ = check_fit(model)
    assert answer.exists and 0 <= short <= 1e-6
    # The model's likelihood, written out, anywhere near or far
    for scale in (0.01, 0.1, 1.0):
        for _ in range(200):
            q, b, g = [
                min(abs(model.params[0] + scale * rng.normal()), 1),
                model.params[2] * np.exp(scale * rng.normal()),
                model.params[3] + scale * rng.normal(),
            ]
            v = ages(name, gap.ravel(), item, q if "kij" in name else 1 - q)
            end, failed = v + gap.ravel(), c == 0
            N = failed.sum()
            grown = np.exp(g * z) @ (end**b - v**b)
            value = N * np.log(b * N / grown) - N + g * z[failed].sum()
            value += (b - 1) * np.log(end[failed]).sum()
            assert value <= model.log_likelihood + 1e-6


def test_the_higher_of_two_peaks_with_a_covariate():
    """A fit is held against the best law at each end of the repair: one was
    at a peak 0.003 below the renewal process (``rho = 1``)."""
    rng = np.random.default_rng(102)
    lower = 0
    for _ in range(12):
        gap = 3 * rng.weibull(1.5, (6, 4))
        x, item = gap.cumsum(axis=1).ravel(), np.repeat(range(6), 4)
        z = np.repeat(rng.normal(size=6), 4)
        model = ProportionalIntensityARA.fit(x, z, item, m=2)
        renewal = WeibullPH.fit(gap.ravel(), z)
        assert model.log_likelihood >= renewal.log_likelihood - 1e-6
        lower += model.params[0] < 1 - 1e-6
    assert lower


# -- the limit law, and the condition ---------------------------------------


@pytest.mark.parametrize(
    "x, q",
    [
        ([1.1, 9.3, 10.2, 12.1, 12.2, 13.8], 1.4463),
        ([1.9, 2.1, 7.9, 9.8, 10.2], 0.0),
    ],
)
def test_an_ordinary_peak_below_the_limit_is_kept(x, q):
    """No best answer, and a fit that is at a peak: it is kept, and says what
    fits better."""
    c = [0] * (len(x) - 1) + [1]
    with pytest.warns(UserWarning, match="^A local maximum: a limit") as said:
        model = GeneralizedRenewal.fit(x, c=c)
    assert "a constant rate for each gap" in str(said[0].message)
    assert model.maximum == "local maximum"
    assert model.q == pytest.approx(q, abs=1e-3)
    assert model.maximum_exists is False
    assert model.maximum_check().status == "none"
    # One rate for the first gap, and one for those after it
    gap, n = np.diff(x, prepend=0), len(x) - 2
    B = -np.log(gap[0]) + n * np.log(n / gap[1:].sum()) - n - 1
    assert B > model.log_likelihood
    far = [
        -model._neg_ll([q, *best_life(gap, c, q)]) for q in (1e30, 1e60, 1e100)
    ]
    assert np.all(np.diff([*far, B]) > 0)


def best_life(gap, c, q):
    """The Weibull that is best for Kijima I at ``q`` (one item)."""
    h = History(gap, np.array(c) == 0, np.zeros(gap.size), "i")
    p = Profile(h)
    b = p.best_at([np.log(q)])[2]
    total = 0.0
    v = q * np.r_[0, np.cumsum(gap)[:-1]]
    with np.errstate(divide="ignore"):
        ratio = np.log1p(gap / v)
    total = np.sum((v + gap) ** b[0] * -np.expm1(-b[0] * ratio))
    return (total / h.N) ** (1 / b[0]), b[0]


def test_two_peaks_by_the_slope_at_shape_one():
    """Theorem 6's data: the best shape is above 1 at perfect repair and below
    it at minimal repair, and at 1 every repair is alike."""
    gap = np.array([1.0, 1, 5, 5, 4])
    h = History(gap, np.array([1, 1, 1, 1, 0]) == 1, np.zeros(5), "ara", 1)
    p = Profile(h)
    value, _, shape = p.best_at([-np.inf, 0.0])
    assert shape[0] > 1 > shape[1]
    flat = 4 * np.log(4 / 16) - 4 + h.shift
    inside, _, _ = p.best_at(np.linspace(-6, 0, 400))
    assert min(value) > inside.min() > flat - 1e-12
    np.testing.assert_allclose(inside.min(), flat, atol=1e-4)


@pytest.mark.parametrize("fitter", [GeneralizedRenewal, ARA])
def test_no_data_are_refused_by_a_count_of_their_times(fitter):
    """One distinct time between failures, and an item that ran longer; or a
    single failure."""
    model = fitter.fit([10, 20, 40], c=[0, 0, 1])
    assert model.maximum == "verified"
    assert GeneralizedOneRenewal.fit([10, 20, 40], c=[0, 0, 1]).maximum == (
        "verified"
    )
    assert ARA.fit([10, 40], c=[0, 1]).maximum == "verified"


def test_a_limit_with_no_trend_is_a_member():
    """The same rate before and after a repair (two failures in 5 and two in
    5): the limit is the Exponential, so some member is as good."""
    gap, item = [2, 3, 3, 2], [1, 1, 2, 2]
    model = GeneralizedRenewal.fit([2, 5, 3, 5], item)
    assert limit_law(
        History(np.array(gap, float), np.ones(4), np.array(item), "i")
    ).c == pytest.approx(0, abs=1e-12)
    assert model.maximum_exists is True


@pytest.mark.parametrize(
    "fitter, options, exists, status",
    [
        (GeneralizedRenewal, {}, True, "proven"),
        (GeneralizedRenewal, {"dist": Gamma}, None, "not known"),
        (GeneralizedOneRenewal, {}, True, "proven"),
        (GeneralizedOneRenewal, {"dist": Gamma}, None, "not known"),
        (ARA, {"m": 2}, True, "proven"),
        (ARI, {}, True, "proven"),
        (ARI, {"baseline": HPP}, True, "exists"),
    ],
)
def test_maximum_exists_and_maximum_check(fitter, options, exists, status):
    x = [3, 5.5, 9, 10, 4, 6, 11, 12, 2, 7, 12.5, 14]
    item, c = np.repeat([1, 2, 3], 4), np.tile([0, 0, 0, 1], 3)
    model = fitter.fit(x, item, c, **options)
    assert model.maximum_exists is exists
    found = model.maximum_check()
    assert found.status == status
    again = type(model).from_dict(model.to_dict())
    assert again.maximum_exists is exists


def test_maximum_exists_with_covariates():
    x = [3, 5.5, 9, 10, 4, 6, 11, 12, 2, 7, 12.5, 14]
    item, c = np.repeat([1, 2, 3], 4), np.tile([0, 0, 0, 1], 3)
    z = np.repeat([0.3, -1.0, 0.8], 4)
    model = ProportionalIntensityARI.fit(x, z, item, c)
    assert model.maximum_exists is True
    assert model.maximum_check().status == "proven"
    model = ProportionalIntensityARA.fit(x, z, item, c, dist=Rayleigh)
    assert model.maximum_exists is True
    model = ProportionalIntensityARA.fit(x, z, item, c)
    assert model.maximum_exists is None
    assert model.maximum_check().status == "proven"


def test_a_failure_at_age_0_is_not_covered():
    model = ARI.fit(
        [0, 4, 7, 3, 9], [1, 1, 1, 2, 2], [0, 0, 1, 0, 1], baseline=CoxLewis
    )
    assert model.maximum_exists is None


def test_a_peak_that_the_search_went_past_is_kept():
    # The likelihood keeps rising toward the law of the first gaps alone,
    # and has an ordinary peak at perfect repair.
    with pytest.warns(UserWarning, match="A local maximum"):
        model = GeneralizedRenewal.fit([10.0, 40.0], c=[0, 1])
    assert model.maximum == "local maximum"
    assert model.maximum_exists is False
    assert model.q < 1e-6


def test_a_long_watch_after_short_gaps_with_a_rayleigh_life():
    # The likelihood still rises at q = 100, and is highest near q = 1874
    x, c = np.cumsum([1] + [0.1] * 6 + [1000.0]), [0] * 7 + [1]
    data = handle_xicn(x, None, c, None)
    problem = RepairProblem(data, Rayleigh, "i", 1.0)
    assert np.exp(problem._rayleigh_top()) > 1874
    gap, better = problem.shortfall(problem.value(100.0, 2.0))
    assert gap is None and 1800 < better[0] < 1950
    model = GeneralizedRenewal.fit(x, c=c, dist=Rayleigh)
    assert model.maximum == "verified"
    assert model.log_likelihood == pytest.approx(-52.359, abs=1e-3)


@pytest.mark.parametrize("kind", ["i", "ii"])
def test_a_rayleighs_likelihood_falls_from_its_top_on(kind):
    rng = np.random.default_rng(1701)
    for _ in range(100):
        x, item, c = [], [], []
        for k in range(rng.integers(1, 4)):
            spread = rng.choice([0.5, 2.0, 4.0])
            gap = np.exp(rng.normal(0, spread, rng.integers(2, 8)))
            x += np.cumsum(gap).tolist()
            item += [k] * gap.size
            c += [0] * (gap.size - 1) + [1]
        data = handle_xicn(x, item, c, None)
        problem = RepairProblem(data, Rayleigh, kind, 1.0)
        top = problem._rayleigh_top()
        assert np.isfinite(top)
        value = problem.p.best_at(top + np.linspace(0, 30, 61))[0]
        assert np.all(np.diff(value) < 1e-9)


@pytest.mark.parametrize(
    "load, low, peak",
    [
        (load_mettas_and_zhao, (0.00195, -210.4455), (0.1065, -210.3065)),
        (load_g1_kaminskiy_krivtsov, (0.0983, -47.2805), (17.1, -45.2553)),
    ],
)
def test_perfect_repair_is_a_peak_of_its_own_on_published_data(
    load, low, peak
):
    d = load()
    item, c = (d[k] if k in d else None for k in ("i", "c"))
    data = handle_xicn(d["x"], item, c, None)
    p = RepairProblem(data, Weibull, "i", 1.0)
    q = np.array([0.0, 1e-9, 1e-6, low[0], peak[0]])
    with np.errstate(divide="ignore"):
        value = p.p.best_at(np.log(q))[0] - p.h.shift
    assert np.all(np.diff(value[:4]) < 0) and value[4] > value[0]
    assert value[3] == pytest.approx(low[1], abs=1e-3)
    assert value[4] == pytest.approx(peak[1], abs=1e-3)


def test_a_rounding_share_that_is_too_large_gives_no_ceiling():
    h = History([1.0, 2.0, 3.0], [True, True, False], [0, 0, 0], "i")
    p = Profile(h)
    at = p.ends([1e13])[1]
    assert not np.isfinite(p.error(at, np.array([1.5]), np.zeros(1))[0])


@pytest.mark.parametrize("dist", [LogNormal, LogLogistic])
def test_one_item_has_no_best_kijima_fit_with_a_hazard_that_falls(dist):
    # Theorem 17: the way out, whatever the data
    gap = np.array([4.0, 2.5, 6.0, 1.0, 3.0])
    x, c = gap.cumsum(), [0, 0, 0, 0, 1]
    model = GeneralizedRenewal.fit(x, c=c, dist=dist)
    assert model.maximum == "local maximum" and model.q < 1e6
    assert model.maximum_exists is False
    value = []
    for q in (1e3, 1e8, 1e16, 1e32):
        life = [4.0, q]
        if dist is LogNormal:
            life = [np.log(4.0), (np.log(q) / q) ** 0.5]
        value.append(-model._neg_ll([q, *life]))
    assert np.all(np.diff(value) > 4) and value[-1] > model.log_likelihood
    assert ARA.fit(x, c=c, dist=dist).maximum_exists is None


@pytest.mark.parametrize("fitter", [GeneralizedRenewal, ARA])
def test_other_lives_are_refused_on_a_proof_and_not_by_a_count(fitter):
    # Two parameters, and one distinct time between failures
    model = fitter.fit([10.0, 20.0, 40.0], c=[0, 0, 1], dist=Gamma)
    assert model.maximum == "not proven"
    for x, c in (([10.0, 20.0], [0, 0]), ([10.0, 12.0], [0, 1])):
        said = refusal(fitter, x, c=c, dist=Gamma)
        assert "the life concentrates on one age" in said


# -- what is fitted is the theorem's likelihood ------------------------------

HISTORY = ([3, 5.5, 9, 10, 4, 6, 11, 12], [1] * 4 + [2] * 4, [0, 0, 0, 1] * 2)


@pytest.mark.parametrize("fitter", [ARA, GeneralizedRenewal])
def test_a_life_is_known_by_what_it_is_and_not_by_its_name(fitter):
    own = CustomDistribution(
        "Weibull",
        lambda x, *p: p[1] * anp.log(1 + (x / p[0]) ** 2),
        ["alpha", "beta"],
        ((0, None), (0, None)),
        (0, np.inf),
    )
    x, item, c = HISTORY
    model = fitter.fit(x, item, c, dist=own)
    assert model.maximum != "verified" and model.maximum_exists is None
    assert model.maximum_check().status == "not known"


@pytest.mark.parametrize(
    "fitter", [ARA, ARI, GeneralizedRenewal, GeneralizedOneRenewal]
)
def test_other_kinds_of_rows_are_refused_before_anything_is_claimed(fitter):
    x, item, c = HISTORY
    with pytest.raises(ValueError, match="only supports exact"):
        fitter.fit([[0, 5], [5, 10]], [1, 1], c=[2, 2], n=[1, 2])
    with pytest.raises(ValueError, match="stands for one event"):
        fitter.fit(x, item, c, n=[2] * 8)
    with pytest.raises(ValueError, match="single observation window"):
        fitter.fit(x, item, c, tl=[0, 4, 6, 9, 0, 4, 6, 11])


@pytest.mark.parametrize(
    "fitter", [ARA, ARI, GeneralizedRenewal, GeneralizedOneRenewal]
)
def test_items_that_entered_late_are_as_new_when_they_did(fitter):
    x, item, c = HISTORY
    late = np.array([1.0] * 4 + [2.0] * 4)
    model = fitter.fit(x, item, c, tl=late)
    same = fitter.fit(x - late, item, c)
    assert model.maximum_exists is same.maximum_exists is True
    assert model.log_likelihood == pytest.approx(same.log_likelihood)


def test_covariates_that_change_are_refused_and_spare_ones_left_out():
    x, item, c = HISTORY
    Z = [[0], [1], [1], [1], [0], [0], [1], [1]]
    with pytest.raises(ValueError, match="change between its rows"):
        ProportionalIntensityARA.fit(x, Z, item, c)
    # (a second column that the first makes up: its coefficient is not
    # estimated, and the proof is of the model without it)
    one = ProportionalIntensityARA.fit(x, [[0]] * 4 + [[1]] * 4, item, c)
    two = ProportionalIntensityARA.fit(x, [[0, 0]] * 4 + [[1, 2]] * 4, item, c)
    assert one.maximum == two.maximum == "verified"
    assert one.log_likelihood == pytest.approx(two.log_likelihood)


def test_a_peak_with_no_upper_limit_above_it_is_said_to_be_one():
    # (one item with a LogNormal life; two failures at one instant)
    with pytest.warns(UserWarning, match="no highest point.*very old item"):
        GeneralizedRenewal.fit(
            [4, 6.5, 12.5, 13.5, 16.5], c=[0, 0, 0, 0, 1], dist=LogNormal
        )
    with pytest.warns(UserWarning, match="no highest point.*same instant"):
        ARA.fit([5, 5, 7, 9, 12, 14], [1, 1, 1, 2, 3, 2], [0, 0, 0, 0, 1, 0])


# -- a hair from an edge, "none" is said only where it is so -----------------

HAIRS = (-1e-3, -1e-9, -1e-13, 1e-13, 1e-9, 1e-3)


@pytest.mark.parametrize("size", [1.0, 1e6, 1e12])
@pytest.mark.parametrize("hair", HAIRS)
def test_a_hair_from_one_age_is_not_one_age(size, hair):
    # Two items that failed first at one time, or a hair from it, and ran
    # on: every failure at one age has no maximum, two ages have
    other = size * (1 + hair)
    assert other != size
    for x2, exists in ((size, False), (other, True)):
        x = [size, 1.5 * size, x2, x2 + size / 2]
        item, c = [1, 1, 2, 2], [0, 1, 0, 1]
        data = handle_xicn(x, item, c, None)
        found = RepairProblem(data, Weibull, "ara", 1.0).has_maximum()
        assert found.exists is exists
        # (Kijima: not refused for that)
        found = RepairProblem(data, Weibull, "i", 1.0).has_maximum()
        assert ("one age" in found.why) is not exists
        for dist in (Gamma, LogNormal):
            found = OtherLife(data, dist, "ara", 1.0).has_maximum()
            assert found.exists is (None if exists else False)
        # (Kijima: none either way, as no item failed again after a repair)
        found = OtherLife(data, LogNormal, "i", 1.0).has_maximum()
        assert found.exists is False
        assert ("one age" in found.why) is not exists
        assert ("failed again" in found.why) is exists


@pytest.mark.parametrize("size", [1.0, 1e6, 1e12])
@pytest.mark.parametrize("hair", [0.0, *HAIRS])
@pytest.mark.parametrize("kind", ["i", "ii"])
def test_a_hair_from_no_trend_none_is_said_only_below_the_limit(
    size, hair, kind
):
    # The rate after a repair is that before it, or nearly: the limit is a
    # member of the family, or a hair above or below one
    gap = np.array([1, 3, 2, 2, 2, 2, 1, 3]) * size
    gap[1] *= 1 + hair
    x = np.r_[gap[:4].cumsum(), gap[4:].cumsum()]
    data = handle_xicn(x, [1] * 4 + [2] * 4, [0, 0, 0, 1] * 2, None)
    problem = RepairProblem(data, Weibull, kind, 1.0)
    found = problem.has_maximum()
    limit = limit_law(problem.h).found
    grid = np.r_[-np.inf, np.linspace(-20, 40, 1201)]
    highest = problem.p.best_at(grid)[0].max()
    if highest > limit + 1e-7:
        assert found.exists is not False
    if found.exists is False:
        assert highest < limit


@pytest.mark.parametrize("size", [1.0, 1e6, 1e12])
@pytest.mark.parametrize("hair", [-1e-3, -1e-9, -1e-13])
def test_a_hair_before_the_last_age_ari_has_a_maximum(size, hair):
    for last, exists in ((size, False), (size * (1 + hair), True)):
        data = handle_xicn([last, size, size], [1, 1, 2], [0, 1, 0], None)
        assert ari_has_maximum(data, CrowAMSAA).exists is exists


@pytest.mark.parametrize("size", [1.0, 1e6, 1e12])
@pytest.mark.parametrize("hair", HAIRS)
def test_a_hair_from_one_stretched_life_g1_is_not_refused(size, hair):
    for second, exists in ((size, False), (size * (1 + hair), True)):
        gap = [size, size / 2, second, size / 2]
        problem = G1Problem(
            gap, np.array([0, 1, 0, 1]), np.ones(4, dtype=bool), Weibull
        )
        found = problem.has_maximum().exists
        # (closer than rounding can tell: not known, and so not refused)
        assert found is exists or (exists and abs(hair) < 1e-12 and not found)
        assert found is not False or not exists


@pytest.mark.parametrize("fitter", [GeneralizedRenewal, ARA])
def test_an_exponential_life_is_proven_with_failures_at_one_instant(fitter):
    x, item, c = [2, 2, 5, 9, 3, 8], [1, 1, 1, 1, 2, 2], [0, 0, 0, 1, 0, 1]
    model = fitter.fit(x, item, c, dist=Exponential)
    assert model.maximum == "verified" and model.maximum_exists is True
    assert model.log_likelihood == pytest.approx(4 * np.log(4 / 17) - 4)


class _OwnPowerLaw(type(CrowAMSAA)):  # type: ignore[misc]
    """A user's own rate, that is still called a Crow-AMSAA."""

    def cif(self, x, *params):
        return 1.0 * super().cif(x, *params)


def _own_baseline():
    own = _OwnPowerLaw()
    own.__dict__.update(vars(CrowAMSAA))
    return own


@pytest.mark.parametrize("seed", range(100, 106))
@pytest.mark.parametrize(
    "fitter, options",
    [*MODELS.values(), (GeneralizedOneRenewal, {}), (ARI, {})],
    ids=[*MODELS, "g1", "ari"],
)
def test_nothing_is_claimed_for_a_law_of_the_users_own(fitter, options, seed):
    # (called a Weibull, and not one: the best of these fits was not found)
    law = Halved("Weibull")
    options = {**options, "dist": law}
    if fitter is ARI:
        options = {"baseline": _own_baseline()}
    rng = np.random.default_rng(seed)
    x = np.cumsum(np.round(rng.weibull(1.5, 12) * 10 + 0.5, 2))
    model = fitter.fit(x, **options)
    assert model.maximum != "verified" and model.maximum_gap is None
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"


@pytest.mark.parametrize(
    "fitter",
    [
        ProportionalIntensityRenewal,
        ProportionalIntensityARA,
        ProportionalIntensityG1Renewal,
    ],
)
def test_nothing_is_claimed_with_covariates_either(fitter):
    rng = np.random.default_rng(100)
    gap = np.round(rng.weibull(1.5, (4, 6)) * 10 + 0.5, 2)
    x, item = gap.cumsum(axis=1).ravel(), np.repeat(np.arange(4), 6)
    Z = np.repeat([[0.1], [-0.1], [0.1], [-0.1]], 6, axis=0)
    model = fitter.fit(x, Z, item, dist=Halved("Weibull"))
    assert model.maximum != "verified" and model.maximum_exists is None
    assert model.maximum_check().status == "not known"


def test_a_law_of_the_users_own_is_not_refused_as_a_weibull_is():
    # Every failure at one age: no Weibull is the best, and this law is
    # a mixture that never gathers there
    x, item, c = [10.0, 14, 10, 13], [1, 1, 2, 2], [0, 1, 0, 1]
    refusal(ARA, x, item, c)
    model = ARA.fit(x, item, c, dist=Halved("Weibull"))
    assert model.maximum_exists is None


def test_a_count_refuses_no_regression_with_another_life():
    # Two parameters, a repair and a coefficient, one time between failures
    x, item, c = [10.0, 20, 40, 10, 30], [1, 1, 1, 2, 2], [0, 0, 1, 0, 1]
    Z = [[0.0]] * 3 + [[1.0]] * 2
    model = ProportionalIntensityARA.fit(x, Z, item, c, dist=Gamma)
    assert model.maximum_exists is None and np.isfinite(model.log_likelihood)


# -- a move to a higher point ------------------------------------------------

AT_THE_END = {
    # every event at its item's last age, and a repair seen by a second
    # failure at that instant
    "own": ([10, 10, 10, 6, 6, 6, 13, 13, 13], [1] * 3 + [2] * 3 + [3] * 3),
    "common": ([10.0] * 9, [1] * 3 + [2] * 3 + [3] * 3),
}


@pytest.mark.parametrize("data", AT_THE_END)
@pytest.mark.parametrize("name", [*MODELS, "ari"])
@pytest.mark.parametrize("covariate", [False, True])
def test_events_at_the_end_of_the_watch_lead_a_fit_nowhere(
    name, data, covariate
):
    x, item = AT_THE_END[data]
    c = [0, 0, 1] * 3
    fitter, options = MODELS.get(name, (ARI, {}))
    args = [item, c]
    if covariate:
        fitter = {
            GeneralizedRenewal: ProportionalIntensityRenewal,
            ARA: ProportionalIntensityARA,
            ARI: ProportionalIntensityARI,
        }[fitter]
        args = [np.repeat([[0.3], [2.0], [1.1]], 3, axis=0), *args]
    try:
        model = fitter.fit(x, *args, **options)
    except NoFiniteMaximumError:
        return
    # kept at an ordinary peak, and said to be one; or a best answer (ARI)
    assert model.q < 1e6 if "kijima" in name else 0 <= model.rho <= 1
    assert np.all(np.isfinite(model._mle)) and np.max(model._mle) < 1e6
    if name != "ari":
        assert model.maximum == "local maximum"
        assert model.maximum_exists is False
    elif data == "common":
        pytest.fail("a baseline that gathers at the end was fitted")


@pytest.mark.parametrize(
    "fitter", [ProportionalIntensityARA, ProportionalIntensityRenewal]
)
def test_a_fit_moves_to_a_peak_and_not_along_a_run_off(fitter, monkeypatch):
    # A higher point from which the way leads nowhere is not taken
    x, item, c = HISTORY
    x, item = np.r_[x, np.add(x[:4], 1)], [*item, 3, 3, 3, 3]
    Z = np.repeat([[0.3], [2.0], [1.1]], 4, axis=0)
    plain = fitter.fit(x, Z, item, [*c, 0, 0, 0, 1])
    far = np.array(plain._mle) * [1, 1, 1e5, 1]
    monkeypatch.setattr(EndsOfRepair, "higher", lambda *a: far)
    monkeypatch.setattr(
        fitter, "_polish_unverified", staticmethod(lambda n, at, *a: at)
    )
    again = fitter.fit(x, Z, item, [*c, 0, 0, 0, 1])
    assert again._mle[2] < 1e3


# -- what a user meets -------------------------------------------------------


@pytest.mark.parametrize("length", [12.3, 1.1, 35.4, 28.3, 0.7, 10.0])
@pytest.mark.parametrize(
    "fitter, options",
    [
        *MODELS.values(),
        (GeneralizedOneRenewal, {}),
        (ARA, {"dist": Gamma}),
        (GeneralizedOneRenewal, {"dist": LogNormal}),
    ],
)
def test_equal_gaps_are_equal_whatever_their_last_digits(
    fitter, options, length
):
    # 3 * 12.3 is 36.900000000000006. Nothing is warned of beside the refusal
    x = [length, 2 * length, 3 * length]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        said = refusal(fitter, x, c=[0, 0, 1], **options)
        refusal(fitter, [*x, 4 * length], **options)
    assert "concentrates on one" in said


def test_gaps_that_double_but_for_their_rounding_are_one_stretched_life():
    said = refusal(GeneralizedOneRenewal, [1.1, 3.3, 7.7, 16.5])
    assert "concentrates on one" in said
    model = GeneralizedOneRenewal.fit([1.1, 3.3, 7.701, 16.5])
    assert model.maximum == "verified"


@pytest.mark.parametrize("kijima", ["i", "ii"])
def test_a_peak_just_beside_perfect_repair_is_found(kijima):
    # With a shape below 1 the likelihood rises from q = 0, to a peak at 1e-4
    x = [0.5, 6.17, 20.63, 25.21, 2.69, 3.5, 10.79, 2.93, 12.28, 12.36, 13.33]
    item = [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 2]
    c = [0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1]
    with pytest.warns(UserWarning, match=r"minimal repair \(q = 1\) is like"):
        model = GeneralizedRenewal.fit(x, item, c, kijima=kijima)
    assert model.maximum == "local maximum" and 1e-6 < model.q < 1e-3
    assert model.log_likelihood == pytest.approx(-22.363, abs=1e-3)


def test_a_local_maximum_has_no_likelihood_ratio():
    # Minimal repair is likelier than the peak that is kept
    x = load_g1_kaminskiy_krivtsov()["x"]
    with pytest.warns(UserWarning, match="likelier, by 0.08"):
        model = GeneralizedRenewal.fit(x, kijima="ii")
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        text = repr(model)
    assert "Repair test: not available" in text and "p =" not in text
    assert "Maximum: local. The likelihood has no highest point" in text
    assert model.summary().loc["q"].isna().tolist() == [False] + [True] * 3
    with pytest.warns(UserWarning, match="repair test is not available"):
        tests = model.repair_test()
    assert not tests.perfect.available and not tests.minimal.available
    with pytest.raises(ValueError, match="no likelihood-ratio bound"):
        model.param_cb("q", method="lr")
    assert np.all(np.isfinite(model.param_cb("alpha")))


#: The first item failed twice at 1.8: item, ages of its failures, the end
FAILED_AGAIN_AT_ONCE = [
    ([1.8, 1.8, 15.4], 19.4),
    ([4.6, 12.8, 24.8, 36.7, 47.7, 53.8, 59.7, 68.4], 70.5),
]


@pytest.mark.parametrize(
    "kijima, low, high", [("i", 0.02, 0.03), ("ii", 0.05, 0.1)]
)
def test_an_ordinary_peak_is_looked_for_beside_a_failure_at_once(
    kijima, low, high
):
    """These were refused: the search ran off, and the starts of the look for
    a peak were fits of the life to all rows, the one of no length too, which
    no life can be fitted to, so there were none. By Kijima I the peak was
    also between the repairs that the look started from."""
    x = [age for ages, end in FAILED_AGAIN_AT_ONCE for age in [*ages, end]]
    item = [k for k, (ages, _) in enumerate(FAILED_AGAIN_AT_ONCE)]
    i = np.repeat(item, [len(ages) + 1 for ages, _ in FAILED_AGAIN_AT_ONCE])
    c = np.concatenate(
        [[0] * len(ages) + [1] for ages, _ in FAILED_AGAIN_AT_ONCE]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = GeneralizedRenewal.fit(x, i=i, c=c, kijima=kijima)
    assert model.maximum == "local maximum" and low < model.q < high

    def log_likelihood(q, alpha, beta):
        total = 0.0
        for ages, end in FAILED_AGAIN_AT_ONCE:
            age, before = 0.0, 0.0
            for at in [*ages, end]:
                to = age + at - before
                total -= (to / alpha) ** beta - (age / alpha) ** beta
                if at != end:
                    total += np.log(beta / alpha * (to / alpha) ** (beta - 1))
                kept = q * to if kijima == "ii" else age + q * (at - before)
                age, before = kept, at
        return total

    peak = np.array([model.q, *model.model.params])
    value = log_likelihood(*peak)
    assert value == pytest.approx(-model.neg_ll(), rel=1e-9)
    # lower on every side
    steps = np.array(np.meshgrid(*[[-1, 0, 1]] * 3)).reshape(3, -1).T
    for step in steps[np.any(steps != 0, axis=1)]:
        assert log_likelihood(*(peak * np.exp(0.02 * step))) < value


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1.0 / 0.00158, 1e3])
def test_simultaneous_failure_peak_is_unit_invariant(scale):
    # Issue #2489: item 0 fails twice at the same instant, so every start can
    # dive to -inf in a small time unit; _multistart must hand off to
    # _judge_maximum, and _aged_starts must skip the zero-length row (x == tl)
    # so the ordinary peak is recovered in every time unit.
    x = np.array(
        [
            0.00189442,
            0.00500702,
            0.00500702,
            0.00589656,
            0.00792212,
            0.0092035,
            0.00928882,
            0.0099303,
            0.00121818,
            0.00139356,
            0.00140936,
            0.00386784,
            0.00391682,
            0.00535778,
            0.00761718,
            0.00242372,
            0.00343334,
            0.00577174,
        ]
    )
    i = [0] * 8 + [1] * 7 + [2] * 3
    c = [0] * 17 + [1]

    with pytest.warns(UserWarning, match="A local maximum"):
        model = GeneralizedRenewal.fit(x * scale, i=i, c=c, kijima="i")
    assert model.maximum == "local maximum"
    assert model.maximum_exists is False
    assert model.params[0] == pytest.approx(0.553255, abs=1e-4)
    assert model.params[1] / scale == pytest.approx(0.00225675, rel=1e-4)
    assert model.params[2] == pytest.approx(1.558401, abs=1e-4)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e3])
@pytest.mark.parametrize(
    "items",
    [
        [
            [0.326, 0.326, 3.786, 4.111],
            [0.087, 2.492, 2.836, 3.414],
            [1.975, 4.346],
        ],
        [
            [0.716, 0.716],
            [0.13, 1.251, 1.838, 4.486],
            [1.486, 1.672, 1.832, 9.403],
        ],
    ],
)
def test_a_refit_that_ends_at_an_infinite_likelihood_is_left_out(items, scale):
    """The first item fails twice at one instant, and no ordinary peak is
    found. A bootstrap's refit (``fit_anyway``) of such data has no estimates:
    it is refused, and so counted, and not kept where its search stopped."""
    x = np.concatenate([[*ages, ages[-1] + 0.5] for ages in items]) * scale
    i = np.repeat(range(3), [len(ages) + 1 for ages in items])
    c = np.concatenate([[0] * len(ages) + [1] for ages in items])
    with fit_anyway(), pytest.raises(NoFiniteMaximumError, match="no maximum"):
        GeneralizedRenewal.fit(x, i=i, c=c, kijima="i")
