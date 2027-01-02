"""``JelinskiMoranda``: a whole number of faults, each found at the same
rate.

- The likelihood against a sum written out here, the rate's closed form
  for a given number of faults, and the estimate against a search over
  every whole number.
- The condition for a finite estimate against the profile likelihood
  itself, and its refusal.
- A published fit: the Naval Tactical Data System (NTDS) data of
  Jelinski and Moranda (1972), the 26 failures of the production phase.
  The data and the fit are as tabulated by Liu, Xu and Zhou
  (arXiv:1503.00094, Tables 1 and 5), who give the maximum-likelihood
  estimate with the number of faults taken as a real number: N =
  31.2159, phi = 0.006849 (and quote 31.2 from an earlier text). That
  estimate is reproduced here to every digit they print; the model's own
  estimate is the better of the two whole numbers beside it.
- The likelihood-ratio bounds, recovery from simulated campaigns (seeds
  fixed before the results were seen), saving and loading.
"""

import warnings
from fractions import Fraction

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.special import gammaln

import surpyval as sp
from surpyval.recurrent import JelinskiMoranda, JelinskiMorandaModel

#: Days between the 26 failures of the NTDS production phase (Jelinski
#: and Moranda 1972; as tabulated in arXiv:1503.00094, Table 1)
NTDS = [
    9, 12, 11, 4, 7, 2, 5, 8, 5, 7, 1, 6, 1,
    9, 4, 1, 3, 3, 6, 1, 11, 33, 7, 91, 2, 1,
]  # fmt: skip

TIMES = np.array([3.0, 8, 12, 20, 25, 33, 41, 47, 58, 70, 81, 99])


def _direct(gaps, N, phi, since_last=0.0):
    """The log-likelihood written out: each gap exponential with rate
    phi (N - i + 1), and no failure in ``since_last`` at the rate left."""
    total = 0.0
    for i, gap in enumerate(gaps, start=1):
        rate = phi * (N - i + 1)
        total += np.log(rate) - rate * gap
    return total - phi * (N - len(gaps)) * since_last


def _simulate(rng, N, phi, end=None, failures=None):
    """One campaign: the ordered lives of N faults, each exponential
    with rate phi, seen to a time or to a number of failures."""
    lives = np.sort(rng.exponential(1.0 / phi, N))
    if failures is not None:
        return lives[:failures], None
    return lives[lives <= end], end


def test_likelihood_is_the_sum_written_out():
    model = JelinskiMoranda.fit(TIMES)
    gaps = np.diff(TIMES, prepend=0.0)
    assert model.log_likelihood == pytest.approx(
        _direct(gaps, model.N, model.phi), rel=1e-13
    )
    for N in (12, 13, 15, 40, 1000):
        # the closed form of the rate given N: n over the fault-time tested
        phi = 12 / sum((N - i) * g for i, g in enumerate(gaps))
        assert model.profile_likelihood(N) == pytest.approx(
            _direct(gaps, N, phi), rel=1e-13
        )
        for other in (0.9 * phi, 1.1 * phi):
            assert _direct(gaps, N, other) < _direct(gaps, N, phi)
    assert model.profile_likelihood(11) == -np.inf
    # the limit of many faults is a constant rate n / T
    limit = 12 * np.log(12 / 99.0) - 12
    assert model.profile_likelihood(np.inf) == pytest.approx(limit, rel=1e-14)
    assert model.profile_likelihood(1e13) == pytest.approx(limit, abs=1e-9)


def test_end_of_testing_enters_the_likelihood():
    x = np.append(TIMES, 130.0)
    c = [0] * 12 + [1]
    model = JelinskiMoranda.fit(x, c)
    gaps = np.diff(TIMES, prepend=0.0)
    assert model.T == 130.0
    assert model.log_likelihood == pytest.approx(
        _direct(gaps, model.N, model.phi, since_last=31.0), rel=1e-13
    )
    # 31 more days without a failure: fewer faults left than without them
    assert model.N <= JelinskiMoranda.fit(TIMES).N
    as_gaps = JelinskiMoranda.fit(np.append(gaps, 31.0), c, gaps=True)
    assert (as_gaps.N, as_gaps.phi) == (model.N, model.phi)
    shuffled = JelinskiMoranda.fit(x[::-1], c[::-1])
    assert (shuffled.N, shuffled.phi) == (model.N, model.phi)


@pytest.mark.parametrize("seed", range(8))
def test_estimate_is_the_best_whole_number(seed):
    rng = np.random.default_rng(seed)
    times, end = _simulate(rng, 30, 0.02, end=120.0)
    stats_ok = times.mean() < (times.size + 1) * end / (2 * times.size)
    if not stats_ok:
        with pytest.raises(ValueError, match="no reliability growth"):
            JelinskiMoranda.fit(np.append(times, end), [0] * times.size + [1])
        return
    model = JelinskiMoranda.fit(np.append(times, end), [0] * times.size + [1])
    N = np.arange(times.size, 5000)
    profile = model.profile_likelihood(N)
    assert model.N == N[np.argmax(profile)]
    # the profile rises and then falls, so the bounds are an interval
    rising = np.diff(profile) > 0
    assert not np.any(rising[np.argmax(~rising) :])
    assert model.phi == pytest.approx(
        times.size / (model.N * end - model.K), rel=1e-14
    )


def test_finite_estimate_condition_is_where_the_profile_turns():
    # Just inside and just outside the condition mean(t) < (n + 1) T /
    # (2 n) = 6 (n = 5, T = 10, the test ending at the last failure):
    # inside, the profile comes down to its limit; outside it climbs to
    # it for ever.
    for shift, finite in ((-0.02, True), (0.02, False)):
        t = np.array([1.0, 3.5, 6.5, 9.0, 10.0])
        t[:4] += shift * 5 / 4  # the mean moves by shift
        assert (t.mean() < 6.0) == finite
        gaps = np.diff(t, prepend=0.0)
        K = float(np.sum(np.arange(5) * gaps))
        # (to 1e6 faults: beyond, the profile's steps are below the
        # rounding of a sum of five logs)
        N = np.unique(np.round(np.geomspace(5, 1e6, 4000)))
        profile = 5 * np.log(5 / (N * 10.0 - K)) + np.array(
            [np.sum(np.log(v - np.arange(5))) for v in N]
        )
        limit = 5 * np.log(5 / 10.0)
        if finite:
            assert profile.max() > limit and np.isfinite(N[profile.argmax()])
            assert JelinskiMoranda.fit(t).N == N[profile.argmax()]
        else:
            assert np.all(np.diff(profile) > 0) and profile.max() < limit
            with pytest.raises(ValueError, match="no reliability growth"):
                JelinskiMoranda.fit(t)


def test_no_growth_is_refused_saying_what_to_do():
    # evenly spread failures: a constant rate
    t = np.arange(1.0, 21.0)
    with pytest.raises(ValueError) as error:
        JelinskiMoranda.fit(t)
    message = str(error.value)
    assert "show no reliability growth" in message
    assert "the 20 failures' mean time, 10.5, is not earlier than" in message
    assert "(n + 1) T / (2 n) = 10.5 (T = 20" in message
    assert "N has no estimate" in message
    assert "HPP" in message and "GoelOkumoto" in message


def test_ntds_published_fit():
    assert len(NTDS) == 26 and sum(NTDS) == 250
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    n, T, K = 26, 250.0, model.K
    assert K == sum(i * g for i, g in enumerate(NTDS))

    # The estimate with N a real number, as published: 31.2159, 0.006849
    def negative_profile(N):
        return -(
            n * np.log(n / (N * T - K)) + gammaln(N + 1) - gammaln(N - n + 1)
        )

    real = minimize_scalar(
        negative_profile,
        bounds=(26.001, 200.0),
        method="bounded",
        options={"xatol": 1e-10},
    )
    assert round(real.x, 4) == 31.2159
    assert round(n / (real.x * T - K), 6) == 0.006849
    # and the model's, the better whole number beside it
    assert model.N == 31
    assert model.profile_likelihood(31) > model.profile_likelihood(32)
    assert model.phi == pytest.approx(26 / (31 * 250.0 - K), rel=1e-15)
    assert model.remaining_faults() == 5
    assert model.current_rate() == pytest.approx(5 * model.phi)
    # 34 faults were found in the end (8 more in the later phases)
    lower, upper = model.param_cb("N")
    assert lower == 26 and upper >= 34


def test_bounds_are_the_likelihood_ratio_sets():
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    best = model.profile_likelihood(model.N)
    for alpha_ci, quantile in (
        (0.05, 3.841458820694124),
        (0.5, 0.454936423119572),
    ):
        lower, upper = model.param_cb("N", alpha_ci=alpha_ci)
        N = np.arange(26, 2000)
        inside = N[2 * (best - model.profile_likelihood(N)) <= quantile]
        assert (lower, upper) == (inside.min(), inside.max())
        left = model.remaining_faults_cb(alpha_ci=alpha_ci)
        assert tuple(left) == (lower - 26, upper - 26)
        # phi: on a fine grid, the best whole N for each phi
        phi_lo, phi_hi = model.param_cb("phi", alpha_ci=alpha_ci)
        for edge in (phi_lo, phi_hi):
            Ns = np.arange(26, 20000)
            values = (
                26 * np.log(edge)
                + gammaln(Ns + 1.0)
                - gammaln(Ns - 25.0)
                - edge * (Ns * 250.0 - model.K)
            )
            assert 2 * (best - values.max()) == pytest.approx(
                quantile, abs=1e-6
            )
        assert phi_lo < model.phi < phi_hi
    # one-sided: the two-sided bound at twice the tail
    assert model.param_cb("N", 0.05, "upper") == model.param_cb("N", 0.1)[1]
    assert model.param_cb("N", 0.05, "lower") == model.param_cb("N", 0.1)[0]


def test_rate_and_mtbf_bounds():
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    best = model.profile_likelihood(model.N)
    lower, upper = model.current_rate_cb()
    # no fault left (N = 26) is inside the bounds on N, so 0 is a rate
    assert model.param_cb("N")[0] == 26 and lower == 0.0
    assert model.current_rate() < upper
    # at the upper bound the best split of the rate over the faults left
    left = np.arange(1, 200000)
    values = (
        26 * np.log(upper / left)
        + gammaln(26 + left + 1.0)
        - gammaln(left + 1.0)
        - (upper / left) * ((26 + left) * 250.0 - model.K)
    )
    assert 2 * (best - values.max()) == pytest.approx(
        3.841458820694124, abs=1e-6
    )
    np.testing.assert_allclose(model.mtbf_cb(), [1 / upper, np.inf])
    assert model.mtbf_cb(bound="lower") == pytest.approx(
        1 / model.current_rate_cb(bound="upper")
    )
    assert model.mtbf() == pytest.approx(1 / model.current_rate())
    assert model.next_failure_sf(10.0) == pytest.approx(
        np.exp(-10 * model.current_rate())
    )


def test_an_unbounded_number_of_faults_is_reported_as_inf():
    # barely inside the condition: any number of faults is as likely
    model = JelinskiMoranda.fit(TIMES)
    assert model.N == 15
    assert model.param_cb("N")[1] == np.inf
    assert model.remaining_faults_cb(bound="upper") == np.inf
    assert model.param_cb("phi")[0] == 0.0
    # a wide enough level bounds it
    assert np.isfinite(model.param_cb("N", alpha_ci=0.6)[1])


def test_no_fault_left():
    model = JelinskiMoranda.fit([2, 5, 9, 14, 20, 27, 35, 46, 59, 75, 98, 130])
    assert model.N == 12 and model.remaining_faults() == 0
    assert model.current_rate() == 0.0 and model.mtbf() == np.inf
    assert model.next_failure_sf(1e9) == 1.0
    lower, upper = model.current_rate_cb()
    assert lower == 0.0 and upper > 0.0
    assert model.remaining_faults_cb()[0] == 0.0


def test_bootstrap_is_refused_one_campaign_is_one_series():
    # D2 (maintainer, 10 Dec 2026): one campaign has no independent
    # units to resample; the refusal says so and points to Wald and LR.
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    for call in (
        lambda m: model.param_cb("N", method=m),
        lambda m: model.param_cb("phi", method=m),
        lambda m: model.remaining_faults_cb(method=m),
        lambda m: model.current_rate_cb(method=m),
        lambda m: model.mtbf_cb(method=m),
    ):
        with pytest.raises(ValueError, match="one series of failures") as e:
            call("bootstrap")
        assert "method='lr'" in str(e.value)
        assert "method='wald'" in str(e.value)
        assert "method='parametric_bootstrap'" in str(e.value)
        with pytest.raises(ValueError, match="method"):
            call("exact")
        # BCa's acceleration is the case jackknife's: none on one series
        with pytest.raises(ValueError, match="no independent units") as e:
            call("bca")
        assert "method='parametric_bootstrap'" in str(e.value)
    with pytest.raises(ValueError, match="alpha_ci"):
        model.param_cb("N", alpha_ci=1.5)
    with pytest.raises(ValueError, match="alpha_ci"):
        model.param_cb("N", alpha_ci=1.5, method="wald")
    with pytest.raises(ValueError, match="name"):
        model.param_cb("a")


def _exact_covariance(gaps):
    """The inverse observed information of ``[N, phi]`` at the fit, in
    exact arithmetic: ``-d2 l`` is ``sum (N - i + 1)**-2`` in ``N``,
    ``T`` across and ``n / phi**2`` in ``phi``, with ``phi = n / (N T -
    K)`` (all rational for whole-number gaps)."""
    from fractions import Fraction

    model = JelinskiMoranda.fit(gaps, gaps=True)
    n, N = len(gaps), int(model.N)
    T = Fraction(sum(gaps))
    K = Fraction(sum((i - 1) * g for i, g in enumerate(gaps, start=1)))
    phi = Fraction(n) / (N * T - K)
    a = sum(Fraction(1, (N - i + 1) ** 2) for i in range(1, n + 1))
    d = Fraction(n) / phi**2
    det = a * d - T * T
    return model, phi, [[d / det, -T / det], [-T / det, a / det]]


def test_wald_covariance_is_the_inverse_information_exactly():
    # #1634: the delta method's covariance, against the closed form in
    # exact arithmetic (fractions), on the NTDS data (N = 31).
    model, phi, cov = _exact_covariance(NTDS)
    assert model.N == 31
    assert model.phi == pytest.approx(float(phi), rel=1e-15)
    np.testing.assert_allclose(
        model.covariance(), np.array(cov, dtype=float), rtol=1e-12
    )


def test_wald_bounds_are_the_delta_method():
    # On the log scales of N - n, phi and the rate now phi (N - n), with
    # the variances from the exact covariance; N's the whole numbers
    # inside, the faults left N's less n, the MTBF the rate's
    # reciprocals.
    model, phi, cov = _exact_covariance(NTDS)
    V = np.array(cov, dtype=float)
    n, N, phi = 26, 31.0, float(phi)
    z = 1.959963984540054
    left = N - n
    ends_N = n + left * np.exp(np.array([-z, z]) * np.sqrt(V[0, 0]) / left)
    want_N = [np.ceil(ends_N[0]), np.floor(ends_N[1])]
    np.testing.assert_array_equal(model.param_cb("N", method="wald"), want_N)
    np.testing.assert_array_equal(
        model.remaining_faults_cb(method="wald"), np.array(want_N) - n
    )
    np.testing.assert_allclose(
        model.param_cb("phi", method="wald"),
        phi * np.exp(np.array([-z, z]) * np.sqrt(V[1, 1]) / phi),
        rtol=1e-12,
    )
    g = np.array([phi, left])
    rate = phi * left
    want_rate = rate * np.exp(np.array([-z, z]) * np.sqrt(g @ V @ g) / rate)
    np.testing.assert_allclose(
        model.current_rate_cb(method="wald"), want_rate, rtol=1e-12
    )
    np.testing.assert_allclose(
        model.mtbf_cb(method="wald"), 1 / want_rate[::-1], rtol=1e-12
    )
    # One side is the end of the two-sided bound at twice the level.
    two = model.param_cb("phi", alpha_ci=0.1, method="wald")
    assert model.param_cb("phi", 0.05, "lower", "wald") == pytest.approx(
        two[0], rel=1e-12
    )
    assert model.mtbf_cb(0.05, "upper", "wald") == pytest.approx(
        1 / model.current_rate_cb(0.1, method="wald")[0], rel=1e-12
    )


def test_wald_with_no_fault_left_is_nan_and_says_to_use_lr():
    # Every fault found (N = n): N - n and the rate now are 0, on the edge
    # of their ranges, where the likelihood is not regular; the delta
    # method gives nan with a warning naming method='lr'. phi has its
    # bound.
    model = JelinskiMoranda.fit([2, 5, 9, 14, 20, 27, 35, 46, 59, 75, 98, 130])
    assert model.N == model.n
    for call in (
        lambda: model.param_cb("N", method="wald"),
        lambda: model.remaining_faults_cb(method="wald"),
        lambda: model.current_rate_cb(method="wald"),
    ):
        with pytest.warns(RuntimeWarning, match="method='lr'"):
            assert np.isnan(call()).all()
    with pytest.warns(RuntimeWarning, match="method='lr'"):
        assert np.isnan(model.mtbf_cb(method="wald")).all()
    phi = model.param_cb("phi", method="wald")
    assert 0 < phi[0] < model.phi < phi[1]


def _rate_deviance(model, rate, since_last=0.0):
    """Twice the drop from the maximum of the log-likelihood at the rate
    now ``rate``, maximised by brute force over every whole number of
    faults left from 1 to 1e5 and the constant rate (the limit of many),
    from the gaps written out: each gap ``x_i`` exponential with rate
    ``phi (N - i + 1)``."""
    gaps = np.diff(np.r_[0.0, model.x])
    n = gaps.size
    left = np.arange(1.0, 100001.0)
    N = n + left
    phi = rate / left
    counts = N[:, None] - np.arange(n)  # N - i + 1, i = 1..n
    ll = (
        n * np.log(phi)
        + np.log(counts).sum(axis=1)
        - phi * ((counts * gaps).sum(axis=1) + (N - n) * since_last)
    )
    T = gaps.sum() + since_last
    best = max(float(np.max(ll)), n * np.log(rate) - rate * T)
    return 2 * (_direct(gaps, model.N, model.phi, since_last) - best)


def _check_hull(model, alpha_ci, lower, upper):
    """``[lower, upper]`` is the hull of the rate's likelihood-ratio set
    at ``alpha_ci`` (two-sided): each end is in the set, on its edge, and
    just beyond each end is out of it."""
    from scipy.stats import chi2

    crit = chi2.ppf(1 - alpha_ci, 1)
    for end, out in ((lower, -1), (upper, 1)):
        assert _rate_deviance(model, end) == pytest.approx(crit, abs=1e-6)
        assert _rate_deviance(model, end * (1 + out * 1e-4)) > crit


def test_rate_bounds_are_the_hull_of_the_union_over_N():
    # #1634: with N a whole number the rate's likelihood-ratio set is the
    # union over N of each N's set; the bounds are its hull. Here (N =
    # 15, n = 12) the walk of one profile read the flat stretches of the
    # sawtooth as levelled off and gave inf for the upper bound at
    # alpha_ci = 0.6;
    # brute force puts it at 0.0710.
    model = JelinskiMoranda.fit(TIMES)
    assert (model.N, model.n) == (15, 12)
    lower, upper = model.current_rate_cb(alpha_ci=0.6)
    assert upper == pytest.approx(0.0710, abs=1e-4)
    _check_hull(model, 0.6, lower, upper)
    # The hull is monotone in the level.
    levels = [0.7, 0.6, 0.5, 0.45, 0.4, 0.35]
    ends = np.array([model.current_rate_cb(a) for a in levels])
    assert np.all(np.diff(ends[:, 0]) <= 0) and np.all(
        np.diff(ends[:, 1]) >= 0
    )
    # mtbf_cb is its reciprocal.
    np.testing.assert_allclose(model.mtbf_cb(0.6), 1 / ends[1, ::-1])


def test_rate_set_with_a_gap_gives_its_hull():
    # NTDS, one-sided lower at alpha_ci = 0.2 (the two-sided set at
    # alpha_ci = 0.4): the set is
    # [0.01621, about 0.019] (from N = 28) and, past a gap, the rates
    # from about 0.0209 around the estimate. 0.0195 is in the gap. The
    # lower bound is the hull's, 0.01621.
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    lower = model.current_rate_cb(0.2, "lower")
    upper = model.current_rate_cb(0.4)[1]
    _check_hull(model, 0.4, lower, upper)
    assert lower == pytest.approx(0.01621, abs=1e-5)
    crit = 0.7083263008007942  # chi-squared(1) at 0.6
    assert _rate_deviance(model, 0.0195) > crit
    assert _rate_deviance(model, 0.0185) < crit


def test_rate_bounds_where_no_fault_left_is_in_or_out():
    model = JelinskiMoranda.fit(
        np.cumsum([2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 10, 12, 15])
    )
    assert model.N == model.n + 1
    # At 60% (crit 0.275) no fault left (0.349 below the maximum) is
    # outside the set; at 50% (crit 0.455) it is in, and the lower bound
    # is 0.
    lower, upper = model.current_rate_cb(alpha_ci=0.6)
    assert 0 < lower < model.current_rate() < upper
    _check_hull(model, 0.6, lower, upper)
    assert model.current_rate_cb(alpha_ci=0.5)[0] == 0.0


def test_rate_hull_with_no_upper_end_on_N_and_none_found_inside():
    # A campaign of 40 failures (simulated, N = 200, phi = 0.0005, seed
    # 1, fixed for this path): at 95% the limit of many faults is in N's
    # set (deviance 2.32) and N = n is not (11.7), so the union takes the
    # whole numbers, the grid and the constant rate, and not 0.
    rng = np.random.default_rng(1)
    x = np.cumsum(
        [rng.exponential(1 / (0.0005 * (200 - i))) for i in range(40)]
    )
    model = JelinskiMoranda.fit(x)
    assert (model.N, model.n) == (70, 40)
    first, last = model.param_cb("N")
    assert first > model.n and np.isinf(last)
    lower, upper = model.current_rate_cb()
    assert 0 < lower < model.current_rate() < upper
    _check_hull(model, 0.05, lower, upper)


def test_lr_one_sided_bounds_are_the_two_sided_ends():
    # On every bound: one side at alpha is the end of the two-sided bound
    # at 2 alpha; above one half it is the other side's at 1 - alpha; at
    # one half it is the estimate (crit 0, where every N's own maximum is
    # below the floor but N-hat's, which is on it).
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    calls = {
        "N": (lambda *a: model.param_cb("N", *a), model.N),
        "faults": (lambda *a: model.remaining_faults_cb(*a), model.N - 26),
        "phi": (lambda *a: model.param_cb("phi", *a), model.phi),
        "rate": (lambda *a: model.current_rate_cb(*a), model.current_rate()),
        "mtbf": (lambda *a: model.mtbf_cb(*a), model.mtbf()),
    }
    for name, (cb, estimate) in calls.items():
        two = cb(0.2)
        assert cb(0.1, "lower") == pytest.approx(two[0], rel=1e-12), name
        assert cb(0.1, "upper") == pytest.approx(two[1], rel=1e-12), name
        assert cb(0.9, "lower") == pytest.approx(two[1], rel=1e-12), name
        assert cb(0.9, "upper") == pytest.approx(two[0], rel=1e-12), name
        for side in ("lower", "upper"):
            assert cb(0.5, side) == pytest.approx(estimate, rel=1e-6), name


def test_lr_bounds_with_n_set_finite_but_far():
    # Where the limit of many faults is just outside N's set, N's last
    # whole number is far (1.6e8 here): taking them all ran out of memory.
    # The ends are still on the set's edge.
    from scipy.stats import chi2

    model = JelinskiMoranda.fit(TIMES)
    stats = model._stats("test")
    crit = 2 * (stats.profile(model.N) - stats.limit) * (1 - 1e-7)
    alpha = float(chi2.sf(crit, 1))
    first, last = model.param_cb("N", alpha)
    assert 1e8 < last < np.inf
    lower, upper = model.current_rate_cb(alpha)
    # (N = n is in the set: the rate's lower bound is 0)
    assert lower == 0.0
    assert _rate_deviance(model, upper) == pytest.approx(crit, abs=1e-6)
    assert _rate_deviance(model, upper * (1 + 1e-4)) > crit
    assert 0 < model.param_cb("phi", alpha)[0]


def _weak_campaign(seed):
    """The fit of a short campaign from a model of few or of many
    faults."""
    rng = np.random.default_rng([1963, seed])
    n = int(rng.integers(3, 40))
    N = int(n * rng.choice([1.05, 1.3, 2, 6])) + 1
    x = np.cumsum(rng.exponential(1 / (N - np.arange(n))))
    end = x[-1] * (1 + rng.choice([0, 0.1]))
    c = np.r_[np.zeros(n, dtype=int), 1]
    return JelinskiMoranda.fit(np.r_[x, end], c=c)


#: The seeds from 0 whose campaign shows growth (the others have no fit)
WEAK = [0, 1, 2, 3, 5, 6, 7, 8, 9, 11, 12, 13]


def _best_over_N(v, n, T, K, rate):
    """The log-likelihood at the value ``v`` of ``phi`` (or of the rate
    now), maximised over every whole ``N`` up to 1e15 (and the constant
    rate): at a fixed ``v`` it rises and then falls in ``N``, so the sign
    of its slope is bisected."""
    i = np.arange(n)
    lo = n + 1 if rate else n

    def ll(N):
        if rate:
            return -v * (N * T - K) / (N - n) + np.sum(
                np.log1p((n - i) / (N - n))
            )
        return -v * (N * T - K) + np.sum(np.log(N - i))

    a, b = lo, 10**15
    while b - a > 3:
        mid = (a + b) // 2
        N = float(mid)
        if rate:
            slope = v * (n * T - K) - np.sum((n - i) * (N - n) / (N - i))
        else:
            slope = np.sum(1 / (N - i)) - v * T
        a, b = (mid, b) if slope > 0 else (a, mid)
    best = max(ll(float(N)) for N in range(max(lo, a - 2), b + 3))
    if rate:
        best = max(best, -v * T)
    return n * np.log(v) + best


@pytest.mark.parametrize("seed", WEAK)
def test_lr_bounds_on_weak_data_against_the_likelihood_over_every_N(seed):
    # #1963: at 80%, 95% and 99%, and at levels where the set on N ends
    # 3e5, 1e7 and 1e9 past its start, each end of the bounds on phi and
    # on the rate is where the likelihood maximised over every whole N (a
    # search of its own, over N at a fixed value) crosses the critical
    # value. The tolerance is that of the set's last N, whose own profile
    # is within 1e-9 of the critical value there.
    from scipy.stats import chi2

    model = _weak_campaign(seed)
    stats = model._stats("test")
    n, T, K = stats.n, stats.T, stats.K
    top = float(stats.profile(model.N))
    # The profile is about its limit plus tail / N far out
    tail = n * (K / T - (n - 1) / 2)
    levels = [0.2, 0.05, 0.01]
    for last in (3e5, 1e7, 1e9):
        alpha = float(chi2.sf(2 * (top - stats.limit) - 2 * tail / last, 1))
        if 0.01 < alpha < 0.9:
            levels.append(alpha)
    for alpha in levels:
        floor = top - 0.5 * chi2.isf(alpha, 1)
        for rate, ends in (
            (False, model.param_cb("phi", alpha)),
            (True, model.current_rate_cb(alpha)),
        ):
            for v, out in zip(ends, (-1, 1)):
                if v == 0:
                    continue  # (N unbounded, or no fault left)
                beyond = v * np.exp(out * np.array([1e-5, 1e-3, 0.1, 1, 9]))
                assert _best_over_N(v, n, T, K, rate) >= floor - 1e-5
                for w in beyond:
                    assert _best_over_N(w, n, T, K, rate) < floor


@pytest.mark.parametrize("seed", WEAK)
def test_profile_and_the_ends_turn_once_in_N(seed):
    # What makes the searches over N exact (``_N_bounds``,
    # ``_furthest_N``): the profile rises and then falls, and so does
    # each N's upper end; its lower end falls and then rises.
    model = _weak_campaign(seed)
    stats = model._stats("test")
    N = np.arange(model.n + 1.0, model.n + 20001.0)
    profile = stats.profile(N)
    floor = float(stats.profile(model.N)) - 3.3
    curves = [profile]
    for rate in (False, True):
        lows, highs = model._ends_given(N, rate, floor)
        curves += [-np.log(lows[lows < np.inf]), np.log(highs[highs > 0])]
    for curve in curves:
        k = int(np.argmax(curve))
        assert np.all(np.diff(curve[: k + 1]) > -1e-12)
        assert np.all(np.diff(curve[k:]) < 1e-12)


def test_phi_bounds_are_the_hull_of_the_union_over_N():
    # phi's set is the union over N too; with the limit of many faults
    # inside (N unbounded above) its lower bound is 0.
    from scipy.stats import chi2

    model = JelinskiMoranda.fit(TIMES)
    gaps = np.diff(np.r_[0.0, model.x])
    best = _direct(gaps, model.N, model.phi)

    def deviance(phi):
        N = np.arange(model.n, model.n + 100001.0)
        counts = N[:, None] - np.arange(model.n)
        ll = (
            model.n * np.log(phi)
            + np.log(counts).sum(axis=1)
            - phi * (counts * gaps).sum(axis=1)
        )
        return 2 * (best - np.max(ll))

    lower, upper = model.param_cb("phi", alpha_ci=0.5)
    crit = chi2.ppf(0.5, 1)
    for end, out in ((lower, -1), (upper, 1)):
        assert deviance(end) == pytest.approx(crit, abs=1e-6)
        assert deviance(end * (1 + out * 1e-4)) > crit
    assert model.param_cb("phi")[0] == 0.0
    assert np.isinf(model.param_cb("N")[1])


def test_rate_set_with_no_fault_left_is_its_hull_or_zero():
    # With every fault found the maximum is at a rate of exactly 0 (N =
    # n), and the profile falls to -inf just above 0: the set is 0 and
    # the rates around the best positive one within the quantile. Its
    # lower bound is 0 (the hull); where no positive rate is within the
    # quantile (crit 0.064 at 80%, the best positive rate 0.226 below
    # the maximum), the set is {0}.
    model = JelinskiMoranda.fit([2, 5, 9, 14, 20, 27, 35, 46, 59, 75, 98, 130])
    lower, upper = model.current_rate_cb()
    assert lower == 0.0
    assert _rate_deviance(model, upper) == pytest.approx(
        3.841458820694124, abs=1e-6
    )
    np.testing.assert_array_equal(model.current_rate_cb(0.8), [0.0, 0.0])
    np.testing.assert_array_equal(model.mtbf_cb(0.8), [np.inf, np.inf])


#: (N, phi, end of test): seeds fixed before the results were seen
RECOVERY = [(40, 0.02, 120.0), (100, 0.01, 250.0), (400, 0.005, 500.0)]


@pytest.mark.parametrize("N, phi, end", RECOVERY)
def test_recovery_from_simulated_campaigns(N, phi, end):
    # 200 campaigns each: the true number of faults inside the 95%
    # bounds at least 90% of the time among the campaigns with an
    # estimate (the bounds are likelihood-ratio sets of a whole number,
    # not exact), and the median estimate within 15% of the truth.
    rng = np.random.default_rng(20261120)
    covered, estimates, refused = 0, [], 0
    for _ in range(200):
        times, _ = _simulate(rng, N, phi, end=end)
        try:
            model = JelinskiMoranda.fit(
                np.append(times, end), [0] * times.size + [1]
            )
        except ValueError:
            refused += 1
            continue
        lower, upper = model.param_cb("N")
        covered += lower <= N <= upper
        estimates.append(model.N)
    fitted = len(estimates)
    print(
        "N = {}: {} of 200 refused; coverage {:.3f}; median estimate "
        "{}".format(N, refused, covered / fitted, np.median(estimates))
    )
    assert refused <= 10
    assert covered / fitted >= 0.90
    assert abs(np.median(estimates) - N) <= 0.15 * N


def test_from_params_and_save_and_load():
    model = JelinskiMoranda.fit(NTDS, gaps=True, unit="days")
    back = JelinskiMorandaModel.from_dict(model.to_dict())
    assert (back.N, back.phi, back.n, back.unit) == (31, model.phi, 26, "days")
    np.testing.assert_array_equal(back.param_cb("N"), model.param_cb("N"))
    assert back.log_likelihood == model.log_likelihood
    assert isinstance(sp.from_json(model.to_json()), JelinskiMorandaModel)
    assert repr(back).splitlines()[0] == "Jelinski-Moranda SurPyval Model"

    given = JelinskiMoranda.from_params([20, 0.01], n=15)
    assert given.remaining_faults() == 5
    assert given.cif(np.inf) == 20.0
    np.testing.assert_allclose(given.iif([0.0]), [0.2])
    with pytest.raises(ValueError, match="JelinskiMoranda.fit"):
        given.param_cb("N")
    for bad in ([20.5, 0.01], [0, 0.01], [20, -1.0], [20, 0.01, 3]):
        with pytest.raises(ValueError):
            JelinskiMoranda.from_params(bad)
    with pytest.raises(ValueError, match="from 0 to N = 20"):
        JelinskiMoranda.from_params([20, 0.01], n=21)


def test_one_failure():
    # The likelihood of N, phi at its best, is as N / (N T - (T - t)): it falls
    # from N = 1 on where t < T, and rises for ever where the test ended at t
    model = JelinskiMoranda.fit([3.0, 10.0], c=[0, 1])
    assert model.maximum == "verified" and model.N == 1
    assert model.phi == pytest.approx(1 / 3)
    assert model.log_likelihood == pytest.approx(np.log(1 / 3) - 1)
    for x, c in (([5.0], None), ([5.0, 5.0], [0, 1])):
        with pytest.raises(ValueError, match="the one failure's time, 5, is"):
            JelinskiMoranda.fit(x, c=c)


def test_a_near_tie_is_decided_exactly():
    # N has an estimate just where (n + 1) T > 2 sum(t). The test ends within
    # two last places of the tie, where rounded sums decided wrongly
    rng = np.random.default_rng(20261226)
    seen = {True: 0, False: 0}
    for _ in range(300):
        n = int(rng.integers(1, 7))
        x = np.sort(rng.uniform(1, 10, n)) + rng.choice([0.0, 100.0, 1e6])
        T = 2.0 * x.sum() / (n + 1)
        for way in rng.choice([0.0, np.inf], rng.integers(3)):
            T = float(np.nextafter(T, way))
        if T < x[-1]:
            continue
        exact = [Fraction(float(t)) for t in x]
        some = (n + 1) * Fraction(T) > 2 * sum(exact)
        seen[some] += 1
        if some:
            model = JelinskiMoranda.fit([*x, T], c=[0] * n + [1])
            # The best N, by the likelihoods of its neighbours in fractions
            N = int(model.N)

            def ratio(N):
                E = (N - n) * Fraction(T) + sum(exact)
                up = Fraction(N + 1, N + 1 - n)
                return up / (1 + Fraction(T) / E) ** n

            assert ratio(N) <= 1 and (N == n or ratio(N - 1) > 1)
        else:
            with pytest.raises(ValueError, match="no reliability growth"):
                JelinskiMoranda.fit([*x, T], c=[0] * n + [1])
    assert min(seen.values()) > 50


def test_data_refusals():
    with pytest.raises(ValueError, match="at least 1 failure; the data"):
        JelinskiMoranda.fit([5.0], c=[1])
    with pytest.raises(ValueError, match="one campaign has one end"):
        JelinskiMoranda.fit([1.0, 2.0, 3.0, 4.0], c=[0, 0, 1, 1])
    with pytest.raises(ValueError, match="before the last failure"):
        JelinskiMoranda.fit([1.0, 2.0, 5.0, 4.0], c=[0, 0, 0, 1])
    with pytest.raises(ValueError, match="fit GoelOkumoto"):
        JelinskiMoranda.fit([1.0, 2.0, 5.0], c=[0, 2, 0])
    with pytest.raises(ValueError, match="missing or infinite"):
        JelinskiMoranda.fit([1.0, np.nan, 5.0])
    with pytest.raises(ValueError, match="cannot be negative"):
        JelinskiMoranda.fit([1.0, -2.0, 5.0], gaps=True)
    with pytest.raises(ValueError, match="only the last value"):
        JelinskiMoranda.fit([1.0, 2.0, 5.0], c=[0, 1, 0], gaps=True)
    with pytest.raises(ValueError, match="one value for each"):
        JelinskiMoranda.fit([1.0, 2.0, 5.0], c=[0, 1])
    assert repr(JelinskiMoranda) == "JelinskiMoranda: fault-count model fitter"


def test_issue_1602_text_names_x_at_the_fit_and_in_a_query():
    # numpy's bare "could not convert string to float: 'a'"
    from surpyval.recurrent import JelinskiMoranda

    with pytest.raises(ValueError, match="'x' must be numbers"):
        JelinskiMoranda.fit(np.array(["a", 2.0, 3.0], dtype=object))
    model = JelinskiMoranda.from_params([20, 0.01])
    for name in ("cif", "iif"):
        with pytest.raises(ValueError, match="'x' must be numbers"):
            getattr(model, name)(np.array(["a"], dtype=object))


# -- the parametric bootstrap (#1730) -------------------------------------
#
# The campaign simulated again under the fit: N faults, each found at the
# rate phi, so the i-th gap is exponential at phi (N - i + 1) (Jelinski and
# Moranda 1972) and, by time T, each fault has been found with probability
# 1 - exp(-phi T), independently: the count found is Binomial(N, that).
# Checked against those laws by the Dvoretzky-Kiefer-Wolfowitz bound
# (Massart 1990) at 1e-6, and the bound against the percentile interval of
# the refits drawn by hand; seed and sizes fixed before the first run.

PB_SEED = 20261212
PB_DRAWS = 4000
PB_LEVEL = 1e-6


def _dkw(n):
    return np.sqrt(np.log(2.0 / PB_LEVEL) / (2.0 * n))


def test_parametric_bootstrap_draws_the_gaps_at_their_rates():
    from scipy import stats

    model = JelinskiMoranda.fit(NTDS, gaps=True)
    sim = model._simulation()
    rng = np.random.default_rng(PB_SEED)
    rates = model.phi * (model.N - np.arange(model.n))
    scaled = []
    for _ in range(PB_DRAWS // model.n):
        times, c = sim.draw(rng)
        assert c is None and times.size == model.n
        scaled.append(np.diff(times, prepend=0.0) * rates)
    u = np.sort(np.concatenate(scaled))
    ecdf = np.arange(1, u.size + 1) / u.size
    exact = stats.expon.cdf(u)
    gap = np.maximum(np.abs(ecdf - exact), np.abs(ecdf - 1 / u.size - exact))
    assert np.max(gap) <= _dkw(u.size)


def test_parametric_bootstrap_time_truncated_count_is_binomial():
    from scipy import stats

    model = JelinskiMoranda.fit(NTDS + [20], c=[0] * 26 + [1], gaps=True)
    T = float(np.sum(NTDS) + 20)
    assert model.T == T
    sim = model._simulation()
    rng = np.random.default_rng(PB_SEED)
    counts = []
    for _ in range(PB_DRAWS):
        times, c = sim.draw(rng)
        assert times[-1] == T and c[-1] == 1 and not np.any(c[:-1])
        counts.append(times.size - 1)
    k = np.arange(model.N + 1)
    exact = stats.binom.cdf(k, model.N, -np.expm1(-model.phi * T))
    ecdf = np.searchsorted(np.sort(counts), k, side="right") / len(counts)
    assert np.max(np.abs(ecdf - exact)) <= _dkw(len(counts))


def test_parametric_bootstrap_is_the_percentile_of_the_refits():
    from surpyval._bootstrap import percentile_interval

    model = JelinskiMoranda.fit(NTDS, gaps=True)
    rng = np.random.default_rng(3)
    rates = model.phi * (model.N - np.arange(model.n))
    kept = []
    for _ in range(60):
        times = np.cumsum(rng.exponential(size=model.n) / rates)
        try:
            kept.append(JelinskiMoranda.fit(times).N)
        except ValueError:
            pass
    want = percentile_interval(np.array(kept, float)[:, None], 0.1)[0]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        got = model.param_cb(
            "N", 0.1, method="parametric_bootstrap", n_boot=60, random_state=3
        )
    np.testing.assert_allclose(got, want, rtol=0, atol=0)


def test_parametric_bootstrap_needs_the_failure_times():
    model = JelinskiMoranda.from_params([30, 0.01], n=10)
    with pytest.raises(ValueError, match="does not hold its failure times"):
        model.param_cb("N", method="parametric_bootstrap")
    restored = JelinskiMorandaModel.from_dict(
        JelinskiMoranda.fit(NTDS, gaps=True).to_dict()
    )
    with pytest.raises(ValueError, match="does not hold its failure times"):
        restored.current_rate_cb(method="parametric_bootstrap")


def test_parametric_bootstrap_bounds_of_every_quantity_hold_the_estimate():
    model = JelinskiMoranda.fit(NTDS, gaps=True)
    kw = {"method": "parametric_bootstrap", "n_boot": 100, "random_state": 5}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        n_lo, n_hi = model.param_cb("N", **kw)
        left = model.remaining_faults_cb(**kw)
        rate = model.current_rate_cb(**kw)
        mtbf = model.mtbf_cb(**kw)
        upper = model.param_cb("phi", bound="upper", **kw)
    assert n_lo <= model.N <= n_hi
    np.testing.assert_array_equal(left, [n_lo - model.n, n_hi - model.n])
    assert rate[0] <= model.current_rate() <= rate[1]
    assert mtbf[0] <= model.mtbf() <= mtbf[1]
    assert isinstance(upper, float) and upper >= model.phi


def test_parametric_bootstrap_counts_a_no_growth_refit_as_a_run_off():
    # A simulated campaign with no growth has no estimate of N (it runs
    # off): its refit has no value of any quantity, left out of each bound
    # and counted, and past half the bound is refused (#1684 (b)).
    from surpyval.recurrent.software.jelinski_moranda import _RunOff

    rng = np.random.default_rng(0)
    gaps = rng.exponential(size=30) / (0.01 * np.arange(60, 30, -1))
    model = JelinskiMoranda.fit(gaps, gaps=True)
    sim = model._simulation()
    draws = np.random.default_rng(1)
    refits = [sim.refit(sim.draw(draws)) for _ in range(60)]
    ran_off = sum(isinstance(r, _RunOff) for r in refits)
    assert 0 < ran_off < 30
    with pytest.warns(UserWarning, match="undetermined"):
        lo, hi = model.param_cb(
            "N", method="parametric_bootstrap", n_boot=60, random_state=1
        )
    assert lo <= model.N <= hi
    # Past half of the refits running off, the bound is refused.
    flat = np.ones(21)
    flat[-1] = 1.001
    weak = JelinskiMoranda.fit(flat, gaps=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = weak.param_cb(
            "N", method="parametric_bootstrap", n_boot=40, random_state=2
        )
    said = " ".join(str(w.message) for w in caught)
    assert np.isnan(out).all()
    assert "more than half" in said and "method='lr'" in said
