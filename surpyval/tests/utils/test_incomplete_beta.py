"""The incomplete beta's tails where the continued fraction does not
converge (#520).

``_beta_logs`` takes a small tail from its own continued fraction. Where
that tail's x is near 1, far above the fraction's region (x below
(a + 1) / (a + b + 2)), as it is when the other side is near 1 because
its first shape is tiny (a NegativeBinomial ``r`` of 1e-172, which a
search from a far start reached), the fraction ran to its 100,000-term
limit, 4.6 s a call, and returned a value 40% off. The other side's
power series is used there now. The references are mpmath's, at 400
digits.
"""

import math
import os
import signal

import autograd.numpy as anp
import numpy as np
import pytest
from autograd import elementwise_grad, grad, hessian

import surpyval as sp
from surpyval.utils import autograd_gamma_compat as ag

R_TINY = 2.34763792e-172


@pytest.mark.parametrize(
    "k, p, reference",
    [
        (2.0, 1e-17, -391.54985924175463101),
        (6.0, 1e-17, -391.58408272342430333),
        (2.0, 1e-300, -388.65486008996170135),
    ],
)
def test_negative_binomial_tail_at_a_tiny_r(k, p, reference):
    # log R(k) = log(1 - I_p(r, k)): about r ln(1 / p), from the power
    # series of I_p(r, k), whose log is of size r. The continued fraction
    # of the upper tail, at 1 - p = 1, gave -392.05 for -391.55 (4.6 s a
    # call, at its term limit). The value is the check: a time limit
    # here (1 s) measured the machine, and the fraction at its limit
    # fails the reference by 1e-3 relative, far beyond 1e-12.
    got = sp.NegativeBinomial.log_sf(np.array([k]), R_TINY, p)[0]
    assert got == pytest.approx(reference, rel=1e-12, abs=0)


@pytest.mark.parametrize(
    "a, b, x, lower, upper",
    [
        # log I_x(a, b) and log(1 - I_x(a, b)) by mpmath
        (R_TINY, 3.0, 1e-17, -8.83743564517727e-171, -391.563054152802),
        (R_TINY, 3.0, 1e-300, -1.61816936662187e-169, -388.655585226308),
        (1e-5, 3.0, 1e-6, -0.00012315518807906274592, -9.0021268831183564),
    ],
)
def test_the_logs_where_the_fraction_does_not_converge(a, b, x, lower, upper):
    assert ag.betaincln(a, b, x) == pytest.approx(lower, rel=1e-12, abs=0)
    assert ag.betainccln(a, b, x) == pytest.approx(upper, rel=1e-12, abs=0)


def test_the_gradient_there_matches_mpmath():
    # d/da and d/db are analytic (``_beta_log_shape_grad``, #621) where
    # the continued fraction converges, and here, where it does not, the
    # central differences of the value; d/dx analytical; mpmath's
    # derivatives at 60 digits.
    a, b, x = 1e-5, 3.0, 1e-6
    assert grad(ag.betainccln, 0)(a, b, x) == pytest.approx(
        99993.893112071685214, rel=1e-7, abs=0
    )
    assert grad(ag.betainccln, 1)(a, b, x) == pytest.approx(
        -0.03206588240171898434, rel=1e-7, abs=0
    )
    assert grad(ag.betainccln, 2)(a, b, x) == pytest.approx(
        -81193.203421695007418, rel=1e-12, abs=0
    )


def test_an_unconverged_fraction_is_nan():
    # It used to return wherever it had got to (#473).
    out = ag.beta_cf(np.array([3.0, 3.0]), R_TINY, np.array([1.0, 0.1]), 50)
    assert np.isnan(out[0]) and np.isfinite(out[1])


def test_the_front_factor_series_meets_the_gammas():
    # ln Gamma(a + b) - ln Gamma(b) - ln Gamma(1 + a): the Taylor series
    # just below 1e-4 min(1, b) agrees with the gammas (exactly 0 at b = 1,
    # where Gamma(1 + a) / Gamma(1 + a) is 1), and at a tiny ``a`` it is
    # a (psi(b) + euler), where the gammas give rounding.
    b = np.array([0.5, 3.0, 50.0])
    a = 0.99e-4 * np.minimum(1.0, b)
    np.testing.assert_allclose(
        ag.log_beta_front(a, b),
        ag.log_gamma_ratio(b, a) - ag._lngamma1p(a),
        rtol=1e-9,
    )
    assert abs(ag.log_beta_front(np.array([1e-5]), np.array([1.0]))) < 1e-20
    np.testing.assert_allclose(
        ag.log_beta_front(np.full(3, 1e-300), b),
        1e-300 * (ag._sc_digamma(b) + ag._EULER),
        rtol=1e-15,
    )


# #621: d/da and d/db of log I_x(a, b) and log(1 - I_x(a, b)), against
# mpmath (60 digits: central differences of the tails' quadrature, after
# t = w^(1/a), in steps of 1e-15). The five-point differences of the value
# they replace were 1e-12 to 2e-4 off.
SHAPE_DERIVATIVES = [
    (2.0, 5.0, 0.3, False, -0.43533097273881922, 0.17150846301807766),
    (2.0, 5.0, 0.3, True, 0.60073964721434123, -0.23667494393873236),
    (0.3, 0.7, 1e-06, True, 0.19617473297022222, -0.0088657720656168828),
    (40.0, 60.0, 0.95, True, 0.87343217543626623, -2.4987940165753201),
    (7.5, 0.4, 1 - 1e-6, False, -0.00055392755277876375, 0.1173325871737577),
    (
        667370.7909956266,
        0.010331615383403254,
        1.8780123823566156e-14,
        False,
        -31.605978810714483,
        110.76173355730035,
    ),
    (
        0.05317286695406665,
        731067.9885594342,
        0.9999999999889172,
        True,
        32.801838947925024,
        -25.225627932874331,
    ),
]


@pytest.mark.parametrize("a, b, x, upper, d_a, d_b", SHAPE_DERIVATIVES)
def test_621_shape_derivatives_against_mpmath(a, b, x, upper, d_a, d_b):
    f = ag.betainccln if upper else ag.betaincln
    assert grad(f, 0)(a, b, x) == pytest.approx(d_a, rel=1e-13, abs=0)
    assert grad(f, 1)(a, b, x) == pytest.approx(d_b, rel=1e-13, abs=0)


def test_621_shape_derivatives_of_arrays_and_edges():
    # Elementwise over an array, 0 at the edges (where the log is 0 or
    # -inf whatever the shapes), and the same at a repeated call (the
    # derivatives in a and b come from one pass)
    x = np.array([0.0, 0.3, 0.95, 1.0])
    g_a, g_b = ag._beta_log_shape_grad(40.0, 60.0, x, True)
    assert g_a[0] == g_b[0] == g_a[-1] == g_b[-1] == 0.0
    assert g_a[2] == pytest.approx(0.87343217543626623, rel=1e-13)
    again = ag._beta_log_shape_grad(40.0, 60.0, x, True)
    np.testing.assert_array_equal(again[0], g_a)
    single = ag._beta_log_shape_grad(40.0, 60.0, 0.3, True)
    assert single[1] == g_b[1]


@pytest.mark.parametrize("y", [1.0, 4.0, 10.0, 0.5, 37.0])
def test_665_log_gamma_ratio_gradient_at_whole_numbers(y):
    # d/dy of ln G(y + a) - ln G(y) is digamma(y + a) - digamma(y). At
    # y = 1, ..., 10 the shifted argument met its floor of 10 exactly, and
    # autograd's maximum split the gradient there in half: a
    # NegativeBinomial fit from r = 4 could not move.
    from scipy.special import digamma

    a = 2.5
    expected = digamma(y + a) - digamma(y)
    assert grad(ag.log_gamma_ratio, 0)(y, a) == pytest.approx(
        expected, rel=1e-12
    )


def test_log_gamma_ratio_untraced_is_the_traced_value_to_the_bit():
    # Where nothing is traced it is computed in plain numpy, stopping the
    # shifts once every argument has reached 10: the same value, to the
    # bit, as the traced computation (here, autograd's forward pass).
    from autograd import make_vjp

    rng = np.random.default_rng(665)
    y = np.r_[
        np.arange(1.0, 13.0), 0.25, 9.999, np.exp(rng.uniform(-5, 30, 40))
    ]
    for a in (0.5, 2.5, 4.13, 1e8):
        _, traced = make_vjp(lambda v: ag.log_gamma_ratio(v, a))(y)
        np.testing.assert_array_equal(ag.log_gamma_ratio(y, a), traced)
        # every argument above 10, and a scalar
        np.testing.assert_array_equal(
            ag.log_gamma_ratio(y + 10.0, a),
            make_vjp(lambda v: ag.log_gamma_ratio(v, a))(y + 10.0)[1],
        )
        assert ag.log_gamma_ratio(3.0, a) == (
            make_vjp(lambda v: ag.log_gamma_ratio(v, a))(3.0)[1]
        )


def _all_ten_shifts(y, a):
    """The traced ``log_gamma_ratio`` with every one of its ten shifts, also
    where every argument is at 10 or above and they add 0."""
    z, shifted = y, 0.0
    for _ in range(10):
        below = z < 10.0
        z_safe = anp.where(below, z, 1.0)
        shifted = shifted + anp.where(below, anp.log1p(a / z_safe), 0.0)
        z = anp.where(below, z + 1.0, z)
    z = anp.where(z < 10.0, 10.0, z)
    return (
        (z - 0.5) * anp.log1p(a / z)
        + a * anp.log(z + a)
        - a
        + ag._stirling_remainder(z + a)
        - ag._stirling_remainder(z)
        - shifted
    )


@pytest.mark.parametrize(
    "y",
    [
        np.array([0.3, 9.999, 10.0, 10.5, 3e7]),
        np.array([10.0, 10.0]),
        np.array([10.0, 12.0, 1e6, 4e12]),
        np.array([1.0, 2.0, 5.0]),
        np.array([4, 10, 25]),
        0.7,
        10.0,
        37.5,
        10,
    ],
    ids=str,
)
@pytest.mark.parametrize("a", [1e-6, 0.5, 2.5, 1e8])
def test_log_gamma_ratio_stops_its_shifts_without_a_trace(y, a):
    """Traced, it stops once every argument has reached 10: the value, the
    slopes and the second slopes in both arguments stay as they were, to the
    bit."""
    weights = np.arange(1.0, np.size(y) + 1)

    def total(ratio):
        # (each argument moved by a number of its own, so that both are
        # traced, at the arguments themselves)
        return lambda v: anp.sum(weights * ratio(y + v[0], a * v[1]))

    at = np.array([0.0, 1.0])
    for slopes in (lambda f: f, grad, hessian):
        now = slopes(total(ag.log_gamma_ratio))(at)
        assert np.all(np.isfinite(now))
        np.testing.assert_array_equal(now, slopes(total(_all_ten_shifts))(at))
    # one of the two alone
    for k in (0, 1):
        alone = [
            elementwise_grad(ratio, k)(np.asarray(y, dtype=float), a)
            for ratio in (ag.log_gamma_ratio, _all_ten_shifts)
        ]
        np.testing.assert_array_equal(*alone)


def _memo_points():
    rng = np.random.default_rng(1899)
    a = rng.uniform(0.05, 60.0, 9)
    b = rng.uniform(0.05, 60.0, 9)
    x = np.r_[0.0, rng.uniform(0.0, 1.0, 6), 1e-300, 1.0]
    return a, b, x


@pytest.mark.parametrize("upper", [False, True])
def test_issue_1899_the_memo_gives_the_call_bit_for_bit(upper):
    # The incomplete beta's logs and their shape derivatives are kept for
    # the last points asked (a fit asks the same ones again and again): a
    # point met again is the call's value, bit for bit, whatever came
    # between, for arrays and scalars.
    a, b, x = _memo_points()
    want = ag._beta_logs_uncached(a, b, x, upper)
    want_grad = ag._beta_log_shape_grad_uncached(a, b, x, upper)
    first = ag._beta_logs(a, b, x, upper)
    ag._beta_logs(a + 1.0, b, x, upper)
    ag._beta_log_shape_grad(a, b + 1.0, x, upper)
    for got in (first, ag._beta_logs(a, b, x, upper)):
        np.testing.assert_array_equal(got, want)
    for _ in range(2):
        g_a, g_b = ag._beta_log_shape_grad(a, b, x, upper)
        np.testing.assert_array_equal(g_a, want_grad[0])
        np.testing.assert_array_equal(g_b, want_grad[1])
    scalar = ag._beta_logs(2.0, 3.0, 0.4, upper)
    assert isinstance(scalar, float)
    assert scalar == ag._beta_logs_uncached(2.0, 3.0, 0.4, upper)
    assert ag._beta_logs(2.0, 3.0, 0.4, upper) == scalar


def test_issue_1899_what_the_memo_keeps_cannot_be_changed():
    a, b, x = _memo_points()
    got = ag._beta_logs(a, b, x, False)
    want = got.copy()
    got[:] = 0.0
    g_a, _ = ag._beta_log_shape_grad(a, b, x, False)
    g_want = g_a.copy()
    g_a[:] = 0.0
    np.testing.assert_array_equal(ag._beta_logs(a, b, x, False), want)
    np.testing.assert_array_equal(
        ag._beta_log_shape_grad(a, b, x, False)[0], g_want
    )
    # an input changed after the call is a new point
    x2 = x.copy()
    ag._beta_logs(a, b, x2, False)
    x2[3] = 0.5
    np.testing.assert_array_equal(
        ag._beta_logs(a, b, x2, False),
        ag._beta_logs_uncached(a, b, x2, False),
    )


def test_issue_1899_the_memo_is_shared_safely_between_threads():
    # More points than the memo keeps, from several threads switching
    # often: every value right, and no error from the store's bookkeeping
    # (without its lock, a thread's eviction under another's lookup gave
    # a KeyError).
    import sys
    import threading

    rng = np.random.default_rng(7)
    count = 3 * ag._BETA_LOGS_MEMO.size
    points = [
        (rng.uniform(0.5, 30, 5), rng.uniform(0.5, 30, 5), rng.random(5))
        for _ in range(count)
    ]
    want = [ag._beta_logs_uncached(a, b, x, True) for a, b, x in points]
    bad, errors = [], []

    def work(order):
        try:
            for i in order:
                a, b, x = points[i]
                got = ag._beta_logs(a, b, x, True)
                if not np.array_equal(got, want[i]):
                    bad.append(i)
        except Exception as err:  # (a thread's error does not reach pytest)
            errors.append(repr(err))

    orders = [np.tile(rng.permutation(count), 8) for _ in range(8)]
    switch = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        threads = [threading.Thread(target=work, args=(o,)) for o in orders]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        sys.setswitchinterval(switch)
    assert not errors, errors[:3]
    assert not bad


def test_issue_1899_large_inputs_are_not_kept():
    x = np.linspace(0.001, 0.999, ag._MEMO_MOST + 1)
    before = len(ag._BETA_LOGS_MEMO.store)
    np.testing.assert_array_equal(
        ag._beta_logs(2.0, 5.0, x, False),
        ag._beta_logs_uncached(2.0, 5.0, x, False),
    )
    assert len(ag._BETA_LOGS_MEMO.store) <= max(before, 64)
    key = (False,) + tuple(
        (v.shape, v.tobytes()) for v in (np.asarray(2.0), np.asarray(5.0), x)
    )
    assert key not in ag._BETA_LOGS_MEMO.store


def test_issue_1899_large_broadcast_results_are_not_kept():
    # Small inputs that broadcast to more than the memo keeps are not
    # stored (their result's size is what a stored entry costs).
    a = np.linspace(1.0, 3.0, 100)[:, None]
    x = np.linspace(0.01, 0.99, 100)[None, :]
    assert a.size + x.size < ag._MEMO_MOST < a.size * x.size
    np.testing.assert_array_equal(
        ag._beta_logs(a, 5.0, x, False),
        ag._beta_logs_uncached(a, 5.0, x, False),
    )
    assert len(ag._BETA_LOGS_MEMO.store) == 0
    ag._beta_log_shape_grad(a, 5.0, x, False)
    assert len(ag._SHAPE_GRAD_MEMO.store) == 0


def test_issue_1947_a_large_input_broadcast_to_nothing_is_not_kept():
    # An (N, 1) input against an x of shape (0,) broadcasts to no values,
    # but its key would hold all N of it: an input larger than the limit
    # is not stored either.
    a = np.linspace(1.0, 3.0, ag._MEMO_MOST + 1)[:, None]
    x = np.empty(0)
    assert np.broadcast_shapes(a.shape, x.shape) == (a.size, 0)
    for memo, plain, store in (
        (ag._beta_logs, ag._beta_logs_uncached, ag._BETA_LOGS_MEMO),
        (
            ag._beta_log_shape_grad,
            ag._beta_log_shape_grad_uncached,
            ag._SHAPE_GRAD_MEMO,
        ),
    ):
        got = memo(a, 5.0, x, False)
        want = plain(a, 5.0, x, False)
        got = got if isinstance(got, tuple) else (got,)
        want = want if isinstance(want, tuple) else (want,)
        for g, w in zip(got, want):
            assert np.shape(g) == np.shape(w) == (a.size, 0)
        key = (False,) + tuple(
            (v.shape, v.tobytes()) for v in (a, np.asarray(5.0), x)
        )
        assert key not in store.store
    # (the shape derivatives' own calls, on the broadcast empty arrays,
    # are kept: their keys hold no values)
    for memo in ag._MEMOS:
        for key in memo.store:
            assert sum(len(raw) for _, raw in key[1:]) <= 3 * 8 * ag._MEMO_MOST
    # at the limit, a zero-size call is still kept
    ag._clear_memos()
    ag._beta_logs(a[: ag._MEMO_MOST], 5.0, x, False)
    assert len(ag._BETA_LOGS_MEMO.store) == 1


@pytest.mark.parametrize(
    "first, second",
    [
        # transposed broadcasting: the same bytes, the result transposed
        (
            ([2.0, 5.0], 3.0, [[0.3], [0.6]]),
            ([[2.0], [5.0]], 3.0, [0.3, 0.6]),
        ),
        # (4,) against (2, 2)
        (
            ([2.0, 5.0, 1.5, 7.0], 3.0, [0.3, 0.6, 0.2, 0.9]),
            ([[2.0, 5.0], [1.5, 7.0]], 3.0, [[0.3, 0.6], [0.2, 0.9]]),
        ),
        # a scalar against a length-1 array
        ((2.0, 3.0, 0.3), ([2.0], 3.0, [0.3])),
        # one ulp away is another point
        ((2.0, 3.0, 0.3), (2.0, 3.0, float(np.nextafter(0.3, 1.0)))),
    ],
    ids=["transposed", "4-vs-2x2", "scalar-vs-1", "one-ulp"],
)
@pytest.mark.parametrize("upper", [False, True])
def test_issue_1899_the_key_holds_the_shapes_and_every_bit(
    first, second, upper
):
    # Inputs with the same bytes but other shapes, or one ulp apart, are
    # other points: each call is its uncached value, in its own shape.
    for args in (first, second, first, second):
        a, b, x = (np.asarray(v, dtype=float) for v in args)
        for memo, plain in (
            (ag._beta_logs, ag._beta_logs_uncached),
            (ag._beta_log_shape_grad, ag._beta_log_shape_grad_uncached),
        ):
            got = memo(*args, upper)
            want = plain(a, b, x, upper)
            got = got if isinstance(got, tuple) else (got,)
            want = want if isinstance(want, tuple) else (want,)
            for g, w in zip(got, want):
                assert np.shape(g) == np.shape(w)
                assert type(g) is type(w)
                np.testing.assert_array_equal(g, w)


def test_issue_1899_a_forked_child_gets_new_locks():
    # The hook os.register_at_fork runs in a child: each memo's lock is a
    # new one (a lock a parent thread held at the fork stays held in the
    # child), and the memos keep working.
    old = [memo.lock for memo in ag._MEMOS]
    old[0].acquire()
    try:
        ag._new_locks_after_fork()
        assert all(memo.lock is not lock for memo, lock in zip(ag._MEMOS, old))
        assert all(not memo.lock.locked() for memo in ag._MEMOS)
        assert ag._beta_logs(2.0, 3.0, 0.3, False) == ag._beta_logs_uncached(
            2.0, 3.0, 0.3, False
        )
    finally:
        old[0].release()


@pytest.mark.skipif(not hasattr(os, "fork"), reason="needs os.fork")
@pytest.mark.filterwarnings("ignore:.*fork.*:DeprecationWarning")
def test_issue_1947_a_fork_while_another_thread_holds_the_lock():
    # The hook registered with os.register_at_fork at import: a child
    # forked while another thread holds a memo's lock gets a new lock, so
    # its first call does not wait for a thread the child does not have.
    # Without the registration the child deadlocks; the parent waits up
    # to 30 s and then kills it, so the test cannot hang a run. A child
    # not reaped when the parent stops waiting, for any reason (an
    # interrupted run too), is killed and reaped, so none is left behind.
    import threading
    import time

    memo = ag._BETA_LOGS_MEMO
    held, done = threading.Event(), threading.Event()

    def hold():
        with memo.lock:
            held.set()
            done.wait()

    thread = threading.Thread(target=hold)
    thread.start()
    pid, status = None, None
    try:
        held.wait()
        pid = os.fork()
        if pid == 0:  # the child: never returns into pytest
            code = 1
            try:
                got = ag._beta_logs(2.0, 3.0, 0.3, False)
                want = ag._beta_logs_uncached(2.0, 3.0, 0.3, False)
                code = 0 if got == want else 3
            finally:
                os._exit(code)
        done.set()
        thread.join()
        for _ in range(300):
            finished, waited = os.waitpid(pid, os.WNOHANG)
            if finished:
                status = waited
                break
            time.sleep(0.1)
    finally:
        done.set()
        thread.join()
        if pid and status is None:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
    if status is None:
        pytest.fail("the forked child deadlocked on the memo's lock")
    assert os.waitstatus_to_exitcode(status) == 0


def _sum_step_by_step(a, b, y):
    """The sum of ``beta_b_sum_parts`` for one row, a term at a time: its
    value, and whether the terms died out."""
    beta, term, total = b - 1.0, 1.0, 1.0
    for _ in range(20000):
        if not beta >= 1.0:
            return total, False
        term *= beta / (y * (a + beta - 1.0))
        beta -= 1.0
        total += term
        if term <= 1e-17 * total:
            return total, True
    return total, False


# (a, b, standard deviations below the mean): sums of a few terms and of
# thousands, two past the most terms, which are nan, and two that end with
# the shape (a whole b, and not)
_SUMS = [
    (5e3, 1e3, 40.0),
    (1e6, 3e5, 6.0),
    (1e7, 1e7, 6.0),
    (1e10, 1e10, 7.1),
    (1e18, 1e18, 5.0),
    (1e3, 4.0, 1.0),
    (1e3, 30.7, 1.0),
]


@pytest.mark.parametrize("rows", [1, 300])
@pytest.mark.parametrize("a, b, sds", _SUMS)
def test_issue_2043_the_sum_down_the_second_shape_to_the_last_bit(
    a, b, sds, rows
):
    x = a / (a + b) - sds * math.sqrt(a * b / (a + b) ** 3)
    total, died = _sum_step_by_step(a, b, 1.0 - x)
    one = [np.full(rows, v) for v in (a, b, x, 1.0 - x)]
    log_t0, got = ag.beta_b_sum_parts(*one)
    if not died and b > 1e4:
        assert np.isnan(got).all()
        return
    if not died and b % 1:
        # (the shape left over, below 1, is the continued fraction's)
        rest = ag._beta_cf_log(one[0], one[1] - 30.0, one[2], one[3], 1000)
        expected = np.logaddexp(np.log(total), rest - log_t0)
    else:
        expected = np.full(rows, np.log(total))
    np.testing.assert_array_equal(got, expected)


def test_issue_2043_rows_that_stop_at_different_terms():
    a, b, sds = (np.array(v) for v in zip(*_SUMS, strict=True))
    x = a / (a + b) - sds * np.sqrt(a * b / (a + b) ** 3)
    together = ag.beta_b_sum_parts(a, b, x, 1.0 - x)
    alone = [
        ag.beta_b_sum_parts(*(v[k : k + 1] for v in (a, b, x, 1.0 - x)))
        for k in range(a.size)
    ]
    for part in (0, 1):
        np.testing.assert_array_equal(
            together[part], np.concatenate([v[part] for v in alone])
        )


def test_issue_2043_a_long_sum_is_not_stepped_through(monkeypatch):
    # Thousands of terms, each four calls of ``where``: 0.2 s a call, and a
    # GeneralizedF quantile near P = 0 made up to 73 of them.
    calls = []

    class Counting:
        def __getattr__(self, name):
            if name == "where":
                calls.append(name)
            return getattr(np, name)

    a = b = np.array([1e7])
    x = np.array([0.5 - 6.0 * math.sqrt(1.0 / 8e7)])
    expected = np.log(_sum_step_by_step(1e7, 1e7, 1.0 - x[0])[0])
    monkeypatch.setattr(ag, "np", Counting())
    _, total = ag.beta_b_sum_parts(a, b, x, 1.0 - x)
    assert total == expected
    assert len(calls) < 200


def test_a_continued_fraction_by_rows_is_that_of_the_arrays(monkeypatch):
    # A few rows go one by one in Python's floats: the same to the last bit,
    # whether it converges, runs out of terms or has no value
    from surpyval.utils import autograd_gamma_compat as compat

    rng = np.random.default_rng(1)
    for k in range(400):
        size = int(rng.integers(1, 9))
        a, b = 10 ** rng.uniform(-6, 12, (2, size))
        x = np.minimum((a + 1) / (a + b + 2) * rng.uniform(0, 1.2, size), 1.0)
        if k % 10 == 0:
            a[0] = [np.inf, -1.0, np.nan, 0.0][k // 10 % 4]
        if k % 11 == 0:
            x[0] = [0.0, 1.0, np.nan][k % 3]
        both = []
        for most in (64, 0):
            monkeypatch.setattr(compat, "_CF_BY_ROW", most)
            with np.errstate(all="ignore"):
                both.append(compat.beta_cf(a, b, x, 300 if k % 3 else 20))
        np.testing.assert_array_equal(*both)
        assert both[0].shape == x.shape


def test_a_polynomial_by_values_is_that_of_the_arrays(monkeypatch):
    # The incomplete gamma's at a large shape, and the deviance of a mass
    from surpyval.univariate.parametric.distributions import _temme
    from surpyval.utils import saddle_point

    rng = np.random.default_rng(2)
    for k in range(200):
        shape = () if k % 9 == 0 else (int(rng.integers(1, 9)),)
        eta, Q = rng.uniform(-1, 1, shape), rng.uniform(-0.1, 0.1)
        y = rng.normal(size=shape) * 10 ** rng.uniform(-3, 1)
        x = 10 ** rng.uniform(-3, 8, shape)
        m = x * np.exp(rng.normal(size=shape) * 10 ** rng.uniform(-6, 0.5))
        if k % 10 == 0 and shape:
            x[0] = [0.0, np.nan, np.inf][k // 10 % 3]
        both = []
        for most in (16, 0):
            monkeypatch.setattr(_temme, "_BY_VALUE", most)
            monkeypatch.setattr(saddle_point, "_BD0_BY_VALUE", most)
            both.append(
                (_temme._sum(eta, Q), _temme.h(y), saddle_point.bd0(x, m))
            )
        for one, other in zip(*both):
            np.testing.assert_array_equal(one, other)
            assert np.shape(one) == shape
