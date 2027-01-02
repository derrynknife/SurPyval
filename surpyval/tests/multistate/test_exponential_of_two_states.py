"""The closed form of a panel likelihood's step (``_forward._of_two_states``)
in a model of three states of which one is never left, against the matrix
exponential in 120 digits."""

import numpy as np
import pytest

from surpyval.multistate import _forward

MOVES = ((0, 1), (1, 0), (0, 2), (1, 2))
FROM, TO = np.array(MOVES).T


def generators(rates):
    out = np.zeros((rates.shape[1], 3, 3))
    for (g, h), rate in zip(MOVES, rates):
        out[:, g, h] = rate
    out[:, range(3), range(3)] = -out.sum(axis=-1)
    return out


def in_120_digits(omega):
    """The exponential, right to 120 digits (each squaring can double what it
    is off by)."""
    mp = pytest.importorskip("mpmath").mp.clone()
    mp.dps = 120 + int(max(0.0, 2 * np.log10(1 + np.abs(omega).max())))
    A = mp.matrix(3, 3)
    for g in range(3):
        for h in range(3):
            if g != h:
                A[g, h] = mp.mpf(float(omega[g, h]))
                A[g, g] -= A[g, h]
    norm = max(1, *(-4 * A[g, g] for g in range(3)))
    halvings = int(mp.ceil(mp.log(norm, 2)))
    P = mp.expm(A / mp.mpf(2) ** halvings)
    for _ in range(halvings):
        P = P * P
    return np.array(P.tolist(), dtype=float)


def drawn(kind):
    rng = np.random.default_rng(5)
    rates = 10.0 ** rng.uniform(-9, 2, (4, 12))
    a, b, p, q = rates
    if isinstance(kind, int):
        rates *= 10.0 ** rng.uniform(0, kind, (4, 12))
    elif kind == "past 1e30":
        rates[:] = 10.0 ** rng.uniform(30, 60, (4, 12))
    elif kind == "the largest":
        rates[:] = 10.0 ** rng.uniform(290, 299, (4, 12))
        rates[2:, ::2] = 1.0
    elif kind == "far and close":
        # (large, and the same but for their last digits, one way)
        a[:] = 10.0 ** rng.uniform(0, 14, 12)
        b[:] = p[:] = 0.0
        q[:] = a * (1 + 10.0 ** rng.uniform(-16, -10, 12))
    elif kind == "far apart":
        a[:], q[:] = 1e209, 10.0 ** rng.uniform(-220, -200, 12)
        b[:] = p[:] = 0.0
    elif kind == "one way":
        b[:] = 0.0
    elif kind == "no way to the end":
        p[:] = q[:] = 0.0
    elif kind == "one rate twice":
        b[:], q[:] = 0.0, a + p
    else:
        a[:], p[:] = 10.0 ** rng.uniform(-1, 1.5, (2, 12))
        b[:] = a * kind**2
        q[:] = (a + p) * (1 + kind * rng.uniform(-1, 1, 12)) - b
    return generators(rates)


@pytest.mark.parametrize(
    "kind",
    [0, 6, 15, 27, 100, "past 1e30", "the largest"]
    + ["far and close", "far apart"]
    + ["one way", "no way to the end", "one rate twice"]
    # (rates close to one another, on both sides of where the series begins)
    + [1e-2, 1e-3, 1e-4, 1e-7, 1e-11, 1e-15],
)
def test_right_in_every_digit(kind):
    omega = drawn(kind)
    P = _forward._of_two_states(omega, FROM, TO)
    exact = np.array([in_120_digits(one) for one in omega])
    seen = exact > 1e-250
    np.testing.assert_allclose(P[seen], exact[seen], rtol=1e-11)
    np.testing.assert_allclose(P[~seen], 0.0, atol=1e-249)
    np.testing.assert_allclose(P.sum(axis=-1), 1.0, rtol=1e-12)


@pytest.mark.parametrize(
    "omega, frm, to",
    [
        # (an element below 0, of the commutator)
        (generators(np.array([[3.0], [-0.01], [1.0], [2.0]])), FROM, TO),
        # (small ones)
        (generators(np.full((4, 1), 0.01)), FROM, TO),
        # (no state that is never left)
        (
            np.array([[[-2.0, 2.0, 0.0], [0.0, -3.0, 3.0], [1.0, 0.0, -1.0]]]),
            np.array([0, 1, 2]),
            np.array([1, 2, 0]),
        ),
    ],
)
def test_the_others_are_left_to_the_general_one(omega, frm, to):
    np.testing.assert_array_equal(
        _forward._of_two_states(omega, frm, to), _forward.exponential(omega)
    )


def test_states_in_any_order():
    """The state that is never left first, and a stack of both kinds."""
    omega = np.concatenate([drawn(6), generators(np.full((4, 2), 0.01))])
    order = np.array([1, 2, 0])  # (0, 1 and 2 are now called 1, 2 and 0)
    back = np.argsort(order)
    P = _forward._of_two_states(
        omega[:, back][:, :, back], order[FROM], order[TO]
    )
    np.testing.assert_allclose(
        P[:, order][:, :, order],
        _forward._of_two_states(omega, FROM, TO),
        rtol=1e-12,
    )


def test_only_a_likelihood_takes_it(monkeypatch):
    """A prediction's step is the general exponential."""

    def not_here(*args):
        raise AssertionError("the closed form in a prediction")

    monkeypatch.setattr(_forward, "_of_two_states", not_here)
    one = np.ones((1, 4))
    step = (np.ones(1), one, one, one, 2 * one, FROM, TO, 3)
    np.testing.assert_allclose(
        _forward._step_values(*step).sum(axis=-1), 1.0, rtol=1e-14
    )
    with pytest.raises(AssertionError, match="in a prediction"):
        _forward._step_values(*step, fitting=True)


def test_a_likelihood_keeps_the_ratio_of_two_rates_past_the_cap():
    """1e40 to the one state and 1e45 back: the units are in the first, and
    not in each with chance 1/2, as with both rates held at 1e30."""
    none, some = np.zeros((1, 4)), np.array([[1e40, 1e45, 0.0, 0.0]])
    step = (np.ones(1), some, some, none, some, FROM, TO, 3)
    P = _forward._step_values(*step, fitting=True)[0]
    np.testing.assert_allclose(P[:2, 1], 1e-5, rtol=1e-4)
    np.testing.assert_allclose(P[:2, 0], 1.0, rtol=1e-4)
