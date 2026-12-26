"""The spread of each varying parameter of a joint fit given the others'
(``_unexplained_spreads``), by which a search's answer on an edge of the
valid spreads that is not held is refused certification."""

import numpy as np

from surpyval.univariate.joint import joint_ph


def _given_the_others(D, k):
    """``D_kk - D_k,o D_oo^-1 D_o,k``'s square root, the closed form."""
    o = [i for i in range(D.shape[0]) if i != k]
    rest = D[k, o] @ np.linalg.solve(D[np.ix_(o, o)], D[o, k])
    return np.sqrt(D[k, k] - rest)


def test_each_spread_given_the_others(monkeypatch):
    monkeypatch.setattr(
        joint_ph, "_spread_reach", lambda m, a, t: np.array([2.0, 1.0, 0.5])
    )
    L = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [0.3, -0.4, 0.5]])
    D = L @ L.T
    got = joint_ph._unexplained_spreads(None, None, {"L": L})
    want = [_given_the_others(D, k) * r for k, r in enumerate([2, 1, 0.5])]
    np.testing.assert_allclose(got, want, rtol=1e-12)
    # the order of the parameters does not matter
    P = [2, 0, 1]
    monkeypatch.setattr(
        joint_ph, "_spread_reach", lambda m, a, t: np.array([0.5, 2.0, 1.0])
    )
    permuted = np.linalg.cholesky(D[np.ix_(P, P)])
    again = joint_ph._unexplained_spreads(None, None, {"L": permuted})
    np.testing.assert_allclose(again, np.array(want)[P], rtol=1e-12)


def test_a_combination_of_two_others_with_no_pair_at_one(monkeypatch):
    # c = a + b, with a part of its own of 1e-10: no correlation near 1
    monkeypatch.setattr(joint_ph, "_spread_reach", lambda m, a, t: np.ones(3))
    L = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 1.0, 1e-10]])
    D = L @ L.T
    corr = D / np.sqrt(np.outer(np.diag(D), np.diag(D)))
    assert np.max(np.abs(corr - np.eye(3))) < 0.75
    got = joint_ph._unexplained_spreads(None, None, {"L": L})
    assert np.all(got < 1e-9)
    # exactly on the edge: 0, not nan
    L[2, 2] = 0.0
    assert np.all(joint_ph._unexplained_spreads(None, None, {"L": L}) == 0)


def _model(L):
    from types import SimpleNamespace

    layout = SimpleNamespace(
        q=L.shape[0],
        varying=tuple(range(L.shape[0])),
        unpack=lambda u: {"L": L},
    )
    return SimpleNamespace(layout=layout)


def test_only_an_edge_the_fit_cannot_hold_is_refused(monkeypatch):
    import pytest

    monkeypatch.setattr(joint_ph, "_spread_reach", lambda m, a, t: np.ones(3))
    names = ["a", "b", "c"]

    def certified(L):
        return joint_ph._certified_off_the_edges(
            _model(np.asarray(L, dtype=float)), None, np.zeros(1), names
        )

    # c = a + b to 1e-4 of the noise: no pair, no spread near its edge
    with pytest.warns(UserWarning, match="'a', 'b', 'c'.*several"):
        assert certified([[1, 0, 0], [0, 1, 0], [1, 1, 1e-4]]) == "unverified"
    # well inside the valid spreads
    assert certified([[1, 0, 0], [0.5, 1, 0], [0.2, 0.3, 1]]) == "not proven"
    # a pair at +-1 (c = 2 b) and a spread at 0: the edges a fit holds,
    # whose handling stands
    assert certified([[1, 0, 0], [0, 1, 0], [0, 2, 1e-4]]) == "not proven"
    assert certified([[1, 0, 0], [0, 1, 0], [0, 0, 1e-4]]) == "not proven"
