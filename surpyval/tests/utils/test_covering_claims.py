"""What ``covering_proof`` says of a cell, of the region round the fit and of
a zone far out holds at points in it, and neither of its two proofs goes
through on data for which the other holds. Each rule that a proof rests on is
held here by a test that fails without it."""

import numpy as np
import pytest

from surpyval.tests.utils.test_covering_laws import rows
from surpyval.utils.covering_laws import LAWS, natural
from surpyval.utils.covering_proof import (
    TOLERANCE,
    _around,
    _further,
    _Look,
    _Search,
    _zones,
    cover,
)

INF = np.inf


def heavy(seed, law, units=5):
    # late entry, and times since entry that vary more than an exponential's
    rng = np.random.default_rng([seed, 8])
    entry = np.round(rng.uniform(0, 0.1, units), 2)
    v = entry + np.r_[np.round(rng.uniform(0.01, 0.06, units - 1), 2), 0.9]
    i = np.full(units, INF)
    return LAWS[law](np.ones((units, 1)), entry, v, v, i, np.ones(units))


def sample(seed, law, units=5):
    rng = np.random.default_rng([seed, 7])
    v = np.round(rng.uniform(0.2, 1, units), 2)
    entry = np.where(
        rng.random(units) < 0.7,
        np.round(v * rng.uniform(0, 0.9, units), 2),
        -INF,
    )
    r = np.where(
        rng.random(units) < 0.7,
        np.round(np.minimum(v * rng.uniform(1.05, 3, units), 9), 2),
        INF,
    )
    k = rng.integers(0, 4, units)
    s, e = v.copy(), v.copy()
    e = np.where(k == 1, r, e)
    s = np.where(k == 2, entry, s)
    s = np.where((k == 3) & np.isfinite(entry), (entry + v) / 2, s)
    e = np.where((k == 3) & np.isfinite(r), (r + v) / 2, e)
    return LAWS[law](np.ones((units, 1)), entry, s, e, r, np.ones(units))


@pytest.mark.parametrize("law", ["logit", "cloglog", "probit"])
def test_neither_proof_holds_where_the_other_does(law):
    seen = [0, 0]
    with np.errstate(all="ignore"):
        for seed in range(6):
            M = (heavy if seed % 2 else sample)(seed, law)
            if not M.n.size:
                continue
            found = cover(
                M,
                (
                    natural(np.array([0.0, 3.0]))
                    if law == "probit"
                    else [0.0, 3.0]
                ),
                True,
                2500,
            )
            if found.proven:
                seen[0] += 1
                for out in (
                    found.at,
                    _further(M, found.at, True),
                    found.at * np.array([30.0, 1]),
                ):
                    assert not _Search(M, out, True, 600, None, True).run()[
                        0
                    ], (seed, "none claimed", out)
            elif found.none:
                seen[1] += 1
                at = found.at
                S = _Search(M, at, True, 600, None)
                try:
                    ok = S.run()[0]
                except ValueError:
                    continue
                assert not (ok and S.below(600)[0]), (seed, "best claimed", at)
    assert min(seen) >= 1


@pytest.mark.parametrize("law", ["logit", "cloglog", "probit"])
def test_a_count_is_as_many_rows(law):
    M = sample(3, law)
    at = np.array([[-2.0, 3.0]])
    a = [np.r_[x, x[:2]] for x in (M.l, M.s, M.e, M.r, M.n)]
    k = len(a[0])
    two = LAWS[law](np.ones((k, 1)), *a)
    n = np.ones(len(M.n))
    n[:2] = 2
    one = LAWS[law](np.ones((len(n), 1)), M.l, M.s, M.e, M.r, n * M.n)
    np.testing.assert_allclose(one.value(at), two.value(at))
    assert one.value(at)[0] != M.value(at)[0]


def look_at(M, rng, cells, wide=3.0):
    """Cells of two covariate coordinates and b, some corners directions."""
    d = M.X.shape[1] + 1
    T = rng.normal(size=(cells, d + 1, d)) * np.exp(
        rng.normal(size=(cells, 1, 1))
    )
    fin = np.ones((cells, d + 1), bool)
    k = rng.integers(0, d, cells)
    for i in range(cells):
        fin[i, d + 1 - k[i] :] = False
    T[..., -1] = np.where(fin, 1 + 0.3 * rng.random((cells, d + 1)), 0.0)
    mg = T[..., :-1] @ M.G.T
    return _Look(
        np.zeros((cells, d + 1), int), T, fin, mg, mg[..., M.g], T[..., -1]
    )


def points_in(look, rng, many=60):
    C, V = look.fin.shape
    w = rng.dirichlet(np.ones(V) * 0.5, (C, many))
    f = look.fin[:, None]
    out = w * np.exp(3 * rng.normal(size=(C, many, 1)))
    w = np.where(f, w / np.sum(w * f, -1, keepdims=True), out)
    return np.einsum("ckv,cvd->ckd", w, look.at)


@pytest.mark.parametrize("law", ["logit", "cloglog"])
def test_where_it_is_said_to_rise_it_does(law):
    said = 0
    for seed in range(30):
        M, rng = rows(seed, law, "late" if law == "logit" else "both", units=3)
        S = _Search(M, np.array([0.0, 0.0, 1.0]), True, 10, None)
        with np.errstate(all="ignore"):
            for t in range(6):
                d = rng.normal(size=2)
                look = look_at(M, rng, 200)
                # corners pushed out the way d goes, so that some are asked
                push = (
                    np.where(
                        look.fin,
                        rng.exponential([0.7, 4][t % 2], look.fin.shape),
                        1.0,
                    )[..., None]
                    * d
                )
                look.at[..., :-1] = look.at[..., :-1] * 0.5 + push
                look.mg = look.at[..., :-1] @ M.G.T
                look.mu = look.mg[..., M.g]
                b = np.where(look.fin, look.b, np.nan)
                b0, b1 = np.nanmin(b, 1), np.nanmax(b, 1)
                way = np.broadcast_to(M.G @ d, (200, len(M.G)))
                done = S._runs(look, way, b0, b1)
                said += done.sum()
                if not done.any():
                    continue
                P = points_in(look, rng)[done].reshape(-1, 3)
                by = M.slopes(P[:, :-1] @ M.X.T, P[:, -1:])[0] * M.n
                slope = by @ (M.X @ d)
                size = np.abs(by) @ np.abs(M.X @ d)
                known = np.isfinite(slope) & (
                    np.max(np.abs(P[:, :-1] @ M.G.T), 1) < 20
                )
                assert np.all(slope[known] > -1e-7 * size[known]), seed
    assert said > 50


@pytest.mark.parametrize("law", ["logit", "cloglog", "probit"])
def test_the_likelihood_is_concave_round_the_fit(law):
    some = 0
    for seed in range(12):
        M, rng = rows(seed, law, "both", units=6)
        with np.errstate(all="ignore"):
            at = cover(M, [0.0, 0.0, 1.0], most=300).at
            f = _around(M, at, float(M.value(at)[0]), True)
            if f.S is None or not f.R > 0:
                continue
            some += 1
            for w in rng.normal(size=(60, 3)):
                p = f.at + f.S @ (
                    w / np.linalg.norm(w) * f.R * rng.random() ** 0.3
                )
                assert p[-1] > 0
                assert np.linalg.eigvalsh(f.S.T @ M.bend(p) @ f.S).max() < 0, (
                    seed,
                    f.R,
                )
    assert some >= 3


def test_a_cell_at_the_edge_that_is_level_with_the_fit_is_kept():
    M, rng = rows(7, "logit", "both", units=14)
    S = _Search(M, np.array([0.0, 0.0, 1.0]), True, 10, None)
    look = look_at(M, rng, 3)
    look.fin[0] = True
    look.b[0] = 1.0
    look.fin[1:, -1] = False
    v = S.fit.value
    done, near = S._done(np.array([v, v + TOLERANCE / 4, v - 1e-3]), look)
    assert done.all() and near.tolist() == [False, True, False]


def test_a_plane_that_rises_for_ever_is_no_ceiling():
    fin = np.array([[True, True, False]] * 2)
    assert _Search._highest(
        np.array([[1.0, 2.0, 1e-300], [1.0, 2.0, 0.0]]), fin
    ).tolist() == [np.inf, 2.0]


@pytest.mark.parametrize("law", ["logit", "cloglog"])
def test_nothing_is_level_in_a_zone(law):
    """A zone holds for the b of its range only, and no slope is 0 there."""
    zones = 0
    for seed in range(40):
        M, rng = rows(seed, law, "late" if law == "logit" else "both", units=3)
        for _ in range(3):
            d = rng.normal(size=2)
            at = np.r_[d * 30, 1.0]
            with np.errstate(all="ignore"):
                Z = _zones(M, at, None)
            for z in Z:
                zones += 1
                mu = z.side * (z.far + rng.exponential(1, (100, len(z.side))))
                ends = np.array([z.b0, z.b1])
                look = look_at(M, rng, 1)
                look.fin[:] = True
                look.mg = np.repeat((z.side * (z.far + 1))[None, None], 4, 1)
                assert z.holds(look, ends[:1], ends[1:]).all()
                assert (
                    not z.holds(look, ends[:1] * 0.9, ends[1:]).any()
                    and not z.holds(look, ends[:1], ends[1:] * 1.1).any()
                )
                b = rng.uniform(z.b0, z.b1, (100, 1))
                by = M.slopes(mu[:, M.g], b)[0] * M.n
                group = np.stack(
                    [
                        by[:, M.g == g].sum(1) * z.side[g]
                        for g in range(len(z.side))
                    ],
                    1,
                )
                # some group rises, or nothing could
                assert (group[:, z.side != 0] > 0).any(1).all()
    assert zones > 10


def test_a_cell_with_a_point_on_the_other_side_is_not_said_to_rise():
    # what the slope far out is bounded by holds where each predictor has
    # the sign that it runs off to
    M, rng = rows(7, "logit", "late", units=3)
    search = _Search(M, np.array([0.0, 0.0, 1.0]), True, 10, None)
    said, cells = 0, 300
    for _ in range(20):
        d = rng.normal(size=2)
        side = np.sign(M.G @ d)
        look = look_at(M, rng, cells)
        look.fin[:] = True
        look.b[:] = 1.0
        look.mg = side * (3 + rng.random((cells, 4, len(side))))
        way = np.broadcast_to(M.G @ d, (cells, len(side)))
        ends = np.ones(cells), np.ones(cells)
        with np.errstate(all="ignore"):
            before = search._runs(look, way, *ends)
            look.mg[:, 0] *= -1
            after = search._runs(look, way, *ends)
            # and a direction that takes a predictor to the other side
            look.mg[:, 0] *= -1
            look.fin[:, 0] = False
            look.mg[:, 0] = -side
            away = search._runs(look, way, *ends)
        said += int(before.sum())
        assert not after.any() and not away.any()
    assert said > 100
