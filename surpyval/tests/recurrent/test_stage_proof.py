"""The proofs for fits to failures and trials by stage
(``recurrent/_stage_proof.py``), against the binomial likelihood written out
here at points drawn over all parameters. The seeds were fixed before the
results were seen."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import CrowAMSAADiscrete, LloydLipow
from surpyval.recurrent._stage_proof import (
    Configurations,
    prove_configurations,
    prove_line,
)

SEED = 20261226


def stages(rng, whole=False):
    """The failures and trials of 2 to 8 stages, some failure and some
    success among them; with ``whole`` some success in every stage."""
    while True:
        k = rng.integers(2, 9)
        trials = rng.integers(2, 30, k)
        chance = rng.uniform(0.1, 0.8) * np.arange(1, k + 1.0) ** rng.uniform(
            -1.2, 0.2
        )
        failures = rng.binomial(trials, np.clip(chance, 0, 1))
        if 0 < failures.sum() < trials.sum() and not (
            whole and np.any(failures == trials)
        ):
            return failures.astype(float), trials.astype(float)


def log_likelihood(chance, failures, trials):
    """Of a chance of failure in each stage (the last axis)."""
    with np.errstate(all="ignore"):
        bad = np.where(failures > 0, failures * np.log(chance), 0.0)
        good = trials - failures
        good = np.where(good > 0, good * np.log1p(-chance), 0.0)
        value = np.sum(bad + good, axis=-1)
    inside = np.all((chance >= 0) & (chance <= 1), axis=-1)
    return np.where(inside & np.isfinite(value), value, -np.inf)


def configurations(lam, beta, trials):
    ends = np.append(0.0, np.cumsum(trials))
    rise = ends[1:] ** beta[:, None] - ends[:-1] ** beta[:, None]
    return lam[:, None] * rise / trials


def test_a_crow_amsaa_by_configurations_is_proven():
    rng = np.random.default_rng([SEED, 1])
    proven = asked = 0
    for _ in range(40):
        failures, trials = stages(rng, whole=True)
        seen = np.flatnonzero(failures)
        if seen[0] == failures.size - 1 or seen[-1] == 0:
            continue
        model = CrowAMSAADiscrete.fit(failures, trials)
        gap, better = prove_configurations(failures, trials, model.params)
        assert better is None
        asked += 1
        if gap is None:
            continue
        proven += 1
        assert gap <= 1e-6
        # The first stage's chance and beta, all over
        beta = np.exp(rng.uniform(-6, 3, 20_000))
        first = -np.expm1(-rng.exponential(1.0, 20_000))
        lam = first * trials[0] ** (1 - beta)
        value = log_likelihood(
            configurations(lam, beta, trials), failures, trials
        )
        assert value.max() <= model.log_likelihood + gap + 1e-9
    assert proven > 0.9 * asked > 20


def test_the_ceilings_are_above_the_likelihood():
    rng = np.random.default_rng([SEED, 2])
    for _ in range(40):
        failures, trials = stages(rng)
        of = Configurations(failures, trials)
        cells = np.stack(
            [-rng.exponential(1.0, (80, 3)), rng.exponential(1.0, (80, 3))], 2
        )
        cells[40:] = cells[40:, :1] + 0.05 * (cells[40:] - cells[40:, :1])
        cells[..., 0] += 0.3 * rng.random((80, 1))
        share = rng.dirichlet(np.ones(3), size=60)
        inside = np.einsum("pj,kjx->kpx", share, cells)
        with np.errstate(all="ignore"):
            value = of.value(inside.reshape(-1, 2)).reshape(80, 60)
            ceiling = of.ceilings(cells)
        assert np.all(value <= ceiling[:, None] + 1e-9)
        # The formula is the likelihood
        x, beta = inside.reshape(-1, 2).T
        lam = np.exp(x) * trials[0] ** (1 - beta)
        plain = log_likelihood(
            configurations(lam, beta, trials), failures, trials
        )
        same = np.isfinite(plain) & (x < -1e-9)
        np.testing.assert_allclose(
            value.ravel()[same], plain[same], rtol=1e-8, atol=1e-8
        )
        # Beyond the rectangle nothing is as high as the goal
        goal = float(np.max(value)) - 5.0
        found = of.rectangle(goal)
        if found is not None:
            top, (least, low, high) = found
            out = (x < least) | (beta < low) | (beta > high)
            assert top < goal
            assert np.all(value.ravel()[out] <= top + 1e-9)


def test_a_crow_amsaa_that_is_not_the_best():
    failures, trials = np.array([5, 3, 4, 4]), np.array([14, 19, 15, 20])
    model = CrowAMSAADiscrete.fit(failures, trials)
    gap, better = prove_configurations(
        failures, trials, model.params * [0.9, 1.1]
    )
    assert gap is None
    worse, found, best = (
        log_likelihood(
            configurations(*np.array(p)[:, None], trials), failures, trials
        )[0]
        for p in (model.params * [0.9, 1.1], better, model.params)
    )
    assert worse < found <= best + 1e-9


def test_a_lloyd_lipow_is_proven_on_its_edges_too():
    rng = np.random.default_rng([SEED, 3])
    level = 0
    for _ in range(60):
        failures, trials = stages(rng)
        stage = np.arange(1.0, failures.size + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = LloydLipow.fit(failures, trials)
        assert model.maximum == "verified"
        assert 0 <= model.maximum_gap <= 1e-6
        level += model.params[1] < 1e-6
        limit = rng.random(20_000)
        limit[::10] = 1.0
        alpha = limit * rng.random(20_000)
        alpha[::7] = 0.0
        chance = 1 - limit[:, None] + alpha[:, None] / stage
        value = log_likelihood(chance, failures, trials)
        assert value.max() <= model.log_likelihood + model.maximum_gap + 1e-9
        worse = [0.5 * model.params[0], 0.0]
        assert prove_line(failures, trials, stage, worse) is None
    assert 5 < level < 55


@pytest.mark.parametrize("params", [[0.7, 0.2], [0.9, 0.0]])
def test_the_plane_is_no_proof_away_from_the_best(params):
    failures, trials = np.array([6.0, 5, 4, 3, 3, 2]), np.full(6, 10.0)
    assert prove_line(failures, trials, np.arange(1.0, 7), params) is None


@pytest.mark.parametrize(
    "failures, trials, chance",
    [
        # Two chances, two parameters: each its own share
        ([1, 2], [3, 2], [1 / 3, 1.0]),
        ([11, 8], [11, 27], [1.0, 8 / 27]),
        ([0, 1, 1, 2, 1, 2], [3, 2, 2, 3, 1, 2], None),
        ([3, 3, 1], [3, 4, 9], None),
    ],
)
def test_no_chance_of_failure_is_above_1(failures, trials, chance):
    # Every trial of a configuration failed. The likelihood was the same at
    # any chance from 1 up there, and the fit had chances to 2.04
    failures, trials = np.array(failures, float), np.array(trials, float)
    with pytest.warns(UserWarning, match="edge of the parameters"):
        model = CrowAMSAADiscrete.fit(failures, trials)
    assert model.maximum == "verified" and model.maximum_gap <= 1e-6
    fitted = 1.0 - model.reliability(np.arange(1, failures.size + 1))
    assert fitted.max() == pytest.approx(1.0, abs=1e-9)
    assert fitted.max() <= 1.0 + 1e-12
    if chance is not None:
        assert fitted == pytest.approx(chance, abs=1e-6)
    # Against the likelihood written out, over the models there are
    rng = np.random.default_rng([SEED, 9])
    beta = np.exp(rng.uniform(-4, 3, 50_000))
    lam = -np.expm1(-rng.exponential(1.0, 50_000)) * trials[0] ** (1 - beta)
    value = log_likelihood(configurations(lam, beta, trials), failures, trials)
    assert value.max() <= model.log_likelihood + 1e-6


def test_a_configuration_that_all_failed_and_the_best_inside():
    failures, trials = np.array([4, 7, 0]), np.array([12, 9, 1])
    with_all = np.array([5, 1, 3, 4]), np.array([14, 1, 15, 20])
    for F, N in ((failures, trials), with_all):
        model = CrowAMSAADiscrete.fit(F, N)
        assert np.all(model.reliability(np.arange(1, F.size + 1)) >= -1e-12)
