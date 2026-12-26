"""The search of a joint fit whose items came under observation late.

Each round of it holds the nodes of the integrals where they are, those of
the chance of having entered too, which the likelihood is divided by. Far
from them that chance falls towards 0, and a round went after it: 350,000
standard errors in 5,000 steps, for minutes, on 14 of 60 such fleets."""

import numpy as np
import pytest

from surpyval import WeibullJointPH
from surpyval.tests._helpers import no_warnings
from surpyval.univariate.joint import joint_ph


def _fleet(seed, n=150, late=True):
    """The fit's arguments for ``n`` units read every 100 days to 1,000, on
    lines that differ, from a random age of 100 to 600 on with ``late``
    (``tl``)."""
    rng = np.random.default_rng(seed)
    x, c, markers, tl = [], [], [], []
    s = np.arange(0.0, 1501.0)
    while len(x) < n:
        level = 3.0 + 0.5 * rng.standard_normal()
        slope = (2.5 + 1.2 * rng.standard_normal()) / 1000.0
        hazard = 1.5 / 1300.0 * np.sqrt(np.maximum(s, 0.5) / 1300.0)
        H = np.cumsum(hazard * np.exp(1.1 * (level - 3.0 + slope * s)))
        life = np.interp(rng.exponential(), H, s, right=1500.0)
        ages = np.arange(0.0, min(life, 1000.0), 100.0)
        read = level + slope * ages + 0.3 * rng.standard_normal(len(ages))
        entry = rng.uniform(100.0, 600.0) if late else 0.0
        if min(life, 1000.0) <= entry:
            continue
        x.append(min(life, 1000.0))
        c.append(int(life >= 1000.0))
        tl.append(entry)
        markers.append({t: y for t, y in zip(ages, read) if t >= entry})
    entered = {"tl": tl} if late else {}
    return dict(x=x, c=c, markers=markers, marker_reference=3.0, **entered)


@pytest.fixture
def asked(monkeypatch):
    """The likelihoods the rounds of a fit ask for, counted (and the fit
    ended past a hundred times what one takes)."""
    count = [0]
    minimize = joint_ph.minimize

    def counted(f, x0, **options):
        def g(v, *args):
            count[0] += 1
            assert count[0] < 5000, "the search has run away"
            return f(v, *args)

        return minimize(g, x0, **options)

    monkeypatch.setattr(joint_ph, "minimize", counted)
    return count


@pytest.mark.parametrize(
    "seed, neg_ll", [(72002, 1130.46420), (72011, 1193.83447)]
)
def test_a_round_does_not_run_away_from_its_nodes(asked, seed, neg_ll):
    # The free search of the first took 25 s (416 s before 0.36's rule over
    # age) and got here too; the second's took 458 s and stopped at 1207.63,
    # "unverified", with half the spread of the slopes; and held to 50
    # standard errors a round, but no less after one too long, at 1207.26
    model = no_warnings(WeibullJointPH.fit, **_fleet(seed))
    assert model.neg_ll() == pytest.approx(neg_ll, abs=1e-5)
    assert model.maximum == "not proven"
    assert asked[0] < 1000


def test_a_search_that_stays_near_its_nodes_is_as_it_was(monkeypatch):
    for data in (_fleet(72000), _fleet(72000, n=60, late=False)):
        held = WeibullJointPH.fit(**data)
        monkeypatch.setattr(joint_ph, "_HELD_WITHIN", np.inf)
        free = WeibullJointPH.fit(**data)
        monkeypatch.undo()
        np.testing.assert_array_equal(held.params, free.params)
