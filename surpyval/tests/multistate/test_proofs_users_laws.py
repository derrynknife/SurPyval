"""A user's own law that is only called by the name of one of SurPyval's:
the theorems on several causes and states are not about it."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import _answers
from surpyval.multistate import _constant_rates as rates
from surpyval.univariate.competing_risks import (
    _alone,
)
from surpyval.univariate.competing_risks import _constant_rates as causes
from surpyval.univariate.competing_risks import _shape_ratio_proof
from surpyval.utils.no_maximum import fit_anyway

ROWS = np.array([[1, 2], [2, 4], [3, 3], [5, 6], [6, 6], [7, 9], [9, 9.0]])
CAUSES = ["a", "b", "a", "b", "b", "a", None]
FLAGS = [2, 2, 0, 2, 0, 2, 1]
OUT = [("a", "d"), ("a", "w")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _mine(name):
    """An even mixture of the law ``name`` and an Exponential of mean 9,
    called by that ``name``. (On the whole line it is the law itself: there
    it is only that it is not SurPyval's.)"""
    law = getattr(sp, name)
    base = type(law)

    class Mine(base):
        __module__ = "users_own"

        def Hf(self, x, *params):
            import autograd.numpy as anp

            H = base.Hf(self, x, *params)
            if law.support[0] != 0:
                return H
            return -anp.log(0.5 * anp.exp(-H) + 0.5 * anp.exp(-x / 9.0))

        def sf(self, x, *params):
            import autograd.numpy as anp

            return anp.exp(-self.Hf(x, *params))

        def ff(self, x, *params):
            return 1.0 - self.sf(x, *params)

        def df(self, x, *params):
            import autograd.numpy as anp

            f = base.df(self, x, *params)
            if law.support[0] != 0:
                return f
            return 0.5 * f + anp.exp(-x / 9.0) / 18.0

        def hf(self, x, *params):
            return self.df(x, *params) / self.sf(x, *params)

    own = Mine.__new__(Mine)
    own.__dict__.update(law.__dict__)
    return own


@pytest.mark.parametrize(
    "name", ["Weibull", "LogNormal", "LogLogistic", "Normal", "Exponential"]
)
def test_no_theorem_answers_by_a_name(name):
    law, ours = _mine(name), getattr(sp, name)
    assert law.name == name
    e = np.array(CAUSES, dtype=object)
    c, n = np.array(FLAGS), np.ones(len(FLAGS))
    data = (ROWS, c, n, e, None)
    assert _answers._of_causes(["a", "b"], [ours] * 2, data).exists is True
    # one is enough
    for laws in ([law] * 2, [ours, law]):
        assert _answers._of_causes(["a", "b"], laws, data).exists is None
        assert causes.power_of(laws) is None
        params = [ours.fit([2.0, 3, 5]).params] * 2
        assert (
            _shape_ratio_proof.gap_of(["a", "b"], laws, params, data, 1.0)
            is None
        )
    # nor is there said to be no best answer
    rows = np.array([[1, 2], [3, 4], [5, 6.0]])
    start = float(ours.support[0])
    if name != "Exponential":
        seen = _alone.seen_by(
            "b",
            ["a", "b"],
            start,
            rows,
            np.full(3, 2),
            np.ones(3),
            np.array(["a", "a", "b"], dtype=object),
            None,
        )
        assert _alone.proven_none(ours, seen, start)
        assert not _alone.proven_none(law, seen, start)


def test_the_fits_with_such_a_law():
    law = _mine("Weibull")
    with fit_anyway():
        model = sp.ParametricCompetingRisks.fit(
            ROWS, CAUSES, c=FLAGS, dist=law
        )
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"


def test_constant_hazards_are_asked_for_too():
    law = _mine("Exponential")
    assert rates.constant_fitters([sp.Exponential] * 2)
    assert not rates.constant_fitters([sp.Exponential, law])
    x = [0.0, 1, 0, 2, 0, 1, 0, 2]
    s = ["a", "a", "a", "d", "a", "w", "a", "a"]
    model = sp.ParametricPanelMultiState.fit(
        x, s, np.repeat(range(4), 2), transitions=OUT, dist=law
    )
    assert model.maximum != "verified"
    assert _answers.spells_exist(model).exists is None
