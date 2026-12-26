"""Which theorem a fit names, where two pages speak of one family: a Gamma
with a limited share is on the page of the share, and not on that of the
Gamma's own ceilings."""

import pytest

import surpyval as sp
from surpyval.univariate.parametric._existence import theorem_of_fit
from surpyval.univariate.parametric.fitters.share_proof import by_tangents

X, C = [3, 5, 8, 9, 20], [0, 0, 0, 0, 1]


@pytest.mark.parametrize("dist", [sp.Gamma, sp.LogNormal, sp.Normal])
def test_a_limited_share_reaches_the_theorem_of_the_share(dist):
    model = dist.fit(X, c=C, lfp=True)
    assert model.maximum == "verified"
    fit = (model.dist, model.surv_data, model.params, model.lfp_p)
    assert by_tangents(*fit)
    assert theorem_of_fit(model) == "proofs/limited_share: Theorem 6"


def test_without_a_share_a_gamma_names_its_own_page():
    model = sp.Gamma.fit(X, c=[0, 1, -1, 1, 1])
    assert model.maximum == "verified"
    assert theorem_of_fit(model) == "proofs/gamma_beta_gompertz: Theorem 11"
