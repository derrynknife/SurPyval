"""The four options of ``fit`` that only probability plotting reads.

``heuristic``, ``rr``, ``on_d_is_0`` and ``turnbull_estimator`` change a
fit only with ``how="MPP"``. Given (other than at their defaults) with
another method they were ignored in silence, so the call did not do what
it said; v0.30 warned, and since v0.31 the call is refused, naming the
options to drop.
"""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.optimised_fit import MPP_ONLY_OPTIONS

X = np.array([3.1, 4.7, 5.2, 6.8, 7.5, 8.9, 10.4, 11.0, 12.6, 15.3])
C = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1])

GIVEN = {
    "heuristic": "Blom",
    "rr": "x",
    "on_d_is_0": True,
    "turnbull_estimator": "Kaplan-Meier",
}


def _fit_quietly(**kwargs):
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        return sp.Weibull.fit(X, c=C, **kwargs)


@pytest.mark.parametrize("how", ["MLE", "MPS", "MSE"])
@pytest.mark.parametrize("option", sorted(GIVEN))
def test_an_option_another_method_ignores_is_refused(how, option):
    with pytest.raises(ValueError) as caught:
        sp.Weibull.fit(X, c=C, how=how, **{option: GIVEN[option]})
    message = str(caught.value)
    assert message.startswith(f"Weibull.fit: {option}=")
    assert f"how='{how}' would ignore it" in message
    assert f"drop {option}, or fit with how='MPP'" in message


def test_mom_too():
    x = X[C == 0]
    with pytest.raises(ValueError, match="how='MOM' would ignore it"):
        sp.Weibull.fit(x, how="MOM", rr="x")


def test_every_ignored_option_is_named_once():
    with pytest.raises(ValueError) as caught:
        sp.Weibull.fit(X, c=C, **GIVEN)
    message = str(caught.value)
    assert "drop heuristic, rr, on_d_is_0 and turnbull_estimator" in message
    assert "are read only by how='MPP'" in message


def test_the_defaults_given_by_name_are_taken():
    _fit_quietly(**MPP_ONLY_OPTIONS)
    # in any case, as the heuristic is read
    _fit_quietly(heuristic="nelson-aalen")


def test_mpp_reads_them():
    plain = _fit_quietly(how="MPP")
    model = _fit_quietly(how="MPP", **GIVEN)
    # the options are used: the fit moves
    assert not np.allclose(model.params, plain.params)


def test_a_fit_from_data_is_refused_too():
    data = sp.SurpyvalData(x=X, c=C)
    with pytest.raises(ValueError, match="rr='x' is read only by"):
        sp.Weibull.fit(data, rr="x")


def test_hypoexponential_is_refused_too():
    with pytest.raises(ValueError, match="Hypoexponential.fit: rr='x'"):
        sp.Hypoexponential.fit(X, stages=2, rr="x")


def test_a_misspelt_heuristic_with_another_method_is_not_silent():
    # MLE never read the heuristic, so a name MPP refuses passed unseen
    with pytest.raises(ValueError, match="heuristic='Blomm'"):
        sp.Weibull.fit(X, heuristic="Blomm")
