"""A mixture component's parameter that the data do not determine is not
called verified: a component narrower than the inspection interval that its
failures fall in, whose scale can be anything down to 0
(``MixtureModel._undetermined``)."""

import warnings

import numpy as np
import pytest

import surpyval as surv

#: Inspections 2 apart from 14 (12) on, with a third or more of the units
#: found failed in one interval, and how many were found in each.
FLAT = [
    (14.0, [2, 26, 2, 6, 3, 5, 2, 6, 1, 1, 1]),
    (12.0, [7, 3, 72, 6, 8, 11, 15, 8, 6, 4, 1]),
]


def _inspections(first, n):
    low = first + 2.0 * np.arange(len(n))
    return {"xl": low, "xr": low + 2.0, "n": n, "tl": first}


@pytest.mark.parametrize("first, n", FLAT)
def test_a_flat_scale_is_not_verified_and_is_named(first, n):
    with pytest.warns(UserWarning) as said:
        m = surv.MixtureModel.fit(
            **_inspections(first, n), dist=surv.Gumbel, m=2
        )
    assert m.maximum == "unverified"
    k = int(np.argmin(m.params[:, 1]))
    sigma = m.params[k, 1]
    assert sigma < 0.1
    text = " ".join(str(w.message) for w in said)
    assert "did not reach a verified maximum" in text
    assert f"do not determine sigma ({sigma:.4g}) of mixture component" in text
    assert f"component {k} " in text
    # The likelihood is as high however narrow the component is, and the
    # checks at the fit do not see it
    for share in (0.5, 0.1, 1e-3, 1e-6):
        narrower = np.array(m.params)
        narrower[k, 1] *= share
        moved = float(m.neg_ll_of(m.w, narrower))
        assert moved == pytest.approx(m.neg_ll(), abs=1e-6)
    assert m._polish()


@pytest.mark.parametrize("dist", [surv.Gumbel, surv.Weibull, surv.Normal])
def test_a_scale_that_the_data_determine_is_not_flagged(dist):
    """The same inspections, with the narrow component's failures in three
    of them."""
    n = [2, 9, 26, 7, 4, 3, 5, 2, 6, 1, 1, 1]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = surv.MixtureModel.fit(**_inspections(14.0, n), dist=dist, m=2)
    assert m._undetermined() is None
    assert m.maximum == "not proven"
