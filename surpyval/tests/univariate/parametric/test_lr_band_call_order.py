"""A likelihood-ratio band does not depend on what was asked before it.

Each bound of a band is the extreme of the function over the region at
its level, searched from that level's own points (the parameters' walks,
the traced boundary, the estimate), never from another query's answer.
So the same band is the same to the bit computed first on a fresh fit,
point by point on fresh fits, in reverse order, after one side alone, or
after other ``cb`` and ``param_cb`` calls on the same fit.
"""

import warnings

import numpy as np
import pytest

from surpyval.tests.conformance.registry import CASE_BY_NAME

#: (case, level): two-parameter families, whose bands start from the
#: traced boundary; an offset family; a regression; and ExpoWeibull,
#: whose region runs off to its limits.
CASES = [
    ("Weibull", 0.05),
    ("Weibull", 1e-10),
    ("LogNormal", 1e-10),
    ("LogNormal[offset]", 0.05),
    ("WeibullPH", 0.05),
    ("WeibullPH", 1e-10),
    ("ExpoWeibull", 0.05),
    pytest.param("ExpoWeibull", 1e-10, marks=pytest.mark.slow),
]


def _fit(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def _band(model, x, Z, alpha, bound="two-sided"):
    args = (x,) if Z is None else (x, Z)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return np.asarray(
            model.cb(*args, method="lr", alpha_ci=alpha, on="sf", bound=bound),
            float,
        )


@pytest.mark.parametrize("name, alpha", CASES)
def test_a_band_is_the_same_whatever_was_asked_before(name, alpha):
    case = CASE_BY_NAME[name]
    data = case.data()
    x = np.quantile(data["x"], [0.1, 0.3, 0.5, 0.7, 0.9])
    Z = data.get("Z")
    Z = None if Z is None else np.repeat(Z[:1], x.size, axis=0)

    def rows(i):
        return None if Z is None else Z[i]

    first = _band(_fit(case), x, Z, alpha)

    # each point alone, on a fresh fit
    alone = np.vstack(
        [
            _band(_fit(case), x[i : i + 1], rows(slice(i, i + 1)), alpha)
            for i in range(x.size)
        ]
    )
    np.testing.assert_array_equal(alone, first)

    # in reverse order
    back = _band(_fit(case), x[::-1], rows(slice(None, None, -1)), alpha)
    np.testing.assert_array_equal(back[::-1], first)

    # after one side alone at the two-sided band's level (alpha / 2), so
    # that the band's search has that side cached and searches the other
    # side by itself
    for side in ("lower", "upper"):
        model = _fit(case)
        _band(model, x, Z, alpha / 2, bound=side)
        np.testing.assert_array_equal(_band(model, x, Z, alpha), first)

    # after other calls on the same fit: every parameter's interval at
    # this level and another, and bands at other times and levels
    model = _fit(case)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for name_ in (
            model.param_names
            if hasattr(model, "param_names")
            else model.parameter_names
        ):
            model.param_cb(name_, method="lr", alpha_ci=alpha)
            model.param_cb(name_, method="lr", alpha_ci=0.2)
    _band(model, x[::2], rows(slice(None, None, 2)), alpha)
    _band(model, x[1:] * 1.01, rows(slice(1, None)), alpha)
    _band(model, x, Z, 0.2)
    np.testing.assert_array_equal(_band(model, x, Z, alpha), first)
