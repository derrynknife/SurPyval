"""A model read back from a dictionary that holds its data has them for
whichever bound asks for them first (``Parametric.surv_data``)."""

import json
import warnings

import numpy as np
import pytest

import surpyval as surv

_X = [1.2, 2.1, 2.9, 3.3, 4.0, 4.6, 5.1, 6.4, 7.7, 9.3]
_C = [0, 0, 1, 0, 0, 0, 1, 0, 0, 1]


def _read_back(model, with_data=True):
    text = json.dumps(model.to_dict(with_data=with_data))
    return surv.from_dict(json.loads(text))


def test_issue_2488_the_first_bound_asked_has_the_data():
    # (each was an AttributeError, by a method that did not ask for them)
    x = np.array(_X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = surv.Beta.fit(x / 12, _C, lfp=True)
        again = _read_back(model)
        got, by_fit = again.quantile_cb([0.5]), model.quantile_cb([0.5])
        far = _read_back(surv.GeneralizedF.fit(x, _C))
        assert far._lr_searches()._lr_of_functions() is not None
    np.testing.assert_allclose(got, by_fit, rtol=1e-8)


def test_the_data_are_rebuilt_once_and_only_where_there_are_any():
    model = surv.Weibull.fit(_X, _C, n=[1, 2] * 5, tl=0.5)
    again = _read_back(model)
    data = again.surv_data
    assert again.surv_data is data
    for name in ("x", "c", "n", "t"):
        np.testing.assert_array_equal(
            getattr(data, name), getattr(model.surv_data, name)
        )
    plain = _read_back(model, with_data=False)
    assert not hasattr(plain, "surv_data")
    with pytest.raises(ValueError, match="saved without its data"):
        plain.cb([3.0], method="lr")
