"""An offset LogLogistic whose offset runs off on truncated lives (#2043).

As the offset runs to minus infinity a LogLogistic tends to a Logistic. On
lives past a window's start that look exponential the Logistic's location
runs off too, and has no maximum to compare the fit with. The likelihood is
then level to rounding where the search stops, at an offset of -9e4 or
-1e6, and on some processors the fit said "verified", with no warning."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric.fitters._truncated_limits import (
    exponential_limit,
    offset_past_logistic,
)
from surpyval.univariate.parametric.optimised_fit import OptimisedFitMixin


def _past_a_start(seed):
    rng = np.random.default_rng([2043, seed])
    n = int(rng.integers(12, 60))
    return {"x": np.round(10.0 + rng.exponential(9, n), 3), "tl": 10.0}


def _before_an_end():
    rng = np.random.default_rng([2043, 7, 2, 38])
    n = int(rng.integers(12, 120))
    x = 20 - rng.exponential(5, 20 * n)
    return {"x": x[x > 0][:n], "tr": 20.0}


#: Data, and where one processor's search stopped (alpha, beta, gamma)
STOPPED = {
    "past a start": (
        _past_a_start(1),
        (74441.80872065, 12975.77755154, -93540.11703642737),
    ),
    "further out": (
        _past_a_start(57),
        (961118.12325964, 95154.70834188, -1170520.3027614627),
    ),
    "before an end": (_before_an_end(), (1.523e6, 4.11e4, -1.734e5)),
}


def _stopped_at(monkeypatch, data, params):
    """The fit, and what it warned, with its search stopped at ``params``
    and nothing seen there but a maximum: which processors do so hangs on
    the last digits."""
    search = OptimisedFitMixin._fit_numerically

    def as_found(self, *args, **kwargs):
        results = search(self, *args, **kwargs)
        if self.name == "LogLogistic" and "_verified" in results:
            *core, gamma = params
            neg_ll = float(
                self._neg_ll_func(sp.SurpyvalData(**data), *params, 0.0, 1.0)
            )
            results.update(params=np.array(core), gamma=gamma)
            results.update(_neg_ll=neg_ll, log_likelihood=-neg_ll)
            results.update(_verified=True, _warning=None, _off_bound=None)
            results.update(_runaway=[], _falling_to_0=[], _runaway_limits={})
        return results

    with monkeypatch.context() as patch:
        patch.setattr(OptimisedFitMixin, "_fit_numerically", as_found)
        return _fitted(data)


def _fitted(data):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.LogLogistic.fit(offset=True, **data)
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize("case", STOPPED)
def test_a_stop_far_out_is_not_a_maximum(monkeypatch, case):
    data, params = STOPPED[case]
    model, said = _stopped_at(monkeypatch, data, params)
    assert model.gamma == params[-1]
    assert model.maximum == "no finite maximum"
    (text,) = said
    assert "keeps increasing as gamma (" in text and "run on" in text
    # (the Logistic has no maximum here either)
    assert "surpyval.Logistic" not in text


def test_nor_is_the_whole_fits():
    # On the processor of the two stops above both said "verified"
    for data, _ in STOPPED.values():
        model, said = _fitted(data)
        assert model.maximum == "no finite maximum"
        assert len(said) == 1


def test_an_exponential_from_the_windows_start_is_above_the_stop():
    data, params = STOPPED["past a start"]
    after = data["x"] - 10.0
    law = after.size * (1.0 + np.log(np.mean(after)))
    seen = sp.SurpyvalData(**data)
    assert exponential_limit(seen, False) == (pytest.approx(law), 1)
    fit = sp.LogLogistic._neg_ll_func(seen, *params, 0.0, 1.0)
    assert fit - law == pytest.approx(4.27e-5, abs=1e-6)


def test_a_maximum_by_the_data_is_left_to_the_search():
    # The law is above this one too, but its offset is beside the first
    # failure: a maximum, if not the highest, and the fit says so
    data = _past_a_start(7)
    model, said = _fitted(data)
    assert model.maximum == "local maximum" and len(said) == 1
    assert "higher in its limit as the offset runs to minus" in said[0]
    assert "a Logistic, which no LogLogistic reaches" in said[0]
    assert model.gamma == pytest.approx(10.4126, abs=1e-4)
    law, _ = exponential_limit(model.surv_data, False)
    assert model.neg_ll() > law + 0.9


def test_a_law_with_a_member_above_it_is_not_the_supremum():
    # The squares of these times average more than twice the square of their
    # mean, so an offset nearer them is more likely than the law: a fit
    # stopped below it has not shown that there is no maximum
    data = _past_a_start(4)
    seen = sp.SurpyvalData(**data)
    after = data["x"] - 10.0
    assert np.mean(after**2) > 2 * np.mean(after) ** 2
    law, _ = exponential_limit(seen, False)
    assert not offset_past_logistic(sp.LogLogistic, seen, -1e6, law + 1e-4)
    # and those of another sample less
    seen = sp.SurpyvalData(**_past_a_start(1))
    law, _ = exponential_limit(seen, False)
    assert offset_past_logistic(sp.LogLogistic, seen, -1e6, law + 1e-4)
    assert not offset_past_logistic(sp.LogLogistic, seen, -1e6, law - 1e-4)
