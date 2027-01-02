"""Whether data have a best answer by ``how="MPS"`` or ``"MSE"`` is asked
before the fit's other checks (``_other_measures.data_have_one``). Data that
these refuse are refused in their words, and never stop in that question."""

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._other_measures import data_have_one
from surpyval.utils.no_maximum import NoFiniteMaximumError

TOO_FEW = r"has \d free parameter\(s\) but the data contains only \d distinct"
INF = np.inf
LAWS = [
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Gamma",
    "Normal",
    "GumbelLEV",
    "Uniform",
    "BirnbaumSaunders",
    "ExpoWeibull",
]


def _own():
    class Own(type(sp.Weibull)):
        """A user's own."""

    return Own("Weibull")


def _too_few(dist, how, **data):
    with pytest.raises(NoFiniteMaximumError, match=TOO_FEW):
        dist.fit(how=how, **data)


@pytest.mark.parametrize(
    "data",
    [
        dict(x=[10, 10], tr=14),
        dict(x=[10], n=[4], tr=14),
        dict(x=[10, 10], tr=[14, 15]),
        dict(x=[10, 10], tr=[INF, 14]),
        dict(x=[10, 10], tl=2, tr=14),
        dict(x=[10, 10], t=[[2, 14], [2, 14]]),
        dict(x=[[8, 10], [8, 10]], c=[2, 2], tr=14),
        dict(x=[10, 10], tl=2),
    ],
)
@pytest.mark.parametrize("law", LAWS)
def test_least_squares_with_a_window_and_too_few_ages(law, data):
    _too_few(getattr(sp, law), "MSE", **data)


def test_so_it_is_of_a_users_own_law_and_from_a_frame():
    _too_few(_own(), "MSE", x=[10, 10], tr=14)
    frame = {"age": [10, 10], "end": [14, 14]}
    pd = pytest.importorskip("pandas")
    with pytest.raises(NoFiniteMaximumError, match=TOO_FEW):
        sp.Weibull.fit_from_df(
            pd.DataFrame(frame), "age", tr_col="end", how="MSE"
        )


@pytest.mark.parametrize("window", [dict(tl=2), dict(tr=20)])
def test_least_squares_with_a_window_and_ages_enough(window):
    """Least squares refused every window until 0.37."""
    model = sp.Weibull.fit([3, 5, 8, 13], how="MSE", **window)
    assert model.maximum_exists
    assert model.maximum_check().gap < 1e-8


@pytest.mark.parametrize(
    "data",
    [
        dict(x=[INF, INF]),
        dict(x=[INF, INF, INF], c=[0, 0, 1]),
        dict(x=[INF, INF], c=[-1, 0]),
        dict(x=[-5, 12], c=[0, 1]),
        dict(x=[0, 12], c=[0, 1]),
        dict(x=[10, 10], tl=[-INF, 2]),
    ],
)
@pytest.mark.parametrize("own", [False, True])
def test_spacings_of_ages_that_the_fit_refuses(data, own):
    _too_few(_own() if own else sp.Weibull, "MPS", **data)


def test_a_unit_found_failed_by_an_infinite_age_says_nothing():
    """Such a fit by spacings stopped after its search."""
    x, c = [INF, 3.0, 5.0, 8.0, 13.0], [-1, 0, 0, 0, 0]
    model = sp.Weibull.fit(x, c=c, how="MPS")
    plain = sp.Weibull.fit(x[1:], how="MPS")
    assert model.maximum_check().status == "proven"

    def log_product(params):
        chances = np.r_[0.0, sp.Weibull.ff(np.array(x[1:]), *params), 1.0]
        return float(np.sum(np.log(np.diff(chances))))

    # each is within 1e-6 of the one highest product, as "verified" promises
    assert model.maximum == plain.maximum == "verified"
    apart = log_product(model.params) - log_product(plain.params)
    assert abs(apart) <= 1e-6


def test_with_every_parameter_held_there_is_nothing_to_prove():
    held = {"alpha": 9.0, "beta": 1.5}
    model = sp.Weibull.fit([3, 5, 8, 13], how="MPS", fixed=held)
    assert model.maximum_check().status != "proven"


@pytest.mark.parametrize(
    "how, data, known",
    [
        ("MPS", dict(x=[10, 10, 12], c=[0, 0, 1]), True),
        ("MPS", dict(x=[10, 10, 12], c=[0, 0, 1], tl=[1, 1, 2]), True),
        ("MPS", dict(x=[10, 10], tl=[1, 2]), False),
        ("MPS", dict(x=[[8, 10], [10, 10]], c=[2, 0]), False),
        ("MSE", dict(x=[3, 5, 8]), True),
        ("MSE", dict(x=[3, 5, 8], tl=1), True),
        ("MSE", dict(x=[3, 5, 8], tr=9), True),
        ("MSE", dict(x=[10, 10], tr=14), False),
    ],
)
def test_nothing_is_known_of_data_that_the_method_refuses(how, data, known):
    data = sp.SurpyvalData(**data)
    assert data_have_one(sp.Weibull, data, how, False, None) is known


def test_two_ties_and_a_late_unit_still_running_have_a_best_answer():
    """The count refused them, and spacings with windows of their own."""
    data = dict(x=[10, 10, 12], c=[0, 0, 1], tl=[-INF, 2, 2])
    assert sp.Weibull.fit(**data, how="MPS").maximum == "verified"


def test_more_data_than_before_are_still_fitted():
    """Two ties and a later unit still running have a best Weibull."""
    model = sp.Weibull.fit([10, 10, 12], c=[0, 0, 1], how="MPS")
    assert model.maximum == "verified"


def test_a_unit_still_running_where_its_window_opens():
    """It says nothing, and stopped maximum_check()."""
    x, c = [2.0, 3.0, 5.0, 8.0, 13.0], [1, 0, 0, 0, 1]
    for law in (sp.Exponential, sp.Weibull):
        model = law.fit(x[1:], c=c[1:], tl=2.0, how="MPS")
        rows = model.data
        found = model.maximum_check()
        rows["x"] = np.r_[2.0, rows["x"]]
        rows["c"] = np.r_[1, rows["c"]]
        rows["n"] = np.r_[1.0, rows["n"]]
        rows["t"] = np.r_[rows["t"][:1], rows["t"]]
        again = model.maximum_check()
        assert (again.status, again.gap) == (found.status, found.gap)
    model = sp.Weibull.fit([0.0, 3, 5, 8], c=[1, 0, 0, 1], how="MPS")
    assert model.maximum_check().status in ("proven", "exists", "not known")


def test_a_unit_that_runs_for_ever():
    x, c = [3, 5, 8, INF], [0, 0, 0, 1]
    found = sp.Uniform.fit(x, c=c, how="MPS").maximum_check()
    assert found.status == "not known"
    assert "infinite age" in found.why
