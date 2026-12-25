"""A fit to counts over intervals has a maximum only where it is more likely
than its model's limits, and data are refused only where no fit is. So it is
for InflectionS with exact times too.

The profile likelihood is worked out apart from the package, as in
``test_order_of_counts.py``, and so are the limits at the two ends of the
shape.
"""

import itertools
import warnings

import numpy as np
import pytest
from scipy.special import gammaln

from surpyval import prior
from surpyval.recurrent import (
    CoxLewis,
    CrowAMSAA,
    Duane,
    EffortClock,
    GoelOkumoto,
    InflectionS,
    MusaOkumoto,
    RayleighDefects,
    YamadaDelayedS,
)
from surpyval.recurrent.parametric._no_best_fit import gathered
from surpyval.tests.recurrent.test_order_of_counts import (
    fit,
    profile,
    rows_of,
)
from surpyval.utils.no_maximum import PASSED_CHECKS, NoFiniteMaximumError
from surpyval.utils.recurrent_utils import handle_xicn

GROWTH = [GoelOkumoto, MusaOkumoto, YamadaDelayedS, RayleighDefects]
MODELS = [CrowAMSAA, Duane, CoxLewis, *GROWTH]

#: Three events between 2 and 10, beside a quiet watch from 4 to 6
INSIDE = ([(2, 10), [3]], [(4, 6), [0]])
SYSTEMS = [
    [(0, 10), [2]],
    [(0, 5, 10), [1, 2]],
    [(0, 2, 5), [3, 0]],
    [(1, 8), [1]],
    [(2, 10), [3]],
    [(4, 6), [0]],
    [(4, 6), [1]],
]


def limits(fitter, rows):
    """The profile's limits at the two ends of the shape."""
    seen = [row for row in rows if row[2]]
    total = sum(n for *_, n in seen)
    low, high = min(a for a, *_ in rows), max(b for _, b, _ in rows)

    def as_(rate):
        return sum(n * np.log(rate(a, b)) for a, b, n in seen) - (
            total * np.log(sum(rate(a, b) for a, b, _ in rows))
        )

    def shared(at, side):
        # by the stretches that have the end ``at``, if the events' all do
        if any(row[side] != at for row in seen):
            return -np.inf
        return -total * np.log(sum(row[side] == at for row in rows))

    first, last = shared(low, 0), shared(high, 1)
    steep = as_(lambda a, b: np.log(b / a)) if low > 0 else first
    if fitter in (CrowAMSAA, Duane):
        return steep, last
    if fitter is CoxLewis:
        return first, last
    if fitter is MusaOkumoto:
        return as_(lambda a, b: b - a), steep
    if fitter is GoelOkumoto:
        return as_(lambda a, b: b - a), first
    return as_(lambda a, b: b**2 - a**2), first


def shapes(fitter):
    u = np.geomspace(1e-4, 40.0, 800)
    return np.r_[-u[::-1], u] if fitter is CoxLewis else u


@pytest.mark.parametrize("fitter", MODELS, ids=lambda f: f.name)
def test_a_maximum_is_one_that_beats_the_limits(fitter):
    said = {True: 0, False: 0}
    for systems in itertools.combinations_with_replacement(SYSTEMS, 2):
        rows = rows_of(systems)
        if not any(n for *_, n in rows):
            continue
        best = profile(fitter, rows, shapes(fitter)).max()
        exists = best > max(limits(fitter, rows)) + 1e-5
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = fit(fitter, systems)
            except NoFiniteMaximumError:
                assert not exists, systems
                said[False] += 1
                continue
        assert (model.maximum in PASSED_CHECKS) == exists, systems
        said[exists] += 1
        if exists:
            n = np.array([n for *_, n in rows])
            total = n.sum()
            scale = total * np.log(total) - total - gammaln(n + 1).sum()
            assert -model.neg_ll() - scale >= best - 1e-6
    assert min(said.values()) > 5


@pytest.mark.parametrize("fitter", [CrowAMSAA, CoxLewis])
def test_a_fit_no_better_than_a_limit_is_no_maximum(fitter):
    # The likelihood nears that of all three events outside the quiet watch
    with pytest.warns(UserWarning, match="No finite maximum") as caught:
        model = fit(fitter, INSIDE)
    assert len(caught) == 1
    assert "no higher anywhere the search went" in str(caught[0].message)
    assert model.maximum == "no finite maximum"
    assert model.neg_ll() == pytest.approx(3 - 3 * np.log(3) + np.log(6))
    # and so on testing effort at twice the speed
    with pytest.warns(UserWarning, match="No finite maximum"):
        clocked = fit(EffortClock(fitter, ([20.0], [40.0])), INSIDE)
    assert clocked.maximum == "no finite maximum"


def test_the_limits_are_where_the_likelihood_goes():
    # The profile far out, at either end, is the package's limit
    systems = ([(2, 5, 10), [0, 3]], [(4, 6), [0]], [(3, 10), [1]])
    rows = rows_of(systems)
    x = [[a, b] for a, b, _ in rows]
    data = handle_xicn(
        x,
        i=[0, 0, 1, 2],
        c=[2] * 4,
        n=[n for *_, n in rows],
        tl=[2, 2, 4, 3],
        as_recurrent_data=True,
    )
    ends = gathered(data.split_for_nhpp_likelihood())
    scale = 4 * np.log(4) - 4 - np.log(6)
    far = profile(CoxLewis, rows, np.array([-60.0, 60.0])) + scale
    assert ends[0] == -np.inf and far[0] < -50
    assert ends[-1] == pytest.approx(far[1])
    # (all in the gap from 6 to 10, which two of the three watched)
    assert ends[-1] == pytest.approx(scale - 4 * np.log(2))


def test_inflection_s_looks_for_a_peak_before_it_refuses():
    # One event expected in each of the three, by an S about 5
    model = fit(InflectionS, ([(4, 6), [1]], [(0, 5, 10), [1, 1]]))
    assert model.maximum == "not proven"
    at = np.ravel(model.cif([4.0, 5.0, 6.0, 10.0]))
    expected = [at[2] - at[0], at[1], at[3] - at[1]]
    assert expected == pytest.approx([1, 1, 1], rel=0.02)
    # At any time it can do it all at once
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = fit(InflectionS, ([(0, 4, 6, 10), [0, 3, 0]],))
    assert model.maximum == "no finite maximum"


def test_inflection_s_can_run_to_a_hyperbola():
    # As b falls to 0, and psi to -1 with it, the curve tends to
    # c x / (k + x). For these no curve of the model is as likely
    x, c = np.array([0.5, 4.25, 5.0]), [0, 0, 1]
    k = np.exp(np.linspace(-3, 9, 200001))
    limit = np.log(k**2 / ((k + 0.5) * (k + 4.25)) ** 2)
    limit = np.max(limit - 2 * np.log(5 / (k + 5))) + 2 * np.log(2) - 2
    with pytest.warns(UserWarning, match="No finite maximum"):
        model = InflectionS.fit(x, c=c)
    assert model.maximum == "no finite maximum"
    assert -model.neg_ll() == pytest.approx(limit, abs=1e-6)
    for b in (0.001, 0.01, 0.1, 0.5):
        # the best k for each b is well inside this range
        psi = b * np.exp(np.linspace(-3, 9, 4001)) - 1
        scaled = np.array([InflectionS.cif(5.0, 1.0, b, p) for p in psi])
        value = [
            np.sum(InflectionS.log_iif(x[:2], 2 / s, b, p)) - 2
            for s, p in zip(scaled, psi)
        ]
        assert max(value) < limit
    # and these have a maximum, which was refused: 0.13 above a constant
    # rate and 0.04 above a rising one, the limits its first search ran to
    x = [0.75, 1, 1.5, 2.5, 3.25, 4, 5, 1.5, 3.5, 4.25, 4.75, 5]
    c = [0] * 6 + [1] + [0] * 4 + [1]
    model = InflectionS.fit(x, i=[0] * 7 + [1] * 5, c=c)
    assert model.maximum == "not proven"
    assert -model.neg_ll() > 10 * np.log(10 / 10) - 10 + 0.13


def test_no_estimate_for_a_prior_to_disagree_with():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = CoxLewis.fit_bayes(
            [[2, 10], [4, 6]],
            i=[1, 2],
            c=[2, 2],
            n=[3, 0],
            tl=[2, 4],
            priors={"beta": prior.between(-0.3, 0.3)},
        )
    low, high = model.param_cri("beta")
    assert -0.4 < low < 0 < high < 0.4
    assert model.diagnostics["prior_conflict"] == []
    assert "max. lik.   nan\n" in str(model.compare())
