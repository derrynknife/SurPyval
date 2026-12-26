"""Misclassified states in the panel-data multi-state models
(``misclassification=`` on ``PanelMultiState`` and
``PanelMultiStateRegression``) against R ``msm``'s hidden Markov models
(``ematrix``).

The values are in ``data/r_multistate_panel_misclassification.json``,
written by
``scripts/reference/reference_r_multistate_panel_misclassification.R``
(R 4.3.3, msm 1.7.1) on the fixture ``multistate_panel_misclassified``:
400 simulated units of a four-state progressive model whose visits can
record the wrong state, with the transitions and the misclassification
structure of msm's ``cav`` example, exactly timed deaths, last visits
that saw only "alive" and first visits known for certain (msm's
``obstrue``; here a censoring code that lists one state).

What is compared, each fit with msm's optimiser run to ``reltol =
1e-14``:

- the maximised log-likelihood, to 1e-9 relative (the same likelihood:
  the first visit's state drawn from the initial probabilities, a
  reading by the misclassification matrix, an exactly timed death by the
  density of the move);
- the intensities, their standard errors and bounds (``qmatrix.msm``),
  the misclassification probabilities (``ematrix.msm``), ``pmatrix.msm``
  and ``sojourn.msm``, to 1e-5 relative (the two optimisers' answers
  differ by up to 5e-7);
- the most likely path (``viterbi.msm``): row for row, but for the units
  noted below;
- a probability held at a value (msm's ``fixedpars``), first visits that
  are readings, and covariates on the intensities.

Where the two differ on purpose:

- **The standard error and bounds of a misclassification probability of
  a true state with more than one wrong reading** (state 2 here, read as
  1 or 3). SurPyval's are the delta method from the probability's logit;
  they agree with the inverse of a Hessian taken numerically in the
  probabilities themselves (checked below, with no use of the model's
  covariance). msm 1.7.1 reports other values for such a row (0.0313
  against 0.0219 for "2 recorded as 1"), which that Hessian does not
  give. For a true state with one wrong reading the two agree to 1e-5.
- **The most likely path of a unit whose death is timed exactly.** The
  likelihood (msm's and SurPyval's) gives such a death the density of
  the move at its time; msm 1.7.1's ``viterbi.msm`` scores it as a
  snapshot, the probability of being dead by then, which favours a path
  through the state with the higher death rate. The two paths differ
  for a few units (two of the fixture's 2,459 rows; one of ``cav``'s
  2,846). For each, the joint probability of the path and the unit's
  rows is computed here with scipy's matrix exponential: SurPyval's
  path has the higher one with the death as a density, and msm's with
  the death as a snapshot.
- **Estimated initial probabilities.** msm's ``est.initprobs = TRUE`` is
  not a reference: on this fixture its Nelder-Mead search stops with
  the intensities at 1.04 times their starting values and reports a
  log-likelihood 287 above its own fit at the true probabilities. So
  ``initial_probabilities="estimate"`` is checked against msm's
  likelihood at two given vectors: SurPyval's maximum is above both, and
  its fit at each given vector is msm's.

msm's own ``cav`` data are not copied into the repository (their licence
is unclear, ``DECISIONS.md``, 13 Nov 2026). msm's results on them are in
the reference file all the same (``cav``, ``cav_readings``), and
``test_cav`` compares with them where the data are at hand: export them
with ``write.csv(msm::cav, "cav.csv", row.names = FALSE)`` and set
``SURPYVAL_MSM_CAV`` to the file. Run so while building the model, the
log-likelihoods agree to 1e-12 relative and the estimates to 1e-6.
"""

import os

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from surpyval.multistate import (
    PanelMultiState,
    PanelMultiStateRegression,
    TransitionMatrix,
)

from ._data import fixture, values

SOURCE = "r_multistate_panel_misclassification"
TRANSITIONS = [(1, 2), (1, 4), (2, 3), (2, 4), (3, 4)]
TM = TransitionMatrix(TRANSITIONS, states=[1, 2, 3, 4])
MIS = [(1, 2), (2, 1), (2, 3), (3, 2)]
H = len(TRANSITIONS)
RTOL = 1e-5
P0 = {1: 0.7, 2: 0.2, 3: 0.1}
# the pairs whose true state has one wrong reading: 1 as 2 and 3 as 2
ONE_READING = [0, 3]


@pytest.fixture(scope="module")
def data():
    d = fixture("multistate_panel_misclassified")
    s = d["state"].astype(int).astype(object)
    known = s.copy()
    sure = d["known"] == 1
    known[sure] = [f"surely {v}" for v in s[sure]]
    return {
        "x": d["time"],
        "s": s,
        "known": known,
        "i": d["id"].astype(int),
        "obstype": np.where(d["obstype"] == 3, "exact_entry", "panel"),
        "male": d["male"],
        "truth": d["truth"].astype(int),
    }


def _kw(d, **more):
    kw = dict(
        obstype=d["obstype"],
        transitions=TM,
        censored={
            99: [1, 2, 3],
            "surely 1": [1],
            "surely 2": [2],
            "surely 3": [3],
        },
        misclassification=MIS,
        initial_probabilities=P0,
    )
    kw.update(more)
    return kw


def _check_intensities(model, ref):
    assert model.maximum == "not proven"
    assert_allclose(model.log_likelihood, ref["loglik"], rtol=1e-9)
    assert_allclose(model.params[:H], ref["q"], rtol=RTOL)
    assert_allclose(model.standard_errors()[:H], ref["q_se"], rtol=RTOL)
    cb = np.array([model.param_cb(n) for n in model.parameter_names[:H]])
    assert_allclose(cb[:, 0], ref["q_lower"], rtol=RTOL)
    assert_allclose(cb[:, 1], ref["q_upper"], rtol=RTOL)


def _check_probabilities(model, ref):
    names = [n for n in model.parameter_names if "recorded as" in n]
    assert names == [f"{a} recorded as {b}: probability" for a, b in MIS]
    at = [model.parameter_names.index(n) for n in names]
    assert_allclose(model.params[at], ref["e"], rtol=RTOL)
    assert_allclose(model.misclassification_matrix(), ref["E"], atol=1e-6)
    se = model.standard_errors()[at]
    cb = np.array([model.param_cb(n) for n in names])
    k = ONE_READING
    assert_allclose(se[k], ref["e_se"][k], rtol=RTOL)
    assert_allclose(cb[k, 0], ref["e_lower"][k], rtol=RTOL)
    assert_allclose(cb[k, 1], ref["e_upper"][k], rtol=RTOL)
    E_se = model.misclassification_matrix_se()
    assert_allclose(E_se[[0, 0, 2, 2], [0, 1, 1, 2]], se[[0, 0, 3, 3]])


def _path_log_probability(model, rows, states, density):
    """The log of the joint probability of one unit's rows (``i``,
    ``x``, ``s``) and the true ``states`` at them, written out: the
    initial probability, each gap's transition probability and each
    reading's misclassification probability. A code states the truth;
    an exactly timed death has the density of the move at its time
    (``density``) or, as a snapshot, the probability of being dead."""
    Q = model.intensity_matrix()
    E = model.misclassification_matrix()
    index = {st: k for k, st in enumerate(model.states)}
    dead = index[4]
    t = rows.x.to_numpy()
    path = [index[v] for v in states]
    out = np.log(model.initial_probabilities[path[0]])
    for j, lab in enumerate(rows.s):
        if j > 0:
            P = expm(Q * (t[j] - t[j - 1]))
            if lab == 4 and density:
                into = Q[:, dead].copy()
                into[dead] = 0.0
                out += np.log(P[path[j - 1]] @ into)
            else:
                out += np.log(P[path[j - 1], path[j]])
        if lab in index and lab != 4:
            out += np.log(E[path[j], index[lab]])
    return out


def _check_viterbi(model, msm_path, differing_rows):
    path = model.viterbi()
    msm_path = np.array([int(v) for v in msm_path])
    differs = path.state.to_numpy() != msm_path
    assert int(differs.sum()) == differing_rows
    for unit in path.i[differs].unique():
        rows = path[path.i == unit]
        other = msm_path[(path.i == unit).to_numpy()]
        # only units that died at a known time, and never at the death
        assert rows.s.iloc[-1] == 4
        assert rows.state.iloc[-1] == other[-1] == 4
        mine, msms = (
            [
                _path_log_probability(model, rows, states, density)
                for states in (rows.state, other)
            ]
            for density in (True, False)
        )
        assert mine[0] > mine[1] + 1e-9, unit
        assert msms[1] > msms[0] + 1e-9, unit
    return path


@pytest.fixture(scope="module")
def given(data):
    return PanelMultiState.fit(
        data["x"], data["known"], data["i"], **_kw(data)
    )


def test_intensities_and_misclassification_probabilities(given):
    ref = values(SOURCE, "given")
    _check_intensities(given, ref)
    _check_probabilities(given, ref)


def test_transition_probabilities_and_mean_sojourn(given):
    ref = values(SOURCE, "given")
    for t, key in ((1.0, "P1"), (5.0, "P5")):
        assert_allclose(
            given.transition_probabilities(t, s=0.0), ref[key], atol=1e-6
        )
    states = [1, 2, 3]
    assert_allclose(
        [given.mean_sojourn(st) for st in states], ref["sojourn"], rtol=RTOL
    )
    cb = np.array([given.sojourn_cb(st) for st in states])
    assert_allclose(cb[:, 0], ref["sojourn_lower"], rtol=RTOL)
    assert_allclose(cb[:, 1], ref["sojourn_upper"], rtol=RTOL)


def test_viterbi_is_msms_path(given, data):
    ref = values(SOURCE, "given")
    path = _check_viterbi(given, ref["viterbi"], differing_rows=2)
    # the fixture's rows are sorted by unit and time, as the path's are
    assert_allclose(path.x, data["x"])
    # and it is nearer the truth than the readings are
    read = data["s"] != 99
    seen = np.mean(data["s"][read] == data["truth"][read])
    found = np.mean(path.state[read] == data["truth"][read])
    assert found > seen


def test_standard_errors_are_those_of_a_hessian_in_the_probabilities(given):
    """The standard errors against the inverse of a Hessian by central
    differences of the likelihood in the reported parameters themselves:
    nothing of the model's covariance, search scale or gradient is
    used. This is the check of the row msm reports differently."""
    p = given.params

    def nll(v):
        at = given.with_params(v)
        return at._likelihood().fun(at._theta)

    n = p.size
    h = 1e-4 * np.maximum(np.abs(p), 1e-2)
    hess = np.zeros((n, n))
    for a in range(n):
        for b in range(a, n):
            ea, eb = np.zeros(n), np.zeros(n)
            ea[a], eb[b] = h[a], h[b]
            hess[a, b] = hess[b, a] = (
                nll(p + ea + eb)
                - nll(p + ea - eb)
                - nll(p - ea + eb)
                + nll(p - ea - eb)
            ) / (4 * h[a] * h[b])
    se = np.sqrt(np.diag(np.linalg.inv(hess)))
    assert_allclose(given.standard_errors(), se, rtol=1e-5)


def test_first_visits_as_readings(data):
    model = PanelMultiState.fit(data["x"], data["s"], data["i"], **_kw(data))
    ref = values(SOURCE, "readings")
    _check_intensities(model, ref)
    _check_probabilities(model, ref)


def test_a_probability_held_at_a_value(data):
    held = {pair: None for pair in MIS}
    held[(1, 2)] = 0.05
    model = PanelMultiState.fit(
        data["x"],
        data["known"],
        data["i"],
        **_kw(data, misclassification=held),
    )
    ref = values(SOURCE, "held")
    _check_intensities(model, ref)
    assert_allclose(model.misclassification_matrix(), ref["E"], atol=1e-6)
    assert model.misclassification_matrix()[0, 1] == 0.05
    assert len(model.params) == H + 3


def test_estimated_initial_probabilities_against_msms_likelihood(given, data):
    other = PanelMultiState.fit(
        data["x"],
        data["known"],
        data["i"],
        **_kw(data, initial_probabilities=[0.6, 0.25, 0.15, 0.0]),
    )
    ref = values(SOURCE, "other_start")
    _check_intensities(other, ref)
    _check_probabilities(other, ref)
    model = PanelMultiState.fit(
        data["x"],
        data["known"],
        data["i"],
        **_kw(data, initial_probabilities="estimate"),
    )
    assert model.maximum == "not proven"
    assert model.log_likelihood > values(SOURCE, "given")["loglik"]
    assert model.log_likelihood > ref["loglik"]
    # the fourth state (dead) is no first row's: its probability is 0
    assert model.parameter_names[-2:] == [
        "2: initial probability",
        "3: initial probability",
    ]
    pi = model.initial_probabilities
    assert pi[3] == 0.0
    for k, name in ((1, "2: initial probability"), (2, "3: initial")):
        name = [n for n in model.parameter_names if n.startswith(name)][0]
        lo, hi = model.param_cb(name)
        assert lo < (0.7, 0.2, 0.1)[k] < hi


def test_covariates_on_the_intensities(data):
    model = PanelMultiStateRegression.fit(
        data["x"], data["male"], data["known"], data["i"], **_kw(data)
    )
    ref = values(SOURCE, "covariates")
    _check_intensities(model, ref)
    _check_probabilities(model, ref)
    rows = np.arange(H, 2 * H)
    names = [model.parameter_names[k] for k in rows]
    cb = np.exp(np.array([model.param_cb(n) for n in names]))
    assert_allclose(np.exp(model.params[rows]), ref["hr_male"], rtol=RTOL)
    assert_allclose(cb[:, 0], ref["hr_lower_male"], rtol=RTOL)
    assert_allclose(cb[:, 1], ref["hr_upper_male"], rtol=RTOL)


@pytest.mark.skipif(
    not os.environ.get("SURPYVAL_MSM_CAV"),
    reason="msm's cav data are not in the repository (licence): export "
    "them from R and set SURPYVAL_MSM_CAV to the file to run this",
)
@pytest.mark.parametrize("ref_id", ["cav", "cav_readings"])
def test_cav(ref_id):
    """The misclassification model of msm's manual on its ``cav`` data,
    with the first visits known (``obstrue = firstobs``) and as
    readings."""
    import pandas as pd

    cav = pd.read_csv(os.environ["SURPYVAL_MSM_CAV"])
    s = cav["state"].to_numpy().astype(object)
    if ref_id == "cav":
        s[cav["firstobs"].to_numpy() == 1] = "surely 1"
    model = PanelMultiState.fit(
        cav["years"],
        s,
        cav["PTNUM"],
        transitions=TM,
        exact_entry=4,
        censored={"surely 1": [1]},
        misclassification=MIS,
    )
    ref = values(SOURCE, ref_id)
    assert model.maximum == "not proven"
    assert_allclose(model.log_likelihood, ref["loglik"], rtol=1e-10)
    assert_allclose(model.params[:H], ref["q"], rtol=RTOL)
    assert_allclose(model.standard_errors()[:H], ref["q_se"], rtol=RTOL)
    _check_probabilities(model, ref)
    if ref_id == "cav":
        _check_viterbi(model, ref["viterbi"], differing_rows=1)
