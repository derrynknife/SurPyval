"""``maximum_exists`` and ``maximum_check()`` of the models of several
causes or states fitted together (``surpyval.multistate._answers``): which
theorem of docs/proofs/multistate.rst answers for which data."""

import warnings
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval.multistate import _answers
from surpyval.multistate import _constant_rates as rates
from surpyval.utils.maximum_check import existence
from surpyval.utils.no_maximum import fit_anyway
from surpyval.utils.theorems import theorems_in

BACK = [("a", "b"), ("b", "a")]
ILL = [("a", "b"), ("a", "d"), ("b", "d")]
OUT = [("a", "d"), ("a", "w")]


@pytest.fixture(autouse=True)
def _quietly():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield


def _visits(gaps, moves, fit=sp.PanelMultiState.fit, Z=None, **kwargs):
    """Units seen twice each: ``(first, second, time between)``."""
    x = np.array([[0.0, t] for _, _, t in gaps]).ravel()
    s = np.array([[a, b] for a, b, _ in gaps]).ravel()
    i = np.repeat(np.arange(len(gaps)), 2)
    given = (x, s, i) if Z is None else (x, np.repeat(Z, 2, axis=0), s, i)
    with fit_anyway():
        return fit(*given, transitions=moves, **kwargs)


def _windows(rows, causes, c, dist):
    with fit_anyway():
        return sp.ParametricCompetingRisks.fit(
            np.array(rows, dtype=float), causes, c=c, dist=dist
        )


def _answer(model, exists, number):
    found = existence(model)
    assert found.exists is exists, found
    if model.maximum != "verified":
        assert found.theorem == f"proofs/multistate: Theorem {number}"
    return model


WINDOWS = [[1, 2], [2, 4], [3, 3], [5, 6], [6, 6], [7, 9], [9, 9]]
CAUSES = ["a", "b", "a", "b", "b", "a", None]
FLAGS = [2, 2, 0, 2, 0, 2, 1]


def test_causes_in_windows():
    model = _windows(WINDOWS, CAUSES, FLAGS, sp.Exponential)
    assert model.maximum == "verified"
    assert model.maximum_check().theorem == "proofs/multistate: Theorem 2"
    first = [[0, 1], [0, 2]]
    _answer(_windows(first, ["a", "b"], [2, 2], sp.Exponential), False, 1)
    model = _answer(_windows(WINDOWS, CAUSES, FLAGS, sp.Weibull), True, 19)
    check = model.maximum_check()
    assert check.status == "proven" and check.gap <= 1e-6
    assert check.theorem == "proofs/multistate: Theorems 22 and 23"
    # three causes: that there is one, and no more
    three = [*CAUSES[:4], "c", "c", None]
    model = _answer(_windows(WINDOWS, three, FLAGS, sp.LogNormal), True, 19)
    assert model.maximum_check().status == "exists"
    # one cause that would gather, in the other's window
    rows = [[1, 2]] * 5 + [[5.9, 8]] * 5 + [[5, 6]]
    wide = _windows(rows, ["a"] * 10 + ["b"], [2] * 11, sp.Weibull)
    assert existence(wide).exists is None
    # ... and after it
    rows = [[1, 2], [3, 4], [5, 6]]
    causes = np.array(["a", "a", "b"], dtype=object)
    data = (np.array(rows, dtype=float), np.full(3, 2), np.ones(3), causes)
    found = _answers._of_causes(["a", "b"], [sp.Weibull] * 2, (*data, None))
    assert found[::2] == (False, "proofs/multistate: Theorem 20")


def test_causes_in_windows_with_covariates():
    Z = [[0], [1], [1], [0], [1], [0], [1]]
    model = sp.ParametricCompetingRisksRegression.fit(
        np.array(WINDOWS, dtype=float),
        Z,
        CAUSES,
        c=FLAGS,
        model=sp.ExponentialPH,
    )
    assert model.maximum == "verified" and model.maximum_exists
    found = _answers.causes_exist(model)
    assert found[::2] == (True, "proofs/multistate: Theorem 4")


@pytest.mark.parametrize(
    "gaps, moves, exists, number",
    [
        ([("a", "a", 1), ("a", "d", 2), ("a", "w", 1)], OUT, True, 5),
        ([("a", "d", 2), ("a", "w", 1)], OUT, False, 8),
        ([("a", "a", 1), ("a", "b", 1), ("b", "d", 1)], ILL, True, 7),
        ([("a", "a", 1), ("a", "d", 1), ("b", "d", 1)], ILL, False, 8),
        ([("a", "b", 1), ("a", "a", 1), ("b", "b", 1)], BACK, True, 9),
        ([("a", "b", 1), ("a", "b", 1), ("b", "a", 1)], BACK, False, 9),
        ([("a", "b", 1), ("a", "a", 1), ("b", "b", 2)], BACK, True, 10),
        ([("a", "b", 1), ("a", "b", 2), ("b", "b", 2)], BACK, False, 10),
        (
            [("a", "b", 1), ("b", "a", 1), ("a", "a", 2), ("b", "b", 2)],
            BACK,
            False,
            13,
        ),
    ],
)
def test_visits(gaps, moves, exists, number):
    _answer(_visits(gaps, moves), exists, number)
    assert _answers.panel_exists(_visits(gaps, moves)).theorem == (
        f"proofs/multistate: Theorem {number}"
    )
    parametric = _visits(
        gaps, moves, sp.ParametricPanelMultiState.fit, dist=sp.Exponential
    )
    # (an Exponential's hazard is not 0, which may be the best intensity)
    if exists and not rates.every_move_needed(parametric._panel):
        exists = None
    assert _answers.spells_exist(parametric).exists is exists


def test_the_slower_proofs_of_visits():
    back = [("a", "b", 1), ("a", "a", 1), ("b", "b", 2), ("b", "a", 3)]
    check = _visits(back, BACK).maximum_check()
    assert check.theorem == "proofs/multistate: Theorem 12"
    ill = [("a", "a", 1), ("a", "b", 1), ("a", "d", 2), ("b", "b", 1)]
    check = _visits([*ill, ("b", "d", 2)], ILL).maximum_check()
    assert check.theorem == "proofs/multistate: Theorems 15 and 16"
    assert check.status == "proven" and check.gap <= 1e-6


def test_visits_with_covariates():
    gaps = [("a", "a", 1), ("a", "d", 2), ("a", "w", 1)] * 2
    Z = np.repeat([[0.0], [1.0]], 3, axis=0)
    for fit, more in (
        (sp.PanelMultiStateRegression.fit, {}),
        (
            sp.ParametricPanelMultiStateRegression.fit,
            {"model": sp.ExponentialPH},
        ),
    ):
        model = _visits(gaps, OUT, fit, Z, **more)
        assert model.maximum == "verified"
        assert model.maximum_check().theorem.startswith(
            "proofs/multistate: Theorem 3; Proofs That a Fit"
        )


def test_spells_with_moves_between_two_times():
    # healthy to ill between two times, and ill to dead at a known one
    x = [[1, 2], [3, 3], [2, 4], [6, 6], [1, 3], [5, 5]]
    i = [0, 0, 1, 1, 2, 2]
    tl = [0, 2, 0, 4, 0, 3]
    model = sp.ParametricMultiState.fit(
        x, ["i", "d"] * 3, ["h", "i"] * 3, tl, i=i, dist=sp.Exponential
    )
    found = _answers.spells_exist(model)
    assert found[::2] == (True, "proofs/multistate: Theorem 17")


def test_a_model_read_back_or_with_wrong_records_is_not_known():
    model = _windows(WINDOWS, CAUSES, FLAGS, sp.Weibull)
    again = sp.from_dict(model.to_dict())
    assert again.maximum_exists is True  # (as it was saved)
    x = np.tile([0.0, 1, 2, 3], 6)
    s = ["a", "a", "b", "b", "a", "b", "a", "b"] * 3
    model = sp.PanelMultiState.fit(
        x,
        s,
        np.repeat(np.arange(6), 4),
        transitions=BACK,
        misclassification=[("a", "b"), ("b", "a")],
    )
    assert existence(model).exists is None


def test_shares_that_add_to_1_exactly():
    """1/10 and 9/10, whose sum in floating point need not be 1."""
    for k, m in ((10, 1), (49, 13), (7, 3)):
        gaps = [("a", "b", 1)] * m + [("a", "a", 1)] * (k - m)
        gaps += [("b", "a", 1)] * (k - m) + [("b", "b", 1)] * m
        data = _visits(gaps, BACK)._data
        assert rates.has_maximum(data)[0] is False


@pytest.mark.parametrize(
    "why",
    [
        "a cause not known, with covariates",
        "a late entry, with shapes",
        "a family that is no location and scale",
        "shapes, with covariates",
        "covariates, and a way through",
        "misclassified states",
    ],
)
def test_data_that_no_theorem_covers_are_not_known(why):
    """The likelihood fitted is not the one that the theorems are about: no
    answer, where one would be given without that."""
    x = np.array(WINDOWS, dtype=float)
    Z = [[0], [1], [1], [0], [1], [0], [1]]
    causes, tl = list(CAUSES), np.r_[np.zeros(5), 1.0, 1.0]
    regression = sp.ParametricCompetingRisksRegression.fit
    if why.startswith("a cause not known"):
        causes[1] = None
        model = regression(x, Z, causes, c=FLAGS, model=sp.ExponentialPH)
    elif why.startswith("a late entry"):
        model = sp.ParametricCompetingRisks.fit(
            x, causes, c=FLAGS, tl=tl, dist=sp.Weibull
        )
    elif why.startswith("a family"):
        model = _windows(x, causes, FLAGS, sp.Gamma)
    elif why.startswith("shapes"):
        model = regression(x, Z, causes, c=FLAGS, model=sp.WeibullPH)
    elif why.startswith("covariates"):
        gaps = [("a", "a", 1), ("a", "b", 1), ("b", "d", 2), ("b", "b", 1)] * 3
        gaps += [("a", "d", 2)] * 2
        z = np.random.default_rng(3).normal(size=(len(gaps), 1))
        model = _visits(gaps, ILL, sp.PanelMultiStateRegression.fit, z)
    else:
        gaps = [("a", "a", 1), ("a", "b", 1), ("b", "b", 1), ("b", "a", 1)]
        both = [("a", "b"), ("b", "a")]
        model = _visits(gaps * 3, BACK, misclassification=both)
    if model.maximum != "verified":
        found = existence(model)
        assert found.exists is None and not found.theorem, found
    assert _answers_of(model).exists is None


def _answers_of(model):
    if hasattr(model, "causes"):
        return _answers.causes_exist(model)
    return _answers.panel_exists(model)


def test_the_page_has_every_theorem_named():
    page = Path(sp.__file__).parents[1] / "docs/proofs/multistate.rst"
    if not page.exists():
        pytest.skip("the documentation is not here")
    text = page.read_text(encoding="utf-8")
    named = theorems_in(_answers._by(*range(1, 27)))
    assert len(named) == 26
    for theorem in named:
        number = theorem.rsplit(" ", 1)[1]
        assert f"**Theorem {number}." in text
