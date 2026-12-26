"""What a reader found in ``maximum_exists``, ``maximum_check`` and the proof
record at 8377a05a. Each test says what should hold, and fails there. From the
repository's root:
``python -m pytest research/best_answer/record/reader/test_faults.py``."""

import json
import tomllib
import warnings
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.competing_risks import ParametricCompetingRisks
from surpyval.utils.maximum_check import MaximumCheck
from surpyval.utils.no_maximum import fit_anyway

X = [4, 7, 9, 12, 15]
pytestmark = pytest.mark.filterwarnings("ignore")


def test_1_weights_of_a_model_loaded_with_its_data():
    """The fit is above the flat law, so there is a maximum; loaded, the
    model reads its data without the weights and says there is none."""
    x, c = [4.0, 7.0, 3.0, 8.0], [1, -1, -1, 1]
    model = sp.Gompertz.fit(x, c=c, w=[4.0, 3.5, 1.6, 1.4])
    assert model.maximum_exists is None
    saved = json.loads(json.dumps(model.to_dict(with_data=True)))
    assert sp.from_dict(saved).maximum_exists is not False


@pytest.mark.parametrize(
    "dist, name", [(sp.Weibull, "alpha"), (sp.Normal, "mu")]
)
def test_2_every_spread_is_the_best(dist, name):
    """All looked at once, at the fixed position: the likelihood is the same
    at every spread, so it does not "keep rising"."""
    with fit_anyway():
        model = dist.fit([5, 5, 5], c=[-1, 1, 1], fixed={name: 5.0})
    assert model.maximum_exists is not False


def test_3_parameters_that_were_changed():
    model = sp.Weibull.fit(X)
    model.params = np.array([1.0, 9.0])
    assert model.maximum_check().status != "proven"


@pytest.mark.parametrize(
    "entry",
    [
        {"status": "proven"},
        {"status": "splendid", "maximum_exists": "yes"},
        "x",
    ],
)
def test_4_a_file_with_a_proof_that_is_none(entry):
    saved = sp.Weibull.fit(X, how="MPS").to_dict()
    with pytest.raises(ValueError):
        sp.from_dict({**saved, "maximum_check": entry})


def test_5_saving_keeps_what_the_quick_proof_said():
    model = sp.Gamma.fit(X, c=[0, 0, 1, 0, 1])
    model._proof = MaximumCheck.peak(1e-4)
    assert model.maximum_exists is True
    assert sp.from_dict(model.to_dict()).maximum_exists is True


def test_6_parts_fitted_by_another_measure_are_a_fit():
    model = ParametricCompetingRisks.fit(
        [1, 2, 3, 4, 6, 8], list("ababab"), dist=sp.Weibull, how="MPS"
    )
    assert model.maximum_check().measure == "MPS"


def test_7_an_offset_with_no_ceiling_says_so():
    """The page: maximum is 'local maximum' and maximum_exists False."""
    x = [18.8, 11.3, 14.9, 9.5, 4.0, 8.7, 10.4, 5.4]
    model = sp.Weibull.fit(x, c=[0, 0, 0, 1, 0, 0, 1, 0], offset=True)
    assert model.maximum_exists is False


def _row(models):
    path = Path(sp.__file__).parent / "tests/conformance/proof_record.toml"
    rows = tomllib.loads(path.read_text(encoding="utf-8"))["row"]
    return next(row for row in rows if row["models"].startswith(models))


def test_8_most_data_leave_an_additive_hazards_fit_without_a_maximum():
    found = 0
    for seed in range(20):
        rng = np.random.default_rng([8, seed])
        Z = rng.integers(0, 2, (14, 1)).astype(float)
        x = np.round(rng.weibull(1.5, 14) * 10 + 0.2, 1)
        found += sp.WeibullAH.fit(x, Z=Z).maximum_exists is False
    row = _row("The other parametric additive hazards")
    assert found > 10 or "on most data" not in row["exists_on"]


def test_9_any_censoring_with_a_limited_share():
    x = [24.0, 5.4, 10.5, 29.8, 4.8, 9.6, 9.8]
    model = sp.Exponential.fit(x, c=[1, -1, -1, 1, 1, 1, -1], lfp=True)
    assert model.maximum_exists is True
    row = _row("With a limited share")
    assert model.maximum == "verified" or "any censoring" not in row["on"]


def test_10_weights_with_windows():
    model = sp.Logistic.fit(X, tl=1, w=[1, 2, 1, 1, 3])
    row = next(
        r
        for r in tomllib.loads(
            (
                Path(sp.__file__).parent
                / "tests/conformance/proof_record.toml"
            ).read_text(encoding="utf-8")
        )["row"]
        if "sp.Logistic.fit(X, tl=1)" in r.get("examples", [])
    )
    assert model.maximum_exists is True or "weight" in row["exists_on"]


def test_11_failures_at_two_counts_next_to_each_other():
    """The row says that two failures at different ages do."""
    needs = _row("Weibull, LogNormal").get("needs", "")
    if "DiscreteWeibull" in _row("Weibull, LogNormal")["models"]:
        try:
            sp.DiscreteWeibull.fit([4, 5])
        except ValueError:
            assert "Two failures at different ages do" not in needs


def test_12_a_unit_running_past_the_first_value():
    """Nothing is known to have failed after 0, and there is a maximum."""
    assert sp.Poisson.fit([0, 3], c=[0, 1]).maximum_exists is True
    needs = _row("Poisson").get("needs", "")
    assert "some to have failed after the first" not in needs


def test_13_units_all_looked_at_once_at_one_age():
    """Many answers are the best there, not none: the model says so."""
    row = _row("Weibull, LogNormal")
    if row.get("needs_is") == "exact":
        assert "one age" in row["needs"] + row.get("none_where", "")
