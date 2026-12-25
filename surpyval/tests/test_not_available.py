"""A method that a model has by name and cannot answer refuses as every
other refusal does: with a ``ValueError`` that says what to use instead
(principle 2). It is a ``NotImplementedError`` too, which it was before, so
that code that catches one still works
(``surpyval.utils.errors.NotAvailable``)."""

import ast
import pickle
import re
from pathlib import Path

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.regression import AcceleratedLife
from surpyval.univariate.regression.accelerated_life import LifeModel
from surpyval.utils.errors import NotAvailable

PACKAGE = Path(sp.__file__).parent


def test_no_refusal_is_a_bare_not_implemented_error():
    # A method for a subclass to write raises the bare NotImplementedError;
    # one that says something to a user is a refusal.
    found = []
    for path in sorted(PACKAGE.rglob("*.py")):
        inside = path.relative_to(PACKAGE)
        if inside.parts[0] == "tests":
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "NotImplementedError"
            ):
                found.append(f"{inside}:{node.lineno}")
    assert not found, f"raise NotAvailable at {found}"


class PowerLawLife(LifeModel):
    """A life model of one's own."""

    def __init__(self):
        super().__init__(
            "MyPowerLaw", {"a": 0, "b": 1}, ((0, None), (None, None))
        )

    def phi(self, Z, *params):
        return params[0] * Z ** params[1]

    def phi_init(self, life, Z):
        return [1.0, 1.0]


def _own_life_model():
    x = np.array([5.0, 9.0, 14.0, 22.0, 3.0, 6.0, 11.0, 15.0, 2.0, 4.0, 9.0])
    stress = np.repeat([1.0, 2.0, 3.0], [4, 4, 3])
    return AcceleratedLife(sp.Weibull, PowerLawLife()).fit(
        x, Z=stress.reshape(-1, 1)
    )


def _additive():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    return sp.ExponentialAH.fit(x, [[0], [1], [0], [1], [0], [1]])


def _distributional():
    x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 9.0]
    return sp.WeibullDistributional.fit(
        x, [[0], [1], [0], [1], [0], [1], [0], [1]]
    )


COUNTS = [1, 2, 2, 3, 5, 1]

REFUSALS = {
    "density of a point mass": (
        lambda: sp.ExactEventTime.from_params([3.0]).df(2.0),
        "Use sf, ff or Hf",
    ),
    "hazard rate of a point mass": (
        lambda: sp.ExactEventTime.from_params([3.0]).hf(2.0),
        "Use Hf",
    ),
    "interval-censored checks": (
        lambda: sp.ExactEventTime.fit([[1, 2], [2, 3]], c=[2, 2]),
        "Give each interval as the two checks",
    ),
    "mean square error with truncation": (
        lambda: sp.Weibull.fit([1, 2, 3, 4], tl=0.5, how="MSE"),
        "Use how='MLE'",
    ),
    "probability plot of a count": (
        lambda: sp.Geometric.fit(COUNTS).plot(),
        "Plot sf(x) against x",
    ),
    "probability plot of a probability": (
        lambda: sp.Bernoulli.fit([0, 1, 1, 0]).plot(),
        "bound its probability with param_cb('p')",
    ),
    "diagnostics of a count": (
        lambda: sp.Geometric.fit(COUNTS).diagnose(),
        "Compare discrete distributions",
    ),
    "multiplier of an additive model": (
        lambda: _additive().phi([[1.0]]),
        "Read the coefficients",
    ),
    "multiplier of a distributional regression": (
        lambda: _distributional().phi([[1.0]]),
        "Use parameters_at(Z)",
    ),
    "distributional regression along a path": (
        lambda: _distributional().sf_tvc([1.0, 2.0], [[1.0]], xl=[0.0]),
        "use sf(x, Z)",
    ),
    "a life model of one's own, saved": (
        lambda: _own_life_model().to_dict(),
        "Keep the model with pickle",
    ),
    "log-life of a life model without one": (
        lambda: PowerLawLife().log_life(np.array([1.0]), 1.0, 1.0),
        "Use phi(Z, *params)",
    ),
}


@pytest.mark.parametrize("name", REFUSALS)
def test_it_is_refused_as_a_value_error_with_a_way_out(name):
    asked, way_out = REFUSALS[name]
    with pytest.raises(NotAvailable) as caught:
        asked()
    assert isinstance(caught.value, ValueError)
    assert isinstance(caught.value, NotImplementedError)
    said = str(caught.value)
    assert way_out in said
    assert not re.search(r"\s{2,}", said)


def test_intervals_are_given_as_the_checks_at_their_ends():
    # The event is in both (1, 3] and (2, 4], so in (2, 3].
    ends = sp.ExactEventTime.fit([1, 3, 2, 4], c=[1, -1, 1, -1])
    assert ends.params[0] == 2.5


def test_a_model_with_its_own_life_model_is_kept_with_pickle():
    model = _own_life_model()
    again = pickle.loads(pickle.dumps(model))
    x = np.array([2.0, 4.0])
    np.testing.assert_array_equal(again.sf(x, [[1.5]]), model.sf(x, [[1.5]]))
