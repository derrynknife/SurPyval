"""Additive hazards on a baseline on the whole line, every row with an
entry time: the likelihood's limit as the baseline runs off is that with a
constant baseline hazard, and a fit no higher than it has no maximum
(``AdditiveHazardsFitter._constant_as_high``)."""

import warnings

import numpy as np
import pytest

import surpyval as sp

ROWS = 40
#: The place of each baseline in the hunt the samples are from (its seed).
PLACE = {"Normal": 4, "Gumbel": 5, "Logistic": 6, "GumbelLEV": 8}


def resamples(name, count):
    """A sample of ``ROWS`` lives, each seen from its entry on (a fifth
    from 0), and ``count - 1`` resamples of its rows, as ``fit`` takes
    them."""
    rng = np.random.default_rng([12, 25, 2, ROWS, PLACE[name], 3])
    x, Z, c, tl = [], [], [], []
    while len(x) < ROWS:
        z, v = rng.random() < 0.5, rng.random()
        life = 10 * rng.weibull(1.5)
        entry = rng.uniform(0, 12) * (rng.random() < 0.8)
        end = rng.uniform(3, 20)
        if min(life, end) <= entry:
            continue
        x.append(min(life, end))
        c.append(int(end < life))
        tl.append(entry)
        Z.append([float(z), v])
    columns = [np.array(column) for column in (x, Z, c, tl)]
    found = []
    for i in range(count):
        n = np.ones(ROWS, dtype=int)
        if i:
            n = np.bincount(rng.integers(0, ROWS, ROWS), minlength=ROWS)
        a, b, d, e = (column[n > 0] for column in columns)
        found.append(dict(x=a, Z=b, c=d, tl=e, n=n[n > 0]))
    return found


def fitted(name, data, **more):
    """The fit and what it says."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model = sp.AH(getattr(sp, name)).fit(**{**data, **more})
    return model, [str(w.message) for w in caught]


@pytest.mark.parametrize(
    "name, run_on",
    [
        ("Normal", lambda r, far: (-far, np.sqrt(far / r))),
        ("Gumbel", lambda r, far: (-far * np.log(r * far), far)),
        ("Logistic", lambda r, far: (-far, 1 / r)),
        ("GumbelLEV", lambda r, far: (-far, 1 / r)),
    ],
)
def test_the_limit_is_a_constant_hazard(name, run_on):
    """Along the path of each family the likelihood tends to that of the
    constant baseline hazard ``r``, whatever the coefficients."""
    data = resamples("Normal", 1)[0]
    constant, _ = fitted("Exponential", data)
    r, *beta = constant.params
    Z, x, tl = data["Z"], data["x"], data["tl"]
    observed = data["c"] == 0

    def log_likelihood(hazard, cumulative):
        shift = Z @ beta
        own = np.log(hazard(x[observed]) + shift[observed]).sum()
        return own - (cumulative(x) - cumulative(tl) + shift * (x - tl)).sum()

    level = log_likelihood(lambda t: r + 0 * t, lambda t: r * t)
    assert level == pytest.approx(-constant.neg_ll(), abs=1e-9)
    dist = getattr(sp, name)
    gaps = []
    for far in (1e2, 1e3, 1e4):
        at = run_on(r, far)
        gaps.append(
            abs(
                log_likelihood(
                    lambda t: dist.hf(t, *at), lambda t: dist.Hf(t, *at)
                )
                - level
            )
        )
    assert gaps[2] < 0.02
    # (to rounding)
    assert gaps[1] <= gaps[0] + 1e-9 and gaps[2] <= gaps[1] + 1e-9


@pytest.mark.parametrize("name, which", [("Normal", 1), ("Logistic", 0)])
def test_a_fit_no_higher_than_a_constant_hazard_has_no_maximum(name, which):
    """The Normal's was "not proven", with nothing said, and its mu
    -1.2e6."""
    data = resamples(name, 3)[which + (name == "Normal")]
    model, said = fitted(name, data)
    constant, _ = fitted("Exponential", data)
    assert constant.maximum == "verified"
    assert model.neg_ll() >= constant.neg_ll() - 1e-6
    assert model.maximum == "no finite maximum"
    assert len(said) == 1
    assert said[0].startswith("No finite maximum: every row has an entry")
    assert f"the {name} baseline's mu (" in said[0]
    assert "use ExponentialAH" in said[0]
    # The coefficients are those of the limit.
    np.testing.assert_allclose(
        model.params[2:], constant.params[1:], atol=1e-3
    )


@pytest.mark.parametrize("which, above", [(4, 0.17), (8, 0.75)])
def test_a_fit_above_the_constant_hazard_is_as_it_was(which, above):
    """The two of the 21 with a maximum of their own."""
    data = resamples("Normal", which + 1)[which]
    model, said = fitted("Normal", data)
    constant, _ = fitted("Exponential", data)
    assert constant.neg_ll() - model.neg_ll() > above
    assert model.maximum in ("not proven", "local maximum")
    assert said == []


def test_a_row_without_an_entry_time_or_a_held_parameter_holds_it():
    """The whole baseline is seen by a row with no entry time, and a sigma
    held is no constant hazard's."""
    data = resamples("Normal", 3)[2]
    entry = data["tl"].copy()
    entry[0] = -np.inf
    for more in (dict(tl=entry), dict(fixed={"sigma": 6.0})):
        model, said = fitted("Normal", data, **more)
        assert model.maximum != "no finite maximum"
        assert abs(model.params[0]) < 100
        assert said == []


def test_the_size_of_the_weights_and_the_origin_of_time_do_not_matter():
    data = resamples("Logistic", 1)[0]
    weights = np.full(data["x"].size, 1e-6)
    model, said = fitted("Logistic", data, w=weights)
    assert model.maximum == "no finite maximum"
    assert "counted from the first entry" not in said[0]
    model, said = fitted(
        "Logistic", data, x=data["x"] - 100, tl=data["tl"] - 100
    )
    assert model.maximum == "no finite maximum"
    assert said[0].endswith("with the times counted from the first entry.")
