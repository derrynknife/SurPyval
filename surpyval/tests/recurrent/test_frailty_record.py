"""What ``maximum_exists`` and ``maximum_check()`` say of the recurrent-event
models with a frailty where a theorem's likelihood is not what was fitted, or
its data are not these: nothing that is not so."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import (
    CauseSpecificFrailty,
    CrowAMSAA,
    JointFrailty,
    ProportionalIntensityNHPP,
    RecurrentCoxFrailty,
    SharedFrailtyModel,
    SplineNHPP,
)
from surpyval.utils.no_maximum import NoFiniteMaximumError

X = [4.0, 10, 14, 6, 14, 9, 3, 8, 12, 20]
ITEM = [1, 1, 1, 2, 2, 3, 4, 4, 4, 4]
C = [0, 0, 1, 0, 1, 1, 0, 0, 0, 1]


def quiet(call):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return call()


def test_what_a_plain_fit_says():
    for family, theorem in (
        ("gamma", "Theorem 2"),
        ("lognormal", "Theorem 2"),
        ("inverse_gaussian", "Theorem 4"),
    ):
        model = quiet(lambda: CrowAMSAA.fit(X, ITEM, C, frailty=family))
        check = model.maximum_check()
        assert model.maximum_exists is True and check.status == "proven"
        assert check.theorem.endswith("Theorem 9")
        assert check.exists_theorem.endswith(theorem)


def test_a_variance_that_is_held():
    """The likelihood at the one variance: Theorem 15 is about all of them."""
    Z = [[0.0]] * 3 + [[1.0]] * 2 + [[0.0]] + [[1.0]] * 4
    model = quiet(
        lambda: RecurrentCoxFrailty.fit(X, Z, i=ITEM, c=C, theta=0.4)
    )
    check = model.maximum_check()
    assert check.status == "proven" and check.theorem.endswith("Theorem 16")
    assert "Theorem 15" not in check.exists_theorem
    free = quiet(lambda: RecurrentCoxFrailty.fit(X, Z, i=ITEM, c=C))
    assert free.maximum_check().exists_theorem.endswith("Theorem 15")


def test_late_entry_is_no_theorem_2_of_a_power_law():
    model = quiet(
        lambda: CrowAMSAA.fit(
            X, ITEM, C, tl=np.full(len(X), 1.0), frailty="gamma"
        )
    )
    assert "Theorem 2" not in (model.maximum_check().exists_theorem or "")
    if model.maximum_gap is None:
        assert model.maximum_exists is not True


def test_a_frailty_with_no_theorem():
    model = quiet(lambda: CrowAMSAA.fit(X, ITEM, C, frailty="positive_stable"))
    assert model.maximum_exists is None
    assert model.maximum_check().status == "not known"


def test_a_spline_is_known_only_where_its_fit_is():
    model = quiet(
        lambda: ProportionalIntensityNHPP.fit(
            X,
            [[0.0]] * 3 + [[1.0]] * 2 + [[0.0]] + [[1.0]] * 4,
            ITEM,
            C,
            baseline=SplineNHPP(1),
            frailty="gamma",
        )
    )
    known = model.maximum_gap is not None
    assert model.maximum_exists is (True if known else None)


def test_the_joint_model_says_nothing_beside_its_theorem():
    """Its theorem has a log-normal frailty, no covariate, every terminal
    event seen, and no late entry; in calendar time."""
    counts = [9, 1, 8, 0, 6, 1, 3, 0]
    end = np.exp([0.1, 0.4, 0.8, 1.1, 1.5, 1.9, 2.2, 2.6])
    x = np.concatenate(
        [
            np.r_[e * np.arange(1, n + 1) / (n + 1), e]
            for n, e in zip(counts, end)
        ]
    )
    unit = np.repeat(np.arange(8), np.array(counts) + 1)
    data = {
        "x": x,
        "i": unit,
        "c": np.concatenate([np.r_[np.zeros(n), 1] for n in counts]),
        "terminal": {k: 1 for k in range(8)},
        "family": "lognormal",
    }
    model = quiet(lambda: JointFrailty.fit(**data))
    assert model.maximum_exists is True
    for change in (
        {"family": "gamma"},
        {"Z": (unit % 2)[:, None]},
        {"terminal": {k: int(k != 3) for k in range(8)}},
        {"tl": np.full(x.size, 0.01)},
        {"time_scale": "gap"},
    ):
        other = quiet(lambda: JointFrailty.fit(**{**data, **change}))
        assert other.maximum_exists is None, change


def test_a_model_without_its_data_or_with_other_parameters():
    model = quiet(lambda: CrowAMSAA.fit(X, ITEM, C, frailty="gamma"))
    again = SharedFrailtyModel.from_dict(model.to_dict())
    assert again.maximum_exists is True
    model.params = model.params * 1.1
    # (that there is one is of the data, and stays so)
    assert model.maximum_check().status in ("exists", "not known")
    assert model.maximum_check().gap is None


def test_two_types_are_not_one():
    """The limit of the gamma with one event to a cluster is of one type."""
    model = quiet(
        lambda: CauseSpecificFrailty.fit(
            [10.0, 14, 30, 55], i=[1, 2, 3, 4], e=list("abab")
        )
    )
    assert model.maximum_exists is not False


def test_an_end_of_the_nested_model_does_not_refuse_it():
    """One failure at the end of each item's watch. With a variance for each
    item alone no point reaches the limit that the likelihood has, and the
    shared fit is a local maximum. That says nothing of two variances. Two
    failures at the end of one item's watch leave no bound at one end, and so
    none."""
    x, items = [10.0, 14, 30, 55], [1, 2, 3, 4]
    site = {1: 1, 2: 1, 3: 2, 4: 2}
    alone = quiet(lambda: CrowAMSAA.fit(x, items, frailty="gamma"))
    assert alone.maximum == "local maximum" and alone.maximum_exists is False
    model = quiet(
        lambda: CrowAMSAA.fit(
            x, items, frailty="gamma", cluster=site, nested=True
        )
    )
    assert model.maximum_exists is None
    with pytest.raises(NoFiniteMaximumError, match="very end"):
        quiet(
            lambda: CrowAMSAA.fit(
                [10.0, 10, 14, 30, 55],
                [1, 1, 2, 3, 4],
                frailty="gamma",
                cluster=site,
                nested=True,
            )
        )


def test_one_event_to_a_system_at_its_end_names_its_theorem():
    """With a gamma frailty some such data have a best fit and some do not:
    Theorem 20 says which, both ways."""
    early, spread = [40, 48, 49, 50, 51], [40, 50, 60, 70]
    model = CrowAMSAA.fit(early, i=np.arange(5), frailty="gamma")
    check = model.maximum_check()
    assert model.maximum == "verified" and check.maximum_exists is True
    assert check.exists_theorem.endswith("Theorem 20")
    with pytest.warns(UserWarning, match="A local maximum"):
        model = CrowAMSAA.fit(spread, i=np.arange(4), frailty="gamma")
    check = model.maximum_check()
    assert model.maximum == "local maximum" and check.maximum_exists is False
    assert check.theorem.endswith("Theorem 20")
