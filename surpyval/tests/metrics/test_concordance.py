"""Harrell's C in O(n log n) and ``model.concordance`` (#512).

``pairwise`` is the O(n^2) definition ``surpyval.utils.score.score`` used
until 0.22 (with the #276 tie conventions, ``ties="harrell"``), and with
Therneau's convention for tied event times (``ties="therneau"``, R's
``survival::concordance`` and lifelines), kept here as the oracle: the
fast count must agree with it on every kind of tie, under both.
"""

import importlib
import warnings
from itertools import combinations
from math import isclose

import numpy as np
import pandas as pd
import pytest

import surpyval as sp
from surpyval.datasets import load_lung
from surpyval.metrics import concordance_index
from surpyval.tests._work import counted_work


def pairwise(x, c, scores, tie_tol=1e-8, ties="therneau"):
    concordance = 0.0
    permissible = 0
    rows = list(zip(np.asarray(x), np.asarray(c), np.asarray(scores)))
    for a, b in combinations(rows, 2):
        if (a[0], a[1]) > (b[0], b[1]):
            a, b = b, a
        x_1, c_1, s_1 = a
        x_2, c_2, s_2 = b
        if c_1 == 1 and x_1 != x_2:
            continue
        if x_1 == x_2 and c_1 == c_2 == 1:
            continue
        if x_1 == x_2 and c_1 == c_2 == 0 and ties == "therneau":
            # Therneau: neither of two deaths at one time outlived the other
            continue
        permissible += 1
        tied = isclose(s_1, s_2, abs_tol=tie_tol)
        if x_1 != x_2:
            if s_1 > s_2:
                concordance += 1
            elif tied:
                concordance += 0.5
        elif c_1 == 0 and c_2 == 0:
            concordance += 1 if tied else 0.5
        else:
            death, other = (s_1, s_2) if c_1 == 0 else (s_2, s_1)
            if tied:
                concordance += 0.5
            elif death > other:
                concordance += 1
    return concordance / permissible


def _sample(rng, n, kind):
    """Data with ties in time, in score, censoring, or all of them."""
    if kind in ("time_ties", "all_ties"):
        x = rng.integers(0, max(2, n // 4), n).astype(float)
    else:
        x = rng.exponential(10.0, n)
    c = (rng.random(n) < rng.uniform(0.0, 0.7)).astype(int)
    if kind in ("score_ties", "all_ties"):
        s = rng.integers(0, 5, n).astype(float)
    elif kind == "near_ties":
        # scores within the tolerance of each other, either side
        s = np.round(rng.normal(size=n), 1)
        s = s + rng.choice([0.0, 4e-9, -4e-9, 3e-8], n)
    elif kind == "large_scores":
        # the relative part of the tolerance (math.isclose's 1e-9)
        s = 1e3 * rng.integers(0, 4, n) + rng.choice([0.0, 5e-7, 5e-5], n)
    else:
        s = rng.normal(size=n)
    return x, c, s


KINDS: tuple[str, ...] = ("plain", "time_ties", "score_ties", "all_ties")
KINDS += ("near_ties", "large_scores")


TIES = ["therneau", "harrell"]


@pytest.mark.parametrize("ties", TIES)
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("n", [2, 3, 5, 17, 60, 250])
def test_agrees_with_pairwise_definition(n, kind, ties):
    rng = np.random.default_rng(n * 31 + len(kind))
    for _ in range(8 if n < 100 else 2):
        x, c, s = _sample(rng, n, kind)
        try:
            expected = pairwise(x, c, s, ties=ties)
        except ZeroDivisionError:
            with pytest.raises(ValueError, match="No usable pairs"):
                concordance_index(x, c, s, ties=ties)
            continue
        assert concordance_index(x, c, s, ties=ties) == pytest.approx(
            expected, rel=1e-12, abs=1e-12
        )


@pytest.mark.parametrize("ties", TIES)
@pytest.mark.parametrize("kind", ["all_ties", "near_ties"])
def test_agrees_with_pairwise_definition_n_2000(kind, ties):
    rng = np.random.default_rng(2000)
    x, c, s = _sample(rng, 2000, kind)
    assert concordance_index(x, c, s, ties=ties) == pytest.approx(
        pairwise(x, c, s, ties=ties), rel=1e-12
    )


def test_tied_deaths_are_a_pair_only_under_harrell():
    # Two deaths at t = 1 (scores 0.9 and 0.5), a death at 2, a censored
    # time at 3. Therneau: the 5 pairs with an earlier death, 4
    # concordant. Harrell adds the tied deaths as a pair worth 0.5.
    x, c, s = [1.0, 1, 2, 3], [0, 0, 0, 1], [0.9, 0.5, 0.7, 0.2]
    assert concordance_index(x, c, s) == 0.8
    assert concordance_index(x, c, s, ties="therneau") == 0.8
    assert concordance_index(x, c, s, ties="harrell") == 0.75
    # A death and a censored time tied: a pair under both (the censored
    # subject outlived the death).
    x, c, s = [1.0, 1, 2], [0, 1, 0], [0.9, 0.5, 0.7]
    assert concordance_index(x, c, s) == 1.0
    assert concordance_index(x, c, s, ties="harrell") == 1.0
    # Only tied deaths: no usable pair under Therneau.
    with pytest.raises(ValueError, match="No usable pairs"):
        concordance_index([1.0, 1], [0, 0], [3, 2])
    assert concordance_index([1.0, 1], [0, 0], [3, 2], ties="harrell") == 0.5
    with pytest.raises(ValueError, match="'ties' must be one of"):
        concordance_index(x, c, s, ties="breslow")


def test_fifty_thousand_subjects_in_well_under_a_second():
    # The pairwise count took about 3 s at 5,000 subjects and would take
    # about 5 minutes here; the fast one takes about 0.15 s. Its work is
    # counted, not timed (a clock measures the machine): 1,143 lines of
    # the package's code at 50,000 subjects (993 at 5,000), and 29 MB
    # held at most. The pairwise loop is about ten lines a pair, 1.25e9
    # pairs here, and an n-by-n array of flags alone 2.5 GB: 20,000
    # lines and 150 MB fail either at once.
    rng = np.random.default_rng(0)
    x, c, s = _sample(rng, 50_000, "plain")
    with counted_work(max_lines=20_000) as work:
        concordance_index(x, c, s)
    assert work.peak < 150e6, work


def test_lifelines_and_r_agree():
    # lifelines 0.30.3, concordance_index(x, -risk, 1 - c), on the lung
    # Cox model (age, sex, ph.ecog): 0.6371354930 with the real tied
    # death times, 0.6368729181 with the time ties broken. R survival
    # 3.5.8, concordance(coxph(Surv(time, status) ~ age + sex + ph.ecog)):
    # 0.637135493 (concordant 12544, discordant 7117, tied.x 126, and
    # tied.y 28 pairs of tied deaths left out: Therneau's convention, the
    # default). Harrell's original convention counts those 28 pairs too:
    # 0.636942.
    # ``status`` is 1 for a death (#509): the censoring flag is 1 - status.
    lung = load_lung().dropna(subset=["ph.ecog"])
    lung["censored"] = 1 - lung["status"]
    cols = ["age", "sex", "ph.ecog"]
    model = sp.CoxPH.fit_from_df(
        lung, x_col="time", c_col="censored", Z_cols=cols
    )
    risk = lung[cols].to_numpy() @ model.beta
    c = lung["censored"].to_numpy()
    x = lung["time"].to_numpy()
    assert concordance_index(x, c, risk) == pytest.approx(
        0.637135493, abs=1e-9
    )
    assert model.concordance() == pytest.approx(0.637135493, abs=1e-9)
    assert model.concordance(ties="harrell") == pytest.approx(
        0.636942, abs=1e-6
    )
    x_broken = x + np.arange(len(lung)) * 1e-6
    for ties in TIES:
        assert concordance_index(
            x_broken, c, risk, ties=ties
        ) == pytest.approx(0.6368729181, abs=1e-10)


def test_missing_values_and_errors():
    assert np.isnan(concordance_index([1.0, np.nan, 3], [0, 0, 0], [3, 2, 1]))
    with pytest.raises(ValueError, match="'risk' has 1 missing"):
        concordance_index([1.0, 2, 3], [0, 0, 0], [3, np.nan, 1])
    with pytest.raises(ValueError, match="'c' must be 0"):
        concordance_index([1.0, 2, 3], [0, -1, 0], [3, 2, 1])
    with pytest.raises(ValueError, match="same length"):
        concordance_index([1.0, 2, 3], [0, 0, 0], [3, 2])
    with pytest.raises(ValueError, match="No usable pairs"):
        concordance_index([1.0, 2], [1, 1], [3, 2])


def test_old_name_is_gone():
    # surpyval.utils.score.score, deprecated in v0.22, is removed in v0.23.
    with pytest.raises(ImportError):
        importlib.import_module("surpyval.utils.score")


def test_exported_from_the_package():
    assert sp.concordance_index is concordance_index
    assert sp.metrics.concordance_index is concordance_index


# ---------------------------------------------------------------------------
# model.concordance
# ---------------------------------------------------------------------------
def _data(n=120, seed=3):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(n, 2))
    t = sp.Weibull.random(n, 10.0, 1.5, random_state=rng) * np.exp(
        -(0.8 * z[:, 0] - 0.4 * z[:, 1]) / 1.5
    )
    cens = rng.uniform(0, 25, n)
    x = np.minimum(t, cens).round(3)
    c = (cens < t).astype(int)
    return x, c, z


@pytest.mark.parametrize(
    "fitter, sign",
    [
        (sp.CoxPH, 1.0),
        (sp.WeibullPH, 1.0),
        (sp.WeibullAFT, 1.0),
        (sp.WeibullPO, -1.0),
        (sp.AdditiveHazards, 1.0),
        (sp.BuckleyJames, 1.0),
        (sp.RankAFT, 1.0),
    ],
    ids=[
        "CoxPH",
        "WeibullPH",
        "WeibullAFT",
        "WeibullPO",
        "Lin-Ying",
        "BJ",
        "Rank",
    ],
)
def test_model_concordance_is_that_of_its_linear_predictor(fitter, sign):
    # The documented risk score of each family ranks as +-beta'Z.
    x, c, z = _data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, z, c)
    if hasattr(model, "beta"):
        beta = np.asarray(model.beta)
    else:
        beta = np.asarray(model.params)[model.k_dist :]
    expected = concordance_index(x, c, sign * z @ beta)
    assert model.concordance() == pytest.approx(expected, abs=1e-12)
    # and on new data, given explicitly
    x2, c2, z2 = _data(60, seed=9)
    expected = concordance_index(x2, c2, sign * z2 @ beta)
    assert model.concordance(x2, c2, z2) == pytest.approx(expected)


@pytest.mark.parametrize(
    "name",
    [
        "AalenAdditive",
        "AdditiveHazards",
        "BuckleyJames",
        "CoxAalen",
        "CoxPH",
        "IntervalCoxPH",
        "ProportionalOdds",
        "RankAFT",
        "RoystonParmarPH",
        "RoystonParmarPO",
        "WeibullAFT",
        "WeibullAH",
        "WeibullDistributional",
        "WeibullMixtureCure",
        "WeibullPH",
        "WeibullPO",
        "WeibullPromotionTimeCure",
    ],
)
def test_a_model_ranks_the_units_as_its_own_survival_does(name):
    # With one strong covariate every family ranks alike, and as the
    # survival it predicts at the median time. Before 0.36 BuckleyJames and
    # RankAFT ranked by minus the risk, 0.17 for 0.83 (and the test above
    # asked for that sign), and AalenAdditive by its curves at the last
    # failure alone, 0.17 too on this sample.
    rng = np.random.default_rng(5)
    z = rng.normal(size=(200, 1))
    t = np.exp(-0.8 * z[:, 0]) * rng.weibull(2, 200) * 10
    end = rng.exponential(25, 200)
    c = (end < t).astype(int)
    x = np.minimum(t, end)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = getattr(sp, name).fit(x, z, c=c)
        survival = np.array(
            [float(np.ravel(model.sf(6.0, row))[0]) for row in z]
        )
    # (an additive hazard is below 0 for one of the rows: no survival)
    k = np.isfinite(survival)
    assert k.sum() >= 199
    own = concordance_index(x[k], c[k], -survival[k])
    assert own > 0.8
    assert model.concordance(x[k], c[k], z[k]) == pytest.approx(own, abs=0.005)
    assert model.concordance() == pytest.approx(own, abs=0.01)


@pytest.mark.parametrize("fitter", [sp.AalenAdditive, sp.CoxAalen], ids=str)
def test_the_additive_models_do_not_rank_by_the_last_failure(fitter):
    # The curves' last jumps are of the last few units at risk. Ranked by
    # the curves there, 18 of 180 such samples scored under 0.5.
    scores = []
    for seed in range(1000, 1020):
        rng = np.random.default_rng(seed)
        z = rng.normal(size=(150, 1))
        t = np.exp(-0.8 * z[:, 0]) * rng.weibull(2, 150) * 10
        end = rng.exponential(25, 150)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fitter.fit(np.minimum(t, end), z, c=(end < t).astype(int))
        scores.append(float(model.concordance()))
    assert min(scores) > 0.7


def test_model_concordance_counts_repeat_rows():
    x, c, z = _data(40)
    n = np.tile([1, 2], 20)
    model = sp.CoxPH.fit(x, z, c, n)
    rows = np.repeat(np.arange(40), n)
    expected = concordance_index(x[rows], c[rows], z[rows] @ model.beta)
    assert model.concordance() == pytest.approx(expected)


def test_model_concordance_takes_a_data_frame():
    x, c, z = _data()
    df = pd.DataFrame({"x": x, "c": c, "a": z[:, 0], "b": z[:, 1]})
    model = sp.WeibullPH.fit_from_df(
        df, x_col="x", c_col="c", Z_cols=["a", "b"]
    )
    assert model.concordance(df["x"], df["c"], df[["a", "b"]]) == (
        pytest.approx(model.concordance())
    )


def test_model_concordance_arguments():
    x, c, z = _data()
    model = sp.CoxPH.fit(x, z, c)
    with pytest.raises(ValueError, match="together"):
        model.concordance(x, c)
    restored = sp.from_dict(model.to_dict())
    with pytest.raises(ValueError, match="does not keep the data"):
        restored.concordance()
    assert restored.concordance(x, c, z) == pytest.approx(model.concordance())


def _in_ranges():
    """Units whose failures were found at inspections: some between two of
    them, some at the first, and some never."""
    rng = np.random.default_rng(12)
    z = rng.normal(size=60)
    x = rng.exponential(size=60) * np.exp(-z)
    ends = np.column_stack([np.floor(x), np.floor(x) + 1])
    c = np.where(ends[:, 0] == 0, -1, 2)
    ends[c == -1, 0] = 1.0
    late = x > 4
    ends[late], c[late] = 4.0, 1
    return ends, z, c


@pytest.mark.parametrize(
    "fitter",
    [
        sp.WeibullPH,
        sp.LogNormalAFT,
        sp.WeibullPO,
        sp.WeibullAH,
        sp.RoystonParmarRegression(df=1),
        sp.WeibullDistributional,
        sp.WeibullMixtureCure,
        sp.IntervalCoxPH,
    ],
    ids=str,
)
def test_a_model_of_ranges_says_what_to_score_instead(fitter):
    # (numpy's "operands could not be broadcast together", or that the
    # model does not keep its data)
    x, z, c = _in_ranges()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = fitter.fit(x, z, c=c)
        unsure = int(np.sum(c != 1))
        with pytest.raises(ValueError, match=f"{unsure} of the 60 rows"):
            model.concordance()
        # ... and that can be done
        known = np.random.default_rng(13).exponential(size=60) + 0.1
        assert 0 <= model.concordance(known, np.zeros(60), z) <= 1
        assert np.isfinite(model.aic())


def test_times_given_as_ranges_of_no_length_are_times():
    rng = np.random.default_rng(14)
    z = rng.normal(size=50)
    x = rng.exponential(size=50) * np.exp(-z) + 0.1
    c = (rng.random(50) < 0.3).astype(int)
    pairs = sp.WeibullPH.fit(np.column_stack([x, x]), z, c=c)
    assert pairs.concordance() == sp.WeibullPH.fit(x, z, c=c).concordance()
