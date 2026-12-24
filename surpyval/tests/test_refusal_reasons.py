"""Bound methods a model does not offer are refused with the reason and
its source, and name an alternative that runs (principles 2 and 22).

Each case is (fit, the refused call, words the message must hold, the
alternative it names). The message carries no issue number, and the
alternative is called to show it works on the same fit.
"""

import re
from functools import lru_cache

import numpy as np
import pytest

import surpyval as sp
from surpyval.datasets import load_mgus2
from surpyval.multistate import MultiStateProportionalHazards, TransitionMatrix
from surpyval.recurrent import GhoshLin, PanelCountMCF, PanelCountRegression


@lru_cache(maxsize=None)
def _right_censored():
    rng = np.random.default_rng(0)
    z = rng.uniform(0, 2, 200)
    t = np.exp(1.0 + 0.5 * z + 0.3 * rng.normal(size=200))
    c = (t > 6).astype(int)
    return np.minimum(t, 6), z, c


def aalen():
    x, z, c = _right_censored()
    return sp.AalenAdditive.fit(x, z[:, None], c=c)


def cox_aalen():
    x, z, c = _right_censored()
    a = (z > 1).astype(float)
    return sp.CoxAalen.fit(x, np.c_[z, a], c=c, additive=[1])


def buckley_james():
    x, z, c = _right_censored()
    return sp.BuckleyJames.fit(x, z[:, None], c=c)


def rank_aft():
    x, z, c = _right_censored()
    return sp.RankAFT.fit(x, z[:, None], c=c)


def quantile():
    x, z, c = _right_censored()
    return sp.QuantileRegression.fit(x, z, c=c)


def weibull_ah():
    from surpyval.tests._helpers import fresh_conformance_fit

    return fresh_conformance_fit("WeibullAH")


def interval_cr():
    x = [[0, 2], [0, 2], [2, 4], [2, 4], [4, 6]]
    x += [[4, 6], [6, 8], [8, 10], [10, np.inf], [10, np.inf]]
    e = ["a", "b", "a", "a", "b", "a", "b", "a", None, None]
    return sp.CompetingRisks.fit(x, e)


_PANEL = dict(
    x=[2, 5, 9, 3, 8, 4, 6, 10, 3, 7],
    n=[1, 0, 2, 1, 2, 0, 2, 1, 0, 1],
    i=[1, 1, 1, 2, 2, 3, 3, 3, 4, 4],
)


def panel_mcf():
    return PanelCountMCF.fit(_PANEL["x"], _PANEL["n"], i=_PANEL["i"])


def panel_regression():
    Z = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]
    return PanelCountRegression.fit(_PANEL["x"], Z, _PANEL["n"], i=_PANEL["i"])


def ghosh_lin():
    return GhoshLin.fit(
        [2, 5, 6, 3, 8, 4, 5, 3, 6, 9],
        [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        i=[1, 1, 1, 2, 2, 4, 4, 5, 5, 6],
        c=[0, 0, 1, 0, 1, 0, 1, 0, 1, 1],
        terminal={1: 1, 2: 0, 4: 1, 5: 1, 6: 0},
    )


def msph_reset():
    df = load_mgus2(spells=True)
    tm = TransitionMatrix.illness_death(("mgus", "pcm", "death"))
    return MultiStateProportionalHazards.fit(
        df["x"],
        df[["male"]],
        df["e"],
        df["state"],
        tl=df["tl"],
        i=df["id"],
        transitions=tm,
        clock="reset",
    )


B = dict(n_boot=20, random_state=1)
CASES = {
    "AalenAdditive cb lr": (
        aalen,
        lambda m, k: m.cb(2.0, [1.0], **k),
        ("least-squares", "Martinussen and Scheike 2006"),
        {"method": "lr"},
        {"method": "wald"},
    ),
    "CoxAalen param_cb lr": (
        cox_aalen,
        lambda m, k: m.param_cb(**k),
        ("Scheike and Zhang's \\(2002\\)", "no likelihood-ratio limit"),
        {"method": "lr"},
        {"method": "wald"},
    ),
    "CoxAalen cb lr": (
        cox_aalen,
        lambda m, k: m.cb(2.0, [1.0, 1.0], **k),
        ("Scheike and Zhang's \\(2002\\)", "CoxPH"),
        {"method": "lr"},
        {"method": "wald"},
    ),
    "BuckleyJames param_cb lr": (
        buckley_james,
        lambda m, k: m.param_cb(**k),
        ("Buckley and James's \\(1979\\)", "WeibullAFT"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "RankAFT param_cb lr": (
        rank_aft,
        lambda m, k: m.param_cb(**k),
        ("Tsiatis 1990", "Jin, Lin, Wei and Ying 2003"),
        {"method": "lr"},
        {"method": "wald"},
    ),
    "interval CompetingRisks cb wald": (
        interval_cr,
        lambda m, k: m.cb(4, "a", **k),
        ("continuously distributed", "Groeneboom, Maathuis and Wellner 2008"),
        {"method": "wald"},
        {"method": "bootstrap", **B},
    ),
    "interval CompetingRisks cb lr": (
        interval_cr,
        lambda m, k: m.cb(4, "a", **k),
        ("no likelihood-ratio limit is known", "Banerjee and Wellner 2001"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "PanelCountMCF mcf_cb lr": (
        panel_mcf,
        lambda m, k: m.mcf_cb([5], **k),
        ("no likelihood-ratio limit", "Wellner and Zhang 2000, 2007"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "PanelCountRegression param_cb lr": (
        panel_regression,
        lambda m, k: m.param_cb(m.parameter_names[0], **k),
        ("no likelihood-ratio limit", "Wellner and Zhang 2007"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "PanelCountRegression mcf_cb lr": (
        panel_regression,
        lambda m, k: m.mcf_cb([5], [1], **k),
        ("no likelihood-ratio limit", "Wellner and Zhang 2000, 2007"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "GhoshLin param_cb lr": (
        ghosh_lin,
        lambda m, k: m.param_cb(m.parameter_names[0], **k),
        ("estimating equation", "no likelihood", "method='bootstrap'"),
        {"method": "lr"},
        {"method": "wald"},
    ),
    "GhoshLin mcf_cb lr": (
        ghosh_lin,
        lambda m, k: m.mcf_cb([5], [1], **k),
        ("estimating equation", "no likelihood", "method='bootstrap'"),
        {"method": "lr"},
        {"method": "wald"},
    ),
    "MSPH reset cb wald": (
        msph_reset,
        lambda m, k: m.cb(120, [1], "pcm", from_state="mgus", **k),
        ("semi-Markov", "Spitoni, Verduijn and Putter 2012"),
        {"method": "wald"},
        {"method": "bootstrap", **B},
    ),
    "QuantileRegression param_cb wald": (
        quantile,
        lambda m, k: m.param_cb(tau=0.5, **k),
        ("conditional density", "Peng and Huang \\(2008\\)"),
        {"method": "wald"},
        {"method": "bootstrap", **B},
    ),
    "WeibullAH cb lr": (
        weibull_ah,
        lambda m, k: m.cb(2.0, [[0.0, 1.8]], on="hf", **k),
        ("second optimum", "7\\.8% short"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "QuantileRegression param_cb lr": (
        quantile,
        lambda m, k: m.param_cb(tau=0.5, **k),
        ("estimating equations", "Portnoy 2003"),
        {"method": "lr"},
        {"method": "bootstrap", **B},
    ),
    "QuantileRegression quantile_cb wald": (
        quantile,
        lambda m, k: m.quantile_cb(0.5, [1.0], **k),
        ("conditional density", "Portnoy \\(2003\\)"),
        {"method": "wald"},
        {"method": "bootstrap", **B},
    ),
    "QuantileRegression cb wald": (
        quantile,
        lambda m, k: m.cb(4.0, [1.0], **k),
        ("conditional density", "resampling"),
        {"method": "wald"},
        {"method": "bootstrap", **B},
    ),
}


@pytest.mark.parametrize("case", list(CASES))
def test_refusal_gives_reason_source_and_a_working_alternative(case):
    fit, call, words, refused, alternative = CASES[case]
    model = fit()
    with pytest.raises(ValueError) as info:
        call(model, refused)
    message = str(info.value)
    for word in words:
        assert re.search(word, message), (word, message)
    assert not re.search(r"#\d", message), message
    named = re.findall(r"method='(\w+)'", message.split("Use ", 1)[-1])
    assert alternative["method"] in named, message
    out = np.asarray(call(model, alternative), dtype=float)
    assert np.isfinite(out).all(), out
    assert (out[..., 0] <= out[..., 1]).all(), out


def test_reset_clock_occupancy_se_refusal_gives_reason_and_alternative():
    model = msph_reset()
    with pytest.raises(ValueError) as info:
        model.occupancy_se(120, [1], "pcm", from_state="mgus")
    message = str(info.value)
    assert "semi-Markov" in message
    assert "Spitoni, Verduijn and Putter 2012" in message
    assert not re.search(r"#\d", message), message
    assert "method='bootstrap'" in message
    out = model.cb(120, [1], "pcm", from_state="mgus", method="bootstrap", **B)
    assert np.isfinite(out).all() and out[0] <= out[1], out
