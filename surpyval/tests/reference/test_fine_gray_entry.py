"""Fine-Gray regression with delayed entry (``FineGray.fit(..., tl=)``)
against stored R results
(``scripts/reference/reference_r_fine_gray_entry.R``): ``survival::
finegray(Surv(tl, x, cause) ~ ., id = id)`` followed by ``coxph`` with its
weights, the method of Geskus (2011), and ``mstate::crprep``.

On ``pbc`` (entries rounded to 0.01 years, none equal to a time): the
coefficients, the model-based standard errors, the partial
log-likelihood, the baseline cumulative subdistribution hazard and the
cumulative incidences, for each cause, with counts (R on the repeated
rows) and with strata. The coefficients agree with R's to 8e-9
(relative; an optimiser's answer), the model-based standard errors to
2e-9, the log-likelihood to 1e-12 (absolute), the baselines to 2e-9
(relative) and the incidences to 2e-10; they are tested to
``rtol=1e-6``. R's robust standard errors
(``coxph`` with ``cluster``) hold the weights fixed, so they are compared
with SurPyval's sandwich without its terms for the estimated censoring
and entry distributions (4e-9); SurPyval's ``covariance()`` has those
terms, and is checked against the estimator's own influence function in
``tests/univariate/competing_risks/test_fine_gray_entry.py``.

Ties. ``finegray`` takes an event to precede a censoring at the same
time when it estimates the censoring distribution; ``cmprsk::crr``, which
``FineGray`` follows, keeps the event at risk of that censoring. ``pbc``
has one such tie: SurPyval is compared with ``finegray`` after that
censoring is moved after its death (R's answer is the same either way),
and as it is with ``crprep``'s curves, which now follow ``crr``'s rule
(see the generator). On the integer times of ``competing`` the two rules
differ by up to 0.006 in a coefficient (0.03 standard errors), as
``finegray`` and ``crr`` themselves do there without entry (0.003): the
weights written out with each rule give each software's answer (to
1e-7).
"""

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize

from surpyval.univariate.competing_risks import (
    CompetingRisksProportionalHazards,
    FineGray,
)
from surpyval.univariate.competing_risks.regression import fine_gray as fg
from surpyval.utils.ipcw import step_at

from ._data import fixture, values

SOURCE = "r_fine_gray_entry"
TOL = dict(rtol=1e-6, atol=1e-9)
NEWDATA = {
    "pbc": [[45.0, 0.0, 1.0], [60.0, 1.5, 0.0]],
    "competing": [[0.0, 0.0], [1.0, 1.0]],
}


def _pbc(untie=True):
    d = fixture("pbc")
    x = d["years"]
    row = np.arange(1, x.size + 1)
    tl = np.round(x * (row % 4) / 5, 2)
    assert_allclose(tl, values("r_competing_entry", "pbc_entry")["tl"])
    censored = d["cause"] == 0
    if untie:
        # The one censoring at a death's time, moved after it (by less
        # than the gap to the next time, 3e-5 years being the smallest).
        tied = censored & np.isin(x, x[~censored])
        assert tied.sum() == 1
        x = np.where(tied, x + 1e-5, x)
    e = np.where(censored, None, d["cause"].astype(int)).astype(object)
    Z = np.column_stack([d["age"], d["log_bili"], d["female"]])
    return x, Z, e, tl, d["drug"], row


def _competing():
    d = fixture("competing")
    x = d["x"]
    row = np.arange(1, x.size + 1)
    tl = x * (row % 3) / 4
    e = np.where(d["cause"] == 0, None, d["cause"].astype(int))
    return x, np.column_stack([d["z"], d["group"]]), e.astype(object), tl


def _fixed_weights_se(model):
    """The sandwich standard errors with the weights held fixed (no term
    for the estimated censoring and entry distributions): R's ``coxph``
    with ``cluster`` on ``finegray``'s data."""
    data = model._fit_data
    n = np.asarray(data["n"], dtype=float)
    Z = data["Z"] - (n @ data["Z"]) / n.sum()
    parts = fg._strata_parts(
        data["x"],
        data["c"],
        n,
        data["is_event"],
        data["is_competing"],
        data["strata"],
        False,
        data["tl"],
    )
    resid = np.zeros(Z.shape)
    for part in parts:
        at = part.rows
        resid[at] = fg._event_residuals(
            Z[at],
            model.beta,
            part.sets,
            n[at],
            None,
            data["is_event"][at],
            data["x"][at],
        )[-1]
    bread = model.covariance(robust=False)
    return np.sqrt(np.diag(bread @ (resid.T @ (n[:, None] * resid)) @ bread))


def _check(model, ref, newdata=None):
    assert_allclose(model.beta, ref["coef"], **TOL)
    assert_allclose(
        model.standard_errors(robust=False), ref["se_model"], **TOL
    )
    assert_allclose(_fixed_weights_se(model), ref["se_fixed_weights"], **TOL)
    assert_allclose(-model.neg_ll(), ref["loglik"], rtol=1e-9)
    if newdata is None:
        return
    # The baseline at Z = 0 (R's basehaz(fit, centered = FALSE))
    assert_allclose(
        step_at(model._times, model._cumhaz, ref["time"], before=0.0),
        ref["cumhaz"],
        **TOL,
    )
    for j, z in enumerate(newdata, start=1):
        assert_allclose(model.cif(ref["times"], z), ref[f"cif_row{j}"], **TOL)


@pytest.mark.parametrize("cause", [1, 2])
def test_fine_gray_with_entry_matches_finegray_and_coxph(cause):
    x, Z, e, tl, _, _ = _pbc()
    model = FineGray.fit(x, Z, e, event=cause, tl=tl)
    assert model.delayed_entry
    ref = values(SOURCE, f"pbc_cause{cause}")
    _check(model, ref, NEWDATA["pbc"])
    # The full sandwich, with the estimated distributions' terms, is
    # another variance: near R's, not equal to it.
    assert_allclose(
        model.standard_errors(), ref["se_fixed_weights"], rtol=0.02
    )
    assert not np.allclose(
        model.standard_errors(), ref["se_fixed_weights"], rtol=1e-4
    )


def test_the_weights_reach_those_of_finegray():
    # A competing failure's weight can exceed 1 with delayed entry.
    assert values(SOURCE, "pbc_cause1")["max_weight"] > 4
    x, Z, e, tl, _, _ = _pbc()
    data = FineGray.fit(x, Z, e, event=1, tl=tl)._fit_data
    (part,) = fg._strata_parts(
        x,
        data["c"],
        np.ones(x.size),
        data["is_event"],
        data["is_competing"],
        None,
        False,
        tl,
    )
    weights = part.sets.G_t[:, None] * part.sets.competing_over_G[None, :]
    later = part.sets.start[:, None] > np.arange(x.size)[None, :]
    assert_allclose(
        np.max(weights[later]),
        values(SOURCE, "pbc_cause1")["max_weight"],
        rtol=1e-9,
    )


def test_counts_match_finegray_on_the_repeated_rows():
    x, Z, e, tl, _, row = _pbc()
    model = FineGray.fit(x, Z, e, n=1 + row % 2, event=2, tl=tl)
    _check(model, values(SOURCE, "pbc_counts_cause2"), NEWDATA["pbc"])


def test_strata_match_finegray_with_strata():
    x, Z, e, tl, drug, _ = _pbc()
    model = FineGray.fit(x, Z[:, :2], e, event=2, tl=tl, strata=drug)
    _check(model, values(SOURCE, "pbc_strata_cause2"))


def test_both_causes_through_the_competing_risks_model():
    x, Z, e, tl, _, _ = _pbc()
    model = CompetingRisksProportionalHazards.fit(
        x, Z, e, tl=tl, model="Fine-Gray"
    )
    for cause in (1, 2):
        ref = values(SOURCE, f"pbc_cause{cause}")
        assert_allclose(
            model.betas[model.event_idx_map[cause]], ref["coef"], **TOL
        )
        for j, z in enumerate(NEWDATA["pbc"], start=1):
            assert_allclose(
                model.cif(ref["times"], [z], cause),
                ref[f"cif_row{j}"],
                **TOL,
            )


def test_the_tied_data_as_they_are_match_crprep():
    # crprep's censoring and entry curves, read as step functions, with
    # the tie left in place: crr's rule, which is SurPyval's.
    x, Z, e, tl, _, _ = _pbc(untie=False)
    model = FineGray.fit(x, Z, e, event=2, tl=tl)
    ref = values(SOURCE, "pbc_crprep")
    assert_allclose(model.beta, ref["coef_step"], **TOL)
    # ... and differ from finegray's by the one tie, in the sixth digit
    other = values(SOURCE, "pbc_cause2")["coef"]
    assert 1e-7 < np.max(np.abs(model.beta - other)) < 1e-5
    # crprep as installed reads its entry curve wrongly past the last
    # entry (0.9885 where the curve is 1), and is 4e-4 away
    assert_allclose(ref["lookup_step"], 1.0)
    assert np.all(ref["lookup_summary"] < 0.99)
    assert 1e-4 < np.max(np.abs(ref["coef_installed"] - model.beta)) < 1e-3


# -- the integer times of ``competing``: the two rules for a tie ------------


def _dense_fit(x, tl, status, Z, cause, events_first):
    """The fit from the weights of Geskus written out row by row, with
    ``finegray``'s rule for an event and a censoring at one time (the
    event is not at risk of the censoring, ``events_first``) or
    ``crr``'s (it is)."""
    cens = status == 0

    def G_left(t):
        out = 1.0
        for s in np.unique(x[cens]):
            if s < t:
                at_risk = (tl < s) & (
                    (x > s) | ((x == s) & cens) if events_first else (x >= s)
                )
                out *= 1.0 - ((x == s) & cens).sum() / at_risk.sum()
        return out

    def H_left(t):
        out = 1.0
        for s in np.unique(tl):
            if s >= t:
                out *= 1.0 - (tl == s).sum() / ((tl <= s) & (x > s)).sum()
        return out

    times = np.unique(x[status == cause])
    W = np.zeros((times.size, x.size))
    for k, t in enumerate(times):
        for i in range(x.size):
            if tl[i] < t <= x[i]:
                W[k, i] = 1.0
            elif status[i] not in (0, cause) and x[i] < t:
                W[k, i] = G_left(t) * H_left(t) / (G_left(x[i]) * H_left(x[i]))

    def neg_ll(b):
        r = np.exp(Z @ b)
        out = 0.0
        for k, t in enumerate(times):
            ev = (x == t) & (status == cause)
            out -= (Z[ev] @ b).sum() - ev.sum() * np.log(W[k] @ r)
        return out

    return minimize(
        neg_ll, np.zeros(Z.shape[1]), method="BFGS", options={"gtol": 1e-10}
    ).x


@pytest.mark.parametrize("cause", [1, 2])
def test_on_tied_times_each_rule_gives_its_softwares_answer(cause):
    x, Z, e, tl = _competing()
    status = fixture("competing")["cause"]
    ref = values(SOURCE, f"competing_cause{cause}")
    # finegray's rule in the weights gives finegray's coefficients
    assert_allclose(
        _dense_fit(x, tl, status, Z, cause, events_first=True),
        ref["coef"],
        atol=2e-6,
    )
    # crr's rule gives SurPyval's
    model = FineGray.fit(x, Z, e, event=cause, tl=tl)
    assert_allclose(
        model.beta,
        _dense_fit(x, tl, status, Z, cause, events_first=False),
        atol=2e-6,
    )
    # ... which differ, as measured, by up to 0.006: less than a
    # twentieth of a standard error
    apart = np.abs(model.beta - ref["coef"])
    assert np.all(apart < 0.007)
    assert np.all(apart < 0.05 * model.standard_errors())


def test_without_entry_the_two_softwares_differ_and_surpyval_is_crr():
    x, Z, e, _ = _competing()
    ref = values(SOURCE, "competing_noentry")
    model = FineGray.fit(x, Z, e, event=1)
    assert_allclose(model.beta, ref["coef_crr"], rtol=1e-5)
    assert np.max(np.abs(ref["coef_finegray"] - ref["coef_crr"])) > 1e-3
