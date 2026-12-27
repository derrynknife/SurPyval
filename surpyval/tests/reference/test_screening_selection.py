"""Covariate selection around a penalised Cox fit against R:
``sure_screening`` against ``SIS`` 1.5, ``stability_selection`` and its
bound against ``stabs`` 0.7.1, and the adaptive lasso of ``penalty_path``
against glmnet 4.1.8 with ``penalty.factor``
(``scripts/reference/reference_r_screening_selection.R``, R 4.3.3,
survival 3.5.8).

The data are stored with the references: the Rossi data and two seeded
sets, ``wide`` (100 units, 200 covariates; the hazard depends on two) and
``narrow`` (100 units, 12 covariates; three matter).

* ``SIS(x, y, family = "cox", iter = FALSE)`` ranks by ``abs(cor(x,
  time))``: the ranking (``ix_list[[1]]``), ``sis.ix0`` and its size are
  matched exactly and the utilities to 1e-14 (arithmetic only). The
  likelihood utility is what SIS's iterated screening fits
  (``SIS:::mg``, coxph's maximised partial log-likelihood, Efron ties):
  to 1e-8, as coxph stops its Newton steps once the log-likelihood moves
  by less than 1e-9 of itself (SurPyval agrees to about 1e-12).
* ``stabsel_parameters``: every case of the grid where both answer gives
  the same ``q`` and ``cutoff``, a bound equal to rounding (relative
  4e-16) and stabs' three-digit ``PFER``. Where they differ, stabs is
  away from Shah and Samworth's Theorem 2 or its root search misses (see
  ``DECISIONS.md``), and each such case is checked to be one of those.
* ``stabsel`` with ``glmnet.lasso``: SurPyval is handed the same
  complementary pairs. Each subsample's selection is the first ``q``
  covariates to enter glmnet's own path; it is stabs' selection wherever
  glmnet's ``pmax`` did not stop the path before the ``q``-th entered
  (glmnet counts a covariate its coordinate descent tried and left at 0).
  On the ``narrow`` data that is every subsample, and the frequencies and
  ``phat`` are stabs' exactly.
* glmnet's Cox lasso with ``penalty.factor = 1 / abs(b * s)^gamma``: the
  adaptive path's coefficients on glmnet's penalties to 1e-10 (glmnet run
  to ``thresh = 1e-30``, at which it stops at rounding; SurPyval agrees
  to 1e-14), and its own default path to 1e-6 (its largest penalty is
  found to six digits).
"""

import json
from functools import lru_cache

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

import surpyval as sp
import surpyval.utils.rng as rng_module
from surpyval.univariate.regression.stability_selection import (
    pfer_bound,
    stabsel_parameters,
)

from ._data import DATA

SOURCE = DATA / "screening_selection_r.json"


@lru_cache(maxsize=None)
def _file():
    with open(SOURCE) as f:
        return json.load(f)


def _values(ref_id):
    return _file()["references"][ref_id]["values"]


def _data(name):
    d = _file()["data"][name]
    x = np.asarray(d["x"], dtype=float)
    Z = np.asarray(d["Z_1e4"], dtype=float) / 1e4
    c = 1 - np.asarray(d["status"], dtype=float)
    return x, Z, c


# SIS ---------------------------------------------------------------------


@pytest.mark.parametrize(
    "ref_id, name", [("sis_wide", "wide"), ("sis_rossi", "rossi")]
)
def test_correlation_screening_is_sis(ref_id, name):
    x, Z, c = _data(name)
    ref = _values(ref_id)
    s = sp.sure_screening(sp.CoxPH.fit, x, Z, c=c, utility="correlation")
    assert_allclose(s.utility, ref["utility"], rtol=0, atol=1e-14)
    assert_array_equal(s.order + 1, ref["ranking"])
    assert s.d == ref["nsis"]
    assert_array_equal(s.kept_index + 1, ref["sis_ix0"])


@pytest.mark.parametrize(
    "ref_id, name", [("sis_wide", "wide"), ("sis_rossi", "rossi")]
)
def test_likelihood_utility_is_sis_marginal_coxph(ref_id, name):
    x, Z, c = _data(name)
    ref = _values(ref_id)
    s = sp.sure_screening(sp.CoxPH.fit, x, Z, c=c)
    assert_allclose(s.utility, ref["loglik"], rtol=0, atol=1e-8)
    want = np.argsort(-np.asarray(ref["loglik"]), kind="stable")
    assert_array_equal(s.order, want)


# stabs: q, cutoff and the bound -------------------------------------------


def _root_q(case):
    """The q at which the unimodal bound equals PFER (stabs' uniroot)."""
    from surpyval.univariate.regression.stability_selection import (
        unimodal_constant,
    )

    C = unimodal_constant(case["cutoff"], case["B"])
    return np.sqrt(case["PFER"] * case["p"] * C)


def _largest_q(case):
    """The largest q whose unimodal bound holds and is within PFER."""
    best = None
    for q in range(1, case["p"] + 1):
        try:
            bound = pfer_bound(
                q, case["p"], case["cutoff"], "unimodal", case["B"]
            )
        except ValueError:
            continue
        if bound <= case["PFER"]:
            best = q
    return best


def test_parameters_are_stabs():
    cases = _values("stabsel_parameters")["cases"]
    counts = dict(same=0, theta=0, root=0, range=0, zero=0)
    for case in cases:
        try:
            got = stabsel_parameters(
                case["p"],
                case["q"],
                case["cutoff"],
                case["PFER"],
                case["assumption"],
                case["B"],
            )
        except ValueError:
            got = None
        if "error" in case:
            if got is None:
                counts["same"] += 1
                continue
            # stabs' optimal_q searches for q only up to the last q at which
            # the bound holds, and its uniroot fails when the root lies
            # beyond it; SurPyval takes that last q.
            assert case["assumption"] == "unimodal" and case["q"] is None
            assert "opposite sign" in case["error"]
            assert got[0] == _largest_q(case) < _root_q(case)
            counts["range"] += 1
            continue
        r = case["result"]
        if r["q"] == 0:
            # stabs' q for 'none' is floor(sqrt(PFER (2 cutoff - 1) p)),
            # 0 here; SurPyval refuses a q below 1, saying what to raise.
            assert got is None
            counts["zero"] += 1
            continue
        theta = r["q"] / case["p"]
        if case["assumption"] == "unimodal" and theta**2 > 1 / 3:
            # Shah and Samworth's unimodal bound needs q / p at most
            # 1 / sqrt(3); stabs gives it anyway, SurPyval refuses (or,
            # finding q, stays below).
            assert got is None or got[0] ** 2 * 3 <= case["p"] ** 2
            counts["theta"] += 1
            continue
        assert got is not None, case
        if got[0] != r["q"]:
            # stabs finds q by uniroot (tolerance about 1e-4): at a root
            # that is a whole number it may land just below and floor to
            # one less. SurPyval's q has the bound within PFER.
            root = _root_q(case)
            assert case["q"] is None and abs(root - round(root)) < 1e-6
            assert got[0] == round(root) == r["q"] + 1
            assert got[2] <= case["PFER"] * (1 + 1e-15)
            counts["root"] += 1
            continue
        assert got[0] == r["q"], case
        assert got[1] == r["cutoff"], case
        assert_allclose(got[2], r["bound"], rtol=4e-16, atol=0)
        assert float("%.3g" % got[2]) == r["PFER"], case
        counts["same"] += 1
    # Most of the grid agrees; the rest is accounted for above.
    assert counts == dict(same=1859, theta=78, root=10, range=12, zero=3)


# stabs: complementary pairs ------------------------------------------------


class _GivenPermutations:
    """Stands in for the generator: hands out R's permutations."""

    def __init__(self, permutations):
        self.permutations = [np.asarray(p) for p in permutations]

    def permutation(self, n):
        out = self.permutations.pop(0)
        assert out.size == n
        return out.copy()


def _first_q(path_nonzero, q):
    """The first q covariates to enter a path: the union of the non-zero
    coefficients down to the last penalty at which it has at most q."""
    chosen = np.zeros(path_nonzero.shape[1], dtype=bool)
    for row in path_nonzero.astype(bool):
        if np.sum(chosen | row) > q:
            break
        chosen |= row
    return chosen


def _stabs_fit(ref_id, name, n_penalties, monkeypatch):
    x, Z, c = _data(name)
    ref = _values(ref_id)
    perms = ref["permutations"]
    monkeypatch.setattr(
        rng_module, "as_generator", lambda _: _GivenPermutations(perms)
    )
    s = sp.stability_selection(
        sp.CoxPH.fit,
        x,
        Z,
        c=c,
        q=ref["q"],
        cutoff=ref["cutoff"],
        n_subsamples=2 * len(perms),
        n_penalties=n_penalties,
        tie_method="breslow",
    )
    # The same subsamples as stabs' folds and their complements
    half = x.size // 2
    for b, p in enumerate(perms):
        assert_array_equal(s.subsamples[2 * b], np.sort(p[:half]))
        assert_array_equal(s.subsamples[2 * b + 1], np.sort(p[half:]))
    return s, ref


@pytest.mark.parametrize(
    "ref_id, name, n_penalties, n_stopped",
    [("stabs_narrow", "narrow", 30, 0), ("stabs_rossi", "rossi", 20, 2)],
)
def test_stability_selection_is_stabs(
    ref_id, name, n_penalties, n_stopped, monkeypatch
):
    s, ref = _stabs_fit(ref_id, name, n_penalties, monkeypatch)
    assert s.q == ref["q"] and s.cutoff == ref["cutoff"]
    assert_allclose(s.pfer, ref["specifiedPFER"], rtol=4e-16, atol=0)
    p = s.p
    stopped = 0
    for k, sub in enumerate(ref["subsamples"]):
        path = np.asarray(sub["path_nonzero"], dtype=bool)
        first_q = _first_q(path, s.q)
        # Each subsample's selection: the first q to enter glmnet's path
        assert_array_equal(s.selections[k], first_q)
        stabs = np.zeros(p, dtype=bool)
        stabs[np.asarray(sub["selected"], dtype=int)] = True
        # The step at which more than q have entered glmnet's path
        union = np.logical_or.accumulate(path, axis=0).sum(axis=1)
        over = (
            int(np.argmax(union > s.q))
            if np.any(union > s.q)
            else path.shape[0]
        )
        if sub["pmax_steps"] == over:
            # glmnet's pmax stopped where the path passes q: stabs agrees
            assert_array_equal(stabs, first_q)
        else:
            # glmnet stopped earlier, counting a covariate its descent
            # tried and left at 0; stabs keeps the non-zero coefficients
            # at its last penalty, an earlier step of the same path.
            assert sub["pmax_steps"] < over
            assert_array_equal(stabs, path[sub["pmax_steps"] - 1])
            assert np.all(stabs <= first_q)
            stopped += int(np.any(stabs != first_q))
    assert stopped == n_stopped
    stabs_counts = np.zeros(p)
    for sub in ref["subsamples"]:
        stabs_counts[np.asarray(sub["selected"], dtype=int)] += 1
    assert_allclose(stabs_counts / len(ref["subsamples"]), ref["frequencies"])
    if n_stopped == 0:
        assert_array_equal(s.frequencies, ref["frequencies"])
        assert_array_equal(
            [s.coefficient_names.index(n) for n in s.selected],
            ref["selected"],
        )
        phat = np.asarray(ref["phat"]).T
        steps = phat.shape[0]
        assert_allclose(s.path_frequencies[:steps], phat, rtol=0, atol=1e-15)
        # Past stabs' longest path each selection stays as it was
        assert_allclose(
            s.path_frequencies[steps:],
            np.broadcast_to(phat[-1], s.path_frequencies[steps:].shape),
            rtol=0,
            atol=1e-15,
        )


# glmnet: the adaptive lasso --------------------------------------------------


ADAPTIVE = [
    ("adaptive_rossi", "rossi"),
    ("adaptive_rossi_gamma2", "rossi"),
    ("adaptive_narrow", "narrow"),
]


@pytest.mark.parametrize("ref_id, name", ADAPTIVE)
def test_adaptive_lasso_is_glmnet_penalty_factor(ref_id, name):
    x, Z, c = _data(name)
    ref = _values(ref_id)
    initial = sp.CoxPH.fit(x, Z, c=c, tie_method="breslow", penalizer=0.0)
    assert_allclose(
        initial._penalised_coefficients()[1],
        ref["initial"],
        rtol=0,
        atol=1e-10,
    )
    path = sp.penalty_path(
        sp.CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        adaptive=True,
        adaptive_power=ref["gamma"],
        penalizers=ref["penalizer"],
        tie_method="breslow",
    )
    want = np.asarray(ref["coefficients"])
    assert all(m.maximum == "not proven" for m in path.models)
    assert_array_equal(path.coefficients == 0, want == 0)
    assert_allclose(path.coefficients, want, rtol=0, atol=1e-10)


@pytest.mark.parametrize("ref_id, name", ADAPTIVE)
def test_adaptive_default_path_is_glmnets(ref_id, name):
    x, Z, c = _data(name)
    ref = _values(ref_id)
    path = sp.penalty_path(
        sp.CoxPH.fit,
        x,
        Z,
        c=c,
        l1_ratio=1,
        adaptive=True,
        adaptive_power=ref["gamma"],
        n_penalties=len(ref["lambda"]),
        tie_method="breslow",
    )
    # The largest penalty to six digits, and so the whole grid
    assert_allclose(path.penalizers, ref["penalizer"], rtol=1e-6)
    want = np.asarray(ref["coefficients"])
    assert_array_equal(path.coefficients == 0, want == 0)
    assert_allclose(path.coefficients, want, rtol=0, atol=1e-6)
