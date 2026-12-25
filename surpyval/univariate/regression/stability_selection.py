"""Stability selection: how often each covariate is chosen by a penalised
fit on halves of the data, with a bound on the expected number of false
selections (:func:`stability_selection`).

Meinshausen and Bühlmann (2010): fit the lasso (or an elastic net) on many
subsamples of half the units. On each, follow the path of penalties down
from the one that sets every coefficient to 0 and keep the first ``q``
covariates to enter (the union of the non-zero coefficients down to the
last penalty at which it holds at most ``q``; R ``stabs`` with glmnet's
``pmax = q``). A covariate's selection frequency is the fraction of the
subsamples that keep it, and the stable set is those kept in at least a
fraction ``cutoff``. If the noise covariates are exchangeable and the
selection is no worse than random, the expected number of noise
covariates in the stable set (the per-family error rate, PFER) is at most

.. math::
    E(V) \\le \\frac{q^2}{(2 \\pi_{thr} - 1) p},

``p`` the number of covariates and :math:`\\pi_{thr}` the ``cutoff``.

Shah and Samworth (2013) draw the subsamples as complementary pairs (a
random half and the other half), for which the same bound holds without
the exchangeability, and is tighter if the distribution of each noise
covariate's frequency is unimodal:

.. math::
    E(V) \\le \\frac{q^2}{p\\, C(\\pi_{thr}, B)}, \\quad
    C = \\begin{cases}
        2(2\\pi_{thr} - 1 - \\frac{1}{2B}) & \\pi_{thr} \\le \\frac34 \\\\
        \\frac{1 + 1/B}{4(1 - \\pi_{thr} + \\frac{1}{2B})}
            & \\pi_{thr} > \\frac34
    \\end{cases}

with ``B`` pairs, for :math:`\\theta = q / p \\le 1/\\sqrt{3}` and a
cutoff above :math:`\\min(\\frac12 + \\theta^2, \\frac12 + \\frac{1}{2B} +
\\frac34 \\theta^2)` or above 3/4 (their Theorem 2; past :math:`1/\\sqrt3`
the unimodal bound is refused and ``"none"`` named). These are R
``stabs``' defaults (``sampling.type =
"SS"``, ``assumption = "unimodal"``, 50 pairs). Their r-concave bound
(``assumption="r-concave"``) assumes more about the shape of those
distributions, between unimodal and log-concave, and is tighter still,
often several times. It has no closed form: it is found by a search, and
holds for any ``q`` and any cutoff above 1/2. Of ``q``, ``cutoff`` and
``pfer`` two are given and the third follows, as
``stabs::stabsel_parameters``.

The frequencies are statistics of the data, not estimates of a model: no
standard errors or intervals. The bound is on the expected count of false
selections, not a confidence statement about any one covariate.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from surpyval.utils.warnings import ignoring_warnings

from ._r_concave import r_concave_pfer
from .penalty_path import _largest_penalty

if TYPE_CHECKING:
    import pandas as pd

#: How the subsamples are drawn: complementary pairs (Shah and Samworth)
#: or independent halves (Meinshausen and Bühlmann).
SAMPLINGS = ("pairs", "halves")
#: The assumptions the error bound is offered under.
ASSUMPTIONS = ("unimodal", "r-concave", "none")


def unimodal_constant(cutoff: float, B: int) -> float:
    """Shah and Samworth's constant ``C(cutoff, B)`` of the unimodal bound
    (R ``stabs``' ``um_const``), ``B`` the number of complementary
    pairs."""
    if cutoff <= 0.75:
        return 2.0 * (2.0 * cutoff - 1.0 - 1.0 / (2.0 * B))
    return (1.0 + 1.0 / B) / (4.0 * (1.0 - cutoff + 1.0 / (2.0 * B)))


def _unimodal_valid(cutoff: float, B: int, theta: float) -> bool:
    """Whether Shah and Samworth's unimodal bound (their Theorem 2) holds
    at ``cutoff`` for ``theta = q / p``: ``theta`` at most ``1 /
    sqrt(3)``, and a cutoff above 3/4 or above ``1/2 + min(theta**2,
    1/(2B) + 3 theta**2 / 4)`` (an open interval, as ``stabs``'
    ``optimal_cutoff``)."""
    if cutoff > 1 or unimodal_constant(cutoff, B) <= 0:
        return False
    if theta**2 > 1.0 / 3.0:
        return False
    if cutoff <= 0.75:
        return cutoff > 0.5 + min(theta**2, 1.0 / (2 * B) + 0.75 * theta**2)
    return True


def pfer_bound(
    q: float, p: int, cutoff: float, assumption: str, B: int
) -> float:
    """The bound on the expected number of false selections, ``E(V)``, of
    a stable set at ``cutoff`` when each subsample selects at most ``q``
    of ``p`` covariates: ``q**2 / ((2 cutoff - 1) p)`` (Meinshausen and
    Bühlmann; ``assumption="none"``), or Shah and Samworth's
    ``q**2 / (p C(cutoff, B))`` for ``B`` complementary pairs
    (``"unimodal"``), or their bound by search (``"r-concave"``)."""
    if assumption == "r-concave":
        return r_concave_pfer(q, p, cutoff, B)
    if assumption == "none":
        return q**2 / ((2.0 * cutoff - 1.0) * p)
    if not _unimodal_valid(cutoff, B, q / p):
        theta = q / p
        if theta**2 > 1.0 / 3.0:
            raise ValueError(
                "The unimodal bound holds for q of at most p / sqrt(3) "
                "(Shah and Samworth's Theorem 2), {} of p={} covariates; "
                "got q={}. Lower q, or use assumption='none'.".format(
                    int(np.floor(p / np.sqrt(3.0))), p, q
                )
            )
        raise ValueError(
            "The unimodal bound does not hold at cutoff={!r} for q={} of "
            "p={} covariates and {} pairs: it needs a cutoff above "
            "{:.4g} and above {:.4g}. Raise the cutoff, lower q, draw more "
            "pairs (n_subsamples), or use assumption='none'.".format(
                cutoff,
                q,
                p,
                B,
                0.5 + min(theta**2, 1 / (2 * B) + 0.75 * theta**2),
                0.5 + 1 / (4 * B),
            )
        )
    return q**2 / (p * unimodal_constant(cutoff, B))


def _searched_cutoff(q: int, p: int, pfer: float, B: int) -> float:
    """The smallest multiple of ``1 / (2B)`` above 1/2 whose r-concave
    bound is within ``pfer`` (the bound falls as the cutoff rises)."""
    low, high = B + 1, 2 * B
    if r_concave_pfer(q, p, 1.0, B) > pfer:
        raise ValueError(
            "No cutoff keeps the bound on the expected number of false "
            "selections within pfer={!r} with q={}; lower q or raise "
            "pfer.".format(pfer, q)
        )
    while low < high:
        middle = (low + high) // 2
        if r_concave_pfer(q, p, middle / (2 * B), B) <= pfer:
            high = middle
        else:
            low = middle + 1
    return low / (2 * B)


def _searched_q(p: int, cutoff: float, pfer: float, B: int) -> int:
    """The largest ``q`` whose r-concave bound is within ``pfer``, 0 if
    none is (the bound rises with ``q``)."""
    low, high = 0, p
    while low < high:
        middle = (low + high + 1) // 2
        if r_concave_pfer(middle, p, cutoff, B) <= pfer:
            low = middle
        else:
            high = middle - 1
    return low


def stabsel_parameters(
    p: int,
    q: int | None,
    cutoff: float | None,
    pfer: float | None,
    assumption: str,
    B: int,
) -> tuple[int, float, float]:
    """``(q, cutoff, pfer)`` from two of them, as R
    ``stabs::stabsel_parameters``: the third is the largest ``q``, or the
    smallest ``cutoff`` (for the unimodal bound one of the multiples of
    ``1 / (2B)`` above 1/2), that keeps the bound within ``pfer``, or the
    bound itself. ``pfer`` returned is the bound at the ``q`` and
    ``cutoff`` returned."""
    given = [v is not None for v in (q, cutoff, pfer)]
    if sum(given) != 2:
        raise ValueError(
            "Give two of `q` (the most covariates a subsample selects), "
            "`cutoff` (the selection frequency to be stable) and `pfer` "
            "(the bound on the expected number of false selections), as "
            "in stabs; for example q=5, cutoff=0.75. Got q={!r}, "
            "cutoff={!r}, pfer={!r}.".format(q, cutoff, pfer)
        )
    if q is not None and not (int(q) == q and 1 <= q <= p):
        raise ValueError(
            "`q` must be a whole number from 1 to the number of covariates "
            "({}); got {!r}.".format(p, q)
        )
    if cutoff is not None and not 0.5 < cutoff <= 1:
        raise ValueError(
            "`cutoff` must be above 0.5 and at most 1 (the bound needs "
            "it); got {!r}.".format(cutoff)
        )
    if pfer is not None and not pfer > 0:
        raise ValueError("`pfer` must be above 0; got {!r}.".format(pfer))
    if pfer is None:
        assert q is not None and cutoff is not None
        return int(q), float(cutoff), pfer_bound(q, p, cutoff, assumption, B)
    if cutoff is None:
        assert q is not None
        if assumption == "none":
            c = min(1.0, (q**2 / (pfer * p) + 1.0) / 2.0)
        elif assumption == "r-concave":
            c = _searched_cutoff(int(q), p, pfer, B)
        else:
            if (q / p) ** 2 > 1.0 / 3.0:
                # Refused at every cutoff, saying why
                pfer_bound(q, p, 1.0, assumption, B)
            grid = 0.5 + np.arange(2, B + 1) / (2.0 * B)
            ok = [
                float(c)
                for c in grid
                if _unimodal_valid(float(c), B, q / p)
                and pfer_bound(q, p, float(c), assumption, B) < pfer
            ]
            if not ok:
                raise ValueError(
                    "No cutoff keeps the bound on the expected number of "
                    "false selections below pfer={!r} with q={}; lower q "
                    "or raise pfer.".format(pfer, q)
                )
            c = ok[0]
        return int(q), c, pfer_bound(q, p, c, assumption, B)
    assert cutoff is not None
    if assumption == "none":
        q_new = int(np.floor(np.sqrt(pfer * (2.0 * cutoff - 1.0) * p)))
    elif assumption == "r-concave":
        q_new = _searched_q(p, cutoff, pfer, B)
    else:
        q_new = int(np.floor(np.sqrt(pfer * p * unimodal_constant(cutoff, B))))
        while q_new >= 1 and not _unimodal_valid(cutoff, B, q_new / p):
            q_new -= 1
    q_new = min(q_new, p)
    if q_new < 1:
        raise ValueError(
            "No q of at least 1 keeps the bound on the expected number of "
            "false selections within pfer={!r} at cutoff={!r}; raise pfer "
            "or the cutoff.".format(pfer, cutoff)
        )
    return q_new, float(cutoff), pfer_bound(q_new, p, cutoff, assumption, B)


class StabilitySelection:
    """
    What :func:`stability_selection` found: each covariate's selection
    frequency and the stable set.

    Attributes
    ----------
    coefficient_names : list of str
        The penalised coefficients.
    frequencies : ndarray
        The fraction of the subsamples that selected each.
    selected : list of str
        The stable set: the coefficients with a frequency of at least
        ``cutoff``, in the columns' order.
    path_frequencies : ndarray
        ``(n_penalties, p)``: the fraction of the subsamples that had
        selected each coefficient by each step of their paths (each
        subsample's own path, from its largest penalty down; a step past
        the subsample's ``q``-th covariate keeps its selection), as R
        ``stabs``' ``phat``.
    selections : ndarray
        ``(n_subsamples, p)`` booleans: what each subsample selected.
    subsamples : list of ndarray
        The units (row indices, or indices into the unique ``i``) of each
        subsample.
    q, cutoff, pfer : int, float, float
        The most covariates a subsample selects, the stable frequency and
        the bound on the expected number of false selections it gives.
    p : int
        The number of penalised coefficients.
    sampling, assumption : str
        How the subsamples were drawn and the bound's assumption.
    l1_ratio : float
        The ``l1_ratio`` of every fit.

    Examples
    --------
    >>> from surpyval import CoxPH, stability_selection
    >>> from surpyval.datasets import load_rossi_static
    >>> df = load_rossi_static()
    >>> cols = ["fin", "age", "race", "wexp", "mar", "paro", "prio"]
    >>> s = stability_selection(
    ...     CoxPH.fit, df["week"], df[cols], c=1 - df["arrest"],
    ...     q=3, cutoff=0.75, n_subsamples=10, n_penalties=20,
    ...     random_state=1,
    ... )
    >>> s.selected
    ['age']
    >>> s.frequencies.round(2).tolist()
    [0.2, 0.8, 0.0, 0.4, 0.3, 0.0, 0.7]
    """

    def __init__(
        self,
        names: list,
        selections: npt.NDArray,
        path_selections: npt.NDArray,
        subsamples: list,
        q: int,
        cutoff: float,
        pfer: float,
        sampling: str,
        assumption: str,
        l1_ratio: float,
    ) -> None:
        self.coefficient_names = list(names)
        self.selections = np.asarray(selections, dtype=bool)
        self.frequencies = self.selections.mean(axis=0)
        self.path_frequencies = np.asarray(path_selections, float).mean(axis=0)
        self.subsamples = list(subsamples)
        self.q = int(q)
        self.cutoff = float(cutoff)
        self.pfer = float(pfer)
        self.p = len(self.coefficient_names)
        self.sampling = sampling
        self.assumption = assumption
        self.l1_ratio = float(l1_ratio)
        # A frequency is a ratio of whole counts: compare the counts so
        # that a frequency equal to the cutoff is kept.
        counts = self.selections.sum(axis=0)
        need = self.cutoff * self.selections.shape[0]
        keep = counts >= need - 1e-9 * max(1.0, need)
        self.selected = [
            name for name, k in zip(self.coefficient_names, keep) if k
        ]

    @property
    def n_subsamples(self) -> int:
        """The number of subsamples fitted."""
        return int(self.selections.shape[0])

    def __repr__(self) -> str:
        return (
            "Stability selection: {} of {} covariates selected in at least "
            "{:.3g} of {} subsamples ({}, q={}); expected false selections "
            "at most {:.3g} ({} bound)".format(
                len(self.selected),
                self.p,
                self.cutoff,
                self.n_subsamples,
                (
                    "complementary pairs"
                    if self.sampling == "pairs"
                    else "independent halves"
                ),
                self.q,
                self.pfer,
                "MB" if self.assumption == "none" else self.assumption,
            )
        )

    def table(self) -> pd.DataFrame:
        """One row per coefficient: its ``name``, selection
        ``frequency`` and whether it is ``selected`` (stable)."""
        import pandas as pd

        return pd.DataFrame(
            {
                "name": self.coefficient_names,
                "frequency": self.frequencies,
                "selected": [
                    n in self.selected for n in self.coefficient_names
                ],
            }
        )


def _row_count(args: tuple, kwargs: dict) -> int:
    """The number of rows of the data: the length of the first argument
    (the times)."""
    if not args:
        raise ValueError(
            "Give the fit's data after it, as for the fit itself: "
            "stability_selection(CoxPH.fit, x, Z, c=c, q=..., ...)."
        )
    return len(np.asarray(args[0], dtype=object))


def _is_rows(value: Any, N: int) -> bool:
    """Whether an argument holds one entry per row (and so is
    subsampled)."""
    if value is None or isinstance(value, (str, bytes, dict)):
        return False
    if np.isscalar(value):
        return False
    try:
        return len(value) == N
    except TypeError:
        return False


def _take(value: Any, rows: npt.NDArray) -> Any:
    """The rows ``rows`` of an argument (a DataFrame or Series by
    position)."""
    if hasattr(value, "iloc"):
        return value.iloc[rows]
    return np.asarray(value)[rows]


def stability_selection(
    fit_penalised: Callable[..., Any],
    *args: Any,
    q: int | None = None,
    cutoff: float | None = None,
    pfer: float | None = None,
    n_subsamples: int = 100,
    sampling: str = "pairs",
    assumption: str | None = None,
    l1_ratio: float = 1.0,
    n_penalties: int = 100,
    min_ratio: float = 1e-3,
    random_state: Any = None,
    **kwargs: Any,
) -> StabilitySelection:
    """
    How often each covariate is selected by a penalised fit on subsamples
    of half the units, and the covariates selected stably, with a bound on
    the expected number of false selections (Meinshausen and Bühlmann
    2010; Shah and Samworth 2013).

    On each subsample the fit's lasso (``l1_ratio=1``) or elastic-net path
    is followed down from the penalty that sets every coefficient to 0
    (glmnet's path of ``n_penalties`` penalties to ``min_ratio`` times it,
    as :func:`~surpyval.penalty_path`), and the first ``q`` covariates to
    enter are selected. A covariate selected in at least a fraction
    ``cutoff`` of the subsamples is stable, and the expected number of
    noise covariates among the stable ones is at most ``pfer``. Give two
    of ``q``, ``cutoff`` and ``pfer``; the third follows.

    Parameters
    ----------
    fit_penalised : callable
        A fit that takes a ``penalizer``, such as ``CoxPH.fit``.
    *args, **kwargs
        The fit's data and other arguments, as for
        :func:`~surpyval.penalty_path`. Every argument with one entry per
        row (``x``, ``Z``, ``c``, ``t``, ``w``, ...) is subsampled; with
        ``i`` (several rows per unit) the units are subsampled, each with
        all its rows. Counts ``n`` other than 1 are refused: repeat the
        rows instead, so that a subsample is half the units.
    q : int, optional
        The most covariates each subsample selects.
    cutoff : float, optional
        The selection frequency, above 0.5 and at most 1, at which a
        covariate is stable.
    pfer : float, optional
        The bound on the expected number of false selections wanted.
    n_subsamples : int, optional
        The number of subsamples: 100 by default, 50 complementary pairs
        (R ``stabs``' default).
    sampling : str, optional
        ``"pairs"`` (the default): complementary pairs, a random half of
        the units and the other half (Shah and Samworth). ``"halves"``:
        independent random halves (Meinshausen and Bühlmann).
    assumption : str, optional
        The bound's assumption: ``"unimodal"`` (Shah and Samworth's
        tighter bound, the default for pairs, as ``stabs``; it needs ``q``
        at most ``p / sqrt(3)``), ``"r-concave"`` (theirs under a
        stronger assumption, tighter still, for any ``q``; ``stabs``'
        option of that name) or ``"none"`` (Meinshausen and Bühlmann's,
        the only one for halves).
    l1_ratio : float, optional
        The fits' ``l1_ratio``, above 0 (a ridge fit selects every
        covariate): 1, the lasso, by default.
    n_penalties, min_ratio : int, float, optional
        Each subsample's path: 100 penalties (glmnet's default) from the
        largest down to 0.001 times it.
    random_state : None, int or numpy.random.Generator, optional
        The seed of the subsamples (principle 19).

    Returns
    -------
    StabilitySelection
        The frequencies, the stable set (``selected``), ``q``, ``cutoff``
        and the bound ``pfer``, each subsample's selection, and
        ``table()``.

    Examples
    --------
    >>> import numpy as np
    >>> from surpyval import CoxPH, stability_selection
    >>> rng = np.random.default_rng(3)
    >>> Z = rng.normal(size=(100, 10))
    >>> x = rng.exponential(np.exp(-(Z[:, 0] - Z[:, 1])))
    >>> s = stability_selection(CoxPH.fit, x, Z, q=2, pfer=1,
    ...                         n_subsamples=20, n_penalties=30,
    ...                         random_state=1)
    >>> s.selected, s.cutoff, round(s.pfer, 3)
    (['coef_0', 'coef_1'], 0.65, 0.8)
    """
    from surpyval.utils.rng import as_generator
    from surpyval.utils.validation import check_option

    if "penalizer" in kwargs or "penalty_factor" in kwargs:
        raise ValueError(
            "stability_selection follows each subsample's path of "
            "penalties itself; do not give `penalizer` (or "
            "`penalty_factor`)."
        )
    if kwargs.get("penalty_groups") is not None:
        raise ValueError(
            "stability_selection does not take penalty_groups: its bound "
            "(q, cutoff, pfer) counts the columns selected one by one, and "
            "a group's columns enter together. Leave penalty_groups out to "
            "select columns, or follow the groups with "
            "penalty_path(fit, ..., penalty_groups=...)."
        )
    check_option("sampling", sampling, SAMPLINGS)
    if assumption is None:
        assumption = "unimodal" if sampling == "pairs" else "none"
    check_option("assumption", assumption, ASSUMPTIONS)
    if assumption != "none" and sampling != "pairs":
        raise ValueError(
            f"The {assumption} bound holds for complementary pairs only; "
            "use sampling='pairs', or assumption='none' with halves."
        )
    if not 0 < l1_ratio <= 1:
        raise ValueError(
            "`l1_ratio` must be above 0 and at most 1 (a ridge fit, 0, "
            "selects every covariate); got {!r}.".format(l1_ratio)
        )
    if int(n_subsamples) != n_subsamples or n_subsamples < 2:
        raise ValueError(
            "`n_subsamples` must be a whole number at least 2; got "
            "{!r}.".format(n_subsamples)
        )
    if sampling == "pairs" and n_subsamples % 2:
        raise ValueError(
            "With sampling='pairs' the subsamples come in pairs, so "
            "`n_subsamples` must be even; got {!r}.".format(n_subsamples)
        )
    if int(n_penalties) != n_penalties or n_penalties < 2:
        raise ValueError(
            "`n_penalties` must be a whole number at least 2; got "
            "{!r}.".format(n_penalties)
        )
    if not 0 < min_ratio < 1:
        raise ValueError(
            "`min_ratio` must be between 0 and 1; got {!r}.".format(min_ratio)
        )
    counts = kwargs.get("n")
    if counts is not None and np.any(np.asarray(counts) != 1):
        raise ValueError(
            "stability_selection subsamples the units, so counts `n` other "
            "than 1 would make a row of several units go in or out "
            "together: repeat each row by its count instead "
            "(np.repeat(..., n, axis=0)) and leave out `n`."
        )
    N = _row_count(args, kwargs)
    ids = kwargs.get("i")
    if ids is not None:
        id_values = np.asarray(ids)
        units, unit_of_row = np.unique(id_values, return_inverse=True)
        n_units = units.size
    else:
        n_units = N
        unit_of_row = np.arange(N)
    if n_units < 4:
        raise ValueError(
            "Stability selection needs at least 4 units to halve; got "
            "{}.".format(n_units)
        )
    a = float(l1_ratio)
    B = int(n_subsamples) // 2 if sampling == "pairs" else int(n_subsamples)
    rng = as_generator(random_state)
    half = n_units // 2
    subsamples: list[npt.NDArray] = []
    while len(subsamples) < n_subsamples:
        perm = rng.permutation(n_units)
        if sampling == "pairs":
            subsamples.append(np.sort(perm[:half]))
            subsamples.append(np.sort(perm[half:]))
        else:
            subsamples.append(np.sort(perm[:half]))

    def fitter(rows: npt.NDArray) -> Callable[[float, float], Any]:
        sub_args = tuple(_take(v, rows) if _is_rows(v, N) else v for v in args)
        sub_kwargs = {
            k: (_take(v, rows) if _is_rows(v, N) else v)
            for k, v in kwargs.items()
        }

        def fit(lam: float, ratio: float) -> Any:
            return fit_penalised(
                *sub_args, penalizer=lam, l1_ratio=ratio, **sub_kwargs
            )

        return fit

    names: list | None = None
    params: tuple[int, float, float] = (0, 0.0, 0.0)
    selections = []
    path_selections = []
    for units_in in subsamples:
        rows = np.flatnonzero(np.isin(unit_of_row, units_in))
        fit = fitter(rows)
        with ignoring_warnings():
            # The subsamples' fits are not reported; the selection is.
            top = _largest_penalty(fit, a)
            grid = top * np.geomspace(1.0, min_ratio, int(n_penalties))
            models = (fit(float(lam), a) for lam in grid)
            first = next(models)
            if names is None:
                names = list(first._penalised_coefficients()[0])
                params = stabsel_parameters(
                    len(names), q, cutoff, pfer, assumption, B
                )
            chosen = np.zeros(len(names), dtype=bool)
            path = np.zeros((int(n_penalties), len(names)), dtype=bool)
            k = 0
            for k, model in enumerate(itertools.chain([first], models)):
                nonzero = (
                    np.asarray(model._penalised_coefficients()[1], float) != 0
                )
                if np.sum(chosen | nonzero) > params[0]:
                    break
                chosen = chosen | nonzero
                path[k] = chosen
            else:
                k = int(n_penalties)
            # Past the q-th covariate the selection stays as it was.
            path[k:] = chosen
        selections.append(chosen)
        path_selections.append(path)
    assert names is not None
    return StabilitySelection(
        names,
        np.array(selections),
        np.array(path_selections),
        subsamples,
        params[0],
        params[1],
        params[2],
        sampling,
        assumption,
        a,
    )
