"""Whether what a fit optimises has a best value at all, and the slower
proof that the fit is at it.

``model.maximum`` says what a fit reached, and ``model.maximum_gap`` how
far it can be from the best, where that is proven at every fit. This module
adds the two answers that go with them:

- ``model.maximum_exists``: ``True`` where it is proven that some parameter
  values are the best, whether or not the fit is at them; ``False`` where it
  is proven that none are; ``None`` where neither is known.
- ``model.maximum_check()``: a proof that is too slow for every fit, and
  what it found in plain words (:class:`MaximumCheck`).

**To add a proof**, write a function of the fitted model and add a line to
:data:`PROOFS`. Nothing else is needed: the two methods, saving, loading
and the conformance suite read the table.

A function for ``exists`` is quick, as it runs when ``maximum_exists`` is
read or the model is saved. It returns ``True``, ``(False, reason)``, or
``None`` where it does not know: for every model and data that its argument
does not cover, a ``fixed`` parameter and an option (an offset, zeros, a
limited share) included. ``True`` may be ``(True, reason)``, and ``None``
``(None, reason)``. It is asked of the data that the model keeps, never of
a search, and it changes nothing on the model.

A function for ``check`` may take its time. It returns a
:class:`MaximumCheck`, made by one of :meth:`MaximumCheck.proven`,
:meth:`~MaximumCheck.exists`, :meth:`~MaximumCheck.beaten`,
:meth:`~MaximumCheck.none` and :meth:`~MaximumCheck.not_known`. Its work is
limited by a count, never by a clock, so that it says the same on any
computer.

Both are asked only of a model fitted by one of the entry's ``measures``: a
proof about the likelihood says nothing of a fit by spacings.
"""

import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from importlib import import_module
from typing import Any, NamedTuple

from surpyval.utils.errors import NotAvailable

#: What a fit can optimise, or solve, with the words for it.
MEASURES = {
    "likelihood": "log-likelihood",
    "partial likelihood": "log partial likelihood",
    "MPS": "log product of spacings",
    "MSE": "sum of squared errors",
    "MPP": "least-squares line of the probability plot",
    "MOM": "distance between the moments",
    "estimating equations": "solution of the estimating equations",
}


class ProofEntry(NamedTuple):
    """One line of :data:`PROOFS`. A function is named by its path,
    ``"package.module:function"``, and imported when it is first asked."""

    #: The class of the fitted model, by name; its subclasses count too.
    model: str
    #: The quick answer to "is there a best value?", or ``None``.
    exists: "str | None" = None
    #: The slower proof that the fit is at it, or ``None``.
    check: "str | None" = None
    #: The measures (:data:`MEASURES`) that the argument is about.
    measures: tuple[str, ...] = ("likelihood",)


_HERE = "surpyval.utils.maximum_check"
_ANY = tuple(MEASURES)

#: The proofs, by the class of the model. Several entries may name one
#: class: they are asked in this order, and the first that knows answers.
PROOFS: tuple[ProofEntry, ...] = (
    ProofEntry(
        "Parametric",
        "surpyval.univariate.parametric._existence:one_sample_exists",
    ),
    # Models fitted a part at a time, each part with parameters of its own
    *(
        ProofEntry(name, f"{_HERE}:parts_exist", f"{_HERE}:check_parts", _ANY)
        for name in (
            "CauseSpecificAndersenGill",
            "CauseSpecificNHPP",
            "CauseSpecificProportionalIntensity",
            "CompetingRisksProportionalHazards",
            "LandmarkCox",
            "MultiStateProportionalHazards",
            "ParametricCompetingRisks",
            "ParametricCompetingRisksRegression",
            "ParametricMultiState",
            "ParametricMultiStateRegression",
            "RecurrentCoxModel",
        )
    ),
)

#: What :attr:`MaximumCheck.status` can be, in words.
STATUSES = {
    "proven": "the fit is proven to be the best",
    "exists": (
        "there is a best answer, proven; that the fit is it is not proven"
    ),
    "beaten": "other parameter values are better than the fit's",
    "none": "there is no best answer, proven",
    "not known": "not known",
}


@dataclass(frozen=True, repr=False)
class MaximumCheck:
    """What ``model.maximum_check()`` found.

    Attributes
    ----------
    status : str
        - ``"proven"``: no parameter values are better than the fit's by
          more than ``gap``.
        - ``"exists"``: it is proven that some parameter values are the
          best, but not that the fit's are.
        - ``"beaten"``: ``params`` are better than the fit's, by ``by``.
        - ``"none"``: it is proven that no parameter values are the best:
          others are always better.
        - ``"not known"``: none of these, and ``why`` says what is in the
          way. It is no sign that anything is wrong with the fit.
    maximum_exists : bool or None
        Whether some parameter values are the best (``True``) or none are
        (``False``), where that is proven; else ``None``.
    gap : float or None
        With ``"proven"``, the most that any parameter values can be better
        by, in the units of ``measure``.
    by : float or None
        With ``"beaten"``, how much better ``params`` are.
    params : object
        With ``"beaten"``, the better parameters, in the order of the
        model's own; by part, a dictionary, for a model fitted in parts.
    why : str
        The argument in a sentence, or what is in its way.
    measure : str
        What the fit optimises: ``"likelihood"``, ``"partial likelihood"``,
        ``"MPS"``, ``"MSE"``, ``"MPP"``, ``"MOM"`` or ``"estimating
        equations"``.

    Examples
    --------
    >>> import surpyval as surv
    >>> check = surv.Weibull.fit([4, 7, 9, 12, 15]).maximum_check()
    >>> check.status, check.maximum_exists, check.gap <= 1e-6
    ('proven', True, True)
    """

    status: str
    maximum_exists: "bool | None"
    gap: "float | None" = None
    by: "float | None" = None
    params: Any = None
    why: str = ""
    measure: str = "likelihood"

    @classmethod
    def proven(
        cls, gap: float, why: str = "", exists: "bool | None" = True
    ) -> "MaximumCheck":
        """No parameter values are better than the fit's by more than
        ``gap``. That alone does not show that some are the best (the
        likelihood may rise by less than ``gap`` without end): give
        ``exists=None`` where the argument does not.

        Examples
        --------
        >>> from surpyval.utils.maximum_check import MaximumCheck
        >>> MaximumCheck.proven(1e-9).maximum_exists
        True
        """
        if not (math.isfinite(gap) and gap >= 0):
            raise ValueError(
                f"gap must be a finite number of at least 0; got {gap!r}. "
                "Without one nothing is proven: use exists or not_known."
            )
        return cls("proven", exists, gap=float(gap), why=why)

    @classmethod
    def exists(cls, why: str) -> "MaximumCheck":
        """Some parameter values are the best; the fit's may not be."""
        return cls("exists", True, why=why)

    @classmethod
    def beaten(
        cls,
        params: Any,
        by: float,
        why: str = "",
        exists: "bool | None" = None,
    ) -> "MaximumCheck":
        """``params`` are better than the fit's by ``by``."""
        if not by > 0:
            raise ValueError(
                f"by must be above 0, how much better params are; got {by!r}."
            )
        return cls("beaten", exists, by=float(by), params=params, why=why)

    @classmethod
    def none(cls, why: str) -> "MaximumCheck":
        """No parameter values are the best."""
        return cls("none", False, why=why)

    @classmethod
    def not_known(cls, why: str) -> "MaximumCheck":
        """Nothing is proven, because of ``why``."""
        return cls("not known", None, why=why)

    def __repr__(self) -> str:
        header = "Maximum Check"
        answer = STATUSES.get(self.status, self.status)
        if self.gap is not None:
            answer += f", within {self.gap:.3g}"
        if self.by is not None:
            answer += f", by {self.by:.6g}"
        known = {True: "yes, proven", False: "no, proven", None: "not known"}
        lines = [
            header,
            "=" * len(header),
            f"Measure          : {MEASURES.get(self.measure, self.measure)}",
            f"Answer           : {answer}",
            f"A best one exists: {known[self.maximum_exists]}",
        ]
        if self.params is not None:
            lines.append(f"Better parameters: {self.params}")
        if self.why:
            lines.append(f"Why              : {self.why}")
        return "\n".join(lines)


class Existence(NamedTuple):
    """Whether there is a best value, and the reason."""

    exists: "bool | None"
    why: str = ""


def measure_of(model: Any) -> "str | None":
    """What the fit of ``model`` optimised, one of :data:`MEASURES`;
    ``None`` where its parameters came from nothing of the kind (given
    parameters, a posterior, a formula for a curve).

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import measure_of
    >>> x = [4, 7, 9, 12, 15]
    >>> measure_of(surv.Weibull.fit(x)), measure_of(surv.CoxPH)
    ('likelihood', None)
    >>> measure_of(surv.Weibull.fit(x, how="MPS"))
    'MPS'
    >>> print(measure_of(surv.Weibull.from_params([10, 2])))
    None
    """
    state = getattr(model, "maximum", None)
    if state is None:
        return None
    own = getattr(model, "_optimises", None)
    if state != "not applicable":
        return own or "likelihood"
    for name in ("method", "how"):
        how = getattr(model, name, None)
        if isinstance(how, str) and how in MEASURES:
            return how
    return own if own == "estimating equations" else None


def _function(path: str) -> Callable[[Any], Any]:
    module, _, name = path.partition(":")
    return getattr(import_module(module), name)


def _entries(model: Any, measure: str) -> Iterator[ProofEntry]:
    names = {cls.__name__ for cls in type(model).__mro__}
    for entry in PROOFS:
        if entry.model in names and measure in entry.measures:
            yield entry


def _without_data(model: Any) -> bool:
    """Whether ``model`` was restored without the data it was fitted to."""
    return bool(getattr(model, "_read_back", False)) and (
        getattr(model, "data", None) is None
    )


def _no_highest_point(model: Any) -> bool:
    """Whether the ``"local maximum"`` of ``model`` is one because its
    likelihood has no highest point (that of an additive hazards fit always
    is), and not because a better fit is known beside it."""
    additive = getattr(model, "_is_additive", None)
    return bool(
        getattr(model, "_no_highest_point", False)
        or (additive is not None and additive())
    )


def existence(model: Any) -> Existence:
    """``model.maximum_exists``, with the reason.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import existence
    >>> existence(surv.Weibull.fit([4, 7, 9, 12, 15])).exists
    True
    """
    measure = measure_of(model)
    if measure is None:
        return Existence(None, "its parameters do not come from a fit")
    state = model.maximum
    if state == "verified":
        return Existence(True, "the fit is proven to be the maximum")
    if state == "unknown":
        return Existence(None, "what its fit reached is not known")
    if state == "local maximum" and _no_highest_point(model):
        return Existence(
            False,
            "the likelihood has no highest point: it rises without limit "
            "as the law closes on an observation",
        )
    saved = getattr(model, "_saved_existence", None)
    if saved is not None:
        return Existence(*saved)
    found = asked(model, measure)
    if found.exists and state == "no finite maximum":
        # (the conformance suite holds every registered fit to this)
        return Existence(
            None,
            "the fit found no finite maximum and a proof says that there is "
            "one, so one of them is wrong: please report it, with the data",
        )
    return found


def asked(model: Any, measure: "str | None" = None) -> Existence:
    """What the quick proofs of :data:`PROOFS` say of ``model``, whatever
    its fit says."""
    found = Existence(None, "SurPyval has no proof of it for these data")
    measure = measure_of(model) if measure is None else measure
    if measure is None or _without_data(model):
        return found
    for entry in _entries(model, measure):
        if entry.exists is None:
            continue
        answer = _function(entry.exists)(model)
        answer = Existence(
            *(answer if isinstance(answer, tuple) else (answer,))
        )
        if answer.exists is not None:
            return answer
        found = answer if answer.why else found
    return found


def maximum_check(model: Any) -> MaximumCheck:
    """``model.maximum_check()``: the slower proof.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import maximum_check
    >>> maximum_check(surv.Weibull.fit([4, 7, 9, 12, 15])).status
    'proven'
    """
    measure = measure_of(model)
    if measure is None:
        raise NotAvailable(
            f"{type(model).__name__} has no maximum to check: these "
            "parameters do not come from a fit that looks for a best "
            "value. Call maximum_check on a fitted model, such as "
            "Weibull.fit(x)."
        )
    known = existence(model)
    gap = getattr(model, "maximum_gap", None)
    if model.maximum == "verified" and gap is not None:
        answer = MaximumCheck.proven(gap, "proven when the model was fitted")
    elif known.exists is False:
        answer = MaximumCheck.none(known.why)
    else:
        answer = _agreed(_slow(model, measure), known)
    return replace(answer, measure=measure)


def _slow(model: Any, measure: str) -> MaximumCheck:
    """The first answer of the model's slow proofs that knows something."""
    checks = [e.check for e in _entries(model, measure) if e.check]
    if not checks:
        return MaximumCheck.not_known(
            "SurPyval has no slower proof for this model and measure; "
            "model.maximum says what the fit's own checks found"
        )
    if _without_data(model):
        return MaximumCheck.not_known(
            "the model was saved without the data that the proof needs: fit "
            "it again and check that"
        )
    answer = MaximumCheck.not_known("")
    for path in checks:
        answer = _function(path)(model)
        if answer.status != "not known":
            break
    return answer


def _agreed(answer: MaximumCheck, known: Existence) -> MaximumCheck:
    """``answer`` with what ``maximum_exists`` knows already."""
    if known.exists is None:
        if answer.status != "not known":
            return answer
        why = "; ".join(w for w in (known.why, answer.why) if w)
        return replace(answer, why=why)
    if answer.maximum_exists is False:
        raise RuntimeError(
            "maximum_exists says that there is a maximum, and "
            "maximum_check that there is none: one of them is wrong. "
            "Please report it, with the data."
        )
    if answer.status != "not known":
        return replace(answer, maximum_exists=True)
    why = "; ".join(w for w in (known.why, answer.why) if w)
    return MaximumCheck.exists(why)


# -- models fitted a part at a time -----------------------------------------


def _parts(model: Any) -> "dict | None":
    """The separate fits that ``model`` is made of, by name; ``None``
    where they are not kept, or were not fitted apart."""
    if getattr(model, "_joint", None) is not None:
        return None
    cox = getattr(model, "cox", None)
    if cox is not None:
        return {"cox": cox}
    models = getattr(model, "models", None)
    if not isinstance(models, dict) or not models:
        return None
    # (a part that was given, not fitted, has nothing to prove)
    fitted = {
        name: part
        for name, part in models.items()
        if measure_of(part) is not None
    }
    return fitted or None


def parts_exist(model: Any) -> Existence:
    """Whether a model fitted in parts that share no parameter has a best
    value: where each part has, and not where one has none.

    Examples
    --------
    >>> from surpyval import Exponential
    >>> from surpyval.univariate.competing_risks import (
    ...     ParametricCompetingRisks,
    ... )
    >>> from surpyval.utils.maximum_check import parts_exist
    >>> model = ParametricCompetingRisks.fit(
    ...     [1, 2, 3, 4], ["a", "b", "a", "b"], dist=Exponential
    ... )
    >>> parts_exist(model).exists
    True
    """
    parts = _parts(model)
    if parts is None:
        return Existence(None)
    answers = {name: existence(part) for name, part in parts.items()}
    for name, answer in answers.items():
        if answer.exists is False:
            return Existence(False, f"of {name!r}: {answer.why}")
    if all(answer.exists for answer in answers.values()):
        return Existence(True, "each part that is fitted apart has one")
    unknown = [repr(k) for k, a in answers.items() if a.exists is None]
    return Existence(None, f"not known of {', '.join(unknown)}")


def check_parts(model: Any) -> MaximumCheck:
    """The slower proof of a model fitted in parts that share no
    parameter: that of each part, and the sum of what they can be short
    by."""
    parts = _parts(model)
    if parts is None:
        return MaximumCheck.not_known(
            "its parts were fitted together, or are not kept on the model"
        )
    checks = {name: maximum_check(part) for name, part in parts.items()}

    def named(status: str) -> str:
        return "; ".join(
            f"{name!r}: {check.why or STATUSES[status]}"
            for name, check in checks.items()
            if check.status == status
        )

    found = {check.status for check in checks.values()}
    exist = [check.maximum_exists for check in checks.values()]
    every = True if all(exist) else None
    if "none" in found:
        return MaximumCheck.none(named("none"))
    if "beaten" in found:
        better = {k: c for k, c in checks.items() if c.status == "beaten"}
        return MaximumCheck.beaten(
            {name: check.params for name, check in better.items()},
            sum(float(check.by or 0.0) for check in better.values()),
            named("beaten"),
            exists=every,
        )
    if found == {"proven"}:
        return MaximumCheck.proven(
            sum(float(check.gap or 0.0) for check in checks.values()),
            "each part is proven, and what they can be short by adds up",
            exists=every,
        )
    if every:
        return MaximumCheck.exists(named("exists"))
    return MaximumCheck.not_known(named("not known") or named("exists"))


# -- saving and loading ------------------------------------------------------


def existence_entry(model: Any) -> dict:
    """What a model's ``to_dict`` writes: ``{"maximum_exists": bool}``,
    with ``"maximum_exists_why"``, where that is known and ``maximum`` does
    not say it already (``"verified"``); else nothing. An older reader
    ignores both.

    Examples
    --------
    >>> import surpyval as surv
    >>> from surpyval.utils.maximum_check import existence_entry
    >>> existence_entry(surv.Weibull.fit([4, 7, 9, 12, 15]))
    {}
    """
    if getattr(model, "maximum", "verified") == "verified":
        return {}
    known = existence(model)
    if known.exists is None:
        return {}
    return {"maximum_exists": known.exists, "maximum_exists_why": known.why}


def restore_existence(model: Any, model_dict: dict) -> None:
    """Set on a restored ``model`` what :func:`existence_entry` wrote, and
    that it was restored (its data are most often not with it)."""
    exists = model_dict.get("maximum_exists")
    if exists is not None and not isinstance(exists, bool):
        raise ValueError(
            "The serialised 'maximum_exists' must be true or false; got "
            f"{exists!r}."
        )
    try:
        model._read_back = True
        if exists is not None:
            why = str(model_dict.get("maximum_exists_why", ""))
            model._saved_existence = (exists, why)
    except AttributeError:
        pass
