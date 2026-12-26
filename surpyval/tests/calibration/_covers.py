"""What a calibration study says it covers.

Each study declares, beside its ``MODULES``, the bounds whose coverage it
checks::

    COVERS = (
        covers("test_wald_coverage", "RelativeSurvival", "cb:sf", "wald"),
    )

or, where it checks no bound of the conformance registry, why::

    COVERS = no_registered_bound("the size of a test")

A bound is named as the registry (``surpyval/tests/conformance``) names
it: the case, the bound method and, after a colon, the function it bounds
(``cb:sf``; a method of one number, such as ``param_cb``, has none), and
the ``method=`` of the bound. ``"credible"`` is a Bayesian fit's, and
``"default"`` a bound method that takes no ``method=``.

What a declaration claims: the study draws data from a known truth, fits
the case's model as the case does (the same class with the same options;
other data) and counts how often the interval that this method returns
holds the truth. For a credible interval, counting the truth's rank among
the posterior's draws is the same count, as the interval's ends are the
draws' points. A study of standard errors, of a bias or of an interval
the study forms itself, where the model has no such method, claims
nothing.

``scripts/coverage_map.py`` reads the declarations and
``surpyval/tests/test_coverage_map.py`` checks them.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Covers:
    """One test's declaration; see :func:`covers`."""

    test: str
    cases: tuple[str, ...]
    bounds: tuple[tuple[str, str | None], ...]
    method: str
    part: str = ""

    def keys(self) -> list[tuple[str, str, str | None, str]]:
        """The bounds covered: (case, bound method, function, method)."""
        return [
            (case, function, target, self.method)
            for case in self.cases
            for function, target in self.bounds
        ]


def _tuple(value: str | tuple[str, ...]) -> tuple[str, ...]:
    return (value,) if isinstance(value, str) else tuple(value)


def covers(
    test: str,
    cases: str | tuple[str, ...],
    bounds: str | tuple[str, ...],
    method: str,
    part: str = "",
) -> Covers:
    """``test`` (its name, with its parameter in brackets where that says
    which) checks the coverage of ``bounds`` of the registry's ``cases``
    by ``method``. ``part`` says what is checked where that is not the
    whole of it: some of the parameters, or a setting the case does not
    have."""
    pairs = []
    for bound in _tuple(bounds):
        function, _, target = bound.partition(":")
        pairs.append((function, target or None))
    return Covers(test, _tuple(cases), tuple(pairs), method, part)


def no_registered_bound(why: str) -> tuple[Covers, ...]:
    """The declaration of a study that checks no bound of the registry:
    empty, with the reason beside it."""
    if not why.strip():
        raise ValueError("say what the study checks instead")
    return ()


def declared_studies() -> (
    dict[tuple[str, str, str | None, str], list[tuple[str, Covers]]]
):
    """Every bound a study declares, with the studies that cover it:
    ``(case, bound method, function, method)`` to ``(module, Covers)``,
    in the order of the modules' names. (Of the calibration-marked tests
    in other folders, only ``test_joint_ph``'s counts an interval's
    coverage, and that interval is its own: the estimate give or take
    1.96 standard errors, on no log scale.)"""
    from importlib import import_module
    from pathlib import Path

    out: dict = {}
    for path in sorted(Path(__file__).parent.glob("test_*.py")):
        module = import_module(f"{__package__}.{path.stem}")
        if not hasattr(module, "COVERS"):
            raise ValueError(
                f"{path.name} does not say which bounds it covers: declare "
                "COVERS (surpyval/tests/calibration/_covers.py)"
            )
        for study in module.COVERS:
            for key in study.keys():
                out.setdefault(key, []).append((path.stem, study))
    return out
