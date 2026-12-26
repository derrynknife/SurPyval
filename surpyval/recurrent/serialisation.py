from typing import Any

"""Shared helpers for serialising fitted recurrent-event models.

The recurrence intensity models (``HPP``, ``CrowAMSAA``, ``Duane``,
``CoxLewis`` and the software reliability growth models) are stateless
singletons whose maths is fully determined by
their identity, so a fitted model only needs to store its intensity model's
name alongside the fitted parameters. The display ``name`` of an intensity
model does not match its module attribute name, so reconstruction goes through
an explicit name map here.
"""


def saved_dist(dist: Any) -> Any:
    """What a saved model holds of its intensity model ``dist``: its name,
    or for one with settings of its own (``SplineNHPP``'s knots) a dict of
    them, which :func:`intensity_dist_by_name` reads. A subclass of the
    user's that changes the law is saved under the name of its class, so
    that it is not read back as the model it is built on (#2360)."""
    if getattr(dist, "name", None) == "Spline NHPP":
        return dist.to_spec()
    from surpyval.recurrent.parametric.counting_process import law_name

    return law_name(dist)


def intensity_dist_by_name(name: Any) -> Any:
    """
    Resolve a recurrence intensity model from its display ``name`` (or what
    :func:`saved_dist` wrote of one with settings).

    Restricted to the known intensity models so an untrusted dict cannot
    resolve an arbitrary attribute.
    """
    import surpyval.recurrent as recurrent

    if isinstance(name, dict):
        if name.get("kind") != "SplineNHPP":
            raise ValueError(
                f"Unknown recurrence intensity model {name.get('kind')!r}; "
                "expected 'SplineNHPP'"
            )
        return recurrent.SplineNHPP(name["knots"])
    mapping = {
        "Homogeneous Poisson Process": recurrent.HPP,
        "Crow-AMSAA": recurrent.CrowAMSAA,
        "Duane": recurrent.Duane,
        "Cox-Lewis": recurrent.CoxLewis,
        "Goel-Okumoto": recurrent.GoelOkumoto,
        "Yamada delayed S-shaped": recurrent.YamadaDelayedS,
        "Inflection S-shaped": recurrent.InflectionS,
        "Musa-Okumoto": recurrent.MusaOkumoto,
        "Rayleigh defects": recurrent.RayleighDefects,
    }
    if name not in mapping:
        raise ValueError(
            "Unknown recurrence intensity model '{}'; expected one of "
            "{}".format(name, sorted(mapping))
        )
    return mapping[name]
