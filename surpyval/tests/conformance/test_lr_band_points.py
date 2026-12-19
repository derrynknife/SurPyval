"""A likelihood-ratio band is the same asked at many points at once as
asked one point at a time (principle 4, and the rule that a bound does
not depend on what was asked before it).

Each point of a band is the extreme of its function over the same
likelihood-ratio region, so asking for the whole query in one call must
give what each point gives alone, each on a fresh fit. A likelihood that
keeps state between evaluations (warm starts of an inner optimisation)
broke this: a joint model's warm-start modes, run off at a point a band's
checks probed far outside the region, left its likelihood infinite
everywhere, and the band's later points collapsed onto the estimate
(``WeibullJointPH`` at ``x = 600`` gave ``[0.41422, 0.41422]`` in a
six-point band, ``[0.25154, 0.59450]`` alone; the review of #1895).

Every case's every function bound with ``method='lr'`` (swept, or
offered and swept on another case of the family), two-sided at 0.05, on
its first ``on=`` function: the whole query in one call, and its last two
points each alone on a fresh fit. Slow, so in the full suite only.
"""

import warnings
from dataclasses import replace

import numpy as np
import pytest

from surpyval.tests.conformance import test_options as to
from surpyval.tests.conformance.registry import CASES
from surpyval.tests.conformance.registry_bound_methods import also_offered
from surpyval.tests.conformance.registry_families import (
    skip_without_finite_maximum,
)


def _lr_function_bounds():
    params = []
    for case in CASES:
        for spec in case.bounds:
            if spec.kind != "function" or spec.nightly:
                continue
            method = spec.kwargs.get("method")
            if method is None and "lr" in also_offered(case, spec.method):
                # (offered, and swept on a representative of the family
                # only: a joint model's ``cb``)
                spec = replace(
                    spec,
                    kwargs={**spec.kwargs, "method": "lr"},
                    label=f"{spec.method}[lr]",
                )
            elif method != "lr":
                continue
            x = to._query(case, spec)
            if np.size(x) < 2:
                continue
            params.append(
                pytest.param(
                    case,
                    spec,
                    id=f"{case.name}-{spec.name}",
                    marks=[pytest.mark.slow],
                )
            )
    return params


def _fresh(case):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return case.fit(case.data())


def _band(case, spec, model, fname, event, k=None):
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        return np.asarray(
            to._call(case, spec, model, "two-sided", 0.05, fname, event, k),
            float,
        )


@pytest.mark.parametrize("case, spec", _lr_function_bounds())
def test_a_band_is_its_points_asked_one_at_a_time(case, spec):
    skip_without_finite_maximum(case)
    fname = spec.on[0] if spec.on else None
    event = case.events[0] if spec.per_cause else None
    x = to._query(case, spec)
    together = _band(case, spec, _fresh(case), fname, event)
    together = together.reshape(np.size(x), -1)
    # (the last two points alone: a band's later points are the ones a
    # likelihood left broken by its earlier points' searches reads wrong,
    # and two keep the cost near one band's)
    for k in range(max(np.size(x) - 2, 0), np.size(x)):
        alone = _band(case, spec, _fresh(case), fname, event, k).ravel()
        np.testing.assert_allclose(
            together[k],
            alone,
            rtol=1e-6,
            atol=1e-12,
            equal_nan=True,
            err_msg=(
                f"{case.name} {spec.name} at point {k} of {np.size(x)}: "
                "the band asked at every point differs from the point "
                "asked alone"
            ),
        )
