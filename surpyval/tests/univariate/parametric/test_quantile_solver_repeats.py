"""The solver of a GeneralizedF's quantile (``solve_log_tails``) where
rounding keeps its steps from settling: close to the family's limit as P
runs to infinity they go round a few numbers an ulp or two apart, each step
just too large to stop at, and all 60 were taken, 0.1 s a quantile. It now
stops where a number comes round again, with the answer that the 60th step
has, to the last bit."""

import numpy as np
import pytest

from surpyval import GeneralizedF
from surpyval.univariate.parametric.distributions import _quantile


def _calls(monkeypatch, *names):
    """The number of calls of the GeneralizedF's functions from here on."""
    asked = dict.fromkeys(names, 0)
    for name in names:
        function = getattr(type(GeneralizedF), name)

        def counted(self, *args, name=name, function=function):
            asked[name] += 1
            return function(self, *args)

        monkeypatch.setattr(type(GeneralizedF), name, counted)
    return asked


def _every_step(monkeypatch, ask):
    """What ``ask`` gives with no repeat looked for: every step taken."""
    with monkeypatch.context() as patched:
        patched.setattr(_quantile, "_MOST_FOLLOWED", -1)
        return ask()


@pytest.mark.parametrize("ratio", [0.5, 2.0, 1e3, 1e14])
@pytest.mark.parametrize("step", [0.1, 1e-3, 1e-6, 1e-9])
def test_the_answer_is_the_last_steps(monkeypatch, ratio, step):
    params = GeneralizedF._ridge_params(2.0, 0.8, 0.8 * ratio, step)
    several = np.array([1e-100, 0.1, 0.5, 0.8, np.nan, 1.0])
    for p in (*several, several, several[:3], several[2:4]):
        for f in (GeneralizedF.qf, GeneralizedF.isf):
            np.testing.assert_array_equal(
                f(p, *params), _every_step(monkeypatch, lambda: f(p, *params))
            )


def test_a_quantile_near_the_limit_takes_a_few_steps(monkeypatch):
    # and asks for the one tail it uses: 61 of each before
    params = GeneralizedF._ridge_params(2.0, 0.8, 1.6, 1e-3)
    asked = _calls(monkeypatch, "log_ff", "log_sf")
    value = GeneralizedF.qf(0.1, *params)
    assert asked["log_ff"] < 15 and asked["log_sf"] == 0
    assert GeneralizedF.ff(value, *params) == pytest.approx(0.1, rel=1e-13)
