# What went into the package, and what was found on the way

The box method of `normal.md` and `laws.md` is in the package as
`surpyval/univariate/parametric/fitters/windowed_proof.py`, in ordinary numbers,
vectorised, with what rounding can hide added to every ceiling. The programs in
ball arithmetic here are its independent check (`compare_with_package.py`): on
460 samples both gave the same answer on each.

## Late entry alone: can there be two peaks?

Failures and running units, `tl` only.

| Family | |
|---|---|
| Weibull, Gumbel, Gompertz | concave: one |
| Normal, LogNormal | one (`one_peak.py`) |
| Logistic, LogLogistic | **two**: failures at 2, 9 and 10 (20 of them) watched from 0, 8 and 8. Peaks at -29.8649 (mu 9.915, sigma 0.420) and -36.5454 (1.407, 1.898) |
| GumbelLEV | a zero slope need not be a peak, see below |

`saddle_lp.py` asks which data can have a zero slope where the log-likelihood does
not curve down along some direction. A slope and a second derivative are sums over
the units, so for one direction this is a linear programme over the kinds of unit
(where it entered, where it failed or was last seen, on the scale of `z`). For the
Normal it finds none, as the one-peak theorem says. For the Logistic it finds
failures only. For the GumbelLEV it finds one failure and two kinds of running
units, and such data do have a peak and, beyond a saddle, a second rise towards
the exponential law: failures at 0.09 (7 units) from 0, units running at 0.05 (14)
from 0.03 and one running at 1 from 0.6. So "the slope is zero, hence the maximum" cannot be a proof
for these three families, and there is no cheap one of that kind to look for. (Two
finite peaks of a GumbelLEV were not found in 6,132 random samples.)

## Samples

`samples.py`, numbers from 200,000 on, not looked at before. The package's fit, then
the proof.

| | ordinary | odd | small |
|---|---|---|---|
| fits with a maximum | 751 | 804 | 492 |
| proven | 749 | 803 | 490 |
| the proof found a higher member | 2 | 1 | 2 |
| not finished | 0 | 0 | 0 |
| seconds, median and 99%: the fit | 0.029, 0.067 | 0.032, 0.071 | 0.032, 0.074 |
| the proof | 0.055, 0.291 | 0.033, 0.073 | 0.034, 0.072 |

Of the five, four had stopped 1e-6 to 3e-5 short of the top on a nearly level
stretch, with a parameter up to 14% off (now finished by Newton steps), and one is
a lower peak, by 0.011 (`small` 200555).

## No maximum

Every sample of `ordinary` whose fit is below its limit law is proven to have none:
the limit is a power law there. Of `odd` and `small` those with a power law too, and
nearly all with a flat one. What is left is a flat law whose slope is 0 (section 5 of
`normal.md`) and part of the ranges that touch at one age (section 6), about one
sample in eighty. The rest of those are refused by comparing windows ("one window
for all that touch").

## Gompertz

With a rising hazard it is a Gumbel with windows from 0. With a falling one it has a
chart of its own (`windowed_gompertz.py`). It has a limit that the Gumbel has not:
units running in windows without an end nearly never fail, the others all in windows
that end.
