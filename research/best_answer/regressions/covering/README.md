# Truncated regressions: a cover of every parameter value

The argument is in the docstrings of `surpyval/utils/covering_proof.py` (the
cells, the ellipsoid next to the fit, no maximum) and
`surpyval/utils/covering_laws.py` (the coordinates and the planes of each
law). `surpyval/univariate/regression/_covering.py` reads a fitted model into
them. This is what was checked, what was found and what is open.

## Scripts

| script | what it checks |
| --- | --- |
| `check_ceilings.py` | every row's planes against its value at random points of random cells; value against 400 digits; slopes; the bound on the second derivative |
| `check_slopes.py` | the ranges of the slopes over a cell against the slopes in it |
| `check_cover.py` | what the cover says against a separate search from many places |
| `check_fits.py` | public fits with every sort of row and window |
| `check_zeros.py` | zero-inflated and distributional fits with late entry |
| `find_peaks.py` | two peaks in the families the cover does not take |

Seeds were fixed before the first run and none was changed. No plane was found
below its row, and no cover below a separate search's best.

## What the public fits gave

One covariate and 12 units, two covariates and 20, seeds from 1000, every sort
of row (failures, running, found failed, ranges) and window:

| family | covariates | fits | fit proven | higher peak | no maximum | open |
| --- | --- | --- | --- | --- | --- | --- |
| WeibullPH | 1 | 60 | 60 | | | |
| WeibullAFT | 1 | 60 | 60 | | | |
| LogisticPO | 1 | 60 | 55 | 2 | 3 | |
| LogNormalAFT | 1 | 60 | 59 | | | 1, not the fit |
| WeibullPH | 2 | 15 | 15 | | | |
| LogisticPO | 2 | 15 | 13 | | | 2 |
| LogNormalAFT | 2 | 15 | 13 | | | 2 |

Time in seconds, on a machine that ran other work as well:

| family | covariates | fit, median | cover, median | 90% | longest |
| --- | --- | --- | --- | --- | --- |
| WeibullPH | 1 | 0.6 | 0.4 | 0.7 | 1.3 |
| WeibullAFT | 1 | 0.2 | 0.5 | 1.0 | 2.0 |
| LogisticPO | 1 | 0.5 | 0.25 | 0.75 | 25 |
| LogNormalAFT | 1 | 0.2 | 0.7 | 1.6 | 156 |
| WeibullPH | 2 | 0.8 | 4.7 | 11 | 17 |
| LogisticPO | 2 | 0.8 | 14 | 31 | 33 |
| LogNormalAFT | 2 | 0.2 | about 12 | | 237 |

So none is under a fifth of a fit: this is for a check on request.

`check_zeros.py 100 140`, 16 units, 40 samples a law: every one that was fitted
is proven. The zero-inflated Weibull, Exponential, LogLogistic and LogNormal: 33
fits each (5 samples have no maximum in the share and are refused, 2 no rows for
it). The distributional Weibull, Exponential, Gumbel, Logistic and Normal: 40
each. (LogLogistic and LogNormal, 40 each, before the last changes.)

## Where the fit is not the best answer

- LogisticPO, 12 units, seeds 1047 and 1058: another peak is 0.753 and 0.240
  higher.
- LogNormalAFT, 12 units, seed 1008: the log-likelihood is 0.22 higher at a
  spread 27 times as large (60 digits agree), and 0.2496 further out. The fit
  is the top of a lower hill. That there is no maximum is not proven: the
  highest value is come near to where `b` goes to 0 *and* the predictor of a
  unit found failed goes to 0 with it, along a curve, and the slope in `b` has
  no one sign on the cells there.
- WeibullPO, 8 units, late entry only (`find_peaks.py WeibullPO 0`, seed 44):
  the fit has a negative log-likelihood of 12.3841 at
  (11.321, 1.651, 2.204), and 12.2605 is at (5.332, 1.160, 5.392).

## Faults found by looking at what stayed open

- A unit found failed in a range that starts as it enters: the tangent to the
  hazard was taken at another place than the point, as for a unit that had run
  through a large one, so its ceiling did not come down with the cell. It was a
  ceiling all the same. One fit went from 270,000 cells without an answer to
  about 70 with one.
- A failure whose hazard grows along one direction of a cell and falls along
  another: only the tangent where the hazard is 1 is level along both, and it
  was not tried. Two Weibull fits stalled on it.
- A long thin cell was cut at its longest edge too seldom (one cut in 10, now
  one in 5). A Gumbel stalled on it.
- Next to a spread without end the best plane of a cell takes more than the 12
  Newton steps it was given. With 20 a LogNormal went from 48,000 cells without
  an answer to 654.

## WeibullPO

*Its answer depends on the covariate's origin because the model does.* The
baseline is a Weibull at `Z = 0`, and a Weibull with its odds multiplied by a
constant is not a Weibull. So with 20 added to the covariate it is another
family, with another maximum, higher or lower: on 12 random samples of 30 units
12 searches from other places found nothing above either fit. With
`center=True` the two agree. (LogisticPO's do not depend on it.) On 60 samples
of 10 or 30 units no fit depended on the units of the ages or the covariate.

*It can have two peaks* (above), so no coordinates make it concave.

*What a cover needs.* Let `H = e^{a + b v}/b` be the baseline's hazard up to
`v`, `eta` minus the covariates' effect, and
`W(v) = log(1 + (e^{-eta} - 1) e^{-H(v)})`. Then the odds model's
log-likelihood of a row is that of the Weibull without covariates plus

    W(l) - W(s) + W(r) - W(e)

(`e = s` for a failure, `W = 0` at infinity, `-eta` before the start). `W` is
between 0 and `-eta`. The first part has its planes already. On a bounded cell
`W` has a bounded second derivative, so planes for it exist. What is missing is
a plane for cells that go on for ever with `eta` to minus infinity and `H` to
infinity: along the curve `H = -eta` a failure's log-likelihood grows as
`log(-eta)`, though it falls along every straight line there.

## Others that are open

- *NormalAFT*: `z = x e^{c'Z}/sigma - mu/sigma`: the ages are multiplied by the
  covariates' effect and moved by `mu`, so `z` is not linear in any coordinates
  that every row shares. (With covariates that name groups it is, with one
  spread a group; each of the laws here has one.) No two peaks turned up in 120
  samples of 8 or 12 units.
- *Mixture cure with late entry*: with `v` linear as in `_concave.py`, a unit
  that entered at `l` adds `-log(1 - I(l))`, `I` the integral of `e^v` up to
  `l`: convex, where the rest is concave. So a cover would do for an
  Exponential, Gamma or LogNormal whose covariates name groups; it needs the
  edge where every unit is susceptible, which is curved in these coordinates.
  For a Weibull `v` is concave, not linear, and `I` is neither.
- *Promotion time with late entry*: concave, and proven at the fit, for an
  Exponential, Gamma and LogNormal. For a Weibull `-theta (F(s) - F(l))` is
  the integral of a log-concave function, which is neither concave nor convex.
  No two peaks turned up in either cure model, in 28 to 41 samples a law.
- *Zero-inflated* where a row does not say whether its unit failed at 0 (left
  censored, or right truncated without late entry).
- More than three covariates, held parameters, weights.
- No maximum with two covariates or more: the region far out is settled for one
  column only (`_positive`).
