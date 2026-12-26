# A prover for a likelihood with no structure

Working notes, in commits of their own. The code is
`surpyval/utils/enclosures.py` (arithmetic on ranges, with derivatives) and
`surpyval/utils/box_proof.py` (the proof). The written argument is in the
docstring of `box_proof.py`.

## How to use it

Write the log-likelihood once, as a function of a list of parameters, with the
functions of `enclosures` in place of numpy's. Data are plain arrays (taken as
exact), one entry a row. Return the rows' terms, or a list of such (one for
each kind of row, or a term that has the parameters alone and counts once).

    import numpy as np
    from surpyval.utils import box_proof, enclosures as en

    lx = en.log(en.constant(x))            # a range that holds each log x

    def terms(p):                          # p = (log alpha, log beta)
        gap = lx - p[0]
        z = gap * en.exp(p[1])
        return (p[1] - p[0] + z - gap) - en.exp(z)

    at = box_proof.climb(terms, start)     # Newton's method; no part of a proof

    box_proof.local_maximum(terms, at)     # Peak or None: "a maximum within
                                           #  .within of `at`"
    box_proof.prove_maximum(terms, at, lo, hi, outside)
        # .status "proven" / "higher" (.point is better) / "unfinished"
        # .gap, .exists (there is a maximum), .only_one

`lo, hi` is the region searched. `outside` is the number that the model proves,
by its own argument, to be at least as high as the log-likelihood anywhere else;
`-np.inf` if the region is everything. With `outside=np.inf` nothing is proven.
`lower, upper` are the ends of the parameter space where a value on the end is
allowed (a frailty variance of 0): a fit on one is handled.

`nowhere_above(terms, lo, hi, level)` is the search alone. It serves for the
tails too: another formula, in other coordinates (`1 / q` in place of `q`), or
one that is only a ceiling of the likelihood, against the same level.

Functions: `log exp log1p expm1 power log1mexp softplus logaddexp log_sum_exp
log_expit log_ndtr log_ndtr_between gammaln log1p_ratio exp_ratio`, and in
`enclosures_special.py` `log_gammainc log_gammaincc log_betainc`; `+ - * /`,
`.square()`, `.inverse()`, `.sum()` over the rows and `.groups(starts)` over
runs of rows (both keep an axis, so that they mix with rows again).
A function of one's own: `jet.chain(f, slope, bend)`, each from an `Iv` to an
`Iv`. `monotone(f, x, rises)` makes one from its values at single points.
Two formulas for the same thing: `intersect(a, b)`.

## What makes it fast

- **Fewer parameters.** One that can be maximised out in closed form (a scale)
  should be: each parameter left costs a factor of 5 to 50.
- **Each parameter once.** Ranges do not know that two terms move together:
  `x * (a - b)` is better than `x * a - x * b`.
- **Coordinates that are not correlated**, on a scale where the peak is about as
  wide one way as the other: logs of positive parameters, the log of the
  characteristic life.
- **Divide the ages** by a typical one first.
- **`log_sum_exp(z)`, not `log(exp(z).sum())`**: its second derivatives were 20
  to 1,000 times closer in the Kijima case, and the search took a fifth of the
  boxes.
- **Cancel by hand** what cancels: a range does not know that `beta sum(log x)`
  and `N log(sum x^beta)` nearly do. Measure logs from their own mean.
- **A chart for each end.** Where a parameter runs off, `1 / q` or `log q`, in
  a form that is smooth to the end, keeps the boxes few.
- **A singular end** (`x^beta` at 0, `w log w`) gives derivatives with no bound:
  only the ranges of the values clear those boxes, which is slow. Bound that
  strip by a smooth ceiling instead (`cases.py`, `loose`).

## What a "proven" rests on

- The argument in `box_proof.py`, and the model's own for the outside.
- The processor's `+ - * /`, rounded to the nearest.
- numpy's `exp expm1 log log1p` within 8 units in the last place. Not proven
  here. The tests compare them with mpmath at a few hundred points.
- The data as the exact numbers they are in memory, and the formula being the
  model's own likelihood. That is not checked by the proof: compare the two at
  a few points.

A likelihood whose rounding at the fit is itself more than 1e-6 cannot be proven
to 1e-6. The allowance is about 1e-16 times the sum of the terms' sizes times the
number of operations in one, so that is far beyond a million rows.

## Times

One core, seconds, one sample a size (`times.py`). The fit's time is SurPyval's.

| Case | parameters searched | rows | fit | proof | boxes |
|---|---|---|---|---|---|
| Goel-Okumoto | 1 | 30 / 3,000 / 30,000 | 0.02 / 0.01 / 0.06 | 0.08 / 0.12 / 0.11 | 6 to 16 |
| Kijima I | 2 | 60 / 300 / 1,500 | 0.07 / 0.09 / 0.18 | 1.7 / 6.7 / 39 | 1,700 to 4,500 |
| Gamma frailty | 3 | 100 / 300 / 1,000 | 0.05 | 5.3 / 14 / 46 | 23,000 to 26,000 |
| Offset, local | 3 | 300 / 3,000 / 30,000 | 0.04 / 0.06 / 0.16 | 0.01 / 0.04 / 0.5 | - |
| Two Weibulls, local | 5 | 300 / 3,000 / 30,000 | 0.2 / 0.3 / 1.0 | 0.04 / 0.13 / 1.8 | - |

An easy function in 1 to 5 parameters (three normal bumps, 20 rows, over a
region 8 wide) takes 10, 214, 1,310, 12,552 and 100,508 boxes, and 0.03, 0.1, 0.2,
0.5 and 3.3 seconds. A real likelihood in three takes ten to twenty times as many
as that.

**Where it stops being practical.** The time grows with the rows, the boxes
hardly do. From the times above, on request:

- one parameter: any number of rows;
- two: about two thousand rows in a minute;
- three: about a thousand rows in a minute;
- four with a whole parameter space: not tried on a real model. Ten times the boxes
  or more; expect hundreds of rows in minutes, if the model is well written;
- five and more: the local proof alone.

A flat likelihood (few failures, a limit law almost as good) costs far more than
these, and one closer than about 0.1 to a limit law may not finish.

The local proof is under a fifth of the fit's time only to some hundreds of rows;
the whole proof is so for none of these.
