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

Functions: `log exp log1p expm1 power log1mexp softplus logaddexp log_expit
log_ndtr log_ndtr_between gammaln log1p_ratio exp_ratio`; `+ - * /`,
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
