# Gamma, Beta, Gompertz and InverseGaussian with censored rows

Working notes, not part of the package. The short arguments are in the
docstrings of `gamma_proof.py`, `beta_proof.py`, `gompertz_proof.py` and
`inverse_gaussian_proof.py` (`surpyval/univariate/parametric/fitters`). Here are
the longer one (`inverse_gaussian.md`), a result that was only computed, and
what is open.

## The one idea

Three of the four have coordinates in which each row's log-likelihood is a
concave function plus a *known convex function of one number*. The highest
value over the other parameters is then, but for the known function, concave in
that number, and its values at a few dozen points bound it everywhere.

| Family | Coordinates | Known part of a censored row |
|---|---|---|
| Gamma | `k`, `k log(mean)` | `(k - 1) log k - log Gamma(k)` (an exact failure: `k log k - log Gamma(k)`, concave) |
| Gompertz | shape `s`, log rate | `g(s (b - a))`, `g(u) = log((e^u - 1) / u)`, for a range `(a, b]`; none for a running unit |
| InverseGaussian | `v = sqrt(lam) / mu`, `h = sqrt(lam)` | `(v + h)^2 / 4` for a range; none for a running unit |

The Beta has no such single number that could be proven. It is covered by
triangles in its two natural parameters.

## Computed, not proven

`one_peak.py`: **the Gamma seems to have one peak on any censoring.** At a
stationary point the rows' slopes cancel. So if for a shape `k` and a direction
`d` there are multipliers with

    d' H_row d <= lam_1 (d L_row / d k) + lam_2 (d L_row / d theta)

for every possible row, no data have a stationary point there at which the
log-likelihood curves up along `d`. Whether there are is a linear programme
(its dual looks for the data). At ten shapes from 0.02 to 1000, 31 directions
and several hundred rows of each kind the optimum was 0 to 5e-8. It is 0 for a
unit found failed and one running at the same age, as it has to be: their
likelihood is level along a curve. A proof would have to be as sharp as that.
Nothing in the package relies on it.

For the **Gompertz** the same is false: `test_not_proven.py` has data with two
peaks. For the **Beta** and the **InverseGaussian** it was not tried.

`beta_ends.py`: for the Beta, with `Cov` that of `(log x, log(1 - x))`,

    Cov given x < c   <=  Cov + diag(1/a^2, 0)
    Cov given x > c   <=  Cov + diag(0, 1/b^2)
    Cov given a range <=  Cov + diag(1/a^2, 1/b^2)

at 49 pairs of shapes from 0.05 to 1000. If proven, a Beta with running units
alone would need a ceiling over the one number `b`, not over triangles.

## Open

- *Windows.* A window's chance divides the likelihood. In the natural
  parameters of a Gamma or a Beta, minus the log of it is concave, so the
  triangles of the Beta's proof would do for both; they need the slope of an
  incomplete gamma or beta in its shape. The Gompertz has late entry, but not
  windows that end.
- *A Beta without two different exact failures* (inspections, intervals only).
  The cover needs a bounded region. On the cone beyond an edge of a polygon each
  range is bounded by a linear function (the largest exponent in the range),
  which should give one; next to `a = 0` or `b = 0` it needs more.
- *A Beta with a shape held below 1*, a *Gompertz with its rate held*, an
  *InverseGaussian with its mean held*: not concave as far as is known, and one
  number, so easy by the same ceilings.
- *A limited share with left censored or interval rows.* A running unit adds
  `log(1 - p F(c))`, which mixes the share with the law.
- *Regressions of a Gamma with the rate held* beside few failures, and
  weighted `ZeroInflated` fits with few failures.
- *The Gompertz's own likelihood of a late, short interval* at a shape near -31
  in units of the last age (the hazard has all but gone by then) is a difference
  of two chances, off by about 4e-6 in two samples. Every family takes that
  difference in one shared place (`_window_log_probs`), so it was left alone.
  The proof works the interval out from the hazard in it, and has its digits.
- *Data above the work allowed at a fit*: `gap(data, params)` of each module.
