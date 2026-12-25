# Regressions whose covariates act on the life alone

Accelerated failure time (AFT) regressions of a LogLogistic and of a Gamma, and `Distributional`
regressions whose covariates act on one parameter, the one that sets the life. In which coordinates is the
log-likelihood concave, so that a fit can be proven to be its highest point?

**Status.** Read by a second reader, who derived every line of sections 1 to 4 again and tested whole data sets
with code of their own, in 60 digits: right as written, with one addition on parameters held at a value under
late entry and one on groups (marked *reader*).

## Setting

Row `i` stands for `n_i > 0` units and is exact (`o`), still running (`r`), found failed from new (`l`) or
failed in `(a_i, b_i]` (`i`), with no window of observation unless one is named. `X` has a constant and the
covariates; no column is a mix of the others on the rows used. "Concave" is meant on the open set of
parameters, in the coordinates named; the map to them is one to one and smooth, so a highest point in one
is one in the other. The proof of a fit (ceiling by tangent planes) needs only this and a point where the
curvature is below 0 in every direction. It says nothing where there is no maximum.

Only a proof is claimed, never that every data set has a maximum. The ways out of these models (covariates
that separate the units, or that reproduce every failure age) are known and refused before the search.

## 1. LogLogistic: any covariates, any censoring, no window

The life of unit `i` is `alpha exp(-x_i'g)` (or with `+`), the shape `beta`. With `y` the log age,

    z = beta y - beta log(alpha) + beta x_i'g = b y + a + x_i'h,
    b = beta > 0,   a = -beta log(alpha),   h = beta g,

which is linear in `(a, b, h)`; the way back is `beta = b`, `alpha = exp(-a/b)`, `g = h/b`. `G(z) = 1/(1 + e^-z)`.

- `o`: `log b + z - 2 log(1 + e^z) - y`. Concave: `log b` and minus a log-sum-exp.
- `r`: `-log(1 + e^z)`. `l`: `-log(1 + e^-z)`. Concave.
- `i`: `log(G(z_b) - G(z_a))`. The logistic density is log-concave, so by Prekopa's theorem the log of its
  probability of `(u, v)` is concave in `(u, v)` together, on `u < v`; `z_a < z_b` as `b > 0`. Both are linear.

So the sum is concave. *Not covered:* late entry adds `+log(1 + e^z)` at the entry age, which is convex.
*Held at a value:* `alpha` (`a + b log(alpha) = 0`), `beta`, a coefficient (`h_j = v b`): each a linear equation, so
the rest stays concave.

## 2. Gamma: any covariates, exact failures, no window

Shape `alpha`, rate `r_i = r exp(x_i'g)` (either sign). Write `r_i = alpha exp(s_i)`, so
`s_i = log(r/alpha) + x_i'g`, and take the coordinates `alpha`, `u_0 = alpha log(r/alpha)`, `h = alpha g`. Then
`u_i = alpha s_i = u_0 + x_i'h` is linear in them, and an exact failure adds

    alpha log(r_i) - log Gamma(alpha) + (alpha - 1) log x - r_i x
      = k(alpha) + alpha q_i(u_i / alpha) - log x,
    k(alpha) = alpha log(alpha) - log Gamma(alpha),   q_i(s) = s + log x - x e^s.

`q_i` is concave, so `alpha q_i(u_i/alpha)`, its perspective, is concave in `(alpha, u_i)` together for
`alpha > 0`. `k'' = 1/alpha - trigamma(alpha) < 0`, as `trigamma(a) = sum_{j>=0} (a + j)^-2 > integral from a of
t^-2 = 1/a`. So the sum is concave, and strictly: a direction with no curvature has no part in `alpha` (from
`k`), then none in any `u_i`, so none at all, as `X` has full rank.

*Held:* `alpha`, and a coefficient (`h_j = v alpha`), are linear equations. The rate is not:
`u_0 = alpha log(v/alpha)`. A fit with the rate held is not covered.
*Not covered:* running units and ranges. (A control in `check_life_only.py` finds a running unit that
breaks concavity in these coordinates.)

## 3. Distributional, covariates on the life alone

The link is the usual one: log for a scale or a rate, none for a location.

| Law, parameter with the covariates | Same as | Rows |
|---|---|---|
| Weibull `alpha` | AFT, `z = b y + a + x'h`, `log g(z) = z - e^z` | any censoring; or `o`, `r` with late entry (below) |
| Exponential rate | AFT and PH, in the log rate | any censoring; or `o`, `r` with late entry |
| LogNormal `mu` | AFT, `b = 1/sigma` | any censoring |
| LogLogistic `alpha` | section 1 | any censoring |
| Gamma rate | section 2 | exact |
| Normal, Logistic, Gumbel, GumbelLEV `mu` | `z = b x + a + x_i'h` with the age itself, `b = 1/sigma` | any censoring |
| Gumbel `mu` | the log hazard, below | `o`, `r` with late entry |

*Any censoring.* As in section 1 with each law's density, all log-concave: `log g` is `z - e^z`,
`-z^2/2`, `z - 2 log(1 + e^z)`, `-z - e^-z`.

*Late entry.* The log hazard of a Weibull is `log b + a_i + (b - 1) y`, and of a Gumbel `log b + a_i + b x`. With
`k_i = log b + a_i`, a row adds its log hazard, if it failed, less the integral of `exp(k_i + b v)` over the time it was
watched: concave in `(k_i, b)`. And `k_i = (log b + a) + x_i'h` is linear in `(log b + a, h)`.

*Held, with late entry (reader).* `b` and a coefficient (`h_j = v b`) may be held; the life may not: `k = log b - b log(alpha)`
is not linear. There can then be two peaks. A Weibull with its life held at 1, one failure at 1.03 seen from 0.35 and 50
units running at 0.88 seen from 0.01: -6.4347 at the shape 0.005, and 1.2786 at 39.15. (The Exponential, in its log rate
alone, may have it held.) Without a window what section 1 says of held values holds for every law here.

*A mix.* Late entry on some rows and a range on others is covered by neither: the data set as a whole has to fit one line.

A unit's own `z` or `k_i` needs nothing of the covariates but that they enter linearly, so numbers are as good as
groups.

*Not covered:* covariates on the shape or spread, another link, other laws.

## 4. Two that follow, not asked for

**Covariates on the shape too, that name groups.** Let the columns of the shape name groups, and those
of the life name groups each inside one of the shape's. Then every `(a_h, b_g(h))` can be had, `z` is linear in them, and
sections 1 and 3 hold for any censoring. (*Reader*: "name groups" asks for as many independent columns as groups. Where a group of the life spans two of the shape it fails:
`a_1/b_1 = a_2/b_2` is not linear.)

**LogNormal and Normal, exact failures in windows.** The density of `y` in a window is an exponential
family in `(mu_i/sigma^2, 1/(2 sigma^2))`, so its log is concave in them; and `mu_i/sigma^2` is linear in
`(mu/sigma^2, g/sigma^2)`. So the proof for the plain law holds with any covariates on `mu`.

## 5. Tests

`check_life_only.py`, seed 400, fixed before the run: a row's log-likelihood at the middle of two random points
against the mean at its ends, in 60 digits, 400 pairs a case. LogLogistic exact, running, found failed and in a range,
Gamma exact, and LogNormal exact in a window: none broken. The controls break as they should: LogLogistic with
late entry in 41 pairs, Gamma with a running unit in 25. The other laws of section 3 were not tested here, but were
by the reader: every law and kind of row that the table names, free and with each parameter held, 60 to 400 data sets
each, none broken where the text claims it.

`check_life_package.py`, seed 500, eight samples a law: the package's fits (`Distributional`, and `AFT` for a
lifetime) against a search with scipy's laws from 12 starts. It says "verified" for the rows that the text covers and
for no others, and each such fit is the highest found.
