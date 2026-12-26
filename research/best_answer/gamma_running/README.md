# A Gamma with failures and running units: is there never more than one peak?

**Not closed.** What follows is a reduction that is proven, a computation that
says the answer is "one at most", and what stands in the way of a proof.
Theorem 7 of `docs/proofs/gamma_beta_gompertz.rst` has the case in which the
failures weigh at least as much as the running units. Nothing here changes it.

Data: exact failures `x_i`, one at least, and units still running at `l_i`,
any weights, no windows. Shape `k`, rate `r`, `rho = log r`.

## The reduction (proven)

Fix `k` and let `x` have the Gamma law with shape `k` and rate 1, `y = log x`.
`psi` and `psi'` are the first two derivatives of `log Gamma` at `k`. For a
number `s` let `W = y - s x`, and for `alpha >= 0` and `lambda`

    e(x) = psi' - 2 s + s^2 x - alpha (y - psi) + lambda (k - x).

**Claim.** If for every `k > 0` and every `s` there are `alpha`, `lambda` with

1. `e(x) > 0` at every `x > 0`,
2. `E[e | x > q] >= Var(W | x > q)` for every `q > 0`,

then the likelihood has at most one point with a slope of zero.

*Proof.* Scale the ages so that the rate is 1 at the point looked at. A failure
at `x` adds `k (y + rho) - e^rho x - log Gamma(k)`. Its slopes in `k` and `rho`
are `y - psi` and `k - x`, and minus its second derivative along `(1, s)` is
`psi' - 2 s + s^2 x`. A running unit adds the log of an integral of that
density, so its slopes are `E[y - psi | x > q]` and `E[k - x | x > q]`, and minus
its second derivative is `E[psi' - 2 s + s^2 x | x > q] - Var(W | x > q)` (the
slope of the log density along `(1, s)` is `W` and a constant). Where the slope
of the whole is zero, the sum over the rows of either slope is 0, so `-alpha`
times the first and `lambda` times the second can be added without a change.
The sum is then above 0 by 1 and 2. For a given `k` the log-likelihood is
strictly concave in `rho` and goes to minus infinity both ways, so there is one
best `rho(k)`, smooth in `k`. The profile over `k` has at each point with a
slope of zero a second derivative along some `(1, s)`, below 0. So it has one
such point at most. QED

With `alpha = 0` the claim is the same as "the profile over `k` is concave".

At `q -> 0` condition 2 is an equality (`E e = psi' - 2 s + s^2 k = Var W`).

## What the computation says (not a proof)

`certificate.py K` finds, on a grid of `s`, `x` and `q`, the `alpha` and
`lambda` that leave the most room in 1. There was room at every shape tried:

| shape | 0.1 | 0.5 | 1 | 3 | 10 | 40 | 200 |
|---|---|---|---|---|---|---|---|
| least room times `k^2` | 0.91 | 0.73 | 0.62 | 0.50 | 0.42 | 0.36 | 0.32 |

So the answer is probably "one at most", for any share of running units. The
grid does not go below a chance of 1e-9 on either side, and it is a grid.

## What was tried

- **`alpha = 0`.** Then `lambda = (2 s - psi') / k` is the best choice, `e(x) = c x`
  with `c = (psi' - 2 s + s^2 k) / k`, and all `s` together come to one
  inequality in `(k, q)`: with `h = q f(q) / P(x > q)`, `V = Var(y | x > q)` and
  `m = E[y | x > q] - log q`,

      h (m + 1/k)^2 <= (k - q + h) (psi' (1 + h/k) - V).

  By computation it holds up to a shape of about 3 and fails from 3.5 on. So
  the profile is not concave in general, and `alpha > 0` is needed.
- **A step for it.** With `T = P(x > q) (E[e | x > q] - Var(W | x > q))`,
  `T(0) = T(oo) = 0`, and `T' > 0` exactly where `|E[W | x > q] - W(q)| > sqrt(e(q))`.
  The upper sign changes once. The lower one is crossed too, for most `s`, so
  "up once, down once" is false and this does not end the proof.
- **The cube root of the age.** In `v = x^(1/3)`, with `beta = 3 sqrt(k)` for the
  second coordinate and `tau = v / beta`, the main part of the log density,
  `-(beta^2 / 9) (tau^3 - 1 - 3 log tau)`, is concave in `(v, beta)` together: the
  condition is `u^2 + 4 u - 5 - 4 u log u - 2 log u >= 0`, `u = tau^3`, which is 0
  with a slope of 0 at `u = 1` and has the second derivative `2 (1 - 1/u)^2`. No
  other power does this. What is left over is of the order `1 / beta^4` and has
  the wrong sign near `tau = 1`. The failures have room to pay for that. But at
  ages far below the mode the running units are not concave in these
  coordinates, and there more than that is needed.

What a proof seems to need is an `alpha` that falls as `s` grows, as in
Theorem 8a of the page on truncated data, which is the limit of large shapes.
Or a computation with ceilings over boxes in `(k, s, q)`, with a separate
argument for large `k`; there is room for one.
