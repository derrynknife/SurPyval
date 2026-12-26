# Copulas, second part

Three and more series, the Student-t, vines, covariates, and margins fitted
with the copula. The first part is `README.md`; its letters are used here, and
`../README.md` says what counts as a proof.

## 9. Clayton, Gumbel, Frank and Joe of D series

One number, so the argument of sections 1, 3 and 4 holds as it is: the ends,
numbers `K` with `L'' <= K` over cells, parabolas. New are the curvature, the
range of a signed sum, and the bounds far out. In the package:
`_curvature_nd.py`, `_proof_nd.py`.

### 9.1 The terms

`k` series observed at `u_j`, `l` more known to be at most `u_j`, `T` the sum
of `psi^-1` over all `n = k + l`:

    term = |psi^(k)(T)| prod_observed |d psi^-1(u_j)/du_j|

If `n <= 1` it does not depend on `theta`. The derivatives, each with a
polynomial without negative coefficients in arguments that are not negative,
so that its range over a cell, and that of each partial derivative, are its
values at the ends:

- *Clayton.* `|psi^(k)| = prod_(i<k) (1 + i theta) (1 + theta T)^(-1/theta - k)`.
- *Gumbel.* With `A = T^(1/theta)`, `|psi^(k)| = e^-A T^-k Q_k(A)`; one more
  derivative gives `Q_(k+1) = (k + A/theta) Q_k - (A/theta) Q_k'`. For `q_k =
  theta^k Q_k`: the coefficient of `A^j` in `q_(k+1)` is `(k theta - j) c_kj +
  c_k(j-1)`, `j <= k`, and `k theta - j = k (theta - 1) + (k - j) >= 0`.
- *Joe.* With `z = p/(1 - p)`, `p = e^-T`: `|psi^(k)| = (1 - p)^(1/theta)
  P_k(z)/theta`, `P_(k+1) = z (1 + z) P_k' - (z/theta) P_k`; the coefficient of
  `z^j` times `theta^(j-1)` is `b_(k+1)j = j b_kj + ((j - 1) theta - 1) b_k(j-1)`,
  from `j = 2`, where the bracket is not negative.
- *Frank.* `theta |psi^(k)| = Li_(1-k)(p) = p E_(k-1)(p)/(1 - p)^k`, `p = (1 -
  e^-theta) e^-T`, `E` the Eulerian polynomials.

The sums are written as products and sums of positive terms (`S`, `D_n` in the
docstrings): `1 - p` never is a difference.

### 9.2 Rows with right- or interval-censored series

`m` of them: the likelihood is a signed sum of `2^m` terms. Two bounds of `(log
P)''`, and the lower is used.

*Signed.* `P'` and `P''` are signed sums of ranges. `P` over the cell is above
the lines from its two ends with the steepest slopes down that the range of
`P'` allows (and below those up), so its range closes quadratically. The ends'
values come from the package, which has them without cancellation.

*Positive.* With `s_i(theta)` what series `i` spans in `psi^-1`,

    P = prod_observed ... times the integral over z in [0, 1]^m of
        prod s_i |psi^(k+m)|(T_0 + sum z_i s_i),

an integral of positive terms over a set that does not depend on `theta`. So
lemma 3 holds: `(log P)''` is at most the highest `(log)''` of the integrand,
and a quarter of the square of the range of its slope. The integrand is a term
of the same form with `k + m` derivatives. It is the good bound where the signed
sum has lost its digits (a series censored high up its range).

### 9.3 Far out

`k >= 2` observed: `P` is at most the density of the observed ones (the rest is
a chance given them). That density is at most, with letters as in section 1
and `x_0` the smallest (Joe, Frank) or largest (Clayton, Gumbel):

| Family | `log c <=` |
|---|---|
| Clayton | `sum_(0<i<k) log(1 + i theta) - theta sum(a_0 - a_j) + sum a_j - a_0` |
| Gumbel | `-(theta - 1) sum(X_0 - X_j) - (k - 1) X_0 + sum x_j - x_0 + sum_(0<i<k) log(i theta - 1 + k x_0)` |
| Joe | `-(theta - 1) sum(x_j - x_0) + (k - 1) x_0 + log((k - 1)! theta^(k-1))` |
| Frank | `-theta sum(u_j - u_0) + (k - 1) log(theta/(1 - e^-theta)) + log (k - 1)!` |

*Gumbel:* `A q_k' >= q_k`, as every power of `A` is at least 1, so `q_(k+1) <=
(k theta - 1 + A) q_k`; and `x_0 <= A <= k^(1/theta) x_0 <= k x_0`. *Joe:* `z
P_k' <= k P_k`, so `P_(k+1) <= k (1 + z) P_k`, `P_k <= (k - 1)! z (1 +
z)^(k-1)`, and `N_k = theta^(k-1) (1 - p)^k P_k/p`. *Frank:* `D_k >= c^(k-1)`,
`E_(k-1) <= E_(k-1)(1) = (k - 1)!`. Each is concave in `theta` (for the Frank
`1/(4 sinh^2(theta/2)) <= 1/theta^2`), so where its slope is not above 0 it
falls from there on. For `k = 2` they are those of the first part, or weaker.

`k = 1`: the chance of the rest is at most that of any one of it, a pair, for
which section 3 has the bounds. `k = 0`: at most the chance of what is said of
one series, or of one below and one above, which falls (positive ordering).

*A window's mass* divides, so it needs a bound from below. **Lemma 4.** For
`theta_1 < theta_2` in one family, `P(all U_j > u_j)` and `P(all U_j <= u_j)`
are at least as large with `theta_2`. *Let `phi = psi_1^-1(psi_2)`. `e^(-v phi)`
is a Laplace transform of a law `G_v` on `[0, infinity)` for each value `v` that
the frailty `V_1` takes:* `phi(t)` is `((1 + theta_2 t)^r - 1)/theta_1` for the
Clayton and `t^r` for the Gumbel, `r = theta_1/theta_2`, both with a completely
monotone slope; for the Joe `e^-phi = 1 - (1 - e^-t)^r` and for the Frank `(1 -
(1 - c_2 e^-t)^r)/c_1`, power series in `e^-t` without negative coefficients,
and `V_1` is a whole number. *So take `V_1`, then `V_2` from `G_(V_1)`, then
`U_j = psi_2(E_j/V_2)`: the copula with `theta_2`. Given `V_1 = v`, `P(U_j <= u)
= e^(-v psi_1^-1(u))`, as with `theta_1`; but the `U_j` share `V_2`, in which each
`P(U_j > u_j | V_2)` rises. By Chebyshev's inequality the chance that all are
above is at least the product, which is what `theta_1` has. The same below.*

A window with a left end in one series and a right end in another has the bound
1 less the mass outside, series by series.

### 9.4 No maximum

As section 1. Refused before the search:

- a row is observed in two series or more, every such row has one probability
  in all of them, and everything else any row says holds on the diagonal there
  with room (more than 1e-12, for rounding): the likelihood has no bound;
- no row is observed in two, none has an interval or a window, those observed
  in one say of the others only what holds on the diagonal, and those observed
  in none are all below or all above: every row rises to a limit it never
  reaches.

Proven to have one: where a bound of 9.3 falls below a value of `L`. That is
always so if one row sees two series at different probabilities. In between
(no such row, but rows that point to no dependence) it depends on the values,
and `exists` says `None` where the best value found is not above the limit.

### 9.5 What it costs

At a fit it is done for rows observed or left censored in every series, with
three tenths of the work of the first part; with right- or interval-censored
series or windows it takes seconds, and is there on request. `share_nd.py`.

### 9.6 Checks

- `likelihoods_nd.py`: the likelihood from its definition, in mpmath, the
  generators differentiated by power series arithmetic.
- `check_curvature_nd.py`: ranges of terms, rows and integrands over random
  cells against differences in 400 digits.
- `check_rounding_nd.py`: the allowance for rounding. What a signed sum loses is
  worked out for each row from its largest term.
- `check_proof_nd.py`: proofs, bounds far out, refusals and existence against a
  separate search, on small samples.
