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
three tenths of the work of the first part, and not begun where that will not
do; with right- or interval-censored series or windows, and for many rows, it is
there on request. `share_nd.py`, samples proven and the time over the fit's
(median):

| Samples | At a fit | On request |
|---|---|---|
| 3 series, 100 rows observed | all but one of 36, 0.06 to 0.20 | all |
| the same, a third censored | none | all, 0.35 (Gumbel) to 6 (Frank): 3 s at most |
| 3 series, 1000 rows observed (Clayton) | none, 0.01 | all, 0.3 |
| 5 series, 200 rows observed | few | all, 0.13 to 0.37 |
| 5 series, 200 rows, censored | none | 2 of 5 Gumbel, no Joe or Frank, within 6 s |

### 9.6 Checks

- `likelihoods_nd.py`: the likelihood from its definition, in mpmath, the
  generators differentiated by power series arithmetic.
- `check_curvature_nd.py`: ranges of terms, rows and integrands over random
  cells against differences in 400 digits.
- `check_rounding_nd.py`: the allowance for rounding. What a signed sum loses is
  worked out for each row from its largest term.
- `check_proof_nd.py`: proofs, bounds far out, refusals and existence against a
  separate search, on small samples.

## 10. The Student-t of two series

`(rho, nu)`, the margins held. A row observed in both series is *tied* if `u =
v`, *opposite* if `u + v = 1`, else *plain*. `e = 1 - rho^2`, scores `x`, `y`,
`|x| >= |y|`. Write the density as the conditional one over the margin's:

    c = K(nu) e^(-1/2) [1 + (y - rho x)^2/((nu + x^2) e)]^(-(nu + 2)/2)
        (1 + y^2/nu)^(nu/2) sqrt((nu + y^2)/(nu + x^2))

with `K` near `2/(pi nu)` as `nu` falls to 0, and `(1 + y^2/nu)^(nu/2)` bounded
there (it tends to one over twice the tail probability).

*Towards `rho = 1`.* A plain row has `|y - rho x|` bounded away from 0 in the
units of the bracket, for every `nu` from any `nu_1 > 0` up, the Gaussian
included; so `c = O(e^((nu_1 + 1)/2))`, evenly. A tied row has `c` of order
`e^(-1/2)`; an opposite one falls too.

*Towards `nu = 0`.* The last factor of a plain row is about `|y|/|x|`, and `log|x|`
is `log(1/a)/nu` to first order, `a` the tail probability: `e^(-d/nu)`. Tied and
opposite rows rise as `1/nu` at most, times `e^(-1/2)` towards their own end.

**No maximum.** Tied rows (by weight) that outnumber every row that does not hold
at the comonotone copula: at `nu < tied/others - 1` the likelihood rises without
bound with `rho`. (A censored row's chance falls no faster than a density,
`e^((nu + 1)/2)`; a window's mass divides, and is at most 1.) The same for the
opposite ones and `rho = -1`. Refused before the search now; it was a warning.
With parametric margins such data do not occur; with Kaplan-Meier margins they
do, where more than half of the ranks agree.

**A maximum over the Student-t copulas and the Gaussian.** Plain rows that
outnumber the tied, and the opposite, no window: the likelihood falls without
bound towards `rho = +-1` and `nu = 0`, and is continuous on the rest with `nu =
infinity` added (the Gaussian), which is then closed and bounded.

**At a finite `nu`** where some Student-t copula has a likelihood above the
Gaussian's highest, which section 3 bounds from above. This settles data with
tail dependence: `True`.

**At `nu` without end**: open. Both conformance cases are of this kind. The best
over `rho` falls from the Gaussian's by about `10.2/nu` (two series) and `19.4/nu`
(three), and goes on falling down to `nu = 0.2`:

| `nu` | 1000 | 100 | 10 | 4 | 1 |
|---|---|---|---|---|---|
| two series | -0.010 | -0.10 | -0.97 | -2.2 | -6.2 |
| three | -0.019 | -0.19 | -1.9 | -4.5 | -16.2 |

So the Gaussian is what the data say, but these are values and not a ceiling. A
proof needs, with `k = 1/nu`, the sign of the slope in `k` near `k = 0`, for every
`rho`, and a ceiling over the rest. In both the scores `x(u, k)` move. Their range
over a cell of `k` is exact (they are monotone in `k`), but not that of their
slope in `k`, for which a proven bound is missing. With values alone the error
of a ceiling is of the order of the cell, and next to `k = 0` so is what there is
to show.

**What to say.** "No finite maximum" is true of `nu` where the Gaussian is best,
and is what the search found, not a proof. The likelihood does have a best
answer in the closed family, and the warning names it: the Gaussian. The word
could become a true answer if the family took `nu = inf`, at which its functions
are the Gaussian's already.

*Three and more series*: at any `nu`, `D - 1` rows lie in a plane through the
origin, whose rows gain where `R` comes near a singular matrix; the rest lose
more where `N > D` and no more rows than that share a plane, *at every `nu`*, and
the scores move with it. Not checked by the package: `None`.

## 11. The Gaussian of more series, some rows censored

In full in the docstring of `_proof_gaussian.py`. The step that carries it:

**Lemma 5.** For any row with any of its series censored, in any way, along any
line `R + tE`: `(log P)'' <= tr M^2/2`, `M = R^(-1/2) E R^(-1/2)`. *`l'' = tr M^2/2
- q'M^2q` and `Var[l'] <= E[q'M^2q]`: Brascamp and Lieb (1976) for the normal
law cut to a box, whose log-density curves down by at least `(R^-1)_cc`; `grad_c
l' = S_c' R^(-1/2) M q`, and `R^(-1/2) S_c (S_c' R^-1 S_c)^-1 S_c' R^(-1/2)` is a
projection.* It is sharp: `check_censored_gaussian.py` came to 0.4985 of the 0.5.

With `N` rows observed in every series and `C` others the log-likelihood is
strictly concave where every eigenvalue of `R^-1 W` is above `(1 + C/N)/2`. That
all better matrices are there is shown by bounds on the censored rows. On
samples of 200 and 1000 it was with up to about 5 rows in a hundred censored,
and not with 8 or 15.

*A maximum exists* whenever `W` is not singular, however many rows are censored:
towards a singular `R` with least eigenvalue `e` the `N` rows fall as `1/e`, and a
row observed in some series rises as `log(1/e)` at most. A window's mass could
fall as fast, so with truncation nothing is said.

*Open:* more censoring. Two peaks are possible there as they are without it
(sections 2 and 5), so no argument from concavity alone can settle it.

## 12. Vines

*What is maximised.* The search ends on the highest value it finds of the vine's
whole likelihood in all the pairs' parameters, given the margins. The pair by
pair fit is where it starts. On 100 rows of three series the start is not the
end: `(1.8397, 0.4637, 2.7019)` at -1007.8318 and `(1.8066, 0.4677, 2.7104)` at
-1007.8201, 0.012 higher.

*So what does a proof of each pair prove?* That the start is the best answer of
another question (each pair in turn, the ones before it held). It bounds the
vine's likelihood from neither side: that is a sum of one term a pair, but a
later pair's term is taken at arguments that the earlier parameters move, so
the sum of the pairs' maxima at the fitted arguments is not a ceiling. Only
where no pair's arguments move is it: every later tree independence, which is
what the package proves.

*Existence*: open for a vine with a dependent later tree. As a pair of the first
tree tends to perfect dependence its own rows fall by `theta d`, but the
h-functions that go into the later pair tend to 0 and 1 at the same speed, and a
later density with tail dependence can rise as fast at such a corner. For three
series and a Clayton on top the sum still falls, by the larger of the two
distances; no argument for every choice of families was found.

## 13. A dependence that follows covariates

`CopulaRegression(how="IFM")`, the regressions held.

- *No covariate on the dependence*: one number, each row at its own margins.
  Sections 1 to 4 hold as they are. The refusal is part of the fit. The proof
  took 0.02 to 0.45 of the fit's time (medians, 100 and 500 rows), so it is
  done on request.
- *As many different rows of the design as coefficients* (groups): the
  likelihood is a product over the groups, one number each. 0.14 to 0.81 of the
  fit's time: on request.
- *Frank and Gaussian, any covariate*: `_proof_dependence.py`, on request. Not
  concave in the link's coefficients: with the intercept alone section 2's two
  peaks are there. A ceiling over boxes of coefficients instead, with each row's
  `K` over its own range of `eta`. A maximum exists where the rows neither tied
  nor opposite have a design of full rank. Two coefficients take one to some
  tens of seconds, three about ten for 100 rows observed in both.
- *Clayton, Gumbel, Joe, with a covariate that is no group*: open. The link sends
  independence to `eta` at minus infinity, where a row's likelihood is level: the
  best answer can be there for some of the rows, and then no finite
  coefficients give it. (AMH: the same at both ends.)
- *`how="MLE"`*: section 14 has no version with covariates yet.

## 14. Margins and copula together

Two series. Each margin a location and a scale on `y = x` or `y = log x`, all
free, of one kind of law for both: least extreme value (Weibull, Gumbel), greatest
(GumbelLEV), normal (Normal, LogNormal), logistic (Logistic, LogLogistic). `N` rows
observed in both series (by weight), and any with some censoring, no windows.

**Theorem.** Let `m` be the most of the `N` rows on one line of the `(y_1,
y_2)`-plane. If `N > 2 m`, the likelihood has a maximum over the four margin
parameters and the copula's: for the Clayton, Gumbel, Joe and AMH, also turned by
180 degrees; for the Frank and the Gaussian, and any turned by 90 or 270, with
normal or logistic margins.

*Proof.* `z_d = (y_d - mu_d)/sigma_d`, `phi`, `Phi` the standard law. Of each law:

- (a) `phi(z) <= C e^(-k|z|)`, `k > 0`;
- (b) with `p` the smaller of `Phi` and `1 - Phi`: `h_0 <= phi/p <= C (1 + log
  1/p)` in the tails.

Of each copula, for the sum over the `N` rows and every parameter (section 1's
forms): `sum log c <= N log(1 + theta) - theta D + sum E_i + C N`, `D` the sum of
distances `delta_i` that are 0 only for `u_i = v_i`. So at most `N log+(1/D) + sum
E_i + C'`. The distances are `|log u - log v|` (Clayton), that of `-log(1 - u)`
(Joe), of `log(-log u)` (Gumbel), `|u - v|` (Frank); for the Gaussian `|a - b|`, the
normal scores, with `N log 1/|a - b|` in the same place. `E_i` is `min(-log u, -log
v)` (Clayton), and so on; by (a) and (b) `phi(z_1) phi(z_2) e^E` still falls
as `e^(-k' max |z|)`. For the AMH there is no gain at all: its parameter's range is
closed, and its density at most `2/max(u, v)`.

1. *One row off the line, `u != v`.* For any `r < 2`, with `Z = |z_1 - z_2|`:

       delta^(-r) phi(z_1) phi(z_2) e^E <= C min(Z, 1)^(-r) e^(-k'(|z_1| + |z_2|)).

   In the middle `delta >= c min(Z, 1)`. In a tail where the distance is itself
   as small as a probability, with `q <= p` the two tail probabilities: `delta >=
   c p min(Z, 1)`, by the left of (b), and `phi phi <= C p q (1 + log 1/q)^2` by its
   right. `p^(1-r) q` is at most `p^((2-r)/2) q^((2-r)/2)`, which falls in both. In
   the other tail `delta` is of the order of `Z`, or a power of `log` less.
2. *Rows on and off.* Take any sequence of parameters. `z_1 - z_2` is linear in
   `(y_1, y_2)`, and over its larger coefficient `s = max(1/sigma_d)` it tends, along
   a subsequence, to a function that is 0 on one line at most. The rows on it
   weigh `m` or less. For the others, `T`, `Z_i >= c s` from some point on.
   They weigh `|T| >= N - m > N/2`, so `r = N/|T| < 2`, and as `D >= delta_i` for each,
   `N log+(1/D) <= sum_T r log+(1/delta_i)`. With 1:

       L <= C + N log+(1/s) + N log(1/sigma_1) + N log(1/sigma_2)
              - k' sum_i max(|z_i1|, |z_i2|).

3. *Every way off.* Let `sigma_1 <= sigma_2`, `s = 1/sigma_1`. If `sigma_1` grows
   without bound, `N log sigma_1` is taken back and `-N log sigma_2` is left. If it
   stays above 0 and below a bound: `sigma_2` without bound leaves the same, and `mu`
   without bound the last term. If `sigma_1` tends to 0: at most `2 N log(1/sigma_1)`
   against `-k'' /sigma_1`, as two rows have different `y_1` (else all are on an
   upright line). If margins stay in a closed and bounded set: `D` stays above
   some `c > 0` for the rows off the limit line, so `N log(1 + theta) - theta c`
   falls. So `L` tends to minus infinity along each, and there is a maximum.
4. *Censored rows.* One observed in one series adds at most `log phi(z) - log
   sigma <= C - k|z| - log sigma`: it helps where `sigma` grows, and is outweighed by
   `1/sigma` where it falls. One observed in neither adds at most 0. ∎

*Two kinds of law* put `u = v` on a curve that four numbers can take through more
rows than two, and the Frank and the Gaussian have `u + v = 1` too, which is a
line only where the law is symmetric. Open: `None`.

*The condition is not idle.* Two rows are always on a line, so three rows never
have `N > 2 m`. For log lives `(0, 0), (1, 1), (2, 2.05)` the best Clayton and
Weibull margins at `theta` = 5, 1e2, 1e4, 1e6, 1e8, 1e10 have log-likelihoods of
at least -2.0, 5.1, 10.8, 15.6, 20.1, 24.3 (`check_joint.py`): two rows are put on `u
= v`, and the third where `1 - u` is `1/theta`. With six rows, no three on a line,
the same profile falls by about 27 for each factor of 100.

*Is the fit it?* Not proven, and the usual roads are closed. The likelihood is
concave in no coordinates (with the margins held it is not, section 2). A ceiling
over five parameters, whose margin parameters move the arguments of the copula,
has no small set of sums to work from. A local proof would need the ranges of all
fifteen second derivatives over a box about the fit; the checks of every fit look
at the same numbers at the fit itself. Whether there can be two peaks is open
too: `peaks_joint.py` found none in about 400 samples of six or seven rows,
most in one order but for one row, each from three starts.

## 15. Worries for a reader

1. Section 14, step 1, for each family and each tail; it is written once for all.
2. Section 9.3's lemma: that `e^(-v phi)` is a Laplace transform for the values of
   `v` that `V_1` takes, in all four.
3. Section 11: `W/b <= R <= W/a` used for the blocks, and the bound `(prod m_j/a^D)
   ^(1/2)` on the density.
4. The rounding of the signed sums (`_proof_nd._lost`): measured, not derived.

## 16. What the data need

Fit the margins first and turn each age into its fitted probability. For a family
with one number whose only end that is no copula is perfect dependence (Clayton,
Gumbel, Joe; two series or more), rows without windows:

- *Enough:* one row that perfect dependence rules out, that is, whose ranges in
  the series share no probability. **Lemma 6.** Its likelihood falls as
  `e^(-theta d)`. *Integrate the bounds of sections 3 and 9.3 over the row's
  ranges, for two series that share none, or for the observed ones and one that
  they do not agree with; the terms without `theta` are bounded there, as the
  ranges are apart.* Every other row rises as `(k - 1) log theta` at most. So
  the sum tends to minus infinity.
- *Needed*, where some row sees two series: if none is ruled out (with room),
  section 9.4 or section 1 gives a likelihood without bound.
- *Where no row sees two series* and none is ruled out: none exists if all point
  one way (each at most its limit); with rows of both ways (one series below, the
  other above), or intervals, the likelihood has a finite limit, and a maximum
  exists exactly when some parameter reaches it: the values decide.

The Frank and the Gaussian have two such ends for two series, `u = v` and `u + v =
1`: the same of each. A row that only touches (two probabilities that differ by
less than 1e-12, a corner on the diagonal) is not decided. A window that leaves
nothing of the diagonal divides by a mass that falls too: not decided either.

With parametric margins fitted to the data the condition holds but for data in
which one series is an exact function of the other of the margins' own kind.
With Kaplan-Meier margins it fails exactly when the ranks agree in every row.
