# A share that never fails, or fails at zero, with covariates

Mixture cure (`S = 1 - p F`), promotion-time cure (`S = exp(-theta F)`) and
zero-inflated (`S = q (1 - F)`, `q = 1 - f0`) regressions, with `F` an
Exponential, Weibull, LogNormal, LogLogistic or Gamma. When does the
likelihood have a highest point, and when is a fit proven to be it?

**Status:** each section says who has read it.

## Setting

Row `i` stands for `n_i > 0` units, was first watched at `l_i` (0: from new),
and is exact (`o`: failed at `x_i > 0`), running at `x_i` (`r`), found failed by
`x_i` (`l`) or failed in `(a_i, b_i]` (`i`). `y = log x`. A zero is `o` at 0.
`E` is the set of the exact failures above 0. The parameter set is open: shares
strictly between 0 and 1, `theta`, scales and shapes strictly above 0. So a
likelihood that is highest at a share of 1 has no maximum in the model: the
model there is the plain one.

The share's predictor is `X_s c` and the life's `X_l d`, each with a constant.
Columns that are mixes of the others have been taken out of each. "**Grouped**"
means as many different rows as columns: the covariates only name groups, and
any value for each group can be reached.

**Lemma 0 (no maximum, by multipliers).** Let `L` be concave on the convex set
`C`, `C` be inside `{h_j < 0}` with each `h_j` convex, and `t*` be a limit of
points of `C` at which `L` and the `h_j` are continuous, `h_j(t*) = 0`, with
one-sided derivatives in every direction into `C` that are linear in it. If

    grad L(t*) = sum_j m_j grad h_j(t*),   every m_j >= 0 and some m_j > 0,

then `L(t) < L(t*)` at every `t` in `C`, and `L` comes as near to `L(t*)` as
asked for: there is no maximum.

*Proof.* `L(t) <= L(t*) + grad L(t*)(t - t*)` as `L` is concave, and
`grad h_j(t*)(t - t*) <= h_j(t) - h_j(t*) = h_j(t)` as `h_j` is convex. So
`L(t) <= L(t*) + sum m_j h_j(t) < L(t*)`. QED. It needs nothing of what `L`
does far away.

**Lemma 1 (one number left over).** Let `L(t, b)` satisfy Lemma 0 in `t` at each
`b`, with a `t*(b)` for each. Then `L` has no maximum: at one, `(t, b)`, the limit
`L(t*(b), b)` would be above it.

It is enough that Lemma 0 holds at the `b` where `sup_t L(t, b)` could reach the
supremum.

## 1. Zero-inflated

**1.1 Rows that all say whether the unit was a zero.** A zero adds `log f0`. A
unit watched from new that is `r`, `o` above 0 or `i` with `a > 0` adds
`log q` and its plain term. A unit that entered at `l > 0`, with a window that
ends or not, adds its plain term alone: `q` cancels in
`[q S(a) - q S(b)] / [q S(l) - q S(r)]`. Running at age 0 adds `log q` alone.

So `L = L_share(f0, its coefficients) + L_life(the life's parameters)`. The two
have no parameter in common and any pair of values is allowed. Therefore:

- `L` has a maximum exactly when both parts have, and it is the pair;
- a fit is short of it by the sum of what each part is short by;
- if either part has no maximum, neither has `L`.

`L_share` is a binomial regression, concave in its coefficients for the logit,
probit and cloglog links. It has no maximum exactly when the covariates separate
the zeros from the rest, or there are none or only zeros.
`L_life` is the plain accelerated failure time regression of the units that
worked, whatever is proven of that (life covariates on the scale alone, log
link; `mu` with the identity link).

**1.2 The Gamma's life, exact failures.** With rates `beta_i`, put
`xi_i = log beta_i - log alpha = x_i'zeta`. Then, with `N` the number of units,

    L_life = alpha g(zeta) + k(alpha),
    g(zeta) = sum n (xi_i - x_i exp(xi_i)) + sum n log x_i,
    k(alpha) = N (alpha log alpha - log Gamma(alpha)) - sum n log x_i.

`g` is concave, so `alpha g(omega / alpha)` is concave in `(alpha, omega)` for
`alpha > 0` (it is `g`'s perspective), and `k'' = N (1/alpha - psi'(alpha)) < 0`.
So `L_life` is concave in `(alpha, omega = alpha zeta)`.

**1.3 Rows that do not say.** A row found failed by `x` adds
`log(1 - q S(x))`, and the parts no longer come apart.

*Exponential, any censoring, no window that ends on a unit watched from new;
share and life both grouped.* Let `kappa = log q` in each share group and
`lam` the rate in each life group: every value is reached, `kappa < 0`, `lam > 0`.

| row | adds | |
|---|---|---|
| zero | `log(1 - exp(kappa))` | concave |
| `o` | `kappa + log lam - lam x` | concave |
| `r` | `kappa - lam x` | linear |
| `l` | `log(1 - exp(kappa - lam x))` | concave: `log(1 - e^u)` is, `u` linear |
| `i`, `a > 0` | `kappa - lam a + log(1 - exp(-lam (b - a)))` | concave |
| entered late | as the plain Exponential's, without `kappa` | concave in `lam` |

So `L` is concave on a convex set. The way out `f0 -> 0` in some groups is
`h = kappa_g`, and Lemma 0 applies: `t*` is the best with `kappa_g = 0` there and
`m_g` the slope of `L` in `kappa_g`.

*Weibull*: the same at each shape, with `x^b` in place of `x`. *The others*: open.

## 2. The two cure models, exact failures and running units

**2.1 Natural parameters.** Write `f(u)` for the density of the age. For three of
the laws `log f(u) = A(lam) + s(u)'lam`:

| law | `s(u)` | `lam` | allowed |
|---|---|---|---|
| Exponential | `-u` | rate | `> 0` |
| Gamma | `log u`, `-u` | `alpha - 1`, `beta` | `alpha > 0`, `beta > 0` |
| LogNormal | `log u`, `-(log u)^2` | `mu/sigma^2 - 1`, `1/(2 sigma^2)` | second `> 0` |

Take the share and `A` into one number for each row, `k_i = log p_i + A(lam_i)`
(or `log theta_i + A(lam_i)`), and `v_i(u) = k_i + s(u)'lam_i`. So
`p_i f_i(u)`, or `theta_i f_i(u)`, is `exp v_i(u)`, and

    promotion time:  L = sum_E n v_i(x_i) - sum_all n integral over (l_i, x_i) of exp v_i
    mixture:         L = sum_E n v_i(x_i) + sum_r n log(1 - integral over (0, x_i) of exp v_i)

(the mixture without late entry). `v` is linear in `(k, lam)`, so the integral
is convex in them. The first line is concave at once. In the second,
`1 - integral` is concave and above 0, and the log of such a function is concave.

**2.2 The parameters.** The set of `(k_i, lam_i)` that the model reaches has to be
convex, and the map onto it one to one.

- *Promotion time.* `k_i = x_s,i'c + A(lam_i)`. If the life has no covariates,
  `A` goes into the constant and any covariates on `theta` will do. If it has, it
  has to be grouped, and the indicator of each of its groups has to be a mix of the
  columns of `X_s`; then `k` runs over all of the span of `X_s`. The only
  conditions left are those of the last column of the table.
- *Mixture.* `log p_i` is not linear in `c`, so the share has to be grouped; and the
  life as above. A further condition: `h_g = log p_g = log(integral over (0, inf) of
  exp v) < 0`, and `h_g` is convex. So the set is convex. The link does not matter.

A LogNormal's `lam_1 = mu_i lam_2 * 2` is linear in the coefficients times `lam_2`,
so its life need not be grouped, only constant within each of the groups of the share.

**2.3 What it gives.**
1. A fit is the maximum, to within the ceiling of its tangent planes, wherever
   the corners of their simplex are inside the set
   (`surpyval/utils/maximum_proof.py`): it exists, and there is no other peak.
2. *Mixture, follow-up too short.* Let `t*` be the best fit with `p = 1` in every
   group: the plain regression. In the coordinates `(log p, lam)` its slopes in
   `lam` are 0, so `grad L = sum_g m_g grad h_g` with

       m_g = (failures in g) - sum over the running units of g of n F(x)/S(x).

   If no `m_g` is below 0 and one is above, there is no maximum. If `m_g < 0`, a share
   below 1 in `g` does better than the plain fit. With groups at a share below 1 in
   `t*` (their slope is 0) the lemma is the same.
3. *Promotion time, follow-up too short.* On the edge `beta = 0` (Gamma),
   `1/(2 sigma^2) = 0` (LogNormal) or `lam = 0` (Exponential), `exp v` is
   `C u^(b - 1)`: a Weibull proportional hazards regression (an Exponential one), the
   limit as `theta` goes to infinity. It is a limit of members of the model with `L`
   continuous, for `b > 0`. Take `t*` there, its best fit, with `H_i` its cumulative
   hazard at `x_i`, all from new. By Lemma 0 with `h = -beta` there is no maximum if

       Exponential:  sum_all n H x / 2                               < sum_E n x
       Gamma:        sum_all n H x b / (b + 1)                       < sum_E n x
       LogNormal:    sum_all n H (y^2 - 2 y / b + 2 / b^2)           < sum_E n y^2

   and if the sign is the other way the limit is beaten.

## 3. The Weibull: one shape at a time

With `w = x^b` the Weibull is the Exponential in `w`, so at each `b` everything of
section 2 holds, with `lam_g = alpha_g^-b`. Let `R` be the number of failures and

    P(b) = sup of L at the shape b
         = R log b + sum_E n (b - 1) y + Q(w),   w_i = exp(b y_i),

`Q(w)` the supremum over the Exponential's closed set, `lam >= 0` and `p <= 1`.

**3.1 `Q` falls in each `w_i` and is convex in `w`.** At fixed parameters a failure
adds `k - lam w`; a promotion-time unit `-integral over (0, w) of exp(k - lam u) du`,
whose slope `-exp(k - lam w)` is below 0 and rises; a mixture's running unit
`log(1 - p + p exp(-lam w))`, minus a cumulative hazard whose hazard falls when
`p <= 1`. All fall and are convex in `w`, and a supremum of such functions is one.

**3.2 A ceiling for a range of shapes** `[b1, b2]`, `b0` inside. Measure `y` from any
`c` (that is a unit of time). `exp(b y) >= w~(b) = exp(b0 y) (1 + (b - b0) y)`. Where
these are all above 0 at `b1` and `b2`,

    Q(w(b)) <= Q(w~(b)) <= the straight line between Q(w~(b1)) and Q(w~(b2)),

by 3.1, as `w~` is a line in `b`. With `R log b` and the linear terms this is a concave
function of `b` with a formula for its top. It is off by the square of the width.

**3.3 Far shapes.** A mixture is at most the failures' own plain Weibull, group by
group of the life: `L <= T(b) = sum_g [r_g log b + b sum y - r_g log(sum exp(b y) / r_g)
- r_g] - sum_E n y`. `T` is concave. So beyond a `b` where `T` is below the target and
falls (rises), every larger (smaller) `b` is below it too.

For promotion time, a failure's own terms are at most
`log(theta f(x)) - theta F(x) <= -1 + log(f(x)/F(x)) <= -1 + log b - y`, so
`L <= R (log b - 1) - sum_E n y`: small shapes. (`f(x) x / (b F(x)) = z/(e^z - 1) <= 1`,
`z = lam w`.) Large shapes: let units with the same covariates form a set `g`, `Y_g`
its last failure's `y`, `r_g` its failures, `n_g` those at `Y_g`, `N_g >= n_g` its units
seen to `Y_g` or beyond. Drop the others. With `K = theta F(Y_g)`

    L_g <= r_g log K - N_g K + sum over its failures of log(f(x)/F(Y_g)),

the first two at most `r_g log(r_g / N_g) - r_g`. With `q = lam w(Y_g)`,
`log(x f / F(Y_g)) = log b + b (y - Y_g) + log[q e^(-q w/w(Y_g)) / (1 - e^-q)]`. As
`q/(1 - e^-q) <= 1 + q`, and at `Y_g` itself `q/(e^q - 1) <= (1 + q) e^-q`, their sum is at
most `r_g log b - b sum (Y_g - y) + r_g log(1 + q) - n_g q`, whose top in `q >= 0` is
`r_g log(r_g/n_g) - r_g + n_g`. So `L_g` is at most a constant, `+ r_g log b - b D_g`,
`D_g = sum (Y_g - y)`: concave, and falling for large `b` if some set has two failure ages.
The same holds with all units as one set (`Y` the last failure of all) and
`sup over c of [sum_E n x's c - sum over those seen to Y of n exp(x's c)]` for the first two.

**3.4 No maximum.** Lemma 1: at every `b` either `P(b)` is below the supremum, or some
multiplier is above 0 and none below. The multipliers at `b`:

- mixture, every share at 1: `m_g(b) = r_g - sum_r n (exp(lam w) - 1)`, `lam` the plain
  fit's, `r / sum w` in each group of the life;
- promotion time, `lam = 0`: `m(b) = sum_E n w - sum_all n H w / 2`, `H = exp(k) w` the
  proportional hazards fit's at that shape.

Bounds for a range of `b`: `w_i / sum w = 1 / sum_j n_j exp(b (y_j - y_i))`, whose log is
minus a convex function of `b`, so above it by its tangent.

## 4. Every way out

Whatever the law and the covariates; what the package says of each today is in
`today.py`. Here a *shift* is a direction of coefficients, the constant included.

**4.1 The share's covariates separate** (mixture, promotion time and zero-inflated).
*Mixture:* the likelihood of each failed row rises with its `p_i` and that of each running
row falls. So a shift that lowers no failed row's `p`, raises no running row's and moves
one leaves no maximum. A group with no failure (`p` to 0) and one with no unit running (`p` to
1) are of this kind. *With late entry*: a failure adds `-log(1 - p F(l))`, which rises with
`p`; a running unit has `log(1 - p F(x)) - log(1 - p F(l))`, with slope
`-F(x)/(1 - p F(x)) + F(l)/(1 - p F(l)) <= 0`. So it holds. *With a window that ends*: `p`
cancels, and the row does not move.
*All failed*: every `p_i` to 1 is such a shift. *Promotion time*: a shift that moves no exact
failure, and raises no running unit's `theta`.

**4.2 The life's covariates separate.** Already in the package.

**4.3 A spread to 0: the likelihood has no upper limit.** Not the Exponential. *If some
life `m_i = x_l,i'd` equals the `y` of every exact failure, lies in the closed range of every
row `l` and `i`, and there is an exact failure, `L` has no upper limit.* A running unit is
free. *Proof.* Fix the shares (any `0 < p < 1`, or `theta = 1`) and the coefficients of any
other parameter at 0, give every law the scale `exp(m_i)` (the Gamma's mean) and let its
spread go to 0. The density at an exact failure goes to infinity; a range that holds
`exp(m_i)`, inside or at an end, keeps a probability above a constant; a running unit adds
at least `log(1 - p)`, or `-theta`. A denominator (late entry, a window's end) is at most 1.
So `L` goes to infinity. *Zero-inflated:* the mirror image. Exact failures above 0, running
units and ranges with `a > 0` as a plain regression would need them; a row found failed
from new is free, as it adds at least `log f0`; so are zeros.

So as many failures as the life has free coefficients, or one failure age in each
group, leave a mixture cure without an upper limit, whatever was still running. With
promotion time's default (no covariates on the life) it is one failure age in all.

**4.4 Several at once, to a finite limit.** For mixture and promotion time, sections 2.3 and
3.4.

**4.5 Promotion time, a Weibull PH that has none itself.** Let `Y` be the last exact failure
of all. If `beta > 0` and a shift of `log theta` have `beta y_i + shift_i = 0` at every failure
and `beta min(y_i, Y) + shift_i <= 0` at every other unit, `L` has no upper limit for the
Weibull. *Proof.* Take the shape `b = beta s`, `lam = exp(-b Y)` and `log(theta_i lam) = s shift_i`.
A failure's `log(theta f x) = log b + s (beta y_i + shift_i) - exp(b (y_i - Y)) >= log b - 1`.
And `theta_i F(x_i) <= exp(s shift_i) min(lam w_i, 1)/lam`, which is
`exp(s (shift_i + beta min(y_i, Y)))` or less: at most 1. So `L >= R (log b - 1) - ... `, without
end as `s` grows. With all failures at one age this is 4.3.

## 5. Open

- Mixture with a covariate that is a number: not concave. See section 6.
- LogLogistic, both cure models: no coordinates found. 4.1 to 4.3 hold.
- Life covariates that are numbers (cure models), covariates on a shape.
- Late entry: mixture (`-log(1 - p F(l))` is convex in the natural parameters); promotion
  time with a Weibull (3.1 fails: `+ integral over (0, w(l))` rises). Promotion time with the
  other three is covered by 2.1.
- Ranges and rows found failed from new, in both cure models: `log F` is not concave in
  the natural parameters.
- Zero-inflated with rows that do not say: Weibull (3.1 fails for them), LogNormal, LogLogistic,
  Gamma.
- Mixture with a Weibull, some groups' best share 1 and others' below, no maximum: 3.4 has no
  bound for the multipliers over a range of `b`.
