# A share that never fails, or fails at zero, with covariates

Mixture cure (`S = 1 - p F`), promotion-time cure (`S = exp(-theta F)`) and
zero-inflated (`S = q (1 - F)`, `q = 1 - f0`) regressions, with `F` an
Exponential, Weibull, LogNormal, LogLogistic or Gamma. When does the
likelihood have a highest point, and when is a fit proven to be it?

**Status.** A second reader has derived Lemmas 0 and 1 and section 1 again, with code of
their own: no false claim, four additions (now in the text, marked *reader*). Sections 2 and 3: right, with two additions. Section 4: 4.1 and 4.3 were too wide as first written,
and four ways out were missing; all corrected here (commit c4157e88 has the first form). Section 5:
5.1 confirmed, 5.2 and 5.3 right, the counts of 5.4 not checked. The package's code for sections 2 and
3 has been read too: one bound was wrong (3.3) and is corrected.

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
one-sided derivatives in every direction into `C` that are linear in it. (*Reader*: `C` is
open here; linearity is more than needed, `L'(t*; t - t*) <= sum m_j h_j'(t*; t - t*)` for each `t`
in `C` will do.) If

    grad L(t*) = sum_j m_j grad h_j(t*),   every m_j >= 0 and some m_j > 0,

then `L(t) < L(t*)` at every `t` in `C`, and `L` comes as near to `L(t*)` as
asked for: there is no maximum.

*A tie, every `m_j = 0` (reader).* Then `t*` is the highest point of the closed set. If `L` is strictly
concave every point of `C` is below it, so there is no maximum either; but in doubles the sign of `m`
is then noise, and the package says nothing. Ties are common in small samples: for promotion time
with a LogNormal, if every watch ends at one of two failure ages `y1 < y2` with `r1` and `r2`
failures, `m = (r2 - r1)(y2 - y1)/b`.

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

**1.1 Rows that all say whether the unit was a zero:** none found failed by an age from new
(a range `(0, b]` counts as that), and no window that ends on a unit watched from new, whose
denominator `1 - q S(r)` keeps `q` (*reader*). A zero adds `log f0`. A
unit watched from new that is `r`, `o` above 0 or `i` with `a > 0` adds
`log q` and its plain term. A unit that entered at `l > 0`, with a window that
ends or not, adds its plain term alone: `q` cancels in
`[q S(a) - q S(b)] / [q S(l) - q S(r)]`. Running at age 0 adds `log q` alone.

So `L = L_share(f0, its coefficients) + L_life(the life's parameters)`. The two
have no parameter in common and any pair of values is allowed. Therefore:

- `L` has a maximum exactly when both parts have, and it is the pair;
- a fit is short of it by the sum of what each part is short by;
- if either part has no maximum, neither has `L`.

*Rank (reader).* Each part's columns have to be free of mixes on the rows that inform it: the
units from new for the share, the units that worked for the life. With a share by group and a
group that all entered late, or a life by group and a group of zeros only, `L` is the same all
along a line and has no one maximum.

`L_share` is a binomial regression, concave in its coefficients for the logit,
probit and cloglog links. It has no maximum exactly when the covariates separate
the zeros from the rest, or there are none or only zeros.
`L_life` is the plain accelerated failure time regression of the units that
worked, whatever is proven of that (life covariates on the scale alone, log
link; `mu` with the identity link).

**1.2 The Gamma's life, exact failures from new.** With rates `beta_i`, put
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

So `L` is concave on a convex set. Its edges (*reader*, the second): `f0 -> 0` in some group,
`h = kappa_g`; and a rate to 0, `h = -lam_g`, the law "fails at zero or never", which is finite where
a life group has no exact failure and no range with `a > 0`. Lemma 0 applies to both together: `t*`
is the best on the closed set, `m` the slopes there. (Found failed by 1: 3 units, running at 2: 3
units. The best is `kappa = -log 2`, `lam = 0`, with a slope of -3 in `lam`: no maximum.) `L` goes
to minus infinity at the other ends, `kappa_g -> -inf` and `lam_g -> inf`, unless the share group has
only zeros and rows found failed from new, or the life group only zeros, units running at 0 and
rows found failed by some age.

*A flat top (reader).* If all that is known of a `kappa` and a `lam` is from rows at one age `x`
found failed or running, `L` depends on `kappa - lam x` alone, and a whole line is highest. In
general `L` is strictly concave, and has one highest point, only where the mixes of the coordinates
that the zeros, failures, ranges and found-failed rows curve in span them all. The package asks for
that rank before it says "verified".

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

   and if the sign is the other way the limit is beaten. This is for a life without covariates.
   With a grouped life (*reader*) the Exponential and the Gamma have one `h`, so one `m`, a group;
   the LogNormal keeps one. (The package proves this only without covariates on the life.) With
   late entry the Gamma has the edge `alpha = 0` too: section 4.4.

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
With one life for all units (*reader*: not with several, where each life has a `q` of its own and
one that ended early has nothing to hold it down; the package had this wrong, with the shape 33.1
given for a sample that is likelier at 33.2) the same holds with all units as one set (`Y` the last failure of all) and
`sup over c of [sum_E n x's c - sum over those seen to Y of n exp(x's c)]` for the first two; and
with an earlier failure's age as `Y`, a unit that failed later being bounded alone, by
`log b - 1 - y`, and left out of those seen to `Y`.

**3.3b There is a maximum.** Say the ceilings are at most 1e-6 above a fit's `L`, those of the far
shapes below it, and that where a range's ceiling is not below it the ceilings of the edges alone
(`p_g = 1`, or `lam_g = 0`: 3.1 and 3.2 hold for them too) are. Then the points at least as likely as
the fit have shapes in a closed range, and are off the edges; at each shape they are a bounded set,
as `L` is strictly concave in the rest and has a highest point there. So they are inside the model,
closed and bounded, and `L` has a maximum among them. (*Reader:* bounded over the whole range of
shapes too. If such points ran off with their shapes going to some `b`, their directions would have a
limit along which the concave `L` at `b` never falls, against its bounded top set.)

**3.3c What is not exact.** `Q` is found by Newton's method; what the last step promises (at most
1e-13) and 1e-14 of the value are added. That is an estimate of what is missing, not a bound; the slack
allowed is a million times larger.

**3.4 No maximum.** Lemma 1: at every `b` either `P(b)` is below the supremum, or some
multiplier is above 0 and none below. The multipliers at `b`:

- mixture, every share at 1: `m_g(b) = r_g - sum_r n (exp(lam w) - 1)`, `lam` the plain
  fit's, `r / sum w` in each group of the life;
- promotion time, `lam = 0`: `m(b) = sum_E n w - sum_all n H w / 2`, `H = exp(k) w` the
  proportional hazards fit's at that shape.

Bounds for a range of `b`, half as wide as `h` on each side of `b0`:

- *Mixture:* `w_i / sum w = 1 / sum_j n_j exp(b (y_j - y_i))`, whose log is minus a convex function of
  `b`, so below minus its tangent at `b0`: `log H_i(b) <= log H_i(b0) + h |y_i - ybar|`, `ybar` the mean of
  `y` with weights `n w(b0)`.
- *Promotion time, covariates that are numbers:* the fit `c(b)` has no formula. Take `y` from the largest
  age, `d_i = h |y_i|`, `D` the largest, `H_i` the fit's at `b0` and `I = sum n H_i x_i x_i'`. At `c(b0)` and
  another `b` of the range each `H_i` changes by a factor within `e^(+-d_i)`. So the slope in `c` there is
  `sum n H_i r_i x_i` with `|r_i| <= e^(d_i) - 1`, the second derivative is at least `e^-D I`, and the slope's
  length in its units is at most `s = e^(D/2) sqrt(sum n H_i (e^(d_i) - 1)^2)` (a projection is no longer than
  what is projected). A log hazard changes by at most `R_i = e^(D/2) |x_i|_(I^-1)` along a step of length
  1. Along the line to `c(b)` the second derivative falls no faster than `e^(-R t)`, `R = max R_i`, so its
  length `T` has `(1 - e^(-R T))/R <= s`: `T <= -log(1 - s R)/R`. So `H_i(b) <= H_i e^(d_i + R_i T)`, and
  `m(b) >= sum_E n w_i(b0) e^(-d_i) - sum_all n H_i w_i(b0) e^(2 d_i + R_i T) / 2`.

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
cancels, and the row does not move, a running unit's neither: "moves one" is of the rows that depend
on `p` (*reader*).
*All failed*: every `p_i` to 1 is such a shift. *Promotion time*: a shift that moves no exact
failure, raises no running unit's `theta`, lowers none of a row found failed, and keeps every other
range still (*reader*: without the last two it is false; a group with one row, found failed by 5,
goes to minus infinity as its `theta` falls). In windows: `log E`, `E` the unit's cumulative hazard at
its failure, has a log-concave density, and `theta` moves a row's range and its window by the same
amount, so the same shift will do.

**4.2 The life's covariates separate.** Already in the package.

**4.3 A spread to 0: the likelihood has no upper limit.** Not the Exponential. *If some
life `m_i = x_l,i'd` equals the `y` of every exact failure, lies in the closed range of every
other row but the running units whose window does not end, and there is an exact failure, `L` has no
upper limit.* The range is what the row says within its window (*reader*): a unit running at `x` whose
window ends at `r` failed in `(x, r]`, one found failed by `x` that entered at `l` in `(l, x]`. *Proof.* Fix the shares (any `0 < p < 1`, or `theta = 1`) and the coefficients of any
other parameter at 0, give every law the scale `exp(m_i)` (the Gamma's mean) and let its
spread go to 0. The density at an exact failure goes to infinity; a range that holds
`exp(m_i)`, inside or at an end, keeps a probability above a constant; a running unit adds
at least `log(1 - p)`, or `-theta`. A denominator (late entry, a window's end) is at most 1.
So `L` goes to infinity. *Zero-inflated:* the mirror image. Exact failures above 0, running
units and ranges with `a > 0` as a plain regression would need them; a row found failed
from new is free, as it adds at least `log f0`; so are zeros.

So as many failures as the life has free coefficients, if their rows of `X_l` are independent, or one failure age in each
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

**4.6 Others, found by the reader.** The package warns of these after its search; it has no proof.
- *Mixture, no exact failure, spread to 0.* Let the failed rows' ranges share an age,
  `Y` be the last of their ends, and every running unit have been seen to `Y`. With `p' = p F(Y)` a
  failed row adds less than `log p'` and a running unit at most `log(1 - p')`. Two failed in (3, 5], two running at 8: `L < 4 log(1/2)`, approached and never reached.
- *Mixture, every unit entered late*: `p` to 1 and the scale to 0 together, towards a Pareto law with a
  share. Found by search with a LogLogistic; not proven to be the highest.
- *Promotion time, Gamma, every unit entered late*: `alpha` to 0 is a finite edge, `h = -alpha`, and
  Lemma 0 holds there. "Verified" asks for `alpha > 0`, so it is not said wrongly.
- *Promotion time, every window ends*: `theta` to 0 is finite, the plain truncated regression.

## 5. Mixture cure, a covariate that is a number

**5.1 There can be two peaks.** Even for an Exponential with one covariate, on the share alone.
Ten units (`two_peaks_exact.py`, 50 digits: slopes below 1e-56, all curvatures below 0):

| | log-likelihood | share's log odds at `Z = 0`, slope | log mean life |
|---|---|---|---|
| higher | -5.164237 | 0.4405, 0.4574 | -0.9961 |
| lower | -5.543680 | 4.1203, 2.0602 | -0.0151 |

`two_peaks.py` found two in 5 of 346 random samples of ten units, and in 6 of 204 with the
covariate on the life too. So no coordinates make this likelihood concave, and no proof by
concavity alone can cover it. (A check that settles some data and not others is not ruled out.)

**5.2 And it can be highest at an end.** With `c` running off the share becomes a step: 1 on one
side of some value of `Z`, 0 on the other. All failures on the first side and running units on the
second add 0 at best. That limit was above the best peak inside in 7% to 27% of random samples of 12
to 40 units (`missed.py`, before the change below).

**5.3 A ceiling.** At a fixed latency the running rows add `log(1 + S e^a) - log(1 + e^a)`, `a = x'c`:
the first part is convex, so a ceiling needs its chord on cells of every `a`, that is of every share
coefficient, beside the latency's own numbers. With one covariate on share and life that is five
numbers for a Weibull. The majorising bound behind the EM algorithm goes the wrong way: it is below
`L`. Letting every running unit have a share of its own is a ceiling, but one with nothing left of the
running units (each takes 0). Not practical within the cost allowed; not built.

**5.4 What the fit should do.** The package starts once, from the fit without covariates.
`extra_starts.py` compares cheap further starts, all from the package's own answer: log odds `a` at
the mean and a slope of `+-t` per standard deviation of one covariate. Samples left short of the
highest value that any search found (94 fits, four settings): package alone 46; `a = 2, t = 1` 21;
`a = 0, t = 2` 28; `a = 2, t = 4` 9; the first and third together 5. The package now takes the third,
two short searches a covariate; keeps the higher of two peaks; and where the likelihood is higher at an
end than at the peak inside, keeps the peak, calls it a "local maximum" and says so.

## 6. Open

- Mixture with a covariate that is a number: not concave. See section 5.
- LogLogistic, both cure models: no coordinates found. 4.1 to 4.3 hold.
- Life covariates that are numbers (cure models), covariates on a shape.
- Zero-inflated with rows that do not say, an Exponential with no maximum: 1.3 proves it, but the
  package only warns.
- Promotion time with a Gamma or LogNormal whose failure ages are all reproduced by `theta`'s
  covariates: 4.5 is for a Weibull (and a LogLogistic, by the same steps).
- Promotion time with a Weibull where every set of units has one failure age: 3.3 has no bound for
  large shapes.
- Late entry: mixture (`-log(1 - p F(l))` is convex in the natural parameters); promotion
  time with a Weibull (3.1 fails: `+ integral over (0, w(l))` rises). Promotion time with the
  other three is covered by 2.1.
- Ranges and rows found failed from new, in both cure models: `log F` is not concave in
  the natural parameters.
- Zero-inflated with rows that do not say: Weibull (3.1 fails for them), LogNormal, LogLogistic,
  Gamma.
- Mixture with a Weibull, some groups' best share 1 and others' below, no maximum: 3.4 has no
  bound for the multipliers over a range of `b`.

## 7. Tests

Seeds and counts were fixed before each run. `own.py` was written apart from the package.

- `check_zi.py`, 1.1: the joint search against the two parts, 48 samples: equal to 4e-15.
- `check_short.py`, 2.3: 480 samples of 12 units. 479 agree. In the other (`hard_sample.py`) the
  search stopped 1.4e-4 below the limit; in 60 digits the limit is beaten by 1.9e-5 at sigma 22,
  and the rule's slope, 0.0261808, is that of the likelihood.
- The reader's own tests: every sample of one to four rows of ages 1 to 4, exact and running, one
  group: the rule of 2.3 matches a direct search wherever a rule applies and `m` is not 0 (948
  mixture and 780 promotion-time samples); 215 random samples for section 3.
- `check_far.py`, 3.3, after the correction: 672 bounds (seeds 3 and 4), one to three lives, none
  broken.
- The reader on the package's code: 142 proofs and 101 refusals on random samples, none false; 310
  public fits against their own search, none wrong.
- `check_package.py`: what the package says against the search, 1,080 samples of 16 units (seeds 300
  and 301), five laws, three models, six kinds of data. The first run reported two contradictions, both
  from an underflow in `own.py` (`log(1 - exp(-H))` with `H` below the doubles; the exact value there is
  -10^1215505). With that formula corrected and the same seeds: none.
  Seeds 302 and 303, run once on the package as finished: another 1,080 samples, no contradiction.
  The same two seeds again after the merge with the third round and the repair for units looked at at few
  ages (package at b43a83fe1): the same answers, no contradiction. `check_life_package.py`, seed 500, there:
  112 fits, 84 verified, none that the search beats.
