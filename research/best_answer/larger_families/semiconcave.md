# The profile over a shape is concave but for a known function

**The proofs are now in `docs/proofs/larger_families.rst`.** Where the two differ
that page is right: these are the notes that it came from.

Working notes: the arguments behind `_shape_profile`, `_power_law_limit`,
`_generalized_gamma_censored` and `_expo_weibull_maximum`, for a second
reader. No windows (`tl`, `tr`) anywhere here. Rows of every other kind, with
counts or weights.

## 0. Setting

On the log age `y` a member is `u = rho y - a`, `rho > 0`, with a log-concave
density at a fixed shape. A failure adds `log rho + log f(u)`, any other row
the log of the integral of `f` over its range. `N` is the units, `Lam` the
highest log-likelihood over `rho` and `a` at a shape.

Existence rests on section 1 of the README on the research branch: any
parameters whose likelihood stays up have a limit law with a log-concave
density, given test 1 and an exact or interval row. With left and right
censored rows only, the flat laws are the one addition (section 4 there).

## 1. GeneralizedGamma: `L = N c(k) + concave(k, rho, a)`

With `k = 1/Q^2` and `u = k log(G/k)`, `G ~ Gamma(k)`:

    log f(u) = c(k) + u - k (e^(u/k) - 1),   c(k) = k log k - k - log Gamma(k+1).

*Check.* `z = log G = u/k + log k` has the log density `k z - e^z - log
Gamma(k)`. So `u` has `k (u/k + log k) - k e^(u/k) - log Gamma(k) - log k`,
which is the line above.

`k (e^(u/k) - 1)` is the perspective of `e^x - 1`, so jointly convex on `k >
0`. A failure's term less `c(k)` is `log rho + (rho y - a) - k (e^((rho y -
a)/k) - 1)`: jointly concave in `(k, rho, a)`, as `(k, u)` is linear in them.
Another row's less `c(k)` is the log of

    int 1{rho s - a <= u <= rho e - a} e^(u - k(e^(u/k) - 1)) du,

a log-concave function of `(k, rho, a, u)` (the set is an intersection of two
half spaces) integrated over `u`: log-concave in `(k, rho, a)` by Prekopa. ∎

So `Phi(k) = Lam(k) - N c(k)` is concave on `k > 0` (a supremum of a jointly
concave function over some of its variables). `c'' = 1/k - psi'(k+1) > 0`.

This holds the second bound of section 2b of the README (`Lam - N c` never
falls) and adds that it is concave, which is what makes cells wide.

**What is left near `Q = 0`.** `c` curves like `1/(2 k^2)`, that is `N/2` a
square of `log k`. So cells need a width of about `sqrt(gap/N)` in `log k`, and
there are infinitely many between any `k` and the Normal. Hence section 2.

## 2. Next to the Normal, in Q

Take `f_Q` of the standardised log time `w` and a cell `[Qa, Qb]`, `Q > 0`,
`Q <= 1/4`. For three points `x_j = (rho_j, a_j)` near the best at the middle
`Qm`:

1. A row's term `l(Q, w)` is concave in its ends `w`. With `m` its slope at
   `x_j` and `Qm`, `l(Q, w) <= s(m, Q) + m.w` for every `Q` and `w`, with
   equality at `(Qm, w_j)`. Adding `N_e (log rho_j + rho/rho_j - 1)` for the
   failures' `log rho`,

       L(Q, x) <= d_j(Q) + g_j.(x - x_j)   for all x,

   `g_j` the slope of `L(Qm, .)` at `x_j` and `d_j(Qm) = L(Qm, x_j)`.
2. The `g_j` point back at the middle to within `eta`, so for any `x` some `j`
   has `g_j.(x - x_j) <= r^2 (1 + eta)` (docstring of `_shape_profile`). So
   `Lam(Q) <= max_j d_j(Q) + r^2 (1 + eta)` on the whole cell.
3. `d_j'' <= D`, the sum over the rows of a bound on `s''(m, .)`. For the value
   on the cell, `d_j(Qm + t) <= d_j(Qm) + (t/e)(d_j(Qm) - d_j(Qm - e)) + D t (t
   + e)/2` (`d_j - D Q^2/2` is concave), and `d_j(Qm - e) >= L(Qm - e, x_j)` by
   1 at `x = x_j`. So no derivative in `Q` is worked out.

**`s''` for a failure.** `s(m, Q) = c(Q) + m^2 g(m Q)` (`near_normal_q.md`), so
`s'' = c'' + m^4 g''(m Q)`.

**`s''` for another row** is at most the mean over the row's range of the same,
`kappa(t) = c'' + lam(t)^4 g''(lam(t) Q)`, `lam(t)` the slope of `log f_Q` at
`t`, the range being that of the best `w` for `m` at `Q`.

*Proof.* For a density `e^F(p, t)` on the line, `F` concave in `t`, the second
derivative of `log int e^F dt` in the parameters `p` is at most the mean of
`F_pp - F_pt F_tt^-1 F_tp` (Brascamp and Lieb: the variance of `F_p` is at most
the mean of `F_pt F_tt^-1 F_tp` with a minus sign). Take `p = (Q, w)`, `F =
f_Q(t) + P(t - w)` with `P` a smooth concave barrier that tends to 0 for `t >
w` and `-inf` below. Then with `f = f_Q(t)`, `P'' = -b`:

    M_QQ = f_QQ - f_Qt^2/(f_tt - b),  M_Qw = -b f_Qt/(f_tt - b),
    M_ww = -b f_tt/(f_tt - b).

`s''` is the highest over `r` of the second derivative of the term along `(1,
r)` (the term is concave in `w`, and `s` is its supremum less a linear
function). At most the highest over `r` of the mean of `(1, r) M (1, r)'`, at
most the mean of the highest: `M_QQ - M_Qw^2/M_ww = f_QQ - f_Qt^2/f_tt`. The
barrier has dropped out. That is `kappa`, the second derivative of the
conjugate of `f` at the slope `f_t`. An interval has two barriers and the same
end. ∎

**`g''(x) <= max(1, (1-x)^-2)/6`.** `g'' = sum (m-2)(m-3)/(m(m-1)) x^(m-4)`, `m
>= 4`: 1/6 at 0 and rising (all coefficients positive), so at most 1/6 for `x
<= 0`. For `0 <= x < 1` compare with `sum (j+1) x^j / 6`: `(j+2)(j+1)/((j+4)
(j+3)) <= (j+1)/6` for every `j >= 0` (`6 (j+2) <= (j+4)(j+3)`, i.e. `j^2 + j
>= 0`). ∎

**The means** are in the docstring of `_fourths`. With `H` the hazard of `log
G` at `g`: `E[(G-k) p(G)] = E[G p'(G)] + H p(g)` over `G > g`. Over `G < g`
with the weight `(k/G)^2`: the integral is that of the shape `k - 2`, with `q =
k - G`, `J_n` the integral of `q^n` and `D = g^(k-2) e^-g / Gamma(k-2)`:

    J_1 = D + 2 J_0,  J_(n+1) = n (k J_(n-1) - J_n) + 2 J_n + D q_g^n,
    J_4 = (3k^2 + 2k) J_0 + D (3k (1 + q_g) - 2k - q_g^2 + q_g^3).

`J_0 / F` and `D / F` follow from `H`: `F_(k-2)(g) = F_k(g) + (H/g + H (k -
1)/g^2) F_k(g)`. With `k - g <= H` (log-concave) that is `_left`, and at `g =
k`, with `F_k(k) >= 1/2`, the left half of `_centre`. The right half has the
hazard at `w = 0`, `f_Q(0) / int_0^inf f_Q`, which rises with `Q` because
`f_Q(t)/f_Q(0)` falls with `Q` for `t > 0` (`(e^x - 1 - x)/x^2` rises).

## 3. ExpoWeibull

Both statements and proofs are in the module's docstring. Steps a reader may
want:

- `-l'' = r c`: `r = v/(e^v - 1)`, `dr/dz = r (1 - v/(1 - e^-v))`, and `v/(1 -
  e^-v) = v + r`.
- The direction. With `z = u/mu + log mu`: `z' = (u' - (z - log mu) + 1)/mu`
  and `z'' = -2 z'/mu + 2/mu^2 - 1/mu^2` (with `u'' = 0`) `= -2 z'/mu +
  1/mu^2`. The log density of `u` is `f(z) - log mu`. Its second derivative:

      f_mumu + 2 f_muz z' + f_zz z'^2 + f_z z'' + 1/mu^2
        = 2 (l' - f_z/mu) z' - V z'^2 + f_z/mu^2      (f_mumu = -1/mu^2),

  at most `(l' - f_z/mu)^2/V + f_z/mu^2` over `z'`, and `l' - f_z/mu = (r - 1
  + v)/mu = c/mu`. ∎
- The second bound is of `Lam''` at each `mu`, not a joint concavity: it uses
  that the slopes in `rho` and `a` are 0 at the best point. `Lam` is twice
  differentiable: `L` is smooth and strictly concave in `(rho, a)` with a
  highest point, by test 1 and an exact or interval row, or a rise.

  With `z'' = -2 z'/mu + 1/mu^2 + p (z - z_0)/mu^2` the factor by which `z`
  is stretched changes too: `A''/A` gains `p/mu^2`, and the failures' `log rho
  + log A` with it. For a row that is a range the same comes from the change of
  variable in its integral. That is the `p` in `1 + p`.
- `Lam'' <= N (A0 + A1 log mu)/mu^2` gives `Lam - N C` concave for `C(mu) =
  -(A0 + A1) log mu - A1 (log mu)^2 / 2`.

## 4. Small shapes and refusals

`_settled` in `_power_law_limit` (every row kind). It needs a failure at the
cut and every other range to begin before it.

**Open: the cut between two ages, or at the end of a range.** The members next
to the limit are above or below it by something exponentially small in `1/k`
(between) or by a multiple of `k` whose sign needs a second-order term (an
end). `exists` says `None` there, unless a member is found above.

**Open: the ExpoWeibull where the Frechet law is the best limit.** `T(L)`, the
bound beyond `e^L`, falls to the Frechet law's value and is never below it. The
sign `c_1` of the README's section 8 decides near the limit, but its remainder
isn't bounded.

## 5. What was run

- Joint concavity at the middle of random chords: 600 (GeneralizedGamma, all
  rows), 4,000 (ExpoWeibull's density), 30 digits: none broken.
- 36 samples a family (30, 100 and 1,000 rows; failures, running units,
  intervals, all mixed; three laws): every fit proven, within 1e-6. 73 to 307
  shapes for the GeneralizedGamma. The ceiling of section 2b took 700 to
  22,000 for 1e-2 to 1e-4.
- `exists` on 120 small samples (GeneralizedGamma) and 60 (ExpoWeibull)
  against a separate search: no answer contradicted.
- Two faults were found on the way, both in values and not in bounds: scipy's
  incomplete gamma at a denormal argument (0.0012 read as 0), and a search
  that read rounding as a rise. Each claim of a point above a bound was worked
  out again in 60 digits, and the bound was right each time.

## 6. GeneralizedF

`_generalized_f_maximum`. "Yes" is proven where a member is above the
GeneralizedGammas (their ceiling, whose first cell reaches the cut-off laws)
and above every law with two exponential tails.

**Along a ray.** With `p = s1/s` held, `L - N c(s)` is jointly concave in `(s,
rho, a)`. Checked on 25 random samples, three rays each: the second difference
never above -0.0016.

**Across the rays, at any fixed `s`** (used only for `s` to 0). With `h(x) = x
log x - x - log Gamma(x)` and `ht = h - log`:

- `Lam - N (h(s1) + ht(s - s1))` never rises with `s1`;
- `Lam - N (ht(s1) + h(s - s1))` never falls.

*Proof.* With `P = e^z/(1+e^z)`, the slopes in the place and the spread are 0
at the best point: over the units' conditional laws, `mean P = p` and `mean
z (P - p) = 1/s`. The slope in `s1` at fixed `s` is `N (mean z - psi(s1) +
psi(s2))`. Now `z (1 - P) = (1 - P) log P - (1 - P) log(1 - P)`. The first is
concave in `P`, so its mean is at most `(1 - p) log p`. The second is convex,
so its mean is at least `(1 - p) log(1 - p)`. And `mean z (1 - P) = (1 - p)
mean z - 1/s`. So `mean z <= log(p/(1-p)) + 1/s2`, and by symmetry `mean z >=
log(p/(1-p)) - 1/s1`. ∎ (Checked on the same samples: never broken.)

**Open: a ceiling over both shapes, and so "no" and "the fit is it".** The two
facts above bound any bounded set of shapes, though slowly next to a peak.
What is missing is the edge `P = 0`:

- no joint concavity but for a known function can hold across the rays. An
  affine change of `z` with the shapes can hold only one of the two tail
  slopes, `s1` or `s2`, still. The second derivative then grows like
  `e^|z|` in the other tail, against a density that falls like `e^(-s2 z)`;
- no multiple of a GeneralizedGamma's density is above the members next to it,
  as `(1 + x)^-s` falls more slowly than `e^(-s x)`. So the ExpoWeibull's way
  (`_Beyond`) has no counterpart.

A bound with held slopes, as next to the Normal, is the way that is left. The
sign of the slope in `P` at the best GeneralizedGamma (README, section 3)
decides near it, but its remainder isn't bounded.

## 7. Beta4

`_beta4_maximum` has the exact rule for an upper limit. With failures at known
ages alone, or with running units or units found failed beside them, there is
never one. "The fit is the highest of all" is then not possible, because
nothing is.

**What an interior peak can be.** With both shapes at least 1 the density is
log-concave, so section 1 of the README on the research branch applies: the
highest likelihood over those members and their limits (gamma laws of a shape
of at least 1 from either end, and the Normal) is reached. "The fit is the
highest of the members with both shapes at least 1" is a well-posed claim, and
the only one of its kind.

**The same decomposition holds.** With `A = alpha - 1`, `B = beta - 1`, `z =
(x - a)/(b - a) = rho x - c`:

    log density = log rho + [A log(z/A) + B log((1-z)/B)] + C(A, B),
    C = A log A + B log B - log Beta(A + 1, B + 1).

`A log(z/A)` is jointly concave in `(A, z)` (a relative entropy), so `L - N C`
is jointly concave in `(A, B, rho, c)` for every kind of row. `C` is convex: its
second derivatives are `u + s`, `v + s` and `s` off the diagonal, with `u = 1/A
- psi'(A+1)`, `v` the same of `B` and `s = psi'(A+B+2)`, all above 0. So on a
rectangle of shapes `L` is at most the highest over its corners of `N C` plus a
plane. (4,000 lots of 50 chords, and 100,000 points for `C`: none broken.)

**Open.** A bounded set of shapes could be covered so. What is missing is
large shapes, towards the gamma laws and the Normal. For `B` large against
`A^2` a gamma's density times a constant near 1 is above the member's
(`log(1 - z) <= -z`). With `A` and `B` both large there is nothing yet; it needs
section 2's kind of bound in two shapes.

**For the maintainer.** A Beta4 fit with an interior peak says "not proven".
Principle 13 has "local maximum" for a fit on a likelihood with no highest
point.
