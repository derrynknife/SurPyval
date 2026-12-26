# The Gamma and the Beta, any censoring, no windows: when there is a best answer

By a reader, by hand, before seeing what the authors have written. No sample is used.
A row says that its unit failed in `[l, r]`, with a weight `n > 0`; rows that say nothing are left out. The ages run from the
start of the support to its end, both counted as ages here (0 and `inf`; for the Beta 0 and 1). An age *explains* a row if it is in
`[l, r]`, ends included. A row is *one-sided* if it is "failed by `r`" or "still running at `l`". Units *all looked at once, at one age*: every row is
one-sided at the same `t`, some failed and some not.

**Theorem.** *(i) Let some row be an exact failure or an interval. There is a highest point exactly when no one age explains every row.
(ii) Let every row be one-sided, and not all at one age. There is a highest point exactly when some units had failed, some were still running, and*

    mean of y over the units found failed  >  mean of y over those still running,

*`y = log t` for the Gamma, `y = log(t / (1 - t))` for the Beta. (iii) Units all looked at once at one age: a whole curve of parameters is the best.*

(In (ii) the condition contains that no one age explains every row: if one did, `r >= t >= l` for all, and the means could not be so.)

## What is used of the families

**G1.** In `y` the density `g` is strictly log-concave. Gamma, shape `a`, scale `e^eta`: `log g = a (y - eta) - e^(y - eta) - log Gamma(a)`. Beta:
`log g = a y - (a + b) log(1 + e^y) - log B(a, b)`. So `log F` and `log(1 - F)` are strictly concave in `y` (Prekopa).

**G2 (every way to the edge).** *Take parameters that leave every compact set. They have a subsequence along which the law tends to one of*

- *one age `t`, the two ends counted: every range that doesn't hold `t` goes to 0;*
- *flat(p): `F(t)` goes to the same `p` in `[0, 1]` at every `t` inside the support.*

*Gamma.* `a` to a number above 0, `eta` to `-inf` or `inf`: a fixed law moved off, one age at an end.
`a` to `inf`: the mean of `T` is `a e^eta`, its standard deviation a share `1/sqrt(a)` of it: one age, the limit of the mean.
`a` to 0: `F(t) = (1/Gamma(a + 1)) int a e^(a(u - eta)) e^(-e^(u - eta)) du` up to `y`. If `eta` stays below some number (or goes to `-inf`), `F(t)` goes to 1:
the integral without its last factor is `e^(a (y - eta))`, which goes to 1 or more, and `F <= 1`, while the part above `y` is at most `a int_(y - eta) e^(a v - e^v) dv`, to 0. If `eta`
goes to `inf`, the last factor goes to 1 on `u <= y`, and `F(t) = e^(a (y - eta)) (1 + o(1))`; along a subsequence `a eta` tends to `w` in `[0, inf]`, and `F(t)` to `e^-w`, the same
for every `t`. So flat(p) in both.

*Beta.* `a`, `b` both to `inf`: the variance goes to 0, one age. One of them to `inf`, the other to a number or to 0: with `b` to `inf`, `E T = a/(a + b)` to 0; one age at 0, or at 1. Neither to `inf`, one to 0 at least: `B(a, b)` goes to `inf`,
as the integral near that end does. The mass of any `[l, r]` inside `(0, 1)` is a bounded integral over it: it goes to 0. So flat(p), `p` the limit of `F` at one, and then at every `t`.

**G3 (exact failures).** *If the law gathers at one age that misses some row, the log-likelihood goes to `-inf`, exact rows or not.*
If the age is an end, or the law tends to flat(p), every exact row is missed itself: its density goes to 0 and none grows. (Flat: `a g e^...`, a bounded integrand over `Gamma(a)` or `B(a, b)`, to 0. An
end: the law is a fixed one moved off, or the density at a fixed age is at most a power of the growing parameter times an exponential that falls in it.) So a row that is missed goes to 0 and the others stay bounded.
If the age is an inner `t`, the shape `k` grows (`a`, or for the Beta both, in a ratio that tends to `(1 - t)/t`): the density in `y` is at most a constant times `sqrt(k)`, by Stirling's formula at the mode, and a row that is missed has
at most `e^(-c k)`, `c > 0`, by Chernoff's bound (`log T` has the moment generating function `Gamma(a + s)/Gamma(a)` times `e^(s eta)`, and the Beta's `y` is a difference of two such). The second wins over any number of the first. []

## Proof of (i)

*No one age explains every row.* Let the parameters go to the edge. If the law tends to one age, that misses some row: `-inf` by G3. If to flat(p), the row that is exact or an interval goes to 0: its mass or density does, and no other
density grows. So the log-likelihood goes to `-inf` along every way out; it is continuous; so it has a highest point.
*One age `t` explains every row.* If `t` can be chosen strictly inside every range (for "failed by" rows alone the end 0, for running rows alone the other end), laws gathered at `t` have a log-likelihood that goes to 0, and every member is below 0.
If some row is exact, it is at `t`; laws gathered at `t` with `F(t)` held at 1/2 have its density growing without end and every other row at 1/2 or more: no upper limit.
What is left: no exact row, ranges that touch at `t` only, `n_1` ending there and `n_2` starting. For a member with `F(t) = q` each row that ends at `t` has at most `q`, each that starts there at most `1 - q`, any other less than 1. So the
log-likelihood is at most `n_1 log(n_1/n) + n_2 log(n_2/n)`, `n = n_1 + n_2`. Laws gathered at `t` with `F(t) = n_1/n` come as near as one likes. A member has less: some row is an interval, so its probability is
less than `q` or `1 - q` strictly. No highest point. []

## Proof of (ii)

Let `n_1` be the weight of the units found failed, `n_2` that of those running. If one is 0, laws gathered at an end go to 0 and none reaches it: no highest point, and no two means to compare. Let both be above 0, `n = n_1 + n_2`, `pi = n_1/n`, and

    B = n_1 log pi + n_2 log(1 - pi),    the best value of flat(p).

*None without the condition.* Take any member, and the `y*` where its `F` is `pi`; `g > 0` is its density there. By G1 `log F` and `log(1 - F)` lie below their tangents at `y*`:

    log F(y) <= log pi + (g/pi)(y - y*),     log(1 - F(y)) <= log(1 - pi) - (g/(1 - pi))(y - y*),

strictly but at `y = y*`. Summed over the rows, with `n_1/pi = n_2/(1 - pi) = n`, the log-likelihood is at most `B + n g (mean of the failed - mean of the running)`. If the means are not in the order asked for this is at most `B`, and
strictly less, as not all ages are `y*`. And `B` is approached (G2 has the sequences). So the supremum is at least `B` and every member is below `B`: is the supremum more than `B`? No: every member is below it. So it is `B` and not attained.

*There is one with it.* First, some member is above `B`. Gamma: let `a` go to 0 with `eta` such that `e^(-a eta)/Gamma(a + 1) = pi`; `eta` goes to `inf` like `log(1/pi)/a`, so `e^(y - eta)` is far below any power of `a`, and `F(t) = pi (1 + a y) + O(a^2)`. Beta: let `a`, `b` go to 0 with `b/(a + b) = pi`;
the integral of `x^(a-1) (1-x)^(b-1)` up to `t` is `1/a + log(t/(1 - t)) + O(a + b)`, and `B(a, b) = 1/a + 1/b + O(a + b)`, so `F(t) = pi + c y + O(c^2)`, `c = ab/(a + b)`. In both `F = pi + c y + O(c^2)` with `c` to 0 (`c = pi a` for the Gamma), and the log-likelihood is

    B + c (sum_failed n_i y_i / pi - sum_running n_i y_i / (1 - pi)) + O(c^2) = B + c n (difference of the means) + O(c^2),

above `B` for a small `c`. Second, by G2 every way to the edge ends at one age, which misses a row (no one age explains all, as said): `-inf` by G3; or at flat(p), whose value is at most `B`. A sequence that rises to the supremum, which is above `B`, stays in a compact set. []

**(iii)** `F(t)` can be any number in `(0, 1)`, at one parameter for each value of the other, and the likelihood depends on `F(t)` alone. []

## How many peaks

*Failures alone:* an exponential family in its natural parameters, so strictly concave: one. *With any other row:* the log of a row's probability is a difference of two convex functions of the natural parameters. **Open here.**

## With a known hazard ratio

`1 - F` is raised to a power. G1 can fail for the density, so "none without the condition" is not proven by this argument; the rest stands.

# The InverseGaussian's open case, and the inequality `log P - (v + h)^2/4` concave

(If `v = sqrt(lambda)`, `h = sqrt(lambda)/mu`: my `p` and `m` in `passage/reader`.) Used at the edge's best point `(p_0, 0)`, for the `N` rows with a finite end, with the tangents of the running rows, it gives

    l(p, m) <= V(p_0) + m p_0 rise + N (p - p_0 + m)^2 / 4.

With `rise <= 0` this leaves the last term, which is not paid for near `(p_0, 0)` when `rise = 0`. So this inequality with tangents at that one point does **not** close the case. (It is of use for the ceiling of a fit in hand, where the last term is small.) What closes it, if it is true, is for each `(p, m)` with `p > p_0` a
pair `lam`, `nu >= 0` with

    log P_(p,m)(A) - log P_(p_0,0)(A) <= lam d/d(log p) log P + nu d/dm log P   at (p_0, 0), for every kind of row A.

Summed over the rows the right side is `lam * 0 + nu * p_0 rise <= 0`. For exact and running rows `lam = p/p_0 - 1`, `nu = m` do (joint concavity); for "failed by" rows they do not. The programme in `search_no_rise.py` looks for such a pair, by duality. I have none in a formula. Still open.
