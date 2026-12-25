# Regressions on truncated data

What to build from this, and what to leave out: `guide.md`.

## Part 1: units that joined late (exact failures and running units)

**Status:** a full written argument. A second reader checked every section step
by step, with code of their own, and found no error. It covers
WeibullAFT, WeibullPH, GumbelPH and LogNormalAFT, and the accelerated life
models with the same likelihood (Weibull or LogNormal with a log-linear life,
Normal or Gumbel with a linear one). No window ends (`tr`), and no row is left
or interval censored.

**Answer.** The claimed `B` is right for both forms when every unit joined
late. For LogNormal that condition is too narrow: the fit can run to a flat law
although some units were watched from new. The formula below covers that too.

### Setting

Unit `i` was first watched at `l_i` (minus infinity: from new) and failed, or
still ran, at `y_i > l_i`. These are log ages for Weibull and LogNormal, ages
for Gumbel and Normal. `x_i = (1, covariates)`, `D_i = y_i - l_i`, and there is
at least one failure. No column of covariates is a mix of the others and the 1.

The number that the law sees is `z_i(v) = b v + x_i'c`, with `b > 0`. With `h`
the hazard of the standard law and `H` its integral from minus infinity,

    L(b, c) = sum over failures of [log b + log h(z_i(y_i))]
              - sum over all units of [H(z_i(y_i)) - H(z_i(l_i))]

- Weibull, Gumbel ("cloglog"): `h(z) = exp(z)`.
- LogNormal, Normal ("probit"): `h(z) = phi(z) / Phi(-z)`.

This is the likelihood of `y`. That of the age is lower by the failures' sum of
`y` where `y` is a log age. The models' own parameters and `(b, c)` map onto
each other continuously both ways, so both run off together.

A **mix** is `(beta, delta)`, not 0, with `beta >= 0`,
`beta y_i + x_i'delta = 0` at every failure and `<= 0` at every running unit.
The linear programme looks for one.

### Result

| | Weibull, Gumbel | LogNormal, Normal |
|---|---|---|
| there is a mix | no maximum | no maximum |
| no mix, a failure was watched from new | a maximum | a maximum |
| no mix, only running units were watched from new | a maximum | `B` as below, with `x'k <= 0` at those units. A maximum if no `k` does that |
| no mix, every unit joined late | `B = max over k of [sum_F x'k - sum exp(x'k) D]` | `B = max over k of [sum_F log(x'k) - sum max(x'k, 0) D]`, with `x'k > 0` at every failure |
| where `B` is finite | **decided:** a maximum exactly when the slope is above 0 | a slope above 0 proves a maximum. **Decided**, by the same slope, without covariates and where every unit failed. Otherwise the fit has to beat `B`, except in the case of section 3 |
| peaks | one | one without covariates (section 4), and one if every unit failed. Otherwise not proven |

**Without covariates all four have the same test.** If every unit joined late,
there's a maximum exactly when there's no mix and the failures' mean `y` is
above the middle of the time watched, `sum (y^2 - l^2) / (2 sum (y - l))`. If some
unit was watched from new, there's one exactly when there's no mix.

`sum_F` is over the failures, `sum` over all units. With `k` the best one and
`r_i = x_i'k`, the slopes are

- Weibull, Gumbel: `sum_F y - sum exp(r)(y^2 - l^2)/2`
- LogNormal, Normal: `sum_F (y/r + 1/r^2) - sum over r > 0 of [(y^2 - l^2)/2 + D/r]`,
  unless some running unit has `r = 0` exactly. That's common with covariates:
  `max(x'k, 0)` has a corner there, and the best `k` often sits in it. Then `L`
  falls away from `B` (the corner, in section 2), and nothing is decided.

`B` comes with its own proof in numbers, from both sides:

- LogNormal: any `k` that is allowed gives a floor. Any `a_i > 0` at the
  failures and `0 <= p_i <= D_i` at the late running units (`0 <= p_i` at those
  from new) with `sum_F a_i x_i = sum_F D_i x_i + sum p_i x_i` give the ceiling
  `B <= -sum_F (1 + log a_i)`. (Put `sum_F log r_i <= sum_F (a_i r_i - 1 - log a_i)`
  into the formula.)
- Weibull: any `w_i > 0` with `sum w_i x_i = sum_F x_i` give
  `B <= sum w_i (log(w_i / D_i) - 1)`.

### Argument

**0. A mix means no maximum.** Go from any `(b, c)` along the mix. At a failure
`z(y)` stays. At a running unit `z(y)` falls or stays, and so does every
earlier `z`.

- *`beta > 0`.* `log b` grows without end at each failure. Everything else is
  bounded below: `H(z(y)) - H(z(l))` is at most `H(z(y))`, which doesn't grow.
  So `L` has no upper limit. (A single row may lose on the way: with late
  entry, "no row ever loses" isn't true.)
- *`beta = 0`.* Failures don't change. At a running unit both ends move down by
  the same amount, and `H(z(y)) - H(z(l))` is the integral of the rising `h`
  over an interval of fixed length, so it falls, strictly if the unit moves.
  Some unit does move, or `x_i'delta = 0` for all and the columns are aliased.
  So every `(b, c)` is beaten.

From here on there is no mix.

**1. Weibull and Gumbel.** Put `k = c + (log b, 0, ...)`. Then

    L = sum_F (x'k + b y) - sum of the integral over (l, y) of exp(x'k + b v) dv

This is concave in `(k, b)`, strictly: along `(kappa, beta)` its second
derivative is 0 only if `x_i'kappa + beta v = 0` on whole intervals for every
unit, so `beta = 0` and the columns are aliased.

*No way out in `b >= 0` other than its edge.* A concave closed function whose
set `L >= t` is unbounded has a ray along which it never falls, from every
point (Rockafellar 1970, theorem 8.7). Along `(kappa, beta)`, `beta >= 0`,
put `m_i = beta y_i + x_i'kappa`. If some `m_i > 0`, that unit's integral
grows exponentially and beats every linear term. So all `m_i <= 0`. Then the
integrals can only shrink towards 0, so what `L` gains from them is bounded,
while the failures add `t` times the sum of their `m_i`. `L` never falls only if
that sum is 0, so each `m_i` is. That's a mix.

*Some unit from new.* Its integral is `exp(x'k + b y)/b`, which goes to infinity
as `b` goes to 0 with `k` bounded. So `L` is minus infinity on the edge `b = 0`,
the sets `L >= t` are closed, bounded and away from the edge, and there's one
maximum.

*Every unit late.* `L` is finite and continuous on `b >= 0`, the edge included.
(The second reader's bound in part 2 gives this step with a rate.)
A sequence that runs off either leaves every bounded set of `(k, b)`, and `L`
goes to minus infinity, or it goes to the edge with `k` bounded, and `L` goes to
`L(k, 0)` for some `k`. So `B` is the largest `L(k, 0)`. It's attained in `k`
and approached from inside.

*Decision.* At the best `k` the slope in `k` is 0. So if the slope in `b` is
above 0, nearby points beat `B` and there's a maximum. If it isn't, concavity
gives `L <= B` everywhere, and `L < B` for `b > 0` because it's strict: there's
none.

**2. LogNormal and Normal.** Three facts about the Normal's hazard: it rises;
`max(z, 0) <= h(z) <= max(z, 0) + 1`; and `log h(z) <= -z^2/2` for `z <= 0`.

Take any sequence that runs off: it leaves every closed and bounded set in
`b > 0`. Let `N` be the length of `(b, c)`, and `f` the number of failures.
Pass to parts of the sequence so that everything named below has a limit. As
`z_i(y_i) <= M N` for a constant `M`, a failure adds at most `log(b (M N + 1))`,
and a running unit at most 0.

- **`N` bounded.** Then `b` goes to 0, each failure adds at most
  `log(b (M N + 1))`, and `L` goes to minus infinity.
- **`N` without end.** Let `(b, c)/N` go to `(beta, delta)` and put
  `m_i = beta y_i + x_i'delta`.
  1. *A failure with `m_i < 0`.* It adds at most `log b - m_i^2 N^2 / 8`. The
     others add logarithms of `N`. Minus infinity.
  2. *`beta > 0` and a unit with `m_i > 0`.* Over a last stretch of its time,
     of fixed length, `z >= m_i N / 2`, so it loses at least a constant times
     `b N`, which is of the order of `N^2`. Minus infinity.
  3. *`beta = 0` and a unit from new with `m_i > 0`.* It loses at least
     `z(y)^2 / 2`, of the order of `N^2`, while the failures add logarithms of
     `N`. Minus infinity.
  4. *`beta = 0`, no failure below 0, no unit from new above 0, and a late unit
     with `m_i > 0`.* As `b/N` goes to 0, `z >= m_i N / 2` over all of its time.
     So it loses at least a constant times `b N`, while the failures add at most
     `f log(b (M N + 1))`, which is at most `f log((M + 1) b N)` as `N >= 1`. That's
     minus infinity if `b N` goes to 0 or to
     infinity. Otherwise `b N` has a limit above 0: then `b` goes to 0, `b c`
     goes to some `k` that isn't 0, and this is the flat limit below.
  5. *None of these.* Then `m_i = 0` at every failure and `m_i <= 0` at every
     running unit. That's a mix.

*The flat limit: `b` to 0 and `b c` to `k`.* The hazard per unit of `v` is
`b h(b v + x_i'c)`. By the second fact it goes to `max(x_i'k, 0)`, evenly over
any bounded interval. So:

- a late unit loses `D_i max(x_i'k, 0)` in the limit;
- a late failure adds `log(x_i'k)`, or minus infinity if `x_i'k <= 0`;
- a unit from new with `x_i'k > 0` loses without end, and one with
  `x_i'k <= 0` loses 0 or more;
- a failure from new adds at most `log b` and a constant: minus infinity.

With `Q(k)` for the formula in the table, `L` can't be brought above the
largest `Q`. It can be brought to it:

- For a `k` with `x_i'k < 0` at the units from new, take `c = k/b`: they lose
  nothing in the limit.
- If `x_i'k = 0` at some of them, a `k` beside it does. There is a `k'` with
  `x_i'k' > 0` at the failures and `x_i'k' < 0` at every unit from new:
  otherwise (Motzkin) weights `>= 0`, not all 0, make the weighted `x` of the
  units from new equal to a weighted sum of the failures' `x`. Those on the units
  from new aren't all 0, or a weighted sum of the failures' `x` would be 0, which
  the 1 that every `x` starts with rules out. At the `k`
  that is allowed the first side is `<= 0` and the second `>= 0`, so the
  failures' weights are 0. Then a weighted sum of the units' `x` is 0, and the 1
  rules that out too. Now go from `k` a little towards
  `k'`; `Q` is continuous.

`Q` is concave and has a highest point: along a ray on which it never falls no
late unit's `x'k` may rise and no failure's fall, and that's a mix again. So
`B = max Q`. If a failure was watched from new, or no `k` is allowed, every way
out goes to minus infinity, `B` is minus infinity, and there's a maximum.

*The slope.* For large `z`, `h(z) = z + 1/z + O(1/z^3)`. If no `r_i` is 0, then
along `c = k/b` with the best `k`

    b h(b v + r/b) = r + b^2 (v + 1/r) + O(b^4)   for r > 0, and next to nothing for r < 0
    L = B + b^2 * slope + O(b^4)

So a slope above 0 puts `L` above `B` somewhere, and there's a maximum.

*The corner* (from the second reader). Let some late running units have `r = 0`
at the best `k`, and no unit from new. Move `k` by `b kappa`. To first order

    L = B + b * sum over r = 0 of [p z - D h(z)],    z = x'kappa

where the `p` in `[0, D]` are the pulls that hold `k` in the corner:
`sum_F x/r - sum over r > 0 of D x = sum over r = 0 of p x`. As
`h(z) > max(z, 0)`, every term is below 0. So `L` comes up to `B` from below
there. That doesn't rule out a maximum further in. On 60 samples `(L - B)/b` at
`b` = 1e-6 agreed with this to 1e-4 (`corner.py`).

*Every unit failed.* A failure's density on `(l, infinity)` is that of an
exponential family in `(v, v^2)`:

    exp(-s y^2/2 - u y) / integral over v > l of exp(-s v^2/2 - u v) dv,   s = b^2, u = b x'c

Its log is concave in `(u, s)`, so `L` is concave in `(b c, b^2)`, strictly
because the columns aren't aliased. That also holds on the edge `s = 0` where
`u > 0`, and there it is `Q`. As in 1, the slope decides both ways, and there's
one peak.

**3. LogNormal and Normal: no maximum when the failures come early.** Let every
unit be late.

*Without covariates.* Let `n(v)` be the number of units being watched at `v`,
`T` its integral (the sum of the `D_i`), `ybar` the failures' mean `y`, and
`mu` the mean of `v` with weight `n(v)`, the middle of the time watched. Every
law of the family has a hazard `a(v) = b h(b v + c)`, and

    L = sum over the failures of log a(y) - integral of n(v) a(v) dv

The Normal's `h` rises, `h` is strictly convex, and `log h` is concave (below).
So if `ybar <= mu`:

    mean over the failures of log a(y)  <=  log a(ybar)      log a is concave
                                        <=  log a(mu)        a rises
                                        <   log A            a is strictly convex

with `A` the mean of `a` with weight `n(v)`. So `L < f log A - T A`, and that is
at most `f log(f/T) - f = B`. No law of the family reaches `B`: no maximum.

If `ybar > mu`, the slope is `T (ybar - mu) > 0`, and there's one. So this
decides every sample. It needs nothing of the Normal but the three facts, and
holds for any law on this scale whose hazard rises, is convex and is
log-concave. A logistic's hazard isn't convex, so it isn't one of them.

*The three facts* (Sampford 1953). With `g = h - z`: `g > 0`, `(log h)' = g` and
`h' = h g > 0`. `g' = h g - 1` is minus the variance of a Normal cut off on one
side, so `log h` is concave. `h'' = h (g^2 + g')`. Put `q = g^2 + g'`. Where
`q = 0`, `q' = -2 g^3 < 0`, so `q` can cross 0 only downwards, once. For large `z`,
`q` is about `2/z^4`, above 0. So it never crosses, and `h` is convex.

*Covariates that only name groups* (as many different rows of covariates as
columns). Then each group has its own `k`, and `B` is the sum of the groups'
own. With no mix each group has a failure. If the failures come early in this
sense in every group, each group's part of `L` is below its part of `B`: no
maximum. If they do in some groups only, it isn't decided: that's the first
example below.

**4. LogNormal and Normal without covariates: one peak.** Exact failures and
running units, joined late or watched from new, in any mix. `L` has at most one
stationary point with `b > 0`, and if it has one, that's the maximum.

*First, to one inequality without data.* `n(v)` is the number of units watched at
`v`, `g = h - z` as in section 3, so `(log h)' = g`.

- For a fixed `b`, `L` is strictly concave in `c`: `log h` is concave, `h` is
  strictly convex. It falls without end both ways, so there's one best `c(b)`,
  and it moves smoothly with `b`. Let `p(b) = L(b, c(b))`. Its stationary points are
  those of `L`. If `p'' < 0` at each of them, there's at most one, `p` rises before
  it and falls after it, and it's the maximum.
- At a stationary point take `b v + c` as the new `v`. That changes `L` by a
  constant, and puts the point at `b = 1`, `c = 0`. `p''` is the second derivative
  of `L` along `(1, zeta)` for some `zeta`. With `a = -zeta`, `t = 1 + (v - a) g` and
  `q = 1 - (v - a)^2 g'`, it is

      sum over the failures of (-q) - integral of n h (t^2 - q) dv

- That the point is stationary says, for every mix `w` of `g` and `1 + v g`,

      sum over the failures of w = integral of n h w dv

- So `p'' < 0` if some `w` has `-q <= w <= t^2 - q` for all `v`, equal at one `v` only.

*Coordinates.* Let `M = 1/g`, `N = M'`, `e = M^2 (1 - N)/(1 + N)`, `x = v + M`, and let a dot be
the derivative in `x`, which is `1/(1 + N)` times that in `v`. From `g' = g^2 + v g - 1`:

    N = M^2 - v M - 1        M N. = N - e        M e. = 2 e (e - N^2)/(1 - N^2)

With `K = M (1 + N)`, `K. = 2 N - e`. As `v` runs over all numbers so does `x`, because
`x' = 1 + N > 0`. So there's a `v0` with `x(v0) = a`. A 0 marks a value there. Take the
`w` that touches `-q` at `v0`. With `tau = x - x0`, `t = g tau`, and

    w + q = g Lambda,    t^2 - q - w = g (tau^2/M - Lambda),
    Lambda = K - K0 - K0. tau - 2 tau (N - N0) + tau^2 N/M

So what has to be shown is `0 < Lambda < tau^2/M` for `tau` not 0.

*Facts about the curve.* Each is shown the same way: at any `v` where the quantity
is 0 it is falling, so once it's below 0 it stays there; but for large `v` it's above
0. (For the second fact, rising in place of falling and 1 in place of 0.) From the
series of `h`, with `u = 1/v`: `1 - N = 2u^2 - 18u^4 + ...`,
`N' = 4u^3 - ...`, `e - N^2 = 8u^4 - ...`, `Y = 48u^6 - ...`.

1. `N > 0`: `N = -g'/g^2`, and `-g'` is a variance.
2. `N < 1`: where `N = 1`, `N' = 2/M > 0`.
3. `N' > 0`: where `N' = 0`, and only there (`M^2 = N (1 + N)/(1 - N)`), `N'' = -2 N (1 - N) < 0`. So
   `0 < e < N`.
4. `e > N/2`: where `e = N/2`, `M (e - N/2). = -N (3 N^2 - 2 N + 1)/(4 (1 - N^2)) < 0`.
5. `e > N^2`: where `e = N^2`, `e. = 0` and `(N^2). > 0`. So `e` rises, and
   `K.. = 2 N. - e. < 2 N.`.
6. `K.. > 0`: `M K.. = 2 Y/(1 - N^2)` with `Y = (N - e)(1 - N^2) - e (e - N^2)`, and where
   `Y = 0`, `Y. = -N. [(1 - N^2) + 4 e (1 - N)] < 0`.

*`Lambda < tau^2/M`.* With `s = x0 + theta tau`,

    tau^2/M - Lambda = tau^2 (1 - N)/M
                       + tau^2 * integral over theta from 0 to 1 of [2 N.(s) - (1 - theta) K..(s)]

and both parts are above 0, by 2 and by 5 and 6.

*`Lambda > 0` for `v > v0`.* As `K` is convex in `x`, `Lambda >= tau (tau N/M - 2 (N - N0))`.
With `P = M/N`, the bracket times `P` is `W(v) - W(v0)`, where
`W = v - M + 2 N0 P`. And `W' = 1 - N + 2 N0 P'`, `P' = 1 - (1 + N)(N - e)/N^2`. If
`P' >= 0`, `W' > 0`. If `P' < 0`, `N0 < N` gives
`W' > 1 - N + 2 N P' = (1 + N)(2 e - N)/N > 0` by 4. So `W` rises.

*`Lambda > 0` for `v < v0`.* Let `sigma = x0 - x > 0` and

    T = P Lambda = sigma^2 + 2 sigma M - P B,    B = K0 - K + e0 sigma > 0

Near `v0`, `Lambda` is about `tau^2 e0 (1 - e0)/(M0 (1 - N0^2))`, so `T > 0` just below `v0`. If
`T` were 0 somewhere below, then at the first such `v` going down `T' >= 0`. But
`T' < 0` wherever `T = 0`:

- `T' = C - P' B` with `C = -2 (sigma + M) - 2 M N + P (1 + N)(2 N - e + e0)`.
- `T = 0` and `K0 - K >= sigma K.` give `sigma >= P (e0 - e)`. (*)
- Put (*) into `C`: `C <= -sigma (1 - N) < 0`.
- If `P' >= 0`, `T' <= C < 0`.
- If `P' < 0`, let `f = -P'`. As `1 + P' = M h (1 - N)/N^2 > 0`, `f < 1`. So
  `T' = (1 - f) C + f (C + B)`. Two identities, `M0 N0 - v0 = (1 - e0)(M0 - v0)` and
  `P + v = h (1 + N)/N`, give exactly

      C + B = (1 - e)(P + v) - (1 - e0)(P - v + 2 v0)
            = (e0 - e)(P + v) - 2 (1 - e0)(v0 - v)

  So

      -T' >= (1 - f)(1 - N) sigma - f (e0 - e)(P + v) + 2 f (1 - e0)(v0 - v)

  By (*) and the form of `1 - f`, the first term is at least
  `(e0 - e)(P + v) P^2 (1 - N)^2/(1 + N)`. And `P^2 (1 - N)^2/(1 + N) >= f` is the same as
  `2 e >= N`, which is 4. So `-T' >= 2 f (1 - e0)(v0 - v) > 0`.

So `Lambda > 0`, and the proof is complete. `one_peak_check.py` checks each identity
by algebra, the series, and the inequalities at many points in 60 digits.
`one_peak_count.py` counts the changes of sign of `p'` for 7,673 samples, many of
them made awkward (units that join in clumps, very short and very long
stretches): never more than one, and always from rising to falling.

*What it's good for.* With sections 2 and 3, plain LogNormal and Normal fits to
such data are settled whole: the data say whether there's a maximum, and any
stationary point is it. To place it for certain, two values of `b` are enough, one
with `p' > 0` and one with `p' < 0`: the maximum lies between them.

### What doesn't follow

- **LogNormal with running units, slope not above 0.** Nothing is decided. Six
  units, one covariate (`examples.py`): `B` = -0.980666, slope -0.092, and yet
  `L` = -0.975149 at `b` 1.087, `c` (0.353, -3.325), in 50 digits.

  | Z | first watched | last seen | |
  |---|---|---|---|
  | 0 | 3 | 5 | failed |
  | 1 | 10 | 11 | failed |
  | 1 | 11 | 28 | running |
  | 0 | 6 | 8 | failed |
  | 1 | 9 | 13 | running |
  | 0 | 10 | 12 | failed |

- **How many peaks LogNormal has with covariates and running units.** Open. The
  argument of section 4 doesn't work there: units with different covariates sit
  at different places on the curve.
- **"Every unit joined late" as the condition for LogNormal.** Three failures at
  11, first watched at 10, 10 and 9, with Z = 0, 1, 0, and one unit with Z = 2
  watched from new and still running at 20. The search runs to `b` = 4e-12 and
  stops just under `B` = 2.807207. For Weibull the unit from new rules that out.

### Checks

`test_late.py` compares `B` and the verdict with a search that knows neither.
The seeds and counts in `jobs.txt` were fixed before the run. The likelihood
agrees with mpmath to 3e-15 on 300 random cases, `b` down to 1e-4 and `c` up to
1e4. On 2,183 values of `B`, with 0 to 3 covariates, the floor and the ceiling
are within 4e-14 of each other, relatively (`test_b.py`). Both are in ordinary
floating point.

780 samples of 3 to 10 units: 60 without a covariate, 360 with one, 360 with two;
in 240 of them about a fifth of the units were watched from new. Nothing
disagreed.

| | Weibull form | LogNormal form |
|---|---|---|
| a mix: refused | 76 | 76 |
| a maximum, every way out falls | 179 | 174 |
| a maximum, slope above 0 | 420 | 374 |
| none, by the slope | 105 | 14 (every unit failed) |
| none, early in every group (section 3) | – | 14 |
| has to beat `B`: some fit does | 0 | 43 |
| has to beat `B`: none found that does | 0 | 85 |

- Wherever a maximum was claimed, the search found a point above `B`. Wherever
  the slope said none, it found no such point.
- The search beyond a distance `R` (`b <= 1/R`, or a coefficient beyond `R`)
  came within 0.008 of `B` at `R` = 1,000 and 0.00008 at 100,000 for Weibull,
  and within 0.0006 and 0.00000006 for LogNormal. That is 1/R and 1/R^2, as the
  argument has it.
- Where `B` is minus infinity, what lies far out was at least 6.6 below the best.
- Of the 85 LogNormal samples with a running unit at `r = 0`, 40 have a point
  above `B`. Of the 43 others with no rise, 3 do.
- Without covariates every one of the 60 samples was decided. Section 3 alone,
  with 1 to 3 groups (`groups.py`): 224 samples refused, and no search came above
  `B`.

A random test can show an error. It proves nothing.

### Files

- `late.py`: the likelihood, the programme, `B` from both sides, the slope and
  the verdict.
- `test_late.py`, `jobs.txt`: the random test. `test_b.py`: the likelihood
  against mpmath, and the width of `B`.
- `examples.py`, `example_no_rise.py`: the examples above, and the search that
  found the first.
- `corner.py`, `groups.py`: the corner, and section 3 against a search.
  `one_peak.py`, `one_peak_check.py`, `one_peak_count.py`: section 4, its inequality
  at many points, its steps, and the count of stationary points.
- Part 2: `ranges.py`, `test_ranges.py`, `jobs_ranges.txt`, `test_ranges_b.py` and
  `example_ranges.py`, in the same order.
- Part 3: `logistic.py`, `test_logistic.py`, `jobs_logistic.txt` and
  `example_logistic.py`. They need python-flint.
- Part 5: `windows.py`, `test_windows.py` and `jobs_windows.txt`.
- Part 6: `weibull_windows.py` (python-flint), `test_weibull_windows.py`, `test_weibull_groups.py`,
  `jobs_weibull_windows.txt`, `example_weibull_windows.py`, and `check_against_certify.py` with `jobs_certify.txt`.
- Part 7: `range_windows.py` (python-flint), `test_range_windows.py`, `jobs_range_windows.txt`,
  `check_bounds.py` and `example_range_windows.py`.
- `guide.md`: which parts to build into the package, and `cost.py`: what they cost.
- Part 4: `seen.py`, `test_seen.py`, `jobs_seen.txt`, `tally.py`, `rises.py` and
  `example_corrections.py`.
- `scale.py`: the same samples in other units and from other origins. `ties.py`: samples next to a tie, and next to a
  mix.

### Using it

- One convex problem in as many numbers as there are covariates and a constant.
  No splitting into groups is needed.
- The programme has to come first. With a mix, `Q` has no highest point.
- A WeibullPH unit whose covariates change is several late units, one for each
  stretch. That holds for the hazard models only.

## Part 2: found-failed and interval rows as well

**Status:** a written argument. A second reader redid every step, with code of their
own, and found it right; two points they asked for are in the text now, and the case
marked "from the second reader" is theirs. The section on rising convex hazards was read
later, and so were the repairs of its numbers. At least one failure is exact, and no
window ends.

A row now says that the unit failed after `s` and by `e`, and was first watched
at `l <= s`. `s = e` is an exact failure, `e` infinite a running unit, and `s = l`
a unit found failed by `e` with nothing else known. With `w = s - l` and `E = e - s`
the row's likelihood is

    exp(-(hazard over l to s)) * (1 - exp(-(hazard over s to e)))

or, for an exact failure, the first factor times the hazard at `s`.

A **mix** is now `(beta, delta)`, not 0, `beta >= 0`, with `beta s + x'delta = 0`
at every exact failure, `<= 0` at the `s` of every row that survived a stretch
`(l, s)`, and `beta e + x'delta >= 0` at the `e` of every other row that failed.

### Result

- **A mix: no maximum**, in both families.
- **No mix, and some unit watched from new has an exact failure or an interval
  that starts after age 0: a maximum.**
- **No mix, and every unit joined late:** `B` is again one concave problem.
  - Weibull, Gumbel, with `r = exp(x'k)`:
    `sum_F x'k - sum w r + sum_J log(1 - exp(-E r))`
  - LogNormal, Normal, with `r = x'k`:
    `sum_F log r - sum w max(r, 0) + sum_J log(1 - exp(-E r))`, with `r > 0` at every
    row that failed

  `sum_J` is over the rows that failed between `s` and `e`.
- **A slope above 0 at the best `k` proves a maximum,** if that `k` is finite and,
  for LogNormal, no unit has a rate of exactly 0 there. That includes units from
  new that were found failed: such a unit keeps a chance below 1, so `L` doesn't
  even come near `B` along `c = k/b`. `slope()` in `ranges.py` has the formula. A slope below 0 proves nothing, for Weibull too: with these
  rows `L` isn't concave.
- **No maximum, without covariates, if the flat law is the best of all laws whose
  hazard rises and is convex.** That's a check of one function of one number, and
  it settles most of the rest (below).
- Otherwise the fit has to beat `B`.
- **Units watched from new that were seen once.** *Running only:* a maximum for
  Weibull; for LogNormal the problem above with `r <= 0` there. *Found failed, and
  none running, Weibull:* `B` is the late rows' own, as if the others weren't there
  (from the second reader). *Found failed, LogNormal:* the problem above with
  `r >= 0` there, as long as some `k` keeps all of these off 0. *Open:* otherwise,
  and Weibull with both kinds from new and covariates.

### Argument

What part 1 says of exact failures and of surviving a stretch stays as it is.
New are the factors `P = 1 - exp(-(hazard over s to e))`.

**A mix.** `z(s)` falls or stays and `z(e)` rises or stays. If `s = l`, `z(s)` may
rise, but then the stretch moves up and gets no shorter. Either way the hazard
over it, the integral of the rising `h` from `z(s)` to `z(e)`, rises or stays, and
so does `P`. If `beta > 0`, each exact failure adds `log b` without end and the
rest is bounded below. If `beta = 0`, an interval row doesn't move, a unit found
failed rises, and a running one gains: every `(b, c)` is beaten.

**Ways out, no mix.** `log P <= 0`, so these rows never help: every upper limit of
part 1 stays. The one new case is a row with `m = beta e + x'delta < 0`. As
`P` is at most the hazard over the stretch, and the hazard is greatest at `e`,
`log P` is at most a logarithm of `N` less `m^2 N^2 / 8` (LogNormal) or less
`|m| N / 2` (Weibull). Minus infinity.

For Weibull `L` isn't concave now, so the ways out go case by case, with
`N` the length of `(b, k)` and `(beta, kappa)` its direction. An exact failure adds
at most `log b` (if `b > 1`) and a constant.

1. An exact failure with `m < 0` loses at least `|m| N / 2`.
2. A row with `m > 0` at an `s` that it survived to, or at an exact failure,
   loses exponentially in `N`.
3. A row with `m < 0` at its `e`: as above. For a unit from new this needs `b` to
   stay away from 0, because its hazard is `exp(x'k + b e)/b`. With `b` going to 0
   the cases "from new" below take its place.
4. None of these: a mix.

So `(b, k)` stays bounded, `b` goes to 0, and `L`, which is continuous there when
every unit is late, goes to its value on the edge.

For LogNormal the cases of part 1 and the new one leave only the flat limit,
where the hazard over `s` to `e` goes to `E max(x'k, 0)`, or a mix.

**`B` is a concave problem.** `log(1 - exp(-E r))` is concave in `r`, and in
`log r`. The highest point exists because a ray on which nothing falls is a mix.

**From new.** An exact failure adds at most `log b` and a constant. An interval
that starts after age 0 has a chance of at most a constant times `b E`. So `L`
goes to minus infinity as `b` goes to 0, whatever `c` does, and the other ways
out are as above.

*Seen once, Weibull, running only.* As `b` goes to 0 such a unit needs
`x'k <= log b` and a constant, or it loses without end. If `k` stays bounded
that fails. If it doesn't, its direction is a mix with `beta = 0`.

*Seen once, Weibull, found failed and none running* (from the second reader). `B`
is the highest `Q(k)` over the late rows alone.

- *Not above.* The rows from new add at most 0. Let `V` be the largest `|v|` in the
  late rows and `k'` be `k` with `b V` taken off its first number. As
  `exp(-b V) <= exp(b v) <= exp(b V)`, and `log(1 - exp(-E r))` has a slope of at most 1
  in `log r`,

      L(b, k) <= Q(k') + 2 (f + j) b V

  with `f` exact failures and `j` late rows that failed between `s` and `e`. That
  holds for every `k`, so also when `k` runs off as `b` goes to 0.
- *Reached.* For a fixed `k`, the chance `1 - exp(-exp(x'k + b e)/b)` goes to 1.
- *The slope* is that of the late rows. If covariates separate some of the late
  rows once the others are gone, the highest `Q` lies at infinity: those rows
  become certain, `B` is the rest's own, and the slope says nothing.

1,252 samples of this kind, 1,034 of them without a mix: the search never came
more than 0.00006 above `B`, nor stopped more than 0.00000001 below it
(`from_new.py`, seeds 1 and 2).

*Seen once, LogNormal.* With `c = k/b` a unit with `r > 0` is found failed for
certain in the limit, and one with `r < 0` runs for certain. If some `k` has all
of them on their right sides, `Q` is approached as in part 1.

### No maximum: the flat law against every rising convex hazard

The second reader redid this proof and found it right, and the numbers wrong (below).

No covariates, every unit late. Written with the hazard `a(v)` per unit of `v`,

    L = sum_F log a(y) - sum of the integral of a over (l, s)
        + sum_J log(1 - exp(-(integral of a over (s, e))))

which is concave in the function `a`. Both families have `a(v) = b h(b v + c)` with
`h` rising and convex. On the ages in the data, from `m` to `M`, every such `a` is a
constant `>= 0` plus a sum, with weights `>= 0`, of functions `max(v - u, 0)` with `u`
from `m` to `M`. At the best flat law, with rate `r`, the slope of `L` in the constant
is 0. The slope in the weight of `u` is

    K(u) = sum_F max(y - u, 0)/r
           - sum of the integral of max(v - u, 0) over (l, s)
           + sum_J [integral of max(v - u, 0) over (s, e)] / (exp(E r) - 1)

If `K(u) <= 0` for every `u`, no step towards a rising convex hazard gains
anything, and because `L` is concave no such hazard beats the flat one:
`L <= B`. It's below `B` if `K` is below 0 anywhere, because `h` is strictly convex
and gives weight to every `u`. So there's no maximum.

`K` is a quadratic between two neighbouring ends of rows, so its highest value is
found exactly (`convex()` in `ranges.py`). `K(m)` has the sign of the slope. `K` can
only stay `<= 0` if the oldest age belongs to a unit still running. `K(M) = 0` always:
on the last stretch `K` is a number times `(M - u)^2`, and that number's sign decides.

*In numbers.* `K` grows with the square of the ages' unit, so a fixed margin can't
tell a small `K` from rounding. An earlier version had one, and said "none" where
there's a maximum, for ages in a small unit or far from 0. Now the ages are put on
[0, 1] first (`Rows.unit()`), log ages are taken as `log(1 + (x - m)/m)`
(`of_ages()`), the margin is a share of the size of the terms, and it's "none" only if
`K` is below 0 by more than that everywhere but at `M`. Within the margin nothing is
claimed. The slope tests of parts 1, 2, 4 and 5 go by the same rule.

*Near a tie* (from the second reader, `ties.py`). Two things made the slope less exact
than the margin of 1e-10 allows. The search for the best `k` compared values of `L`,
whose rounding hides the last steps, and stopped with the rate up to 2e-9 off. It takes
those steps in full now, and the rate is right to 1e-15 or so. And a very short stretch,
1e-8 of the whole width, say, makes the slope less exact by itself. The margin now grows
with 1e-15 over the shortest stretch. One made-up sample had got a wrong "maximum" that
way; it's "compare" now.

With an exact failure `K` can't be 0 throughout. Without one it can, and then laws of
the family may have the value `B` itself. (In numbers that's "0 to within rounding". So
near a tie the verdict "many" isn't proven.) If all failures share one stretch `(s, e)`,
a whole curve of laws does. Otherwise it isn't told.

With exact failures and running units only, section 3 of part 1 is stronger: there
`K(m) <= 0` is enough.

### The slope settles one side only

20 units watched from 1.5 and found failed by 80; 100 watched from 12 and still
running at 33; one watched from 11 and found failed by 30; one watched from 1.5
that failed at 61 (`example_ranges.py`). `B` = -35.5822 for both families.

| | slope | best found | at `b` |
|---|---|---|---|
| Weibull | -7.16 | -5.3073 | 7.75 |
| LogNormal | -45.9 | -6.9099 | 5.09 |

### Checks

The likelihood agrees with mpmath to 6e-9 or better, `b` down to 1e-9 and `c` up to 1e9,
and its slopes to 1e-11 on milder cases (`test_ranges_b.py`). On data without these rows
`B` is that of part 1 (564 cases). Seeds and counts are in `jobs_ranges.txt`, fixed
before the run.

600 samples of 3 to 10 rows: 120 without a covariate, 240 with one, 240 with two;
in 180 of them about a fifth of the units were watched from new.

| | Weibull form | LogNormal form |
|---|---|---|
| a mix: refused | 50 | 50 |
| a maximum, every way out falls | 113 | 114 |
| a maximum, slope above 0 | 337 | 270 |
| none, the flat law is best of all rising convex hazards | 20 | 20 |
| has to beat `B`: some fit does | 0 | 40 |
| has to beat `B`: none found that does | 77 | 106 |
| open | 3 | 0 |

- Nothing disagreed. Wherever a maximum was claimed the search found a point
  above `B`, and nowhere that none was.
- The search beyond a distance of 100,000 was never more than 0.00007 above `B`
  for Weibull and 0.0000001 for LogNormal, and came within 0.00007 and 0.00005 of it.

**Faults of the scripts found on the way.** None was one of `B`, but each could
have hidden or faked one:

- `log h(z)` for LogNormal lost all its digits for large `z`, and the search came
  out 58 above `B`.
- A search ran to `b` = 8e-308 and `c` = 8e307, the end of what a double can hold,
  and reported a point 0.79 above `B`. In 2,500 digits `L` is -1.13758 there, below
  `B` = -1.12517. The searches now stop at 1e-100 and 1e100. A value found far out
  is worth nothing until more digits confirm it.
- The hazard of Weibull over a stretch was 0 times infinity for a very large `b`,
  so `L` came out as minus infinity there, and a point above `B` would have been
  missed. With that right, all tests of all parts were run again from the start.
- The ceiling failed where a row's part in it was 1e-105.

## Part 3: LogisticPO with late entry

**Status:** a written argument, for exact failures and running units. A second reader
redid it, and tested the program with a likelihood of their own, and found no fault. It
holds for LogLogisticAFT too, with `y` the log age. The numbers are computed in
`logistic.py`, in ball arithmetic: every bound holds with its rounding.

**Why it differs.** The logistic's hazard `h(z) = 1/(1 + exp(-z))` goes to 1, not
to infinity. So a unit with `x'c` running to plus infinity keeps the hazard `b`,
with `b` anything above 0. There's no need for `b` to go to 0.

**Which ways out there are, no mix.** `h <= 1`, so a failure adds at most `log b`.

- *`b` to 0:* minus infinity, whatever `c` does.
- *`b` to infinity.* Let `(beta, delta)` be the direction of `(b, c)`. A failure
  with `m < 0` loses in proportion to `N`. A unit with `m > 0` loses at least in
  proportion to `b`, because `h` goes to 1 over a stretch of its time; one from
  new loses in proportion to `N`. That beats the failures' `log b`. Otherwise it's
  a mix.
- *`b` to some number above 0, `c` without end.* Take a part of the sequence on
  which every `x_i'c` has a limit: plus infinity (`+`), minus infinity (`-`) or a
  number (`0`). In the limit a unit adds

  | | late, failed | late, running | from new, failed | from new, running |
  |---|---|---|---|---|
  | `+` | `log b - b D` | `-b D` | minus infinity | minus infinity |
  | `-` | minus infinity | 0 | minus infinity | 0 |
  | `0` | its own term at `(b, c0)` | the same | the same | the same |

**The patterns are those of one direction.** On the `0` units the `x_i'c` converge,
to `x_i'c0` for some `c0`. Take away from each `c` of the sequence a bounded part
that does the same on them. What's left is 0 on the `0` units, and far enough out
it has the right sign on all others. So the pattern is the signs of `x_i'delta`
for one `delta` that isn't 0. Every such `delta` gives its limit: `c = c0 + t delta`.

So `B` is the highest value, over the patterns, over `b > 0` and over `c0`, of the
sum in the table. A pattern counts if no late failure has `-`, every failure from
new has `0`, no running unit from new has `+`, and some unit has `+`. (Without a
`+`, `delta` is a mix.)

**Only the patterns with the most `0` count.** The `delta` with a given pattern, or
with some of its signs turned to `0`, form a closed cone. It holds no line,
because the columns aren't aliased. So `delta` is a sum of its extreme rays, and
some ray `rho` has a `+`. Its pattern is that of `delta` with some signs turned to
`0`. Go along `c0 + t delta` in the problem of `rho`: the units with those signs
run off to them. So `rho` reaches at least what `delta` does. At an extreme ray
the `0` units have covariates that fix `rho` up to its length.

**How many are there?** Let there be `p` covariates and `K` different rows of them.

- *No covariate:* one, all `+`. `B = f log(f/T) - f`, as for the others.
- *One covariate:* one value is at `0`, the values on one side are `+` and on the
  other `-`. At most `2(K - 1)`.
- *`p` covariates:* a plane through `p` of the points, and a side: at most
  `2 K!/(p! (K - p)!)`.
- *The failures cut it down.* All late failures lie on the `+` side of the plane
  or on it. If every unit's covariates lie within the failures' convex hull, the
  planes are the hull's facets: 2 with one covariate, at most `K` with two, and
  of the order of `K^(p/2)` in general (`p/2` rounded down).
- *Units from new cut it further.* Failures from new lie on the plane, running
  ones on it or on its `-` side. If the failures from new have covariates that
  fix all of `c`, no pattern is left, and there's a maximum.

**When the data decide.** Take the best pattern, `rho` and its best `(b, c0)`, if that
`c0` is finite. (If the `0` units do best with `c0` at infinity, their own far terms
come in as well, and this doesn't tell.) Far out, a `+` unit brings `exp(-x'c)` times

    exp(-b l) - (1 + d) exp(-b y)        d = 1 failed, 0 running

and a `-` unit takes away `exp(x'c) (exp(b y) - exp(b l))`. The units with the
smallest `|x'rho|` count most. If their sum is above 0, `L` is above `B`
somewhere and there's a maximum. If it isn't, nothing is proven.

### A ceiling for a pattern

Each pattern is a fit in `b` and `p` numbers that isn't concave. Still, its value can
be capped as sharply as one likes. With `F` failures and `T` of exposure on the `+`
side, and `z = b v + x'c0`, it is

    F log b - b T
    + sum over the 0 units: log b + log f(z(y))     if failed       concave
                            - log(1 + exp(z(y)))    if running      concave
                            + log(1 + exp(z(l)))    if it joined late   convex, in one number

*On a box* of `(b, c0)`, a tangent plane at its middle caps the concave terms. For
each unit that joined late, `z(l)` runs over an interval there, and the chord over
it caps the convex term. The chord is linear in `z(l)`, so in `(b, c0)`. The sum is
linear, and its highest value on the box is that at the middle plus the slopes times
the half widths. What it gives away falls with the square of the box's size, so
halving the boxes that are still too high closes in on the value.

*Outside a box* (one covariate, so `c0` is one number `u`; ages from the group's
least one):

- `b` small: the value is at most `(F + f) log b`. `b` large: at most
  `(F + f) log b - b T`, and `T > 0` because some unit has a `+`.
- `u >= U`: at most `(F + f) log b - b (T + T0)` and `exp(-U)` for each late unit. That's the
  pattern with these units at `+`, in closed form. A unit from new loses `u` as well.
- `u <= -V`: with a failure in the group, below any number for a large enough `V`.
  With running units only, at most `F log b - b T`, the pattern with these units at `-`.

So `B` has a floor and a ceiling 1e-7 apart, or somewhat more where the limit of 60,000 boxes comes
first (the ceiling holds all the same). A fit above the ceiling proves that there
is a maximum. With one covariate that takes a median of 0.1 to 0.7 seconds a sample.
With more covariates the boxes have more sides, and the far ends are patterns of their
own; that isn't written.

### Without covariates: settled by computing

The same boxes cover the whole of `b > 0` and `c`. With no mix, `L` is at most
`f log b + n log 2 - k b` for a `k > 0` found from the ages, which closes the far end in
`b`. That gives (`plane()`):

- *A maximum,* with a floor and a ceiling for the highest `L`, 1e-7 apart: so a fit
  can be shown to be the best to that figure.
- *None.* `B = f log(f/T) - f` is reached as `c` runs off at the rate `b = f/T`. Let

      S(b) = sum of [exp(-b l) - (1 + d) exp(-b y)],   d = 1 failed, 0 running

  Far out, `L - (f log b - b T) <= exp(-c) [S(b) + n exp(-c)]`. If `S(f/T) < 0`, that keeps `L`
  below `B` next to the rate `f/T`; for other rates `f log b - b T` is below `B` itself; and
  the boxes cover the rest.
- `S(f/T) > 0` proves a maximum without any boxes, because `L` comes down to `B`.

**`S(f/T) < 0` alone proves nothing.** It gave the right answer on all 494 samples
where I compared the two, but not on this one (`example_logistic.py`): one unit joined at 1 and
failed at 1.1; eight joined at 5 and failed at 10; three joined at 3 and ran at 8. `S`
is -0.152, and yet the highest `L` is -7.880172, above `B` = -8.573004.

### Checks

`test_logistic.py` with `jobs_logistic.txt`, seeds and counts fixed before the run.
Nothing disagreed with the searches.

| | samples | a maximum | none | open |
|---|---|---|---|---|
| no covariate | 800 | 660 | 136 | 4 |

The four are left open by a limit of 60,000 boxes. The median time was 0.14 to 0.19
seconds.

| | samples | no way out: a maximum | a point above the ceiling of `B` | none found |
|---|---|---|---|---|
| one covariate | 120 | 23 | 69 | 28 |

A search far out never came above the ceiling. It often stopped below the floor,
which is a value that is reached, so the patterns find what such a search misses.

Rounding a very negative number up to a float gave "not a number" (below -1e308), and one of
those would have spoiled the order in which the boxes are taken. No value here comes near
that. It's put right (`up()`), and the 920 samples gave the same table again.

## Part 4: no exact failure

**Status:** a written argument. A second reader redid it and found one step wrong, "When
it rises from there", and three wrong answers in the code. All are put right below, and
`example_corrections.py` has their examples. They have read the repairs since and found
them right. Every unit was found failed between `s` and `e`, or was still running at
`s`. Late entry or from new. No window ends. Rows, `w = s - l`, `E = e - s` and `mix`
are as in part 2, without its condition on exact failures.

### Result

- **A mix with `beta = 0`** (the covariates alone separate the rows): no maximum.
- **Otherwise there are two ways out, and `B` is the higher of their values.**
  Each is one concave problem. No splitting is needed.
  1. *Flat:* the formula of part 2 without `sum_F`.
  2. *Gather:* only if there's a mix with `beta > 0`. Then the ranges, seen through
     the covariates, share one age or more. The rows that count are those that
     only touch there: the rows on the edge for *every* such mix. `B` is that of
     a pass/fail regression on these rows alone, with the constant and the
     covariates and without the age: failed against running, `F(x'c)` against
     `1 - F(x'c)`. If no row is on the edge, the value is 0, every row becomes
     certain, and there's no maximum.
- **No mix:** the flat way out only.
- **Many:** if no row is off the edge, and the touching rows' `l` (running) and `s`
  (failed) are all "from new", or without covariates all the same age, then for
  every `b` some `c` gives the value `B` itself. There's a highest value, but a whole
  curve of laws has it, so there's no single best answer. One inspection of every
  unit at the same age is the plainest case.

| | proves a maximum | proves none |
|---|---|---|
| flat is higher | the slope of part 2 above 0 | without covariates, `K(u) <= 0` for every `u` |
| gather is higher | a touching running unit's `w` is short against the touching failures' `E` and the other rows' distances from the edge (below) | its value is 0; or, without covariates, no touching running unit joined later than a touching failure was last seen running |

Otherwise the fit has to beat `B`.

**Units watched from new:**

- *An interval that starts after age 0:* the flat way out is closed.
- *No late unit was found failed:* the flat way out becomes a coin. The late
  running units drop out, and what's left is the pass/fail regression, without
  the age, of the units from new. (That's test 2 where every unit is from new.)
  Its slope proves a maximum if above 0:
  `sum over failed of y f/F - sum over running of y h - sum over the late of w h`, at
  the best `x'c`.
- *A late unit was found failed:* as in part 2. *Weibull:* if all from new were
  found failed, they drop out. If all of them run, the flat way out is closed.
  With both it's closed without covariates, and open with them. *LogNormal:* the flat
  problem with `x'k` on the right side of 0 at the units from new, open where no
  `k` keeps them off 0.

### Argument

**A mix with `beta = 0`** lowers no row, wherever one starts, and raises one: as in
part 2.

**Which ways out there are.** Now `L <= 0`, and there's no `log b` to gain. The
cases of part 2 still close every direction in which a row that survived to `s`
has `beta s + x'delta > 0`, or one that failed by `e` has `beta e + x'delta < 0`. What
stays open is a mix. One with `beta = 0` is excluded, so:

- `b` goes to 0. If every unit is late, some row failed over a stretch, and its
  chance is at most the hazard over it. So that hazard can't go to 0, and it
  can't be without end either, or the direction is a mix with `beta = 0`. That
  leaves the flat laws.
- `b` grows without end along a mix with `beta > 0`: gather.

**Gather.** Let `C` be the set of `delta` for which `(1, delta)` is a mix, and `T` the
rows whose condition is an equality on all of `C`.

*No more than the pass/fail value.* Take a sequence with `b` without end and `c/b`
going to a `delta` in `C`. Rows outside `T` add at most 0. For a row in `T`, with `v`
its `s` (running) or `e` (failed), `z = b v + x'c = x'(c - b delta)`, whichever
`delta` in `C` is taken: linear in `x`.

- A failed row has chance `1 - S(z)/S(z(s)) <= 1 - S(z) = F(z)`.
- A running row has chance `S(z)/S(z(l))`. If `z` stays bounded above, `z(l) = z - b w`
  goes to minus infinity, and the chance to `S(z)`. If `z` doesn't, the hazard over
  the stretch grows without end and the chance goes to 0, as `S(z)` does.

So the limit is at most the highest pass/fail value.

*It gets there.* Take `delta` well inside `C`, so that only the rows of `T` are
equalities, the best `c*` of the pass/fail regression, and `c = b delta + c*`. Every
row outside `T` becomes certain, and those in `T` go to their pass/fail chances.

*The regression has a highest point.* If some `c` separated its rows, `delta` and a
little of `c` would be in `C` with a row of `T` off its edge.

**When it rises from there.** Go along `c = b delta + c*`, and count ages from the
place where the unit's own ranges gather: `v' = v + x'delta`, so that `z = b v' + x'c*`.
The changes are, to the leading term:

- a touching running unit gains about `F(z - b w)`;
- a touching failed one with a finite `s` loses about `F(z - b E) S(z)/F(z)`;
- a running unit off the edge, `s' = -g < 0`, loses at most `F(-b g + x'c*)`;
- a failed one off the edge, `e' > 0`, loses `S(z(e))` if its stretch starts before
  the gathering age, `s' <= 0`. **If it starts after it, `s' > 0`, it loses
  `S(z(e))/S(z(s))`,** the chance of outliving the stretch once the unit is in it.

*What was wrong.* The text had `S(b g + x'c*)`, `g = e'`, for every failed unit off the
edge. That's too small when `s' > 0`, and the code then said "maximum" where there's
none. Without covariates, on the Normal's own scale: one unit watched from -1 and
running at 0; one found failed in (-1.25, 0]; one found failed in (1.5, 1.625]. `L`
comes up to `B` from below.

*LogNormal.* These are about `exp(-b^2 q/2)` with `q = w^2` for the gain and, for the
losses, `E^2`, `g^2`, `e'^2`, and `e'^2 - s'^2 = 2 E e' - E^2` if `s' > 0`. The smallest `q`
wins. So with `w` the shortest stretch of a touching running unit, `L` comes down to
`B` if every touching failure has `E > w` and some `delta` in `C` gives

    g > w for every running unit off the edge
    e' > w                     for every failed one with E >= w
    e' > (E + w^2/E)/2         for every failed one with E < w

*Weibull.* `F(-t)` falls like `exp(-t)`, while `S(t)` and `S(z(e))/S(z(s))` fall like
`exp(-exp(t))`. So the failed units off the edge don't matter, wherever their stretch
starts, and the first line is enough.

Both are linear in `delta`, so a linear programme tells. `rises.py` takes the way
that the programme gives and checks, in as many digits as it needs, that `L` is above
`B` on it: 47 Weibull and 13 LogNormal ways, and 4 for the coin, all did (seeds 1 to
4).

**When no law gets above it.** No covariates; let the rows touch at the age `q`.
Suppose every touching running unit joined at an `l` no later than every `s` of a
touching failure, and let `j` be an age between them. With `t = S(q)/S(j)` for any
law at all, a touching running unit has chance `S(q)/S(l) <= t`, and a touching
failed one `1 - S(q)/S(s) <= 1 - t`. So `L <= n0 log t + n1 log(1 - t)`, and the highest
of that is `B`. It's reached only if every one of these `l` and `s` is the same age and
there's no other row: that's "many".

**Flat, no maximum.** The proof in part 2 holds as it stands. Laws that gather are
limits of rising convex hazards too, so then `B` is the flat value.

**The coin.** Let no late unit be found failed. As `b` goes to 0, a unit from new sees
`z = b y + x'c`. The value of its row at `x'c` instead differs by less and less
wherever its chance doesn't go to 0. The late units add at most 0, and nothing if
`b` goes to 0 fast enough for a given `c`. So the value is the highest, over `c`, of
the pass/fail regression of the units from new. If their covariates separate some
of them, those become certain, and the rest is the regression.

### How often the data decide

Awkward random samples of 3 to 10 rows (`tally.py`), in percent:

| Covariates, from new | | a maximum | none | has to beat `B` |
|---|---|---|---|---|
| none, all late | Weibull | 66 | 26 | 8 |
| | LogNormal | 66 | 26 | 8 |
| none, 30% from new | Weibull | 72 | 21 | 7 |
| | LogNormal | 72 | 21 | 7 |
| one, all late | Weibull | 56 | 30 | 14 |
| | LogNormal | 48 | 30 | 22 |
| two, all late | Weibull | 47 | 41 | 12 |
| | LogNormal | 25 | 40 | 35 |

With one exact failure at least (part 2), no covariates and every unit late: 98%
decided.

### Checks

330 samples of 3 to 10 rows: 120 without a covariate, 120 with one, 90 with two; in
110 of them about a third of the units were watched from new. Seeds and counts are
in `jobs_seen.txt`, fixed before the run.

| | Weibull | LogNormal |
|---|---|---|
| a mix of the covariates: refused | 50 | 50 |
| none | 43 | 44 |
| a maximum | 197 | 176 |
| has to beat `B`: some fit does | 1 | 22 |
| has to beat `B`: none found that does | 30 | 38 |
| open | 9 | 0 |

- Nothing disagreed. The search was never more than 0.00005 above `B` for Weibull
  and 0.0000007 for LogNormal.
- In two samples the search stopped 22 and 13 below `B`. The way out that the
  argument gives does reach it: along its own path each value was reached to
  5e-7, except where a unit from new has a rate of exactly 0. There the path keeps
  a chance of 1/2, as part 2 says, and the search reached `B` beside it.
- *After the corrections.* The same samples in other units (from 1e-6 to 3e7) and from
  other origins gave the same verdict all 636 times (`scale.py`). Against the
  certificate in balls of `highest_peak/certify.py`, for the Normal without
  covariates on samples made to touch, all 446 decided verdicts agree.
- 234 more samples with units from new found failed and none of them running
  (`from_new.py`, seeds 3 and 4): one search stopped 0.24 below `B`. There the log
  ages leave a gap of only 0.005 to gather in, and `b` = 1,000 isn't far enough.

## Part 5: windows that end, LogNormal, every unit an exact failure

**Status:** a written argument. A second reader redid it and found it right, both ways, and one
fault in the code, put right below and not read again. It covers
LogNormalAFT, and a Normal life that is linear in its covariates, with any
covariates and any windows `(l, r]`, open at either end or not. Every unit failed at a
known time. That's the usual case for `tr`: units that hadn't failed by then
aren't in the data at all.

**Result: decided both ways, with one peak.**

- *A mix* here is `(beta, delta)`, not 0, with `beta >= 0` and, for every unit:
  `beta y + x'delta = 0` if `y` is inside its window, `<= 0` if it failed at the very
  end `r`, `>= 0` if at the very start `l`. In words: each failure lies where its
  window comes closest to one age, seen through the covariates. Then there's no
  maximum.
- *No mix, and some unit has no window,* or no `k` has `x'k > 0` at every unit with
  only a start and `x'k < 0` at every unit with only an end: a maximum.
- *Otherwise* `B` is one concave problem. With `u = x'k`,

      B = max over k of the sum of [-u y - log of the integral of exp(-u v) over (l, r)]

  and there's a maximum exactly when, at the best `k`, the failures' sum of `y^2` is
  below the sum of its means under the laws `exp(-u v)` on their windows.

With late entry only this is "every unit failed" of part 1.

**Argument.** With `s = b^2` and `u = b x'c`, a unit adds

    -s y^2/2 - u y - log of the integral over (l, r) of exp(-s v^2/2 - u v) dv

That's an exponential family in `(v, v^2)` on the window, so it's concave in `(u, s)`,
and `L` is concave in `(k, s)`, `k = b c`: strictly, because every window has a width and
the columns aren't aliased. So there's at most one peak, and only rays and the edge
`s = 0` matter.

*Rays.* Along `(delta, beta)` from any point, a unit's term changes by
`-t (beta y^2/2 + m y)`, `m = x'delta`, less the change of the log integral. That
integral grows like `t` times the highest value of `-(beta v^2/2 + m v)` on the
window, less at most a logarithm of `t`. So `L` never falls only if `y` is where that
is highest, for every unit. For `beta > 0` the highest value is at the age `-m/beta`,
or at the end of the window nearest to it. For `beta = 0` it's at `r` if `m < 0`, at `l`
if `m > 0`, and anywhere if `m = 0`. Those are the conditions of a mix. With one, the
unit's law closes in on its `y`, or doesn't change, so `L` never falls and at least
one unit's term rises all the way: no maximum.

*The edge, no mix.* `L` is closed if it's given its limit at `s = 0`. For a unit
with no window that's minus infinity, because its law spreads over the whole line.
For one with only a start, the integral of `exp(-u v)` is finite only if `u > 0`, and
for one with only an end only if `u < 0`. If no `k` does all that, `L` is minus infinity
on the whole edge, and the maximum that a closed concave function without such
rays has is inside. Otherwise the highest value on the edge is `B`. It's attained:
there's no ray, and `L` falls to minus infinity where some `u` goes to 0 on the
wrong side. There the slope of `L` in `k` is 0, and in `s` it's half the sum of
`E(v^2) - y^2`. If that's above 0, nearby points beat `B`. If not, concavity keeps `L`
below `B`.

**For a fit** this also means that the proof by tangent planes, used for the models
without windows, works in `(k, s)`.

### Checks

`test_windows.py` with `jobs_windows.txt`, seeds and counts fixed before the run: 260
samples, 80 without a covariate, 100 with one, 80 with two. Late entry, right
truncation at one common age, both, neither, and failures at the very end of their
window. Nothing disagreed.

| verdict | samples | the search |
|---|---|---|
| a maximum, no edge | 84 | a point found in all |
| a maximum, by the slope | 158 | a point above `B` in all |
| none, by the slope | 15 | nothing above `B` |
| none, a mix | 3 | `L` rises along it from every start |

A search at `b` = 1e-4 gave `B` to 4e-7. The likelihood agrees with mpmath to 2e-11,
`b` from 1e-5 to 10. The second reader tried 9,033 samples with a solver of
their own: no verdict differs, and in 348 of them that solver stopped too early to judge.

**A mix has to be checked after the programme.** A linear programme lets a condition be
broken by 1e-7 or so. Ages of 1, 1 + 1e-8, 2 and 2, the last two in another group, came
out as a mix, "none", though they have a maximum at a spread of 3.5e-9 (from the second
reader). Now the direction is put back into its conditions, on scaled columns with its
largest entry 1. Where one is broken by more than 1e-12 the programme runs again with
that condition 100,000 times as strict. If that doesn't clear it, the function says that
it can't tell. Parts 2, 4 and 6 use the same function (`cone()` in `ranges.py`). In the
package its exact arithmetic does this better.
It still takes a gap of 1e-12 of the width, and at times one of 1e-11, for a mix (from the second reader, on 1,500 samples decided in
rational arithmetic).

## Part 6: windows that end, Weibull and Gumbel, exact failures

**Status:** a written argument. A second reader redid it, tested the program with code of their own, and
found it right, but for one order of steps in the code, put right below. It covers WeibullAFT,
WeibullPH and GumbelPH (`y` the log age, for Gumbel the age) with any covariates.
Failures are known exactly, each in a window `(l, r]` that may be open at either end.
Running units have no end (`r` infinite). A unit still running in a window that
ends isn't an exact row, and isn't covered.

**Result.**

| the data | the answer |
|---|---|
| a mix | no maximum |
| no way out (below) | a maximum |
| no covariate, or one factor | **decided both ways,** by computing (`groups()`) |
| one covariate on a line | `B` with a floor and a ceiling (`limits()`). A fit above the ceiling proves a maximum. "None" isn't proven |
| more covariates | the ways out are named below, one for each side of the covariates' convex hull. Not written as code |

Write `k = x'c + log b`, so a unit's hazard is `exp(k + b v)`, and
`I(p, q)` for the integral of `exp(b v)` over `(p, q)`. A failure adds

    k + b y - exp(k) I(l, y) - log(1 - exp(-exp(k) I(l, r)))

without the last term if its window has no end. A running unit adds `-exp(k) I(l, y)`.

**A mix** is `(beta, delta)`, not 0, with `beta >= 0`, `beta y + x'delta = 0` at every
failure inside its window, and `<= 0` at every running unit and at every failure at the
very end of its window (`y = r`).

### Argument

**1. With a mix there's no maximum.**

- *`beta > 0`.* Go along it in `(b, c)`. At a failure with equality `z(y) = b y + x'c` stays,
  and `I(l, y)` shrinks like `1/b`, so the unit adds `log b` and something bounded. At a
  failure at `y = r` with `< 0`, let `q = exp(k + b r)` and `m` be the integral of `exp(-b u)` over
  `(0, r - l)`. The unit adds `log q - log(exp(q m) - 1)`, which falls in `q` and in `m`. Along the
  mix `z(r)` falls, so `q m` goes to 0, and what's left is `-log m`, like `log b`. A running
  unit adds at least `-exp(z(y))`, which doesn't rise. So `L` goes to infinity.
- *`beta = 0`.* `b` stays, and `k` stays at the failures inside. Elsewhere `k` stays or falls. A
  running unit then gains. So does a failure at `y = r`, by the formula just above. The
  columns aren't aliased, so some unit changes, and `L` rises from every point.

**2. `b` to infinity, no mix: `L` goes to minus infinity.** Let `w = -x'c/b`, the age about
which the unit's law gathers. For `b >= 1/(y - l)` at every late unit, a failure adds at most

    log b + 3/2 - b times how far y is from the point of (.., r] nearest to w

and a running unit at most `-b (y - w)` if `w < y`, else 0. (Four cases, with `t = b (y - w)`:
`w <= y`; `y < w <= r`; `w > r`; running. In each, `I(l, y)` is at least `1 - 1/e` of its value
without late entry.) The sum of the distances is made of finitely many linear pieces in `c/b`
and isn't below 0, so it has a least value. That's 0 only at a mix. So `L` is at most
`f (log b + 3/2) - b` times a number above 0, with `f` failures.

**3. `b` to 0.** A failure adds at most `log(exp(k + b y) / (exp(k) I(l, y)))`, because
`-s - log(1 - exp(-s)) <= -log s`. From new that's `log b`. So with a failure from new, minus
infinity. Else take a part of the sequence on which every `k` has a limit.
Plus infinity: minus infinity for any unit. A number: the flat law with rate `exp(k)` on
the window; a running unit from new gives minus infinity. Minus infinity: a failure's law
becomes uniform on its window, if that ends; if not, it adds minus infinity. A
running unit adds 0 (at most 0 from new, and 0 is reached if `k` falls faster than `log b`).

**4. `b` to a number above 0, `c` without end.** Plus infinity for a `k` gives minus
infinity. A failure whose `k` goes to minus infinity gets the law `exp(b v)` on its window:
it adds `b y - log I(l, r)` if the window ends, else minus infinity. A running unit adds 0.

**So `B` is the highest of these:**

- *flat:* `b = 0` and every `k` a number, if every unit is late;
- *a pattern:* some units have `k` a number (`0`), the others minus infinity (`-`), with
  `b >= 0`. Every `-` failure's window ends.

As in part 3 the patterns are the signs of `x'delta` for one `delta`, here `0` or below. And only
those with the most `0` count: such `delta` form a closed cone without a line, so each is a
sum of extreme rays, a ray's `-` units are among those of `delta`, and in the ray's problem the
other units can still run to minus infinity.

**An extreme ray is a side of the covariates' convex hull.** `x'delta <= 0` for all, with
equality on as many units as fix `delta` up to its length: a facet, with `0` on it and `-` off it.
So there are

- without covariates one: every unit `-`, and `B` is the highest of the sum of `b y - log I(l, r)`;
- with one covariate two: the lowest value at `0` and all others `-`, or the highest;
- with two at most as many as there are different rows; with `p`, of the order of that number
  to the power `p/2` (rounded down).

**No way out.** If some unit, failed or running, is from new and every facet has a failure off
it whose window has no end, nothing is left, and there's a maximum. (`b = 0` needs a unit from
new to run and to have `-`, so a facet.) With no window that ends, that's part 1's rule.

**When the data decide.** Take a pattern's best `(b, c0)`, if that `c0` is finite, and its ray `rho`. At `c0 + t
rho` a `-` unit adds to its limit

    exp(x'c0 + log b + t x'rho) [I(l, r)/2 - I(l, y)]      failed      (running: -I(l, y))

and terms of the second order. The units with the smallest `|x'rho|` count most. If their sum is
above 0 there's a maximum. (`-log((1 - exp(-s))/s) = s/2 - s^2/24 + ...`.) If it isn't,
nothing is proven for the whole.

### No covariate, or one factor: decided both ways

Let every group of units have a `k` of its own. That's no covariate, one with two values,
or a factor with any number of levels, and `L` is a sum over the groups at each `b`.

**In `e = exp(k)` a group's sum `F(b, e)` is concave, `b` being fixed.** A failure's part is
`-log((1 - exp(-s))/s) - e I(l, y)` with `s = e I(l, r)` and what doesn't change with `e`. The
first has the second derivative `-1/s^2 + 1/(4 sinh(s/2)^2) < 0`. Without an end it's `log e - e I`.
So at each `b` a group has one best `e`, and it's 0, the limit, exactly when every
failure in it has a window that ends and

    D(b) = sum over its failures of I(l, r)/2 - sum over all its units of I(l, y) <= 0

Let `M(b)` be the sum over the groups of the best `F(b, e)`. **Then `L` has a maximum exactly when
`M` has a highest point at some `b > 0` where the best `e` is above 0 in every group.** Everything
is a search in one number. In ball arithmetic:

- *"Maximum":* a fit above a ceiling of `B`. Here `B` is the highest, over `b` and the groups `g`
  that can lose their hazard, of `M(b)` with `F_g(b, 0)` in place of `g`'s best; and `M(0)` if every unit is late.
- *"None":* the whole of `b` is cut into strips, and each is settled by one of three.
  (i) `D(b) < 0` throughout for some group: `L` is below its limit with `e = 0`, at most `B`. (ii) A ceiling
  of `M` below `B`. (iii) On a strip `0 <= b <= q`, every unit late: `L` falls in `b` wherever it
  could reach `B`, so it's below its value at `b = 0`.

*Ceilings.* On a box of `(b, k)`: `k + b y - exp(k) I(l, y)` is concave, so it's below
its tangent plane at the middle. `t = k + log I(l, r)` is convex, so it's above its
tangent plane `t0`. `-log(1 - exp(-exp(t)))` falls and is convex in `t`, so it's below
its value at `t0`, and that's below its chord over the range of `t0` on the box. The sum
is linear. *Outside:* `b` large by step 2, `b` small with a failure from new by `log b`;
`k` large by one unit's `k - exp(k) (y - l)`; `k` small by `exp(k)` times half the sum
of `I(l, r)` above the limit, or, if a failure has no end, by `k` itself.

The same boxes, over a facet's `(b, k)` with the tangents of the `-` units added, give `limits()`.

**`D < 0` at the best limit law proves nothing alone.** Four units failed at 9, 15, 20
and 24 and would only be known of by 37; two are still running at 17 and 22; all from
new (`example_weibull_windows.py`, in 50 digits). The best limit law has `b` = 1.1888,
`B` = -3.308072, and `D` is below 0 there. The highest `L` for a given shape is 0.27
below `B` at shape 2. But at shape 3.6105 and scale 21.672 `L` is -3.255922, above `B`:
a maximum. That's why the strips have to cover every `b`.

**A ceiling for any covariates that way.** A regression is the model with every
different row of covariates as a group, kept to a subspace. Each of its ways out is one
of that model's. So `groups()` with each row as a group gives a ceiling for the
regression's `B`: a fit above it proves a maximum. That's of use for factors, not for a
covariate that differs at every unit (then there's a mix).

### Checks

Seeds and counts are in `jobs_weibull_windows.txt` and `jobs_certify.txt`, fixed before
the run and never changed. Samples of 3 to 24 units: windows that end or don't, late
entry or from new, right truncation at one common age, up to 70% still running.

*Against another method.* `highest_peak/certify_laws.py` covers the whole plane for a
Weibull without covariates in another way, and was written by another session. On 640
samples (`check_against_certify.py`):

| `groups()` | the certificate | samples |
|---|---|---|
| maximum | highest | 434 |
| none | none | 198 |
| none, a mix | no limit | 7 |
| maximum | open | 1 |

*Against a search of its own,* that knows nothing of `B`:

| | samples | no way out: a maximum | a fit above `B`: a maximum | none | a mix |
|---|---|---|---|---|---|
| no covariate | 280 | 80 | 118 | 77 | 5 |
| 2 groups | 100 | 12 | 41 | 46 | 1 |
| 3 groups | 100 | 14 | 44 | 42 | 0 |
| 4 groups | 45 | 1 | 11 | 33 | 0 |

Nothing disagreed and nothing was left open. The search never came above `B` where the
verdict was "none". Its own `B` was at most 2e-5 below the floor, never above a ceiling,
and where the verdict is "none", which gives no ceiling, never 0.001 above the floor.
The median time was 0.01 to 1.3 seconds, the longest 30.

| | samples | no way out | above the ceiling of `B` | none found | a mix |
|---|---|---|---|---|---|
| one covariate, `limits()` | 120 | 15 | 54 | 45 | 6 |

The floor and the ceiling were at most 9e-6 apart (1e-7 unless 40,000 boxes ran out). A
search far out came no higher than 2e-5 above the ceiling (it stops at `b` = 1e-5, not
at 0), and no lower than 5e-6 below the floor.

**A mix has to be looked for first** (from the second reader). `groups()` said "maximum, no way out" of two units that failed
at the same age, which have a mix. The tests looked for a mix beforehand, so they couldn't show it. Now `groups()` decides that
itself, by comparing the ages as they are given: with a `k` for each group there's a mix exactly if some group has no failure
inside its window, or if in every group no unit is older than the youngest such failure. It agrees with the linear programme on
all the samples here and in part 7.

**Faults of the scripts found on the way.** The seeds that showed them were kept and run again, with
fresh ones beside them. None gave a wrong verdict.

- A very negative number rounded up came out as "not a number" (part 3 has the same fix).
- `groups()` left samples open that it now decides: it looked for the best `k` no lower than -40, though it
  goes down with `b`; it scanned `b` only up to a first guess of the far end; and at `b = 0` it kept wide cells
  that it hadn't halved. Once its floor for `B` was 0.008 too low (a second peak in `b`).
- The test's own likelihood lost its digits where a hazard was near 1e-319, and its scan of `b` once stepped
  over a narrow peak: `B` = -7.382488 there, as `groups()` said, not -7.3969.

## Part 7: windows that end, Weibull and Gumbel, any rows with an exact failure among them

**Status:** a written argument. A second reader derived every step again before looking at the code, tested
the program against one of their own, and found no fault. The models are those of part 6. A
unit failed after `s` and by `e`, and would only be known of if it failed after `l` and by `r`.

- `e = s`: an exact failure. There has to be at least one.
- `s = l`: found failed by `e`, nothing else known.
- `e = r`: still running at `s` in a window that ends. (It's known to have failed by `r`.)
- `e` and `r` both infinite: still running, in a window that doesn't end.

**Result.** Without a covariate, or with one factor, it's **decided both ways** by computing
(`groups()` in `range_windows.py`). With other covariates the ways out are those of part 6, with
the terms below, and their ceilings aren't written.

Where no window ends that settles, for Weibull and Gumbel, what part 2 has to leave to a comparison
with `B`.

With `k = x'c + log b` and `I(p, q)` the integral of `exp(b v)` over `(p, q)`, a row adds

    - exp(k) I(l, s) + log(1 - exp(-exp(k) I(s, e))) - log(1 - exp(-exp(k) I(l, r)))

without the last term if `r` is infinite, and without the second if `e` is. An exact failure has `k + b s` for
the second.

**A mix** is `(beta, delta)`, not 0, with `beta >= 0`, `beta s + x'delta <= 0` at every row that was seen
running for a while (`s > l`, exact failures included), and `beta e + x'delta >= 0` at every one that failed
before its window ended (`e < r`, exact ones included).

### Argument, where it differs from part 6

**1. With a mix there's no maximum.** *`beta > 0`:* an exact failure adds `log b` and something bounded, as
in part 6. The chance of any other row has a limit above 0. If `s > l` and `e < r`, `z(s)`
doesn't rise, `z(e)` doesn't fall, and they move apart. If `s = l` and `z(l)` rises, the hazard after `l` grows without end, and the unit
fails by `e` for certain. If `e = r` and `z(r)` falls, the part of the law in the window piles up at `r`, inside the range. So `L` goes to infinity. *`beta = 0`:* `k` stays at exact
failures inside their windows. A row found failed (`s = l`, `e < r`) can only have `k` rise, and that raises
its chance, `(1 - exp(-h I(s, e)))/(1 - exp(-h I(l, r)))` with `h = exp(k)`. One that runs into the end of its window
(`e = r`, `s > l`) can only have it fall, and that raises its chance too. All others stay, or run and
gain. Some row moves, so `L` rises from every point.

**2. `b` to infinity, no mix: minus infinity.** With `w = -x'c/b` and `b` at least 1 over every `s - l > 0` and
every `r - l`, a failed row adds at most `3/2 - b` times its distance, and an exact one `log b` more. The
distance is `min(w, r) - e` if `w > e`, `s - w` if `w < s` and `s > l`, else 0. (For `w > e` the row's own chance is at most
`exp(-b (w - e))`, and the window's at least 0.39 of `min(1, exp(-b (w - r)))`. For `w < s` as in part 6.) The distances add up to 0 only at a
mix.

**3. `b` to 0.** A row from new that was seen running before it failed (`l` = minus infinity, `s` a number) adds at
most `log(exp(b (e - s)) - 1)`, so minus infinity, like an exact failure from new. One found failed by
`e`, nothing else known, becomes certain as long as `k` doesn't fall as fast as `log b`. One from new that runs
needs `k` to fall faster than that. So the ways out are the flat laws of the late rows, those from new
found failed being worth 0; and where a unit from new runs, uniform laws in its group.
If one group has both kinds from new, in windows without an end, they share out a chance between them (a coin). The
code doesn't work that value out. Its ceiling still holds there, so it may say "open", never something wrong.

**4. `k` to minus infinity, `b` a number.** A failed row in a window that ends tends to
`log I(s, e) - log I(l, r)`; one in a window without an end is impossible.

**5. In `h = exp(k)`, `b` being fixed, every row is concave.** Let `c = I(s, e)` and `A = I(l, r)`, so `c <= A`.
The second derivative of `log(1 - exp(-h c)) - log(1 - exp(-h A))` is

    [g(h A)^2 - g(h c)^2] / h^2,    g(x) = x / (2 sinh(x/2))

and `g` falls as `x` grows. An exact failure is the case `c = 0`. So a group's sum `F(b, h)` has one
best `h` for each `b`, and it's 0, the limit, exactly when every failure's window ends and

    D(b) = sum over the failed of [I(l, r) - I(s, e)]/2 - sum over all rows of I(l, s) <= 0

**So part 6's theorem holds as it stands:** `L` has a maximum exactly when `M(b)`, the sum over the groups of the
best `F(b, h)`, has a highest point at some `b > 0` where the best `h` is above 0 in every group.

### In numbers

The strips of `b` are settled as in part 6: by `D < 0`, by a ceiling of `M`, or at `b = 0` by a slope.

- *The new term in a ceiling.* `log I(s, e)` is convex in `b`, so it's below its chord over the box. `log(1 - exp(-exp(t)))`
  rises with `t` and is concave, so at that chord it's below a tangent.
- *Boxes along the ridge.* `L`'s ridge runs along `k = log b - b w`, with `w` where the law gathers. So the boxes are laid out in `b` and
  `k + b w`, with one `w` a strip. That's linear, so nothing in the argument changes. Upright boxes need strips of a
  width of about 1 at any `b`, these a share of `b`.
- *Where a tangent is no use.* Over a box on which `z` varies by more than about 1, the tangent of `-exp(z)` rises far above 0. Its own highest
  value on the box is taken there: at each `v` the lower of the two ends of `b`.
- *At `b = 0` with rows from new found failed,* they are at most 0, so they are left out of the ceiling and of the slope.
- *At `b = 0` with the best `h` = 0.* If `D < 0` on `0 <= b <= q` for the late rows of a group, `F` is at most `Z(b)`, its value at
  `h = 0`. The slope of `Z` is a sum of means of `v` under `exp(b v)`, over `(s, e)` less over `(l, r)`, and those rise with `b`.
  If a unit from new was found failed by `e` in a window without an end, it needs a hazard, and that costs the others. With
  `d = |D| exp(-b e)` the best the two can do is `-log(1 + d b) - d b log(1 + 1/(d b))`, at most `d b log(d b)`. In a window that
  ends at `r` it's at most `-b` times the least, over `y >= 0`, of `d y + R y/(exp(y) - 1)`, with `d = |D| exp(-q r)`, `R = (r - e) exp(-q (r - e))` and `y` the
  hazard up to `r`. (Both have `q` in place of `b` because the ages are on [0, 1]: with `e >= 0` and `b <= q`, `exp(-b e)` is at
  least `exp(-q e)`.)

### Checks

`test_range_windows.py` with `jobs_range_windows.txt`, seeds and counts fixed before the run. 1,155 samples: 450 of
3 to 18 rows of all kinds, 65 of that size with exact failures and running units only, and 640 of 2 to 5 rows. `groups()` against a search of its own
over `b` and each group's `k`:

| | samples | no way out: a maximum | a fit above `B`: a maximum | none | a mix | open |
|---|---|---|---|---|---|---|
| no window ends | 290 | 112 | 140 | 22 | 16 | 0 |
| some windows end | 865 | 154 | 480 | 141 | 89 | 1 |

Nothing disagreed. The open one has two units from new in one group, one found failed and one running (step 3).

- *Against part 2,* where no window ends: 310 samples that both decide, the same answer in all. Two that part 2 leaves to a
  comparison are "none", and one where it can't tell is a maximum. On part 2's example with 122 units
  (`example_range_windows.py`) `B` and the best fit are the same.
- *Against part 6,* where every failure is exact: 186 samples, the same answer in all.
- *The ceilings:* at a point in each of 13,086 strips the best `L` was never above the strip's ceiling.
- The likelihood of the search agrees with mpmath to 7e-15. `check_bounds.py` tries the inequalities of steps 2 and 5, and the two
  for units from new, at random points in 30 to 50 digits: all hold. In step 2 the most seen was 0.44, against 3/2.

The second reader compared 1,565 decided samples of 2 to 8 rows with their own version of the theorem: the same answer in
all, and one more left open next to `b = 0`.

The median time was 0.1 seconds or less for most, the longest 19. But of the second reader's 2,900 samples three took much longer:
one 73 seconds, and two had no answer after two minutes. One of these has a failure at 19 and one between 3 and 24 (known of
only by 25) in one group, and one between 27 and 40 (by 41) and one between 46 and 69 (by 69) in another, all watched from the
start. Anyone who uses this needs a limit on the work, and "it can't tell" beyond it.

## What next
- **LogisticPO with two covariates or more:** the far ends of a pattern's boxes.
- **More of "no maximum" with covariates.** For LogNormal the test with `K` has a
  form for covariates: the flat law against all sums of functions
  `max(beta v + x'kappa, 0)`, `beta >= 0`, among which are its own flat laws. It's a
  function of as many numbers as there are covariates, so it needs a ceiling of
  its own.
- **Weibull, units from new both found failed and running in one group:** the value of the coin as `b` goes to 0,
  and how `L` comes down to it.
- **Windows that end, the rest.**
  - *Weibull and Gumbel, covariates that aren't one factor:* the ways out are known (parts 6 and 7). Ceilings are
    written for exact failures with one covariate only.
  - *Weibull and Gumbel, no exact failure:* `b` can go to infinity with a finite value, as in part 4. How `L`
    comes near that value has to be worked out.
  - *LogNormal and Normal, running units or ranges:* a row's chance is a ratio of two integrals of
    `exp(-s v^2/2 - u v)`, so its log is the difference of two convex functions of `(u, s)`. A chord for one
    and a tangent for the other would give ceilings.
  - *LogisticPO and LogLogistic:* not looked at.
- **Frailty and mixtures:** not looked at.
