# Regressions on truncated data

## Part 1: units that joined late (exact failures and running units)

**Status:** a full written argument, not yet read by anyone else. It covers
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
| where `B` is finite | **decided:** a maximum exactly when the slope is above 0 | a slope above 0 proves a maximum. If every unit failed: **decided**, by the same slope. Otherwise the fit has to beat `B` |
| peaks | one | one if every unit failed. Otherwise not known |

`sum_F` is over the failures, `sum` over all units. With `k` the best one and
`r_i = x_i'k`, the slopes are

- Weibull, Gumbel: `sum_F y - sum exp(r)(y^2 - l^2)/2`
- LogNormal, Normal: `sum_F (y/r + 1/r^2) - sum over r > 0 of [(y^2 - l^2)/2 + D/r]`,
  and it says nothing if some running unit has `r = 0` exactly. That is common
  with covariates: `max(x'k, 0)` has a corner there, and the best `k` often sits
  in it.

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
integrals stay bounded, the failures add `t` times the sum of their `m_i`, and
that never falls only if each is 0. That's a mix.

*Some unit from new.* Its integral is `exp(x'k + b y)/b`, which goes to infinity
as `b` goes to 0 with `k` bounded. So `L` is minus infinity on the edge `b = 0`,
the sets `L >= t` are closed, bounded and away from the edge, and there's one
maximum.

*Every unit late.* `L` is finite and continuous on `b >= 0`, the edge included.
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
     `f log(b (M N + 1))`. That's minus infinity if `b N` goes to 0 or to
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
  otherwise (Motzkin) weights `>= 0`, not all 0 on the units from new, make
  their weighted `x` equal to a weighted sum of the failures' `x`. At the `k`
  that is allowed the first side is `<= 0` and the second `>= 0`, so the
  failures' weights are 0. Then a weighted sum of the units' `x` is 0, which
  can't be, because every `x` starts with a 1. Now go from `k` a little towards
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

*Every unit failed.* A failure's density on `(l, infinity)` is that of an
exponential family in `(v, v^2)`:

    exp(-s y^2/2 - u y) / integral over v > l of exp(-s v^2/2 - u v) dv,   s = b^2, u = b x'c

Its log is concave in `(u, s)`, so `L` is concave in `(b c, b^2)`, strictly
because the columns aren't aliased. That also holds on the edge `s = 0` where
`u > 0`, and there it is `Q`. As in 1, the slope decides both ways, and there's
one peak.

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

  Without covariates none turned up in 829 samples with no rise
  (`example_no_rise.py` with seeds 5 and 6). Open.
- **How many peaks LogNormal has with running units.** Open.
- **"Every unit joined late" as the condition for LogNormal.** Three failures at
  11, first watched at 10, 10 and 9, with Z = 0, 1, 0, and one unit with Z = 2
  watched from new and still running at 20. The search runs to `b` = 4e-12 and
  stops just under `B` = 2.807207. For Weibull the unit from new rules that out.

### Checks

`test_late.py` compares `B` and the verdict with a search that knows neither.
The seeds and counts in `jobs.txt` were fixed before the run. The likelihood
agrees with mpmath to 3e-15 on 300 random cases, `b` down to 1e-4 and `c` up to
1e4. On 2,183 values of `B`, with 0 to 3 covariates, the floor and the ceiling
are within 7e-12 of each other, relatively (`test_b.py`). Both are in ordinary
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
| has to beat `B`: some fit does | 0 | 43 |
| has to beat `B`: none found that does | 0 | 99 |

- Wherever a maximum was claimed, the search found a point above `B`. Wherever
  the slope said none, it found no such point.
- The search beyond a distance `R` (`b <= 1/R`, or a coefficient beyond `R`)
  came within 0.008 of `B` at `R` = 1,000 and 0.00008 at 100,000 for Weibull,
  and within 0.0006 and 0.00000006 for LogNormal. That is 1/R and 1/R^2, as the
  argument has it.
- Where `B` is minus infinity, what lies far out was at least 6.6 below the best.
- Of the 85 LogNormal samples with a running unit at `r = 0`, 40 have a point
  above `B`. Of the 57 others with no rise, 3 do.

A random test can show an error. It proves nothing.

### Files

- `late.py`: the likelihood, the programme, `B` from both sides, the slope and
  the verdict.
- `test_late.py`, `jobs.txt`: the random test. `test_b.py`: the likelihood
  against mpmath, and the width of `B`.
- `examples.py`, `example_no_rise.py`: the examples above, and the search that
  found the first.

### Using it

- One convex problem in as many numbers as there are covariates and a constant.
  No splitting into groups is needed.
- The programme has to come first. With a mix, `Q` has no highest point.
- A WeibullPH unit whose covariates change is several late units, one for each
  stretch. That holds for the hazard models only.

## What next (outlines, none of it checked)

- **Left and interval censored rows with late entry, and at least one exact
  failure: worth doing, and it looks short.** The same steps seem to go through.
  A found-failed row only gains as its rate grows, which the programme already
  allows for. In the flat limit it adds `log(1 - exp(-r D))`, which is concave,
  so `B` stays one convex problem. Without an exact failure the law can also
  gather where ranges only touch, and that needs a number of its own.
- **LogisticPO with late entry: worth doing, and it can be bounded.** Its hazard
  goes to 1, not to infinity. So a group with `x'c` running to plus infinity
  keeps the rate `b`, while another keeps a proper law with the same `b`. The
  limits are the sign patterns of `x_i'delta`:
  - `+`: rate `b`;
  - `0`: a proper law;
  - `-`: rate 0, for running units only, never for a failure.

  Only the patterns with as many `0` as possible are needed, because the others
  are their limits. With one covariate that takes K values that's one value at
  0 and the rest split by the side they are on: at most 2(K - 1) patterns with
  a `+`. The failures cut that down. A `-` is possible only outside the convex
  hull of the failures' covariates. If no unit is out there, what's left are the
  facets of the hull of all covariates: two with one covariate, and with p of
  them a number that can grow like n^(p/2) for n different rows. Each pattern
  is a small fit in `b` and the `0` group's numbers, and that fit isn't concave.
  A quick look with one covariate agreed on 337 samples, with 3.3 patterns each
  on average. That search only went where this outline says to look, so it's
  weak evidence.
- **Windows that end (`tr`): open, because** a unit in a closed window doesn't
  have to keep a rate above 0. Its law can lean either way or gather at an end
  of the window. For LogNormal the flat limit still looks like one convex
  problem. For Weibull it becomes sign patterns, as for LogisticPO. Gathering
  adds patterns over the ages as well. I'd do this last.
- **Frailty and mixtures:** not looked at.
