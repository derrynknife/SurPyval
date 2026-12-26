# The windowed Weibull's theorems for the other families of a location and a scale

By a reader, by hand; goes with `limits_of_a_windowed_weibull.md` (its table of limits, and its Theorems 1 to 5). No sample is used.
`W = b y - a`, `b > 0`, has a fixed density `phi`; `y` is the age (Normal, Logistic, Gumbel, GumbelLEV) or its log (LogNormal, LogLogistic, Weibull). A DiscreteWeibull's counts are ranges of a
Weibull. `Phi` is the distribution function, `S = 1 - Phi`, `s = phi/S` the hazard, `q = phi/Phi` the reversed hazard. All four `phi` are strictly log-concave, so `log Phi`, `log S` are concave, `s` rises, `q` falls.

## The answer

**The four kinds of limits (rising(h), falling(h), flat(p), one age(t, p)) are the same for all seven, and so are Theorems 1 to 4**, but for a `GumbelLEV` with a failure exactly at the end of its own window. What changes
is the way that a power law is reached.

| Family | left tail of `W` | rising(h) is reached | right tail of `W` | falling(h) is reached |
|---|---|---|---|---|
| Weibull, Gumbel | `e^w` | `a` to `inf`, `b = h` | steeper | `b` to 0, `b s` to `h` |
| Logistic, LogLogistic | `e^w` | `a` to `inf`, `b = h` | `e^-w` | `a` to `-inf`, `b = h` |
| Normal, LogNormal | steeper | `b` to 0, `b q` to `h` | steeper | `b` to 0, `b s` to `h` |
| GumbelLEV | steeper | `b` to 0, `b q` to `h` | `e^-w` | `a` to `-inf`, `b = h` |

(This is the table `_FAMILIES` of `_truncated_maximum.py`: the last two entries of a line say whether the scale runs off.)

## Proof that the list is the same (Theorem 1)

Two facts replace the Weibull's formulas. For `u < v`, by concavity of `log S` and `log Phi`,

    S(v)/S(u) <= e^(-s(u)(v - u)),        Phi(u)/Phi(v) <= e^(-q(v)(v - u)).                (T)

*Tails.* A tail is *exponential* if `S(w) e^w` has a limit in `(0, inf)`, and `phi(w) e^w` the same (left: with `e^-w` and `Phi`). Otherwise it is *steep*: `s` to `inf` and `s'/s^2` to 0. Right tails: Normal,
`s = w (1 + o(1))`, `s'` to 1; smallest extreme value, `s = e^w`, `s' = s`: steep; Logistic and largest extreme value: exponential. Left tails are their mirror images. As before pass to a subsequence with `b` to `b*`, and with limits for whatever is needed.

**A, `b*` in `(0, inf)`, `a` to `inf`** (all `w` to `-inf`). Exponential left tail: `Phi(b t - a) = const e^(b t - a)(1 + o(1))`: rising(b*). Steep: `q` to `inf`, by (T) `Phi(u)/Phi(v)` to 0 for the `w` of any two ages: each window's mass goes to its upper end (with `R = inf`, all after): one age(inf).
`a` to `-inf`: the mirror image, falling(b*) or one age(-inf).

**B, `b` to `inf`.** With `mu = a/b` the `w` of all ages but at most one go to `-inf` or `inf`, and their distances to `inf`. By (T), as `s` is above some number for `w >= 0` and `q` for `w <= 0`, a window wholly above gathers at `L`, one wholly below at `R`, one across `mu` at `mu`: one age, as for the Weibull.

**C, `b` to 0.** All distances of the `w` go to 0; let `w*` be the common limit. `w*` finite: flat(Phi(w*)). `w*` to `inf`: let `h` in `[0, inf]` be the limit of `b s(w)` (the same at every age, below).
- *Exponential right tail:* `s` is bounded, so `h = 0`; densities at two ages have a ratio that goes to 1, and `S(v)/S(u)` to 1: flat(1).
- *Steep, `h < inf`:* along the ages `s` changes by a factor that goes to 1, as `(1/s)' = -s'/s^2` goes to 0 and `1/s` is at least of the order of `b`, while `w` moves by a number times `b`. So `log S(b u - a) - log S(b v - a) = int s dw` goes to `h (v - u)`: falling(h), or flat(1) for `h = 0`.
- *`h = inf`:* by (T) `S(v)/S(u)` to 0: one age(-inf).
`w*` to `-inf`: the mirror image. []

## Theorem 2 (the number to beat): what changes

Convergence of ranges is as before. For exact failures one needs that along a way to one age that misses a row, the others' densities `b phi(w_y)/mass` do not win. An exact row at `y < R` that is not at the age is itself missed. For one *at* it, the density is at most `b` times a constant, and
at most `b q(w_R)` for one at the end of its own window, `y = R`. A row that is missed has, by (T), at most `e^(-b s d)` or `e^(-b q d)`, `d > 0` the distance missed by, `s` or `q` at the nearer end of its window.
- *Logistic, Weibull, Gumbel:* `q <= 1` (`q = 1 - Phi` and `e^w/(e^(e^w) - 1)`): powers of `b` against `e^(-c b)`. As before.
- *Normal, LogNormal:* `q(w) <= 1 + |w|`, so the densities are at most a power of `b (1 + |a|)`. The missed row has at most `e^(-c b^2)` for a finite `mu`, and `e^(-c b |a|)` for `mu` to an end: `log S` and `log Phi` fall like squares. As before.
- *GumbelLEV:* `q(w) = e^-w`. A failure at the end `R_j` of its own window below the age `t` has a density of the order `b e^(b (t - R_j))`, and a row missed by `d` on the other side only falls like `e^(-b d)`. **The theorem fails as it stands**; see Theorem 6.

So Theorem 2 holds for all but a GumbelLEV with an exact failure at `y = R`. Theorems 3 and 4 use only the table and Theorem 2: they hold in the same cases, with the same words.

## Theorem 6 (GumbelLEV with failures at the end of their own windows)

*Let no one age explain every row, `J` be the exact rows with `y = R`, and `e` the least `r` of the rows with `r < R` (there is one, else `t = inf` explains all). Put*

    D = sum over j in J with R_j < e of n_j (e - R_j)  -  sum over rows with l_i > L_i, l_i > e of n_i (l_i - max(e, L_i)).

*If some `R_j < e` and `D >= 0`, the likelihood has no upper limit. If no `R_j < e`, or `D < 0`, Theorem 2 holds.*

**Proof.** Let `b` go to `inf` with `b e - a` held at a number `c`. Rows that end or start at `e` have constant probabilities; each `j` with `R_j < e` has a density of the order `b e^(b (e - R_j))`, as its window's mass is `Phi(w_R)(1 + o(1))`; each row with `l_i > e`, `l_i > L_i` has
`S(w_l)/S(max(w_L, .))`, of the order `e^(-b (l_i - max(e, L_i)))`, times `b` if exact; all others tend to 1. The product is of the order `b^k e^(b D)`, `k >= 1`: no limit if `D >= 0`.
Otherwise take any way to one age `t`. Below `e` the same count holds with `t` for `e`, and `D(t)` does not fall as `t` rises; so it is below 0 up to `e`. (With no `R_j < e` it has no first sum.) Above `e`, a row with `r = e < R` has at most `exp(-(e^(b (t - e)) - e^(b (t - min(R, t)))))`, up to a constant in the exponent, which
beats `e^(b D(t))`, as `D(t) <= D(e) + n (t - e)`. So the log-likelihood goes to `-inf`. In A and C the densities have the limits of the table. []

(The package treats all such data as undecided. `D >= 0` is a proof that there is none; `D < 0` lets the limits be used.)

## Theorem 5 (failures and running units with late entry), family by family

*Every row exact or running, `R = inf`, `n >= 1` failures, no one age explains every row.*

**(a) All seven:** *if some unit was watched from the start (`L = -inf`), there is a highest point.* By Theorem 3: that unit's row has `l = y > -inf` (1, and 3 if it failed); some failure has `r < inf`, `R = inf` (2, 3); (4) is given. If the failures all entered late, (3) holds for them, as `R = inf`. []

**(b) If all entered late,** the best limit is falling(h), `h = n / sum (y - L)`; rising, flat and one age give some row 0. There is a highest point if the likelihood rises from it, that is, if the first correction to a constant hazard helps. For a hazard `h + d g(y) + o(d)` in `y`, `d` to 0 from above, the log-likelihood is `V + (d/h) M(g) + o(d)`,
`M(g) = sum_failures g(y) - h sum int_L^y g` over all rows, and `M(1) = 0`.

| Family | the correction `g` | there is one if | and if not |
|---|---|---|---|
| Weibull, Gumbel | `y` (hazard `k e^(b y)`) | `sum_f y > h sum (y^2 - L^2)/2` | none: **proven** (concave in `log k`, `b`) |
| Normal, LogNormal | `y` (`b s(b y - a)`, `s'` to 1) | the same | none, **if** the log-likelihood has at most one peak along the best location for each scale (the guide's "one peak"); that needs its written proof |
| Logistic, LogLogistic | `-e^(-h y)` (hazard `b / (1 + e^(a - b y))`, `b = h`) | `sum_f e^(-h y) < sum (e^(-h L) - e^(-h y))` | **open** |
| GumbelLEV | `-e^(-h y)` (hazard `b (1 - e^-w/2 + ...)`) | the same as the Logistic | **open** |

The corrections are uniform over the ages in the data, which are finitely many in a bounded range, so the expansion holds; a member above `V` proves a highest point by Theorem 2. (No exact failure is at the end of its window here.) []

**(c) Mirror images.** `y` to `-y` turns failures and running units with late entry into failures and units found failed with right truncation, the Weibull's law of `W` into the GumbelLEV's, and leaves the Normal's and the Logistic's. So for units found failed or exact, `L = -inf` in all, (a) and (b) hold with the two extreme value rows exchanged: *exact both ways for the GumbelLEV*, with `sum_f y < h' sum (R^2 - y^2)/2`,
`h' = n / sum (R - y)`; the Weibull and Gumbel have the Logistic's condition, mirrored.

*With GumbelLEV failures at `y = R` this is not enough.* Mirrored they are Weibull failures at their own entry, which add `log k + b y` and no integral. The log-likelihood is still concave in `(log k, b)`, but its profile can then
rise for ever as `b` grows, and Theorem 6 says when: if some `R_j < e` and `D >= 0`. So for such data there is a highest point exactly when the slope condition holds *and* not (some `R_j < e` and `D >= 0`): by concavity the profile rises from `b = 0` or not at all, and
if it rises it has a highest point unless it rises without limit or to a limit; by Theorem 6 it goes to `-inf` when `D < 0` or no `R_j < e`. (If one age explains every row there is none, as always.)

## What this settles in the table of truncated fits

- For any rows and windows, all seven (GumbelLEV: but for Theorem 6): there is a highest point *exactly when some member reaches the number to beat*. That is a theorem on the fit in hand, not on the data.
- On the data alone: enough (Theorem 3), none (Theorem 4, Theorem 6), and exact for failures and running units with late entry: for the Weibull and Gumbel in every case, for the other five when some unit was watched from the start; and the mirror images in (c).
- Open: a condition on the data where the best limit is finite, for every other mix.
- **Peaks:** nothing here says how many there are.
- A known hazard ratio raises `S` to a power: the largest and smallest extreme value and the Logistic change tail by tail. Not done.
