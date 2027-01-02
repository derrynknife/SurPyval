# Five likelihoods, from the data to the proof

The code is `cases.py`; the search and the proof of the peak are
`surpyval/utils/box_proof.py`. What is written here is the part that a model
has to bring: its formula in good coordinates, and why everything outside the
region searched is lower. `low` is the least that the log-likelihood `L` can be
at the fit, rounding included. Every bound below is worked out with ranges
(`enclosures.py`), rounded outwards.

How each answers the list in `box_proof.py` is in the text of each case. In short:
the `terms` are compared with the model's own likelihood in every chart
(`check_charts.py`); every ceiling for the outside is of the same `terms`, with the
same constants left out; an end of a region that is no value of the model is named
(`b = 0` in case 1, `w = 0` in 2: a limit law, and `exists` is True only where
nothing in that chart but the peak is as high as the fit; `w = 0` and `v = 0` in
3, where the terms are minus infinity).

## 1. Goel-Okumoto (events at known times, and counts)

`N` events, some at known times, some counted in `(l, r]`; stretches `[s, e]`
watched. `m(t) = a (1 - e^(-bt))`. For a given `b` the best `a` is `N / W(b)`, `W
= sum (e^(-bs) - e^(-be))`, so one parameter is left. With `w = e - s` and
`E(y) = (1 - e^-y) / y`, and `b^N` cancelled between numerator and `W^N`,

    L(b) = -b sum(t, l) + sum over counts of n log((r - l) E(b (r - l)))
           - N log( sum e^(-bs) w E(bw) )      + constants

which is smooth through `b = 0`, where it is that of a constant rate (the limit
`a` to infinity). **Region: `0 <= b <= B`.**

**`b >= B`.** `log((1 - e^(-bw))/b) <= -log b`, and `W >= e^(-b s1) (1 - e^(-B
w1))` for the stretch that starts first. So, with `N0` events at known times,

    L <= N0 log b - b (sum(t, l) - N s1) - N log(1 - e^(-B w1)),

which falls from `b = N0 / (sum(t, l) - N s1)` on; its value at `B` is a ceiling
for all `b >= B`. `B` is raised until that is below `low`.

If the top is at `b = 0`, the proof says that no Goel-Okumoto is as good as the
constant rate: the data have no best fit (`exists` is False).

Left out: every event at the first start watched (`sum(t, l) = N s1`).

## 2. Kijima I with a Weibull life

A gap `x` that starts at time `s` since the item was new: from the age `q s` to `u
= q s + x`. `N` failures. The scale is at its best in closed form, which leaves

    P(q, beta) = N log N - N + N log beta + (beta - 1) sum_fail log u - N log S,
    S = sum over gaps of (u^beta - (q s)^beta).

**Charts.** `q` in [0, 1]; `log q` in [0, T]; and `w = 1/q` in [0, e^-T]. In the
last two, with `u' = s + w x` and `S' = sum(u'^beta - s^beta)`, `P` is the same
with `u'` and `S'` and `N log w` added. A later gap has `(u'^beta - s^beta)/w =
beta s^(beta-1) x E(-y) log(1+r)/r`, `r = w x / s`, `y = beta log(1 + r)`, smooth
to `w = 0`; call the sum of these `C`. A first gap (`s = 0`) has `w^beta
x^beta`; call the sum of `x^beta` over them `D`, and `n1` how many failed.

**The corner, `q` to infinity.** With `Y = (beta - 1) log w`,

    P = c + N log beta + (beta - 1)(sum_first log x + sum_later log u')
        + n1 Y - N log(C + e^Y D).

It is concave in `Y`. (a) For any `Y` at all the last two terms are at most
`n1 log(n1/D) + n2 log(n2/C) - N log N`, `n2 = N - n1`. That is smooth in `(w,
beta)` and is used for `beta` within `delta` of 1. (b) Elsewhere `Y` is in the
range that `w` and `beta` give it, and the highest value over that range is at an
end or is (a). `delta` is halved from 0.2 until (a) is below `low` there, and `T
>= 2 / delta`, so that `Y` is well away from 0 in (b).

At `w = 0`, `beta = 1` (a) is attained in the limit, along `(beta - 1) log w = Y`:

    B = n1 log(n1 / sum_first x) + n2 log(n2 / sum_later x) - N,

*the first gaps at one constant rate and all later ones at another*. So `L`
comes as close to `B` as one likes, and a fit below `B` is not the best. The
converse is not shown: that there is none when nothing in the region beats
`B`.

**`beta <= beta0 <= 1`, any `q`.** `u >= x`, so `(beta - 1) log u <= (beta - 1)
log x`; `S >= D(beta)`. So `P <= c + N log beta + (beta - 1) sum_fail log x -
N log D(beta)`, a function of `beta` alone, evaluated as one range over `[0,
beta0]`.

**`beta >= B >= 1`, any `q`.** For any one gap `r`, `S >= u_r^beta (1 - (q
s_r/u_r)^beta) >= u_r^(beta-1) x_r`. So

    P <= c + N log beta + N log(u_r / x_r) - beta (N log u_r - sum_fail log u)
         - sum_fail log u.

The interval [0, 1] of `q` is cut into cells, and that of `1/q` (where the same
holds with `u'`: the `N log w` cancels against `x_r w`). In each, `r` is the gap
with the largest `u` at the middle. Where `N < B (N log u_r - sum log u)` over the
cell, the bound falls in `beta` from `B` on. Cells that fail are halved, and `B`
is raised until all are below `low`.

Left out: all failures at one and the same age `u` for some `q` (equal gaps, with
`q = 0`): the bracket is 0 there, the likelihood has no top, and the function
says "beta to infinity". `q` above 1e304 is given up on.

## 3. A Weibull with a gamma frailty, no covariate

Group `g` has `D_g` failures, `A_g = sum (x/unit)^beta` over all its rows, `S = sum
A_g`, `D = sum D_g`. Put `lambda = D e^kappa / S`, so that `kappa` is the log of
the failures expected over those seen. With `h = beta (sum of the failures' log x)`,

    L = D log beta + h + D log lambda + sum_g [ sum_(j < D_g) log(1 + j theta)
        - (D_g + 1/theta) log(1 + theta lambda A_g) ] - sum_fail log x.

**Charts.** (i) `theta` in [0, 1], `kappa`. `log(1 + theta H)/theta = H R(theta
H)` with `R(y) = log(1+y)/y`, smooth to `theta = 0`. (ii) `w = 1/theta` in [0,
1], `k = kappa + log theta`; there is one `log w` for each group with a failure,
the rest is smooth. (iii) as (ii) with `v = e^-k` in [0, e^-6].

Everything about a group is measured from the mean log age of its own failures:
`D_g log(lambda A_g / ...)` and `h` nearly cancel, and a range does not know it.

**`beta` near 0 and large, any `kappa` and `theta`.** Given the frailty `u` the
number of failures at a group's risk `lambda A` is Poisson, so whatever the law of
`u`, `E[u^D e^(-u lambda A)] (lambda A)^D / D!` is a probability, at most 1. So

    L <= E(beta) = D log beta + h - sum_fail log x + sum_g [log D_g! - D_g log A_g].

One parameter. Near 0 it is evaluated over `[0, beta0]` as one range. For
`beta >= B`, `A_g >= M_g^beta` with `M_g` the latest age in the group: `E <= D log
beta - beta f + const`, `f = sum_g sum_(fail in g) log(M_g / x)`, which falls from
`D / f` on.

**`kappa`.** At fixed `beta` and `theta`, `L` is concave in `kappa`, with slope
`D - sum (1 + theta D_g) y_g / (1 + theta y_g)`, `y_g = lambda A_g`. For `theta <=
1` and `e^kappa <= 1 / (1 + max D_g)` it is at least 0, as `sum y_g = D e^kappa`:
no point below has a higher `L` than the one on the region's end. The same in
(ii), with `w <= 1`. If every `y_g >= D_g` it is at most 0: that sets the upper
end in (i). Nothing outside needs a ceiling; the region's end dominates it.

Left out: `f = 0`, where in every group all failures are at its latest age
(groups of one, for example). There `beta` and `theta` can grow together to a
Pareto law, whose likelihood is the number to beat. The function says "beta to
infinity".

## 4. Two Weibulls, and 5. a Weibull with an offset

Both likelihoods have no highest point (one component gathered on one failure;
the offset at the first failure with a shape below 1). What is proven is the
local statement: a maximum lies within `within` of the fit, it is the only one in
the box given, and nothing in that box is more than `gap` higher. No tail is
needed.

## Tests

`check_cases.py` draws samples, and compares each proof with a likelihood written
apart from it (3,000 random points far and wide, then Nelder-Mead from the best six and
from SurPyval's fit).

| | samples | proven | no proof | highest found above a proven point |
|---|---|---|---|---|
| Goel-Okumoto | 60 | 56, and 4 with the top at the limit (SurPyval refuses those 4 too) | 0 | 4e-14 |
| Kijima I | 50 | 44 | 1 below `B`; 4 with `q` past 1e304; 1 with too few failures | 6e-14 |
| Gamma frailty | 26 | 26 | 0 | 1.2e-13 |

The local proofs, by `check_cases.py` too: 300 random points and three climbs in
each box.

| | samples | local maximum proven | no proof | highest in a box, less fit and gap |
|---|---|---|---|---|
| Offset | 40 | 39 | 1, which SurPyval too calls "no finite maximum" (a shape below 1) | -5e-13 |
| Two Weibulls | 40 | 40 | 0 | -1e-10 |

On the five Kijima samples of the "no proof" column that are below `B` or run off,
and one more whose top is proven at `q = 4e162`, SurPyval's own fit ends at a `q`
from 1e162 to 1e307; five say "unverified" and the one at 4e162 "not proven".

`check_charts.py` compares the formula of *every* chart with that same likelihood
at random points of it, and the ceilings for what is outside with it at random
points outside in `beta`. On 12 Kijima and 8 frailty samples (4,440 points in the
charts): each value is in its chart's range (or below it, for the two ceilings of
the Kijima strip), and nothing outside comes within 4.7 of its ceiling.

## Counting the peaks (theorem 7)

`python count_peaks.py`. "Proof" is what the ceiling took for the same data.
The likelihoods with two parameters; every count was complete.

| case | boxes | seconds | peaks | of points with zero slope |
|---|---|---|---|---|
| Weibull, 60 rows | 186 | 0.06 | 1 | 1 |
| Cauchy, 5 rows | 4,329 | 0.4 | 1 | 1 |
| Kijima I, 1e-3 < q < 1 (6 samples; proof 817 to 2,456 for all q) | 1,349 to 2,657 | 0.4 to 1.1 | 0 or 1 | 0 to 2 |
| Kijima I, q > 1 (the same 6) | 5,074 to 15,869 | 1.8 to 5.1 | 0 or 1 | 0 or 1 |

Samples 1 and 2 have two peaks, one on each side of q = 1 (as new), with a
saddle between them. In sample 3 there is a saddle and no peak: its highest
point is on the edge q = 0, or next to it, which the count leaves out.
The far chart ends at its q, not at infinity: the count is for the region.

## The shared gamma frailty by two roads

The proof by boxes (`cases.weibull_gamma_frailty`) and the ceiling over the
variance in `WeibullFrailty` (docs/proofs/frailty.rst, theorem 9) on the 26
samples of `check_cases.frailty` (seeds 0 to 25) and the kidney data: the same
answer in all 27. Boxes 1.6 to 20 s; the other about 0.1 s in the fit, where
25 are proven, and the other two (seeds 9 and 14) by `maximum_check()`.

## Additive hazards, Weibull baseline

`check_shape_ceiling.py` (one covariate): 118 of 120 proven.
`check_shape_ceiling_more.py FIRST LAST P`: 21 of 21 with one, 23 of 24 with
two, 12 of 15 with four covariates; two of the rest have a last unit in no
balance, and two were not settled. No point tried is above a ceiling.
`check_shape_ceiling_gompertz.py FIRST LAST P` (a Gompertz baseline, rising
and falling): 20 of 20 with one covariate, 10 of 10 of those with three that
are covered; 672 values at shapes past the ends, none above theorems 8 and 9.

With late entry, `check_late_entry.py FIRST LAST W|G`: Weibull 0 to 100, 93 of
100 fits proven, 4 whose last unit or failures are in no balance, and 3 where
the ceiling search found a higher point than the fit (seeds 22, 47 and 49:
-15.0770 against -14.9939, -83.7988 against -83.7856, -8.955 against -7.049).
Gompertz 0 to 60: 58 proven, 2 with the last unit in no balance. None of the
40 members tried for each fit is above its ceiling or above a bound of the
ends. At two extreme shapes (seeds 49 and 91) the package's own likelihood is
nan and was not compared.
