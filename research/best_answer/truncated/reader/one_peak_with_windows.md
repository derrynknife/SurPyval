# One peak for a Normal or LogNormal fit with windows: for which data

By hand. Programmes are named where one was used, and for what. `y` is the age (its log for the LogNormal), `b = 1/sigma > 0`, `c = -mu/sigma`, `z = b y + c`. A window `(t, u]` means: the unit is in the data because its failure, or its last look, came in it.

| Rows | Windows | Peaks |
| --- | --- | --- |
| any | none | one at most (Theorem 1 of "Proofs That a Fit Has a Solution") |
| exact failures | any, each its own | one at most (Theorem 1 here) |
| exact failures, units still running | late starts, each its own | one at most (Theorem 2) |
| exact failures, units found failed | early ends, each its own | one at most (Theorem 2, turned round) |
| units found failed, or intervals, beside a late start | | there can be two (Theorem 3) |
| units still running, or intervals, beside an early end | | there can be two (Theorem 3, turned round) |

*Turned round:* `y -> -y`, `mu -> -mu` takes a Normal to a Normal, a late start to an early end, "still running at" to "found failed by". So each line about late starts is one about early ends.
"One at most" is about uniqueness. That there is one is another question.

## Theorem 1. *Exact failures, each in a window of its own (or none): the log-likelihood is strictly concave in `(mu/sigma^2, -1/(2 sigma^2))`.*

With `T = (y, y^2)` and `theta` those two, a row is `theta.T(y_i) - log int_(window i) e^(theta.T(y)) dy`. The last integral's log is strictly convex, by Hoelder's inequality: equality needs `(theta - theta').T` constant on an interval. []

## The hazard of the normal

`h = phi/S`, `S` the chance above. Write `g = h - v`, `M = 1/g`, `N = M'` (a slope in `v`), `e = M^2 (1 - N)/(1 + N)`, `K = M (1 + N)`, `x = v + M`; a dot is a slope in `x`.

**Lemma 1.** *`h' = h g`, `g > 0`, `N = M^2 - v M - 1`, `g' = -N g^2`, `h'' = h g^2 (1 - N)`, and*

    M N. = N - e,    K. = 2 N - e,    M e. = 2 e (e - N^2)/(1 - N^2).

*Proof.* `S < phi/v` for `v > 0` gives `g > 0`. The rest is differentiation: `h' = h (h - v)`, `g' = h g - 1`, `M' = -g'/g^2 = 1/g^2 - v/g - 1` (as `h = g + v`), `M N' = N (1 + N) - M^2 (1 - N)`, and `x' = 1 + N`. (Checked in symbols, with every identity below: `one_peak_identities.py`.) []

**Lemma 2.** *At every `v`:  `0 < N < 1`,  `N^2 < e < N`,  `2 e > N`,  `0 < K.. < 2 N.`. So `h'' > 0`, `g' < 0`, and `x` rises from `-inf` to `inf`.*

*Proof.* Each says that some `d(v) > 0`. If `d > 0` for all large `v`, and `d' < 0` wherever `d = 0`, then `d > 0` everywhere: otherwise at the last zero `d` would go from 0 to above 0, with `d' >= 0`.
*Large `v`.* From `S/phi = 1/v - 1/v^3 + 3/v^5 - 15/v^7 + ...`: `M = v + 2/v - 6/v^3 + 42/v^5 - ...`. All else is algebra in `v` and `M`:

    N = 1 - 2/v^2 + 18/v^4 - ...,  e = 1 - 4/v^2 + 48/v^4 - ...,  N - e = 2/v^2 + ...,  e - N^2 = 8/v^4 + ...,
    N - N^3 - e + 2 e N^2 - e^2 = 48/v^6 + ...    (`one_peak_expansions.py`; four terms of S/phi are needed).

*The zeros, in this order.*
- `N = 0`: `M N' = -M^2 < 0`.    `d = 1 - N = 0`: `M N' = 2`, `d' < 0`. So `0 < N < 1`, `e > 0`, `x' = 1 + N > 0`; from here on slopes in `x` do. As `v -> -inf`, `h -> 0`, `M -> 0` and `x -> -inf`; as `v -> inf`, `x > v`.
- `d = N - e = 0`: `N. = 0`, `M e. = 2 N^2/(1 + N) > 0`, `d. < 0`. So `N. > 0`.
- `d = e - N^2 = 0`: `e. = 0`, `d. = -2 N N. < 0`. So `e. > 0`.
- `d = 2 e - N = 0`: `M d. = N^2 (1 - 2N)/(1 - N^2) - N/2`, below 0 as `2 N (1 - 2 N) < 1 - N^2`, that is `3 N^2 - 2 N + 1 > 0`, whose discriminant is `-8`.
- `K.. = 2 N. - e.` is below `2 N.` as `e. > 0`. It is above 0 where `d = N - N^3 - e + 2 e N^2 - e^2 > 0` (it is `d` times `2/(M (1 - N^2))`). At `d = 0`, `e. = 2 N.`, and `d. = N. (1 - 3 N^2 + 4 e N - 2 + 4 N^2 - 4 e) = -N. (1 - N)(1 + N + 4 e) < 0`. []

**Lemma 3.** *For every `v0` let `x0, K0, N0, e0` be the values there, `tau = x - x0`, and*

    D = K - K0 + e0 tau - 2 tau N + tau^2 N/M.

*Then `0 < D < tau^2/M` at every `v` but `v0`.*

*Above.* With the integral form of Taylor's rest, `K - K0 = (2 N0 - e0) tau + tau^2 int_0^1 (1 - u) K..(x0 + u tau) du`, and `2 tau (N - N0) = 2 tau^2 int_0^1 N.(x0 + u tau) du`. So

    tau^2/M - D = tau^2 (1 - N)/M + tau^2 int_0^1 [2 N. - (1 - u) K..] du > 0.

*Below, `v > v0`.* `K` is convex in `x`: `K - K0 >= (2 N0 - e0) tau`, so `D >= tau (tau N/M - 2 (N - N0))`. With `P = M/N`, the bracket times `P` is `W(v) - W(v0)`, `W = v - M + 2 N0 P` (`W(v0) = x0`). `W' = 1 - N + 2 N0 P'`, and `P' = (e (1 + N) - N)/N^2`. If `P' >= 0`, `W' > 0`.
If not, `N0 < N` (`N` rises) gives `W' > 1 - N + 2 N P' = (1 + N)(2 e - N)/N > 0`.

*Below, `v < v0`.* Let `s = -tau > 0`, `B = K0 - K + e0 s > 0` (`K. = 2 N - e > 0`), and `T = P D = s^2 + 2 s M - P B`. Near `v0`, `D = tau^2 (e0 (1 - e0)/(1 - N0^2))/M0 + ...`, above 0. Were `T = 0` anywhere below `v0`, take the largest such `v`: there `T' >= 0`. But

    T' = C - P' B,    C = -2 s + (1 + N) P (e0 - e).

By convexity `K0 - K >= (2 N - e) s`, so `B >= (2 N - e + e0) s`; put into `s^2 + 2 s M = P B`, with `P N = M`, this gives `s >= P (e0 - e)`. So `C <= -(1 - N) s < 0`. If `P' >= 0`, `T' < 0`: a contradiction.
If `P' < 0`, let `f = -P' > 0`. `1 - f = (1 - N)(M^2 - N)/N^2`, and `M^2 - N = 1 + v M = h M > 0`, so `f < 1`. *(The module says "f is below 1" and not why.)* Two identities:

    C + B = (e0 - e)(P + v) - 2 (1 - e0)(v0 - v),        P + v = (1 + N)(M^2 - N)/(M N).

So `-T' = (1 - f)(-C) - f (C + B) >= (e0 - e) [ (1 - f)(1 - N) P - f (P + v) ] + 2 f (1 - e0)(v0 - v)`. `e0 > e`, as `e. > 0`. The bracket is `(M^2 - N) M/N` times `(1 - N)^2/N^2 - f (1 + N)/M^2`, and that is not below 0 when `P^2 (1 - N)^2 >= f (1 + N)`:
as `M^2 (1 - N) = e (1 + N)`, it says `e (1 - N) >= N - e (1 + N)`, or `2 e >= N`. The last term is above 0, as `e0 < N0 < 1`. So `T' < 0`: a contradiction. []

## Theorem 2

*Let the rows be exact failures (one at least), each after its own start, and units still running, none last seen before its own start; starts may be `-inf`. Then the log-likelihood has at most one point where its slope is zero, and such a point is the only highest one.*

*Proof.* As `-z^2/2 = log h + log S` and a constant, and `S(z) = exp(-int^z h)`, with each unit watched from its start to its end

    l = sum_failures [log b + log h(z_i)] - int h(v) dv,    the integral over all the time watched, in `z`, unit by unit.

*For a given `b`, `l` is strictly concave in `c`:* `l_cc = sum g'(z_i) - int h'' < 0` (Lemma 2). And `l -> -inf` as `c -> inf` (the integral, over a failure's time, grows like `c`, `log h` like `log c`) and as `c -> -inf` (`log h`). So there is one best `c(b)`, smooth in `b`. Let `p(b) = l(b, c(b))`: `p' = 0` exactly where the whole slope of `l` is zero.

*`p'' < 0` wherever `p' = 0`.* As `l_cc < 0`, `p''` is the second derivative of `l` along some direction `(1, s)`. There `z` moves at the rate `y + s = (z - a)/b`, `a = c - b s`. Times `b^2` that second derivative is

    - sum_failures q(z_i) - int h (t^2 - q) dv,      t = 1 + (v - a) g,   q = 1 - (v - a)^2 g',

since for ends that move at the rate `v - a` the integral of `h` has the second derivative `[h' (v - a)^2] = int (h'' (v - a)^2 + 2 h' (v - a)) dv`, and `h' = h g`, `h'' = h (g^2 + g')`. (With a start at `-inf` the end terms there are 0: `h` falls faster than any power grows.) Now `l_c = 0` says `sum g(z_i) = int h g dv`, and `b l_b + c l_c = 0` says `sum (1 + z_i g(z_i)) = int h (1 + v g) dv`.
So `sum w(z_i) = int h w dv` for every `w = lam g + mu (1 + v g) = g (lam + mu x)`. Take the `v0` with `x0 = a` (Lemma 2: there is one), `mu = e0`, `lam = -K0 - e0 x0`. As `v - a = tau - M`, `q = 1 + (tau - M)^2 N/M^2` and `t = tau/M`, one finds

    w + q = g D,      t^2 - q - w = g (tau^2/M - D).

By Lemma 3 both are above 0 but at `v0`. So `-sum q <= sum w = int h w dv < int h (t^2 - q) dv`: strictly, as some time is watched (a failure comes after its start). The second derivative is below 0.

So `p` goes from rising to falling at every zero of `p'`. Two would have one between them at which it goes the other way. So there is one at most, and `p` rises before it and falls after it. []

**Verdict on `fitters/one_peak.py`.** Its argument is this one, and it is right in every step. It is too short to count as written out: missing are the last zero, the order of the expansions, why `f < 1`, why `c(b)` exists. "A zero beside the fit" there is right too: on the circle the slope points inwards by `r/2` at least, so there is a zero inside (Brouwer), by Theorem 2 it is the maximum, and in the disc `l` is
concave with a curvature of at least `least`, so it is at most `|s(0)|^2/(2 least)` higher. Two things are used there without a proof: `|h''| < 0.3`, below; and that 64 units of rounding on the sums of sizes are enough, which is an assumption about the machine's functions and to be named as one.

**Lemma 4 (`h'' < 0.3`).** For `v >= 4`: `h'' < h g^2 < (v + 1/v)/v^2 < 0.27`, as `h < v + 1/v`: `N = M^2 - v M - 1 > 0` with `M = 1/g` says `g^2 + v g < 1`, so `g < 1/v`. For `v <= -4`: `h'' < h (g^2 + h') < 0.01`, as `h <= phi(v)/S(-4)`. Between, `h` and `h'` rise and `g` falls, so on a cell `[p, q]` `h'' <= h(q) (g(p)^2 + h'(q) - 1)`; over 16,000 cells that is at most 0.29596 (`bend_of_the_hazard.py`, 20 digits). []

## Lemma 5. *For any rows and windows, and a given `sigma`, a Normal's log-likelihood is concave in `mu`.*

The log of the chance of a range has the second derivative `Var(z | range) - 1` in `c`. So a row whose range lies in its window has `Var(z | range) - Var(z | window)` (0 for the first, if exact). A smaller range has the smaller variance: moving the upper end `r` changes `Var` at the rate `f(r) [(r - m)^2 - Var]`, `m` the mean, `f` the density given the range; and `U = r - z >= 0`
has a log-concave density, so its survival function `G` is log-concave, `G(u + s) <= G(u) G(s)`, and `E U^2/2 = int u G(u) du = int int G(u + s) du ds <= (int G)^2 = (E U)^2`, that is `Var U <= (E U)^2`. The lower end alike. []

So every peak is one of the profile over `sigma`, and to show two it is enough to have a `sigma` at which the likelihood is everywhere lower than somewhere on each side.

## Theorem 3. *With a late start, one unit found failed or one kind of interval is enough for two peaks.*

(a) *12 failures at 26, each seen from 13 on, and 52 units found failed by 25, seen from the start.*

    mu = 23.72, sigma = 1.51:  l > -41.1456       mu = -79, sigma = 37:  l > -42.2839       every mu at sigma = 6:  l < -47.21

(b) *3 failures at 79, each seen from 67 on, and 30 in (20, 78], each seen from 10 on.*

    mu = 52.90, sigma = 12.65:  l > -11.5417      mu = 75.5, sigma = 1.87:  l > -12.7394     every mu at sigma = 4.1: l < -13.23

*Proof.* The numbers are enclosed in interval arithmetic; at the middle `sigma` four values bound the whole line, by Lemma 5 (`two_peaks.py`). It is left to show that on each side of the line the highest value is reached, that is, that no way to the edge is as high.
*`sigma` below the line.* `b` is bounded below. If `b` stays bounded, `|c| -> inf`: for `c -> inf` a failure's `log h - int h -> -inf`, for `c -> -inf` its `log h`. If `b -> inf`, go to a part on which `mu` tends to some `m`. In (a) the units found failed go to `-inf` like `b^2` unless `m <= 25`, and a failure at 26 seen from 13, whose density is at most `b h(z)` with `h` at the end times `exp(-int h)`, does so unless `m = 26`. In (b) `m = 79` is asked for by the failures and an `m <= 78` by the interval. What rises does so like `log b`. So `l -> -inf`.
*`sigma` above the line.* For `b` bounded below as before. As `b -> 0`, let `rho = b h(z_t)` be the rate at the start `t` of a failure at `y`. Its density is `b h(z_y) exp(-int h)`, with `h` at its *end*, and `int h >= rho (y - t)`, as `h` rises. `log h(z_y) - log h(z_t) = int g dv <= b (y - t) g(z_t)`, as `g` falls.
If `b g(z_t) -> 0` the density is at most `(1 + o(1)) rho exp(-rho (y - t))`. If not, `g(z_t) >= delta/b` along a part, so `z_t` and `z_y = z_t + b (y - t)` go to `-inf`, the density goes to 0 and `l -> -inf`. (An earlier version had the rate at the start in the density; its second reader found it.) So in (a) the 12 failures add at most `12 log(1/(13 e))` in the limit: `limsup l <= -12 log(13 e) = -42.7794`, below the peak there. In (b) three such rows alone allow more than the peak, so the intervals count too: with `rho` their rate at the start, in the limit
(`h` changes by a share that goes to 0 over a bounded span of ages, or `rho -> 0`) `l` tends to at most `3 log(rho e^(-12 rho)) + 30 log(e^(-10 rho) - e^(-68 rho)) <= -26.03`. []

(With the interval read as `P(z in range)/S(start)`, `e^(-rho (20 - 10)) - e^(-rho (78 - 10))`.)

**For a guide:** "a Normal or LogNormal with windows has one peak" is true of the four first lines of the table and of no others. The package proves one peak only on failures and running units with late starts, which Theorem 2 covers; its fits to (a) and (b) say "not proven", as they should. The fourth line is free: `prove_one_peak` can take units found failed with early ends by turning the ages round.

## What the data say (they prove nothing)

`profiles_that_dip.py`, seed 1, random rows, 40 s each: failures and running units with late starts, 15,399 samples, no profile that falls and rises again. With other rows there are: 119 of 14,841 (found failed, late starts), 6 of 13,731 (intervals, late starts), 125 of 14,468 (running, early ends), 87 of 11,638 (running, both).
