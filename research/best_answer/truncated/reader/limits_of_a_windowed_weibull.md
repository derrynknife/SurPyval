# Every way to the edge for a Weibull with windows

Worked out by a reader before seeing `docs/proofs/truncated.rst`. (I had seen the
docstring of `fitters/_truncated_maximum.py`, which names three limits, but not a
proof that there are no others.) No sample is used.

## Setting

`y` is the log age. The cumulative hazard of a Weibull is `H(y) = e^(b y - a)`, `b > 0`,
`a` any number; `S = e^-H`. Unit `i` failed in a range `[l, r]`, and is only in the data
because it failed in its window `[L, R]`, `-inf <= L <= l <= r <= R <= inf`. An exact failure
has `l = r = y`, with `L < y <= R`. A row whose range is its window says nothing and is left
out. The likelihood of a row is

    range:  (S(l) - S(r)) / (S(L) - S(R)),      exact:  b H(y) S(y) / (S(L) - S(R)).

Let `t_1 < ... < t_m` be all the finite ends and ages in the data, and `H_j = H(t_j)`.
The log-likelihood `l(a, b)` is continuous, so all that can go wrong is at the edge of
`{b > 0}`. Take any sequence `(a_n, b_n)` that leaves every compact part of it. It has a
subsequence along which `b` tends to `b*` in `[0, inf]`, and any further quantity
below tends to a limit in `[-inf, inf]`. So these cases are all there are:

- A. `0 < b* < inf`, and `a` to `+inf` or to `-inf`;
- B. `b* = inf`;
- C. `b* = 0`.

Write `Lambda = e^-a`, so that `H(y) = Lambda e^(b y)`.

## Theorem 1 (the list)

*Along such a subsequence the law given each window tends to one of these.*

| | | `L`, `R` finite | `R = inf`, `L` finite | `L = -inf`, `R` finite | no window |
|---|---|---|---|---|---|
| **rising(h)**, `0 < h < inf` | density in `y` | `e^(h y)` | all after every age | `e^(h y)` | all after |
| **falling(h)**, `0 < h < inf` | density in `y` | `e^(-h y)` | `e^(-h y)` | all before every age | all before |
| **flat(p)**, `0 <= p <= 1` | density in `y` | even | all after | all before | `p` before, `1 - p` after |
| **one age(t, p)**, `-inf <= t <= inf` | all at | the point of the window nearest `t` | the same | the same | `t` |

*(In the last, where `t` is an end of ranges inside a window, a share `p` lies just before it.)
"Before every age" and "after every age" are outside `[t_1, t_m]`.*

**A, `a` to `+inf`.** `Lambda` to 0, so every `H_j` to 0, and `S(u) - S(v) = (H(v) - H(u))(1 + o(1))`. With `R`
finite the ratios tend to those of `e^(b* y)`: a range has `(e^(b*r) - e^(b*l)) / (e^(b*R) - e^(b*L))` (with `e^(b*L) =
0` for `L = -inf`), an exact failure `b* e^(b*y) / (e^(b*R) - e^(b*L))`. With `R = inf` the denominator is `S(L)`, to 1: a finite `r`
has a likelihood that goes to 0, and `r = inf` one that goes to 1. This is rising(b*).

**A, `a` to `-inf`.** `Lambda` to infinity, and `H(v) - H(u) = Lambda (e^(b v) - e^(b u))` to infinity for `u < v`: `S(v)/S(u)` goes to
0. All of a window's mass goes to its lower end: a range with `l = L` goes to 1, one with `l > L` to 0, an exact failure
to 0, as `H e^(-(H(y) - H(L)))` does. This is one age(-inf).

**B.** Put `mu = a/b`, so that `log H_j = b (t_j - mu)`. The differences `log H_j - log H_k` go to infinity, so at most one
`log H_j` has a finite limit; for all others `H_j` goes to 0 (below) or to infinity (above). Let `t` be the limit of `mu`.
- A window with `H(L)` to 0 or `L = -inf`, and `H(R)` to infinity or `R = inf`: its mass goes to 1, and all of it lies between the
  points where `H` goes to 0 and those where it goes to infinity, that is, at `t`. If one `H_j` has a limit `c`, in `(0,
  inf)`, a share `p = 1 - e^-c` is before `t_j = t`.
- A window with `H(R)` to 0 or to a finite limit: `S(u) - S(v)` is of the order `H(v)` for `v <= R`, and `H(v)/H(R) = e^(-b (R - v))` goes to 0 for `v < R`. All
  the mass goes to `R`.
- A window with `H(L)` to infinity or to a finite limit above 0: `H(v) - H(L)` goes to infinity for `v > L`. All goes to `L`.
In each case this is the point of the window nearest `t`.

**C.** All differences `log H_j - log H_k = b (t_j - t_k)` go to 0. Let `c` in `[0, inf]` be the limit of the `H_j`, the same for all.
- `c < inf`. In a finite window the density in `y`, `b H e^-H`, has a ratio between two points that goes to 1: even. `S(L)`
  goes to `e^-c` for finite `L`, so with `R = inf` a finite `r` goes to 0; with `L = -inf` a finite `l` goes to 0; without a window
  "failed by" goes to `p = 1 - e^-c`. This is flat(p), `0 <= p < 1`.
- `c = inf`. Then `H(v) - H(u) = Lambda (e^(b v) - e^(b u)) = b Lambda (v - u)(1 + o(1))`. Let `h` in `[0, inf]` be the limit of `b Lambda`.
  `S(v)/S(u)` goes to `e^(-h (v - u))`, and the density of `y` given survival to `u`, `b H(y) e^(-(H(y) - H(u)))`, to `h e^(-h (y - u))`. For `0 < h < inf`
  this is falling(h), with `R = inf` too. `S(L)` for finite `L` goes to 0, so without a lower limit all is before
  every age. For `h = 0`: with a finite window even, by the ratio of densities; with `R = inf` a finite `r` goes to 0:
  flat(1). For `h = inf` all goes to the lower ends: one age(-inf). []

**So the list is complete**: every subsequence is in A, B or C, and each has been followed to its end.

## Theorem 2 (the number to beat)

Let `V(limit)` be the log-likelihood of the data under a limit law (an exact failure counts with its density in `y`), and `B` the
supremum of `V` over all laws of the table, `inf` if an exact failure is at the one age.

*(i) No sequence to the edge has a log-likelihood with a limit above `B`, and some have one as near `B` as one likes.
(ii) There is a highest point exactly when some Weibull has `l >= B`.*

**Proof of (i).** In A and C every row's likelihood converges to a finite number, so `l` goes to `V`. In B a range's does too.
An exact failure's density is at most a constant times `b`. If no single age explains every row, there are a row `i` with `l_i > L_i` and a row `k` with
`r_k < R_k` and `d = l_i - r_k > 0`. If `mu` is at or below their middle, `H(l_i) >= e^(b d/2)`, and row `i` has at most
`e^(-(H(l_i) - H(L_i)))` (times `b H` if exact), below any power of `e^-b`. If it is above, row `k` has at most a constant times `e^(-b min(d/2, R_k - r_k))`. So `l`
goes to `-inf` in spite of the factors `b`. If one age explains every row and one is exact, `b` to infinity with `mu` at that age gives
`l` to `inf`. The second half: each law of the table is the limit of the sequence that it was found from, with any `h`, `p` or `t`.

**Proof of (ii).** Let `l(theta_0) >= B`. If the supremum of `l` is above `B`, a sequence that rises to it stays, by (i), in a compact part of `{b > 0}`,
and `l` is continuous: attained. If it is `B`, it is attained at `theta_0`. If every Weibull is below `B`, the supremum is `B` by (i), and not attained. []

## Theorem 3 (four things that are enough)

*There is a highest point if all these hold: (1) some row has `L = -inf` and `l > -inf`; (2) some row has `R = inf` and `r < inf`; (3) some
row has `l > -inf`, `r < inf` and `L = -inf` or `R = inf`; (4) no one age explains every row: the largest `l` of the rows with `l > L` is above the
least `r` of those with `r < R`.*

**Proof.** By the table the row of (1) has likelihood 0 under every falling(h), that of (2) under every rising(h), that of (3) under every flat(p): with `R = inf` as `r` is finite, with `L = -inf` as
`l` is. By (4) every one age(t) gives some row 0: a row is not at 0 only if the point of its window nearest `t` is in its range, that is, if `t >= l` or `l = L`, and `t <= r` or `r = R`. So `B = -inf`. []

*They are not needed:* where one fails, `B` is finite, and Theorem 2 (ii) decides.

## Theorem 4 (none)

*There is no highest point (a) if one age explains every row and some row is exact, or `t` can be chosen inside every range (or beyond the window's end that the range
reaches), not only at an end that ranges share; (b) if no row has both ends finite, every window has at most one finite end, and the rows without a window all are "failed by" or all "still running".*

**Proof.** (a) `B = inf`, or `B = 0` as every row has likelihood 1 under one age(t); (b) `B = 0`, by flat(1) or flat(0). Every Weibull gives a range that is not its window less than 1, so `l < 0`. Theorem 2. []

If the ranges only touch at one age, `V` is `n_1 log(n_1/n) + n_2 log(n_2/n)`, `n_1` ending and `n_2` starting there, and nothing follows by itself: a Weibull can be above it, as a window raises a row's probability.

## Theorem 5 (failures and running units, late entry: an exact condition)

*Let every row be exact or still running, `R = inf` in all, `l_i = y_i`, `n` the failures, and two or more things not explained by one age (4). If some `L = -inf` there is
a highest point. If every `L` is finite there is one exactly when*

    sum over failures of y  >  n * sum (y^2 - L^2) / (2 sum (y - L)),      sums on the right over all rows.

**Proof.** Put `k = b Lambda`. The hazard in `y` is `k e^(b y)`, and

    l = sum_failures (log k + b y) - k sum int_(L)^(y) e^(b u) du.

With all `L` finite this makes sense for every real `b`. It is concave in `(log k, b)`: linear terms less integrals of `e^(log k + b u)`. Weibulls
are the points with `b > 0`; those with `b = 0` are falling(k). For a given `b` the best `k` is unique, and the profile `P(b)` is concave. At `b = 0`, `k = n / sum (y - L)`, and
`P'(0) = sum_failures y - k sum (y^2 - L^2)/2`. If `P'(0) <= 0`, `P(b) <= P(0)` for `b > 0`, so `B >= P(0) >= l` everywhere, and `P(0)` is reached by no
Weibull unless `P` is constant on some `[0, b]`; there it would be, as an analytic function, constant for all `b`, and one age would explain every row (else `P` goes to `-inf` as `b` grows). So
there is none. If `P'(0) > 0` some Weibull is above `P(0)`, the best falling(h). Rising and flat give a failure with `R = inf` the likelihood 0, and one age is excluded. So it
is above `B`: Theorem 2. If some `L = -inf`, falling is excluded as well, as `l = y > -inf`: `B = -inf`. []

The data need a failure (`n >= 1`): without one all rows are still running, and `one age(inf)` explains them.

## What is left open here

Where flat or a power is the best limit and rows have a finite `R`, or are ranges, Theorem 2 leaves the question to the fit: a fit
above `B` proves a maximum. A fit below `B` proves only that *it* is not one.

## The other families

A, B and C are as above for any `W = b y - a` with a continuous density. What changes is A, and C with `|a|` to infinity, by the two tails: a tail like `e^w` gives a power by the location alone
(`h = b*`), one that falls faster than every `e^w` gives it with `b` to 0. This has to be done for each tail.
