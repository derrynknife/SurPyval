# How many peaks over the variance of a shared frailty?

**Theorem.** *Exponential baseline, no covariates, frailty gamma, lognormal or
inverse Gaussian. For every K there are 2K groups for which the best
log-likelihood at the variance theta has at least K peaks in theta > 0.*

A group with an Exponential baseline is its number of failures `D` and its total
time watched `T`. Let `l` be the log of the rate and `w` that of the frailty. Less a
number that does not depend on the parameters, the group adds

    log of the mean over w of exp(-T h(w + l - log(D / T)) (1 + o(1))),   h(y) = e^y - 1 - y,

as `D (w + l) - T e^(w+l)` is highest at `w + l = log(D / T)`; the `o(1)` is `D / T - 1`.

*Step 1, the data.* Let `R` and `B` be numbers to be chosen, `a_j = R^j` and `t_j^2 = B
a_j` for `j = 1..K`. For a small `e` take, for each `j`, two groups with `T = 1 / (e a_j)`
and with `D` the whole numbers nearest to `T exp(t_j sqrt e)` and `T exp(-t_j sqrt e)`.
(Rounding moves `log(D / T)` by the order `e`.)
`T` is a real number here. For whole numbers take `R` whole and `e = 1 / (M R^K)` with `M`
whole, so that `T = M R^(K - j)`; a small `e` is then a large `M`.

*Step 2, the limit.* Put `theta = e s`, `l = sqrt(e) m`, `w = sqrt(e) x`. As `e` tends to 0:

- the law of `x` tends to the normal with variance `s`: exactly so for the lognormal, and
  for the other two as `nu (w - e^w + 1)` and `-w/2 - nu (cosh w - 1)` tend to `-x^2 / 2s`;
- the exponent of a group tends to `-(x + m -+ t_j)^2 / (2 a_j)`.

Both factors are log-concave in `x`, and log-concave functions that
converge at each point to one with a finite integral above 0 have integrals that
converge. So a group adds, less a constant, `-log(a_j + s) / 2 - (m -+ t_j)^2 / (2 (a_j +
s))`, uniformly for `(m, s)` in closed bounded sets with `s > 0`. The two groups of each `j`
are mirror images, so `m = 0` is best, and as each side is concave in `m` the best values
converge too, uniformly for `s` in a closed range above 0, to

    F(s) = - sum over j of [log(a_j + s) + t_j^2 / (a_j + s)].

*Step 3, K peaks of F.* `-s F'(s)` is the sum of `s / (a_j + s) - s t_j^2 / (a_j + s)^2`.

- At `s = a_i` the first terms add up to less than `K`, and the second term of `j = i` is
  `B / 4`. Take `B > 4 K`: `F' > 0` there.
- At `s = a_i sqrt R` the first term of `j = 1` is at least 1/2, and the second terms add
  up to at most `B` times the sum of `min(a_j / s, s / a_j)`, which is at most `2 B R^(-1/2) /
  (1 - 1/R)`. For a large `R` that is below 1/2: `F' < 0` there.

So `F` has a local maximum between `a_i` and `a_i sqrt R`, for each `i = 1..K`, higher than at
both. For a small `e` so has the best log-likelihood at `theta`. QED

These are peaks of the whole likelihood too. At each `theta` it is concave in `l`, and the
best `l` is unique and moves continuously with `theta`; so a peak of the best over `l`, with
its `l`, is a local maximum in `(l, theta)`.

An arithmetic check, not evidence: gamma, `K = 3`, `R = 1e5`, `B = 14`, `e = 1e-18`, in 60
digits: peaks near `theta` = 1e-12, 6e-8 and 0.003 (`peaks.py`).

What it means: groups of very different sizes each see variances above one over their
own number of failures, and can each ask for one of their own.

**No set of starts over `theta` that is fixed before the data is enough**, for a climb on the
best log-likelihood at `theta` that is continuous and never falls. (The proof is another
reader's.) Take `K = 2`, `B` fixed, and `s_1 < s_2` at the two peaks of `F`. As `s_i` is of the
order of `a_i`, `F(s_1) - F(s_2)` is `log R` and a number that stays bounded, so for a large `R`
the first peak is the higher. Take `e` so small that every start is above `e s_2`. To get to the
first peak a climb has to pass `e s_2` and then `e a_1 sqrt R`, where the function is lower: it
would fall on the way. Starts placed by the data are another matter.

Not shown: Weibull and Cox baselines, and the
positive stable.
