# Frailty in recurrent-event models: is there a best answer, and is the fit it?

Working notes, not part of the package. The arguments that the package uses are
in the docstrings of `surpyval/utils/frailty_proof.py`,
`surpyval/recurrent/_frailty_proof.py`,
`surpyval/recurrent/regression/_cox_frailty_proof.py` and
`surpyval/univariate/_pooled_rate_proof.py`. No one but their writer has
checked them yet.

## Where it stands

| Model and data | Is there a maximum? | Is the fit it? |
|---|---|---|
| `CrowAMSAA`, `Duane`, `CoxLewis`, `ProportionalIntensityNHPP`: gamma, log-normal | yes, unless a direction of `_separation` (refused) or every event is at the end of its own cluster's watch (open) | proven at every fit; up to 100 clusters (gamma) or 25 (log-normal), and on request with more |
| the same, inverse Gaussian | yes, unless a direction | proven up to 8 clusters, and on request with more |
| the same, positive stable | open | open: its log has a log-concave density only for an index of 1/2 or less (Simon 2012) |
| a power law with every system watched late | none where the shape falls to 0: refused, on a proof | as above |
| `SplineNHPP` with covariates, with a frailty, all watched from 0 | yes, where the fit is proven | proven at every fit |
| `SplineNHPP`, any system watched late | open | open: `exp(s)` at the start is given back, which is convex |
| `CauseSpecificFrailty` | as gamma | proven at every fit |
| `RecurrentCoxFrailty` | always, unless a coefficient runs off | proven on request; at a given `theta` at every fit |
| nested gamma | yes, with one event before the end of its item's watch | proven on request, unless a variance is 0 |
| `JointFrailty` | log-normal, every terminal event seen: a condition that is enough, see below | open |
| `pooled_rate`, rates | yes, with one event | proven at every fit |
| `pooled_rate`, probabilities | yes, exactly where one source has both events and trials without | proven at every fit, up to 100,000 trials a source |

## Two peaks in the variance

Three systems with 200 events each where 200 were expected, nine with 2 where
0.15 were, thirty with none where 0.15 were. The likelihood falls from a
variance of 0 (the big systems are alike), and has a second peak near 1.5 (the
small ones are not). With eight small ones the peak at 0 is the higher (gamma
and log-normal), with nine the other. So a negative score at 0 does not prove
that 0 is best (`test_two_peaks_and_which_is_higher`).

## JointFrailty

At a given `theta` and `alpha` the likelihood is concave in the rest. The two
that are left are not a matter of one ceiling: `alpha` multiplies the frailty's
log inside the integral, which breaks the joint concavity that the log-normal
has in `theta`.

It need not have a maximum, it seems. `joint_run_off.py` has 24 units whose
terminal ages are exactly log-normal. The best likelihood at a terminal shape
`kt` is below the limit `B`, a log-normal terminal age that tells the frailty,
by about `90 / kt^2`: it only rises. (Seen in numbers, not proven: a proof has
to show that nothing elsewhere is above `B`.) The fit runs to a shape of 28,000
and says `unverified`.

The `1 / kt^2` has a closed form, with every terminal event seen: `pi^2 / 12`
over the variance of the log terminal ages, times the square of the coefficient
of the regression of the counts on the standardised log terminal age, times the
sum of `(n - mu)^2 - mu` (Theorem 24, `joint_next_to_the_limit.py`). So counts
that differ more than Poisson counts about that regression are enough for a
best answer, but for one exception of measure 0.

The other end that looks open, `theta` to 0 with `alpha^2 theta` held, is a
frailty of the terminal event alone. In the standard deviations of the two
effects it is an ordinary point, and the slope there is 0 only by chance.

## Nested

Both variances are covered by cells (Lemmas 9 and 10 and Theorem 25 of the
page): in `1 / theta` the best likelihood, less the gammas' constants, is convex,
so a cell is bounded by its corners; next to 0 Jensen's inequality carries the
bound over. 320 to 490 ceilings and under a second for 15 to 24 items. On
request (`_nested_frailty_proof.check_nested`). A best variance of 0 is open:
the bound next to 0 rises by `n theta / 2`, faster than the likelihood falls.

## What the data need

"Runs off" below is a direction of `_separation`: a covariate that separates
the events from time watched without one, or every event at the very end of all
that was watched with its covariates. Both halves are proven unless it says
otherwise. The samples are in `tests/recurrent/test_frailty_verified.py` and
`tests/univariate/test_pooled_rate_proof.py`.

- **Gamma or log-normal frailty** (`CrowAMSAA`, `Duane`, `CoxLewis`,
  `ProportionalIntensityNHPP`). Enough: nothing runs off, and one event comes
  before the last age of its own cluster (with covariates that differ within a
  cluster: before the end of its own item's watch). Needed: nothing runs off, and not
  every event at the last age of its cluster with two or more in one. Between
  the two, at most one event to a cluster and each at its end, it is decided for
  each sample: a best answer if and only if some point reaches a limit `B`
  (Theorems 20 and 21 of the page). For the gamma the fit settles it. *Short:*
  one failure each at 10, 14, 30, 55. *Enough:* at 10, 28, 30, 33. For the
  log-normal it is enough that the logs of the ends are skewed to the left. Systems
  without an event, and a variance of 0, are no obstacle.
  *Short:* failures at 10, 10 in system 1 and 14, 14 in system 2, each at the
  end of its watch, and system 3 run to 9 without one. *Enough:* the first of
  them at 4.
- **The same, inverse Gaussian.** Exactly: nothing runs off.
- **A power law, every system watched late**, any of the three: also that the
  likelihood does not rise as the shape falls to 0. There is no rule on the
  ages in plain words; the fit works it out. *Short:* systems watched from 10 to
  90, 95 and 80, with failures at 10.5, 11, 12; 10.2, 11; 10.9.
- **`CauseSpecificFrailty`.** Enough: nothing runs off for any type, and each
  type with a shape (all but `HPP`) has an event before the end of its item's
  watch. The converse is open.
- **Nested gamma.** Enough: nothing runs off, and one event before the end of
  its own item's watch. The converse is open.
- **`RecurrentCoxFrailty`.** Exactly: no coefficient runs off, the condition of
  `AndersenGill`. Any event will do without covariates. *Short:* two items in
  the group `Z = 1`, neither with an event. *Enough:* one of them with one.
- **`pooled_rate`, rates.** Exactly: one event at any source.
- **`pooled_rate`, probabilities.** Exactly: one source with both an event and
  a trial without one; or every source with one trial, and both kinds seen
  (then no spread is told from another). *Short:* 0 of 5, 3 of 3, 0 of 5, 0 of
  2, 2 of 2. *Enough:* 1 of 5 for the first.
- **`JointFrailty`**, log-normal, every terminal event seen, no covariates.
  Enough: the counts differ more than Poisson counts about their regression on
  the log of the terminal age, `sum (n - mu)^2 > sum mu`, and a frailty of the
  terminal event alone is not the best. The rest: open.
- **`SplineNHPP` with covariates or a frailty, watched from 0; positive
  stable:** open.

No refusal here is by a count or a rule of thumb. One statement was: a best
`theta` above 100 of `RecurrentCoxFrailty` was said not to exist.
