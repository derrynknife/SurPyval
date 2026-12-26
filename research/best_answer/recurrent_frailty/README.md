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
| `CrowAMSAA`, `Duane`, `CoxLewis`, `ProportionalIntensityNHPP`: gamma, log-normal | yes, unless a direction of `_separation` (refused) or every event is at the end of its own cluster's watch (open) | proven at every fit; log-normal of more than 300 clusters on request |
| the same, inverse Gaussian | yes, unless a direction | proven at every fit |
| the same, positive stable | open | open: its log has a log-concave density only for an index of 1/2 or less (Simon 2012) |
| a power law with every system watched late | none where the shape falls to 0: refused, on a proof | as above |
| `SplineNHPP` with covariates, with a frailty, all watched from 0 | yes, where the fit is proven | proven at every fit |
| `SplineNHPP`, any system watched late | open | open: `exp(s)` at the start is given back, which is convex |
| `CauseSpecificFrailty` | as gamma | proven at every fit |
| `RecurrentCoxFrailty` | always, unless a coefficient runs off | proven on request; at a given `theta` at every fit |
| nested gamma | yes, as gamma with a rate for each item | open: two variances |
| `JointFrailty` | not always, see below | open |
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

It need not have a maximum. `joint_run_off.py` has 24 units whose terminal ages
are exactly log-normal. The best likelihood at a terminal shape `kt` is below
the limit `B`, a log-normal terminal age that tells the frailty, by about
`90 / kt^2`: it only rises. (Seen in numbers, not proven: a proof has to show
that nothing elsewhere is above `B`.) The fit runs to a shape of 28,000 and
says `unverified`.

The other end that looks open, `theta` to 0 with `alpha^2 theta` held, is a
frailty of the terminal event alone. In the standard deviations of the two
effects it is an ordinary point, and the slope there is 0 only by chance.

## Nested

The ceiling that touches the best likelihood needs, for each cluster, the
highest of `psi(l_1, .., l_J) + sum m_j l_j` over its items' exposures, as a
function of two variances. The easy bound (each item's best at each `v`) does
not touch. A covering of two variances by such ceilings, each with bounds on
its second derivatives, is what is missing.
