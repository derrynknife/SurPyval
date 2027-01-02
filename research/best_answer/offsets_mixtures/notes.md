# Offsets, a known hazard ratio, mixtures, and cure shares

The arguments are in the docstrings of the modules named below. Here: what is
settled, what is not, and what is missing. No second reader yet.

## Settled

| Fit | Data | Answer | Where |
|---|---|---|---|
| Exponential, offset | any censoring; windows where every row known by a range starts at the first failure or later | highest point proven | `fitters/offset_proof.py` |
| Rayleigh, offset | any censoring | the same | the same |
| Gompertz, offset | failures, running, late entry | the same | the same |
| InverseGaussian, offset | complete, `3 n1 < n` | highest point, or none | `fitters/offset_formula.py` |
| Gamma, offset | complete | number of peaks, the highest | the same |
| Weibull, LogNormal, LogLogistic, offset | failures, running, found failed | the same | `fitters/offset_profile.py` |
| Known hazard ratio | per family | concave | `fitters/hazard_ratio_proof.py` |
| Mixture of Exponential, Rayleigh, Geometric (any censoring), Poisson (complete) | no windows | best of all mixtures, where no further part helps | `_mixture_proof.py` |
| Mixture of the seven location-scale families | failures, running, found failed | a peak beside the fit; better than one law | `_mixture_peak.py` |
| Mixture cure without covariates | as a limited share | highest point proven | `distributional/_by_univariate.py` |
| Mixture cure, constant share, best at 1 | failures, running | the highest is there | the same |

## Not settled, and why

- **Late entry with an offset** (Weibull and the others): the inner problem at a
  fixed offset is not concave for the LogNormal and LogLogistic, and the
  profile has a kink at each entry. Two peaks do occur.
- **Intervals with an offset**: the inner problem is concave, the bounds on a row
  with two ends are not written.
- **Gamma with an offset and censoring**: concave at a fixed *shape* of 1 or more
  in (offset, scale), so the shape is the one number left. Needs bounds on the
  derivatives of the incomplete gamma function in its shape.
- **BirnbaumSaunders with an offset**: concave at a fixed offset, in other
  coordinates than `a + b log(age)`. The same method would do.
- **ExpoWeibull, GeneralizedGamma, GeneralizedF with an offset**: two numbers left
  or more.
- **Two peaks without late entry**: none found (`look_for_two_peaks.py`), and no
  proof that there never are.
- **A mixture of two where a third part helps**: the function `D` is above 0
  somewhere, so it does not bound mixtures of two alone. Cells of pairs of
  parameters would.
- **Mixtures that can shrink onto a failure**: whether the peak is the highest
  of the ordinary ones, and which data have none.
- **Mixture cure, a covariate that is a number**: two peaks in ten units
  (`shares_with_covariates/notes.md`, 5.1), so no coordinates make it concave.
- **LogLogistic cure models with groups**: at a fixed shape a mixture's groups come
  apart, each with a limited share of its own. What is left is the common shape:
  ceilings over ranges of it for each group, tilted so that their slopes cancel
  at the fit, and added. Not built. Promotion time: nothing known.
- **Gamma zero-inflated with units still running**: as the Gamma regression.
- **Mixture cure, constant share, several lives, too short a follow-up**: proven
  only where in each life group the failures are at least the sum of `F / S`
  over its running units; and not for a Weibull or a LogLogistic.
- The other open cases of `shares_with_covariates/notes.md`, section 6, were not
  taken up: zero-inflated Exponentials without a maximum, promotion time whose
  failure ages `theta`'s covariates reproduce, and ranges in the cure models.

## A share of 1 is an answer, where the share has no covariates

The fit refuses such data, or says "no finite maximum", as its search is on the
logit. The value is one the model takes (`fixed={'lfp_p': 1}`), as a distribution
with a limited share already reports it. `best_at_one` proves it. Reporting it as
the fit would change refusals that the docs describe and tests hold, and needs a
rule for the bounds on `lfp_p`: a decision for the maintainer.

## Scripts

Seeds are the first argument. Each compares the package with a search of its own,
or counts how often something is settled.

## What the proofs cost, and one accepted exception

A proof runs at every fit where it takes less than about a fifth of the fit's
time. Measured on four cores, medians, in ms:

| Units | InverseGaussian fit | of it the proof | `highest_peak` on a Weibull |
|---|---|---|---|
| 20 | 34 | 7 | 300 |
| 200 | 54 | 14 | 300 |
| 2,000 | 78 | 28 | 2,500 |

- The InverseGaussian's is over a fifth and runs at every fit all the same: 28
  ms at 2,000 units are not noticed, and a label that hangs on the sample's
  size would be worse.
- `highest_peak` runs on request, and in a fit only where the search ended
  without a peak or there are few distinct failures.
- A Gamma's data are first asked for a peak at a few offsets, which is enough
  to know that there is one; all its peaks are counted only where none is seen.
