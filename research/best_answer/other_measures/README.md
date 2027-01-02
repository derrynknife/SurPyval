# Measures other than the likelihood

Working notes and the scripts behind the counts. The arguments are in the
docstrings of the package's modules; nothing here is imported by it.

| Script | What it counts |
|---|---|
| `offset_spacings_study.py SEED N` | spacings with an offset: proven, none, undecided |
| `least_squares_study.py SEED` | least squares over the plane, against the fit |
| `plot_study.py SEED N` | the straightest plot over every offset |
| `moments_study.py SEED` | when the moment equations have a solution, against the fit's warning |
| `buckley_james_study.py` | every root for one covariate, against the fit |
| `several_roots.py` | a scan for several roots: log-rank RankAFT, CoxAalen |

They use `_spacings_gap`, `_squares_gap` and `_plot_gap` of a fit, and call the
private functions directly.

## Open, and what is in the way

- **Spacings, a window** (but an Exponential or a Rayleigh): a window takes
  away the log of its own probability, once a row. That is convex, and no
  coordinates make up for it.
- **Spacings, Gamma, Beta, InverseGaussian, Gompertz**: there is a best answer,
  by the data. A range of ages is not known to be log-concave in their
  coordinates. What is proven of their likelihood with intervals carries over
  as it stands.
- **Least squares with an offset, or of three parameters**: the rectangles
  would be boxes of three sides. Not tried.
- **Least squares, a unit withdrawn first**: where the fit does not beat the
  step at the first failure it is open whether some member does. The ceiling
  shows that none does by more than 1e-6 of the sum.
- **Moments that no member has**: the closest member, if there is one.
- **Log-rank RankAFT**: no second root in 624 small samples (one covariate, 12
  standard errors either side). That is no proof.
- **CoxAalen with other additive covariates**: several roots, shown.
- **BuckleyJames**: none or several, shown.
