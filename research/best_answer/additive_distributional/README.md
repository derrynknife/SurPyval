# Additive hazards, distributional, accelerated life, excess hazard

Working notes. The arguments are in the docstrings of the modules named here;
this is what they cover, what they leave out, and how they were checked.

## The one idea

Each of these likelihoods is concave once a few numbers are held: the slopes of
the spread, the baseline's place and spread, the direction of a line, a
coefficient. Hold them, find the best of the rest, and keep the slopes (dual
multipliers) found there. Those slopes, or slopes made from them that balance
as well, give a bound that is an explicit function of the held numbers, above
the likelihood everywhere and touching it where they were found. Each term of
the bound is made convex in the held numbers, so over a box it is highest at a
corner. Boxes are halved until each corner is below the fit + 1e-6. The error
of a box is of second order, so near the fit about as many boxes are left at
each halving, and the proof ends.

Far off, a bound of its own falls without end, or a limit is compared.

## Where it stands

| Model | Data | Best answer? | Is the fit it? | When |
|---|---|---|---|---|
| ExcessHazard, no covariates kept, or one interval and covariates that name groups | all it takes | decided | proven | every fit |
| ExcessHazard, one covariate, any intervals | all it takes | decided but for ties | proven, or a limit is as high | on request |
| ExcessHazard, no background rate at the events | all it takes | by the proof | proven | every fit |
| ExcessHazard, several covariates | | refused where groups separate; else open | open | |
| Distributional, one law or regression to a group | as the law itself | decided as each group is | proven | every fit |
| Distributional, seven laws, covariates on both parameters | exact, running, found failed by an age | shown where failures on each side are on no plane | proven, 1 to 3 covariates on the spread | small samples with one: every fit; else on request |
| Additive hazards: Weibull, LogNormal, LogLogistic, Normal, Gumbel, Logistic | exact and running | a peak, given the fit | highest up to a stated shape or scale | on request |
| AcceleratedLife, Weibull, Exponential, LogNormal, life a line in one stress | exact, running, found failed by an age | by the proof | proven | every fit |

## Open, and why

- *Rows known between two ages, and windows*, for `_spread_lines` and `_peak`.
  An interval's `psi` has two arguments; the second derivative is bounded by
  the same 1, so it can be done. Windows take away a log of a chance, which is
  not concave with the held numbers held.
- *Gamma*, both models: its shape is not a spread. No majorant is known here.
- *Additive hazards held at a hazard of 0* (a group in which nobody failed).
  The limits of the support would have to enter with multipliers of their own.
- *Several stresses in a life that is a sum.* The directions are a cone with as
  many sides as there are stress rows at its edge. The same bound holds inside.
- *A life model of the user's own.* Nothing is known of the function. The fit
  with a life to each stress bounds it, and equals it only where there are as
  many stresses as parameters.
- *ExcessHazard with several covariates.* The ceiling over a box is the same.
  The ways out are the faces of the hull of the covariates, each a smaller fit.
- *Ages at the covariate's far end.* With 6 to 9 units, about one sample in ten
  is left undecided: a few units take all of the weight far off, and doubles do
  not hold the rest.

## Counterexamples

- *Two peaks, ExcessHazard*: 19 of 363 random samples of 4 to 13 units with
  large population rates have two or more (one has three). Six units whose
  fit is an ordinary peak while the likelihood is higher as the coefficient
  runs off: `test_a_peak_with_a_higher_limit`.
- *Two peaks, one mean and a spread to each group* (Behrens-Fisher): failures
  at 0, 0.1, 0.2, 0.3 and at 4, 4.1, 4.2, 4.4. So there are no coordinates in
  which a Normal with covariates on the spread is concave, complete data or
  not. (With the spread's slopes held it is, and that is what is used.)
- *Two peaks, a linear life*: means 0.048, 33.34, 0.8, 0.252 at the stresses 1,
  3, 4, 8 (known before).

## Checks

Every ceiling was compared with the likelihood at random points of random
boxes, and every proven fit with searches from several starts of a likelihood
written from scipy's laws. Seeds were fixed first. Nothing proven was beaten.

| | Samples | Proven | Beaten |
|---|---|---|---|
| ExcessHazard, one covariate, dense search | 363 | 327 a maximum, 30 none, 6 undecided | 0 |
| Distributional, Normal, Weibull, Logistic, 6 to 12 units | 306 | 161 | 0 |
| Additive hazards, Weibull, Gumbel, Normal, 8 to 24 units | 125 | 109 | 0 |

(400 were drawn for the first; 37 had an interval with no event, which a fit
refuses. The tests in the package repeat smaller versions of all three.)
