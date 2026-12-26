# A fit made inside another

Does a refusal of the inner fit stop the outer one, though that has an answer?
Read and tried on dev a67701e4a against 0.35: some 260 calls on each, on a
covariate that separates, equal ages, no failure, and events at the end of the
watch. Nothing that 0.35 fitted stops for an inner refusal in what was run.

`quiet_maximum_warnings()` and `fit_anyway()` both turn the regressions' refusal of
a separating covariate off. Neither turns off "every failure at one age", "no unit
failed" and too few distinct ages: a caller that can go on without the fit needs an
`except` as well.

| Place | Inner fit refused | What the user sees | 0.35 |
|---|---|---|---|
| `bayes/fitting.py`, `bayes/model.py` | caught, or never refused | the posterior | same |
| `bayes/regression.py` (by cause too), `bayes/frailty.py` | equal ages or no failure: stops | "fit_bayes starts from the maximum-likelihood fit, which refuses these data" | same |
| `recurrent/renewal/bayes.py` | equal gaps: stops (not ARI) | the same sentence | same |
| `recurrent/bayes.py`, proportional intensity | no events: stops | the same sentence | same |
| `multistate/bayes.py`, both | one transition at one age: stops all | the bare refusal | same |
| `recurrent/bayes.py`, one process and by cause | caught | the posterior, by the priors | same or better |
| `bayes/cox.py`, `bayes/spline.py` | no events, or too few ages for the knots: stops, as the model needs them | the same sentence | same |
| `recurrent/prediction.py`, `pymc/nhpp.py` | caught | a status; the priors | read only |
| `pymc/pooling.py` | inside a try | not followed further | read only |
| `test_planning/estimation.py` | no refusal in 3 plans of 300 tests | works | same |
| renewal starts, mixtures, causes and moves with intervals, panels, nested frailty, bootstraps, goodness of fit | none stopped an outer fit | works | same or better |
| the shape test of `AcceleratedLife` | equal ages at one stress: stops | the refusal of the distribution, without the stress; there is no answer | same |

**Open.** The four rows of `fit_bayes` that stop: proper priors do have a posterior
there. The results are built round the maximum-likelihood model (the multi-state one
takes its matrices from it, and saves it), so what `.mle` should be without one is
to be decided first.

Not tried: the PyMC models, dynamic scores, and more than one or two degradation
fits.
