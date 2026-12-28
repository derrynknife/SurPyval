# Bounds of saved models, beside a release

Do models saved by the last release give the same bounds and seeded random
draws in the version to come? `bounds_beside_a_release.py` asks both versions
the same calls: every bound that the release's conformance registry declares
(0.05, two-sided; the Wald ones one-sided too), the other kinds of each bound
method, `cb_tvc` along one step, and the registry's draws with a seed.

## To run it

Two checkouts, the release (`OLD`) and the version to come (`NEW`), and an
empty folder `DIR`. Both must ask the calls of one registry, the release's, so
put its tests in the place of the new ones (in a checkout made for this):

```bash
rm -r NEW/surpyval/tests && cp -r OLD/surpyval/tests NEW/surpyval/tests
export OMP_NUM_THREADS=1
S=.../bounds_beside_a_release.py
cd OLD && export PYTHONPATH=$PWD
for i in 0 1 2 3; do python $S save DIR $i 4 & done; wait      # 1 minute
for i in 0 1 2 3; do python $S run DIR old $i 4 & done; wait   # 10 minutes
for i in 0 1 2 3; do python $S fits DIR old $i 4 & done; wait  # 20 minutes
cd NEW && export PYTHONPATH=$PWD
for i in 0 1 2 3; do python $S run DIR new $i 4 & done; wait
for i in 0 1 2 3; do python $S fits DIR new $i 4 & done; wait
python $S compare DIR saved
python $S compare DIR fits
```

`run` reads the saved models. Most dictionaries keep no data, so a saved model
refuses the bounds that need it (most likelihood-ratio bounds, the curves of a
Cox model); `fits` asks those of each version's own fit to the registry's
data, and so compares the fits too: look at the estimates before blaming a
bound.

`compare` lists what differs by more than 1e-6 (1e-4 for a likelihood-ratio
bound), what is nan, inf or an error in one version only, and the warnings
that came or went. A call may take 20 seconds; one that runs out of time in
one version only has to be asked again by hand, with nothing else running.

Left out: bootstraps but for the cases of `BOOTSTRAPPED`, the parametric
bootstrap, covariates and ages far from the data, upper bounds.

## 0.36 beside dev 450102421 (28 December 2026)

- Saved models: all 351 load. 12,308 answers in both; 3 differ, bootstraps of
  a Weibull, by at most 2.9e-6 (its refits are solved directly now). No nan,
  inf, error or warning in one version only.
- `cb_tvc` on the saved models (asked apart): 234 answers, none differs.
- Own fits: 2,046 answers in both, 1,577 of them likelihood-ratio bounds, none
  of which differs. 3 Wald bounds of `cb_tvc` (at most 2.5e-5, at a survival
  of 6.7e-9) and 16 bootstraps (at most 6.9e-5, at 1.6e-10) of WeibullPH and
  WeibullAFT differ: the new fits are nearer the maximum. The warning of a
  frailty variance at 0 has one more sentence, in 7 cases.
- Likelihood-ratio bounds of the parametric regressions take 5 to 20 % longer.
