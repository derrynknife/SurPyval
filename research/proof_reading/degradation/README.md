# Trials of the degradation and joint proofs

Likelihoods and searches written apart from the package. Seeds are arguments.

- `gw.py G|W SEED COUNT [FILE]`: gamma and Wiener processes with 0 to 2
  stresses; fits, refusals, lower peaks and fits moved off the top.
- `zeros.py SEED COUNT`: gamma increments of 0.
- `destr.py SEED COUNT [FILE]`: destructive degradation, seven laws, censoring.
- `paths.py SEED COUNT`: the paths of single units, and the bound on the turn.
- `se.py`: gamma standard errors against derivatives in 60 digits.
- `best.py`: `transform="best"` where one transform is noise-free.
- `mem.py G|W READINGS`: a stress that differs at every reading.
- `small.py`, `joint.py`: small examples.

Later scripts:

- `two_stage_refusals.py`: which data each way of fitting a joint model
  refuses (a marker without noise, covariates that separate the failures,
  failure ages that one law reproduces). Seeds fixed.
- `users_own.py`: what `maximum_exists` and `maximum_check` say of paths,
  processes and laws derived from the package's.
