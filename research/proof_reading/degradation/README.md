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
