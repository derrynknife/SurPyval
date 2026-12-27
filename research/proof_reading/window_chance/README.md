# The chance of a window from 0 with a shape near 0 (#2382)

Read at f87605c0c beside 7ae6e0bba.

- `digits.py MPMATH N`, `split.py MPMATH`: each cause's chance in 50 digits.
- `sums.py x OUT.json`: the causes' chances against 1 - S. (It does not see an
  error in how the causes share the chance before the first age.)
- `crs.py OUT.json SEED FROM TO`, `cmpd.py`, `both.py`, `one142.py`: fits on two
  trees, and both ends by one likelihood.
- `cifw.py`, `cifx.py`: what `cif()` says; a LogNormal that spreads without end.

#2395 at 803303083:

- `slopes.py MPMATH`: values, slopes and second derivatives about a ratio of
  1e-100, and slopes where arguments broadcast.
- `same.py OUT.json`: 240 ordinary fits, to the last digit.
- `crv.py OUT.json FROM TO`: causes with small shapes at inspections;
  `stuck.py`, `stuck2.py`, `nan.py`: where such fits are still "unverified".
- `split2.py MPMATH`: each cause by itself for laws that spread out without end (at 9352074f8; needs `digits.py` beside it).
