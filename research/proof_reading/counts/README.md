# Counts in windows, Theorem 26a: scripts of a second reader

Read at 9ee09d65e.

- `once.py OUT.json`, `sum1.py`: units all looked at once, what is said against
  the theorem in fractions, on three trees.
- `curve.py MPMATH`: members of the curve, in 40 digits.

At 1d073aeda (a NegativeBinomial's start next to an edge):

- `nb.py`, `nb2.py SEED FROM TO MODE OUT.json`, `sumnb.py OLD NEW`: fits in
  windows on two trees, the second on nearly Poisson counts.
- `saddle.py`: where `to_the_top` ends from random starts.
- `run.sh`, `counts.sh`, `rest.sh`: test files with AVX-512 switched off.
