# The proof by boxes: scripts of a second reader

Read at ee22dda9 of `claude/proof-general`. Run with that tree on the path.

- `false_proven.py`: `prove_maximum` says "proven" of a point 4 below another
  one of the region. A shape below 1e-154: a sum in `_gamma_series` overflows
  and is taken as a lower end. (The second derivative is wrong from 1e-103.)
- `small.py`, `gamma_second.py`: the incomplete gamma function's derivatives
  at small shapes against 700 digits (`gamma_second.py` reads `small.py`).
- `beta_ref.py X`: the incomplete beta function's the same, 1500 digits.
- `statements.py`: sentences of the page tried as they stand (a jump at
  infinity less infinity; a peak where the likelihood is minus infinity).
- `count_exact.py`: the count of peaks against exact roots (needs sympy).
