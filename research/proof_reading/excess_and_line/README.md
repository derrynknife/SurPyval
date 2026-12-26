# Trials of the ExcessHazard and AcceleratedLife (a line in one stress) proofs

Likelihoods and searches written apart from the package. Seeds are arguments.

- `eh.py SEED COUNT any|mixed [FILE]`: excess hazards against a profile over
  the coefficient.
- `adv.py SEED COUNT` (run in this folder): one interval that holds the
  coefficient beside one with an excess at another coefficient alone.
- `false_verified.py`: such a fit, called verified, and a higher point.
- `tie.py`: a group whose slope at a rate of 0 is exactly 0.
- `line.py SEED COUNT [FILE]`: accelerated lives, and levels below the best.

Against `docs/proofs/additive_distributional.rst` (aff54236f):

- `bounds_alone.py`: the ceilings of Theorems E6 and E7 and of A7 and A8, each
  by itself, against members inside its region.
- `no_highest_beyond_the_page.py`: fits for which `maximum_exists` is False on
  data, or with a baseline, that the page's Theorem A1 does not cover.

At b1cd1bac8:

- `rows_at_the_last_failure.py`: "no best answer" on data for which Theorems
  A1 and A11 as written ask more than the code does (true all the same).
- `baseline_paths.py`: conditions (i) to (iii) of "More baselines" on every
  path of `RIDGE_PATHS`.
