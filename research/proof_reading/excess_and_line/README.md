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

Later scripts, for the check in fractions of the ridge at the last failure:

- `seen_at_age_0.py`: units seen at age 0 with a baseline that starts below 0.
  The check says that there is no highest point.
- `seen_at_age_0_ceiling.py`: the same data have a ceiling. The hazard rises, so
  with `K = H_0(8) + 8 a >= 0` and the hazard above 0 at age 0 for `Z = (1, 1)`,
  `b >= (H_0(8) - K) / 8 - h_0(0)`. With `h_0(0) <= H_0(5) / 5` and
  `H_0(8) >= H_0(5) + 3 h_0(5)` the cumulative hazards add to at least
  `2.7 h_0(5) + 0.1 K + 2.8 max(b, 0)`, and the logs of the hazards are of numbers
  linear in these.
- `none_with_dead_times.py`: where the check says "none", the likelihood along the
  path of Theorem A11, in 1200 digits.
