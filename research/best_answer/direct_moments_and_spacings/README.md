Moments and spacings without a search
=====================================

Checks in high precision of `docs/proofs/direct_moments_and_spacings.rst`. They
look for mistakes and prove nothing.

- `steps_of_the_moments.py`: Newton's steps for the Weibull (Theorem 1) and the
  LogLogistic (Theorem 3) against the root by halving, over the size of the
  variance: one way, and never further off than the theorems say.
- `formulas_on_the_page.py`: the integral for the second slope, the two series,
  their ends, and a shape near 2.
- `second_slope_of_a_range.py`: Lemma 5 for three laws and ranges of the width
  0.01 to 3.
- `against_the_search.py`: random data of fourteen kinds fitted by two trees, and
  the product of spacings of both answers worked out in 60 digits.
