# The theorems of docs/proofs/frailty.rst beside the code

One row for each bound: where it is worked out, what could differ, and the test
that takes members of its region and sees none above it
(`surpyval/tests/univariate/regression/test_frailty_bounds_alone.py`). Modules are
in `surpyval/univariate/regression/frailty/`.

| Theorem's line | Code | What could differ | Test |
|---|---|---|---|
| Lemma 3, the ceiling at a point, `R = 2 max(...)` | `_variance_proof._shortfall`, `Atoms._certified` | counts in the second derivative; the range is twice the reach; the slope left | `test_the_ceiling_at_one_variance` |
| Lemma 3, the fall at a distance | `_variance_proof._radius`, `_other_variance_proof._fall` | which end of the bisection is returned (the far one) | `test_how_far_a_point_can_be_that_is_as_good` |
| Theorem 9, `C` of the gamma | `_variance_proof._rising`, `_rising_part` | sum over all groups, those without a failure add 0 | `test_the_chord_and_the_tangent` |
| Theorem 9, `C` of the others | `half_log`, `root` in `_other_variance_proof._intervals` | the number of groups `G`, not of those with a failure | the same |
| Corollary, chord and tangent | `_variance_proof.cell_tops` | the higher of the two ends; `nu = 0` as an end | the same |
| Theorem 9, `P` of the others at one `nu` | `_other_variance_proof._Profile.at` | `nu` is in the levels for the inverse Gaussian | `test_the_other_ceilings_at_one_variance` |
| Theorem 10 (a), `P(0)` | `_variance_proof._endless` | the columns that change nothing at `nu = 0` are held | `test_a_variance_without_end` |
| Theorem 10 (a), the lognormal | `_other_variance_proof._lognormal_end` | `G_+`, the groups with a failure; `log Gamma(D)` | the same |
| Theorem 10 (b), the slopes `F` | `_variance_proof._Slope`, `_other_variance_proof._slope` | the largest variance in the middle term; twice it for the inverse Gaussian | `test_the_slope_next_to_no_frailty` |
| Theorem 10 (b), the region | `_variance_proof._near_zero`, `_other_variance_proof._beside_none` | the ball holds the best point at each variance | `test_nothing_is_higher_next_to_no_frailty` |
| Lemma 4, the integral | `_other_variance_proof._nodes` | the step is of `K = nu + omega`; the ends | `test_other_frailty_maximum_proof.test_the_integrals_and_their_means` |
| Theorem 11, `C` | `_cox_variance_proof.known_part` | groups never at risk | `test_the_chord_and_the_tangent` |
| Theorem 11, `P` at one `nu` | `_cox_variance_proof._Solver.top` | the least of the block of the effects; counts are tied copies | `test_the_cox_ceiling_at_one_variance` |
| Theorem 11, `P(0)` | `_cox_variance_proof._free_groups` | only groups with a failure | `test_the_cox_ceiling_without_end` |
| Theorem 12 | `_cox_variance_proof._beside_none` | groups with the same slope counted each | `test_the_plane_at_the_cox_fit_without_a_frailty` |
| Theorem 4 | `_variance_proof.tied_at_the_end` | more failures than groups with one, by count | `test_their_likelihood_grows_without_end` |
| Theorem 13a | `proportional_hazards.cox_separation` | exact arithmetic | its own tests |

Units inspected, in `_inspected_variance_proof.py` and `_inspected_existence.py`,
with their tests in `test_frailty_inspected_proof.py` and
`test_frailty_inspected_existence.py`:

| Theorem's line | Code | What could differ | Test |
|---|---|---|---|
| Theorems 16 to 18 | `has_maximum`, `_nothing_gathers`, `_own_columns` | the levels; the directions `U`; which groups are held | `test_gathering_against_its_definition` |
| Theorem 15, the integrals of Lemma 5 | `Data.terms`, `Data.nodes` | `m + 1` and `x_0` for the slopes; counts | `test_the_likelihood_and_its_slopes`, `test_the_ceiling_at_one_variance` |
| Theorem 17, the end | `_end` | held groups only; the highest density; columns left out | `test_a_variance_without_end` |
| Theorem 19a, the numbers | `_taylor`, `_remainder`, `_logs_near_1` | `m`, counts, the size of the slopes near 1 | `test_the_mean_next_to_a_variance_of_0`, `test_the_eighth_moment_and_the_tails` |
| "How it is used", the simplex | `_simplex` | `delta` against the value at the middle | `test_the_simplex_that_the_best_cannot_leave` |
| "How it is used", the bound | `_beside_none`, `_q` | the slack of the fit without a frailty | `test_nothing_is_higher_next_to_no_frailty` |

Seven breaks there; two were not caught at first (the ceiling 1e-6 too low, and `F`
left out next to 0). The tests now take the best point at the variance too, and
all seven are.

For failures and running units, twelve breaks were made on purpose, in the lines of Lemma 3's ceiling, the slopes
`F` of the gamma and the lognormal, the chord, the planes, the lognormal's end,
`_free_groups` and Theorem 12 (a factor dropped or halved, a count left out). A
test failed each time but for `R` in `_free_groups`, which hardly matters at a
solved point; that formula is `_shortfall`'s, tested in the first row. The other
rows were not broken.

The hypotheses (a penalty, a variance given, another law, late entry, units
inspected, strata) are held by `test_frailty_claims.py`.

For late entry by groups (`_late_existence.py`, Theorems 20 and 21): the definition of
escaping, every choice of the largest entry atom tried, against the answer on 5,000 small
data sets (`late_existence.py`): never said where a direction escapes or gathers, and said
for 1,979 of the 2,013 that have a best answer by the theorem. Of the breaks made there on
purpose (the levels, the failures not below 0, which groups are kept, the failure watched
from the start, gathering), a test failed each time; `_spanning` alone is not told apart,
as the prover does not answer yes for such data either.
