# The Weibull shape by steps that go one way (`docs/proofs/weibull_one_way.rst`) in Lean

Failures at known ages and units still running, watched from the start, with counts or weights above 0. `S` holds all units, `D` the failures among them, `u` is the log of the age less the mean log age of the
failures. Theorems 1 to 4 and Lemma 1 were there before, and are named on the page; new are that the steps are quadratic in the end, the concavity in Theorem 1 (a), and (c) with ties.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 (a) | The best scale at a shape, and the log-likelihood that is left, strictly concave, with its slope. | any | `running_logLik`, `running_best_iff`; `ridge_concave`, `ridge_slope` | `OneWayWeibull`, `OneWayQuadratic` | |
| Theorem 1 (b) | `P` rises strictly; it has one root above 0, the best shape, if some age is above the mean of the failures; else none, and the failures are all at one age that no unit ran past. | any | `shapeP_mono`, `running_root`, `shapeP_neg`, `running_best_exists_iff` | `CompleteWeibull`, `OneWayWeibull` | |
| Theorem 1 (c) | `1 / M ≤ b* ≤ (1 + log (N / n_M)) / M`. | any | `running_bounds`; the units of the greatest age counted together `running_bounds_ties` | `OneWayWeibull`, `OneWayQuadratic` | |
| Theorem 1 (d) | `1 / U(b)` is on the other side of the best shape. | any | `one_over_mean` | `OneWayWeibull` | |
| Lemma 1 | The two bounds of the bend, below a failure's and below a running unit's. | any number `v` | `bendOf_ge`, `bendOf_low` | `OneWayNumbers` | |
| Theorem 2 | The steps from any shape above the best one go down, never pass it, and go to it, in the end quadratically; with at most 10 running units to a failure they are Newton's. | up to `10 e^16` running units to a failure | `one_way_step`, `one_way`, `one_way_is_newton`; quadratically `one_way_quadratic`, `one_way_quadratic_steps` | `OneWayWeibull`, `OneWayQuadratic` | |
| Theorem 3 | Newton's steps on `e^(A b) P(b)` do so for any number of running units. | any | `one_way_any` | `OneWayWeibull` | |
| Theorem 4 | How far off a shape can be, and what it can lose. | any | `stop_bound`; that `b*` is between `b` and `b / (1 + p)` is `one_over_mean` | `OneWayWeibull` | |

"In the end quadratically" is said as: there is one number `C` for the start in hand with which each step leaves at most `C` times the square of the distance before it.

**Found wrong on the page.** Nothing.
