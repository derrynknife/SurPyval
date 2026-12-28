# The theorems of docs/proofs/gamma_direct beside the code

All in `surpyval/univariate/parametric/fitters/direct_gamma.py`.

| Line of the page | Where | What could differ |
| --- | --- | --- |
| `s = log(mean x) - mean(log x)` | `_units_of`, `spread` | counts `n`; taken as the mean of `d - log(1 + d)`, `d = (x - o) / o`, `o` the mean of the failures, so the mean of `d` is 0 but for rounding |
| Theorem 1, the steps | `_shape` | `g(u) = u * _beta(1 / u)`, `g' = _information(1 / u)`; six steps, one more than are needed |
| Theorem 1, the gap | `_all_failed`, `gap` | `over` is delta, as a size; `D` is `units.failed`; `u = 1 / k` |
| Lemma 1, the failures | `_look` | `sum(n P) / D = k (s + e^-theta - 1 + theta)`; `_Look.H` is minus the second slopes |
| Lemma 1, the running units | `_cut_off` | `k_k`, `k_theta`, `theta_theta` are second slopes of `log T - log N`, the last two over `k`; before a place where less than half of the law is, else beyond it |
| Theorem 2 (i) | `best_gamma` | the ages by themselves: `first < last or max(x) > last` |
| Theorem 2 (ii) | `_climb` | `scale` is the root of `W diag(A, k)`; the floor `_LEAST`, the longest step `_FAR`, the gain `_ENOUGH`; a step that ends on rounding is taken |
| Theorem 3 | `_short_by` | `least` is mu, `slope` is gamma, `third` is Lambda; the scale is `diag(A, k)`, without `W` |
| `R` of a failure | `_short_by`, `size` | the sum over the failures of `1 + P`, with the counts |
| `R_1`, `R_2`, Corollary 1 | `_of_the_running` | `share` is `e^-P`; `third` is `h`; a group has the number of its last unit; 1.001 and 1e-15 for the rounding |
| Lemma 3, epsilon | `_off` | `wide`, `tall` are X, Y; `up` is e^u; `most` is M; `nearest` is where P_0 is; `least`, `there` are P_1, P_2; a grid of ellipses `_ELLIPSES`, any of which will do; 1e-20 for what is beyond the net |
| Corollary 2 | `_short_by`, `allowed` | nu; the same net as `_cut_off`, for the same last unit |
| the covariance | `_best` | the inverse of `H` in `(log k, log m)`, turned to `(k, k / m)` |

The fit is asked for in `fitters/direct_shape.py`, `_of_a_gamma`: failures and
running units alone, no window. `solve` leaves out weights that differ, and
`mle._without_a_search` an offset, a limited share, a hazard ratio and, with
`_for_a_search`, held parameters; it compares the log-likelihood with the
family's own.

## For later

- At ten million units somewhat fewer fits are shown to be the best than
  before the sums' error was allowed for. It may be the 1e-20 for each unit
  for what is beyond the net (`_PAST`); a net up to a `P` of about 70
  (`_REACH = 12`) would tell. Not tried.
- A million different ages, half running, take about 0.9 GB: `_cut_off` cuts
  the line at every running age and holds twelve places for each piece.
  Summing the pieces in blocks would do.
