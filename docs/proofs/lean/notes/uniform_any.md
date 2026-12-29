# uniform_any.rst in Lean

Read: READY at 847cc23d7

Every numbered statement of the page is a theorem of Lean. The rows, the law and the likelihood are in `UniformAnyDefinitions.lean`; the page's `(u, v)`, its formula (1), `α`, `β` and the triangle in `UniformAnyLines.lean`.

"Any rows" are failures at known ages, units found failed, units still running and failures between two ages, each in any window (none, late entry, right truncation, both), with any weights above 0. The likelihood is a product of powers, so that it is 0, and not an error, where a row is impossible.
"Best answer" is `IsBest`: no other Uniform on `[a, b]` with `a < b` is likelier.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 | The log-likelihood is the sum of the logs of the lengths of the ranges in `[a, b]` less that of the windows; it is minus infinity where a row is impossible. | any rows | `uniform_log_lik`, `lik_eq_zero` | `UniformAnyDefinitions` | A law that begins at a known age that is the end of its own window (`Row.Clear`): that window has no length there, and the density has no value. Theorems 1, 4 and 5 leave this case out too. |
| Theorem 1 | On failures alone the best Uniform goes from the first to the last; the best `a` is one only, and the best `b` if some window ends after it; else every later `b` is as good; with a window that ends at the first failure there is no upper limit. | failures at known ages, in any windows | `failures_best`, `failures_first_only`, `failures_last_only`, `failures_level`, `failures_no_limit` | `UniformAnyFailures` | |
| Theorem 2 | With a share that fails, the ends are still the first and the last failure, with a share of their own; without late entry and without an end of a window one share only is best. | failures in any windows, units still running, entered at any age | `share_ends`, `share_one_best` | `UniformAnyShare` | |
| Theorem 3 | Without windows the log-likelihood is concave in `(u, v)`. | any rows without windows | `no_windows_concave` | `UniformAnyNoWindows` | |
| Theorem 3 (a) | If `β < α`, every law between the two has the likelihood 1, and there are many. | the same | `no_windows_level`, `no_windows_many` | `UniformAnyThree` | |
| Theorem 3 (b) | If `α = β`, there is no upper limit with a failure at that age; without one every narrow enough law with the best share before it is a best answer, so none is the only one. | the same | `one_age_no_limit`, `one_age_every_narrow`, `one_age_none_single` | `UniformAnyOneAge` | |
| Theorem 3 (c) | If `α < β` and a unit failed at a known age or between two finite ages, there is exactly one best answer. | the same | `no_windows_one_best` | `UniformAnyThree` | |
| Theorem 3 (d) | If all units are found failed or still running, there is exactly one where the mean age of the first is above that of the second, and none otherwise. | the same | `no_windows_censored_one_best`, `no_windows_censored_none` | `UniformAnyThree` | |
| Theorem 4 | With failures and units still running the first failure is the best `a` at every `b`, and the only one at which the data are possible; there is a best answer if some failure's window does not end; one only without late entry and without ends of windows. | failures in any windows, units still running, entered at any age | `running_first_best`, `running_first_only`, `running_exists`, `running_one_best` | `UniformAnyRunning` | |
| Theorem 5 | There is a best answer exactly if some law is at least as likely as every limit of the likelihood along the three kinds of laws. | any rows, `α < β`, no failure at `α` that is the end of its own window | `best_iff_above_limits` | `UniformAnyLimits` | |
| Theorem 6 | While `a` and `b` stay between two neighbours the log-likelihood is `f(b) + g(a) - M log(b - a)` and a constant; a best answer there has `f' = M / (b - a)`, `g' = -M / (b - a)`. | any rows | `cell_formula`, `cell_best` | `UniformAnyCells` | |
| Theorem 7 | The ceiling over a figure with finitely many corners, also with one maximum for each part of the units. | any rows | `uniform_ceiling`, `uniform_ceiling_one` | `UniformAnyCeiling` | |
| Boxes | The laws of a box lie in the figure of its four corners, so the ceiling holds there; between two ends an end past the box is as good as none. | any rows | `box_mem`, `uniform_box_ceiling`, `high_past`, `low_past` | `UniformAnyCeiling` | |
| Theorem 8 (a) | On a ray from `(0, 0)` with `b ≥ B` a unit with an end of its window adds a constant, so the ceiling needs the two other corners alone. | any rows | `ray_constant`, `corner_ceiling` | `UniformAnyRays` | |
| Theorem 8 (b) | The same for `(0, 1)` and `a ≤ A`. | any rows | `ray_constant'`, `corner_ceiling'` | `UniformAnyRays` | |
| Theorem 8 (c) | Where both hold, a unit with both ends of its window adds a constant. | any rows | `both_constant` | `UniformAnyRays` | |
| Theorem 8 (d) | The ceiling for units with and without an end of their window together, and its mirror image. | any rows | `corner_ceiling_both`, `corner_ceiling_both'` | `UniformAnyRays` | |
| Theorem 9 | If the matrix has no positive eigenvalue, the log-likelihood is concave on the set and below its tangent there. | any rows | `uniform_concave`, `uniform_below_tangent` | `UniformAnyBends` | |
| At a limit | A range may be left out of the sum, which is then no lower. | any rows | `leave_out` | `UniformAnyBends` | |
| Theorem 10 (a) | Beyond all ends every law is below its limit for `b → ∞` where each window without an end is that of a unit still running, one of them after `α`; and the mirror image. | any rows, `α < β` | `below_far_limit`, `below_far_limit'` | `UniformAnyNone`, `UniformAnyMirror` | |
| Theorem 10 (b) | Next to `a = α` every law of the box is below its limit where the slopes add up; and the mirror image. | any rows, `α < β` | `below_start_limit`, `below_start_limit'` | `UniformAnyNone`, `UniformAnyMirror` | |
| Theorem 10 (c) | If every law is below some limit, there is no best answer. | any rows, `α < β` | `none_best` | `UniformAnyNone` | |
| When all agree with one age, with windows | If one age explains every row and a unit failed at it, the likelihood has no upper limit, so there is no best answer; failures at one age alone have none. If ranges alone hold a stretch of ages, every law on it has the likelihood 1, the highest, and there are many. | any rows, in any windows | `one_age_windows_no_limit`, `one_age_windows_none`, `failures_one_age_none`, `one_age_windows_level`, `one_age_windows_many` | `UniformOneAgeWindows` | (With windows, no known age, and no room between a start and an end, Theorem 5 says when there is one.) |

Not numbered on the page, and not in Lean:

* the remark after Theorem 4 that its mirror image is for failures and units found failed;
* the two examples with numbers (3, 5, 9 and a unit running at 12; the data with two peaks);
* *What* `Λ` *is*; and of *When all agree with one age* where some unit has a window the case without a known age in which a range begins and one ends at that age. (Without windows it is Theorem 3 (b).)
* under *Between two ends*, that the triangle with the corners `(0, 0)` and the points of `(a₁, b₁)` and `(a₂, b₁)` holds the box;
* the paragraph *Where a figure has the whole side* `u = 0`;
* *The search*: that a program which drops every figure whose ceiling is below `L* + ε`, until none is left, has looked at every law. That it covers them all is about the program.

How the statements are put:

* Theorem 7 lets each unit have its own point `c`; the page has one for all, which is a case of it.
* In Theorem 9 "no positive eigenvalue" is written out as: the quadratic form of the matrix is nowhere above 0.
* In Theorem 10 (b) the greatest and the least length over the box may be any numbers that are not passed on it, and the least one is above 0.

Tried against the package: the likelihood of `UniformAnyDefinitions.lean` and that of `sp.Uniform` on 400 random samples of six rows of every kind in every kind of window (the greatest relative difference of the log-likelihoods was 6e-16), and that of `UniformAnyShare.lean` and the package's with a limited
share on 300 samples (4e-16).

Found wrong on the page: nothing.
