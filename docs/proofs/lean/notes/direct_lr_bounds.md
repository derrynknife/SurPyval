# direct_lr_bounds.rst in Lean

Read: READY at 95aa6b0f3

The files are `DirectLrBoundsLaw`, `DirectLrBoundsMembers`, `DirectLrBoundsReach`, `DirectLrBoundsZeros`, `DirectLrBoundsOpen` and
`DirectLrBoundsFamilies`. `L : Law` is any law that the page allows. In `DirectLrBoundsReach` `l` is any concave function,
and a direction is a linear function.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| "The law has a density ..." | The four densities are above 0, continuous, bounded, log-concave and densities, with the second slope of the log below 0 | - | `smallest`, `greatest`, `logistic`, `normal`, `families_bend` | Families | |
| "The map ... is one-to-one" | Two Weibulls with the same `b` and `a` are the same | - | `weibull_unknowns` | Families | the other families and the regressions |
| The four terms | The terms of the page are those of the package's Weibull, but for `-log x` of a failure at a known age | any row without a window | `weibull_term` | Families | the other families: compared by numbers, below |
| Prékopa's theorem, quoted for Lemma 1 | The chance of the range between two is at least the weighted geometric mean of theirs | - | `Law.between_logconcave`, `Law.log_between_concave`, `Law.log_S_concave`, `Law.log_F_concave` | Law | proven for this use, on the line; not the general theorem |
| Lemma 1 | The log-likelihood is concave where `b > 0` | any rows without windows, counts above 0, covariates | `members_page_concave` (general: `members_lik_concave`) | Members | |
| Lemma 1a | The same on a flat that held parameters leave; with `b` held no failure is needed | as above | the same two theorems, with the map `A` | Members | which equation a held parameter is (the list above the lemma) |
| Theorem 1 | The members that a bound allows are convex, closed and bounded, with `b` above a number above 0 | as above, with a failure at a known time or between two, or `b` held; a highest point with a negative definite matrix of second slopes | `members_page_closed_bounded` (general: `members_closed_bounded`, `members_core`) | Members | |
| "So nothing is open" | A continuous function has its least and greatest value among the members, at members | as in Theorem 1 | `members_extremes` | Members | |
| "Where it is open": `ℓ` goes on to `b = 0` | Without a failure at a known time or between two, the log-likelihood is concave on the whole space | rows still running or found failed | `open_lik_concave` | Open | |
| "Where it is open", `R_0` empty | The members are convex, closed and bounded, with `b` above a number above 0 | any concave function on the whole space with a top that bends | `open_edge_empty` | Open | |
| "Where it is open", `R_0` not empty | `b` has no bound above 0; the time of a share has no upper bound where `R_0` has a point with `a + g'z < q`, and no lower one where it has one with `a + g'z > q` | as above | `open_no_least`, `open_time_unbounded` | Open | the time is on the scale of the law: no lower bound there is the start of the support for a law of the log of the time |
| "And only then" | If all of `R_0` has `a + g'z > q` there is an upper bound, and if all has `a + g'z < q` a lower one | as above | `open_time_bounded` | Open | a point with `a + g'z = q` is left open, as on the page |
| Lemma 2 | The planes at some places fence the members in, and give a number for each direction | any concave function | `fence_plane`, `fence_every_direction`, `fence_reach` | Reach | |
| The rest `ρ` and the distance `ϱ`, below Lemma 2 | What is added where the weights give a direction only nearly, and how far a member can be | as above | `fence_reach_with_rest`, `fence_distance` | Reach | |
| Theorem 2 | From any place the end is at most so far, and the place drawn in is a member | any concave function | `reach_from_place`, `reach_member`; both in one: `reach_encloses` | Reach | |
| Theorem 3 | The same for a ratio of two linear quantities | any set | `reach_ratio` | Reach | |
| Zeros: "Theorem 1 holds as it stands" | Also with a share that failed at once, with covariates of its own | zeros beside any rows without windows | `once_closed_bounded`, `once_figure` | Zeros | |
| Lemma 3 | `f` rises with each of the two numbers and is convex | - | `both_rises_convex` | Zeros | |
| Theorem 4 (a) | `f` is nowhere on the figure above its highest corner | any convex function that rises with both | `figure_below_corners` | Zeros | |
| Theorem 4 (b) | `f` is nowhere below the tangent's number | any convex function with a slope at the place | `figure_above_tangent` | Zeros | |
| Corollary of Theorem 4 | A quantile is at most, or at least, `v` at every member exactly if `f` says so | lives on the log of the time | `quantile_ends`, and that there is such a time: `failedBy_exists` | Zeros | |
| Corollary of Theorem 4, first half, at `v = 0` | Every member's time is 0 exactly if `log(1 + e^o)` is at least `-log(1 - p)` at each: what the code's 0.0 rests on | any | `quantile_ends_at_zero` | Zeros | |

## Not theorems, or not here

- *What the code does*: that a Newton's step from within the members is kept if it is short enough, the sums for many units
  (the page says that nothing rests on them), when a bound is given, and rounding. The bound rests on Theorems 2 to 4 at the
  place where the steps end, whatever led there.
- That a highest point is there: a condition of Theorem 1, as on the page.
- Below Theorem 2, that at the end itself both numbers are the end. Nothing rests on it.

## Two habits of Lean

- In Theorem 2 `s = min(1, d / (-l x))` is 0 where `l x = 0`, as `d / 0` is 0 in Lean; the page means 1. Both places are
  members (`reach_member`, `place_at_height`).
- "The matrix of the second slopes is negative definite" is said by lines: in each direction `h ≠ 0` the second slope of the
  log-likelihood along `h` is below 0 (`Bends`).

## Against the package

Differences of the log-likelihood between two members, the page's terms in Python against the package's own, on random
rows: nine families without covariates, 20 samples each, failures, units still running, found failed and between two ages, with
counts: at most 3e-13 apart. WeibullPH, AFT(Weibull) and PO(LogLogistic) with two covariates, 30 samples each, with the signs and
the factor `b` of the page: 2e-14. A Weibull with zeros, 20 samples: 2e-14.

## Found wrong on the page

Nothing. Prékopa's theorem need no longer be quoted for Lemma 1.
