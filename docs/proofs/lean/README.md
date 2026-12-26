# Machine-checked proofs

[Lean](https://lean-lang.org) checks every step of the proofs in this folder. What is left to a reader is whether a
theorem says what it should: its statement and the definitions in it.

- `SurpyvalProofs/Definitions.lean`: the data, the Weibull and its log-likelihood as in SurPyval, and what a peak and a best
  answer are. All theorems on the Weibull use it, so it is the part to compare with the package.
- `SurpyvalProofs/Row.lean`, `row_concave`: one unit whose age is known to be in a range, seen only because it is in a
  window. The log of that chance is concave in the rate. With `u = x^beta` and the rate `alpha^(-beta)` this is a Weibull at a
  held shape. It is one row, and the range and the window both have an end. Concave does not say that there is a highest
  point: the log can be level, or rise all the way to the rate 0.
- `SurpyvalProofs/Rate.lean`: a Weibull at a held shape, for every kind of row in every window. What a row adds to the
  log-likelihood is concave in the rate `alpha^(-beta)` (`row_concave_rate`), and so is the sample's (`sample_concave_rate`). It is
  strictly concave with one failure at a known age, or one range narrower than its window, but for a unit still running in a
  window without an end, which adds a straight line (`sample_strict_rate`). If some row says something, the log-likelihood
  rises strictly up to one best rate and falls strictly from there on, or it is strictly monotone (`rate_shape`). It does not
  say which, nor anything on two shapes.
- `SurpyvalProofs/NoWindows.lean`: a Weibull without truncation, any mix of failures, running units, units found failed and
  ranges. If a failure has a known age, or the ranges have two different ends, two tops are the same point
  (`one_top_no_windows`), and a top is higher than every other Weibull (`top_is_best_no_windows`). It does not say that there is
  a top. Without the condition there can be a whole curve of best answers (`two_tops_at_one_age`).
- `SurpyvalProofs/LateEntry.lean`: a Weibull, failures at known ages and units still running, each under watch from an age of its
  own, and at least one failure. Two tops are the same point (`one_top_followed`), and a top is higher than every other Weibull
  (`top_is_best_followed`). If every unit came late, there is a best answer exactly if the mean log age of the failures is later
  than the middle of the time watched and no one age explains every row (`best_iff_late`); if some unit was watched from the
  start, exactly if no one age explains every row (`best_iff_from_start`).
- `SurpyvalProofs/Existence.lean`: when a Weibull without truncation has a best answer. If a failure has a known age, or a range
  starts after the age 0, exactly if no one age explains every row (`best_iff_no_windows`). If every unit was only found failed
  or still running, there is a single best answer exactly if, besides, the units found failed have the higher mean log age
  (`best_iff_only_censored`).

Lean 4.37.1 prints for each of these theorems `depends on axioms: [propext, Classical.choice, Quot.sound]`, the three that all of
Mathlib rests on.

With Lean installed, `lake exe cache get` and `lake build` check them. `#print axioms` at the end of a file must not
name `sorryAx`, which would stand for a step left out.
