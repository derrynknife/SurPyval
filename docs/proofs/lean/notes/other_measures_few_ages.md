# other_measures.rst: spacings with an offset, where two ages alone tell failures apart

Read: READY at 253e5b5603d20171fd63522332e8040edb40dae5

(The rows were read against Lean at 263529026. At the commit above it was compared that none of their theorems, on the page or in Lean, has changed since.)

Theorem 34, which is about the Weibull. The rows are those of `other_measures_weibull.md`: failures at known ages, units still running, units found failed and ranges, with one unit or more in a row of failures at a known age, and no windows. `t0` is the first age by
which some unit is known to have failed, and no unit is known to have failed between two ages later than it. Theorem 34a, on the LogNormal and the LogLogistic, is not in Lean.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 34 (1) | One failure at each of two ages: every offset before the first, but not before a unit still running, has a best answer, all equally good. | And units still running that left before the first failure | `offset_spacings_two_failures` | `MeasureOffsetFew.lean` | |
| Theorem 34 (2) | All failures at known ages are at one age `x` after `t0`, but for one at most at `t0`. If two or more are at `x`, or some unit was still running between `t0` and `x`, found failed after `x`, or failed between `t0` and an age after `x`, a farther offset is always better, so there is no best answer. | And other rows that end at `t0` and `x` only | `offset_spacings_farther` | `MeasureOffsetFew.lean` | |
| Theorem 34 (3) | With one failure at `x`, and some unit still running after `x`, or known to have failed by an age between `t0` and `x` in a range that starts at `t0` or before it, a nearer offset is always better, so there is no best answer. | And other rows that end at `t0`, at `x` or before `t0` (a unit still running, or a range up to `t0` or `x`) | `offset_spacings_nearer`; with rows that end at `t0` and `x` only, each offset is as good as any other `offset_spacings_level` | `MeasureOffsetFew.lean` | |
