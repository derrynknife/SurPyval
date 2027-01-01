# guaranteed_bounds.rst: a bound that holds at least its level

Read: READY at d95ee7651

Theorems 1, 1a and 2, whole. All of it is about exact numbers, and about the region: nothing here covers rounding, the search for the ends of the region, or that a seed mixed with the data acts as a fresh draw.

- **The units** are `i : ι`, independent: the law of what is seen of them is `Measure.pi`, the product of `unitLaw μ p θ₀ i`, which has the density `p θ₀ i` for the measure `μ i`. `h1` is the page's (1).
- **The deals** are `part r i`, the part of unit `i` in deal `r`, any function. `judges (part r) k` are the units not in part `k`. A guess is `G r k j`, any measurable function of what was seen that hangs on the units of
  part `k` alone (`own`), with the weights `w r k j`, which are fixed.
- **The cut-off** is `cutOff B α top (evidence q)`, with `judged` for the page's `q`; `top` is any function of the data. The set whose chance is bounded is that where the truth is *not* in the region.
- **The draw** of Theorem 1a has the chance `W d` for the deal `d` of the places, and `even` says that it is the same with the places in any other order. `order x i` is the place of unit `i` when the data are `x`, any
  measurable order. `G d` is how the guesses are made when the units are dealt as `d`. The chance is the sum over `d` of `W d` times the chance over the data.
- **A Weibull** has the logs of its shape and its scale, `θ.1` and `θ.2`, any two numbers. `weibullSf θ` is its survival, at a number or at `⊤`, and `weibullPdf` its density. `Watch` is how a unit is watched, the ages `t 0` to `t m`
  and `s k` for a stretch in which the age of a failure is seen. `weibullRow θ W y` is the likelihood of its row; `y` is the age, or `-(k + 1)` for a failure in stretch `k`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 | The chance that the truth is outside the region is `α` at most, whatever the number of units, the guesses and the height that is measured from. | Any independent units whose likelihoods add to 1 | `guaranteed_region`; by `split_mean_le_one`, `outside_of_cut`, `sum_judges` | `GuaranteedRegion.lean` | |
| Theorem 1a | The same over the data and an even draw of the deals where the units' places in an order are dealt, by age say. | The same | `guaranteed_any_order`; by `mean_over_deals` | `GuaranteedRegion.lean` | |
| Theorem 2 | What can be seen of a unit has a likelihood of 1 in total under any Weibull, so Theorems 1 and 1a hold for a Weibull. | Failures at known ages, units still running, found failed or failed between two looks; each with a late entry or a right truncation of its own, or none | `weibullRow_total`, `weibullRow_pos`, `guaranteed_weibull`, `guaranteed_weibull_any_order`; the density by `weibull_between` | `GuaranteedWeibull.lean` | |
