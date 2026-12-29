# direct_method_its_cost.rst

Read: not yet

The cost is part of the theorems. `Paid` (`DirectCostModel.lean`) is a result with the number of operations and of looks that it took. A method is written as a program with operations that charge 1 each, and Lean
checks what the program gives and what its price adds up to. What Lean cannot check, and a reader has to: that the programs use no number that is not given, fixed, or paid for (`one` stands in the definitions of the
operations; elsewhere, in `rowPaid` and `lateSize`, only with a fixed or given number; `asLook` stands around a pass or a few over the same rows).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Before Theorem 1 | `1 < b* M ≤ B'`, the units at the largest age counted together, in one row or many; `B' ≤ 1 + log(N / n_M)` and, for counts of 1 or more, `B' ≤ 1 + log N`. | Failures and units still running, watched from the start; weights above 0; a best shape | `one_lt_root`, `root_le_upperB`, `upperB_le` | `DirectCostStart` | |
| Theorem 1 | The program `solve` gives a shape within `ε` of the best on the log scale, after at most `9 + log2 ν + log2 B'` looks and then `⌈log2 max(1, log(1/ε) / 2.43)⌉`; its operations are `13 n + 25`, `6 n + 5` for each of the first looks and `9 n + 13` for each of the others. | The same | `theorem_one`; from any root `solve_near`, `solve_price` | `DirectCostStart` | |
| Theorem 1, the work | At most 170 times `n (1 + log ν + log log N + log log(1/ε))`, and 340 times `n (log log N + log log(1/ε))` for a complete sample. | The same; counts of 1 or more, `N ≥ 3`, `ε ≤ 1/16` | `work`, `work_complete` | `DirectCostStart` | |
| After Theorem 1 | A million complete failures take at most 12 looks to the place and four more for `ε = 10^(-16)`. | A million failures, one unit each | `example_million` | `DirectCostStart` | What is said of the guarded steps is Theorem 7 of `weibull_direct_looks.rst` (`guarded_looks_page` in `GuardedShape.lean`). |
| Theorem 2 (a) | A method whose answer is always within a share `ε < 1` of the best shape reads every row, on all data; also if it has to be right only on complete samples with one unit at each of `n` different ages. | Data as in Theorem 1, two rows or more | `theorem_two`, `theorem_two_complete`; for any kind of data that stays of its kind when one age is moved `reads_all` | `DirectCostRead` | |
| Theorem 2 (b) | If it draws random numbers and is outside that share with a chance of at most `δ`, it reads each row with a chance of `1 - 2 δ` or more, and `(1 - 2 δ) n` rows or more in the mean. | The same | `theorem_two`, `theorem_two_complete`, `reads_likely`, `reads_mean` | `DirectCostRead` | |
| In the proof of Theorem 2 | One age can be moved so that the best shape is as near to 0 as one likes. | The same | `one_age_decides` | `DirectCostRead` | |
| Theorem 3, the looks | `c M ≤ S`, there is such a `c`, and the search has `q ≤ 1/4` after at most the number of looks of the page; with the rule of the package, `J` more. | Failures and units still running, late entry at any age or none, a best shape | `late_looks_start`, `late_looks_late`, `upper_end_small`, `upper_end_exists`, `marks_exist` | `DirectCostLate` | How `c` is worked out: its equation has one unknown and no row in it. |
| Theorem 3, the last steps | `⌈log2 max(1, log(1.37/ε) / 1.7)⌉` of Newton's steps bring `q` to `ε`, and `b` is then within a share `0.24 ε` of the best. | The same | `late_last_start`, `late_last_late` | `DirectCostLate` | |
| Theorem 3, the price of a look | A look at `b` is a program of `32 n + 5` operations at most that gives `F(b)` and its slope; the one at 0, for the lower end if all entered late, takes `7 n + 2`; `q` takes 7 more. | The same; no unit still running at the age 0 | `lateLook_val`, `lateLook_price`, `zeroLook_val`, `zeroLook_price`, `lateSize_spec` | `DirectCostLateLook` | With all units late, shapes other than 0. |
| Theorem 4 | For two units, one failing at the log age 0 and one watched from `M - d` to `M`, `V + 2 log V ≥ log(M / d)`, `V = b* M`; so `b* M` is above any number `K` for some data of two units. | Two units | `two_units_far`, `no_end_from_counts` | `DirectCostLateFar` | The three numbers after it are computed. |
| Theorem 5 | The Weibull, and the LogLogistic, with the mean and variance of the ages: two passes, and in all `7 n + 21 k + 20` and `7 n + 13 k + 15` operations with `k` steps; the shape is off by at most `2.3e-17` with five steps and `1.7e-18` with four, and by at most `ε` with `⌈log2 max(1, log(1/ε) / log 2)⌉`, at most `2 + 1.5 log log(1/ε)`. | Ages above 0, not all the same, weights above 0 | `weibull_cost`, `loglogistic_cost`, `stepsFor_le` | `DirectCostMoments` | The error of the scale, which follows from the shape by one formula. The number of terms where a sum is taken for the cotangent. |
| "The code beside the theorems" | The limit is below 250 looks for at most `10^9` units if `R ≤ 1455` and `M` and `d` are at least `10^(-26)`, and five steps are enough after it for `ε = 10^(-16)`. | Numbers | `below_250`, `five_steps` | `DirectCostLate` | That doubles keep to these three numbers, and rounding. |

Files that begin with `DirectCost`.

## How a proof differs from the page's

- The factors of Theorem 1 are those of `ProductShape.lean`, whose constants are smaller than the page's: `θ` is measured by 7.2 times `ν b* M`, starts at 0.06 at most, and is squared by each factor.
- A method of Theorem 2 is any tree of questions (`Method`): it asks for a row, and goes on by what the row says in any way whatever, without a price. So the theorem holds for more than the operations of the page.
- `Marks` holds for any numbers with the ages between them. The page's, the closest, are among them.

## Tried against the package

`research/lean/tries/direct_cost.py`, the programs line by line, seed 20261229. From the start, 290 samples of 3 to 39 rows with weights and running units: the package's shape to 7e-14, with at most 12 looks for the place, always
1.6 or more below the limit. With late entry for some units, 299 samples: the package's shape to 1e-14 after five steps, `c M ≤ S` in all, at most 8 looks, 16 or more below the limit.

## Found

- **Rounding up to a whole number was not among the operations of the page**, and Theorem 1 uses it twice. It is now, with the sine and the cotangent for Theorem 5.
- The page did not say that the lower end with all units late needs `F(0)`, one more pass, nor that `c` is the root of an equation. It does now: both come before the first look.
- "Within a share `0.24 ε` of the best" was said by Theorem 2 of `weibull_direct_late.rst` of `b` itself, not of the best shape. It is true of the best shape too, and the page now says why.
