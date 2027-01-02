# turning_count.rst: the peaks counted by going round them

Read: READY at 0a9fa7fd0

**The data, in every theorem about rows**, are any rows of the package for a Weibull (`Row`, `Row.Legal` in `CurvePeaks.lean` and the files it rests on): units failed at a known age, still running, failed by an age or failed between two, with weights above 0 (the page has whole numbers), each with a window from an age it was followed from (or the start) to an
age it had to fail by (or none). At least one row says something (`Row.Says`). For the Gumbel and the GumbelLEV `isGumbelPeak_iff` and `isLevPeak_iff` (`GumbelRows.lean`) say that their peaks are one to one with those of a Weibull's rows on the ages `e ^ y` and `e ^ (- y)`, at the shape `1 / sigma`, and `gumbel_peaks` and `gumbelLEV_peaks` that there are as many, so each theorem holds for them too. (For a GumbelLEV a failure at the very end of its window is left out, as on the page.)

`rateSum rows b k` is the page's `ℓ_c` at the shape `b` and the rate `k = e ^ c`, and `lineSum rows φ b k` is `ℓ_b + φ ℓ_c`. `rateLik rows b (k / b)` is the log-likelihood. `LevelAt rows b` says that `b` is a level point, and `IsPeak` that a scale and a shape are a peak of the likelihood. `Turns H n` says that `H` turns round 0 `n` times as `θ` goes from 0 to `2 π`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Theorem 1 | The means of the log of the size over two rings give the number of zeros, with an error that falls as a power; and for a polynomial the error is the page's. | any function that is analytic on the disc | `ring_limit`, `ring_count` | `RingMeans.lean`, `TurningCount.lean` | |
| Lemma 1 | `η` and `σ` fall to 0; the bounds of `η'`; the two forms of `D η`; and `σ'` rises on `[0, 1]` from `-1/12`. | - | `eta_sigma` | `EtaSigma.lean` | |
| The slopes | `ℓ_c` and `ℓ_b` are the page's sums over the pieces, at every shape and rate. | all | `rate_pieces`, `line_pieces` | `Pieces.lean` | |
| Theorem 2 | What was checked on a ring gives one best scale at each place inside, analytic, real on the axis and near the guess. The ring is the page's ellipse with `b = log (1 + e ^ v)`, and the guess its polynomial for `log k` or `log (k / b)`. | all | `best_scale`, `page_ring`, `page_setting` | `RingCount.lean`, `RingPage.lean` | |
| Theorem 3 | The turns of `H`, less one, are the number of level points in the ring, each as often as it counts. `H` is the slope along the ring of the analytic function that is the log-likelihood on the axis. `H` has its mirror image, so half turns are enough; how near it is to the same slope for the guess; and (2), the turns from finitely many values. | all | `ring_counts`, `page_ring`, `lik_along`, `half_turns`, `turns_by_arcs` | `RingCount.lean`, `RingPage.lean`, `RingLik.lean`, `RingArcs.lean` | |
| Theorem 4 | With as many brackets in each ring as its count says, each holds exactly one level point, a simple one, there is no other, and the peaks are the brackets from above 0 to below. | all | `page_ring`, `peaks_in_rings`, `peaks_by_rings` | `RingPage.lean`, `RingLevel.lean` | |
| Lemma 2 | The four derivatives of the shape along the variable of the ring, and their bounds. | - | `ring_shape_bounds` | `RingBounds.lean` | |
| Lemma 3 | `D η` and `D q` at a complex place, the two bounds in a sector, and the five for `\|w\| ≤ 1`. | - | `eta_bounds`, `eta_small` | `RingBounds.lean`, `RingSmall.lean` | |
| Formula (3) | The slope with `k / b` held is `N / b + S`, and what `N` is. | all | `slope_held`, `heldCount_eq` | `Pieces.lean` | |
| Theorem 5 (a) | Below `B` no shape has a best scale. | every unit known to have failed is in a window that ends | `no_best_small` | `Pieces.lean` | |
| Theorem 5 (b) | Below `B` there is no level point, from the sign of `S`, with `k / b` held. | all | `no_level_small` | `Pieces.lean` | |
| Theorem 5 (c) | The same with `k` held. | all | `no_level_small_rate` | `Pieces.lean` | |
| Theorem 5 (d) | The same where the best scale goes to 0. | no unit run through from the start, and `N = 0` | `no_level_small_rare` | `PiecesRare.lean` | |
| The list before Theorem 6 | What each kind of piece adds to the slope, and the most that is left out. | one age explains every row | `late_list` | `LatePieces.lean` | |
| Theorem 6 (a) | The most that a late piece adds, and that no shape from `B` on is a level point. | one age explains every row | `late_piece_most`, `no_level_large` | `LatePieces.lean` | |
| Theorem 6 (b) | The slope has the sign of the page's two sums; and then no shape from `B` on is a level point. | one age explains every row, and all the pieces that end by it are of one stretch | `late_sign`, `no_level_large_first` | `LatePieces.lean` | |
| Lemma 4 | The means and the variances against the piece held; the two sums without what cancels; and the slopes along a line. | all | `held_gaps`, `held_small`, `held_slopes` | `FineStrips.lean` | |
| Theorem 7 (a) | A fine strip has a best scale near the line at each shape, `g` in both ranges, and `g'` in `Θ` (at an end of the strip, the slope from within). | all | `fine_strip` | `FineStrips.lean` | |
| Theorem 7 (b) | Between two lines with `F ≠ 0` there is no level point. | all | `no_level_between` | `FineStrips.lean` | |
| Theorem 7 (c) | The range of `g` where the hazard can go to 0. | every unit known to have failed is in a window that ends | `fine_strip_small`, `gone_balance` | `FineStrips.lean` | |
| Theorem 7 (d) | The number of peaks from strips of the two kinds. | all | `peaks_by_fine_strips` | `FineStrips.lean` | |

*How the ranges are said.* The page's ranges are sets in Lean, that hold every value of a slope over a strip. A quotient or a sum of ranges is a set that holds what is made of any value of the one and any of the other. So the ranges of the program, which are rounded outwards, are such sets, if its arithmetic is right.

*What Lean does not say.* Nothing here is about the program (`_curve_count.py`, `_curve_turns.py`, `_curve_ends.py`, `_curve_fine.py`), its rounding, or the bounds that it works out for a set of data. The page's remarks between the theorems are not claims of a theorem: how few values do, what each part of Theorem 5 is for, and what falls with `b` in the program's ranges.
