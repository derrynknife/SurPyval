# `solved_gompertz.rst` in Lean

`gLik rows b k` is the log-likelihood of a Gompertz with the hazard `k exp (b y)`, `b` any number, for rows of every kind, each given its window (`SolvedGompertzRows.lean`). `gHighest rows b` is the page's `ℓ*(b)`: its least upper bound over the rates, the limit as the rate goes to 0 included. `Apart` is
(D), as in `solved_many_peaks.md`. "The rows" below are legal rows with (D), of every kind, in windows of every kind, with any weights. The files are `SolvedGompertz….lean`.

Two facts carry the page over. At a held shape, of any sign, a Gompertz is a Weibull with the shape 1 on the ages `∫₀^y exp (b t) dt` (`gomp_lik`). And one that rises is, with all its rates, a Weibull on the ages `exp y` (`rising_same`).

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 1 (a) | At every shape the likelihood bends down in the rate, so one rate at most is best. | The rows | `one_rate` | `Ceiling` | |
| Lemma 1 (b) | On any stretch of shapes, 0 in it or not, the highest value stays within `C h ^ 2 / 2` of its tangent, and each piece has a ceiling that is too high by `C h ^ 2` at most. | The rows | `near_tangent_gomp`, `piece_ceiling_gomp`, on `rate_between_line` | `Ceiling` | No `h₀` is needed: it holds for pieces as long as the stretch. |
| Lemma 1 (c) | With an exact failure in a window without an end the page's `h₀` and `C` will do, at every shape. | The rows, all finite ages within 1/2 of one age (`Within`) | `numbers_near_tangent_gomp`; `ceiling_at` makes the ceiling of it | `Numbers` | |
| Lemma 1 (d), Lemma 3 | As the rate goes to 0 the value tends to one that is not above the best limit; with the slope there at most `g` no rate gives more than `g ^ 2 / (2 μ)` above it, and none more if `g ≤ 0`. | The rows, no unit known to have failed in a window without an end | `gomp_limit_at_zero`, `gomp_limit_not_above`, `gomp_rate_zero` | `Rate` | that the page on windows has this limit in its `B^∞`: `V` is any number that no such limit is above |
| Lemma 1 (d), Lemma 4 | What a better rate adds, by the curvature row by row, and by steps. | Any legal rows | `gomp_better_rate`, `gomp_rate_steps` | `Rate` | |
| "What the pieces of the package ask for" | Over a piece the mean age is between those at its ends, and the variance too if 0 is not inside the piece. | A stretch of ages | `mean_rises`, `var_falls`, `var_at_most`, `piece_ranges` | `Pieces` | |
| Large `b` | The first page's ceiling for all shapes from `B` on holds, on the ages `exp y`. | The rows | `rising_same`, `riseCeiling`, `gomp_ceilings` | `Right` | |
| Lemma 2, the ceiling | `E₂(B)` is not below the likelihood at any shape `b ≤ - B`, for any age `c`. | Any legal rows, `B d ≥ 1` for each exact failure | `fall_ceiling` | `Ends` | |
| Lemma 2, the limit | With `c` the last entry of the units found failed (`LastEntry`), `E₂(B)` ends no higher than `R`, and falls without end where `R` is ruled out. | Any legal rows | `fall_limit`, `entryOrNever` (the page's `R`) | `Fall` | that it ends no lower than `R` either; no theorem uses that |
| Theorem 1 | The method stops for every `ε > 0`, with `L - ε ≤ H ≤ L`, and no Gompertz, whether its hazard rises, falls or is level, is above `H + ε`. | The rows; any ceilings of the pieces with the page's property (`GPieces`), which those of Lemma 1 have, and those of the package | `gompertz_right`, `gompertz_ends`, `gompertz_bounded`; the pieces: `gomp_second_order`, `gPieceCeiling_above`, `gPieceCeiling_serves` | `Method`, `Right`, `Package` | `best` is any number with `R ≤ best ≤ L`; that `B^∞` is one is the page on windows, Theorem 16 (a) |
| Theorem 2, the looks | How many looks it takes at most, and that with a bend at each top they grow with the log of `1 / ε`. | The rows, from when the two ends stand, a best shape between them | `gompertz_looks`, `gompertz_looks_peaks` | `Looks` | |
| Theorem 2, the place | What is left closes in on the best shapes; by the slope one look says how far off a shape is and how much lower; Newton's steps that are kept in arrive. | The rows; for the last two a stretch on which the second slope is below 0 | `gompertz_left_near_best`, `gompertz_by_slope`, `gompertz_newton` | `Looks` | the ranges of the two slopes over a piece (the counting page's Theorem 18) |
| "Whether there is a best answer" | | | | | It is Theorem 16 of the page on windows. |

*Not claimed on the page:* that all peaks are found.

`gPieceCeiling` is, as `pieceCeiling` in `solved_many_peaks.md`, the least number that Theorem 10a with Lemmas 3 and 4 shows, over all choices that these leave open (the line, `f`, `K`). The package tries some of them and takes the least it finds. Each is above the curve by the same theorems, so what it says when it stops is
right; that it stops is proven for the least one. Rounding is not in Lean; the package works the ceilings out with outward rounding, as the page says.

## Tried against the package

`research/lean/tries/gompertz.py`, 400 random samples of rows of every kind, in windows with and without an end, some of them only of units that were found failed or still run:

- `gLik` is the package's likelihood at 1,600 places, shapes above, below and at 0, to 5e-15;
- `entryOrNever` is the package's limit "at entry" where it is a number (59 samples), and both rule it out in the other 341;
- the ceiling of Lemma 2 is not below the likelihood at any of 4,675 places with `b ≤ - B`;
- no other member, of 12,800 tried, is above the solved fit.

## Found

- Lemma 1 (b) needs no `h₀`.
- No statement of the page was found wrong.
