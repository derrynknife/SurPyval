# weibull_direct_any.rst: when a place is near enough to a peak, for any rows in any windows

Read: READY at 53d58a2b1

The files are `WeibullAny*.lean`. The place is `(b, φ)`, the hazard `e^(φ + b t)` on the log age, and `value rows` the log-likelihood there; `value_is_logLik` says that it is that of `Definitions.lean`, `φ = log (b α^(-b))`. "Any rows" are failures at a known age, units still
running, found failed by an age, or failed between two, each with a weight above 0 and a window of its own with or without a limit on each side.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| The known fact (Banach 1938) | A symmetric form of three vectors that is at most `Λ` in size along one direction three times is so along any three. | any numbers of parameters | `weibullAny_cubic_mixed` | `WeibullAnyNear.lean` | |
| Theorem 1 | With `ρ ≥ 2 abs(s)`, the ball in the domain and `Λ ρ ≤ 1/2` there is exactly one flat point in the ball, a peak; how far it is and how much higher; and Newton's steps go to it with the page's errors. | any function of finitely many numbers with continuous third slopes on an open set | `weibullAny_near_enough` | `WeibullAnyNewton.lean` | `ρ = 0`, where `s = 0` and the ball is one point |
| Lemma 1 | `m`, `V` and `K` are the mean, the variance and the third central moment of the log age in a stretch; `V` falls, its slope is `K`, and `abs(K) ≤ min(τ, 2/b) V`. | any stretch, also from the start | `weibullAny_stretch` | `WeibullAnyStretch.lean` | |
| Lemma 2 | The three slopes of `log(1 - e^(-z))` in `log z`, and their bounds, 0.42 and 0.43 among them. | | `weibullAny_chance_slopes` | `WeibullAnyNumbers.lean` | |
| Theorem 2 | In the ball the third slope along any direction is at most the page's `Λ`, from one look at its middle. | any rows | `weibullAny_third`; with Theorem 1 `weibullAny_look` | `WeibullAnyLook.lean` | |
| Theorem 3 | About each peak at which `J` is positive definite all places near enough pass, for every `ρ` from `2 abs(s)` to some `ρ₁`. | any rows | `weibullAny_passes` | `WeibullAnyPasses.lean` | |
| Theorem 4, right | When the search ends, the highest of the peaks found is the best Weibull, and every best one is among them. | any rows, any ceilings that are right | `weibullAny_search_right`; for any tests `weibullAny_frame_right` | `WeibullAnyWhole.lean`, `WeibullAnySearch.lean` | That the peaks are found only to within the error of the steps |
| Theorem 4, the end | Every such search ends, under the page's four assumptions. | as above, with ceilings within a constant times the square of the length | `weibullAny_search_ends`; for any tests `weibullAny_frame_ends` | the same | That the ceilings of Theorem 10 of `counting_peaks.rst` are that near, and how the two signs are shown: Lean takes the signs themselves |

"A row whose range is its window is left out": it may stay in, with a larger `Λ`; it adds nothing to the log-likelihood (`silent_zero`). *Not proven*, as the page says: the effect of rounding, and how many pieces are needed. "In numbers" is a computation and not in Lean. That a Gumbel is the same on the age is not said here; it is in
`LateGumbel.lean` for late entry.

*The words of Theorem 4.* `State` is what the search keeps, and `Round` one turn through all that is open, in any order, each time with the highest value found so far. `Test` is the second way to settle a piece, with the least `ρ` that takes in the box; `Ceilings` says that the ceilings are right, and `Close` how near they are.

## The definitions, beside the script

The page has no code in the package. Beside `research/best_answer/weibull_direct/any_rows.py`: `J` and `Lam`, worked out from the formulas of the Lean files with 40 digits on 300 random samples of 2 to 8 rows of all kinds, with one fixed seed: `J` apart by 1.4e-14 and `Λ` by 1.3e-12 of their size at most.

## On the page

No statement was found false. The page showed Lemma 2's two numbers on 400,001 places; Lean shows them on 1,023 stretches in whole numbers (`run_all`), with bounds of `exp` that the kernel works out, and the page says so now. Theorem 1 does not need the open set to be convex.

`weibullAny_near_enough` and `weibullAny_cubic_mixed` are for any function, and `WeibullAnySearch.lean` for any search that cuts a line into pieces; they could serve other pages.
