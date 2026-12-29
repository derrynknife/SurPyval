# normal_direct_any.rst

Read: READY at 977b772c2

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| The unknowns | Minus the log-likelihood is `F(k, h)`, `k = 1/σ²`, `h = μ/σ²`; the slopes of `A` along a direction are the mean, the variance and the third central moment of `T`; the variance is above 0, so `F` is strictly convex. | failures in any windows, weights | `normal_win_eq`, `window_slopes` with `var_eq` and `cum_central`, `window_var_pos`, `winFall_smooth`; one best answer at most: `normal_win_one_best`, `lognormal_win_one_best` | `NormalDirectAnyRows`, `NormalDirectAnyWindow` | |
| Lemma 1 | For a law with a log-concave density on an interval and a polynomial `T` of degree 2 at most, `E abs(T)³ ≤ 1620 (E T²)^(3/2)`. | - | `third_from_second` | `NormalDirectAnyMoment`, `NormalDirectAnyLaw` | |
| Theorem 1 | One look with `u = λ Λ ≤ 1/2` and `t* √((H⁻¹)_kk) < k` shows that there is one best answer, how far below it the log-likelihood is at the most, and how far off it is. | failures in any windows, weights | `normal_win_verified`, `lognormal_win_verified` | `NormalDirectAnyRows` | |
| Theorem 2 | If there is a best answer the climb goes to it from any start with `k > 0`; the lower end is found in finitely many tenths; from some step on whole steps are taken, and each distance is at most a constant times the square of the one before. | failures in any windows, weights, that have a best answer | `normal_win_climb`, `normal_win_lower_end`, `lognormal_win_climb` | `NormalDirectAnyClimb` | |

**The definitions.** A row (`WinRow`) is a failure at `y` in the window from `l` to `r`, which can be without an end, with a weight. The law is `normalDens` and `normalChance` of `NormalRegression.lean`. For the LogNormal (`AgeRow`) the ages and the ends of the windows are
taken to their logs, 0 to minus infinity. `θ 0` is `k` and `θ 1` is `h`, as in the package; the page writes `(h, k)`. `n` in Theorem 1 is any number that no window has less weight of; the page's is the least weight. `T` in Lemma 1 need not have the mean 0. The climb is `Fall.climb`: the place, and whether
the lower end was found; `Fall.bestAt` is the best `h` at a held `k`, and `Fall.restart` where the climb goes on from.

**Another proof than the page's.** Part (4) of the proof of Theorem 2, steps that are never cut, is shown from Lemma 1 and not from what `F` does at `k = 0`: where the third slope is at most `Λ` times the 3/2 power of the second, a step that is not cut brings `F` down by at least `min(0.45 λ², λ/Λ)/20`, so `λ` goes
to 0, and then `F` to its lowest value (`Fall.Smooth.uncut_seq` in `NormalDirectAnySteps`). In Lemma 1 the bound of the tails is from the rising hazard of a log-concave density, and `7.595` stands for `ℓ = 7.6004...`.

**Tried against the package.** On 250 random samples of 3 to 8 failures in windows with counts, the log-likelihood, its slope, `H`, the condition and the gap of Theorem 1 of these definitions, written out in Python with the integrals by quadrature, were those of `sp.Normal`, `sp.LogNormal` and
`fitters/direct_windows.py` (to 4e-13).

**Not theorems.** When there is a best answer (Theorem 8 of `truncated`): Theorem 2 has it as its condition, Theorem 1 shows it. That the largest third moment is about 12.8 `v³` is by trial. The package gives up the lower end after 13 tenths, and earlier where the slope in `k` is not below 0 at `10⁻¹²` of the first
tenth: a best answer below that is left to the search, as the page says. The numbers of "What it costs" (1.23, `3·10⁻⁴ √n`, `1.27·10⁻³`) are not here.

**Found wrong on the page.** Nothing.
