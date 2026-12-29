# The Weibull shape without a search (`docs/proofs/weibull_direct_looks.rst`) in Lean

*Data A*: failures at known ages and units still running, watched from the start, with counts or weights above 0, and the greatest age above the mean of the failures (`M > 0`). `S` holds all units, `D` the failures
among them, and `u` is the log of the age less the mean log age of the failures, so that `∑ i ∈ D, n i * u i = 0`. `looksG` is the page's `G(b) = K'(b) - 1 / b`, with `K` the log of the sum of `n exp (b u)`. Its root
above 0 is the shape of the best Weibull: `looks_best_iff` in `DirectLooksPasses.lean`, for the rows of `Definitions.lean`.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
| --- | --- | --- | --- | --- | --- |
| Lemma 1 (a) | `G` has one root above 0, and rises by at least `1/b - 1/b'` from `b` to `b'`. | A | `looks_one_root`, `looks_slope_rises` | `DirectLooksPasses` | |
| Lemma 1 (b) | A shape is off by at most the size of `b K'(b) - 1`, as a share of the best one. | A | `look_error` | `OneWayWeibull` | |
| Lemma 1 (c) | `1 < b* M ≤ B`, with Lambert's function, all units of the greatest age counted together. | A | `looks_product_between` | `DirectLooksPasses` | |
| Theorem 1 | At algebraic log ages the best shape is transcendental, and no expression with roots gives it on any such sample. | A, the counts whole numbers or any algebraic ones | `looks_transcendental`, `looks_no_roots` | `DirectLooksNoRoots` | |
| Lemma 2 | Algebraic functions, no two of which differ by a constant, have exponentials that no algebraic functions, but 0, combine to 0. | An open interval; functions with real values | `exp_sums_vanish`, by `exp_algebraic_constant`; what Theorem 2 takes from it `exp_sum_alone` | `DirectLooksAlgebraic` | |
| Theorem 2 | For three ages or more the best shape is an algebraic function of the log ages on no open set, and no expression with roots and constants of any kind gives it on one. | `n_i` units at each age, `r_i ≥ 0` of them failed, some failed | `no_algebraic_shape`, `no_root_formula_anywhere` | `DirectLooksNoFormula` | |
| Theorem 3 | The shape from one exponential for each age, a few looks and 18 sums is off by at most `9e-16 N / r + 2e-30 B`. | A | `passes_near`; that there is a place `passes_place`, and an answer `pass_exists`; the weights are powers `grid_weight` | `DirectLooksPasses` | |
| Theorem 4 | The best shape is `b_j` times a power series in `X`, which converges for all data, and after `L` terms is off by at most `0.21 * 0.19 ^ (L + 1)`. | A | `series_shape`, `twenty_terms`; the inverse series exists, and begins as the page says, `inverse_exists`, `inverse_first`; that there is a place `passes_place` | `DirectLooksSeries`, `DirectLooksInverse`, `DirectLooksPasses` | |
| Theorem 5 | From any `b_0 > 0` the log of `b* / b_0` is a sum of finite expressions, which converges geometrically for each `a` that is large enough. | A complete sample; with units still running from any `b_0` with `K'(b_0) > 0` | `shape_from_anywhere_complete`, `shape_from_anywhere`; what is in the term `l` `series_letters` | `DirectLooksSum` | |
| Theorem 6 | Newton's factors, and Halley's, go to the best shape from a place on the grid; how far off they are after one, two, three and four. | A | `products_converge`, `factors_near`, `grid_near` | `ProductShape` | |
| Theorem 7 | From any start, with two ends to fall back on, the factors go on alone after at most the page's number of looks. | A; whatever the factor is | `guarded_looks_page`, `guarded_converges`, `look_near` | `GuardedShape`, `ProductShape` | |

**How the statements are put.**

- *Lemma 2 and Theorem 2.* `AlgFn I f`: `f` is analytic on `I`, and a polynomial in `t` and the value, with real coefficients and not 0, is 0 on `I`. For a function with real values a polynomial with complex
  coefficients says no more (`real_constants`: its real or its imaginary part does as well), and Theorem 2 allows them. In Theorem 2 `b` is any function that is the best shape at each sample of the open set. That it
  is analytic in one age is shown, by the theorem on implicit functions (`shape_analytic`).
- *Theorems 1 and 2, expressions.* `Made` and `MadeOn` are what can be made with `+`, `*`, `1 / x`, roots of any order, by whatever branches, and constants: algebraic ones in Theorem 1, any complex ones in Theorem 2.
- *Theorem 3.* `IsPass` is the page's fourth step: a root of the polynomial in `[0, 1 / l]`, any of them, or `1 / l` if there is none. `B` is the number from 1 on with `(B - 1) e ^ (B - 1) = (N - n_M) / (e n_M)`.
- *Theorem 4.* `IsInverse c a`: the power series `a` has no constant term, and put into `δ + c_2 δ² + ...` gives `x`, power by power.
- *Theorem 5.* `seriesExpr l` is the expression for the term `l`: one, for all data, made of fractions, `a`, `e^(-a)`, `h(0)`, `b_0` and the sums `∑ n u ^ p e^(b_0 u)`, `p ≤ l + 1`, with `+`, `*` and `1 / x`.

**Proofs that are not the page's.** Lemma 2: if `g` and `e^g` were algebraic in `t`, and `g` not constant, `e^x` would be algebraic in `x`, which its growth forbids; nothing is carried on in the complex plane. Theorem 4: the
inverse series is compared with one whose terms are not below 0, which gives Cauchy's bound without Rouché's theorem and without complex numbers. Theorem 1 is the page's: the theorem of Lindemann and Weierstrass is in
Mathlib, so nothing is taken on trust.

**Tried**, with 40 digits, as the definitions stand in Lean, on 60 random samples of 2 to 9 ages, with up to 300 units at one, failures and units still running: Theorem 3's error is at most `2.3e-11` of its bound, and
Theorem 4's, up to 12 terms, at most 0.014 of its bound. (Both bounds are for all data.) The page's example comes out number for number: `M_1` to `M_4`, `X`, and 2.2428277232. The first term of Theorem 5 by its expression is
the slope of the function by differences, to 12 digits.

**Found wrong on the page.** Nothing.

Lemmas that other pages could use: `AlgFn` and what follows it in `DirectLooksAlgebraic.lean` (algebraic functions on an interval: sums, products, quotients, slopes); `inverse_near` in `DirectLooksExpressions.lean`
(the inverse of an analytic function near a compact set); `inverse_converges` and `inverse_left` in `DirectLooksInverse.lean` (the inverse of a power series, with the bound of its terms).
