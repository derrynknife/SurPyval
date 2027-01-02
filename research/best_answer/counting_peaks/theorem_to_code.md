# From Theorems 16 to 19 to the code

All in `surpyval/univariate/parametric/`; `curve` is `fitters/_curve_count.py`,
`ceiling` is `fitters/_curve_ceiling.py`. The rows are those of
`_one_curve.Curve`: `opens, start, end, closes` are l, p, q, r, `before` is
p - l, `across` is q - p, `window` is r - l, `n` the weights. For a GumbelLEV
they are turned round there.

| Theorem | Where | What could differ |
| --- | --- | --- |
| 16, P, the hypothesis | `curve.none_above` | P over `before > 0`, exact failures among them; q < r with r infinite counts |
| 16, w* | `most` | weights in both sums; only the rows with p = P below |
| 16, g and omega | `g` there, `w` in `_hardly_any_hazard` | half of g in both |
| 16, B (r - P) > 1 | `after` | strict |
| 16, rho | `_early_and_shut` | 1 for eta of an exact failure; the case r - q < 1/B is above 0 |
| 16 (a), first sum | `_from_the_last_age`, `terms[0]` | every row with p > l, running ones too |
| 16 (a), second sum | `beyond`, `z` | zeta has the factor 1 - e^{-B(q-p)}: p can be after P for a unit found failed |
| 16 (a), third sum | `far` | q = P gives 0 |
| 16 (b), first | `gain` | q <= P for the ranges |
| 16 (b), second | `T`, `least` | T over finite q and r, and P |
| 17, u* | `none_below`, `most` | e^{-B p^-} below |
| 17 (1) | `terms[0]`, `longest` | |
| 17 (2), (3), (4), (5) | `whole & shut`, `found`, `both`, `sure` | a row can have more than one number, and they are added: (1), (2) and (5) for a failure seen from the start and right truncated |
| 18 (a) | `_nearness` | f at most 0.9; s from both signs |
| 18 (a), mu | `ceiling._bend_in_k` | in units of the line's k |
| 18 (b), Q and C | `ceiling.second_derivative` on `wide` | the sizes over the strip times 1 -+ delta |
| 18 (b), D(m, c_0) | `slope` in `slopes_over` | exact failures have phi and p |
| 18 (c) | `count` | the slope at each end from a strip of no length |
| 18 (c), a peak that a search missed | `missing` | by the sign of the slope at the middle; it is listed, and nothing is proven by it |
| 18 (d) | `next_to_no_rate` | only where every row known to have failed has r finite |
| 19 | `_optima._one_rate_has_a_best` | the squares of the ages for a Rayleigh |
