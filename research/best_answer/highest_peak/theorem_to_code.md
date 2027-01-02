# The bounds of `docs/proofs/truncated.rst` beside the code

Files are in `surpyval/univariate/parametric/fitters/`: `P` is `windowed_proof.py`, `L`
`_windowed_laws.py`, `T` `_truncated_maximum.py`, `N` `windowed_natural.py`, `B`
`windowed_birnbaum_saunders.py`, `G` `windowed_gompertz.py`, `C` `windowed_check.py`. Tests are in
`test_windowed_proof.py` (`tp`) and `test_windowed_natural.py` (`tn`).

`n` is a row's weight. It multiplies every row in the last step of each function (`@ n`), once. Ages in
`P` and `G` run from 0 to 1.

## Limits and the rows

| Page | Code | What to compare | Test |
|---|---|---|---|
| `s*`, `e*` | `T._shared_age` | latest `start > tl`, earliest `end < tr` | `test_truncated_maximum.py` |
| Theorem 3 | `T.settled` is `False` | `s* < e*`, or equal with an exact failure | same |
| Theorem 4 | `T._only_touch` | one window: `l*`, `r*` the largest `tl`, `tr` of the ranges that start at `c` | same |
| Theorem 4a | `T.spread_out_fits` | no window with two limits, no row with two finite ends | same |
| Theorem 5 | `T.settled` is `True` | the four things | same |
| `T`, `A` | `T.limits_of` | `A`: lengths `across / window`, 1 for an exact failure, times `n`; `density` is the change of scale, `-n log(unit)` a failure, and `-n log x` on the log of the age | same |
| `X_+`, `X_-` | `T._power_law` | `log int_E - log int_F` from the window's start; concave, so what the root can be short by is the slope at one side of it times the distance: in `Limit.rounding` | same, against exact fractions |
| Theorem 7 | `T.failures_came` | mean of `y` against `sum n (y^2 - l^2) / (2 sum n (y - l))` | same |
| Theorem 9 | `T._net_gain`, `_outgrows`, `_outweighed` | `Gamma`, the second sum times `hr` | `test_failure_at_its_own_tr.py` |
| Theorem 16, limits 2 and 3 | `G._never_failing`, `G._at_entry` | rows ended by `tr`; latest entry of the found failed against the first of the running | `tp`: far out |
| Theorem 20 | `T.windows_decide` | rows dropped: running with no `tr` (share), found failed with no `tl` (zeros) | `test_windows_with_a_share.py` |

## The ceiling of a box, (1) and (2)

`P._put_together`: `centre + sum |slope| R + second / 2`, each row times `n`, a range's row 0 where it
is not below 0; `_ROUNDING` times the digits of value and slopes, each slope's times `R`.

| Page | Code | What to compare | Test (`tp`: ceilings, its own count) |
|---|---|---|---|
| chart 1, (2) | `P._plane.cost`, `by_law` | `osc_E f <= across (|h''| a2 far + |h'| da)`, squared, over 4; `osc_F X <= window (|h'''| a2 far^2 + 2 |h''| far da)` | counts 0 |
| chart 1, (3) | `own` | `(da / a1)^2 + mean far^2` | counts 0 |
| far ends | `P._bend` | `(sum |phi'| d^2) / P + ((sum phi d) / P)^2`, `P` at least 1 less what is beyond | counts 0 |
| one limit | `alone`, `L.bend_above`, `bend_below` | bound of `-(log S)''`, `-(log Phi)''` times `dz^2` | counts 0 |
| chart 2, logistic and largest | `P._tail_by_slope.cost` | `x = e exp(-a y)`: `dx <= u0 (de + e2 y2 da)`, `d2x <= u0 (2 y2 da de + e2 (y2 da)^2)` | counts 1 |
| chart 2, smallest | `P._tail_by_rate.cost` | `f = y da - dh int e^(a t) - h da int t e^(a t)`; running: `2 (p - l) y e^(a y) dh da` | counts 1 |
| chart 2, normal | `P._tail_of_normal.curve` | `Var <= 2 al^2/H^2 + 12 al be/H^3 + 24 be^2/H^4`, `al = dh + p dk`, `be = dk/2` | counts 1 |
| (4), slopes at an edge | `down` in each chart | `E[g1' | E] - E[g1' | F]`, two covariances of a quarter of the two ranges | counts 0 and 1 |

## Beyond the boxes

| Page | Code | What to compare | Test |
|---|---|---|---|
| (i) | `P._above_the_mode`: `loss` | `law.drop(start, A D)` from the later of `l` and `m2` | counts 2 |
| (ii) | `sure` | `log(2 / D) - rise` over half of `D` | counts 2 |
| (iii) | `level` | `log K + log max(a, 1 / room)`; grows once as `log a` | counts 2 |
| (iv) | `kept` | the share from `c` on, at `A` and `m2` | counts 2 |
| (v) | `cut` | `log a - log(1 - e^(-k a (r - p)))`, `+ a (p - m1)`; normal `1 + log max(1/(r - p), a + a^2 (p - m1))`, grows twice | counts 2 |
| every larger `a` | `P._steep_cells` | `grows @ n <= sinks @ n` | counts 2 |
| a mode ever farther off | `pushed` | `push @ n >= left` (the weight of (v)) | counts 2 |
| the tail past `H` | `P._far_tail` | `rises <= H falls @ n`; `H D >= 2` for the smallest | counts 1 |
| touching, both sides | `P._Touching.over`, `beyond` | `u log Phi + v log(1 - Phi)`, `- (u + v) log(1 - x)` | counts 3 |
| Theorem 12 (b) | `P.none_reaches` | ceiling under `B`, or `down` | `tp`, and `T` |

## The other families

| Page | Code | What to compare | Test |
|---|---|---|---|
| Theorem 17 (a) | `N._Look.ceilings` | `A(E)` at the corner less `A(F)(centre) + (A(F)(centre) - A(F)(back)) / tau` | `tn`: ceilings |
| Theorem 17 (b) | `B._Look.ceilings` | `log P(E)(centre) + (... - log P(E)(back)) / tau - log P(F)(corner)` | `tn`: BirnbaumSaunders |
| `v >= V`, `u <= U` | `N._Look.early` | the chance after `p` at `(U, V)` | `tn` |
| `u >= U` | `N._Look.late`, `_apart` | `log(J / k) - u Delta`; `growth <= u sinks @ n` | `tn` |
| BirnbaumSaunders far out | `B._Look.steep` | `max(0.7978 D, D^2 / 2)`; `log(2 z' / D) - 3 D^2 / 8` | `tn` |
| next to its corner | `B._Look.corner` | ratio of lengths in `z`, `+ w^2 / 2` | `tn` |
| Gompertz, `a <= 0` | `G._box_bounds`, `G._beyond` | as chart 2, smallest; `log k - log(e^(k D) - 1)`, `-k D` | `tp`: Gompertz ceilings |
| limits are below the fit | `at_most` in `N` and `B` `.below_everywhere` | the edges, the corner, and all that lies beyond the triangles, asked for the fit's own value | `tn` |

## What a model is asked first

`C.check_in_windows` and `C.exists_in_windows` say "not known" for a held parameter, an offset, a known
hazard ratio, or a limited share that does not cancel; for zeros only `P.check_fit_with_zeros` (Theorem 19)
is asked. Weights are the `n` of the theorems. The gap is given in the units of the weights as they were
given.

That there is no best answer (Theorem 12 (b)) is worked out by `maximum_check()` alone, on request, and
no fit is refused by it: it takes 1 s on 50 units and 12.5 s on 500 that each entered at an age of their
own, where the fit takes 0.1 s.
