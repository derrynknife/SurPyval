# Each bound beside its line in the code

For whoever reads the code against `docs/proofs/equivalence_ageing.rst`. Names, not line numbers. In the
code `s` is the shape, `R` is `N`, `pull` is `-n_i rho_i`, `self.n` the failures' weights, `base` is `B`.
Units: ages on a `TwoClocks` path are divided by the largest reading of each clock and by `1 + k`; those of
`Exponentially` by the longest gap, and `b` is times it. Both only move `a` (`Units.shift`; `log(longest)`),
as the slopes in `a` are 0.

## Theorem 11, `_profile_proof.py`

| Theorem | Code |
|---|---|
| `rho_i = l_i'(z_i0)`; an interval has one for each end | `_terms`: `slope`; lower end `-g1`, upper `g2`, `g/P` |
| `sum n rho = 0`, `sum n rho x = 0` | Newton in `fit_nodes`; what is left is in `slack`, `loose` |
| `B = sum n (l - rho z)` | `fit_nodes`: `base = sum(n * value - nm * z)` |
| `S = -sum n rho y` | `pull = -nm`; `as_it_is`, `lowest`: `sum(pull * y)` |
| `B + N log(N/S) - N`, only for `S > 0` | `ceilings`, last branch |
| Exponential, `B - S` | `ceilings`, `"one"` |
| Gamma, `N G(S/N)`; `S` has `- sum n e log e` | `ceilings`, `"gamma"`: `base = -sum n exp(z) z`, `e = exp(z)`; `gamma_top` is `G` |
| Two lines: `B_1 + t(B_2 - B_1)`, `t = S_1^-/(S_1^- + S_2)`; `B_2` if `B_2 <= B_1`; only for `S_2 > 0` | `_crossing`; the first is of the smaller shape (`fit_pairs`) |

## Theorem 12

| Theorem | Code |
|---|---|
| `S` at least a line: tangent or chord by the sign of its weight | `lowest`: the smaller of `pull * tangent` and `pull * chord`, whichever way it bends |
| highest at an end of the range | `half`: the larger of the ceiling at the start and at `to` |
| `log T(t)` bends down; slope `(s - h)/T`, step in `t` | `TwoClocks.in_share`: `tangent`, `step` |
| `log(h + k s)` bends up in `log k`; slope `k s/(h + k s)`. The path's `y` lacks `log(1 + k)` | `_in_log`: `_late`; `chord` adds it back |
| `C` two clocks: 0. Power rate: `log((1 + k w)/(1 + k))` by its tangent in `t`, chord in `log k`; `-y` the other way | `in_share`, `_in_log`: `move` |
| `y(b)`: slope the mean of the time since a service | `Exponentially._work_out` |
| `C(b) = sum n (b s - y)`, below its tangent | `Exponentially._risen` |
| `theta` held: `y(p)`; `C`: rates by their chord (exact at `to`), `-y` by its tangent | `ByPower._work_out`, `ByPower._risen` |

## The ends of the cover

| Theorem | Code |
|---|---|
| a clock with readings of 0: slopes between the present one and 0 or 1 | `TwoClocks.to_end`; asks that the line does not fall |
| `b` to infinity: `e_i` between two numbers | `_what_is_left` |
| `A`, `T`, `-E` | `_to_infinity`: `A`, `T` (gaps less the first point's), `D = -E` |
| slope `N A/(b(A + bT)) - E`, at most 0 at `b_0`; `E = 0`: `T > 0` and the limit | last lines of `_to_infinity` |
| Exponential: slope `-T + N/b - E` | `if R / b > T - D: return none` |
| `b` to minus infinity: `log(\|b\| v)` up to `log K`; `\|b\| sum n s >= N` | `Exponentially.to_end` |
| `p` to infinity with `theta` held | `ByPower.to_end`: a convex `y` with a finite limit falls to it; else slopes to `log(m/theta)` |
| intervals whose ends come together: half of each open range | `Rows.without_intervals` |
| the ends not in the model are below the fit | `settle`: `found.far < own`; `judge_p` for `p = 0` |
| `k` to infinity best: 3 of Theorem 1 fails | `rises_to_infinity`: ceiling from the limit's own fit at `t`, then a cover with a target below it |

## Theorem 14, `_late_entry_proof.py`

| Theorem | Code |
|---|---|
| `P(t, beta)` | `LateEntry.value`; the largest log age, `middle`, is taken off all |
| `log beta` by its tangent | `ceilings`: `R * (log(sc) + (s - sc)/sc)` |
| first sum's ages by tangents | `ages` (`moved` is the slope) |
| `e^c (1 + beta chord - c)` | `rest + s * line`, `weight = n e^c` |
| `e^(beta tangent)` at the corners | `np.exp(s * over) @ nl` |
| power rate: `log(1 - t + t w)` by its tangent, `-y` by its chord | `known` |
| shapes above: `N log beta - beta g - N log(least/N) - N`, `beta >= N/g`, `g > 0` | `past`; `d` the least of the log of age over entry |
| shapes below | `before` |
| next to an end with ages of 0 | `last_strip`, `swapped` |

## Conditions on the data

| Statement | Code |
|---|---|
| Theorem 1, 1 | `refuse_one_age`: `_where_alike`, `_agrees` (fractions) |
| Theorem 1, 2 | `_refuse_certain_at_an_end` |
| Theorem 4a, a tie | `refuse_every_k` |
| Theorem 4b, two best answers | no code; `test_two_best_answers_on_two_clocks` has the data |
| Theorem 8 | `_drawn_together` (fractions); `longest[0] not in apart` is "equally often in each" |

## What the author found on going through it

`LateEntry.at_the_end` looked for the best shape at `k` = infinity between 0.001 and 1000 only. A peak outside
would have been put too low, and "a best answer exists" said on it. It now answers "not settled" there.

*Not bounds, by estimate only:* `slack`, `loose` and `_ROUNDING`; `past`, `before` and `to_end` add nothing for
the rounding of their own sums (about 1e-13 against 5e-7 to spare).

*A refusal's margin:* `rises_to_infinity` asks for `max(_BELOW, _TIMES_ROUNDING * slack)`, at least 1e-7 and at
least 1000 times the allowance. The other refusals above are decided in fractions, or by which readings are 0.
One effective age at some rate, in service ageing: `_lines`, `_tie` (the page's "One effective age").

*An edge not in the model is compared by a ceiling:* `at_most` in `cover` (`far`) and `judge_p`; `_second_alone`;
`LateEntry.at_the_end`; in `settle` a shape of 0, by its value and `slack`.

## What a second reader of the code found, and what was done

| Found | Now |
|---|---|
| `rises_to_infinity` with no exact failure: two tangents cross 1e-7 above the limit, so "rises all the way" was not shown next to it | the limit's own tangents alone: `V - s S`, and a line below `S` that is above 0 (`least_in_share`) |
| `settle`, a shape of 0: a fit that was not found passes | asks for `found`, and 1e-7 to spare |
| `_pair_to_infinity`, `ByPower.to_end`: a slope `>= 0` with no allowance on an endless range | `loose` times the size taken off |
| `last_strip`: the allowance took `N` away where it is above 0 | the sizes of its parts |
| Gamma: an error in `base` counts as many times as the shape is large | added to `slack` |

No false claim was found by any of these. The names of the theorems: `theorem_of_existence`, `theorem_of_fit`.

**Refused only without an ordinary peak.** `rises_to_infinity` shows that a limit does better than every member. Then
`peak_inside` looks along the number for a peak short of it (a search, not a proof). With one, the fit is that
peak, "local maximum"; without, it is refused. Whether an answer is at the peak is told by its place (`same_place`) and not by the
checks of a peak, which a search that ran off can pass: it is that flat out there.
`most_beyond` is the last step of `b` to infinity, by itself, with a test of its own.
