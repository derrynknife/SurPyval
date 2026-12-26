# Two clocks and ageing since a service

Working notes; the short argument is in the docstrings of
`surpyval/univariate/_profile_proof.py`, `_equivalence_proof.py`,
`_service_proof.py` and `_late_entry_proof.py`.

Scripts: `check_clocks.py SEED N` and `check_service.py SEED N` (ceilings against a separate search),
`cost.py`, `lower_peaks.py SEED`, `minus_infinity.py`.

**Status.** Written, coded and tested by one author. No second reader yet.

## Setting

With the number `q` held (`k`; `b`; `kappa` or `p`) reading `i` has one age with log
`y_i(q)`. In logs a failure is a one-sample term and a known one:

| model | failure's term | known term `C(q)` |
|---|---|---|
| two clocks | `f(T)(1 + k s/h) = f(T) T / h` | none |
| exponential rate | `f(v) e^(b s) = f(v) v e^(b s) / v` | `sum n (b s_i - y_i)` |
| power rate | `f(v)(1 + kappa w)` | `sum n (log(1 + kappa w_i) - y_i)` |

`z_i = a + c'Z_i + s y_i(q)`; `R` exact failures.

## 1. The ceiling

**Lemma 1.** Let `l_i` be concave, `m_i = l_i'(z_i0)` at a point `(a0, c0, s0, q0)` with
`sum n m_i (1, Z_i) = 0`, `S(q) = -sum n m_i y_i(q)`. Then at every `(a, c, s, q)`
`L <= sum n (l_i0 - m_i z_i0) + R log s - s S(q) + C(q)`. If `S(q) > 0`, the top over `s` is at
`R/S(q)`. (An interval: `l` is concave in its two ends together, with a slope for each.)
No best fit is needed for it to be true, only level tangents; a best fit makes it sharp.

- Exponential: `s = 1`, `- S(q)`.
- Gamma, failures only: `-e^z <= -alpha e_i (1 + z - log alpha - log e_i)` with `sum n e_i (1, Z_i) =
  sum n (1, Z_i)`. The top over the scale and `c` drops out, `alpha` is left: `R G(S/R)`.
- No exact failure: `R = 0`, and one line in `s` is not bounded. Two are, where they cross.

**Lemma 2 (ranges).** If each `y_i` bends one way on a range, `S` is at least a straight line with the
right value at `q0`; `C` is at most one. `-R log(line) + line` is convex, so its highest is at an
end. For a pair, `t = -S_1/(S_2 - S_1)` is a ratio of straight lines with a positive denominator, so
it goes one way, and where `S_1 >= 0` the ceiling is the constant `B_1`.

*Bends.* `log(h + k s)`: down in `k/(1+k)`, up in `log k`. `log v(b)`, `v` a sum of integrals of
`exp(b s)`: up (its second derivative is a variance). `theta` held: up in `p`, as a log of a sum of
exponentials of `p log(g/theta) - log(p+1)`.

## 2. The ends

- `k = 0`: in the model, where every row that counts has an age there. `k` to infinity: a fit of its
  own (second clock alone), not in the model.
- A reading of 0 on one clock: that log age runs off, and slopes in `log k` settle the end.
- `b` to infinity: `log v = b m_i - log b + e_i`, `e_i` in a range that closes. `D = sum n (s_i - m_i)`.
  `D < 0`: falls without limit. `D = 0` (each failure in its item's longest gap): a finite limit.
- `b` to minus infinity: `|b| v` to the number of gaps, `C` falls as `b sum n s_i + R log|b|`.
- `kappa` 0 (in the model) and infinity (not): fits of their own.

## 3. No maximum

1. *One combined age*, in fractions: only the ages of two failures that differ can give `k`; if all are
   alike, the other rows leave a range of `k`. Rows at the very age are allowed (their probability
   stays above a constant). At `k` = infinity the same with the second clock's readings, as the ages
   differ from them by `O(1/k)` and the shape can grow like `k`.
2. *No exact failure and one age inside every range*: the likelihood goes to 1.
3. *`k` to infinity, or `theta` to 0*: every value below the limit. Next to it the ceiling from the
   limit's own fit is convex in the share, equal at 1 and lower at `t`, so lower between.

4. *Every failure seen at 0 on one clock*, and every unit running and interval's start too, with some row
   found failed that is not (no late entry): at that clock's end the latter becomes certain. Drop it: the
   rest have ages that `k` only scales, so their best is the same at each `k`, and every `k` is below it.
   Where something running has a reading on that clock its survival goes to 0 instead.

**A new case for the exponential rate, not coded.** `b` to minus infinity with every failure having the
same number of gaps and the same last gap `s`, the shortest of its gaps, and units running having no
more gaps than that. Then `y_i = log K - log|b| - c_i e^(-|b| s)/K + ...`: the shape can grow like
`e^(|b| s)`, `R log s` gives `R |b| s`, `C` takes it back, and `R log|b|` is left: no upper limit. If the
numbers of gaps of length `s` are the same too, the next gap gives more. `minus_infinity.py`
shows it in 60 digits: each doubling of `|b|` adds `3 log 2` for three failures. *Not read by anyone
else; what the fits there say has not been looked at.*

## 4. Late entry

- *Exponential*, two clocks: concave in `(u, v) = (rate, rate k)`, any rows. Exponential rate, failures
  and running units: concave in `(log rate, b)`, `V(b)` being an integral of `exp(b s)`.
- *Weibull*, failures and running units, compact ends (two clocks; `p` held): rectangles in the share
  and the shape. With a reading of 0 on one clock the strip next to that clock's end is settled by itself
  (`last_strip`). At a fit the work is capped; `judge(..., full=True)` takes as long as it needs (3000 late
  entries: about a second).

## 5. Open, and what is missing

| | missing |
|---|---|
| Power rate, both free | a cover of two numbers. If a failure has the longest gap, no highest point (known). Else `y` is convex in `(log(kappa m^(p+1)/(p+1)), p)` together, so rectangles would do as in section 4; the edges `p` = 0 (no effect, a tie along all of it), `p` = infinity (a jump at the longest gap, which is a limit of its own) and `kappa` = infinity are not worked out |
| Gamma, any row not an exact failure | concave coordinates, or a ceiling over the shape. For a held shape every row is concave in `z`; for a held `z` a censored row is concave in the shape (a log-concave density cut off has the smaller variance). The two together are not |
| Late entry, LogNormal, LogLogistic, Gamma; left and interval rows; covariates; the exponential rate with a Weibull | `-log S` at entry bends the wrong way |
| Intervals, exponential rate, `b` very negative | an interval whose ends have the same number of gaps closes, and bounds on each end lose too much. It should be bounded as a failure with a known factor, its width |
| `theta` held, `p` running off | a proof that no effect is better at every `p`; the fit warns instead |

**Fits that pass every check and are not the maximum.** Two peaks in `b`, 0.23 apart:
`test_a_fit_leaves_a_lower_peak`. A flat stretch with no maximum: `theta` = 60, longer than any gap; the
search stops at `p` = 8, 2.9e-7 below no effect.

## 6. For the reader

Lemma 1 for a pair with `S_1 >= 0`; the rounding (`Nodes.loose`, `slack`); `_to_infinity`, `D = 0`;
`rises_to_infinity` between `t` and 1; `without_intervals`; `past`, `before` and `last_strip` in `_late_entry_proof.py`.

What the code found by itself while it was written: a Gamma's shape used as the slope of `z` at new
nodes (it gave false better fits, no false proof), and the known term counted twice at `b` to infinity
(too high a ceiling).
