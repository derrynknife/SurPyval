# Theorem 19 and Lemma 8 of gamma_beta_gompertz.rst in Lean

Read: READY at f6a701834

One peak at most for a Gamma with more running units than failures. The rest of the page has a note of its own.

| Of the page | In one sentence | Data | Lean theorem | File | What is left out |
|---|---|---|---|---|---|
| Lemma 8 | If for every shape and direction there are `α`, `λ` with (i) and (ii), a point without a slope is the best answer, and a strict peak | failures at known ages, one at least, units still running at ages above 0, any weights | `gamma_one_peak_of_tilts`, `gamma_strict_peak_of_tilts` | `GammaBetaGompertzTilts.lean`, `GammaBetaGompertzOnePath.lean` | |
| Theorem 19, part 1 | There are such numbers for shapes up to 2 | none | `tilted_small` | `GammaRunningSmall.lean` | |
| Theorem 19, part 2 | And for shapes from 2 on | none | `tilted_large` | `GammaRunningTilts.lean` | |
| Theorem 19 | One point without a slope at most, and it is the best answer | as Lemma 8 | `gamma_one_peak` (`tilted`) | `GammaRunningTilts.lean` | |

The steps of part 2:

| Step | Lean | File |
|---|---|---|
| `G = y / (e^y - 1)`, its slopes and their bounds | `G2_bounds`, `G1_low`, `lead_left`, `G1_far` | `GammaRunningCurve.lean` |
| `0 ≤ a ≤ 1/2`, and `C ≥ -(G - g)² / 2` | `share_le_half`, `half_square` | `GammaRunningShare.lean` |
| `β` and `k² ψ' - k` between their first terms | `beta_low`, `beta_le_half_add`, `spread_low`, `spread_le_half_add` | `GammaRunningSeries.lean`, `GammaDirectDigamma.lean` |
| `1 ≤ m ≤ k`, `0 ≤ r ≤ G₂ / q`, and the slope of `R_a` | `M_le`, `F_le_M`, `rv_bounds`, `R_slope` | `GammaRunningRest.lean` |
| (R) | `R_enough` | `GammaRunningBound.lean` |
| The identity | `difference` | `GammaRunningTilts.lean` |
| What is shown by slopes | `sign_of_ok`, and the 20 inequalities | `GammaRunningSigns.lean`, `GammaRunningLists.lean` |

**By slopes.** `sign_of_ok` says: if `ok` goes through a tree of steps without a no, a sum of terms `c p^a q^b e^{ip + jq}` is not below 0 for `p, q ≥ 0`. `ok` works with whole numbers and is run by the kernel (`decide +kernel`; the largest has 89 terms and some 80 steps). The trees and the lists were
written by a script; nothing rests on it, as each lemma of `GammaRunningLists.lean` states the inequality in full.

**Tried in numbers before.** The identity at three points, to 7 digits or more, against the integrals; and (ii) with the page's `α` and `λ` at shapes from 0.1 to 10 with `y₀` from -0.01 to -14, near `q = k e^{y₀}`, where it is tightest.

**The page before.** Its proof for shapes above 2 rested on a computation over some million boxes. The page has the new proof now, and says so. A lemma another page could use: `sign_of_ok`.
