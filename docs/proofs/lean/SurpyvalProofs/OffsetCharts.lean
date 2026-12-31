import SurpyvalProofs.OffsetCount

/-!
# The two charts of the offsets

The charts in which the peaks of a Weibull with an offset are counted (`docs/proofs/offsets_mixtures.rst`, "The peaks on the data in hand"), as definitions. Ages are measured from the first known failure `x1`:
`d = t - x1`.

* *far*, `s = 1 / (x1 - offset)`, from `0` on: `z = a + b y` with `y = log (1 + s d) / s`, which is `d` at `s = 0`, the Gumbel;
* *near*, `q = -log (x1 - offset)`: `z = a + b y` with `y = log (d + e^(-q))`.

In each `e ^ z` is the hazard summed up to the age, and `0` at an age that the offset has passed.
-/

open Real Set Filter Topology

namespace Surpyval

/-- `y` of the far chart, for the time `d` from the first known failure. -/
noncomputable def farAge (s d : ℝ) : ℝ := if s = 0 then d else log (1 + s * d) / s

/-- The hazard summed up to the age `t` in the far chart. -/
noncomputable def farCum (x1 s a b t : ℝ) : ℝ := if 0 < 1 + s * (t - x1) then exp (a + b * farAge s (t - x1)) else 0

/-- The log hazard at the age `t` in the far chart. -/
noncomputable def farHaz (x1 s a b t : ℝ) : ℝ := a + log b + b * farAge s (t - x1) - log (1 + s * (t - x1))

/-- The log-likelihood in the far chart, on rows without the end of a window. -/
noncomputable def farLogLik (rows : List OffsetRow) (x1 s a b : ℝ) : ℝ :=
  (rows.map fun row => row.value (farHaz x1 s a b) (since (farCum x1 s a b) row.l)).sum

/-- `y` of the near chart. -/
noncomputable def nearAge (q d : ℝ) : ℝ := log (d + exp (-q))

/-- The hazard summed up to the age `t` in the near chart. -/
noncomputable def nearCum (x1 q a b t : ℝ) : ℝ := if 0 < t - x1 + exp (-q) then exp (a + b * nearAge q (t - x1)) else 0

/-- The log hazard at the age `t` in the near chart. -/
noncomputable def nearHaz (x1 q a b t : ℝ) : ℝ := a + log b + b * nearAge q (t - x1) - nearAge q (t - x1)

/-- The log-likelihood in the near chart, on rows without the end of a window. -/
noncomputable def nearLogLik (rows : List OffsetRow) (x1 q a b : ℝ) : ℝ :=
  (rows.map fun row => row.value (nearHaz x1 q a b) (since (nearCum x1 q a b) row.l)).sum

end Surpyval
