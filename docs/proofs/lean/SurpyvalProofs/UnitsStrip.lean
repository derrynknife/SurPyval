import SurpyvalProofs.Ceiling
import SurpyvalProofs.Stretch
import SurpyvalProofs.ThreePeaks

/-!
# One strip of shapes for the 200 units

`units_strip`: what has to be checked of a strip of shapes, a handful of inequalities between numbers, so
that no Weibull with a shape in it is more likely than a number on the 200 units of `ThreePeaks.lean`. It is
Theorem 10a with 10b of `docs/proofs/counting_peaks.rst` for these rows. `BestOf200.lean` checks them.
-/

open Real Set Filter Topology

set_option linter.unusedVariables false

namespace Surpyval

/-! ## The log of the chance to fail in a stretch, and two derivatives -/

noncomputable def cutLog (z : ℝ) : ℝ := log (1 - exp (-z))
noncomputable def cutOne (z : ℝ) : ℝ := exp (-z) / (1 - exp (-z))
noncomputable def cutTwo (z : ℝ) : ℝ := exp (-z) / (1 - exp (-z)) ^ 2

lemma cut_pos {z : ℝ} (hz : 0 < z) : 0 < 1 - exp (-z) := by
  have : exp (-z) < 1 := by rw [exp_lt_one_iff]; linarith
  linarith

lemma hasDeriv_cut {z : ℝ} (hz : 0 < z) :
    HasDerivAt cutLog (cutOne z) z ∧ HasDerivAt cutOne (-cutTwo z) z := by
  have h0 := cut_pos hz
  have h1 : HasDerivAt (fun z => exp (-z)) (-exp (-z)) z := by
    simpa using (hasDerivAt_neg z).exp
  have h2 : HasDerivAt (fun z => 1 - exp (-z)) (exp (-z)) z := by simpa using h1.const_sub 1
  constructor
  · exact h2.log h0.ne'
  · refine (h1.div h2 h0.ne').congr_deriv ?_
    unfold cutTwo; field_simp; ring

/-- `z ^ 2 * cutTwo z`, as a function of `z`: it falls. -/
noncomputable def bend (w : ℝ) : ℝ := w ^ 2 * exp (-w) / (1 - exp (-w)) ^ 2

lemma bend_eq {w : ℝ} (hw : 0 < w) : bend w = cschPart w := by
  have hs := sinh_half_pos hw
  have h0 := cut_pos hw
  have e1 : exp (-w) = exp (-(w / 2)) * exp (-(w / 2)) := by rw [← exp_add]; ring_nf
  have e2 : exp (w / 2) * exp (-(w / 2)) = 1 := by rw [← exp_add]; simp
  have e3 : 1 - exp (-w) = 2 * sinh (w / 2) * exp (-(w / 2)) := by
    rw [sinh_eq, e1]; linear_combination -e2
  unfold bend cschPart
  rw [e3, e1]
  have := (exp_pos (-(w / 2))).ne'
  field_simp

lemma bend_anti {v w : ℝ} (hv : 0 < v) (h : v ≤ w) : bend w ≤ bend v := by
  rcases h.eq_or_lt with rfl | h
  · exact le_rfl
  · rw [bend_eq hv, bend_eq (hv.trans h)]; exact (cschPart_lt hv h).le

/-! ## The log-likelihood of the 200 units, by the cumulative hazards -/

/-- `zₓ` is the cumulative hazard at the age `x`. -/
noncomputable def units0 (z2 z5 z10 z30 z150 z250 z600 : ℝ) : ℝ :=
  -84 * z5 - 30 * z10 + 102 * z2 + 2 * cutLog z5 + 24 * cutLog z10 - 20 * cutLog z30 + 60 *
    cutLog z150 - 78 * cutLog z600 + 19 * cutLog (z250 - z5)

/-- Its slope as the hazards move at the rates `d`. -/
noncomputable def units1 (z2 z5 z10 z30 z150 z250 z600 d2 d5 d10 d30 d150 d250 d600 : ℝ) : ℝ :=
  -84 * d5 - 30 * d10 + 102 * d2 + 2 * (cutOne z5 * d5) + 24 * (cutOne z10 * d10) - 20 *
    (cutOne z30 * d30) + 60 * (cutOne z150 * d150) - 78 * (cutOne z600 * d600) + 19 * (cutOne
    (z250 - z5) * (d250 - d5))

/-- How `units1` moves, if the hazards move at the rates `c` and the `d` at the rates `e`. -/
noncomputable def units2 (z2 z5 z10 z30 z150 z250 z600 c2 c5 c10 c30 c150 c250 c600 d2 d5 d10 d30 d150 d250 d600 e2 e5 e10 e30 e150 e250 e600 : ℝ) : ℝ :=
  -84 * e5 - 30 * e10 + 102 * e2 + 2 * (cutOne z5 * e5 - cutTwo z5 * c5 * d5) + 24 * (cutOne
    z10 * e10 - cutTwo z10 * c10 * d10) - 20 * (cutOne z30 * e30 - cutTwo z30 * c30 * d30) + 60
    * (cutOne z150 * e150 - cutTwo z150 * c150 * d150) - 78 * (cutOne z600 * e600 - cutTwo z600
    * c600 * d600) + 19 * (cutOne (z250 - z5) * (e250 - e5) - cutTwo (z250 - z5) * (c250 - c5) *
    (d250 - d5))

lemma rateLik_units0 {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) : rateLik units200 b lam =
    units0 (2 ^ b * lam) (5 ^ b * lam) (10 ^ b * lam) (30 ^ b * lam) (150 ^ b * lam) (250 ^ b * lam)
      (600 ^ b * lam) := by
  have h : (5:ℝ) ^ b * lam < 250 ^ b * lam := by
    have := rpow_lt_rpow (show (0:ℝ) ≤ 5 by norm_num) (show (5:ℝ) < 250 by norm_num) hb
    gcongr
  have e : log (exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam))) =
      -(5 ^ b * lam) + cutLog (250 ^ b * lam - 5 ^ b * lam) := by
    have h1 : exp (-(5 ^ b * lam)) - exp (-(250 ^ b * lam)) =
        exp (-(5 ^ b * lam)) * (1 - exp (-(250 ^ b * lam - 5 ^ b * lam))) := by
      rw [mul_sub, mul_one, ← exp_add]; congr 2; ring
    rw [h1, log_mul (exp_ne_zero _) (cut_pos (sub_pos.mpr h)).ne', log_exp, cutLog]
  rw [rateLik_units200 hb hl]
  simp only [eight, e, units0, cutLog]; ring

section Derivatives

variable {t : ℝ} {z2 z5 z10 z30 z150 z250 z600 d2 d5 d10 d30 d150 d250 d600 : ℝ → ℝ} {c2 c5 c10 c30 c150 c250 c600 e2 e5 e10 e30 e150 e250 e600 : ℝ}

lemma hasDeriv_cutLog {z : ℝ → ℝ} {c : ℝ} (h : HasDerivAt z c t) (hz : 0 < z t) :
    HasDerivAt (fun t => cutLog (z t)) (cutOne (z t) * c) t := (hasDeriv_cut hz).1.comp t h

lemma hasDeriv_cutOne {z d : ℝ → ℝ} {c e : ℝ} (h : HasDerivAt z c t) (h' : HasDerivAt d e t)
    (hz : 0 < z t) : HasDerivAt (fun t => cutOne (z t) * d t)
      (cutOne (z t) * e - cutTwo (z t) * c * d t) t := by
  have h1 : HasDerivAt (fun t => cutOne (z t)) (-cutTwo (z t) * c) t := (hasDeriv_cut hz).2.comp t h
  exact (h1.mul h').congr_deriv (by ring)

lemma hasDeriv_units0
    (h2 : HasDerivAt z2 (c2) t)
    (h5 : HasDerivAt z5 (c5) t)
    (h10 : HasDerivAt z10 (c10) t)
    (h30 : HasDerivAt z30 (c30) t)
    (h150 : HasDerivAt z150 (c150) t)
    (h250 : HasDerivAt z250 (c250) t)
    (h600 : HasDerivAt z600 (c600) t)
    (p5 : 0 < z5 t) (p10 : 0 < z10 t) (p30 : 0 < z30 t) (p150 : 0 < z150 t) (p600 : 0 < z600 t)
    (pw : 0 < z250 t - z5 t) :
    HasDerivAt (fun t => units0 (z2 t) (z5 t) (z10 t) (z30 t) (z150 t) (z250 t) (z600 t))
      (units1 (z2 t) (z5 t) (z10 t) (z30 t) (z150 t) (z250 t) (z600 t) c2 c5 c10 c30 c150 c250 c600) t := by
  have h := ((((((((h5.const_mul (-84)).sub (h10.const_mul 30)).add (h2.const_mul 102)).add
    ((hasDeriv_cutLog h5 p5).const_mul 2)).add ((hasDeriv_cutLog h10 p10).const_mul 24)).sub
    ((hasDeriv_cutLog h30 p30).const_mul 20)).add ((hasDeriv_cutLog h150 p150).const_mul 60)).sub
    ((hasDeriv_cutLog h600 p600).const_mul 78)).add
    ((hasDeriv_cutLog (h250.sub h5) pw).const_mul 19)
  exact h

lemma hasDeriv_units1
    (h2 : HasDerivAt z2 (c2) t)
    (h5 : HasDerivAt z5 (c5) t)
    (h10 : HasDerivAt z10 (c10) t)
    (h30 : HasDerivAt z30 (c30) t)
    (h150 : HasDerivAt z150 (c150) t)
    (h250 : HasDerivAt z250 (c250) t)
    (h600 : HasDerivAt z600 (c600) t)
    (k2 : HasDerivAt d2 (e2) t)
    (k5 : HasDerivAt d5 (e5) t)
    (k10 : HasDerivAt d10 (e10) t)
    (k30 : HasDerivAt d30 (e30) t)
    (k150 : HasDerivAt d150 (e150) t)
    (k250 : HasDerivAt d250 (e250) t)
    (k600 : HasDerivAt d600 (e600) t)
    (p5 : 0 < z5 t) (p10 : 0 < z10 t) (p30 : 0 < z30 t) (p150 : 0 < z150 t) (p600 : 0 < z600 t)
    (pw : 0 < z250 t - z5 t) :
    HasDerivAt (fun t => units1 (z2 t) (z5 t) (z10 t) (z30 t) (z150 t) (z250 t) (z600 t)
        (d2 t) (d5 t) (d10 t) (d30 t) (d150 t) (d250 t) (d600 t))
      (units2 (z2 t) (z5 t) (z10 t) (z30 t) (z150 t) (z250 t) (z600 t) c2 c5 c10 c30 c150 c250 c600
        (d2 t) (d5 t) (d10 t) (d30 t) (d150 t) (d250 t) (d600 t) e2 e5 e10 e30 e150 e250 e600) t := by
  have h := ((((((((k5.const_mul (-84)).sub (k10.const_mul 30)).add (k2.const_mul 102)).add
    ((hasDeriv_cutOne h5 k5 p5).const_mul 2)).add ((hasDeriv_cutOne h10 k10 p10).const_mul 24)).sub
    ((hasDeriv_cutOne h30 k30 p30).const_mul 20)).add
    ((hasDeriv_cutOne h150 k150 p150).const_mul 60)).sub
    ((hasDeriv_cutOne h600 k600 p600).const_mul 78)).add
    ((hasDeriv_cutOne (h250.sub h5) (k250.sub k5) pw).const_mul 19)
  exact h

end Derivatives

/-! ## The strip -/

/-- The cumulative hazard at the age `exp y` on the line on which the log of the rate is `p * b + c`. -/
noncomputable def onStrip (p c y b : ℝ) : ℝ := exp ((p + y) * b + c)

lemma onStrip_pos (p c y b : ℝ) : 0 < onStrip p c y b := exp_pos _

lemma hasDeriv_onStrip (p c y b : ℝ) :
    HasDerivAt (onStrip p c y) ((p + y) * onStrip p c y b) b := by
  have h : HasDerivAt (fun b : ℝ => (p + y) * b + c) (p + y) b := by
    simpa using ((hasDerivAt_id b).const_mul (p + y)).add_const c
  exact h.exp.congr_deriv (by unfold onStrip; ring)

lemma power_onStrip {x : ℝ} (hx : 0 < x) (p c b : ℝ) :
    x ^ b * exp (p * b + c) = onStrip p c (log x) b := by
  rw [rpow_def_of_pos hx, ← exp_add, onStrip]; congr 1; ring

lemma onStrip_lt {p c x y b : ℝ} (hb : 0 < b) (h : x < y) : onStrip p c x b < onStrip p c y b := by
  unfold onStrip; rw [exp_lt_exp]; nlinarith

/-- The value on the line, its slope, how that changes, the slope in the log of the rate, and how that
changes. -/
noncomputable def lineValue (p c b : ℝ) : ℝ :=
  units0 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
noncomputable def lineSlope (p c b : ℝ) : ℝ :=
  units1 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) *
    onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b) ((p + log 150) * onStrip p c
    (log 150) b) ((p + log 250) * onStrip p c (log 250) b) ((p + log 600) * onStrip p c (log 600) b)
noncomputable def lineBend (p c b : ℝ) : ℝ :=
  units2 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) *
    onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b) ((p + log 150) * onStrip p c
    (log 150) b) ((p + log 250) * onStrip p c (log 250) b) ((p + log 600) * onStrip p c (log 600) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) *
    onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b) ((p + log 150) * onStrip p c
    (log 150) b) ((p + log 250) * onStrip p c (log 250) b) ((p + log 600) * onStrip p c (log 600) b)
    ((p + log 2) ^ 2 * onStrip p c (log 2) b) ((p + log 5) ^ 2 * onStrip p c (log 5) b) ((p + log
    10) ^ 2 * onStrip p c (log 10) b) ((p + log 30) ^ 2 * onStrip p c (log 30) b) ((p + log 150) ^ 2
    * onStrip p c (log 150) b) ((p + log 250) ^ 2 * onStrip p c (log 250) b) ((p + log 600) ^ 2 *
    onStrip p c (log 600) b)
noncomputable def rateSlopeOn (p c b : ℝ) : ℝ :=
  units1 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
noncomputable def rateSlopeMoves (p c b : ℝ) : ℝ :=
  units2 (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) *
    onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b) ((p + log 150) * onStrip p c
    (log 150) b) ((p + log 250) * onStrip p c (log 250) b) ((p + log 600) * onStrip p c (log 600) b)
    (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log 30)
    b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
    ((p + log 2) * onStrip p c (log 2) b) ((p + log 5) * onStrip p c (log 5) b) ((p + log 10) *
    onStrip p c (log 10) b) ((p + log 30) * onStrip p c (log 30) b) ((p + log 150) * onStrip p c
    (log 150) b) ((p + log 250) * onStrip p c (log 250) b) ((p + log 600) * onStrip p c (log 600) b)

/-- **One strip.** The shapes from `m - h` to `m + h`, the line of the rates, and numbers of which the
inequalities hold. Then no Weibull with a shape in the strip is more likely than
`w + d * h + K * h ^ 2 / 2 + (s + k * h) ^ 2 * (1 + f) ^ 2 / (2 * M)`. -/
theorem units_strip {p c m h f w d K s k M a₅ b₅ b₁₀ a₃₀ b₁₅₀ b₂₅₀ a₆₀₀ v : ℝ}
    (hm : 0 < m - h) (hf : 0 < f) (hf1 : f < 1) (hM : 0 < M) (hK : 0 ≤ K) (ha₅ : 0 < a₅) (ha₃₀ : 0 < a₃₀)
    (ha₆₀₀ : 0 < a₆₀₀)
    (hw : lineValue p c m ≤ w) (hd : lineSlope p c m ∈ Icc (-d) d)
    (hbend : ∀ b ∈ Icc (m - h) (m + h), lineBend p c b ≤ K)
    (hs : rateSlopeOn p c m ∈ Icc (-s) s)
    (hk : ∀ b ∈ Icc (m - h) (m + h), rateSlopeMoves p c b ∈ Icc (-k) k)
    (h₅ : ∀ b ∈ Icc (m - h) (m + h), onStrip p c (log 5) b ∈ Icc a₅ b₅)
    (h₁₀ : ∀ b ∈ Icc (m - h) (m + h), onStrip p c (log 10) b ≤ b₁₀)
    (h₃₀ : ∀ b ∈ Icc (m - h) (m + h), a₃₀ ≤ onStrip p c (log 30) b)
    (h₁₅₀ : ∀ b ∈ Icc (m - h) (m + h), onStrip p c (log 150) b ≤ b₁₅₀)
    (h₂₅₀ : ∀ b ∈ Icc (m - h) (m + h), onStrip p c (log 250) b ≤ b₂₅₀)
    (h₆₀₀ : ∀ b ∈ Icc (m - h) (m + h), a₆₀₀ ≤ onStrip p c (log 600) b)
    (hsum : M ≤ 2 * bend ((1 + f) * b₅) + 24 * bend ((1 + f) * b₁₀) - 20 * bend ((1 - f) * a₃₀) +
      60 * bend ((1 + f) * b₁₅₀) - 78 * bend ((1 - f) * a₆₀₀) + 19 * bend ((1 + f) * (b₂₅₀ - a₅)))
    (hsf : (s + k * h) * (1 + f) ^ 2 ≤ f * M)
    (hv : w + d * h + K * h ^ 2 / 2 + (s + k * h) ^ 2 * (1 + f) ^ 2 / (2 * M) ≤ v) :
    ∀ b ∈ Icc (m - h) (m + h), ∀ lam, 0 < lam → rateLik units200 b lam ≤ v := by
  have hlog : ∀ x y : ℝ, 0 < x → x < y → log x < log y := fun x y hx hxy => log_lt_log hx hxy
  have gap : ∀ b, 0 < b → 0 < onStrip p c (log 250) b - onStrip p c (log 5) b := fun b hb =>
    sub_pos.mpr (onStrip_lt hb (hlog _ _ (by norm_num) (by norm_num)))
  have move : ∀ y b, HasDerivAt (fun b => (p + y) * onStrip p c y b) ((p + y) ^ 2 * onStrip p c y b) b :=
    fun y b => ((hasDeriv_onStrip p c y b).const_mul (p + y)).congr_deriv (by ring)
  have pos : ∀ y b, 0 < onStrip p c y b := fun y b => onStrip_pos p c y b
  have hS := fun (b : ℝ) => hasDeriv_onStrip p c (b := b)
  -- the line
  have onLine : ∀ b ∈ Icc (m - h) (m + h), rateLik units200 b (exp (p * b + c)) = lineValue p c b := by
    intro b hb
    rw [rateLik_units0 (hm.trans_le hb.1) (exp_pos _)]
    simp only [power_onStrip (show (0:ℝ) < 2 by norm_num), power_onStrip (show (0:ℝ) < 5 by norm_num),
      power_onStrip (show (0:ℝ) < 10 by norm_num), power_onStrip (show (0:ℝ) < 30 by norm_num),
      power_onStrip (show (0:ℝ) < 150 by norm_num), power_onStrip (show (0:ℝ) < 250 by norm_num),
      power_onStrip (show (0:ℝ) < 600 by norm_num), lineValue]
  have h1 : ∀ b ∈ Icc (m - h) (m + h), HasDerivAt (lineValue p c) (lineSlope p c b) b := fun b hb =>
    hasDeriv_units0 (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (pos _ b) (pos _ b)
      (pos _ b) (pos _ b) (pos _ b) (gap b (hm.trans_le hb.1))
  have h2 : ∀ b ∈ Icc (m - h) (m + h), HasDerivAt (lineSlope p c) (lineBend p c b) b := fun b hb =>
    hasDeriv_units1 (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (move _ b) (move _ b)
      (move _ b) (move _ b) (move _ b) (move _ b) (move _ b) (pos _ b) (pos _ b) (pos _ b) (pos _ b)
      (pos _ b) (gap b (hm.trans_le hb.1))
  have h3 : ∀ b ∈ Icc (m - h) (m + h), HasDerivAt (rateSlopeOn p c) (rateSlopeMoves p c b) b :=
    fun b hb => hasDeriv_units1 (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _)
      (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (hS b _) (pos _ b) (pos _ b) (pos _ b) (pos _ b)
      (pos _ b) (gap b (hm.trans_le hb.1))
  have hW : ∀ b ∈ Icc (m - h) (m + h), rateLik units200 b (exp (p * b + c)) ≤ w + d * h + K * h ^ 2 / 2 := by
    intro b hb
    have hh : 0 ≤ h := by linarith [hb.1, hb.2]
    have h4 := line_ceiling h1 h2 hbend hb
    rw [max_eq_left hK] at h4
    have h5 := mul_le_mul_of_nonneg_right (abs_le.mpr hd) hh
    rw [onLine b hb]; linarith
  have hslope : ∀ b ∈ Icc (m - h) (m + h), |rateSlopeOn p c b| ≤ s + k * h := by
    intro b hb
    have hh : 0 ≤ h := by linarith [hb.1, hb.2]
    have hmm : m ∈ Icc (m - h) (m + h) := ⟨by linarith, by linarith⟩
    have h4 := (convex_Icc (m - h) (m + h)).norm_image_sub_le_of_norm_hasDerivWithin_le
      (fun x hx => (h3 x hx).hasDerivWithinAt) (fun x hx => abs_le.mpr (hk x hx)) hmm hb
    rw [norm_eq_abs, norm_eq_abs] at h4
    have hk0 : 0 ≤ k := (abs_nonneg _).trans (abs_le.mpr (hk m hmm))
    have h5 : |b - m| ≤ h := abs_le.mpr ⟨by linarith [hb.1], by linarith [hb.2]⟩
    have h6 := mul_le_mul_of_nonneg_left h5 hk0
    have h7 := abs_sub_abs_le_abs_sub (rateSlopeOn p c b) (rateSlopeOn p c m)
    linarith [abs_le.mpr hs]
  have hμ : 0 < M / (1 + f) ^ 2 := by positivity
  have key := strip_ceiling (L := rateLik units200) (line := fun b => exp (p * b + c))
    (I := Icc (m - h) (m + h)) (f := f) (s := s + k * h) (μ := M / (1 + f) ^ 2)
    (fun b hb => sample_concave_rate units200_legal (hm.trans_le hb.1)) (fun b _ => exp_pos _) hW hf hf1 hμ
    (by rw [← mul_div_assoc, le_div_iff₀ (by positivity)]; exact hsf) ?_
  · intro b hb lam hlam
    refine (key b hb lam hlam).trans (le_trans (le_of_eq ?_) hv)
    field_simp
  -- what a better rate adds
  intro b hb
  have hb0 := hm.trans_le hb.1
  have mul_d : ∀ y x : ℝ, HasDerivAt (fun x : ℝ => x * onStrip p c y b) (onStrip p c y b) x := fun y x => by
    simpa using (hasDerivAt_id x).mul_const (onStrip p c y b)
  have cst : ∀ y x : ℝ, HasDerivAt (fun _ : ℝ => onStrip p c y b) 0 x := fun y x => hasDerivAt_const x _
  have xpos : ∀ x ∈ Icc (1 - f) (1 + f), 0 < x := fun x hx => by linarith [hx.1]
  have mpos : ∀ x ∈ Icc (1 - f) (1 + f), ∀ y, 0 < x * onStrip p c y b := fun x hx y =>
    mul_pos (xpos x hx) (pos y b)
  have gpos : ∀ x ∈ Icc (1 - f) (1 + f),
      0 < x * onStrip p c (log 250) b - x * onStrip p c (log 5) b := fun x hx => by
    rw [← mul_sub]; exact mul_pos (xpos x hx) (gap b hb0)
  refine ⟨fun x => units1 (x * onStrip p c (log 2) b) (x * onStrip p c (log 5) b) (x * onStrip p c (log 10) b) (x *
        onStrip p c (log 30) b) (x * onStrip p c (log 150) b) (x * onStrip p c (log 250) b) (x *
        onStrip p c (log 600) b)
        (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log
        30) b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b),
    fun x => units2 (x * onStrip p c (log 2) b) (x * onStrip p c (log 5) b) (x * onStrip p c (log 10) b) (x *
        onStrip p c (log 30) b) (x * onStrip p c (log 150) b) (x * onStrip p c (log 250) b) (x *
        onStrip p c (log 600) b)
        (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log
        30) b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b)
        (onStrip p c (log 2) b) (onStrip p c (log 5) b) (onStrip p c (log 10) b) (onStrip p c (log
        30) b) (onStrip p c (log 150) b) (onStrip p c (log 250) b) (onStrip p c (log 600) b) 0 0 0 0 0 0 0, ?_, ?_, ?_, ?_⟩
  · intro x hx
    have h4 := hasDeriv_units0 (mul_d (log 2) x) (mul_d (log 5) x) (mul_d (log 10) x) (mul_d (log 30) x)
      (mul_d (log 150) x) (mul_d (log 250) x) (mul_d (log 600) x) (mpos x hx _) (mpos x hx _)
      (mpos x hx _) (mpos x hx _) (mpos x hx _) (gpos x hx)
    refine h4.congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds (xpos x hx)] with y hy
    rw [rateLik_units0 hb0 (mul_pos hy (exp_pos _))]
    have e : ∀ a : ℝ, 0 < a → a ^ b * (y * exp (p * b + c)) = y * onStrip p c (log a) b := fun a ha => by
      rw [← power_onStrip ha]; ring
    rw [e 2 (by norm_num), e 5 (by norm_num), e 10 (by norm_num), e 30 (by norm_num),
      e 150 (by norm_num), e 250 (by norm_num), e 600 (by norm_num)]
  · intro x hx
    exact hasDeriv_units1 (mul_d (log 2) x) (mul_d (log 5) x) (mul_d (log 10) x) (mul_d (log 30) x)
      (mul_d (log 150) x) (mul_d (log 250) x) (mul_d (log 600) x) (cst _ x) (cst _ x) (cst _ x) (cst _ x)
      (cst _ x) (cst _ x) (cst _ x) (mpos x hx _) (mpos x hx _) (mpos x hx _) (mpos x hx _) (mpos x hx _)
      (gpos x hx)
  · intro x hx
    have hx0 := xpos x hx
    have e : ∀ z : ℝ, cutTwo (x * z) * z * z = bend (x * z) / x ^ 2 := fun z => by
      unfold cutTwo bend; field_simp
    have low : ∀ {z z' : ℝ}, 0 < z → z ≤ z' → bend ((1 + f) * z') ≤ bend (x * z) := fun hz hz' =>
      bend_anti (mul_pos hx0 hz) (mul_le_mul hx.2 hz' hz.le (by linarith))
    have high : ∀ {z z' : ℝ}, 0 < z' → z' ≤ z → bend (x * z) ≤ bend ((1 - f) * z') := fun hz' hz =>
      bend_anti (mul_pos (by linarith) hz') (mul_le_mul hx.1 hz hz'.le hx0.le)
    have g5 := low (pos (log 5) b) (h₅ b hb).2
    have g10 := low (pos (log 10) b) (h₁₀ b hb)
    have g30 := high ha₃₀ (h₃₀ b hb)
    have g150 := low (pos (log 150) b) (h₁₅₀ b hb)
    have g600 := high ha₆₀₀ (h₆₀₀ b hb)
    have g250 := low (gap b hb0) (show onStrip p c (log 250) b - onStrip p c (log 5) b ≤ b₂₅₀ - a₅ by
      linarith [h₂₅₀ b hb, (h₅ b hb).1])
    have e250 := e (onStrip p c (log 250) b - onStrip p c (log 5) b)
    rw [mul_sub x (onStrip p c (log 250) b) (onStrip p c (log 5) b)] at e250 g250
    simp only [units2, e, e250, mul_zero, sub_zero, zero_sub]
    have k1 : M / (1 + f) ^ 2 ≤ M / x ^ 2 := by
      gcongr; exact hx.2
    have k2 : M / x ^ 2 ≤ (2 * bend (x * onStrip p c (log 5) b) + 24 * bend (x * onStrip p c (log 10) b) -
        20 * bend (x * onStrip p c (log 30) b) + 60 * bend (x * onStrip p c (log 150) b) -
        78 * bend (x * onStrip p c (log 600) b) +
        19 * bend (x * onStrip p c (log 250) b - x * onStrip p c (log 5) b)) / x ^ 2 := by
      gcongr; linarith
    refine le_trans (le_of_eq ?_) (neg_le_neg (k1.trans k2))
    ring
  · have h4 := hslope b hb
    unfold rateSlopeOn at h4
    simpa only [one_mul] using h4

end Surpyval

#print axioms Surpyval.units_strip
