import Mathlib

/-!
# The numbers of Halley's step in the log of the shape

For "Good proposals" of `docs/proofs/weibull_direct_late.rst`. With `x = b F`, `y = b² F'`, `z = b³ F''` and `β = b k`, `halleyLog x y z` is the step that `_factor` of `fitters/direct_shape.py` takes in the log of `b`: Halley's for
`h = log (1 + b F)`. `halley_log_close`: it brings the tangent of `F` to at most 0.364 of what it was, if `|x| ≤ 1/2` and `β |x| ≤ y / 4`.
-/

open Real

namespace Surpyval.LateHalley

/-- The log beside a fraction. -/
lemma log_fraction {x : ℝ} (h1 : |x| ≤ 1 / 2) : (0 ≤ x → log (1 + x) ≤ 2.14 * x / (2 + 0.93 * x)) ∧ (x ≤ 0 → 2.14 * x / (2 + 0.93 * x) ≤ log (1 + x)) := by
  obtain ⟨a1, a2⟩ := abs_le.mp h1
  set ψ : ℝ → ℝ := fun x => 2.14 * x / (2 + 0.93 * x) - log (1 + x) with hψ
  have d : ∀ x ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), HasDerivAt ψ ((0.28 + 0.56 * x - 0.8649 * x ^ 2) / ((2 + 0.93 * x) ^ 2 * (1 + x))) x := fun x hx => by
    have p1 : 0 < 2 + 0.93 * x := by linarith [hx.1]
    have p2 : 0 < 1 + x := by linarith [hx.1]
    have d1 : HasDerivAt (fun x : ℝ => 2.14 * x) 2.14 x := by simpa using (hasDerivAt_id x).const_mul (2.14 : ℝ)
    have d2 : HasDerivAt (fun x : ℝ => 2 + 0.93 * x) 0.93 x := by simpa using ((hasDerivAt_id x).const_mul (0.93 : ℝ)).const_add 2
    have d3 : HasDerivAt (fun x : ℝ => log (1 + x)) (1 / (1 + x)) x := by simpa using ((hasDerivAt_id x).const_add 1).log p2.ne'
    refine ((d1.div d2 p1.ne').sub d3).congr_deriv ?_
    field_simp; ring
  have p : ∀ x ∈ Set.Icc (-1 / 2 : ℝ) (1 / 2), 0 < (2 + 0.93 * x) ^ 2 * (1 + x) := fun x hx => mul_pos (pow_pos (by linarith [hx.1]) 2) (by linarith [hx.1])
  have z : ψ 0 = 0 := by simp [hψ]
  have up : MonotoneOn ψ (Set.Icc (-1 / 4 : ℝ) (1 / 2)) := monotoneOn_of_deriv_nonneg (convex_Icc _ _)
    (fun x hx => (d x ⟨by linarith [hx.1], hx.2⟩).continuousAt.continuousWithinAt)
    (fun x hx => (d x ⟨by linarith [(interior_subset hx).1], (interior_subset hx).2⟩).differentiableAt.differentiableWithinAt) fun x hx => by
      have hx := interior_subset hx
      rw [(d x ⟨by linarith [hx.1], hx.2⟩).deriv]
      exact div_nonneg (by nlinarith [hx.1, hx.2]) (p x ⟨by linarith [hx.1], hx.2⟩).le
  have half : ψ (-1 / 2) ≤ 0 := by
    simp only [hψ]
    have : log (1 + -1 / 2) = -log 2 := by rw [show (1 + -1 / 2 : ℝ) = 2⁻¹ by norm_num, log_inv]
    rw [this]; norm_num; linarith [log_two_lt_d9]
  constructor
  · intro hx
    have := up ⟨by norm_num, by norm_num⟩ ⟨by linarith, a2⟩ hx
    rw [z] at this; simp only [hψ] at this; linarith
  · intro hx
    suffices ψ x ≤ 0 by simp only [hψ] at this; linarith
    rcases le_total (-1 / 4) x with h | h
    · have := up ⟨h, a2⟩ ⟨by norm_num, by norm_num⟩ hx
      rwa [z] at this
    · -- down, then up
      by_cases hc : 0.28 + 0.56 * x - 0.8649 * x ^ 2 ≤ 0
      · have down : AntitoneOn ψ (Set.Icc (-1 / 2) x) := antitoneOn_of_deriv_nonpos (convex_Icc _ _)
          (fun y hy => (d y ⟨hy.1, by linarith [hy.2]⟩).continuousAt.continuousWithinAt)
          (fun y hy => (d y ⟨(interior_subset hy).1, by linarith [(interior_subset hy).2]⟩).differentiableAt.differentiableWithinAt) fun y hy => by
            have hy := interior_subset hy
            rw [(d y ⟨hy.1, by linarith [hy.2]⟩).deriv]
            exact div_nonpos_of_nonpos_of_nonneg (by nlinarith [hy.1, hy.2]) (p y ⟨hy.1, by linarith [hy.2]⟩).le
        exact (down ⟨le_rfl, by linarith⟩ ⟨by linarith, le_rfl⟩ (by linarith)).trans half
      · have up' : MonotoneOn ψ (Set.Icc x 0) := monotoneOn_of_deriv_nonneg (convex_Icc _ _)
          (fun y hy => (d y ⟨by linarith [hy.1], by linarith [hy.2]⟩).continuousAt.continuousWithinAt)
          (fun y hy => (d y ⟨by linarith [(interior_subset hy).1], by linarith [(interior_subset hy).2]⟩).differentiableAt.differentiableWithinAt) fun y hy => by
            have hy := interior_subset hy
            rw [(d y ⟨by linarith [hy.1], by linarith [hy.2]⟩).deriv]
            exact div_nonneg (by nlinarith [hy.1, hy.2]) (p y ⟨by linarith [hy.1], by linarith [hy.2]⟩).le
        have := up' ⟨le_rfl, hx⟩ ⟨hx, le_rfl⟩ hx
        rwa [z] at this

/-- `log (1 + x) (1 + x) / x` is near the middle of `1` and `1 + log (1 + x)`. -/
lemma log_near {x : ℝ} (h0 : x ≠ 0) (h1 : |x| ≤ 1 / 2) :
    2 + log (1 + x) ≤ 2 * (log (1 + x) * (1 + x) / x) ∧ 2 * (log (1 + x) * (1 + x) / x) ≤ 1.07 * (2 + log (1 + x)) := by
  obtain ⟨a1, a2⟩ := abs_le.mp h1
  obtain ⟨u1, u2⟩ := log_fraction h1
  have p1 : 0 < 2 + 0.93 * x := by linarith
  set la := log (1 + x) with hla
  rcases lt_or_gt_of_ne h0 with hx | hx
  · have low : la * (2 + x) ≤ 2 * x := by
      have p : 0 < 1 + x := by linarith
      have := Real.le_log_one_add_of_nonneg (x := -x / (1 + x)) (div_nonneg (by linarith) p.le)
      have e1 : 1 + -x / (1 + x) = (1 + x)⁻¹ := by field_simp; ring
      have e2 : 2 * (-x / (1 + x)) / (-x / (1 + x) + 2) = -(2 * x) / (2 + x) := by
        have : 2 + x ≠ 0 := by linarith
        have : -x / (1 + x) + 2 = (2 + x) / (1 + x) := by field_simp; ring
        rw [this]; field_simp
      rw [e1, log_inv, e2, div_le_iff₀ (by linarith)] at this
      linarith
    have up := u2 hx.le
    rw [div_le_iff₀ p1] at up
    constructor
    · rw [← mul_div_assoc, le_div_iff_of_neg hx]; linarith
    · rw [← mul_div_assoc, div_le_iff_of_neg hx]; linarith
  · have low := Real.le_log_one_add_of_nonneg hx.le
    rw [div_le_iff₀ (by linarith)] at low
    have up := u1 hx.le
    rw [le_div_iff₀ p1] at up
    constructor
    · rw [← mul_div_assoc, le_div_iff₀ hx]; linarith
    · rw [← mul_div_assoc, div_le_iff₀ hx]; linarith

/-- The step of `_factor` in the log of `b`: `product`, `h`, `g`, `slope` and `bend` are the code's. -/
noncomputable def halleyLog (x y z : ℝ) : ℝ :=
  let product := 1 + x
  let h := log product
  let g := (y - 1) / product
  let slope := 1 + g
  let bend := g + (z + 2) / product - g * g
  2 * -h * slope / (2 * slope ^ 2 - h * bend)

set_option maxHeartbeats 400000 in
/-- The step brings the tangent `x + y (b'/b - 1)` of `b F` to at most 0.364 of what it was. -/
theorem halley_log_close {x y z β : ℝ} (hβ : 6 ≤ β) (hx : |x| ≤ 1 / 2) (hy : 0 < y) (hq : β * |x| ≤ y / 4) (hz : |z| ≤ (β - 3) * y) :
    |x + y * (exp (halleyLog x y z) - 1)| ≤ 0.364 * |x| := by
  rcases eq_or_ne x 0 with rfl | h0
  · simp [halleyLog]
  obtain ⟨n1, n2⟩ := log_near h0 hx
  obtain ⟨a1, a2⟩ := abs_le.mp hx
  have ax := abs_nonneg x
  have ap : 0 < |x| := abs_pos.mpr h0
  set H := 1 + x with hH
  have pH : 0 < H := by linarith
  set h := log H with hh
  set m := h * H / x with hm
  set s := (x + y) / H with hs
  have x24 : |x| ≤ y / 24 := by nlinarith
  obtain ⟨b1, b2⟩ := abs_le.mp x24
  have ps : 0 < s := div_pos (by linarith) pH
  have hl : -0.7 ≤ h := by
    have : log 2⁻¹ ≤ h := log_le_log (by norm_num) (by norm_num at *; linarith)
    rw [log_inv] at this; linarith [log_two_lt_d9]
  have pm : 0 < m := by linarith
  have ehm : h = m * x / H := by rw [hm]; field_simp
  set w := (x + 3 * y + z) / H with hw
  set den := s ^ 2 * (2 + h) - h * w with hden
  -- the third slope counts for little
  have hw1 : |h * w| ≤ 0.2745 * m * s ^ 2 := by
    have e : h * w = m * (x * (x + 3 * y + z)) / H ^ 2 := by rw [ehm, hw]; field_simp
    have e2 : 0.2745 * m * s ^ 2 = m * (0.2745 * (x + y) ^ 2) / H ^ 2 := by rw [hs]; field_simp
    rw [e, e2, abs_div, abs_mul, abs_of_pos pm, abs_of_pos (pow_pos pH 2)]
    refine div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_left ?_ pm.le) (pow_pos pH 2).le
    rw [abs_mul]
    have t1 : |x + 3 * y + z| ≤ |x| + β * y := by
      refine (abs_add_le _ _).trans ?_
      have := abs_add_le x (3 * y)
      rw [abs_of_pos (show 0 < 3 * y by linarith)] at this
      linarith
    have t2 : |x| * |x + 3 * y + z| ≤ |x| * |x| + y / 4 * y := by
      have := mul_le_mul_of_nonneg_left t1 ax
      have := mul_le_mul_of_nonneg_right hq hy.le
      nlinarith
    have t3 : |x| * |x| ≤ y / 24 * (y / 24) := mul_le_mul x24 x24 ax (by linarith)
    have t4 : (23 / 24 * y) ^ 2 ≤ (x + y) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
    nlinarith
  obtain ⟨w1, w2⟩ := abs_le.mp hw1
  have ps2 : 0 < s ^ 2 := pow_pos ps 2
  have pms : 0 < m * s ^ 2 := mul_pos pm ps2
  have d1 : 1.594 * (m * s ^ 2) ≤ den := by
    have := mul_le_mul_of_nonneg_left n2 ps2.le
    rw [hden]; nlinarith
  have d2 : den ≤ 2.2745 * (m * s ^ 2) := by
    have := mul_le_mul_of_nonneg_left n1 ps2.le
    rw [hden]; nlinarith
  have pd : 0 < den := by nlinarith
  -- the step is the code's
  have eD : halleyLog x y z = 2 * -h * s / den := by
    have e1 : 1 + (y - 1) / H = s := by
      have : 1 + (y - 1) / H = (H + (y - 1)) / H := by field_simp
      rw [this, hs, hH]; congr 1; ring
    have e2 : (y - 1) / H = s - 1 := by linarith
    have e3 : (z + 2) / H = w - 3 * s + 2 * ((x + 1) / H) := by rw [hw, hs]; field_simp; ring
    have e4 : (x + 1) / H = 1 := by rw [hH, add_comm]; exact div_self pH.ne'
    unfold halleyLog
    simp only
    rw [← hH, ← hh, e1, e2, e3, e4, hden]
    congr 1
    ring
  set D := halleyLog x y z with hD
  set ρ := 2 * m * s * y / H / den with hρ
  have eY : 2 * m * s * y / H = 2 * (m * s ^ 2) * (y / (x + y)) := by
    have : x + y ≠ 0 := by linarith
    rw [hs]; field_simp
  have Y1 : 24 / 25 ≤ y / (x + y) := by rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
  have Y2 : y / (x + y) ≤ 24 / 23 := by rw [div_le_div_iff₀ (by linarith) (by norm_num)]; linarith
  have r1 : 0.691 ≤ ρ := by
    rw [hρ, eY, le_div_iff₀ pd]
    have := mul_le_mul_of_nonneg_left Y1 pms.le
    linarith
  have r2 : ρ ≤ 1.3095 := by
    rw [hρ, eY, div_le_iff₀ pd]
    have := mul_le_mul_of_nonneg_left Y2 pms.le
    linarith
  have yD : y * D = -(ρ * x) := by rw [eD, hρ, ehm]; field_simp
  have aD : y * |D| = ρ * |x| := by
    have := congrArg abs yD
    rwa [abs_mul, abs_of_pos hy, abs_neg, abs_mul, abs_of_nonneg (show 0 ≤ ρ by linarith)] at this
  have D1 : |D| ≤ 0.0546 := by
    have k := mul_le_mul r2 x24 ax (by norm_num)
    have : y * |D| ≤ y * 0.0546 := by rw [aD]; linarith
    exact le_of_mul_le_mul_left this hy
  have second : |exp D - 1 - D| ≤ 3 / 4 * D ^ 2 := by
    have := Real.exp_bound (x := D) (by linarith) (n := 2) (by norm_num)
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty] at this
    norm_num at this
    rw [show exp D - 1 - D = exp D - (1 + D) by ring]
    linarith
  have e : x + y * (exp D - 1) = (1 - ρ) * x + y * (exp D - 1 - D) := by linear_combination yD
  rw [e]
  refine (abs_add_le _ _).trans ?_
  rw [abs_mul, abs_mul, abs_of_pos hy]
  have q1 : |1 - ρ| ≤ 0.3095 := by rw [abs_le]; constructor <;> linarith
  have q2 : y * |exp D - 1 - D| ≤ 0.0535 * |x| + 0.0002 * |x| := by
    have k1 := mul_le_mul_of_nonneg_left second hy.le
    have k2 : y * (3 / 4 * D ^ 2) = 3 / 4 * (ρ * |x|) * |D| := by rw [← sq_abs D, ← aD]; ring
    have k3 : 3 / 4 * (ρ * |x|) * |D| ≤ 3 / 4 * (1.3095 * |x|) * 0.0546 :=
      mul_le_mul (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right r2 ax) (by norm_num)) D1 (abs_nonneg _) (by positivity)
    linarith
  have := mul_le_mul_of_nonneg_right q1 ax
  linarith

end Surpyval.LateHalley

#print axioms Surpyval.LateHalley.halley_log_close
