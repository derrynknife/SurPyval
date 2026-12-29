import SurpyvalProofs.FrailtyTrapezoid
import SurpyvalProofs.FrailtyNear

/-!
# The step of the trapezoid rule, and what is cut off at its ends

The numbers of Lemmas 4 and 5 of `docs/proofs/frailty.rst`: with `h ≤ min (0.33 / √K) 0.12` the error of the rule
over the whole line, and for a log-concave function what is lost at an end where it has fallen to `exp (-45)`
of its highest value.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyTrapezoid Surpyval.FrailtyNear

namespace Surpyval.FrailtyRule

/-! ## `- log cos d ≤ 0.62 d ^ 2` up to `d = 1` -/

lemma cos_ge {x : ℝ} (hx : 0 ≤ x) : 1 - x ^ 2 / 2 + x ^ 4 / 24 - x ^ 6 / 720 ≤ cos x := by
  have m : x ∈ Icc 0 x := ⟨hx, le_rfl⟩
  have s1 : ∀ t ∈ Icc 0 x, 0 ≤ sin t - (t - t ^ 3 / 6) := fun t ht => by
    refine nonneg_of_deriv (f := fun t => sin t - (t - t ^ 3 / 6)) (f' := fun t => cos t - (1 - t ^ 2 / 2))
      (by simp) (fun t _ => ?_) (fun t _ => by linarith [one_sub_sq_div_two_le_cos (x := t)]) ht
    refine HasDerivAt.hasDerivWithinAt ?_
    refine ((hasDerivAt_sin t).fun_sub ((hasDerivAt_id' t).fun_sub ((hasDerivAt_pow 3 t).div_const 6))).congr_deriv ?_
    push_cast; ring
  have c1 : ∀ t ∈ Icc 0 x, 0 ≤ 1 - t ^ 2 / 2 + t ^ 4 / 24 - cos t := fun t ht => by
    refine nonneg_of_deriv (f := fun t => 1 - t ^ 2 / 2 + t ^ 4 / 24 - cos t)
      (f' := fun t => sin t - (t - t ^ 3 / 6)) (by simp) (fun t _ => ?_) s1 ht
    refine HasDerivAt.hasDerivWithinAt ?_
    refine ((((hasDerivAt_pow 2 t).div_const 2).const_sub 1).fun_add ((hasDerivAt_pow 4 t).div_const 24)
      |>.fun_sub (hasDerivAt_cos t)).congr_deriv ?_
    push_cast; ring
  have s2 : ∀ t ∈ Icc 0 x, 0 ≤ t - t ^ 3 / 6 + t ^ 5 / 120 - sin t := fun t ht => by
    refine nonneg_of_deriv (f := fun t => t - t ^ 3 / 6 + t ^ 5 / 120 - sin t)
      (f' := fun t => 1 - t ^ 2 / 2 + t ^ 4 / 24 - cos t) (by simp) (fun t _ => ?_) c1 ht
    refine HasDerivAt.hasDerivWithinAt ?_
    refine (((hasDerivAt_id' t).fun_sub ((hasDerivAt_pow 3 t).div_const 6)).fun_add
      ((hasDerivAt_pow 5 t).div_const 120) |>.fun_sub (hasDerivAt_sin t)).congr_deriv ?_
    push_cast; ring
  have := nonneg_of_deriv (f := fun t => cos t - (1 - t ^ 2 / 2 + t ^ 4 / 24 - t ^ 6 / 720))
    (f' := fun t => t - t ^ 3 / 6 + t ^ 5 / 120 - sin t) (by simp) (fun t _ => ?_) s2 m
  · linarith
  · refine HasDerivAt.hasDerivWithinAt ?_
    refine ((hasDerivAt_cos t).fun_sub ((((hasDerivAt_pow 2 t).div_const 2).const_sub 1).fun_add
      ((hasDerivAt_pow 4 t).div_const 24) |>.fun_sub ((hasDerivAt_pow 6 t).div_const 720))).congr_deriv ?_
    push_cast; ring

lemma exp_neg_le {x : ℝ} (hx : 0 ≤ x) : exp (-x) ≤ 1 - x + x ^ 2 / 2 - x ^ 3 / 6 + x ^ 4 / 24 := by
  have m : x ∈ Icc 0 x := ⟨hx, le_rfl⟩
  have de (t : ℝ) : HasDerivAt (fun t => exp (-t)) (-exp (-t)) t := by
    simpa using (hasDerivAt_neg t).exp
  have e1 : ∀ t ∈ Icc 0 x, 0 ≤ exp (-t) - (1 - t) := fun t _ => by linarith [add_one_le_exp (-t)]
  have e2 : ∀ t ∈ Icc 0 x, 0 ≤ 1 - t + t ^ 2 / 2 - exp (-t) := fun t ht => by
    refine nonneg_of_deriv (f := fun t => 1 - t + t ^ 2 / 2 - exp (-t)) (f' := fun t => exp (-t) - (1 - t))
      (by simp) (fun t _ => HasDerivAt.hasDerivWithinAt ?_) e1 ht
    refine ((((hasDerivAt_id' t).const_sub 1).fun_add ((hasDerivAt_pow 2 t).div_const 2)).fun_sub (de t)).congr_deriv ?_
    push_cast; ring
  have e3 : ∀ t ∈ Icc 0 x, 0 ≤ exp (-t) - (1 - t + t ^ 2 / 2 - t ^ 3 / 6) := fun t ht => by
    refine nonneg_of_deriv (f := fun t => exp (-t) - (1 - t + t ^ 2 / 2 - t ^ 3 / 6))
      (f' := fun t => 1 - t + t ^ 2 / 2 - exp (-t)) (by simp) (fun t _ => HasDerivAt.hasDerivWithinAt ?_) e2 ht
    refine ((de t).fun_sub ((((hasDerivAt_id' t).const_sub 1).fun_add ((hasDerivAt_pow 2 t).div_const 2)).fun_sub
      ((hasDerivAt_pow 3 t).div_const 6))).congr_deriv ?_
    push_cast; ring
  have := nonneg_of_deriv (f := fun t => 1 - t + t ^ 2 / 2 - t ^ 3 / 6 + t ^ 4 / 24 - exp (-t))
    (f' := fun t => exp (-t) - (1 - t + t ^ 2 / 2 - t ^ 3 / 6)) (by simp)
    (fun t _ => HasDerivAt.hasDerivWithinAt ?_) e3 m
  · linarith
  · refine ((((((hasDerivAt_id' t).const_sub 1).fun_add ((hasDerivAt_pow 2 t).div_const 2)).fun_sub
      ((hasDerivAt_pow 3 t).div_const 6)).fun_add ((hasDerivAt_pow 4 t).div_const 24)).fun_sub (de t)).congr_deriv ?_
    push_cast; ring

/-- `- log cos d ≤ 0.62 d ^ 2`. -/
lemma cos_ge_exp {d : ℝ} (h0 : 0 ≤ d) (h1 : d ≤ 1) : exp (-(0.62 * d ^ 2)) ≤ cos d := by
  refine (exp_neg_le (by positivity)).trans (le_trans ?_ (cos_ge h0))
  have y0 : 0 ≤ d ^ 2 := by positivity
  have y1 : d ^ 2 ≤ 1 := by nlinarith
  rw [show d ^ 4 = (d ^ 2) ^ 2 by ring, show d ^ 6 = (d ^ 2) ^ 3 by ring]
  set y := d ^ 2
  have k : 0 ≤ y * (0.12 - 0.1505334 * y + 0.0383313 * y ^ 2 - 0.0061568 * y ^ 3) := by
    refine mul_nonneg y0 ?_
    nlinarith [mul_nonneg y0 (sub_nonneg.mpr y1), mul_nonneg (mul_nonneg y0 y0) (sub_nonneg.mpr y1),
      mul_nonneg (sub_nonneg.mpr y1) (sub_nonneg.mpr y1)]
  norm_num
  nlinarith [mul_nonneg y0 y0, pow_nonneg y0 3, pow_nonneg y0 4]

/-! ## The step -/

lemma leave {X Y a : ℝ} (ha : 40 ≤ a) (hY : 0 ≤ Y) (h : a ≤ X - Y) :
    2 / (exp X - 1) * exp Y < 3 * exp (-a) := by
  have h1 : 3 < exp X := by linarith [add_one_le_exp X]
  have h2 : 2 / (exp X - 1) < 3 * exp (-X) := by
    rw [div_lt_iff₀ (by linarith), exp_neg]
    have : 3 * (exp X)⁻¹ * (exp X - 1) = 3 - 3 * (exp X)⁻¹ := by field_simp
    have h3 : (exp X)⁻¹ < 1 / 3 := by rw [one_div]; exact inv_strictAnti₀ (by norm_num) h1
    linarith
  calc _ < 3 * exp (-X) * exp Y := by gcongr
    _ = 3 * exp (Y - X) := by rw [mul_assoc, ← exp_add]; ring_nf
    _ ≤ _ := by gcongr; linarith

/-- The step of the page leaves `exp (-45)`, for an exponent that is `K + √K` or less; and `exp (-43)` where `K`
is 2 more than the one of the step. -/
lemma step_number {K h : ℝ} (hK : 0 < K) (hh : 0 < h) (h1 : h ≤ 0.33 / √K) (h2 : h ≤ 0.12) :
    ∃ d, 0 < d ∧ d ≤ 1 ∧ 45 ≤ 2 * π * d / h - 0.62 * d ^ 2 * (K + √K) ∧
      43 ≤ 2 * π * d / h - 0.62 * d ^ 2 * (K + 2 + √(K + 2)) := by
  set s := √K with hsd
  have hs : 0 < s := sqrt_pos.mpr hK
  have hs2 : K = s ^ 2 := (sq_sqrt hK.le).symm
  have hp := pi_gt_d2
  have r : √(K + 2) ≤ (s ^ 2 + 11) / 6 := by
    rw [sqrt_le_left (by positivity), hs2]; nlinarith [sq_nonneg (s ^ 2 - 7)]
  have X1 (d : ℝ) (hd : 0 < d) : 19.03 * s * d ≤ 2 * π * d / h := by
    rw [le_div_iff₀ hh]
    have : h * s ≤ 0.33 := by rwa [le_div_iff₀ hs] at h1
    nlinarith [mul_le_mul_of_nonneg_left this hd.le, mul_pos hd hh]
  have X2 (d : ℝ) (hd : 0 < d) : 52.33 * d ≤ 2 * π * d / h := by
    rw [le_div_iff₀ hh]; nlinarith [mul_le_mul_of_nonneg_left h2 hd.le]
  rcases le_total 6 s with h6 | h6
  · have hd : 0 < 6 / s := by positivity
    refine ⟨6 / s, hd, by rw [div_le_one hs]; exact h6, ?_, ?_⟩
    · have := X1 _ hd
      have e1 : 19.03 * s * (6 / s) = 114.18 := by field_simp; norm_num
      have e2 : 0.62 * (6 / s) ^ 2 * (K + s) = 22.32 * (1 + 1 / s) := by rw [hs2]; field_simp; ring
      have e3 : 1 / s ≤ 1 / 6 := by gcongr
      linarith
    · have := X1 _ hd
      have e1 : 19.03 * s * (6 / s) = 114.18 := by field_simp; norm_num
      have e2 : 0.62 * (6 / s) ^ 2 * (K + 2 + √(K + 2)) ≤ 0.62 * (6 / s) ^ 2 * (s ^ 2 + 2 + (s ^ 2 + 11) / 6) := by
        exact mul_le_mul_of_nonneg_left (by linarith) (by positivity)
      have e3 : 0.62 * (6 / s) ^ 2 * (s ^ 2 + 2 + (s ^ 2 + 11) / 6) = 22.32 * (7 / 6 + 23 / 6 * (1 / s) ^ 2) := by
        field_simp; ring
      have e4 : (1 / s) ^ 2 ≤ (1 / 6) ^ 2 := by gcongr
      linarith
  · refine ⟨1, one_pos, le_rfl, ?_, ?_⟩
    all_goals
      have x1 := X1 1 one_pos
      have x2 := X2 1 one_pos
      rcases le_total s 2.75 with h3 | h3
      · rw [hs2] at *; nlinarith
      · rw [hs2] at *; nlinarith [mul_nonneg (sub_nonneg.mpr h3) (sub_nonneg.mpr h6)]

/-- The rule for a real function that is an analytic one on the line, with its points `c + k h`. -/
theorem real_rule {f : ℝ → ℝ} {F : ℂ → ℂ} {d h M : ℝ} (hd : 0 < d) (hh : 0 < h) (hF : ∀ x : ℝ, F x = f x)
    (ha : Differentiable ℂ F) (hfall : FallsOff F d) (h1 : ∫ x : ℝ, ‖F (x + d * Complex.I)‖ ≤ M)
    (h2 : ∫ x : ℝ, ‖F (x - d * Complex.I)‖ ≤ M) (c : ℝ) :
    (Summable fun k : ℤ => f (c + k * h)) ∧
      |h * ∑' k : ℤ, f (c + k * h) - ∫ x, f x| ≤ 2 / (exp (2 * π * d / h) - 1) * M := by
  have fall : FallsOff (fun z => F (z + c)) d := by
    obtain ⟨C, a, ha, H⟩ := hfall
    have hC : 0 ≤ C := by
      have := (norm_nonneg _).trans (H 0 (by simpa using hd.le)); simpa using this
    refine ⟨C * exp (a * |c|), a, ha, fun z hz => (H (z + c) (by simpa using hz)).trans ?_⟩
    rw [mul_assoc, ← exp_add]
    gcongr
    have e : (z + c : ℂ).re = z.re + c := by simp
    have := abs_sub_abs_le_abs_sub z.re (-c)
    rw [abs_neg, sub_neg_eq_add] at this
    rw [e]; nlinarith
  obtain ⟨s, t⟩ := trapezoid_error (f := fun z => F (z + c)) (M := M) hd hh
    (ha.comp (by fun_prop)).differentiableOn fall
    (by
      refine le_of_eq_of_le ?_ h1
      rw [← integral_add_right_eq_self (fun x : ℝ => ‖F (x + d * Complex.I)‖) c]
      refine integral_congr_ae (ae_of_all _ fun x => ?_)
      simp only; congr 2; push_cast; ring)
    (by
      refine le_of_eq_of_le ?_ h2
      rw [← integral_add_right_eq_self (fun x : ℝ => ‖F (x - d * Complex.I)‖) c]
      refine integral_congr_ae (ae_of_all _ fun x => ?_)
      simp only; congr 2; push_cast; ring)
  have e1 (k : ℤ) : F (k * h + c) = ((f (c + k * h) : ℝ) : ℂ) := by
    rw [← hF]; congr 1; push_cast; ring
  have e2 : ∫ x : ℝ, F (x + c) = ((∫ x, f x : ℝ) : ℂ) := by
    rw [← integral_add_right_eq_self f c, ← integral_complex_ofReal]
    refine integral_congr_ae (ae_of_all _ fun x => ?_)
    simp only; rw [← hF]; congr 1; push_cast; ring
  simp only [e1] at s t
  refine ⟨Complex.summable_ofReal.mp s, ?_⟩
  rw [e2, ← Complex.ofReal_tsum, ← Complex.ofReal_mul, ← Complex.ofReal_sub, Complex.norm_real] at t
  exact t

/-! ## The ends -/

/-- What is cut off at one end, for a function `exp (- G)`, `G` convex and lowest at 0. At `T` it has fallen by
`Δ ≥ 45`. The points of the rule past `T` are `T + a + k h`. -/
theorem cut_off {G : ℝ → ℝ} (hG : ConvexOn ℝ univ G) (i : Integrable fun t => exp (-G t)) {T Δ : ℝ} (hT : 0 < T)
    (hΔ : 45 ≤ Δ) (hf : G T = G 0 + Δ) {h a : ℝ} (hh : 0 < h) (ha : 0 ≤ a) :
    (Summable fun k : ℕ => exp (-G (T + a + k * h))) ∧
      h * ∑' k : ℕ, exp (-G (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ t, exp (-G t) := by
  have D0 : 0 < Δ := by linarith
  -- up to `T` it lies above the line's exponential, and past it below
  have inside : ∀ t ∈ Ioc 0 T, exp (-G 0) * exp (-(Δ / T) * t) ≤ exp (-G t) := by
    intro t ht
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    have := hG.2 (mem_univ T) (mem_univ 0) (show 0 ≤ t / T from div_nonneg ht.1.le hT.le)
      (show 0 ≤ 1 - t / T by rw [sub_nonneg, div_le_one hT]; exact ht.2) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero] at this
    rw [div_mul_cancel₀ _ hT.ne', hf] at this
    have e : t / T * (G 0 + Δ) + (1 - t / T) * G 0 = G 0 + Δ / T * t := by ring
    linarith
  have outside : ∀ t, T ≤ t → exp (-G t) ≤ exp (-G 0) * exp (-(Δ / T) * t) := by
    intro t ht
    have t0 : 0 < t := by linarith
    rw [← exp_add]
    refine exp_le_exp.mpr ?_
    have := hG.2 (mem_univ t) (mem_univ 0) (show 0 ≤ T / t by positivity)
      (show 0 ≤ 1 - T / t by rw [sub_nonneg, div_le_one t0]; exact ht) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero] at this
    rw [div_mul_cancel₀ _ t0.ne', hf] at this
    have h2 : T * (Δ / T * t) ≤ T * (G t - G 0) := by
      have h3 := mul_le_mul_of_nonneg_left this t0.le
      have e1 : t * (T / t * G t + (1 - T / t) * G 0) = T * (G t - G 0) + t * G 0 := by field_simp; ring
      have e2 : T * (Δ / T * t) = Δ * t := by field_simp
      rw [e1] at h3; rw [e2]; linarith
    have := le_of_mul_le_mul_left h2 hT
    linarith
  have big : exp (-G 0) * ((1 - exp (-Δ)) * (T / Δ)) ≤ ∫ t, exp (-G t) := by
    have e : ∫ t in (0 : ℝ)..T, exp (-(Δ / T) * t) = (1 - exp (-Δ)) * (T / Δ) := by
      have hd (t : ℝ) : HasDerivAt (fun t => -(T / Δ) * exp (-(Δ / T) * t)) (exp (-(Δ / T) * t)) t := by
        have := (((hasDerivAt_id' t).const_mul (-(Δ / T))).exp).const_mul (-(T / Δ))
        refine this.congr_deriv ?_
        field_simp
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => hd t)
        ((by fun_prop : Continuous fun t => exp (-(Δ / T) * t)).intervalIntegrable _ _)]
      have e3 : -(Δ / T) * T = -Δ := by field_simp
      rw [mul_zero, exp_zero, e3]; ring
    rw [← e, ← intervalIntegral.integral_const_mul, intervalIntegral.integral_of_le hT.le]
    refine (setIntegral_mono_on ?_ i.integrableOn measurableSet_Ioc inside).trans
      (setIntegral_le_integral i (ae_of_all _ fun t => (exp_pos _).le))
    exact ((by fun_prop : Continuous fun t => exp (-G 0) * exp (-(Δ / T) * t)).integrableOn_Icc).mono_set
      Ioc_subset_Icc_self
  set b := Δ / T * h with hb
  have b0 : 0 < b := by positivity
  have r1 : exp (-b) < 1 := exp_lt_one_iff.mpr (by linarith)
  have term (k : ℕ) : exp (-G (T + a + k * h)) ≤ exp (-G 0) * exp (-Δ) * exp (-b) ^ k := by
    refine (outside _ (by have : 0 ≤ (k : ℝ) * h := by positivity
                          linarith)).trans ?_
    rw [mul_assoc, ← exp_natCast_mul, ← exp_add, ← exp_add, ← exp_add]
    refine exp_le_exp.mpr ?_
    have e : -(Δ / T) * (T + a + k * h) = -Δ - Δ / T * a + k * -b := by rw [hb]; field_simp; ring
    have : 0 ≤ Δ / T * a := by positivity
    linarith
  have geo := (hasSum_geometric_of_lt_one (exp_pos (-b)).le r1).mul_left (exp (-G 0) * exp (-Δ))
  have sm := Summable.of_nonneg_of_le (fun k : ℕ => (exp_pos (-G (T + a + k * h))).le) term geo.summable
  refine ⟨sm, ?_⟩
  have h1 : ∑' k : ℕ, exp (-G (T + a + k * h)) ≤ exp (-G 0) * exp (-Δ) * (1 - exp (-b))⁻¹ :=
    (sm.tsum_le_tsum term geo.summable).trans_eq geo.tsum_eq
  have h2 : (1 - exp (-b))⁻¹ ≤ 1 + 1 / b := by
    have k1 := add_one_le_exp b
    rw [inv_le_comm₀ (by linarith) (by positivity)]
    have : (1 + 1 / b)⁻¹ = b / (b + 1) := by field_simp
    rw [this, exp_neg, le_sub_iff_add_le, ← le_sub_iff_add_le']
    have : 1 - b / (b + 1) = (b + 1)⁻¹ := by field_simp; ring
    rw [this]; gcongr
  have h3 : h * (1 + 1 / b) = h + T / Δ := by rw [hb]; field_simp
  have h4 : h * ∑' k : ℕ, exp (-G (T + a + k * h)) ≤ exp (-G 0) * exp (-Δ) * (h + T / Δ) := by
    rw [← h3]
    calc _ ≤ h * (exp (-G 0) * exp (-Δ) * (1 + 1 / b)) := by gcongr; exact h1.trans (by gcongr)
      _ = _ := by ring
  -- `Δ exp (-Δ)` falls
  have fall : exp (-Δ) * Δ ≤ exp (-45) * 45 := by
    have k1 := add_one_le_exp (Δ - 45)
    have k2 : Δ ≤ 45 * exp (Δ - 45) := by nlinarith
    calc exp (-Δ) * Δ ≤ exp (-Δ) * (45 * exp (Δ - 45)) := by gcongr
      _ = _ := by rw [mul_left_comm, ← exp_add]; ring_nf
  have fall1 : exp (-Δ) ≤ exp (-45) := exp_le_exp.mpr (by linarith)
  have tiny : exp (-45 : ℝ) ≤ 1 / 200 := by
    rw [exp_neg, one_div]; gcongr
    have := Real.quadratic_le_exp_of_nonneg (x := 45) (by norm_num); linarith
  refine h4.trans ?_
  have h5 : exp (-Δ) * (h + T / Δ) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ((1 - exp (-Δ)) * (T / Δ)) := by
    have e1 : exp (-Δ) * (h + T / Δ) = (exp (-Δ) + exp (-Δ) * Δ * (h / T)) * (T / Δ) := by
      field_simp; ring
    have e2 : exp (-Δ) + exp (-Δ) * Δ * (h / T) ≤ exp (-45) * (1 + 45 * h / T) := by
      calc _ ≤ exp (-45) + exp (-45) * 45 * (h / T) := by gcongr
        _ = _ := by ring
    have e3 : 1 ≤ 1.01 * (1 - exp (-Δ)) := by linarith
    have e4 : 0 ≤ exp (-45) * (1 + 45 * h / T) := by positivity
    rw [e1]
    calc _ ≤ exp (-45) * (1 + 45 * h / T) * (T / Δ) := by gcongr
      _ ≤ exp (-45) * (1 + 45 * h / T) * (1.01 * (1 - exp (-Δ))) * (T / Δ) := by
          exact mul_le_mul_of_nonneg_right (le_mul_of_one_le_right e4 e3) (by positivity)
      _ = _ := by ring
  calc _ = exp (-G 0) * (exp (-Δ) * (h + T / Δ)) := by ring
    _ ≤ exp (-G 0) * (1.01 * exp (-45) * (1 + 45 * h / T) * ((1 - exp (-Δ)) * (T / Δ))) := by gcongr
    _ = 1.01 * exp (-45) * (1 + 45 * h / T) * (exp (-G 0) * ((1 - exp (-Δ)) * (T / Δ))) := by ring
    _ ≤ _ := by gcongr

#print axioms step_number
#print axioms real_rule
#print axioms cut_off

end Surpyval.FrailtyRule
