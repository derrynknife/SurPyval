import SurpyvalProofs.RepairLives

/-!
# Imperfect repair: the other lives that gather (`docs/proofs/repair.rst`, "Other lives", before Theorem 16)

Gompertz, BirnbaumSaunders, InverseGaussian and Gamma, each with the density and the chance of passing that SurPyval's documentation gives, and
the three that have one of these or a Weibull among their members: ExpoWeibull, GeneralizedGamma and GeneralizedF. Where the chance of passing has
no closed form it is 1 less the integral of the density.
-/

open Finset Real Filter Topology MeasureTheory

namespace Surpyval.RepairGathers

open RepairLives GeneralLogConcave

/-! ## Gompertz -/

/-- The Gompertz lives, with the hazard `b e ^ (a t)`. -/
noncomputable def gompertzLives : Lives :=
  {L | ∃ a b : ℝ, 0 < a ∧ 0 < b ∧ L = (fun t => b * exp (a * t) * exp (-(b / a) * (exp (a * t) - 1)), fun t => exp (-(b / a) * (exp (a * t) - 1)))}

/-- **Other lives** of repair.rst: a Gompertz life gathers. -/
theorem gathers_gompertz : Gathers gompertzLives := fun τ hτ => by
  refine ⟨exp (-1), exp_pos _, fun M => ?_⟩
  set a := (|M| + 1) * exp 1
  have ha : 0 < a := by positivity
  have hE : 0 < exp (a * τ) - 1 := by
    have h1 := add_one_lt_exp (show a * τ ≠ 0 by positivity)
    have h2 : 0 < a * τ := by positivity
    linarith
  set b := a / (exp (a * τ) - 1)
  have hb : 0 < b := by positivity
  have e : -(b / a) * (exp (a * τ) - 1) = -1 := by simp only [b]; field_simp
  refine ⟨_, ⟨a, b, ha, hb, rfl⟩, ⟨fun t ht => ?_, fun s _ t _ hst => ?_, fun t _ => ?_⟩, ?_, ?_⟩
  · have h1 : 1 ≤ exp (a * t) := one_le_exp (by positivity)
    have h2 : 0 < b / a := by positivity
    refine exp_le_one_iff.2 ?_
    nlinarith
  · have h2 : 0 < b / a := by positivity
    exact exp_le_exp.2 (mul_le_mul_of_nonpos_left (sub_le_sub_right (exp_le_exp.2 (by gcongr)) 1) (by linarith))
  · have h1 : HasDerivAt (fun t => exp (a * t)) (exp (a * t) * a) t := by
      simpa using ((hasDerivAt_id t).const_mul a).exp
    refine (((h1.sub_const 1).const_mul (-(b / a))).exp).congr_deriv ?_
    field_simp
  · show M < b * exp (a * τ) * exp (-(b / a) * (exp (a * τ) - 1))
    rw [e]
    have h1 : a < b * exp (a * τ) := by
      simp only [b]
      rw [div_mul_eq_mul_div, lt_div_iff₀ hE]; nlinarith
    have h2 : a * exp (-1) = |M| + 1 := by simp only [a]; rw [mul_assoc, ← exp_add]; simp
    have h3 := mul_lt_mul_of_pos_right h1 (exp_pos (-1))
    linarith [le_abs_self M]
  · show exp (-1) ≤ exp (-(b / a) * (exp (a * τ) - 1)); rw [e]

/-! ## BirnbaumSaunders -/

/-- `ξ` of the documentation: `F(t) = Φ(ξ(t))`. -/
noncomputable def xi (α β t : ℝ) : ℝ := (√(t / β) - √(β / t)) / α

/-- The BirnbaumSaunders lives. -/
noncomputable def birnbaumSaundersLives : Lives := {L | ∃ α β : ℝ, 0 < α ∧ 0 < β ∧
  L = (fun t => (√(t / β) + √(β / t)) / (2 * α * t) * phi (xi α β t), fun t => if t ≤ 0 then 1 else 1 - Phi (xi α β t))}

lemma hasDeriv_sqrt_div {β t : ℝ} (hβ : 0 < β) (ht : 0 < t) : HasDerivAt (fun t => √(t / β)) (√(t / β) / (2 * t)) t := by
  have h1 : HasDerivAt (fun t => t / β) (1 / β) t := (hasDerivAt_id t).div_const β
  refine (h1.sqrt (by positivity)).congr_deriv ?_
  have h2 : √(t / β) * √(t / β) = t / β := mul_self_sqrt (by positivity)
  have h3 : 0 < √(t / β) := sqrt_pos.2 (by positivity)
  rw [div_eq_div_iff (by positivity) (by positivity)]
  linear_combination (-2) * h2

lemma hasDeriv_sqrt_inv {β t : ℝ} (hβ : 0 < β) (ht : 0 < t) : HasDerivAt (fun t => √(β / t)) (-(√(β / t) / (2 * t))) t := by
  have h1 : HasDerivAt (fun t => β / t) (-(β / t ^ 2)) t := by
    refine ((hasDerivAt_id t).fun_inv ht.ne' |>.const_mul β).congr_deriv ?_
    simp; ring
  refine (h1.sqrt (by positivity)).congr_deriv ?_
  have h2 : √(β / t) * √(β / t) = β / t := mul_self_sqrt (by positivity)
  have h3 : 0 < √(β / t) := sqrt_pos.2 (by positivity)
  rw [neg_div, neg_inj, div_eq_div_iff (by positivity) (by positivity)]
  have h4 : β / t ^ 2 * (2 * t) = 2 * (β / t) := by field_simp
  linear_combination h4 - 2 * h2

lemma phi_pos (z : ℝ) : 0 < phi z := by unfold phi; positivity

/-- **Other lives** of repair.rst: a BirnbaumSaunders life gathers. -/
theorem gathers_birnbaumSaunders : Gathers birnbaumSaundersLives := fun τ hτ => by
  have h1 := law_normal.F_lt_one 0
  refine ⟨1 - Phi 0, by linarith, fun M => ?_⟩
  have hp := phi_pos 0
  set α := phi 0 / ((|M| + 1) * τ)
  have hα : 0 < α := by positivity
  have e0 : xi α τ τ = 0 := by simp [xi]
  refine ⟨_, ⟨α, τ, hα, hτ, rfl⟩, isLife_guard (fun t ht => ?_) (fun t ht => ?_) (fun t _ => ?_), ?_, ?_⟩
  · have hz : HasDerivAt (xi α τ) ((√(t / τ) / (2 * t) - -(√(τ / t) / (2 * t))) / α) t :=
      ((hasDeriv_sqrt_div hτ ht).sub (hasDeriv_sqrt_inv hτ ht)).div_const α
    refine (((law_normal.density _).comp t hz).const_sub 1).congr_deriv ?_
    field_simp; ring
  · have := phi_pos (xi α τ t); positivity
  · have := law_normal.F_pos (xi α τ t); linarith
  · show M < (√(τ / τ) + √(τ / τ)) / (2 * α * τ) * phi (xi α τ τ)
    rw [e0, div_self hτ.ne', sqrt_one]
    simp only [α]; field_simp; linarith [le_abs_self M]
  · show 1 - Phi 0 ≤ if τ ≤ 0 then 1 else 1 - Phi (xi α τ τ)
    rw [ite_eq_right (not_le.2 hτ), e0]

/-! ## InverseGaussian -/

/-- The InverseGaussian lives: `R(t) = Φ(-a) - e ^ (2 λ / μ) Φ(-b)`, with `a, b = √(λ / t) (t / μ ∓ 1)`. -/
noncomputable def inverseGaussianLives : Lives := {L | ∃ μ l : ℝ, 0 < μ ∧ 0 < l ∧
  L = (fun t => √(l / (2 * π * t ^ 3)) * exp (-(l * (t - μ) ^ 2) / (2 * μ ^ 2 * t)),
    fun t => if t ≤ 0 then 1 else Phi (-(√(l / t) * (t / μ - 1))) - exp (2 * l / μ) * Phi (-(√(l / t) * (t / μ + 1))))}

lemma phi_neg (z : ℝ) : phi (-z) = phi z := by simp [phi]

/-- The two terms of the slope have the same bell. -/
lemma inverseGaussian_bells {μ l t : ℝ} (hμ : 0 < μ) (hl : 0 < l) (ht : 0 < t) :
    exp (2 * l / μ) * phi (√(l / t) * (t / μ + 1)) = phi (√(l / t) * (t / μ - 1)) := by
  rw [phi, phi, mul_div_assoc', ← exp_add]
  congr 2
  have h2 : √(l / t) ^ 2 = l / t := sq_sqrt (by positivity)
  rw [mul_pow, mul_pow, h2]
  field_simp; ring

lemma inverseGaussian_slope {μ l t : ℝ} (hμ : 0 < μ) (hl : 0 < l) (ht : 0 < t) :
    HasDerivAt (fun t => Phi (-(√(l / t) * (t / μ - 1))) - exp (2 * l / μ) * Phi (-(√(l / t) * (t / μ + 1))))
      (-(√(l / (2 * π * t ^ 3)) * exp (-(l * (t - μ) ^ 2) / (2 * μ ^ 2 * t)))) t := by
  have hs := hasDeriv_sqrt_inv hl ht
  have hd : ∀ c : ℝ, HasDerivAt (fun t => -(√(l / t) * (t / μ + c)))
      (-(-(√(l / t) / (2 * t)) * (t / μ + c) + √(l / t) * (1 / μ))) t := fun c =>
    (hs.mul (((hasDerivAt_id t).div_const μ).add_const c)).fun_neg
  have h1 := (law_normal.density _).comp t (hd (-1))
  have h2 := ((law_normal.density _).comp t (hd 1)).const_mul (exp (2 * l / μ))
  refine (h1.sub h2).congr_deriv ?_
  rw [phi_neg, phi_neg]
  have b := inverseGaussian_bells hμ hl ht
  rw [← sub_eq_add_neg, show ∀ a b c : ℝ, a * (b * c) = (a * b) * c by intros; ring, b]
  have h3 : √(l / (2 * π * t ^ 3)) = √(l / t) / t / √(2 * π) := by
    rw [show l / (2 * π * t ^ 3) = l / t / t ^ 2 / (2 * π) by field_simp, sqrt_div (by positivity), sqrt_div (by positivity),
      sqrt_sq ht.le]
  have h4 : exp (-(l * (t - μ) ^ 2) / (2 * μ ^ 2 * t)) = phi (√(l / t) * (t / μ - 1)) * √(2 * π) := by
    have h5 : √(2 * π) ≠ 0 := by positivity
    rw [phi, div_mul_cancel₀ _ h5, mul_pow, sq_sqrt (by positivity)]
    congr 1
    field_simp
  rw [h3, h4]
  have h5 : √(2 * π) ≠ 0 := by positivity
  field_simp; ring

/-- **Other lives** of repair.rst: an InverseGaussian life gathers. -/
theorem gathers_inverseGaussian : Gathers inverseGaussianLives := fun τ hτ => by
  refine ⟨1 / 4, by norm_num, fun M => ?_⟩
  -- the mean at `τ`, and `λ` so large that the second term is at most a quarter
  set l := max τ (2 * π * τ ^ 3 * (|M| + 1) ^ 2)
  have hl1 : τ ≤ l := le_max_left _ _
  have hl2 : 2 * π * τ ^ 3 * (|M| + 1) ^ 2 ≤ l := le_max_right _ _
  have hl : 0 < l := hτ.trans_le hl1
  refine ⟨_, ⟨τ, l, hτ, hl, rfl⟩, isLife_guard (fun t ht => inverseGaussian_slope hτ hl ht) (fun t _ => by positivity) (fun t _ => ?_), ?_, ?_⟩
  · have h1 := law_normal.F_lt_one (-(√(l / t) * (t / τ - 1)))
    have h2 := mul_pos (exp_pos (2 * l / τ)) (law_normal.F_pos (-(√(l / t) * (t / τ + 1))))
    linarith
  · show M < √(l / (2 * π * τ ^ 3)) * exp (-(l * (τ - τ) ^ 2) / (2 * τ ^ 2 * τ))
    rw [sub_self]
    have h1 : |M| + 1 ≤ √(l / (2 * π * τ ^ 3)) := by
      refine le_sqrt_of_sq_le ?_
      rw [le_div_iff₀ (by positivity)]; linarith
    simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, mul_zero, neg_zero, zero_div, exp_zero, mul_one]
    linarith [le_abs_self M]
  · show 1 / 4 ≤ if τ ≤ 0 then 1 else Phi (-(√(l / τ) * (τ / τ - 1))) - exp (2 * l / τ) * Phi (-(√(l / τ) * (τ / τ + 1)))
    rw [ite_eq_right (not_le.2 hτ), div_self hτ.ne', sub_self, mul_zero, neg_zero]
    set B := √(l / τ) * (1 + 1)
    have hs1 : 1 ≤ √(l / τ) := by rw [← sqrt_one]; exact sqrt_le_sqrt ((one_le_div hτ).2 hl1)
    have hB : 2 ≤ B := by simp only [B]; linarith
    have half : Phi 0 = 1 / 2 := by
      have h1 := law_normal.flip
      -- the mirror image is the same law
      have h2 : ∀ z, HasDerivAt (fun z => Phi z - (1 - Phi (-z))) 0 z := fun z => by
        refine ((law_normal.density z).sub (h1.density z)).congr_deriv ?_
        rw [phi_neg]; ring
      have h3 : ∀ x y, Phi x - (1 - Phi (-x)) = Phi y - (1 - Phi (-y)) :=
        is_const_of_deriv_eq_zero (fun z => (h2 z).differentiableAt) fun z => (h2 z).deriv
      have h4 : Tendsto (fun z => Phi z - (1 - Phi (-z))) atTop (𝓝 (1 - 1)) := law_normal.high.sub h1.high
      have h5 := tendsto_nhds_unique h4 (tendsto_const_nhds.congr fun z => h3 0 z)
      simp only [neg_zero] at h5
      linarith
    have h1 := law_normal.below (-B)
    have h2 : B * Phi (-B) ≤ phi B := by have := h1.1; rw [phi_neg, neg_neg] at this; exact this
    have h3 : exp (2 * l / τ) * phi B = phi 0 := by
      have := inverseGaussian_bells hτ hl hτ
      rw [div_self hτ.ne', sub_self, mul_zero] at this
      exact this
    have h4 : exp (2 * l / τ) * Phi (-B) * B ≤ phi 0 := by
      rw [← h3]; have := mul_le_mul_of_nonneg_left h2 (exp_pos (2 * l / τ)).le; linarith
    have h5 : phi 0 ≤ 1 / 2 := by
      have : (2 : ℝ) ≤ √(2 * π) := le_sqrt_of_sq_le (by nlinarith [pi_gt_three])
      rw [phi]; simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, neg_zero, zero_div, exp_zero]
      exact one_div_le_one_div_of_le (by norm_num) this
    have h6 : 0 ≤ exp (2 * l / τ) * Phi (-B) := (mul_pos (exp_pos _) (law_normal.F_pos _)).le
    rw [half]
    nlinarith

/-! ## Gamma -/

/-- A density with its chance of passing, 1 less its integral from 0. -/
noncomputable def ofDensity (f : ℝ → ℝ) : (ℝ → ℝ) × (ℝ → ℝ) := (f, fun t => if t ≤ 0 then 1 else 1 - ∫ x in (0 : ℝ)..t, f x)

/-- The Gamma lives, with the shape `k` and the rate `l`. -/
noncomputable def gammaLives : Lives :=
  {L | ∃ k l : ℝ, 0 < k ∧ 0 < l ∧ L = ofDensity fun t => l ^ k * t ^ (k - 1) * exp (-(l * t)) / Gamma k}

/-- Below the top of `t ^ n e ^ -t` there is no more than above it. -/
lemma top_in_the_middle {n : ℕ} (hn : 0 < n) : 2 * ∫ t in (0 : ℝ)..n, t ^ n * exp (-t) ≤ Gamma (n + 1) := by
  have hn0 : (0 : ℝ) < n := by exact_mod_cast hn
  have hc : Continuous fun t : ℝ => t ^ n * exp (-t) := by fun_prop
  have hi : IntegrableOn (fun t : ℝ => t ^ n * exp (-t)) (Set.Ioi 0) := by
    refine (GammaIntegral_convergent (show (0 : ℝ) < n + 1 by positivity)).congr_fun (fun t _ => ?_) measurableSet_Ioi
    simp only [add_sub_cancel_right, rpow_natCast]; ring
  have hG : Gamma (n + 1) = ∫ t in Set.Ioi (0 : ℝ), t ^ n * exp (-t) := by
    rw [Gamma_eq_integral (by positivity)]
    refine setIntegral_congr_fun measurableSet_Ioi fun t _ => ?_
    simp only [add_sub_cancel_right, rpow_natCast]; ring
  have h1 : ∫ t in (0 : ℝ)..(n + n : ℝ), t ^ n * exp (-t) ≤ Gamma (n + 1) := by
    rw [hG, intervalIntegral.integral_of_le (by positivity)]
    refine setIntegral_mono_set hi ?_ (Eventually.of_forall Set.Ioc_subset_Ioi_self)
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with t (ht : 0 < t)
    show (0 : ℝ) ≤ _; positivity
  have h2 : ∫ t in (0 : ℝ)..n, t ^ n * exp (-t) ≤ ∫ t in (n : ℝ)..(n + n : ℝ), t ^ n * exp (-t) := by
    have e1 : ∫ t in (0 : ℝ)..n, t ^ n * exp (-t) = ∫ s in (0 : ℝ)..n, (n - s) ^ n * exp (-(n - s)) := by
      rw [intervalIntegral.integral_comp_sub_left (fun t : ℝ => t ^ n * exp (-t)) (n : ℝ)]; simp
    have e2 : ∫ t in (n : ℝ)..(n + n : ℝ), t ^ n * exp (-t) = ∫ s in (0 : ℝ)..n, (n + s) ^ n * exp (-(n + s)) := by
      rw [intervalIntegral.integral_comp_add_left (fun t : ℝ => t ^ n * exp (-t)) (n : ℝ)]; simp
    rw [e1, e2]
    refine intervalIntegral.integral_mono_on hn0.le (Continuous.intervalIntegrable (by fun_prop) _ _)
      (Continuous.intervalIntegrable (by fun_prop) _ _) fun s hs => ?_
    rcases hs.2.eq_or_lt with rfl | hlt
    · rw [sub_self, zero_pow hn.ne', zero_mul]; positivity
    · -- `log ((1 + x) / (1 - x)) ≥ 2 x`
      set x := s / n
      have hx0 : 0 ≤ x := div_nonneg hs.1 hn0.le
      have hx1 : x < 1 := (div_lt_one hn0).2 hlt
      have h3 := sum_range_le_log_div hx0 hx1 1
      simp only [sum_range_one, Nat.cast_zero, mul_zero, zero_add, pow_one, div_one] at h3
      have es : s = n * x := by simp only [x]; field_simp
      have h4 : exp (2 * x) ≤ (1 + x) / (1 - x) := by
        rw [← le_log_iff_exp_le (div_pos (by linarith) (by linarith))]; linarith
      have h5 : (1 - x) * exp (2 * x) ≤ 1 + x := by rw [le_div_iff₀ (by linarith)] at h4; linarith
      have h6 : ((1 - x) * exp (2 * x)) ^ n ≤ (1 + x) ^ n :=
        pow_le_pow_left₀ (mul_nonneg (by linarith) (exp_pos _).le) h5 n
      rw [mul_pow, ← exp_nat_mul] at h6
      have e3 : (n - s) ^ n = (n : ℝ) ^ n * (1 - x) ^ n := by rw [← mul_pow, es]; ring_nf
      have e4 : (n + s) ^ n = (n : ℝ) ^ n * (1 + x) ^ n := by rw [← mul_pow, es]; ring_nf
      have e5 : exp (-(n - s)) = exp (n * (2 * x)) * exp (-(n + s)) := by rw [← exp_add]; congr 1; rw [es]; ring
      rw [e3, e4, e5]
      have := mul_le_mul_of_nonneg_left h6 (show 0 ≤ (n : ℝ) ^ n * exp (-(n + s)) by positivity)
      linarith
  have h3 := intervalIntegral.integral_add_adjacent_intervals (hc.intervalIntegrable 0 (n : ℝ)) (hc.intervalIntegrable (n : ℝ) (n + n : ℝ))
    (μ := volume)
  linarith

/-- **Other lives** of repair.rst: a Gamma life gathers. -/
theorem gathers_gamma : Gathers gammaLives := fun τ hτ => by
  refine ⟨1 / 2, by norm_num, fun M => ?_⟩
  -- the shape `n + 1`, with the density's top at `τ`
  set C := Stirling.stirlingSeq 1
  have hC : 0 < C := Stirling.stirlingSeq'_pos 0
  obtain ⟨n, hn⟩ := exists_nat_gt (max 1 (2 * (τ * C * (|M| + 1)) ^ 2))
  have hn1 : (1 : ℝ) < n := (le_max_left _ _).trans_lt hn
  have hn2 : 2 * (τ * C * (|M| + 1)) ^ 2 < n := (le_max_right _ _).trans_lt hn
  have hn0 : (0 : ℝ) < n := by linarith
  have hnn : 0 < n := by exact_mod_cast hn0
  set l := (n : ℝ) / τ
  have hl : 0 < l := by positivity
  have hG : 0 < Gamma ((n : ℝ) + 1) := Gamma_pos_of_pos (by positivity)
  have form : (fun t : ℝ => l ^ ((n : ℝ) + 1) * t ^ ((n : ℝ) + 1 - 1) * exp (-(l * t)) / Gamma ((n : ℝ) + 1)) =
      fun t => l * ((l * t) ^ n * exp (-(l * t))) / Gamma ((n : ℝ) + 1) := by
    funext t
    rw [add_sub_cancel_right, rpow_natCast, show ((n : ℝ) + 1) = ((n + 1 : ℕ) : ℝ) by push_cast; ring, rpow_natCast]; ring
  have hcont : Continuous fun t : ℝ => l * ((l * t) ^ n * exp (-(l * t))) / Gamma ((n : ℝ) + 1) := by fun_prop
  refine ⟨_, ⟨(n : ℝ) + 1, l, by positivity, hl, rfl⟩, ?_⟩
  rw [form]
  refine ⟨isLife_guard (fun t _ => ?_) (fun t ht => ?_) (fun t ht => ?_), ?_, ?_⟩
  · exact (hcont.integral_hasStrictDerivAt 0 t).hasDerivAt.const_sub 1
  · show 0 ≤ l * ((l * t) ^ n * exp (-(l * t))) / Gamma ((n : ℝ) + 1); positivity
  · have : 0 ≤ ∫ x in (0 : ℝ)..t, l * ((l * x) ^ n * exp (-(l * x))) / Gamma ((n : ℝ) + 1) :=
      intervalIntegral.integral_nonneg ht.le fun x hx => by have := hx.1; positivity
    linarith
  · show M < l * ((l * τ) ^ n * exp (-(l * τ))) / Gamma ((n : ℝ) + 1)
    have e1 : l * τ = n := by simp only [l]; field_simp
    rw [e1, Gamma_nat_eq_factorial]
    -- Stirling: `n! ≤ C √(2 n) (n / e) ^ n`
    have h1 : Stirling.stirlingSeq n ≤ C := by
      obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hnn.ne'
      exact Stirling.stirlingSeq'_antitone (Nat.zero_le m)
    have h2 : (n.factorial : ℝ) ≤ C * (√(2 * n) * (n / exp 1) ^ n) := by
      rw [Stirling.stirlingSeq, div_le_iff₀ (by positivity)] at h1; exact h1
    have e2 : (n : ℝ) ^ n * exp (-n) = (n / exp 1) ^ n := by
      rw [div_pow, ← exp_nat_mul, mul_one, exp_neg]; rfl
    rw [e2, lt_div_iff₀ (by positivity)]
    have hp : 0 < ((n : ℝ) / exp 1) ^ n := by positivity
    have h3 : (|M| + 1) * (C * √(2 * n)) ≤ l := by
      simp only [l]
      rw [le_div_iff₀ hτ]
      have h4 : √(2 * n) * √(2 * n) = 2 * n := mul_self_sqrt (by positivity)
      have h5 : 2 * (τ * C * (|M| + 1)) ≤ √(2 * n) := le_sqrt_of_sq_le (by nlinarith)
      have h6 := mul_le_mul_of_nonneg_right h5 (sqrt_nonneg (2 * n))
      nlinarith
    calc M * n.factorial < (|M| + 1) * n.factorial := mul_lt_mul_of_pos_right (by linarith [le_abs_self M]) (by positivity)
      _ ≤ (|M| + 1) * (C * (√(2 * n) * (n / exp 1) ^ n)) := mul_le_mul_of_nonneg_left h2 (by positivity)
      _ = (|M| + 1) * (C * √(2 * n)) * (n / exp 1) ^ n := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_right h3 hp.le
  · show 1 / 2 ≤ if τ ≤ 0 then 1 else 1 - ∫ x in (0 : ℝ)..τ, l * ((l * x) ^ n * exp (-(l * x))) / Gamma ((n : ℝ) + 1)
    rw [ite_eq_right (not_le.2 hτ), intervalIntegral.integral_div, intervalIntegral.integral_const_mul,
      intervalIntegral.mul_integral_comp_mul_left (f := fun x : ℝ => x ^ n * exp (-x)), mul_zero, show l * τ = n by simp only [l]; field_simp]
    have := top_in_the_middle hnn
    have : (∫ x in (0 : ℝ)..n, x ^ n * exp (-x)) / Gamma ((n : ℝ) + 1) ≤ 1 / 2 := by rw [div_le_iff₀ hG]; linarith
    linarith

/-! ## Families with one of these among their members -/

/-- The ExpoWeibull lives. -/
noncomputable def expoWeibullLives : Lives := {L | ∃ α β μ : ℝ, 0 < α ∧ 0 < β ∧ 0 < μ ∧
  L = (fun t => μ * (β / α) * (t / α) ^ (β - 1) * (1 - exp (-(t / α) ^ β)) ^ (μ - 1) * exp (-(t / α) ^ β),
    fun t => 1 - (1 - exp (-(t / α) ^ β)) ^ μ)}

/-- **Other lives** of repair.rst: an ExpoWeibull life gathers, as it has the Weibull among its members. -/
theorem gathers_expoWeibull : Gathers expoWeibullLives := by
  refine gathers_weibull.mono ?_
  rintro _ ⟨α, β, hα, hβ, rfl⟩
  refine ⟨α, β, 1, hα, hβ, one_pos, Prod.ext (funext fun t => ?_) (funext fun t => ?_)⟩
  · simp
  · simp

/-- The integral of the density of a law whose log has a location and a scale is its chance. -/
lemma integral_log_density {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) (μ : ℝ) {σ t : ℝ} (hσ : 0 < σ) (ht : 0 < t) :
    ∫ x in (0 : ℝ)..t, g ((log x - μ) / σ) / (σ * x) = F ((log t - μ) / σ) := by
  set G : ℝ → ℝ := fun x => if x ≤ 0 then 0 else F ((log x - μ) / σ)
  have hG : ∀ x, 0 < x → HasDerivAt G (g ((log x - μ) / σ) / (σ * x)) x := fun x hx => by
    have hz : HasDerivAt (fun t => (log t - μ) / σ) (x⁻¹ / σ) x := ((hasDerivAt_log hx.ne').sub_const μ).div_const σ
    refine (((h.density _).comp x hz).congr_deriv (by field_simp)).congr_of_eventuallyEq ?_
    filter_upwards [Ioi_mem_nhds hx] with x (hx : 0 < x)
    exact ite_eq_right (not_le.2 hx)
  have hc : ContinuousOn G (Set.Icc 0 t) := by
    intro x hx
    rcases hx.1.eq_or_lt with rfl | hx0
    · have h0 : G 0 = 0 := ite_eq_left le_rfl
      rw [ContinuousWithinAt, h0]
      have lim : Tendsto (fun x => F ((log x - μ) / σ)) (𝓝[>] 0) (𝓝 0) :=
        h.low.comp ((tendsto_atBot_add_const_right _ (-μ) tendsto_log_nhdsGT_zero).atBot_div_const hσ)
      have two : Tendsto G (𝓝[≥] 0) (𝓝 0) := by
        rw [← Set.insert_Ioi, nhdsWithin_insert, tendsto_sup]
        refine ⟨by have := tendsto_pure_nhds G 0; rwa [h0] at this, lim.congr' ?_⟩
        filter_upwards [self_mem_nhdsWithin] with x (hx : 0 < x)
        exact (ite_eq_right (not_le.2 hx)).symm
      exact two.mono_left (nhdsWithin_mono _ Set.Icc_subset_Ici_self)
    · exact (hG x hx0).continuousAt.continuousWithinAt
  have hi : IntervalIntegrable (fun x => g ((log x - μ) / σ) / (σ * x)) volume 0 t := by
    refine intervalIntegral.intervalIntegrable_deriv_of_nonneg (g := G) (by rwa [Set.uIcc_of_le ht.le]) (fun x hx => ?_) fun x hx => ?_
    · rw [min_eq_left ht.le] at hx; exact hG x hx.1
    · rw [min_eq_left ht.le] at hx
      have := h.pos ((log x - μ) / σ); have := hx.1; positivity
  rw [intervalIntegral.integral_eq_sub_of_hasDerivAt_of_le ht.le hc (fun x hx => hG x hx.1) hi]
  simp only [G, le_refl, ite_true, sub_zero]
  exact ite_eq_right (not_le.2 ht)

/-- So its members are those with the chance of passing taken from the density. -/
lemma logLives_ofDensity {F g ψ : ℝ → ℝ} (h : LogConcaveLaw F g ψ) (μ : ℝ) {σ : ℝ} (hσ : 0 < σ) :
    ofDensity (fun t => g ((log t - μ) / σ) / (σ * t)) =
      (fun t => g ((log t - μ) / σ) / (σ * t), fun t => if t ≤ 0 then 1 else 1 - F ((log t - μ) / σ)) := by
  refine Prod.ext rfl (funext fun t => ?_)
  show (if t ≤ 0 then 1 else 1 - _) = if t ≤ 0 then 1 else 1 - F ((log t - μ) / σ)
  split_ifs with ht
  · rfl
  · rw [integral_log_density h μ hσ (not_le.1 ht)]

/-- The GeneralizedGamma lives with `Q ≠ 0`; at `Q = 0` they are the LogNormal. With `w = (log t - μ) / σ` and `q = 1 / Q ^ 2`. -/
noncomputable def generalizedGammaLives : Lives := {L | ∃ μ σ Q : ℝ, 0 < σ ∧ Q ≠ 0 ∧
  L = ofDensity fun t => |Q| * (1 / Q ^ 2) ^ (1 / Q ^ 2) / (σ * t * Gamma (1 / Q ^ 2)) *
    exp (1 / Q ^ 2 * (Q * ((log t - μ) / σ) - exp (Q * ((log t - μ) / σ))))} ∪ logLives Phi phi

/-- **Other lives** of repair.rst: a GeneralizedGamma life gathers, as it has the LogNormal among its members. -/
theorem gathers_generalizedGamma : Gathers generalizedGammaLives := gathers_logNormal.mono Set.subset_union_right

/-- The GeneralizedF lives, as documented: `δ = √(Q² + 2 P)`, `s₁, s₂ = 2 / (Q² + 2 P ± Q δ)`, `z = δ (log t - μ) / σ`. -/
noncomputable def generalizedFLives : Lives := {L | ∃ μ σ Q P δ s₁ s₂ : ℝ, 0 < σ ∧ 0 < P ∧ δ = √(Q ^ 2 + 2 * P) ∧
  s₁ = 2 / (Q ^ 2 + 2 * P + Q * δ) ∧ s₂ = 2 / (Q ^ 2 + 2 * P - Q * δ) ∧
  L = ofDensity fun t => δ * (s₁ / s₂) ^ s₁ * exp (s₁ * (δ * (log t - μ) / σ)) /
    (σ * t * (Gamma s₁ * Gamma s₂ / Gamma (s₁ + s₂)) * (1 + s₁ * exp (δ * (log t - μ) / σ) / s₂) ^ (s₁ + s₂))}

/-- **Other lives** of repair.rst: a GeneralizedF life gathers, as it has the LogLogistic among its members (`Q = 0`, `P = 1`). -/
theorem gathers_generalizedF : Gathers generalizedFLives := by
  refine gathers_logLogistic.mono ?_
  rintro _ ⟨μ, σ, hσ, rfl⟩
  have h2 : 0 < √2 := by positivity
  refine ⟨μ, √2 * σ, 0, 1, √2, 1, 1, by positivity, one_pos, by norm_num, by norm_num, by norm_num, ?_⟩
  rw [← logLives_ofDensity law_logistic μ hσ]
  congr 1
  funext t
  have e : √2 * (log t - μ) / (√2 * σ) = (log t - μ) / σ := mul_div_mul_left _ _ h2.ne'
  rw [e]
  set z := (log t - μ) / σ
  have hG : Gamma 1 * Gamma 1 / Gamma (1 + 1) = (1 : ℝ) := by rw [one_add_one_eq_two, Gamma_two, Gamma_one]; norm_num
  rw [hG, one_add_one_eq_two, lam, exp_neg]
  have hz := exp_pos z
  have h3 : (1 + 1 * exp z / 1) ^ (2 : ℝ) = (1 + exp z) ^ 2 := by rw [one_mul, div_one, rpow_two]
  rw [h3]
  simp only [div_one, one_rpow, mul_one, one_mul]
  rcases eq_or_ne t 0 with rfl | ht
  · simp
  · field_simp; ring

#print axioms gathers_gompertz
#print axioms gathers_birnbaumSaunders
#print axioms gathers_inverseGaussian
#print axioms gathers_gamma
#print axioms gathers_expoWeibull
#print axioms gathers_generalizedGamma
#print axioms gathers_generalizedF

end Surpyval.RepairGathers
