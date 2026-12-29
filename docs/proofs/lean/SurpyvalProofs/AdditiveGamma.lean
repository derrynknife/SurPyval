import SurpyvalProofs.AdditiveBalance

/-!
# Additive hazards: a Gamma baseline, and when it has a highest point

Step 3 of Theorem A3 of `docs/proofs/additive_distributional.rst`, and the theorem for a Gamma (`additive_gamma_best_exists`). `gammaAbove a t` is the integral of `e ^ (-u) u ^ (a - 1)` from `t` on. The bounds of the page are here with other constants, and need neither
Stirling's formula nor the chance of a Gamma to be above its mean: `gammaAbove` is at least the integral over one unit, from `t` on (`haz_le`) or from `a` on (`haz_steep`).
-/

open Real Set Filter Topology Matrix MeasureTheory

namespace Surpyval.AdditiveGamma

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveCompact Surpyval.AdditiveBalance

/-! ## The incomplete Gamma function -/

/-- `Γ(a, t)`. -/
noncomputable def gammaAbove (a t : ℝ) : ℝ := ∫ u in Ioi t, exp (-u) * u ^ (a - 1)

lemma integrable_gammaAbove {a t : ℝ} (ha : 0 < a) (ht : 0 ≤ t) : IntegrableOn (fun u => exp (-u) * u ^ (a - 1)) (Ioi t) := (GammaIntegral_convergent ha).mono_set (Ioi_subset_Ioi ht)

/-- At least the least value over an interval, times its length. -/
lemma gammaAbove_ge {a t c d m : ℝ} (ha : 0 < a) (ht : 0 < t) (hc : t ≤ c) (hcd : c ≤ d) (hm : ∀ u, c < u → u ≤ d → m ≤ exp (-u) * u ^ (a - 1)) : (d - c) * m ≤ gammaAbove a t := by
  have h1 : ∫ _ in Ioc c d, m ≤ ∫ u in Ioc c d, exp (-u) * u ^ (a - 1) := by
    refine setIntegral_mono_on (by simp) ((integrable_gammaAbove ha ht.le).mono_set fun u hu => hc.trans_lt hu.1) measurableSet_Ioc fun u hu => hm u hu.1 hu.2
  have h2 : ∫ u in Ioc c d, exp (-u) * u ^ (a - 1) ≤ gammaAbove a t := by
    refine setIntegral_mono_set (integrable_gammaAbove ha ht.le) ?_ (Eventually.of_forall fun u hu => hc.trans_lt hu.1)
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
    exact mul_nonneg (exp_pos _).le (rpow_nonneg (ht.trans hu).le _)
  rw [setIntegral_const, smul_eq_mul, Real.volume_real_Ioc_of_le hcd] at h1
  exact h1.trans h2

lemma gammaAbove_pos {a t : ℝ} (ha : 0 < a) (ht : 0 < t) : 0 < gammaAbove a t := by
  have h := gammaAbove_ge (m := exp (-(t + 1)) * min (t ^ (a - 1)) ((t + 1) ^ (a - 1))) ha ht le_rfl (by linarith : t ≤ t + 1) fun u h1 h2 => ?_
  · refine lt_of_lt_of_le ?_ h
    have := rpow_pos_of_pos ht (a - 1)
    have := rpow_pos_of_pos (by linarith : 0 < t + 1) (a - 1)
    have := lt_min ‹0 < t ^ (a - 1)› this
    have e : t + 1 - t = 1 := by ring
    rw [e]; positivity
  · refine mul_le_mul (exp_le_exp.2 (by linarith)) ?_ (le_min (rpow_nonneg ht.le _) (rpow_nonneg (by linarith) _)) (exp_pos _).le
    rcases le_total 0 (a - 1) with h | h
    · exact (min_le_left _ _).trans (rpow_le_rpow ht.le h1.le h)
    · exact (min_le_right _ _).trans (rpow_le_rpow_of_nonpos (ht.trans h1) h2 h)

lemma gammaAbove_le_Gamma {a t : ℝ} (ha : 0 < a) (ht : 0 ≤ t) : gammaAbove a t ≤ Gamma a := by
  rw [Gamma_eq_integral ha]
  refine setIntegral_mono_set (GammaIntegral_convergent ha) ?_ (Eventually.of_forall fun u hu => ht.trans_lt hu)
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
  exact mul_nonneg (exp_pos _).le (rpow_nonneg (le_of_lt hu) _)

/-- (ii) and (iii) of the page: Chernoff's bound, with any `0 ≤ k < 1`. -/
lemma gammaAbove_chernoff {a t k : ℝ} (ha : 0 < a) (ht : 0 ≤ t) (hk0 : 0 ≤ k) (hk1 : k < 1) : gammaAbove a t ≤ exp (-(k * t)) * ((1 / (1 - k)) ^ a * Gamma a) := by
  have hk : 0 < 1 - k := by linarith
  rw [← integral_rpow_mul_exp_neg_mul_Ioi ha hk, ← integral_const_mul]
  have hint : IntegrableOn (fun u : ℝ => exp (-(k * t)) * (u ^ (a - 1) * exp (-((1 - k) * u)))) (Ioi 0) := by
    refine Integrable.const_mul ?_ _
    by_contra h
    have h1 := integral_undef h
    rw [integral_rpow_mul_exp_neg_mul_Ioi ha hk] at h1
    have := Gamma_pos_of_pos ha
    have := rpow_pos_of_pos (one_div_pos.2 hk) a
    nlinarith [mul_pos this ‹0 < Gamma a›]
  calc gammaAbove a t ≤ ∫ u in Ioi t, exp (-(k * t)) * (u ^ (a - 1) * exp (-((1 - k) * u))) := by
        refine setIntegral_mono_on (integrable_gammaAbove ha ht) (hint.mono_set (Ioi_subset_Ioi ht)) measurableSet_Ioi fun u hu => ?_
        have hu : t < u := hu
        have h1 : exp (-u) ≤ exp (-(k * t)) * exp (-((1 - k) * u)) := by
          rw [← exp_add, exp_le_exp]; nlinarith [mul_le_mul_of_nonneg_left hu.le hk0]
        have := mul_le_mul_of_nonneg_right h1 (rpow_nonneg (ht.trans hu.le) (a - 1))
        linarith
    _ ≤ _ := by
        refine setIntegral_mono_set hint ?_ (Eventually.of_forall fun u hu => ht.trans_lt hu)
        filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
        exact mul_nonneg (exp_pos _).le (mul_nonneg (rpow_nonneg (le_of_lt hu) _) (exp_pos _).le)

/-- For a shape up to 1 it stays bounded, away from `t = 0`. -/
lemma gammaAbove_small_shape {a t : ℝ} (ha : 0 < a) (ha1 : a ≤ 1) (ht : 0 < t) : gammaAbove a t ≤ 1 + 1 / t := by
  have h0 : ∀ u, t < u → u ^ (a - 1) ≤ 1 + 1 / t := fun u hu => by
    refine (rpow_le_rpow_of_nonpos ht hu.le (by linarith)).trans ?_
    rcases le_total t 1 with h | h
    · have h1 : t ^ (a - 1) ≤ t ^ (-1 : ℝ) := rpow_le_rpow_of_exponent_ge ht h (by linarith)
      rw [rpow_neg_one] at h1
      rw [one_div]; linarith
    · have h1 := rpow_le_one_of_one_le_of_nonpos h (by linarith : a - 1 ≤ 0)
      have := one_div_pos.2 ht; linarith
  have hi : IntegrableOn (fun u : ℝ => exp (-u) * (1 + 1 / t)) (Ioi t) := (integrableOn_exp_neg_Ioi t).mul_const _
  calc gammaAbove a t ≤ ∫ u in Ioi t, exp (-u) * (1 + 1 / t) := setIntegral_mono_on (integrable_gammaAbove ha ht.le) hi measurableSet_Ioi fun u hu => mul_le_mul_of_nonneg_left (h0 u hu) (exp_pos _).le
    _ = exp (-t) * (1 + 1 / t) := by rw [integral_mul_const, integral_exp_neg_Ioi]
    _ ≤ 1 * (1 + 1 / t) := mul_le_mul_of_nonneg_right (exp_le_one_iff.2 (by linarith)) (by positivity)
    _ = _ := one_mul _

/-- For small `t` it is at least `t ^ a log (1 / t) / e`, for any shape. -/
lemma gammaAbove_small_age {a t : ℝ} (ha : 0 < a) (ht : 0 < t) (ht1 : t ≤ 1) : exp (-1) * t ^ a * log (1 / t) ≤ gammaAbove a t := by
  have hci : IntervalIntegrable (fun u : ℝ => u⁻¹) volume t 1 := intervalIntegral.intervalIntegrable_inv (fun u hu => by rw [uIcc_of_le ht1] at hu; exact (ht.trans_le hu.1).ne') continuousOn_id
  calc exp (-1) * t ^ a * log (1 / t) = ∫ u in Ioc t 1, exp (-1) * t ^ a * u⁻¹ := by rw [integral_const_mul, ← intervalIntegral.integral_of_le ht1, integral_inv_of_pos ht one_pos]
    _ ≤ ∫ u in Ioc t 1, exp (-u) * u ^ (a - 1) := by
      refine setIntegral_mono_on (((intervalIntegrable_iff_integrableOn_Ioc_of_le ht1).1 hci).const_mul _) ((integrable_gammaAbove ha ht.le).mono_set Ioc_subset_Ioi_self) measurableSet_Ioc fun u hu => ?_
      have hu0 := ht.trans hu.1
      rw [rpow_sub_one hu0.ne', mul_assoc, ← div_eq_mul_inv]
      refine mul_le_mul (exp_le_exp.2 (by linarith [hu.2])) (div_le_div_of_nonneg_right (rpow_le_rpow ht.le hu.1.le ha.le) hu0.le) (by positivity) (exp_pos _).le
    _ ≤ gammaAbove a t := by
      refine setIntegral_mono_set (integrable_gammaAbove ha ht.le) ?_ (Eventually.of_forall fun u hu => hu.1)
      filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
      exact mul_nonneg (exp_pos _).le (rpow_nonneg (ht.trans hu).le _)

/-- It is continuous in both. -/
lemma gammaAbove_continuous {x : ℝ} (hx : 0 < x) : Continuous fun θ : ℝ × ℝ => gammaAbove (exp θ.1) (exp θ.2 * x) := by
  have e : ∀ θ : ℝ × ℝ, gammaAbove (exp θ.1) (exp θ.2 * x) = (exp θ.2 * x) ^ exp θ.1 * ∫ s in Ioi (1 : ℝ), exp (-(exp θ.2 * x * s)) * s ^ (exp θ.1 - 1) := fun θ => by
    have ht : 0 < exp θ.2 * x := by positivity
    have h1 := integral_comp_mul_left_Ioi (fun u => exp (-u) * u ^ (exp θ.1 - 1)) 1 ht
    rw [mul_one, smul_eq_mul] at h1
    have h2 : ∫ s in Ioi (1 : ℝ), exp (-(exp θ.2 * x * s)) * (exp θ.2 * x * s) ^ (exp θ.1 - 1) = (exp θ.2 * x) ^ (exp θ.1 - 1) * ∫ s in Ioi (1 : ℝ), exp (-(exp θ.2 * x * s)) * s ^ (exp θ.1 - 1) := by
      rw [← integral_const_mul]
      refine setIntegral_congr_fun measurableSet_Ioi fun s hs => ?_
      have hs : (1 : ℝ) < s := hs
      rw [mul_rpow ht.le (by linarith)]; ring
    rw [h2] at h1
    unfold gammaAbove
    rw [eq_inv_mul_iff_mul_eq₀ ht.ne'] at h1
    rw [← h1, rpow_sub_one ht.ne']; field_simp
  rw [show (fun θ : ℝ × ℝ => gammaAbove (exp θ.1) (exp θ.2 * x)) = _ from funext e]
  refine Continuous.mul (Continuous.rpow (by fun_prop) (by fun_prop) fun θ => Or.inl (by positivity)) (continuous_iff_continuousAt.2 fun θ0 => ?_)
  -- a bound next to `θ0`
  have hN : ∀ᶠ θ : ℝ × ℝ in 𝓝 θ0, θ.1 < θ0.1 + 1 ∧ θ0.2 - 1 < θ.2 :=
    ((continuous_fst.tendsto θ0).eventually_lt_const (by linarith)).and ((continuous_snd.tendsto θ0).eventually_const_lt (by linarith))
  refine continuousAt_of_dominated (bound := fun s => s ^ (exp (θ0.1 + 1) - 1) * exp (-(exp (θ0.2 - 1) * x * s))) ?_ ?_ ?_ ?_
  · refine Eventually.of_forall fun θ => ?_
    refine ContinuousOn.aestronglyMeasurable (fun s hs => ?_) measurableSet_Ioi
    have hs : (1 : ℝ) < s := hs
    exact ContinuousAt.continuousWithinAt (ContinuousAt.mul (by fun_prop) (continuousAt_id.rpow_const (Or.inl (by simp only [id]; linarith))))
  · filter_upwards [hN] with θ hθ
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with s hs
    have hs : (1 : ℝ) < s := hs
    rw [norm_mul, norm_of_nonneg (exp_pos _).le, norm_of_nonneg (rpow_nonneg (by linarith) _), mul_comm]
    refine mul_le_mul (rpow_le_rpow_of_exponent_le hs.le (by linarith [exp_le_exp.2 hθ.1.le])) (exp_le_exp.2 ?_) (exp_pos _).le (rpow_nonneg (by linarith) _)
    have := mul_le_mul_of_nonneg_right (exp_le_exp.2 hθ.2.le) (show 0 ≤ x * s by positivity)
    linarith
  · have h1 : IntegrableOn (fun s : ℝ => s ^ (exp (θ0.1 + 1) - 1) * exp (-(exp (θ0.2 - 1) * x * s))) (Ioi 0) := by
      by_contra h
      have h1 := integral_undef h
      have hr : 0 < exp (θ0.2 - 1) * x := by positivity
      rw [integral_rpow_mul_exp_neg_mul_Ioi (exp_pos _) hr] at h1
      have := Gamma_pos_of_pos (exp_pos (θ0.1 + 1))
      have := rpow_pos_of_pos (one_div_pos.2 hr) (exp (θ0.1 + 1))
      nlinarith [mul_pos this ‹0 < Gamma _›]
    exact h1.mono_set (Ioi_subset_Ioi zero_le_one)
  · filter_upwards [ae_restrict_mem measurableSet_Ioi] with s hs
    have hs : (1 : ℝ) < s := hs
    exact ContinuousAt.mul (by fun_prop) (ContinuousAt.rpow continuousAt_const (by fun_prop) (Or.inl (by linarith)))

/-! ## The baseline -/

/-- A Gamma baseline with the shape `a` and the rate `b`: the hazard is the density over the chance to be above. -/
noncomputable def gammaBase (a b : ℝ) : Base where
  haz x := (b * x) ^ a * exp (-(b * x)) / (x * gammaAbove a (b * x))
  cum x := -log (gammaAbove a (b * x) / Gamma a)

lemma gamma_haz_pos {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) : 0 < (gammaBase a b).haz x := by
  have := gammaAbove_pos ha (mul_pos hb hx)
  simp only [gammaBase]; positivity

lemma gamma_cum_nonneg {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) : 0 ≤ (gammaBase a b).cum x := by
  have h1 := gammaAbove_pos ha (mul_pos hb hx)
  have h2 := Gamma_pos_of_pos ha
  exact neg_nonneg.2 (log_nonpos (div_pos h1 h2).le ((div_le_one h2).2 (gammaAbove_le_Gamma ha (mul_pos hb hx).le)))

/-- (i) of the page, with one constant for all shapes. -/
lemma haz_le {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) : (gammaBase a b).haz x ≤ exp 1 / x * (1 + b * x) := by
  set t := b * x with ht
  have ht0 : 0 < t := mul_pos hb hx
  have hU := gammaAbove_pos ha ht0
  have key : t ^ a * exp (-t) ≤ exp 1 * (1 + t) * gammaAbove a t := by
    have e1 : exp (-t) = exp 1 * exp (-(t + 1)) := by rw [← exp_add]; congr 1; ring
    rcases le_total 1 a with h | h
    · have h1 := gammaAbove_ge (m := exp (-(t + 1)) * t ^ (a - 1)) ha ht0 le_rfl (by linarith : t ≤ t + 1) fun u h1 h2 =>
        mul_le_mul (exp_le_exp.2 (by linarith)) (rpow_le_rpow ht0.le h1.le (by linarith)) (by positivity) (exp_pos _).le
      rw [add_sub_cancel_left, one_mul, rpow_sub_one ht0.ne'] at h1
      have h2 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ exp 1 * t by positivity)
      have e2 : exp 1 * t * (exp (-(t + 1)) * (t ^ a / t)) = t ^ a * exp (-t) := by rw [e1]; field_simp
      rw [e2] at h2
      have := mul_pos (exp_pos 1) hU
      linarith
    · have ht1 : 0 < t + 1 := by linarith
      have h1 := gammaAbove_ge (m := exp (-(t + 1)) * (t + 1) ^ (a - 1)) ha ht0 le_rfl (by linarith : t ≤ t + 1) fun u h1 h2 =>
        mul_le_mul (exp_le_exp.2 (by linarith)) (rpow_le_rpow_of_nonpos (ht0.trans h1) h2 (by linarith)) (by positivity) (exp_pos _).le
      rw [add_sub_cancel_left, one_mul, rpow_sub_one ht1.ne'] at h1
      have h2 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ exp 1 * (1 + t) by positivity)
      have e2 : exp 1 * (1 + t) * (exp (-(t + 1)) * ((t + 1) ^ a / (t + 1))) = (t + 1) ^ a * exp (-t) := by rw [e1, add_comm 1 t]; field_simp
      rw [e2] at h2
      exact (mul_le_mul_of_nonneg_right (rpow_le_rpow ht0.le (by linarith) ha.le) (exp_pos _).le).trans h2
  simp only [gammaBase]
  rw [← ht, div_le_iff₀ (mul_pos hx hU)]
  have : exp 1 / x * (1 + t) * (x * gammaAbove a t) = exp 1 * (1 + t) * gammaAbove a t := by field_simp
  rw [this]; exact key

/-- (iv) of the page: where the age is at most a share `r < 1` of the mean `a / b`, the hazard falls as `e ^ (- a (r - 1 - log r))`. -/
lemma haz_steep {a b x r : ℝ} (ha : 1 ≤ a) (hb : 0 < b) (hx : 0 < x) (hr0 : 0 < r) (hr1 : r < 1) (hr : b * x ≤ r * a) : (gammaBase a b).haz x ≤ exp 1 / x * a * exp (-(a * (r - 1 - log r))) := by
  set t := b * x with ht
  have ha0 : 0 < a := by linarith
  have ht0 : 0 < t := mul_pos hb hx
  have hU := gammaAbove_pos ha0 ht0
  have hta : t ≤ a := hr.trans (by nlinarith)
  have h1 := gammaAbove_ge (m := exp (-(a + 1)) * a ^ (a - 1)) ha0 ht0 hta (by linarith : a ≤ a + 1) fun u h1 h2 =>
    mul_le_mul (exp_le_exp.2 (by linarith)) (rpow_le_rpow ha0.le h1.le (by linarith)) (by positivity) (exp_pos _).le
  rw [add_sub_cancel_left, one_mul, rpow_sub_one ha0.ne'] at h1
  -- `(t / a) ^ a e ^ (a - t)`
  have h2 : t ^ a * exp (-t) ≤ a ^ a * exp (-a) * exp (-(a * (r - 1 - log r))) := by
    rw [rpow_def_of_pos ht0, rpow_def_of_pos ha0, ← exp_add, ← exp_add, ← exp_add, exp_le_exp]
    have h3 := log_le_sub_one_of_pos (show 0 < t / a / r by positivity)
    rw [log_div (div_pos ht0 ha0).ne' hr0.ne', log_div ht0.ne' ha0.ne'] at h3
    have h4 : t / a ≤ r := (div_le_iff₀ ha0).2 hr
    have h5 : t / a / r - 1 ≤ t / a - r := by
      rw [div_sub_one hr0.ne', div_le_iff₀ hr0]; nlinarith
    have h6 := mul_le_mul_of_nonneg_left (h3.trans h5) ha0.le
    have h7 : a * (t / a - r) = t - a * r := by field_simp
    rw [h7] at h6
    linarith
  simp only [gammaBase]
  rw [← ht, div_le_iff₀ (mul_pos hx hU)]
  have h3 := mul_le_mul_of_nonneg_left h1 (show 0 ≤ exp 1 * a * exp (-(a * (r - 1 - log r))) by positivity)
  have e1 : exp 1 * a * exp (-(a * (r - 1 - log r))) * (exp (-(a + 1)) * (a ^ a / a)) = a ^ a * exp (-a) * exp (-(a * (r - 1 - log r))) := by
    have : exp (-a) = exp 1 * exp (-(a + 1)) := by rw [← exp_add]; congr 1; ring
    rw [this]; field_simp
  rw [e1] at h3
  have e2 : exp 1 / x * a * exp (-(a * (r - 1 - log r))) * (x * gammaAbove a t) = exp 1 * a * exp (-(a * (r - 1 - log r))) * gammaAbove a t := by field_simp
  rw [e2]; exact h2.trans h3

/-- The last case of the page: as `b x → 0` the hazard goes to 0, whatever the shape does. -/
lemma haz_small {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) (h1 : b * x < 1) : (gammaBase a b).haz x ≤ exp 1 / x / log (1 / (b * x)) := by
  set t := b * x with ht
  have ht0 : 0 < t := mul_pos hb hx
  have hU := gammaAbove_pos ha ht0
  have hl : 0 < log (1 / t) := log_pos (by rw [one_div]; exact (one_lt_inv₀ ht0).2 h1)
  have h2 := gammaAbove_small_age ha ht0 h1.le
  simp only [gammaBase]
  rw [← ht, div_div, div_le_div_iff₀ (mul_pos hx hU) (mul_pos hx hl)]
  have h3 := mul_le_mul_of_nonneg_left h2 (exp_pos 1).le
  have e1 : exp 1 * (exp (-1) * t ^ a * log (1 / t)) = t ^ a * log (1 / t) := by
    have : exp 1 * exp (-1) = 1 := by rw [← exp_add]; simp
    linear_combination t ^ a * log (1 / t) * this
  rw [e1] at h3
  have h4 : t ^ a * exp (-t) * log (1 / t) ≤ t ^ a * log (1 / t) := by
    have := mul_le_of_le_one_right (show 0 ≤ t ^ a * log (1 / t) by positivity) (exp_le_one_iff.2 (by linarith : -t ≤ 0)); linarith
  have := mul_le_mul_of_nonneg_left (h4.trans h3) hx.le
  linarith

/-- Where the age is at least a share `ρ > 1` of the mean, the cumulative hazard grows with `b x`. -/
lemma cum_far {ρ : ℝ} (hρ : 1 < ρ) : ∃ ε > 0, ∀ {a b x : ℝ}, 0 < a → 0 < b → 0 < x → ρ * a ≤ b * x → ε * (b * x) ≤ (gammaBase a b).cum x := by
  have hρ0 : 0 < ρ := by linarith
  have hl : log ρ < ρ - 1 := log_lt_sub_one_of_pos hρ0 hρ.ne'
  refine ⟨(ρ - 1 - log ρ) / ρ, div_pos (by linarith) hρ0, fun {a b x} ha hb hx h => ?_⟩
  set t := b * x with ht
  have ht0 : 0 < t := mul_pos hb hx
  have hG := Gamma_pos_of_pos ha
  have hk1 : 1 - 1 / ρ < 1 := by have := one_div_pos.2 hρ0; linarith
  have hk0 : 0 ≤ 1 - 1 / ρ := by have := (div_le_one hρ0).2 hρ.le; linarith
  have h1 := gammaAbove_chernoff ha ht0.le hk0 hk1
  rw [sub_sub_cancel, one_div_one_div] at h1
  have h2 : log (gammaAbove a t / Gamma a) ≤ -((1 - 1 / ρ) * t) + a * log ρ := by
    have h3 : gammaAbove a t / Gamma a ≤ exp (-((1 - 1 / ρ) * t)) * ρ ^ a := by rw [div_le_iff₀ hG]; linarith
    refine (log_le_log (div_pos (gammaAbove_pos ha ht0) hG) h3).trans (le_of_eq ?_)
    rw [log_mul (exp_ne_zero _) (rpow_pos_of_pos hρ0 a).ne', log_exp, log_rpow hρ0]
  have h4 : a * log ρ ≤ t / ρ * log ρ := mul_le_mul_of_nonneg_right ((le_div_iff₀ hρ0).2 (by linarith)) (log_pos hρ).le
  have e : (ρ - 1 - log ρ) / ρ * t = (1 - 1 / ρ) * t - t / ρ * log ρ := by field_simp
  simp only [gammaBase]
  rw [← ht, e]; linarith

/-- As the shape goes to 0, with `b x` away from 0, the cumulative hazard goes to infinity. -/
lemma cum_small_shape {a b x t0 : ℝ} (ha : 0 < a) (ha1 : a ≤ 1) (hb : 0 < b) (hx : 0 < x) (ht0 : 0 < t0) (ht : t0 ≤ b * x) : log (Gamma a) - log (1 + 1 / t0) ≤ (gammaBase a b).cum x := by
  have hbx := mul_pos hb hx
  have h1 := gammaAbove_small_shape ha ha1 hbx
  have h2 : (1 : ℝ) + 1 / (b * x) ≤ 1 + 1 / t0 := by have := one_div_le_one_div_of_le ht0 ht; linarith
  have h3 := log_le_log (gammaAbove_pos ha hbx) (h1.trans h2)
  simp only [gammaBase]
  rw [log_div (gammaAbove_pos ha hbx).ne' (Gamma_pos_of_pos ha).ne']; linarith

end Surpyval.AdditiveGamma

#print axioms Surpyval.AdditiveGamma.gammaAbove_continuous
#print axioms Surpyval.AdditiveGamma.haz_steep
#print axioms Surpyval.AdditiveGamma.cum_far
