import SurpyvalProofs.AdditivePeaked
import SurpyvalProofs.AdditiveGamma

/-!
# Additive hazards: the Gamma, the Beta and the InverseGaussian gather at an age

Three baselines of the section "More baselines" of Theorem A1 of `docs/proofs/additive_distributional.rst`, by `peaked_gathers`: `gamma_peaked`, `beta_peaked` and `inverse_peaked` have the numbers of `Peaked`. The path has `s → ∞`: a Gamma with the shape `s ^ 2` and the mean `A`, a Beta with
`A s ^ 2` and `(1 - A) s ^ 2`, and an InverseGaussian with the mean `A` and `λ = s ^ 2`. The laws are given by their densities, without a constant in front, which cancels (`densBase`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.AdditiveMoreBaselines

open Surpyval.AdditiveDefinitions Surpyval.AdditiveIntervals Surpyval.AdditivePeaked Surpyval.AdditiveGamma

/-! ## Tangents -/

/-- A function whose slope is not below that at `t` before `t`, and not above it after, lies below its tangent at `t`. -/
lemma below_tangent_at {g ψ : ℝ → ℝ} {t u : ℝ} (hs : ∀ v ∈ uIcc t u, HasDerivAt g (ψ v) v) (h1 : ∀ v ∈ uIcc t u, v ≤ t → ψ t ≤ ψ v) (h2 : ∀ v ∈ uIcc t u, t ≤ v → ψ v ≤ ψ t) : g u ≤ g t + ψ t * (u - t) := by
  rcases lt_trichotomy t u with h | h | h
  · rw [uIcc_of_le h.le] at hs h2
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope g ψ h (fun y hy => (hs y hy).continuousAt.continuousWithinAt) fun y hy => hs y (Ioo_subset_Icc_self hy)
    rw [eq_div_iff (by linarith)] at e
    have := mul_le_mul_of_nonneg_right (h2 c (Ioo_subset_Icc_self hc) hc.1.le) (sub_pos.2 h).le
    linarith
  · subst h; simp
  · rw [uIcc_of_ge h.le] at hs h1
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope g ψ h (fun y hy => (hs y hy).continuousAt.continuousWithinAt) fun y hy => hs y (Ioo_subset_Icc_self hy)
    rw [eq_div_iff (by linarith)] at e
    have := mul_le_mul_of_nonneg_right (h1 c (Ioo_subset_Icc_self hc) hc.2.le) (sub_pos.2 h).le
    linarith

/-- A density below one falling exponential can be summed. -/
lemma int_of_below {f : ℝ → ℝ} {c ψ t : ℝ} (hψ : ψ < 0) (hm : AEStronglyMeasurable f (volume.restrict (Ioi 0))) (h0 : ∀ u > 0, 0 ≤ f u) (h : ∀ u > 0, f u ≤ c * exp (ψ * (u - t))) : IntegrableOn f (Ioi 0) := by
  refine (tail_exp (c := c) (t := t) hψ 0).1.mono' hm ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with u hu
  rw [norm_of_nonneg (h0 u hu)]; exact h u hu

/-! ## The Gamma -/

/-- `u ^ (a - 1) e ^ (- b u)`. -/
noncomputable def gammaDens (a b u : ℝ) : ℝ := exp (-(b * u)) * u ^ (a - 1)

lemma gammaDens_slope {a b t : ℝ} (ht : 0 < t) : HasDerivAt (gammaDens a b) (gammaDens a b t * ((a - 1) / t - b)) t := by
  have h1 : HasDerivAt (fun u => exp (-(b * u))) (exp (-(b * t)) * -b) t := ((((hasDerivAt_id t).const_mul b).neg).exp).congr_deriv (by simp)
  refine (h1.mul (hasDerivAt_rpow_const (p := a - 1) (Or.inl ht.ne'))).congr_deriv ?_
  simp only [gammaDens]
  rw [rpow_sub_one ht.ne' (a - 1)]; field_simp; ring

lemma gammaDens_below {a b t u : ℝ} (ha : 1 ≤ a) (ht : 0 < t) (hu : 0 < u) : gammaDens a b u ≤ gammaDens a b t * exp (((a - 1) / t - b) * (u - t)) := by
  have e : ∀ v, 0 < v → gammaDens a b v = exp ((a - 1) * log v - b * v) := fun v hv => by unfold gammaDens; rw [rpow_def_of_pos hv, ← exp_add]; congr 1; ring
  have hpos : ∀ v ∈ uIcc t u, 0 < v := fun v hv => (lt_min ht hu).trans_le hv.1
  rw [e u hu, e t ht, ← exp_add, exp_le_exp]
  refine below_tangent_at (g := fun v => (a - 1) * log v - b * v) (ψ := fun v => (a - 1) / v - b) (fun v hv => ?_) (fun v hv hvt => ?_) fun v hv htv => ?_
  · refine (((hasDerivAt_log (hpos v hv).ne').const_mul (a - 1)).sub ((hasDerivAt_id v).const_mul b)).congr_deriv ?_
    rw [mul_one, div_eq_mul_inv]
  · exact sub_le_sub_right (div_le_div_of_nonneg_left (by linarith) (hpos v hv) hvt) b
  · exact sub_le_sub_right (div_le_div_of_nonneg_left (by linarith) ht htv) b

/-- A Gamma with the shape `s ^ 2` and the mean `A`: at `A (1 - 1 / s)` and `A (1 + 1 / s)` the slope of the log of its density is `s / A` and `- s / A`. -/
lemma gamma_peaked {A m : ℝ} (hA : 0 < A) (hAm : A < m) :
    ∀ᶠ s in atTop, ∃ m' > m, Peaked (gammaDens (s ^ 2) (s ^ 2 / A)) (fun u => (s ^ 2 - 1) / u - s ^ 2 / A) A m' (A - A / s) (A + A / s) (s / A) 1 1 := by
  filter_upwards [eventually_gt_atTop 1, eventually_ge_atTop (A / (m - A))] with s hs1 hs2
  have hs : 0 < s := by linarith
  have hAs : 0 < A / s := div_pos hA hs
  have hAs1 : A / s < A := div_lt_self hA hs1
  have ha : 1 ≤ s ^ 2 := one_le_pow₀ hs1.le
  have hp : 0 < A - A / s := by linarith
  have ep : (s ^ 2 - 1) / (A - A / s) - s ^ 2 / A = s / A := by
    have h1 : s - 1 ≠ 0 := by linarith
    have : A - A / s = A * (s - 1) / s := by field_simp
    rw [this]; field_simp; ring
  have eq : (s ^ 2 - 1) / (A + A / s) - s ^ 2 / A = -(s / A) := by
    have h1 : s + 1 ≠ 0 := by linarith
    have : A + A / s = A * (s + 1) / s := by field_simp
    rw [this]; field_simp; ring
  have hq : A + A / s ≤ m := by
    rw [div_le_iff₀ (by linarith)] at hs2
    have : A / s ≤ m - A := by rw [div_le_iff₀ hs]; linarith
    linarith
  have hfpos : ∀ t, 0 < t → 0 < gammaDens (s ^ 2) (s ^ 2 / A) t := fun t ht => mul_pos (exp_pos _) (rpow_pos_of_pos ht _)
  have hbelow : ∀ t, 0 < t → ∀ u > 0, gammaDens (s ^ 2) (s ^ 2 / A) u ≤ gammaDens (s ^ 2) (s ^ 2 / A) t * exp (((s ^ 2 - 1) / t - s ^ 2 / A) * (u - t)) := fun t ht u hu => gammaDens_below ha ht hu
  have ew : s / A * (A / s) = 1 := by field_simp
  refine ⟨m + 1, by linarith, ⟨fun u hu => (hfpos u hu).le, ?_, fun t ht _ => hfpos t ht, fun t ht _ => gammaDens_slope ht, fun t ht _ => hbelow t ht, hp, by linarith, by linarith, by linarith, by positivity, ep.ge, eq.le, fun u hu1 hu2 => ?_, ?_, ?_⟩⟩
  · refine int_of_below (ψ := (s ^ 2 - 1) / (A + A / s) - s ^ 2 / A) (by rw [eq]; have := div_pos hs hA; linarith) ?_ (fun u hu => (hfpos u hu).le) (hbelow _ (by linarith))
    exact ContinuousOn.aestronglyMeasurable (fun u hu => (gammaDens_slope hu).continuousAt.continuousWithinAt) measurableSet_Ioi
  · have hu : 0 < u := hp.trans_le hu1
    have h1 := div_le_div_of_nonneg_left (show 0 ≤ s ^ 2 - 1 by linarith) hp hu1
    have h2 := div_le_div_of_nonneg_left (show 0 ≤ s ^ 2 - 1 by linarith) hu hu2
    rw [one_mul, abs_le]; constructor <;> linarith
  · rw [sub_sub_cancel, ew]; exact ⟨le_rfl, le_rfl⟩
  · rw [add_sub_cancel_left, ew]; exact ⟨le_rfl, le_rfl⟩

/-- `densBase` of this density is the Gamma baseline of `AdditiveGamma.lean`. -/
lemma gammaDens_base {a b x : ℝ} (ha : 0 < a) (hb : 0 < b) (hx : 0 < x) : (densBase (gammaDens a b)).haz x = (gammaBase a b).haz x ∧ (densBase (gammaDens a b)).cum x = (gammaBase a b).cum x := by
  have h1 : ∀ x : ℝ, 0 ≤ x → ∫ u in Ioi x, gammaDens a b u = b⁻¹ ^ a * gammaAbove a (b * x) := fun x hx => by
    have h2 := integral_comp_mul_left_Ioi (fun u => exp (-u) * u ^ (a - 1)) x hb
    rw [smul_eq_mul] at h2
    have h3 : ∫ u in Ioi x, exp (-(b * u)) * (b * u) ^ (a - 1) = b ^ (a - 1) * ∫ u in Ioi x, gammaDens a b u := by
      rw [← integral_const_mul]
      refine setIntegral_congr_fun measurableSet_Ioi fun u hu => ?_
      simp only [gammaDens]
      rw [mul_rpow hb.le (hx.trans (le_of_lt hu))]; ring
    rw [h3] at h2
    have hba := (rpow_pos_of_pos hb a).ne'
    have : (∫ u in Ioi x, gammaDens a b u) = (b ^ (a - 1))⁻¹ * (b⁻¹ * gammaAbove a (b * x)) := by
      rw [eq_inv_mul_iff_mul_eq₀ (rpow_pos_of_pos hb _).ne']; exact h2
    rw [this, rpow_sub_one hb.ne', inv_rpow hb.le]; field_simp
  have hU := gammaAbove_pos ha (mul_pos hb hx)
  have hG : gammaAbove a (b * 0) = Gamma a := by rw [mul_zero, Gamma_eq_integral ha]; rfl
  have hbi : 0 < b⁻¹ ^ a := rpow_pos_of_pos (inv_pos.2 hb) a
  constructor
  · simp only [densBase, gammaBase]
    rw [h1 x hx.le, div_eq_div_iff (mul_pos hbi hU).ne' (mul_pos hx hU).ne']
    simp only [gammaDens]
    rw [mul_rpow hb.le hx.le, inv_rpow hb.le, rpow_sub_one hx.ne']
    have := (rpow_pos_of_pos hb a).ne'
    field_simp
  · simp only [densBase, gammaBase]
    rw [h1 x hx.le, h1 0 le_rfl, hG, mul_div_mul_left _ _ hbi.ne']

/-! ## The InverseGaussian -/

/-- `u ^ (-3 / 2) e ^ (- λ (u - μ) ^ 2 / (2 μ ^ 2 u))`. -/
noncomputable def inverseDens (μ lam u : ℝ) : ℝ := exp (-(lam * (u - μ) ^ 2 / (2 * μ ^ 2 * u))) * u ^ (-(3 / 2) : ℝ)

/-- The slope of its log. -/
noncomputable def inverseSlope (μ lam u : ℝ) : ℝ := lam / 2 * (1 / u ^ 2 - 1 / μ ^ 2) - 3 / (2 * u)

lemma inverse_log {μ lam u : ℝ} (hu : 0 < u) : inverseDens μ lam u = exp (-(lam * (u - μ) ^ 2 / (2 * μ ^ 2 * u)) - 3 / 2 * log u) := by
  unfold inverseDens; rw [rpow_def_of_pos hu, ← exp_add]; congr 1; ring

lemma inverse_log_slope {μ lam v : ℝ} (hμ : 0 < μ) (hv : 0 < v) : HasDerivAt (fun u => -(lam * (u - μ) ^ 2 / (2 * μ ^ 2 * u)) - 3 / 2 * log u) (inverseSlope μ lam v) v := by
  have h1 : HasDerivAt (fun u : ℝ => lam * (u - μ) ^ 2) (lam * (2 * (v - μ))) v := by
    have := (((hasDerivAt_id v).sub_const μ).pow 2).const_mul lam
    exact this.congr_deriv (by simp)
  have h2 : HasDerivAt (fun u : ℝ => 2 * μ ^ 2 * u) (2 * μ ^ 2) v := by simpa using (hasDerivAt_id v).const_mul (2 * μ ^ 2)
  refine ((h1.div h2 (by positivity)).neg.sub ((hasDerivAt_log hv.ne').const_mul (3 / 2))).congr_deriv ?_
  unfold inverseSlope; field_simp; ring

/-- The slopes compared: up to the age `λ / 3` the density lies below its tangents, though its log is not concave. -/
lemma inverseSlope_order {μ lam t u : ℝ} (ht : 0 < t) (hu : 0 < u) (hl : 3 * t ≤ lam) : (u ≤ t → inverseSlope μ lam t ≤ inverseSlope μ lam u) ∧ (t ≤ u → inverseSlope μ lam u ≤ inverseSlope μ lam t) := by
  have e : inverseSlope μ lam t - inverseSlope μ lam u = (1 / t - 1 / u) * (lam / 2 * (1 / t + 1 / u) - 3 / 2) := by unfold inverseSlope; field_simp; ring
  have h1 : 0 ≤ lam / 2 * (1 / t + 1 / u) - 3 / 2 := by
    have hl0 : 0 < lam := by linarith
    have a1 : 3 / 2 ≤ lam / 2 * (1 / t) := by rw [mul_one_div, div_le_div_iff₀ two_pos ht]; linarith
    have a2 : 0 < lam / 2 * (1 / u) := by positivity
    linarith
  constructor
  · intro h
    have := mul_nonneg (sub_nonneg.2 (one_div_le_one_div_of_le hu h)) h1
    have e' : (1 / t - 1 / u) * (lam / 2 * (1 / t + 1 / u) - 3 / 2) = -((1 / u - 1 / t) * (lam / 2 * (1 / t + 1 / u) - 3 / 2)) := by ring
    linarith
  · intro h
    have := mul_nonneg (sub_nonneg.2 (one_div_le_one_div_of_le ht h)) h1
    linarith

lemma inverseDens_slope {μ lam t : ℝ} (hμ : 0 < μ) (ht : 0 < t) : HasDerivAt (inverseDens μ lam) (inverseDens μ lam t * inverseSlope μ lam t) t := by
  rw [inverse_log ht]
  refine (inverse_log_slope hμ ht).exp.congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds ht] with u hu using inverse_log hu

lemma inverseDens_below {μ lam t u : ℝ} (hμ : 0 < μ) (ht : 0 < t) (hu : 0 < u) (hl : 3 * t ≤ lam) : inverseDens μ lam u ≤ inverseDens μ lam t * exp (inverseSlope μ lam t * (u - t)) := by
  have hpos : ∀ v ∈ uIcc t u, 0 < v := fun v hv => (lt_min ht hu).trans_le hv.1
  rw [inverse_log hu, inverse_log ht, ← exp_add, exp_le_exp]
  exact below_tangent_at (fun v hv => inverse_log_slope hμ (hpos v hv)) (fun v hv h => (inverseSlope_order ht (hpos v hv) hl).1 h) fun v hv h => (inverseSlope_order ht (hpos v hv) hl).2 h

/-- An InverseGaussian with the mean `A` and `λ = s ^ 2`. -/
lemma inverse_peaked {A m : ℝ} (hA : 0 < A) (hAm : A < m) :
    ∀ᶠ s in atTop, ∃ m' > m, Peaked (inverseDens A (s ^ 2)) (inverseSlope A (s ^ 2)) A m' (A - A / s) (A + A / s) (s / (8 * A ^ 2)) (1 / (8 * A)) (32 + 1 / (8 * A)) := by
  filter_upwards [eventually_ge_atTop 2, eventually_ge_atTop (A / (m - A)), eventually_ge_atTop (5 * A), eventually_ge_atTop (3 * (m + 1))] with s hs1 hs2 hs3 hs4
  have hs : 0 < s := by linarith
  have hAs : 0 < A / s := div_pos hA hs
  have hAs1 : A / s ≤ A / 2 := div_le_div_of_nonneg_left hA.le two_pos hs1
  have hp : 0 < A - A / s := by linarith
  have hq : A + A / s ≤ m := by
    rw [div_le_iff₀ (by linarith)] at hs2
    have : A / s ≤ m - A := by rw [div_le_iff₀ hs]; linarith
    linarith
  have hl : ∀ t, t ≤ m + 1 → 3 * t ≤ s ^ 2 := fun t ht => by nlinarith
  have hσ : 0 < s / (8 * A ^ 2) := by positivity
  have ew : s / (8 * A ^ 2) * (A / s) = 1 / (8 * A) := by field_simp
  -- the slopes at the two ends
  have eq : inverseSlope A (s ^ 2) (A + A / s) = -(s * (2 * s + 1) * s / (2 * A ^ 2 * (s + 1) ^ 2)) - 3 * s / (2 * A * (s + 1)) := by
    have h1 : s + 1 ≠ 0 := by linarith
    have : A + A / s = A * (s + 1) / s := by field_simp
    rw [this]; unfold inverseSlope; field_simp; ring
  have ep : inverseSlope A (s ^ 2) (A - A / s) = s * (2 * s - 1) * s / (2 * A ^ 2 * (s - 1) ^ 2) - 3 * s / (2 * A * (s - 1)) := by
    have h1 : s - 1 ≠ 0 := by linarith
    have : A - A / s = A * (s - 1) / s := by field_simp
    rw [this]; unfold inverseSlope; field_simp; ring
  have h1 : 0 < s - 1 := by linarith
  have q1 : inverseSlope A (s ^ 2) (A + A / s) ≤ -(s / (8 * A ^ 2)) := by
    have a1 : s / (8 * A ^ 2) ≤ s * (2 * s + 1) * s / (2 * A ^ 2 * (s + 1) ^ 2) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have : (s + 1) ^ 2 ≤ 4 * ((2 * s + 1) * s) := by nlinarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ 2 * A ^ 2 * s by positivity)
      linarith
    have a2 : 0 < 3 * s / (2 * A * (s + 1)) := by positivity
    rw [eq]; linarith
  have q2 : -(32 * (s / (8 * A ^ 2))) ≤ inverseSlope A (s ^ 2) (A + A / s) := by
    have a1 : s * (2 * s + 1) * s / (2 * A ^ 2 * (s + 1) ^ 2) ≤ s / A ^ 2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have : (2 * s + 1) * s ≤ 2 * (s + 1) ^ 2 := by nlinarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ s * A ^ 2 by positivity)
      linarith
    have a2 : 3 * s / (2 * A * (s + 1)) ≤ s / A ^ 2 := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have : 3 * A ≤ 2 * (s + 1) := by linarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ s * A by positivity)
      linarith
    have e : 32 * (s / (8 * A ^ 2)) = 4 * (s / A ^ 2) := by field_simp; ring
    have := div_pos hs (pow_pos hA 2)
    rw [eq, e]; linarith
  have p1 : s / (8 * A ^ 2) ≤ inverseSlope A (s ^ 2) (A - A / s) := by
    rw [ep]
    have a1 : s / A ^ 2 ≤ s * (2 * s - 1) * s / (2 * A ^ 2 * (s - 1) ^ 2) := by
      rw [div_le_div_iff₀ (by positivity) (by positivity)]
      have : 2 * (s - 1) ^ 2 ≤ (2 * s - 1) * s := by nlinarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ s * A ^ 2 by positivity)
      linarith
    have a2 : 3 * s / (2 * A * (s - 1)) ≤ 3 / A := by
      rw [div_le_div_iff₀ (by positivity) hA]
      have : s ≤ 2 * (s - 1) := by linarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ 3 * A by positivity)
      linarith
    have a3 : 3 / A ≤ 3 / 5 * (s / A ^ 2) := by
      have : 3 / A = 3 / 5 * (5 * A / A ^ 2) := by field_simp
      rw [this]
      exact mul_le_mul_of_nonneg_left (div_le_div_of_nonneg_right hs3 (by positivity)) (by norm_num)
    have e : s / (8 * A ^ 2) = 1 / 8 * (s / A ^ 2) := by field_simp
    have := div_pos hs (pow_pos hA 2)
    rw [e]; linarith
  have p2 : inverseSlope A (s ^ 2) (A - A / s) ≤ 32 * (s / (8 * A ^ 2)) := by
    rw [ep]
    have a1 : s * (2 * s - 1) * s / (2 * A ^ 2 * (s - 1) ^ 2) ≤ 4 * (s / A ^ 2) := by
      rw [mul_div_assoc', div_le_div_iff₀ (by positivity) (by positivity)]
      have : (2 * s - 1) * s ≤ 8 * (s - 1) ^ 2 := by nlinarith
      have := mul_le_mul_of_nonneg_left this (show 0 ≤ s * A ^ 2 by positivity)
      linarith
    have a2 : 0 < 3 * s / (2 * A * (s - 1)) := by positivity
    have e : 32 * (s / (8 * A ^ 2)) = 4 * (s / A ^ 2) := by field_simp; ring
    rw [e]; linarith
  have hfpos : ∀ t, 0 < t → 0 < inverseDens A (s ^ 2) t := fun t ht => mul_pos (exp_pos _) (rpow_pos_of_pos ht _)
  have h8 : 0 < 1 / (8 * A) := by positivity
  refine ⟨m + 1, by linarith, ⟨fun u hu => (hfpos u hu).le, ?_, fun t ht _ => hfpos t ht, fun t ht _ => inverseDens_slope hA ht, fun t ht htm u hu => inverseDens_below hA ht hu (hl t htm), hp, by linarith, by linarith, by linarith, hσ, p1, q1, fun u hu1 hu2 => ?_, ?_, ?_⟩⟩
  · refine int_of_below (ψ := inverseSlope A (s ^ 2) (A + A / s)) (by linarith) ?_ (fun u hu => (hfpos u hu).le) fun u hu => inverseDens_below hA (by linarith) hu (hl _ (by linarith))
    exact ContinuousOn.aestronglyMeasurable (fun u hu => (inverseDens_slope hA hu).continuousAt.continuousWithinAt) measurableSet_Ioi
  · have hu : 0 < u := hp.trans_le hu1
    have b1 := (inverseSlope_order (μ := A) hu hp (hl u (by linarith))).1 hu1
    have b2 := (inverseSlope_order (μ := A) hu (by linarith : 0 < A + A / s) (hl u (by linarith))).2 hu2
    have b3 : 0 ≤ 1 / (8 * A) * (s / (8 * A ^ 2)) := by positivity
    rw [add_mul, abs_le]; constructor <;> linarith
  · rw [sub_sub_cancel, ew]; exact ⟨le_rfl, by linarith⟩
  · rw [add_sub_cancel_left, ew]; exact ⟨le_rfl, by linarith⟩

/-! ## The Beta -/

open Classical in
/-- `u ^ (a - 1) (1 - u) ^ (b - 1)` between 0 and 1. -/
noncomputable def betaDens (a b u : ℝ) : ℝ := if u < 1 then u ^ (a - 1) * (1 - u) ^ (b - 1) else 0

lemma betaDens_slope {a b t : ℝ} (ht : 0 < t) (ht1 : t < 1) : HasDerivAt (betaDens a b) (betaDens a b t * ((a - 1) / t - (b - 1) / (1 - t))) t := by
  have h1 : HasDerivAt (fun u : ℝ => (1 - u) ^ (b - 1)) (-((b - 1) * (1 - t) ^ (b - 1 - 1))) t := by
    have := (hasDerivAt_rpow_const (x := 1 - t) (p := b - 1) (Or.inl (by linarith))).comp t ((hasDerivAt_id t).const_sub 1)
    exact this.congr_deriv (by ring)
  have h2 := (hasDerivAt_rpow_const (p := a - 1) (Or.inl ht.ne')).mul h1
  have e : betaDens a b t = t ^ (a - 1) * (1 - t) ^ (b - 1) := by simp [betaDens, ht1]
  rw [e]
  refine (h2.congr_deriv ?_).congr_of_eventuallyEq ?_
  · have h3 : 1 - t ≠ 0 := by linarith
    rw [rpow_sub_one ht.ne' (a - 1), rpow_sub_one h3 (b - 1)]; field_simp; ring
  · filter_upwards [gt_mem_nhds ht1] with u hu
    simp [betaDens, show u < 1 from hu]

lemma betaDens_below {a b t u : ℝ} (ha : 1 ≤ a) (hb : 1 ≤ b) (ht : 0 < t) (ht1 : t < 1) (hu : 0 < u) : betaDens a b u ≤ betaDens a b t * exp (((a - 1) / t - (b - 1) / (1 - t)) * (u - t)) := by
  have e : ∀ v, 0 < v → v < 1 → betaDens a b v = exp ((a - 1) * log v + (b - 1) * log (1 - v)) := fun v hv hv1 => by
    simp only [betaDens, hv1, ite_true]
    rw [rpow_def_of_pos hv, rpow_def_of_pos (by linarith), ← exp_add]; congr 1; ring
  rcases lt_or_ge u 1 with hu1 | hu1
  swap
  · have : betaDens a b u = 0 := by simp [betaDens, not_lt.2 hu1]
    rw [this, e t ht ht1]; positivity
  have hpos : ∀ v ∈ uIcc t u, 0 < v ∧ v < 1 := fun v hv => ⟨(lt_min ht hu).trans_le hv.1, hv.2.trans_lt (max_lt ht1 hu1)⟩
  rw [e u hu hu1, e t ht ht1, ← exp_add, exp_le_exp]
  have hslope : ∀ v w : ℝ, 0 < v → w < 1 → v ≤ w → (a - 1) / w - (b - 1) / (1 - w) ≤ (a - 1) / v - (b - 1) / (1 - v) := fun v w hv hw h =>
    sub_le_sub (div_le_div_of_nonneg_left (by linarith) hv h) (div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith))
  refine below_tangent_at (g := fun v => (a - 1) * log v + (b - 1) * log (1 - v)) (ψ := fun v => (a - 1) / v - (b - 1) / (1 - v)) (fun v hv => ?_) (fun v hv h => hslope v t (hpos v hv).1 ht1 h) fun v hv h => hslope t v ht (hpos v hv).2 h
  obtain ⟨hv0, hv1⟩ := hpos v hv
  have h1 := (((hasDerivAt_id v).const_sub 1).log (by simp only [id]; linarith)).const_mul (b - 1)
  refine (((hasDerivAt_log hv0.ne').const_mul (a - 1)).add h1).congr_deriv ?_
  simp only [id]; ring

/-- A Beta with the mean `A` and `a + b = s ^ 2`. -/
lemma beta_peaked {A m : ℝ} (hA : 0 < A) (hAm : A < m) (hm : m < 1) :
    ∀ᶠ s in atTop, ∃ m' > m, Peaked (betaDens (A * s ^ 2) ((1 - A) * s ^ 2)) (fun u => (A * s ^ 2 - 1) / u - ((1 - A) * s ^ 2 - 1) / (1 - u)) A m' (A - A * (1 - A) / s) (A + A * (1 - A) / s) (2 * (A * (1 - A)) * s)
      (2 * (A * (1 - A)) ^ 2) (3 / (4 * (A * (1 - A)) ^ 2) + 2 * (A * (1 - A)) ^ 2) := by
  have hA1 : 0 < 1 - A := by linarith
  set c := A * (1 - A) with hc
  have hc0 : 0 < c := mul_pos hA hA1
  have hcA : c < A := by rw [hc]; nlinarith
  have hcA1 : c < 1 - A := by rw [hc]; nlinarith
  filter_upwards [eventually_ge_atTop 1, eventually_ge_atTop (4 / c), eventually_ge_atTop (c / (m - A)), eventually_ge_atTop (1 / c)] with s hs1 hs2 hs3 hs4
  have hs : 0 < s := by linarith
  have hsc : 4 ≤ s * c := by rwa [div_le_iff₀ hc0] at hs2
  have hcs : 0 < c / s := div_pos hc0 hs
  have hcs1 : c / s ≤ c := div_le_self hc0.le hs1
  have ha : 1 ≤ A * s ^ 2 := by
    have : 1 ≤ s * c := by linarith
    have h2 : c * s ≤ A * s ^ 2 := by nlinarith [mul_pos hA hs]
    linarith
  have hb : 1 ≤ (1 - A) * s ^ 2 := by
    have : 1 ≤ s * c := by linarith
    have h2 : c * s ≤ (1 - A) * s ^ 2 := by nlinarith [mul_pos hA1 hs]
    linarith
  have hp : 0 < A - c / s := by linarith
  have hq : A + c / s ≤ m := by
    rw [div_le_iff₀ (by linarith)] at hs3
    have : c / s ≤ m - A := by rw [div_le_iff₀ hs]; linarith
    linarith
  set ψ : ℝ → ℝ := fun u => (A * s ^ 2 - 1) / u - ((1 - A) * s ^ 2 - 1) / (1 - u) with hψ
  -- the slope at `A + d`
  have hd : ∀ d, 0 < A + d → A + d < 1 → ψ (A + d) = (-(s ^ 2 * d) - (1 - 2 * A) + 2 * d) / ((A + d) * (1 - (A + d))) := fun d h1 h2 => by
    have h3 : 1 - (A + d) ≠ 0 := by linarith
    simp only [hψ]; rw [div_sub_div _ _ h1.ne' h3]; congr 1; ring
  have hprod : ∀ u, A - c / s ≤ u → u ≤ A + c / s → c ^ 2 ≤ u * (1 - u) ∧ u * (1 - u) ≤ 1 / 4 := fun u h1 h2 => by
    have a1 : A ^ 2 ≤ u := by have : A - c = A ^ 2 := by rw [hc]; ring
                              linarith
    have a2 : (1 - A) ^ 2 ≤ 1 - u := by have : 1 - A - c = (1 - A) ^ 2 := by rw [hc]; ring
                                        linarith
    have := mul_le_mul a1 a2 (sq_nonneg _) (by linarith [sq_nonneg A])
    exact ⟨by rw [hc, mul_pow]; exact this, by nlinarith [sq_nonneg (u - 1 / 2)]⟩
  have esd : s ^ 2 * (c / s) = s * c := by field_simp
  have hc14 : c ≤ 1 / 4 := by rw [hc]; nlinarith [sq_nonneg (A - 1 / 2)]
  have hN : ∀ N u : ℝ, A - c / s ≤ u → u ≤ A + c / s → s * c / 2 ≤ N → N ≤ 3 / 2 * (s * c) → 2 * c * s ≤ N / (u * (1 - u)) ∧ N / (u * (1 - u)) ≤ 3 / (4 * c ^ 2) * (2 * c * s) := fun N u h1 h2 h3 h4 => by
    obtain ⟨k1, k2⟩ := hprod u h1 h2
    have k0 : 0 < u * (1 - u) := lt_of_lt_of_le (by positivity) k1
    constructor
    · rw [le_div_iff₀ k0]
      have := mul_le_mul_of_nonneg_left k2 (show 0 ≤ 2 * c * s by positivity)
      linarith
    · calc N / (u * (1 - u)) ≤ 3 / 2 * (s * c) / c ^ 2 := div_le_div₀ (by positivity) h4 (by positivity) k1
        _ = _ := by field_simp; ring
  obtain ⟨q1, q2⟩ := hN (s * c + (1 - 2 * A) - 2 * (c / s)) (A + c / s) (by linarith) le_rfl (by linarith) (by linarith)
  obtain ⟨p1, p2⟩ := hN (s * c - (1 - 2 * A) - 2 * (c / s)) (A - c / s) le_rfl (by linarith) (by linarith) (by linarith)
  have eq : ψ (A + c / s) = -((s * c + (1 - 2 * A) - 2 * (c / s)) / ((A + c / s) * (1 - (A + c / s)))) := by
    rw [hd _ (by linarith) (by linarith), esd, ← neg_div]; congr 1; ring
  have ep : ψ (A - c / s) = (s * c - (1 - 2 * A) - 2 * (c / s)) / ((A - c / s) * (1 - (A - c / s))) := by
    have := hd (-(c / s)) (by linarith) (by linarith)
    rw [← sub_eq_add_neg, mul_neg, esd] at this
    rw [this]; congr 1; ring
  have hanti : ∀ v w : ℝ, 0 < v → w < 1 → v ≤ w → ψ w ≤ ψ v := fun v w hv hw h =>
    sub_le_sub (div_le_div_of_nonneg_left (by linarith) hv h) (div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith))
  have hσ : 0 < 2 * c * s := by positivity
  have hfpos : ∀ t, 0 < t → t < 1 → 0 < betaDens (A * s ^ 2) ((1 - A) * s ^ 2) t := fun t ht ht1 => by
    simp only [betaDens, ht1, ite_true]; exact mul_pos (rpow_pos_of_pos ht _) (rpow_pos_of_pos (by linarith) _)
  have hnn : ∀ u > 0, 0 ≤ betaDens (A * s ^ 2) ((1 - A) * s ^ 2) u := fun u hu => by
    rcases lt_or_ge u 1 with h | h
    · exact (hfpos u hu h).le
    · simp [betaDens, not_lt.2 h]
  have ew : 2 * c * s * (c / s) = 2 * c ^ 2 := by field_simp
  have hK : 0 ≤ 2 * c ^ 2 * (2 * c * s) := by positivity
  have hK' : 0 < 3 / (4 * c ^ 2) := by positivity
  refine ⟨(m + 1) / 2, by linarith, ⟨hnn, ?_, fun t ht htm => hfpos t ht (by linarith), fun t ht htm => betaDens_slope ht (by linarith), fun t ht htm u hu => betaDens_below ha hb ht (by linarith) hu, hp, by linarith, by linarith, by linarith, hσ, by rw [ep]; exact p1, by rw [eq]; linarith, fun u hu1 hu2 => ?_, ?_, ?_⟩⟩
  · refine int_of_below (ψ := ψ (A + c / s)) (by rw [eq]; linarith) ?_ hnn fun u hu => betaDens_below ha hb (by linarith) (by linarith) hu
    refine Measurable.aestronglyMeasurable ?_
    exact Measurable.ite measurableSet_Iio (by fun_prop) measurable_const
  · have hu : 0 < u := hp.trans_le hu1
    have b1 := hanti _ u hp (by linarith) hu1
    have b2 := hanti u _ hu (by linarith) hu2
    rw [ep] at b1; rw [eq] at b2
    rw [add_mul, abs_le]; constructor <;> linarith
  · rw [sub_sub_cancel, ew]; exact ⟨le_rfl, by linarith⟩
  · rw [add_sub_cancel_left, ew]; exact ⟨le_rfl, by linarith⟩

end Surpyval.AdditiveMoreBaselines

#print axioms Surpyval.AdditiveMoreBaselines.gamma_peaked
#print axioms Surpyval.AdditiveMoreBaselines.inverse_peaked
#print axioms Surpyval.AdditiveMoreBaselines.beta_peaked
