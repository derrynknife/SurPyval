import SurpyvalProofs.OffsetsMixturesDigamma
import SurpyvalProofs.OffsetsMixturesInverseHand
import SurpyvalProofs.OffsetsMixturesNoBest
import SurpyvalProofs.OffsetsMixturesProfile

/-!
# A Gamma with an offset on exact failures

The last argument of the section on the cover in `docs/proofs/offsets_mixtures.rst`. `E` is the mean over the units, `w = x - γ` an age
from the offset, `A = E w`, `1 / H = E (1 / w)`, `τ = 1 - H / A`, `l k = log k - ψ k`.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetsMixturesGamma

open DirectMomentsCurve OffsetsMixturesDigamma OffsetsMixturesInverse OffsetsMixturesInverseHand OffsetsMixturesNoBest OffsetsMixturesProfile

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι] {x n : ι → ℝ} {x₁ : ℝ}

/-- The log-likelihood of a Gamma with the offset `γ`, the shape `k` and the rate `r` on failures at the ages `x`. -/
noncomputable def gaLik (x n : ι → ℝ) (γ k r : ℝ) : ℝ := ∑ i, n i * log (gamf k r (x i - γ))

noncomputable def wA (x n : ι → ℝ) (γ : ℝ) : ℝ := E n fun i => x i - γ
noncomputable def wM (x n : ι → ℝ) (γ : ℝ) : ℝ := E n fun i => log (x i - γ)
/-- `1 / H`. -/
noncomputable def wI (x n : ι → ℝ) (γ : ℝ) : ℝ := E n fun i => 1 / (x i - γ)
noncomputable def wI2 (x n : ι → ℝ) (γ : ℝ) : ℝ := E n fun i => 1 / (x i - γ) ^ 2
/-- `D` of the page. -/
noncomputable def gD (x n : ι → ℝ) (γ : ℝ) : ℝ := log (wA x n γ) - wM x n γ
/-- `H / A` and `τ`. -/
noncomputable def rat (x n : ι → ℝ) (γ : ℝ) : ℝ := 1 / (wA x n γ * wI x n γ)
noncomputable def tau (x n : ι → ℝ) (γ : ℝ) : ℝ := 1 - rat x n γ
/-- What the slope of the profile has the sign of. -/
noncomputable def gG (x n : ι → ℝ) (γ : ℝ) : ℝ := gD x n γ - ell (1 / tau x n γ)

lemma w_pos (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) (i : ι) : 0 < x i - γ := by linarith [h.first i]

lemma w_differ (h : Ages x n x₁) (γ : ℝ) : ∃ i, x i - γ ≠ E n fun i => x i - γ := by
  obtain ⟨i, hi⟩ := h.isAge
  refine ⟨i, ?_⟩
  have := mean_beyond h
  have e : (E n fun i => x i - γ) = E n x - γ := by simp only [sub_eq_add_neg, E_add, E_const h.total]
  rw [e, hi]; intro hc; linarith

lemma wA_is (h : Ages x n x₁) (γ : ℝ) : wA x n γ = E n x - γ := by simp only [wA, sub_eq_add_neg, E_add, E_const h.total]

lemma wA_pos (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 0 < wA x n γ := by rw [wA_is h]; linarith [mean_beyond h]

lemma wI_gap (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 1 / wA x n γ < wI x n γ :=
  sub_pos.mp (harmonic_gap h.pos (w_pos h hγ) (w_differ h γ) (wA_pos h hγ))

lemma wI_pos (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 0 < wI x n γ := (one_div_pos.mpr (wA_pos h hγ)).trans (wI_gap h hγ)

lemma rat_mem (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 0 < rat x n γ ∧ rat x n γ < 1 := by
  have hA := wA_pos h hγ
  have hI := wI_pos h hγ
  refine ⟨by unfold rat; positivity, ?_⟩
  rw [rat, div_lt_one (by positivity)]
  have := wI_gap h hγ
  rw [div_lt_iff₀ hA] at this; linarith

lemma tau_mem (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 0 < tau x n γ ∧ tau x n γ < 1 := by
  have := rat_mem h hγ; unfold tau; constructor <;> linarith

/-- The mean of the logs is below the log of the mean. -/
lemma gD_pos (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 0 < gD x n γ := by
  have hA := wA_pos h hγ
  have hw := w_pos h hγ
  have key : 0 < E n fun i => (x i - γ) / wA x n γ - 1 - log ((x i - γ) / wA x n γ) := by
    refine E_pos h.pos (fun i => ?_) ?_
    · have := log_le_sub_one_of_pos (div_pos (hw i) hA); linarith
    · obtain ⟨i, hi⟩ := w_differ h γ
      refine ⟨i, ?_⟩
      have := log_lt_sub_one_of_pos (div_pos (hw i) hA) fun hc => hi (by rw [div_eq_one_iff_eq hA.ne'] at hc; exact hc)
      linarith
  have e : (fun i => (x i - γ) / wA x n γ - 1 - log ((x i - γ) / wA x n γ)) =
      fun i => 1 / wA x n γ * (x i - γ) + ((-1 + log (wA x n γ)) + -1 * log (x i - γ)) := by
    funext i; rw [log_div (hw i).ne' hA.ne']; ring
  rw [e, E_add, E_mul, E_add, E_const h.total, E_mul] at key
  change 0 < 1 / wA x n γ * wA x n γ + (-1 + log (wA x n γ) + -1 * wM x n γ) at key
  rw [one_div_mul_cancel hA.ne'] at key
  unfold gD; linarith

/-! ## With the offset held -/

/-- The best value of a unit over the rate, less what does not depend on the shape. -/
noncomputable def cc (k : ℝ) : ℝ := k * log k - k - log (Gamma k)

noncomputable def ff (x n : ι → ℝ) (γ k : ℝ) : ℝ := cc k - k * gD x n γ - wM x n γ

lemma cc_slope {k : ℝ} (hk : 0 < k) : HasDerivAt cc (ell k) k := by
  have h : HasDerivAt cc (1 * log k + k * k⁻¹ - 1 - psi k) k :=
    (((hasDerivAt_id' k).mul (hasDerivAt_log hk.ne')).sub (hasDerivAt_id' k)).sub (hasDerivAt_logGamma hk)
  refine h.congr_deriv ?_
  rw [mul_inv_cancel₀ hk.ne', ell]; ring

lemma ff_slope {γ k : ℝ} (hk : 0 < k) : HasDerivAt (ff x n γ) (ell k - gD x n γ) k :=
  (((cc_slope hk).sub ((hasDerivAt_id' k).mul_const _)).sub_const _).congr_deriv (by ring)

lemma ff_concave (γ : ℝ) : ConcaveOn ℝ (Ioi 0) (ff x n γ) := by
  refine AntitoneOn.concaveOn_of_deriv (convex_Ioi 0) (fun k hk => (ff_slope hk).continuousAt.continuousWithinAt)
    (fun k hk => (ff_slope (interior_subset hk)).differentiableAt.differentiableWithinAt) fun a ha b hb hab => ?_
  rw [interior_Ioi] at ha hb
  rw [(ff_slope ha).deriv, (ff_slope hb).deriv]
  exact sub_le_sub_right (ell_facts.1.antitoneOn ha hb hab) _

/-- One shape has `l k = D`. -/
lemma shape_exists {D : ℝ} (hD : 0 < D) : ∃ k, 0 < k ∧ ell k = D := by
  obtain ⟨b, hb⟩ := ((ell_facts.2.1.eventually_lt_const hD).and (eventually_gt_atTop 0)).exists
  have ha : 0 < min (1 / (2 * D)) b := lt_min (by positivity) hb.2
  have h1 : D ≤ ell (min (1 / (2 * D)) b) := by
    refine le_trans ?_ (ell_facts.2.2.1 _ ha).le
    rw [le_div_iff₀ (by positivity)]
    have := min_le_left (1 / (2 * D)) b
    have h2 := mul_le_mul_of_nonneg_left this (by positivity : 0 ≤ D * 2)
    refine le_trans (le_of_eq (by ring)) (h2.trans (le_of_eq (by field_simp)))
  have hc : ContinuousOn ell (Icc (min (1 / (2 * D)) b) b) := fun k hk => (hasDerivAt_ell (ha.trans_le hk.1)).continuousAt.continuousWithinAt
  obtain ⟨k, hk, e⟩ := intermediate_value_Icc' (min_le_right _ _) hc ⟨hb.1.le, h1⟩
  exact ⟨k, ha.trans_le hk.1, e⟩

open Classical in
/-- The best shape with the offset held. -/
noncomputable def shape (x n : ι → ℝ) (γ : ℝ) : ℝ := if h : 0 < gD x n γ then (shape_exists h).choose else 1

lemma shape_is (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : 0 < shape x n γ ∧ ell (shape x n γ) = gD x n γ := by
  unfold shape
  rw [dite_eq_left (gD_pos h hγ)]
  exact (shape_exists (gD_pos h hγ)).choose_spec

lemma shape_best (h : Ages x n x₁) : OneBest (ff x n) (Iio x₁) (Ioi 0) (shape x n) := by
  intro γ hγ
  obtain ⟨h0, h1⟩ := shape_is h hγ
  refine ⟨h0, fun k hk hne => ?_⟩
  have hk' : 0 < k := hk
  rcases lt_or_gt_of_ne hne with hlt | hlt
  · refine strictMonoOn_of_hasDerivWithinAt_pos (convex_Ioc 0 (shape x n γ)) (fun t ht => (ff_slope ht.1).continuousAt.continuousWithinAt)
      (fun t ht => (ff_slope (interior_subset ht).1).hasDerivWithinAt) (fun t ht => ?_) ⟨hk', hlt.le⟩ ⟨h0, le_rfl⟩ hlt
    rw [interior_Ioc] at ht
    have := ell_facts.1 (show t ∈ Ioi 0 from ht.1) (show shape x n γ ∈ Ioi 0 from h0) ht.2
    linarith
  · refine strictAntiOn_of_hasDerivWithinAt_neg (convex_Ici (shape x n γ)) (fun t ht => (ff_slope (h0.trans_le ht)).continuousAt.continuousWithinAt)
      (fun t ht => (ff_slope (h0.trans_le (interior_subset ht))).hasDerivWithinAt) (fun t ht => ?_) self_mem_Ici hlt.le hlt
    rw [interior_Ici] at ht
    have ht' : shape x n γ < t := ht
    have := ell_facts.1 (show shape x n γ ∈ Ioi 0 from h0) (show t ∈ Ioi 0 from h0.trans ht') ht'
    linarith

/-- The log-likelihood, a unit at a time. -/
lemma gaLik_is (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    gaLik x n γ k r = (∑ i, n i) * (k * log r - log (Gamma k) + (k - 1) * wM x n γ - r * wA x n γ) := by
  have hw := w_pos h hγ
  have hG := Gamma_pos_of_pos hk
  have e : gaLik x n γ k r = (∑ i, n i) * E n fun i => (k * log r - log (Gamma k)) + ((k - 1) * log (x i - γ) + -r * (x i - γ)) := by
    rw [← sum_E h.total]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := hw i
    rw [gamf, ite_eq_right (not_le.mpr this), log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) (by positivity),
      log_div (by positivity) hG.ne', log_rpow hr, log_rpow this, log_exp]
    ring
  rw [e, E_add, E_const h.total, E_add, E_mul, E_mul]; unfold wM wA; ring

/-- At a given shape the best rate is the shape over the mean. -/
lemma rate_best (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) {k r : ℝ} (hk : 0 < k) (hr : 0 < r) :
    gaLik x n γ k (k / wA x n γ) = (∑ i, n i) * ff x n γ k ∧ (r ≠ k / wA x n γ → gaLik x n γ k r < (∑ i, n i) * ff x n γ k) := by
  have hA := wA_pos h hγ
  constructor
  · rw [gaLik_is h hγ hk (by positivity), log_div hk.ne' hA.ne', ff, cc, gD, div_mul_cancel₀ _ hA.ne']; ring
  · intro hne
    rw [gaLik_is h hγ hk hr]
    refine mul_lt_mul_of_pos_left ?_ h.total
    have ht : 0 < r * wA x n γ / k := by positivity
    have h1 := log_lt_sub_one_of_pos ht fun hc => hne (by rw [eq_div_iff hA.ne']; field_simp at hc; exact hc)
    rw [log_div (by positivity) hk.ne', log_mul hr.ne' hA.ne'] at h1
    have h2 := mul_lt_mul_of_pos_left h1 hk
    have e : k * (r * wA x n γ / k - 1) = r * wA x n γ - k := by field_simp
    rw [e] at h2
    unfold ff cc gD; linarith

/-- The best log-likelihood of a unit with the offset held. -/
noncomputable def best (x n : ι → ℝ) (γ : ℝ) : ℝ := ff x n γ (shape x n γ)

/-- **A Gamma on exact failures** (offsets_mixtures.rst): at a given offset one shape and rate are best: `log k - ψ k = D`, and the rate is the
shape over the mean. -/
theorem gamma_held_best (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) :
    0 < shape x n γ ∧ log (shape x n γ) - psi (shape x n γ) = gD x n γ ∧
      gaLik x n γ (shape x n γ) (shape x n γ / wA x n γ) = (∑ i, n i) * best x n γ ∧
      ∀ k r, 0 < k → 0 < r → (k, r) ≠ (shape x n γ, shape x n γ / wA x n γ) → gaLik x n γ k r < (∑ i, n i) * best x n γ := by
  obtain ⟨h0, h1⟩ := shape_is h hγ
  refine ⟨h0, h1, (rate_best h hγ h0 one_pos).1, fun k r hk hr hne => ?_⟩
  by_cases hr' : r = k / wA x n γ
  · have hk' : k ≠ shape x n γ := fun hc => hne (by rw [hr', hc])
    rw [hr', (rate_best h hγ hk hr).1]
    exact mul_lt_mul_of_pos_left ((shape_best h γ hγ).2 k hk hk') h.total
  · exact ((rate_best h hγ hk hr).2 hr').trans_le (mul_le_mul_of_nonneg_left ((shape_best h).le hγ hk) h.total.le)

/-! ## The slope in the offset -/

lemma w_slope (i : ι) (γ : ℝ) : HasDerivAt (fun γ => x i - γ) (-1) γ := by simpa using (hasDerivAt_id' γ).const_sub (x i)

lemma wA_slope (h : Ages x n x₁) (γ : ℝ) : HasDerivAt (wA x n) (-1) γ := by
  have : wA x n = fun γ => E n x - γ := funext (wA_is h)
  rw [this]; simpa using (hasDerivAt_id' γ).const_sub (E n x)

lemma wM_slope (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : HasDerivAt (wM x n) (-wI x n γ) γ := by
  have := E_slope (n := n) (g := fun i γ => log (x i - γ)) (g' := fun i γ => -1 * (1 / (x i - γ))) fun i =>
    ((w_slope i γ).log (w_pos h hγ i).ne').congr_deriv (by ring)
  rw [E_mul] at this
  exact this.congr_deriv (by unfold wI; ring)

lemma wI_slope (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : HasDerivAt (wI x n) (wI2 x n γ) γ := by
  refine E_slope (n := n) (g := fun i γ => 1 / (x i - γ)) (g' := fun i γ => 1 / (x i - γ) ^ 2) fun i => ?_
  have h0 := (w_pos h hγ i).ne'
  exact ((hasDerivAt_const γ (1 : ℝ)).div (w_slope i γ) h0).congr_deriv (by ring)

lemma gD_slope (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : HasDerivAt (gD x n) (wI x n γ - 1 / wA x n γ) γ :=
  (((wA_slope h γ).log (wA_pos h hγ).ne').sub (wM_slope h hγ)).congr_deriv (by ring)

lemma continuousOn_of_slope {f f' : ℝ → ℝ} (hf : ∀ γ < x₁, HasDerivAt f (f' γ) γ) : ContinuousOn f (Iio x₁) :=
  fun γ hγ => (hf γ hγ).continuousAt.continuousWithinAt

lemma shape_moves (h : Ages x n x₁) : ContinuousOn (shape x n) (Iio x₁) := by
  refine best_moves isOpen_Iio isOpen_Ioi ?_ (fun γ _ => ff_concave γ) (shape_best h)
  have c1 : ContinuousOn cc (Ioi 0) := fun k hk => (cc_slope hk).continuousAt.continuousWithinAt
  have c2 := continuousOn_of_slope fun γ hγ => gD_slope h hγ
  have c3 := continuousOn_of_slope fun γ hγ => wM_slope h hγ
  have m1 : MapsTo Prod.fst (Iio x₁ ×ˢ Ioi (0 : ℝ)) (Iio x₁) := fun q hq => hq.1
  have m2 : MapsTo Prod.snd (Iio x₁ ×ˢ Ioi (0 : ℝ)) (Ioi 0) := fun q hq => hq.2
  exact ((c1.comp continuousOn_snd m2).sub (continuousOn_snd.mul (c2.comp continuousOn_fst m1))).sub (c3.comp continuousOn_fst m1)

/-- "The slope of the log-likelihood in the offset" at the best shape and rate is `k / A - (k - 1) / H` a unit, and that is the slope of the best
value. -/
theorem gamma_offset_slope (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) :
    HasDerivAt (best x n) (shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ) γ := by
  have c2 := continuousOn_of_slope fun γ hγ => wI_slope h hγ
  have c3 : ContinuousOn (fun γ => 1 / wA x n γ) (Iio x₁) := fun γ hγ =>
    (continuousAt_const.div (wA_slope h γ).continuousAt (wA_pos h hγ).ne').continuousWithinAt
  have m1 : MapsTo Prod.fst (Iio x₁ ×ˢ Ioi (0 : ℝ)) (Iio x₁) := fun q hq => hq.1
  refine (offset_profile_value_slope (f := ff x n) (f' := fun γ k => -(k * (wI x n γ - 1 / wA x n γ)) + wI x n γ) isOpen_Iio isOpen_Ioi (fun γ hγ k _ => ?_)
    ?_ (shape_best h) (shape_moves h) hγ).congr_deriv (by ring)
  · exact ((((gD_slope h hγ).const_mul k).const_sub (cc k)).sub (wM_slope h hγ)).congr_deriv (by ring)
  · exact ((continuousOn_snd.mul ((c2.comp continuousOn_fst m1).sub (c3.comp continuousOn_fst m1))).neg).add (c2.comp continuousOn_fst m1)

lemma compare (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) :
    (0 < shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ ↔ shape x n γ < 1 / tau x n γ) ∧
      (shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ = 0 ↔ shape x n γ = 1 / tau x n γ) := by
  have hA := wA_pos h hγ
  have hI := wI_pos h hγ
  obtain ⟨t0, -⟩ := tau_mem h hγ
  have e : shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ = wI x n γ * (1 - shape x n γ * tau x n γ) := by
    unfold tau rat; field_simp; ring
  rw [e, lt_div_iff₀ t0, eq_div_iff t0.ne']
  constructor
  · rw [mul_pos_iff_of_pos_left hI, sub_pos]
  · rw [mul_eq_zero, or_iff_right hI.ne', sub_eq_zero, eq_comm]

/-- The slope is above 0 exactly where `k < 1 / τ`, and so exactly where `D > l (1 / τ)`; and 0 exactly where they are the same. -/
theorem gamma_slope_sign (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) :
    (0 < shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ ↔ 0 < gG x n γ) ∧
      (shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ = 0 ↔ gG x n γ = 0) := by
  obtain ⟨c1, c2⟩ := compare h hγ
  obtain ⟨h0, h1⟩ := shape_is h hγ
  obtain ⟨t0, -⟩ := tau_mem h hγ
  have ht : 1 / tau x n γ ∈ Ioi (0 : ℝ) := one_div_pos.mpr t0
  rw [c1, c2, gG, ← h1, sub_pos, sub_eq_zero]
  exact ⟨(ell_facts.1.lt_iff_gt ht h0).symm, (ell_facts.1.injOn.eq_iff h0 ht).symm⟩

/-- A peak in all three parameters is a peak of the best value, with the best shape and rate; the slope is 0 there. -/
theorem gamma_peak (h : Ages x n x₁) {γ k r : ℝ} (hγ : γ < x₁) (hk : 0 < k) (hr : 0 < r) :
    IsLocalMax (fun q : ℝ × ℝ × ℝ => gaLik x n q.1 q.2.1 q.2.2) (γ, k, r) ↔
      k = shape x n γ ∧ r = shape x n γ / wA x n γ ∧ IsLocalMax (best x n) γ := by
  have hA := wA_pos h hγ
  have hN := h.total
  obtain ⟨h0, h1⟩ := shape_is h hγ
  constructor
  · intro hm
    -- in the rate
    have hr' : r = k / wA x n γ := by
      have m1 : IsLocalMax (fun r => (∑ i, n i) * (k * log r - log (Gamma k) + (k - 1) * wM x n γ - r * wA x n γ)) r := by
        have t : Tendsto (fun r' : ℝ => (γ, k, r')) (𝓝 r) (𝓝 (γ, k, r)) := (by fun_prop : Continuous fun r' : ℝ => (γ, k, r')).tendsto r
        filter_upwards [t.eventually hm, Ioi_mem_nhds hr] with r' h2 hr2
        rw [← gaLik_is h hγ hk hr, ← gaLik_is h hγ hk hr2]; exact h2
      have d := ((((((hasDerivAt_log hr.ne').const_mul k).sub_const (log (Gamma k))).add_const ((k - 1) * wM x n γ)).sub
        ((hasDerivAt_id' r).mul_const (wA x n γ))).const_mul (∑ i, n i))
      have := m1.hasDerivAt_eq_zero d
      rw [mul_eq_zero, or_iff_right hN.ne', one_mul, sub_eq_zero] at this
      rw [eq_div_iff hA.ne']; field_simp at this; linarith
    -- and in the shape
    have hk' : k = shape x n γ := by
      have m2 : IsLocalMax (ff x n γ) k := by
        have t : Tendsto (fun k' : ℝ => (γ, k', k' / wA x n γ)) (𝓝 k) (𝓝 (γ, k, r)) := by
          rw [hr']; exact (by fun_prop : Continuous fun k' : ℝ => (γ, k', k' / wA x n γ)).tendsto k
        filter_upwards [t.eventually hm, Ioi_mem_nhds hk] with k' h2 hk2
        have h2 : gaLik x n γ k' (k' / wA x n γ) ≤ gaLik x n γ k r := h2
        rw [hr', (rate_best h hγ hk hr).1, (rate_best h hγ hk2 hr).1] at h2
        exact le_of_mul_le_mul_left h2 hN
      have := m2.hasDerivAt_eq_zero (ff_slope hk)
      exact ell_facts.1.injOn hk h0 (by rw [h1]; linarith)
    refine ⟨hk', by rw [hr', hk'], ?_⟩
    have c := (shape_moves h).continuousAt (Iio_mem_nhds hγ)
    have t : Tendsto (fun γ' => (γ', shape x n γ', shape x n γ' / wA x n γ')) (𝓝 γ) (𝓝 (γ, k, r)) := by
      rw [hr', hk']
      exact (continuousAt_id.prodMk (c.prodMk (c.div (wA_slope h γ).continuousAt hA.ne'))).tendsto
    filter_upwards [t.eventually hm, Iio_mem_nhds hγ] with γ' h2 hγ2
    have h2 : gaLik x n γ' (shape x n γ') (shape x n γ' / wA x n γ') ≤ gaLik x n γ k r := h2
    rw [hr', hk', (gamma_held_best h hγ).2.2.1, (gamma_held_best h hγ2).2.2.1] at h2
    exact le_of_mul_le_mul_left h2 hN
  · rintro ⟨rfl, rfl, hm⟩
    have t : Tendsto (fun q : ℝ × ℝ × ℝ => q.1) (𝓝 (γ, shape x n γ, shape x n γ / wA x n γ)) (𝓝 γ) := continuous_fst.tendsto _
    have o : IsOpen {q : ℝ × ℝ × ℝ | q.1 < x₁ ∧ 0 < q.2.1 ∧ 0 < q.2.2} := (isOpen_Iio (a := x₁)).prod ((isOpen_Ioi (a := (0 : ℝ))).prod (isOpen_Ioi (a := (0 : ℝ))))
    filter_upwards [t.eventually hm, o.mem_nhds ⟨hγ, hk, hr⟩] with q h2 hq
    change gaLik x n q.1 q.2.1 q.2.2 ≤ gaLik x n γ (shape x n γ) (shape x n γ / wA x n γ)
    rw [(gamma_held_best h hγ).2.2.1]
    refine le_trans ?_ (mul_le_mul_of_nonneg_left h2 hN.le)
    by_cases he : (q.2.1, q.2.2) = (shape x n q.1, shape x n q.1 / wA x n q.1)
    · have e1 : q.2.1 = shape x n q.1 := congrArg Prod.fst he
      have e2 : q.2.2 = shape x n q.1 / wA x n q.1 := congrArg Prod.snd he
      rw [e1, e2, (gamma_held_best h hq.1).2.2.1]
    · exact ((gamma_held_best h hq.1).2.2.2 _ _ hq.2.1 hq.2.2 he).le

/-- So a peak has `D = l (1 / τ)`. -/
theorem gamma_peak_zero (h : Ages x n x₁) {γ k r : ℝ} (hγ : γ < x₁) (hk : 0 < k) (hr : 0 < r)
    (hm : IsLocalMax (fun q : ℝ × ℝ × ℝ => gaLik x n q.1 q.2.1 q.2.2) (γ, k, r)) : gG x n γ = 0 :=
  (gamma_slope_sign h hγ).2.mp (((gamma_peak h hγ hk hr).mp hm).2.2.hasDerivAt_eq_zero (gamma_offset_slope h hγ))

end Surpyval.OffsetsMixturesGamma

#print axioms Surpyval.OffsetsMixturesGamma.gamma_held_best
#print axioms Surpyval.OffsetsMixturesGamma.gamma_offset_slope
#print axioms Surpyval.OffsetsMixturesGamma.gamma_slope_sign
#print axioms Surpyval.OffsetsMixturesGamma.gamma_peak
#print axioms Surpyval.OffsetsMixturesGamma.gamma_peak_zero
