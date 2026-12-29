import SurpyvalProofs.OffsetsMixturesGamma

/-!
# A Gamma with an offset: `J`, the cells, and next to the first age

The rest of "A Gamma on exact failures" of `docs/proofs/offsets_mixtures.rst`.
-/

open Set Filter Topology Real

namespace Surpyval.OffsetsMixturesGammaEnd

open DirectMomentsCurve OffsetsMixturesDigamma OffsetsMixturesInverse OffsetsMixturesInverseHand OffsetsMixturesGamma

variable {ι : Type*} [Fintype ι] {x n : ι → ℝ} {x₁ : ℝ}

/-! ## Next to the first age -/

lemma E_le (hN : 0 < ∑ i, n i) (hn : ∀ i, 0 < n i) {g g' : ι → ℝ} (h : ∀ i, g i ≤ g' i) : E n g ≤ E n g' :=
  div_le_div_of_nonneg_right (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (h i) (hn i).le) hN.le

lemma share_le (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : share x n x₁ ≤ (x₁ - γ) * wI x n γ := by
  classical
  have hv : 0 < x₁ - γ := sub_pos.mpr hγ
  unfold wI share
  rw [← E_mul]
  refine E_le h.total h.pos fun i => ?_
  have := w_pos h hγ i
  split_ifs with hi
  · rw [hi]; field_simp; rfl
  · positivity

lemma second_le (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : (x₁ - γ) * wI2 x n γ ≤ wI x n γ ∧ wI x n γ ^ 2 ≤ wI2 x n γ := by
  constructor
  · unfold wI wI2
    rw [← E_mul]
    refine E_le h.total h.pos fun i => ?_
    have := w_pos h hγ i
    have h1 := h.first i
    rw [mul_one_div, div_le_div_iff₀ (by positivity) this]
    nlinarith
  · have : 0 ≤ E n fun i => (1 / (x i - γ) - wI x n γ) ^ 2 :=
      div_nonneg (Finset.sum_nonneg fun i _ => mul_nonneg (h.pos i).le (sq_nonneg _)) h.total.le
    have e : (fun i => (1 / (x i - γ) - wI x n γ) ^ 2) = fun i => 1 / (x i - γ) ^ 2 + (-(2 * wI x n γ) * (1 / (x i - γ)) + wI x n γ ^ 2) := by
      funext i; rw [← one_div_pow]; ring
    rw [e, E_add, E_add, E_mul, E_const h.total] at this
    change 0 ≤ wI2 x n γ + (-(2 * wI x n γ) * wI x n γ + wI x n γ ^ 2) at this
    linarith

/-- `τ` rises to the first age, by its share `H / A` at most when `v` falls by its own. -/
lemma tau_slope (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) : ∃ t', HasDerivAt (tau x n) t' γ ∧ 0 ≤ t' ∧ (x₁ - γ) * t' ≤ rat x n γ := by
  have hA := wA_pos h hγ
  have hI := wI_pos h hγ
  have hv : 0 < x₁ - γ := sub_pos.mpr hγ
  obtain ⟨r0, -⟩ := rat_mem h hγ
  obtain ⟨s1, s2⟩ := second_le h hγ
  have hd : HasDerivAt (tau x n) (rat x n γ * (wI2 x n γ / wI x n γ - 1 / wA x n γ)) γ := by
    have := ((hasDerivAt_const γ (1 : ℝ)).div ((wA_slope h γ).mul (wI_slope h hγ)) (mul_pos hA hI).ne').const_sub 1
    refine this.congr_deriv ?_
    simp only [Pi.mul_apply, rat]; field_simp; ring
  have g := wI_gap h hγ
  have h1 : wI x n γ ≤ wI2 x n γ / wI x n γ := by rw [le_div_iff₀ hI]; linarith
  refine ⟨_, hd, mul_nonneg r0.le (by linarith), ?_⟩
  have h2 : (x₁ - γ) * (wI2 x n γ / wI x n γ - 1 / wA x n γ) ≤ 1 := by
    have : (x₁ - γ) * (wI2 x n γ / wI x n γ) ≤ 1 := by rw [← mul_div_assoc, div_le_one hI]; exact s1
    have h3 : 0 < (x₁ - γ) * (1 / wA x n γ) := by positivity
    linarith
  calc (x₁ - γ) * (rat x n γ * (wI2 x n γ / wI x n γ - 1 / wA x n γ)) = rat x n γ * ((x₁ - γ) * (wI2 x n γ / wI x n γ - 1 / wA x n γ)) := by ring
    _ ≤ rat x n γ * 1 := mul_le_mul_of_nonneg_left h2 r0.le
    _ = _ := mul_one _

/-- "As they are from there on": `v / A` and `H / A` fall to the first age. -/
lemma nearer (h : Ages x n x₁) {γ₀ γ : ℝ} (h0 : γ₀ ≤ γ) (hγ : γ < x₁) :
    (x₁ - γ) / wA x n γ ≤ (x₁ - γ₀) / wA x n γ₀ ∧ rat x n γ ≤ rat x n γ₀ := by
  constructor
  · rw [div_le_div_iff₀ (wA_pos h hγ) (wA_pos h (h0.trans_lt hγ)), wA_is h, wA_is h]
    nlinarith [mean_beyond h]
  · have m : MonotoneOn (tau x n) (Iio x₁) := by
      refine monotoneOn_of_deriv_nonneg (convex_Iio x₁) (fun γ hγ => ?_) (fun γ hγ => ?_) fun γ hγ => ?_
      · obtain ⟨t', h1, -⟩ := tau_slope h hγ; exact h1.continuousAt.continuousWithinAt
      · obtain ⟨t', h1, -⟩ := tau_slope h (interior_subset hγ); exact h1.differentiableAt.differentiableWithinAt
      · obtain ⟨t', h1, h2, -⟩ := tau_slope h (interior_subset hγ); rw [h1.deriv]; exact h2
    have := m (show γ₀ ∈ Iio x₁ from h0.trans_lt hγ) (show γ ∈ Iio x₁ from hγ) h0
    unfold tau at this; linarith

/-- With `q = -log v`, `v` the distance from the offset to the first age, `D - l (1 / τ)` rises with `q` by more than `f / 4`, where `v / A` and
`H / A` are at most `f / 4`. (The slope in `q` is `v` times that in the offset.) -/
theorem gamma_near_first (h : Ages x n x₁) {γ : ℝ} (hγ : γ < x₁) (h1 : (x₁ - γ) / wA x n γ ≤ share x n x₁ / 4) (h2 : rat x n γ ≤ share x n x₁ / 4) :
    ∃ g', HasDerivAt (gG x n) g' γ ∧ share x n x₁ / 4 < (x₁ - γ) * g' := by
  have hv : 0 < x₁ - γ := sub_pos.mpr hγ
  have hf := share_pos h
  obtain ⟨t0, t1⟩ := tau_mem h hγ
  obtain ⟨t', ht, h3, h4⟩ := tau_slope h hγ
  have hk : 0 < 1 / tau x n γ := one_div_pos.mpr t0
  have hi : HasDerivAt (fun γ => 1 / tau x n γ) (-t' / tau x n γ ^ 2) γ :=
    ((hasDerivAt_const γ (1 : ℝ)).div ht t0.ne').congr_deriv (by ring)
  have he := (hasDerivAt_ell hk).comp γ hi
  refine ⟨_, (gD_slope h hγ).sub he, ?_⟩
  -- `l (1 / τ)` changes with `τ` by at most `2 / 3`
  set k := 1 / tau x n γ with hkdef
  have hk1 : 1 ≤ k := by rw [hkdef, le_div_iff₀ t0]; linarith
  have b := (sQ_facts hk).2.2
  have e : -(1 / (2 * k ^ 2) + sQ k) * (-t' / tau x n γ ^ 2) = t' * (1 / 2 + k ^ 2 * sQ k) := by
    have : tau x n γ = 1 / k := by rw [hkdef, one_div_one_div]
    rw [this]; field_simp
  have b2 : k ^ 2 * sQ k ≤ 1 / 6 := by
    have := mul_lt_mul_of_pos_left b (pow_pos hk 2)
    refine this.le.trans ?_
    have e : k ^ 2 * (1 / 6 / k ^ 3) = 1 / 6 * (1 / k) := by field_simp
    rw [e]
    have : 1 / k ≤ 1 := by rw [div_le_one hk]; exact hk1
    linarith
  have b3 : (x₁ - γ) * (t' * (1 / 2 + k ^ 2 * sQ k)) ≤ share x n x₁ / 4 * (2 / 3) := by
    rw [← mul_assoc]
    refine mul_le_mul (h4.trans h2) (by linarith) ?_ (by linarith)
    have : 0 < sQ k := (sQ_facts hk).2.1
    positivity
  have s := share_le h hγ
  rw [e, mul_sub, mul_sub, mul_one_div]
  linarith

/-- So it "passes 0 once at most, from below, so there is no peak there": from an offset `γ₀` on at which `v / A` and `H / A` are at most
`f / 4`, `D - l (1 / τ)` rises, and no point there is a peak, whatever its shape and rate. -/
theorem gamma_no_peak_near_first (h : Ages x n x₁) {γ₀ : ℝ} (h1 : (x₁ - γ₀) / wA x n γ₀ ≤ share x n x₁ / 4)
    (h2 : rat x n γ₀ ≤ share x n x₁ / 4) :
    StrictMonoOn (gG x n) (Ico γ₀ x₁) ∧ ∀ γ ∈ Ico γ₀ x₁, ∀ k r, 0 < k → 0 < r →
      ¬IsLocalMax (fun q : ℝ × ℝ × ℝ => gaLik x n q.1 q.2.1 q.2.2) (γ, k, r) := by
  have near (γ : ℝ) (hγ : γ ∈ Ico γ₀ x₁) : ∃ g', HasDerivAt (gG x n) g' γ ∧ 0 < g' := by
    obtain ⟨a, b⟩ := nearer h hγ.1 hγ.2
    obtain ⟨g', d, p⟩ := gamma_near_first h hγ.2 (a.trans h1) (b.trans h2)
    refine ⟨g', d, ?_⟩
    have := (by have := share_pos h; positivity : 0 < share x n x₁ / 4).trans p
    exact (mul_pos_iff_of_pos_left (sub_pos.mpr hγ.2)).mp this
  have mono : StrictMonoOn (gG x n) (Ico γ₀ x₁) := by
    refine strictMonoOn_of_deriv_pos (convex_Ico γ₀ x₁) (fun γ hγ => ?_) fun γ hγ => ?_
    · obtain ⟨g', d, -⟩ := near γ hγ; exact d.continuousAt.continuousWithinAt
    · obtain ⟨g', d, p⟩ := near γ (interior_subset hγ); rw [d.deriv]; exact p
  refine ⟨mono, fun γ hγ k r hk hr hm => ?_⟩
  have z := gamma_peak_zero h hγ.2 hk hr hm
  have m := ((gamma_peak h hγ.2 hk hr).mp hm).2.2
  -- the best value rises after `γ`
  obtain ⟨b, hb, hb2⟩ := (mem_nhds_iff_exists_Ioo_subset.mp (inter_mem m (Iio_mem_nhds hγ.2)))
  obtain ⟨c, hc1, hc2⟩ := exists_between (show γ < min hb x₁ from lt_min hb2.1.2 hγ.2)
  have rise : StrictMonoOn (best x n) (Icc γ c) := by
    have lt (t : ℝ) (ht : t ∈ Icc γ c) : t < x₁ := ht.2.trans_lt (hc2.trans_le (min_le_right _ _))
    refine strictMonoOn_of_deriv_pos (convex_Icc γ c) (fun t ht => (gamma_offset_slope h (lt t ht)).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    have ht' := Ioo_subset_Icc_self ht
    rw [(gamma_offset_slope h (lt t ht')).deriv, (gamma_slope_sign h (lt t ht')).1, ← z]
    exact mono hγ ⟨hγ.1.trans ht.1.le, lt t ht'⟩ ht.1
  have h3 := rise (left_mem_Icc.mpr hc1.le) (right_mem_Icc.mpr hc1.le) hc1
  have h4 : best x n c ≤ best x n γ := (hb2.2 ⟨hb2.1.1.trans hc1, hc2.trans_le (min_le_left _ _)⟩).1
  linarith

/-- There is such an offset. -/
theorem gamma_near_exists (h : Ages x n x₁) : ∃ γ₀ < x₁, (x₁ - γ₀) / wA x n γ₀ ≤ share x n x₁ / 4 ∧ rat x n γ₀ ≤ share x n x₁ / 4 := by
  have hf := share_pos h
  have hc := sub_pos.mpr (mean_beyond h)
  set c := E n x - x₁
  set f := share x n x₁
  set v := min (f / 4 * c) (f / 4 * (f * c)) with hvdef
  have hv : 0 < v := lt_min (by positivity) (by positivity)
  have hγ : x₁ - v < x₁ := by linarith
  have hA := wA_pos h hγ
  have hI := wI_pos h hγ
  have hcA : c ≤ wA x n (x₁ - v) := by rw [wA_is h]; linarith
  have e : x₁ - (x₁ - v) = v := by ring
  refine ⟨x₁ - v, hγ, ?_, ?_⟩
  · rw [e, div_le_iff₀ hA]
    exact (min_le_left _ _).trans (mul_le_mul_of_nonneg_left hcA (by positivity))
  · have s := share_le h hγ
    rw [e] at s
    change f ≤ _ at s
    rw [rat, div_le_iff₀ (by positivity)]
    have h1 : v * wI x n (x₁ - v) ≤ f / 4 * (f * c) * wI x n (x₁ - v) := mul_le_mul_of_nonneg_right (min_le_right _ _) hI.le
    have h2 : f * 1 ≤ f * (f / 4 * (c * wI x n (x₁ - v))) := by linarith
    have h3 := le_of_mul_le_mul_left h2 hf
    refine h3.trans (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hcA hI.le) (by positivity))

/-! ## `J` and the cells -/

/-- `τ` in the coordinate `s`. -/
noncomputable def tauS (n d : ι → ℝ) (s : ℝ) : ℝ := s ^ 2 * pC n d s / (1 + s ^ 2 * pC n d s)

/-- `J` of the page. -/
noncomputable def pJ (n d : ι → ℝ) (s : ℝ) : ℝ := pD n d s / s ^ 2 - Lam (tauS n d s) * (pC n d s / (1 + s ^ 2 * pC n d s))

lemma in_s (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) :
    gD x n (offsetAt x n x₁ s) = pD n (d x n x₁) s ∧ tau x n (offsetAt x n x₁ s) = tauS n (d x n x₁) s := by
  have hN := h.total
  have hc := sub_pos.mpr (mean_beyond h)
  set c := E n x - x₁ with hcdef
  have hs' : s ∈ Ico (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have hs0 := hs.1
  have w_is (i : ι) : x i - offsetAt x n x₁ s = c / s * (1 + s * d x n x₁ i) := by
    have : x i - E n x = c * d x n x₁ i := by rw [d, ← hcdef]; field_simp
    unfold offsetAt; rw [← hcdef]; field_simp; linear_combination s * this
  have hA : wA x n (offsetAt x n x₁ s) = c / s := by
    unfold wA; simp only [w_is, E_mul, E_add, E_const hN, d_mean h]; ring
  have e1 : wM x n (offsetAt x n x₁ s) = log c - log s - pD n (d x n x₁) s := by
    have : (fun i => log (x i - offsetAt x n x₁ s)) = fun i => (log c - log s) + log (1 + s * d x n x₁ i) := by
      funext i; rw [w_is, log_mul (div_pos hc hs0).ne' (one_add_pos h hs' i).ne', log_div hc.ne' hs0.ne']
    rw [wM, this, E_add, E_const hN, pD]; ring
  have e2 : wI x n (offsetAt x n x₁ s) = s / c * (1 + s ^ 2 * pC n (d x n x₁) s) := by
    have : (fun i => 1 / (x i - offsetAt x n x₁ s)) =
        fun i => s / c + (-(s ^ 2 / c) * d x n x₁ i + s ^ 3 / c * (d x n x₁ i ^ 2 / (1 + s * d x n x₁ i))) := by
      funext i
      have := (one_add_pos h hs' i).ne'
      rw [w_is]; field_simp; ring
    rw [wI, this, E_add, E_const hN, E_add, E_mul, E_mul, d_mean h, pC]; ring
  have hC := pC_pos h hs'
  constructor
  · rw [gD, hA, e1, log_div hc.ne' hs0.ne']; ring
  · rw [tau, rat, hA, e2, tauS]; field_simp; ring

/-- The slope of the best log-likelihood in the offset is above 0 exactly where `J > 0`, and 0 exactly where `J = 0`. -/
theorem gamma_slope_J (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) :
    let γ := offsetAt x n x₁ s
    HasDerivAt (best x n) (shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ) γ ∧
      (0 < shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ ↔ 0 < pJ n (d x n x₁) s) ∧
      (shape x n γ / wA x n γ - (shape x n γ - 1) * wI x n γ = 0 ↔ pJ n (d x n x₁) s = 0) := by
  intro γ
  have hγ := offsetAt_lt h hs
  have hs0 := hs.1
  have hC := pC_pos h ⟨hs.1.le, hs.2⟩
  obtain ⟨e1, e2⟩ := in_s h hs
  have ht : 0 < tauS n (d x n x₁) s := by unfold tauS; positivity
  have e : gG x n γ = s ^ 2 * pJ n (d x n x₁) s := by
    rw [gG, e1, e2, pJ, Lam]
    have : tauS n (d x n x₁) s = s ^ 2 * (pC n (d x n x₁) s / (1 + s ^ 2 * pC n (d x n x₁) s)) := by unfold tauS; ring
    have h2 : s ^ 2 * (ell (1 / tauS n (d x n x₁) s) / tauS n (d x n x₁) s * (pC n (d x n x₁) s / (1 + s ^ 2 * pC n (d x n x₁) s))) = ell (1 / tauS n (d x n x₁) s) := by
      rw [div_mul_eq_mul_div, ← mul_div_assoc, div_eq_iff ht.ne', mul_left_comm, ← this]
    rw [mul_sub, h2]; field_simp
  obtain ⟨a, b⟩ := gamma_slope_sign h hγ
  refine ⟨gamma_offset_slope h hγ, ?_, ?_⟩
  · rw [a, e, mul_pos_iff_of_pos_left (by positivity)]
  · rw [b, e, mul_eq_zero, or_iff_right (by positivity)]

lemma J_slope {D C L : ℝ → ℝ} {c' m s : ℝ} (hs : 0 < s) (hC0 : 0 < C s) (hD : HasDerivAt D (s * C s) s) (hC : HasDerivAt C c' s)
    (hL : HasDerivAt L m (s ^ 2 * C s / (1 + s ^ 2 * C s))) :
    HasDerivAt (fun s => D s / s ^ 2 - L (s ^ 2 * C s / (1 + s ^ 2 * C s)) * (C s / (1 + s ^ 2 * C s)))
      (C s / s - 2 * D s / s ^ 3 - (m * ((2 * s * C s + s ^ 2 * c') / (1 + s ^ 2 * C s) ^ 2) * (C s / (1 + s ^ 2 * C s)) +
        L (s ^ 2 * C s / (1 + s ^ 2 * C s)) * ((c' - 2 * s * C s ^ 2) / (1 + s ^ 2 * C s) ^ 2))) s := by
  have hp : HasDerivAt (fun s : ℝ => s ^ 2) (2 * s) s := by simpa using hasDerivAt_pow 2 s
  have h3 : HasDerivAt (fun s => s ^ 2 * C s) (2 * s * C s + s ^ 2 * c') s := hp.mul hC
  have h4 : HasDerivAt (fun s => 1 + s ^ 2 * C s) (2 * s * C s + s ^ 2 * c') s := h3.const_add 1
  have h0 : 1 + s ^ 2 * C s ≠ 0 := by positivity
  have ht : HasDerivAt (fun s => s ^ 2 * C s / (1 + s ^ 2 * C s)) ((2 * s * C s + s ^ 2 * c') / (1 + s ^ 2 * C s) ^ 2) s :=
    (h3.div h4 h0).congr_deriv (by congr 1; ring)
  have hu : HasDerivAt (fun s => C s / (1 + s ^ 2 * C s)) ((c' - 2 * s * C s ^ 2) / (1 + s ^ 2 * C s) ^ 2) s :=
    (hC.div h4 h0).congr_deriv (by congr 1; ring)
  have hl : HasDerivAt (fun s => L (s ^ 2 * C s / (1 + s ^ 2 * C s))) (m * ((2 * s * C s + s ^ 2 * c') / (1 + s ^ 2 * C s) ^ 2)) s := hL.comp s ht
  have hd : HasDerivAt (fun s => D s / s ^ 2) (C s / s - 2 * D s / s ^ 3) s :=
    (hD.div hp (by positivity)).congr_deriv (by field_simp)
  exact hd.sub (hl.mul hu)

/-- "That bounds `J'` on cells": the slope of `J`, with a number `m` between `1 / 12 - τ² / 40` and `1 / 12`. -/
theorem gamma_J_slope (h : Ages x n x₁) {s : ℝ} (hs : s ∈ Ioo (0 : ℝ) 1) :
    ∃ m, 1 / 12 - tauS n (d x n x₁) s ^ 2 / 40 ≤ m ∧ m ≤ 1 / 12 ∧ HasDerivAt (pJ n (d x n x₁))
      (pC n (d x n x₁) s / s - 2 * pD n (d x n x₁) s / s ^ 3 -
        (m * ((2 * s * pC n (d x n x₁) s + s ^ 2 * pC1 n (d x n x₁) s) / (1 + s ^ 2 * pC n (d x n x₁) s) ^ 2) *
          (pC n (d x n x₁) s / (1 + s ^ 2 * pC n (d x n x₁) s)) +
        Lam (tauS n (d x n x₁) s) * ((pC1 n (d x n x₁) s - 2 * s * pC n (d x n x₁) s ^ 2) / (1 + s ^ 2 * pC n (d x n x₁) s) ^ 2))) s := by
  have hs' : s ∈ Ico (0 : ℝ) 1 := ⟨hs.1.le, hs.2⟩
  have hs0 := hs.1
  have hC := pC_pos h hs'
  have hτ : 0 < tauS n (d x n x₁) s := by unfold tauS; positivity
  obtain ⟨m, hm, m1, m2⟩ := lambda_slope hτ
  exact ⟨m, m1, m2, J_slope hs0 hC (D_slope h hs') (C_slope h hs').1 hm⟩

/-- A function with a slope that is not 0 on a cell is 0 once at most there, and exactly where its signs at the ends differ. -/
lemma one_turn {K K' : ℝ → ℝ} {a b : ℝ} (hab : a < b) (hK : ∀ s ∈ Icc a b, HasDerivAt K (K' s) s) (h0 : ∀ s ∈ Icc a b, K' s ≠ 0) :
    (∀ s ∈ Icc a b, ∀ t ∈ Icc a b, K s = 0 → K t = 0 → s = t) ∧ ((∃ s ∈ Ioo a b, K s = 0) ↔ K a * K b < 0) := by
  have hc : ContinuousOn K (Icc a b) := fun s hs => (hK s hs).continuousAt.continuousWithinAt
  have hsign := hasDerivWithinAt_forall_lt_or_forall_gt_of_forall_ne (m := 0) (convex_Icc a b) (fun s hs => (hK s hs).hasDerivWithinAt) h0
  have hmono : StrictMonoOn K (Icc a b) ∨ StrictAntiOn K (Icc a b) := by
    rcases hsign with h1 | h1
    · exact Or.inr (strictAntiOn_of_deriv_neg (convex_Icc a b) hc fun s hs => by
        have := interior_subset hs; rw [(hK s this).deriv]; exact h1 s this)
    · exact Or.inl (strictMonoOn_of_deriv_pos (convex_Icc a b) hc fun s hs => by
        have := interior_subset hs; rw [(hK s this).deriv]; exact h1 s this)
  have ma : a ∈ Icc a b := left_mem_Icc.mpr hab.le
  have mb : b ∈ Icc a b := right_mem_Icc.mpr hab.le
  refine ⟨fun s hs t ht h1 h2 => hmono.elim (fun hm => hm.injOn hs ht (h1.trans h2.symm)) fun hm => hm.injOn hs ht (h1.trans h2.symm), ⟨?_, fun hlt => ?_⟩⟩
  · rintro ⟨s, hs, h1⟩
    have hs' := Ioo_subset_Icc_self hs
    rcases hmono with hm | hm
    · have e1 := hm ma hs' hs.1; have e2 := hm hs' mb hs.2
      rw [h1] at e1 e2; exact mul_neg_of_neg_of_pos e1 e2
    · have e1 := hm ma hs' hs.1; have e2 := hm hs' mb hs.2
      rw [h1] at e1 e2; exact mul_neg_of_pos_of_neg e1 e2
  · rcases mul_neg_iff.mp hlt with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · exact intermediate_value_Ioo' hab.le hc ⟨h2, h1⟩
    · exact intermediate_value_Ioo hab.le hc ⟨h1, h2⟩

/-- "With the cells before it, all peaks are known": on a cell on which `J'` is not 0 the best value turns once at most, and exactly where `J`
has different signs at the two ends. -/
theorem gamma_cell {a b : ℝ} (hab : a < b) {J' : ℝ → ℝ} (hJ : ∀ s ∈ Icc a b, HasDerivAt (pJ n (d x n x₁)) (J' s) s) (h0 : ∀ s ∈ Icc a b, J' s ≠ 0) :
    (∀ s ∈ Icc a b, ∀ t ∈ Icc a b, pJ n (d x n x₁) s = 0 → pJ n (d x n x₁) t = 0 → s = t) ∧
      ((∃ s ∈ Ioo a b, pJ n (d x n x₁) s = 0) ↔ pJ n (d x n x₁) a * pJ n (d x n x₁) b < 0) := one_turn hab hJ h0

end Surpyval.OffsetsMixturesGammaEnd

#print axioms Surpyval.OffsetsMixturesGammaEnd.gamma_near_first
#print axioms Surpyval.OffsetsMixturesGammaEnd.gamma_no_peak_near_first
#print axioms Surpyval.OffsetsMixturesGammaEnd.gamma_near_exists
#print axioms Surpyval.OffsetsMixturesGammaEnd.gamma_slope_J
#print axioms Surpyval.OffsetsMixturesGammaEnd.gamma_J_slope
#print axioms Surpyval.OffsetsMixturesGammaEnd.gamma_cell
