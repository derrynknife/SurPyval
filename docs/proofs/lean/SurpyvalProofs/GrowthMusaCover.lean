import SurpyvalProofs.GrowthMusa

/-!
# `MusaOkumoto`: the ceiling over an interval of shapes, and that there is no best curve

Theorems 6 and 8 of `docs/proofs/growth.rst` for `MusaOkumoto`, and the paragraph after Theorem 8 on a mean time that is just that of a constant rate (`musa_tie`). `mo k m l r s` is the integral of `t ^ k / (1 + s t) ^ m` from `l` to `r`.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthMusaCover

open GrowthRates GrowthEnds GrowthLimits GrowthNear GrowthCeiling GrowthMusa

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {D : History ι κ σ}

/-! ## Integrals of the rate and of its slopes -/

noncomputable def mo (k m : ℕ) (l r s : ℝ) : ℝ := ∫ t in l..r, t ^ k / (1 + s * t) ^ m

lemma mo_cont {k m : ℕ} {l r s : ℝ} (hl : 0 ≤ l) (hr : l ≤ r) (h : ∀ t ∈ Icc l r, 0 < 1 + s * t) : ContinuousOn (fun t => t ^ k / (1 + s * t) ^ m) (uIcc l r) := by
  rw [uIcc_of_le hr]
  have c1 : Continuous fun t : ℝ => t ^ k := by fun_prop
  have c2 : Continuous fun t : ℝ => (1 + s * t) ^ m := by fun_prop
  exact c1.continuousOn.div c2.continuousOn fun t ht => pow_ne_zero _ (h t ht).ne'

/-- The slope in the shape. -/
lemma mo_deriv (k m : ℕ) {l r s : ℝ} (hl : 0 ≤ l) (hr : l ≤ r) (hs : 0 ≤ s) : HasDerivAt (mo k m l r) (-(m * mo (k + 1) (m + 1) l r s)) s := by
  have r0 : 0 ≤ r := hl.trans hr
  -- near `s` the denominators are above a half
  set ε := 1 / (2 * (r + 1)) with hε
  have ε0 : 0 < ε := by positivity
  have half : ∀ x ∈ Metric.ball s ε, ∀ t ∈ Icc l r, 1 / 2 < 1 + x * t := fun x hx t ht => by
    have hx : |x - s| < ε := hx
    have a := (abs_lt.1 hx).1
    have t0 := hl.trans ht.1
    have : -ε * r ≤ x * t := by nlinarith [mul_nonneg hs t0, mul_le_mul_of_nonneg_left ht.2 ε0.le]
    have : ε * r < 1 / 2 := by rw [hε, div_mul_eq_mul_div, div_lt_div_iff₀ (by positivity) two_pos]; linarith
    linarith
  have key := intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (𝕜 := ℝ) (F := fun x t => t ^ k / (1 + x * t) ^ m) (F' := fun x t => -(m * (t ^ (k + 1) / (1 + x * t) ^ (m + 1)))) (x₀ := s) (a := l) (b := r) (s := Metric.ball s ε)
    (bound := fun _ => m * (r ^ (k + 1) * 2 ^ (m + 1))) (Metric.ball_mem_nhds s ε0) ?_ ?_ ?_ ?_ ?_ ?_
  · refine key.2.congr_deriv ?_
    unfold mo; rw [intervalIntegral.integral_neg, intervalIntegral.integral_const_mul]
  · filter_upwards [Metric.ball_mem_nhds s ε0] with x hx
    exact (mo_cont hl hr fun t ht => by linarith [half x hx t ht]).aestronglyMeasurable measurableSet_uIcc |>.mono_set uIoc_subset_uIcc
  · exact (mo_cont hl hr fun t ht => by linarith [half s (Metric.mem_ball_self ε0) t ht]).intervalIntegrable
  · exact (((mo_cont (k := k + 1) (m := m + 1) hl hr fun t ht => by linarith [half s (Metric.mem_ball_self ε0) t ht]).const_mul (m : ℝ)).neg.aestronglyMeasurable measurableSet_uIcc).mono_set uIoc_subset_uIcc
  · refine Eventually.of_forall fun t ht x hx => ?_
    rw [uIoc_of_le hr] at ht
    have t0 := hl.trans ht.1.le
    have p := half x hx t ⟨ht.1.le, ht.2⟩
    rw [norm_neg, norm_mul, norm_div, norm_pow, norm_pow, norm_of_nonneg (Nat.cast_nonneg m), norm_of_nonneg t0, norm_of_nonneg (show 0 ≤ 1 + x * t by linarith)]
    refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg m)
    rw [div_le_iff₀ (by positivity)]
    have a := pow_le_pow_left₀ t0 ht.2 (k + 1)
    have b : 1 ≤ 2 ^ (m + 1) * (1 + x * t) ^ (m + 1) := by rw [← mul_pow]; exact one_le_pow₀ (by linarith)
    have := mul_le_mul_of_nonneg_left b (pow_nonneg r0 (k + 1))
    calc _ ≤ r ^ (k + 1) := a
      _ ≤ _ := by linarith
  · exact intervalIntegrable_const
  · refine Eventually.of_forall fun t ht x hx => ?_
    rw [uIoc_of_le hr] at ht
    have p := half x hx t ⟨ht.1.le, ht.2⟩
    have p0 : 1 + x * t ≠ 0 := by linarith
    have d : HasDerivAt (fun x : ℝ => 1 + x * t) t x := by simpa using ((hasDerivAt_id x).mul_const t).const_add 1
    refine ((hasDerivAt_const x (t ^ k)).div (d.pow m) (pow_ne_zero m p0)).congr_deriv ?_
    rcases m with _ | m
    · simp
    · simp only [Nat.add_sub_cancel, Pi.pow_apply]; push_cast; field_simp; ring

lemma mo_musa (l r s : ℝ) : ∫ t in l..r, musa s t = mo 0 1 l r s := by unfold mo musa; simp

lemma mo_pos (k m : ℕ) {l r s : ℝ} (hl : 0 ≤ l) (hr : l < r) (hs : 0 ≤ s) : 0 < mo k m l r s := by
  refine intervalIntegral.intervalIntegral_pos_of_pos_on ((mo_cont hl hr.le fun t ht => ?_).intervalIntegrable) (fun t ht => ?_) hr
  · have := mul_nonneg hs (hl.trans ht.1); linarith
  · have t0 : 0 < t := hl.trans_lt ht.1
    have := mul_nonneg hs t0.le
    positivity

/-- Between the same at a constant rate, for times up to 1. -/
lemma mo_between (k m : ℕ) {l r s H : ℝ} (hl : 0 ≤ l) (hr : l ≤ r) (h1 : r ≤ 1) (hs : 0 ≤ s) (hH : s ≤ H) : mo k 0 l r 0 / (1 + H) ^ m ≤ mo k m l r s ∧ mo k m l r s ≤ mo k 0 l r 0 := by
  have i0 : IntervalIntegrable (fun t : ℝ => t ^ k / (1 + 0 * t) ^ 0) volume l r := (mo_cont hl hr fun t _ => by simp).intervalIntegrable
  have i1 : IntervalIntegrable (fun t : ℝ => t ^ k / (1 + s * t) ^ m) volume l r := (mo_cont hl hr fun t ht => by have := mul_nonneg hs (hl.trans ht.1); linarith).intervalIntegrable
  have b : ∀ t ∈ Icc l r, 1 ≤ 1 + s * t ∧ 1 + s * t ≤ 1 + H := fun t ht => by
    have t0 := hl.trans ht.1
    have := mul_nonneg hs t0
    have := mul_le_mul_of_nonneg_left (ht.2.trans h1) hs
    constructor <;> linarith
  constructor
  · unfold mo; rw [← intervalIntegral.integral_div]
    refine intervalIntegral.integral_mono_on hr (i0.div_const _) i1 fun t ht => ?_
    have t0 := hl.trans ht.1
    obtain ⟨b1, b2⟩ := b t ht
    rw [pow_zero, div_one]
    exact div_le_div_of_nonneg_left (pow_nonneg t0 k) (by positivity) (pow_le_pow_left₀ (by linarith) b2 m)
  · unfold mo
    refine intervalIntegral.integral_mono_on hr i1 i0 fun t ht => ?_
    obtain ⟨b1, -⟩ := b t ht
    rw [pow_zero, div_one]
    exact div_le_self (pow_nonneg (hl.trans ht.1) k) (one_le_pow₀ b1)

/-! ## `P = C - D` and its slopes -/

/-- `C` and `D` of the page. -/
noncomputable def musaC (D : History ι κ σ) (s : ℝ) : ℝ := ∑ i, D.w i * log (musa s (D.x i)) + ∑ k, D.n k * log (∫ t in (D.l k)..(D.r k), musa s t)
noncomputable def musaD (D : History ι κ σ) (s : ℝ) : ℝ := D.N * log (D.G (musa s))

lemma musa_parts (s : ℝ) : profile D (musa s) = musaC D s - musaD D s := rfl

/-- The integrals over all that was watched. -/
noncomputable def moW (D : History ι κ σ) (k m : ℕ) (s : ℝ) : ℝ := ∑ j, mo k m (D.a j) (D.e j) s

/-- Their slopes in the shape. -/
noncomputable def musaC1 (D : History ι κ σ) (s : ℝ) : ℝ := -(∑ i, D.w i * (D.x i / (1 + s * D.x i))) - ∑ k, D.n k * (mo 1 2 (D.l k) (D.r k) s / mo 0 1 (D.l k) (D.r k) s)
noncomputable def musaD1 (D : History ι κ σ) (s : ℝ) : ℝ := -(D.N * (moW D 1 2 s / moW D 0 1 s))

lemma convex_sum {α : Type*} [Fintype α] {f : α → ℝ → ℝ} (hf : ∀ i, ConvexOn ℝ (Ici 0) (f i)) : ConvexOn ℝ (Ici 0) fun s => ∑ i, f i s := by
  have : (fun s => ∑ i, f i s) = ∑ i, f i := by funext s; simp
  rw [this]
  exact Finset.sum_induction _ (fun f => ConvexOn ℝ (Ici 0) f) (fun f g hf hg => hf.add hg) (convexOn_const _ (convex_Ici 0)) fun i _ => hf i

section
variable (h : D.Legal)
include h

lemma moW_deriv (k m : ℕ) {s : ℝ} (hs : 0 ≤ s) : HasDerivAt (moW D k m) (-(m * moW D (k + 1) (m + 1) s)) s := by
  refine (HasDerivAt.fun_sum fun j _ => mo_deriv k m (h.a_nonneg j) (h.a_lt j).le hs).congr_deriv ?_
  unfold moW; rw [Finset.sum_neg_distrib, Finset.mul_sum]

lemma moW_pos (k m : ℕ) {s : ℝ} (hs : 0 ≤ s) : 0 < moW D k m s := by
  obtain ⟨j⟩ := h.someW
  exact Finset.sum_pos (fun j _ => mo_pos k m (h.a_nonneg j) (h.a_lt j) hs) ⟨j, Finset.mem_univ j⟩

lemma x_nonneg (i : ι) : 0 ≤ D.x i := by obtain ⟨j, h1, -⟩ := h.x_in i; exact (h.a_nonneg j).trans h1

/-- The slopes of `C` and `D`. -/
theorem musa_slopes {s : ℝ} (hs : 0 ≤ s) : HasDerivAt (musaC D) (musaC1 D s) s ∧ HasDerivAt (musaD D) (musaD1 D s) s := by
  have px : ∀ i, 0 < 1 + s * D.x i := fun i => by have := mul_nonneg hs (x_nonneg h i); linarith
  constructor
  · have a : ∀ i, HasDerivAt (fun s => D.w i * log (musa s (D.x i))) (-(D.w i * (D.x i / (1 + s * D.x i)))) s := fun i => by
      have d : HasDerivAt (fun s : ℝ => 1 + s * D.x i) (D.x i) s := by simpa using ((hasDerivAt_id s).mul_const (D.x i)).const_add 1
      refine ((((hasDerivAt_const s (1:ℝ)).div d (px i).ne').log (one_div_pos.2 (px i)).ne').const_mul (D.w i)).congr_deriv ?_
      have := (px i).ne'
      simp only [Pi.div_apply]; field_simp; ring
    have b : ∀ k, HasDerivAt (fun s => D.n k * log (∫ t in (D.l k)..(D.r k), musa s t)) (-(D.n k * (mo 1 2 (D.l k) (D.r k) s / mo 0 1 (D.l k) (D.r k) s))) s := fun k => by
      simp only [mo_musa]
      refine (((mo_deriv 0 1 (h.l_nonneg k) (h.l_lt k).le hs).log (mo_pos 0 1 (h.l_nonneg k) (h.l_lt k) hs).ne').const_mul (D.n k)).congr_deriv ?_
      push_cast; ring
    refine ((HasDerivAt.fun_sum fun i _ => a i).add (HasDerivAt.fun_sum fun k _ => b k)).congr_deriv ?_
    unfold musaC1; rw [Finset.sum_neg_distrib, Finset.sum_neg_distrib]; ring
  · have e : musaD D = fun s => D.N * log (moW D 0 1 s) := by
      funext s; unfold musaD History.G moW; simp only [mo_musa]
    rw [e]
    refine (((moW_deriv h 0 1 hs).log (moW_pos h 0 1 hs).ne').const_mul D.N).congr_deriv ?_
    unfold musaD1; push_cast; ring

/-- `C` and `D` are convex, by Lemma 2. -/
theorem musa_convex : ConvexOn ℝ (Ici 0) (musaC D) ∧ ConvexOn ℝ (Ici 0) (musaD D) := by
  have e : ∀ s : ℝ, 0 ≤ s → ∀ t : ℝ, 0 ≤ t → musa s t = exp (-log (1 + s * t)) := fun s hs t ht => by
    have : 0 < 1 + s * t := by have := mul_nonneg hs ht; linarith
    unfold musa; rw [exp_neg, exp_log this, one_div]
  have cell : ∀ {μ : Measure ℝ}, μ ≠ 0 → (∀ᵐ t ∂μ, 0 ≤ t) → (∀ s : ℝ, 0 ≤ s → Integrable (musa s) μ) → ConvexOn ℝ (Ici 0) fun s => log (∫ t, musa s t ∂μ) := fun {μ} hμ h0 hi => by
    have := growth_integral_log_convex (μ := μ) (φ := fun s t => -log (1 + s * t)) (convex_Ici (0:ℝ)) (by filter_upwards [h0] with t ht using (growth_hyperbola_convex ht).1) (fun s (hs : 0 ≤ s) => (hi s hs).congr (by filter_upwards [h0] with t ht using e s hs t ht)) hμ
    refine this.congr fun s (hs : 0 ≤ s) => ?_
    simp only
    congr 1; exact integral_congr_ae (by filter_upwards [h0] with t ht using (e s hs t ht).symm)
  have ne : ∀ {l r : ℝ}, l < r → (volume.restrict (Ioc l r) : Measure ℝ) ≠ 0 := fun hr e => by
    rw [Measure.restrict_eq_zero, Real.volume_Ioc, ENNReal.ofReal_eq_zero] at e; linarith
  have nn : ∀ {l r : ℝ}, 0 ≤ l → ∀ᵐ t ∂(volume.restrict (Ioc l r) : Measure ℝ), 0 ≤ t := fun hl => by
    filter_upwards [ae_restrict_mem measurableSet_Ioc] with t ht using hl.trans ht.1.le
  have ii : ∀ {l r : ℝ}, 0 ≤ l → l < r → ∀ s : ℝ, 0 ≤ s → Integrable (musa s) (volume.restrict (Ioc l r)) := fun hl hr s hs => (intervalIntegrable_iff_integrableOn_Ioc_of_le hr.le).1 (ii_musa hs hl hr.le)
  constructor
  · refine (convex_sum fun i => ?_).add (convex_sum fun k => ?_)
    · refine ConvexOn.congr (((growth_hyperbola_convex (x_nonneg h i)).1).smul (h.w_pos i).le) fun s (hs : 0 ≤ s) => ?_
      simp only [smul_eq_mul]; rw [e s hs _ (x_nonneg h i), log_exp]
    · refine ConvexOn.congr ((cell (ne (h.l_lt k)) (nn (h.l_nonneg k)) (ii (h.l_nonneg k) (h.l_lt k))).smul (h.n_pos k).le) fun s _ => ?_
      simp only [smul_eq_mul]; rw [intervalIntegral.integral_of_le (h.l_lt k).le]
  · obtain ⟨j0⟩ := h.someW
    set μ : Measure ℝ := ∑ j, volume.restrict (Ioc (D.a j) (D.e j)) with hμ
    have i := fun s (hs : (0:ℝ) ≤ s) j => ii (h.a_nonneg j) (h.a_lt j) s hs
    have ne' : μ ≠ 0 := fun e0 => ne (h.a_lt j0) (le_antisymm (e0 ▸ Finset.single_le_sum (f := fun j => (volume.restrict (Ioc (D.a j) (D.e j)) : Measure ℝ)) (fun _ _ => Measure.zero_le _) (Finset.mem_univ j0)) (Measure.zero_le _))
    refine ConvexOn.congr ((cell ne' (by rw [hμ, ae_finsetSum_measure_iff]; exact fun j _ => nn (h.a_nonneg j)) fun s hs => (integrable_finsetSum_measure.2 fun j _ => i s hs j)).smul h.N_pos.le) fun s (hs : 0 ≤ s) => ?_
    simp only [smul_eq_mul, musaD, History.G]
    rw [hμ, integral_finsetSum_measure fun j _ => i s hs j]
    simp only [fun j => intervalIntegral.integral_of_le (μ := volume) (f := musa s) (h.a_lt j).le]

/-- **Theorem 6** of growth.rst for `MusaOkumoto`: a ceiling of `P` over the shapes from `a` to `b`. -/
theorem musa_ceiling {a b s : ℝ} (ha : 0 ≤ a) (hab : a < b) (hs : s ∈ Icc a b) :
    profile D (musa s) ≤ max (musaC D a + musaD1 D ((a + b) / 2) * ((b - a) / 2)) (musaC D b - musaD1 D ((a + b) / 2) * ((b - a) / 2)) - musaD D ((a + b) / 2) := by
  obtain ⟨c1, c2⟩ := musa_convex h
  have sub : Icc a b ⊆ Ici 0 := fun s hs => ha.trans hs.1
  exact chord_ceiling hab (c1.subset sub (convex_Icc a b)) (c2.subset sub (convex_Icc a b)) (musa_slopes h (by linarith)).2 hs

/-! ## That there is no best curve -/

/-- **Theorem 8** of growth.rst for `MusaOkumoto`: if the slope of `C` at `H` is below that of `D` at 0, `P` is below its value at a constant rate up to `H`. -/
theorem musa_none_near {H s : ℝ} (hc : musaC1 D H < musaD1 D 0) (h0 : 0 < s) (hs : s ≤ H) : profile D (musa s) < profile D fun _ => 1 := by
  obtain ⟨c1, c2⟩ := musa_convex h
  have H0 : 0 < H := h0.trans_le hs
  have e0 : musa 0 = fun _ => 1 := by funext t; simp [musa]
  rw [← e0, musa_parts, musa_parts]
  have a : musaC D s - musaC D 0 ≤ musaC1 D H * s := by
    have k1 := c1.slope_le_of_hasDerivAt (mem_Ici.2 le_rfl) (mem_Ici.2 H0.le) H0 (musa_slopes h H0.le).1
    have k2 : slope (musaC D) 0 s ≤ slope (musaC D) 0 H := by
      rcases hs.eq_or_lt with e | l
      · rw [e]
      · have := c1.secant_mono (a := 0) (x := s) (y := H) (mem_Ici.2 le_rfl) (mem_Ici.2 h0.le) (mem_Ici.2 H0.le) h0.ne' H0.ne' l.le
        rw [slope_def_field, slope_def_field]; exact this
    have := k2.trans k1
    rw [slope_def_field, sub_zero, div_le_iff₀ h0] at this; exact this
  have b : musaD1 D 0 * s ≤ musaD D s - musaD D 0 := by
    have := c2.le_slope_of_hasDerivAt (mem_Ici.2 le_rfl) (mem_Ici.2 h0.le) h0 (musa_slopes h le_rfl).2
    rw [slope_def_field, sub_zero, le_div_iff₀ h0] at this; exact this
  nlinarith

/-- **Theorem 8** of growth.rst for `MusaOkumoto`: if besides the shapes from `H` on are covered by finitely many sets, on each of which `P` has a ceiling below its value at a constant rate, there is no best curve. The first condition may be any that has `P` below that value up to `H`. -/
theorem musa_none {H : ℝ} (hc : ∀ s, 0 < s → s ≤ H → profile D (musa s) < profile D fun _ => 1) {ν : Type*} [Finite ν] (cover : ν → Set ℝ) (top : ν → ℝ) (hcov : Ici H ⊆ ⋃ i, cover i) (htop : ∀ i, ∀ s ∈ cover i, profile D (musa s) ≤ top i)
    (hlow : ∀ i, top i < profile D fun _ => 1) : ¬∃ A s, BestMusa D A s := by
  rintro ⟨A, s, hb⟩
  obtain ⟨hs, -, best⟩ := (best_musa_iff h).1 hb
  have below : profile D (musa s) < profile D fun _ => 1 := by
    rcases le_or_gt s H with l | l
    · exact hc s hs l
    · obtain ⟨i, hi⟩ := mem_iUnion.1 (hcov (show s ∈ Ici H from l.le))
      exact (htop i s hi).trans_lt (hlow i)
  obtain ⟨t, h1, h2⟩ := (((musa_near h).eventually (lt_mem_nhds below)).and self_mem_nhdsWithin).exists
  exact absurd (best t h2) (not_le.2 h1)

/-- The mean of `t ^ k` from `l` to `r` at a constant rate, and over all that was watched: `M_k` of the page. -/
noncomputable def meanT (k : ℕ) (l r : ℝ) : ℝ := mo k 0 l r 0 / mo 0 0 l r 0
noncomputable def meanTW (D : History ι κ σ) (k : ℕ) : ℝ := moW D k 0 0 / moW D 0 0 0

/-- The bound of the second slope of `P` on the page. -/
noncomputable def tieBound (D : History ι κ σ) (H : ℝ) : ℝ :=
  ∑ i, D.w i * D.x i ^ 2 + ∑ k, D.n k * (2 * (1 + H) * meanT 2 (D.l k) (D.r k) - meanT 1 (D.l k) (D.r k) ^ 2 / (1 + H) ^ 4) - D.N * (2 * meanTW D 2 / (1 + H) ^ 3 - (1 + H) ^ 2 * meanTW D 1 ^ 2)

/-- **The paragraph after Theorem 8** of growth.rst. The times are over the last one. If the slope of `P` at a constant rate is 0, or below it, and the bound `tieBound` of its second slope is below 0 for `H`, then `P` is below its value at a constant rate up to `H`. -/
theorem musa_tie (he : ∀ j, D.e j ≤ 1) {H s : ℝ} (h1 : musaC1 D 0 - musaD1 D 0 ≤ 0) (hb : tieBound D H < 0) (h0 : 0 < s) (hs : s ≤ H) : profile D (musa s) < profile D fun _ => 1 := by
  have H0 : 0 < H := h0.trans_le hs
  have e0 : musa 0 = fun _ => 1 := by funext t; simp [musa]
  have r1 : ∀ k, D.r k ≤ 1 := fun k => by obtain ⟨j, -, h2⟩ := h.k_in k; exact h2.trans (he j)
  -- the second slope
  have d2 : ∀ u : ℝ, 0 ≤ u → HasDerivAt (fun u => musaC1 D u - musaD1 D u) (∑ i, D.w i * (D.x i / (1 + u * D.x i)) ^ 2 + ∑ k, D.n k * (2 * (mo 2 3 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) - (mo 1 2 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) ^ 2) - D.N * (2 * (moW D 2 3 u / moW D 0 1 u) - (moW D 1 2 u / moW D 0 1 u) ^ 2)) u := fun u hu => by
    have px : ∀ i, 0 < 1 + u * D.x i := fun i => by have := mul_nonneg hu (x_nonneg h i); linarith
    have a : ∀ i, HasDerivAt (fun u => D.w i * (D.x i / (1 + u * D.x i))) (-(D.w i * (D.x i / (1 + u * D.x i)) ^ 2)) u := fun i => by
      have d : HasDerivAt (fun s : ℝ => 1 + s * D.x i) (D.x i) u := by simpa using ((hasDerivAt_id u).mul_const (D.x i)).const_add 1
      refine (((hasDerivAt_const u (D.x i)).div d (px i).ne').const_mul (D.w i)).congr_deriv ?_
      have := (px i).ne'
      field_simp; ring
    have b : ∀ k, HasDerivAt (fun u => D.n k * (mo 1 2 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u)) (-(D.n k * (2 * (mo 2 3 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) - (mo 1 2 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) ^ 2))) u := fun k => by
      have p := (mo_pos 0 1 (h.l_nonneg k) (h.l_lt k) hu).ne'
      refine (((mo_deriv 1 2 (h.l_nonneg k) (h.l_lt k).le hu).div (mo_deriv 0 1 (h.l_nonneg k) (h.l_lt k).le hu) p).const_mul (D.n k)).congr_deriv ?_
      push_cast; field_simp; ring
    have c : HasDerivAt (fun u => D.N * (moW D 1 2 u / moW D 0 1 u)) (-(D.N * (2 * (moW D 2 3 u / moW D 0 1 u) - (moW D 1 2 u / moW D 0 1 u) ^ 2))) u := by
      have p := (moW_pos h 0 1 hu).ne'
      refine (((moW_deriv h 1 2 hu).div (moW_deriv h 0 1 hu) p).const_mul D.N).congr_deriv ?_
      push_cast; field_simp; ring
    refine (((HasDerivAt.fun_sum fun i _ => a i).neg.sub (HasDerivAt.fun_sum fun k _ => b k)).sub c.neg).congr_deriv ?_
    rw [Finset.sum_neg_distrib, Finset.sum_neg_distrib]; ring
  -- it is at most the bound
  have d3 : ∀ u : ℝ, 0 ≤ u → u ≤ H → ∑ i, D.w i * (D.x i / (1 + u * D.x i)) ^ 2 + ∑ k, D.n k * (2 * (mo 2 3 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) - (mo 1 2 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) ^ 2) - D.N * (2 * (moW D 2 3 u / moW D 0 1 u) - (moW D 1 2 u / moW D 0 1 u) ^ 2) ≤ tieBound D H := fun u hu huH => by
    have q0 : 0 < 1 + H := by linarith
    have a : ∑ i, D.w i * (D.x i / (1 + u * D.x i)) ^ 2 ≤ ∑ i, D.w i * D.x i ^ 2 := Finset.sum_le_sum fun i _ => by
      have x0 := x_nonneg h i
      have := mul_nonneg hu x0
      exact mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (by positivity) (div_le_self x0 (by linarith)) 2) (h.w_pos i).le
    have b : ∑ k, D.n k * (2 * (mo 2 3 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) - (mo 1 2 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u) ^ 2) ≤ ∑ k, D.n k * (2 * (1 + H) * meanT 2 (D.l k) (D.r k) - meanT 1 (D.l k) (D.r k) ^ 2 / (1 + H) ^ 4) := Finset.sum_le_sum fun k _ => by
      refine mul_le_mul_of_nonneg_left ?_ (h.n_pos k).le
      have l0 := h.l_nonneg k
      have lr := h.l_lt k
      have p0 := mo_pos 0 0 l0 lr le_rfl
      have p1 := mo_pos 0 1 l0 lr hu
      have p2 := mo_pos 2 0 l0 lr le_rfl
      have p3 := mo_pos 1 0 l0 lr le_rfl
      obtain ⟨a1, a2⟩ := mo_between 0 1 l0 lr.le (r1 k) hu huH
      obtain ⟨b1, b2⟩ := mo_between 2 3 l0 lr.le (r1 k) hu huH
      obtain ⟨c1, c2⟩ := mo_between 1 2 l0 lr.le (r1 k) hu huH
      have e1 : mo 2 3 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u ≤ (1 + H) * meanT 2 (D.l k) (D.r k) := by
        refine (div_le_div₀ p2.le b2 (by positivity) a1).trans (le_of_eq ?_)
        unfold meanT; field_simp
      have e2 : meanT 1 (D.l k) (D.r k) / (1 + H) ^ 2 ≤ mo 1 2 (D.l k) (D.r k) u / mo 0 1 (D.l k) (D.r k) u := by
        refine le_trans (le_of_eq ?_) (div_le_div₀ (mo_pos 1 2 l0 lr hu).le c1 p1 a2)
        unfold meanT; field_simp
      have m0 : 0 ≤ meanT 1 (D.l k) (D.r k) / (1 + H) ^ 2 := by unfold meanT; positivity
      have e3 := pow_le_pow_left₀ m0 e2 2
      rw [div_pow, ← pow_mul] at e3
      norm_num at e3
      linarith
    have c : 2 * meanTW D 2 / (1 + H) ^ 3 - (1 + H) ^ 2 * meanTW D 1 ^ 2 ≤ 2 * (moW D 2 3 u / moW D 0 1 u) - (moW D 1 2 u / moW D 0 1 u) ^ 2 := by
      have between : ∀ k m, moW D k 0 0 / (1 + H) ^ m ≤ moW D k m u ∧ moW D k m u ≤ moW D k 0 0 := fun k m => by
        unfold moW; rw [Finset.sum_div]
        exact ⟨Finset.sum_le_sum fun j _ => (mo_between k m (h.a_nonneg j) (h.a_lt j).le (he j) hu huH).1, Finset.sum_le_sum fun j _ => (mo_between k m (h.a_nonneg j) (h.a_lt j).le (he j) hu huH).2⟩
      have p0 := moW_pos h 0 0 le_rfl
      have p1 := moW_pos h 0 1 hu
      have p2 := moW_pos h 2 0 le_rfl
      have p3 := moW_pos h 1 0 le_rfl
      have e1 : meanTW D 2 / (1 + H) ^ 3 ≤ moW D 2 3 u / moW D 0 1 u := by
        refine le_trans (le_of_eq ?_) (div_le_div₀ (moW_pos h 2 3 hu).le (between 2 3).1 p1 (between 0 1).2)
        unfold meanTW; field_simp
      have e2 : moW D 1 2 u / moW D 0 1 u ≤ (1 + H) * meanTW D 1 := by
        refine (div_le_div₀ p3.le (between 1 2).2 (by positivity) (between 0 1).1).trans (le_of_eq ?_)
        unfold meanTW; field_simp
      have m0 : 0 ≤ moW D 1 2 u / moW D 0 1 u := div_nonneg (moW_pos h 1 2 hu).le p1.le
      have e3 := pow_le_pow_left₀ m0 e2 2
      rw [mul_pow] at e3
      have : 2 * meanTW D 2 / (1 + H) ^ 3 = 2 * (meanTW D 2 / (1 + H) ^ 3) := by ring
      rw [this]; linarith
    have := mul_le_mul_of_nonneg_left c h.N_pos.le
    unfold tieBound; linarith
  -- so the slope is below 0, and `P` falls
  have s1 : StrictAntiOn (fun u => musaC1 D u - musaD1 D u) (Icc 0 H) := strictAntiOn_of_deriv_neg (convex_Icc 0 H) (fun u hu => (d2 u hu.1).continuousAt.continuousWithinAt) fun u hu => by
    have hu := interior_subset hu
    rw [(d2 u hu.1).deriv]; exact (d3 u hu.1 hu.2).trans_lt hb
  have s2 : StrictAntiOn (fun u => musaC D u - musaD D u) (Icc 0 H) := strictAntiOn_of_deriv_neg (convex_Icc 0 H) (fun u hu => ((musa_slopes h hu.1).1.sub (musa_slopes h hu.1).2).continuousAt.continuousWithinAt) fun u hu => by
    rw [interior_Icc] at hu
    have e : deriv (fun u => musaC D u - musaD D u) u = musaC1 D u - musaD1 D u := ((musa_slopes h hu.1.le).1.sub (musa_slopes h hu.1.le).2).deriv
    rw [e]; exact (s1 ⟨le_rfl, H0.le⟩ ⟨hu.1.le, hu.2.le⟩ hu.1).trans_le h1
  rw [← e0, musa_parts, musa_parts]
  exact s2 ⟨le_rfl, H0.le⟩ ⟨h0.le, hs⟩ h0

/-- The slope of `P` at a constant rate is 0 where the events' mean time is that of a constant rate. -/
theorem musa_slope_zero : musaC1 D 0 - musaD1 D 0 = D.N * meanTW D 1 - (∑ i, D.w i * D.x i + ∑ k, D.n k * ((D.l k + D.r k) / 2)) := by
  have a : ∀ k m : ℕ, ∀ l r : ℝ, mo k m l r 0 = mo k 0 l r 0 := fun k m l r => by unfold mo; simp
  have b : ∀ k m : ℕ, moW D k m 0 = moW D k 0 0 := fun k m => by unfold moW; simp only [a k m]
  have c : ∀ k, mo 1 0 (D.l k) (D.r k) 0 / mo 0 0 (D.l k) (D.r k) 0 = (D.l k + D.r k) / 2 := fun k => by
    unfold mo
    simp only [pow_zero, div_one, pow_one]
    rw [integral_id, intervalIntegral.integral_const, smul_eq_mul, mul_one]
    have := (sub_pos.2 (h.l_lt k)).ne'
    field_simp; ring
  unfold musaC1 musaD1 meanTW
  simp only [a 1 2, a 0 1, b 1 2, b 0 1, c, zero_mul, add_zero, div_one]; ring

end

end Surpyval.GrowthMusaCover

#print axioms Surpyval.GrowthMusaCover.musa_ceiling
#print axioms Surpyval.GrowthMusaCover.musa_none_near
#print axioms Surpyval.GrowthMusaCover.musa_none
#print axioms Surpyval.GrowthMusaCover.musa_tie
#print axioms Surpyval.GrowthMusaCover.musa_slope_zero
