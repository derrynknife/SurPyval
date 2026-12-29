import SurpyvalProofs.GrowthNear

/-!
# Growth models with one shape: a ceiling over an interval of shapes, and beyond it

Lemma 2 and Theorems 6, 7 (1 to 3) and 8 of `docs/proofs/growth.rst`, for the models of the table; `MusaOkumoto` is in `GrowthMusa.lean` and `GrowthMusaEnds.lean`.

`chord_ceiling` is Theorem 6 for any difference of two convex functions.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.GrowthCeiling

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds GrowthExact GrowthShorter GrowthCounted GrowthLimits GrowthNear

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-! ## Lemma 2 -/

/-- **Lemma 2** of growth.rst: `-log(1 + s t)` is convex in `s ≥ 0` and `-log(s + t)` in `s > 0`, for each `t ≥ 0`. -/
theorem growth_hyperbola_convex {t : ℝ} (ht : 0 ≤ t) : ConvexOn ℝ (Ici 0) (fun s => -log (1 + s * t)) ∧ ConvexOn ℝ (Ioi 0) (fun s => -log (s + t)) := by
  constructor
  · refine ⟨convex_Ici 0, fun x hx y hy a b ha hb hab => ?_⟩
    have hx : 0 ≤ x := hx
    have hy : 0 ≤ y := hy
    have := strictConcaveOn_log_Ioi.concaveOn.2 (show 1 + x * t ∈ Ioi (0:ℝ) from by have := mul_nonneg hx ht; show 0 < 1 + x * t; linarith) (show 1 + y * t ∈ Ioi (0:ℝ) from by have := mul_nonneg hy ht; show 0 < 1 + y * t; linarith) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    rw [show 1 + (a * x + b * y) * t = a * (1 + x * t) + b * (1 + y * t) by linear_combination (1 - 0 : ℝ) * (-hab)]; linarith
  · refine ⟨convex_Ioi 0, fun x hx y hy a b ha hb hab => ?_⟩
    have hx : 0 < x := hx
    have hy : 0 < y := hy
    have := strictConcaveOn_log_Ioi.concaveOn.2 (show x + t ∈ Ioi (0:ℝ) from by show 0 < x + t; linarith) (show y + t ∈ Ioi (0:ℝ) from by show 0 < y + t; linarith) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    rw [show a * x + b * y + t = a * (x + t) + b * (y + t) by linear_combination t * (-hab)]; linarith

/-- **Lemma 2** of growth.rst: if the log of a rate is convex in the shape at every time, so is the log of its integral, over any measure of the times: one interval, or several. -/
theorem growth_integral_log_convex {Ω : Type*} [MeasurableSpace Ω] {μ : Measure Ω} {S : Set ℝ} {φ : ℝ → Ω → ℝ} (hS : Convex ℝ S) (hc : ∀ᵐ t ∂μ, ConvexOn ℝ S fun s => φ s t) (hi : ∀ s ∈ S, Integrable (fun t => exp (φ s t)) μ) (hμ : μ ≠ 0) :
    ConvexOn ℝ S fun s => log (∫ t, exp (φ s t) ∂μ) := by
  have pos : ∀ s ∈ S, 0 < ∫ t, exp (φ s t) ∂μ := fun s hs => by
    rw [integral_pos_iff_support_of_nonneg (fun t => (exp_pos _).le) (hi s hs)]
    have : Function.support (fun t => exp (φ s t)) = univ := eq_univ_of_forall fun t => (exp_pos _).ne'
    rw [this]; exact pos_iff_ne_zero.2 (fun e => hμ (Measure.measure_univ_eq_zero.1 e))
  refine ⟨hS, fun x hx y hy a b ha hb hab => ?_⟩
  have p1 := pos x hx
  have p2 := pos y hy
  set F := ∫ t, exp (φ x t) ∂μ
  set G := ∫ t, exp (φ y t) ∂μ
  have hz := hS hx hy ha hb hab
  have le : ∫ t, exp (φ (a • x + b • y) t) ∂μ ≤ exp (a * log F + b * log G) := by
    have pt : ∀ᵐ t ∂μ, exp (φ (a • x + b • y) t) ≤ exp (a * log F + b * log G) * (a / F * exp (φ x t) + b / G * exp (φ y t)) := by
      filter_upwards [hc] with t ht
      have h1 := ht.2 hx hy ha hb hab
      simp only [smul_eq_mul] at h1 ⊢
      have h2 := convexOn_exp.2 (mem_univ (φ x t - log F)) (mem_univ (φ y t - log G)) ha hb hab
      simp only [smul_eq_mul] at h2
      rw [exp_sub, exp_sub, exp_log p1, exp_log p2] at h2
      calc _ ≤ exp (a * log F + b * log G + (a * (φ x t - log F) + b * (φ y t - log G))) := exp_le_exp.2 (by linarith)
        _ = exp (a * log F + b * log G) * exp (a * (φ x t - log F) + b * (φ y t - log G)) := exp_add _ _
        _ ≤ _ := mul_le_mul_of_nonneg_left (h2.trans (le_of_eq (by ring))) (exp_pos _).le
    have i : Integrable (fun t => a / F * exp (φ x t) + b / G * exp (φ y t)) μ := ((hi x hx).const_mul _).add ((hi y hy).const_mul _)
    refine (integral_mono_ae (hi _ hz) (i.const_mul _) pt).trans (le_of_eq ?_)
    rw [integral_const_mul, integral_add ((hi x hx).const_mul _) ((hi y hy).const_mul _), integral_const_mul, integral_const_mul]
    show _ * (a / F * F + b / G * G) = _
    rw [div_mul_cancel₀ _ p1.ne', div_mul_cancel₀ _ p2.ne', hab, mul_one]
  have := log_le_log (pos _ hz) le
  rw [log_exp] at this
  exact this

/-! ## Theorem 6 -/

/-- **Theorem 6** of growth.rst, for any two functions that are convex on an interval of shapes from `a` to `b` with the middle `m`; `d` is the slope of the second at `m`. -/
theorem chord_ceiling {C E : ℝ → ℝ} {a b d : ℝ} (hab : a < b) (hC : ConvexOn ℝ (Icc a b) C) (hE : ConvexOn ℝ (Icc a b) E) (hd : HasDerivAt E d ((a + b) / 2)) {s : ℝ} (hs : s ∈ Icc a b) :
    C s - E s ≤ max (C a + d * ((b - a) / 2)) (C b - d * ((b - a) / 2)) - E ((a + b) / 2) := by
  have w : 0 < b - a := sub_pos.2 hab
  have ma : (a + b) / 2 ∈ Icc a b := ⟨by linarith, by linarith⟩
  -- the tangent
  have tan : E ((a + b) / 2) + d * (s - (a + b) / 2) ≤ E s := by
    rcases lt_trichotomy s ((a + b) / 2) with l | l | l
    · have := hE.slope_le_of_hasDerivAt hs ma l hd
      rw [slope_def_field, div_le_iff₀ (sub_pos.2 l)] at this; linarith
    · rw [l]; simp
    · have := hE.le_slope_of_hasDerivAt ma hs l hd
      rw [slope_def_field, le_div_iff₀ (sub_pos.2 l)] at this; linarith
  -- the chord
  have ch : C s ≤ (b - s) / (b - a) * C a + (s - a) / (b - a) * C b := by
    have := hC.2 (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) (div_nonneg (by linarith [hs.2]) w.le : 0 ≤ (b - s) / (b - a)) (div_nonneg (by linarith [hs.1]) w.le : 0 ≤ (s - a) / (b - a)) (by field_simp; ring)
    simp only [smul_eq_mul] at this
    rwa [show (b - s) / (b - a) * a + (s - a) / (b - a) * b = s by field_simp; ring] at this
  set M := max (C a + d * ((b - a) / 2)) (C b - d * ((b - a) / 2))
  have m1 := le_max_left (C a + d * ((b - a) / 2)) (C b - d * ((b - a) / 2))
  have m2 := le_max_right (C a + d * ((b - a) / 2)) (C b - d * ((b - a) / 2))
  have k1 := mul_le_mul_of_nonneg_left m1 (div_nonneg (by linarith [hs.2]) w.le : 0 ≤ (b - s) / (b - a))
  have k2 := mul_le_mul_of_nonneg_left m2 (div_nonneg (by linarith [hs.1]) w.le : 0 ≤ (s - a) / (b - a))
  have e1 : (b - s) / (b - a) * M + (s - a) / (b - a) * M = M := by field_simp; ring
  have e2 : (b - s) / (b - a) * (C a + d * ((b - a) / 2)) + (s - a) / (b - a) * (C b - d * ((b - a) / 2)) = (b - s) / (b - a) * C a + (s - a) / (b - a) * C b - d * (s - (a + b) / 2) := by field_simp; ring
  linarith

/-- `C` and `D` of the page: `P = C - D`. -/
noncomputable def partC (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := s * Zx K D + ∑ k, D.n k * lI K D k s
noncomputable def partD (K : Kind) (D : History ι κ σ) (s : ℝ) : ℝ := D.N * lW K D s

lemma prof_parts (s : ℝ) : prof K D s = partC K D s - partD K D s := rfl

/-- The shapes at which everything is finite are an interval. -/
lemma able_set (h : D.Legal) {S : Set ℝ} (hS : Convex ℝ S) (ha : ∀ s ∈ S, Able K D s) : ConvexOn ℝ S (partC K D) ∧ ConvexOn ℝ S (partD K D) := by
  constructor
  · have lin : ConvexOn ℝ S fun s => s * Zx K D := ⟨hS, fun x _ y _ a b _ _ _ => by simp only [smul_eq_mul]; linarith⟩
    refine lin.add ?_
    have : (fun s => ∑ k, D.n k * lI K D k s) = ∑ k, fun s => D.n k * lI K D k s := by funext s; simp
    rw [this]
    refine Finset.sum_induction _ (fun f => ConvexOn ℝ S f) (fun f g hf hg => hf.add hg) (convexOn_const _ hS) fun k _ => ?_
    exact ((growth_log_convex (z := fun z : ℝ => z) (μ := Tm K (D.l k) (D.r k))).1.subset (fun s hs => dm_of (h.cell k) (able_cell h (ha s hs) k)) hS).smul (h.n_pos k).le
  · exact ((growth_log_convex (z := fun z : ℝ => z) (μ := Wm K D)).1.subset (fun s hs => dm_W h (ha s hs)) hS).smul h.N_pos.le

/-- **Theorem 6** of growth.rst for the models of the table: a ceiling of `P` over the shapes from `a` to `b`, which can be 0 where the limit there is a number; `D'` is `N` times the mean of `z` over all that was watched. -/
theorem growth_ceiling (h : D.Legal) {a b : ℝ} (hab : a < b) (ha : ∀ s ∈ Icc a b, Able K D s) {s : ℝ} (hs : s ∈ Icc a b) :
    prof K D s ≤ max (partC K D a + D.N * mW K D ((a + b) / 2) * ((b - a) / 2)) (partC K D b - D.N * mW K D ((a + b) / 2) * ((b - a) / 2)) - partD K D ((a + b) / 2) := by
  obtain ⟨c1, c2⟩ := able_set h (convex_Icc a b) ha
  exact chord_ceiling hab c1 c2 ((growth_log_slopes (dm_W h (ha _ ⟨by linarith, by linarith⟩))).1.const_mul D.N) hs

/-! ## Theorem 7 -/

/-- **Theorem 7 (1)** of growth.rst: beyond a shape at which the greatest slope that the events can have is no more than that of the time watched, `P` does not rise. -/
theorem growth_far_end (h : D.Legal) {S : ℝ} (hS : S ∈ K.shapes) (hc : ∑ i, D.w i * K.z (D.x i) + ∑ k, D.n k * (span K (D.l k) (D.r k)).hi ≤ D.N * mW K D S) {s : ℝ} (hs : S ≤ s) : prof K D s ≤ prof K D S := by
  have m : ∀ t, S ≤ t → t ∈ K.shapes := fun t ht => by cases K <;> first | trivial | exact (show 0 < t from lt_of_lt_of_le (show 0 < S from hS) ht)
  have anti : AntitoneOn (prof K D) (Ici S) := by
    refine antitoneOn_of_deriv_nonpos (convex_Ici S) (fun t ht => (prof_slopes h (Or.inl (m t ht))).1.continuousAt.continuousWithinAt) (fun t ht => (prof_slopes h (Or.inl (m t (interior_subset ht)))).1.differentiableAt.differentiableWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(prof_slopes h (Or.inl (m t ht))).1.deriv]
    have a : ∑ k, D.n k * mI K D k t ≤ ∑ k, D.n k * (span K (D.l k) (D.r k)).hi := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (mn_le (Tm_ne (h.cell k)) (dm_of (h.cell k) (Or.inl (m t ht))) (Tm_top (h.cell k)).1) (h.n_pos k).le
    have b : mW K D S ≤ mW K D t := mn_mono (dm_W h (Or.inl hS)) (dm_W h (Or.inl (m t ht))) ht
    have := mul_le_mul_of_nonneg_left b h.N_pos.le
    unfold slopeP Zx; linarith
  exact anti (mem_Ici.2 le_rfl) hs hs

/-- **Theorem 8** of growth.rst: where the limit at 0 is a number and the slope of `C` at `H` is below that of `D` at 0, `P` is below that number up to `H`. -/
theorem growth_none_near (h : D.Legal) (hl : Late K D) {H : ℝ} (hc : Zx K D + ∑ k, D.n k * mI K D k H < D.N * mW K D 0) {s : ℝ} (h0 : 0 < s) (hs : s ≤ H) : prof K D s < prof K D 0 := by
  have ab := fun s => late_able (K := K) h hl s
  have anti : StrictAntiOn (prof K D) (Icc 0 H) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc 0 H) (fun t _ => (prof_slopes h (ab t)).1.continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Icc] at ht
    rw [(prof_slopes h (ab t)).1.deriv]
    have a : ∑ k, D.n k * mI K D k t ≤ ∑ k, D.n k * mI K D k H := Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (mn_mono (dm_of (h.cell k) (able_cell h (ab t) k)) (dm_of (h.cell k) (able_cell h (ab H) k)) ht.2.le) (h.n_pos k).le
    have b : mW K D 0 ≤ mW K D t := mn_mono (dm_W h (ab 0)) (dm_W h (ab t)) ht.1.le
    have := mul_le_mul_of_nonneg_left b h.N_pos.le
    unfold slopeP; linarith
  exact anti ⟨le_rfl, h0.le.trans hs⟩ ⟨h0.le, hs⟩ h0

/-- **Theorem 8** of growth.rst: if besides the shapes from `H` on are covered by finitely many sets, on each of which `P` has a ceiling below the limit at 0, there is no best curve. -/
theorem growth_none (h : D.Legal) (ht : Timed K D) (hK : K ≠ .cox) (hl : Late K D) {H : ℝ} (hc : Zx K D + ∑ k, D.n k * mI K D k H < D.N * mW K D 0) {ν : Type*} [Finite ν] (cover : ν → Set ℝ) (top : ν → ℝ) (hcov : Ici H ⊆ ⋃ i, cover i) (htop : ∀ i, ∀ s ∈ cover i, prof K D s ≤ top i)
    (hlow : ∀ i, top i < prof K D 0) : ¬∃ A s, BestCurve K D A s := by
  rintro ⟨A, s, hb⟩
  obtain ⟨hs, -, best⟩ := (growth_best_iff h ht).1 hb
  have s0 : 0 < s := by cases K <;> first | exact hs | exact absurd rfl hK
  have below : prof K D s < prof K D 0 := by
    rcases le_or_gt s H with l | l
    · exact growth_none_near h hl hc s0 l
    · obtain ⟨i, hi⟩ := mem_iUnion.1 (hcov (show s ∈ Ici H from l.le))
      exact (htop i s hi).trans_lt (hlow i)
  -- near 0 there are better ones
  obtain ⟨t, h1, h2⟩ := (((growth_slope_near h hl).2.eventually (lt_mem_nhds below)).and self_mem_nhdsWithin).exists
  have h2 : 0 < t := h2
  exact absurd (best t (by cases K <;> first | exact h2 | trivial)) (not_le.2 h1)

end Surpyval.GrowthCeiling

#print axioms Surpyval.GrowthCeiling.growth_hyperbola_convex
#print axioms Surpyval.GrowthCeiling.growth_integral_log_convex
#print axioms Surpyval.GrowthCeiling.chord_ceiling
#print axioms Surpyval.GrowthCeiling.growth_ceiling
#print axioms Surpyval.GrowthCeiling.growth_far_end
#print axioms Surpyval.GrowthCeiling.growth_none_near
#print axioms Surpyval.GrowthCeiling.growth_none
