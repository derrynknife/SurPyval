import SurpyvalProofs.OtherMeasuresSkewness

/-!
# The skewness of `exp (u W)`

A Weibull, a LogNormal and a LogLogistic of the scale 1 are `exp (u W)`, with `W` of the standard law of the log of the age and `u` one over the shape (or `sigma`).
Its skewness rises strictly with `u` (by Lemma B, as `exp (u' W)` is a power above 1 of `exp (u W)`), is continuous, and starts from that of `W`. So where it has no upper
limit each value above that of `W` is taken once, and no other. That is the shape part of Theorem 5 of other_measures.rst.
-/

open MeasureTheory Set Real Filter Topology ProbabilityTheory
open Surpyval.OtherMeasuresSkewness

namespace Surpyval.OtherMeasuresSkewnessPowers

variable {P : Measure ℝ} {U : Set ℝ}

/-- A law with a density above 0 whose exponentials have means, and the `u` for which `exp (u W)` has three moments. -/
structure Powers (P : Measure ℝ) (U : Set ℝ) : Prop where
  prob : IsProbabilityMeasure P
  all : ∀ a b, a < b → P (Ioo a b) ≠ 0
  single : ∀ c, P {c} = 0
  near : ∀ s ∈ Ioo (-1 : ℝ) 1, Integrable (fun w => exp (s * w)) P
  pos : ∀ u ∈ U, 0 < u
  opened : IsOpen U
  conn : U.OrdConnected
  start : ∃ e > 0, Ioo 0 e ⊆ U
  three : ∀ u ∈ U, Integrable (fun w => exp (3 * u * w)) P

/-- The mean of `exp (s W)`. -/
noncomputable def M (P : Measure ℝ) (s : ℝ) : ℝ := ∫ w, exp (s * w) ∂P

/-- The skewness of `exp (u W)`. -/
noncomputable def skewAt (P : Measure ℝ) (u : ℝ) : ℝ := skewOf P fun w => exp (u * w)

/-- By the first three moments. -/
lemma skew_formula [IsProbabilityMeasure P] {f : ℝ → ℝ} (h : Has3 P f) : skewOf P f =
    (∫ x, f x ^ 3 ∂P - 3 * (∫ x, f x ∂P) * ∫ x, f x ^ 2 ∂P + 2 * (∫ x, f x ∂P) ^ 3) / √(∫ x, f x ^ 2 ∂P - (∫ x, f x ∂P) ^ 2) ^ 3 := by
  rw [skewOf, third_eq h, varOf_eq h]; rfl

lemma var_pos_of [IsProbabilityMeasure P] {f : ℝ → ℝ} (h : Has3 P f) (hs : ∀ c, P {c} = 0) (hf : Function.Injective f) :
    0 < ∫ x, f x ^ 2 ∂P - (∫ x, f x ∂P) ^ 2 := by
  have e := varOf_eq h
  change _ = _ - (∫ x, f x ∂P) ^ 2 at e
  rw [← e]
  refine lt_of_le_of_ne (integral_nonneg fun x => sq_nonneg _) fun h0 => ?_
  have i : Integrable (fun x => (f x - meanOf P f) ^ 2) P := by
    refine (h.i2.sub ((h.i1.const_mul (2 * meanOf P f)).sub (integrable_const (meanOf P f ^ 2)))).congr (ae_of_all _ fun x => ?_)
    simp only [Pi.sub_apply]; ring
  have hz := zero_of_mean i (ae_of_all _ fun x => sq_nonneg _) h0.symm
  obtain ⟨x0, h1⟩ := hz.exists
  have hne : ∀ᵐ x ∂P, x ≠ x0 := by rw [ae_iff]; simpa using hs x0
  obtain ⟨x1, h2, h3⟩ := (hz.and hne).exists
  refine h3 (hf ?_)
  have a1 := sub_eq_zero.1 ((pow_eq_zero_iff two_ne_zero).1 h1)
  have a2 := sub_eq_zero.1 ((pow_eq_zero_iff two_ne_zero).1 h2)
  rw [a1, a2]

namespace Powers

variable (h : Powers P U)
include h

lemma set_mem {s : ℝ} (hs : s ∈ Ioo (-1 : ℝ) 1) : s ∈ integrableExpSet id P := h.near s hs

lemma mem {u s : ℝ} (hu : u ∈ U) (h0 : -1 < s) (h1 : s ≤ 3 * u) : s ∈ integrableExpSet id P := by
  rcases lt_or_ge s 1 with hs | hs
  · exact h.set_mem ⟨h0, hs⟩
  · exact (convex_integrableExpSet (X := id) (μ := P)).ordConnected.out (h.set_mem (s := 0) ⟨by norm_num, by norm_num⟩) (h.three u hu)
      ⟨by linarith, h1⟩

lemma int {u s : ℝ} (hu : u ∈ U) (h0 : -1 < s) (h1 : s ≤ 3 * u) : Integrable (fun w => exp (s * w)) P := h.mem hu h0 h1

lemma inner {u s : ℝ} (hu : u ∈ U) (h0 : -1 < s) (h1 : s ≤ 3 * u) : s ∈ interior (integrableExpSet id P) := by
  obtain ⟨u', hu', huU⟩ : ∃ u' ∈ U, u < u' := by
    obtain ⟨e, he, hb⟩ := Metric.isOpen_iff.1 h.opened u hu
    exact ⟨u + e / 2, hb (by rw [Metric.mem_ball, Real.dist_eq, abs_of_pos] <;> linarith), by linarith⟩
  exact mem_interior.2 ⟨Ioo (-1) (3 * u'), fun t ht => h.mem hu' ht.1 ht.2.le, isOpen_Ioo, h0, by linarith⟩

lemma has3 {u : ℝ} (hu : u ∈ U) : Has3 P fun w => exp (u * w) := by
  have hp := h.pos u hu
  refine ⟨h.int hu (by linarith) (by linarith), (h.int hu (s := 2 * u) (by linarith) (by linarith)).congr (ae_of_all _ fun w => ?_),
    (h.three u hu).congr (ae_of_all _ fun w => ?_)⟩
  · simp only [← exp_nat_mul]; congr 1; push_cast; ring
  · simp only [← exp_nat_mul]; congr 1; push_cast; ring

omit h in
lemma m2 (u : ℝ) : ∫ w, exp (u * w) ^ 2 ∂P = M P (2 * u) := integral_congr_ae (ae_of_all _ fun w => by
  simp only [← exp_nat_mul]; congr 1; push_cast; ring)
omit h in
lemma m3 (u : ℝ) : ∫ w, exp (u * w) ^ 3 ∂P = M P (3 * u) := integral_congr_ae (ae_of_all _ fun w => by
  simp only [← exp_nat_mul]; congr 1; push_cast; ring)

lemma inj {u : ℝ} (hu : u ∈ U) : Function.Injective fun w : ℝ => exp (u * w) := fun a b e => by
  have := exp_injective e
  exact mul_left_cancel₀ (h.pos u hu).ne' this

lemma var_pos {u : ℝ} (hu : u ∈ U) : 0 < M P (2 * u) - M P u ^ 2 := by
  have := h.prob
  have := var_pos_of (h.has3 hu) h.single (h.inj hu)
  rwa [m2] at this

lemma skew_eq {u : ℝ} (hu : u ∈ U) :
    skewAt P u = (M P (3 * u) - 3 * M P u * M P (2 * u) + 2 * M P u ^ 3) / √(M P (2 * u) - M P u ^ 2) ^ 3 := by
  have := h.prob
  rw [skewAt, skew_formula (h.has3 hu), m2, m3]; rfl

/-! ## It rises -/

omit h in
lemma map_meanOf {f φ : ℝ → ℝ} (hφ : Measurable φ) (hf : Measurable f) : meanOf (P.map φ) f = meanOf P (f ∘ φ) :=
  integral_map hφ.aemeasurable hf.aestronglyMeasurable

omit h in
lemma map_skewOf {f φ : ℝ → ℝ} (hφ : Measurable φ) (hf : Measurable f) : skewOf (P.map φ) f = skewOf P (f ∘ φ) := by
  unfold skewOf varOf
  rw [map_meanOf hφ hf, integral_map hφ.aemeasurable ((hf.sub_const _).pow_const 3).aestronglyMeasurable,
    integral_map hφ.aemeasurable ((hf.sub_const _).pow_const 2).aestronglyMeasurable]
  rfl

omit h in
lemma map_has3 {f φ : ℝ → ℝ} (hφ : Measurable φ) (hf : Measurable f) (h : Has3 P (f ∘ φ)) : Has3 (P.map φ) f :=
  ⟨(integrable_map_measure hf.aestronglyMeasurable hφ.aemeasurable).2 h.i1,
    (integrable_map_measure (hf.pow_const 2).aestronglyMeasurable hφ.aemeasurable).2 h.i2,
    (integrable_map_measure (hf.pow_const 3).aestronglyMeasurable hφ.aemeasurable).2 h.i3⟩

/-- **The skewness rises strictly.** -/
lemma rises : StrictMonoOn (skewAt P) U := by
  intro u hu u' hu' hlt
  have := h.prob
  have hp := h.pos u hu
  set φ : ℝ → ℝ := fun w => exp (u * w) with hφd
  have hφ : Measurable φ := by fun_prop
  have hprob : IsProbabilityMeasure (P.map φ) := ⟨by rw [Measure.map_apply hφ MeasurableSet.univ, preimage_univ, measure_univ]⟩
  have hpow : Measurable fun x : ℝ => x ^ (u' / u) := by fun_prop
  have hr : 1 < u' / u := (one_lt_div hp).2 hlt
  have e : (fun x : ℝ => x ^ (u' / u)) ∘ φ = fun w => exp (u' * w) := by
    funext w
    simp only [Function.comp, hφd, ← exp_mul]; congr 1; field_simp
  have pre : ∀ a b : ℝ, 0 < a → 0 < b → φ ⁻¹' Ioo a b = Ioo (log a / u) (log b / u) := fun a b ha hb => by
    ext w
    simp only [hφd, mem_preimage, mem_Ioo, div_lt_iff₀ hp, lt_div_iff₀ hp, ← log_lt_iff_lt_exp ha, ← lt_log_iff_exp_lt hb, mul_comm u w]
  have key := skewness_rises (P := P.map φ) (I := Ioi 0) (k := fun x => x ^ (u' / u)) isOpen_Ioi
    ((ae_map_iff hφ.aemeasurable measurableSet_Ioi).2 (ae_of_all _ fun w => exp_pos _))
    (fun c => by
      rw [Measure.map_apply hφ (measurableSet_singleton c)]
      refine measure_mono_null (t := {log c / u}) (fun w hw => ?_) (h.single _)
      have hw : exp (u * w) = c := hw
      rw [mem_singleton_iff, ← hw, log_exp]; field_simp)
    (fun a ha b hb hab => by
      rw [Measure.map_apply hφ measurableSet_Ioo, pre a b ha hb]
      exact h.all _ _ ((div_lt_div_iff_of_pos_right hp).2 (log_lt_log ha hab)))
    ((convexOn_rpow hr.le).subset Ioi_subset_Ici_self (convex_Ioi 0))
    (fun x hx y hy hxy => rpow_le_rpow (le_of_lt hx) hxy (by linarith))
    (by
      rintro ⟨a, b, hl⟩
      have hs := (strictConvexOn_rpow hr).2 (x := 1) (y := 3) (by norm_num : (1:ℝ) ∈ Ici 0) (by norm_num : (3:ℝ) ∈ Ici 0) (by norm_num)
        (by norm_num : (0:ℝ) < 1 / 2) (by norm_num : (0:ℝ) < 1 / 2) (by norm_num)
      have l1 := hl 1 (by norm_num); have l2 := hl 2 (by norm_num); have l3 := hl 3 (by norm_num)
      simp only [smul_eq_mul] at hs
      rw [show (1 / 2 * 1 + 1 / 2 * 3 : ℝ) = 2 by norm_num, l2, l1, l3] at hs
      linarith)
    (map_has3 hφ measurable_id' (h.has3 hu))
    (map_has3 hφ hpow (by rw [e]; exact h.has3 hu'))
  rw [map_skewOf hφ measurable_id', map_skewOf hφ hpow, e] at key
  exact key

/-! ## It is continuous -/

lemma M_cont {u s : ℝ} (hu : u ∈ U) (h0 : -1 < s) (h1 : s ≤ 3 * u) : ContinuousAt (M P) s := by
  have := (continuousOn_mgf (X := id) (μ := P)).continuousAt (isOpen_interior.mem_nhds (h.inner hu h0 h1))
  exact this

lemma cont : ContinuousOn (skewAt P) U := by
  have hf : ContinuousOn (fun u => (M P (3 * u) - 3 * M P u * M P (2 * u) + 2 * M P u ^ 3) / √(M P (2 * u) - M P u ^ 2) ^ 3) U := by
    intro u hu
    have hp := h.pos u hu
    have c1 : ContinuousAt (M P) u := h.M_cont hu (by linarith) (by linarith)
    have c2 : ContinuousAt (fun u => M P (2 * u)) u := ContinuousAt.comp (f := fun u : ℝ => 2 * u) (h.M_cont hu (by linarith) (by linarith)) (by fun_prop)
    have c3 : ContinuousAt (fun u => M P (3 * u)) u := ContinuousAt.comp (f := fun u : ℝ => 3 * u) (h.M_cont hu (by linarith) (by linarith)) (by fun_prop)
    refine ContinuousAt.continuousWithinAt (((c3.sub ((c1.const_mul 3).mul c2)).add ((c1.pow 3).const_mul 2)).div ((c2.sub (c1.pow 2)).sqrt.pow 3) ?_)
    have := sqrt_pos.2 (h.var_pos hu); positivity
  exact hf.congr fun u hu => h.skew_eq hu

/-! ## Where it starts -/

omit h in
/-- A size of `(exp (u w) - 1) / u` that does not depend on `u`. -/
lemma bound {u w : ℝ} (hu : 0 < u) (hu1 : u ≤ 1 / 12) : |(exp (u * w) - 1) / u| ^ 3 ≤ 384 * (exp (1 / 2 * w) + exp (-1 / 2 * w)) := by
  have h1 : |(exp (u * w) - 1) / u| ≤ |w| * exp (|w| / 12) := by
    rw [abs_div, abs_of_pos hu, div_le_iff₀ hu]
    have a1 : |exp (u * w) - 1| ≤ |u * w| * exp |u * w| := by
      rcases le_total 0 (u * w) with hx | hx
      · rw [abs_of_nonneg hx, abs_of_nonneg (by linarith [one_le_exp hx])]
        have := add_one_le_exp (-(u * w))
        have e : exp (-(u * w)) * exp (u * w) = 1 := by rw [← exp_add]; simp
        nlinarith [exp_pos (u * w)]
      · rw [abs_of_nonpos hx, abs_of_nonpos (by linarith [exp_le_one_iff.2 hx])]
        have := add_one_le_exp (u * w)
        have := one_le_exp (neg_nonneg.2 hx)
        nlinarith
    refine a1.trans ?_
    rw [abs_mul, abs_of_pos hu]
    have : exp (u * |w|) ≤ exp (|w| / 12) := exp_le_exp.2 (by nlinarith [abs_nonneg w])
    calc u * |w| * exp (u * |w|) ≤ u * |w| * exp (|w| / 12) := by gcongr
      _ = _ := by ring
  have h2 : |w| ^ 3 ≤ 384 * exp (|w| / 4) := by
    have := pow_div_factorial_le_exp (|w| / 4) (by positivity) 3
    have e : (|w| / 4) ^ 3 / (Nat.factorial 3 : ℝ) = |w| ^ 3 / 384 := by rw [show Nat.factorial 3 = 6 by rfl]; push_cast; ring
    rw [e, div_le_iff₀ (by norm_num)] at this; linarith
  calc |(exp (u * w) - 1) / u| ^ 3 ≤ (|w| * exp (|w| / 12)) ^ 3 := by gcongr
    _ = |w| ^ 3 * exp (|w| / 4) := by rw [mul_pow, ← exp_nat_mul]; congr 2; push_cast; ring
    _ ≤ 384 * exp (|w| / 4) * exp (|w| / 4) := by gcongr
    _ = 384 * exp (|w| / 2) := by rw [mul_assoc, ← exp_add]; congr 2; ring
    _ ≤ _ := by
      gcongr
      rcases abs_cases w with ⟨e, -⟩ | ⟨e, -⟩ <;> rw [e]
      · have := exp_pos (-1 / 2 * w); rw [show w / 2 = 1 / 2 * w by ring]; linarith
      · have := exp_pos (1 / 2 * w); rw [show -w / 2 = -1 / 2 * w by ring]; linarith

omit h in
lemma pow_le_cube {y : ℝ} (hy : 0 ≤ y) {j : ℕ} (hj : j ≤ 3) : y ^ j ≤ 1 + y ^ 3 := by
  rcases le_total y 1 with h1 | h1
  · linarith [pow_le_one₀ hy h1 (n := j), pow_nonneg hy 3]
  · linarith [pow_le_pow_right₀ h1 hj]

lemma dominated (j : ℕ) (hj : j ≤ 3) : Integrable (fun w => w ^ j) P ∧ Tendsto (fun u => ∫ w, ((exp (u * w) - 1) / u) ^ j ∂P) (𝓝[>] 0) (𝓝 (∫ w, w ^ j ∂P)) := by
  have := h.prob
  have ib : Integrable (fun w => 1 + 384 * (exp (1 / 2 * w) + exp (-1 / 2 * w))) P :=
    (integrable_const 1).add (((h.near (1 / 2) (by norm_num)).add (h.near (-1 / 2) (by norm_num))).const_mul 384)
  have lim : ∀ w : ℝ, Tendsto (fun u => (exp (u * w) - 1) / u) (𝓝[>] 0) (𝓝 w) := fun w => by
    have hd : HasDerivAt (fun u : ℝ => exp (u * w)) w 0 := by
      have := ((hasDerivAt_id (0 : ℝ)).mul_const w).exp
      simpa using this
    have := (hasDerivAt_iff_tendsto_slope_zero.1 hd).mono_left (nhdsGT_le_nhdsNE 0)
    refine this.congr fun u => ?_
    simp only [zero_add, zero_mul, exp_zero, smul_eq_mul]; ring
  have small : ∀ᶠ u : ℝ in 𝓝[>] 0, 0 < u ∧ u ≤ 1 / 12 := by
    filter_upwards [Ioc_mem_nhdsGT (show (0 : ℝ) < 1 / 12 by norm_num)] with u hu using hu
  have dom : ∀ u : ℝ, 0 < u ∧ u ≤ 1 / 12 → ∀ w, ‖((exp (u * w) - 1) / u) ^ j‖ ≤ 1 + 384 * (exp (1 / 2 * w) + exp (-1 / 2 * w)) := fun u hu w => by
    rw [norm_pow, norm_eq_abs]
    exact (pow_le_cube (abs_nonneg _) hj).trans (by linarith [bound (w := w) hu.1 hu.2])
  refine ⟨?_, tendsto_integral_filter_of_dominated_convergence _ (Eventually.of_forall fun u => by fun_prop)
    (by filter_upwards [small] with u hu using ae_of_all _ (dom u hu)) ib (ae_of_all _ fun w => (lim w).pow j)⟩
  refine ib.mono' (by fun_prop) (ae_of_all _ fun w => ?_)
  exact le_of_tendsto ((lim w).pow j).norm (by filter_upwards [small] with u hu using dom u hu w)

lemma has3_id : Has3 P fun w => w :=
  ⟨by simpa using (h.dominated 1 (by norm_num)).1, (h.dominated 2 (by norm_num)).1, (h.dominated 3 le_rfl).1⟩

/-- **It starts from the skewness of `W`.** -/
lemma starts : Tendsto (skewAt P) (𝓝[>] 0) (𝓝 (skewOf P fun w => w)) := by
  have := h.prob
  have t1 := (h.dominated 1 (by norm_num)).2
  have t2 := (h.dominated 2 (by norm_num)).2
  have t3 := (h.dominated 3 le_rfl).2
  simp only [pow_one] at t1
  have v0 := var_pos_of h.has3_id h.single fun a b e => e
  rw [skew_formula h.has3_id]
  have lim := ((t3.sub ((t1.const_mul 3).mul t2)).add ((t1.pow 3).const_mul 2)).div ((t2.sub (t1.pow 2)).sqrt.pow 3)
    (pow_ne_zero 3 (sqrt_pos.2 v0).ne')
  refine lim.congr' ?_
  obtain ⟨e, he, heU⟩ := h.start
  filter_upwards [Ioo_mem_nhdsGT he] with u hu
  have hu0 : 0 < u := hu.1
  have hh := h.has3 (heU hu)
  have ea : (fun w => (exp (u * w) - 1) / u) = fun w => -1 / u + 1 / u * exp (u * w) := by funext w; ring
  have := skewOf_affine hh (-1 / u) (one_div_pos.2 hu0)
  rw [skewAt, ← this, ← ea, skew_formula (by rw [ea]; exact hh.affine _ _)]
  rfl

/-! ## Which values it takes -/

/-- If the skewness has no upper limit, each value above that of `W` is taken by one `u`, and no other value by any. -/
lemma one_shape (hbig : ∀ B, ∃ u ∈ U, B < skewAt P u) (g : ℝ) :
    ((∃ u ∈ U, skewAt P u = g) ↔ skewOf P (fun w => w) < g) ∧ ∀ u ∈ U, ∀ u' ∈ U, skewAt P u = g → skewAt P u' = g → u = u' := by
  refine ⟨⟨?_, fun hg => ?_⟩, fun u hu u' hu' e e' => h.rises.injOn hu hu' (e.trans e'.symm)⟩
  · rintro ⟨u, hu, rfl⟩
    obtain ⟨e, he, heU⟩ := h.start
    have hp := h.pos u hu
    have hm : min (e / 2) (u / 2) ∈ U := heU ⟨by positivity, (min_le_left _ _).trans_lt (by linarith)⟩
    refine lt_of_le_of_lt (le_of_tendsto h.starts ?_) (h.rises hm hu ((min_le_right _ _).trans_lt (by linarith)))
    filter_upwards [Ioo_mem_nhdsGT (show 0 < min (e / 2) (u / 2) by positivity)] with t ht
    exact (h.rises (heU ⟨ht.1, ht.2.trans ((min_le_left _ _).trans_lt (by linarith))⟩) hm ht.2).le
  · obtain ⟨e, he, heU⟩ := h.start
    obtain ⟨u1, h1, h1'⟩ := ((h.starts.eventually (eventually_lt_nhds hg)).and (Ioo_mem_nhdsGT he)).exists
    obtain ⟨u2, h2, h2'⟩ := hbig g
    have hle : u1 ≤ u2 := by
      by_contra hn
      exact absurd (h.rises h2 (heU h1') (not_le.1 hn)) (not_lt.2 (h1.trans h2').le)
    obtain ⟨u, hu, hgu⟩ := intermediate_value_Icc hle (h.cont.mono (h.conn.out (heU h1') h2)) ⟨h1.le, h2'.le⟩
    exact ⟨u, h.conn.out (heU h1') h2 hu, hgu⟩

lemma M_pos (s : ℝ) (hi : Integrable (fun w => exp (s * w)) P) : 0 < M P s := by
  have := h.prob
  exact integral_exp_pos hi

/-- The third moment is at least the square of the second over the first. -/
lemma lyapunov {u : ℝ} (hu : u ∈ U) : M P (2 * u) ^ 2 ≤ M P u * M P (3 * u) := by
  have := h.prob
  have hh := h.has3 hu
  have p1 := h.M_pos u hh.i1
  set c := M P (2 * u) / M P u with hc
  have h0 : 0 ≤ ∫ w, exp (u * w) * (exp (u * w) - c) ^ 2 ∂P := integral_nonneg fun w => by positivity
  have e : ∀ w, exp (u * w) * (exp (u * w) - c) ^ 2 = exp (u * w) ^ 3 - (2 * c * exp (u * w) ^ 2 - c ^ 2 * exp (u * w)) := fun w => by ring
  have j : Integrable (fun w => 2 * c * exp (u * w) ^ 2 - c ^ 2 * exp (u * w)) P := (hh.i2.const_mul _).sub (hh.i1.const_mul _)
  simp only [e] at h0
  rw [integral_sub hh.i3 j, integral_sub (hh.i2.const_mul _) (hh.i1.const_mul _), integral_const_mul, integral_const_mul, m2, m3] at h0
  change 0 ≤ M P (3 * u) - (2 * c * M P (2 * u) - c ^ 2 * M P u) at h0
  have hc' : c * M P u = M P (2 * u) := by rw [hc]; field_simp
  have := mul_nonneg h0 p1.le
  have e2 : (M P (3 * u) - (2 * c * M P (2 * u) - c ^ 2 * M P u)) * M P u = M P u * M P (3 * u) - M P (2 * u) ^ 2 := by rw [← hc']; ring
  linarith

/-- A size of the skewness from below: with `r² = E X² / (E X)²` above 3 it is at least `r - 3 / r`. -/
lemma skew_ge {u r : ℝ} (hu : u ∈ U) (hr : 0 < r) (hr3 : 3 ≤ r ^ 2) (he : M P (2 * u) = r ^ 2 * M P u ^ 2) : r - 3 / r ≤ skewAt P u := by
  have hh := h.has3 hu
  have p1 := h.M_pos u hh.i1
  have v := h.var_pos hu
  have ly := h.lyapunov hu
  rw [h.skew_eq hu]
  have hs := sqrt_pos.2 v
  have h3 : r ^ 4 * M P u ^ 3 ≤ M P (3 * u) := by
    have : (r ^ 4 * M P u ^ 3) * M P u ≤ M P (3 * u) * M P u := by rw [he] at ly; nlinarith
    exact le_of_mul_le_mul_right this p1
  have hle : √(M P (2 * u) - M P u ^ 2) ≤ r * M P u := by
    rw [sqrt_le_left (by positivity), he]; nlinarith [sq_nonneg (M P u)]
  rw [le_div_iff₀ (by positivity)]
  have c1 : 0 ≤ r - 3 / r := by rw [sub_nonneg, div_le_iff₀ hr]; nlinarith
  calc (r - 3 / r) * √(M P (2 * u) - M P u ^ 2) ^ 3 ≤ (r - 3 / r) * (r * M P u) ^ 3 := by gcongr
    _ = r ^ 4 * M P u ^ 3 - 3 * M P u * (r ^ 2 * M P u ^ 2) := by field_simp
    _ ≤ _ := by rw [he]; nlinarith [pow_pos p1 3]

end Powers

end Surpyval.OtherMeasuresSkewnessPowers

#print axioms Surpyval.OtherMeasuresSkewnessPowers.Powers.one_shape
