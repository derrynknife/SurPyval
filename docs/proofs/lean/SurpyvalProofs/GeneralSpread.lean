import Mathlib

/-!
# The variance of a cut law

A number with a log-concave density varies no more once it is known to be in a range.

* `Good q s`: `q ≥ 0` is above 0 and without jumps on the interval `s`, 0 outside, has three moments, and `q(e) q(y - w) ≤ q(y) q(e - w)` for `y ≤ e` and `w ≥ 0`, which is what is used of log-concavity.
* `spread q`: the variance of the law with the density `q` over its integral.
* `cut_spread`: the variance given a range is at most the variance. This is "A variance" in the proof of Theorem 7a of `docs/proofs/gamma_beta_gompertz.rst`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GeneralSpread

/-- What is used of a density that is log-concave on an open interval `s` and 0 outside. -/
structure Good (q : ℝ → ℝ) (s : Set ℝ) : Prop where
  isOpen : IsOpen s
  conn : s.OrdConnected
  pos : ∀ x ∈ s, 0 < q x
  out : ∀ x ∉ s, q x = 0
  cont : ContinuousOn q s
  crossed : ∀ y e w, y ≤ e → 0 ≤ w → q e * q (y - w) ≤ q y * q (e - w)
  zero : Integrable q
  one : Integrable fun x => x * q x
  two : Integrable fun x => x ^ 2 * q x

variable {q : ℝ → ℝ} {s : Set ℝ} {a b e : ℝ}

lemma Good.nonneg (h : Good q s) (x : ℝ) : 0 ≤ q x := by
  by_cases hx : x ∈ s
  · exact (h.pos x hx).le
  · rw [h.out x hx]

/-- The integral of `q` up to `e`. -/
noncomputable def upTo (q : ℝ → ℝ) (e : ℝ) : ℝ := ∫ x in Iic e, q x

lemma upTo_diff {f : ℝ → ℝ} (hf : Integrable f) {x y : ℝ} (h : x ≤ y) : upTo f y - upTo f x = ∫ u in Ioc x y, f u := by
  unfold upTo
  rw [← Iic_union_Ioc_eq_Iic h, setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc hf.integrableOn hf.integrableOn, add_sub_cancel_left]

lemma upTo_cont {f : ℝ → ℝ} (hf : Integrable f) : Continuous (upTo f) := by
  have e : upTo f = fun e => upTo f 0 + ∫ u in (0 : ℝ)..e, f u := by
    funext e
    have := intervalIntegral.integral_Iic_sub_Iic (a := 0) (b := e) hf.integrableOn hf.integrableOn
    unfold upTo; linarith
  rw [e]
  exact continuous_const.add (intervalIntegral.continuous_primitive (fun x y => hf.intervalIntegrable) 0)

lemma upTo_slope {f : ℝ → ℝ} (hf : Integrable f) (c : ContinuousAt f e) : HasDerivAt (upTo f) (f e) e := by
  have k : upTo f = fun e => upTo f 0 + ∫ u in (0 : ℝ)..e, f u := by
    funext e
    have := intervalIntegral.integral_Iic_sub_Iic (a := 0) (b := e) hf.integrableOn hf.integrableOn
    unfold upTo; linarith
  rw [k]
  exact (intervalIntegral.integral_hasDerivAt_right hf.intervalIntegrable hf.aestronglyMeasurable.stronglyMeasurableAtFilter c).const_add _

/-- An integral up to `y` as one over the distances from it. -/
lemma upTo_shift (f : ℝ → ℝ) (y : ℝ) : upTo f y = ∫ w in Ici 0, f (y - w) := by
  unfold upTo
  have := (Measure.measurePreserving_sub_left volume y).setIntegral_preimage_emb (MeasurableEquiv.subLeft y).measurableEmbedding f (Iic y)
  rw [← this]
  congr 2
  ext w; simp

lemma shift_int {f : ℝ → ℝ} (hf : Integrable f) (y : ℝ) : Integrable fun w => f (y - w) := hf.comp_sub_left y

/-- `q(e) q(y - w) ≤ q(y) q(e - w)` holds of the integral as well. -/
lemma upTo_crossed (h : Good q s) {y e w : ℝ} (hy : y ≤ e) (hw : 0 ≤ w) : upTo q e * upTo q (y - w) ≤ upTo q y * upTo q (e - w) := by
  -- `e = y + z`; the parts above `y - w`, `e - w` of the two
  set z := e - y with hz
  have z0 : 0 ≤ z := sub_nonneg.2 hy
  have d1 := upTo_diff h.zero (x := y - w) (y := y) (by linarith)
  have d2 := upTo_diff h.zero (x := e - w) (y := e) (by linarith)
  have shift : ∫ u in Ioc (y - w) y, q (u + z) = ∫ u in Ioc (e - w) e, q u := by
    have := (measurePreserving_add_right volume z).setIntegral_preimage_emb (measurableEmbedding_addRight z) q (Ioc (e - w) e)
    rw [← this]; congr 2; ext u; simp only [mem_preimage, mem_Ioc]; constructor <;> rintro ⟨h1, h2⟩ <;> constructor <;> linarith
  -- pointwise, `u` above and `x` below
  have low : ∀ u ∈ Ioc (y - w) y, upTo q (y - w) * q (u + z) ≤ q u * upTo q (e - w) := fun u hu => by
    have e1 : upTo q (e - w) = ∫ x in Iic (y - w), q (x + z) := by
      have := (measurePreserving_add_right volume z).setIntegral_preimage_emb (measurableEmbedding_addRight z) q (Iic (e - w))
      unfold upTo; rw [← this]; congr 2; ext x; simp only [mem_preimage, mem_Iic]; constructor <;> intro <;> linarith
    rw [e1]; unfold upTo
    rw [← integral_mul_const, ← integral_const_mul]
    refine setIntegral_mono_on (h.zero.integrableOn.mul_const _) (((h.zero.comp_add_right z).integrableOn).const_mul _) measurableSet_Iic fun x hx => ?_
    have hx : x ≤ y - w := hx
    have := h.crossed u (u + z) (u - x) (by linarith) (by linarith [hu.1])
    rw [sub_sub_cancel, show u + z - (u - x) = x + z by ring] at this
    linarith
  have all := setIntegral_mono_on (((h.zero.comp_add_right z).integrableOn (s := Ioc (y - w) y)).const_mul (upTo q (y - w))) (h.zero.integrableOn.mul_const (upTo q (e - w))) measurableSet_Ioc low
  rw [integral_const_mul, integral_mul_const, shift, ← d1, ← d2] at all
  nlinarith

/-- `∫ (e - x) q` and `∫ (e - x)² q` up to `e`. -/
noncomputable def first (q : ℝ → ℝ) (e : ℝ) : ℝ := e * upTo q e - upTo (fun x => x * q x) e
noncomputable def second (q : ℝ → ℝ) (e : ℝ) : ℝ := e ^ 2 * upTo q e - 2 * e * upTo (fun x => x * q x) e + upTo (fun x => x ^ 2 * q x) e

/-- A function whose slope is `f ≥ 0`, and that goes to 0 at minus infinity, is the integral of `f`. -/
lemma of_slope {F f : ℝ → ℝ} (d : ∀ x, HasDerivAt F (f x) x) (cf : Continuous f) (f0 : ∀ x, 0 ≤ f x) (F0 : ∀ x, 0 ≤ F x) (low : Tendsto F atBot (𝓝 0)) (b : ℝ) : IntegrableOn f (Iic b) ∧ ∫ x in Iic b, f x = F b := by
  have i : IntegrableOn f (Iic b) := by
    refine integrableOn_Iic_of_intervalIntegral_norm_bounded (a := fun x : ℝ => x) (l := atBot) (F b) b (fun x => (cf.integrableOn_Icc).mono_set Ioc_subset_Icc_self) tendsto_id (Eventually.of_forall fun x => ?_)
    have e : ∫ u in x..b, ‖f u‖ = F b - F x := by
      simp only [norm_eq_abs, abs_of_nonneg (f0 _)]
      exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun u _ => d u) (cf.intervalIntegrable _ _)
    rw [e]; linarith [F0 x]
  exact ⟨i, by rw [integral_Iic_of_hasDerivAt_of_tendsto' (fun x _ => d x) i low, sub_zero]⟩

lemma upTo_nonneg {f : ℝ → ℝ} (f0 : ∀ x, 0 ≤ f x) (e : ℝ) : 0 ≤ upTo f e := setIntegral_nonneg measurableSet_Iic fun x _ => f0 x

lemma upTo_low (f : ℝ → ℝ) (hf : Integrable f) : Tendsto (upTo f) atBot (𝓝 0) := tendsto_integral_Iic_zero tendsto_id

lemma first_form (h : Good q s) (e : ℝ) : first q e = ∫ x in Iic e, (e - x) * q x := by
  unfold first upTo
  rw [← integral_const_mul, ← integral_sub (h.zero.integrableOn.const_mul e) h.one.integrableOn]
  exact integral_congr_ae (Eventually.of_forall fun x => by simp only; ring)

lemma second_form (h : Good q s) (e : ℝ) : second q e = ∫ x in Iic e, (e - x) ^ 2 * q x := by
  unfold second upTo
  have i0 := (h.zero.integrableOn (s := Iic e)).const_mul (e ^ 2)
  have i1 := (h.one.integrableOn (s := Iic e)).const_mul (2 * e)
  have k := integral_add (i0.sub i1) (h.two.integrableOn (s := Iic e))
  have k' := integral_sub i0 i1
  rw [integral_const_mul, integral_const_mul] at k'
  simp only [Pi.sub_apply] at k
  rw [k'] at k; rw [← k]
  exact integral_congr_ae (Eventually.of_forall fun x => by simp only; ring)

lemma first_nonneg (h : Good q s) (e : ℝ) : 0 ≤ first q e := by
  rw [first_form h]; exact setIntegral_nonneg measurableSet_Iic fun x hx => mul_nonneg (sub_nonneg.2 hx) (h.nonneg x)

lemma second_nonneg (h : Good q s) (e : ℝ) : 0 ≤ second q e := by
  rw [second_form h]; exact setIntegral_nonneg measurableSet_Iic fun x _ => mul_nonneg (sq_nonneg _) (h.nonneg x)

/-- How far `f(x + z)` is from its tangent, if the mean of a slope over the step is known to be between. -/
lemma slope_of_between {F f : ℝ → ℝ} (cf : Continuous f) (h : ∀ x y, x ≤ y → (y - x) * f x ≤ F y - F x ∧ F y - F x ≤ (y - x) * f y) (e : ℝ) : HasDerivAt F (f e) e := by
  rw [hasDerivAt_iff_tendsto_slope]
  have c : Tendsto f (𝓝[≠] e) (𝓝 (f e)) := (cf.tendsto e).mono_left nhdsWithin_le_nhds
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (g := fun x => min (f x) (f e)) (h := fun x => max (f x) (f e)) (by have := c.min (tendsto_const_nhds (x := f e)); rwa [min_self] at this) (by have := c.max (tendsto_const_nhds (x := f e)); rwa [max_self] at this) ?_ ?_ <;>
  · filter_upwards [self_mem_nhdsWithin] with x hx
    rw [slope_def_field]
    rcases lt_or_gt_of_ne hx with k | k
    · obtain ⟨a, b⟩ := h x e k.le
      have p : 0 < e - x := by linarith
      rw [← neg_sub (F e), ← neg_sub e, neg_div_neg_eq]
      first
        | exact (min_le_left _ _).trans ((le_div_iff₀ p).2 (by linarith))
        | exact ((div_le_iff₀ p).2 (by linarith)).trans (le_max_right _ _)
    · obtain ⟨a, b⟩ := h e x (le_of_lt k)
      have p : 0 < x - e := sub_pos.2 k
      first
        | exact (min_le_right _ _).trans ((le_div_iff₀ p).2 (by linarith))
        | exact ((div_le_iff₀ p).2 (by linarith)).trans (le_max_left _ _)

lemma first_slope (h : Good q s) (e : ℝ) : HasDerivAt (first q) (upTo q e) e := by
  refine slope_of_between (upTo_cont h.zero) (fun x y hxy => ?_) e
  have d0 := upTo_diff h.zero hxy
  have d1 := upTo_diff h.one hxy
  have i0 := h.zero.integrableOn (s := Ioc x y)
  have i1 := h.one.integrableOn (s := Ioc x y)
  have lo : x * ∫ u in Ioc x y, q u ≤ ∫ u in Ioc x y, u * q u := by
    rw [← integral_const_mul]; exact setIntegral_mono_on (i0.const_mul x) i1 measurableSet_Ioc fun u hu => mul_le_mul_of_nonneg_right hu.1.le (h.nonneg u)
  have hi : ∫ u in Ioc x y, u * q u ≤ y * ∫ u in Ioc x y, q u := by
    rw [← integral_const_mul]; exact setIntegral_mono_on i1 (i0.const_mul y) measurableSet_Ioc fun u hu => mul_le_mul_of_nonneg_right hu.2 (h.nonneg u)
  rw [← d0, ← d1] at lo hi
  unfold first
  constructor <;> nlinarith

lemma first_cont (h : Good q s) : Continuous (first q) := continuous_iff_continuousAt.2 fun e => (first_slope h e).continuousAt

lemma three (h : Good q s) (T : Set ℝ) (A B C : ℝ) : ∫ x in T, (A * q x + B * (x * q x) + C * (x ^ 2 * q x)) = A * (∫ x in T, q x) + B * (∫ x in T, x * q x) + C * ∫ x in T, x ^ 2 * q x := by
  have i0 := (h.zero.integrableOn (s := T)).const_mul A
  have i1 := (h.one.integrableOn (s := T)).const_mul B
  have i2 := (h.two.integrableOn (s := T)).const_mul C
  have k := integral_add (i0.add i1) i2
  have k' := integral_add i0 i1
  simp only [Pi.add_apply] at k k'
  rw [k, k', integral_const_mul, integral_const_mul, integral_const_mul]

lemma second_slope (h : Good q s) (e : ℝ) : HasDerivAt (second q) (2 * first q e) e := by
  refine slope_of_between (f := fun e => 2 * first q e) (by have := first_cont h; fun_prop) (fun x y hxy => ?_) e
  have d0 := upTo_diff h.zero hxy
  have d1 := upTo_diff h.one hxy
  have d2 := upTo_diff h.two hxy
  have z : 0 ≤ upTo q x := upTo_nonneg h.nonneg x
  -- `(y - u)² ≥ 0`, and `(y - u)² ≤ 2 (y - x) (y - u)`
  have sq : 0 ≤ ∫ u in Ioc x y, (y ^ 2 * q u + (-(2 * y)) * (u * q u) + 1 * (u ^ 2 * q u)) := setIntegral_nonneg measurableSet_Ioc fun u _ => by
    have := mul_nonneg (sq_nonneg (y - u)) (h.nonneg u); nlinarith
  have up : 0 ≤ ∫ u in Ioc x y, ((2 * (y - x) * y - y ^ 2) * q u + (2 * y - 2 * (y - x)) * (u * q u) + (-1) * (u ^ 2 * q u)) := setIntegral_nonneg measurableSet_Ioc fun u hu => by
    have k : 0 ≤ (y - u) * (2 * (y - x) - (y - u)) := mul_nonneg (by linarith [hu.2]) (by linarith [hu.1, hu.2])
    have := mul_nonneg k (h.nonneg u); nlinarith
  rw [three h, ← d0, ← d1, ← d2] at sq up
  have sz := mul_nonneg (sq_nonneg (y - x)) z
  unfold first second
  constructor <;> nlinarith

lemma first_low (h : Good q s) : Tendsto (first q) atBot (𝓝 0) := by
  have l := (upTo_low _ h.one).neg
  rw [neg_zero] at l
  refine squeeze_zero' (Eventually.of_forall (first_nonneg h)) ?_ l
  filter_upwards [eventually_le_atBot 0] with e he
  unfold first; have := mul_nonneg (neg_nonneg.2 he) (upTo_nonneg h.nonneg e); linarith

lemma second_low (h : Good q s) : Tendsto (second q) atBot (𝓝 0) := by
  have l := (upTo_low _ h.two).const_mul 2
  rw [mul_zero] at l
  refine squeeze_zero' (Eventually.of_forall (second_nonneg h)) ?_ l
  filter_upwards [eventually_le_atBot 0] with e he
  have a : upTo (fun x => x * q x) e ≤ 0 := setIntegral_nonpos measurableSet_Iic fun x hx => mul_nonpos_of_nonpos_of_nonneg ((mem_Iic.1 hx).trans he) (h.nonneg x)
  have b : e ^ 2 * upTo q e ≤ upTo (fun x => x ^ 2 * q x) e := by
    unfold upTo
    rw [← integral_const_mul]
    exact setIntegral_mono_on (h.zero.integrableOn.const_mul _) h.two.integrableOn measurableSet_Iic fun x hx => mul_le_mul_of_nonneg_right (by have : x ≤ e := hx; nlinarith) (h.nonneg x)
  unfold second
  have := mul_nonneg_of_nonpos_of_nonpos he a
  nlinarith

/-- The mean square of the distance from the end is at most twice the square of the mean distance. -/
lemma second_le (h : Good q s) (e : ℝ) : upTo q e * second q e ≤ 2 * first q e ^ 2 := by
  have cu := upTo_cont h.zero
  have F1 := fun y => of_slope (first_slope h) cu (upTo_nonneg h.nonneg) (first_nonneg h) (first_low h) y
  have F2 := of_slope (fun y => (second_slope h y).div_const 2) (by have := first_cont h; fun_prop) (fun y => by have := first_nonneg h y; positivity) (fun y => by have := second_nonneg h y; positivity) (by simpa using (second_low h).div_const 2) e
  -- `∫_y` of the integral against its value at `e`
  have step : ∀ y ≤ e, upTo q e * first q y ≤ upTo q y * first q e := fun y hy => by
    set z := e - y with hz
    have i := (measurePreserving_add_right volume z).integrableOn_comp_preimage (measurableEmbedding_addRight z) (f := upTo q) (s := Iic e)
    have pre : (fun x => x + z) ⁻¹' Iic e = Iic y := by ext x; simp only [mem_preimage, mem_Iic]; constructor <;> intro <;> linarith
    have k := (measurePreserving_add_right volume z).setIntegral_preimage_emb (measurableEmbedding_addRight z) (upTo q) (Iic e)
    rw [pre] at k i
    rw [← (F1 y).2, ← (F1 e).2, ← k, ← integral_const_mul, ← integral_const_mul]
    refine setIntegral_mono_on ((F1 y).1.const_mul _) ((i.2 (F1 e).1).const_mul _) measurableSet_Iic fun x hx => ?_
    have hx : x ≤ y := hx
    have := upTo_crossed h hy (w := y - x) (by linarith)
    rw [sub_sub_cancel, show e - (y - x) = x + z by ring] at this
    exact this
  have e2 : ∀ y, 2 * first q y / 2 = first q y := fun y => by ring
  simp only [e2] at F2
  have := setIntegral_mono_on (F2.1.const_mul (upTo q e)) ((F1 e).1.mul_const (first q e)) measurableSet_Iic fun y hy => step y hy
  rw [integral_const_mul, integral_mul_const, F2.2, (F1 e).2] at this
  linarith

/-- The variance of the law cut at `e`. -/
noncomputable def spreadTo (q : ℝ → ℝ) (e : ℝ) : ℝ := upTo (fun x => x ^ 2 * q x) e / upTo q e - (upTo (fun x => x * q x) e / upTo q e) ^ 2

/-- The variance of the law. -/
noncomputable def spread (q : ℝ → ℝ) : ℝ := (∫ x, x ^ 2 * q x) / (∫ x, q x) - ((∫ x, x * q x) / ∫ x, q x) ^ 2

lemma upTo_pos (h : Good q s) (hb : b ∈ s) (hbe : b ≤ e) : 0 < upTo q e := by
  obtain ⟨ε, hε, near⟩ := Metric.isOpen_iff.1 h.isOpen b hb
  unfold upTo
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall h.nonneg) h.zero.integrableOn]
  refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo (b - ε) b) fun x hx => ⟨(h.pos x (near (by rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> linarith [hx.1, hx.2]))).ne', hx.2.le.trans hbe⟩)
  simpa using hε

/-- Where the end is moved out, the variance does not fall. -/
lemma spreadTo_slope (h : Good q s) (he : e ∈ s) : ∃ v, 0 ≤ v ∧ HasDerivAt (spreadTo q) v e := by
  have A0 := upTo_pos h he le_rfl
  have c := h.cont.continuousAt (h.isOpen.mem_nhds he)
  have d0 := upTo_slope h.zero c
  have d1 := upTo_slope h.one (continuousAt_id.mul c)
  have d2 := upTo_slope h.two ((continuousAt_id.pow 2).mul c)
  refine ⟨_, ?_, (d2.div d0 A0.ne').sub ((d1.div d0 A0.ne').pow 2)⟩
  have k := second_le h e
  have q0 := h.nonneg e
  unfold first second at k
  have form : (e ^ 2 * q e * upTo q e - upTo (fun x => x ^ 2 * q x) e * q e) / upTo q e ^ 2 - 2 * (upTo (fun x => x * q x) e / upTo q e) * ((e * q e * upTo q e - upTo (fun x => x * q x) e * q e) / upTo q e ^ 2) =
      q e / upTo q e ^ 3 * (2 * (e * upTo q e - upTo (fun x => x * q x) e) ^ 2 - upTo q e * (e ^ 2 * upTo q e - 2 * e * upTo (fun x => x * q x) e + upTo (fun x => x ^ 2 * q x) e)) := by field_simp; ring
  have g := mul_nonneg (div_nonneg q0 (pow_pos A0 3).le) (sub_nonneg.2 k)
  rw [← form] at g
  simpa using g

lemma spreadTo_cont (h : Good q s) (hb : b ∈ s) : ContinuousOn (spreadTo q) (Ici b) := by
  have n : ∀ e ∈ Ici b, upTo q e ≠ 0 := fun e he => (upTo_pos h hb he).ne'
  exact ((upTo_cont h.two).continuousOn.div (upTo_cont h.zero).continuousOn n).sub (((upTo_cont h.one).continuousOn.div (upTo_cont h.zero).continuousOn n).pow 2)

/-- A law that is cut above varies no more than before. -/
lemma spreadTo_le (h : Good q s) (hb : b ∈ s) : spreadTo q b ≤ spread q := by
  by_cases inside : Ici b ⊆ s
  · have mono : MonotoneOn (spreadTo q) (Ici b) := monotoneOn_of_deriv_nonneg (convex_Ici b) (spreadTo_cont h hb) (fun x hx => by
      rw [interior_Ici] at hx; obtain ⟨v, -, d⟩ := spreadTo_slope h (inside (mem_Ici.2 (le_of_lt (mem_Ioi.1 hx)))); exact d.differentiableAt.differentiableWithinAt) fun x hx => by
      rw [interior_Ici] at hx; obtain ⟨v, v0, d⟩ := spreadTo_slope h (inside (mem_Ici.2 (le_of_lt (mem_Ioi.1 hx)))); rw [d.deriv]; exact v0
    have l : ∀ {f : ℝ → ℝ}, Integrable f → Tendsto (upTo f) atTop (𝓝 (∫ x, f x)) := fun hf => (aecover_Iic tendsto_id).integral_tendsto_of_countably_generated hf
    have M0 : (∫ x, q x) ≠ 0 := ((upTo_pos h hb le_rfl).trans_le (setIntegral_le_integral h.zero (Eventually.of_forall h.nonneg))).ne'
    have t : Tendsto (spreadTo q) atTop (𝓝 (spread q)) := ((l h.two).div (l h.zero) M0).sub (((l h.one).div (l h.zero) M0).pow 2)
    exact ge_of_tendsto t (by filter_upwards [eventually_ge_atTop b] with e he using mono (mem_Ici.2 le_rfl) he he)
  · obtain ⟨x, hx, hxs⟩ := not_subset.1 inside
    set T := Ici b ∩ sᶜ with hT
    have cT : IsClosed T := isClosed_Ici.inter h.isOpen.isClosed_compl
    have low : BddBelow T := ⟨b, fun y hy => hy.1⟩
    have m : sInf T ∈ T := cT.csInf_mem ⟨x, hx, hxs⟩ low
    set β := sInf T
    have lt : b < β := lt_of_le_of_ne m.1 fun k => m.2 (k ▸ hb)
    have ins : ∀ y ∈ Ico b β, y ∈ s := fun y hy => by
      by_contra k; exact absurd (csInf_le low (⟨hy.1, k⟩ : y ∈ T)) (not_le.2 hy.2)
    have mono : MonotoneOn (spreadTo q) (Icc b β) := monotoneOn_of_deriv_nonneg (convex_Icc b β) ((spreadTo_cont h hb).mono Icc_subset_Ici_self) (fun x hx => by
      rw [interior_Icc] at hx; obtain ⟨v, -, d⟩ := spreadTo_slope h (ins x ⟨hx.1.le, hx.2⟩); exact d.differentiableAt.differentiableWithinAt) fun x hx => by
      rw [interior_Icc] at hx; obtain ⟨v, v0, d⟩ := spreadTo_slope h (ins x ⟨hx.1.le, hx.2⟩); rw [d.deriv]; exact v0
    have beyond : ∀ y, β < y → q y = 0 := fun y hy => h.out y fun k => m.2 (h.conn.out hb k ⟨m.1, hy.le⟩)
    have whole : ∀ g : ℝ → ℝ, upTo (fun x => g x * q x) β = ∫ x, g x * q x := fun g => by
      unfold upTo; exact setIntegral_eq_integral_of_forall_compl_eq_zero fun y hy => by rw [beyond y (not_le.1 hy), mul_zero]
    have w0 : upTo q β = ∫ x, q x := by simpa using whole fun _ => 1
    have e : spreadTo q β = spread q := by unfold spreadTo spread; rw [whole (fun x => x ^ 2), whole (fun x => x), w0]
    rw [← e]; exact mono (left_mem_Icc.2 lt.le) (right_mem_Icc.2 lt.le) lt.le

/-- The law cut above is of the kind too. -/
lemma Good.cut (h : Good q s) (b : ℝ) : Good ((Iio b).indicator q) (s ∩ Iio b) where
  isOpen := h.isOpen.inter isOpen_Iio
  conn := h.conn.inter ordConnected_Iio
  pos := fun x hx => by rw [indicator_of_mem hx.2]; exact h.pos x hx.1
  out := fun x hx => by
    by_cases k : x ∈ Iio b
    · rw [indicator_of_mem k]; exact h.out x fun j => hx ⟨j, k⟩
    · exact indicator_of_notMem k _
  cont := (h.cont.mono inter_subset_left).congr fun x hx => indicator_of_mem hx.2 _
  crossed := fun y e w hy hw => by
    by_cases k : e < b
    · have k1 : y < b := by linarith
      have k2 : y - w < b := by linarith
      have k3 : e - w < b := by linarith
      rw [indicator_of_mem (mem_Iio.2 k), indicator_of_mem (mem_Iio.2 k1), indicator_of_mem (mem_Iio.2 k2), indicator_of_mem (mem_Iio.2 k3)]; exact h.crossed y e w hy hw
    · rw [indicator_of_notMem (fun j => k j), zero_mul]
      exact mul_nonneg (indicator_nonneg (fun x _ => h.nonneg x) _) (indicator_nonneg (fun x _ => h.nonneg x) _)
  zero := h.zero.indicator measurableSet_Iio
  one := (h.one.indicator measurableSet_Iio (s := Iio b)).congr (Eventually.of_forall fun x => by simp only [indicator]; split_ifs <;> simp)
  two := (h.two.indicator measurableSet_Iio (s := Iio b)).congr (Eventually.of_forall fun x => by simp only [indicator]; split_ifs <;> simp)

/-- And so is the law turned round. -/
lemma Good.flip (h : Good q s) : Good (fun x => q (-x)) ((fun x => -x) ⁻¹' s) where
  isOpen := h.isOpen.preimage continuous_neg
  conn := ⟨fun x hx y hy z hz => h.conn.out (x := -y) (y := -x) hy hx ⟨neg_le_neg hz.2, neg_le_neg hz.1⟩⟩
  pos := fun x hx => h.pos _ hx
  out := fun x hx => h.out _ hx
  cont := h.cont.comp continuous_neg.continuousOn fun x hx => hx
  crossed := fun y e w hy hw => by
    have := h.crossed (-e + w) (-y + w) w (by linarith) hw
    rw [add_sub_cancel_right, add_sub_cancel_right] at this
    rw [show -(y - w) = -y + w by ring, show -(e - w) = -e + w by ring]; linarith
  zero := h.zero.comp_neg
  one := (h.one.comp_neg.neg).congr (Eventually.of_forall fun x => by simp)
  two := (h.two.comp_neg).congr (Eventually.of_forall fun x => by simp)

lemma spread_cut (q : ℝ → ℝ) (b : ℝ) : spread ((Iio b).indicator q) = spreadTo q b := by
  have e : ∀ g : ℝ → ℝ, ∫ x, g x * (Iio b).indicator q x = upTo (fun x => g x * q x) b := fun g => by
    unfold upTo
    rw [integral_Iic_eq_integral_Iio, ← integral_indicator measurableSet_Iio]
    exact integral_congr_ae (Eventually.of_forall fun x => by simp only [indicator]; split_ifs <;> simp)
  have e0 := e fun _ => 1
  simp only [one_mul] at e0
  unfold spread spreadTo; rw [e (fun x => x ^ 2), e (fun x => x), e0]

lemma spread_flip (q : ℝ → ℝ) : spread (fun x => q (-x)) = spread q := by
  have e0 : ∫ x, q (-x) = ∫ x, q x := integral_neg_eq_self q volume
  have e1 : ∫ x, x * q (-x) = -∫ x, x * q x := by
    rw [← integral_neg_eq_self (fun x => x * q x) volume, ← integral_neg]; exact integral_congr_ae (Eventually.of_forall fun x => by simp)
  have e2 : ∫ x, x ^ 2 * q (-x) = ∫ x, x ^ 2 * q x := by
    rw [← integral_neg_eq_self (fun x => x ^ 2 * q x) volume]; exact integral_congr_ae (Eventually.of_forall fun x => by simp)
  unfold spread; rw [e0, e1, e2, neg_div, neg_sq]

/-- **The variance of a cut law** is at most the variance: a law with a log-concave density, and a range `a < x < b` in it, or one with no end below or above. -/
theorem cut_spread (h : Good q s) : (∀ b ∈ s, spread ((Iio b).indicator q) ≤ spread q) ∧ (∀ a ∈ s, spread ((Ioi a).indicator q) ≤ spread q) ∧ ∀ a ∈ s, ∀ b ∈ s, a < b → spread ((Ioi a).indicator ((Iio b).indicator q)) ≤ spread q := by
  have above : ∀ {q : ℝ → ℝ} {s : Set ℝ}, Good q s → ∀ b ∈ s, spread ((Iio b).indicator q) ≤ spread q := fun h b hb => by rw [spread_cut]; exact spreadTo_le h hb
  have below : ∀ {q : ℝ → ℝ} {s : Set ℝ}, Good q s → ∀ a ∈ s, spread ((Ioi a).indicator q) ≤ spread q := fun {q s} h a ha => by
    have k := above h.flip (-a) (by simpa using ha)
    have e : (Iio (-a)).indicator (fun x => q (-x)) = fun x => (Ioi a).indicator q (-x) := by
      funext x; simp only [indicator, mem_Iio, mem_Ioi, lt_neg]
    rwa [e, spread_flip, spread_flip] at k
  exact ⟨above h, below h, fun a ha b hb hab => (below (h.cut b) a ⟨ha, hab⟩).trans (above h b hb)⟩

end Surpyval.GeneralSpread

#print axioms Surpyval.GeneralSpread.cut_spread
