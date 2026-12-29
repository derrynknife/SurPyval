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

/-- The mean square of the distance from the end is at most twice the square of the mean distance. -/
lemma second_le (h : Good q s) (e : ℝ) : upTo q e * second q e ≤ 2 * first q e ^ 2 := by
  sorry

end Surpyval.GeneralSpread
