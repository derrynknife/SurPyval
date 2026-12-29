import Mathlib

/-!
# A law with a log-concave density: where it is, and how its tails fall

The first two steps of the proof of Lemma 1 of `docs/proofs/normal_direct_any.rst`, for the upper end. The density is `exp (φ y)` on an open interval `J`, with `φ` concave there, and 0 elsewhere.
-/

open Real Set Filter Topology MeasureTheory
open scoped Pointwise

namespace Surpyval.NormalDirectAnyLaw

/-- A law with a log-concave density on the open interval `J`. -/
structure Law (J : Set ℝ) (φ : ℝ → ℝ) : Prop where
  op : IsOpen J
  conc : ConcaveOn ℝ J φ
  one : ∫ y in J, exp (φ y) = 1

/-- The density on the whole line. -/
noncomputable def dn (J : Set ℝ) (φ : ℝ → ℝ) : ℝ → ℝ := J.indicator fun y => exp (φ y)

/-- The chance to be above `x`. -/
noncomputable def up (J : Set ℝ) (φ : ℝ → ℝ) (x : ℝ) : ℝ := ∫ y in Ioi x, dn J φ y

variable {J : Set ℝ} {φ : ℝ → ℝ}

lemma dn_nonneg (y : ℝ) : 0 ≤ dn J φ y := indicator_nonneg (fun _ _ => (exp_pos _).le) y

lemma dn_in {y : ℝ} (h : y ∈ J) : dn J φ y = exp (φ y) := indicator_of_mem h _

section Basic

variable (h : Law J φ)
include h

lemma Law.oc : J.OrdConnected := h.conc.1.ordConnected

lemma Law.integrableOn : IntegrableOn (fun y => exp (φ y)) J := by
  by_contra hn
  have := h.one
  rw [integral_undef hn] at this; exact zero_ne_one this

lemma Law.integrable : Integrable (dn J φ) := (integrable_indicator_iff h.op.measurableSet).2 h.integrableOn

lemma Law.total : ∫ y, dn J φ y = 1 := by rw [dn, integral_indicator h.op.measurableSet, h.one]

lemma Law.up_sub (x x' : ℝ) : up J φ x - up J φ x' = ∫ y in x..x', dn J φ y := intervalIntegral.integral_Ioi_sub_Ioi' h.integrable.integrableOn h.integrable.integrableOn |> fun e => e

lemma Law.continuous_up : Continuous (up J φ) := by
  have e : up J φ = fun x => up J φ 0 - ∫ y in (0 : ℝ)..x, dn J φ y := by funext x; rw [← h.up_sub 0 x]; ring
  rw [e]
  exact continuous_const.sub (intervalIntegral.continuous_primitive (fun a b => h.integrable.intervalIntegrable) 0)

lemma Law.up_anti : Antitone (up J φ) := fun x y hxy =>
  setIntegral_mono_set h.integrable.integrableOn (Eventually.of_forall dn_nonneg) (Eventually.of_forall fun _ ht => Ioi_subset_Ioi hxy ht)

lemma Law.cont : ContinuousOn φ J := h.conc.continuousOn h.op

lemma Law.hasDeriv_up {x : ℝ} (hx : x ∈ J) : HasDerivAt (up J φ) (-exp (φ x)) x := by
  have e : up J φ = fun t => up J φ x - ∫ y in x..t, dn J φ y := by funext t; rw [← h.up_sub x t]; ring
  have c : ContinuousAt (dn J φ) x := by
    have a : ContinuousAt (fun y => exp (φ y)) x := ((h.cont x hx).continuousAt (h.op.mem_nhds hx)).rexp
    exact a.congr (by filter_upwards [h.op.mem_nhds hx] with y hy; exact (dn_in hy).symm)
  have d := intervalIntegral.integral_hasDerivAt_right (a := x) (b := x) (h.integrable.intervalIntegrable) (h.integrable.aestronglyMeasurable.stronglyMeasurableAtFilter) c
  rw [e]
  refine (d.const_sub _).congr_deriv ?_
  rw [dn_in hx]

lemma Law.up_pos {x : ℝ} (hx : x ∈ J) : 0 < up J φ x := by
  obtain ⟨ε, hε, hb⟩ := Metric.isOpen_iff.1 h.op x hx
  have hx' : x + ε / 2 ∈ J := hb (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
  have anti : StrictAntiOn (up J φ) (Icc x (x + ε / 2)) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc _ _) h.continuous_up.continuousOn fun t ht => ?_
    rw [(h.hasDeriv_up (h.oc.out hx hx' (interior_subset ht))).deriv]; linarith [exp_pos (φ t)]
  have a := anti (left_mem_Icc.2 (by linarith)) (right_mem_Icc.2 (by linarith)) (show x < x + ε / 2 by linarith)
  have b : 0 ≤ up J φ (x + ε / 2) := integral_nonneg dn_nonneg
  linarith

/-- The hazard rises. -/
lemma Law.hazard {x x' : ℝ} (hx : x ∈ J) (hx' : x' ∈ J) (hle : x ≤ x') : exp (φ x) * up J φ x' ≤ exp (φ x') * up J φ x := by
  set δ := x' - x with hδ
  have pt : ∀ y ∈ Ioi x', exp (φ x) * dn J φ y ≤ exp (φ x') * dn J φ (y - δ) := fun y hy => by
    have hy : x' < y := hy
    by_cases hyJ : y ∈ J
    · have hm : y - δ ∈ J := h.oc.out hx hyJ ⟨by rw [hδ]; linarith, by rw [hδ]; linarith⟩
      rw [dn_in hyJ, dn_in hm, ← exp_add, ← exp_add, exp_le_exp]
      -- `x'` and `y - δ` are between `x` and `y`, as far from the one as from the other
      have p : 0 < y - x := by linarith
      set w := δ / (y - x) with hw
      have w0 : 0 ≤ w := div_nonneg (by linarith) p.le
      have w1 : w ≤ 1 := (div_le_one p).2 (by linarith)
      have wp : w * (y - x) = δ := div_mul_cancel₀ _ p.ne'
      have a := h.conc.2 hx hyJ (sub_nonneg.2 w1) w0 (by ring)
      have b := h.conc.2 hx hyJ w0 (sub_nonneg.2 w1) (by ring)
      simp only [smul_eq_mul] at a b
      rw [show (1 - w) * x + w * y = x' by linarith] at a
      rw [show w * x + (1 - w) * y = y - δ by linarith] at b
      linarith
    · rw [dn, indicator_of_notMem hyJ, mul_zero]
      exact mul_nonneg (exp_pos _).le (dn_nonneg _)
  have i1 : IntegrableOn (fun y => exp (φ x) * dn J φ y) (Ioi x') := (h.integrable.const_mul _).integrableOn
  have i2 : IntegrableOn (fun y => exp (φ x') * dn J φ (y - δ)) (Ioi x') := ((h.integrable.comp_sub_right δ).const_mul _).integrableOn
  have k := setIntegral_mono_on i1 i2 measurableSet_Ioi pt
  rw [integral_const_mul, integral_const_mul] at k
  have e : ∫ y in Ioi x', dn J φ (y - δ) = up J φ x := by
    rw [up, ← integral_indicator measurableSet_Ioi, ← integral_indicator measurableSet_Ioi, ← integral_sub_right_eq_self (fun y => (Ioi x).indicator (dn J φ) y) δ]
    congr 1; funext y
    have : y ∈ Ioi x' ↔ y - δ ∈ Ioi x := by simp only [mem_Ioi, hδ]; constructor <;> intro <;> linarith
    by_cases hy : y ∈ Ioi x'
    · rw [indicator_of_mem hy, indicator_of_mem (this.1 hy)]
    · rw [indicator_of_notMem hy, indicator_of_notMem (fun h' => hy (this.2 h'))]
  rw [e] at k; exact k

/-- Every share between 0 and 1 is the chance to be above some place of `J`. -/
lemma Law.quantile {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∃ x ∈ J, up J φ x = p := by
  have low : Tendsto (up J φ) atTop (𝓝 0) := by
    have a := intervalIntegral_tendsto_integral_Ioi 0 h.integrable.integrableOn tendsto_id
    have b := a.const_sub (up J φ 0)
    simp only [id] at b
    rw [show up J φ 0 - ∫ y in Ioi 0, dn J φ y = 0 from sub_self _] at b
    refine b.congr fun x => ?_
    rw [← h.up_sub 0 x]; ring
  have high : Tendsto (up J φ) atBot (𝓝 1) := by
    have a := intervalIntegral_tendsto_integral_Iic 0 h.integrable.integrableOn tendsto_id
    have b := a.add_const (up J φ 0)
    have e' : (∫ y in Iic 0, dn J φ y) + up J φ 0 = 1 := by
      rw [← h.total]; exact intervalIntegral.integral_Iic_add_Ioi h.integrable.integrableOn h.integrable.integrableOn
    rw [e'] at b
    refine b.congr fun x => ?_
    simp only [id]; rw [← h.up_sub x 0]; ring
  obtain ⟨u, hu⟩ := (low.eventually (gt_mem_nhds h0)).exists
  obtain ⟨v, hv⟩ := (high.eventually (lt_mem_nhds h1)).exists
  obtain ⟨x, hx⟩ := mem_range_of_exists_le_of_exists_ge h.continuous_up ⟨u, hu.le⟩ ⟨v, hv.le⟩
  refine ⟨x, ?_, hx⟩
  by_contra hxJ
  -- `J` is all on one side of `x`
  by_cases hs : ∃ y ∈ J, x < y
  · obtain ⟨y, hy, hxy⟩ := hs
    have : up J φ x = 1 := by
      rw [up, ← h.total, ← integral_indicator measurableSet_Ioi]
      congr 1; funext t
      by_cases ht : t ∈ Ioi x
      · rw [indicator_of_mem ht]
      · rw [indicator_of_notMem ht, dn, indicator_of_notMem fun htJ => hxJ (h.oc.out htJ hy ⟨not_lt.1 ht, hxy.le⟩)]
    rw [hx] at this; linarith
  · push Not at hs
    have : up J φ x = 0 := by
      rw [up, ← integral_indicator measurableSet_Ioi]
      refine integral_eq_zero_of_ae (Eventually.of_forall fun t => ?_)
      by_cases ht : t ∈ Ioi x
      · rw [indicator_of_mem ht, dn, indicator_of_notMem fun htJ => absurd (hs t htJ) (not_le.2 ht)]; rfl
      · rw [indicator_of_notMem ht]; rfl
    rw [hx] at this; linarith

end Basic

/-! ## The mirror image -/

lemma Law.mirror (h : Law J φ) : Law (-J) fun y => φ (-y) where
  op := h.op.neg
  conc := by
    refine ⟨h.conc.1.neg, fun x hx y hy a b ha hb hab => ?_⟩
    have := h.conc.2 (x := -x) hx (y := -y) hy ha hb hab
    rw [smul_neg, smul_neg, ← neg_add] at this
    exact this
  one := by
    have := integral_neg_eq_self (dn J φ) volume
    rw [h.total] at this
    rw [← this, ← integral_indicator h.op.neg.measurableSet]
    congr 1

lemma dn_mirror (y : ℝ) : dn (-J) (fun y => φ (-y)) y = dn J φ (-y) := rfl

lemma Law.up_mirror (h : Law J φ) (x : ℝ) : up (-J) (fun y => φ (-y)) (-x) = 1 - up J φ x := by
  have a : up (-J) (fun y => φ (-y)) (-x) = ∫ y in Iic x, dn J φ y := by
    rw [up]; simp only [dn_mirror]; rw [integral_comp_neg_Ioi (-x) (dn J φ), neg_neg]
  have b := intervalIntegral.integral_Iic_add_Ioi (b := x) h.integrable.integrableOn h.integrable.integrableOn
  rw [h.total] at b
  rw [a, up]; linarith

/-! ## The upper end -/

/-- (1) and (2) of the proof of Lemma 1. Between `a` and `b` is all but the share `α` at each end, and `ℓ ≤ log((1 - α) / α)`. Then the density at `b` is at least `α ℓ / (b - a)`, and beyond `b` the chance falls at least as fast as `α e^(-ℓ (c - b) / (b - a))`. -/
lemma Law.upper (h : Law J φ) {a b α ℓ : ℝ} (ha : a ∈ J) (hb : b ∈ J) (hab : a < b) (hα : 0 < α) (ua : up J φ a = 1 - α) (ub : up J φ b = α) (hℓ : ℓ ≤ log ((1 - α) / α)) :
    α * ℓ / (b - a) ≤ exp (φ b) ∧ ∀ c ∈ J, b ≤ c → up J φ c ≤ α * exp (-(ℓ / (b - a) * (c - b))) := by
  have L := sub_pos.2 hab
  have u1 : 0 < 1 - α := ua ▸ h.up_pos ha
  set r := exp (φ b) / α with hr
  have d : ∀ y ∈ J, HasDerivAt (fun y => log (up J φ y) + r * y) (-exp (φ y) / up J φ y + r) y := fun y hy => by
    exact (((h.hasDeriv_up hy).log (h.up_pos hy).ne').add ((hasDerivAt_id y).const_mul r)).congr_deriv (by rw [mul_one])
  have r1 : ℓ / (b - a) ≤ r := by
    have mono : MonotoneOn (fun y => log (up J φ y) + r * y) (Icc a b) :=
      monotoneOn_of_deriv_nonneg (convex_Icc a b) (fun y hy => (d y (h.oc.out ha hb hy)).continuousAt.continuousWithinAt) (fun y hy => (d y (h.oc.out ha hb (interior_subset hy))).differentiableAt.differentiableWithinAt) fun y hy => by
        have hy := interior_subset hy
        have hyJ := h.oc.out ha hb hy
        rw [(d y hyJ).deriv]
        have k := h.hazard hyJ hb hy.2
        rw [ub] at k
        have : exp (φ y) / up J φ y ≤ r := by rw [hr, div_le_div_iff₀ (h.up_pos hyJ) hα]; exact k
        rw [neg_div]; linarith
    have k := mono (left_mem_Icc.2 hab.le) (right_mem_Icc.2 hab.le) hab.le
    simp only [ua, ub] at k
    rw [log_div u1.ne' hα.ne'] at hℓ
    rw [div_le_iff₀ L]; linarith
  constructor
  · rw [mul_div_assoc]
    calc α * (ℓ / (b - a)) ≤ α * r := mul_le_mul_of_nonneg_left r1 hα.le
      _ = _ := by rw [hr]; field_simp
  · intro c hc hbc
    have anti : AntitoneOn (fun y => log (up J φ y) + r * y) (Icc b c) :=
      antitoneOn_of_deriv_nonpos (convex_Icc b c) (fun y hy => (d y (h.oc.out hb hc hy)).continuousAt.continuousWithinAt) (fun y hy => (d y (h.oc.out hb hc (interior_subset hy))).differentiableAt.differentiableWithinAt) fun y hy => by
        have hy := interior_subset hy
        have hyJ := h.oc.out hb hc hy
        rw [(d y hyJ).deriv]
        have k := h.hazard hb hyJ hy.1
        rw [ub] at k
        have : r ≤ exp (φ y) / up J φ y := by rw [hr, div_le_div_iff₀ hα (h.up_pos hyJ)]; exact k
        rw [neg_div]; linarith
    have k := anti (left_mem_Icc.2 hbc) (right_mem_Icc.2 hbc) hbc
    simp only [ub] at k
    have : log (up J φ c) ≤ log α + -(ℓ / (b - a) * (c - b)) := by
      have := mul_le_mul_of_nonneg_right r1 (sub_nonneg.2 hbc)
      linarith
    have := exp_le_exp.2 this
    rwa [exp_add, exp_log (h.up_pos hc), exp_log hα] at this

end Surpyval.NormalDirectAnyLaw

#print axioms Surpyval.NormalDirectAnyLaw.Law.upper
#print axioms Surpyval.NormalDirectAnyLaw.Law.quantile
