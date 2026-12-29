import SurpyvalProofs.OtherMeasuresBuckleyJames

/-!
# Buckley and James: no solution, and many

`docs/proofs/other_measures.rst`, after Theorem 24: "the equations can have no solution, or several". Shown on two small samples, by the
Kaplan-Meier estimate of the residuals in each of their orders: four units of which every `γ` fails, and three of which every `γ < 0` is a
solution. (The page's own examples have ages with logs that are not fractions, and were computed.)
-/

open Real Set Matrix

namespace Surpyval.OtherMeasuresBuckleyJamesExamples

open Surpyval.OtherMeasuresBuckleyJames

set_option linter.unusedSimpArgs false
set_option linter.unreachableTactic false
set_option linter.unusedTactic false
set_option linter.unnecessarySeqFocus false

/-- Three units with the log ages 0 and the covariate 0, 0 and 1; only the third failed. -/
def three : Data (Fin 3) 1 where
  Y _ := 0
  z i _ := (![0, 0, 1] : Fin 3 → ℝ) i
  failed i := i = 2
  w _ := 1

/-- Four units with the log ages 0, 0, 0 and 1 and the covariate 0, 0, 1 and 2; only the third failed. -/
def fourth : Data (Fin 4) 1 where
  Y := ![0, 0, 0, 1]
  z i _ := (![0, 0, 1, 2] : Fin 4 → ℝ) i
  failed i := i = 2
  w _ := 1

lemma three_slopes (y : Fin 3 → ℝ) : three.slopes y 0 = y 2 - (y 0 + y 1) / 2 := by
  have hz : three.zbar 0 = 1 / 3 := by simp [Data.zbar, three, Fin.sum_univ_three]
  have hg : three.gram = Matrix.of fun _ _ => 2 / 3 := by
    funext j k
    obtain rfl : j = 0 := Subsingleton.elim _ _
    obtain rfl : k = 0 := Subsingleton.elim _ _
    rw [Data.gram, hz, Matrix.of_apply]; simp [three, Fin.sum_univ_three]; norm_num
  have hi : three.gram⁻¹ = Matrix.of fun _ _ => 3 / 2 := by
    refine Matrix.inv_eq_left_inv ?_
    ext j k
    obtain rfl : j = 0 := Subsingleton.elim _ _
    obtain rfl : k = 0 := Subsingleton.elim _ _
    rw [Matrix.mul_apply, Fin.sum_univ_one, hg, Matrix.of_apply, Matrix.of_apply]; norm_num
  rw [Data.slopes, hi]
  simp only [mulVec, dotProduct, Fin.sum_univ_one, hz, Matrix.of_apply]
  simp [three, Fin.sum_univ_three]; ring

lemma fourth_slopes (y : Fin 4 → ℝ) : fourth.slopes y 0 = (-3 * (y 0 + y 1) + y 2 + 5 * y 3) / 11 := by
  have hz : fourth.zbar 0 = 3 / 4 := by simp [Data.zbar, fourth, Fin.sum_univ_four]; norm_num
  have hg : fourth.gram = Matrix.of fun _ _ => 11 / 4 := by
    funext j k
    obtain rfl : j = 0 := Subsingleton.elim _ _
    obtain rfl : k = 0 := Subsingleton.elim _ _
    rw [Data.gram, hz, Matrix.of_apply]; simp [fourth, Fin.sum_univ_four]; norm_num
  have hi : fourth.gram⁻¹ = Matrix.of fun _ _ => 4 / 11 := by
    refine Matrix.inv_eq_left_inv ?_
    ext j k
    obtain rfl : j = 0 := Subsingleton.elim _ _
    obtain rfl : k = 0 := Subsingleton.elim _ _
    rw [Matrix.mul_apply, Fin.sum_univ_one, hg, Matrix.of_apply, Matrix.of_apply]; norm_num
  rw [Data.slopes, hi]
  simp only [mulVec, dotProduct, Fin.sum_univ_one, hz, Matrix.of_apply]
  simp [fourth, Fin.sum_univ_four]; ring

section small
open Classical

/-- `three` with the failure above the two that still run -/
lemma three_km {e : Fin 3 → ℝ} {a : ℝ} (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (h : 0 < a) :
    three.surv e 0 = 1 ∧ three.surv e a = 0 ∧ three.jump e a = 1 ∧ (Data.values e).filter (0 < ·) = {a} := by
  have hv : Data.values e = {0, a} := by
    ext v; simp [Data.values, Fin.exists_fin_succ, e0, e1, e2, eq_comm]
  have d0 : three.died e 0 = 0 := by
    simp [Data.died, Fin.sum_univ_three, Fin.forall_fin_succ, e0, e1, e2, three, h.ne', h.not_ge]
  have da : three.died e a = 1 := by
    simp [Data.died, Fin.sum_univ_three, e0, e1, e2, three, h.ne]
  have ra : three.risk e a = 1 := by
    have hw : ∀ j, three.w j = 1 := fun _ => rfl
    simp only [Data.risk, Fin.sum_univ_three, hw, e0, e1, e2]; norm_num [h.not_ge]
  have s0 : three.surv e 0 = 1 := by
    simp [Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, h.not_ge, d0]
  have sa : three.surv e a = 0 := by
    rw [Data.surv, hv]
    refine Finset.prod_eq_zero (i := a) (by simp) ?_
    rw [da, ra]; norm_num
  refine ⟨s0, sa, ?_, ?_⟩
  · have : three.before e a = 1 := by
      simp [Data.before, hv, Finset.filter_insert, Finset.filter_singleton, h, d0]
    rw [Data.jump, this, sa]; norm_num
  · simp [hv, Finset.filter_insert, Finset.filter_singleton, h]

/-- "The equations can have several": for `three` every `γ < 0` is a solution. -/
theorem buckley_many {g : ℝ} (hg : g < 0) : three.round ![g] = ![g] := by
  have e0 : three.res ![g] 0 = 0 := by simp [Data.res, three]
  have e1 : three.res ![g] 1 = 0 := by simp [Data.res, three]
  have e2 : three.res ![g] 2 = -g := by simp [Data.res, three]
  obtain ⟨s0, -, ja, hf⟩ := three_km e0 e1 e2 (by linarith)
  have i0 : three.imputed ![g] 0 = -g := by
    rw [Data.imputed, e0, s0, hf]; simp [ja]; simp [three]
  have i1 : three.imputed ![g] 1 = -g := by
    rw [Data.imputed, e1, s0, hf]; simp [ja]; simp [three]
  have i2 : three.imputed ![g] 2 = 0 := by
    have hd : three.failed 2 := rfl
    rw [Data.imputed, ite_eq_left (Or.inl hd)]; rfl
  funext j
  obtain rfl : j = 0 := Subsingleton.elim _ _
  rw [Data.round, three_slopes, i0, i1, i2]; simp

/-! Four units, of which the first two have the residual 0. -/

section four
variable {e : Fin 4 → ℝ} {a b : ℝ} (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b)
include e0 e1 e2 e3

lemma four_values : Data.values e = {0, a, b} := by
  ext v; simp [Data.values, Fin.exists_fin_succ, e0, e1, e2, e3, eq_comm]

lemma four_risk (v : ℝ) : fourth.risk e v = (if v ≤ 0 then 2 else 0) + (if v ≤ a then 1 else 0) + if v ≤ b then 1 else 0 := by
  have hw : ∀ j, fourth.w j = 1 := fun _ => rfl
  simp only [Data.risk, Fin.sum_univ_four, hw, e0, e1, e2, e3]
  split_ifs <;> norm_num

lemma four_died (v : ℝ) : fourth.died e v = (if a = v then 1 else 0) +
    if 0 ≤ v ∧ a ≤ v ∧ b ≤ v then (if v = 0 then 2 else 0) + (if v = b then 1 else 0) else 0 := by
  have hw : ∀ j, fourth.w j = 1 := fun _ => rfl
  have f0 : ¬fourth.failed 0 := by simp [fourth]
  have f1 : ¬fourth.failed 1 := by simp [fourth]
  have f2 : fourth.failed 2 := rfl
  have f3 : ¬fourth.failed 3 := by simp [fourth]
  have hall : (∀ k, e k ≤ v) ↔ 0 ≤ v ∧ a ≤ v ∧ b ≤ v := by
    constructor
    · intro h; exact ⟨e0 ▸ h 0, e2 ▸ h 2, e3 ▸ h 3⟩
    · rintro ⟨h0, h1, h2⟩ k
      fin_cases k
      · exact e0.trans_le h0
      · exact e1.trans_le h0
      · exact e2.trans_le h1
      · exact e3.trans_le h2
  simp only [Data.died, Fin.sum_univ_four, hw, hall, f0, f1, f2, f3, false_or, true_or, and_true, e0, e1, e2, e3, eq_comm (a := (0 : ℝ)),
    eq_comm (a := b)]
  by_cases h : 0 ≤ v ∧ a ≤ v ∧ b ≤ v <;> simp only [h, and_true, and_false, ite_true, ite_false] <;> split_ifs <;> norm_num

end four

section orders
variable {e : Fin 4 → ℝ} {a b : ℝ}

lemma order_above (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : 0 < a ∧ a < b) :
    fourth.surv e 0 = 1 ∧
    fourth.surv e b = 0 ∧
    ∑ v ∈ (Data.values e).filter (0 < ·), fourth.jump e v * v = 1 / 2 * a + 1 / 2 * b := by
  obtain ⟨h1, h2⟩ := h
  have k0 : (0 : ℝ) ≤ a := by linarith
  have k1 : (0 : ℝ) < a := by linarith
  have k2 : ¬(0 : ℝ) = a := by intro h; linarith
  have k3 : (0 : ℝ) ≤ b := by linarith
  have k4 : (0 : ℝ) < b := by linarith
  have k5 : ¬(0 : ℝ) = b := by intro h; linarith
  have k6 : ¬a ≤ 0 := by linarith
  have k7 : ¬a < 0 := by linarith
  have k8 : ¬a = 0 := by intro h; linarith
  have k9 : a ≤ b := by linarith
  have k10 : a < b := by linarith
  have k11 : ¬a = b := by intro h; linarith
  have k12 : ¬b ≤ 0 := by linarith
  have k13 : ¬b < 0 := by linarith
  have k14 : ¬b = 0 := by intro h; linarith
  have k15 : ¬b ≤ a := by linarith
  have k16 : ¬b < a := by linarith
  have k17 : ¬b = a := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17] <;> norm_num <;> try ring_nf

lemma order_level (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : a = 0 ∧ 0 < b) :
    fourth.surv e 0 = 3 / 4 ∧
    fourth.surv e b = 0 ∧
    ∑ v ∈ (Data.values e).filter (0 < ·), fourth.jump e v * v = 3 / 4 * b := by
  obtain ⟨rfl, h2⟩ := h
  have k0 : (0 : ℝ) ≤ b := by linarith
  have k1 : (0 : ℝ) < b := by linarith
  have k2 : ¬(0 : ℝ) = b := by intro h; linarith
  have k3 : ¬b ≤ 0 := by linarith
  have k4 : ¬b < 0 := by linarith
  have k5 : ¬b = 0 := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5] <;> norm_num <;> try ring_nf

lemma order_between (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : a < 0 ∧ 0 < b) :
    fourth.surv e 0 = 3 / 4 ∧
    fourth.surv e b = 0 ∧
    ∑ v ∈ (Data.values e).filter (0 < ·), fourth.jump e v * v = 3 / 4 * b := by
  obtain ⟨h1, h2⟩ := h
  have k0 : ¬(0 : ℝ) ≤ a := by linarith
  have k1 : ¬(0 : ℝ) < a := by linarith
  have k2 : ¬(0 : ℝ) = a := by intro h; linarith
  have k3 : (0 : ℝ) ≤ b := by linarith
  have k4 : (0 : ℝ) < b := by linarith
  have k5 : ¬(0 : ℝ) = b := by intro h; linarith
  have k6 : a ≤ 0 := by linarith
  have k7 : a < 0 := by linarith
  have k8 : ¬a = 0 := by intro h; linarith
  have k9 : a ≤ b := by linarith
  have k10 : a < b := by linarith
  have k11 : ¬a = b := by intro h; linarith
  have k12 : ¬b ≤ 0 := by linarith
  have k13 : ¬b < 0 := by linarith
  have k14 : ¬b = 0 := by intro h; linarith
  have k15 : ¬b ≤ a := by linarith
  have k16 : ¬b < a := by linarith
  have k17 : ¬b = a := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17] <;> norm_num <;> try ring_nf

lemma order_top (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : a < 0 ∧ b = 0) :
    fourth.surv e 0 = 0 ∧
    fourth.surv e b = 0 := by
  obtain ⟨h1, rfl⟩ := h
  have k0 : ¬(0 : ℝ) ≤ a := by linarith
  have k1 : ¬(0 : ℝ) < a := by linarith
  have k2 : ¬(0 : ℝ) = a := by intro h; linarith
  have k3 : a ≤ 0 := by linarith
  have k4 : a < 0 := by linarith
  have k5 : ¬a = 0 := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5] <;> norm_num <;> try ring_nf

lemma order_below (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : a < b ∧ b < 0) :
    fourth.surv e 0 = 0 ∧
    fourth.surv e b = 3 / 4 ∧
    ∑ v ∈ (Data.values e).filter (b < ·), fourth.jump e v * v = 0 := by
  obtain ⟨h1, h2⟩ := h
  have k0 : ¬(0 : ℝ) ≤ a := by linarith
  have k1 : ¬(0 : ℝ) < a := by linarith
  have k2 : ¬(0 : ℝ) = a := by intro h; linarith
  have k3 : ¬(0 : ℝ) ≤ b := by linarith
  have k4 : ¬(0 : ℝ) < b := by linarith
  have k5 : ¬(0 : ℝ) = b := by intro h; linarith
  have k6 : a ≤ 0 := by linarith
  have k7 : a < 0 := by linarith
  have k8 : ¬a = 0 := by intro h; linarith
  have k9 : a ≤ b := by linarith
  have k10 : a < b := by linarith
  have k11 : ¬a = b := by intro h; linarith
  have k12 : b ≤ 0 := by linarith
  have k13 : b < 0 := by linarith
  have k14 : ¬b = 0 := by intro h; linarith
  have k15 : ¬b ≤ a := by linarith
  have k16 : ¬b < a := by linarith
  have k17 : ¬b = a := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17] <;> norm_num <;> try ring_nf

lemma order_pair (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : a = b ∧ b < 0) :
    fourth.surv e 0 = 0 ∧
    fourth.surv e b = 3 / 4 ∧
    ∑ v ∈ (Data.values e).filter (b < ·), fourth.jump e v * v = 0 := by
  obtain ⟨rfl, h2⟩ := h
  have k0 : ¬(0 : ℝ) ≤ a := by linarith
  have k1 : ¬(0 : ℝ) < a := by linarith
  have k2 : ¬(0 : ℝ) = a := by intro h; linarith
  have k3 : a ≤ 0 := by linarith
  have k4 : a < 0 := by linarith
  have k5 : ¬a = 0 := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5] <;> norm_num <;> try ring_nf

lemma order_last (e0 : e 0 = 0) (e1 : e 1 = 0) (e2 : e 2 = a) (e3 : e 3 = b) (h : b < a ∧ a < 0) :
    fourth.surv e 0 = 0 ∧
    fourth.surv e b = 1 ∧
    ∑ v ∈ (Data.values e).filter (b < ·), fourth.jump e v * v = 1 / 3 * a := by
  obtain ⟨h1, h2⟩ := h
  have k0 : ¬(0 : ℝ) ≤ a := by linarith
  have k1 : ¬(0 : ℝ) < a := by linarith
  have k2 : ¬(0 : ℝ) = a := by intro h; linarith
  have k3 : ¬(0 : ℝ) ≤ b := by linarith
  have k4 : ¬(0 : ℝ) < b := by linarith
  have k5 : ¬(0 : ℝ) = b := by intro h; linarith
  have k6 : a ≤ 0 := by linarith
  have k7 : a < 0 := by linarith
  have k8 : ¬a = 0 := by intro h; linarith
  have k9 : ¬a ≤ b := by linarith
  have k10 : ¬a < b := by linarith
  have k11 : ¬a = b := by intro h; linarith
  have k12 : b ≤ 0 := by linarith
  have k13 : b < 0 := by linarith
  have k14 : ¬b = 0 := by intro h; linarith
  have k15 : b ≤ a := by linarith
  have k16 : b < a := by linarith
  have k17 : ¬b = a := by intro h; linarith
  have hv := four_values e0 e1 e2 e3
  have hr := four_risk e0 e1 e2 e3
  have hd := four_died e0 e1 e2 e3
  refine ⟨?_, ?_, ?_⟩ <;>
    simp [Data.jump, Data.before, Data.surv, hv, Finset.filter_insert, Finset.filter_singleton, hr, hd, k0, k1, k2, k3, k4, k5, k6, k7, k8, k9, k10, k11, k12, k13, k14, k15, k16, k17] <;> norm_num <;> try ring_nf

end orders

/-- the round of `fourth` from what stands in the place of the first and the last unit -/
lemma fourth_round {g x y : ℝ} (h0 : fourth.imputed ![g] 0 = x) (h1 : fourth.imputed ![g] 1 = x) (h3 : fourth.imputed ![g] 3 = y) :
    fourth.round ![g] 0 = (-6 * x + 5 * y) / 11 := by
  have hd : fourth.failed 2 := rfl
  have h2 : fourth.imputed ![g] 2 = 0 := by rw [Data.imputed, ite_eq_left (Or.inl hd)]; rfl
  rw [Data.round, fourth_slopes, h0, h1, h2, h3]; ring

/-- "The equations can have no solution": `fourth` has none. -/
theorem buckley_none : ¬∃ g : Fin 1 → ℝ, fourth.round g = g := by
  rintro ⟨g', hg'⟩
  obtain ⟨g, rfl⟩ : ∃ g : ℝ, g' = ![g] := ⟨g' 0, by ext j; rw [Subsingleton.elim j 0]; rfl⟩
  have e0 : fourth.res ![g] 0 = 0 := by simp [Data.res, fourth]
  have e1 : fourth.res ![g] 1 = 0 := by simp [Data.res, fourth]
  have e2 : fourth.res ![g] 2 = -g := by simp [Data.res, fourth]
  have e3 : fourth.res ![g] 3 = 1 - 2 * g := by simp [Data.res, fourth]
  have f0 : ¬fourth.failed 0 := by simp [fourth]
  have f1 : ¬fourth.failed 1 := by simp [fourth]
  have f3 : ¬fourth.failed 3 := by simp [fourth]
  have y0 : fourth.Y 0 = 0 := rfl
  have y1 : fourth.Y 1 = 0 := rfl
  have y3 : fourth.Y 3 = 1 := rfl
  have z0 : fourth.z 0 ⬝ᵥ ![g] = 0 := by simp [fourth]
  have z1 : fourth.z 1 ⬝ᵥ ![g] = 0 := by simp [fourth]
  have z3 : fourth.z 3 ⬝ᵥ ![g] = 2 * g := by simp [fourth]
  -- what a unit gets if something is above it, and if nothing is
  have keep : ∀ i, fourth.surv (fourth.res ![g]) (fourth.res ![g] i) = 0 → fourth.imputed ![g] i = fourth.Y i := fun i h => by
    rw [Data.imputed, ite_eq_left (Or.inr h)]
  have mean : ∀ i, ¬fourth.failed i → ∀ s t, fourth.surv (fourth.res ![g]) (fourth.res ![g] i) = s → s ≠ 0 →
      ∑ v ∈ (Data.values (fourth.res ![g])).filter (fourth.res ![g] i < ·), fourth.jump (fourth.res ![g]) v * v = t →
      fourth.imputed ![g] i = fourth.z i ⬝ᵥ ![g] + t / s := fun i hf s t hs hs0 ht => by
    rw [Data.imputed, ite_eq_right (not_or.mpr ⟨hf, by rw [hs]; exact hs0⟩), ht, hs]
  have hroot := congrFun hg' 0
  have fin : ∀ x y, fourth.imputed ![g] 0 = x → fourth.imputed ![g] 1 = x → fourth.imputed ![g] 3 = y → (-6 * x + 5 * y) / 11 = g :=
    fun x y h0 h1 h3 => by rw [← fourth_round h0 h1 h3]; exact hroot
  rcases lt_trichotomy g 0 with hg | hg | hg
  · obtain ⟨s0, s3, t0⟩ := order_above e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have a0 : fourth.imputed ![g] 0 = 0 + (1 / 2 * -g + 1 / 2 * (1 - 2 * g)) / (1) := by
      rw [mean 0 f0 (1) (1 / 2 * -g + 1 / 2 * (1 - 2 * g)) (by rw [e0]; exact s0) (by norm_num) (by rw [e0]; exact t0), z0]
    have a1 : fourth.imputed ![g] 1 = 0 + (1 / 2 * -g + 1 / 2 * (1 - 2 * g)) / (1) := by
      rw [mean 1 f1 (1) (1 / 2 * -g + 1 / 2 * (1 - 2 * g)) (by rw [e1]; exact s0) (by norm_num) (by rw [e1]; exact t0), z1]
    have := fin _ _ a0 a1 ((keep 3 (by rw [e3]; exact s3)).trans y3)
    linarith
  · obtain ⟨s0, s3, t0⟩ := order_level e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have a0 : fourth.imputed ![g] 0 = 0 + (3 / 4 * (1 - 2 * g)) / (3 / 4) := by
      rw [mean 0 f0 (3 / 4) (3 / 4 * (1 - 2 * g)) (by rw [e0]; exact s0) (by norm_num) (by rw [e0]; exact t0), z0]
    have a1 : fourth.imputed ![g] 1 = 0 + (3 / 4 * (1 - 2 * g)) / (3 / 4) := by
      rw [mean 1 f1 (3 / 4) (3 / 4 * (1 - 2 * g)) (by rw [e1]; exact s0) (by norm_num) (by rw [e1]; exact t0), z1]
    have := fin _ _ a0 a1 ((keep 3 (by rw [e3]; exact s3)).trans y3)
    linarith
  rcases lt_trichotomy g (1 / 2) with hh | hh | hh
  · obtain ⟨s0, s3, t0⟩ := order_between e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have a0 : fourth.imputed ![g] 0 = 0 + (3 / 4 * (1 - 2 * g)) / (3 / 4) := by
      rw [mean 0 f0 (3 / 4) (3 / 4 * (1 - 2 * g)) (by rw [e0]; exact s0) (by norm_num) (by rw [e0]; exact t0), z0]
    have a1 : fourth.imputed ![g] 1 = 0 + (3 / 4 * (1 - 2 * g)) / (3 / 4) := by
      rw [mean 1 f1 (3 / 4) (3 / 4 * (1 - 2 * g)) (by rw [e1]; exact s0) (by norm_num) (by rw [e1]; exact t0), z1]
    have := fin _ _ a0 a1 ((keep 3 (by rw [e3]; exact s3)).trans y3)
    linarith
  · obtain ⟨s0, s3⟩ := order_top e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have := fin _ _ ((keep 0 (by rw [e0]; exact s0)).trans y0) ((keep 1 (by rw [e1]; exact s0)).trans y1)
      ((keep 3 (by rw [e3]; exact s3)).trans y3)
    linarith
  rcases lt_trichotomy g 1 with hi | hi | hi
  · obtain ⟨s0, s3, t3⟩ := order_below e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have a3 : fourth.imputed ![g] 3 = 2 * g + (0) / (3 / 4) := by
      rw [mean 3 f3 (3 / 4) (0) (by rw [e3]; exact s3) (by norm_num) (by rw [e3]; exact t3), z3]
    have := fin _ _ ((keep 0 (by rw [e0]; exact s0)).trans y0) ((keep 1 (by rw [e1]; exact s0)).trans y1) a3
    linarith
  · obtain ⟨s0, s3, t3⟩ := order_pair e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have a3 : fourth.imputed ![g] 3 = 2 * g + (0) / (3 / 4) := by
      rw [mean 3 f3 (3 / 4) (0) (by rw [e3]; exact s3) (by norm_num) (by rw [e3]; exact t3), z3]
    have := fin _ _ ((keep 0 (by rw [e0]; exact s0)).trans y0) ((keep 1 (by rw [e1]; exact s0)).trans y1) a3
    linarith
  · obtain ⟨s0, s3, t3⟩ := order_last e0 e1 e2 e3 ⟨by linarith, by linarith⟩
    have a3 : fourth.imputed ![g] 3 = 2 * g + (1 / 3 * -g) / (1) := by
      rw [mean 3 f3 (1) (1 / 3 * -g) (by rw [e3]; exact s3) (by norm_num) (by rw [e3]; exact t3), z3]
    have := fin _ _ ((keep 0 (by rw [e0]; exact s0)).trans y0) ((keep 1 (by rw [e1]; exact s0)).trans y1) a3
    linarith

end small

end Surpyval.OtherMeasuresBuckleyJamesExamples

#print axioms Surpyval.OtherMeasuresBuckleyJamesExamples.buckley_many
#print axioms Surpyval.OtherMeasuresBuckleyJamesExamples.buckley_none
