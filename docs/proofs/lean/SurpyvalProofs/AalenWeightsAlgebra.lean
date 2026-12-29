import Mathlib

/-!
# The variance of Aalen's additive model with weights: what holds for any data

The algebra of `docs/proofs/aalen_weights.rst`: the setting at one event time, **Theorem 1** (its first part), **Theorem 2** and
**Theorem 4**. What is said of means is in `AalenWeightsMean.lean`.

A `Moment` is one event time: who is at risk (`R`), who fails (`F`), the covariates `X` with a leading 1 and the weights `w`. `P` is the
ridge penalty. As on the page, a row that counts `n` units is `n` units.
-/

open Matrix Finset

set_option linter.unusedSectionVars false

namespace Surpyval.AalenWeightsAlgebra

variable {ι p : Type*} [Fintype ι] [DecidableEq ι] [Fintype p] [DecidableEq p]

/-- One event time: the units at risk, those of them that fail, the covariates and the weights known just before it. -/
structure Moment (ι p : Type*) where
  /-- the units at risk -/
  R : Finset ι
  /-- the units that fail -/
  F : Finset ι
  /-- the covariates, the leading 1 among them -/
  X : ι → p → ℝ
  /-- the weights -/
  w : ι → ℝ

/-- What the page asks of an event time: those who fail were at risk, the weights are above 0, and a covariate `one` is 1 for all. -/
structure Moment.Legal (D : Moment ι p) (one : p) : Prop where
  sub : D.F ⊆ D.R
  pos : ∀ i ∈ D.R, 0 < D.w i
  lead : ∀ i ∈ D.R, D.X i one = 1

/-- `A = ∑ wᵢ Xᵢ Xᵢ' + P`, over the units at risk. -/
def gram (D : Moment ι p) (P : Matrix p p ℝ) : Matrix p p ℝ := ∑ i ∈ D.R, D.w i • vecMulVec (D.X i) (D.X i) + P

/-- `gᵢ = wᵢ A⁻¹ Xᵢ` for a unit at risk, and 0 for the others. -/
noncomputable def gain (D : Moment ι p) (P : Matrix p p ℝ) (i : ι) : p → ℝ :=
  if i ∈ D.R then D.w i • ((gram D P)⁻¹ *ᵥ D.X i) else 0

/-- The leverage `hᵢ = Xᵢ' gᵢ`. -/
noncomputable def leverage (D : Moment ι p) (P : Matrix p p ℝ) (i : ι) : ℝ := D.X i ⬝ᵥ gain D P i

/-- The step `dB = ∑ gᵢ dNᵢ` of the estimate that the failures `F` make. -/
noncomputable def stepOf (D : Moment ι p) (P : Matrix p p ℝ) (F : Finset ι) : p → ℝ := ∑ i ∈ F, gain D P i

/-- The residual `eᵢ = dNᵢ - Xᵢ' dB`, with the failures `F`. -/
noncomputable def residual (D : Moment ι p) (P : Matrix p p ℝ) (F : Finset ι) (i : ι) : ℝ :=
  (if i ∈ F then 1 else 0) - D.X i ⬝ᵥ stepOf D P F

/-- What unit `i` adds at the time: `dψᵢ = gᵢ eᵢ`, with the failures `F`. -/
noncomputable def influence (D : Moment ι p) (P : Matrix p p ℝ) (F : Finset ι) (i : ι) : p → ℝ :=
  residual D P F i • gain D P i

/-- The failures that are set aside: those with a leverage above a half. -/
noncomputable def aside (D : Moment ι p) (P : Matrix p p ℝ) : Finset ι := D.F.filter fun i => 1 / 2 < leverage D P i

/-- The failures that are not set aside. -/
noncomputable def kept (D : Moment ι p) (P : Matrix p p ℝ) : Finset ι := D.F.filter fun i => ¬ 1 / 2 < leverage D P i

/-- The counts at the time: `∑ gᵢ gᵢ' dNᵢ`. -/
noncomputable def counts (D : Moment ι p) (P : Matrix p p ℝ) : Matrix p p ℝ := ∑ i ∈ D.F, vecMulVec (gain D P i) (gain D P i)

/-! ### The variances, up to a time -/

/-- `ψᵢ(t)`: what the unit has added at the event times `S` up to `t`. -/
noncomputable def psi (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (i : ι) : p → ℝ :=
  ∑ s ∈ S.filter (· ≤ t), influence (D s) P (D s).F i

/-- The robust variance `V(t) = ∑ ψᵢ(t) ψᵢ(t)'`. -/
noncomputable def robust (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) : Matrix p p ℝ :=
  ∑ i, vecMulVec (psi D P S t i) (psi D P S t i)

/-- `ψᵢ` made of the failures that are not set aside. -/
noncomputable def psiKept (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (i : ι) : p → ℝ :=
  ∑ s ∈ S.filter (· ≤ t), influence (D s) P (kept (D s) P) i

/-- **The variance of SurPyval** as the page has it: the squares of the residuals of the failures that are kept, and the counts of those set aside. Where several units fail at one
time the package sets aside more: `packageVariance` of `AalenWeightsTies.lean`. -/
noncomputable def variance (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) : Matrix p p ℝ :=
  ∑ i, vecMulVec (psiKept D P S t i) (psiKept D P S t i) +
    ∑ s ∈ S.filter (· ≤ t), ∑ i ∈ aside (D s) P, vecMulVec (gain (D s) P i) (gain (D s) P i)

/-! ### Theorem 1, for any data -/

lemma vecMulVec_sums {κ : Type*} (T : Finset κ) (f : κ → p → ℝ) :
    vecMulVec (∑ s ∈ T, f s) (∑ s ∈ T, f s) = ∑ s ∈ T, ∑ u ∈ T, vecMulVec (f s) (f u) := by
  ext a b
  simp only [vecMulVec_apply, Finset.sum_apply, Matrix.sum_apply, Finset.sum_mul_sum]

/-- **Theorem 1**, the first part, of aalen_weights.rst. For any data the robust variance is the sum over the times of the squares of what each unit
adds, `gᵢ gᵢ' eᵢ²`, and the products of what it adds at two different times. -/
theorem aalen_two_parts (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) :
    robust D P S t =
      ∑ s ∈ S.filter (· ≤ t), ∑ i, residual (D s) P (D s).F i ^ 2 • vecMulVec (gain (D s) P i) (gain (D s) P i) +
      ∑ s ∈ S.filter (· ≤ t), ∑ u ∈ (S.filter (· ≤ t)).erase s,
        ∑ i, vecMulVec (influence (D s) P (D s).F i) (influence (D u) P (D u).F i) := by
  have e : robust D P S t = ∑ s ∈ S.filter (· ≤ t), ∑ u ∈ S.filter (· ≤ t),
      ∑ i, vecMulVec (influence (D s) P (D s).F i) (influence (D u) P (D u).F i) := by
    simp only [robust, psi, vecMulVec_sums]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun s _ => Finset.sum_comm
  rw [e, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun s hs => ?_
  rw [← Finset.add_sum_erase _ _ hs]
  congr 1
  refine Finset.sum_congr rfl fun i _ => ?_
  ext a b
  simp only [influence, vecMulVec_apply, Pi.smul_apply, smul_eq_mul, Matrix.smul_apply]
  ring

/-! ### Theorem 2: what the residuals see of a failure -/

section one_time

variable {D : Moment ι p} {P : Matrix p p ℝ} {one : p} {j : ι}

omit [Fintype ι] [DecidableEq ι] [DecidableEq p] in
lemma gram_mulVec (D : Moment ι p) (v : p → ℝ) : gram D 0 *ᵥ v = ∑ i ∈ D.R, (D.w i * (D.X i ⬝ᵥ v)) • D.X i := by
  rw [gram, add_zero, Matrix.sum_mulVec]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Matrix.smul_mulVec, vecMulVec_mulVec]
  ext a
  simp only [Pi.smul_apply, MulOpposite.smul_eq_mul_unop, MulOpposite.unop_op, smul_eq_mul]
  ring

lemma gain_eq (hi : j ∈ D.R) : gain D P j = D.w j • ((gram D P)⁻¹ *ᵥ D.X j) := ite_eq_left hi

/-- `gⱼ` solves `A gⱼ = wⱼ Xⱼ`, -/
lemma gram_gain (hA : IsUnit (gram D P)) (hj : j ∈ D.R) : gram D P *ᵥ gain D P j = D.w j • D.X j := by
  rw [gain_eq hj, mulVec_smul, mulVec_mulVec, Matrix.mul_nonsing_inv _ ((Matrix.isUnit_iff_isUnit_det _).1 hA), one_mulVec]

/-- and nothing else does. -/
lemma solve_unique (hA : IsUnit (gram D P)) {u v : p → ℝ} (h : gram D P *ᵥ u = gram D P *ᵥ v) : u = v :=
  (Matrix.mulVec_injective_iff_isUnit.2 hA) h

lemma stepOf_solves (hA : IsUnit (gram D P)) {F : Finset ι} (hF : F ⊆ D.R) :
    gram D P *ᵥ stepOf D P F = ∑ i ∈ F, D.w i • D.X i := by
  rw [stepOf, Matrix.mulVec_sum]
  exact Finset.sum_congr rfl fun i hi => gram_gain hA (hF hi)

/-- **Theorem 2 (a)** of aalen_weights.rst. If unit `j` alone fails its residual is `1 - hⱼ`, and that of any other is `- Xᵢ' gⱼ`. -/
theorem aalen_alone (hF : D.F = {j}) :
    residual D P D.F j = 1 - leverage D P j ∧ ∀ i, i ≠ j → residual D P D.F i = -(D.X i ⬝ᵥ gain D P j) := by
  refine ⟨by simp [residual, stepOf, leverage, hF], fun i hi => ?_⟩
  simp [residual, stepOf, hF, hi]

/-- The balance behind (b): `wⱼ hⱼ (1 - hⱼ)` is the sum of `wᵢ (Xᵢ' gⱼ)²` over the others at risk. -/
lemma leverage_balance (hA : IsUnit (gram D 0)) (hj : j ∈ D.R) :
    D.w j * leverage D 0 j = D.w j * leverage D 0 j ^ 2 + ∑ i ∈ D.R.erase j, D.w i * (D.X i ⬝ᵥ gain D 0 j) ^ 2 := by
  have h := congrArg (fun v => gain D 0 j ⬝ᵥ v) (gram_gain hA hj)
  simp only [gram_mulVec, dotProduct_sum, dotProduct_smul, smul_eq_mul] at h
  rw [← Finset.add_sum_erase _ _ hj] at h
  rw [leverage, dotProduct_comm (D.X j), ← h, dotProduct_comm (D.X j)]
  congr 1
  · ring
  · exact Finset.sum_congr rfl fun i _ => by rw [dotProduct_comm (D.X i)]; ring

lemma gain_ne_zero (hD : D.Legal one) (hA : IsUnit (gram D P)) (hj : j ∈ D.R) : gain D P j ≠ 0 := fun h => by
  have := congrFun (gram_gain hA hj) one
  simp [h, hD.lead j hj] at this
  exact (hD.pos j hj).ne this

omit [Fintype ι] in
lemma gram_form (D : Moment ι p) (v : p → ℝ) : v ⬝ᵥ (gram D 0 *ᵥ v) = ∑ i ∈ D.R, D.w i * (D.X i ⬝ᵥ v) ^ 2 := by
  rw [gram_mulVec, dotProduct_sum]
  exact Finset.sum_congr rfl fun i _ => by rw [dotProduct_smul, smul_eq_mul, dotProduct_comm v]; ring

lemma leverage_pos (hD : D.Legal one) (hA : IsUnit (gram D 0)) (hj : j ∈ D.R) : 0 < leverage D 0 j := by
  have wj := hD.pos j hj
  have form : gain D 0 j ⬝ᵥ (gram D 0 *ᵥ gain D 0 j) = D.w j * leverage D 0 j := by
    rw [gram_gain hA hj, dotProduct_smul, smul_eq_mul, leverage, dotProduct_comm]
  rw [gram_form] at form
  have nn : ∀ i ∈ D.R, 0 ≤ D.w i * (D.X i ⬝ᵥ gain D 0 j) ^ 2 := fun i hi => mul_nonneg (hD.pos i hi).le (sq_nonneg _)
  rcases (Finset.sum_nonneg nn).eq_or_lt with h0 | h0
  · refine absurd (solve_unique hA (u := gain D 0 j) (v := 0) ?_) (gain_ne_zero hD hA hj)
    rw [mulVec_zero, gram_mulVec]
    refine Finset.sum_eq_zero fun i hi => ?_
    have z := (Finset.sum_eq_zero_iff_of_nonneg nn).1 h0.symm i hi
    have : D.X i ⬝ᵥ gain D 0 j = 0 := by
      rcases mul_eq_zero.1 z with h | h
      · exact absurd h (hD.pos i hi).ne'
      · exact pow_eq_zero_iff (two_ne_zero) |>.1 h
    rw [this, mul_zero, zero_smul]
  · rw [form] at h0
    exact (pos_iff_pos_of_mul_pos h0).1 wj

omit [Fintype ι] [DecidableEq ι] in
/-- A vector that is no mix of some others is told from them by a direction. -/
lemma exists_direction {T : Set (p → ℝ)} {x : p → ℝ} (h : x ∉ Submodule.span ℝ T) : ∃ v : p → ℝ, x ⬝ᵥ v = 1 ∧ ∀ y ∈ T, y ⬝ᵥ v = 0 := by
  obtain ⟨f, hx, hf⟩ := Submodule.exists_le_ker_of_notMem h
  have e : ∀ y : p → ℝ, f y = y ⬝ᵥ fun a => f (Pi.single a 1) := fun y => by
    conv_lhs => rw [← Finset.univ_sum_single y, map_sum]
    refine Finset.sum_congr rfl fun a _ => ?_
    have : Pi.single a (y a) = y a • (Pi.single a 1 : p → ℝ) := by rw [← Pi.single_smul, smul_eq_mul, mul_one]
    rw [this, map_smul, smul_eq_mul]
  refine ⟨(f x)⁻¹ • fun a => f (Pi.single a 1), ?_, fun y hy => ?_⟩
  · rw [dotProduct_smul, ← e, smul_eq_mul, inv_mul_cancel₀ hx]
  · rw [dotProduct_smul, ← e, LinearMap.mem_ker.1 (hf (Submodule.subset_span hy)), smul_zero]

/-- The covariates of the others at risk. -/
def others (D : Moment ι p) (j : ι) : Set (p → ℝ) := D.X '' (D.R.erase j : Finset ι)

/-- **Theorem 2 (b)** of aalen_weights.rst. Without a penalty the leverage of a unit at risk is above 0 and at most 1. It is 1 exactly if its covariates
are no mix of those of the others at risk. If such a unit alone fails, no unit at risk has a residual, and none adds anything to the variance at that time. -/
theorem aalen_last_of_its_kind (hD : D.Legal one) (hA : IsUnit (gram D 0)) (hj : j ∈ D.R) :
    0 < leverage D 0 j ∧ leverage D 0 j ≤ 1 ∧ (leverage D 0 j = 1 ↔ D.X j ∉ Submodule.span ℝ (others D j)) ∧
      (D.F = {j} → leverage D 0 j = 1 → (∀ i ∈ D.R, residual D 0 D.F i = 0) ∧ ∀ i, influence D 0 D.F i = 0) := by
  have wj := hD.pos j hj
  have h0 := leverage_pos hD hA hj
  have bal := leverage_balance hA hj
  have nn : ∀ i ∈ D.R.erase j, 0 ≤ D.w i * (D.X i ⬝ᵥ gain D 0 j) ^ 2 := fun i hi =>
    mul_nonneg (hD.pos i (Finset.mem_of_mem_erase hi)).le (sq_nonneg _)
  have s0 := Finset.sum_nonneg nn
  have one_iff : leverage D 0 j = 1 → ∀ i ∈ D.R.erase j, D.X i ⬝ᵥ gain D 0 j = 0 := fun h i hi => by
    rw [h] at bal
    have z := (Finset.sum_eq_zero_iff_of_nonneg nn).1 (by linarith) i hi
    rcases mul_eq_zero.1 z with h | h
    · exact absurd h (hD.pos i (Finset.mem_of_mem_erase hi)).ne'
    · exact pow_eq_zero_iff (two_ne_zero) |>.1 h
  refine ⟨h0, ?_, ⟨fun h hs => ?_, fun h => ?_⟩, fun hF h => ?_⟩
  · by_contra hc
    push Not at hc
    nlinarith [mul_pos wj h0, mul_pos (mul_pos wj h0) (sub_pos.2 hc)]
  · have : D.X j ⬝ᵥ gain D 0 j = 0 := by
      refine Submodule.span_induction (p := fun x _ => x ⬝ᵥ gain D 0 j = 0) ?_ ?_ ?_ ?_ hs
      · rintro _ ⟨i, hi, rfl⟩
        exact one_iff h i (by exact_mod_cast hi)
      · simp
      · intro x y _ _ hx hy; rw [add_dotProduct, hx, hy, add_zero]
      · intro a x _ hx; rw [smul_dotProduct, hx, smul_zero]
    rw [leverage] at h0
    exact h0.ne' this
  · obtain ⟨v, hv, hz⟩ := exists_direction h
    have : v = gain D 0 j := by
      refine solve_unique hA ?_
      rw [gram_gain hA hj, gram_mulVec, ← Finset.add_sum_erase _ _ hj, hv, mul_one, Finset.sum_eq_zero, add_zero]
      intro i hi
      rw [hz _ ⟨i, by exact_mod_cast hi, rfl⟩, mul_zero, zero_smul]
    rw [leverage, ← this, hv]
  · have r0 : ∀ i ∈ D.R, residual D 0 D.F i = 0 := fun i hi => by
      obtain ⟨a, b⟩ := aalen_alone (P := 0) hF
      by_cases e : i = j
      · rw [e, a, h, sub_self]
      · rw [b i e, one_iff h i (Finset.mem_erase.2 ⟨e, hi⟩), neg_zero]
    refine ⟨r0, fun i => ?_⟩
    by_cases hi : i ∈ D.R
    · rw [influence, r0 i hi, zero_smul]
    · rw [influence, gain, if_neg hi, smul_zero]

/-- **Theorem 2 (c)** of aalen_weights.rst. If several units fail together and a direction has the value 1 for each of them and 0 for each survivor, no unit
at risk has a residual (without a penalty). -/
theorem aalen_all_of_a_kind (hD : D.Legal one) (hA : IsUnit (gram D 0)) {v : p → ℝ} (h1 : ∀ i ∈ D.F, D.X i ⬝ᵥ v = 1)
    (h0 : ∀ i ∈ D.R \ D.F, D.X i ⬝ᵥ v = 0) : (∀ i ∈ D.R, residual D 0 D.F i = 0) ∧ ∀ i, influence D 0 D.F i = 0 := by
  have e : stepOf D 0 D.F = v := by
    refine solve_unique hA ?_
    have z : ∑ i ∈ D.R \ D.F, (D.w i * (D.X i ⬝ᵥ v)) • D.X i = 0 :=
      Finset.sum_eq_zero fun i hi => by rw [h0 i hi, mul_zero, zero_smul]
    rw [stepOf_solves hA hD.sub, gram_mulVec, ← Finset.sum_sdiff hD.sub, z, zero_add]
    exact Finset.sum_congr rfl fun i hi => by rw [h1 i hi, mul_one]
  have r0 : ∀ i ∈ D.R, residual D 0 D.F i = 0 := fun i hi => by
    rw [residual, e]
    by_cases hf : i ∈ D.F
    · rw [if_pos hf, h1 i hf, sub_self]
    · rw [if_neg hf, h0 i (Finset.mem_sdiff.2 ⟨hi, hf⟩), sub_self]
  refine ⟨r0, fun i => ?_⟩
  by_cases hi : i ∈ D.R
  · rw [influence, r0 i hi, zero_smul]
  · rw [influence, gain, if_neg hi, smul_zero]

/-- What (1) of Theorem 1 has at a time: `∑ gᵢ gᵢ' eᵢ²`. -/
noncomputable def squares (D : Moment ι p) (P : Matrix p p ℝ) : Matrix p p ℝ :=
  ∑ i, residual D P D.F i ^ 2 • vecMulVec (gain D P i) (gain D P i)

/-- The step of (d) for any weights: of a group `G` of units with the same covariates, which are no mix of those of the others at risk, a unit with the share
`wᵢ / S` of the group's weight has that leverage. If `j` alone fails, (1) has `(1 - wⱼ / S)² + ∑ (wᵢ / S)²`, over the others of the group, times `gⱼ gⱼ'`. -/
theorem aalen_group (hD : D.Legal one) (hA : IsUnit (gram D 0)) {G : Finset ι} (hG : G ⊆ D.R) (hj : j ∈ G) {x : p → ℝ}
    (hx : ∀ i ∈ G, D.X i = x) (hs : x ∉ Submodule.span ℝ (D.X '' (D.R \ G : Finset ι))) :
    (∀ i ∈ G, leverage D 0 i = D.w i / ∑ k ∈ G, D.w k) ∧
    (D.F = {j} → squares D 0 = ((1 - D.w j / ∑ k ∈ G, D.w k) ^ 2 + ∑ i ∈ G.erase j, (D.w i / ∑ k ∈ G, D.w k) ^ 2) •
      vecMulVec (gain D 0 j) (gain D 0 j)) := by
  set S := ∑ k ∈ G, D.w k with hS
  have S0 : 0 < S := Finset.sum_pos (fun i hi => hD.pos i (hG hi)) ⟨j, hj⟩
  obtain ⟨v, hv, hz⟩ := exists_direction hs
  have Av : gram D 0 *ᵥ v = S • x := by
    rw [gram_mulVec, ← Finset.sum_sdiff hG, Finset.sum_eq_zero, zero_add, hS, Finset.sum_smul]
    · exact Finset.sum_congr rfl fun i hi => by rw [hx i hi, hv, mul_one]
    · intro i hi
      rw [hz _ ⟨i, by exact_mod_cast hi, rfl⟩, mul_zero, zero_smul]
  have gi : ∀ i ∈ G, gain D 0 i = (D.w i / S) • v := fun i hi => by
    refine solve_unique hA ?_
    rw [gram_gain hA (hG hi), mulVec_smul, Av, smul_smul, div_mul_cancel₀ _ S0.ne', hx i hi]
  refine ⟨fun i hi => by rw [leverage, gi i hi, dotProduct_smul, hx i hi, hv, smul_eq_mul, mul_one], fun hF => ?_⟩
  obtain ⟨ra, rb⟩ := aalen_alone (P := 0) hF
  have wj : D.w j ≠ 0 := (hD.pos j (hG hj)).ne'
  have away : ∀ i, i ∉ G → residual D 0 D.F i ^ 2 • vecMulVec (gain D 0 i) (gain D 0 i) = 0 := fun i hi => by
    by_cases hr : i ∈ D.R
    · have : residual D 0 D.F i = 0 := by
        rw [rb i (fun e => hi (e ▸ hj)), gi j hj, dotProduct_smul, hz _ ⟨i, by simp [hr, hi], rfl⟩, smul_zero, neg_zero]
      rw [this]; simp
    · rw [gain, if_neg hr]; simp
  rw [squares, ← Finset.sum_subset (Finset.subset_univ G) fun i _ hi => away i hi, ← Finset.add_sum_erase _ _ hj, add_smul, Finset.sum_smul]
  congr 1
  · rw [ra, leverage, gi j hj, dotProduct_smul, hx j hj, hv, smul_eq_mul, mul_one]
  · refine Finset.sum_congr rfl fun i hi => ?_
    obtain ⟨hne, hiG⟩ := Finset.mem_erase.1 hi
    rw [rb i hne, gi j hj, gi i hiG, dotProduct_smul, hx i hiG, hv]
    ext a b
    simp only [Matrix.smul_apply, vecMulVec_apply, Pi.smul_apply, smul_eq_mul]
    field_simp

/-- **Theorem 2 (d)** of aalen_weights.rst, for one weight. Of `m` units alike in covariates and weight, whose covariates are no mix of the others', each has the
leverage `1/m`; if one of them alone fails, (1) has `1 - 1/m` times `gⱼ gⱼ'`. -/
theorem aalen_equal_group (hD : D.Legal one) (hA : IsUnit (gram D 0)) {G : Finset ι} (hG : G ⊆ D.R) (hj : j ∈ G) {x : p → ℝ} {ω : ℝ}
    (hx : ∀ i ∈ G, D.X i = x) (hw : ∀ i ∈ G, D.w i = ω) (hs : x ∉ Submodule.span ℝ (D.X '' (D.R \ G : Finset ι))) :
    (∀ i ∈ G, leverage D 0 i = 1 / G.card) ∧
    (D.F = {j} → squares D 0 = (1 - 1 / (G.card : ℝ)) • vecMulVec (gain D 0 j) (gain D 0 j)) := by
  obtain ⟨a, b⟩ := aalen_group hD hA hG hj hx hs
  have w0 : ω ≠ 0 := hw j hj ▸ (hD.pos j (hG hj)).ne'
  have m0 : (G.card : ℝ) ≠ 0 := by exact_mod_cast (Finset.card_pos.2 ⟨j, hj⟩).ne'
  have S : ∑ k ∈ G, D.w k = G.card * ω := by rw [Finset.sum_congr rfl hw, Finset.sum_const, nsmul_eq_mul]
  have sh : ∀ i ∈ G, D.w i / ∑ k ∈ G, D.w k = 1 / G.card := fun i hi => by rw [S, hw i hi]; field_simp
  refine ⟨fun i hi => (a i hi).trans (sh i hi), fun hF => ?_⟩
  rw [b hF, sh j hj, Finset.sum_congr rfl fun i hi => by rw [sh i (Finset.mem_of_mem_erase hi)], Finset.sum_const, Finset.card_erase_of_mem hj,
    nsmul_eq_mul, Nat.cast_sub (Finset.card_pos.2 ⟨j, hj⟩), Nat.cast_one]
  congr 1
  field_simp
  ring

/-- **Theorem 2 (d)** of aalen_weights.rst, for two units. With the weights 1 and `ω`, of which the second fails, (1) has `2 / (1 + ω)²` times `gⱼ gⱼ'`. -/
theorem aalen_two_alike (hD : D.Legal one) (hA : IsUnit (gram D 0)) {k : ι} (hk : k ∈ D.R) (hj : j ∈ D.R) (hne : k ≠ j) {ω : ℝ}
    (hx : D.X k = D.X j) (h1 : D.w k = 1) (hω : D.w j = ω) (hs : D.X j ∉ Submodule.span ℝ (D.X '' (D.R \ {k, j} : Finset ι))) (hF : D.F = {j}) :
    squares D 0 = (2 / (1 + ω) ^ 2) • vecMulVec (gain D 0 j) (gain D 0 j) := by
  have hG : ({k, j} : Finset ι) ⊆ D.R := by
    intro i hi
    rcases Finset.mem_insert.1 hi with rfl | hi
    · exact hk
    · rwa [Finset.mem_singleton.1 hi]
  have e := (aalen_group hD hA hG (j := j) (by simp) (x := D.X j) (by simp [hx]) hs).2 hF
  have ω0 : 0 < ω := hω ▸ hD.pos j hj
  have er : ({k, j} : Finset ι).erase j = {k} := by ext i; simp only [mem_erase, mem_insert, mem_singleton]; grind
  rw [e, er, Finset.sum_pair hne, Finset.sum_singleton, h1, hω]
  congr 1
  field_simp
  ring

end one_time

/-! ### Theorem 4: the variance of SurPyval -/

omit [DecidableEq p] in
lemma form_nonneg (u v : p → ℝ) : 0 ≤ v ⬝ᵥ (vecMulVec u u *ᵥ v) := by
  rw [vecMulVec_mulVec]
  have : v ⬝ᵥ MulOpposite.op (u ⬝ᵥ v) • u = (u ⬝ᵥ v) ^ 2 := by
    rw [dotProduct_smul, dotProduct_comm v u]; simp [sq]
  rw [this]; positivity

/-- **Theorem 4 (a)** of aalen_weights.rst. The variance is above or at 0 in every direction. -/
theorem aalen_variance_nonneg (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) (v : p → ℝ) :
    0 ≤ v ⬝ᵥ (variance D P S t *ᵥ v) := by
  rw [variance, add_mulVec, dotProduct_add, Matrix.sum_mulVec, Matrix.sum_mulVec, dotProduct_sum, dotProduct_sum]
  refine add_nonneg (Finset.sum_nonneg fun i _ => form_nonneg _ _) (Finset.sum_nonneg fun s _ => ?_)
  rw [Matrix.sum_mulVec, dotProduct_sum]
  exact Finset.sum_nonneg fun i _ => form_nonneg _ _

/-- **Theorem 4 (b)** of aalen_weights.rst. It is the robust variance `V(t)` as long as no failure up to `t` is set aside. -/
theorem aalen_variance_eq_robust (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ)
    (h : ∀ s ∈ S, s ≤ t → aside (D s) P = ∅) : variance D P S t = robust D P S t := by
  have k : ∀ s ∈ S.filter (· ≤ t), kept (D s) P = (D s).F := fun s hs => by
    obtain ⟨a, b⟩ := Finset.mem_filter.1 hs
    have := h s a b
    rw [aside, Finset.filter_eq_empty_iff] at this
    exact Finset.filter_true_of_mem fun i hi => this hi
  rw [variance, robust, Finset.sum_eq_zero (s := S.filter (· ≤ t)), add_zero]
  · refine Finset.sum_congr rfl fun i _ => ?_
    have : psiKept D P S t i = psi D P S t i := Finset.sum_congr rfl fun s hs => by rw [k s hs]
    rw [this]
  · intro s hs
    obtain ⟨a, b⟩ := Finset.mem_filter.1 hs
    rw [h s a b, Finset.sum_empty]

/-- The same time with every weight multiplied by `c`. -/
def scaled (c : ℝ) (D : Moment ι p) : Moment ι p := { D with w := fun i => c * D.w i }

omit [Fintype ι] in
lemma gain_scaled {c : ℝ} (hc : c ≠ 0) (D : Moment ι p) (P : Matrix p p ℝ) : gain (scaled c D) (c • P) = gain D P := by
  have e : gram (scaled c D) (c • P) = c • gram D P := by
    simp only [gram, scaled, smul_add, Finset.smul_sum, smul_smul]
  funext i
  rw [gain, gain, e]
  change (if i ∈ D.R then (c * D.w i) • ((c • gram D P)⁻¹ *ᵥ D.X i) else 0) = _
  have : (c • gram D P)⁻¹ = c⁻¹ • (gram D P)⁻¹ := by
    by_cases h : IsUnit (gram D P).det
    · have := Matrix.inv_smul' (gram D P) (Units.mk0 c hc) h
      simpa [Units.smul_def] using this
    · rw [Matrix.nonsing_inv_apply_not_isUnit _ h, smul_zero, Matrix.nonsing_inv_apply_not_isUnit]
      rw [Matrix.det_smul]
      exact fun hu => h (isUnit_of_mul_isUnit_right hu)
  rw [this, Matrix.smul_mulVec, smul_smul]
  congr 2
  field_simp

/-- **Theorem 4 (c)** of aalen_weights.rst. The variance does not change when all weights, and the penalty with them, are multiplied by one number. -/
theorem aalen_variance_scaled {c : ℝ} (hc : c ≠ 0) (D : ℝ → Moment ι p) (P : Matrix p p ℝ) (S : Finset ℝ) (t : ℝ) :
    variance (fun s => scaled c (D s)) (c • P) S t = variance D P S t := by
  have g := fun s => gain_scaled hc (D s) P
  have l : ∀ s, leverage (scaled c (D s)) (c • P) = leverage (D s) P := fun s => by
    funext i; rw [leverage, leverage, g]; rfl
  have a : ∀ s, aside (scaled c (D s)) (c • P) = aside (D s) P := fun s => by rw [aside, aside, l]; rfl
  have k : ∀ s, kept (scaled c (D s)) (c • P) = kept (D s) P := fun s => by rw [kept, kept, l]; rfl
  have f : ∀ s i, influence (scaled c (D s)) (c • P) (kept (scaled c (D s)) (c • P)) i = influence (D s) P (kept (D s) P) i := fun s i => by
    rw [k, influence, influence, residual, residual, stepOf, stepOf, g]; rfl
  simp only [variance, psiKept, f, g, a]

/-- The variance of a fit without weights: `∑ A⁻¹ Xᵢ Xᵢ' A⁻¹ dNᵢ`. -/
noncomputable def counted (D : Moment ι p) (P : Matrix p p ℝ) : Matrix p p ℝ :=
  ∑ i ∈ D.F, vecMulVec ((gram D P)⁻¹ *ᵥ D.X i) ((gram D P)⁻¹ *ᵥ D.X i)

/-- **Theorem 4 (d)** of aalen_weights.rst. At a time `s` after all others, at which `j` alone fails and is set aside, the variance grows by `gⱼ gⱼ'`; and with
all weights 1 that is what the variance of a fit without weights grows by. -/
theorem aalen_variance_grows (D : ℝ → Moment ι p) (P : Matrix p p ℝ) {S : Finset ℝ} {s : ℝ} (hs : ∀ u ∈ S, u < s) {j : ι} (hF : (D s).F = {j})
    (hj : j ∈ (D s).R) (h : 1 / 2 < leverage (D s) P j) {t : ℝ} (ht : ∀ u ∈ S, u ≤ t) (hts : t < s) :
    variance D P (insert s S) s = variance D P (insert s S) t + vecMulVec (gain (D s) P j) (gain (D s) P j) ∧
      ((∀ i ∈ (D s).R, (D s).w i = 1) → vecMulVec (gain (D s) P j) (gain (D s) P j) = counted (D s) P) := by
  have k0 : kept (D s) P = ∅ := by
    rw [kept, hF, Finset.filter_eq_empty_iff]; intro i hi; rw [Finset.mem_singleton.1 hi]; exact not_not.2 h
  have a1 : aside (D s) P = {j} := by
    rw [aside, hF, Finset.filter_eq_self]; intro i hi; rwa [Finset.mem_singleton.1 hi]
  have f1 : (insert s S).filter (· ≤ s) = insert s S := Finset.filter_true_of_mem fun u hu => by
    rcases Finset.mem_insert.1 hu with rfl | hu
    · exact le_rfl
    · exact (hs u hu).le
  have f2 : (insert s S).filter (· ≤ t) = S := by
    rw [Finset.filter_insert, if_neg hts.not_ge, Finset.filter_true_of_mem ht]
  have sS : s ∉ S := fun hc => lt_irrefl _ (hs s hc)
  have i0 : ∀ i, influence (D s) P (kept (D s) P) i = 0 := fun i => by simp [influence, residual, stepOf, k0]
  constructor
  · have ps : ∀ i, psiKept D P (insert s S) s i = psiKept D P (insert s S) t i := fun i => by
      rw [psiKept, psiKept, f1, f2, Finset.sum_insert sS, i0, zero_add]
    rw [variance, variance, f1, f2, Finset.sum_insert sS, a1, Finset.sum_singleton, Finset.sum_congr rfl fun i _ => by rw [ps i]]
    abel
  · intro h1
    rw [counted, hF, Finset.sum_singleton, gain_eq hj, h1 j hj, one_smul]

end Surpyval.AalenWeightsAlgebra

#print axioms Surpyval.AalenWeightsAlgebra.aalen_two_parts
#print axioms Surpyval.AalenWeightsAlgebra.aalen_alone
#print axioms Surpyval.AalenWeightsAlgebra.aalen_last_of_its_kind
#print axioms Surpyval.AalenWeightsAlgebra.aalen_all_of_a_kind
#print axioms Surpyval.AalenWeightsAlgebra.aalen_group
#print axioms Surpyval.AalenWeightsAlgebra.aalen_equal_group
#print axioms Surpyval.AalenWeightsAlgebra.aalen_two_alike
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_nonneg
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_eq_robust
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_scaled
#print axioms Surpyval.AalenWeightsAlgebra.aalen_variance_grows
