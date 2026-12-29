import Mathlib

/-!
# One round of Buckley and James

`docs/proofs/other_measures.rst`, Theorem 24: while no two residuals change places a round is a linear function of the slopes with a constant,
so that the solutions on such a piece are those of one linear system that lie in it. (That there can be no solution, or many: `OtherMeasuresBuckleyJamesExamples.lean`.)
-/

open Real Set Matrix

namespace Surpyval.OtherMeasuresBuckleyJames

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {p : ℕ}

/-- The data: the log ages, the covariates, which units failed, and the weights (counts). -/
structure Data (ι : Type*) (p : ℕ) where
  /-- the log ages -/
  Y : ι → ℝ
  /-- the covariates -/
  z : ι → Fin p → ℝ
  /-- the failures -/
  failed : ι → Prop
  /-- the counts -/
  w : ι → ℝ

namespace Data

variable (D : Data ι p)

/-- the residuals `Y - γ' Z` -/
noncomputable def res (g : Fin p → ℝ) (i : ι) : ℝ := D.Y i - D.z i ⬝ᵥ g

section km
variable (e : ι → ℝ)

/-- the different residuals -/
noncomputable def values : Finset ℝ := Finset.univ.image e

open Classical in
/-- the weight that fails at `v`; the largest residuals count as failures (Efron) -/
noncomputable def died (v : ℝ) : ℝ := ∑ j, if e j = v ∧ (D.failed j ∨ ∀ k, e k ≤ v) then D.w j else 0

/-- the weight at risk at `v` -/
noncomputable def risk (v : ℝ) : ℝ := ∑ j, if v ≤ e j then D.w j else 0

/-- the Kaplan-Meier estimate of the residuals, at `v` and just before it -/
noncomputable def surv (v : ℝ) : ℝ := ∏ u ∈ (values e).filter (· ≤ v), (1 - D.died e u / D.risk e u)

@[inherit_doc surv]
noncomputable def before (v : ℝ) : ℝ := ∏ u ∈ (values e).filter (· < v), (1 - D.died e u / D.risk e u)

/-- the weight that it has at `v` -/
noncomputable def jump (v : ℝ) : ℝ := D.before e v - D.surv e v

end km

open Classical in
/-- What stands in the place of a log age: a failure keeps its own, and so does a unit with nothing above it; for the others it is the mean beyond
that age, under the Kaplan-Meier estimate of the residuals. -/
noncomputable def imputed (g : Fin p → ℝ) (i : ι) : ℝ :=
  if D.failed i ∨ D.surv (D.res g) (D.res g i) = 0 then D.Y i
  else D.z i ⬝ᵥ g + (∑ v ∈ (values (D.res g)).filter (D.res g i < ·), D.jump (D.res g) v * v) / D.surv (D.res g) (D.res g i)

/-- the mean of the covariates -/
noncomputable def zbar (j : Fin p) : ℝ := (∑ i, D.w i * D.z i j) / ∑ i, D.w i

/-- the matrix of the least-squares line -/
noncomputable def gram : Matrix (Fin p) (Fin p) ℝ := fun j k => ∑ i, D.w i * (D.z i j - D.zbar j) * (D.z i k - D.zbar k)

/-- the slopes of the least-squares line with a constant through the values `y` -/
noncomputable def slopes (y : ι → ℝ) : Fin p → ℝ :=
  D.gram⁻¹ *ᵥ fun j => ∑ i, D.w i * (y i - (∑ i, D.w i * y i) / ∑ i, D.w i) * (D.z i j - D.zbar j)

/-- one round: `γ'` -/
noncomputable def round (g : Fin p → ℝ) : Fin p → ℝ := D.slopes (D.imputed g)

/-- No two residuals change places between `e` and `e'`. -/
def SameOrder (e e' : ι → ℝ) : Prop := ∀ i j, e i ≤ e j ↔ e' i ≤ e' j

variable {D}

/-- They are matched by a function that keeps the order of the values. -/
lemma matched {e e' : ι → ℝ} (h : SameOrder e e') : ∃ f : ℝ → ℝ, (∀ i, e' i = f (e i)) := by
  have hf : Function.FactorsThrough e' e := fun i j hij =>
    le_antisymm ((h i j).mp hij.le) ((h j i).mp hij.ge)
  exact ⟨Function.extend e e' fun _ => 0, fun i => (hf.extend_apply _ i).symm⟩

section same
variable {e e' : ι → ℝ} (h : SameOrder e e')
include h

omit [Fintype ι] [DecidableEq ι] in
lemma same_lt (i j : ι) : e i < e j ↔ e' i < e' j := by rw [← not_le, ← not_le, h j i]

omit [Fintype ι] [DecidableEq ι] in
lemma same_eq (i j : ι) : e i = e j ↔ e' i = e' j := by rw [le_antisymm_iff, le_antisymm_iff, h i j, h j i]

omit [DecidableEq ι] in
lemma same_died (j : ι) : D.died e (e j) = D.died e' (e' j) := by
  classical
  refine Finset.sum_congr rfl fun k _ => ?_
  have h1 : (e k = e j ∧ (D.failed k ∨ ∀ l, e l ≤ e j)) ↔ (e' k = e' j ∧ (D.failed k ∨ ∀ l, e' l ≤ e' j)) := by
    rw [same_eq h k j, forall_congr' fun l => h l j]
  simp only [h1]

omit [DecidableEq ι] in
lemma same_risk (j : ι) : D.risk e (e j) = D.risk e' (e' j) :=
  Finset.sum_congr rfl fun k _ => by simp only [h j k]

omit [DecidableEq ι] in
lemma same_surv (i : ι) : D.surv e (e i) = D.surv e' (e' i) := by
  classical
  obtain ⟨f, hf⟩ := matched h
  have hinj : Set.InjOn f (values e) := fun a ha b hb hab => by
    obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp ha
    obtain ⟨k, -, rfl⟩ := Finset.mem_image.mp hb
    rw [← hf, ← hf] at hab; exact (same_eq h j k).mpr hab
  have hval : (values e').filter (· ≤ e' i) = ((values e).filter (· ≤ e i)).image f := by
    ext v; simp only [values, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨j, rfl⟩, hj⟩; exact ⟨e j, ⟨⟨j, rfl⟩, (h j i).mpr hj⟩, (hf j).symm⟩
    · rintro ⟨_, ⟨⟨j, rfl⟩, hj⟩, rfl⟩; exact ⟨⟨j, hf j⟩, by rw [← hf]; exact (h j i).mp hj⟩
  rw [surv, surv, hval, Finset.prod_image fun a ha b hb => hinj (Finset.mem_filter.mp ha).1 (Finset.mem_filter.mp hb).1]
  refine Finset.prod_congr rfl fun u hu => ?_
  obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp (Finset.mem_filter.mp hu).1
  rw [← hf, same_died h, same_risk h]

omit [DecidableEq ι] in
lemma same_before (i : ι) : D.before e (e i) = D.before e' (e' i) := by
  classical
  obtain ⟨f, hf⟩ := matched h
  have hinj : Set.InjOn f (values e) := fun a ha b hb hab => by
    obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp ha
    obtain ⟨k, -, rfl⟩ := Finset.mem_image.mp hb
    rw [← hf, ← hf] at hab; exact (same_eq h j k).mpr hab
  have hval : (values e').filter (· < e' i) = ((values e).filter (· < e i)).image f := by
    ext v; simp only [values, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
    constructor
    · rintro ⟨⟨j, rfl⟩, hj⟩; exact ⟨e j, ⟨⟨j, rfl⟩, (same_lt h j i).mpr hj⟩, (hf j).symm⟩
    · rintro ⟨_, ⟨⟨j, rfl⟩, hj⟩, rfl⟩; exact ⟨⟨j, hf j⟩, by rw [← hf]; exact (same_lt h j i).mp hj⟩
  rw [before, before, hval, Finset.prod_image fun a ha b hb => hinj (Finset.mem_filter.mp ha).1 (Finset.mem_filter.mp hb).1]
  refine Finset.prod_congr rfl fun u hu => ?_
  obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp (Finset.mem_filter.mp hu).1
  rw [← hf, same_died h, same_risk h]

end same

omit [DecidableEq ι] in
/-- "So the imputed values are mixes, with fixed weights, of residuals, which are linear in `γ` with a constant": on the piece of `g0` each is a
linear function with a constant. -/
lemma imputed_line (g0 : Fin p → ℝ) (i : ι) : ∃ (v : Fin p → ℝ) (k : ℝ), ∀ g, SameOrder (D.res g0) (D.res g) → D.imputed g i = v ⬝ᵥ g + k := by
  classical
  by_cases hkeep : D.failed i ∨ D.surv (D.res g0) (D.res g0 i) = 0
  · refine ⟨0, D.Y i, fun g h => ?_⟩
    rw [imputed, ← same_surv h, ite_eq_left hkeep]; simp
  · -- a unit for each value of the residuals
    have hrep : ∀ v ∈ values (D.res g0), ∃ j, D.res g0 j = v := fun v hv => by
      obtain ⟨j, -, hj⟩ := Finset.mem_image.mp hv; exact ⟨j, hj⟩
    have : Nonempty ι := ⟨i⟩
    choose! rep hrep using hrep
    set S := (values (D.res g0)).filter (D.res g0 i < ·) with hS
    set s := D.surv (D.res g0) (D.res g0 i) with hs
    refine ⟨D.z i + (∑ v ∈ S, (-(D.jump (D.res g0) v / s)) • D.z (rep v)), ∑ v ∈ S, D.jump (D.res g0) v / s * D.Y (rep v), fun g h => ?_⟩
    obtain ⟨f, hf⟩ := matched h
    have hinj : Set.InjOn f (values (D.res g0)) := fun a ha b hb hab => by
      obtain ⟨j, -, rfl⟩ := Finset.mem_image.mp ha
      obtain ⟨k, -, rfl⟩ := Finset.mem_image.mp hb
      rw [← hf, ← hf] at hab; exact (same_eq h j k).mpr hab
    have hval : (values (D.res g)).filter (D.res g i < ·) = S.image f := by
      ext v; simp only [hS, values, Finset.mem_filter, Finset.mem_image, Finset.mem_univ, true_and]
      constructor
      · rintro ⟨⟨j, rfl⟩, hj⟩; exact ⟨D.res g0 j, ⟨⟨j, rfl⟩, (same_lt h i j).mpr hj⟩, (hf j).symm⟩
      · rintro ⟨_, ⟨⟨j, rfl⟩, hj⟩, rfl⟩; exact ⟨⟨j, hf j⟩, by rw [← hf]; exact (same_lt h i j).mp hj⟩
    have hsum : ∑ v ∈ (values (D.res g)).filter (D.res g i < ·), D.jump (D.res g) v * v =
        ∑ v ∈ S, D.jump (D.res g0) v * (D.Y (rep v) - D.z (rep v) ⬝ᵥ g) := by
      rw [hval, Finset.sum_image fun a ha b hb => hinj (Finset.mem_filter.mp ha).1 (Finset.mem_filter.mp hb).1]
      refine Finset.sum_congr rfl fun v hv => ?_
      have h1 := hrep v (Finset.mem_filter.mp hv).1
      have h2 : f v = D.res g (rep v) := by rw [hf, h1]
      rw [h2, jump, ← same_before h, ← same_surv h, h1]; rfl
    rw [imputed, ← same_surv h, ite_eq_right hkeep, hsum, ← hs, add_dotProduct, add_assoc]
    congr 1
    rw [sum_dotProduct, Finset.sum_div, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun v _ => by rw [smul_dotProduct, smul_eq_mul]; ring

omit [DecidableEq ι] in
/-- **Theorem 24** of other_measures.rst: while no two residuals change places, which is on the piece of `g0`, `γ'` is a linear function of `γ` with a
constant, `M γ + m`; so on such a piece the solutions are those of the one linear system `M γ + m = γ` that lie in it. -/
theorem buckley_round (g0 : Fin p → ℝ) : ∃ (M : Matrix (Fin p) (Fin p) ℝ) (m : Fin p → ℝ),
    (∀ g, SameOrder (D.res g0) (D.res g) → D.round g = M *ᵥ g + m) ∧
    ∀ g, SameOrder (D.res g0) (D.res g) → (D.round g = g ↔ M *ᵥ g + m = g) := by
  choose v k hv using fun i => imputed_line (D := D) g0 i
  -- least squares is linear in the values
  set W := ∑ i, D.w i with hW
  let B : Matrix (Fin p) (Fin p) ℝ := fun j l => ∑ i, D.w i * (v i l - (∑ i, D.w i * v i l) / W) * (D.z i j - D.zbar j)
  let c : Fin p → ℝ := fun j => ∑ i, D.w i * (k i - (∑ i, D.w i * k i) / W) * (D.z i j - D.zbar j)
  have hround : ∀ g, SameOrder (D.res g0) (D.res g) → D.round g = (D.gram⁻¹ * B) *ᵥ g + D.gram⁻¹ *ᵥ c := fun g h => by
    rw [← mulVec_mulVec, ← mulVec_add, round, slopes]
    congr 1
    funext j
    have h1 : (∑ i, D.w i * D.imputed g i) / W = ∑ l, (∑ i, D.w i * v i l) / W * g l + (∑ i, D.w i * k i) / W := by
      have : ∑ i, D.w i * D.imputed g i = ∑ l, (∑ i, D.w i * v i l) * g l + ∑ i, D.w i * k i := by
        simp only [hv _ g h, mul_add, Finset.sum_add_distrib, dotProduct, Finset.mul_sum, Finset.sum_mul]
        rw [Finset.sum_comm]; congr 1
        exact Finset.sum_congr rfl fun l _ => Finset.sum_congr rfl fun i _ => by ring
      rw [this, add_div, Finset.sum_div]; congr 1
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [← hW, h1, Pi.add_apply]
    simp only [mulVec, dotProduct, B, c, hv _ g h]
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have h2 : ∑ l, D.w i * (v i l - (∑ i, D.w i * v i l) / W) * (D.z i j - D.zbar j) * g l =
        D.w i * (∑ l, v i l * g l - ∑ l, (∑ i, D.w i * v i l) / W * g l) * (D.z i j - D.zbar j) := by
      rw [← Finset.sum_sub_distrib, Finset.mul_sum, Finset.sum_mul]
      exact Finset.sum_congr rfl fun l _ => by ring
    rw [h2]; ring
  exact ⟨_, _, hround, fun g h => by rw [hround g h]⟩

omit [DecidableEq ι] in
/-- There are finitely many pieces. -/
theorem buckley_pieces : (Set.range fun g : Fin p → ℝ => fun i j => D.res g i ≤ D.res g j).Finite := Set.toFinite _

/-- What `slopes` is: the line with a constant whose left-overs have nothing to do with any covariate (the normal equations), where the covariates
have full rank. -/
theorem buckley_slopes (hW : ∑ i, D.w i ≠ 0) (hdet : IsUnit D.gram.det) (y : ι → ℝ) (j : Fin p) :
    ∑ i, D.w i * (y i - (∑ i, D.w i * y i) / (∑ i, D.w i) - (D.z i - D.zbar) ⬝ᵥ D.slopes y) * (D.z i j) = 0 := by
  set yb := (∑ i, D.w i * y i) / ∑ i, D.w i with hyb
  have h1 : D.gram *ᵥ D.slopes y = fun j => ∑ i, D.w i * (y i - yb) * (D.z i j - D.zbar j) := by
    rw [slopes, mulVec_mulVec, mul_nonsing_inv _ hdet, one_mulVec]
  have h2 : (D.gram *ᵥ D.slopes y) j = ∑ i, D.w i * ((D.z i - D.zbar) ⬝ᵥ D.slopes y) * (D.z i j - D.zbar j) := by
    simp only [mulVec, dotProduct, gram, Finset.sum_mul, Finset.mul_sum, Pi.sub_apply]
    rw [Finset.sum_comm]
    exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun l _ => by ring
  have h3 : ∑ i, D.w i * (y i - yb - (D.z i - D.zbar) ⬝ᵥ D.slopes y) = 0 := by
    have a1 : ∑ i, D.w i * (y i - yb) = 0 := by
      simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]; rw [hyb, mul_div_cancel₀ _ hW, sub_self]
    have a2 : ∑ i, D.w i * ((D.z i - D.zbar) ⬝ᵥ D.slopes y) = 0 := by
      have a3 : ∀ l, ∑ i, D.w i * (D.z i l - D.zbar l) = 0 := fun l => by
        simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]; rw [zbar, mul_div_cancel₀ _ hW, sub_self]
      simp only [dotProduct, Finset.mul_sum, Pi.sub_apply]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun l _ => ?_
      rw [← zero_mul (D.slopes y l), ← a3 l, Finset.sum_mul]
      exact Finset.sum_congr rfl fun i _ => by ring
    have : ∀ i, D.w i * (y i - yb - (D.z i - D.zbar) ⬝ᵥ D.slopes y) = D.w i * (y i - yb) - D.w i * ((D.z i - D.zbar) ⬝ᵥ D.slopes y) := fun i => by ring
    simp only [this, Finset.sum_sub_distrib, a1, a2, sub_zero]
  have h4 := congrFun h1 j
  rw [h2] at h4
  have h5 : ∑ i, D.w i * (y i - yb - (D.z i - D.zbar) ⬝ᵥ D.slopes y) * D.z i j =
      (∑ i, D.w i * (y i - yb) * (D.z i j - D.zbar j) - ∑ i, D.w i * ((D.z i - D.zbar) ⬝ᵥ D.slopes y) * (D.z i j - D.zbar j)) +
        (∑ i, D.w i * (y i - yb - (D.z i - D.zbar) ⬝ᵥ D.slopes y)) * D.zbar j := by
    rw [Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun i _ => by ring
  rw [h5, h4, h3]; ring

end Data

end Surpyval.OtherMeasuresBuckleyJames

#print axioms Surpyval.OtherMeasuresBuckleyJames.Data.buckley_round
#print axioms Surpyval.OtherMeasuresBuckleyJames.Data.buckley_pieces
#print axioms Surpyval.OtherMeasuresBuckleyJames.Data.buckley_slopes
