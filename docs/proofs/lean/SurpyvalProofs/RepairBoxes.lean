import SurpyvalProofs.RepairOutside

/-!
# Imperfect repair: a search in boxes, of the page's own likelihoods (`docs/proofs/repair.rst`, Theorem 13)

`repair_boxes` (`RepairHand.lean`) asks that `L` is upper semicontinuous on the box. Here that is shown for the likelihoods that are searched: with the
scale of each group at its best, that of ARI over `(s, b, γ)`, and that of Kijima and ARA over `(q, b, γ)`. Both are the log of a continuous function
that is not below 0, and `-∞` where that is 0.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairBoxes

/-- The log of a number, `-∞` where it is not above 0. -/
noncomputable def elog (x : ℝ) : EReal := if 0 < x then ((log x : ℝ) : EReal) else ⊥

lemma elog_lt_iff {x y : ℝ} : elog x < (y : EReal) ↔ x < exp y := by
  rw [elog]
  split_ifs with h
  · rw [EReal.coe_lt_coe_iff, log_lt_iff_lt_exp h]
  · exact ⟨fun _ => (not_lt.1 h).trans_lt (exp_pos y), fun _ => EReal.bot_lt_coe y⟩

/-- The log of a continuous function is upper semicontinuous, with `-∞` where it is not above 0. -/
theorem usc_elog {X : Type*} [TopologicalSpace X] {F : X → ℝ} {R : Set X} (hF : ContinuousOn F R) : UpperSemicontinuousOn (fun x => elog (F x)) R := by
  intro x hx y hy
  obtain ⟨z, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.1 hy
  have h3 := (hF x hx).eventually_lt_const (elog_lt_iff.1 h1)
  filter_upwards [h3] with x' hx'
  exact (elog_lt_iff.2 hx').trans h2

section Ari

open RepairAri RepairAriBest

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : RepairAri.Rows ι p} {G : ι → γ} {B : Base}

/-- What a group's rows take off at the coefficients `g`, but for its scale. -/
noncomputable def ariTime (S : RepairAri.Rows ι p) (G : ι → γ) (B : Base) (P : ℝ × ℝ × (Fin p → ℝ)) (i : γ) : ℝ :=
  ∑ r with G r = i, exp (S.z r ⬝ᵥ P.2.2) * S.risk B r P.1 P.2.1

/-- The likelihood itself, not its log: the scale of each group at its best. -/
noncomputable def ariLik (S : RepairAri.Rows ι p) (G : ι → γ) (B : Base) (P : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  (∏ r, if S.fail r then exp (S.z r ⬝ᵥ P.2.2) * max (inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)) 0 else 1) *
    ∏ i, (if 0 < RepairOutside.groupCount S G i then
      exp ((RepairOutside.groupCount S G i : ℝ) * (log (RepairOutside.groupCount S G i) - 1 - log (ariTime S G B P i))) else 1)

/-- Its log: `L` of the page, `-∞` where the intensity is not above 0 at some failure. -/
noncomputable def ariL (S : RepairAri.Rows ι p) (G : ι → γ) (B : Base) (P : ℝ × ℝ × (Fin p → ℝ)) : EReal := elog (ariLik S G B P)

/-- A group with a failure has a first row, at which something is taken off. -/
lemma ariTime_pos (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) {P : ℝ × ℝ × (Fin p → ℝ)} (hb : P.2.1 ∈ B.shapes) {i : γ}
    (hi : 0 < RepairOutside.groupCount S G i) : 0 < ariTime S G B P i := by
  obtain ⟨r, hr⟩ := card_pos.1 hi
  have hx := (h.first_lo r).2.1
  refine sum_pos' (fun r _ => mul_nonneg (exp_pos _).le (h.risk_nonneg r _ _)) ⟨S.first r, ?_, mul_pos (exp_pos _) ?_⟩
  · exact mem_filter.2 ⟨mem_univ _, (hG r).trans (mem_filter.1 hr).2.1⟩
  · rw [h.risk_first]
    refine intervalIntegral.intervalIntegral_pos_of_pos_on ?_ (fun t ht => B.φ_pos _ ht.1) hx
    have := h.φ_there (S.first r) hb
    rwa [(h.first_lo r).1] at this

lemma continuousOn_ariLik (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) :
    ContinuousOn (ariLik S G B) {P : ℝ × ℝ × (Fin p → ℝ) | P.2.1 ∈ B.shapes} := by
  have cz : ∀ r, Continuous fun P : ℝ × ℝ × (Fin p → ℝ) => exp (S.z r ⬝ᵥ P.2.2) := fun r => by fun_prop
  refine ContinuousOn.mul (continuousOn_finsetProd _ fun r _ => ?_) (continuousOn_finsetProd _ fun i _ => ?_)
  · split_ifs
    · have c := (continuous_inten (B := B) h r (h.hi_pos r)).comp (f := fun P : ℝ × ℝ × (Fin p → ℝ) => (P.1, P.2.1)) (by fun_prop)
      exact ((cz r).mul (c.max continuous_const)).continuousOn
    · exact continuousOn_const
  · split_ifs with hi
    · have c : ContinuousOn (fun P => ariTime S G B P i) {P : ℝ × ℝ × (Fin p → ℝ) | P.2.1 ∈ B.shapes} :=
        continuousOn_finsetSum _ fun r _ => (cz r).continuousOn.mul ((continuousOn_risk h r).comp (f := fun P : ℝ × ℝ × (Fin p → ℝ) => (P.1, P.2.1))
          (by fun_prop) fun P hP => ⟨Set.mem_univ _, hP⟩)
      exact (continuousOn_const.mul (continuousOn_const.sub (c.log fun P hP => (ariTime_pos h hG hP hi).ne'))).rexp
    · exact continuousOn_const

/-- Where the intensity is above 0 at every failure it is the log-likelihood at the best scales of the groups, ... -/
theorem ariL_eq (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) {P : ℝ × ℝ × (Fin p → ℝ)} (hb : P.2.1 ∈ B.shapes)
    (hd : ∀ r, S.fail r = true → 0 < inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)) : ariL S G B P =
      (((∑ r, if S.fail r then S.z r ⬝ᵥ P.2.2 + log (inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)) else 0) +
        ∑ i, (RepairOutside.groupCount S G i : ℝ) * (log (RepairOutside.groupCount S G i) - 1 - log (ariTime S G B P i)) : ℝ) : EReal) := by
  have e1 : ariLik S G B P = exp ((∑ r, if S.fail r then S.z r ⬝ᵥ P.2.2 + log (inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r)) else 0) +
      ∑ i, (RepairOutside.groupCount S G i : ℝ) * (log (RepairOutside.groupCount S G i) - 1 - log (ariTime S G B P i))) := by
    rw [ariLik, exp_add, exp_sum, exp_sum]
    congr 1
    · refine prod_congr rfl fun r _ => ?_
      split_ifs with hf
      · rw [exp_add, exp_log (hd r hf), max_eq_left (hd r hf).le]
      · rw [exp_zero]
    · refine prod_congr rfl fun i _ => ?_
      split_ifs with hi
      · rfl
      · rw [Nat.eq_zero_of_not_pos hi, Nat.cast_zero, zero_mul, exp_zero]
  rw [ariL, elog, e1, ite_eq_left (exp_pos _), log_exp]

/-- ... and elsewhere it is `-∞`. -/
theorem ariL_bot {P : ℝ × ℝ × (Fin p → ℝ)} {r : ι} (hf : S.fail r = true) (h0 : inten (B.φ P.2.1) P.1 (S.hist r) (S.hi r) ≤ 0) :
    ariL S G B P = ⊥ := by
  have : ariLik S G B P = 0 := by
    rw [ariLik, prod_eq_zero (mem_univ r) (by rw [ite_eq_left hf, max_eq_right h0, mul_zero]), zero_mul]
  rw [ariL, elog, this, ite_eq_right (lt_irrefl _)]

/-- **Theorem 13** of repair.rst, of ARI, with any memory, covariates and scales for groups: with `L ≤ V` on a closed and bounded box of `(s, b, γ)` and `L ≤ V'`
at the other parameters, no `L` is above the larger, and if some point of the box has `L ≥ V'` there is a highest point. -/
theorem repair_boxes_ari (h : S.Legal) (hG : ∀ r, G (S.first r) = G r) {D R : Set (ℝ × ℝ × (Fin p → ℝ))} (hR : IsCompact R)
    (hRB : ∀ P ∈ R, P.2.1 ∈ B.shapes) (hRD : R ⊆ D) {V V' : EReal} (h1 : ∀ P ∈ R, ariL S G B P ≤ V) (h2 : ∀ P ∈ D, P ∉ R → ariL S G B P ≤ V') :
    (∀ P ∈ D, ariL S G B P ≤ max V V') ∧ ((∃ P ∈ R, V' ≤ ariL S G B P) → ∃ P ∈ D, ∀ P' ∈ D, ariL S G B P' ≤ ariL S G B P) := by
  have usc : UpperSemicontinuousOn (ariL S G B) R := usc_elog ((continuousOn_ariLik h hG).mono hRB)
  refine ⟨fun P hP => ?_, ?_⟩
  · by_cases hx : P ∈ R
    · exact (h1 P hx).trans (le_max_left _ _)
    · exact (h2 P hP hx).trans (le_max_right _ _)
  · rintro ⟨x₀, hx₀, h3⟩
    obtain ⟨x, hx, hmax⟩ := usc.exists_isMaxOn ⟨x₀, hx₀⟩ hR
    refine ⟨x, hRD hx, fun y hy => ?_⟩
    by_cases hyR : y ∈ R
    · exact isMaxOn_iff.1 hmax y hyR
    · exact (h2 y hy hyR).trans (h3.trans (isMaxOn_iff.1 hmax x₀ hx₀))

end Ari

section Kijima

open RepairRows Rows RepairProfile

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ] {p : ℕ} {S : RepairRows.Rows ι p} {G : ι → γ}

/-- What a group's rows take off at the coefficients, but for its scale. -/
noncomputable def ageTime (S : RepairRows.Rows ι p) (G : ι → γ) (P : ℝ × ℝ × (Fin p → ℝ)) (i : γ) : ℝ :=
  ∑ r with G r = i, exp (S.z r ⬝ᵥ P.2.2) * S.J r P.1 P.2.1

/-- The likelihood itself, the scale of each group at its best. -/
noncomputable def ageLik (S : RepairRows.Rows ι p) (G : ι → γ) (P : ℝ × ℝ × (Fin p → ℝ)) : ℝ :=
  (∏ r, if S.fail r then exp (S.z r ⬝ᵥ P.2.2) * S.u r P.1 ^ (P.2.1 - 1) else 1) *
    ∏ i, exp ((#(groupFails S G i) : ℝ) * (log #(groupFails S G i) - 1 - log (ageTime S G P i)))

/-- Its log: `L` of the page. -/
noncomputable def ageL (S : RepairRows.Rows ι p) (G : ι → γ) (P : ℝ × ℝ × (Fin p → ℝ)) : EReal := elog (ageLik S G P)

/-- The parameters at which it is continuous: "wherever no failure has `u_r = 0` and `b ≤ 1`". -/
def Smooth (S : RepairRows.Rows ι p) : Set (ℝ × ℝ × (Fin p → ℝ)) := {P | 0 ≤ P.1 ∧ 0 < P.2.1 ∧ ((∀ r, S.fail r = true → 0 < S.u r P.1) ∨ 1 < P.2.1)}

lemma ageTime_pos (h : S.Legal) (hG : GoodGroups S G) {P : ℝ × ℝ × (Fin p → ℝ)} (hP : P ∈ Smooth S) (i : γ) : 0 < ageTime S G P i := by
  obtain ⟨r, hr, hx⟩ := hG.gap i
  exact sum_pos' (fun r _ => mul_nonneg (exp_pos _).le (h.J_nonneg r hP.1 hP.2.1)) ⟨r, by simp [hr], mul_pos (exp_pos _) (h.J_pos hx hP.1 hP.2.1)⟩

lemma continuousOn_ageLik (h : S.Legal) (hG : GoodGroups S G) : ContinuousOn (ageLik S G) (Smooth S) := by
  have cz : ∀ r, Continuous fun P : ℝ × ℝ × (Fin p → ℝ) => exp (S.z r ⬝ᵥ P.2.2) := fun r => by fun_prop
  refine ContinuousOn.mul (continuousOn_finsetProd _ fun r _ => ?_) (continuousOn_finsetProd _ fun i _ => ?_)
  · by_cases hf : S.fail r = true
    · simp only [ite_eq_left hf]
      refine (cz r).continuousOn.mul fun P hP => ContinuousAt.continuousWithinAt ?_
      have cu : ContinuousAt (fun P : ℝ × ℝ × (Fin p → ℝ) => S.u r P.1) P := ((h.continuous_u r).comp continuous_fst).continuousAt
      refine cu.rpow (by fun_prop) ?_
      rcases hP.2.2 with h1 | h1
      · exact Or.inl (h1 r hf).ne'
      · exact Or.inr (by linarith)
    · simp only [ite_eq_right hf]; exact continuousOn_const
  · have c : ContinuousOn (fun P => ageTime S G P i) (Smooth S) :=
      continuousOn_finsetSum _ fun r _ => (cz r).continuousOn.mul ((h.continuousOn_J r).comp (f := fun P : ℝ × ℝ × (Fin p → ℝ) => (P.1, P.2.1))
        (by fun_prop) fun P hP => ⟨Set.mem_univ _, hP.2.1⟩)
    exact (continuousOn_const.mul (continuousOn_const.sub (c.log fun P hP => (ageTime_pos h hG hP i).ne'))).rexp

/-- Where no failure is at the age 0 it is the log-likelihood at the best scales of the groups. -/
theorem ageL_eq {P : ℝ × ℝ × (Fin p → ℝ)} (hu : ∀ r, S.fail r = true → 0 < S.u r P.1) : ageL S G P =
      (((∑ r, if S.fail r then S.z r ⬝ᵥ P.2.2 + (P.2.1 - 1) * log (S.u r P.1) else 0) +
        ∑ i, (#(groupFails S G i) : ℝ) * (log #(groupFails S G i) - 1 - log (ageTime S G P i)) : ℝ) : EReal) := by
  have e1 : ageLik S G P = exp ((∑ r, if S.fail r then S.z r ⬝ᵥ P.2.2 + (P.2.1 - 1) * log (S.u r P.1) else 0) +
      ∑ i, (#(groupFails S G i) : ℝ) * (log #(groupFails S G i) - 1 - log (ageTime S G P i))) := by
    rw [ageLik, exp_add, exp_sum, exp_sum]
    congr 1
    refine prod_congr rfl fun r _ => ?_
    split_ifs with hf
    · rw [exp_add, mul_comm (P.2.1 - 1), ← rpow_def_of_pos (hu r hf)]
    · rw [exp_zero]
  rw [ageL, elog, e1, ite_eq_left (exp_pos _), log_exp]

/-- **Theorem 13** of repair.rst, of Kijima I and II and ARA, with covariates and scales for groups. -/
theorem repair_boxes_age (h : S.Legal) (hG : GoodGroups S G) {D R : Set (ℝ × ℝ × (Fin p → ℝ))} (hR : IsCompact R) (hRS : R ⊆ Smooth S)
    (hRD : R ⊆ D) {V V' : EReal} (h1 : ∀ P ∈ R, ageL S G P ≤ V) (h2 : ∀ P ∈ D, P ∉ R → ageL S G P ≤ V') :
    (∀ P ∈ D, ageL S G P ≤ max V V') ∧ ((∃ P ∈ R, V' ≤ ageL S G P) → ∃ P ∈ D, ∀ P' ∈ D, ageL S G P' ≤ ageL S G P) := by
  have usc : UpperSemicontinuousOn (ageL S G) R := usc_elog ((continuousOn_ageLik h hG).mono hRS)
  refine ⟨fun P hP => ?_, ?_⟩
  · by_cases hx : P ∈ R
    · exact (h1 P hx).trans (le_max_left _ _)
    · exact (h2 P hP hx).trans (le_max_right _ _)
  · rintro ⟨x₀, hx₀, h3⟩
    obtain ⟨x, hx, hmax⟩ := usc.exists_isMaxOn ⟨x₀, hx₀⟩ hR
    refine ⟨x, hRD hx, fun y hy => ?_⟩
    by_cases hyR : y ∈ R
    · exact isMaxOn_iff.1 hmax y hyR
    · exact (h2 y hy hyR).trans (h3.trans (isMaxOn_iff.1 hmax x₀ hx₀))

end Kijima

#print axioms ariL_eq
#print axioms ariL_bot
#print axioms repair_boxes_ari
#print axioms ageL_eq
#print axioms repair_boxes_age

end Surpyval.RepairBoxes
