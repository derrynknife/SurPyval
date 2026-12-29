import SurpyvalProofs.RepairG1
import SurpyvalProofs.FirstPageClimb

/-!
# Imperfect repair: G1 with a known shape, and a climb (`docs/proofs/repair.rst`, Theorems 1 and 2, and "Convergence")

The sentences of Theorems 1 and 2 on peaks, flat points and the ceiling for an Exponential and a Rayleigh life. And: a climb of the kind of Theorem 4 of
"Proofs That a Fit Has a Solution" (`FirstPageClimb.lean`) converges to the best answer from every start. A climb needs lengths and angles: `T` names
the parameters `(a, b, g, γ)` by the points of a space that has them, as `EuclideanSpace` does.
-/

open Finset Real Filter Topology

namespace Surpyval.RepairG1Climb

open RepairRows GeneralBest GeneralLogConcave RepairLine RepairG1 FirstPageClimb

variable {κ : Type*} [Fintype κ] {p : ℕ} {F g ψ : ℝ → ℝ}

/-! ## A known shape -/

lemma heldModel_mem (b : ℝ) (t : ℝ × ℝ × (Fin p → ℝ)) : heldModel b t ∈ {P : ℝ × ℝ × (Fin p → ℝ) | -1 < P.2.1} := by
  show -1 < exp (-(t.2.1 / b)) - 1
  linarith [exp_pos (-(t.2.1 / b))]

lemma heldModel_smooth (b : ℝ) : Differentiable ℝ (heldModel (p := p) b) := by
  unfold heldModel
  refine Differentiable.prodMk (by fun_prop) (Differentiable.prodMk ?_ (by fun_prop))
  have h1 : Differentiable ℝ fun t : ℝ × ℝ × (Fin p → ℝ) => t.2.1 / b := by fun_prop
  exact (h1.fun_neg.exp).sub_const 1

lemma highest_held (h : LogConcaveLaw F g ψ) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b) (t : ℝ × ℝ × (Fin p → ℝ)) :
    Highest (g1LikHeld F g I b) {P | -1 < P.2.1} (heldModel b t) ↔ Highest (lik F g (held I b)) (held I b).Dom t := by
  constructor
  · rintro ⟨-, h1⟩
    refine ⟨Or.inl rfl, fun t' _ => ?_⟩
    have := h1 _ (heldModel_mem b t')
    rw [g1LikHeld_eq h hI hb, g1LikHeld_eq h hI hb] at this
    linarith
  · rintro ⟨-, h1⟩
    refine ⟨heldModel_mem b t, fun P hP => ?_⟩
    obtain ⟨t', rfl⟩ := heldModel_surj hb hP
    rw [g1LikHeld_eq h hI hb, g1LikHeld_eq h hI hb]
    linarith [h1 t' (Or.inl rfl)]

/-- **Theorem 1** of repair.rst, a known shape: there is no other peak, ... -/
theorem repair_g1_held_no_other_peak (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b)
    {P : ℝ × ℝ × (Fin p → ℝ)} (hP : -1 < P.2.1) (hpeak : ∀ᶠ P' in 𝓝 P, -1 < P'.2.1 → g1LikHeld F g I b P' ≤ g1LikHeld F g I b P) :
    Highest (g1LikHeld F g I b) {P | -1 < P.2.1} P := by
  obtain ⟨t, rfl⟩ := heldModel_surj hb hP
  refine (highest_held h hI hb t).2 (line_no_other_peak h hs (held_legal hI b) ⟨Or.inl rfl, ?_⟩)
  filter_upwards [(heldModel_smooth b).continuous.continuousAt.eventually hpeak] with t' h1 _
  have := h1 (heldModel_mem b t')
  rw [g1LikHeld_eq h hI hb, g1LikHeld_eq h hI hb] at this
  linarith

/-- **Theorem 1** of repair.rst, a known shape: ... and no other point with a slope of zero. -/
theorem repair_g1_held_no_other_flat (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b)
    {P : ℝ × ℝ × (Fin p → ℝ)} (hP : -1 < P.2.1) (hflat : HasFDerivAt (g1LikHeld F g I b) (0 : (ℝ × ℝ × (Fin p → ℝ)) →L[ℝ] ℝ) P) :
    Highest (g1LikHeld F g I b) {P | -1 < P.2.1} P := by
  obtain ⟨t, rfl⟩ := heldModel_surj hb hP
  refine (highest_held h hI hb t).2 (line_no_other_flat h hs (held_legal hI b) (Or.inl rfl) ?_)
  have h1 := hflat.comp t (heldModel_smooth b t).hasFDerivAt
  rw [ContinuousLinearMap.zero_comp] at h1
  have h2 := h1.sub_const (∑ r, if rowFails I r then log b - log ((I r.1).gaps[r.2]) else 0)
  refine h2.congr_of_eventuallyEq (Eventually.of_forall fun t' => ?_)
  show _ = g1LikHeld F g I b (heldModel b t') - _
  rw [g1LikHeld_eq h hI hb, add_sub_cancel_right]

/-- **Theorem 2** of repair.rst, a known shape: the ceiling from tangents at `t i` with weights whose slopes add up to 0. -/
theorem repair_g1_held_ceiling (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b) {ν : Type*}
    (s : Finset ν) {ω : ν → ℝ} {t : ν → ℝ × ℝ × (Fin p → ℝ)} {m : ν → (ℝ × ℝ × (Fin p → ℝ)) →L[ℝ] ℝ} (hω : ∀ i ∈ s, 0 < ω i)
    (h1 : ∑ i ∈ s, ω i = 1) (hm : ∀ i ∈ s, HasFDerivAt (fun t => g1LikHeld F g I b (heldModel b t)) (m i) (t i))
    (h0 : ∑ i ∈ s, ω i • m i = 0) {P : ℝ × ℝ × (Fin p → ℝ)} (hP : -1 < P.2.1) :
    g1LikHeld F g I b P ≤ ∑ i ∈ s, ω i * (g1LikHeld F g I b (heldModel b (t i)) - m i (t i)) := by
  obtain ⟨t', rfl⟩ := heldModel_surj hb hP
  set C := ∑ r, if rowFails I r then log b - log ((I r.1).gaps[r.2]) else 0
  have e : ∀ t, g1LikHeld F g I b (heldModel b t) = lik F g (held I b) t + C := g1LikHeld_eq h hI hb
  have key := g1_line_ceiling h hs (held_legal hI b) s (fun i hi => (hω i hi).le) h1 (fun i _ => Or.inl rfl) (m := m) (fun i hi => by
    refine ((hm i hi).sub_const C).congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    show _ = g1LikHeld F g I b (heldModel b t) - C
    rw [e, add_sub_cancel_right]) h0 (Or.inl rfl : t' ∈ (held I b).Dom)
  have e2 : ∑ i ∈ s, ω i * (g1LikHeld F g I b (heldModel b (t i)) - m i (t i)) = ∑ i ∈ s, ω i * (lik F g (held I b) (t i) - m i (t i)) + C := by
    have : ∀ i ∈ s, ω i * (g1LikHeld F g I b (heldModel b (t i)) - m i (t i)) = ω i * (lik F g (held I b) (t i) - m i (t i)) + ω i * C :=
      fun i _ => by rw [e]; ring
    rw [sum_congr rfl this, sum_add_distrib, ← sum_mul, h1, one_mul]
  rw [e2, e]
  linarith

/-! ## A climb -/

section Climb

variable {ι E E' : Type*} [Fintype ι] [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [NormedAddCommGroup E'] [InnerProductSpace ℝ E'] [FiniteDimensional ℝ E'] {D : RepairLine.Rows ι E}

omit [FiniteDimensional ℝ E] in
lemma lik_smooth (h : LogConcaveLaw F g ψ) (hg : ContDiff ℝ 2 g) : ContDiffOn ℝ 2 (lik F g D) D.Dom := by
  have hF : ContDiff ℝ 2 F := by
    have e : deriv F = g := funext fun z => (h.density z).deriv
    have : ContDiff ℝ (2 + 1) F := by
      rw [contDiff_succ_iff_deriv]
      exact ⟨fun z => (h.density z).differentiableAt, by simp, by rw [e]; exact hg⟩
    exact this.of_le (by norm_num)
  have place : ∀ r, ContDiff ℝ 2 fun t => D.ℓ r t + D.o r := fun r => (D.ℓ r).contDiff.add contDiff_const
  unfold lik
  refine ContDiffOn.sum fun r _ => ?_
  by_cases hf : D.fail r = true
  · simp only [hf, ite_true]
    refine ContDiffOn.add ?_ ((hg.comp (place r)).log fun t => (h.pos _).ne').contDiffOn
    by_cases hk : D.known = true
    · simp only [hk, ite_true]; exact contDiffOn_const
    · simp only [hk, Bool.false_eq_true, ite_false]
      exact D.β.contDiff.contDiffOn.log fun t ht => (ht.resolve_left hk).ne'
  · simp only [hf, Bool.false_eq_true, ite_false]
    exact ((contDiff_const.sub (hF.comp (place r))).log fun t => (above_pos h _).ne').contDiffOn

/-- The points as good as a start are a closed and bounded set. -/
lemma level_compact (h : LogConcaveLaw F g ψ) (hD : D.Legal) (hno : ¬HasDirection D) (M : ℝ) : IsCompact {t ∈ D.Dom | M ≤ lik F g D t} := by
  obtain ⟨R, ε, hε, hb⟩ := line_bounded h hD hno M
  have cl : IsClosed (Metric.closedBall (0 : E) R ∩ {t | D.known = true ∨ ε ≤ D.β t}) := by
    refine Metric.isClosed_closedBall.inter ?_
    by_cases hk : D.known = true
    · simp [hk]
    · have : {t | D.known = true ∨ ε ≤ D.β t} = {t | ε ≤ D.β t} := by ext t; simp [hk]
      rw [this]; exact isClosed_le continuous_const D.β.continuous
  have sub : Metric.closedBall (0 : E) R ∩ {t | D.known = true ∨ ε ≤ D.β t} ⊆ D.Dom := fun t ht => ht.2.imp id fun h => hε.trans_le h
  have e : {t ∈ D.Dom | M ≤ lik F g D t} = (Metric.closedBall (0 : E) R ∩ {t | D.known = true ∨ ε ≤ D.β t}) ∩ lik F g D ⁻¹' Set.Ici M := by
    ext t
    constructor
    · rintro ⟨h1, h2⟩
      obtain ⟨h3, h4⟩ := hb t h1 h2
      refine ⟨⟨by simpa using h3, ?_⟩, h2⟩
      by_cases hk : D.known = true
      · exact Or.inl hk
      · exact Or.inr (h4 (by simpa using hk))
    · rintro ⟨h1, h2⟩; exact ⟨sub h1, h2⟩
  rw [e]
  have cl2 := ((lik_continuousOn h).mono sub).preimage_isClosed_of_isClosed cl (isClosed_Ici (a := M))
  exact Metric.isCompact_of_isClosed_isBounded cl2 (Metric.isBounded_closedBall.subset fun t ht => ht.1.1)

/-- A climb of a function that is the log-likelihood of rows on a line and a constant, in any linear names of the parameters. -/
theorem line_climb_arrives (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hg : ContDiff ℝ 2 g) (hD : D.Legal) {t : E}
    (ht : Highest (lik F g D) D.Dom t) (T : E' ≃L[ℝ] E) {L : E' → ℝ} {C : ℝ} (hL : ∀ x, T x ∈ D.Dom → L x = lik F g D (T x) + C) {lo hi : ℝ}
    (hlo : 0 < lo) {P : ℕ → E' →ₗ[ℝ] E'} {x : ℕ → E'} (hx : IsClimb (T ⁻¹' D.Dom) L lo hi P x) (h0 : T (x 0) ∈ D.Dom) :
    Tendsto (fun k => T (x k)) atTop (𝓝 t) := by
  have hno : ¬HasDirection D := (g1_line_best_iff h hD ⟨t, ht.1⟩).1 ⟨t, ht⟩
  have hU : IsOpen (T ⁻¹' D.Dom) := dom_open.preimage T.continuous
  have smooth : ContDiffOn ℝ 2 L (T ⁻¹' D.Dom) := by
    refine (((lik_smooth (D := D) h hg).comp T.contDiff.contDiffOn (Set.mapsTo_preimage T D.Dom)).add contDiffOn_const).congr fun x hx => hL x hx
  have comp : IsCompact {y ∈ T ⁻¹' D.Dom | L (x 0) ≤ L y} := by
    have e : {y ∈ T ⁻¹' D.Dom | L (x 0) ≤ L y} = T ⁻¹' {t ∈ D.Dom | lik F g D (T (x 0)) ≤ lik F g D t} := by
      ext y
      refine and_congr_right fun hy => ?_
      rw [hL _ h0, hL _ hy, add_le_add_iff_right]
    rw [e]
    exact (T.toHomeomorph.isCompact_preimage).2 (level_compact h hD hno _)
  have one : ∀ y ∈ T ⁻¹' D.Dom, fderiv ℝ L y = 0 → y = T.symm t := fun y hy hflat => by
    have d : HasFDerivAt L (0 : E' →L[ℝ] ℝ) y := by
      rw [← hflat]; exact ((smooth.contDiffAt (hU.mem_nhds hy)).differentiableAt (by norm_num)).hasFDerivAt
    have d2 : HasFDerivAt (lik F g D) (0 : E →L[ℝ] ℝ) (T y) := by
      have d3 : HasFDerivAt (fun s => L (T.symm s) - C) ((0 : E' →L[ℝ] ℝ).comp (T.symm : E →L[ℝ] E')) (T y) := by
        refine HasFDerivAt.sub_const C (HasFDerivAt.comp (g := L) (T y) ?_ T.symm.hasFDerivAt)
        rw [T.symm_apply_apply]; exact d
      rw [ContinuousLinearMap.zero_comp] at d3
      refine d3.congr_of_eventuallyEq ?_
      filter_upwards [dom_open.mem_nhds (show T y ∈ D.Dom from hy)] with s hs
      rw [hL _ (by rwa [T.apply_symm_apply]), T.apply_symm_apply, add_sub_cancel_right]
    have := line_unique h hs hD (line_no_other_flat h hs hD hy d2) ht
    rw [← this, T.symm_apply_apply]
  have key := climb_converges hU smooth hlo hx h0 comp one
  have := (T.continuous.tendsto _).comp key
  rwa [T.apply_symm_apply] at this

end Climb

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]

/-- **Convergence**, under Theorem 1 of repair.rst: from every start in `b > 0` a climb in `(a, b, g, γ)` converges to the best answer. -/
theorem repair_g1_climb (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hg : ContDiff ℝ 2 g) {I : κ → Item p} (hI : Good I)
    {B : ℝ × ℝ × ℝ × (Fin p → ℝ)} (hB : Highest (g1Lik F g I) (G1Dom p) B) (T : E ≃L[ℝ] (ℝ × ℝ × ℝ × (Fin p → ℝ))) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E} (hx : IsClimb {x | 0 < (T x).2.1} (fun x => g1Lik F g I (toModel (T x))) lo hi P x) (h0 : 0 < (T (x 0)).2.1) :
    Tendsto (fun k => T (x k)) atTop (𝓝 (toLine B)) := by
  have dom : T ⁻¹' (free I).Dom = {x | 0 < (T x).2.1} := by
    ext x; exact ⟨fun hx => hx.resolve_left (by simp [free]), fun hx => Or.inr hx⟩
  refine line_climb_arrives h hs hg (free_legal hI) ((highest_iff h hI hB.1).1 hB) T (C := -∑ r, if rowFails I r then log ((I r.1).gaps[r.2]) else 0)
    (fun y hy => ?_) hlo (by rw [dom]; exact hx) (Or.inr h0)
  have hy : 0 < (T y).2.1 := by rw [← Set.mem_preimage, dom] at hy; exact hy
  rw [g1Lik_eq h hI (toModel_mem hy), toLine_toModel hy, sub_eq_add_neg]

/-- **Convergence**, under Theorem 1 of repair.rst, a known shape: from every start a climb in `(a, g, γ)` converges to the best answer. -/
theorem repair_g1_held_climb (h : LogConcaveLaw F g ψ) (hs : StrictAnti ψ) (hg : ContDiff ℝ 2 g) {I : κ → Item p} (hI : Good I) {b : ℝ} (hb : 0 < b)
    {t : ℝ × ℝ × (Fin p → ℝ)} (hB : Highest (g1LikHeld F g I b) {P | -1 < P.2.1} (heldModel b t)) (T : E ≃L[ℝ] (ℝ × ℝ × (Fin p → ℝ))) {lo hi : ℝ}
    (hlo : 0 < lo) {P : ℕ → E →ₗ[ℝ] E} {x : ℕ → E} (hx : IsClimb Set.univ (fun x => g1LikHeld F g I b (heldModel b (T x))) lo hi P x) :
    Tendsto (fun k => T (x k)) atTop (𝓝 t) := by
  have dom : T ⁻¹' (held I b).Dom = Set.univ := Set.eq_univ_of_forall fun _ => Or.inl rfl
  exact line_climb_arrives h hs hg (held_legal hI b) ((highest_held h hI hb t).1 hB) T (fun y _ => g1LikHeld_eq h hI hb (T y)) hlo
    (by rw [dom]; exact hx) (Or.inl rfl)

/-- The densities of the five lives are smooth. -/
theorem repair_g1_smooth : ContDiff ℝ 2 (fun z : ℝ => exp (z - exp z)) ∧ ContDiff ℝ 2 (fun z : ℝ => exp (-z ^ 2 / 2) / √(2 * π)) ∧
    ContDiff ℝ 2 fun z : ℝ => (1 + exp (-z))⁻¹ * (1 - (1 + exp (-z))⁻¹) := by
  have h3 : ContDiff ℝ 2 fun z : ℝ => (1 + exp (-z))⁻¹ := 
    ContDiff.inv (contDiff_const.add (contDiff_exp.comp contDiff_neg)) fun z => show (1 : ℝ) + exp (-z) ≠ 0 by positivity
  exact ⟨by fun_prop, by fun_prop, h3.mul (contDiff_const.sub h3)⟩

#print axioms repair_g1_held_no_other_peak
#print axioms repair_g1_held_no_other_flat
#print axioms repair_g1_held_ceiling
#print axioms repair_g1_climb
#print axioms repair_g1_held_climb
#print axioms repair_g1_smooth

end Surpyval.RepairG1Climb
