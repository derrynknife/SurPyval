import Mathlib

/-!
# Linear inequalities, for the proofs of existence

Two facts that the proofs of `degradation_joint.rst` take from linear algebra and that another page could use:
inequalities that can be met as nearly as one likes can be met (the image of a polyhedron is closed), and a function
like a norm is at least a multiple of the norm.
-/

open Set

namespace Surpyval.DegradationInequalities

variable {κ : Type*} {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V] [FiniteDimensional ℝ V]

/-- A continuous function that grows in proportion along every ray, and is above 0 but at 0, is at least a multiple of
the norm. -/
theorem least_multiple_of_norm {h : V → ℝ} (hc : Continuous h) (hr : ∀ (r : ℝ) d, 0 ≤ r → h (r • d) = r * h d)
    (hp : ∀ d, d ≠ 0 → 0 < h d) : ∃ m > 0, ∀ w, m * ‖w‖ ≤ h w := by
  have : ProperSpace V := FiniteDimensional.proper ℝ V
  have h0 : h 0 = 0 := by simpa using hr 0 0 le_rfl
  rcases (Metric.sphere (0 : V) 1).eq_empty_or_nonempty with he | hne
  · refine ⟨1, one_pos, fun w => ?_⟩
    have : w = 0 := by
      by_contra hw
      have : (‖w‖⁻¹ • w) ∈ Metric.sphere (0 : V) 1 := by simp [norm_smul, hw]
      rw [he] at this; exact this
    simp [this, h0]
  · obtain ⟨d, hd, hm⟩ := (isCompact_sphere (0 : V) 1).exists_isMinOn hne hc.continuousOn
    refine ⟨h d, hp d fun h => by simp [h] at hd, fun w => ?_⟩
    by_cases hw : w = 0
    · simp [hw, h0]
    · have h1 : (‖w‖⁻¹ • w) ∈ Metric.sphere (0 : V) 1 := by simp [norm_smul, hw]
      have h2 : h d ≤ h (‖w‖⁻¹ • w) := hm h1
      have h3 := hr ‖w‖ (‖w‖⁻¹ • w) (norm_nonneg _)
      rw [smul_smul, mul_inv_cancel₀ (norm_ne_zero_iff.2 hw), one_smul] at h3
      rw [h3, mul_comm]
      exact mul_le_mul_of_nonneg_left h2 (norm_nonneg _)

/-- Finitely many linear inequalities that can be met as nearly as one likes can be met. -/
theorem solved_of_nearly_solved (F : Finset κ) (b : κ → V →L[ℝ] ℝ) (c : κ → ℝ)
    (h : ∀ ε > 0, ∃ w, ∀ j ∈ F, b j w ≤ c j + ε) : ∃ w, ∀ j ∈ F, b j w ≤ c j := by
  classical
  induction F using Finset.strongInduction with
  | H F ih =>
  by_cases hd : ∃ d, (∀ j ∈ F, b j d ≤ 0) ∧ ∃ j ∈ F, b j d < 0
  · -- a direction in which some fall and none rises: those that fall can be left out
    obtain ⟨d, hd, j₀, hj₀, hlt⟩ := hd
    obtain ⟨w, hw⟩ := ih (F.filter fun j => b j d = 0)
      (Finset.filter_ssubset.2 ⟨j₀, hj₀, hlt.ne⟩)
      fun ε hε => (h ε hε).imp fun w hw j hj => hw j (Finset.mem_of_mem_filter j hj)
    have : ∀ᶠ T : ℝ in Filter.atTop, ∀ j ∈ F, b j (w + T • d) ≤ c j := by
      refine (Finset.eventually_all _).2 fun j hj => ?_
      by_cases h0 : b j d = 0
      · refine Filter.Eventually.of_forall fun T => ?_
        simpa [h0] using hw j (Finset.mem_filter.2 ⟨hj, h0⟩)
      · have hneg : b j d < 0 := lt_of_le_of_ne (hd j hj) h0
        filter_upwards [Filter.eventually_ge_atTop ((c j - b j w) / b j d)] with T hT
        have := (div_le_iff_of_neg hneg).1 hT
        simp only [map_add, map_smul, smul_eq_mul]
        linarith
    obtain ⟨T, hT⟩ := this.exists
    exact ⟨_, hT⟩
  · push Not at hd
    -- leave out the directions in which nothing changes
    let K : Submodule ℝ V :=
      { carrier := {d | ∀ j ∈ F, b j d = 0}
        add_mem' := fun {x y} hx hy j hj => by rw [map_add, hx j hj, hy j hj, add_zero]
        zero_mem' := fun j _ => map_zero _
        smul_mem' := fun r x hx j hj => by rw [map_smul, hx j hj, smul_zero] }
    obtain ⟨K', hK⟩ := K.exists_isCompl
    have move : ∀ w, ∃ u : K', ∀ j ∈ F, b j u = b j w := by
      intro w
      obtain ⟨x, hx, y, hy, hxy⟩ := Submodule.mem_sup.1 (hK.sup_eq_top ▸ Submodule.mem_top : w ∈ K ⊔ K')
      refine ⟨⟨y, hy⟩, fun j hj => ?_⟩
      rw [← hxy, map_add, hx j hj, zero_add]
    obtain ⟨m, hm, hnorm⟩ := least_multiple_of_norm (V := K') (h := fun d => ∑ j ∈ F, max (b j d) 0) (by fun_prop)
      (fun r d hr => by
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun j _ => ?_
        rw [Submodule.coe_smul, map_smul, smul_eq_mul, mul_max_of_nonneg _ _ hr, mul_zero])
      (fun d hd0 => by
        refine lt_of_le_of_ne (Finset.sum_nonneg fun j _ => le_max_right _ _) fun he => hd0 ?_
        have h1 : ∀ j ∈ F, b j d ≤ 0 := fun j hj => by
          have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => le_max_right _ _).1 he.symm j hj
          exact max_eq_right_iff.1 this
        have h2 : (d : V) ∈ K := fun j hj => le_antisymm (h1 j hj) (hd d h1 j hj)
        have h3 : (d : V) ∈ K ⊓ K' := ⟨h2, d.2⟩
        rw [hK.inf_eq_bot, Submodule.mem_bot] at h3
        exact Subtype.ext h3)
    -- the nearly solved ones stay in a ball, on which the excess has a least value
    let excess : K' → ℝ := fun u => ∑ j ∈ F, max (b j u - c j) 0
    have hexc : Continuous excess := by unfold excess; fun_prop
    let R := (∑ j ∈ F, (|c j| + 1)) / m
    have near : ∀ ε > 0, ε ≤ 1 → ∃ u ∈ Metric.closedBall (0 : K') R, excess u ≤ F.card * ε := by
      intro ε hε h1
      obtain ⟨w, hw⟩ := h ε hε
      obtain ⟨u, hu⟩ := move w
      refine ⟨u, ?_, ?_⟩
      · rw [mem_closedBall_zero_iff, le_div_iff₀ hm, mul_comm]
        refine (hnorm u).trans (Finset.sum_le_sum fun j hj => max_le ?_ (by positivity))
        rw [hu j hj]
        linarith [hw j hj, le_abs_self (c j)]
      · refine (Finset.sum_le_sum (g := fun _ => ε) fun j hj => max_le ?_ hε.le).trans (by simp)
        rw [hu j hj]; linarith [hw j hj]
    have : ProperSpace K' := FiniteDimensional.proper ℝ K'
    obtain ⟨u₁, hu₁, -⟩ := near 1 one_pos le_rfl
    obtain ⟨u, -, hu⟩ := (isCompact_closedBall (0 : K') R).exists_isMinOn ⟨u₁, hu₁⟩ hexc.continuousOn
    have h0 : excess u ≤ 0 := by
      refine le_of_forall_pos_le_add fun δ hδ => ?_
      have hn : (0 : ℝ) < F.card + 1 := by positivity
      obtain ⟨v, hv, hv'⟩ := near (min 1 (δ / (F.card + 1))) (by positivity) (min_le_left _ _)
      refine (hu hv).trans (hv'.trans ?_)
      rw [zero_add]
      calc (F.card : ℝ) * min 1 (δ / (F.card + 1)) ≤ (F.card + 1) * (δ / (F.card + 1)) := by
            gcongr
            · linarith
            · exact min_le_right _ _
        _ = δ := by field_simp
    refine ⟨u, fun j hj => ?_⟩
    have := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => le_max_right _ _).1
      (le_antisymm h0 (Finset.sum_nonneg fun j _ => le_max_right _ _)) j hj
    linarith [max_eq_right_iff.1 this]

end Surpyval.DegradationInequalities

#print axioms Surpyval.DegradationInequalities.least_multiple_of_norm
#print axioms Surpyval.DegradationInequalities.solved_of_nearly_solved
