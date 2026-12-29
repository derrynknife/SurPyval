import SurpyvalProofs.NumberOfPeaksTame

/-!
# A function whose slopes are definable

Lemma 2 of `docs/proofs/number_of_peaks.rst`, which rests on the quoted theorem (K4), the Pfaffian closure. (K3) and (K4) are statements here, and `Good L` is what they give: one o-minimal structure with `e^x`, `Γ` and every Rolle leaf.
-/

open Set Filter Topology FirstOrder

namespace Surpyval.NumberOfPeaksPrimitive

open NumberOfPeaksTame

variable {α : Type} [Fintype α]

/-- `Λ` is a Rolle leaf of the form `ω = Σ ω_i dx_i` on the open set `O`: a connected surface, closed in `O`, that near each of its points is the set of zeros of a function whose slope there is a multiple of `ω`, and `ω` is not 0 (so `ω = 0` on it, it has one dimension fewer than the space, and it is not part of a larger
connected one); and every curve in `O` with a continuous slope that begins and ends on it has somewhere a direction `v` with `ω(v) = 0`. -/
structure IsRolleLeaf (O : Set (α → ℝ)) (ω : α → (α → ℝ) → ℝ) (Λ : Set (α → ℝ)) : Prop where
  sub : Λ ⊆ O
  conn : IsConnected Λ
  closed : ∃ C, IsClosed C ∧ Λ = O ∩ C
  surface : ∀ x ∈ Λ, ∃ U ∈ 𝓝 x, ∃ g : (α → ℝ) → ℝ, (∀ y ∈ U, ContDiffAt ℝ 1 g y) ∧ (∀ y ∈ U, y ∈ Λ ↔ g y = 0) ∧ ∀ y ∈ U, y ∈ Λ → (∃ i, ω i y ≠ 0) ∧ ∃ r : ℝ, r ≠ 0 ∧ ∀ v, fderiv ℝ g y v = r * ∑ i, ω i y * v i
  rolle : ∀ γ : ℝ → α → ℝ, ContDiff ℝ 1 γ → (∀ t ∈ Icc (0 : ℝ) 1, γ t ∈ O) → γ 0 ∈ Λ → γ 1 ∈ Λ → ∃ t ∈ Icc (0 : ℝ) 1, ∑ i, ω i (γ t) * deriv γ t i = 0

/-- Every Rolle leaf of every form is definable, whose coefficients are definable with a continuous slope on a definable open set. -/
def RolleClosed (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ] : Prop :=
  ∀ (α : Type) [Fintype α] (O : Set (α → ℝ)) (ω : α → (α → ℝ) → ℝ) (Λ : Set (α → ℝ)), IsOpen O → (∀ i, DefOn L O (ω i)) → (∀ i, ContDiffOn ℝ 1 (ω i) O) → Def L O → IsRolleLeaf O ω Λ → Def L Λ

/-- **(K3)**, the Gamma function: there is an o-minimal structure in which `e^x` and `Γ` on `(0, ∞)` are definable. -/
def K3 : Prop := ∃ (L : FirstOrder.Language.{0, 0}) (_ : L.Structure ℝ), OMinimal L ∧ DefF L (fun v : Fin 1 → ℝ => Real.exp (v 0)) ∧ DefOn L {v : Fin 1 → ℝ | 0 < v 0} fun v => Real.Gamma (v 0)

/-- **(K4)**, the Pfaffian closure: every o-minimal structure lies in an o-minimal one that holds every Rolle leaf. -/
def K4 : Prop := ∀ (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ], OMinimal L →
  ∃ (L' : FirstOrder.Language.{0, 0}) (_ : L'.Structure ℝ), OMinimal L' ∧ RolleClosed L' ∧ ∀ (α : Type) [Finite α] (s : Set (α → ℝ)), Def L s → Def L' s

/-- The structure in which the page judges all models: o-minimal, with `e^x`, `Γ` and every Rolle leaf. -/
structure Good (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ] : Prop where
  om : OMinimal L
  exp : DefF L fun v : Fin 1 → ℝ => Real.exp (v 0)
  gamma : DefOn L {v : Fin 1 → ℝ | 0 < v 0} fun v => Real.Gamma (v 0)
  rolle : RolleClosed L

/-- There is one. -/
theorem numberOfPeaks_structure (k3 : K3) (k4 : K4) : ∃ (L : FirstOrder.Language.{0, 0}) (_ : L.Structure ℝ), Good L := by
  obtain ⟨L, hs, hL, he, hg, hg'⟩ := k3
  obtain ⟨L', hs', hL', hr, hsub⟩ := k4 L hL
  exact ⟨L', hs', hL', hsub _ _ he, ⟨hsub _ _ hg, hsub _ _ hg'⟩, hr⟩

variable {L : FirstOrder.Language.{0, 0}} [L.Structure ℝ]

/-- The space with one more coordinate, `none`: the projection to the old ones. -/
noncomputable def oldOnes (α : Type) [Fintype α] : (Option α → ℝ) →L[ℝ] (α → ℝ) := ContinuousLinearMap.pi fun i => ContinuousLinearMap.proj (some i)

lemma oldOnes_apply (w : Option α → ℝ) : oldOnes α w = w ∘ some := rfl

/-- **Lemma 2** of number_of_peaks.rst. Let `F` have on a connected open definable set `U` the partial derivatives `G_i`, with a continuous slope each (so `F` has two continuous derivatives). If the `G_i` are definable, so is `F`. -/
theorem numberOfPeaks_primitive (hL : Good L) {U : Set (α → ℝ)} (hU : IsOpen U) (hc : IsConnected U) (dU : Def L U) {F : (α → ℝ) → ℝ} {G : α → (α → ℝ) → ℝ}
    (hF : ∀ x ∈ U, HasFDerivAt F (∑ i, G i x • (ContinuousLinearMap.proj i : (α → ℝ) →L[ℝ] ℝ)) x) (cG : ∀ i, ContDiffOn ℝ 1 (G i) U) (dG : ∀ i, DefOn L U (G i)) : DefOn L U F := by
  classical
  set O : Set (Option α → ℝ) := {w | w ∘ some ∈ U} with hO
  set ω : Option α → (Option α → ℝ) → ℝ := fun o w => match o with
    | none => 1
    | some i => -G i (w ∘ some) with hω
  set Λ : Set (Option α → ℝ) := {w | w ∘ some ∈ U ∧ F (w ∘ some) = w none} with hΛ
  have cF : ContinuousOn F U := fun x hx => (hF x hx).continuousAt.continuousWithinAt
  have oO : IsOpen O := hU.preimage (oldOnes α).continuous
  have dO : Def L O := dU.preimage_comp some
  -- the function whose zeros are the graph
  set g : (Option α → ℝ) → ℝ := fun w => w none - F (w ∘ some) with hg
  have dg : ∀ w ∈ O, HasFDerivAt g ((ContinuousLinearMap.proj none : (Option α → ℝ) →L[ℝ] ℝ) - (∑ i, G i (w ∘ some) • (ContinuousLinearMap.proj i : (α → ℝ) →L[ℝ] ℝ)).comp (oldOnes α)) w := fun w hw => by
    have h1 : HasFDerivAt (fun w : Option α → ℝ => w none) (ContinuousLinearMap.proj none : (Option α → ℝ) →L[ℝ] ℝ) w := (ContinuousLinearMap.proj none : (Option α → ℝ) →L[ℝ] ℝ).hasFDerivAt
    have h2 : HasFDerivAt (fun w : Option α → ℝ => F (oldOnes α w)) _ w := (hF (oldOnes α w) hw).comp w (oldOnes α).hasFDerivAt
    exact h1.sub h2
  have form : ∀ w v : Option α → ℝ, ((ContinuousLinearMap.proj none : (Option α → ℝ) →L[ℝ] ℝ) - (∑ i, G i (w ∘ some) • (ContinuousLinearMap.proj i : (α → ℝ) →L[ℝ] ℝ)).comp (oldOnes α)) v = ∑ o, ω o w * v o := fun w v => by
    rw [Fintype.sum_option]
    simp [hω, oldOnes_apply, Finset.sum_neg_distrib, sub_eq_add_neg]
  have leaf : IsRolleLeaf O ω Λ := by
    refine ⟨fun w hw => hw.1, ?_, ?_, ?_, ?_⟩
    · -- the image of `U`
      have e : Λ = (fun x : α → ℝ => fun o : Option α => o.elim (F x) x) '' U := by
        ext w; constructor
        · rintro ⟨h1, h2⟩
          refine ⟨w ∘ some, h1, funext fun o => ?_⟩
          cases o with
          | none => exact h2
          | some i => rfl
        · rintro ⟨x, hx, rfl⟩; exact ⟨hx, rfl⟩
      rw [e]
      refine hc.image _ (continuousOn_pi.mpr fun o => ?_)
      cases o with
      | none => exact cF
      | some i => exact (continuous_apply i).continuousOn
    · -- closed in `O`, as `g` is continuous there
      have h1 : ContinuousOn g O := fun w hw => (dg w hw).continuousAt.continuousWithinAt
      obtain ⟨C, hC, e⟩ := (continuousOn_iff_isClosed.mp h1) {0} isClosed_singleton
      refine ⟨C, hC, ?_⟩
      ext w
      have e' : w ∈ g ⁻¹' {0} ∩ O ↔ w ∈ C ∩ O := by rw [e]
      constructor
      · rintro ⟨h1, h2⟩
        have h1 : w ∈ O := h1
        exact ⟨h1, (e'.mp ⟨by simp [hg, h2], h1⟩).1⟩
      · rintro ⟨h1, h2⟩
        have h3 : g w = 0 := (e'.mpr ⟨h2, h1⟩).1
        exact ⟨h1, by simp only [hg] at h3; linarith⟩
    · intro w hw
      refine ⟨O, oO.mem_nhds hw.1, g, fun y hy => ?_, fun y hy => ?_, fun y hy _ => ⟨⟨none, one_ne_zero⟩, 1, one_ne_zero, fun v => ?_⟩⟩
      · -- one continuous slope
        have h1 : ContDiffAt ℝ 1 (fun w : Option α → ℝ => w none) y := (ContinuousLinearMap.proj none : (Option α → ℝ) →L[ℝ] ℝ).contDiff.contDiffAt
        have h2 : ContDiffAt ℝ 1 F (y ∘ some) := by
          have hd : ContDiffOn ℝ 1 F U := by
            rw [show (1 : WithTop ℕ∞) = 0 + 1 from rfl, contDiffOn_succ_iff_fderiv_of_isOpen hU]
            refine ⟨fun x hx => (hF x hx).differentiableAt.differentiableWithinAt, by simp, ?_⟩
            rw [contDiffOn_zero]
            have h3 : ContinuousOn (fun x => ∑ i, G i x • (ContinuousLinearMap.proj i : (α → ℝ) →L[ℝ] ℝ)) U := continuousOn_finsetSum _ fun i _ => (cG i).continuousOn.smul continuousOn_const
            exact h3.congr fun x hx => (hF x hx).fderiv
          exact hd.contDiffAt (hU.mem_nhds hy)
        exact h1.sub (h2.comp y (oldOnes α).contDiff.contDiffAt)
      · constructor
        · intro h; simp [hg, h.2]
        · intro h; exact ⟨hy, by simp only [hg] at h; linarith⟩
      · rw [(dg y hy).fderiv, form, one_mul]
    · intro γ hγ hin h0 h1
      have hd : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt (fun t => g (γ t)) (∑ o, ω o (γ t) * deriv γ t o) t := fun t ht => by
        have h2 : HasDerivAt γ (deriv γ t) t := (hγ.differentiable (by simp) t).hasDerivAt
        have h3 := (dg (γ t) (hin t ht)).comp_hasDerivAt t h2
        rwa [form] at h3
      obtain ⟨t, ht, e⟩ := exists_hasDerivAt_eq_zero (f := fun t => g (γ t)) zero_lt_one (fun t ht => (hd t ht).continuousAt.continuousWithinAt) (by simp [hg, h0.2, h1.2]) fun t ht => hd t ⟨ht.1.le, ht.2.le⟩
      exact ⟨t, ⟨ht.1.le, ht.2.le⟩, e⟩
  have dω : ∀ o, DefOn L O (ω o) := fun o => by
    refine ⟨dO, ?_⟩
    cases o with
    | none => exact DefinableFun.ite dO (defF_const 1) (defF_const 0)
    | some i =>
      have h1 := defF_comp (dG i).2 (F := fun i (w : Option α → ℝ) => w (some i)) fun i => defF_var _
      have h2 := defF_mul hL.om (defF_const (-1)) h1
      refine (congrArg (DefF L) (funext fun w => ?_)).mp h2
      by_cases h : w ∘ some ∈ U
      · have h' : (fun i => w (some i)) ∈ U := h
        have h'' : w ∈ O := h
        simp only [h', h'', ite_true, hω]; rw [neg_one_mul]; rfl
      · have h' : (fun i => w (some i)) ∉ U := h
        have h'' : w ∉ O := h
        simp only [h', h'', ite_false, mul_zero]
  have cω : ∀ o, ContDiffOn ℝ 1 (ω o) O := fun o => by
    cases o with
    | none => exact contDiffOn_const
    | some i => exact ((cG i).comp (oldOnes α).contDiff.contDiffOn fun w hw => hw).neg
  have dΛ := hL.rolle (Option α) O ω Λ oO dω cω dO leaf
  refine ⟨dU, defF_of_graph ?_⟩
  have h2 : Def L {w : Option α → ℝ | w ∈ Λ ∨ (¬ w ∈ O ∧ w none = 0)} := def_or dΛ (def_and (def_not dO) (def_eq (defF_var _) (defF_const _)))
  refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h2
  change (w ∈ Λ ∨ (¬ w ∈ O ∧ w none = 0)) ↔ (if w ∘ some ∈ U then F (w ∘ some) else 0) = w none
  by_cases h : w ∘ some ∈ U
  · have h' : w ∈ O := h
    simp only [h, h', ite_true, not_true, false_and, or_false]
    exact ⟨fun h => h.2, fun e => ⟨h, e⟩⟩
  · have h' : w ∉ O := h
    simp only [h, h', ite_false, not_false_eq_true, true_and]
    constructor
    · rintro (h3 | h3)
      · exact absurd h3.1 h
      · exact h3.symm
    · intro e; exact Or.inr e.symm

end Surpyval.NumberOfPeaksPrimitive

#print axioms Surpyval.NumberOfPeaksPrimitive.numberOfPeaks_structure
#print axioms Surpyval.NumberOfPeaksPrimitive.numberOfPeaks_primitive
