import SurpyvalProofs.RegressionsClimb

/-!
# A climb over two parameters

* `smooth_of_partials`: a function of two numbers with continuous slopes in each is once continuously differentiable.
* `climb_reaches`: Theorem 4 of the page "Proofs That a Fit Has a Solution" for two parameters: a function that is once continuously differentiable on an open set, the places as good as the start a closed and bounded set, and one place among them flat: a climb goes there.
-/

open Set Filter Topology Matrix

namespace Surpyval.GeneralClimb

open RegressionsClimb

lemma one_iff {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {f : E → ℝ} {U : Set E} (oU : IsOpen U) : ContDiffOn ℝ 1 f U ↔ DifferentiableOn ℝ f U ∧ ContinuousOn (fderiv ℝ f) U := by
  rw [← zero_add 1, contDiffOn_succ_iff_fderiv_of_isOpen oU]; simp

lemma smooth_of_partials {f f₁ f₂ : ℝ × ℝ → ℝ} {U : Set (ℝ × ℝ)} (oU : IsOpen U) (d₁ : ∀ p ∈ U, HasDerivAt (fun x => f (x, p.2)) (f₁ p) p.1) (d₂ : ∀ p ∈ U, HasDerivAt (fun y => f (p.1, y)) (f₂ p) p.2) (c₁ : ContinuousOn f₁ U) (c₂ : ContinuousOn f₂ U) :
    ContDiffOn ℝ 1 f U := by
  have e1 : ContinuousOn (fun p => f₁ p • ContinuousLinearMap.id ℝ ℝ) U := c₁.smul continuousOn_const
  have e2 : ContinuousOn (fun p => f₂ p • ContinuousLinearMap.id ℝ ℝ) U := c₂.smul continuousOn_const
  have d : ∀ p ∈ U, HasFDerivAt f (f₁ p • ContinuousLinearMap.fst ℝ ℝ ℝ + f₂ p • ContinuousLinearMap.snd ℝ ℝ ℝ) p := fun p hp => by
    have n := oU.mem_nhds hp
    have := hasStrictFDerivAt_uncurry_coprod (𝕜 := ℝ) (u := p) (f := fun x y => f (x, y)) (f₁ := fun x y => f₁ (x, y) • ContinuousLinearMap.id ℝ ℝ) (f₂ := fun x y => f₂ (x, y) • ContinuousLinearMap.id ℝ ℝ)
      (by filter_upwards [n] with v hv using (d₁ v hv).hasFDerivAt.congr_fderiv (by ext; simp [Function.HasUncurry.uncurry])) (by filter_upwards [n] with v hv using (d₂ v hv).hasFDerivAt.congr_fderiv (by ext; simp [Function.HasUncurry.uncurry])) (e1.continuousAt n) (e2.continuousAt n)
    exact this.hasFDerivAt.congr_fderiv (by ext <;> simp [Function.HasUncurry.uncurry])
  have cA : ContinuousOn (fun p => f₁ p • ContinuousLinearMap.fst ℝ ℝ ℝ + f₂ p • ContinuousLinearMap.snd ℝ ℝ ℝ) U := (c₁.smul continuousOn_const).add (c₂.smul continuousOn_const)
  exact (one_iff oU).2 ⟨fun p hp => (d p hp).differentiableAt.differentiableWithinAt, cA.congr fun p hp => (d p hp).fderiv⟩

/-- Two numbers as a function on `Fin 2`. -/
def pair (p : ℝ × ℝ) : Fin 2 → ℝ := ![p.1, p.2]

/-- **Theorem 4** of the page "Proofs That a Fit Has a Solution", for two parameters. The log-likelihood `f` has a continuous slope `g` on the open set `U`, and a climb with it goes to `b`, if the places as good as the start are a closed and bounded set, and `b` is the one place among them where the slope is 0. -/
theorem climb_reaches {f : ℝ × ℝ → ℝ} {U : Set (ℝ × ℝ)} (oU : IsOpen U) (sm : ContDiffOn ℝ 1 f U) : ∃ g : (Fin 2 → ℝ) → Fin 2 → ℝ, (∀ x : Fin 2 → ℝ, (x 0, x 1) ∈ U → HasFDerivAt (fun x : Fin 2 → ℝ => f (x 0, x 1)) (dotMap (g x)) x) ∧
    ∀ {lo hi : ℝ}, 0 < lo → ∀ {x : ℕ → Fin 2 → ℝ}, IsClimb (fun x => f (x 0, x 1)) g {x | (x 0, x 1) ∈ U} lo hi x → (x 0 0, x 0 1) ∈ U → IsCompact {p | p ∈ U ∧ f (x 0 0, x 0 1) ≤ f p} →
      ∀ {b : ℝ × ℝ}, (∀ p ∈ U, f (x 0 0, x 0 1) ≤ f p → HasFDerivAt f (0 : ℝ × ℝ →L[ℝ] ℝ) p → p = b) → Tendsto x atTop (𝓝 (pair b)) := by
  set π : (Fin 2 → ℝ) →L[ℝ] ℝ × ℝ := (ContinuousLinearMap.proj 0).prod (ContinuousLinearMap.proj 1) with hπ
  have eπ : ∀ x : Fin 2 → ℝ, π x = (x 0, x 1) := fun x => rfl
  have back : ∀ x : Fin 2 → ℝ, pair (x 0, x 1) = x := fun x => by funext i; fin_cases i <;> rfl
  have cpair : Continuous pair := by
    refine continuous_pi fun i => ?_
    fin_cases i
    · exact continuous_fst
    · exact continuous_snd
  set V : Set (Fin 2 → ℝ) := {x | (x 0, x 1) ∈ U} with hV
  have oV : IsOpen V := oU.preimage π.continuous
  have smF : ContDiffOn ℝ 1 (fun x : Fin 2 → ℝ => f (x 0, x 1)) V := sm.comp π.contDiff.contDiffOn fun x hx => hx
  obtain ⟨dF, cF⟩ := (one_iff oV).1 smF
  obtain ⟨df, -⟩ := (one_iff oU).1 sm
  refine ⟨fun x j => fderiv ℝ (fun x : Fin 2 → ℝ => f (x 0, x 1)) x (Pi.single j 1), fun x hx => ?_, ?_⟩
  · rw [← dot_of_units]; exact (dF.differentiableAt (oV.mem_nhds hx)).hasFDerivAt
  · intro lo hi hlo x hc h0 hK b hb
    refine regression_climb_converges oV (fun x hx => ?_) ?_ hlo h0 ?_ (fun θ hθ hle hz => ?_) hc
    · rw [← dot_of_units]; exact (dF.differentiableAt (oV.mem_nhds hx)).hasFDerivAt
    · exact continuousOn_pi.2 fun j => cF.clm_apply continuousOn_const
    · have : {θ : Fin 2 → ℝ | θ ∈ V ∧ f (x 0 0, x 0 1) ≤ f (θ 0, θ 1)} = pair '' {p | p ∈ U ∧ f (x 0 0, x 0 1) ≤ f p} := by
        ext θ; constructor
        · intro h; exact ⟨(θ 0, θ 1), h, back θ⟩
        · rintro ⟨p, hp, rfl⟩; exact hp
      rw [this]; exact hK.image cpair
    · have z : fderiv ℝ (fun x : Fin 2 → ℝ => f (x 0, x 1)) θ = 0 := by
        rw [dot_of_units (A := fderiv ℝ (fun x : Fin 2 → ℝ => f (x 0, x 1)) θ), hz]; ext v; simp
      have dp := (df.differentiableAt (oU.mem_nhds hθ)).hasFDerivAt
      have ch := (HasFDerivAt.comp θ (f := fun x : Fin 2 → ℝ => (x 0, x 1)) dp π.hasFDerivAt).fderiv
      have ch' : fderiv ℝ (fun x : Fin 2 → ℝ => f (x 0, x 1)) θ = (fderiv ℝ f (θ 0, θ 1)).comp π := ch
      rw [z] at ch'
      have zero : fderiv ℝ f (θ 0, θ 1) = 0 := by
        refine ContinuousLinearMap.ext fun p => ?_
        have := congrArg (fun A : (Fin 2 → ℝ) →L[ℝ] ℝ => A (pair p)) ch'
        simpa [eπ, pair] using this.symm
      rw [zero] at dp
      have := hb _ hθ hle dp
      rw [← back θ, this]

end Surpyval.GeneralClimb

#print axioms Surpyval.GeneralClimb.climb_reaches
