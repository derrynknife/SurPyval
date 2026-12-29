import SurpyvalProofs.FrailtyInvGaussAll

/-!
# Shared frailty: the second pair for the inverse Gaussian

The text after the Corollary of Theorem 9 of `docs/proofs/frailty.rst`: with `μ = ν ^ 2` the best log-likelihood of the
inverse Gaussian is `G √μ`, which is concave, plus a convex function.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyCeiling Surpyval.FrailtyLevels
  Surpyval.FrailtyInvGaussAll

namespace Surpyval.FrailtyHalf

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Data κ ι γ F)

/-- The braces of the second pair, in `μ = ν ^ 2`. -/
noncomputable def halfP (φ : κ → ℝ) (μ : ℝ) : ℝ :=
  d.failures φ + ∑ g, log (halfMass (d.count g) (d.hazard φ g) μ)

/-- A group has a hazard above 0, or neither a hazard nor a failure. -/
lemma hazard_or (φ : κ → ℝ) (g : γ) : 0 < d.hazard φ g ∨ d.hazard φ g = 0 ∧ d.count g = 0 := by
  by_cases hg : ∃ m, d.group m = g
  · obtain ⟨m, rfl⟩ := hg; exact .inl (hazard_pos_of_atom d φ m)
  · push Not at hg
    refine .inr ⟨?_, ?_⟩
    · unfold Data.hazard; rw [Finset.filter_eq_empty_iff.mpr fun m _ => hg m, Finset.sum_empty]
    · unfold Data.count; rw [Finset.filter_eq_empty_iff.mpr fun f _ => hg _, Finset.card_empty]

lemma half_facts (φ : κ → ℝ) (g : γ) {μ : ℝ} (hμ : 0 ≤ μ) :
    IntegrableOn (fun y => y ^ d.count g * exp (-(y * d.hazard φ g)) * halfDensity y * exp (-(μ * (y / 2)))) (Ioi 0) ∧
      0 < halfMass (d.count g) (d.hazard φ g) μ := by
  have F0 := farLaw_isFrailty (sqrt_nonneg μ)
  have sq := sq_sqrt hμ
  have both : Integrable (fun u => u ^ d.count g * exp (-(u * d.hazard φ g))) (farLaw √μ) ∧
      0 < mass (farLaw √μ) (d.count g) (d.hazard φ g) := by
    rcases hazard_or d φ g with h | ⟨h, h'⟩
    · exact ⟨F0.integrable _ h, F0.mass_pos _ h⟩
    · rw [h, h']; exact ⟨F0.integrable_zero le_rfl, F0.mass_zero_pos le_rfl⟩
  constructor
  · have i := ((integrable_far _ _).mp both.1).const_mul (exp √μ)⁻¹
    refine i.congr ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
    have hy : 0 < y := hy
    unfold farDensity
    rw [ite_eq_left hy, sq]; field_simp
  · have p := both.2
    rw [mass_far, sq] at p
    exact (mul_pos_iff_of_pos_left (exp_pos _)).mp p

/-- The braces are convex in `μ`, from `μ = 0` on. -/
theorem halfP_convex (φ : κ → ℝ) : ConvexOn ℝ (Ici 0) (halfP d φ) := by
  refine convexOn_sum_add _ (convex_Ici 0) _ fun g _ => ?_
  refine convexOn_log_integral (m := volume.restrict (Ioi 0))
    (G := fun y => y ^ d.count g * exp (-(y * d.hazard φ g)) * halfDensity y) (q := fun y => y / 2) (convex_Ici 0) ?_
    (fun μ hμ => (half_facts d φ g hμ).1) fun μ hμ => (half_facts d φ g hμ).2
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
  have := halfDensity_pos hy
  have hy : 0 < y := hy
  simp only [Pi.zero_apply]; positivity

variable {d} {e : κ → ℝ}

/-- **The second pair** for the inverse Gaussian of `frailty.rst`: with the levels moved by `log ν`, the log-likelihood
at `θ = 1 / ν` is `G √μ` plus the braces, at `μ = ν ^ 2`. -/
theorem half_split (he : IsLevel d e) (φ : κ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    d.logLik φ (invGaussLaw (1 / ν)) = Fintype.card γ * √(ν ^ 2) + halfP d (φ + log ν • e) (ν ^ 2) := by
  rw [logLik_far he φ hν, sqrt_sq hν.le, halfP, Data.logLik]
  have one (g : γ) : psi (farLaw ν) (d.count g) (d.hazard (φ + log ν • e) g) =
      ν + log (halfMass (d.count g) (d.hazard (φ + log ν • e) g) (ν ^ 2)) := by
    rw [psi, mass_far, log_mul (exp_pos _).ne' (half_facts d _ g (sq_nonneg ν)).2.ne', log_exp]
  simp only [one, Finset.sum_add_distrib]
  simp; ring

lemma root_concave (G : ℝ) (hG : 0 ≤ G) : ConcaveOn ℝ (Ici 0) fun μ => G * √μ := by
  have := strictConcaveOn_sqrt.concaveOn.smul hG
  exact this

/-- **The Corollary for the second pair**: with ceilings `P₁`, `P₂` on the braces at `μ₁ ≥ 0` (0 allowed) and `μ₂`, every
log-likelihood of the inverse Gaussian at a `ν > 0` with `ν ^ 2` between is at most the higher of the two numbers. -/
theorem half_ceiling (he : IsLevel d e) {μ₀ μ₁ μ₂ P₁ P₂ : ℝ} (h₀ : 0 < μ₀) (h₁ : 0 ≤ μ₁)
    (b₁ : ∀ φ ∈ d.range, halfP d φ μ₁ ≤ P₁) (b₂ : ∀ φ ∈ d.range, halfP d φ μ₂ ≤ P₂) {ν : ℝ} (hν : 0 < ν)
    (hμ : ν ^ 2 ∈ Icc μ₁ μ₂) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    d.logLik φ (invGaussLaw (1 / ν)) ≤
      max (P₁ + Fintype.card γ * √μ₀ + Fintype.card γ * (1 / (2 * √μ₀)) * (μ₁ - μ₀))
        (P₂ + Fintype.card γ * √μ₀ + Fintype.card γ * (1 / (2 * √μ₀)) * (μ₂ - μ₀)) := by
  rw [half_split he φ hν]
  exact frailty_corollary (root_concave _ (Nat.cast_nonneg _))
    ((halfP_convex d _).subset (fun x hx => h₁.trans hx.1) (convex_Icc _ _)) (show μ₀ ∈ Ici 0 from h₀.le)
    (fun x hx => h₁.trans hx.1) ((hasDerivAt_sqrt h₀.ne').const_mul _) (b₁ _ (he.range hφ _)) (b₂ _ (he.range hφ _)) hμ

#print axioms halfP_convex
#print axioms half_split
#print axioms half_ceiling

end Surpyval.FrailtyHalf
