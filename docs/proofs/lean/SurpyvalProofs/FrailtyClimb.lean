import SurpyvalProofs.FrailtyConcave
import SurpyvalProofs.FrailtyInvGaussBest
import SurpyvalProofs.FrailtyLognormal
import SurpyvalProofs.FrailtyDerivative
import SurpyvalProofs.FirstPageClimb

/-!
# Shared frailty: a climb at one variance arrives

Theorem 8 of `docs/proofs/frailty.rst`. The climb is that of the page "Proofs That a Fit Has a Solution"
(`FirstPageClimb.IsClimb`).
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyTails Surpyval.FrailtyExists
  Surpyval.FrailtyDerivative Surpyval.FrailtyConcave Surpyval.FirstPageClimb

namespace Surpyval.FrailtyClimb

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Data κ ι γ F)

/-- What a group adds is smooth in its hazard. -/
lemma mass_smooth {μ : Measure ℝ} (hμ : IsFrailty μ) (n : ℕ) : ∀ D, ContDiffOn ℝ n (mass μ D) (Ioi 0) := by
  induction n with
  | zero =>
    intro D
    exact contDiffOn_zero.mpr fun H hH => (mass_hasDerivAt hμ D hH).continuousAt.continuousWithinAt
  | succ n ih =>
    intro D
    have h1 : ((n + 1 : ℕ) : WithTop ℕ∞) = (n : WithTop ℕ∞) + 1 := by norm_cast
    rw [h1, contDiffOn_succ_iff_deriv_of_isOpen isOpen_Ioi]
    refine ⟨fun H hH => (mass_hasDerivAt hμ D hH).differentiableAt.differentiableWithinAt, by simp, ?_⟩
    exact ((ih (D + 1)).neg).congr fun H hH => (mass_hasDerivAt hμ D hH).deriv

/-- The log-likelihood in the coordinates of a Euclidean space, in which the climb has its matrices. -/
noncomputable def onSpace (μ : Measure ℝ) (x : EuclideanSpace ℝ κ) : ℝ := d.logLik x.ofLp μ

/-- The parameters there. -/
def space : Set (EuclideanSpace ℝ κ) := {x | x.ofLp ∈ d.range}

lemma space_isOpen : IsOpen (space d) := (range_isOpen d).preimage (PiLp.continuous_ofLp 2 _)

lemma onSpace_smooth {μ : Measure ℝ} (hμ : IsFrailty μ) : ContDiffOn ℝ 2 (onSpace d μ) (space d) := by
  have dot (a : κ → ℝ) : ContDiff ℝ 2 fun x : EuclideanSpace ℝ κ => a ⬝ᵥ x.ofLp := by
    unfold dotProduct; fun_prop
  unfold onSpace Data.logLik Data.failures
  refine ContDiffOn.add (ContDiffOn.sum fun f _ => (dot _).contDiffOn.add ?_) (ContDiffOn.sum fun g _ => ?_)
  · unfold Data.logShape
    cases h : d.shape f with
    | none => exact contDiffOn_const
    | some k =>
      simp only [Option.elim_some]
      exact ContDiffOn.log (by fun_prop) fun x hx => (hx k ⟨f, h⟩).ne'
  · by_cases hg : ∃ m, d.group m = g
    · obtain ⟨m, rfl⟩ := hg
      have hH : ContDiff ℝ 2 fun x : EuclideanSpace ℝ κ => d.hazard x.ofLp (d.group m) := by
        unfold Data.hazard Data.atom
        exact ContDiff.sum fun m _ => ((dot _).add contDiff_const).exp
      unfold psi
      refine ContDiffOn.log ?_ fun x _ => (hμ.mass_pos _ (hazard_pos_of_atom d _ m)).ne'
      exact (mass_smooth hμ 2 _).comp hH.contDiffOn fun x _ => hazard_pos_of_atom d _ m
    · push Not at hg
      have h0 (φ) : d.hazard φ g = 0 := by
        unfold Data.hazard; rw [Finset.filter_eq_empty_iff.mpr fun m _ => hg m, Finset.sum_empty]
      simp only [h0]; exact contDiffOn_const

/-- Theorem 8 for any law of the frailty with the bounds of Lemma 1, at which the log-likelihood is strictly
concave. -/
theorem climb_at_law (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {μ : Measure ℝ} (hμ : IsFrailty μ) {C c : ℝ}
    (hc : 0 < c) (ht : Tails μ (Fintype.card F) C c) (hstrict : StrictConcaveOn ℝ d.range fun φ => d.logLik φ μ)
    {lo hi : ℝ} (hlo : 0 < lo) {P : ℕ → EuclideanSpace ℝ κ →ₗ[ℝ] EuclideanSpace ℝ κ} {x : ℕ → EuclideanSpace ℝ κ}
    (hx : IsClimb (space d) (onSpace d μ) lo hi P x) (h0 : x 0 ∈ space d) :
    ∃ φ ∈ d.range, (∀ φ' ∈ d.range, φ' ≠ φ → d.logLik φ' μ < d.logLik φ μ) ∧
      Tendsto (fun k => (x k).ofLp) atTop (𝓝 φ) := by
  classical
  -- the best answer, and that it is the only place with the slope 0
  obtain ⟨φ, hφ, t, -, hbest⟩ := frailty_exists_best (law := fun _ : ℝ => μ) d hs hn (K := {0}) isCompact_singleton
    (singleton_nonempty _) (fun _ _ => hμ) hc (fun _ _ => ht) (fun _ _ _ => continuousOn_const)
  have hb : ∀ φ' ∈ d.range, d.logLik φ' μ ≤ d.logLik φ μ := fun φ' h => hbest φ' h 0 rfl
  obtain ⟨u1, -, u3⟩ := frailty_one_best d hstrict hφ hb
  -- the points as good as the start
  obtain ⟨R, δ, hδ, hR⟩ := good_bounded d hs hn (C := C) hc (-onSpace d μ (x 0))
  have hK : IsCompact {y ∈ space d | onSpace d μ (x 0) ≤ onSpace d μ y} := by
    set Q : Set (EuclideanSpace ℝ κ) := {y | ‖y.ofLp‖ ≤ R ∧ ∀ k, d.IsShape k → δ ≤ y.ofLp k} with hQ
    have cQ : IsCompact Q := by
      have h1 : IsCompact {φ : κ → ℝ | ‖φ‖ ≤ R ∧ ∀ k, d.IsShape k → δ ≤ φ k} := by
        have : {φ : κ → ℝ | ‖φ‖ ≤ R ∧ ∀ k, d.IsShape k → δ ≤ φ k} =
            Metric.closedBall 0 R ∩ ⋂ k ∈ {k | d.IsShape k}, {φ | δ ≤ φ k} := by ext φ; simp
        rw [this]
        exact (isCompact_closedBall _ _).inter_right
          (isClosed_biInter fun k _ => isClosed_le continuous_const (continuous_apply k))
      have := h1.image (PiLp.continuous_toLp 2 fun _ : κ => ℝ)
      convert this using 1
      ext y
      simp only [hQ, mem_ofPred_eq, mem_image]
      exact ⟨fun h => ⟨y.ofLp, h, rfl⟩, fun ⟨φ, h, e⟩ => by rw [← e]; exact h⟩
    have Qs : Q ⊆ space d := fun y hy k hk => hδ.trans_le (hy.2 k hk)
    have e : {y ∈ space d | onSpace d μ (x 0) ≤ onSpace d μ y} = Q ∩ onSpace d μ ⁻¹' Ici (onSpace d μ (x 0)) := by
      ext y
      constructor
      · rintro ⟨h1, h2⟩
        exact ⟨hR y.ofLp h1 μ hμ ht (by rw [neg_neg]; exact h2), h2⟩
      · rintro ⟨h1, h2⟩; exact ⟨Qs h1, h2⟩
    rw [e]
    exact cQ.of_isClosed_subset (((onSpace_smooth d hμ).continuousOn.mono Qs).preimage_isClosed_of_isClosed
      cQ.isClosed isClosed_Ici) inter_subset_left
  have one : ∀ y ∈ space d, fderiv ℝ (onSpace d μ) y = 0 → y = WithLp.toLp 2 φ := by
    intro y hy hz
    have h1 : DifferentiableAt ℝ (onSpace d μ) y :=
      ((onSpace_smooth d hμ).differentiableOn (by norm_num)).differentiableAt ((space_isOpen d).mem_nhds hy)
    have h2 : HasFDerivAt (fun φ => d.logLik φ μ) (0 : (κ → ℝ) →L[ℝ] ℝ) y.ofLp := by
      have h3 := h1.hasFDerivAt
      rw [hz] at h3
      have h4 := h3.comp y.ofLp (f := fun φ : κ → ℝ => WithLp.toLp 2 φ)
        (PiLp.continuousLinearEquiv 2 ℝ fun _ : κ => ℝ).symm.hasFDerivAt
      rw [ContinuousLinearMap.zero_comp] at h4
      exact h4
    have := u3 y.ofLp hy h2
    rw [← this]
  have lim := climb_converges (space_isOpen d) (onSpace_smooth d hμ) hlo hx h0 hK one
  refine ⟨φ, hφ, fun φ' h' hne => lt_of_le_of_ne (hb φ' h') fun e => hne (u1 φ' h' fun φ'' h'' => ?_), ?_⟩
  · have : d.logLik φ' μ = d.logLik φ μ := e
    simp only [this]; exact hb φ'' h''
  · exact ((PiLp.continuous_ofLp 2 fun _ : κ => ℝ).tendsto _).comp lim

/-- **Theorem 8** of `frailty.rst`. Hold the variance `θ ≥ 0`. Where no direction separates, a climb converges to the
best parameters from any start: the gamma. -/
theorem gamma_climb (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {θ : ℝ} (hθ : 0 ≤ θ) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → EuclideanSpace ℝ κ →ₗ[ℝ] EuclideanSpace ℝ κ} {x : ℕ → EuclideanSpace ℝ κ}
    (hx : IsClimb (space d) (onSpace d (gammaLaw θ)) lo hi P x) (h0 : x 0 ∈ space d) :
    ∃ φ ∈ d.range, (∀ φ' ∈ d.range, φ' ≠ φ → d.logLik φ' (gammaLaw θ) < d.logLik φ (gammaLaw θ)) ∧
      Tendsto (fun k => (x k).ofLp) atTop (𝓝 φ) := by
  obtain ⟨C, c, hc, h⟩ := FrailtyGamma.gamma_tails θ (Fintype.card F)
  exact climb_at_law d hs hn (gammaLaw_isFrailty hθ) hc (h θ ⟨hθ, le_rfl⟩) (gamma_strict d hs hθ) hlo hx h0

/-- **Theorem 8**, the lognormal. -/
theorem lognormal_climb (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {θ : ℝ} (hθ : 0 ≤ θ) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → EuclideanSpace ℝ κ →ₗ[ℝ] EuclideanSpace ℝ κ} {x : ℕ → EuclideanSpace ℝ κ}
    (hx : IsClimb (space d) (onSpace d (lognormalLaw θ)) lo hi P x) (h0 : x 0 ∈ space d) :
    ∃ φ ∈ d.range, (∀ φ' ∈ d.range, φ' ≠ φ → d.logLik φ' (lognormalLaw θ) < d.logLik φ (lognormalLaw θ)) ∧
      Tendsto (fun k => (x k).ofLp) atTop (𝓝 φ) := by
  obtain ⟨C, c, hc, h⟩ := FrailtyLognormal.lognormal_tails θ (Fintype.card F)
  exact climb_at_law d hs hn (lognormalLaw_isFrailty θ) hc (h θ ⟨hθ, le_rfl⟩) (lognormal_strict d hs hθ) hlo hx h0

/-- **Theorem 8**, the inverse Gaussian. -/
theorem invGauss_climb (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {θ : ℝ} (hθ : 0 ≤ θ) {lo hi : ℝ} (hlo : 0 < lo)
    {P : ℕ → EuclideanSpace ℝ κ →ₗ[ℝ] EuclideanSpace ℝ κ} {x : ℕ → EuclideanSpace ℝ κ}
    (hx : IsClimb (space d) (onSpace d (invGaussLaw θ)) lo hi P x) (h0 : x 0 ∈ space d) :
    ∃ φ ∈ d.range, (∀ φ' ∈ d.range, φ' ≠ φ → d.logLik φ' (invGaussLaw θ) < d.logLik φ (invGaussLaw θ)) ∧
      Tendsto (fun k => (x k).ofLp) atTop (𝓝 φ) := by
  obtain ⟨C, c, hc, h⟩ := FrailtyInvGaussBest.invGauss_tails θ (Fintype.card F)
  exact climb_at_law d hs hn (FrailtyInvGauss.invGaussLaw_isFrailty hθ) hc (h θ ⟨hθ, le_rfl⟩) (invGauss_strict d hs hθ)
    hlo hx h0

#print axioms gamma_climb
#print axioms lognormal_climb
#print axioms invGauss_climb

end Surpyval.FrailtyClimb
