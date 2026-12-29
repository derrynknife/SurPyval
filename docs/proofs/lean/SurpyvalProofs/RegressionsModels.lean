import SurpyvalProofs.RegressionsClimbs
import SurpyvalProofs.LogisticSolvedOdds

/-!
# The models of Part 1, in SurPyval's own parameters

Part 1 of `docs/proofs/regressions.rst`: `WeibullAFT`, `WeibullPH`, `GumbelPH`, `PH(DiscreteWeibull)`, `LogNormalAFT`, `AFT(LogLogistic)`, `PO(LogLogistic)` and `LogisticPO`. Each is tied (`Tied`) to the likelihood `lik` of a line, with the parameters one-to-one and smooth both ways, so that its Theorems 1 to 4 are
`Tied.model_best_iff`, `model_one_best`, `model_best_iff_looked` and `model_climb`. `ExponentialPH`, `ExponentialAFT`, `PH(Rayleigh)`, `AFT(Rayleigh)` and `PH(Geometric)` are the same with `b` known.

The parameters are a list `η`: the two of the baseline, in the package's order, and then the coefficients.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsModels

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsBest Surpyval.RegressionsLooked Surpyval.RegressionsClimb Surpyval.RegressionsClimbs Surpyval.LogisticSolvedOdds

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-! ## The likelihood of a model -/

/-- The log-likelihood of a regression: `S z x` is the chance of a unit with the covariates `z` to live longer than `x`, and `f z x` the density. -/
noncomputable def modelLik (D : ι → SeenRow p) (S f : (Fin p → ℝ) → ℝ → ℝ) : ℝ := ∑ i, (D i).n * log (seenChance (fun x => 1 - S (D i).z x) (f (D i).z) (D i).seen)

/-- Proportional hazards: the hazard `f0 / S0` and its integral `-log S0` of the baseline are multiplied by `exp (g'z)`, and the density is the hazard times the chance to live longer. -/
noncomputable def phS (S0 : ℝ → ℝ) (g z : Fin p → ℝ) (x : ℝ) : ℝ := exp (-(exp (g ⬝ᵥ z) * -log (S0 x)))
noncomputable def phf (S0 f0 : ℝ → ℝ) (g z : Fin p → ℝ) (x : ℝ) : ℝ := exp (g ⬝ᵥ z) * (f0 x / S0 x) * phS S0 g z x

/-- Accelerated failure time: the age is multiplied by `exp (g'z)`. -/
noncomputable def aftS (S0 : ℝ → ℝ) (g z : Fin p → ℝ) (x : ℝ) : ℝ := S0 (exp (g ⬝ᵥ z) * x)
noncomputable def aftf (f0 : ℝ → ℝ) (g z : Fin p → ℝ) (x : ℝ) : ℝ := exp (g ⬝ᵥ z) * f0 (exp (g ⬝ᵥ z) * x)

/-- Proportional odds: the odds to live longer are multiplied by `exp (g'z)`. -/
noncomputable def poS (S0 : ℝ → ℝ) (g z : Fin p → ℝ) (x : ℝ) : ℝ := oddsSurv (exp (g ⬝ᵥ z)) (S0 x)
noncomputable def pof (S0 f0 : ℝ → ℝ) (g z : Fin p → ℝ) (x : ℝ) : ℝ := oddsHaz (exp (g ⬝ᵥ z)) (S0 x) (f0 x) * oddsSurv (exp (g ⬝ᵥ z)) (S0 x)

/-! ## A model tied to a line -/

/-- The coefficients in a list of parameters. -/
def coefs (η : Fin (p + 2) → ℝ) : Fin p → ℝ := fun j => η j.succ.succ

/-- `M` is the log-likelihood of a model in its own parameters, which range over the open set `V`. `ψ` takes them to `(b, a, γ)`, one-to-one and smooth both ways, and `M` is `lik` of the rows `D` there, less a constant. -/
structure Tied (L : Law) (D : ι → SeenRow p) (M : (Fin (p + 2) → ℝ) → ℝ) where
  V : Set (Fin (p + 2) → ℝ)
  isOpen : IsOpen V
  ψ : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ
  χ : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ
  into : ∀ η ∈ V, 0 < ψ η 0 ∧ χ (ψ η) = η
  back : ∀ θ : Fin (p + 2) → ℝ, 0 < θ 0 → χ θ ∈ V ∧ ψ (χ θ) = θ
  smooth : ContDiffOn ℝ 1 ψ V
  smooth' : ContDiffOn ℝ 1 χ {θ | 0 < θ 0}
  const : ℝ
  eq : ∀ η ∈ V, M η = lik L D (ψ η) - const

namespace Tied

variable {L : Law} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (T : Tied L D M)
include T

/-- `η` is a best answer of the model. -/
def IsBest (η : Fin (p + 2) → ℝ) : Prop := η ∈ T.V ∧ ∀ η' ∈ T.V, M η' ≤ M η

lemma best_iff {η : Fin (p + 2) → ℝ} (h : η ∈ T.V) : T.IsBest η ↔ IsLineBest L D (T.ψ η) := by
  constructor
  · rintro ⟨-, hb⟩
    refine ⟨(T.into η h).1, fun θ hθ => ?_⟩
    have := hb _ (T.back θ hθ).1
    rw [T.eq _ (T.back θ hθ).1, T.eq _ h, (T.back θ hθ).2] at this; linarith
  · rintro ⟨-, hb⟩
    refine ⟨h, fun η' h' => ?_⟩
    rw [T.eq _ h', T.eq _ h]; linarith [hb _ (T.into η' h').1]

lemma exists_iff : (∃ η, T.IsBest η) ↔ ∃ θ, IsLineBest L D θ := by
  constructor
  · rintro ⟨η, h⟩; exact ⟨_, (T.best_iff h.1).1 h⟩
  · rintro ⟨θ, h⟩; exact ⟨T.χ θ, (T.best_iff (T.back θ h.1).1).2 (by rwa [(T.back θ h.1).2])⟩

lemma one_iff : (∃! η, T.IsBest η) ↔ ∃! θ, IsLineBest L D θ := by
  constructor
  · rintro ⟨η, h, hu⟩
    refine ⟨_, (T.best_iff h.1).1 h, fun θ hθ => ?_⟩
    have := hu (T.χ θ) ((T.best_iff (T.back θ hθ.1).1).2 (by rwa [(T.back θ hθ.1).2]))
    rw [← this, (T.back θ hθ.1).2]
  · rintro ⟨θ, h, hu⟩
    refine ⟨T.χ θ, (T.best_iff (T.back θ h.1).1).2 (by rwa [(T.back θ h.1).2]), fun η hη => ?_⟩
    rw [← hu _ ((T.best_iff hη.1).1 hη), (T.into η hη.1).2]

/-- **Theorem 1** of regressions.rst for the model: with an exact failure or a range with two finite ends, and (R), there is a best answer exactly if there is no way out. -/
theorem model_best_iff (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) (hR : Ranked D) : (∃ η, T.IsBest η) ↔ ¬ ∃ h, WayOut D h := T.exists_iff.trans (line_best_iff hD hE hR)

/-- **Theorem 2** for the model: with no way out there is one best answer at most. -/
theorem model_one_best (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {η η' : Fin (p + 2) → ℝ} (h : T.IsBest η) (h' : T.IsBest η') : η = η' := by
  have := line_one_best hD hno ((T.best_iff h.1).1 h) ((T.best_iff h'.1).1 h')
  rw [← (T.into η h.1).2, this, (T.into η' h'.1).2]

/-- **Theorem 2** for the model: and no other place where the slope is 0. -/
theorem model_flat_best (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {η : Fin (p + 2) → ℝ} (h : η ∈ T.V) (h0 : HasFDerivAt M (0 : (Fin (p + 2) → ℝ) →L[ℝ] ℝ) η) : T.IsBest η := by
  rw [T.best_iff h]
  have hθ := (T.into η h).1
  -- the slope in `θ` is 0 as well
  have dχ : HasFDerivAt T.χ (fderiv ℝ T.χ (T.ψ η)) (T.ψ η) := ((T.smooth'.differentiableOn one_ne_zero).differentiableAt (right_open.mem_nhds hθ)).hasFDerivAt
  have h1 : HasFDerivAt (M ∘ T.χ) ((0 : (Fin (p + 2) → ℝ) →L[ℝ] ℝ).comp (fderiv ℝ T.χ (T.ψ η))) (T.ψ η) := HasFDerivAt.comp (T.ψ η) (by rwa [(T.into η h).2]) dχ
  have h2 : HasFDerivAt (lik L D) (0 : (Fin (p + 2) → ℝ) →L[ℝ] ℝ) (T.ψ η) := by
    have := (h1.add_const T.const).congr_of_eventuallyEq (f₁ := lik L D) (by
      filter_upwards [right_open.mem_nhds hθ] with θ hθ'
      simp only [Function.comp]; rw [T.eq _ (T.back θ hθ').1, (T.back θ hθ').2]; ring)
    rwa [ContinuousLinearMap.zero_comp] at this
  refine ⟨hθ, fun θ' hθ' => ?_⟩
  rcases eq_or_ne θ' (T.ψ η) with e | hne
  · rw [e]
  · refine (line_flat_best (L := L) hD hno hθ (fun h => ?_) hθ' hne).le
    have h3 : HasDerivAt (fun t : ℝ => T.ψ η + t • h) h 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const h).const_add (T.ψ η)
    have h4 : HasFDerivAt (lik L D) (0 : (Fin (p + 2) → ℝ) →L[ℝ] ℝ) (T.ψ η + (0 : ℝ) • h) := by simpa using h2
    exact h4.comp_hasDerivAt (0 : ℝ) h3

/-- **Theorem 3** for the model: every unit looked at once. With a way out there is no single best answer; without one there is one exactly if the slope of `ℓ` in `b` is above 0 at the best flat law. -/
theorem model_best_iff_looked (hD : ∀ i, (D i).Legal) (hE : AllLooked D) :
    ((∃ h, WayOut D h) → ¬ ∃! η, T.IsBest η) ∧ ((¬ ∃ h, WayOut D h) → ∃! θ, IsFlatBest L D θ ∧ ((∃! η, T.IsBest η) ↔ 0 < flatSlope L D θ)) := by
  refine ⟨fun hw => by rw [T.one_iff]; exact looked_none_single hD hE hw, fun hno => ?_⟩
  obtain ⟨θ, hf, hu⟩ := looked_flat_best (L := L) hD hE hno
  exact ⟨θ, ⟨hf, by rw [T.one_iff]; exact regression_looked_best_iff hD hE hno hf⟩, fun θ' h => hu θ' h.1⟩

/-- **Theorem 4** for the model: a climb in its own parameters gets to the best answer, from any start (Theorem 1) or from any start above the best flat law (Theorem 3). -/
theorem model_climb (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {ηs : Fin (p + 2) → ℝ} (hs : T.IsBest ηs) {G : (Fin (p + 2) → ℝ) → Fin (p + 2) → ℝ} (hG : ∀ η ∈ T.V, HasFDerivAt M (dotMap (G η)) η) {lo hi : ℝ} (hlo : 0 < lo)
    {x : ℕ → Fin (p + 2) → ℝ} (h0 : x 0 ∈ T.V) (hstart : (∃ i, (D i).Ended) ∨ AllLooked D ∧ ∃ θf, IsFlatBest L D θf ∧ lik L D θf - T.const < M (x 0)) (hc : IsClimb M G T.V lo hi x) : Tendsto x atTop (𝓝 ηs) := by
  have hb := (T.best_iff hs.1).1 hs
  have hG' : ∀ η ∈ T.V, HasFDerivAt (fun η => lik L D (T.ψ η)) (dotMap (G η)) η := fun η hη => by
    refine ((hG η hη).add_const T.const).congr_of_eventuallyEq ?_
    filter_upwards [T.isOpen.mem_nhds hη] with η' h'
    rw [T.eq _ h']; ring
  have inV : ∀ k, x k ∈ T.V := fun k => by
    cases k with
    | zero => exact h0
    | succ k => obtain ⟨P, -, i, h1, -, h2⟩ := hc k; rw [h2]; exact h1.1
  have tk : ∀ P y s, y ∈ T.V → (Taken M G T.V P y s ↔ Taken (fun η => lik L D (T.ψ η)) G T.V P y s) := fun P y s hy => by
    unfold Taken
    refine and_congr_right fun h => ?_
    rw [T.eq _ h, T.eq _ hy]; constructor <;> intro h <;> linarith
  have hc' : IsClimb (fun η => lik L D (T.ψ η)) G T.V lo hi x := fun k => by
    obtain ⟨P, hP, i, h1, h2, h3⟩ := hc k
    exact ⟨P, hP, i, (tk _ _ _ (inV k)).1 h1, fun j hj h => h2 j hj ((tk _ _ _ (inV k)).2 h), h3⟩
  have := (line_climb_own hD hno hb T.isOpen T.into T.back T.smooth T.smooth' hG' hlo h0 (hstart.imp_right fun ⟨a, θf, b, c⟩ => ⟨a, θf, b, by rw [T.eq _ h0] at c; linarith⟩) hc').1
  rwa [(T.into ηs hs.1).2] at this

end Tied

/-! ## The changes of parameters -/

/-- What the coefficients are multiplied by to be `γ`, given `b`: `b`, `1` or `-1`. -/
structure Factor where
  μ : ℝ → ℝ
  ne : ∀ b, 0 < b → μ b ≠ 0
  smooth : ContDiff ℝ 1 μ

/-- `γ = b β`: accelerated failure time. -/
def byShape : Factor := ⟨fun b => b, fun _ h => h.ne', contDiff_id⟩
/-- `γ = β`: proportional hazards. -/
def asIs : Factor := ⟨fun _ => 1, fun _ _ => one_ne_zero, contDiff_const⟩
/-- `γ = -β`: proportional odds. -/
def turned : Factor := ⟨fun _ => -1, fun _ _ => by norm_num, contDiff_const⟩

/-- From three parts. -/
def parts (b a : ℝ) (γ : Fin p → ℝ) : Fin (p + 2) → ℝ := vecCons b (vecCons a γ)

lemma parts_ext {θ : Fin (p + 2) → ℝ} {b a : ℝ} {γ : Fin p → ℝ} (h0 : b = θ 0) (h1 : a = θ 1) (h2 : ∀ j, γ j = θ j.succ.succ) : parts b a γ = θ := by
  funext i; exact Fin.cases h0 (fun i => Fin.cases h1 (fun j => h2 j) i) i

lemma parts_contDiffOn {s : Set (Fin (p + 2) → ℝ)} {b a : (Fin (p + 2) → ℝ) → ℝ} {γ : (Fin (p + 2) → ℝ) → Fin p → ℝ} (hb : ContDiffOn ℝ 1 b s) (ha : ContDiffOn ℝ 1 a s) (hγ : ∀ j, ContDiffOn ℝ 1 (fun η => γ η j) s) :
    ContDiffOn ℝ 1 (fun η => parts (b η) (a η) (γ η)) s :=
  contDiffOn_pi.2 fun i => Fin.cases hb (fun i => Fin.cases ha (fun j => hγ j) i) i

lemma coord (i : Fin (p + 2)) (s : Set (Fin (p + 2) → ℝ)) : ContDiffOn ℝ 1 (fun η : Fin (p + 2) → ℝ => η i) s := by fun_prop

/-- The log-odds or its like at a place given by its parts. -/
lemma odds_parts (b a : ℝ) (γ : Fin p → ℝ) (y : ℝ) (z : Fin p → ℝ) : odds (parts b a γ) y z = b * y + a + γ ⬝ᵥ z := rfl

/-- A baseline with a scale `alpha` and a shape `beta` on the log of the age: `b = beta`, `a = -beta log alpha`. -/
noncomputable def tieScale {L : Law} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (F : Factor) (c : ℝ) (h : ∀ η : Fin (p + 2) → ℝ, 0 < η 0 → 0 < η 1 → M η = lik L D (parts (η 1) (-(η 1 * log (η 0))) (F.μ (η 1) • coefs η)) - c) : Tied L D M where
  V := {η | 0 < η 0 ∧ 0 < η 1}
  isOpen := IsOpen.and (isOpen_lt continuous_const (continuous_apply 0)) (isOpen_lt continuous_const (continuous_apply 1))
  ψ η := parts (η 1) (-(η 1 * log (η 0))) (F.μ (η 1) • coefs η)
  χ θ := parts (exp (-(θ 1 / θ 0))) (θ 0) ((F.μ (θ 0))⁻¹ • coefs θ)
  into η hη := ⟨hη.2, parts_ext (by
      show exp (-(-(η 1 * log (η 0)) / η 1)) = η 0
      have := hη.2.ne'
      rw [show -(-(η 1 * log (η 0)) / η 1) = log (η 0) by field_simp, exp_log hη.1]) rfl fun j => by
      show (F.μ (η 1))⁻¹ * (F.μ (η 1) * η j.succ.succ) = _
      rw [inv_mul_cancel_left₀ (F.ne _ hη.2)]⟩
  back θ hθ := ⟨⟨exp_pos _, hθ⟩, parts_ext rfl (by
      show -(θ 0 * log (exp (-(θ 1 / θ 0)))) = θ 1
      have := hθ.ne'
      rw [log_exp]; field_simp) fun j => by
      show F.μ (θ 0) * ((F.μ (θ 0))⁻¹ * θ j.succ.succ) = _
      rw [mul_inv_cancel_left₀ (F.ne _ hθ)]⟩
  smooth := parts_contDiffOn (coord 1 _) ((coord 1 _).mul ((coord 0 _).log fun η (hη : 0 < η 0 ∧ 0 < η 1) => hη.1.ne')).neg fun j => (F.smooth.comp_contDiffOn (coord 1 _)).mul (coord _ _)
  smooth' := parts_contDiffOn (((coord 1 _).div (coord 0 _) fun θ (hθ : 0 < θ 0) => hθ.ne').neg.exp) (coord 0 _) fun j => ((F.smooth.comp_contDiffOn (coord 0 _)).inv fun θ hθ => F.ne _ hθ).mul (coord _ _)
  const := c
  eq η hη := h η hη.1 hη.2

/-- A baseline with a middle `mu` and a spread `sigma`: `b = 1 / sigma`, `a = -mu / sigma`. -/
noncomputable def tieSpread {L : Law} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (F : Factor) (c : ℝ) (h : ∀ η : Fin (p + 2) → ℝ, 0 < η 1 → M η = lik L D (parts (η 1)⁻¹ (-(η 0 * (η 1)⁻¹)) (F.μ (η 1)⁻¹ • coefs η)) - c) : Tied L D M where
  V := {η | 0 < η 1}
  isOpen := isOpen_lt continuous_const (continuous_apply 1)
  ψ η := parts (η 1)⁻¹ (-(η 0 * (η 1)⁻¹)) (F.μ (η 1)⁻¹ • coefs η)
  χ θ := parts (-(θ 1 / θ 0)) (θ 0)⁻¹ ((F.μ (θ 0))⁻¹ • coefs θ)
  into η hη := by
    have h1 : 0 < η 1 := hη
    refine ⟨inv_pos.2 h1, parts_ext ?_ ?_ fun j => ?_⟩
    · show -(-(η 0 * (η 1)⁻¹) / (η 1)⁻¹) = η 0
      field_simp
    · show ((η 1)⁻¹)⁻¹ = η 1
      rw [inv_inv]
    · show (F.μ (η 1)⁻¹)⁻¹ * (F.μ (η 1)⁻¹ * η j.succ.succ) = _
      rw [inv_mul_cancel_left₀ (F.ne _ (inv_pos.2 h1))]
  back θ hθ := by
    refine ⟨inv_pos.2 hθ, parts_ext ?_ ?_ fun j => ?_⟩
    · show ((θ 0)⁻¹)⁻¹ = θ 0
      rw [inv_inv]
    · show -(-(θ 1 / θ 0) * ((θ 0)⁻¹)⁻¹) = θ 1
      rw [inv_inv]; field_simp
    · show F.μ ((θ 0)⁻¹)⁻¹ * ((F.μ (θ 0))⁻¹ * θ j.succ.succ) = _
      rw [inv_inv, mul_inv_cancel_left₀ (F.ne _ hθ)]
  smooth := by
    have h1 : ContDiffOn ℝ 1 (fun η : Fin (p + 2) → ℝ => (η 1)⁻¹) {η | 0 < η 1} := (coord 1 _).inv fun η (hη : 0 < η 1) => hη.ne'
    exact parts_contDiffOn h1 ((coord 0 _).mul h1).neg fun j => (F.smooth.comp_contDiffOn h1).mul (coord _ _)
  smooth' := by
    refine parts_contDiffOn ((coord 1 _).div (coord 0 _) fun θ (hθ : 0 < θ 0) => hθ.ne').neg ((coord 0 _).inv fun θ (hθ : 0 < θ 0) => hθ.ne') fun j => ?_
    exact ((F.smooth.comp_contDiffOn (coord 0 _)).inv fun θ hθ => F.ne _ hθ).mul (coord _ _)
  const := c
  eq η hη := h η hη

/-- A DiscreteWeibull with `q` and `beta`: `b = beta`, `a = log (-log q)`. -/
noncomputable def tieCount {L : Law} {D : ι → SeenRow p} {M : (Fin (p + 2) → ℝ) → ℝ} (c : ℝ) (h : ∀ η : Fin (p + 2) → ℝ, 0 < η 0 → η 0 < 1 → 0 < η 1 → M η = lik L D (parts (η 1) (log (-log (η 0))) (coefs η)) - c) : Tied L D M where
  V := {η | (0 < η 0 ∧ η 0 < 1) ∧ 0 < η 1}
  isOpen := IsOpen.and (IsOpen.and (isOpen_lt continuous_const (continuous_apply 0)) (isOpen_lt (continuous_apply 0) continuous_const)) (isOpen_lt continuous_const (continuous_apply 1))
  ψ η := parts (η 1) (log (-log (η 0))) (coefs η)
  χ θ := parts (exp (-exp (θ 1))) (θ 0) (coefs θ)
  into η hη := ⟨hη.2, parts_ext (by
      show exp (-exp (log (-log (η 0)))) = η 0
      rw [exp_log (neg_pos.2 (log_neg hη.1.1 hη.1.2)), neg_neg, exp_log hη.1.1]) rfl fun j => rfl⟩
  back θ hθ := ⟨⟨⟨exp_pos _, exp_lt_one_iff.2 (neg_lt_zero.2 (exp_pos _))⟩, hθ⟩, parts_ext rfl (by
      show log (-log (exp (-exp (θ 1)))) = θ 1
      rw [log_exp, neg_neg, log_exp]) fun j => rfl⟩
  smooth := parts_contDiffOn (coord 1 _) ((((coord 0 _).log fun η (hη : (0 < η 0 ∧ η 0 < 1) ∧ 0 < η 1) => hη.1.1.ne').neg).log fun η (hη : (0 < η 0 ∧ η 0 < 1) ∧ 0 < η 1) => (neg_pos.2 (log_neg hη.1.1 hη.1.2)).ne') fun j => coord _ _
  smooth' := parts_contDiffOn ((coord 1 _).exp.neg.exp) (coord 0 _) fun j => coord _ _
  const := c
  eq η hη := h η hη.1.1 hη.1.2 hη.2

/-! ## The rows on the line -/

/-- A law whose chances are those of a line in the log of the age has its likelihood, less the logs of the ages of the exact failures. -/
lemma lik_on_log (L : Law) {D : ι → SeenRow p} (hp : ∀ i, (D i).AgesPos) {S f : (Fin p → ℝ) → ℝ → ℝ} {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (hS : ∀ z x, 0 < x → 1 - S z x = L.F (odds θ (log x) z)) (hf : ∀ z x, 0 < x → f z x = θ 0 * L.f (odds θ (log x) z) / x) :
    modelLik D S f = lik L (onLog D) θ - logAges D := by
  rw [modelLik, lik, logAges, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  show _ = (D i).n * _ - (D i).n * _
  rw [← mul_sub]; congr 1
  have h2 := hp i
  simp only [SeenRow.AgesPos] at h2
  simp only [onLog, rowVal]
  cases hs : (D i).seen <;> simp only [hs, seenChance, seenOnLog] at h2 ⊢
  · rename_i x
    have := L.f_pos (odds θ (log x) (D i).z)
    rw [hf _ _ h2, log_div (by positivity) h2.ne', log_mul hb.ne' this.ne', Law.f, log_exp]
  · rename_i x; rw [hS _ _ h2, sub_zero]
  · rename_i x; rw [hS _ _ h2, sub_zero]
  · rename_i x y; rw [hS _ _ h2.1, hS _ _ h2.2, sub_zero]

/-- The same in the age itself. -/
lemma lik_on_line (L : Law) {D : ι → SeenRow p} {S f : (Fin p → ℝ) → ℝ → ℝ} {θ : Fin (p + 2) → ℝ} (hb : 0 < θ 0) (hS : ∀ z x, 1 - S z x = L.F (odds θ x z)) (hf : ∀ z x, f z x = θ 0 * L.f (odds θ x z)) : modelLik D S f = lik L D θ - 0 := by
  rw [modelLik, lik, sub_zero]
  refine Finset.sum_congr rfl fun i _ => ?_
  congr 1
  simp only [rowVal]
  cases hs : (D i).seen <;> simp only [seenChance]
  · rename_i x
    have := L.f_pos (odds θ x (D i).z)
    rw [hf, log_mul hb.ne' this.ne', Law.f, log_exp]
  all_goals simp only [hS]

/-! ## The models -/

variable (D : ι → SeenRow p)

section AgesAboveZero

variable (hp : ∀ i, (D i).AgesPos)
include hp

omit [Fintype ι] hp in
lemma pow_eq {a b x c : ℝ} (ha : 0 < a) (hx : 0 < x) (hb : 0 < b) : exp c * (x / a) ^ b = exp (b * log x + -(b * log a) + c) ∧ b / a * (x / a) ^ (b - 1) = b * (x / a) ^ b / x := by
  have p0 : 0 < x / a := by positivity
  constructor
  · rw [rpow_def_of_pos p0, log_div hx.ne' ha.ne', ← exp_add]; congr 1; ring
  · rw [rpow_sub p0, rpow_one]; field_simp

/-- **`WeibullPH`** is tied to the smallest extreme value on the log of the age, with `γ = β`. -/
noncomputable def weibullPH : Tied minLaw (onLog D) fun η => modelLik D (phS (surv (η 0) (η 1)) (coefs η)) (phf (surv (η 0) (η 1)) (dens (η 0) (η 1)) (coefs η)) :=
  tieScale asIs (logAges D) fun η ha hb => lik_on_log minLaw hp hb (fun z x hx => by
      have e := (pow_eq ha hx hb (c := coefs η ⬝ᵥ z)).1
      simp only [phS, surv, minLaw, odds_parts, asIs, one_smul, log_exp, neg_neg]
      rw [e]) fun z x hx => by
      have e := pow_eq ha hx hb (c := coefs η ⬝ᵥ z)
      have s : dens (η 0) (η 1) x / surv (η 0) (η 1) x = η 1 / η 0 * (x / η 0) ^ (η 1 - 1) := by unfold dens surv; field_simp
      simp only [phf, phS, s, Law.f, minLaw, odds_parts, asIs, one_smul]
      show exp (coefs η ⬝ᵥ z) * (η 1 / η 0 * (x / η 0) ^ (η 1 - 1)) * exp (-(exp (coefs η ⬝ᵥ z) * -log (surv (η 0) (η 1) x))) = η 1 * exp (η 1 * log x + -(η 1 * log (η 0)) + coefs η ⬝ᵥ z - exp (η 1 * log x + -(η 1 * log (η 0)) + coefs η ⬝ᵥ z)) / x
      rw [surv, log_exp, neg_neg, e.2, sub_eq_add_neg, exp_add _ (-exp _), ← e.1]; ring

/-- **`WeibullAFT`**: `γ = b β`. -/
noncomputable def weibullAFT : Tied minLaw (onLog D) fun η => modelLik D (aftS (surv (η 0) (η 1)) (coefs η)) (aftf (dens (η 0) (η 1)) (coefs η)) :=
  tieScale byShape (logAges D) fun η ha hb => by
    have key : ∀ z x, 0 < x → (exp (coefs η ⬝ᵥ z) * x / η 0) ^ (η 1) = exp (η 1 * log x + -(η 1 * log (η 0)) + (η 1 • coefs η) ⬝ᵥ z) := fun z x hx => by
      have := (pow_eq ha (show 0 < exp (coefs η ⬝ᵥ z) * x by positivity) hb (c := 0)).1
      rw [exp_zero, one_mul] at this
      rw [this, log_mul (exp_ne_zero _) hx.ne', log_exp, smul_dotProduct, smul_eq_mul]; congr 1; ring
    refine lik_on_log minLaw hp hb (fun z x hx => ?_) fun z x hx => ?_
    · simp only [aftS, surv, minLaw, odds_parts, byShape]; rw [key z x hx]
    · have e := (pow_eq ha (show 0 < exp (coefs η ⬝ᵥ z) * x by positivity) hb (c := 0)).2
      simp only [aftf, dens, Law.f, minLaw, odds_parts, byShape]
      show exp (coefs η ⬝ᵥ z) * (η 1 / η 0 * (exp (coefs η ⬝ᵥ z) * x / η 0) ^ (η 1 - 1) * exp (-(exp (coefs η ⬝ᵥ z) * x / η 0) ^ (η 1))) = η 1 * _ / x
      rw [e, key z x hx, sub_eq_add_neg, exp_add _ (-exp _)]
      have := exp_pos (coefs η ⬝ᵥ z)
      field_simp

/-- **`AFT(LogLogistic)`**: `γ = b β`. -/
noncomputable def loglogisticAFT : Tied logisticLaw (onLog D) fun η => modelLik D (aftS (llSurv (η 0) (η 1)) (coefs η)) (aftf (llDens (η 0) (η 1)) (coefs η)) :=
  tieScale byShape (logAges D) fun η ha hb => by
    have key : ∀ z x, 0 < x → (exp (coefs η ⬝ᵥ z) * x / η 0) ^ (η 1) = exp (η 1 * log x + -(η 1 * log (η 0)) + (η 1 • coefs η) ⬝ᵥ z) := fun z x hx => by
      have := (pow_eq ha (show 0 < exp (coefs η ⬝ᵥ z) * x by positivity) hb (c := 0)).1
      rw [exp_zero, one_mul] at this
      rw [this, log_mul (exp_ne_zero _) hx.ne', log_exp, smul_dotProduct, smul_eq_mul]; congr 1; ring
    refine lik_on_log logisticLaw hp hb (fun z x hx => ?_) fun z x hx => ?_
    · simp only [aftS, llSurv, logisticLaw, odds_parts, byShape]; rw [key z x hx, share_eq]
    · have e := (pow_eq ha (show 0 < exp (coefs η ⬝ᵥ z) * x by positivity) hb (c := 0)).2
      simp only [aftf, llDens, Law.f, logisticLaw, odds_parts, byShape]
      show exp (coefs η ⬝ᵥ z) * (η 1 / η 0 * (exp (coefs η ⬝ᵥ z) * x / η 0) ^ (η 1 - 1) / (1 + (exp (coefs η ⬝ᵥ z) * x / η 0) ^ (η 1)) ^ 2) = η 1 * _ / x
      rw [e, key z x hx, exp_sub, two_mul, exp_add _ (log _), exp_log (by positivity)]
      have := exp_pos (coefs η ⬝ᵥ z)
      field_simp

/-- **`PO(LogLogistic)`**: `γ = -β`. -/
noncomputable def loglogisticPO : Tied logisticLaw (onLog D) fun η => modelLik D (poS (llSurv (η 0) (η 1)) (coefs η)) (pof (llSurv (η 0) (η 1)) (llDens (η 0) (η 1)) (coefs η)) :=
  tieScale turned (logAges D) fun η ha hb => by
    have key : ∀ z x, 0 < x → (x / η 0) ^ (η 1) = exp (η 1 * log x + -(η 1 * log (η 0)) + ((-1 : ℝ) • coefs η) ⬝ᵥ z) * exp (coefs η ⬝ᵥ z) := fun z x hx => by
      have := (pow_eq ha hx hb (c := 0)).1
      rw [exp_zero, one_mul] at this
      rw [this, ← exp_add, smul_dotProduct, smul_eq_mul]; congr 1; ring
    have two : ∀ A B : ℝ, 0 < A → 0 < B → 1 - 1 / (1 + A * B) + B * (1 / (1 + A * B)) = B * (1 + A) / (1 + A * B) := fun A B hA hB => by field_simp; ring
    refine lik_on_log logisticLaw hp hb (fun z x hx => ?_) fun z x hx => ?_
    · simp only [poS, oddsSurv, llSurv, logisticLaw, odds_parts, turned]
      rw [key z x hx, share_eq]
      have h1 := exp_pos (η 1 * log x + -(η 1 * log (η 0)) + ((-1 : ℝ) • coefs η) ⬝ᵥ z); have h2 := exp_pos (coefs η ⬝ᵥ z)
      generalize exp (η 1 * log x + -(η 1 * log (η 0)) + ((-1 : ℝ) • coefs η) ⬝ᵥ z) = A at *
      generalize exp (coefs η ⬝ᵥ z) = B at *
      rw [two A B h1 h2]; field_simp
    · have e := (pow_eq ha hx hb (c := 0)).2
      simp only [pof, oddsHaz, oddsSurv, llSurv, llDens, Law.f, logisticLaw, odds_parts, turned]
      show _ = η 1 * _ / x
      rw [e, key z x hx, exp_sub, two_mul, exp_add _ (log _), exp_log (by positivity)]
      have h1 := exp_pos (η 1 * log x + -(η 1 * log (η 0)) + ((-1 : ℝ) • coefs η) ⬝ᵥ z); have h2 := exp_pos (coefs η ⬝ᵥ z)
      generalize exp (η 1 * log x + -(η 1 * log (η 0)) + ((-1 : ℝ) • coefs η) ⬝ᵥ z) = A at *
      generalize exp (coefs η ⬝ᵥ z) = B at *
      rw [two A B h1 h2]; field_simp

/-- The LogNormal with `mu` and `sigma`: the chance to live longer than `x`, and the density. -/
noncomputable def lnSurv (mu sigma x : ℝ) : ℝ := 1 - area ((log x - mu) / sigma) / allArea
noncomputable def lnDens (mu sigma x : ℝ) : ℝ := bell ((log x - mu) / sigma) / (x * sigma * allArea)

/-- **`LogNormalAFT`**: `γ = b β`, `b = 1 / sigma`. -/
noncomputable def lognormalAFT : Tied normalLaw (onLog D) fun η => modelLik D (aftS (lnSurv (η 0) (η 1)) (coefs η)) (aftf (lnDens (η 0) (η 1)) (coefs η)) :=
  tieSpread byShape (logAges D) fun η hs => by
    have key : ∀ z x, 0 < x → (log (exp (coefs η ⬝ᵥ z) * x) - η 0) / η 1 = (η 1)⁻¹ * log x + -(η 0 * (η 1)⁻¹) + ((η 1)⁻¹ • coefs η) ⬝ᵥ z := fun z x hx => by
      rw [log_mul (exp_ne_zero _) hx.ne', log_exp, smul_dotProduct, smul_eq_mul]; field_simp; ring
    refine lik_on_log normalLaw hp (inv_pos.2 hs) (fun z x hx => ?_) fun z x hx => ?_
    · simp only [aftS, lnSurv, normalLaw, odds_parts, byShape]; rw [key z x hx]; ring
    · simp only [aftf, lnDens, Law.f, normalLaw, odds_parts, byShape]
      have p0 : 0 < allArea := (area_pos 0).trans (area_lt_all 0)
      show _ = (η 1)⁻¹ * _ / x
      rw [key z x hx, exp_sub, exp_log p0, bell]
      have := exp_pos (coefs η ⬝ᵥ z)
      field_simp

end AgesAboveZero

/-- The Gumbel with `mu` and `sigma`: the chance to live longer than `x`, and the density. -/
noncomputable def guSurv (mu sigma x : ℝ) : ℝ := exp (-exp ((x - mu) / sigma))
noncomputable def guDens (mu sigma x : ℝ) : ℝ := 1 / sigma * exp ((x - mu) / sigma - exp ((x - mu) / sigma))

/-- **`GumbelPH`**: `γ = β`, on the age itself. -/
noncomputable def gumbelPH : Tied minLaw D fun η => modelLik D (phS (guSurv (η 0) (η 1)) (coefs η)) (phf (guSurv (η 0) (η 1)) (guDens (η 0) (η 1)) (coefs η)) :=
  tieSpread asIs 0 fun η hs => by
    have key : ∀ z x, exp (coefs η ⬝ᵥ z) * exp ((x - η 0) / η 1) = exp ((η 1)⁻¹ * x + -(η 0 * (η 1)⁻¹) + ((1 : ℝ) • coefs η) ⬝ᵥ z) := fun z x => by
      rw [← exp_add, one_smul]; congr 1; field_simp; ring
    refine lik_on_line minLaw (inv_pos.2 hs) (fun z x => ?_) fun z x => ?_
    · simp only [phS, guSurv, minLaw, odds_parts, asIs, log_exp, neg_neg]; rw [key z x]
    · have s : guDens (η 0) (η 1) x / guSurv (η 0) (η 1) x = 1 / η 1 * exp ((x - η 0) / η 1) := by unfold guDens guSurv; rw [sub_eq_add_neg, exp_add]; field_simp
      simp only [phf, phS, s, Law.f, minLaw, odds_parts, asIs]
      show _ = (η 1)⁻¹ * _
      rw [guSurv, log_exp, neg_neg, key z x]
      have k := key z x
      generalize (η 1)⁻¹ * x + -(η 0 * (η 1)⁻¹) + ((1 : ℝ) • coefs η) ⬝ᵥ z = A at *
      rw [sub_eq_add_neg A, exp_add A, ← k]; ring

/-- **`LogisticPO`**: `γ = -β`, on the age itself. -/
noncomputable def logisticPO : Tied logisticLaw D fun η => modelLik D (poS (fun x => 1 - LS.logisF (η 0) (η 1) x) (coefs η)) (pof (fun x => 1 - LS.logisF (η 0) (η 1) x) (LS.logisDens (η 0) (η 1)) (coefs η)) :=
  tieSpread turned 0 fun η hs => by
    have key : ∀ z x, -((x - (η 0 + η 1 * coefs η ⬝ᵥ z)) / η 1) = -((η 1)⁻¹ * x + -(η 0 * (η 1)⁻¹) + ((-1 : ℝ) • coefs η) ⬝ᵥ z) := fun z x => by
      rw [smul_dotProduct, smul_eq_mul]; field_simp; ring
    refine lik_on_line logisticLaw (inv_pos.2 hs) (fun z x => ?_) fun z x => ?_
    · simp only [poS, logisticLaw, odds_parts, turned]
      rw [(logistic_po_unit hs (η 0) (coefs η ⬝ᵥ z) x).1, LS.logisF, key z x]
    · simp only [pof, Law.f, logisticLaw, odds_parts, turned]
      show _ = (η 1)⁻¹ * _
      rw [(logistic_po_unit hs (η 0) (coefs η ⬝ᵥ z) x).2, LS.logisDens, key z x]
      generalize (η 1)⁻¹ * x + -(η 0 * (η 1)⁻¹) + ((-1 : ℝ) • coefs η) ⬝ᵥ z = W
      have p0 : 0 < 1 + exp W := by positivity
      rw [exp_sub, two_mul, exp_add (log _), exp_log p0, exp_neg]
      have := exp_pos W
      field_simp
      ring

/-! ## Counts -/

/-- What is known of a count, as a range on the log: a failure at `k` is one after `k - 1` and by `k`; after 0 there is no start. -/
noncomputable def countSeen : Seen → Seen
  | .failedAt k => if k = 1 then .failedBy (log 1) else .failedBetween (log (k - 1)) (log k)
  | .running k => .running (log k)
  | .failedBy k => .failedBy (log k)
  | .failedBetween j k => .failedBetween (log j) (log k)

noncomputable def onCounts (D : ι → SeenRow p) : ι → SeenRow p := fun i => ⟨countSeen (D i).seen, (D i).n, (D i).z⟩

/-- The ages are counts from 1. (A range from 0 is a unit found failed, and a unit running at 0 says nothing.) -/
def SeenRow.IsCount (row : SeenRow p) : Prop :=
  match row.seen with
  | .failedAt k => ∃ m : ℕ, k = m + 1
  | .running k => ∃ m : ℕ, k = m + 1
  | .failedBy k => ∃ m : ℕ, k = m + 1
  | .failedBetween j k => (∃ m : ℕ, j = m + 1) ∧ ∃ m : ℕ, k = m + 1

/-- The chance of a DiscreteWeibull to live longer than the count `k`. -/
noncomputable def dwSurv (q beta k : ℝ) : ℝ := q ^ (k ^ beta)

/-- **`PH(DiscreteWeibull)`**: a failure at the count `k` has the chance `S(k - 1) - S(k)`. -/
noncomputable def discreteWeibullPH (hp : ∀ i, SeenRow.IsCount (D i)) : Tied minLaw (onCounts D) fun η => modelLik D (phS (dwSurv (η 0) (η 1)) (coefs η)) fun z k => phS (dwSurv (η 0) (η 1)) (coefs η) z (k - 1) - phS (dwSurv (η 0) (η 1)) (coefs η) z k :=
  tieCount 0 fun η h0 h1 hb => by
    have lq : 0 < -log (η 0) := neg_pos.2 (log_neg h0 h1)
    have S : ∀ z (x : ℝ), 0 < x → phS (dwSurv (η 0) (η 1)) (coefs η) z x = 1 - minLaw.F (odds (parts (η 1) (log (-log (η 0))) (coefs η)) (log x) z) := fun z x hx => by
      simp only [phS, dwSurv, minLaw, odds_parts, sub_sub_cancel]
      rw [log_rpow h0, exp_add, exp_add, exp_log lq, mul_comm (η 1) (log x), ← rpow_def_of_pos hx]; congr 1; ring
    have S0 : ∀ z, phS (dwSurv (η 0) (η 1)) (coefs η) z 0 = 1 := fun z => by
      simp only [phS, dwSurv]; rw [zero_rpow hb.ne', rpow_zero, log_one]; simp
    rw [modelLik, lik, sub_zero]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [onCounts, rowVal]
    congr 1
    have h2 := hp i
    simp only [SeenRow.IsCount] at h2
    cases hs : (D i).seen <;> simp only [hs, seenChance, countSeen] at h2 ⊢
    · obtain ⟨m, rfl⟩ := h2
      rcases Nat.eq_zero_or_pos m with rfl | hm
      · simp only [Nat.cast_zero, zero_add, ite_true, sub_self]
        rw [S0, S _ 1 one_pos]; simp
      · have m0 : (0 : ℝ) < m := by exact_mod_cast hm
        have ne : (m : ℝ) + 1 ≠ 1 := by linarith
        simp only [ite_eq_right ne, add_sub_cancel_right]
        rw [S _ _ m0, S _ _ (by positivity)]; congr 1; ring
    · obtain ⟨m, rfl⟩ := h2; rw [S _ _ (by positivity)]; congr 1; ring
    · obtain ⟨m, rfl⟩ := h2; rw [S _ _ (by positivity)]; congr 1; ring
    · obtain ⟨⟨m, rfl⟩, k, rfl⟩ := h2; rw [S _ _ (by positivity), S _ _ (by positivity)]; congr 1; ring

end Surpyval.RegressionsModels

#print axioms Surpyval.RegressionsModels.Tied.model_best_iff
#print axioms Surpyval.RegressionsModels.Tied.model_one_best
#print axioms Surpyval.RegressionsModels.Tied.model_flat_best
#print axioms Surpyval.RegressionsModels.Tied.model_best_iff_looked
#print axioms Surpyval.RegressionsModels.Tied.model_climb
#print axioms Surpyval.RegressionsModels.weibullPH
#print axioms Surpyval.RegressionsModels.weibullAFT
#print axioms Surpyval.RegressionsModels.loglogisticAFT
#print axioms Surpyval.RegressionsModels.loglogisticPO
#print axioms Surpyval.RegressionsModels.lognormalAFT
#print axioms Surpyval.RegressionsModels.gumbelPH
#print axioms Surpyval.RegressionsModels.logisticPO
#print axioms Surpyval.RegressionsModels.discreteWeibullPH
