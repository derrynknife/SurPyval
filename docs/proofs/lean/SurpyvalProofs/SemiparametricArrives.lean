import SurpyvalProofs.SemiparametricLemmas
import SurpyvalProofs.SemiparametricClimb

/-!
# Regression with a free baseline: where Lemma A holds and there is one highest point, the climb of Lemma B arrives

`docs/proofs/semiparametric.rst` says so of the likelihoods of its Theorems 1, 2 and 4. The parameters are the numbers `x j`, with the usual distance.

* `good_compact`: the points as good as a given one are a closed and bounded set;
* `climb_arrives`: the climb tends to the one highest point, from any start.
-/

open Filter Topology Set

namespace Surpyval.SemiparametricLemmas

open SemiparametricClimb

variable {W κ : Type*} [NormedAddCommGroup W] [NormedSpace ℝ W] [FiniteDimensional ℝ W] [Finite κ] {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E] [FiniteDimensional ℝ E]
  {A : κ → E →ₗ[ℝ] ℝ} {b : κ → ℝ} {M : E →ₗ[ℝ] W} {U : Set W} {F : W → ℝ}

lemma poly_closed (A : κ → E →ₗ[ℝ] ℝ) (b : κ → ℝ) : IsClosed (Poly A b) := by
  have : Poly A b = ⋂ i, {x | b i ≤ A i x} := by ext; simp [Poly]
  rw [this]; exact isClosed_iInter fun i => isClosed_le continuous_const (A i).continuous_of_finiteDimensional

omit [FiniteDimensional ℝ E] [Finite κ] in
lemma poly_convex (A : κ → E →ₗ[ℝ] ℝ) (b : κ → ℝ) : Convex ℝ (Poly A b) := by
  intro x hx y hy s t hs ht hst i
  have h1 := mul_le_mul_of_nonneg_left (hx i) hs
  have h2 := mul_le_mul_of_nonneg_left (hy i) ht
  simp only [map_add, map_smul, smul_eq_mul]
  calc b i = s * b i + t * b i := by rw [← add_mul, hst, one_mul]
    _ ≤ _ := add_le_add h1 h2

/-- The points as good as a given one are a closed and bounded set, if along every open direction but 0 the log-likelihood goes to minus infinity from some point. -/
lemma good_compact (hF : ConcaveOn ℝ U F) (hc : ClosedFn U F) (hopen : ∀ w, w ≠ 0 → (∀ i, 0 ≤ A i w) → ∃ x ∈ Poly A b, M x ∈ U ∧ Falls M U F x w) (t : ℝ) :
    IsCompact {x | x ∈ Poly A b ∧ M x ∈ U ∧ t ≤ F (M x)} := by
  have Mc : Continuous M := M.continuous_of_finiteDimensional
  have Ac : ∀ i, Continuous (A i) := fun i => (A i).continuous_of_finiteDimensional
  refine Metric.isCompact_of_isClosed_isBounded ((poly_closed A b).inter ((hc t).preimage Mc)) ?_
  by_contra hno
  have far : ∀ k : ℕ, ∃ y, (y ∈ Poly A b ∧ M y ∈ U ∧ t ≤ F (M y)) ∧ (k : ℝ) < ‖y‖ := fun k => by
    by_contra h
    push Not at h
    exact hno ((Metric.isBounded_iff_subset_closedBall 0).2 ⟨k, fun y hy => mem_closedBall_zero_iff.2 (h y hy)⟩)
  choose y hy hyB using far
  have hr : Tendsto (fun k => ‖y k‖) atTop atTop := tendsto_atTop_mono (fun k => (hyB k).le) tendsto_natCast_atTop_atTop
  have hpos : ∀ k, 0 < ‖y k‖ := fun k => (Nat.cast_nonneg k).trans_lt (hyB k)
  have hsph : ∀ k, ‖y k‖⁻¹ • y k ∈ Metric.sphere (0:E) 1 := fun k => by
    rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (hpos k).ne']
  obtain ⟨d, hd, φ, hφ, hlim⟩ := (isCompact_sphere (0:E) 1).tendsto_subseq hsph
  have hr' : Tendsto (fun k => ‖y (φ k)‖) atTop atTop := hr.comp hφ.tendsto_atTop
  have hd0 : d ≠ 0 := by rintro rfl; simp at hd
  have hAd : ∀ i, 0 ≤ A i d := fun i => by
    have h1 : Tendsto (fun k => ‖y (φ k)‖⁻¹ * A i (y (φ k))) atTop (𝓝 (A i d)) :=
      (((Ac i).tendsto d).comp hlim).congr fun k => by simp only [Function.comp_apply, map_smul, smul_eq_mul]
    have h2 : Tendsto (fun k => ‖y (φ k)‖⁻¹ * b i) atTop (𝓝 0) := by simpa using (tendsto_inv_atTop_zero.comp hr').mul_const (b i)
    exact le_of_tendsto_of_tendsto' h2 h1 fun k => mul_le_mul_of_nonneg_left ((hy (φ k)).1 i) (by positivity)
  obtain ⟨x, -, hxU, hfall⟩ := hopen d hd0 hAd
  have hq : Tendsto (fun k => ‖y (φ k)‖⁻¹ • M (y (φ k))) atTop (𝓝 (M d)) := ((Mc.tendsto d).comp hlim).congr fun k => by simp only [Function.comp_apply, map_smul]
  obtain ⟨s, h1, h2⟩ := ((hfall (min t (F (M x)))).and (eventually_ge_atTop 0)).exists
  have h3 := stays hF hc hr' (fun k => (hy (φ k)).2) hq hxU h2
  rw [map_add, map_smul] at h1
  exact absurd (h1 h3.1) (not_lt.2 h3.2)

/-- The gradient of the log-likelihood in the parameters. -/
noncomputable def slopeAt (M : E →ₗ[ℝ] W) (F : W → ℝ) (x : E) : E := gradient (fun x => F (M x)) x

/-- **Lemma B** with Lemma A: if `F` is strictly concave, closed and twice continuously differentiable where it is finite, and along every open direction but 0 it goes to minus infinity from some point, there is one highest point on `D`, and the climb tends to it from any start. -/
theorem climb_arrives (hF : StrictConcaveOn ℝ U F) (hc : ClosedFn U F) (hU : IsOpen U) (hs : ContDiffOn ℝ 2 F U) (hM : ∀ w, M w = 0 → w = 0)
    (hopen : ∀ w, w ≠ 0 → (∀ i, 0 ≤ A i w) → ∃ x ∈ Poly A b, M x ∈ U ∧ Falls M U F x w) {x₀ : E} (h0 : x₀ ∈ Poly A b) (h1 : M x₀ ∈ U) :
    ∃ a, Best (Poly A b) M U F a ∧ (∀ x : ℕ → E, x 0 = x₀ → (∀ k, Step (Poly A b) (M ⁻¹' U) (fun x => F (M x)) (slopeAt M F) (x k) (x (k + 1))) → Tendsto x atTop (𝓝 a)) ∧
      ∀ x ∈ Good (Poly A b) (M ⁻¹' U) (fun x => F (M x)) x₀, ∃ y, Step (Poly A b) (M ⁻¹' U) (fun x => F (M x)) (slopeAt M F) x y := by
  have Mc : Continuous M := M.continuous_of_finiteDimensional
  have MC : ContDiff ℝ 2 M := (LinearMap.toContinuousLinearMap M).contDiff
  have hs' : ContDiffOn ℝ 2 (fun x => F (M x)) (M ⁻¹' U) := hs.comp MC.contDiffOn fun x hx => hx
  have hU' : IsOpen (M ⁻¹' U) := hU.preimage Mc
  have climbs : Climbs (Poly A b) (M ⁻¹' U) (fun x => F (M x)) (slopeAt M F) x₀ := by
    refine ⟨poly_closed A b, poly_convex A b, hU', fun x hx => ?_, ?_, ?_, ⟨h0, h1⟩, good_compact hF.concaveOn hc hopen _⟩
    · exact ((hs'.differentiableOn (by norm_num)).differentiableAt (hU'.mem_nhds hx)).hasGradientAt
    · have := hs'.fderiv_of_isOpen hU' (show (1 : WithTop ℕ∞) + 1 ≤ 2 by norm_num)
      exact ((InnerProductSpace.toDual ℝ E).symm.toContinuousLinearEquiv.toContinuousLinearMap.contDiff).comp_contDiffOn this
    · refine ⟨(poly_convex A b).inter (hF.1.linear_preimage M), fun x hx y hy s t hs ht hst => ?_⟩
      have := hF.concaveOn.2 hx.2 hy.2 hs ht hst
      simpa [map_add, map_smul] using this
  obtain ⟨a, ha⟩ := lemmaA_exists hF.concaveOn hc ⟨x₀, h0, h1⟩ fun w hw hMw => hopen w (by rintro rfl; exact hMw (map_zero M)) hw
  exact ⟨a, ha, fun x hx0 hx => lemmaB_arrives climbs hx0 hx fun c hc' => lemmaA_one hF hM ⟨hc'.1, hc'.2.1, hc'.2.2⟩ ha, fun x hx => lemmaB_step climbs hx⟩

#print axioms good_compact
#print axioms climb_arrives

end Surpyval.SemiparametricLemmas
