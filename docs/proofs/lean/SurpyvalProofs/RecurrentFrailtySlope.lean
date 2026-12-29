import SurpyvalProofs.RecurrentFrailtySpread
import SurpyvalProofs.RecurrentFrailtyHeat
import SurpyvalProofs.FrailtyInvGauss

/-!
# Recurrent events with a frailty: the likelihood has slopes

What Theorem 9 of `recurrent_frailty.rst` takes for granted: the log-likelihood has a slope in the
parameters wherever they are allowed, and one in the variance. With them both forms of the theorem are said
without a hypothesis on slopes.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave
open Surpyval.RecurrentFrailtyCeiling Surpyval.RecurrentFrailtySpread

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtySlope

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-! ## The slope in the parameters -/

/-- The integral of `exp (b v)` over a window has a slope in `b`. -/
lemma window_slope {φ : E} (hφ : φ ∈ d.range) (i : ι) :
    DifferentiableAt ℝ (fun b : ℝ => ∫ v in d.stretch i, exp (b * v)) (d.slope i φ) := by
  have h : d.slope i φ ∈ interior (integrableExpSet id (volume.restrict (d.stretch i))) := by
    rw [mem_interior_iff_mem_nhds]
    rcases hl : d.lo i with _ | p
    · have hb : 0 < d.slope i φ := hφ i (by by_contra hp; exact d.late i hp hl)
      refine mem_of_superset (lt_mem_nhds hb) fun b hb' => ?_
      show Integrable (fun v => exp (b * id v)) (volume.restrict (d.stretch i))
      rw [stretch_none d hl]
      exact integrableOn_exp_mul_Iic hb' _
    · refine univ_mem' fun b => ?_
      show Integrable (fun v => exp (b * id v)) (volume.restrict (d.stretch i))
      rw [stretch_some d hl]
      exact ((by fun_prop : Continuous fun v : ℝ => exp (b * id v)).integrableOn_Icc).mono_set Ioc_subset_Icc_self
  exact (hasDerivAt_mgf h).differentiableAt

lemma piece_differentiable {φ : E} (hφ : φ ∈ d.range) (i : ι) :
    DifferentiableAt ℝ (fun φ => d.piece φ i) φ := by
  have e : (fun φ => d.piece φ i) = fun φ => exp (d.level i φ) * ∫ v in d.stretch i, exp (d.slope i φ * v) := by
    ext φ
    rw [Watch.piece, ← integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun v => by simp only [Watch.lin, exp_add])
  have a : DifferentiableAt ℝ (fun φ => d.level i φ) φ := (d.level i).toContinuousLinearMap.differentiableAt
  have b : DifferentiableAt ℝ (fun φ => d.slope i φ) φ := (d.slope i).toContinuousLinearMap.differentiableAt
  rw [e]
  exact a.exp.mul ((window_slope d hφ i).comp φ b)

lemma area_differentiable {φ : E} (hφ : φ ∈ d.range) (g : γ) : DifferentiableAt ℝ (fun φ => d.area φ g) φ :=
  DifferentiableAt.fun_sum fun i _ => piece_differentiable d hφ i

/-- **The slope in the parameters** that recurrent_frailty.rst uses in Theorem 9: for every law of the
frailty the log-likelihood has one at every point that the model allows. -/
theorem recurrent_has_slope {μ : Measure ℝ} (hμ : IsFrailty μ) {φ : E} (hφ : φ ∈ d.range) :
    DifferentiableAt ℝ (fun φ => d.logLik φ μ) φ := by
  refine DifferentiableAt.add (DifferentiableAt.fun_sum fun f _ => ?_) (DifferentiableAt.fun_sum fun g _ => ?_)
  · have a : DifferentiableAt ℝ (fun φ => d.level (d.at f) φ) φ :=
      (d.level (d.at f)).toContinuousLinearMap.differentiableAt
    have b : DifferentiableAt ℝ (fun φ => d.slope (d.at f) φ) φ :=
      (d.slope (d.at f)).toContinuousLinearMap.differentiableAt
    exact a.add (b.mul_const _)
  · rcases area_pos_or d g with hp | ⟨h0, hz⟩
    · have h1 := (FrailtyDerivative.mass_hasDerivAt hμ (d.count g) (hp φ hφ)).differentiableAt
      have h2 : DifferentiableAt ℝ (fun φ => mass μ (d.count g) (d.area φ g)) φ :=
        DifferentiableAt.comp (g := mass μ (d.count g)) (f := fun φ => d.area φ g) φ h1 (area_differentiable d hφ g)
      exact h2.log (hμ.mass_pos _ (hp φ hφ)).ne'
    · simp only [hz]; exact differentiableAt_const _

/-- **Theorem 9, the first form, with nothing assumed of slopes**, of recurrent_frailty.rst. -/
theorem recurrent_ceiling_of_slopes {law : ℝ → Measure ℝ} (hl : Bent law) (hw : ∀ g, ∃ i, d.group i = g)
    {r : ℕ} {p : Fin r → E} (hp : ∀ j, p j ∈ d.range) {ω : Fin r → ℝ} (hω : ∀ j, 0 ≤ ω j)
    (hω1 : ∑ j, ω j = 1) {θ₁ : ℝ} (hθ₁ : 0 ≤ θ₁)
    (h0 : ∑ j, ω j • fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) = 0)
    {m : γ → ℝ} (hm : ∀ g, m g = ∑ j, ω j * pull (law θ₁) (d.count g) (d.area (p j) g))
    {T : ℝ} (hT : T = ∑ j, ω j * (d.logLik (p j) (law θ₁) - fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) (p j)))
    {θ : ℝ} {J₁ J : γ → ℝ} (hJ₁ : ∀ g, IsJ law (d.count g) (m g) θ₁ (J₁ g))
    (hJ : ∀ g, IsJ law (d.count g) (m g) θ (J g)) {φ : E} (hφ : φ ∈ d.range) :
    d.logLik φ (law θ) ≤ T + ∑ g, (J g - J₁ g) :=
  recurrent_ceiling d hl hw hp hω hω1 hθ₁
    (fun j => (recurrent_has_slope d (hl.frailty θ₁ hθ₁) (hp j)).hasFDerivAt) h0 hm hT hJ₁ hJ hφ

/-! ## The slope in the variance -/

lemma lognormal_variance {θ : ℝ} (hθ : 0 < θ) (n : ℕ) {H : ℝ} (hH : 0 < H) :
    DifferentiableAt ℝ (fun θ => psi (lognormalLaw θ) n H) θ := by
  have := (RecurrentFrailtyHeat.recurrent_lognormal_heat hθ n (log H)).differentiableAt
  rwa [exp_log hH] at this

lemma invGauss_variance {θ : ℝ} (hθ : 0 < θ) (n : ℕ) {H : ℝ} (hH : 0 < H) :
    DifferentiableAt ℝ (fun θ => psi (invGaussLaw θ) n H) θ := by
  have h1 : 0 < 1 + 2 * θ * H := by positivity
  have hs : DifferentiableAt ℝ (fun θ : ℝ => √(1 + 2 * θ * H)) θ :=
    DifferentiableAt.sqrt (by fun_prop) h1.ne'
  have hs0 : 0 < √(1 + 2 * θ * H) := sqrt_pos.2 h1
  have hm := (FrailtyInvGauss.invGaussLaw_isFrailty hθ.le).mass_pos n hH
  refine DifferentiableAt.log ?_ hm.ne'
  have e : (fun θ => mass (invGaussLaw θ) n H) =ᶠ[𝓝 θ] fun θ => exp (-(2 * H / (1 + √(1 + 2 * θ * H)))) *
      (√(1 + 2 * θ * H) ^ n)⁻¹ * (FrailtyInvGauss.Q n).eval (θ / (2 * √(1 + 2 * θ * H))) := by
    filter_upwards [lt_mem_nhds hθ] with t ht using FrailtyInvGauss.mass_invGauss ht.le n hH
  refine DifferentiableAt.congr_of_eventuallyEq ?_ e
  have a1 : DifferentiableAt ℝ (fun θ : ℝ => 2 * H / (1 + √(1 + 2 * θ * H))) θ :=
    (differentiableAt_const _).div (hs.const_add 1) (add_pos one_pos hs0).ne'
  have a2 : DifferentiableAt ℝ (fun θ : ℝ => θ / (2 * √(1 + 2 * θ * H))) θ :=
    differentiableAt_id.div (hs.const_mul 2) (mul_pos two_pos hs0).ne'
  exact (a1.neg.exp.mul ((hs.pow n).inv (pow_pos hs0 n).ne')).mul
    ((FrailtyInvGauss.Q n).differentiable.differentiableAt.comp θ a2)

/-- A law with slopes in the variance above 0: the log-normal and the inverse Gaussian. -/
def Smooth (law : ℝ → Measure ℝ) : Prop :=
  ∀ θ, 0 < θ → ∀ n : ℕ, ∀ H, 0 < H → DifferentiableAt ℝ (fun θ => psi (law θ) n H) θ

theorem recurrent_lognormal_smooth : Smooth lognormalLaw := fun _ hθ n _ hH => lognormal_variance hθ n hH

theorem recurrent_invGauss_smooth : Smooth invGaussLaw := fun _ hθ n _ hH => invGauss_variance hθ n hH

lemma variance_slope {law : ℝ → Measure ℝ} (hs : Smooth law) (hw : ∀ g, ∃ i, d.group i = g) {φ : E}
    (hφ : φ ∈ d.range) {θ : ℝ} (hθ : 0 < θ) : DifferentiableAt ℝ (fun θ => d.logLik φ (law θ)) θ :=
  (differentiableAt_const _).add (DifferentiableAt.fun_sum fun g _ => by
    obtain ⟨i, rfl⟩ := hw g
    exact hs θ hθ _ _ (area_pos_of_window d hφ i))

/-- A concave function of two arguments with a slope in each is below the plane of the two slopes. -/
lemma below_two {S : Set E} (hS : IsOpen S) {f : E → ℝ → ℝ}
    (hf : ConcaveOn ℝ (S ×ˢ Ioi (0 : ℝ)) fun s => f s.1 s.2) {p : E} (hp : p ∈ S) {t : ℝ} (ht : 0 < t)
    {G : E →L[ℝ] ℝ} (hG : HasFDerivAt (fun x => f x t) G p) {c : ℝ} (hc : HasDerivAt (f p) c t)
    {x : E} (hx : x ∈ S) {z : ℝ} (hz : 0 < z) : f x z ≤ f p t + G (x - p) + c * (z - t) := by
  -- back along each argument, twice as far
  have a1 : HasDerivAt (fun s : ℝ => p + s • ((2 : ℝ) • (p - x))) ((1 : ℝ) • ((2 : ℝ) • (p - x))) 0 :=
    ((hasDerivAt_id' (0 : ℝ)).smul_const _).const_add p
  have a0 : p = p + (0 : ℝ) • ((2 : ℝ) • (p - x)) := by rw [zero_smul, add_zero]
  have b1 : HasDerivAt (fun s : ℝ => t + s * (2 * (t - z))) (2 * (t - z)) 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (2 * (t - z))).const_add t
  have a2 : HasDerivAt (fun s : ℝ => f (p + s • ((2 : ℝ) • (p - x))) t) (G ((1 : ℝ) • ((2 : ℝ) • (p - x)))) 0 :=
    HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) hG a1 a0
  have b2 : HasDerivAt (fun s : ℝ => f p (t + s * (2 * (t - z)))) (c * (2 * (t - z))) 0 :=
    HasDerivAt.comp_of_eq (0 : ℝ) hc b1 (by ring)
  have h3 := (hasDerivAt_iff_tendsto_slope.1 ((a2.add b2).div_const 2)).mono_left
    (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
  have i1 : ∀ᶠ s in 𝓝[>] (0 : ℝ), p + s • ((2 : ℝ) • (p - x)) ∈ S :=
    nhdsWithin_le_nhds (a1.continuousAt.eventually_mem (hS.mem_nhds (show p + (0 : ℝ) • _ ∈ S by rwa [← a0])))
  have i2 : ∀ᶠ s in 𝓝[>] (0 : ℝ), 0 < t + s * (2 * (t - z)) :=
    nhdsWithin_le_nhds (b1.continuousAt.eventually (lt_mem_nhds (show 0 < t + 0 * (2 * (t - z)) by simpa using ht)))
  have h4 : (G ((1 : ℝ) • ((2 : ℝ) • (p - x))) + c * (2 * (t - z))) / 2 ≤ f p t - f x z := by
    refine le_of_tendsto h3 ?_
    filter_upwards [i1, i2, self_mem_nhdsWithin] with s h1 h2 hs
    have hs : (0 : ℝ) < s := hs
    set q := p + s • ((2 : ℝ) • (p - x)) with hq
    set w := t + s * (2 * (t - z)) with hw
    have k1 := hf.2 (x := (q, t)) ⟨h1, ht⟩ (y := (p, w)) ⟨hp, h2⟩ (show (0 : ℝ) ≤ 1 / 2 by norm_num)
      (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
    have m1 : (1 / 2 : ℝ) • ((q, t) : E × ℝ) + (1 / 2 : ℝ) • ((p, w) : E × ℝ) ∈ S ×ˢ Ioi (0 : ℝ) :=
      hf.1 (show (q, t) ∈ S ×ˢ Ioi (0 : ℝ) from ⟨h1, ht⟩) (show (p, w) ∈ S ×ˢ Ioi (0 : ℝ) from ⟨hp, h2⟩) (by norm_num) (by norm_num) (by norm_num)
    have k2 := hf.2 m1 (y := (x, z)) ⟨hx, hz⟩ (show 0 ≤ 1 / (1 + s) by positivity) (show 0 ≤ s / (1 + s) by positivity)
      (by field_simp)
    have e : (1 / (1 + s)) • ((1 / 2 : ℝ) • ((q, t) : E × ℝ) + (1 / 2 : ℝ) • ((p, w) : E × ℝ)) +
        (s / (1 + s)) • ((x, z) : E × ℝ) = (p, t) := by
      refine Prod.ext ?_ ?_
      · show (1 / (1 + s)) • ((1 / 2 : ℝ) • q + (1 / 2 : ℝ) • p) + (s / (1 + s)) • x = p
        have : (1 / 2 : ℝ) • q + (1 / 2 : ℝ) • p = (1 + s) • p - s • x := by rw [hq]; module
        rw [this, smul_sub, smul_smul, smul_smul, one_div_mul_cancel (by positivity), one_smul]
        rw [show 1 / (1 + s) * s = s / (1 + s) by ring]; abel
      · show 1 / (1 + s) * (1 / 2 * t + 1 / 2 * w) + s / (1 + s) * z = t
        rw [hw]; field_simp; ring
    rw [e] at k2
    simp only [smul_eq_mul] at k1 k2
    rw [slope_def_field, sub_zero, div_le_iff₀ hs]
    show (f q t + f p w) / 2 - (f (p + (0 : ℝ) • _) t + f p (t + 0 * _)) / 2 ≤ _
    rw [← a0, zero_mul, add_zero]
    have k3 := mul_le_mul_of_nonneg_left k2 (show 0 ≤ 1 + s by positivity)
    have e2 : ∀ A B : ℝ, (1 + s) * (1 / (1 + s) * A + s / (1 + s) * B) = A + s * B := fun A B => by field_simp
    rw [e2] at k3
    linarith
  rw [one_smul, map_smul, smul_eq_mul] at h4
  have h5 : G (x - p) = -G (p - x) := by rw [← map_neg, neg_sub]
  linarith

/-- **Theorem 9, the second form, with nothing assumed of slopes**, of recurrent_frailty.rst, for the
log-normal and the inverse Gaussian frailty. -/
theorem recurrent_ceiling_plane_of_slopes {law : ℝ → Measure ℝ} (hl : Spread law) (hsm : Smooth law)
    (hw : ∀ g, ∃ i, d.group i = g) {r : ℕ} {p : Fin r → E} (hp : ∀ j, p j ∈ d.range) {ω : Fin r → ℝ}
    (hω : ∀ j, 0 ≤ ω j) (hω1 : ∑ j, ω j = 1) {θ₁ : ℝ} (hθ₁ : 0 < θ₁)
    (h0 : ∑ j, ω j • fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) = 0)
    {T : ℝ} (hT : T = ∑ j, ω j * (d.logLik (p j) (law θ₁) - fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) (p j)))
    {σ : ℝ} (hσ : σ = ∑ j, ω j * deriv (fun θ => d.logLik (p j) (law θ)) θ₁ + Fintype.card γ / (2 * θ₁))
    {θ : ℝ} (hθ : 0 < θ) {φ : E} (hφ : φ ∈ d.range) :
    d.logLik φ (law θ) ≤ T + σ * (θ - θ₁) - Fintype.card γ / 2 * log (θ / θ₁) := by
  set N : ℝ := (Fintype.card γ : ℝ) with hN
  set G := fun j => fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) with hGd
  set c := fun j => deriv (fun θ => d.logLik (p j) (law θ)) θ₁ with hcd
  have plane : ∀ j, d.logLik φ (law θ) + N / 2 * log θ ≤ d.logLik (p j) (law θ₁) + N / 2 * log θ₁ +
      G j (φ - p j) + (c j + N / (2 * θ₁)) * (θ - θ₁) := by
    intro j
    have h1 := (recurrent_has_slope d (hl.bent.frailty θ₁ hθ₁.le) (hp j)).hasFDerivAt.add_const (N / 2 * log θ₁)
    have h2 := (variance_slope d hsm hw (hp j) hθ₁).hasDerivAt.add ((hasDerivAt_log hθ₁.ne').const_mul (N / 2))
    have e : N / 2 * θ₁⁻¹ = N / (2 * θ₁) := by field_simp
    rw [e] at h2
    exact below_two (range_isOpen d) (f := fun φ θ => d.logLik φ (law θ) + N / 2 * log θ)
      (recurrent_jointly_concave d hl hw) (hp j) hθ₁ h1 h2 hφ hθ
  have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (plane j) (hω j)
  rw [← Finset.sum_mul, hω1, one_mul] at h1
  have h3 : ∑ j, ω j * G j φ = 0 := by
    have := congrArg (fun L : E →L[ℝ] ℝ => L φ) h0
    simpa using this
  have e : ∀ j, ω j * (d.logLik (p j) (law θ₁) + N / 2 * log θ₁ + G j (φ - p j) +
      (c j + N / (2 * θ₁)) * (θ - θ₁)) = ω j * (d.logLik (p j) (law θ₁) - G j (p j)) + ω j * G j φ +
        ω j * c j * (θ - θ₁) + ω j * (N / 2 * log θ₁ + N / (2 * θ₁) * (θ - θ₁)) := fun j => by rw [map_sub]; ring
  simp only [e, Finset.sum_add_distrib, ← Finset.sum_mul, h3, hω1] at h1
  rw [log_div hθ.ne' hθ₁.ne', hσ, hT]
  linarith

end Surpyval.RecurrentFrailtySlope

#print axioms Surpyval.RecurrentFrailtySlope.recurrent_has_slope
#print axioms Surpyval.RecurrentFrailtySlope.recurrent_ceiling_of_slopes
#print axioms Surpyval.RecurrentFrailtySlope.recurrent_ceiling_plane_of_slopes
