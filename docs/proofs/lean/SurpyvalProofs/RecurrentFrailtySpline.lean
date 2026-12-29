import SurpyvalProofs.RecurrentFrailtySlope

/-!
# Recurrent events with a spline for the log of the cumulative intensity

Theorem 17 of `recurrent_frailty.rst` (`SplineNHPP`): with or without covariates and a frailty the
log-likelihood is concave at a given variance, and both forms of Theorem 9 hold, with the events' log
intensities in the place of `S ⬝ φ`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.RecurrentFrailtyConcave
open Surpyval.RecurrentFrailtyCeiling Surpyval.RecurrentFrailtySpread Surpyval.RecurrentFrailtySlope

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtySpline

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]

/-- The data. `E` are the spline's coefficients and those of the covariates. For the item `i`, watched from
age 0 to `T`, `total i φ = s(log T) + coef ⬝ z` is the log of its cumulative intensity. For the event `f` at
the age `t` of the item `at f`, `here f φ = s(log t) + coef ⬝ z`, and `rise f φ = s'(log t)`; `age f` is `log t`.
All are linear in `φ`, as the spline is linear in its coefficients. -/
structure Spline (E ι γ F : Type*) [AddCommGroup E] [Module ℝ E] where
  total : ι → E →ₗ[ℝ] ℝ
  group : ι → γ
  «at» : F → ι
  here : F → E →ₗ[ℝ] ℝ
  rise : F → E →ₗ[ℝ] ℝ
  age : F → ℝ

namespace Spline
variable (d : Spline E ι γ F)

/-- The coefficients with `s' > 0` at each event. -/
def range : Set E := {φ | ∀ f, 0 < d.rise f φ}

/-- The log of the intensity at the event `f`: `s + log s' + coef ⬝ z - log t`. -/
noncomputable def eventLog (φ : E) (f : F) : ℝ := d.here f φ + log (d.rise f φ) - d.age f

noncomputable def events (φ : E) : ℝ := ∑ f, d.eventLog φ f

/-- The integrated intensity of a cluster at a frailty of 1. -/
noncomputable def area (φ : E) (g : γ) : ℝ := ∑ i with d.group i = g, exp (d.total i φ)

def count (g : γ) : ℕ := (Finset.univ.filter fun f : F => d.group (d.at f) = g).card

noncomputable def logLik (φ : E) (μ : Measure ℝ) : ℝ := d.events φ + ∑ g, psi μ (d.count g) (d.area φ g)

end Spline

variable (d : Spline E ι γ F)

lemma range_convex : Convex ℝ d.range := by
  intro φ hφ φ' hφ' s t hs ht hst f
  have h1 := hφ f
  have h2 := hφ' f
  rw [map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul]
  exact (convex_Ioi (0 : ℝ)) h1 h2 hs ht hst

lemma range_isOpen : IsOpen d.range := by
  have : d.range = ⋂ f, {φ | 0 < d.rise f φ} := by ext; simp [Spline.range]
  rw [this]
  exact isOpen_iInter_of_finite fun f => isOpen_lt continuous_const (d.rise f).continuous_of_finiteDimensional

lemma events_concave : ConcaveOn ℝ d.range d.events := by
  refine ⟨range_convex d, fun φ hφ φ' hφ' s t hs ht hst => ?_⟩
  simp only [smul_eq_mul]
  unfold Spline.events
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun f _ => ?_
  have h : s * log (d.rise f φ) + t * log (d.rise f φ') ≤ log (s * d.rise f φ + t * d.rise f φ') :=
    strictConcaveOn_log_Ioi.concaveOn.2 (hφ f) (hφ' f) hs ht hst
  simp only [Spline.eventLog, map_add, map_smul, smul_eq_mul]
  have : s * d.age f + t * d.age f = d.age f := by rw [← add_mul, hst, one_mul]
  linarith

lemma area_pos (hw : ∀ g, ∃ i, d.group i = g) (φ : E) (g : γ) : 0 < d.area φ g := by
  obtain ⟨i, hi⟩ := hw g
  exact Finset.sum_pos (fun i _ => exp_pos _) ⟨i, by simp [hi]⟩

lemma log_area_convex (hw : ∀ g, ∃ i, d.group i = g) (g : γ) {φ φ' : E} {s t : ℝ} (hs : 0 ≤ s) (ht : 0 ≤ t)
    (hst : s + t = 1) :
    log (d.area (s • φ + t • φ') g) ≤ s * log (d.area φ g) + t * log (d.area φ' g) := by
  have hA := area_pos d hw φ g
  have hA' := area_pos d hw φ' g
  set c := s * log (d.area φ g) + t * log (d.area φ' g) with hc
  have h : exp (-c) * d.area (s • φ + t • φ') g ≤ 1 := by
    calc _ = ∑ i with d.group i = g, exp (s * (d.total i φ - log (d.area φ g)) + t * (d.total i φ' - log (d.area φ' g))) := by
          rw [Spline.area, Finset.mul_sum]
          refine Finset.sum_congr rfl fun i _ => ?_
          rw [← exp_add, map_add, map_smul, map_smul, smul_eq_mul, smul_eq_mul, hc]; ring_nf
      _ ≤ ∑ i with d.group i = g, (s / d.area φ g * exp (d.total i φ) + t / d.area φ' g * exp (d.total i φ')) := by
          refine Finset.sum_le_sum fun i _ => ?_
          have := convexOn_exp.2 (mem_univ (d.total i φ - log (d.area φ g))) (mem_univ (d.total i φ' - log (d.area φ' g))) hs ht hst
          simp only [smul_eq_mul, exp_sub, exp_log hA, exp_log hA'] at this
          exact this.trans_eq (by ring)
      _ = s / d.area φ g * d.area φ g + t / d.area φ' g * d.area φ' g := by
          rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum]; rfl
      _ = 1 := by field_simp; exact hst
  rw [exp_neg, inv_mul_le_iff₀ (exp_pos _), mul_one] at h
  exact (log_le_log (area_pos d hw _ g) h).trans_eq (log_exp c)

/-- **Theorem 17** of recurrent_frailty.rst: at a given variance the log-likelihood is concave in the
coefficients. -/
theorem recurrent_spline_concave {law : ℝ → Measure ℝ} (hl : Bent law) (hw : ∀ g, ∃ i, d.group i = g) {θ : ℝ}
    (hθ : 0 ≤ θ) : ConcaveOn ℝ d.range fun φ => d.logLik φ (law θ) := by
  refine ⟨range_convex d, fun φ hφ φ' hφ' s t hs ht hst => ?_⟩
  have h0 := (events_concave d).2 hφ hφ' hs ht hst
  have h := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => by
    have h1 := (hl.concave θ hθ (d.count g)).concaveOn.2 (mem_univ (log (d.area φ g))) (mem_univ (log (d.area φ' g))) hs ht hst
    have h2 := (psi_falls (hl.frailty θ hθ) (d.count g)).antitone (log_area_convex d hw g (φ := φ) (φ' := φ') hs ht hst)
    simp only [smul_eq_mul, exp_log (area_pos d hw _ g)] at h1 h2
    exact h1.trans h2
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at h
  simp only [Spline.logLik, smul_eq_mul] at h0 ⊢
  linarith

lemma has_slope {μ : Measure ℝ} (hμ : IsFrailty μ) (hw : ∀ g, ∃ i, d.group i = g) {φ : E} (hφ : φ ∈ d.range) :
    DifferentiableAt ℝ (fun φ => d.logLik φ μ) φ := by
  have lin : ∀ l : E →ₗ[ℝ] ℝ, DifferentiableAt ℝ (fun φ => l φ) φ := fun l => l.toContinuousLinearMap.differentiableAt
  refine DifferentiableAt.add (DifferentiableAt.fun_sum fun f _ => ?_) (DifferentiableAt.fun_sum fun g _ => ?_)
  · exact ((lin _).add ((lin _).log (hφ f).ne')).sub_const _
  · have h1 := (FrailtyDerivative.mass_hasDerivAt hμ (d.count g) (area_pos d hw φ g)).differentiableAt
    have h2 : DifferentiableAt ℝ (fun φ => d.area φ g) φ := DifferentiableAt.fun_sum fun i _ => (lin _).exp
    have h3 : DifferentiableAt ℝ (fun φ => mass μ (d.count g) (d.area φ g)) φ :=
      DifferentiableAt.comp (g := mass μ (d.count g)) (f := fun φ => d.area φ g) φ h1 h2
    exact h3.log (hμ.mass_pos _ (area_pos d hw φ g)).ne'

/-- **Theorem 17, with the first form of Theorem 9**, of recurrent_frailty.rst. -/
theorem recurrent_spline_ceiling {law : ℝ → Measure ℝ} (hl : Bent law) (hw : ∀ g, ∃ i, d.group i = g)
    {r : ℕ} {p : Fin r → E} (hp : ∀ j, p j ∈ d.range) {ω : Fin r → ℝ} (hω : ∀ j, 0 ≤ ω j)
    (hω1 : ∑ j, ω j = 1) {θ₁ : ℝ} (hθ₁ : 0 ≤ θ₁)
    (h0 : ∑ j, ω j • fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) = 0)
    {m : γ → ℝ} (hm : ∀ g, m g = ∑ j, ω j * pull (law θ₁) (d.count g) (d.area (p j) g))
    {T : ℝ} (hT : T = ∑ j, ω j * (d.logLik (p j) (law θ₁) - fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) (p j)))
    {θ : ℝ} {J₁ J : γ → ℝ} (hJ₁ : ∀ g, IsJ law (d.count g) (m g) θ₁ (J₁ g))
    (hJ : ∀ g, IsJ law (d.count g) (m g) θ (J g)) {φ : E} (hφ : φ ∈ d.range) :
    d.logLik φ (law θ) ≤ T + ∑ g, (J g - J₁ g) := by
  have hpos := area_pos d hw
  set G := fun j => fderiv ℝ (fun φ => d.logLik φ (law θ₁)) (p j) with hGd
  have hG : ∀ j, HasFDerivAt (fun φ => d.logLik φ (law θ₁)) (G j) (p j) := fun j =>
    (has_slope d (hl.frailty θ₁ hθ₁) hw (hp j)).hasFDerivAt
  set M : Fin r → γ → ℝ := fun j g => pull (law θ₁) (d.count g) (d.area (p j) g) with hM
  have hM0 : ∀ j g, 0 ≤ M j g := fun j g => by
    have hμ := hl.frailty θ₁ hθ₁
    have h1 := hpos (p j) g
    exact mul_nonneg h1.le (div_nonneg (hμ.mass_pos _ h1).le (hμ.mass_pos _ h1).le)
  set V : Fin r → γ → ℝ := fun j g =>
    psi (law θ₁) (d.count g) (d.area (p j) g) + M j g * log (d.area (p j) g) with hV
  have hVtop : ∀ j g l, psi (law θ₁) (d.count g) (exp l) + M j g * l ≤ V j g := fun j g l => by
    have := psi_highest hl hθ₁ (d.count g) (log (d.area (p j) g)) l
    rwa [exp_log (hpos (p j) g)] at this
  have floor : ∀ j, ConcaveOn ℝ d.range fun φ => d.events φ - ∑ g, M j g * log (d.area φ g) := fun j => by
    refine ⟨range_convex d, fun φ hφ φ' hφ' s t hs ht hst => ?_⟩
    have h1 := (events_concave d).2 hφ hφ' hs ht hst
    have h2 := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) =>
      mul_le_mul_of_nonneg_left (log_area_convex d hw g (φ := φ) (φ' := φ') hs ht hst) (hM0 j g)
    have e : ∑ g, M j g * (s * log (d.area φ g) + t * log (d.area φ' g)) =
        s * ∑ g, M j g * log (d.area φ g) + t * ∑ g, M j g * log (d.area φ' g) := by
      rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
      exact Finset.sum_congr rfl fun g _ => by ring
    rw [e] at h2
    simp only [smul_eq_mul] at h1 ⊢
    linarith
  have plane : ∀ j, d.events φ - ∑ g, M j g * log (d.area φ g) ≤
      d.logLik (p j) (law θ₁) - ∑ g, V j g + G j (φ - p j) := by
    intro j
    have h := below_plane (range_isOpen d) (floor j) (hp j) (hG j) (fun ψ _ => by
      have : ∑ g, (psi (law θ₁) (d.count g) (d.area ψ g) + M j g * log (d.area ψ g)) ≤ ∑ g, V j g :=
        Finset.sum_le_sum fun g _ => by
          have := hVtop j g (log (d.area ψ g))
          rwa [exp_log (hpos ψ g)] at this
      simp only [hV, Finset.sum_add_distrib] at this
      simp only [Spline.logLik]
      linarith) hφ
    refine h.trans (le_of_eq ?_)
    simp only [hV, Spline.logLik, Finset.sum_add_distrib]; ring
  have mixed : d.events φ - ∑ g, m g * log (d.area φ g) ≤ T - ∑ j, ω j * ∑ g, V j g := by
    have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (plane j) (hω j)
    have h2 : ∑ j, ω j * (d.events φ - ∑ g, M j g * log (d.area φ g)) =
        d.events φ - ∑ g, m g * log (d.area φ g) := by
      simp only [mul_sub, Finset.sum_sub_distrib]
      rw [← Finset.sum_mul, hω1, one_mul]
      congr 1
      simp only [Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_congr rfl fun g _ => ?_
      rw [hm, Finset.sum_mul]
      exact Finset.sum_congr rfl fun j _ => by simp only [hM]; ring
    have h3 : ∑ j, ω j * G j φ = 0 := by
      have := congrArg (fun L : E →L[ℝ] ℝ => L φ) h0
      simpa using this
    have e : ∀ j, ω j * (d.logLik (p j) (law θ₁) - ∑ g, V j g + G j (φ - p j)) =
        ω j * (d.logLik (p j) (law θ₁) - G j (p j)) - ω j * ∑ g, V j g + ω j * G j φ := fun j => by
      rw [map_sub]; ring
    simp only [e] at h1
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, h3, add_zero, h2, ← hT] at h1
    exact h1
  have hJV : ∑ g, J₁ g ≤ ∑ j, ω j * ∑ g, V j g := by
    simp only [Finset.mul_sum]
    rw [Finset.sum_comm]
    refine Finset.sum_le_sum fun g _ => (hJ₁ g).2 ?_
    rintro _ ⟨l, rfl⟩
    have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) =>
      mul_le_mul_of_nonneg_left (hVtop j g l) (hω j)
    refine le_trans (le_of_eq ?_) h1
    simp only [mul_add, Finset.sum_add_distrib]
    rw [← Finset.sum_mul, hω1, one_mul, hm, Finset.sum_mul]
    congr 1
    exact Finset.sum_congr rfl fun j _ => by simp only [hM]; ring
  have hlast : ∑ g, (psi (law θ) (d.count g) (d.area φ g) + m g * log (d.area φ g)) ≤ ∑ g, J g :=
    Finset.sum_le_sum fun g _ => by
      have := (hJ g).1 ⟨log (d.area φ g), rfl⟩
      simpa only [exp_log (hpos φ g)] using this
  rw [Finset.sum_add_distrib] at hlast
  rw [Finset.sum_sub_distrib]
  simp only [Spline.logLik]
  linarith

/-- With `G / 2 log θ` added the log-likelihood is concave in the coefficients and the variance. -/
lemma jointly_concave {law : ℝ → Measure ℝ} (hl : Spread law) (hw : ∀ g, ∃ i, d.group i = g) :
    ConcaveOn ℝ (d.range ×ˢ Ioi (0 : ℝ)) fun s : E × ℝ =>
      d.logLik s.1 (law s.2) + Fintype.card γ / 2 * log s.2 := by
  refine ⟨(range_convex d).prod (convex_Ioi 0), ?_⟩
  rintro ⟨φ, θ⟩ ⟨hφ, hθ⟩ ⟨φ', θ'⟩ ⟨hφ', hθ'⟩ s t hs ht hst
  have hθ : 0 < θ := hθ
  have hθ' : 0 < θ' := hθ'
  have hmθ : 0 < s * θ + t * θ' := (convex_Ioi (0 : ℝ)) hθ hθ' hs ht hst
  have h0 := (events_concave d).2 hφ hφ' hs ht hst
  have hterm := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => by
    have h1 := (hl.concave (d.count g)).2 (x := (log (d.area φ g), θ)) ⟨mem_univ _, hθ⟩
      (y := (log (d.area φ' g), θ')) ⟨mem_univ _, hθ'⟩ hs ht hst
    have h2 := (psi_falls (hl.bent.frailty _ hmθ.le) (d.count g)).antitone
      (log_area_convex d hw g (φ := φ) (φ' := φ') hs ht hst)
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, exp_log (area_pos d hw _ g)] at h1 h2
    exact h1.trans (add_le_add_left h2 _)
  have e : ∀ ψ ν, d.logLik ψ (law ν) + Fintype.card γ / 2 * log ν =
      d.events ψ + ∑ g, (psi (law ν) (d.count g) (d.area ψ g) + 1 / 2 * log ν) := fun ψ ν => by
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Spline.logLik]; ring
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, e] at h0 ⊢
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hterm
  linarith

/-- **Theorem 17, with the second form of Theorem 9**, of recurrent_frailty.rst. -/
theorem recurrent_spline_ceiling_plane {law : ℝ → Measure ℝ} (hl : Spread law) (hsm : Smooth law)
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
    have h1 := (has_slope d (hl.bent.frailty θ₁ hθ₁.le) hw (hp j)).hasFDerivAt.add_const (N / 2 * log θ₁)
    have hv : DifferentiableAt ℝ (fun θ => d.logLik (p j) (law θ)) θ₁ :=
      (differentiableAt_const _).add (DifferentiableAt.fun_sum fun g _ => hsm θ₁ hθ₁ _ _ (area_pos d hw _ g))
    have h2 := hv.hasDerivAt.add ((hasDerivAt_log hθ₁.ne').const_mul (N / 2))
    have e : N / 2 * θ₁⁻¹ = N / (2 * θ₁) := by field_simp
    rw [e] at h2
    exact below_two (range_isOpen d) (f := fun φ θ => d.logLik φ (law θ) + N / 2 * log θ)
      (jointly_concave d hl hw) (hp j) hθ₁ h1 h2 hφ hθ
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

end Surpyval.RecurrentFrailtySpline

#print axioms Surpyval.RecurrentFrailtySpline.recurrent_spline_concave
#print axioms Surpyval.RecurrentFrailtySpline.recurrent_spline_ceiling
#print axioms Surpyval.RecurrentFrailtySpline.recurrent_spline_ceiling_plane
