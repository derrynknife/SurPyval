import SurpyvalProofs.RecurrentFrailtyConcave
import SurpyvalProofs.FrailtyDerivative

/-!
# Recurrent events with a frailty: one ceiling for every variance

Theorem 9 of `recurrent_frailty.rst`, both forms. The first is for every law of the frailty that is
`Bent` (all three); the second for the log-normal and the inverse Gaussian.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCeiling Surpyval.FrailtyConcave
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyCeiling

/-! ## The pull of a cluster -/

/-- `A E[u | data]`: the integrated intensity of a cluster times the mean of its frailty given its `n`
events. The page's `m`. -/
noncomputable def pull (μ : Measure ℝ) (n : ℕ) (A : ℝ) : ℝ := A * (mass μ (n + 1) A / mass μ n A)

/-- `- pull` is the slope of what a cluster adds in the log of its integrated intensity. -/
lemma psi_slope {μ : Measure ℝ} (hμ : IsFrailty μ) (n : ℕ) (l : ℝ) :
    HasDerivAt (fun l => psi μ n (exp l)) (-pull μ n (exp l)) l := by
  have h := ((FrailtyDerivative.mass_hasDerivAt hμ n (exp_pos l)).log (hμ.mass_pos n (exp_pos l)).ne').comp l
    (Real.hasDerivAt_exp l)
  have e : -pull μ n (exp l) = -mass μ (n + 1) (exp l) / mass μ n (exp l) * exp l := by
    unfold pull; ring
  rw [e]; exact h

/-- What a cluster adds, with `m l` for its own `m`, is highest where it is. -/
lemma psi_highest {law : ℝ → Measure ℝ} (hl : Bent law) {θ : ℝ} (hθ : 0 ≤ θ) (n : ℕ) (l₀ l : ℝ) :
    psi (law θ) n (exp l) + pull (law θ) n (exp l₀) * l ≤
      psi (law θ) n (exp l₀) + pull (law θ) n (exp l₀) * l₀ := by
  have := FrailtyCeiling.le_tangent (hl.concave θ hθ n).concaveOn (mem_univ l₀)
    (psi_slope (hl.frailty θ hθ) n l₀) (mem_univ l)
  linarith

/-- `J` is `J(n, m, θ)` of Lemma 3: the supremum of `ψ(n, exp l, θ) + m l` over `l`. -/
def IsJ (law : ℝ → Measure ℝ) (n : ℕ) (m θ J : ℝ) : Prop :=
  IsLUB (range fun l => psi (law θ) n (exp l) + m * l) J

/-! ## A tangent plane -/

section plane

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- Let `K` be concave and `K - f` lowest at `p`, where `f` has the slope `G`. Then `K` is below the plane
through its value at `p` with the slope `G`. (The page takes the slope of `K` itself.) -/
lemma below_plane {S : Set E} (hS : IsOpen S) {K f : E → ℝ} (hK : ConcaveOn ℝ S K) {p : E} (hp : p ∈ S)
    {G : E →L[ℝ] ℝ} (hf : HasFDerivAt f G p) (hlow : ∀ x ∈ S, K p - f p ≤ K x - f x) {x : E} (hx : x ∈ S) :
    K x ≤ K p + G (x - p) := by
  -- the slope of `f` along the line, from the left
  have h1 : HasDerivAt (fun t : ℝ => p + t • (p - x)) ((1 : ℝ) • (p - x)) 0 :=
    ((hasDerivAt_id' (0 : ℝ)).smul_const (p - x)).const_add p
  have h0 : p = p + (0 : ℝ) • (p - x) := by rw [zero_smul, add_zero]
  have h2 : HasDerivAt (fun t : ℝ => f (p + t • (p - x))) (G ((1 : ℝ) • (p - x))) 0 :=
    HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) hf h1 h0
  have h3 := (hasDerivAt_iff_tendsto_slope.1 h2).mono_left
    (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
  have hin : ∀ᶠ t in 𝓝[>] (0 : ℝ), p + t • (p - x) ∈ S := by
    refine nhdsWithin_le_nhds (h1.continuousAt (hS.mem_nhds ?_))
    show p + (0 : ℝ) • (p - x) ∈ S
    rwa [← h0]
  have h4 : G ((1 : ℝ) • (p - x)) ≤ K p - K x := by
    refine le_of_tendsto h3 ?_
    filter_upwards [hin, self_mem_nhdsWithin] with t ht ht0
    have ht0 : (0 : ℝ) < t := ht0
    have hc := hK.2 ht hx (show 0 ≤ 1 / (1 + t) by positivity) (show 0 ≤ t / (1 + t) by positivity)
      (by field_simp)
    have hmid : (1 / (1 + t)) • (p + t • (p - x)) + (t / (1 + t)) • x = p := by
      rw [smul_add, smul_smul, smul_sub]
      have e1 : 1 / (1 + t) * t = t / (1 + t) := by ring
      rw [e1, add_assoc, sub_add_cancel, ← add_smul]
      have e2 : 1 / (1 + t) + t / (1 + t) = 1 := by field_simp
      rw [e2, one_smul]
    rw [hmid] at hc
    simp only [smul_eq_mul] at hc
    have hl := hlow _ ht
    rw [slope_def_field, sub_zero, ← h0, div_le_iff₀ ht0]
    have hc' : K (p + t • (p - x)) + t * K x ≤ (1 + t) * K p := by
      have := mul_le_mul_of_nonneg_left hc (show 0 ≤ 1 + t by positivity)
      have e : (1 + t) * (1 / (1 + t) * K (p + t • (p - x)) + t / (1 + t) * K x) =
          K (p + t • (p - x)) + t * K x := by field_simp
      linarith
    nlinarith
  rw [one_smul] at h4
  have h5 : G (x - p) = -G (p - x) := by rw [← map_neg, neg_sub]
  linarith

end plane

/-! ## Theorem 9, the first form -/

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

lemma events_add (φ x : E) : d.events (φ + x) = d.events φ + d.events x := by
  unfold Watch.events
  rw [← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun f _ => lin_add d φ x _ _

lemma events_smul (t : ℝ) (x : E) : d.events (t • x) = t * d.events x := by
  unfold Watch.events
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun f _ => lin_smul d t x _ _

/-- The events' part less each cluster's `m` times the log of its integrated intensity is concave. -/
lemma floor_concave {m : γ → ℝ} (hm : ∀ g, 0 ≤ m g) :
    ConcaveOn ℝ d.range fun φ => d.events φ - ∑ g, m g * log (d.area φ g) := by
  refine ⟨range_convex d, fun φ hφ φ' hφ' s t hs ht hst => ?_⟩
  have h : ∑ g, m g * log (d.area (s • φ + t • φ') g) ≤
      s * ∑ g, m g * log (d.area φ g) + t * ∑ g, m g * log (d.area φ' g) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun g _ => ?_
    have := (recurrent_log_area_convex d g).2 hφ hφ' hs ht hst
    simp only [smul_eq_mul] at this
    nlinarith [mul_le_mul_of_nonneg_left this (hm g)]
  simp only [smul_eq_mul, events_add, events_smul]
  linarith

/-- **Theorem 9, the first form**, of recurrent_frailty.rst. The points `p j` with weights `ω j` whose
slopes `G j` at the variance `θ₁` cancel give one ceiling for every variance `θ`. `T` is the height of
the mixed planes, `m g` the mixed pulls, and `J₁ g` and `J g` are `J(n g, m g, ·)` at `θ₁` and `θ`. -/
theorem recurrent_ceiling {law : ℝ → Measure ℝ} (hl : Bent law) (hw : ∀ g, ∃ i, d.group i = g)
    {r : ℕ} {p : Fin r → E} (hp : ∀ j, p j ∈ d.range) {ω : Fin r → ℝ} (hω : ∀ j, 0 ≤ ω j)
    (hω1 : ∑ j, ω j = 1) {θ₁ : ℝ} (hθ₁ : 0 ≤ θ₁) {G : Fin r → E →L[ℝ] ℝ}
    (hG : ∀ j, HasFDerivAt (fun φ => d.logLik φ (law θ₁)) (G j) (p j)) (h0 : ∑ j, ω j • G j = 0)
    {m : γ → ℝ} (hm : ∀ g, m g = ∑ j, ω j * pull (law θ₁) (d.count g) (d.area (p j) g))
    {T : ℝ} (hT : T = ∑ j, ω j * (d.logLik (p j) (law θ₁) - G j (p j)))
    {θ : ℝ} {J₁ J : γ → ℝ} (hJ₁ : ∀ g, IsJ law (d.count g) (m g) θ₁ (J₁ g))
    (hJ : ∀ g, IsJ law (d.count g) (m g) θ (J g)) {φ : E} (hφ : φ ∈ d.range) :
    d.logLik φ (law θ) ≤ T + ∑ g, (J g - J₁ g) := by
  have hpos : ∀ ψ ∈ d.range, ∀ g, 0 < d.area ψ g := fun ψ hψ g => by
    obtain ⟨i, rfl⟩ := hw g; exact area_pos_of_window d hψ i
  set M : Fin r → γ → ℝ := fun j g => pull (law θ₁) (d.count g) (d.area (p j) g) with hM
  have hM0 : ∀ j g, 0 ≤ M j g := fun j g => by
    have hμ := hl.frailty θ₁ hθ₁
    have h1 := hpos _ (hp j) g
    exact mul_nonneg h1.le (div_nonneg (hμ.mass_pos _ h1).le (hμ.mass_pos _ h1).le)
  -- what a cluster has at its own point
  set V : Fin r → γ → ℝ := fun j g =>
    psi (law θ₁) (d.count g) (d.area (p j) g) + M j g * log (d.area (p j) g) with hV
  have hVtop : ∀ j g l, psi (law θ₁) (d.count g) (exp l) + M j g * l ≤ V j g := fun j g l => by
    have := psi_highest hl hθ₁ (d.count g) (log (d.area (p j) g)) l
    rwa [exp_log (hpos _ (hp j) g)] at this
  -- the planes
  have plane : ∀ j, d.events φ - ∑ g, M j g * log (d.area φ g) ≤
      d.logLik (p j) (law θ₁) - ∑ g, V j g + G j (φ - p j) := by
    intro j
    have h := below_plane (range_isOpen d) (floor_concave d (hM0 j)) (hp j) (hG j) (fun ψ hψ => by
      have : ∑ g, (psi (law θ₁) (d.count g) (d.area ψ g) + M j g * log (d.area ψ g)) ≤ ∑ g, V j g :=
        Finset.sum_le_sum fun g _ => by
          have := hVtop j g (log (d.area ψ g))
          rwa [exp_log (hpos ψ hψ g)] at this
      simp only [hV, Finset.sum_add_distrib] at this
      simp only [Watch.logLik]
      linarith) hφ
    refine h.trans (le_of_eq ?_)
    simp only [hV, Watch.logLik, Finset.sum_add_distrib]; ring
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
    have h4 : ∑ j, ω j * (d.logLik (p j) (law θ₁) - ∑ g, V j g + G j (φ - p j)) =
        T - ∑ j, ω j * ∑ g, V j g := by
      have e : ∀ j, ω j * (d.logLik (p j) (law θ₁) - ∑ g, V j g + G j (φ - p j)) =
          ω j * (d.logLik (p j) (law θ₁) - G j (p j)) - ω j * ∑ g, V j g + ω j * G j φ := fun j => by
        rw [map_sub]; ring
      simp only [e]
      rw [Finset.sum_add_distrib, Finset.sum_sub_distrib, h3, add_zero, hT]
    rw [h2, h4] at h1; exact h1
  -- `J` is convex in `m`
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
      simpa only [exp_log (hpos φ hφ g)] using this
  rw [Finset.sum_add_distrib] at hlast
  rw [Finset.sum_sub_distrib]
  simp only [Watch.logLik]
  linarith

end Surpyval.RecurrentFrailtyCeiling

#print axioms Surpyval.RecurrentFrailtyCeiling.recurrent_ceiling
