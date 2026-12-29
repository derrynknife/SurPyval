import SurpyvalProofs.RecurrentFrailtyCeiling

/-!
# Recurrent events with a frailty: the ceiling that is a tangent plane in the variance too

Theorem 9 of `recurrent_frailty.rst`, the second form, for the log-normal and the inverse Gaussian
frailty: with `G / 2 log θ` added the log-likelihood is concave in the parameters and the variance
together.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCeiling Surpyval.FrailtyConcave
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtyCeiling

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtySpread

/-! ## `q w / θ` is convex in `(w, θ)` -/

/-- `q w / θ` is convex in `w` and `θ > 0` together. -/
def Wide (q : ℝ → ℝ) : Prop := ∀ x y θ θ' a b : ℝ, 0 < θ → 0 < θ' → 0 < a → 0 < b → a + b = 1 →
  q (a * x + b * y) / (a * θ + b * θ') ≤ a * (q x / θ) + b * (q y / θ')

lemma wide_of_square {q h : ℝ → ℝ} (hq : ∀ w, q w = h w ^ 2) (h0 : ∀ w, 0 ≤ h w)
    (hc : ConvexOn ℝ univ h) : Wide q := by
  intro x y θ θ' a b hθ hθ' ha hb hab
  have h1 := hc.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
  simp only [smul_eq_mul] at h1
  have h2 : 0 < a * θ + b * θ' := by positivity
  rw [hq, hq, hq, div_le_iff₀ h2]
  have h3 : h (a * x + b * y) ^ 2 ≤ (a * h x + b * h y) ^ 2 := pow_le_pow_left₀ (h0 _) h1 2
  refine h3.trans ?_
  have e : (a * (h x ^ 2 / θ) + b * (h y ^ 2 / θ')) * (a * θ + b * θ') - (a * h x + b * h y) ^ 2 =
      a * b * (h x * θ' - h y * θ) ^ 2 / (θ * θ') := by field_simp; ring
  have : 0 ≤ a * b * (h x * θ' - h y * θ) ^ 2 / (θ * θ') := by positivity
  linarith

lemma lognormal_wide : Wide fun w => w ^ 2 / 2 := by
  refine wide_of_square (h := fun w => |w| / √2) (fun w => ?_) (fun w => by positivity) ?_
  · rw [div_pow, sq_abs, sq_sqrt (by norm_num)]
  · refine ⟨convex_univ, fun x _ y _ a b ha hb _ => ?_⟩
    simp only [smul_eq_mul]
    have := abs_add_le (a * x) (b * y)
    rw [abs_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hb] at this
    calc |a * x + b * y| / √2 ≤ (a * |x| + b * |y|) / √2 := by gcongr
      _ = _ := by ring

lemma sinh_convex : ConvexOn ℝ (Ici 0) sinh := by
  refine MonotoneOn.convexOn_of_deriv (convex_Ici 0) continuous_sinh.continuousOn
    differentiable_sinh.differentiableOn ?_
  rw [interior_Ici, Real.deriv_sinh]
  intro x hx y hy h
  have hx : 0 < x := hx
  have hy : 0 < y := hy
  exact cosh_le_cosh.2 (by rwa [abs_of_pos hx, abs_of_pos hy])

lemma invGauss_wide : Wide fun w => cosh w - 1 := by
  refine wide_of_square (h := fun w => √2 * sinh (|w| / 2)) (fun w => ?_) (fun w => ?_) ?_
  · have h1 : cosh w = 2 * sinh (|w| / 2) ^ 2 + 1 := by
      have h2 := cosh_two_mul (|w| / 2)
      have h3 := cosh_sq (|w| / 2)
      rw [show 2 * (|w| / 2) = |w| by ring, cosh_abs] at h2
      linarith
    rw [mul_pow, sq_sqrt (by norm_num), h1]; ring
  · have := sinh_nonneg_iff.2 (show 0 ≤ |w| / 2 by positivity)
    positivity
  · refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    have h1 := abs_add_le (a * x) (b * y)
    rw [abs_mul, abs_mul, abs_of_nonneg ha, abs_of_nonneg hb] at h1
    have h2 : sinh (|a * x + b * y| / 2) ≤ sinh (a * (|x| / 2) + b * (|y| / 2)) :=
      sinh_le_sinh.2 (by linarith)
    have h3 := sinh_convex.2 (show 0 ≤ |x| / 2 by positivity : |x| / 2 ∈ Ici (0 : ℝ))
      (show 0 ≤ |y| / 2 by positivity : |y| / 2 ∈ Ici (0 : ℝ)) ha hb hab
    simp only [smul_eq_mul] at h3
    calc √2 * sinh (|a * x + b * y| / 2) ≤ √2 * (a * sinh (|x| / 2) + b * sinh (|y| / 2)) := by
          gcongr; exact h2.trans h3
      _ = _ := by ring

/-- What the log-normal and the inverse Gaussian share: a density `exp (r w - q w / θ) / √(2 π θ)` of
the log of the frailty, with `q w / θ` convex in `(w, θ)`. -/
structure Spread (law : ℝ → Measure ℝ) : Prop where
  bent : Bent law
  concave : ∀ n : ℕ, ConcaveOn ℝ (univ ×ˢ Ioi (0 : ℝ)) fun s : ℝ × ℝ =>
    psi (law s.2) n (exp s.1) + 1 / 2 * log s.2

lemma spread_of_mixes {law : ℝ → Measure ℝ} {r q : ℝ → ℝ} (hb : Bent law)
    (hM : Mixes law (fun ν => 1 / 2 * log ν - 1 / 2 * log (2 * π)) r q) (hB : Bends r q) (hw : Wide q) :
    Spread law := by
  refine ⟨hb, fun n => ⟨convex_univ.prod (convex_Ioi 0), ?_⟩⟩
  -- the integral at one point
  have split : ∀ l θ : ℝ, 0 < θ → Integrable (fun w => exp (n * w - exp (w + l) + r w - q w / θ)) ∧
      psi (law θ) n (exp l) + 1 / 2 * log θ =
        log (∫ w, exp (n * w - exp (w + l) + r w - q w / θ)) - 1 / 2 * log (2 * π) := by
    intro l θ hθ
    have hν : 0 < 1 / θ := by positivity
    have hL := likely_exact n (exp_pos l)
    have hf : (fun w => (exp w) ^ n * exp (-(exp w * exp l)) * exp (r w) * exp (-(1 / θ * q w))) =
        fun w => exp (n * w - exp (w + l) + r w - q w / θ) := by
      ext w; rw [← exp_natCast_mul, ← exp_add, ← exp_add, ← exp_add, ← exp_add]; ring_nf
    have hi := hM.integrable (1 / θ) hν _ (hL.integrable (hM.frailty (1 / (1 / θ)) (by positivity)))
    simp only [hf] at hi
    refine ⟨hi, ?_⟩
    have h1 := hM.mean (1 / θ) hν fun u => u ^ n * exp (-(u * exp l))
    have hp := hM.inner_pos hL hν
    simp only [FrailtyCeiling.inner, hf] at h1 hp
    rw [one_div_one_div] at h1
    rw [psi, mass, h1, log_mul (exp_pos _).ne' hp.ne', log_exp, one_div θ, log_inv]
    ring
  rintro ⟨l, θ⟩ ⟨-, hθ⟩ ⟨l', θ'⟩ ⟨-, hθ'⟩ a b ha hb hab
  have hθ : 0 < θ := hθ
  have hθ' : 0 < θ' := hθ'
  rcases ha.eq_or_lt with rfl | ha
  · have : b = 1 := by linarith
    subst this; simp
  rcases hb.eq_or_lt with rfl | hb
  · have : a = 1 := by linarith
    subst this; simp
  have hm : 0 < a * θ + b * θ' := by positivity
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
  rw [(split _ _ hθ).2, (split _ _ hθ').2, (split _ _ hm).2]
  have hcr := hB.cr
  have hcq := hB.cq
  have key := (log_integral_exp (by fun_prop) (by fun_prop) (split l θ hθ).1 (split l' θ' hθ').1
    (split (a * l + b * l') _ hm).1 ha hb hab fun x y => by
      have h1 := convexOn_exp.2 (mem_univ (x + l)) (mem_univ (y + l')) ha.le hb.le hab
      simp only [smul_eq_mul] at h1
      have h2 := hw x y θ θ' a b hθ hθ' ha hb hab
      have h3 := hB.linear x y a b hab
      rw [show a * x + b * y + (a * l + b * l') = a * (x + l) + b * (y + l') by ring, h3]
      linarith).1
  have : a * (1 / 2 * log (2 * π)) + b * (1 / 2 * log (2 * π)) = 1 / 2 * log (2 * π) := by
    rw [← add_mul, hab, one_mul]
  linarith

theorem recurrent_lognormal_spread : Spread lognormalLaw :=
  spread_of_mixes recurrent_lognormal_bent lognormal_mixes lognormal_bends lognormal_wide

theorem recurrent_invGauss_spread : Spread invGaussLaw :=
  spread_of_mixes recurrent_invGauss_bent invGauss_mixes invGauss_bends invGauss_wide

/-! ## Theorem 9, the second form -/

variable {E ι γ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] (d : Watch E ι γ F)

/-- With `G / 2 log θ` added the log-likelihood is concave in the parameters and the variance. -/
theorem recurrent_jointly_concave {law : ℝ → Measure ℝ} (hl : Spread law) (hw : ∀ g, ∃ i, d.group i = g) :
    ConcaveOn ℝ (d.range ×ˢ Ioi (0 : ℝ)) fun s : E × ℝ =>
      d.logLik s.1 (law s.2) + Fintype.card γ / 2 * log s.2 := by
  refine ⟨(range_convex d).prod (convex_Ioi 0), ?_⟩
  rintro ⟨φ, θ⟩ ⟨hφ, hθ⟩ ⟨φ', θ'⟩ ⟨hφ', hθ'⟩ s t hs ht hst
  have hθ : 0 < θ := hθ
  have hθ' : 0 < θ' := hθ'
  have hm := range_convex d hφ hφ' hs ht hst
  have hmθ : 0 < s * θ + t * θ' := (convex_Ioi (0 : ℝ)) hθ hθ' hs ht hst
  have hμ := hl.bent.frailty _ hmθ.le
  have pos : ∀ ψ ∈ d.range, ∀ g, 0 < d.area ψ g := fun ψ hψ g => by
    obtain ⟨i, rfl⟩ := hw g; exact area_pos_of_window d hψ i
  have hterm := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => by
    have h1 := (hl.concave (d.count g)).2 (x := (log (d.area φ g), θ)) ⟨mem_univ _, hθ⟩
      (y := (log (d.area φ' g), θ')) ⟨mem_univ _, hθ'⟩ hs ht hst
    have h2 := (psi_falls hμ (d.count g)).antitone ((recurrent_log_area_convex d g).2 hφ hφ' hs ht hst)
    simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, exp_log (pos _ hφ g), exp_log (pos _ hφ' g),
      exp_log (pos _ hm g)] at h1 h2
    exact h1.trans (add_le_add_left h2 _)
  have e : ∀ ψ ν, d.logLik ψ (law ν) + Fintype.card γ / 2 * log ν =
      d.events ψ + ∑ g, (psi (law ν) (d.count g) (d.area ψ g) + 1 / 2 * log ν) := fun ψ ν => by
    rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul, Watch.logLik]; ring
  simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, e, events_add, events_smul]
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at hterm
  linarith

/-- A concave function is below its tangent plane. -/
lemma plane_of_concave {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] {S : Set X} (hS : IsOpen S)
    {f : X → ℝ} (hf : ConcaveOn ℝ S f) {p x : X} (hp : p ∈ S) (hx : x ∈ S) {G : X →L[ℝ] ℝ}
    (hG : HasFDerivAt f G p) : f x ≤ f p + G (x - p) := below_plane hS hf hp hG (fun _ _ => by rw [sub_self, sub_self]) hx

lemma log_snd (N : ℝ) (x : E) {θ : ℝ} (hθ : 0 < θ) : HasFDerivAt (fun s : E × ℝ => N / 2 * log s.2)
    ((N / 2 * θ⁻¹) • ContinuousLinearMap.snd ℝ E ℝ) (x, θ) :=
  HasDerivAt.comp_hasFDerivAt (x, θ) (h₂ := fun t : ℝ => N / 2 * log t)
    ((hasDerivAt_log hθ.ne').const_mul (N / 2)) hasFDerivAt_snd

/-- **Theorem 9, the second form**, of recurrent_frailty.rst, for the log-normal and the inverse Gaussian
frailty (`Spread`). `c j` is the slope of `L` in the variance at `p j` and `θ₁`. -/
theorem recurrent_ceiling_plane {law : ℝ → Measure ℝ} (hl : Spread law) (hw : ∀ g, ∃ i, d.group i = g)
    {r : ℕ} {p : Fin r → E} (hp : ∀ j, p j ∈ d.range) {ω : Fin r → ℝ} (hω : ∀ j, 0 ≤ ω j)
    (hω1 : ∑ j, ω j = 1) {θ₁ : ℝ} (hθ₁ : 0 < θ₁) {G : Fin r → E →L[ℝ] ℝ} {c : Fin r → ℝ}
    (hG : ∀ j, HasFDerivAt (fun s : E × ℝ => d.logLik s.1 (law s.2))
      ((G j).coprod (c j • ContinuousLinearMap.id ℝ ℝ)) (p j, θ₁)) (h0 : ∑ j, ω j • G j = 0)
    {T : ℝ} (hT : T = ∑ j, ω j * (d.logLik (p j) (law θ₁) - G j (p j)))
    {σ : ℝ} (hσ : σ = ∑ j, ω j * c j + Fintype.card γ / (2 * θ₁)) {θ : ℝ} (hθ : 0 < θ) {φ : E}
    (hφ : φ ∈ d.range) :
    d.logLik φ (law θ) ≤ T + σ * (θ - θ₁) - Fintype.card γ / 2 * log (θ / θ₁) := by
  set N : ℝ := (Fintype.card γ : ℝ) with hN
  have plane : ∀ j, d.logLik φ (law θ) + N / 2 * log θ ≤ d.logLik (p j) (law θ₁) + N / 2 * log θ₁ +
      (G j (φ - p j) + c j * (θ - θ₁) + N / (2 * θ₁) * (θ - θ₁)) := by
    intro j
    have h2 : HasFDerivAt (fun s : E × ℝ => d.logLik s.1 (law s.2) + N / 2 * log s.2)
        ((G j).coprod (c j • ContinuousLinearMap.id ℝ ℝ) + (N / 2 * θ₁⁻¹) • ContinuousLinearMap.snd ℝ E ℝ)
        (p j, θ₁) := (hG j).add (log_snd N (p j) hθ₁)
    have h3 := plane_of_concave ((range_isOpen d).prod isOpen_Ioi) (recurrent_jointly_concave d hl hw)
      (p := (p j, θ₁)) (x := (φ, θ)) ⟨hp j, hθ₁⟩ ⟨hφ, hθ⟩ h2
    have e : ((G j).coprod (c j • ContinuousLinearMap.id ℝ ℝ) +
        (N / 2 * θ₁⁻¹) • ContinuousLinearMap.snd ℝ E ℝ) ((φ, θ) - (p j, θ₁)) =
        (G j (φ - p j) + c j * (θ - θ₁)) + N / 2 * θ₁⁻¹ * (θ - θ₁) := rfl
    rw [e] at h3
    refine h3.trans (le_of_eq ?_)
    have e2 : N / (2 * θ₁) = N / 2 * θ₁⁻¹ := by field_simp
    rw [e2]
  have h1 := Finset.sum_le_sum fun j (_ : j ∈ Finset.univ) => mul_le_mul_of_nonneg_left (plane j) (hω j)
  rw [← Finset.sum_mul, hω1, one_mul] at h1
  have h3 : ∑ j, ω j * G j φ = 0 := by
    have := congrArg (fun L : E →L[ℝ] ℝ => L φ) h0
    simpa using this
  have e : ∀ j, ω j * (d.logLik (p j) (law θ₁) + N / 2 * log θ₁ +
      (G j (φ - p j) + c j * (θ - θ₁) + N / (2 * θ₁) * (θ - θ₁))) =
      ω j * (d.logLik (p j) (law θ₁) - G j (p j)) + ω j * G j φ + ω j * c j * (θ - θ₁) +
        ω j * (N / 2 * log θ₁ + N / (2 * θ₁) * (θ - θ₁)) := fun j => by rw [map_sub]; ring
  simp only [e, Finset.sum_add_distrib, ← Finset.sum_mul, h3, hω1] at h1
  rw [log_div hθ.ne' hθ₁.ne', hσ, hT]
  linarith

end Surpyval.RecurrentFrailtySpread

#print axioms Surpyval.RecurrentFrailtySpread.recurrent_lognormal_spread
#print axioms Surpyval.RecurrentFrailtySpread.recurrent_invGauss_spread
#print axioms Surpyval.RecurrentFrailtySpread.recurrent_jointly_concave
#print axioms Surpyval.RecurrentFrailtySpread.recurrent_ceiling_plane
