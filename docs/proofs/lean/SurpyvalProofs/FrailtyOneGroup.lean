import SurpyvalProofs.FrailtyLevels
import SurpyvalProofs.FrailtyExists

/-!
# Shared frailty: one group

Theorem 6 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyExists Surpyval.FrailtyLevels

namespace Surpyval.FrailtyOneGroup

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ] {d : Data κ ι γ F}

lemma pow_exp_lt {D : ℕ} (hD : 0 < D) {z : ℝ} (hz : 0 < z) :
    z ^ D * exp (-z) ≤ D ^ D * exp (-(D : ℝ)) ∧ (z ≠ D → z ^ D * exp (-z) < D ^ D * exp (-(D : ℝ))) := by
  have D0 : (0 : ℝ) < D := by exact_mod_cast hD
  have e (x : ℝ) (hx : 0 < x) : x ^ D * exp (-x) = exp (D * log x - x) := by
    rw [sub_eq_add_neg, exp_add, mul_comm (D : ℝ), exp_mul, exp_log hx, rpow_natCast]
  rw [e z hz, e D D0]
  have k : D * log z - z = D * log D - D + D * (log (z / D) - (z / D - 1)) := by
    rw [log_div hz.ne' D0.ne']; field_simp; ring
  have q : 0 < z / D := by positivity
  constructor
  · refine exp_le_exp.mpr ?_
    have := log_le_sub_one_of_pos q
    have := mul_nonneg D0.le (show 0 ≤ (z / D - 1) - log (z / D) by linarith)
    linarith
  · intro hne
    refine exp_lt_exp.mpr ?_
    have := log_lt_sub_one_of_pos q (by rw [Ne, div_eq_one_iff_eq D0.ne']; exact hne)
    have := mul_pos D0 (show 0 < (z / D - 1) - log (z / D) by linarith)
    linarith

/-- For a law that is not one point, what a group adds beside the split form is lower than without a frailty, at some
hazard. -/
lemma chi_lt_none {μ : Measure ℝ} (hμ : IsFrailty μ) (hp : ∀ a, μ {a} ≠ 1) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    ∃ H', 0 < H' ∧ chi μ D H < chi (Measure.dirac 1) D H' := by
  have := hμ.prob
  have cd (H' : ℝ) (h : 0 < H') : chi (Measure.dirac 1) D H' = log (H' ^ D * exp (-H')) := by
    rw [chi, psi, mass_dirac, log_mul (pow_pos h D).ne' (exp_pos _).ne', log_exp, log_pow]; ring
  have ce : chi μ D H = log (∫ u, (u * H) ^ D * exp (-(u * H)) ∂μ) := by
    have e : ∫ u, (u * H) ^ D * exp (-(u * H)) ∂μ = mass μ D H * H ^ D := by
      rw [mass, ← integral_mul_const]; congr 1; ext u; ring
    rw [e, log_mul (hμ.mass_pos D hH).ne' (pow_pos hH D).ne', log_pow]; rfl
  have i : Integrable (fun u => (u * H) ^ D * exp (-(u * H))) μ :=
    ((hμ.integrable D hH).mul_const (H ^ D)).congr (ae_of_all _ fun u => by ring)
  have p : 0 < ∫ u, (u * H) ^ D * exp (-(u * H)) ∂μ := hμ.integral_pos i fun u hu => by positivity
  rcases Nat.eq_zero_or_pos D with rfl | hD
  · -- a group without a failure: a lower hazard is better
    simp only [pow_zero, one_mul] at ce p i cd
    have h1 : ∫ u, exp (-(u * H)) ∂μ < 1 := by
      have : 0 < ∫ u, (1 - exp (-(u * H))) ∂μ := hμ.integral_pos ((integrable_const _).sub i) fun u hu => by
        rw [sub_pos]; exact exp_lt_one_iff.mpr (by have := mul_pos hu hH; linarith)
      rw [integral_sub (integrable_const _) i] at this
      simp at this; linarith
    have h2 : log (∫ u, exp (-(u * H)) ∂μ) < 0 := log_neg p h1
    refine ⟨-log (∫ u, exp (-(u * H)) ∂μ) / 2, by linarith, ?_⟩
    rw [ce, cd _ (by linarith), log_exp]; linarith
  · have D0 : (0 : ℝ) < D := by exact_mod_cast hD
    refine ⟨D, D0, ?_⟩
    rw [ce, cd _ D0]
    refine log_lt_log p ?_
    set M := (D : ℝ) ^ D * exp (-(D : ℝ))
    have im : Integrable (fun u => M - (u * H) ^ D * exp (-(u * H))) μ := (integrable_const _).sub i
    have pos : 0 < ∫ u, (M - (u * H) ^ D * exp (-(u * H))) ∂μ := by
      rw [integral_pos_iff_support_of_nonneg_ae ?_ im]
      · refine pos_iff_ne_zero.mpr fun h0 => hp (D / H) ?_
        have h3 : ∀ᵐ u ∂μ, u = D / H := by
          have h4 : ∀ᵐ u ∂μ, u ∉ Function.support fun u => M - (u * H) ^ D * exp (-(u * H)) := measure_eq_zero_iff_ae_notMem.mp h0
          filter_upwards [h4, hμ.pos] with u hu hu0
          by_contra hne
          have : u * H ≠ D := fun h => hne (by rw [← h]; field_simp)
          have := (pow_exp_lt hD (mul_pos hu0 hH)).2 this
          exact hu (by rw [Function.mem_support]; linarith)
        exact (mem_ae_iff_prob_eq_one (measurableSet_singleton _)).mp h3
      · filter_upwards [hμ.pos] with u hu
        have := (pow_exp_lt hD (mul_pos hu hH)).1
        simp only [Pi.zero_apply]; linarith
    rw [integral_sub (integrable_const _) i] at pos
    simp at pos; linarith

/-- Theorem 6 for any law of the frailty that is not one point. -/
theorem one_group {e : κ → ℝ} (he : IsLevel d e) {g₀ : γ} (hg : ∀ g, g = g₀) [Nonempty ι] {μ : Measure ℝ}
    (hμ : IsFrailty μ) (hp : ∀ a, μ {a} ≠ 1) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    ∃ φ' ∈ d.range, d.logLik φ μ < d.logLik φ' (Measure.dirac 1) := by
  obtain ⟨m⟩ := ‹Nonempty ι›
  have H0 : 0 < d.hazard φ g₀ := by rw [← hg (d.group m)]; exact hazard_pos_of_atom d φ m
  obtain ⟨H', h1, h2⟩ := chi_lt_none hμ hp (d.count g₀) H0
  refine ⟨φ + log (H' / d.hazard φ g₀) • e, he.range hφ _, ?_⟩
  have hH : d.hazard (φ + log (H' / d.hazard φ g₀) • e) g₀ = H' := by
    rw [he.hazard, exp_log (by positivity)]; field_simp
  have uni : (Finset.univ : Finset γ) = {g₀} := by ext g; simp [hg g]
  rw [logLik_split, logLik_split, uni, Finset.sum_singleton, Finset.sum_singleton, hH]
  have shares : ∑ f, (d.logShape (φ + log (H' / d.hazard φ g₀) • e) f + share d (φ + log (H' / d.hazard φ g₀) • e) f) =
      ∑ f, (d.logShape φ f + share d φ f) := by
    refine Finset.sum_congr rfl fun f _ => ?_
    have s1 : d.logShape (φ + log (H' / d.hazard φ g₀) • e) f = d.logShape φ f := by
      unfold Data.logShape
      cases h : d.shape f with
      | none => rfl
      | some k => simp [he.shape k ⟨f, h⟩]
    rw [s1]
    unfold share
    rw [he.hazard, log_mul (exp_pos _).ne' (by rw [hg (d.group (d.at f))]; exact H0.ne'), log_exp, dotProduct_add,
      dotProduct_smul, he.atom, smul_eq_mul, mul_one]; ring
  rw [shares]; linarith

lemma gamma_no_point {θ : ℝ} (hθ : 0 < θ) (a : ℝ) : gammaLaw θ {a} ≠ 1 := by
  rw [gammaLaw, ite_eq_right hθ.ne', gammaMeasure, withDensity_apply _ (measurableSet_singleton a)]; simp

lemma invGauss_no_point {θ : ℝ} (hθ : 0 < θ) (a : ℝ) : invGaussLaw θ {a} ≠ 1 := by
  rw [invGaussLaw, ite_eq_right hθ.ne', withDensity_apply _ (measurableSet_singleton a)]; simp

lemma lognormal_no_point {θ : ℝ} (hθ : 0 < θ) (a : ℝ) : lognormalLaw θ {a} ≠ 1 := by
  rw [lognormalLaw, Measure.map_apply (by fun_prop) (measurableSet_singleton a)]
  have hv : θ.toNNReal ≠ 0 := by simpa using hθ
  have := nullSingletonClass_gaussianReal (μ := 0) hv
  have sub : (exp ⁻¹' {a}).Subsingleton := fun x hx y hy => exp_injective (by rw [hx, hy])
  rw [sub.measure_zero]; simp

/-- A law with the transform `exp (-s ^ α)`, `0 < α < 1`, is not one point. -/
lemma stable_no_point {α : ℝ} (h0 : 0 < α) (h1 : α < 1) {μ : Measure ℝ} (hμ : IsPositiveStable α μ) (a : ℝ) :
    μ {a} ≠ 1 := by
  intro h
  have := hμ.prob
  have ae : ∀ᵐ u ∂μ, u = a := (mem_ae_iff_prob_eq_one (measurableSet_singleton a)).mpr h
  have tr (s : ℝ) (hs : 0 ≤ s) : a * s = s ^ α := by
    have e := hμ.laplace s hs
    have : ∫ u, exp (-(u * s)) ∂μ = exp (-(a * s)) := by
      rw [integral_congr_ae (g := fun _ => exp (-(a * s))) (by filter_upwards [ae] with u hu; rw [hu])]; simp
    rw [this] at e
    linarith [exp_injective e]
  have a1 := tr 1 zero_le_one
  have a2 := tr 2 zero_le_two
  rw [one_rpow, mul_one] at a1
  rw [a1, one_mul] at a2
  have : (2 : ℝ) ^ α < 2 ^ (1 : ℝ) := rpow_lt_rpow_of_exponent_lt one_lt_two h1
  rw [rpow_one] at this; linarith

/-- **Theorem 6** of `frailty.rst`. *(One group.)* With one group and any of the four laws, all parameters with a variance
above 0 (an `α` below 1 for the positive stable) are lower than some parameters without a frailty, which is the law
of the point 1. -/
theorem frailty_one_group {e : κ → ℝ} (he : IsLevel d e) {g₀ : γ} (hg : ∀ g, g = g₀) [Nonempty ι] {φ : κ → ℝ}
    (hφ : φ ∈ d.range) :
    (∀ θ, 0 < θ → ∃ φ' ∈ d.range, d.logLik φ (gammaLaw θ) < d.logLik φ' (Measure.dirac 1)) ∧
    (∀ θ, 0 < θ → ∃ φ' ∈ d.range, d.logLik φ (lognormalLaw θ) < d.logLik φ' (Measure.dirac 1)) ∧
    (∀ θ, 0 < θ → ∃ φ' ∈ d.range, d.logLik φ (invGaussLaw θ) < d.logLik φ' (Measure.dirac 1)) ∧
    ∀ α μ, 0 < α → α < 1 → IsPositiveStable α μ → ∃ φ' ∈ d.range, d.logLik φ μ < d.logLik φ' (Measure.dirac 1) :=
  ⟨fun _ hθ => one_group he hg (gammaLaw_isFrailty hθ.le) (gamma_no_point hθ) hφ,
    fun θ hθ => one_group he hg (lognormalLaw_isFrailty θ) (lognormal_no_point hθ) hφ,
    fun _ hθ => one_group he hg (FrailtyInvGauss.invGaussLaw_isFrailty hθ.le) (invGauss_no_point hθ) hφ,
    fun _ _ h0 h1 hμ => one_group he hg hμ.toIsFrailty (stable_no_point h0 h1 hμ) hφ⟩

#print axioms frailty_one_group

end Surpyval.FrailtyOneGroup
