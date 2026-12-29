import SurpyvalProofs.FrailtyCeiling
import SurpyvalProofs.FrailtyNone

/-!
# Shared frailty: the ceiling where the levels can be moved

Theorem 9 of `docs/proofs/frailty.rst` with the two functions of its table, and the second pair for the
inverse Gaussian, in `μ = 1 / θ ^ 2`. They use that one number added to the level of every cause (or to
every log of a Cox baseline's jumps) multiplies every hazard: `HasLevel`.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNone Surpyval.FrailtyGamma Surpyval.FrailtyInvGauss
  Surpyval.FrailtyCeiling

namespace Surpyval.FrailtyLevels

set_option linter.unusedSectionVars false

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- The direction `e` moves the level: it adds 1 to the log of every hazard, and leaves the shapes. -/
structure IsLevel (e : κ → ℝ) : Prop where
  atom : ∀ m, d.y m ⬝ᵥ e = 1
  shape : ∀ k, d.IsShape k → e k = 0

variable {d} {e : κ → ℝ}

lemma IsLevel.range (he : IsLevel d e) {φ : κ → ℝ} (hφ : φ ∈ d.range) (t : ℝ) : φ + t • e ∈ d.range :=
  fun k hk => by simpa [he.shape k hk] using hφ k hk

lemma IsLevel.hazard (he : IsLevel d e) (φ : κ → ℝ) (t : ℝ) (g : γ) :
    d.hazard (φ + t • e) g = exp t * d.hazard φ g := by
  unfold Data.hazard Data.atom
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [dotProduct_add, dotProduct_smul, he.atom, ← exp_add, smul_eq_mul]; ring_nf

lemma IsLevel.failures (he : IsLevel d e) (φ : κ → ℝ) (t : ℝ) :
    d.failures (φ + t • e) = d.failures φ + t * ∑ g, (d.count g : ℝ) := by
  have h1 (f) : d.logShape (φ + t • e) f = d.logShape φ f := by
    cases h : d.shape f with
    | none => simp [Data.logShape, h]
    | some k => simp [Data.logShape, h, he.shape k ⟨f, h⟩]
  have h2 : ∑ g, (d.count g : ℝ) = Fintype.card F := by
    have := Finset.card_eq_sum_card_fiberwise (s := (Finset.univ : Finset F)) (t := Finset.univ)
      (f := fun f => d.group (d.at f)) (fun _ _ => by simp)
    rw [Finset.card_univ] at this
    unfold Data.count; exact_mod_cast this.symm
  unfold Data.failures
  simp only [h1, dotProduct_add, dotProduct_smul, he.atom, smul_eq_mul, mul_one, Finset.sum_add_distrib]
  rw [h2]; simp; ring

variable (d)

/-- `C(ν)` of the table for the gamma, `∑ log (Γ(D + ν) / Γ(ν))`. -/
noncomputable def gammaC (ν : ℝ) : ℝ := ∑ g, log (Gamma (d.count g + ν) / Gamma ν)

/-- The braces of `P(ν)` in the table for the gamma. -/
noncomputable def gammaP (φ : κ → ℝ) (ν : ℝ) : ℝ :=
  d.failures φ - ∑ g, (d.count g + ν) * log (1 + d.hazard φ g)

/-- The braces of `P(ν)` of Theorem 9a for the gamma, for a baseline without a level. -/
noncomputable def gammaP' (φ : κ → ℝ) (ν : ℝ) : ℝ :=
  d.failures φ + ∑ g, (ν * log ν - (d.count g + ν) * log (ν + d.hazard φ g))

lemma gammaC_eq {ν : ℝ} (hν : 0 < ν) : gammaC d ν = ∑ g, ∑ k ∈ Finset.range (d.count g), log (ν + k) := by
  unfold gammaC
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [gamma_ratio hν, log_prod]
  intro k _; positivity

/-- The slope of `C` for the gamma. -/
lemma gammaC_hasDerivAt {ν : ℝ} (hν : 0 < ν) :
    HasDerivAt (gammaC d) (∑ g, ∑ k ∈ Finset.range (d.count g), 1 / (ν + k)) ν := by
  have h : HasDerivAt (fun ν => ∑ g, ∑ k ∈ Finset.range (d.count g), log (ν + k))
      (∑ g, ∑ k ∈ Finset.range (d.count g), 1 / (ν + k)) ν := by
    refine HasDerivAt.fun_sum fun g _ => HasDerivAt.fun_sum fun k _ => ?_
    exact ((hasDerivAt_id' ν).add_const (k : ℝ)).log (by positivity)
  refine h.congr_of_eventuallyEq ?_
  filter_upwards [Ioi_mem_nhds hν] with x hx using gammaC_eq d hx

lemma gammaC_concave : ConcaveOn ℝ (Ioi 0) (gammaC d) := by
  have h (k : ℕ) : ConvexOn ℝ (Ioi 0) fun ν : ℝ => -log (ν + k) := by
    refine ⟨convex_Ioi 0, fun x hx y hy a b ha hb hab => ?_⟩
    have hx : 0 < x := hx
    have hy : 0 < y := hy
    have := strictConcaveOn_log_Ioi.concaveOn.2 (show x + k ∈ Ioi (0 : ℝ) from by simp; positivity)
      (show y + k ∈ Ioi (0 : ℝ) from by simp; positivity) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    have e : a * (x + k) + b * (y + k) = a * x + b * y + k := by
      linear_combination (k : ℝ) * hab
    rw [e] at this; linarith
  have h2 : ConvexOn ℝ (Ioi 0) fun ν : ℝ => 0 + ∑ g, (0 + ∑ k ∈ Finset.range (d.count g), -log (ν + k)) :=
    convexOn_sum_add _ (convex_Ioi 0) 0 fun g _ => convexOn_sum_add _ (convex_Ioi 0) 0 fun k _ => h k
  refine h2.neg.congr fun ν hν => ?_
  rw [gammaC_eq d hν]
  simp [Finset.sum_neg_distrib]

lemma gammaP_convex (φ : κ → ℝ) : ConvexOn ℝ (Ici 0) (gammaP d φ) := by
  refine ⟨convex_Ici 0, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
  simp only [gammaP, smul_eq_mul, add_mul, Finset.sum_add_distrib, ← Finset.mul_sum]
  linear_combination (-(d.failures φ) + ∑ g, (d.count g : ℝ) * log (1 + d.hazard φ g)) * hab

/-- The gamma without a level, *Theorem 9a*: the log-likelihood is `C(ν)` plus the braces. -/
theorem gamma_split_any (φ : κ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    d.logLik φ (gammaLaw (1 / ν)) = gammaC d ν + gammaP' d φ ν := by
  unfold Data.logLik gammaC gammaP'
  have h (g) : psi (gammaLaw (1 / ν)) (d.count g) (d.hazard φ g) =
      log (Gamma (d.count g + ν) / Gamma ν) +
        (ν * log ν - (d.count g + ν) * log (ν + d.hazard φ g)) := by
    have hH := hazard_nonneg d φ g
    have g1 := Gamma_pos_of_pos hν
    have g2 : 0 < Gamma (d.count g + ν) := Gamma_pos_of_pos (by positivity)
    rw [psi, mass_gamma (by positivity) _ hH, one_div_one_div, mul_assoc, log_mul (by positivity) (by positivity),
      log_mul (by positivity) (by positivity), log_rpow hν, log_rpow (by positivity)]
    ring
  simp only [h, Finset.sum_add_distrib]; ring

/-- One group's part of the braces is convex in `ν`, for any number of failures and any hazard from 0. -/
lemma gamma_brace_convex {D H : ℝ} (hD : 0 ≤ D) (hH : 0 ≤ H) :
    ConvexOn ℝ (Ioi 0) fun ν => ν * log ν - (D + ν) * log (ν + H) := by
  have d1 (ν : ℝ) (hν : 0 < ν) : HasDerivAt (fun ν => ν * log ν - (D + ν) * log (ν + H))
      (log ν + 1 - log (ν + H) - (D + ν) / (ν + H)) ν := by
    have a := (hasDerivAt_id' ν).mul (hasDerivAt_log hν.ne')
    have b := ((hasDerivAt_id' ν).const_add D).mul (((hasDerivAt_id' ν).add_const H).log (by positivity))
    refine (a.sub b).congr_deriv ?_
    field_simp; ring
  have d2 (ν : ℝ) (hν : 0 < ν) : HasDerivAt (fun ν => log ν + 1 - log (ν + H) - (D + ν) / (ν + H))
      ((H ^ 2 + ν * D) / (ν * (ν + H) ^ 2)) ν := by
    have a := (hasDerivAt_log hν.ne').add_const 1
    have b := ((hasDerivAt_id' ν).add_const H).log (by positivity)
    have c := ((hasDerivAt_id' ν).const_add D).div ((hasDerivAt_id' ν).add_const H) (by positivity)
    refine ((a.sub b).sub c).congr_deriv ?_
    field_simp; ring
  refine convexOn_of_deriv2_nonneg (convex_Ioi 0) (fun ν hν => (d1 ν hν).continuousAt.continuousWithinAt)
    (fun ν hν => ?_) (fun ν hν => ?_) fun ν hν => ?_
  · rw [interior_Ioi] at hν ⊢; exact (d1 ν hν).differentiableAt.differentiableWithinAt
  · rw [interior_Ioi] at hν ⊢
    have hν : 0 < ν := hν
    refine ((d2 ν hν).differentiableAt.congr_of_eventuallyEq ?_).differentiableWithinAt
    filter_upwards [Ioi_mem_nhds hν] with x hx using (d1 x hx).deriv
  · rw [interior_Ioi] at hν
    have hν : 0 < ν := hν
    have : deriv^[2] (fun ν => ν * log ν - (D + ν) * log (ν + H)) ν =
        (H ^ 2 + ν * D) / (ν * (ν + H) ^ 2) := by
      show deriv (deriv _) ν = _
      rw [← (d2 ν hν).deriv]
      refine Filter.EventuallyEq.deriv_eq ?_
      filter_upwards [Ioi_mem_nhds hν] with x hx using (d1 x hx).deriv
    rw [this]; positivity

/-- The braces of Theorem 9a for the gamma are convex in `ν`. -/
theorem gammaP'_convex (φ : κ → ℝ) : ConvexOn ℝ (Ioi 0) (gammaP' d φ) :=
  convexOn_sum_add _ (convex_Ioi 0) _ fun g _ => gamma_brace_convex (Nat.cast_nonneg _) (hazard_nonneg d φ g)

variable {d}

/-- **Theorem 9** of `frailty.rst`, *the gamma*, with the two functions of its table: with `H` for
`ν H`, which moves the levels by `log ν`, the log-likelihood is `C(ν)` plus the braces. -/
theorem gamma_split (he : IsLevel d e) (φ : κ → ℝ) {ν : ℝ} (hν : 0 < ν) :
    d.logLik (φ + log ν • e) (gammaLaw (1 / ν)) = gammaC d ν + gammaP d φ ν := by
  rw [gamma_split_any d _ hν, gammaP', gammaP, he.failures]
  simp only [he.hazard, exp_log hν]
  have h (g) : ν * log ν - (d.count g + ν) * log (ν + ν * d.hazard φ g) =
      -(log ν * d.count g) - (d.count g + ν) * log (1 + d.hazard φ g) := by
    have hH := hazard_nonneg d φ g
    rw [show ν + ν * d.hazard φ g = ν * (1 + d.hazard φ g) by ring, log_mul hν.ne' (by positivity)]
    ring
  simp only [h, Finset.sum_sub_distrib, Finset.sum_neg_distrib, ← Finset.mul_sum]
  ring

/-- **The Corollary** of Theorem 9 for the gamma: with ceilings `P₁`, `P₂` on the braces at `ν₁ ≥ 0` and
`ν₂`, every log-likelihood at a `ν > 0` between is at most the higher of the two numbers. (`ν₁ = 0` is
the first end of Theorem 10.) -/
theorem gamma_ceiling (he : IsLevel d e) {ν₀ ν₁ ν₂ P₁ P₂ : ℝ} (h₀ : 0 < ν₀) (h₁ : 0 ≤ ν₁)
    (b₁ : ∀ φ ∈ d.range, gammaP d φ ν₁ ≤ P₁) (b₂ : ∀ φ ∈ d.range, gammaP d φ ν₂ ≤ P₂) {ν : ℝ}
    (hν : ν ∈ Icc ν₁ ν₂) (hν0 : 0 < ν) {φ : κ → ℝ} (hφ : φ ∈ d.range) :
    d.logLik φ (gammaLaw (1 / ν)) ≤
      max (P₁ + gammaC d ν₀ + (∑ g, ∑ k ∈ Finset.range (d.count g), 1 / (ν₀ + k)) * (ν₁ - ν₀))
        (P₂ + gammaC d ν₀ + (∑ g, ∑ k ∈ Finset.range (d.count g), 1 / (ν₀ + k)) * (ν₂ - ν₀)) := by
  set φ' := φ + (-log ν) • e
  have hφ' : φ' ∈ d.range := he.range hφ _
  have e1 : φ = φ' + log ν • e := by simp [φ']
  rw [e1, gamma_split he φ' hν0]
  have hle := hν.1.trans hν.2
  -- the tangent is above `C` at `ν`; the rest is the general corollary with the tangent for `C`
  have t := le_tangent (gammaC_concave d) h₀ (gammaC_hasDerivAt d h₀) (show ν ∈ Ioi 0 from hν0)
  set c := ∑ g, ∑ k ∈ Finset.range (d.count g), 1 / (ν₀ + k)
  have q := frailty_corollary (C := fun ν => gammaC d ν₀ + c * (ν - ν₀)) (p := gammaP d φ') (S := univ) (ν₀ := ν₀) (c := c)
    (by
      refine ⟨convex_univ, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
      simp only [smul_eq_mul]; linear_combination (gammaC d ν₀ - c * ν₀) * hab)
    ((gammaP_convex d φ').subset (fun x hx => h₁.trans hx.1) (convex_Icc _ _)) (mem_univ _) (subset_univ _)
    (by simpa using (((hasDerivAt_id' ν₀).sub_const ν₀).const_mul c).const_add (gammaC d ν₀))
    (b₁ φ' hφ') (b₂ φ' hφ') hν
  have q' : gammaC d ν₀ + c * (ν - ν₀) + gammaP d φ' ν ≤ max (P₁ + (gammaC d ν₀ + c * (ν₀ - ν₀)) + c * (ν₁ - ν₀))
      (P₂ + (gammaC d ν₀ + c * (ν₀ - ν₀)) + c * (ν₂ - ν₀)) := q
  rw [sub_self, mul_zero, add_zero] at q'
  linarith

/-! ## The inverse Gaussian in `μ = ν ^ 2` -/

/-- The density of the proof of Theorem 5: the inverse Gaussian law's at a variance without end. -/
noncomputable def halfDensity (y : ℝ) : ℝ := (√(2 * π))⁻¹ * (y * √y)⁻¹ * exp (-(1 / (2 * y)))

/-- The integral of the proof of Theorem 5, over `y`. -/
noncomputable def halfMass (D : ℕ) (T μ : ℝ) : ℝ :=
  ∫ y in Ioi 0, y ^ D * exp (-(y * T)) * halfDensity y * exp (-(μ * (y / 2)))

/-- With `u = ν y` the powers of `ν` leave the integral. -/
lemma mass_half {ν : ℝ} (hν : 0 < ν) (D : ℕ) (H : ℝ) :
    mass (invGaussLaw (1 / ν)) D H = ν ^ D * exp ν * halfMass D (ν * H) (ν ^ 2) := by
  rw [mass, integral_invGauss (by positivity), one_div_one_div]
  have h := integral_comp_mul_left_Ioi (fun u => invGaussDensity ν u * (u ^ D * exp (-(u * H)))) 0 hν
  rw [mul_zero, smul_eq_mul, eq_inv_mul_iff_mul_eq₀ hν.ne'] at h
  rw [← h, halfMass, ← integral_const_mul, ← integral_const_mul]
  refine setIntegral_congr_fun measurableSet_Ioi fun y hy => ?_
  have hy : 0 < y := hy
  have hs := sqrt_pos.mpr hy
  have hsn := sqrt_pos.mpr hν
  have hpi : 0 < √(2 * π) := by positivity
  have hyy : y * √y ≠ 0 := by positivity
  rw [invGaussDensity, ite_eq_left (by positivity), halfDensity, sqrt_div hν.le,
    show (-(3 / 2) : ℝ) = -(1 + 1 / 2) by norm_num, rpow_neg (by positivity), rpow_add (by positivity),
    rpow_one, ← sqrt_eq_rpow, sqrt_mul hν.le,
    show -(ν * (ν * y - 1) ^ 2 / (2 * (ν * y))) = ν + (-(1 / (2 * y)) + -(ν ^ 2 * (y / 2))) by
      field_simp; ring, exp_add, exp_add, mul_pow,
    show -(ν * y * H) = -(y * (ν * H)) by ring]
  field_simp

end Surpyval.FrailtyLevels
