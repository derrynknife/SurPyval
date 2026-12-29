import Mathlib

/-!
# The definitions of the shared frailty fits

Of `docs/proofs/frailty.rst`, section "The likelihood". They are shared with the pages on frailty in
recurrent events.

Units come in groups, and the units of a group share a frailty `u > 0` that multiplies their
hazards. A law of the frailty is a measure on the line (`IsFrailty`): the gamma, the lognormal and
the inverse Gaussian of variance parameter `θ`, each the point 1 at `θ = 0`, and what makes a law a
positive stable one. What a group adds to the likelihood is `mass μ D H`, the mean of
`u ^ D * exp (-(u * H))`, with `D` its failures and `H` its cumulative hazard at a frailty of 1.

The data of a fit are its *atoms*: the cumulative hazard of a group is a sum of exponentials of
linear functions of the parameters (`Data.hazard`), and each failure is one of the atoms of its group.
`Data.logLik` is the log-likelihood of the page.
-/

open MeasureTheory ProbabilityTheory Real Set
open scoped ENNReal NNReal

namespace Surpyval.FrailtyDefinitions

/-! ## The laws -/

/-- What a group of `D` failures and the cumulative hazard `H` adds to the likelihood, for the law `μ`
of the frailty: the mean of `u ^ D * exp (-(u * H))`. -/
noncomputable def mass (μ : Measure ℝ) (D : ℕ) (H : ℝ) : ℝ := ∫ u, u ^ D * exp (-(u * H)) ∂μ

/-- `ψ(D, H)`: the log of what a group adds. -/
noncomputable def psi (μ : Measure ℝ) (D : ℕ) (H : ℝ) : ℝ := log (mass μ D H)

/-- `χ(D, H) = ψ(D, H) + D log H`. -/
noncomputable def chi (μ : Measure ℝ) (D : ℕ) (H : ℝ) : ℝ := psi μ D H + D * log H

/-- A law of a frailty: the whole of it is 1, and it is above 0. -/
structure IsFrailty (μ : Measure ℝ) : Prop where
  prob : IsProbabilityMeasure μ
  pos : ∀ᵐ u ∂μ, 0 < u

/-- The gamma frailty of mean 1 and variance `θ`: shape and rate `ν = 1 / θ`; at `θ = 0` the point 1. -/
noncomputable def gammaLaw (θ : ℝ) : Measure ℝ :=
  if θ = 0 then Measure.dirac 1 else gammaMeasure (1 / θ) (1 / θ)

/-- The lognormal frailty: `exp w`, with `w` normal of mean 0 and variance `θ`. At `θ = 0` Mathlib's
normal law is the point 0, so this is the point 1. -/
noncomputable def lognormalLaw (θ : ℝ) : Measure ℝ := (gaussianReal 0 θ.toNNReal).map exp

/-- The density of the inverse Gaussian frailty of mean 1 and variance `1 / ν`. -/
noncomputable def invGaussDensity (ν u : ℝ) : ℝ :=
  if 0 < u then √(ν / (2 * π)) * u ^ (-(3 / 2) : ℝ) * exp (-(ν * (u - 1) ^ 2 / (2 * u))) else 0

/-- The inverse Gaussian frailty of mean 1 and variance `θ`; at `θ = 0` the point 1. -/
noncomputable def invGaussLaw (θ : ℝ) : Measure ℝ :=
  if θ = 0 then Measure.dirac 1
  else volume.withDensity fun u => ENNReal.ofReal (invGaussDensity (1 / θ) u)

/-- What makes a law the positive stable one with `α = 1 - θ`: `E[exp (-(s u))] = exp (-s ^ α)`. -/
structure IsPositiveStable (α : ℝ) (μ : Measure ℝ) : Prop extends IsFrailty μ where
  laplace : ∀ s : ℝ, 0 ≤ s → ∫ u, exp (-(u * s)) ∂μ = exp (-s ^ α)

/-! ## The data and the likelihood -/

/-- The data of a fit. `κ` are the coordinates of the parameters `φ`, `ι` the atoms, `γ` the groups and
`F` the failures. The atom `m` has the hazard `exp (y m ⬝ᵥ φ + o m)`; the failure `f` is the atom
`at f`, and `shape f` is the coordinate of the shape of its cause, for a cause with one. -/
structure Data (κ ι γ F : Type*) where
  y : ι → κ → ℝ
  o : ι → ℝ
  group : ι → γ
  «at» : F → ι
  shape : F → Option κ

namespace Data

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- The hazard of an atom at a frailty of 1. -/
noncomputable def atom (φ : κ → ℝ) (m : ι) : ℝ := exp (d.y m ⬝ᵥ φ + d.o m)

/-- `H_g`: the cumulative hazard of a group at a frailty of 1. -/
noncomputable def hazard (φ : κ → ℝ) (g : γ) : ℝ := ∑ m with d.group m = g, d.atom φ m

/-- `D_g`: the failures of a group. -/
def count (g : γ) : ℕ := (Finset.univ.filter fun f : F => d.group (d.at f) = g).card

/-- The log of the shape of a failure's cause; 0 for a cause without one. -/
noncomputable def logShape (φ : κ → ℝ) (f : F) : ℝ := (d.shape f).elim 0 fun k => log (φ k)

/-- The coordinates that are shapes: those of the causes that some unit failed from. -/
def IsShape (k : κ) : Prop := ∃ f, d.shape f = some k

/-- The range of the parameters: every shape is above 0. -/
def range : Set (κ → ℝ) := {φ | ∀ k, d.IsShape k → 0 < φ k}

/-- What the failures add but for the frailties. -/
noncomputable def failures (φ : κ → ℝ) : ℝ := ∑ f, (d.y (d.at f) ⬝ᵥ φ + d.logShape φ f)

/-- The log-likelihood at the law `μ` of the frailty. -/
noncomputable def logLik (φ : κ → ℝ) (μ : Measure ℝ) : ℝ :=
  d.failures φ + ∑ g, psi μ (d.count g) (d.hazard φ g)

/-- The atoms span the space of the parameters. -/
def Spans : Prop := ∀ v : κ → ℝ, (∀ m, d.y m ⬝ᵥ v = 0) → v = 0

/-- The direction `v` *separates*. -/
def Separates (v : κ → ℝ) : Prop :=
  (∀ f, d.y (d.at f) ⬝ᵥ v = 0) ∧ (∀ m, d.y m ⬝ᵥ v ≤ 0) ∧ (∀ k, d.IsShape k → 0 ≤ v k) ∧
    ((∃ k, d.IsShape k ∧ 0 < v k) ∨ ∃ m, d.y m ⬝ᵥ v < 0)

/-- The direction `v` is *gathering*. -/
def Gathers (v : κ → ℝ) : Prop :=
  (∀ k, d.IsShape k → 0 ≤ v k) ∧ (∃ k, d.IsShape k ∧ 0 < v k) ∧
    ∀ f m, d.group m = d.group (d.at f) → d.y m ⬝ᵥ v ≤ d.y (d.at f) ⬝ᵥ v

end Data

/-! ## What every law does -/

section mass

variable {μ : Measure ℝ}

lemma pow_mul_exp_le (D : ℕ) {u H : ℝ} (hu : 0 ≤ u) (hH : 0 < H) :
    u ^ D * exp (-(u * H)) ≤ D.factorial / H ^ D := by
  have h1 : (u * H) ^ D / D.factorial ≤ exp (u * H) :=
    pow_div_factorial_le_exp _ (by positivity) D
  have h2 : (0 : ℝ) < D.factorial := by positivity
  rw [div_le_iff₀ h2, mul_pow] at h1
  rw [le_div_iff₀ (by positivity), exp_neg, mul_assoc, mul_comm (exp _)⁻¹, ← mul_assoc,
    ← div_eq_mul_inv, div_le_iff₀ (exp_pos _)]
  linarith

lemma IsFrailty.integrable (h : IsFrailty μ) (D : ℕ) {H : ℝ} (hH : 0 < H) :
    Integrable (fun u => u ^ D * exp (-(u * H))) μ := by
  have := h.prob
  refine Integrable.of_bound (by fun_prop) (D.factorial / H ^ D : ℝ) ?_
  filter_upwards [h.pos] with u hu
  rw [Real.norm_of_nonneg (by positivity)]
  exact pow_mul_exp_le D hu.le hH

lemma IsFrailty.integrable_zero (h : IsFrailty μ) {H : ℝ} (hH : 0 ≤ H) :
    Integrable (fun u => u ^ 0 * exp (-(u * H))) μ := by
  have := h.prob
  refine Integrable.of_bound (by fun_prop) 1 ?_
  filter_upwards [h.pos] with u hu
  rw [Real.norm_of_nonneg (by positivity), pow_zero, one_mul]
  exact exp_le_one_iff.mpr (by nlinarith)

lemma IsFrailty.integral_pos (h : IsFrailty μ) {q : ℝ → ℝ} (hq : Integrable q μ)
    (hp : ∀ u, 0 < u → 0 < q u) : 0 < ∫ u, q u ∂μ := by
  have := h.prob
  refine (integral_pos_iff_support_of_nonneg_ae ?_ hq).mpr ?_
  · filter_upwards [h.pos] with u hu using (hp u hu).le
  · have : μ (Function.support q) = 1 := by
      rw [prob_compl_eq_zero_iff₀ (hq.aestronglyMeasurable.nullMeasurableSet_support) |>.symm]
      refine measure_mono_null ?_ (ae_iff.mp h.pos)
      intro u hu hu'
      exact hu (hp u hu').ne'
    rw [this]; exact one_pos

/-- What a group adds is above 0. -/
lemma IsFrailty.mass_pos (h : IsFrailty μ) (D : ℕ) {H : ℝ} (hH : 0 < H) : 0 < mass μ D H :=
  h.integral_pos (h.integrable D hH) fun u hu => by positivity

lemma IsFrailty.mass_zero_pos (h : IsFrailty μ) {H : ℝ} (hH : 0 ≤ H) : 0 < mass μ 0 H :=
  h.integral_pos (h.integrable_zero hH) fun u hu => by positivity

/-- What a group adds falls strictly with its cumulative hazard. -/
lemma IsFrailty.mass_lt (h : IsFrailty μ) (D : ℕ) {H H' : ℝ} (hH : 0 < H) (hHH : H < H') :
    mass μ D H' < mass μ D H := by
  rw [← sub_pos, mass, mass, ← integral_sub (h.integrable D hH) (h.integrable D (hH.trans hHH))]
  refine h.integral_pos ((h.integrable D hH).sub (h.integrable D (hH.trans hHH))) fun u hu => ?_
  have : exp (-(u * H')) < exp (-(u * H)) := exp_lt_exp.mpr (by nlinarith)
  have := mul_lt_mul_of_pos_left this (pow_pos hu D)
  simpa using this

lemma IsFrailty.psi_lt (h : IsFrailty μ) (D : ℕ) {H H' : ℝ} (hH : 0 < H) (hHH : H < H') :
    psi μ D H' < psi μ D H :=
  log_lt_log (h.mass_pos D (hH.trans hHH)) (h.mass_lt D hH hHH)

lemma isFrailty_dirac : IsFrailty (Measure.dirac 1) :=
  ⟨inferInstance, by rw [ae_dirac_eq]; exact (one_pos : (0 : ℝ) < 1)⟩

/-- Without a frailty a group adds `exp (-H)`. -/
lemma mass_dirac (D : ℕ) (H : ℝ) : mass (Measure.dirac 1) D H = exp (-H) := by
  simp [mass]

lemma gammaLaw_zero : gammaLaw 0 = Measure.dirac 1 := by simp [gammaLaw]

lemma invGaussLaw_zero : invGaussLaw 0 = Measure.dirac 1 := by simp [invGaussLaw]

lemma lognormalLaw_zero : lognormalLaw 0 = Measure.dirac 1 := by
  simp [lognormalLaw, measurable_exp]

lemma measurable_gammaPDF' (a r : ℝ) : Measurable (gammaPDF a r) :=
  (measurable_gammaPDFReal a r).ennreal_ofReal

lemma gammaLaw_isFrailty {θ : ℝ} (hθ : 0 ≤ θ) : IsFrailty (gammaLaw θ) := by
  rcases hθ.eq_or_lt with rfl | h
  · rw [gammaLaw_zero]; exact isFrailty_dirac
  · have hν : 0 < 1 / θ := by positivity
    rw [gammaLaw, ite_eq_right h.ne']
    refine ⟨isProbabilityMeasure_gammaMeasure hν hν, ?_⟩
    rw [gammaMeasure, ae_withDensity_iff (measurable_gammaPDF' _ _)]
    have h0 : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
    filter_upwards [h0] with u hu hu'
    by_contra hn
    exact hu' (gammaPDF_of_neg (lt_of_le_of_ne (not_lt.mp hn) hu))

lemma lognormalLaw_isFrailty (θ : ℝ) : IsFrailty (lognormalLaw θ) := by
  refine ⟨(Measure.isProbabilityMeasure_map_iff (by fun_prop)).mpr inferInstance, ?_⟩
  rw [lognormalLaw, ae_map_iff (by fun_prop) measurableSet_Ioi]
  exact ae_of_all _ exp_pos

/-- What a group adds with a lognormal frailty, over the log `w` of the frailty. -/
lemma mass_lognormal (θ : ℝ) (D : ℕ) (H : ℝ) :
    mass (lognormalLaw θ) D H =
      ∫ w, exp (D * w - H * exp w) ∂(gaussianReal 0 θ.toNNReal) := by
  rw [mass, lognormalLaw, integral_map (by fun_prop) (by fun_prop)]
  congr 1; ext w
  rw [← exp_natCast_mul, ← exp_add]; ring_nf

/-- **Theorem 9a**, its first line in `frailty.rst`, *the gamma*. What a group adds with a gamma
frailty: `Γ(D + ν) / Γ(ν) ν ^ ν (ν + H) ^ -(D + ν)`, with `ν = 1 / θ`. -/
theorem mass_gamma {θ : ℝ} (hθ : 0 < θ) (D : ℕ) {H : ℝ} (hH : 0 ≤ H) :
    mass (gammaLaw θ) D H = Gamma (D + 1 / θ) / Gamma (1 / θ) * (1 / θ) ^ (1 / θ) *
      (1 / θ + H) ^ (-(D + 1 / θ)) := by
  set ν := 1 / θ with hν
  have hν0 : 0 < ν := by positivity
  rw [mass, gammaLaw, ite_eq_right hθ.ne', ← hν, gammaMeasure,
    integral_withDensity_eq_integral_toReal_smul (measurable_gammaPDF' _ _) (by simp [gammaPDF])]
  have e : ∀ u ∈ Ioi (0 : ℝ), (gammaPDF ν ν u).toReal • (u ^ D * exp (-(u * H))) =
      ν ^ ν / Gamma ν * (u ^ (D + ν - 1) * exp (-((ν + H) * u))) := by
    intro u hu
    have hu : 0 < u := hu
    rw [gammaPDF, gammaPDFReal, ite_eq_left hu.le, ENNReal.toReal_ofReal (by positivity), smul_eq_mul,
      show (D + ν - 1 : ℝ) = (ν - 1) + D by ring, rpow_add hu, rpow_natCast,
      show -((ν + H) * u) = -(ν * u) + -(u * H) by ring, exp_add]
    ring
  have z : ∀ u ∉ Ioi (0 : ℝ), u ≠ 0 → (gammaPDF ν ν u).toReal • (u ^ D * exp (-(u * H))) = 0 := by
    intro u hu h0
    rw [gammaPDF_of_neg (lt_of_le_of_ne (not_lt.mp hu) h0)]; simp
  rw [← setIntegral_eq_integral_of_ae_compl_eq_zero (s := Ioi (0 : ℝ)) (by
      have h0 : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
      filter_upwards [h0] with u hu hn using z u hn hu),
    setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul,
    integral_rpow_mul_exp_neg_mul_Ioi (by positivity) (by positivity),
    rpow_neg (by positivity), one_div, inv_rpow (by positivity)]
  ring

end mass

#print axioms mass_gamma

end Surpyval.FrailtyDefinitions
