/-
The joint model of markers and a lifetime (docs/proofs/degradation_joint.rst,
"Joint models"): its data, its parameters and its likelihood.
-/
import Mathlib.Probability.Distributions.Gaussian.Multivariate
import Mathlib.Analysis.SpecialFunctions.Pow.Real
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

namespace Surpyval.DegradationJointModel

open MeasureTheory ProbabilityTheory Matrix WithLp
open scoped ENNReal NNReal BigOperators MatrixOrder

/-- How the marker acts on the life: it multiplies the hazard, or it speeds up the clock. -/
inductive JointWay
  | hazard
  | clock

/-- One reading of a marker: the marker's name, the row of the varying path parameters (of all
markers side by side), that of the common ones (the shifts by covariates among them), the value. -/
structure JointReading (ι κ μ : Type*) where
  marker : μ
  own : ι → ℝ
  shared : κ → ℝ
  value : ℝ

/-- What is known of an item's life: failed at a known age, by a known failure mode or by one
that is not known; failed after `l` and by `u` (`l = 0`: found failed at `u`); running at `s`.
(An item running at `s` that is in the data only because it failed by `r` is `between s r none`.) -/
inductive JointLife (ο : Type*)
  | failed (t : ℝ) (mode : Option ο)
  | between (l u : ℝ) (mode : Option ο)
  | running (s : ℝ)

/-- An item. `own` and `shared` are what the hazard follows (`l`: a link, such as the value of a
path, its slope, the area under it, each with or without a lag): at the age `t` it is
`own l t ⬝ θ + shared l t ⬝ C`. -/
structure JointItem (ι κ μ ρ Λ ζ ο : Type*) where
  n : ℕ
  reading : Fin n → JointReading ι κ μ
  /-- 1 and the covariates that shift the means of the varying path parameters -/
  who : ρ → ℝ
  /-- the covariates of the hazard -/
  covariate : ζ → ℝ
  own : Λ → ℝ → ι → ℝ
  shared : Λ → ℝ → κ → ℝ
  life : JointLife ο
  /-- the age at which the item came under observation, 0 without late entry -/
  entry : ℝ
  /-- the age by which it had to fail to be in the data, if there is one -/
  untl : Option ℝ

/-- The parameters. -/
structure JointParameters (ι κ μ ρ Λ ζ ο : Type*) where
  /-- `B`: the means of the varying path parameters are `B z` -/
  mean : Matrix ι ρ ℝ
  /-- `𝒟`, their covariance -/
  cov : Matrix ι ι ℝ
  /-- `C`, the common path parameters -/
  shared : κ → ℝ
  /-- `σ`, of every marker -/
  noise : μ → ℝ
  /-- `α`, `β`, the hazard's covariates' coefficients and those of the links, of every mode -/
  scale : ο → ℝ
  shape : ο → ℝ
  effect : ο → ζ → ℝ
  link : ο → Λ → ℝ

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο]

/-- The parameters of the model: a covariance that is not singular, `σ`, `α` and `β` above 0. -/
structure JointParameters.Inside (p : JointParameters ι κ μ ρ Λ ζ ο) : Prop where
  cov : p.cov.PosDef
  noise : ∀ l, 0 < p.noise l
  scale : ∀ o, 0 < p.scale o
  shape : ∀ o, 0 < p.shape o

/-- The parameters of the model with the singular covariances. -/
structure JointParameters.Valid (p : JointParameters ι κ μ ρ Λ ζ ο) : Prop where
  cov : p.cov.PosSemidef
  noise : ∀ l, 0 < p.noise l
  scale : ∀ o, 0 < p.scale o
  shape : ∀ o, 0 < p.shape o

omit [Fintype ι] [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] [DecidableEq ι] in
theorem JointParameters.Inside.valid {p : JointParameters ι κ μ ρ Λ ζ ο} (h : p.Inside) :
    p.Valid :=
  ⟨h.cov.posSemidef, h.noise, h.scale, h.shape⟩

/-- A Weibull law's cumulative hazard at `t`, with the exponent `η` that changes with the age. -/
noncomputable def jointCum (w : JointWay) (α β : ℝ) (η : ℝ → ℝ) (t : ℝ) : ℝ :=
  match w with
  | .hazard => ∫ x in (0 : ℝ)..t, β * α ^ (-β) * x ^ (β - 1) * Real.exp (η x)
  | .clock => ((∫ x in (0 : ℝ)..t, Real.exp (η x)) / α) ^ β

/-- Its hazard at `t`. -/
noncomputable def jointHaz (w : JointWay) (α β : ℝ) (η : ℝ → ℝ) (t : ℝ) : ℝ :=
  match w with
  | .hazard => β * α ^ (-β) * t ^ (β - 1) * Real.exp (η t)
  | .clock =>
    β * α ^ (-β) * (∫ x in (0 : ℝ)..t, Real.exp (η x)) ^ (β - 1) * Real.exp (η t)

/-- The survival to `t`, given the exponents of the modes. -/
noncomputable def jointSurv (w : JointWay) (α β : ο → ℝ) (η : ο → ℝ → ℝ) (t : ℝ) : ℝ :=
  Real.exp (-∑ o, jointCum w (α o) (β o) (η o) t)

/-- What the life of an item adds, given its paths. -/
noncomputable def jointLifeTerm (w : JointWay) (α β : ο → ℝ) (η : ο → ℝ → ℝ) : JointLife ο → ℝ
  | .failed t (some o) => jointHaz w (α o) (β o) (η o) t * jointSurv w α β η t
  | .failed t none => (∑ o, jointHaz w (α o) (β o) (η o) t) * jointSurv w α β η t
  | .between l u (some o) =>
    ∫ x in l..u, jointHaz w (α o) (β o) (η o) x * jointSurv w α β η x
  | .between l u none => jointSurv w α β η l - jointSurv w α β η u
  | .running s => jointSurv w α β η s

/-- The chance of being in the data, given the paths. -/
noncomputable def jointInData (w : JointWay) (α β : ο → ℝ) (η : ο → ℝ → ℝ) (e : ℝ) :
    Option ℝ → ℝ
  | none => jointSurv w α β η e
  | some r => jointSurv w α β η e - jointSurv w α β η r

/-- The exponent of mode `o`'s hazard at the age `t`, given the varying path parameters `θ`. -/
noncomputable def jointExponent (p : JointParameters ι κ μ ρ Λ ζ ο)
    (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) (o : ο) (t : ℝ) : ℝ :=
  p.effect o ⬝ᵥ i.covariate
    + ∑ l, p.link o l * (i.own l t ⬝ᵥ θ + i.shared l t ⬝ᵥ p.shared)

/-- The density of an item's readings, given its varying path parameters. -/
noncomputable def jointReadings (p : JointParameters ι κ μ ρ Λ ζ ο)
    (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) : ℝ :=
  ∏ j, gaussianPDFReal ((i.reading j).own ⬝ᵥ θ + (i.reading j).shared ⬝ᵥ p.shared)
    (p.noise (i.reading j).marker ^ 2).toNNReal (i.reading j).value

/-- The law of an item's varying path parameters. -/
noncomputable def jointPaths (p : JointParameters ι κ μ ρ Λ ζ ο)
    (i : JointItem ι κ μ ρ Λ ζ ο) : Measure (EuclideanSpace ℝ ι) :=
  multivariateGaussian (toLp 2 (p.mean *ᵥ i.who)) p.cov

/-- The chance (density) of an item's readings and life. -/
noncomputable def jointSeen (w : JointWay) (p : JointParameters ι κ μ ρ Λ ζ ο)
    (i : JointItem ι κ μ ρ Λ ζ ο) : ℝ≥0∞ :=
  ∫⁻ θ, ENNReal.ofReal (jointReadings p i θ *
    jointLifeTerm w p.scale p.shape (jointExponent p i θ) i.life) ∂(jointPaths p i)

/-- The chance that the item is in the data. -/
noncomputable def jointChance (w : JointWay) (p : JointParameters ι κ μ ρ Λ ζ ο)
    (i : JointItem ι κ μ ρ Λ ζ ο) : ℝ≥0∞ :=
  ∫⁻ θ, ENNReal.ofReal (jointInData w p.scale p.shape (jointExponent p i θ) i.entry i.untl)
    ∂(jointPaths p i)

/-- The likelihood of the joint model, `L`. -/
noncomputable def jointLikelihood {I : Type*} [Fintype I] (w : JointWay)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (p : JointParameters ι κ μ ρ Λ ζ ο) : ℝ≥0∞ :=
  ∏ i, jointSeen w p (d i) / jointChance w p (d i)

/-- A life that makes sense: ages at least 0, a failure above 0, an interval that is one. -/
def LifeSound {ο : Type*} : JointLife ο → Prop
  | .failed t _ => 0 < t
  | .between l u _ => 0 ≤ l ∧ l < u
  | .running s => 0 ≤ s

/-- An item's record makes sense. -/
structure JointItem.Sound (i : JointItem ι κ μ ρ Λ ζ ο) : Prop where
  life : LifeSound i.life
  entry : 0 ≤ i.entry
  untl : ∀ r, i.untl = some r → 0 ≤ r

/-! ### First facts -/

theorem jointCum_nonneg (w : JointWay) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (η : ℝ → ℝ) {t : ℝ}
    (ht : 0 ≤ t) : 0 ≤ jointCum w α β η t := by
  cases w
  · refine intervalIntegral.integral_nonneg ht fun x hx => ?_
    have := hx.1
    positivity
  · have : 0 ≤ ∫ x in (0 : ℝ)..t, Real.exp (η x) :=
      intervalIntegral.integral_nonneg ht fun x _ => (Real.exp_pos _).le
    simp only [jointCum]
    positivity

theorem jointHaz_nonneg (w : JointWay) {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) (η : ℝ → ℝ) {t : ℝ}
    (ht : 0 ≤ t) : 0 ≤ jointHaz w α β η t := by
  cases w
  · simp only [jointHaz]
    positivity
  · have : 0 ≤ ∫ x in (0 : ℝ)..t, Real.exp (η x) :=
      intervalIntegral.integral_nonneg ht fun x _ => (Real.exp_pos _).le
    simp only [jointHaz]
    positivity

theorem jointSurv_pos (w : JointWay) (α β : ο → ℝ) (η : ο → ℝ → ℝ) (t : ℝ) :
    0 < jointSurv w α β η t := Real.exp_pos _

theorem jointSurv_le_one (w : JointWay) {α β : ο → ℝ} (hα : ∀ o, 0 < α o) (hβ : ∀ o, 0 < β o)
    (η : ο → ℝ → ℝ) {t : ℝ} (ht : 0 ≤ t) : jointSurv w α β η t ≤ 1 := by
  rw [jointSurv, Real.exp_le_one_iff, neg_nonpos]
  exact Finset.sum_nonneg fun o _ => jointCum_nonneg w (hα o) (hβ o) _ ht

instance (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο) :
    IsProbabilityMeasure (jointPaths p i) := by
  unfold jointPaths; infer_instance

/-- The chance of being in the data is at most 1. -/
theorem jointChance_le_one (w : JointWay) {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid)
    {i : JointItem ι κ μ ρ Λ ζ ο} (hi : i.Sound) : jointChance w p i ≤ 1 := by
  calc jointChance w p i ≤ ∫⁻ _, 1 ∂(jointPaths p i) := by
        refine lintegral_mono fun θ => ENNReal.ofReal_le_one.2 ?_
        have h := jointSurv_le_one w hp.scale hp.shape (jointExponent p i θ) hi.entry
        cases hu : i.untl with
        | none => simpa [jointInData] using h
        | some r =>
          have := jointSurv_pos w p.scale p.shape (jointExponent p i θ) r
          simp only [jointInData]
          linarith
    _ = 1 := by simp

/-- Late entry and right truncation only divide by a number that is at most 1. -/
theorem jointSeen_le (w : JointWay) {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid)
    {i : JointItem ι κ μ ρ Λ ζ ο} (hi : i.Sound) :
    jointSeen w p i ≤ jointSeen w p i / jointChance w p i := by
  calc jointSeen w p i = jointSeen w p i / 1 := by simp
    _ ≤ _ := ENNReal.div_le_div_left (jointChance_le_one w hp hi) _

theorem prod_jointSeen_le {I : Type*} [Fintype I] (w : JointWay)
    {d : I → JointItem ι κ μ ρ Λ ζ ο} (hd : ∀ i, (d i).Sound)
    {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : p.Valid) :
    ∏ i, jointSeen w p (d i) ≤ jointLikelihood w d p :=
  Finset.prod_le_prod fun i _ => jointSeen_le w hp (hd i)

/-! ### The law of the paths by independent standard normal numbers -/

/-- `k` independent standard normal numbers. -/
noncomputable abbrev independents (γ : Type*) [Fintype γ] : Measure (γ → ℝ) :=
  Measure.pi fun _ => gaussianReal 0 1

/-- A normal law with the covariance `A Aᵀ` is that of `m + A x`, `x` independent standard normal
numbers. -/
theorem multivariateGaussian_eq_map (m : ι → ℝ) (A : Matrix ι ι ℝ) :
    multivariateGaussian (toLp 2 m) (A * Aᵀ)
      = (independents ι).map fun x => toLp 2 (m + A *ᵥ x) := by
  have hS : (A * Aᵀ).PosSemidef := by
    simpa using Matrix.posSemidef_self_mul_conjTranspose A
  have h1 : (fun x : ι → ℝ => toLp 2 (m + A *ᵥ x))
      = (fun x : EuclideanSpace ℝ ι => toLp 2 m + x) ∘ (toEuclideanCLM (𝕜 := ℝ) A)
        ∘ (toLp 2 : (ι → ℝ) → EuclideanSpace ℝ ι) := by
    ext x i; simp
  rw [h1, ← Measure.map_map (by fun_prop) (by fun_prop),
    ← Measure.map_map (by fun_prop) (by fun_prop), map_pi_eq_stdGaussian]
  apply Measure.ext_of_charFun (E := EuclideanSpace ℝ ι)
  ext t
  have hc : ∀ x y, covarianceBilin (((stdGaussian (EuclideanSpace ℝ ι)).map
      (toEuclideanCLM (𝕜 := ℝ) A)).map fun x => toLp 2 m + x) x y = x ⬝ᵥ (A * Aᵀ) *ᵥ y := by
    intro x y
    rw [covarianceBilin_map_const_add, covarianceBilin_map IsGaussian.memLp_two_id,
      covarianceBilin_stdGaussian, innerSL_apply_apply, ContinuousLinearMap.adjoint_inner_left,
      ← ContinuousLinearMap.star_eq_adjoint, ← map_star, ← ContinuousLinearMap.comp_apply,
      ← ContinuousLinearMap.mul_def, ← map_mul, inner_toEuclideanCLM]
    rfl
  have hm : ∫ x, x ∂(((stdGaussian (EuclideanSpace ℝ ι)).map
      (toEuclideanCLM (𝕜 := ℝ) A)).map fun x => toLp 2 m + x) = toLp 2 m := by
    rw [integral_map (by fun_prop) (by fun_prop), integral_map (by fun_prop) (by fun_prop),
      integral_add (integrable_const _), integral_const]
    · simp [ContinuousLinearMap.integral_comp_comm _ IsGaussian.integrable_fun_id]
    · exact IsGaussian.integrable_id.comp_measurable (by fun_prop)
  have : IsGaussian (((stdGaussian (EuclideanSpace ℝ ι)).map
      (toEuclideanCLM (𝕜 := ℝ) A)).map fun x => toLp 2 m + x) := by infer_instance
  rw [charFun_multivariateGaussian hS, IsGaussian.charFun_eq', hc]
  simp only [id, hm]

/-- An integral over the paths of an item whose covariance is `A Aᵀ`. -/
theorem lintegral_jointPaths {p : JointParameters ι κ μ ρ Λ ζ ο} (i : JointItem ι κ μ ρ Λ ζ ο)
    {A : Matrix ι ι ℝ} (hA : p.cov = A * Aᵀ) (hi : Function.Injective A.mulVec) (f : EuclideanSpace ℝ ι → ℝ≥0∞) :
    ∫⁻ θ, f θ ∂(jointPaths p i)
      = ∫⁻ x, f (toLp 2 (p.mean *ᵥ i.who + A *ᵥ x)) ∂(independents ι) := by
  rw [jointPaths, hA, multivariateGaussian_eq_map]
  refine MeasurableEmbedding.lintegral_map ?_ _
  refine Continuous.measurableEmbedding (by fun_prop) fun a b hab => hi ?_
  simpa using hab

end Surpyval.DegradationJointModel
