/-
For lifetime's parameters in a closed and bounded set a joint model has a best answer: the last part
of Theorem 20 of docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointRunOff
import SurpyvalProofs.DegradationJointLimits

set_option linter.unusedSectionVars false

namespace Surpyval.DegradationJointHeld

open MeasureTheory ProbabilityTheory Set Matrix Filter Topology WithLp
open scoped ENNReal BigOperators MatrixOrder Matrix.Norms.L2Operator
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife
open Surpyval.DegradationJointDensity Surpyval.DegradationJointMarginal
open Surpyval.DegradationJointItems Surpyval.DegradationJointIntegrals
open Surpyval.DegradationJointRunOff Surpyval.DegradationJointLimits

variable {ι κ μ ρ Λ ζ ο I : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο] [Fintype μ] [DecidableEq μ] [Fintype I]

/-- The lifetime's parameters: the scales, the shapes, the covariates' coefficients, the links'. -/
abbrev LifeParameters (Λ ζ ο : Type*) := (ο → ℝ) × (ο → ℝ) × (ο → ζ → ℝ) × (ο → Λ → ℝ)

/-- Those of a joint model. -/
def lifeOf (p : JointParameters ι κ μ ρ Λ ζ ο) : LifeParameters Λ ζ ο :=
  (p.scale, p.shape, p.effect, p.link)

/-- The space of the parameters with a factor `A` of the covariance `A Aᵀ` in its place. -/
abbrev Places (ι κ μ ρ Λ ζ ο : Type*) :=
  (ι → ρ → ℝ) × (ι → ι → ℝ) × (κ → ℝ) × (μ → ℝ) × LifeParameters Λ ζ ο

/-- The parameters at a place. -/
noncomputable def at' (x : Places ι κ μ ρ Λ ζ ο) : JointParameters ι κ μ ρ Λ ζ ο where
  mean := of x.1
  cov := (of x.2.1) * (of x.2.1)ᵀ
  shared := x.2.2.1
  noise := x.2.2.2.1
  scale := x.2.2.2.2.1
  shape := x.2.2.2.2.2.1
  effect := x.2.2.2.2.2.2.1
  link := x.2.2.2.2.2.2.2

theorem at'_valid {x : Places ι κ μ ρ Λ ζ ο} (h1 : ∀ l, 0 < x.2.2.2.1 l)
    (h2 : ∀ o, 0 < x.2.2.2.2.1 o) (h3 : ∀ o, 0 < x.2.2.2.2.2.1 o) : (at' x).Valid where
  cov := by
    have h := Matrix.posSemidef_self_mul_conjTranspose (of x.2.1)
    rwa [Matrix.conjTranspose_eq_transpose_of_trivial] at h
  noise := h1
  scale := h2
  shape := h3

/-- Every covariance has a factor, whose entries are at most the root of its variances. -/
theorem place_exists (p : JointParameters ι κ μ ρ Λ ζ ο) (hp : p.Valid) :
    ∃ A : ι → ι → ℝ, at' (p.mean, A, p.shared, p.noise, lifeOf p) = p ∧
      ∀ j k, |A j k| ≤ Real.sqrt (p.cov j j) := by
  obtain ⟨A, hA'⟩ : ∃ A : Matrix ι ι ℝ, p.cov = Aᵀ * Aᵀᵀ := by
    obtain ⟨A, hA⟩ := CStarAlgebra.nonneg_iff_eq_star_mul_self.1 hp.cov.nonneg
    refine ⟨A, ?_⟩
    rw [Matrix.transpose_transpose, ← Matrix.conjTranspose_eq_transpose_of_trivial]
    exact hA
  refine ⟨Aᵀ, ?_, fun j k => ?_⟩
  · cases p
    simp only [at', lifeOf, JointParameters.mk.injEq, and_true]
    exact ⟨rfl, hA'.symm⟩
  · refine Real.abs_le_sqrt ?_
    rw [hA', Matrix.mul_apply]
    have := Finset.single_le_sum (f := fun k => Aᵀ j k * Aᵀᵀ k j)
      (fun k _ => by simp only [Matrix.transpose_apply]; exact mul_self_nonneg _)
      (Finset.mem_univ k)
    simp only [Matrix.transpose_apply] at this ⊢
    rw [sq]; exact this

/-- The path parameters at a place, by independent standard normal numbers. -/
noncomputable def pathAt (x : Places ι κ μ ρ Λ ζ ο) (z : ρ → ℝ) (v : ι → ℝ) : ι → ℝ :=
  (of x.1) *ᵥ z + (of x.2.1) *ᵥ v

theorem pathAt_continuous (z : ρ → ℝ) (v : ι → ℝ) :
    Continuous fun x : Places ι κ μ ρ Λ ζ ο => pathAt x z v := by
  refine continuous_pi fun j => ?_
  simp only [pathAt, Matrix.mulVec, dotProduct, Pi.add_apply]
  fun_prop

theorem seen_at (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο} (hst : JointItem.Steady i)
    (x : Places ι κ μ ρ Λ ζ ο) :
    jointSeen w (at' x) i = ∫⁻ v, ENNReal.ofReal (jointReadings (at' x) i (pathAt x i.who v)
      * jointLifeTerm w (at' x).scale (at' x).shape (jointExponent (at' x) i (pathAt x i.who v))
        i.life) ∂(independents ι) := by
  have hf0 : Measurable fun θ : ι → ℝ => ENNReal.ofReal (jointReadings (at' x) i θ *
      jointLifeTerm w (at' x).scale (at' x).shape (jointExponent (at' x) i θ) i.life) :=
    ((jointReadings_meas (at' x) i).mul
      (jointLifeTerm_meas w (fun o => Steady.exponent_meas₂ hst (at' x) o) _)).ennreal_ofReal
  rw [jointSeen, jointPaths]
  have : (at' x).cov = (of x.2.1) * (of x.2.1)ᵀ := rfl
  rw [this, multivariateGaussian_eq_map]
  refine (lintegral_map (hf0.comp (by fun_prop)) (by fun_prop)).trans ?_
  rfl

theorem integrand_meas (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο} (hst : JointItem.Steady i)
    (x : Places ι κ μ ρ Λ ζ ο) :
    Measurable fun v => ENNReal.ofReal (jointReadings (at' x) i (pathAt x i.who v)
      * jointLifeTerm w (at' x).scale (at' x).shape (jointExponent (at' x) i (pathAt x i.who v))
        i.life) := by
  have hf0 : Measurable fun θ : ι → ℝ => ENNReal.ofReal (jointReadings (at' x) i θ *
      jointLifeTerm w (at' x).scale (at' x).shape (jointExponent (at' x) i θ) i.life) :=
    ((jointReadings_meas (at' x) i).mul
      (jointLifeTerm_meas w (fun o => Steady.exponent_meas₂ hst (at' x) o) _)).ennreal_ofReal
  have : Measurable fun v => pathAt x i.who v := by
    have h : Continuous fun v => pathAt x i.who v := by unfold pathAt; fun_prop
    exact h.measurable
  exact hf0.comp this

/-- A bound of the exponent up to an age, continuous in the place. -/
theorem exponent_bound {i : JointItem ι κ μ ρ Λ ζ ο} (hst : JointItem.Steady i) (T : ℝ) (v : ι → ℝ)
    (o : ο) :
    ∃ M : Places ι κ μ ρ Λ ζ ο → ℝ, Continuous M ∧ ∀ x t, 0 ≤ t → t ≤ T →
      |jointExponent (at' x) i (pathAt x i.who v) o t| ≤ M x := by
  obtain ⟨K, hK⟩ := hst.own_bdd T
  obtain ⟨K', hK'⟩ := hst.shared_bdd T
  refine ⟨fun x => |∑ z, x.2.2.2.2.2.2.1 o z * i.covariate z|
    + ∑ l, |x.2.2.2.2.2.2.2 o l| * (K * ∑ a, |pathAt x i.who v a| + K' * ∑ a, |x.2.2.1 a|), ?_,
    fun x t h0 h1 => ?_⟩
  · have h1 : ∀ a, Continuous fun x : Places ι κ μ ρ Λ ζ ο => pathAt x i.who v a := fun a =>
      (continuous_apply a).comp (pathAt_continuous _ _)
    fun_prop
  · refine (abs_add_le _ _).trans (add_le_add le_rfl ?_)
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun l _ => ?_)
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ?_ ?_)) (abs_nonneg _)
    · exact dot_le fun a => hK l t a h0 h1
    · exact dot_le fun a => hK' l t a h0 h1

/-- What is integrated is continuous in the place, for each `v`. -/
theorem integrand_tendsto (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο} (hst : JointItem.Steady i)
    (hi : i.Sound) {x₀ : Places ι κ μ ρ Λ ζ ο} (hx₀ : (at' x₀).Valid) (v : ι → ℝ) :
    Tendsto (fun x : Places ι κ μ ρ Λ ζ ο => ENNReal.ofReal
      (jointReadings (at' x) i (pathAt x i.who v)
        * jointLifeTerm w (at' x).scale (at' x).shape
          (jointExponent (at' x) i (pathAt x i.who v)) i.life)) (𝓝 x₀)
      (𝓝 (ENNReal.ofReal (jointReadings (at' x₀) i (pathAt x₀ i.who v)
        * jointLifeTerm w (at' x₀).scale (at' x₀).shape
          (jointExponent (at' x₀) i (pathAt x₀ i.who v)) i.life))) := by
  have hpath : ∀ a, Continuous fun x : Places ι κ μ ρ Λ ζ ο => pathAt x i.who v a := fun a =>
    (continuous_apply a).comp (pathAt_continuous _ _)
  refine (ENNReal.continuous_ofReal.tendsto _).comp (Tendsto.mul ?_ ?_)
  · -- the readings
    refine tendsto_finsetProd _ fun r _ => ?_
    have hσ := hx₀.noise (i.reading r).marker
    have e1 : ∀ x : Places ι κ μ ρ Λ ζ ο, 0 < x.2.2.2.1 (i.reading r).marker →
        gaussianPDFReal ((i.reading r).own ⬝ᵥ pathAt x i.who v
            + (i.reading r).shared ⬝ᵥ (at' x).shared)
          ((at' x).noise (i.reading r).marker ^ 2).toNNReal (i.reading r).value
        = DegradationJointChances.bell (((i.reading r).value - ((i.reading r).own ⬝ᵥ pathAt x i.who v
            + (i.reading r).shared ⬝ᵥ x.2.2.1)) / x.2.2.2.1 (i.reading r).marker)
          / x.2.2.2.1 (i.reading r).marker := fun x hx =>
      DegradationJointNoise.pdf_eq_bell hx
    have hopen : ∀ᶠ x : Places ι κ μ ρ Λ ζ ο in 𝓝 x₀, 0 < x.2.2.2.1 (i.reading r).marker := by
      have : Continuous fun x : Places ι κ μ ρ Λ ζ ο => x.2.2.2.1 (i.reading r).marker := by fun_prop
      exact this.continuousAt.eventually (Ioi_mem_nhds hσ)
    rw [e1 x₀ hσ]
    refine Tendsto.congr' (hopen.mono fun x hx => (e1 x hx).symm) ?_
    have hb : Continuous DegradationJointChances.bell := by
      unfold DegradationJointChances.bell gaussianPDFReal; fun_prop
    have h2 : ContinuousAt (fun x : Places ι κ μ ρ Λ ζ ο => ((i.reading r).value
        - ((i.reading r).own ⬝ᵥ pathAt x i.who v + (i.reading r).shared ⬝ᵥ x.2.2.1))
          / x.2.2.2.1 (i.reading r).marker) x₀ := by
      refine ContinuousAt.div ?_ (by fun_prop) hσ.ne'
      change ContinuousAt (fun x : Places ι κ μ ρ Λ ζ ο => (i.reading r).value
        - (∑ a, (i.reading r).own a * pathAt x i.who v a
          + ∑ a, (i.reading r).shared a * x.2.2.1 a)) x₀
      have h3 := hpath
      fun_prop
    exact ((hb.continuousAt.comp h2).div (by fun_prop) hσ.ne').tendsto
  · -- the life
    let T : ℝ := match i.life with
      | .failed t _ => t
      | .between _ u _ => u
      | .running s => s
    have hT : Within T i.life := by
      simp only [T]
      cases i.life <;> exact le_refl _
    choose M hM hMb using fun o => exponent_bound hst T v o
    let K := ∑ o, (|M o x₀| + 1)
    refine life_tendsto w (T := T) (K := K) (fun o => ?_) hi.life hT
    refine ⟨hx₀.scale o, hx₀.shape o, ?_, ?_, fun t _ _ => ?_, fun x => Steady.tame hst _ _ o,
      Steady.tame hst _ _ o, ?_⟩
    · have : Continuous fun x : Places ι κ μ ρ Λ ζ ο => x.2.2.2.2.1 o := by fun_prop
      exact this.tendsto x₀
    · have : Continuous fun x : Places ι κ μ ρ Λ ζ ο => x.2.2.2.2.2.1 o := by fun_prop
      exact this.tendsto x₀
    · have : Continuous fun x : Places ι κ μ ρ Λ ζ ο =>
          jointExponent (at' x) i (pathAt x i.who v) o t := by
        have h1 : ∀ a, Continuous fun x : Places ι κ μ ρ Λ ζ ο => pathAt x i.who v a := hpath
        change Continuous fun x : Places ι κ μ ρ Λ ζ ο => ∑ z, x.2.2.2.2.2.2.1 o z * i.covariate z
          + ∑ l, x.2.2.2.2.2.2.2 o l * (∑ a, i.own l t a * pathAt x i.who v a
            + ∑ a, i.shared l t a * x.2.2.1 a)
        fun_prop
      exact this.tendsto x₀
    · have h1 : ∀ᶠ x in 𝓝 x₀, M o x < M o x₀ + 1 :=
        (hM o).continuousAt.eventually (Iio_mem_nhds (lt_add_one _))
      filter_upwards [h1] with x hx t h2 h3
      have h4 : |M o x₀| + 1 ≤ K := Finset.single_le_sum (f := fun o => |M o x₀| + 1)
        (fun _ _ => by positivity) (Finset.mem_univ o)
      exact (hMb o x t h2 h3).trans (hx.le.trans ((add_le_add (le_abs_self _) le_rfl).trans h4))

/-- One item's chance is continuous in the place, over a set on which everything is bounded and the
noises stay off 0. -/
theorem seen_continuousOn (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο} (hst : JointItem.Steady i)
    (hi : i.Sound) (hset : ∀ T m, i.life = .failed T m → Settles i T)
    {S : Set (Places ι κ μ ρ Λ ζ ο)} {R B : ℝ} (hR : 0 < R) (hv : ∀ x ∈ S, (at' x).Valid)
    (hB : ∀ x ∈ S, Boxed B (at' x)) (hb : ∀ x ∈ S, (∀ l, R⁻¹ ≤ x.2.2.2.1 l) ∧
      (∀ j, |x.2.2.1 j| ≤ R) ∧ (∀ j k, |x.2.1 j k| ≤ R) ∧ ∀ j r, |x.1 j r| ≤ R) :
    ContinuousOn (fun x => jointSeen w (at' x) i) S ∧ ∀ x ∈ S, jointSeen w (at' x) i ≠ ⊤ := by
  -- a bound of the life
  obtain ⟨c, hc, hlife⟩ : ∃ c : ℝ, 0 < c ∧ ∀ x ∈ S, ∀ θ : ι → ℝ,
      jointLifeTerm w (at' x).scale (at' x).shape (jointExponent (at' x) i θ) i.life
        ≤ c * (1 + ‖θ‖ + ‖(at' x).shared‖) := by
    by_cases hkn : KnownAge i
    · obtain ⟨T, m, hl⟩ := hkn
      obtain ⟨c, hc, h⟩ := (joint_life_le w hst hi B).1 T m hl (hset T m hl)
      exact ⟨c, hc, fun x hx θ => h _ (hv x hx) (hB x hx) θ⟩
    · refine ⟨1, one_pos, fun x hx θ => ?_⟩
      have := (joint_life_le w hst hi B).2 (fun T m hl => hkn ⟨T, m, hl⟩) _ (hv x hx) θ
      have h1 := norm_nonneg θ
      have h2 := norm_nonneg (at' x).shared
      linarith
  let Q := ∑ r, |i.who r|
  have hQ : 0 ≤ Q := Finset.sum_nonneg fun _ _ => abs_nonneg _
  let bound : (ι → ℝ) → ℝ≥0∞ := fun v =>
    ENNReal.ofReal (R ^ i.n * c) * (ENNReal.ofReal (1 + R * Q + R) + ∑ j, ENNReal.ofReal (R * |v j|))
  have hfin : ∫⁻ v, bound v ∂(independents ι) ≠ ⊤ := by
    simp only [bound]
    rw [lintegral_const_mul _ (by fun_prop), lintegral_add_left (by fun_prop),
      lintegral_finsetSum _ fun j _ => by fun_prop]
    refine ENNReal.mul_ne_top ENNReal.ofReal_ne_top (ENNReal.add_ne_top.2 ⟨by simp, ?_⟩)
    refine ENNReal.sum_ne_top.2 fun j _ => ?_
    have h1 : ∫⁻ v : ι → ℝ, ENNReal.ofReal (R * |v j|) ∂(independents ι)
        = ENNReal.ofReal R * ∫⁻ v : ι → ℝ, ENNReal.ofReal |v j| ∂(independents ι) := by
      rw [← lintegral_const_mul _ (by fun_prop)]
      exact lintegral_congr fun v => ENNReal.ofReal_mul hR.le
    have h2 : ∫⁻ v : ι → ℝ, ENNReal.ofReal |v j| ∂(independents ι)
        = ∫⁻ x, ENNReal.ofReal |x| ∂(gaussianReal 0 1) :=
      (measurePreserving_eval (fun _ : ι => gaussianReal 0 1) j).lintegral_comp
        (f := fun x : ℝ => ENNReal.ofReal |x|) (by fun_prop)
    rw [h1, h2]
    exact ENNReal.mul_ne_top ENNReal.ofReal_ne_top
      (ne_top_of_le_ne_top ENNReal.ofReal_ne_top (gauss_abs 0 1))
  have hdom : ∀ x ∈ S, ∀ v : ι → ℝ,
      ENNReal.ofReal (jointReadings (at' x) i (pathAt x i.who v)
        * jointLifeTerm w (at' x).scale (at' x).shape (jointExponent (at' x) i (pathAt x i.who v))
          i.life) ≤ bound v := by
    intro x hx v
    obtain ⟨h1, h2, h3, h4⟩ := hb x hx
    have hp := hv x hx
    have e1 : jointReadings (at' x) i (pathAt x i.who v) ≤ R ^ i.n := by
      refine (readings_le hp i _).trans ?_
      have e2 : inverses (at' x) i ≤ R ^ i.n := by
        calc inverses (at' x) i ≤ ∏ _r : Fin i.n, R :=
              Finset.prod_le_prod₀ (fun r _ => (inv_pos.2 (hp.noise _)).le) fun r _ =>
                (inv_le_comm₀ (hp.noise _) hR).2 (h1 _)
          _ = _ := by simp
      have e3 : Real.exp (-(squares (at' x) i (pathAt x i.who v) / 2)) ≤ 1 :=
        Real.exp_le_one_iff.2 (by
          have := squares_nonneg (at' x) i (pathAt x i.who v); linarith)
      exact (mul_le_of_le_one_right (inverses_pos hp i).le e3).trans e2
    have hsum0 : 0 ≤ ∑ j, R * |v j| := Finset.sum_nonneg fun _ _ => by positivity
    have e4 : ‖pathAt x i.who v‖ ≤ R * Q + ∑ j, R * |v j| := by
      refine (pi_norm_le_iff_of_nonneg (by positivity)).2 fun j => ?_
      refine (norm_add_le _ _).trans (add_le_add ?_ ?_)
      · exact dot_le fun r => h4 j r
      · refine (dot_le fun k => h3 j k).trans (le_of_eq ?_)
        rw [Finset.mul_sum]
    have e5 : ‖(at' x).shared‖ ≤ R := (pi_norm_le_iff_of_nonneg hR.le).2 fun j => h2 j
    have e6 := hlife x hx (pathAt x i.who v)
    have e7 := (jointReadings_pos hp.noise i (pathAt x i.who v)).le
    simp only [bound]
    rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => by positivity,
      ← ENNReal.ofReal_add (by positivity) hsum0, ← ENNReal.ofReal_mul (by positivity)]
    refine ENNReal.ofReal_le_ofReal ?_
    calc _ ≤ jointReadings (at' x) i (pathAt x i.who v)
          * (c * (1 + ‖pathAt x i.who v‖ + ‖(at' x).shared‖)) := mul_le_mul_of_nonneg_left e6 e7
      _ ≤ R ^ i.n * (c * (1 + R * Q + R + ∑ j, R * |v j|)) := by
          refine mul_le_mul e1 (mul_le_mul_of_nonneg_left (by linarith) hc.le) (by positivity)
            (by positivity)
      _ = _ := by ring
  refine ⟨fun x₀ hx₀ => ?_, fun x hx => ?_⟩
  swap
  · rw [seen_at w hst]
    exact ne_top_of_le_ne_top hfin (lintegral_mono (hdom x hx))
  have h := tendsto_lintegral_filter_of_dominated_convergence (μ := independents ι)
    (l := 𝓝[S] x₀) bound (Eventually.of_forall fun x => integrand_meas w hst x)
    (eventually_nhdsWithin_of_forall fun x hx => Eventually.of_forall (hdom x hx)) hfin
    (Eventually.of_forall fun v => (integrand_tendsto w hst hi (hv x₀ hx₀) v).mono_left
      nhdsWithin_le_nhds)
  simp only [ContinuousWithinAt, seen_at w hst]
  exact h

open Classical in
/-- **Theorem 20** of degradation_joint.rst, the best answer. On the data of `joint_marker_held`, for
lifetime's parameters in a closed and bounded set (every `α` and `β` above 0 there) there is a best
answer, over all means, common parameters, covariances, singular ones included, and noises above
0. -/
theorem joint_best_held [Nonempty ο] (w : JointWay) (d : I → JointItem ι κ μ ρ Λ ζ ο)
    (own : ι → μ) (ofs : κ → μ) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (hset : ∀ i T m, (d i).life = .failed T m → Settles (d i) T) (he : ∀ i, (d i).entry = 0)
    (hu : ∀ i, (d i).untl = none) (𝓜 : Finset I) (hM : ∀ i ∈ 𝓜, Determined own (d i))
    (hMk : (Finset.univ.filter fun i => KnownAge (d i) ∧ i ∉ 𝓜).card < 𝓜.card)
    (hN : ∀ l, (Finset.univ.filter fun i => KnownAge (d i)).card
      < ∑ i, Fintype.card {r // ((d i).reading r).marker = l})
    (hspan : ∀ v : ρ → ℝ, (∀ i ∈ 𝓜, (d i).who ⬝ᵥ v = 0) → v = 0)
    (hfix : ∀ l, FixesShared d ofs l) (hnoise : ∀ l, Noisy d l)
    {S : Set (LifeParameters Λ ζ ο)} (hS : IsCompact S) (hS0 : S.Nonempty)
    (hSpos : ∀ y ∈ S, (∀ o, 0 < y.1 o) ∧ ∀ o, 0 < y.2.1 o) :
    ∃ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid ∧ lifeOf p ∈ S ∧
      ∀ q : JointParameters ι κ μ ρ Λ ζ ο, q.Valid → lifeOf q ∈ S →
        jointLikelihood w d q ≤ jointLikelihood w d p := by
  -- a bound of the lifetime's parameters
  obtain ⟨B, hB⟩ : ∃ B : ℝ, ∀ p : JointParameters ι κ μ ρ Λ ζ ο, lifeOf p ∈ S → Boxed B p := by
    have hbd : ∀ f : LifeParameters Λ ζ ο → ℝ, ContinuousOn f S → ∃ C, ∀ y ∈ S, |f y| ≤ C :=
      fun f hf => hS.exists_bound_of_continuousOn hf
    choose C₁ h1 using fun o : ο => hbd (fun y => Real.log (y.1 o))
      (ContinuousOn.log (by fun_prop) fun y hy => ((hSpos y hy).1 o).ne')
    choose C₂ h2 using fun o : ο => hbd (fun y => Real.log (y.2.1 o))
      (ContinuousOn.log (by fun_prop) fun y hy => ((hSpos y hy).2 o).ne')
    choose C₃ h3 using fun q : ο × ζ => hbd (fun y => y.2.2.1 q.1 q.2) (by fun_prop)
    choose C₄ h4 using fun q : ο × Λ => hbd (fun y => y.2.2.2 q.1 q.2) (by fun_prop)
    have hs1 := fun o => Finset.single_le_sum (f := fun o => |C₁ o|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ o)
    have hs2 := fun o => Finset.single_le_sum (f := fun o => |C₂ o|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ o)
    have hs3 := fun q => Finset.single_le_sum (f := fun q => |C₃ q|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ q)
    have hs4 := fun q => Finset.single_le_sum (f := fun q => |C₄ q|) (fun _ _ => abs_nonneg _)
      (Finset.mem_univ q)
    have t1 : 0 ≤ ∑ o, |C₁ o| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have t2 : 0 ≤ ∑ o, |C₂ o| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have t3 : 0 ≤ ∑ q, |C₃ q| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    have t4 : 0 ≤ ∑ q, |C₄ q| := Finset.sum_nonneg fun _ _ => abs_nonneg _
    refine ⟨∑ o, |C₁ o| + ∑ o, |C₂ o| + ∑ q, |C₃ q| + ∑ q, |C₄ q|, fun p hp => ⟨fun o => ?_,
      fun o => ?_, fun o z => ?_, fun o l => ?_⟩⟩
    · have := (h1 o _ hp).trans (le_abs_self _)
      have := hs1 o
      simp only [lifeOf] at *; linarith
    · have := (h2 o _ hp).trans (le_abs_self _)
      have := hs2 o
      simp only [lifeOf] at *; linarith
    · have := (h3 (o, z) _ hp).trans (le_abs_self _)
      have := hs3 (o, z)
      simp only [lifeOf] at *; linarith
    · have := (h4 (o, l) _ hp).trans (le_abs_self _)
      have := hs4 (o, l)
      simp only [lifeOf] at *; linarith
  -- one place, whose likelihood is above 0
  obtain ⟨y₀, hy₀⟩ := hS0
  let x₀ : Places ι κ μ ρ Λ ζ ο := (0, 0, 0, fun _ => 1, y₀)
  have hx₀ : (at' x₀).Valid := at'_valid (fun _ => one_pos) (hSpos y₀ hy₀).1 (hSpos y₀ hy₀).2
  have hone : ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid →
      jointLikelihood w d p = ∏ i, jointSeen w p (d i) := fun p hp => by
    refine Finset.prod_congr rfl fun i _ => ?_
    have : jointChance w p (d i) = 1 := by
      simp [jointChance, DegradationJointSeparation.chance_whole hp (he i) (hu i)]
    rw [this, div_one]
  have hpos : 0 < jointLikelihood w d (at' x₀) := by
    rw [hone _ hx₀, pos_iff_ne_zero]
    refine Finset.prod_ne_zero_iff.2 fun i _ => ?_
    have hm : Measurable fun θ : EuclideanSpace ℝ ι => jointReadings (at' x₀) (d i) θ
        * jointLifeTerm w (at' x₀).scale (at' x₀).shape (jointExponent (at' x₀) (d i) θ)
          (d i).life :=
      ((jointReadings_meas (at' x₀) (d i)).comp (by fun_prop)).mul
        ((jointLifeTerm_meas w (fun o => Steady.exponent_meas₂ (hst i) (at' x₀) o) _).comp
          (by fun_prop))
    exact (DegradationJointSeparation.integral_rises (P := jointPaths (at' x₀) (d i)) hm hm
      fun θ => mul_pos (jointReadings_pos hx₀.noise _ _) (jointLifeTerm_pos w hx₀.scale hx₀.shape
        (Steady.tame (hst i) _ _) (hd i).life)).1
  let ε : ℝ := (min 1 (jointLikelihood w d (at' x₀))).toReal
  have hεtop : min 1 (jointLikelihood w d (at' x₀)) ≠ ⊤ :=
    ne_top_of_le_ne_top ENNReal.one_ne_top (min_le_left _ _)
  have hε : 0 < ε := ENNReal.toReal_pos (lt_min one_pos hpos).ne' hεtop
  have hεle : ENNReal.ofReal ε ≤ jointLikelihood w d (at' x₀) := by
    rw [ENNReal.ofReal_toReal hεtop]; exact min_le_right _ _
  obtain ⟨R, hR, hheld⟩ := joint_marker_held w d own ofs hd hst hset he hu 𝓜 hM hMk hN hspan hfix
    hnoise B hε
  let R' := 1 + R
  have hRR : R ≤ R' := by simp only [R']; linarith
  have hsqrt : Real.sqrt R ≤ R' := by
    refine Real.sqrt_le_iff.2 ⟨by simp only [R']; linarith, ?_⟩
    simp only [R']; nlinarith
  have hR'0 : 0 < R' := by simp only [R']; linarith
  -- the closed and bounded set of places
  let D : Set (Places ι κ μ ρ Λ ζ ο) :=
    (univ.pi fun _ => univ.pi fun _ => Icc (-R') R') ×ˢ
      (univ.pi fun _ => univ.pi fun _ => Icc (-R') R') ×ˢ (univ.pi fun _ => Icc (-R') R') ×ˢ
        (univ.pi fun _ => Icc R'⁻¹ R') ×ˢ S
  have hD : IsCompact D :=
    (isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc).prod
      ((isCompact_univ_pi fun _ => isCompact_univ_pi fun _ => isCompact_Icc).prod
        ((isCompact_univ_pi fun _ => isCompact_Icc).prod
          ((isCompact_univ_pi fun _ => isCompact_Icc).prod hS)))
  have hDv : ∀ x ∈ D, (at' x).Valid := fun x hx => by
    obtain ⟨_, _, _, h4, h5⟩ := hx
    exact at'_valid (fun l => (inv_pos.2 hR'0).trans_le (h4 l (mem_univ _)).1) (hSpos _ h5).1
      (hSpos _ h5).2
  have hR'1 : 1 ≤ R' := by simp only [R']; linarith
  have hx₀D : x₀ ∈ D := by
    refine ⟨fun j _ r _ => ?_, fun j _ r _ => ?_, fun j _ => ?_, fun l _ => ?_, hy₀⟩
    · exact ⟨by simp only [x₀, Pi.zero_apply]; linarith, by
        simp only [x₀, Pi.zero_apply]; linarith⟩
    · exact ⟨by simp only [x₀, Pi.zero_apply]; linarith, by
        simp only [x₀, Pi.zero_apply]; linarith⟩
    · exact ⟨by simp only [x₀, Pi.zero_apply]; linarith, by
        simp only [x₀, Pi.zero_apply]; linarith⟩
    · exact ⟨inv_le_one_of_one_le₀ hR'1, hR'1⟩
  have hcont : ContinuousOn (fun x => ∏ i, jointSeen w (at' x) (d i)) D := by
    have hfin := fun i => seen_continuousOn w (hst i) (hd i) (hset i) (S := D) (R := R') (B := B) hR'0 hDv
        (fun x hx => hB _ hx.2.2.2.2) fun x hx => by
          obtain ⟨h1, h2, h3, h4, _⟩ := hx
          exact ⟨fun l => (h4 l (mem_univ _)).1, fun j => abs_le.2 (h3 j (mem_univ _)),
            fun j k => abs_le.2 (h2 j (mem_univ _) k (mem_univ _)),
            fun j r => abs_le.2 (h1 j (mem_univ _) r (mem_univ _))⟩
    intro x hx
    exact ENNReal.tendsto_finsetProd_of_ne_top _ (fun i _ => (hfin i).1 x hx)
      fun i _ => (hfin i).2 x hx
  obtain ⟨x, hx, hmax⟩ := hD.exists_isMaxOn ⟨x₀, hx₀D⟩ hcont
  have hmax' : ∀ y ∈ D, jointLikelihood w d (at' y) ≤ jointLikelihood w d (at' x) := fun y hy => by
    rw [hone _ (hDv y hy), hone _ (hDv x hx)]; exact hmax hy
  refine ⟨at' x, hDv x hx, hx.2.2.2.2, fun q hq hqS => ?_⟩
  by_cases h : ENNReal.ofReal ε ≤ jointLikelihood w d q
  · obtain ⟨h1, h2, h3, h4⟩ := hheld q hq (hB q hqS) h
    obtain ⟨A, hA, hA'⟩ := place_exists q hq
    rw [← hA]
    refine hmax' _ ⟨fun j _ r _ => abs_le.1 ((h4 j r).trans hRR), fun j _ k _ => abs_le.1 ?_,
      fun j _ => abs_le.1 ((h2 j).trans hRR), fun l _ => ⟨?_, (h1 l).2.trans hRR⟩, hqS⟩
    · refine (hA' j k).trans ((Real.sqrt_le_sqrt ?_).trans hsqrt)
      exact (le_abs_self _).trans (h3 j j)
    · exact (inv_anti₀ hR hRR).trans (h1 l).1
  · exact (not_le.1 h).le.trans (hεle.trans (hmax' x₀ hx₀D))

#print axioms joint_best_held

end Surpyval.DegradationJointHeld
