/-
The joint models of docs/proofs/degradation_joint.rst on the way to a threshold: the parameters of
the proofs of Theorems 22 to 25, and a bound from below for one item.
-/
import SurpyvalProofs.DegradationJointNoise
import SurpyvalProofs.DegradationJointLife
import Mathlib.MeasureTheory.Integral.Marginal

namespace Surpyval.DegradationJointThreshold

open MeasureTheory ProbabilityTheory Matrix WithLp Set
open scoped ENNReal NNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances
open Surpyval.DegradationJointNoise Surpyval.DegradationJointLife

/-! ### Two of the numbers first, the rest within 1 -/

/-- The chance that as many numbers as there are stay within 1. -/
noncomputable def calm (γ : Type*) [Fintype γ] : ℝ≥0∞ :=
  gaussianReal 0 1 (Icc (-1) 1) ^ Fintype.card γ

theorem calm_ne_zero (γ : Type*) [Fintype γ] : calm γ ≠ 0 := by
  refine pow_ne_zero _ fun h => ?_
  have := standard_interval (R := 1) (a := -1) (b := 1) fun x hx => abs_le.2 hx
  rw [h, nonpos_iff_eq_zero, ENNReal.ofReal_eq_zero] at this
  have := bell_pos 1
  linarith

theorem calm_ne_top (γ : Type*) [Fintype γ] : calm γ ≠ ⊤ :=
  ENNReal.pow_ne_top (measure_ne_top _ _)

theorem two_then_rest {γ : Type*} [Fintype γ] [DecidableEq γ] {i j : γ} (hij : i ≠ j)
    {f : (γ → ℝ) → ℝ≥0∞} (hf : Measurable f) {I : Set ℝ} (hI : MeasurableSet I) {J : ℝ → Set ℝ}
    (hJ : ∀ u, MeasurableSet (J u)) {k p q : ℝ≥0∞} (hp : p ≤ gaussianReal 0 1 I)
    (hq : ∀ u ∈ I, q ≤ gaussianReal 0 1 (J u))
    (h : ∀ x : γ → ℝ, x i ∈ I → x j ∈ J (x i) → (∀ l, l ≠ i → l ≠ j → |x l| ≤ 1) → k ≤ f x) :
    k * calm γ * q * p ≤ ∫⁻ x, f x ∂(independents γ) := by
  classical
  let R : Finset γ := (Finset.univ.erase i).erase j
  have hj : j ∈ Finset.univ.erase i := by simp [hij.symm]
  have hrest : ∀ x : γ → ℝ, x i ∈ I → x j ∈ J (x i) →
      k * calm γ ≤ lmarginal (fun _ : γ => gaussianReal 0 1) R f x := by
    intro x hi hx
    have hS : MeasurableSet (univ.pi fun _ : R => Icc (-1 : ℝ) 1) :=
      MeasurableSet.univ_pi fun _ => measurableSet_Icc
    refine le_trans ?_ (lintegral_ge hS (k := k) fun y hy => ?_)
    · rw [Measure.pi_pi]
      gcongr
      rw [Finset.prod_const, calm]
      refine pow_le_pow_right_of_le_one prob_le_one ?_
      rw [Finset.card_univ, Fintype.card_coe]
      exact Finset.card_le_univ R
    · have e1 : Function.updateFinset x R y i = x i := by
        simp [Function.updateFinset, R]
      have e2 : Function.updateFinset x R y j = x j := by
        simp [Function.updateFinset, R]
      refine h _ (by rwa [e1]) (by rwa [e1, e2]) fun l h1 h2 => ?_
      have hl : l ∈ R := by simp [R, h1, h2]
      have e3 : Function.updateFinset x R y l = y ⟨l, hl⟩ := by
        simp [Function.updateFinset, hl]
      rw [e3]
      exact abs_le.2 (hy ⟨l, hl⟩ (mem_univ _))
  rw [lintegral_eq_lmarginal_univ (fun _ => (0 : ℝ)), lmarginal_erase _ hf (Finset.mem_univ i)]
  refine lintegral_ge hI (fun u hu => ?_) |>.trans' (by gcongr)
  rw [lmarginal_erase _ hf hj]
  refine lintegral_ge (hJ u) (fun z hz => ?_) |>.trans' (by gcongr; exact hq u hu)
  refine hrest _ ?_ ?_
  · simpa [Function.update_of_ne hij] using hu
  · simpa [Function.update_of_ne hij] using hz

/-! ### The parameters -/

/-- The numbers of the way: the paths `a + b t` have `a = V - b T`, with `V` and `b` independent,
normal with the means 0 and `mb` and the standard deviations `sV` and `sb`; any other varying
parameter has the mean 0 and the standard deviation `ε`; the link's coefficient is `z`, and the law
has the scale `α` and the shape `β`. -/
structure Way where
  T : ℝ
  sV : ℝ
  sb : ℝ
  mb : ℝ
  ε : ℝ
  z : ℝ
  α : ℝ
  β : ℝ

/-- The numbers make sense, and the other varying parameters matter little. -/
structure Way.Fine (q : Way) : Prop where
  ε0 : 0 ≤ q.ε
  ε1 : q.ε ≤ 1
  z0 : 0 ≤ q.z
  zε : q.z * q.ε ≤ 1
  α0 : 0 < q.α
  β0 : 0 < q.β

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ]
  [DecidableEq ρ] [Fintype Λ] [DecidableEq Λ] [Fintype ζ] [Fintype ο]

/-- The factor of the covariance: `V` by the number of `ia`, `b` by that of `ib`. -/
noncomputable def Way.factor (q : Way) (ia ib : ι) : Matrix ι ι ℝ := fun j k =>
  if j = ia then (if k = ia then q.sV else if k = ib then -(q.sb * q.T) else 0)
  else if j = ib then (if k = ib then q.sb else 0)
  else if k = j then q.ε else 0

/-- The parameters of the joint model: `ia` and `ib` are the path's start and slope, `r₀` the place
of the 1 in `z_i`, `l₀` the link on the marker's value. Everything else is 0, the noise 1. -/
noncomputable def Way.parameters (q : Way) (ia ib : ι) (r₀ : ρ) (l₀ : Λ) :
    JointParameters ι κ μ ρ Λ ζ ο where
  mean := fun j r => if r = r₀ then (if j = ia then -(q.mb * q.T) else if j = ib then q.mb else 0)
    else 0
  cov := q.factor ia ib * (q.factor ia ib)ᵀ
  shared := 0
  noise _ := 1
  scale _ := q.α
  shape _ := q.β
  effect _ := 0
  link _ := fun l => if l = l₀ then q.z else 0

/-- The link `l₀` is on the value of a path `a + b t` (and more, if more varies), without a lag,
and `z_i` holds 1. -/
structure Straight (i : JointItem ι κ μ ρ Λ ζ ο) (ia ib : ι) (r₀ : ρ) (l₀ : Λ) : Prop where
  start : ∀ t, 0 ≤ t → i.own l₀ t ia = 1
  slope : ∀ t, 0 ≤ t → i.own l₀ t ib = t
  one : i.who r₀ = 1

variable {ia ib : ι} {r₀ : ρ} {l₀ : Λ}

omit [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
theorem Way.valid {q : Way} (hq : q.Fine) :
    (q.parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Valid where
  cov := by
    have h := Matrix.posSemidef_self_mul_conjTranspose (q.factor ia ib)
    rwa [Matrix.conjTranspose_eq_transpose_of_trivial] at h
  noise _ := one_pos
  scale _ := hq.α0
  shape _ := hq.β0

omit [Fintype κ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
/-- The path parameters by the numbers `x`. -/
theorem Way.path (q : Way) (h : ia ≠ ib) {i : JointItem ι κ μ ρ Λ ζ ο}
    (hi : Straight i ia ib r₀ l₀) (x : ι → ℝ) (j : ι) :
    ((q.parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).mean *ᵥ i.who
        + q.factor ia ib *ᵥ x) j
      = if j = ia then q.sV * x ia - (q.mb + q.sb * x ib) * q.T
        else if j = ib then q.mb + q.sb * x ib else q.ε * x j := by
  have h1 : ((q.parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).mean *ᵥ i.who) j
      = if j = ia then -(q.mb * q.T) else if j = ib then q.mb else 0 := by
    simp only [Matrix.mulVec, dotProduct, Way.parameters, ite_mul, zero_mul, Finset.sum_ite_eq',
      Finset.mem_univ, ite_true, hi.one, mul_one]
  have h2 : (q.factor ia ib *ᵥ x) j = if j = ia then q.sV * x ia - q.sb * q.T * x ib
      else if j = ib then q.sb * x ib else q.ε * x j := by
    simp only [Matrix.mulVec, dotProduct, Way.factor]
    split_ifs with h3 h4
    · have : ∀ k, (if k = ia then q.sV else if k = ib then -(q.sb * q.T) else 0) * x k
          = (if k = ia then q.sV * x k else 0) + if k = ib then -(q.sb * q.T) * x k else 0 := by
        intro k
        by_cases h5 : k = ia
        · subst h5; simp [h]
        · simp [h5]
      simp only [this, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
      ring
    · simp
    · simp
  rw [Pi.add_apply, h1, h2]
  split_ifs <;> ring

omit [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
theorem Way.inside {q : Way} (hq : q.Fine) (h : ia ≠ ib) (hV : 0 < q.sV) (hb : 0 < q.sb)
    (hε : 0 < q.ε) :
    (q.parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Inside where
  cov := by
    have hinj : Function.Injective (q.factor ia ib)ᵀ.mulVec := by
      intro x y hxy
      have key : ∀ v : ι → ℝ, (q.factor ia ib)ᵀ *ᵥ v = 0 → v = 0 := by
        intro v hv
        have e : ∀ k, ∑ j, q.factor ia ib j k * v j = 0 := fun k => congrFun hv k
        have e1 : ∀ j k, q.factor ia ib j k * v j
            = (if j = ia then (if k = ia then q.sV else if k = ib then -(q.sb * q.T) else 0) * v ia
                else 0)
              + (if j = ib then (if k = ib then q.sb else 0) * v ib else 0)
              + (if j = k then (if k = ia then 0 else if k = ib then 0 else q.ε * v k) else 0) := by
          intro j k
          unfold Way.factor
          by_cases h1 : j = ia
          · subst h1
            by_cases h2 : k = j
            · subst h2; simp [h]
            · simp [h, h2, Ne.symm h2]
          · by_cases h2 : j = ib
            · subst h2
              by_cases h3 : k = j
              · subst h3; simp [h1]
              · simp [h1, h3, Ne.symm h3]
            · by_cases h3 : k = j
              · subst h3; simp [h1, h2]
              · simp [h1, h2, h3, Ne.symm h3]
        have e2 : ∀ k, (if k = ia then q.sV else if k = ib then -(q.sb * q.T) else 0) * v ia
            + (if k = ib then q.sb else 0) * v ib
            + (if k = ia then 0 else if k = ib then 0 else q.ε * v k) = 0 := by
          intro k
          have := e k
          simpa only [e1, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
            using this
        have e3 : v ia = 0 := by
          have := e2 ia
          simpa [h, hV.ne'] using this
        have e4 : v ib = 0 := by
          have := e2 ib
          simpa [h.symm, e3, hb.ne'] using this
        funext k
        by_cases h1 : k = ia
        · rw [h1, e3]; rfl
        · by_cases h2 : k = ib
          · rw [h2, e4]; rfl
          · have := e2 k
            simpa [h1, h2, hε.ne'] using this
      have := key (x - y) (by rw [Matrix.mulVec_sub, sub_eq_zero]; exact hxy)
      exact sub_eq_zero.1 this
    have h1 := Matrix.PosDef.conjTranspose_mul_self (q.factor ia ib)ᵀ hinj
    rwa [Matrix.conjTranspose_eq_transpose_of_trivial, Matrix.transpose_transpose] at h1
  noise _ := one_pos
  scale _ := hq.α0
  shape _ := hq.β0

omit [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
/-- The readings' density on the paths of a bounded set. -/
theorem readings_ge (i : JointItem ι κ μ ρ Λ ζ ο) (R : ℝ) :
    ∃ c : ℝ, 0 < c ∧ ∀ (q : Way) (θ : ι → ℝ), (∀ j, |θ j| ≤ R) →
      c ≤ jointReadings (q.parameters ia ib r₀ l₀) i θ := by
  refine ⟨∏ j, bell (|(i.reading j).value| + R * ∑ a, |(i.reading j).own a|),
    Finset.prod_pos fun j _ => bell_pos _, fun q θ hθ => ?_⟩
  refine Finset.prod_le_prod₀ (fun j _ => (bell_pos _).le) fun j _ => ?_
  have h1 : |(i.reading j).own ⬝ᵥ θ| ≤ R * ∑ a, |(i.reading j).own a| := by
    rw [dotProduct_comm]; exact dot_le hθ
  have h2 := pdf_ge (m := (i.reading j).own ⬝ᵥ θ
    + (i.reading j).shared ⬝ᵥ (0 : κ → ℝ)) (s := 1) (y := (i.reading j).value)
    (R := |(i.reading j).value| + R * ∑ a, |(i.reading j).own a|) one_pos (by
      rw [dotProduct_zero, add_zero, mul_one]
      exact (abs_sub _ _).trans (add_le_add le_rfl h1))
  simpa [Way.parameters] using h2

/-- What is asked of the numbers `u` (of `V`) and `v` (of `b`): the path is in a bounded set, and
the item's life adds at least `k` whatever else moves the exponent by at most `K` up to `Tm`. -/
def Way.Good (q : Way) (w : JointWay) (life : JointLife ο) (R Tm K k u v : ℝ) : Prop :=
  |q.sV * u| ≤ R ∧ |q.mb + q.sb * v| ≤ R ∧
    ∀ E : ο → ℝ → ℝ, (∀ o, Tame (E o)) → (∀ o t, 0 ≤ t → t ≤ Tm →
      |E o t - q.z * (q.sV * u + (q.mb + q.sb * v) * (t - q.T))| ≤ K) →
      k ≤ jointLifeTerm w (fun _ => q.α) (fun _ => q.β) E life

/-- One item on the way, from below: a multiple of `k p r`, where `p` and `r` are chances of the two
numbers, in the one order or the other, on which the item's life adds at least `k`. -/
theorem item_ge (w : JointWay) (h : ia ≠ ib) {i : JointItem ι κ μ ρ Λ ζ ο}
    (hi : Straight i ia ib r₀ l₀) (hst : JointItem.Steady i) (R Tm : ℝ) (hR : 1 ≤ R) :
    ∃ K : ℝ, 0 ≤ K ∧ ∃ c : ℝ, 0 < c ∧ ∀ q : Way, q.Fine → |q.T| ≤ R → ∀ k p r : ℝ, 0 ≤ k → 0 ≤ p →
      ((∃ I : Set ℝ, MeasurableSet I ∧ ∃ J : ℝ → Set ℝ, (∀ u, MeasurableSet (J u)) ∧
          ENNReal.ofReal p ≤ gaussianReal 0 1 I ∧
          (∀ u ∈ I, ENNReal.ofReal r ≤ gaussianReal 0 1 (J u)) ∧
          ∀ u ∈ I, ∀ v ∈ J u, q.Good w i.life R Tm K k u v) ∨
        (∃ I : Set ℝ, MeasurableSet I ∧ ∃ J : ℝ → Set ℝ, (∀ u, MeasurableSet (J u)) ∧
          ENNReal.ofReal p ≤ gaussianReal 0 1 I ∧
          (∀ v ∈ I, ENNReal.ofReal r ≤ gaussianReal 0 1 (J v)) ∧
          ∀ v ∈ I, ∀ u ∈ J v, q.Good w i.life R Tm K k u v)) →
      ENNReal.ofReal (c * (k * p * r)) ≤ jointSeen w (q.parameters ia ib r₀ l₀) i := by
  obtain ⟨K₀, hK₀⟩ := hst.own_bdd Tm
  obtain ⟨c, hc, hread⟩ := readings_ge (ia := ia) (ib := ib) (r₀ := r₀) (l₀ := l₀) i (R + R * R)
  have hC0 : 0 < (calm ι).toReal := ENNReal.toReal_pos (calm_ne_zero ι) (calm_ne_top ι)
  refine ⟨|K₀| * Fintype.card ι, by positivity, c * (calm ι).toReal, by positivity,
    fun q hq hT k p r hk hp hgood => ?_⟩
  set P : JointParameters ι κ μ ρ Λ ζ ο := q.parameters ia ib r₀ l₀
  let path : (ι → ℝ) → ι → ℝ := fun x => P.mean *ᵥ i.who + q.factor ia ib *ᵥ x
  have hpathm : Measurable path := by
    have : Continuous path := by fun_prop
    exact this.measurable
  have hf0 : Measurable fun θ : ι → ℝ => ENNReal.ofReal (jointReadings P i θ *
      jointLifeTerm w P.scale P.shape (jointExponent P i θ) i.life) :=
    ((jointReadings_meas P i).mul
      (jointLifeTerm_meas w (fun o => Steady.exponent_meas₂ hst P o) _)).ennreal_ofReal
  have hint : jointSeen w P i = ∫⁻ x, ENNReal.ofReal (jointReadings P i (path x) *
      jointLifeTerm w P.scale P.shape (jointExponent P i (path x)) i.life) ∂(independents ι) := by
    rw [jointSeen, jointPaths]
    have : P.cov = q.factor ia ib * (q.factor ia ib)ᵀ := rfl
    rw [this, multivariateGaussian_eq_map]
    refine (lintegral_map (hf0.comp (by fun_prop)) (by fun_prop)).trans ?_
    rfl
  -- the path parameters on the numbers that are asked for
  have hge : ∀ x : ι → ℝ, q.Good w i.life R Tm (|K₀| * Fintype.card ι) k (x ia) (x ib) →
      (∀ l, l ≠ ia → l ≠ ib → |x l| ≤ 1) → ENNReal.ofReal (c * k) ≤
        ENNReal.ofReal (jointReadings P i (path x) *
          jointLifeTerm w P.scale P.shape (jointExponent P i (path x)) i.life) := by
    intro x hx hrest
    have hpath : ∀ j, path x j = if j = ia then q.sV * x ia - (q.mb + q.sb * x ib) * q.T
        else if j = ib then q.mb + q.sb * x ib else q.ε * x j := q.path h hi x
    have hε : ∀ j, j ≠ ia → j ≠ ib → |q.ε * x j| ≤ 1 := fun j h1 h2 => by
      rw [abs_mul, abs_of_nonneg hq.ε0]
      exact (mul_le_mul hq.ε1 (hrest j h1 h2) (abs_nonneg _) zero_le_one).trans_eq (one_mul 1)
    have hread' : c ≤ jointReadings P i (path x) := by
      refine hread q _ fun j => ?_
      rw [hpath]
      split_ifs with h1 h2
      · refine (abs_sub _ _).trans (add_le_add hx.1 ?_)
        rw [abs_mul]
        exact mul_le_mul hx.2.1 hT (abs_nonneg _) (by linarith)
      · nlinarith [hx.2.1]
      · nlinarith [hε j h1 h2]
    have hlife := hx.2.2 (jointExponent P i (path x)) (fun o => Steady.tame hst P _ o)
      fun o t ht htm => by
        have e1 : jointExponent P i (path x) o t = q.z * (i.own l₀ t ⬝ᵥ path x) := by
          simp only [jointExponent, P, Way.parameters, zero_dotProduct, zero_add, dotProduct_zero,
            add_zero, ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
        have e2 : i.own l₀ t ⬝ᵥ path x = q.sV * x ia + (q.mb + q.sb * x ib) * (t - q.T)
            + ∑ j, (if j = ia then 0 else if j = ib then 0 else i.own l₀ t j * (q.ε * x j)) := by
          have : ∀ j, i.own l₀ t j * path x j
              = (if j = ia then i.own l₀ t j * (q.sV * x ia - (q.mb + q.sb * x ib) * q.T) else 0)
                + (if j = ib then i.own l₀ t j * (q.mb + q.sb * x ib) else 0)
                + (if j = ia then 0 else if j = ib then 0 else i.own l₀ t j * (q.ε * x j)) := by
            intro j
            rw [hpath]
            by_cases h1 : j = ia
            · subst h1; simp [h]
            · by_cases h2 : j = ib
              · subst h2; simp [h1]
              · simp [h1, h2]
          simp only [dotProduct, this, Finset.sum_add_distrib, Finset.sum_ite_eq',
            Finset.mem_univ, ite_true, hi.start t ht, hi.slope t ht]
          ring
        rw [e1, e2, mul_add, add_sub_cancel_left, Finset.mul_sum]
        refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
        calc ∑ j, |q.z * (if j = ia then 0 else if j = ib then 0 else i.own l₀ t j * (q.ε * x j))|
            ≤ ∑ _j : ι, |K₀| := by
              refine Finset.sum_le_sum fun j _ => ?_
              split_ifs with h1 h2
              · simp
              · simp
              · have e3 : q.z * (i.own l₀ t j * (q.ε * x j))
                    = (q.z * q.ε) * (i.own l₀ t j * x j) := by ring
                rw [e3, abs_mul (q.z * q.ε), abs_mul (i.own l₀ t j), abs_of_nonneg (mul_nonneg hq.z0 hq.ε0)]
                have e4 := (hK₀ l₀ t j ht htm).trans (le_abs_self _)
                have e5 : |i.own l₀ t j| * |x j| ≤ |K₀| * 1 :=
                  mul_le_mul e4 (hrest j h1 h2) (abs_nonneg _) (abs_nonneg _)
                calc _ ≤ 1 * (|K₀| * 1) := mul_le_mul hq.zε e5 (by positivity) zero_le_one
                  _ = _ := by ring
          _ = _ := by simp [mul_comm]
    refine ENNReal.ofReal_le_ofReal ?_
    exact mul_le_mul hread' hlife hk (hc.le.trans hread')
  have hnum : ENNReal.ofReal (c * (calm ι).toReal * (k * p * r))
      = ENNReal.ofReal (c * k) * calm ι * ENNReal.ofReal r * ENNReal.ofReal p := by
    have e : c * (calm ι).toReal * (k * p * r) = c * k * (calm ι).toReal * p * r := by ring
    rw [e, ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_mul (by positivity),
      ENNReal.ofReal_mul (by positivity), ENNReal.ofReal_toReal (calm_ne_top ι)]
    ring
  have hf : Measurable fun x => ENNReal.ofReal (jointReadings P i (path x) *
      jointLifeTerm w P.scale P.shape (jointExponent P i (path x)) i.life) := hf0.comp hpathm
  rw [hint, hnum]
  rcases hgood with ⟨I, hI, J, hJ, hp', hr', hG⟩ | ⟨I, hI, J, hJ, hp', hr', hG⟩
  · exact two_then_rest h hf hI hJ hp' hr' fun x h1 h2 h3 => hge x (hG _ h1 _ h2) h3
  · exact two_then_rest h.symm hf hI hJ hp' hr' fun x h1 h2 h3 =>
      hge x (hG _ h1 _ h2) fun l h4 h5 => h3 l h5 h4

end Surpyval.DegradationJointThreshold
