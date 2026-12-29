/-
A joint model has no best answer where a marker is without noise: Theorem 18 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointChances

namespace Surpyval.DegradationJointNoise

open MeasureTheory ProbabilityTheory Matrix WithLp Set
open scoped ENNReal NNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο]

/-- An integral is at least a number times the measure of a set on which the function is at least
that number. -/
theorem lintegral_ge {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} {S : Set Ω}
    (hS : MeasurableSet S) {f : Ω → ℝ≥0∞} {k : ℝ≥0∞} (h : ∀ x ∈ S, k ≤ f x) :
    k * P S ≤ ∫⁻ x, f x ∂P := by
  rw [← setLIntegral_const]
  exact (setLIntegral_mono' hS h).trans (setLIntegral_le_lintegral _ _)

/-- A normal density by the distance in standard deviations. -/
theorem pdf_eq_bell {m s y : ℝ} (hs : 0 < s) :
    gaussianPDFReal m (s ^ 2).toNNReal y = bell ((y - m) / s) / s := by
  have h : ((s ^ 2).toNNReal : ℝ) = s ^ 2 := Real.coe_toNNReal _ (by positivity)
  simp only [bell, gaussianPDFReal, h, NNReal.coe_one, mul_one, sub_zero]
  rw [Real.sqrt_mul (by positivity) (s ^ 2), Real.sqrt_sq hs.le, div_pow, mul_inv]
  have : -(y - m) ^ 2 / (2 * s ^ 2) = -((y - m) ^ 2 / s ^ 2) / 2 := by field_simp
  rw [this]
  ring

theorem pdf_ge {m s y R : ℝ} (hs : 0 < s) (h : |y - m| ≤ R * s) :
    bell R / s ≤ gaussianPDFReal m (s ^ 2).toNNReal y := by
  rw [pdf_eq_bell hs]
  gcongr
  apply bell_le
  rwa [abs_div, abs_of_pos hs, div_le_iff₀ hs]

/-! ### Lives with a constant hazard of 1 -/

theorem cum_plain (w : JointWay) (t : ℝ) : jointCum w 1 1 (fun _ => 0) t = t := by
  cases w <;> simp [jointCum]

theorem haz_plain (w : JointWay) (t : ℝ) : jointHaz w 1 1 (fun _ => 0) t = 1 := by
  cases w <;> simp [jointHaz]

theorem surv_plain (w : JointWay) (t : ℝ) :
    jointSurv w (fun _ : ο => 1) (fun _ => 1) (fun _ _ => 0) t
      = Real.exp (-(Fintype.card ο * t)) := by
  simp [jointSurv, cum_plain w t]

omit [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] in
theorem lifeTerm_plain_pos [Nonempty ο] (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο}
    (hi : i.Sound) :
    0 < jointLifeTerm w (fun _ : ο => 1) (fun _ => 1) (fun _ _ => 0) i.life := by
  have hc : (0 : ℝ) < Fintype.card ο := by exact_mod_cast Fintype.card_pos
  have h := hi.life
  cases hl : i.life with
  | running s => exact jointSurv_pos _ _ _ _ _
  | failed t o =>
    cases o with
    | some o => simp only [jointLifeTerm, haz_plain, one_mul]; exact jointSurv_pos _ _ _ _ _
    | none =>
      simp only [jointLifeTerm, haz_plain, Finset.sum_const, Finset.card_univ, nsmul_eq_mul,
        mul_one]
      exact mul_pos hc (jointSurv_pos _ _ _ _ _)
  | between l u o =>
    rw [hl] at h
    obtain ⟨h0, hlu⟩ := h
    cases o with
    | none =>
      simp only [jointLifeTerm]
      rw [surv_plain w, surv_plain w, sub_pos, Real.exp_lt_exp]
      nlinarith
    | some o =>
      simp only [jointLifeTerm, haz_plain, one_mul]
      have : ∫ x in l..u, jointSurv w (fun _ : ο => 1) (fun _ => 1) (fun _ _ => 0) x
          = ∫ x in l..u, Real.exp (-(Fintype.card ο * x)) := by
        exact intervalIntegral.integral_congr fun x _ => surv_plain w x
      rw [this]
      exact intervalIntegral.intervalIntegral_pos_of_pos
        (Continuous.intervalIntegrable (by fun_prop) _ _) (fun x => Real.exp_pos _) hlu

/-! ### The theorem -/

/-- The rows of the varying path parameters in an item's readings of marker `l`: `X_i`. -/
def rowsOf (i : JointItem ι κ μ ρ Λ ζ ο) (l : μ) :
    Matrix {j : Fin i.n // (i.reading j).marker = l} ι ℝ := fun j => (i.reading j).own

/-- The parameters on the way: the common path parameters `C`, the unit matrix, the noise `s` of
marker `l` and 1 of the others, and a constant hazard that nothing changes. -/
noncomputable def quietWay [DecidableEq μ] (l : μ) (C : κ → ℝ) (s : ℝ) :
    JointParameters ι κ μ ρ Λ ζ ο where
  mean := 0
  cov := 1
  shared := C
  noise k := if k = l then s else 1
  scale _ := 1
  shape _ := 1
  effect _ := 0
  link _ := 0

omit [Fintype ι] [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
theorem quietWay_inside [DecidableEq μ] (l : μ) (C : κ → ℝ) {s : ℝ} (hs : 0 < s) :
    (quietWay l C s : JointParameters ι κ μ ρ Λ ζ ο).Inside where
  cov := PosDef.one
  noise k := by simp only [quietWay]; split_ifs <;> simp [hs]
  scale _ := one_pos
  shape _ := one_pos

/-- One item on that way: at least a multiple of `s ^ (r - n)`. -/
theorem quiet_item [Nonempty ο] [DecidableEq μ] (w : JointWay) (l : μ) (C : κ → ℝ)
    (i : JointItem ι κ μ ρ Λ ζ ο) (hi : i.Sound) (θ : ι → ℝ)
    (hy : ∀ j, (i.reading j).marker = l →
      (i.reading j).value = (i.reading j).own ⬝ᵥ θ + (i.reading j).shared ⬝ᵥ C) :
    ∃ c : ℝ, 0 < c ∧ ∀ s : ℝ, 0 < s → s ≤ 1 →
      ENNReal.ofReal (c * s⁻¹ ^ (Fintype.card {j // (i.reading j).marker = l} - (rowsOf i l).rank))
        ≤ jointSeen w (quietWay l C s) i := by
  obtain ⟨c, hc, hnear⟩ := near_paths (rowsOf i l) θ
  set n := Fintype.card {j // (i.reading j).marker = l} with hn
  have hrn : (rowsOf i l).rank ≤ n := Matrix.rank_le_card_height _
  let k := jointLifeTerm w (fun _ : ο => 1) (fun _ => 1) (fun _ _ => 0) i.life
  have hk : 0 < k := lifeTerm_plain_pos w hi
  let K : Fin i.n → ℝ := fun j => |(i.reading j).value -
    ((i.reading j).own ⬝ᵥ θ + (i.reading j).shared ⬝ᵥ C)| + ∑ a, |(i.reading j).own a|
  let e : Fin i.n → ℝ := fun j => if (i.reading j).marker = l then bell 1 else bell (K j)
  have he : ∀ j, 0 < e j := fun j => by simp only [e]; split_ifs <;> exact bell_pos _
  refine ⟨c * ((∏ j, e j) * k), mul_pos hc (mul_pos (Finset.prod_pos fun j _ => he j) hk),
    fun s hs hs1 => ?_⟩
  let S : Set (ι → ℝ) := {x | (∀ a, |x a - θ a| ≤ 1) ∧ ∀ j, |rowsOf i l j ⬝ᵥ (x - θ)| ≤ s}
  have hS : MeasurableSet S := by
    have h1 : S = (⋂ a, {x : ι → ℝ | |x a - θ a| ≤ 1})
        ∩ ⋂ j, {x : ι → ℝ | |rowsOf i l j ⬝ᵥ (x - θ)| ≤ s} := by ext x; simp [S]
    rw [h1]
    exact ((isClosed_iInter fun a => isClosed_le (by fun_prop) continuous_const).inter
      (isClosed_iInter fun j => isClosed_le
        (by simp only [rowsOf, dotProduct]; fun_prop) continuous_const)).measurableSet
  have hint : jointSeen w (quietWay l C s) i = ∫⁻ x, ENNReal.ofReal
      (jointReadings (quietWay l C s) i x * k) ∂(independents ι) := by
    rw [jointSeen, lintegral_jointPaths i (A := 1) (by simp [quietWay])
      (fun a b h => by simpa using h)]
    refine lintegral_congr fun x => ?_
    have h1 : jointExponent (quietWay l C s) i = fun _ _ _ => 0 := by
      funext θ o t; simp [jointExponent, quietWay]
    simp only [h1]
    simp [quietWay, k]
  have hread : ∀ x ∈ S, (∏ j, e j) * s⁻¹ ^ n ≤ jointReadings (quietWay l C s) i x := by
    intro x hx
    have h2 : (∏ j, e j) * s⁻¹ ^ n
        = ∏ j, e j * (if (i.reading j).marker = l then s⁻¹ else 1) := by
      rw [Finset.prod_mul_distrib, ← Finset.prod_filter, Finset.prod_const, hn,
        Fintype.card_subtype]
    rw [h2, jointReadings]
    refine Finset.prod_le_prod₀ (fun j _ => ?_) fun j _ => ?_
    · have := (he j).le
      split_ifs <;> positivity
    · by_cases hj : (i.reading j).marker = l
      · simp only [e, hj, ite_true, quietWay, ← div_eq_mul_inv]
        refine pdf_ge hs ?_
        rw [hy j hj, one_mul, abs_sub_comm]
        have := hx.2 ⟨j, hj⟩
        simp only [rowsOf, dotProduct_sub] at this
        convert this using 2
        ring
      · simp only [e, hj, ite_false, quietWay, mul_one]
        have := pdf_ge (m := (i.reading j).own ⬝ᵥ x + (i.reading j).shared ⬝ᵥ C) (s := 1)
          (y := (i.reading j).value) (R := K j) one_pos ?_
        · simpa using this
        · have h3 : |(i.reading j).own ⬝ᵥ (θ - x)| ≤ ∑ a, |(i.reading j).own a| := by
            refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun a _ => ?_)
            rw [abs_mul]
            have := hx.1 a
            rw [abs_sub_comm] at this
            exact mul_le_of_le_one_right (abs_nonneg _) this
          rw [mul_one]
          refine le_trans (le_of_eq ?_) ((abs_add_le _ _).trans (add_le_add le_rfl h3))
          rw [dotProduct_sub]
          congr 1
          ring
  rw [hint]
  refine le_trans ?_ (lintegral_ge hS (k := ENNReal.ofReal ((∏ j, e j) * s⁻¹ ^ n * k)) ?_)
  · refine le_trans (le_of_eq ?_) (mul_le_mul_right (hnear s hs hs1) _)
    rw [← ENNReal.ofReal_mul (by have := Finset.prod_pos fun j (_ : j ∈ Finset.univ) => he j; positivity)]
    congr 1
    obtain ⟨q, hq⟩ := Nat.exists_eq_add_of_le hrn
    rw [hq, Nat.add_sub_cancel_left, pow_add]
    have : s⁻¹ ^ (rowsOf i l).rank * s ^ (rowsOf i l).rank = 1 := by
      rw [← mul_pow, inv_mul_cancel₀ hs.ne', one_pow]
    linear_combination (-(c * (∏ j, e j) * k * s⁻¹ ^ q)) * this
  · intro x hx
    exact ENNReal.ofReal_le_ofReal (mul_le_mul_of_nonneg_right (hread x hx) hk.le)

/-- **Theorem 18** of degradation_joint.rst. (None: a marker without noise.) If every item's readings
of marker `l` lie on a path of the model, with common parameters `C` that are the same for all, and
some item has more of them than the rank of its rows, then `L` has no upper limit: with one marker or
several, one failure mode or several, a proportional hazard or a clock that runs faster, any links,
late entry and right truncation. (The covariance is the unit matrix all along, so it holds with
varying parameters that are not correlated as well.) -/
theorem joint_none_without_noise {I : Type*} [Fintype I] [Nonempty ο] [DecidableEq μ] (w : JointWay)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (l : μ) (θ : I → ι → ℝ) (C : κ → ℝ)
    (hy : ∀ i j, ((d i).reading j).marker = l → ((d i).reading j).value
      = ((d i).reading j).own ⬝ᵥ θ i + ((d i).reading j).shared ⬝ᵥ C)
    (hn : ∃ i, (rowsOf (d i) l).rank < Fintype.card {j // ((d i).reading j).marker = l})
    (M : ℝ≥0∞) (hM : M < ⊤) :
    ∃ p : JointParameters ι κ μ ρ Λ ζ ο, p.Inside ∧ p.cov = 1 ∧ M < jointLikelihood w d p := by
  choose c hc hle using fun i => quiet_item w l C (d i) (hd i) (θ i) (hy i)
  let q : I → ℕ := fun i =>
    Fintype.card {j // ((d i).reading j).marker = l} - (rowsOf (d i) l).rank
  have hP : 0 < ∏ i, c i := Finset.prod_pos fun i _ => hc i
  have hq : ∑ i, q i ≠ 0 := by
    obtain ⟨i, hi⟩ := hn
    have := Finset.single_le_sum (f := q) (fun _ _ => Nat.zero_le _) (Finset.mem_univ i)
    have : 0 < q i := Nat.sub_pos_of_lt hi
    omega
  let s : ℝ := min 1 ((∏ i, c i) / (M.toReal + 1))
  have hM0 : 0 < M.toReal + 1 := by positivity
  have hs : 0 < s := lt_min one_pos (by positivity)
  have hs1 : s ≤ 1 := min_le_left _ _
  have hin := quietWay_inside (ρ := ρ) (Λ := Λ) (ζ := ζ) (ο := ο) (ι := ι) l C hs
  refine ⟨quietWay l C s, hin, rfl, ?_⟩
  refine lt_of_lt_of_le ?_ (prod_jointSeen_le w hd hin.valid)
  refine lt_of_lt_of_le ?_ (Finset.prod_le_prod fun i _ => hle i s hs hs1)
  rw [← ENNReal.ofReal_prod_of_nonneg fun i _ => by have := (hc i).le; positivity]
  rw [← ENNReal.ofReal_toReal hM.ne, ENNReal.ofReal_lt_ofReal_iff_of_nonneg ENNReal.toReal_nonneg,
    Finset.prod_mul_distrib, Finset.prod_pow_eq_pow_sum]
  have h1 : s⁻¹ ≤ s⁻¹ ^ ∑ i, q i := le_self_pow₀ ((one_le_inv₀ hs).2 hs1) hq
  have h2 : s * (M.toReal + 1) ≤ ∏ i, c i := by
    rw [← le_div_iff₀ hM0]; exact min_le_right _ _
  calc M.toReal < M.toReal + 1 := by linarith
    _ = (s * (M.toReal + 1)) * s⁻¹ := by field_simp
    _ ≤ (∏ i, c i) * s⁻¹ := by gcongr
    _ ≤ _ := by gcongr

#print axioms joint_none_without_noise

end Surpyval.DegradationJointNoise
