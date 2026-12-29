/-
One-dimensional normal integrals and a little linear algebra, for Theorem 20 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointDensity

namespace Surpyval.DegradationJointMarginal

open MeasureTheory ProbabilityTheory Set
open scoped ENNReal NNReal BigOperators
open Surpyval.DegradationJointModel

/-! ### One normal number -/

/-- The mean of `e ^ (- k (x - a) ^ 2)` for a normal `x`. -/
theorem gauss_square {k : ℝ} (hk : 0 ≤ k) (m a : ℝ) (v : ℝ≥0) :
    ∫⁻ x, ENNReal.ofReal (Real.exp (-(k * (x - a) ^ 2))) ∂(gaussianReal m v)
      = ENNReal.ofReal ((Real.sqrt (1 + 2 * k * v))⁻¹
          * Real.exp (-(k * (m - a) ^ 2 / (1 + 2 * k * v)))) := by
  by_cases hv : v = 0
  · subst hv
    rw [gaussianReal_zero_var, lintegral_dirac]
    simp
  have hv0 : (0 : ℝ) < v := by positivity
  set W : ℝ := 1 + 2 * k * v with hW
  have hW0 : 0 < W := by positivity
  let v' : ℝ≥0 := ⟨v / W, by positivity⟩
  have hv' : (v' : ℝ) = v / W := rfl
  have hv'0 : v' ≠ 0 := by
    intro h
    have : (v' : ℝ) = 0 := by rw [h]; rfl
    rw [hv'] at this
    exact (div_pos hv0 hW0).ne' this
  let m' : ℝ := (m + 2 * k * v * a) / W
  have hpt : ∀ x : ℝ, gaussianPDFReal m v x * Real.exp (-(k * (x - a) ^ 2))
      = (Real.sqrt W)⁻¹ * Real.exp (-(k * (m - a) ^ 2 / W)) * gaussianPDFReal m' v' x := by
    intro x
    simp only [gaussianPDFReal, hv']
    have e1 : Real.sqrt (2 * Real.pi * v) = Real.sqrt W * Real.sqrt (2 * Real.pi * (v / W)) := by
      rw [← Real.sqrt_mul hW0.le]; congr 1; field_simp
    have e2 : -(x - m) ^ 2 / (2 * v) + -(k * (x - a) ^ 2)
        = -(k * (m - a) ^ 2 / W) + -(x - m') ^ 2 / (2 * (v / W)) := by
      simp only [m']
      field_simp
      rw [hW]; ring
    rw [e1, mul_inv, mul_assoc, ← Real.exp_add, e2, Real.exp_add]
    ring
  rw [gaussianReal_of_var_ne_zero _ hv,
    lintegral_withDensity_eq_lintegral_mul _ (measurable_gaussianPDF m v) (by fun_prop)]
  have h1 : ∀ x : ℝ, (gaussianPDF m v * fun x => ENNReal.ofReal (Real.exp (-(k * (x - a) ^ 2)))) x
      = ENNReal.ofReal ((Real.sqrt W)⁻¹ * Real.exp (-(k * (m - a) ^ 2 / W)))
          * gaussianPDF m' v' x := by
    intro x
    simp only [Pi.mul_apply, gaussianPDF]
    rw [← ENNReal.ofReal_mul (gaussianPDFReal_nonneg _ _ _), hpt,
      ENNReal.ofReal_mul (by positivity)]
  rw [lintegral_congr h1, lintegral_const_mul _ (measurable_gaussianPDF m' v'),
    lintegral_gaussianPDF_eq_one _ hv'0, mul_one]

/-- The mean of the size of a standard normal number. -/
noncomputable def meanAbs : ℝ := ∫ x, |x| ∂(gaussianReal 0 1)

theorem meanAbs_nonneg : 0 ≤ meanAbs := integral_nonneg fun _ => abs_nonneg _

theorem gauss_abs (m : ℝ) (v : ℝ≥0) :
    ∫⁻ x, ENNReal.ofReal |x| ∂(gaussianReal m v)
      ≤ ENNReal.ofReal (|m| + Real.sqrt v * meanAbs) := by
  have hmap : gaussianReal m v = (gaussianReal 0 1).map fun x => m + Real.sqrt v * x := by
    have h1 := gaussianReal_map_const_mul (μ := 0) (v := 1) (Real.sqrt v)
    have h2 := gaussianReal_map_const_add (μ := Real.sqrt v * 0)
      (v := .mk (Real.sqrt v ^ 2) (sq_nonneg _) * 1) m
    rw [← h1, Measure.map_map (by fun_prop) (by fun_prop)] at h2
    have h3 : (NNReal.mk (Real.sqrt v ^ 2) (sq_nonneg _) * 1 : ℝ≥0) = v := by
      ext; simp
    rw [h3, mul_zero, zero_add] at h2
    rw [← h2]; rfl
  have hint : Integrable (fun x : ℝ => |x|) (gaussianReal 0 1) :=
    (memLp_id_gaussianReal 1).integrable (by simp) |>.abs
  rw [hmap, lintegral_map (by fun_prop) (by fun_prop)]
  calc ∫⁻ x, ENNReal.ofReal |m + Real.sqrt v * x| ∂(gaussianReal 0 1)
      ≤ ∫⁻ x, ENNReal.ofReal (|m| + Real.sqrt v * |x|) ∂(gaussianReal 0 1) := by
        refine lintegral_mono fun x => ENNReal.ofReal_le_ofReal ?_
        refine (abs_add_le _ _).trans (le_of_eq ?_)
        rw [abs_mul, abs_of_nonneg (Real.sqrt_nonneg _)]
    _ = ENNReal.ofReal (∫ x, (|m| + Real.sqrt v * |x|) ∂(gaussianReal 0 1)) := by
        refine (ofReal_integral_eq_lintegral_ofReal (f := fun x : ℝ => |m| + Real.sqrt v * |x|)
          ((integrable_const _).add (hint.const_mul _)) ?_).symm
        exact Filter.Eventually.of_forall fun x => by positivity
    _ = _ := by
        rw [integral_add (integrable_const _) (hint.const_mul _), integral_const_mul]
        simp [meanAbs]

/-! ### What the rows determine -/

/-- A linear function that is 0 wherever finitely many others are is a combination of them. -/
theorem combination {V J : Type*} [AddCommGroup V] [Module ℝ V] [Fintype J]
    (T : V →ₗ[ℝ] (J → ℝ)) (f : V →ₗ[ℝ] ℝ) (h : ∀ v, T v = 0 → f v = 0) :
    ∃ g : J → ℝ, ∀ v, f v = ∑ r, g r * T v r := by
  classical
  have h1 : f ∈ LinearMap.range T.dualMap := by
    rw [LinearMap.range_dualMap_eq_dualAnnihilator_ker, Submodule.mem_dualAnnihilator]
    exact fun v hv => h v hv
  obtain ⟨φ, hφ⟩ := h1
  refine ⟨fun r => φ (Pi.single r 1), fun v => ?_⟩
  have h2 : f v = φ (T v) := by rw [← hφ]; rfl
  rw [h2]
  conv_lhs => rw [show T v = ∑ r, T v r • (Pi.single r 1 : J → ℝ) from by
    funext s; simp [Finset.sum_apply, Pi.single_apply]]
  rw [map_sum]
  exact Finset.sum_congr rfl fun r _ => by rw [map_smul, smul_eq_mul, mul_comm]

/-- The same as a bound of squares. -/
theorem combination_sq {V J : Type*} [AddCommGroup V] [Module ℝ V] [Fintype J]
    (T : V →ₗ[ℝ] (J → ℝ)) (f : V →ₗ[ℝ] ℝ) (h : ∀ v, T v = 0 → f v = 0) :
    ∃ G : ℝ, 0 ≤ G ∧ ∀ v, f v ^ 2 ≤ G * ∑ r, T v r ^ 2 := by
  obtain ⟨g, hg⟩ := combination T f h
  refine ⟨∑ r, g r ^ 2, Finset.sum_nonneg fun r _ => sq_nonneg _, fun v => ?_⟩
  rw [hg v]
  exact Finset.sum_mul_sq_le_sq_mul_sq _ _ _

/-- A bound from below of a sum, one place for each term, is one of the sum of the least values. -/
theorem le_sum_iInf {I Θ : Type*} [Fintype I] [Nonempty Θ] {Q : I → Θ → ℝ}
    {b : ℝ} (h : ∀ t : I → Θ, b ≤ ∑ i, Q i (t i)) :
    b ≤ ∑ i, ⨅ t, Q i t := by
  refine le_of_forall_pos_le_add fun ε hε => ?_
  let e : ℝ := ε / (Fintype.card I + 1)
  have he : 0 < e := by positivity
  have h1 : ∀ i, ∃ t, Q i t < (⨅ t, Q i t) + e := fun i =>
    exists_lt_of_ciInf_lt (lt_add_of_pos_right _ he)
  choose t ht using h1
  calc b ≤ ∑ i, Q i (t i) := h t
    _ ≤ ∑ i, ((⨅ t, Q i t) + e) := Finset.sum_le_sum fun i _ => (ht i).le
    _ = ∑ i, (⨅ t, Q i t) + Fintype.card I * e := by
        rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
    _ ≤ _ := by
        gcongr
        simp only [e]
        rw [← mul_div_assoc, div_le_iff₀ (by positivity)]
        nlinarith

/-! ### Powers and exponentials -/

theorem poly_exp (n : ℕ) {b : ℝ} (hb : 0 < b) :
    ∃ C : ℝ, 0 < C ∧ ∀ x : ℝ, 0 ≤ x → (1 + x) ^ n * Real.exp (-(b * x ^ 2)) ≤ C := by
  refine ⟨n.factorial * Real.exp (1 + 1 / (4 * b)), by positivity, fun x hx => ?_⟩
  have h1 : (1 + x) ^ n ≤ n.factorial * Real.exp (1 + x) := by
    have := Real.pow_div_factorial_le_exp (1 + x) (by linarith) n
    rwa [div_le_iff₀ (by positivity), mul_comm] at this
  have h2 : 1 + x + -(b * x ^ 2) ≤ 1 + 1 / (4 * b) := by
    have h3 : 1 / (4 * b) - x + b * x ^ 2 = b * (x - 1 / (2 * b)) ^ 2 := by field_simp; ring
    have h4 : 0 ≤ b * (x - 1 / (2 * b)) ^ 2 := by positivity
    linarith
  calc (1 + x) ^ n * Real.exp (-(b * x ^ 2))
      ≤ n.factorial * Real.exp (1 + x) * Real.exp (-(b * x ^ 2)) := by gcongr
    _ = n.factorial * Real.exp (1 + x + -(b * x ^ 2)) := by rw [mul_assoc, ← Real.exp_add]
    _ ≤ _ := by gcongr

theorem poly_exp_inv (n : ℕ) {b : ℝ} (hb : 0 < b) :
    ∃ C : ℝ, 0 < C ∧ ∀ x : ℝ, 0 ≤ x → (1 + x) ^ n * Real.exp (-(b * x ^ 2)) ≤ C / (1 + x) := by
  obtain ⟨C, hC, h⟩ := poly_exp (n + 1) hb
  refine ⟨C, hC, fun x hx => ?_⟩
  rw [le_div_iff₀ (by linarith)]
  refine le_trans (le_of_eq ?_) (h x hx)
  ring

/-- A noise that goes to 0 or to infinity. -/
theorem noise_ends (F N : ℕ) (hN : F < N) {a : ℝ} (ha : 0 < a) :
    ∃ C : ℝ, 0 < C ∧ ∀ s : ℝ, 0 < s →
      (1 + s) ^ F * s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2)) ≤ C * min s s⁻¹ := by
  obtain ⟨C, hC, h⟩ := poly_exp (N + 1) ha
  refine ⟨2 ^ F * (1 + C), by positivity, fun s hs => ?_⟩
  have hi : 0 < s⁻¹ := inv_pos.2 hs
  have hss : s * s⁻¹ = 1 := mul_inv_cancel₀ hs.ne'
  rcases le_total s 1 with h1 | h1
  · have h2 : 1 ≤ s⁻¹ := (one_le_inv₀ hs).2 h1
    rw [min_eq_left (h1.trans h2)]
    have h3 : s⁻¹ ^ (N + 1) * Real.exp (-(a * s⁻¹ ^ 2)) ≤ C := by
      refine le_trans ?_ (h s⁻¹ hi.le)
      gcongr; linarith
    have h4 : s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2)) ≤ C * s := by
      calc s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2))
          = s⁻¹ ^ (N + 1) * Real.exp (-(a * s⁻¹ ^ 2)) * s := by
            rw [pow_succ s⁻¹ N]; linear_combination (-(s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2)))) * hss
        _ ≤ C * s := by gcongr
    calc (1 + s) ^ F * s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2))
        = (1 + s) ^ F * (s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2))) := by ring
      _ ≤ 2 ^ F * (C * s) := by gcongr; linarith
      _ ≤ _ := by
          have : 0 < (2 : ℝ) ^ F * s := by positivity
          nlinarith
  · have h2 : s⁻¹ ≤ 1 := inv_le_one_of_one_le₀ h1
    rw [min_eq_right (h2.trans h1)]
    have h3 : Real.exp (-(a * s⁻¹ ^ 2)) ≤ 1 := Real.exp_le_one_iff.2 (by
      have : 0 ≤ a * s⁻¹ ^ 2 := by positivity
      linarith)
    have h4 : (1 + s) ^ F * s⁻¹ ^ N ≤ 2 ^ F * s⁻¹ := by
      calc (1 + s) ^ F * s⁻¹ ^ N ≤ (2 * s) ^ F * s⁻¹ ^ (F + 1) := by
            gcongr ?_ * ?_
            · gcongr; linarith
            · exact pow_le_pow_of_le_one hi.le h2 hN
        _ = 2 ^ F * (s * s⁻¹) ^ F * s⁻¹ := by rw [mul_pow, mul_pow, pow_succ]; ring
        _ = _ := by rw [hss, one_pow, mul_one]
    calc (1 + s) ^ F * s⁻¹ ^ N * Real.exp (-(a * s⁻¹ ^ 2)) ≤ 2 ^ F * s⁻¹ * 1 := by gcongr
      _ ≤ _ := by
          have : 0 < (2 : ℝ) ^ F * s⁻¹ := by positivity
          nlinarith

end Surpyval.DegradationJointMarginal
