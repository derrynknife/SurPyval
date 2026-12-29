/-
Chances of small sets under normal laws, bounded from below, for the joint models of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointModel
import Mathlib.Analysis.InnerProductSpace.ProdL2
import Mathlib.LinearAlgebra.Matrix.Rank

namespace Surpyval.DegradationJointChances

open MeasureTheory ProbabilityTheory Matrix WithLp Set
open scoped ENNReal NNReal BigOperators
open Surpyval.DegradationJointModel

/-- The standard normal density at `R`. -/
noncomputable def bell (R : ℝ) : ℝ := gaussianPDFReal 0 1 R

theorem bell_pos (R : ℝ) : 0 < bell R := gaussianPDFReal_pos _ _ _ one_ne_zero

theorem bell_le {x R : ℝ} (h : |x| ≤ R) : bell R ≤ bell x := by
  simp only [bell, gaussianPDFReal, sub_zero, NNReal.coe_one, mul_one]
  have := sq_le_sq' (abs_le.1 h).1 (abs_le.1 h).2
  gcongr

/-- The chance of an interval is at least its length times the least density in it. -/
theorem standard_interval {R a b : ℝ} (h : ∀ x ∈ Icc a b, |x| ≤ R) :
    ENNReal.ofReal ((b - a) * bell R) ≤ gaussianReal 0 1 (Icc a b) := by
  rw [gaussianReal_apply 0 one_ne_zero, mul_comm, ENNReal.ofReal_mul (bell_pos R).le,
    ← Real.volume_Icc, ← setLIntegral_const]
  exact setLIntegral_mono' measurableSet_Icc fun x hx => ENNReal.ofReal_le_ofReal (bell_le (h x hx))

/-- The chance of a box is the product. -/
theorem independents_box {γ : Type*} [Fintype γ] (s : γ → Set ℝ) :
    independents γ (univ.pi s) = ∏ j, gaussianReal 0 1 (s j) := Measure.pi_pi _ _

/-- The paths next to one path on which rows `X j` change by at most `s`: their chance is at least a
multiple of `s` to the rank of the rows. -/
theorem near_paths {ι J : Type*} [Fintype ι] [DecidableEq ι] [Fintype J] (X : Matrix J ι ℝ)
    (u : ι → ℝ) :
    ∃ c : ℝ, 0 < c ∧ ∀ s : ℝ, 0 < s → s ≤ 1 →
      ENNReal.ofReal (c * s ^ X.rank) ≤
        independents ι {x | (∀ i, |x i - u i| ≤ 1) ∧ ∀ j, |X j ⬝ᵥ (x - u)| ≤ s} := by
  classical
  let W : Submodule ℝ (EuclideanSpace ℝ ι) := Submodule.span ℝ (range fun j => (toLp 2 (X j) : EuclideanSpace ℝ ι))
  let r := Module.finrank ℝ W
  let k := Module.finrank ℝ Wᗮ
  have hr : X.rank = r := by
    rw [← finrank_span_range_row]
    have : W = (Submodule.span ℝ (range X.row)).map
        (WithLp.linearEquiv 2 ℝ (ι → ℝ)).symm.toLinearMap := by
      rw [Submodule.map_span, ← range_comp]; rfl
    show _ = Module.finrank ℝ W
    rw [this, LinearEquiv.finrank_map_eq]
  let b : OrthonormalBasis (Fin r ⊕ Fin k) ℝ (EuclideanSpace ℝ ι) :=
    ((stdOrthonormalBasis ℝ W).prod (stdOrthonormalBasis ℝ Wᗮ)).map W.orthogonalDecomposition.symm
  have hbr : ∀ j q, (inner ℝ (toLp 2 (X j) : EuclideanSpace ℝ ι) (b (Sum.inr q))) = 0 := by
    intro j q
    have h1 : (toLp 2 (X j) : EuclideanSpace ℝ ι) ∈ W := Submodule.subset_span ⟨j, rfl⟩
    have h2 : b (Sum.inr q) = ((stdOrthonormalBasis ℝ Wᗮ q : Wᗮ) : EuclideanSpace ℝ ι) := by
      simp [b, OrthonormalBasis.prod_apply]
    rw [h2]
    exact Submodule.inner_right_of_mem_orthogonal h1 (stdOrthonormalBasis ℝ Wᗮ q).2
  -- the numbers
  obtain ⟨K, hK0, hK⟩ : ∃ K : ℝ, 0 < K ∧ ∀ j, ‖(toLp 2 (X j) : EuclideanSpace ℝ ι)‖ ≤ K := by
    refine ⟨1 + ∑ j, ‖(toLp 2 (X j) : EuclideanSpace ℝ ι)‖, by positivity, fun j => ?_⟩
    have := Finset.single_le_sum (f := fun j => ‖(toLp 2 (X j) : EuclideanSpace ℝ ι)‖) (fun j _ => norm_nonneg _)
      (Finset.mem_univ j)
    linarith
  let N : ℝ := r + k + 1
  have hN : 0 < N := by positivity
  let δ : ℝ := 1 / (N * (1 + K))
  have hδ : 0 < δ := by positivity
  have hδ1 : δ * N ≤ 1 := by
    have : δ * N = 1 / (1 + K) := by simp only [δ]; field_simp
    rw [this, div_le_one (by positivity)]; linarith
  have hδK : δ * N * K ≤ 1 := by
    have : δ * N * K = K / (1 + K) := by simp only [δ]; field_simp
    rw [this, div_le_one (by positivity)]; linarith
  have hδ2 : δ ≤ 1 := by
    have : (1 : ℝ) ≤ N := by simp only [N]; linarith [(Nat.cast_nonneg r : (0:ℝ) ≤ r), (Nat.cast_nonneg k : (0:ℝ) ≤ k)]
    nlinarith
  let a : Fin r ⊕ Fin k → ℝ := fun q => inner ℝ (b q) (toLp 2 u : EuclideanSpace ℝ ι)
  have ha : ∑ q, a q • b q = (toLp 2 u : EuclideanSpace ℝ ι) := b.sum_repr' _
  obtain ⟨R, hR⟩ : ∃ R : ℝ, ∀ q, |a q| + 1 ≤ R :=
    ⟨1 + ∑ q, |a q|, fun q => by
      have := Finset.single_le_sum (f := fun q => |a q|) (fun j _ => abs_nonneg _) (Finset.mem_univ q)
      linarith⟩
  have hB := bell_pos R
  refine ⟨(2 * δ * bell R) ^ r * (2 * δ * bell R) ^ k, by positivity, fun s hs hs1 => ?_⟩
  let wd : Fin r ⊕ Fin k → ℝ := Sum.elim (fun _ => δ * s) fun _ => δ
  have hwd1 : ∀ q, wd q ≤ δ := by
    rintro (q | q)
    · show δ * s ≤ δ; nlinarith
    · exact le_rfl
  let T : Set (EuclideanSpace ℝ ι) := {x | (∀ i, |x i - u i| ≤ 1) ∧ ∀ j, |X j ⬝ᵥ (x.ofLp - u)| ≤ s}
  have hT : MeasurableSet T := by
    refine IsClosed.measurableSet ?_
    have h1 : ∀ i : ι, IsClosed {x : EuclideanSpace ℝ ι | |x i - u i| ≤ 1} := fun i =>
      isClosed_le (by fun_prop) continuous_const
    have h2 : ∀ j : J, IsClosed {x : EuclideanSpace ℝ ι | |X j ⬝ᵥ (x.ofLp - u)| ≤ s} := fun j =>
      isClosed_le (by simp only [dotProduct]; fun_prop) continuous_const
    have h3 : T = (⋂ i, {x : EuclideanSpace ℝ ι | |x i - u i| ≤ 1}) ∩ ⋂ j, {x : EuclideanSpace ℝ ι | |X j ⬝ᵥ (x.ofLp - u)| ≤ s} := by
      ext x; simp [T]
    rw [h3]
    exact (isClosed_iInter h1).inter (isClosed_iInter h2)
  have h1 : independents ι {x | (∀ i, |x i - u i| ≤ 1) ∧ ∀ j, |X j ⬝ᵥ (x - u)| ≤ s}
      = stdGaussian (EuclideanSpace ℝ ι) T := by
    rw [← map_pi_eq_stdGaussian, Measure.map_apply (by fun_prop) hT]
    rfl
  rw [h1, stdGaussian_eq_map_pi_orthonormalBasis b, Measure.map_apply (by fun_prop) hT]
  have hsub : (univ.pi fun q => Icc (a q - wd q) (a q + wd q))
      ⊆ (fun x : Fin r ⊕ Fin k → ℝ => ∑ q, x q • b q) ⁻¹' T := by
    intro x hx
    have hx' : ∀ q, |x q - a q| ≤ wd q := fun q => by
      have := hx q (mem_univ q)
      exact abs_sub_le_iff.2 ⟨by linarith [this.2], by linarith [this.1]⟩
    have hdiff : (∑ q, x q • b q : EuclideanSpace ℝ ι) - toLp 2 u = ∑ q, (x q - a q) • b q := by
      rw [← ha, ← Finset.sum_sub_distrib]; simp [sub_smul]
    constructor
    · intro i
      have h2 : (∑ q, x q • b q : EuclideanSpace ℝ ι) i - u i = ((∑ q, x q • b q : EuclideanSpace ℝ ι) - toLp 2 u) i := rfl
      rw [h2, hdiff, ← Real.norm_eq_abs]
      refine (PiLp.norm_apply_le _ i).trans ((norm_sum_le _ _).trans ?_)
      calc ∑ q, ‖(x q - a q) • b q‖ ≤ ∑ _q : Fin r ⊕ Fin k, δ := by
            refine Finset.sum_le_sum fun q _ => ?_
            rw [norm_smul, b.norm_eq_one, mul_one, Real.norm_eq_abs]
            exact (hx' q).trans (hwd1 q)
        _ ≤ δ * N := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_sum, Fintype.card_fin,
              nsmul_eq_mul, N]
            push_cast
            nlinarith
        _ ≤ 1 := hδ1
    · intro j
      have h2 : X j ⬝ᵥ ((∑ q, x q • b q : EuclideanSpace ℝ ι).ofLp - u)
          = inner ℝ (toLp 2 (X j) : EuclideanSpace ℝ ι) ((∑ q, x q • b q : EuclideanSpace ℝ ι) - toLp 2 u) := by
        generalize (∑ q, x q • b q : EuclideanSpace ℝ ι) = v
        simp [PiLp.inner_apply, dotProduct, mul_comm]
      rw [h2, hdiff, inner_sum, Fintype.sum_sum_type]
      simp only [inner_smul_right, hbr, mul_zero, Finset.sum_const_zero, add_zero]
      refine (Finset.abs_sum_le_sum_abs _ _).trans ?_
      calc ∑ q, |(x (Sum.inl q) - a (Sum.inl q)) * inner ℝ (toLp 2 (X j) : EuclideanSpace ℝ ι) (b (Sum.inl q))|
          ≤ ∑ _q : Fin r, δ * s * K := by
            refine Finset.sum_le_sum fun q _ => ?_
            rw [abs_mul]
            refine mul_le_mul (hx' (Sum.inl q)) ?_ (abs_nonneg _) (by positivity)
            refine (abs_real_inner_le_norm _ _).trans ?_
            rw [b.norm_eq_one, mul_one]
            exact hK j
        _ ≤ (δ * N * K) * s := by
            simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul, N]
            have : 0 ≤ δ * s * K * (k + 1) := by positivity
            nlinarith
        _ ≤ s := by nlinarith
  refine le_trans ?_ (measure_mono hsub)
  rw [independents_box, Fintype.prod_sum_type]
  have hI : ∀ q, ENNReal.ofReal (2 * wd q * bell R)
      ≤ gaussianReal 0 1 (Icc (a q - wd q) (a q + wd q)) := fun q => by
    have := standard_interval (R := R) (a := a q - wd q) (b := a q + wd q) fun x hx => by
      have h3 : |x - a q| ≤ wd q := abs_sub_le_iff.2 ⟨by linarith [hx.2], by linarith [hx.1]⟩
      have h4 := abs_add_le (x - a q) (a q)
      rw [sub_add_cancel] at h4
      linarith [hR q, hwd1 q]
    convert this using 2
    ring
  calc ENNReal.ofReal ((2 * δ * bell R) ^ r * (2 * δ * bell R) ^ k * s ^ X.rank)
      = (∏ _q : Fin r, ENNReal.ofReal (2 * (δ * s) * bell R))
          * ∏ _q : Fin k, ENNReal.ofReal (2 * δ * bell R) := by
        rw [Finset.prod_const, Finset.prod_const, ← ENNReal.ofReal_pow (by positivity),
          ← ENNReal.ofReal_pow (by positivity), ← ENNReal.ofReal_mul (by positivity), hr]
        congr 1
        simp only [Finset.card_univ, Fintype.card_fin]
        ring
    _ ≤ _ := by
        gcongr with q _ q _
        · exact hI (Sum.inl q)
        · exact hI (Sum.inr q)

end Surpyval.DegradationJointChances
