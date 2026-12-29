import SurpyvalProofs.TwoLawsLikelyNear

/-!
# Maximum likelihood for a LogLogistic regression, in large samples

The row "maximum likelihood" of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst` for a LogLogistic: `√N`
times the error of the coefficients goes to a normal law with the variance matrix `3 / beta² C⁻¹`. The page quotes
the classical theorem for such families; here it is proven for this one.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsMeans
open Surpyval.TwoLawsNormal Surpyval.TwoLawsInfinite Surpyval.TwoLawsKappa Surpyval.TwoLawsScore
open Surpyval.TwoLawsMostLikely Surpyval.TwoLawsLikelyNear Surpyval.TwoLawsMeansNormal

namespace Surpyval.TwoLawsLikelyNormal

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω} [IsProbabilityMeasure Pr]
  {P' : Measure Ω'} [IsProbabilityMeasure P'] {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ}
  {alpha beta : ℝ}

/-- the standard age of `t` -/
noncomputable def std (alpha beta t : ℝ) : ℝ := beta * (log t - log alpha)

lemma std_meas : Measurable (std alpha beta) := by unfold std; fun_prop

section law
variable (h : RandomSample Pr T Z) (ha : 0 < alpha) (hb : 0 < beta) (hl : IsLogLogistic Pr (T 0) alpha beta)
include h ha hb hl

/-- A mean over the standard age, as an integral over `y = e^w`. -/
lemma mean_std {f : ℝ → ℝ} (hf : Measurable f) :
    (Integrable (fun ω => f (std alpha beta (T 0 ω))) Pr ↔
      IntegrableOn (fun y => f (log y) / (1 + y) ^ 2) (Ioi 0)) ∧
      ∫ ω, f (std alpha beta (T 0 ω)) ∂Pr = ∫ y in Ioi 0, f (log y) / (1 + y) ^ 2 := by
  have h1 : (fun ω => f (std alpha beta (T 0 ω))) =ᵐ[Pr] fun ω => f (log ((T 0 ω / alpha) ^ beta)) := by
    filter_upwards [h.pos] with ω hω
    rw [log_rpow (by positivity), log_div hω.ne' ha.ne', std]
  obtain ⟨k1, k2⟩ := mean_of_law ha hb (T_meas h) hl (G := fun y => f (log y)) (hf.comp measurable_log)
  exact ⟨(integrable_congr h1).trans k1, (integral_congr_ae h1).trans k2⟩

lemma std_aem {f : ℝ → ℝ} (hf : Measurable f) : AEStronglyMeasurable (fun ω => f (std alpha beta (T 0 ω))) Pr :=
  ((hf.comp std_meas).comp_aemeasurable (T_meas h)).aestronglyMeasurable

lemma std_two : MemLp (fun ω => std alpha beta (T 0 ω)) 2 Pr :=
  (memLp_two_iff_integrable_sq (std_aem h ha hb hl measurable_id)).mpr
    ((mean_std h ha hb hl (f := fun w => w ^ 2) (by fun_prop)).1.mpr logistic_moments.1)

/-- what is not above a multiple of `1 + |w|` has a mean square -/
lemma two_of_le {f : ℝ → ℝ} (hf : Measurable f) {c : ℝ} (hc : ∀ w, |f w| ≤ c * (1 + |w|)) :
    MemLp (fun ω => f (std alpha beta (T 0 ω))) 2 Pr := by
  have h1 : MemLp (fun ω => c * (1 + |std alpha beta (T 0 ω)|)) 2 Pr :=
    ((memLp_const 1).add (std_two h ha hb hl).abs).const_mul c
  exact h1.mono' (std_aem h ha hb hl hf) (Eventually.of_forall fun ω => hc _)

end law

/-! ## The matrix that holds the distance -/

/-- its limit -/
noncomputable def heldBy (Pr : Measure Ω) (T : ℕ → Ω → ℝ) (Z : ℕ → Ω → Fin p → ℝ) (alpha beta M : ℝ) :
    Matrix (Fin (p + 2)) (Fin (p + 2)) ℝ := fun i j =>
  ∫ ω, weight p beta M (std alpha beta (T 0 ω)) * rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) i *
    rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) j ∂Pr + if i = 0 ∧ j = 0 then own beta else 0

lemma weight_meas (M : ℝ) : Measurable (weight p beta M) := by
  unfold weight sizeOf'; have := om_meas; fun_prop

lemma row_meas (i : Fin (p + 2)) : Measurable fun y : (Fin p → ℝ) × ℝ => rowOf beta y i := by
  refine Fin.cases ?_ (fun j => ?_) i
  · simp only [rowOf, Fin.cons_zero]; fun_prop
  · simp only [rowOf, Fin.cons_succ]; exact ((measurable_one j).comp measurable_fst).neg

lemma weight_pos (hb : 0 < beta) {M : ℝ} (hM : 0 ≤ M) (u : ℝ) : 0 < weight p beta M u :=
  div_pos (om_pos u) (by have := size_pos (p := p) hb hM u; linarith)

lemma row_le (hb : 0 < beta) {M : ℝ} (hM : 0 ≤ M) {y : (Fin p → ℝ) × ℝ} (hu : ∀ i, |withOne y.1 i| ≤ M)
    (i : Fin (p + 2)) : |rowOf beta y i| ≤ sizeOf' p beta M y.2 := by
  have h1 : 0 ≤ |y.2| / beta := by positivity
  have h2 : M ≤ (p + 1) * M := by nlinarith [mul_nonneg (Nat.cast_nonneg (α := ℝ) p) hM]
  refine Fin.cases ?_ (fun j => ?_) i
  · simp only [rowOf, Fin.cons_zero, sizeOf', abs_div, abs_of_pos hb]; linarith
  · simp only [rowOf, Fin.cons_succ, sizeOf', abs_neg]; linarith [hu j]

section held
variable (h : RandomSample Pr T Z) (ha : 0 < alpha) (hb : 0 < beta) (hl : IsLogLogistic Pr (T 0) alpha beta)
  {M : ℝ} (hM : 0 ≤ M) (hu : ∀ᵐ ω ∂Pr, ∀ i, |withOne (Z 0 ω) i| ≤ M)
include h ha hb hl hM

lemma size_two : MemLp (fun ω => sizeOf' p beta M (std alpha beta (T 0 ω))) 2 Pr := by
  refine two_of_le h ha hb hl (by unfold sizeOf'; fun_prop) (c := 1 / beta + (p + 1) * M) fun w => ?_
  rw [abs_of_nonneg (size_pos hb hM w), sizeOf']
  have h1 : 0 ≤ (p + 1) * M * |w| := by positivity
  have h2 : 0 ≤ 1 / beta := by positivity
  have h3 : |w| / beta = 1 / beta * |w| := by ring
  rw [h3]; nlinarith

include hu

lemma entry_int (i j : Fin (p + 2)) : Integrable (fun ω => weight p beta M (std alpha beta (T 0 ω)) *
    rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) i * rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) j) Pr := by
  have hm : Measurable fun y : (Fin p → ℝ) × ℝ => weight p beta M (std alpha beta y.2) *
      rowOf beta (y.1, std alpha beta y.2) i * rowOf beta (y.1, std alpha beta y.2) j := by
    have h1 : Measurable fun y : (Fin p → ℝ) × ℝ => (y.1, std alpha beta y.2) :=
      measurable_fst.prodMk (std_meas.comp measurable_snd)
    exact (((weight_meas M).comp (std_meas.comp measurable_snd)).mul ((row_meas i).comp h1)).mul
      ((row_meas j).comp h1)
  have h2 : Integrable (fun ω => sizeOf' p beta M (std alpha beta (T 0 ω)) ^ 2) Pr :=
    (size_two h ha hb hl hM).integrable_sq
  refine h2.mono' (hm.comp_aemeasurable (pair_meas h)).aestronglyMeasurable ?_
  filter_upwards [hu] with ω hω
  set u := std alpha beta (T 0 ω)
  have h3 := size_pos (p := p) hb hM u
  have h4 : weight p beta M u ≤ 1 := by
    rw [weight, div_le_one (by linarith)]; linarith [om_le u]
  rw [norm_mul, norm_mul, norm_eq_abs, norm_eq_abs, norm_eq_abs, abs_of_pos (weight_pos hb hM u)]
  have h5 := row_le (y := (Z 0 ω, u)) hb hM hω i
  have h6 := row_le (y := (Z 0 ω, u)) hb hM hω j
  calc _ ≤ 1 * sizeOf' p beta M u * sizeOf' p beta M u := by gcongr
    _ = _ := by ring

lemma held_form (v : Fin (p + 2) → ℝ) : v ⬝ᵥ heldBy Pr T Z alpha beta M *ᵥ v =
    ∫ ω, weight p beta M (std alpha beta (T 0 ω)) *
      (rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) ⬝ᵥ v) ^ 2 ∂Pr + own beta * v 0 ^ 2 := by
  simp only [mix_sq]
  rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
    (entry_int h ha hb hl hM hu i j).const_mul _]
  have h1 : ∀ i, ∫ ω, ∑ j, v i * v j * (weight p beta M (std alpha beta (T 0 ω)) *
      rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) i * rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) j) ∂Pr =
      ∑ j, v i * v j * ∫ ω, weight p beta M (std alpha beta (T 0 ω)) *
        rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) i * rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) j ∂Pr := by
    intro i
    rw [integral_finsetSum _ fun j _ => (entry_int h ha hb hl hM hu i j).const_mul _]
    exact Finset.sum_congr rfl fun j _ => integral_const_mul _ _
  rw [Finset.sum_congr rfl fun i _ => h1 i]
  have h2 : own beta * v 0 ^ 2 = ∑ i, ∑ j, v i * v j * if i = 0 ∧ j = 0 then own beta else 0 := by
    rw [Finset.sum_eq_single 0 (fun i _ hi => by simp [hi]) (by simp),
      Finset.sum_eq_single 0 (fun j _ hj => by simp [hj]) (by simp)]
    simp; ring
  rw [h2, ← Finset.sum_add_distrib, dotProduct]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [mulVec, dotProduct, Finset.mul_sum, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun j _ => by rw [heldBy]; ring

lemma held_posDef : (heldBy Pr T Z alpha beta M).PosDef := by
  refine PosDef.of_dotProduct_mulVec_pos ?_ fun v hv => ?_
  · ext i j
    simp only [conjTranspose_apply, star_trivial, heldBy, and_comm (a := j = 0)]
    congr 2; funext ω; ring
  rw [star_trivial, held_form h ha hb hl hM hu]
  have h1 : 0 < own beta := by unfold own; positivity
  have h2 : ∀ ω, 0 ≤ weight p beta M (std alpha beta (T 0 ω)) *
      (rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) ⬝ᵥ v) ^ 2 := fun ω =>
    mul_nonneg (weight_pos hb hM _).le (sq_nonneg _)
  have h3 : 0 ≤ ∫ ω, weight p beta M (std alpha beta (T 0 ω)) *
      (rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) ⬝ᵥ v) ^ 2 ∂Pr := integral_nonneg h2
  by_cases hv0 : v 0 = 0
  · refine lt_of_le_of_ne (by positivity) fun h0 => hv ?_
    rw [hv0] at h0
    have h4 : ∫ ω, weight p beta M (std alpha beta (T 0 ω)) *
        (rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) ⬝ᵥ v) ^ 2 ∂Pr = 0 := by simpa using h0.symm
    have h5 : Integrable (fun ω => weight p beta M (std alpha beta (T 0 ω)) *
        (rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) ⬝ᵥ v) ^ 2) Pr := by
      simp only [mix_sq]
      exact integrable_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ =>
        (entry_int h ha hb hl hM hu i j).const_mul _
    rw [integral_eq_zero_iff_of_nonneg h2 h5] at h4
    -- so the mix of 1 and the covariates is 0
    set g : Fin (p + 1) → ℝ := fun i => v i.succ with hg
    have h6 : ∀ᵐ ω ∂Pr, withOne (Z 0 ω) ⬝ᵥ g = 0 := by
      filter_upwards [h4] with ω hω
      have h7 := (mul_eq_zero.mp hω).resolve_left (weight_pos hb hM _).ne'
      have h8 := pow_eq_zero_iff two_ne_zero |>.mp h7
      have h9 : rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) ⬝ᵥ v = -(withOne (Z 0 ω) ⬝ᵥ g) := by
        show ∑ i : Fin (p + 1 + 1), rowOf beta (Z 0 ω, std alpha beta (T 0 ω)) i * v i = _
        rw [Fin.sum_univ_succ, hv0]
        simp only [rowOf, Fin.cons_succ, mul_zero, zero_add, neg_mul, Finset.sum_neg_distrib]
        rfl
      rw [h9] at h8; linarith
    have h10 : g ⬝ᵥ second Pr Z *ᵥ g = 0 := by
      have h11 : g ⬝ᵥ second Pr Z *ᵥ g = ∫ ω, 1 * (withOne (Z 0 ω) ⬝ᵥ g) ^ 2 ∂Pr := by
        have pt : ∀ ω, 1 * (withOne (Z 0 ω) ⬝ᵥ g) ^ 2 =
            ∑ i, ∑ j, g i * g j * (withOne (Z 0 ω) i * withOne (Z 0 ω) j) := fun ω => by
          rw [mix_sq]; simp only [one_mul]
        simp only [pt]
        rw [integral_finsetSum _ fun i _ => integrable_finsetSum _ fun j _ => (prod_int h i j).const_mul _]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [integral_finsetSum _ fun j _ => (prod_int h i j).const_mul _, mulVec, dotProduct, Finset.mul_sum]
        exact Finset.sum_congr rfl fun j _ => by rw [integral_const_mul, second]; ring
      rw [h11, integral_eq_zero_of_ae]
      filter_upwards [h6] with ω hω; simp [hω]
    have h12 : g = 0 := by
      by_contra hne
      have := (second_posDef h).dotProduct_mulVec_pos hne
      rw [star_trivial, h10] at this; exact lt_irrefl _ this
    funext i
    refine Fin.cases hv0 (fun j => ?_) i
    exact congrFun h12 j
  · positivity

end held

end Surpyval.TwoLawsLikelyNormal

#print axioms Surpyval.TwoLawsLikelyNormal.held_posDef
