import Mathlib.MeasureTheory.Integral.Marginal
import Mathlib.MeasureTheory.Measure.WithDensity
import Mathlib.MeasureTheory.Integral.Lebesgue.Markov
import Mathlib.Analysis.Convex.SpecificFunctions.Basic
import Mathlib.Analysis.Convex.Jensen
import Mathlib.Algebra.BigOperators.Field
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# A region that holds the true parameters with at least its chance

Theorem 1 of `docs/proofs/guaranteed_bounds.rst`. The units are independent, and unit `i` is seen as a `y` of `E i` with the density `p θ i y` for a measure `μ i` that hangs on no parameter: an age is
against length, "still running at 9" against a point's weight, a range of ages against a count. The units are dealt into `B` parts, `R` times. For each part a guess is made from its own units alone: points
`G r k j` with weights `w r k j`. `evidence` is how likely the other units are under it, and `cutOff` the cut that the code works out.

* `split_mean_le_one`: the likelihood ratio of a guess to the truth, on units that the guess never saw, is 1 at most on average.
* `guaranteed_region`: the true parameters are outside the region `2 (top - l(θ)) < cutOff` with a chance of `α` at most. Nothing is asked of the guesses but where they come from, and nothing of `top`.
* `guaranteed_any_order`: the same where not the units themselves are dealt but their places in an order that hangs on the data, by age say. The chance is then over the draw of the deals too, and a draw has
  to be as likely as the same one with the places in another order.
-/

open MeasureTheory Finset ENNReal

namespace Surpyval

variable {ι : Type*} [Fintype ι] [DecidableEq ι] {E : ι → Type*} [∀ i, MeasurableSpace (E i)]

omit [Fintype ι] in
/-- A product of functions of one unit each, with means of 1 at most, has a mean of 1 at most over any of the units. -/
theorem marginal_prod_le_one (ν : ∀ i, Measure (E i)) [∀ i, SigmaFinite (ν i)] (f : ∀ i, E i → ℝ≥0∞) (hf : ∀ i, Measurable (f i)) (h1 : ∀ i, ∫⁻ y, f i y ∂ν i ≤ 1)
    (s : Finset ι) (x : ∀ i, E i) : (∫⋯∫⁻_s, (fun z => ∏ i ∈ s, f i (z i)) ∂ν) x ≤ 1 := by
  induction s using Finset.induction_on generalizing x with
  | empty => simp
  | insert i s hi ih =>
    have mp : Measurable fun z : ∀ i, E i => ∏ j ∈ insert i s, f j (z j) := Finset.measurable_prod _ fun j _ => (hf j).comp (measurable_pi_apply j)
    rw [lmarginal_insert' _ mp hi]
    refine le_trans (lmarginal_mono (g := fun z => ∏ j ∈ s, f j (z j)) (fun z => ?_) x) (ih x)
    have h : ∀ y, ∏ j ∈ insert i s, f j (Function.update z i y j) = f i y * ∏ j ∈ s, f j (z j) := by
      intro y
      rw [Finset.prod_insert hi, Function.update_self]
      congr 1
      refine Finset.prod_congr rfl fun j hj => ?_
      rw [Function.update_of_ne (by rintro rfl; exact hi hj)]
    simp only [h]
    rw [lintegral_mul_const _ (hf i)]
    calc (∫⁻ y, f i y ∂ν i) * ∏ j ∈ s, f j (z j) ≤ 1 * ∏ j ∈ s, f j (z j) := by gcongr; exact h1 i
      _ = _ := one_mul _

variable {Θ : Type*} [MeasurableSpace Θ]

/-- The law of unit `i` when the parameters are `θ`. -/
noncomputable def unitLaw (μ : ∀ i, Measure (E i)) (p : Θ → ∀ i, E i → ℝ) (θ : Θ) (i : ι) : Measure (E i) :=
  (μ i).withDensity fun y => ENNReal.ofReal (p θ i y)

omit [Fintype ι] [DecidableEq ι] [MeasurableSpace Θ] in
theorem unitLaw_isProbability {μ : ∀ i, Measure (E i)} {p : Θ → ∀ i, E i → ℝ} (h1 : ∀ θ i, ∫⁻ y, ENNReal.ofReal (p θ i y) ∂μ i = 1) (θ : Θ) (i : ι) :
    IsProbabilityMeasure (unitLaw μ p θ i) :=
  ⟨by rw [unitLaw, withDensity_apply _ MeasurableSet.univ, Measure.restrict_univ, h1]⟩

omit [Fintype ι] [DecidableEq ι] in
/-- On average over what the truth `θ₀` gives, one unit is no more likely under `θ` than under `θ₀`. -/
theorem ratio_mean_le_one {μ : ∀ i, Measure (E i)} {p : Θ → ∀ i, E i → ℝ} (hm : ∀ i, Measurable fun z : Θ × E i => p z.1 i z.2) (hp : ∀ θ i y, 0 < p θ i y)
    (h1 : ∀ θ i, ∫⁻ y, ENNReal.ofReal (p θ i y) ∂μ i = 1) (θ₀ θ : Θ) (i : ι) : ∫⁻ y, ENNReal.ofReal (p θ i y / p θ₀ i y) ∂unitLaw μ p θ₀ i ≤ 1 := by
  have m : ∀ θ, Measurable (p θ i) := fun θ => (hm i).comp measurable_prodMk_left
  have mr : Measurable fun y => ENNReal.ofReal (p θ i y / p θ₀ i y) := ((m θ).div (m θ₀)).ennreal_ofReal
  rw [unitLaw, lintegral_withDensity_eq_lintegral_mul _ (m θ₀).ennreal_ofReal mr, ← h1 θ i]
  refine le_of_eq (lintegral_congr fun y => ?_)
  simp only [Pi.mul_apply]
  rw [← ENNReal.ofReal_mul (hp θ₀ i y).le, mul_div_cancel₀ _ (hp θ₀ i y).ne']

/-- **The split likelihood ratio.** The units of `s` judge a guess (points `G j` with weights `w j`) that hangs on the other units alone: how much more likely they are under the guess than under the truth
is 1 at most on average. -/
theorem split_mean_le_one {J : Type*} [Fintype J] {μ : ∀ i, Measure (E i)} {p : Θ → ∀ i, E i → ℝ} (hm : ∀ i, Measurable fun z : Θ × E i => p z.1 i z.2) (hp : ∀ θ i y, 0 < p θ i y)
    (h1 : ∀ θ i, ∫⁻ y, ENNReal.ofReal (p θ i y) ∂μ i = 1) (θ₀ : Θ) (s : Finset ι) (w : J → ℝ) (hw : ∀ j, 0 ≤ w j) (hw1 : ∑ j, w j = 1)
    (G : J → (∀ i, E i) → Θ) (hG : ∀ j, Measurable (G j)) (own : ∀ j x y, (∀ i ∉ s, x i = y i) → G j x = G j y) :
    ∫⁻ x, ENNReal.ofReal (∑ j, w j * ∏ i ∈ s, (p (G j x) i (x i) / p θ₀ i (x i))) ∂Measure.pi (unitLaw μ p θ₀) ≤ 1 := by
  have : ∀ i, IsProbabilityMeasure (unitLaw μ p θ₀ i) := unitLaw_isProbability h1 θ₀
  set ν := unitLaw μ p θ₀
  have mr : ∀ (θ : Θ) i, Measurable fun y => ENNReal.ofReal (p θ i y / p θ₀ i y) := fun θ i =>
    (((hm i).comp measurable_prodMk_left).div ((hm i).comp measurable_prodMk_left)).ennreal_ofReal
  have mf : Measurable fun x : ∀ i, E i => ENNReal.ofReal (∑ j, w j * ∏ i ∈ s, (p (G j x) i (x i) / p θ₀ i (x i))) := by
    refine (Finset.measurable_sum _ fun j _ => measurable_const.mul (Finset.measurable_prod _ fun i _ => ?_)).ennreal_ofReal
    exact ((hm i).comp ((hG j).prodMk (measurable_pi_apply i))).div (((hm i).comp measurable_prodMk_left).comp (measurable_pi_apply i))
  have key := lintegral_le_of_lmarginal_le (μ := ν) s (g := fun _ => 1) mf measurable_const ?_
  · simpa using key
  intro x
  have rhs : (∫⋯∫⁻_s, (fun _ => (1 : ℝ≥0∞)) ∂ν) x = 1 := by simp [lmarginal]
  rw [rhs]
  have e : (∫⋯∫⁻_s, (fun x => ENNReal.ofReal (∑ j, w j * ∏ i ∈ s, (p (G j x) i (x i) / p θ₀ i (x i)))) ∂ν) x
      = ∑ j, ENNReal.ofReal (w j) * (∫⋯∫⁻_s, (fun z => ∏ i ∈ s, ENNReal.ofReal (p (G j x) i (z i) / p θ₀ i (z i))) ∂ν) x := by
    simp only [lmarginal]
    have mu : ∀ j, Measurable fun y : ∀ i : s, E i => ∏ i ∈ s, ENNReal.ofReal (p (G j x) i (Function.updateFinset x s y i) / p θ₀ i (Function.updateFinset x s y i)) := fun j =>
      Finset.measurable_prod _ fun i _ => (mr (G j x) i).comp ((measurable_pi_apply i).comp measurable_updateFinset)
    simp only [← lintegral_const_mul _ (mu _)]
    rw [← lintegral_finsetSum _ fun j _ => (mu j).const_mul _]
    refine lintegral_congr fun y => ?_
    rw [ENNReal.ofReal_sum_of_nonneg fun j _ => mul_nonneg (hw j) (Finset.prod_nonneg fun i _ => (div_pos (hp _ _ _) (hp _ _ _)).le)]
    refine Finset.sum_congr rfl fun j _ => ?_
    have g : G j (Function.updateFinset x s y) = G j x := own j _ _ fun i hi => by simp [Function.updateFinset, hi]
    rw [g, ENNReal.ofReal_mul (hw j), ENNReal.ofReal_prod_of_nonneg fun i _ => (div_pos (hp _ _ _) (hp _ _ _)).le]
  rw [e]
  calc _ ≤ ∑ j, ENNReal.ofReal (w j) * 1 := by
        gcongr with j _
        exact marginal_prod_le_one ν (fun i y => ENNReal.ofReal (p (G j x) i y / p θ₀ i y)) (mr _) (fun i => ratio_mean_le_one hm hp h1 θ₀ _ i) s x
    _ = 1 := by
        simp only [mul_one]
        rw [← ENNReal.ofReal_sum_of_nonneg fun j _ => hw j, hw1, ENNReal.ofReal_one]

/-! ### The cut -/

/-- The units that judge the guess of part `k`: all that are not of it. -/
def judges {B : ℕ} (part : ι → Fin B) (k : Fin B) : Finset ι := univ.filter fun i => part i ≠ k

/-- How likely the units of `s` are under a guess: points `G j` with weights `w j`. -/
noncomputable def judged {J : Type*} [Fintype J] (p : Θ → ∀ i, E i → ℝ) (G : J → (∀ i, E i) → Θ) (w : J → ℝ) (s : Finset ι) (x : ∀ i, E i) : ℝ := ∑ j, w j * ∏ i ∈ s, p (G j x) i (x i)

/-- The log of the mean over the deals of `exp` of the mean over the parts of `log q`. -/
noncomputable def evidence {R B : ℕ} (q : Fin R → Fin B → ℝ) : ℝ := Real.log ((∑ r, Real.exp ((∑ k, Real.log (q r k)) / B)) / R)

/-- The cut that the code works out, from the height `top` of the fit. -/
noncomputable def cutOff (B : ℕ) (α top ev : ℝ) : ℝ := 2 * (top + B / (B - 1) * (Real.log (1 / α) - ev))

omit [DecidableEq ι] in
/-- Each unit judges the guesses of all parts but its own. -/
theorem sum_judges {B : ℕ} (part : ι → Fin B) (f : ι → ℝ) : ∑ k, ∑ i ∈ judges part k, f i = (B - 1) * ∑ i, f i := by
  simp only [judges, Finset.sum_filter]
  rw [Finset.sum_comm, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h : ∀ k : Fin B, (if part i ≠ k then f i else 0) = f i - if part i = k then f i else 0 := fun k => by by_cases h : part i = k <;> simp [h]
  simp only [h, Finset.sum_sub_distrib, Finset.sum_ite_eq, Finset.mem_univ, ite_true, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  ring

omit [DecidableEq ι] in
/-- Where the true parameters are outside the region, the mean of the likelihood ratios is `1 / α` or more. -/
theorem outside_of_cut {R B : ℕ} (hR : 0 < R) (hB : 2 ≤ B) {α : ℝ} (hα : 0 < α) (part : Fin R → ι → Fin B) (q : Fin R → Fin B → ℝ) (hq : ∀ r k, 0 < q r k) (a : ι → ℝ) (ha : ∀ i, 0 < a i) (top : ℝ)
    (out : cutOff B α top (evidence q) ≤ 2 * (top - ∑ i, Real.log (a i))) : 1 / α ≤ (∑ r, (∑ k, q r k / ∏ i ∈ judges (part r) k, a i) / B) / R := by
  have hB1 : (0 : ℝ) < B - 1 := by have : (2 : ℝ) ≤ B := by exact_mod_cast hB
                                   linarith
  have hB0 : (0 : ℝ) < B := by linarith
  have hR0 : (0 : ℝ) < R := by exact_mod_cast hR
  have : Nonempty (Fin R) := ⟨⟨0, hR⟩⟩
  set l := ∑ i, Real.log (a i) with hl
  have pos : 0 < (∑ r, Real.exp ((∑ k, Real.log (q r k)) / B)) / R := div_pos (Finset.sum_pos (fun _ _ => Real.exp_pos _) Finset.univ_nonempty) hR0
  -- the cut, said of the evidence
  have h1 : Real.log (1 / α) ≤ evidence q - (B - 1) / B * l := by
    have h : (B : ℝ) / (B - 1) * (Real.log (1 / α) - evidence q) ≤ -l := by unfold cutOff at out; linarith
    have h' := mul_le_mul_of_nonneg_left h (div_pos hB1 hB0).le
    have e : (B - 1 : ℝ) / B * (B / (B - 1) * (Real.log (1 / α) - evidence q)) = Real.log (1 / α) - evidence q := by field_simp
    rw [e] at h'
    linarith
  have h2 : 1 / α ≤ (∑ r, Real.exp ((∑ k, Real.log (q r k)) / B)) / R * Real.exp (-((B - 1) / B * l)) := by
    rw [← Real.exp_log (one_div_pos.2 hα), ← Real.exp_log pos, ← Real.exp_add]
    exact Real.exp_le_exp.2 (by unfold evidence at h1; linarith)
  refine h2.trans ?_
  rw [div_mul_eq_mul_div, Finset.sum_mul]
  gcongr with r _
  -- one deal: a geometric mean is no more than the mean
  have e : Real.exp ((∑ k, Real.log (q r k)) / B) * Real.exp (-((B - 1) / B * l)) = Real.exp (∑ k, (1 / B : ℝ) • Real.log (q r k / ∏ i ∈ judges (part r) k, a i)) := by
    rw [← Real.exp_add]
    congr 1
    have hlog : ∀ k, Real.log (q r k / ∏ i ∈ judges (part r) k, a i) = Real.log (q r k) - ∑ i ∈ judges (part r) k, Real.log (a i) := fun k => by
      rw [Real.log_div (hq r k).ne' (Finset.prod_pos fun i _ => ha i).ne', Real.log_prod fun i _ => (ha i).ne']
    simp only [hlog, smul_eq_mul, ← Finset.mul_sum, Finset.sum_sub_distrib, sum_judges]
    rw [← hl]
    field_simp
    ring
  rw [e]
  refine (convexOn_exp.map_sum_le (fun _ _ => (one_div_pos.2 hB0).le) (by simp [hB0.ne']) fun _ _ => Set.mem_univ _).trans (le_of_eq ?_)
  simp only [smul_eq_mul, Real.exp_log (div_pos (hq r _) (Finset.prod_pos fun i _ => ha i)), ← Finset.mul_sum]
  ring

/-- **The guaranteed region.** Units that are independent are dealt into `B` parts, `R` times. Each part's guess is any points `G r k j` that hang on its own units alone, with fixed weights that add to 1.
Then the chance that the true `θ₀` is outside the region `2 (top - l(θ)) < cutOff` is `α` at most, whatever `top` is. -/
theorem guaranteed_region {J : Type*} [Fintype J] {μ : ∀ i, Measure (E i)} {p : Θ → ∀ i, E i → ℝ} (hm : ∀ i, Measurable fun z : Θ × E i => p z.1 i z.2) (hp : ∀ θ i y, 0 < p θ i y)
    (h1 : ∀ θ i, ∫⁻ y, ENNReal.ofReal (p θ i y) ∂μ i = 1) (θ₀ : Θ) {R B : ℕ} (hR : 0 < R) (hB : 2 ≤ B) (part : Fin R → ι → Fin B)
    (w : Fin R → Fin B → J → ℝ) (hw : ∀ r k j, 0 ≤ w r k j) (hw1 : ∀ r k, ∑ j, w r k j = 1)
    (G : Fin R → Fin B → J → (∀ i, E i) → Θ) (hG : ∀ r k j, Measurable (G r k j)) (own : ∀ r k j x y, (∀ i, part r i = k → x i = y i) → G r k j x = G r k j y)
    {α : ℝ} (hα : 0 < α) (top : (∀ i, E i) → ℝ) :
    Measure.pi (unitLaw μ p θ₀) {x | cutOff B α (top x) (evidence fun r k => judged p (G r k) (w r k) (judges (part r) k) x) ≤ 2 * (top x - ∑ i, Real.log (p θ₀ i (x i)))} ≤ ENNReal.ofReal α := by
  have hB0 : (0 : ℝ) < B := by have : (2 : ℝ) ≤ B := by exact_mod_cast hB
                               linarith
  have hR0 : (0 : ℝ) < R := by exact_mod_cast hR
  -- the likelihood ratio of a guess
  let e : Fin R → Fin B → (∀ i, E i) → ℝ := fun r k x => ∑ j, w r k j * ∏ i ∈ judges (part r) k, (p (G r k j x) i (x i) / p θ₀ i (x i))
  have e0 : ∀ r k x, 0 ≤ e r k x := fun r k x => Finset.sum_nonneg fun j _ => mul_nonneg (hw r k j) (Finset.prod_nonneg fun i _ => (div_pos (hp _ _ _) (hp _ _ _)).le)
  have me : ∀ r k, Measurable (e r k) := fun r k => Finset.measurable_sum _ fun j _ => measurable_const.mul (Finset.measurable_prod _ fun i _ =>
    ((hm i).comp ((hG r k j).prodMk (measurable_pi_apply i))).div (((hm i).comp measurable_prodMk_left).comp (measurable_pi_apply i)))
  have ie : ∀ r k, ∫⁻ x, ENNReal.ofReal (e r k x) ∂Measure.pi (unitLaw μ p θ₀) ≤ 1 := fun r k =>
    split_mean_le_one hm hp h1 θ₀ (judges (part r) k) (w r k) (hw r k) (hw1 r k) (G r k) (hG r k) fun j x y h => own r k j x y fun i hi => h i (by simp [judges, hi])
  let A : (∀ i, E i) → ℝ := fun x => (∑ r, (∑ k, e r k x) / B) / R
  have mA : Measurable fun x => ENNReal.ofReal (A x) := ((Finset.measurable_sum _ fun r _ => (Finset.measurable_sum _ fun k _ => me r k).div_const _).div_const _).ennreal_ofReal
  have iA : ∫⁻ x, ENNReal.ofReal (A x) ∂Measure.pi (unitLaw μ p θ₀) ≤ 1 := by
    have h : ∀ x, ENNReal.ofReal (A x) = ∑ r : Fin R, ∑ k : Fin B, ENNReal.ofReal (1 / (B * R)) * ENNReal.ofReal (e r k x) := by
      intro x
      have : A x = ∑ r : Fin R, ∑ k : Fin B, 1 / (B * R) * e r k x := by
        simp only [A, Finset.sum_div]
        refine Finset.sum_congr rfl fun r _ => Finset.sum_congr rfl fun k _ => ?_
        field_simp
      rw [this, ENNReal.ofReal_sum_of_nonneg fun r _ => Finset.sum_nonneg fun k _ => mul_nonneg (by positivity) (e0 r k x)]
      refine Finset.sum_congr rfl fun r _ => ?_
      rw [ENNReal.ofReal_sum_of_nonneg fun k _ => mul_nonneg (by positivity) (e0 r k x)]
      exact Finset.sum_congr rfl fun k _ => ENNReal.ofReal_mul (by positivity)
    simp only [h]
    rw [lintegral_finsetSum _ fun r _ => Finset.measurable_sum _ fun k _ => (me r k).ennreal_ofReal.const_mul _]
    simp only [lintegral_finsetSum _ fun k _ => (me _ k).ennreal_ofReal.const_mul _, lintegral_const_mul _ (me _ _).ennreal_ofReal]
    calc _ ≤ ∑ _r : Fin R, ∑ _k : Fin B, ENNReal.ofReal (1 / (B * R)) * 1 := by gcongr with r _ k _; exact ie r k
      _ = ENNReal.ofReal (∑ _r : Fin R, ∑ _k : Fin B, 1 / (B * R)) := by
          simp only [mul_one]
          rw [ENNReal.ofReal_sum_of_nonneg fun r _ => Finset.sum_nonneg fun k _ => by positivity]
          exact Finset.sum_congr rfl fun r _ => (ENNReal.ofReal_sum_of_nonneg fun k _ => by positivity).symm
      _ = 1 := by
          simp only [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
          rw [show (R : ℝ) * (B * (1 / (B * R))) = 1 by field_simp, ENNReal.ofReal_one]
  have q0 : ∀ r k x, 0 < judged p (G r k) (w r k) (judges (part r) k) x := by
    intro r k x
    obtain ⟨j, hj⟩ : ∃ j, 0 < w r k j := by
      by_contra hn
      push Not at hn
      have := Finset.sum_nonpos fun j (_ : j ∈ (univ : Finset J)) => hn j
      rw [hw1 r k] at this
      linarith
    exact Finset.sum_pos' (fun j _ => mul_nonneg (hw r k j) (Finset.prod_nonneg fun i _ => (hp _ _ _).le)) ⟨j, Finset.mem_univ j, mul_pos hj (Finset.prod_pos fun i _ => hp _ _ _)⟩
  have sub : {x | cutOff B α (top x) (evidence fun r k => judged p (G r k) (w r k) (judges (part r) k) x) ≤ 2 * (top x - ∑ i, Real.log (p θ₀ i (x i)))} ⊆ {x | ENNReal.ofReal (1 / α) ≤ ENNReal.ofReal (A x)} := by
    intro x hx
    refine ENNReal.ofReal_le_ofReal ((outside_of_cut hR hB hα part _ (fun r k => q0 r k x) (fun i => p θ₀ i (x i)) (fun i => hp _ _ _) (top x) hx).trans (le_of_eq ?_))
    simp only [A, e, judged, Finset.prod_div_distrib, Finset.sum_div, mul_div_assoc]
  have mk := (mul_meas_ge_le_lintegral (μ := Measure.pi (unitLaw μ p θ₀)) mA (ENNReal.ofReal (1 / α))).trans iA
  refine (measure_mono sub).trans ?_
  have inv : ENNReal.ofReal α * ENNReal.ofReal (1 / α) = 1 := by rw [← ENNReal.ofReal_mul hα.le, mul_one_div_cancel hα.ne', ENNReal.ofReal_one]
  calc _ = ENNReal.ofReal α * ENNReal.ofReal (1 / α) * _ := by rw [inv, one_mul]
    _ ≤ ENNReal.ofReal α * 1 := by rw [mul_assoc]; gcongr
    _ = _ := mul_one _

/-! ### Deals of places in an order -/

/-- The places in an order that hangs on the data are dealt, by a draw `W` that has nothing to do with them and that gives a deal the same chance with the places in any other order. What holds for every
fixed deal of the units with a chance `α` at most then holds on average over the draw. -/
theorem mean_over_deals {X : Type*} [MeasurableSpace X] (ν : Measure X) {R B : ℕ} (A : (Fin R → ι → Fin B) → Set X) {a : ℝ≥0∞} (hA : ∀ d, ν (A d) ≤ a)
    (W : (Fin R → ι → Fin B) → ℝ≥0∞) (hW : ∑ d, W d = 1) (even : ∀ (π : Equiv.Perm ι) d, W (fun r i => d r (π i)) = W d)
    (order : X → Equiv.Perm ι) (ho : ∀ π, MeasurableSet {x | order x = π}) : ∑ d, W d * ν {x | x ∈ A fun r i => d r (order x i)} ≤ a := by
  have step : ∀ d : Fin R → ι → Fin B, ν {x | x ∈ A fun r i => d r (order x i)} ≤ ∑ π : Equiv.Perm ι, ν ({x | order x = π} ∩ A fun r i => d r (π i)) := by
    intro d
    refine (measure_mono ?_).trans (measure_biUnion_finset_le univ _)
    intro x hx
    exact Set.mem_biUnion (Finset.mem_coe.2 (Finset.mem_univ (order x))) ⟨rfl, hx⟩
  have turn : ∀ π : Equiv.Perm ι, ∑ d, W d * ν ({x | order x = π} ∩ A fun r i => d r (π i)) = ∑ d, W d * ν ({x | order x = π} ∩ A d) := by
    intro π
    refine Fintype.sum_equiv (Equiv.arrowCongr (Equiv.refl (Fin R)) (Equiv.arrowCongr π.symm (Equiv.refl (Fin B)))) _ _ fun d => ?_
    have e : (Equiv.arrowCongr (Equiv.refl (Fin R)) (Equiv.arrowCongr π.symm (Equiv.refl (Fin B)))) d = fun r i => d r (π i) := by
      funext r i
      simp [Equiv.arrowCongr]
    rw [e, even π d]
  have whole : ∀ d : Fin R → ι → Fin B, ∑ π : Equiv.Perm ι, ν ({x | order x = π} ∩ A d) ≤ ν (A d) := by
    intro d
    simp only [← Measure.restrict_apply (ho _)]
    have apart : ((univ : Finset (Equiv.Perm ι)) : Set (Equiv.Perm ι)).PairwiseDisjoint fun π => {x | order x = π} := fun π _ π' _ h =>
      Set.disjoint_left.2 fun x (hx : order x = π) (hx' : order x = π') => h (hx.symm.trans hx')
    rw [← measure_biUnion_finset apart fun π _ => ho π]
    exact (measure_mono (Set.subset_univ _)).trans (le_of_eq (Measure.restrict_apply_univ _))
  calc _ ≤ ∑ d, W d * ∑ π : Equiv.Perm ι, ν ({x | order x = π} ∩ A fun r i => d r (π i)) := by gcongr with d _; exact step d
    _ = ∑ π : Equiv.Perm ι, ∑ d, W d * ν ({x | order x = π} ∩ A fun r i => d r (π i)) := by simp only [Finset.mul_sum]; exact Finset.sum_comm
    _ = ∑ π : Equiv.Perm ι, ∑ d, W d * ν ({x | order x = π} ∩ A d) := Finset.sum_congr rfl fun π _ => turn π
    _ = ∑ d, W d * ∑ π : Equiv.Perm ι, ν ({x | order x = π} ∩ A d) := by simp only [Finset.mul_sum]; exact Finset.sum_comm
    _ ≤ ∑ d, W d * a := by gcongr with d _; exact (whole d).trans (hA d)
    _ = a := by rw [← Finset.sum_mul, hW, one_mul]

/-- **The guaranteed region, with the units in an order of their ages.** The unit `i` has the place `order x i` in an order that hangs on the data, and gets the part `d r (order x i)` that is dealt to that
place. `G d` is how the guesses are made of the deal `d` of the units. Over the data and the draw of the deals, the chance that the true `θ₀` is outside the region is `α` at most. -/
theorem guaranteed_any_order {J : Type*} [Fintype J] {μ : ∀ i, Measure (E i)} {p : Θ → ∀ i, E i → ℝ} (hm : ∀ i, Measurable fun z : Θ × E i => p z.1 i z.2) (hp : ∀ θ i y, 0 < p θ i y)
    (h1 : ∀ θ i, ∫⁻ y, ENNReal.ofReal (p θ i y) ∂μ i = 1) (θ₀ : Θ) {R B : ℕ} (hR : 0 < R) (hB : 2 ≤ B)
    (w : Fin R → Fin B → J → ℝ) (hw : ∀ r k j, 0 ≤ w r k j) (hw1 : ∀ r k, ∑ j, w r k j = 1)
    (G : (Fin R → ι → Fin B) → Fin R → Fin B → J → (∀ i, E i) → Θ) (hG : ∀ d r k j, Measurable (G d r k j)) (own : ∀ d r k j x y, (∀ i, d r i = k → x i = y i) → G d r k j x = G d r k j y)
    (W : (Fin R → ι → Fin B) → ℝ≥0∞) (hW : ∑ d, W d = 1) (even : ∀ (π : Equiv.Perm ι) d, W (fun r i => d r (π i)) = W d)
    (order : (∀ i, E i) → Equiv.Perm ι) (ho : ∀ π, MeasurableSet {x | order x = π}) {α : ℝ} (hα : 0 < α) (top : (∀ i, E i) → ℝ) :
    ∑ d, W d * Measure.pi (unitLaw μ p θ₀) {x | cutOff B α (top x) (evidence fun r k => judged p (G (fun r i => d r (order x i)) r k) (w r k) (judges (fun i => d r (order x i)) k) x)
      ≤ 2 * (top x - ∑ i, Real.log (p θ₀ i (x i)))} ≤ ENNReal.ofReal α :=
  mean_over_deals _ (fun d => {x | cutOff B α (top x) (evidence fun r k => judged p (G d r k) (w r k) (judges (d r) k) x) ≤ 2 * (top x - ∑ i, Real.log (p θ₀ i (x i)))})
    (fun d => guaranteed_region hm hp h1 θ₀ hR hB d w hw hw1 (G d) (hG d) (own d) hα top) W hW even order ho

end Surpyval

#print axioms Surpyval.guaranteed_region
#print axioms Surpyval.guaranteed_any_order
