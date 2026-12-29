import SurpyvalProofs.FrailtyCox
import SurpyvalProofs.FrailtyLevels

/-!
# Shared frailty: the Cox fit with a gamma frailty

Theorems 11 and 12 of `docs/proofs/frailty.rst`, with Breslow's or Efron's ties.
-/

open Real Set Filter Topology
open Surpyval.FrailtyExists Surpyval.FrailtyGamma Surpyval.FrailtyCeiling Surpyval.FrailtyCox

namespace Surpyval.FrailtyCoxFit

set_option linter.unusedSectionVars false

/-! ## The function `C` -/

/-- `c_D(ν)` of Theorem 11. -/
noncomputable def cD (D : ℕ) (ν : ℝ) : ℝ :=
  log (Gamma (D + ν) / Gamma ν) + ν * log ν - (D + ν) * log (D + ν) + D

/-- What one more failure adds to `c_D`. -/
noncomputable def one (x : ℝ) : ℝ := 1 - (x + 1) * (log (x + 1) - log x)

lemma cD_eq (D : ℕ) {ν : ℝ} (hν : 0 < ν) : cD D ν = ∑ k ∈ Finset.range D, one (ν + k) := by
  rw [cD, gamma_ratio hν, log_prod fun k _ => by positivity]
  induction D with
  | zero => simp
  | succ D ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ← ih, one]
    push_cast
    rw [show (D : ℝ) + 1 + ν = ν + D + 1 by ring, show (D : ℝ) + ν = ν + D by ring]
    ring

lemma one_bounds {x : ℝ} (hx : 0 < x) : -(1 / x) ≤ one x ∧ one x ≤ 0 ∧ one x ≤ 1 + log x := by
  have h1 : 0 < x + 1 := by linarith
  have e : log (x + 1) - log x = log ((x + 1) / x) := (log_div h1.ne' hx.ne').symm
  have a1 : 1 / (x + 1) ≤ log ((x + 1) / x) := by
    have := one_sub_inv_le_log_of_pos (show 0 < (x + 1) / x by positivity)
    refine (le_of_eq ?_).trans this
    field_simp; ring
  have a2 : log ((x + 1) / x) ≤ 1 / x := by
    have := log_le_sub_one_of_pos (show 0 < (x + 1) / x by positivity)
    refine this.trans (le_of_eq ?_); field_simp; ring
  unfold one; rw [e]
  have b1 := mul_le_mul_of_nonneg_left a1 h1.le
  have b2 := mul_le_mul_of_nonneg_left a2 h1.le
  rw [mul_one_div_cancel h1.ne'] at b1
  refine ⟨?_, by linarith, ?_⟩
  · have : (x + 1) * (1 / x) = 1 + 1 / x := by field_simp
    linarith
  · have h3 : 0 ≤ log ((x + 1) / x) := le_trans (by positivity) a1
    have h4 : -log x ≤ log ((x + 1) / x) := by
      rw [← e]; linarith [log_nonneg (show 1 ≤ x + 1 by linarith)]
    nlinarith

lemma one_deriv {x : ℝ} (hx : 0 < x) : HasDerivAt one (1 / x - (log (x + 1) - log x)) x := by
  have h1 : x + 1 ≠ 0 := by positivity
  have a := ((hasDerivAt_id' x).add_const 1).log h1
  have := (((hasDerivAt_id' x).add_const 1).mul (a.sub (hasDerivAt_log hx.ne'))).const_sub 1
  refine this.congr_deriv ?_
  simp only [Pi.sub_apply]; field_simp; ring

lemma one_monotone : MonotoneOn one (Ioi 0) := by
  refine monotoneOn_of_deriv_nonneg (convex_Ioi 0)
    (fun x hx => (one_deriv hx).continuousAt.continuousWithinAt)
    (fun x hx => (one_deriv (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
  have hx : 0 < x := interior_subset hx
  rw [(one_deriv hx).deriv, ← log_div (by positivity) hx.ne']
  have := log_le_sub_one_of_pos (show 0 < (x + 1) / x by positivity)
  have e : (x + 1) / x - 1 = 1 / x := by field_simp; ring
  linarith

lemma one_concave : ConcaveOn ℝ (Ioi 0) one := by
  have d2 {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x => 1 / x - (log (x + 1) - log x))
      (-(1 / (x ^ 2 * (x + 1)))) x := by
    have h1 : x + 1 ≠ 0 := by positivity
    have a := ((hasDerivAt_id' x).add_const 1).log h1
    have b := (hasDerivAt_inv hx.ne')
    simp only [one_div]
    refine (b.sub (a.sub (hasDerivAt_log hx.ne'))).congr_deriv ?_
    field_simp; ring
  refine concaveOn_of_deriv2_nonpos (convex_Ioi 0)
    (fun x hx => (one_deriv hx).continuousAt.continuousWithinAt) (fun x hx => ?_) (fun x hx => ?_) fun x hx => ?_
  · exact (one_deriv (interior_subset hx)).differentiableAt.differentiableWithinAt
  · have hx : 0 < x := interior_subset hx
    refine ((d2 hx).differentiableAt.congr_of_eventuallyEq ?_).differentiableWithinAt
    filter_upwards [Ioi_mem_nhds hx] with y hy using (one_deriv hy).deriv
  · have hx : 0 < x := interior_subset hx
    have : deriv^[2] one x = -(1 / (x ^ 2 * (x + 1))) := by
      show deriv (deriv one) x = _
      rw [← (d2 hx).deriv]
      refine Filter.EventuallyEq.deriv_eq ?_
      filter_upwards [Ioi_mem_nhds hx] with y hy using (one_deriv hy).deriv
    rw [this, neg_nonpos]; positivity

/-! ## The criterion -/

variable {υ τ γ χ : Type*} [DecidableEq υ] [Fintype τ] [Fintype γ] [DecidableEq γ] [Fintype χ]
  (d : Cox υ τ γ χ)

/-- `C(ν) = ∑ c_{D_g}(ν)`. -/
noncomputable def coxC (ν : ℝ) : ℝ := ∑ g, cD (d.count g) ν

/-- The penalty, `∑ (exp ω - 1 - ω)`. -/
noncomputable def pen (ω : γ → ℝ) : ℝ := ∑ g, (exp (ω g) - 1 - ω g)

/-- The brackets of `P(ν)`. -/
noncomputable def coxP (β : χ → ℝ) (ω : γ → ℝ) (ν : ℝ) : ℝ := d.PL β ω - ν * pen ω

lemma gap_nonneg (x : ℝ) : 0 ≤ exp x - 1 - x := by linarith [add_one_le_exp x]

lemma pen_nonneg (ω : γ → ℝ) : 0 ≤ pen ω := Finset.sum_nonneg fun g _ => gap_nonneg _

lemma gap_convex : ConvexOn ℝ univ fun x : ℝ => exp x - 1 - x :=
  ⟨convex_univ, fun x _ y _ a b ha hb hab => by
    have := convexOn_exp.2 (mem_univ x) (mem_univ y) ha hb hab
    simp only [smul_eq_mul] at *; linarith⟩

/-- `C` is concave, rises, is at most 0, and tends to 0: the second part of **Theorem 11** of
`frailty.rst`. -/
theorem coxC_facts : ConcaveOn ℝ (Ioi 0) (coxC d) ∧ MonotoneOn (coxC d) (Ioi 0) ∧
    (∀ ν, 0 < ν → coxC d ν ≤ 0) ∧ Tendsto (coxC d) atTop (𝓝 0) := by
  have e {ν : ℝ} (hν : 0 < ν) : coxC d ν = ∑ g, ∑ k ∈ Finset.range (d.count g), one (ν + k) := by
    unfold coxC; exact Finset.sum_congr rfl fun g _ => cD_eq _ hν
  have hp {ν : ℝ} (hν : 0 < ν) (k : ℕ) : 0 < ν + k := by positivity
  refine ⟨?_, fun x hx y hy hxy => ?_, fun ν hν => ?_, ?_⟩
  · refine ⟨convex_Ioi 0, fun x hx y hy a b ha hb hab => ?_⟩
    have hz : 0 < a • x + b • y := convex_Ioi (0 : ℝ) hx hy ha hb hab
    rw [e hx, e hy, e hz]
    simp only [smul_eq_mul, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun g _ => Finset.sum_le_sum fun k _ => ?_
    have hxk : x + (k : ℝ) ∈ Ioi (0 : ℝ) := hp hx k
    have hyk : y + (k : ℝ) ∈ Ioi (0 : ℝ) := hp hy k
    have := one_concave.2 hxk hyk ha hb hab
    simp only [smul_eq_mul] at this
    exact this.trans (le_of_eq (congrArg one (by linear_combination (k : ℝ) * hab)))
  · rw [e hx, e hy]
    exact Finset.sum_le_sum fun g _ => Finset.sum_le_sum fun k _ =>
      one_monotone (hp hx k) (hp hy k) (add_le_add hxy le_rfl)
  · rw [e hν]
    exact Finset.sum_nonpos fun g _ => Finset.sum_nonpos fun k _ => (one_bounds (hp hν k)).2.1
  · have h1 : Tendsto one atTop (𝓝 0) := by
      have l : Tendsto (fun x : ℝ => -(1 / x)) atTop (𝓝 0) := by
        simpa using (tendsto_inv_atTop_zero (𝕜 := ℝ)).neg
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' l tendsto_const_nhds ?_ ?_
      · filter_upwards [eventually_gt_atTop 0] with x hx using (one_bounds hx).1
      · filter_upwards [eventually_gt_atTop 0] with x hx using (one_bounds hx).2.1
    have h2 : Tendsto (fun ν : ℝ => ∑ g, ∑ k ∈ Finset.range (d.count g), one (ν + k)) atTop (𝓝 0) := by
      have := tendsto_finsetSum (Finset.univ : Finset γ) fun g _ =>
        tendsto_finsetSum (Finset.range (d.count g)) fun k _ =>
          h1.comp (tendsto_atTop_add_const_right atTop (k : ℝ) tendsto_id)
      simpa using this
    refine h2.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with ν hν using (e hν).symm

/-- What is in the brackets is concave in `(β, ω)`: the first part of **Theorem 11**. -/
theorem coxP_concave {ν : ℝ} (hν : 0 ≤ ν) :
    ConcaveOn ℝ univ fun q : (χ → ℝ) × (γ → ℝ) => coxP d q.1 q.2 ν := by
  refine ⟨convex_univ, fun q _ q' _ a b ha hb hab => ?_⟩
  have h1 := PL_mean d q.1 q'.1 q.2 q'.2 ha hb hab
  have h2 : pen (a • q.2 + b • q'.2) ≤ a * pen q.2 + b * pen q'.2 := by
    unfold pen
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun g _ => ?_
    simpa using gap_convex.2 (mem_univ (q.2 g)) (mem_univ (q'.2 g)) ha hb hab
  have h3 := mul_le_mul_of_nonneg_left h2 hν
  simp only [coxP, smul_eq_mul, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd]
  linarith

/-- `P(ν)`, the largest value of the brackets. -/
noncomputable def coxSup (ν : ℝ) : ℝ := ⨆ q : (χ → ℝ) × (γ → ℝ), coxP d q.1 q.2 ν

lemma coxP_nonpos {ν : ℝ} (hν : 0 ≤ ν) (β : χ → ℝ) (ω : γ → ℝ) : coxP d β ω ν ≤ 0 := by
  have := PL_nonpos d β ω
  have := mul_nonneg hν (pen_nonneg ω)
  unfold coxP; linarith

lemma coxP_bdd {ν : ℝ} (hν : 0 ≤ ν) : BddAbove (range fun q : (χ → ℝ) × (γ → ℝ) => coxP d q.1 q.2 ν) :=
  ⟨0, by rintro _ ⟨q, rfl⟩; exact coxP_nonpos d hν _ _⟩

/-- `P` is convex, falls, and is at most 0: the third part of **Theorem 11**. -/
theorem coxSup_facts : ConvexOn ℝ (Ici 0) (coxSup d) ∧ AntitoneOn (coxSup d) (Ici 0) ∧
    ∀ ν, 0 ≤ ν → coxSup d ν ≤ 0 := by
  refine ⟨convexOn_sup (convex_Ici 0) (fun q => ?_) fun ν hν => coxP_bdd d hν, fun x hx y hy hxy => ?_, fun ν hν =>
    ciSup_le fun q => coxP_nonpos d hν _ _⟩
  · refine ⟨convex_Ici 0, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
    simp only [coxP, smul_eq_mul]; linear_combination (-(d.PL q.1 q.2)) * hab
  · refine ciSup_le fun q => le_trans ?_ (le_ciSup (coxP_bdd d hx) q)
    have := mul_le_mul_of_nonneg_right hxy (pen_nonneg q.2)
    simp only [coxP]; linarith

/-- The Corollary of Theorem 9 with this `C` and `P`: with ceilings `P₁`, `P₂` on the brackets at `ν₁` and
`ν₂`, the criterion at every `ν` between, at all coefficients and effects, is at most the higher of the
two numbers. -/
theorem cox_ceiling {ν₀ ν₁ ν₂ c P₁ P₂ : ℝ} (h₀ : 0 < ν₀) (h₁ : 0 < ν₁) (hd : HasDerivAt (coxC d) c ν₀)
    (b₁ : ∀ β ω, coxP d β ω ν₁ ≤ P₁) (b₂ : ∀ β ω, coxP d β ω ν₂ ≤ P₂) {ν : ℝ} (hν : ν ∈ Icc ν₁ ν₂)
    (β : χ → ℝ) (ω : γ → ℝ) :
    coxC d ν + coxP d β ω ν ≤ max (P₁ + coxC d ν₀ + c * (ν₁ - ν₀)) (P₂ + coxC d ν₀ + c * (ν₂ - ν₀)) := by
  refine frailty_corollary (coxC_facts d).1 (p := coxP d β ω) ?_ h₀ (fun x hx => h₁.trans_le hx.1) hd (b₁ β ω) (b₂ β ω) hν
  refine ⟨convex_Icc _ _, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
  simp only [coxP, smul_eq_mul]; linear_combination (-(d.PL β ω)) * hab

/-- *That the two forms agree*, of the proof of **Theorem 11**: at the best effects the `exp ω_g` add up
to the number of groups, so minus the penalty is the sum of the `ω_g`. -/
theorem cox_forms_agree {ν : ℝ} (hν : 0 < ν) {β : χ → ℝ} {ω : γ → ℝ}
    (hb : ∀ ω', coxP d β ω' ν ≤ coxP d β ω ν) :
    ∑ g, exp (ω g) = Fintype.card γ ∧ -pen ω = ∑ g, ω g := by
  -- `PL` does not change where all effects move alike
  have inv (t : ℝ) : d.PL β (fun g => ω g + t) = d.PL β ω := by
    have e (i : υ) : d.pred β (fun g => ω g + t) i = d.pred β ω i + t := by unfold Cox.pred; ring
    unfold Cox.PL Cox.partialLik
    refine Finset.sum_congr rfl fun k _ => ?_
    have s (j : ℕ) (hj : j ∈ Finset.range (d.failed k).card) :
        log (d.denom (d.pred β fun g => ω g + t) k j) = t + log (d.denom (d.pred β ω) k j) := by
      have hp := denom_pos d (d.pred β ω) k (j := j) (by simpa using hj)
      have : d.denom (d.pred β fun g => ω g + t) k j = exp t * d.denom (d.pred β ω) k j := by
        unfold Cox.denom
        rw [Finset.mul_sum]
        refine Finset.sum_congr rfl fun i _ => ?_
        rw [e, exp_add]; ring
      rw [this, log_mul (exp_pos _).ne' hp.ne', log_exp]
    unfold Cox.term
    rw [Finset.sum_congr rfl s, Finset.sum_congr rfl fun i _ => e i, Finset.sum_add_distrib,
      Finset.sum_add_distrib]
    simp; ring
  have hm : IsLocalMax (fun t : ℝ => coxP d β (fun g => ω g + t) ν) 0 := by
    refine Eventually.of_forall fun t => ?_
    simpa using hb fun g => ω g + t
  have hd : HasDerivAt (fun t : ℝ => coxP d β (fun g => ω g + t) ν) (0 - ν * ∑ g, (exp (ω g) - 1)) 0 := by
    simp only [coxP, inv, pen]
    refine HasDerivAt.sub (hasDerivAt_const _ _) (HasDerivAt.const_mul _ (HasDerivAt.fun_sum fun g _ => ?_))
    have h1 := (hasDerivAt_id' (0 : ℝ)).const_add (ω g)
    refine ((h1.exp.sub_const 1).sub h1).congr_deriv ?_
    simp
  have h0 := hm.hasDerivAt_eq_zero hd
  have h1 : ∑ g, (exp (ω g) - 1) = 0 := by
    rcases mul_eq_zero.mp (show ν * ∑ g, (exp (ω g) - 1) = 0 by linarith) with h | h
    · exact absurd h hν.ne'
    · exact h
  rw [Finset.sum_sub_distrib] at h1
  have h2 : ∑ g, exp (ω g) = Fintype.card γ := by
    simp at h1; linarith
  refine ⟨h2, ?_⟩
  unfold pen
  simp only [Finset.sum_sub_distrib]
  rw [h2]; simp

/-! ## There is a best answer -/

/-- `PL` changes by no more than twice the failures times the largest change of an effect. -/
lemma PL_lipschitz (β : χ → ℝ) (ω : γ → ℝ) {ε : ℝ} (h : ∀ g, |ω g| ≤ ε) :
    d.PL β ω ≤ d.PL β 0 + 2 * (∑ t, ((d.failed t).card : ℝ)) * ε := by
  unfold Cox.PL Cox.partialLik
  rw [Finset.mul_sum, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun t _ => ?_
  have e (i : υ) : d.pred β ω i = d.pred β 0 i + ω (d.group i) := by unfold Cox.pred; simp
  have a1 : ∑ i ∈ d.failed t, d.pred β ω i ≤ ∑ i ∈ d.failed t, d.pred β 0 i + (d.failed t).card * ε := by
    have := Finset.sum_le_sum fun i (_ : i ∈ d.failed t) =>
      show d.pred β ω i ≤ d.pred β 0 i + ε by rw [e]; linarith [(abs_le.mp (h (d.group i))).2]
    rw [Finset.sum_add_distrib] at this; simpa using this
  have a2 : ∑ j ∈ Finset.range (d.failed t).card, log (d.denom (d.pred β 0) t j) ≤
      ∑ j ∈ Finset.range (d.failed t).card, log (d.denom (d.pred β ω) t j) + (d.failed t).card * ε := by
    have := Finset.sum_le_sum fun j (hj : j ∈ Finset.range (d.failed t).card) =>
      show log (d.denom (d.pred β 0) t j) ≤ log (d.denom (d.pred β ω) t j) + ε by
        have hj : j < (d.failed t).card := by simpa using hj
        have hp := denom_pos d (d.pred β ω) t hj
        rw [← log_exp ε, ← log_mul hp.ne' (exp_pos _).ne']
        refine log_le_log (denom_pos d _ t hj) ?_
        unfold Cox.denom
        rw [Finset.sum_mul]
        refine Finset.sum_le_sum fun i _ => ?_
        rw [mul_assoc, ← exp_add]
        refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) (weight_pos d t hj i).le
        rw [e]; linarith [(abs_le.mp (h (d.group i))).1]
    rw [Finset.sum_add_distrib] at this; simpa using this
  unfold Cox.term
  linarith

/-- An effect far from 0 costs a penalty, and a bounded penalty bounds the effects. -/
lemma gap_far {η x : ℝ} (hη : 0 < η) (hx : η ≤ |x|) :
    min (exp η - 1 - η) (exp (-η) - 1 - -η) ≤ exp x - 1 - x := by
  have hx0 : 0 < |x| := hη.trans_le hx
  have hr : η / |x| ≤ 1 := (div_le_one hx0).mpr hx
  have hr0 : 0 ≤ η / |x| := by positivity
  have c := gap_convex.2 (mem_univ (0 : ℝ)) (mem_univ x) (show 0 ≤ 1 - η / |x| by linarith) hr0 (by ring)
  simp only [smul_eq_mul, mul_zero, zero_add, exp_zero, sub_self, sub_zero] at c
  have g := gap_nonneg x
  have c' : exp (η / |x| * x) - 1 - η / |x| * x ≤ exp x - 1 - x := c.trans (by nlinarith)
  rcases abs_cases x with ⟨h, -⟩ | ⟨h, -⟩
  · refine (min_le_left _ _).trans ?_
    rw [show η / |x| * x = η by rw [h] at hx0 ⊢; field_simp] at c'; exact c'
  · refine (min_le_right _ _).trans ?_
    have h0 : x ≠ 0 := by intro h0; rw [h0] at hx0; simp at hx0
    rw [show η / |x| * x = -η by rw [h]; field_simp] at c'; exact c'

lemma abs_le_gap (x : ℝ) : |x| ≤ exp x - 1 - x + 2 := by
  rcases abs_cases x with ⟨h, h0⟩ | ⟨h, h0⟩ <;> rw [h]
  · nlinarith [quadratic_le_exp_of_nonneg h0, sq_nonneg (x - 1)]
  · linarith [exp_pos x]

lemma gap_le_pen (ω : γ → ℝ) (g : γ) : exp (ω g) - 1 - ω g ≤ pen ω :=
  Finset.single_le_sum (f := fun g => exp (ω g) - 1 - ω g) (fun g _ => gap_nonneg _) (Finset.mem_univ g)

/-- The best coefficients without a frailty. -/
theorem cox_best_plain (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) : ∃ β, ∀ β', d.PL β' 0 ≤ d.PL β 0 := by
  obtain ⟨z, hz⟩ : ∃ z : χ → ℝ, z = 0 := ⟨0, rfl⟩
  obtain ⟨o, ho⟩ : ∃ o : γ → ℝ, o = 0 := ⟨0, rfl⟩
  obtain ⟨m, hm⟩ : ∃ m : ℝ, d.PL z o = m := ⟨_, rfl⟩
  rw [← ho]
  obtain ⟨R, hR⟩ := coef_bounded d hn ha (-m) 0
  have hc : Continuous fun β : χ → ℝ => d.PL β o :=
    (PL_continuous d).comp (g := fun q : (χ → ℝ) × (γ → ℝ) => d.PL q.1 q.2) (f := fun β => (β, o))
      (continuous_id.prodMk continuous_const)
  have hz0 : z ∈ Metric.closedBall (0 : χ → ℝ) (max R 0) := by rw [hz]; simp
  obtain ⟨β, -, hβ⟩ := (isCompact_closedBall (0 : χ → ℝ) (max R 0)).exists_isMaxOn ⟨z, hz0⟩ hc.continuousOn
  have hm' := isMaxOn_iff.mp hβ
  refine ⟨β, fun β' => ?_⟩
  rcases le_total (d.PL β' o) m with h | h
  · exact h.trans (hm ▸ hm' z hz0)
  · refine hm' β' ?_
    rw [mem_closedBall_zero_iff]
    exact (hR β' o (by rw [ho]; simp) (by linarith)).trans (le_max_left _ _)

/-- The criterion at a point `((β, ω), ν)`. -/
noncomputable def crit (q : ((χ → ℝ) × (γ → ℝ)) × ℝ) : ℝ := coxC d q.2 + coxP d q.1.1 q.1.2 q.2

lemma crit_continuousOn {a b : ℝ} (ha0 : 0 < a) (K : Set ((χ → ℝ) × (γ → ℝ))) :
    ContinuousOn (crit d) (K ×ˢ Icc a b) := by
  have c1 : ContinuousOn (coxC d) (Icc a b) := by
    have : ContinuousOn (fun ν : ℝ => ∑ g, ∑ k ∈ Finset.range (d.count g), one (ν + k)) (Icc a b) := by
      refine continuousOn_finsetSum _ fun g _ => continuousOn_finsetSum _ fun k _ => fun ν hν => ?_
      have hp : 0 < ν + k := by have := ha0.trans_le hν.1; positivity
      exact (ContinuousAt.comp (g := one) (f := fun ν : ℝ => ν + k) (one_deriv hp).continuousAt
        (by fun_prop)).continuousWithinAt
    refine this.congr fun ν hν => ?_
    unfold coxC; exact Finset.sum_congr rfl fun g _ => cD_eq _ (ha0.trans_le hν.1)
  have c1' : ContinuousOn (fun q : ((χ → ℝ) × (γ → ℝ)) × ℝ => coxC d q.2) (K ×ˢ Icc a b) :=
    c1.comp continuous_snd.continuousOn (fun q (hq : q ∈ K ×ˢ Icc a b) => hq.2)
  have c2 : Continuous fun q : ((χ → ℝ) × (γ → ℝ)) × ℝ => pen q.1.2 := by
    unfold pen
    refine continuous_finsetSum _ fun g _ => ?_
    have : Continuous fun q : ((χ → ℝ) × (γ → ℝ)) × ℝ => q.1.2 g := by fun_prop
    fun_prop
  have c3 : Continuous fun q : ((χ → ℝ) × (γ → ℝ)) × ℝ => d.PL q.1.1 q.1.2 :=
    (PL_continuous d).comp (g := fun q : (χ → ℝ) × (γ → ℝ) => d.PL q.1 q.2) continuous_fst
  exact c1'.add (c3.sub (continuous_snd.mul c2)).continuousOn

/-- Where the criterion is at least `U`, more than any fit without a frailty has, the parameters are in
a bounded range. -/
lemma good_range [Nonempty τ] (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) {V U : ℝ} (hV : V ≤ 0)
    (hU : U ≤ 0) (hUV : V < U) (hβ₀ : ∀ β, d.PL β 0 ≤ V) :
    ∃ a b W R : ℝ, 0 < a ∧ ∀ β ω ν, 0 < ν → U ≤ coxC d ν + coxP d β ω ν →
      ν ∈ Icc a b ∧ (∀ g, |ω g| ≤ W) ∧ ‖β‖ ≤ R := by
  obtain ⟨-, -, C0, -⟩ := coxC_facts d
  obtain ⟨Nf, hNe⟩ : ∃ Nf : ℝ, Nf = ∑ t, ((d.failed t).card : ℝ) := ⟨_, rfl⟩
  have hNf : 0 < Nf := by
    rw [hNe]; exact Finset.sum_pos (fun t _ => by exact_mod_cast card_pos d t) Finset.univ_nonempty
  obtain ⟨η, hη⟩ : ∃ η, η = (U - V) / (4 * Nf) := ⟨_, rfl⟩
  have hη0 : 0 < η := by
    have : 0 < U - V := by linarith
    rw [hη]; positivity
  obtain ⟨q, hqe⟩ : ∃ q, q = min (exp η - 1 - η) (exp (-η) - 1 - -η) := ⟨_, rfl⟩
  have hq : 0 < q := by
    rw [hqe]
    exact lt_min (by linarith [add_one_lt_exp hη0.ne']) (by linarith [add_one_lt_exp (neg_ne_zero.mpr hη0.ne')])
  -- a group with a failure
  obtain ⟨g₀, hg₀⟩ : ∃ g, 1 ≤ d.count g := by
    obtain ⟨t⟩ := ‹Nonempty τ›
    obtain ⟨f, hf⟩ := d.some_failed t
    refine ⟨d.group f, ?_⟩
    have h1 : 0 < ((d.failed t).filter fun i => d.group i = d.group f).card :=
      Finset.card_pos.mpr ⟨f, by simp [hf]⟩
    exact h1.trans_le (Finset.single_le_sum (f := fun t => ((d.failed t).filter fun i => d.group i = d.group f).card)
      (fun _ _ => Nat.zero_le _) (Finset.mem_univ t))
  have Cup {ν : ℝ} (hν : 0 < ν) : coxC d ν ≤ 1 + log ν := by
    have h1 (g) : cD (d.count g) ν ≤ 0 := by
      rw [cD_eq _ hν]; exact Finset.sum_nonpos fun k _ => (one_bounds (by positivity)).2.1
    have h2 : cD (d.count g₀) ν ≤ 1 + log ν := by
      rw [cD_eq _ hν, ← Finset.add_sum_erase _ _ (Finset.mem_range.mpr (show 0 < d.count g₀ by omega))]
      have a := (one_bounds hν).2.2
      have b : ∑ k ∈ (Finset.range (d.count g₀)).erase 0, one (ν + k) ≤ 0 :=
        Finset.sum_nonpos fun k _ => (one_bounds (by positivity)).2.1
      simp only [Nat.cast_zero, add_zero]; linarith
    unfold coxC
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ g₀)]
    have := Finset.sum_nonpos fun g (_ : g ∈ Finset.univ.erase g₀) => h1 g
    linarith
  have ha0 : 0 < exp (U - 1) := exp_pos _
  obtain ⟨R, hR⟩ := coef_bounded d hn ha (-U) (-U / exp (U - 1) + 2)
  refine ⟨exp (U - 1), -U / q, -U / exp (U - 1) + 2, R, ha0, fun β ω ν hν h => ?_⟩
  have p1 := PL_nonpos d β ω
  have p2 := C0 ν hν
  have p3 := mul_nonneg hν.le (pen_nonneg ω)
  have ha1 : exp (U - 1) ≤ ν := by
    rw [← le_log_iff_exp_le hν]
    have := Cup hν
    have := coxP_nonpos d hν.le β ω
    linarith
  unfold coxP at h
  have hpen : ν * pen ω ≤ -U := by linarith
  have hPL : U ≤ d.PL β ω := by linarith
  have hb1 : ν ≤ -U / q := by
    -- some effect is at least `η`
    obtain ⟨g, hg⟩ : ∃ g, η ≤ |ω g| := by
      by_contra hcon
      push Not at hcon
      have h1 := PL_lipschitz d β ω fun g => (hcon g).le
      have h3 := hβ₀ β
      rw [← hNe] at h1
      have e : 2 * Nf * η = (U - V) / 2 := by rw [hη]; field_simp; ring
      linarith
    have h4 := (gap_far hη0 hg).trans (gap_le_pen ω g)
    rw [← hqe] at h4
    rw [le_div_iff₀ hq]
    exact (mul_le_mul_of_nonneg_left h4 hν.le).trans hpen
  have hW (g) : |ω g| ≤ -U / exp (U - 1) + 2 := by
    have h5 : pen ω ≤ -U / exp (U - 1) := by
      rw [le_div_iff₀ ha0]
      have := mul_le_mul_of_nonneg_right ha1 (pen_nonneg ω)
      linarith
    have := abs_le_gap (ω g)
    have := gap_le_pen ω g
    linarith
  exact ⟨⟨ha1, hb1⟩, hW, hR β ω hW (by linarith)⟩

/-- **Theorem 11** of `frailty.rst`, *existence*. If no combination of the covariates separates, the
criterion has a highest point over all coefficients, effects and variances: at some `θ = 1 / ν > 0`, or at
`θ = 0`, where the effects are 0 and `C` is 0. (Where one separates there is none:
`cox_none_if_separated`.) -/
theorem cox_best [Nonempty τ] (hn : ∀ v, ¬ d.Separates v) (ha : d.NoAlias) :
    ∃ M : ℝ, ((∃ β, M = d.PL β 0) ∨ ∃ β ω ν, 0 < ν ∧ M = coxC d ν + coxP d β ω ν) ∧
      (∀ β, d.PL β 0 ≤ M) ∧ ∀ β ω ν, 0 < ν → coxC d ν + coxP d β ω ν ≤ M := by
  obtain ⟨β₀, hβ₀⟩ := cox_best_plain d hn ha
  obtain ⟨V, hVe⟩ : ∃ V, V = d.PL β₀ 0 := ⟨_, rfl⟩
  rw [← hVe] at hβ₀
  by_cases hsup : ∀ β ω ν, 0 < ν → coxC d ν + coxP d β ω ν ≤ V
  · exact ⟨V, Or.inl ⟨β₀, hVe⟩, hβ₀, hsup⟩
  push Not at hsup
  obtain ⟨β₁, ω₁, ν₁, hν₁, h₁⟩ := hsup
  obtain ⟨-, -, C0, -⟩ := coxC_facts d
  obtain ⟨U, hUe⟩ : ∃ U, U = coxC d ν₁ + coxP d β₁ ω₁ ν₁ := ⟨_, rfl⟩
  rw [← hUe] at h₁
  have hV : V ≤ 0 := hVe ▸ PL_nonpos d _ _
  have hU : U ≤ 0 := by rw [hUe]; linarith [C0 ν₁ hν₁, coxP_nonpos d hν₁.le β₁ ω₁]
  obtain ⟨a, b, W, R, ha0, good⟩ := good_range d hn ha hV hU h₁ hβ₀
  obtain ⟨K, hK⟩ : ∃ K : Set ((χ → ℝ) × (γ → ℝ)), K = Metric.closedBall 0 R ×ˢ Metric.closedBall 0 (max W 0) :=
    ⟨_, rfl⟩
  have cK : IsCompact (K ×ˢ Icc a b) := by
    rw [hK]; exact ((isCompact_closedBall _ _).prod (isCompact_closedBall _ _)).prod isCompact_Icc
  have mem : ∀ β ω ν, 0 < ν → U ≤ coxC d ν + coxP d β ω ν → ((β, ω), ν) ∈ K ×ˢ Icc a b := by
    intro β ω ν hν h
    obtain ⟨g1, g2, g3⟩ := good β ω ν hν h
    refine ⟨?_, g1⟩
    rw [hK]
    refine ⟨by simpa using g3, ?_⟩
    rw [mem_closedBall_zero_iff, pi_norm_le_iff_of_nonneg (le_max_right _ _)]
    exact fun g => by rw [Real.norm_eq_abs]; exact (g2 g).trans (le_max_left _ _)
  have m1 := mem β₁ ω₁ ν₁ hν₁ hUe.le
  obtain ⟨q, hq, hmax⟩ := cK.exists_isMaxOn ⟨_, m1⟩ (crit_continuousOn d ha0 K)
  have hm : ∀ β ω ν, ((β, ω), ν) ∈ K ×ˢ Icc a b → coxC d ν + coxP d β ω ν ≤ crit d q :=
    fun β ω ν h => isMaxOn_iff.mp hmax ((β, ω), ν) h
  have hU1 : U ≤ crit d q := hUe.le.trans (hm _ _ _ m1)
  refine ⟨crit d q, Or.inr ⟨q.1.1, q.1.2, q.2, ha0.trans_le hq.2.1, rfl⟩,
    fun β' => ?_, fun β' ω' ν' hν' => ?_⟩
  · linarith [hβ₀ β']
  · rcases le_total (coxC d ν' + coxP d β' ω' ν') U with h | h
    · exact h.trans hU1
    · exact hm _ _ _ (mem β' ω' ν' hν' h)

/-! ## Theorem 12 -/

/-- The share of a unit in a denominator. -/
noncomputable def shareOf (x : υ → ℝ) (t : τ) (j : ℕ) (i : υ) : ℝ := d.weight t j i * exp (x i) / d.denom x t j

/-- `PL` lies below its tangent plane. -/
lemma partialLik_tangent (x y : υ → ℝ) :
    d.partialLik y ≤ d.partialLik x + ∑ t, (∑ i ∈ d.failed t, (y i - x i) -
      ∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t, shareOf d x t j i * (y i - x i)) := by
  unfold Cox.partialLik
  rw [← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun t _ => ?_
  have h : ∀ j ∈ Finset.range (d.failed t).card,
      log (d.denom x t j) + ∑ i ∈ d.risk t, shareOf d x t j i * (y i - x i) ≤ log (d.denom y t j) := by
    intro j hj
    have hj : j < (d.failed t).card := by simpa using hj
    have hX := denom_pos d x t hj
    set m := ∑ i ∈ d.risk t, shareOf d x t j i * (y i - x i)
    have s1 : ∑ i ∈ d.risk t, shareOf d x t j i = 1 := by
      unfold shareOf; rw [← Finset.sum_div]; exact div_self hX.ne'
    rw [le_log_iff_exp_le (denom_pos d y t hj), exp_add, exp_log hX]
    have : d.denom y t j = ∑ i ∈ d.risk t, d.denom x t j * (shareOf d x t j i * exp (y i - x i)) := by
      unfold Cox.denom
      refine Finset.sum_congr rfl fun i _ => ?_
      unfold shareOf; rw [exp_sub]
      have := exp_pos (x i)
      change _ = d.denom x t j * _
      field_simp
    rw [this, ← Finset.mul_sum]
    refine mul_le_mul_of_nonneg_left ?_ hX.le
    -- Jensen by the tangent of `exp` at the mean
    have : ∑ i ∈ d.risk t, shareOf d x t j i * (exp m * (1 + (y i - x i - m))) = exp m := by
      have e : ∀ i ∈ d.risk t, shareOf d x t j i * (exp m * (1 + (y i - x i - m))) =
          exp m * (1 - m) * shareOf d x t j i + exp m * (shareOf d x t j i * (y i - x i)) := fun i _ => by ring
      rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum, s1]
      ring
    rw [← this]
    refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ?_ ?_
    · have := add_one_le_exp (y i - x i - m)
      calc _ ≤ exp m * exp (y i - x i - m) := by gcongr; linarith
        _ = _ := by rw [← exp_add]; ring_nf
    · unfold shareOf; have := weight_pos d t hj i; positivity
  have := Finset.sum_le_sum h
  rw [Finset.sum_add_distrib] at this
  unfold Cox.term
  rw [Finset.sum_sub_distrib]
  linarith

/-- `r_g`: the slope of `PL` in `ω_g` at `(β, 0)`, the failures of the group less those expected. -/
noncomputable def residual (β : χ → ℝ) (g : γ) : ℝ :=
  ∑ t, (∑ i ∈ d.failed t, (if d.group i = g then (1 : ℝ) else 0) -
    ∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t, shareOf d (d.pred β 0) t j i *
      if d.group i = g then 1 else 0)

/-- The slope of `PL` in the direction `v` of the coefficients at `(β, 0)`. -/
noncomputable def score (β v : χ → ℝ) : ℝ :=
  ∑ t, (∑ i ∈ d.failed t, d.z i ⬝ᵥ v -
    ∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t, shareOf d (d.pred β 0) t j i * d.z i ⬝ᵥ v)

lemma score_hasDerivAt (β v : χ → ℝ) : HasDerivAt (fun s : ℝ => d.PL (β + s • v) 0) (score d β v) 0 := by
  have p (i : υ) : HasDerivAt (fun s : ℝ => d.pred (β + s • v) 0 i) (d.z i ⬝ᵥ v) 0 := by
    have e : (fun s : ℝ => d.pred (β + s • v) 0 i) = fun s => d.pred β 0 i + s * d.z i ⬝ᵥ v := by
      ext s; unfold Cox.pred; rw [dotProduct_add, dotProduct_smul, smul_eq_mul]; simp
    rw [e]
    exact (((hasDerivAt_id' (0 : ℝ)).mul_const _).const_add _).congr_deriv (one_mul _)
  have p0 (i : υ) : d.pred (β + (0 : ℝ) • v) 0 i = d.pred β 0 i := by simp
  unfold Cox.PL Cox.partialLik score Cox.term
  refine HasDerivAt.fun_sum fun t _ => ?_
  have a1 : HasDerivAt (fun s : ℝ => ∑ i ∈ d.failed t, d.pred (β + s • v) 0 i)
      (∑ i ∈ d.failed t, d.z i ⬝ᵥ v) 0 := HasDerivAt.fun_sum fun i _ => p i
  suffices a2 : HasDerivAt (fun s : ℝ => ∑ j ∈ Finset.range (d.failed t).card,
      log (d.denom (d.pred (β + s • v) 0) t j))
      (∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t, shareOf d (d.pred β 0) t j i * d.z i ⬝ᵥ v) 0 from
    a1.fun_sub a2
  refine HasDerivAt.fun_sum fun j hj => ?_
  have hp := denom_pos d (d.pred (β + (0 : ℝ) • v) 0) t (j := j) (by simpa using hj)
  have dd : HasDerivAt (fun s : ℝ => d.denom (d.pred (β + s • v) 0) t j)
      (∑ i ∈ d.risk t, d.weight t j i * (exp (d.pred β 0 i) * d.z i ⬝ᵥ v)) 0 := by
    unfold Cox.denom
    refine HasDerivAt.fun_sum fun i _ => ?_
    have := (p i).exp.const_mul (d.weight t j i)
    rwa [p0] at this
  refine (dd.log hp.ne').congr_deriv ?_
  have e0 : d.denom (d.pred (β + (0 : ℝ) • v) 0) t j = d.denom (d.pred β 0) t j := by simp
  rw [e0, Finset.sum_div]
  refine Finset.sum_congr rfl fun i _ => ?_
  unfold shareOf; ring

/-- **Theorem 12** of `frailty.rst`. *(Cox gamma, next to a variance of 0.)* With `β` the best
coefficients without a frailty and `r_g` the failures of a group less those expected there: for every
`ν > max (-r_g)` the brackets of `P(ν)` are at most `PL(β, 0)` plus the sum of
`(ν + r) log (1 + r / ν) - r`. -/
theorem cox_near_zero {β : χ → ℝ} (hβ : ∀ β', d.PL β' 0 ≤ d.PL β 0) {ν : ℝ} (hν : 0 < ν)
    (hr : ∀ g, 0 < ν + residual d β g) (β' : χ → ℝ) (ω : γ → ℝ) :
    coxP d β' ω ν ≤ d.PL β 0 +
      ∑ g, ((ν + residual d β g) * log (1 + residual d β g / ν) - residual d β g) := by
  have s0 (v : χ → ℝ) : score d β v = 0 := by
    have hm : IsLocalMax (fun s : ℝ => d.PL (β + s • v) 0) 0 :=
      Eventually.of_forall fun s => by simpa using hβ (β + s • v)
    exact hm.hasDerivAt_eq_zero (score_hasDerivAt d β v)
  have t := partialLik_tangent d (d.pred β 0) (d.pred β' ω)
  have e : ∑ t, (∑ i ∈ d.failed t, (d.pred β' ω i - d.pred β 0 i) -
      ∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t,
        shareOf d (d.pred β 0) t j i * (d.pred β' ω i - d.pred β 0 i)) =
      score d β (β' - β) + ∑ g, residual d β g * ω g := by
    have p (i : υ) : d.pred β' ω i - d.pred β 0 i =
        d.z i ⬝ᵥ (β' - β) + ∑ g, (if d.group i = g then (1 : ℝ) else 0) * ω g := by
      unfold Cox.pred; rw [dotProduct_sub]; simp; ring
    unfold score residual
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm (s := (Finset.univ : Finset γ)), ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun t _ => ?_
    simp only [p, mul_add, Finset.sum_add_distrib, sub_mul, Finset.sum_sub_distrib, Finset.sum_mul,
      Finset.mul_sum, mul_assoc]
    have c1 : ∑ i ∈ d.failed t, ∑ g : γ, (if d.group i = g then (1 : ℝ) else 0) * ω g =
        ∑ g, ∑ i ∈ d.failed t, (if d.group i = g then (1 : ℝ) else 0) * ω g := Finset.sum_comm
    have c2 : ∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t, ∑ g : γ,
          shareOf d (d.pred β 0) t j i * ((if d.group i = g then (1 : ℝ) else 0) * ω g) =
        ∑ g, ∑ j ∈ Finset.range (d.failed t).card, ∑ i ∈ d.risk t,
          shareOf d (d.pred β 0) t j i * ((if d.group i = g then (1 : ℝ) else 0) * ω g) := by
      refine Eq.trans ?_ Finset.sum_comm
      exact Finset.sum_congr rfl fun j _ => Finset.sum_comm
    rw [c1, c2]; ring
  rw [e, s0, zero_add] at t
  -- each effect at its best
  have w (g) : residual d β g * ω g - ν * (exp (ω g) - 1 - ω g) ≤
      (ν + residual d β g) * log (1 + residual d β g / ν) - residual d β g := by
    set r := residual d β g
    have h1 : 0 < 1 + r / ν := by
      have : 1 + r / ν = (ν + r) / ν := by field_simp
      rw [this]; exact div_pos (hr g) hν
    have h2 := add_one_le_exp (ω g - log (1 + r / ν))
    rw [exp_sub, exp_log h1, le_div_iff₀ h1] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 hν.le
    have h4 : ν * (1 + r / ν) = ν + r := by field_simp
    have h5 : ν * ((ω g - log (1 + r / ν) + 1) * (1 + r / ν)) = (ν + r) * (ω g - log (1 + r / ν) + 1) := by
      rw [← h4]; ring
    linarith
  have W := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => w g
  rw [Finset.sum_sub_distrib, ← Finset.mul_sum] at W
  unfold coxP Cox.PL
  unfold pen
  linarith

/-- The second claim of **Theorem 12**: the right side is convex in `ν`. -/
theorem cox_near_zero_convex (r : ℝ) :
    ConvexOn ℝ (Ioi (max 0 (-r))) fun ν => (ν + r) * log (1 + r / ν) - r := by
  -- it is the largest of functions linear in `ν`
  have key {ν : ℝ} (hν : ν ∈ Ioi (max 0 (-r))) : 0 < ν ∧ 0 < 1 + r / ν ∧ ν * (1 + r / ν) = ν + r := by
    have h0 : 0 < ν := (le_max_left _ _).trans_lt hν
    have h1 : -r < ν := (le_max_right _ _).trans_lt hν
    have e : 1 + r / ν = (ν + r) / ν := by field_simp
    exact ⟨h0, by rw [e]; exact div_pos (by linarith) h0, by field_simp⟩
  have below {ν : ℝ} (hν : ν ∈ Ioi (max 0 (-r))) (w : ℝ) :
      r * w - ν * (exp w - 1 - w) ≤ (ν + r) * log (1 + r / ν) - r := by
    obtain ⟨h0, h1, h4⟩ := key hν
    have h2 := add_one_le_exp (w - log (1 + r / ν))
    rw [exp_sub, exp_log h1, le_div_iff₀ h1] at h2
    have h3 := mul_le_mul_of_nonneg_left h2 h0.le
    have h5 : ν * ((w - log (1 + r / ν) + 1) * (1 + r / ν)) = (ν + r) * (w - log (1 + r / ν) + 1) := by
      rw [← h4]; ring
    linarith
  refine ⟨convex_Ioi _, fun x hx y hy a b ha hb hab => ?_⟩
  have hz := convex_Ioi _ hx hy ha hb hab
  simp only [smul_eq_mul] at hz ⊢
  obtain ⟨h0, h1, h4⟩ := key hz
  set z := a * x + b * y
  have at_z : (z + r) * log (1 + r / z) - r = r * log (1 + r / z) - z * (exp (log (1 + r / z)) - 1 - log (1 + r / z)) := by
    rw [exp_log h1]; linear_combination h4
  have b1 := mul_le_mul_of_nonneg_left (below hx (log (1 + r / z))) ha
  have b2 := mul_le_mul_of_nonneg_left (below hy (log (1 + r / z))) hb
  rw [at_z]
  set w := log (1 + r / z)
  set k := exp w - 1 - w
  have e : r * w - z * k = a * (r * w - x * k) + b * (r * w - y * k) := by
    simp only [z]; linear_combination (-(r * w)) * hab
  rw [e]; linarith

#print axioms coxC_facts
#print axioms coxP_concave
#print axioms coxSup_facts
#print axioms cox_ceiling
#print axioms cox_forms_agree
#print axioms cox_best
#print axioms cox_near_zero
#print axioms cox_near_zero_convex

end Surpyval.FrailtyCoxFit
