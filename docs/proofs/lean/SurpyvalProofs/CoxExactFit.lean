import SurpyvalProofs.CoxCeiling
import SurpyvalProofs.FirstPageCeiling

/-!
# The fit in hand with exact ties

`docs/proofs/cox.rst`, Theorem 8: Theorem 6 of the page "Proofs That a Fit Has a Solution" (`FirstPageCeiling.lean`) holds of the
partial likelihood with exact ties. It asks for a concave function with slopes: the first is Theorem 1, the second is shown
here, under the integral. And the check of the series that the code takes for the ceiling of Theorem 7 where `y` is small.
-/

open Real Set Filter Topology Matrix MeasureTheory
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExactBend Surpyval.CoxExact Surpyval.CoxRows
open Surpyval.FirstPageCeiling

namespace Surpyval.CoxExactFit

/-! ## The term with exact ties has slopes -/

section slopes
variable {ι : Type*} [DecidableEq ι] {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {φ : ι → E →L[ℝ] ℝ} {e : Event ι}

/-- the slope of `ahead` -/
noncomputable def aheadSlope (φ : ι → E →L[ℝ] ℝ) (e : Event ι) (y : E) (j : ι) : E →L[ℝ] ℝ :=
  φ j - (∑ i ∈ e.S, exp (φ i y))⁻¹ • ∑ i ∈ e.S, exp (φ i y) • φ i

lemma ahead_deriv (hS : e.S.Nonempty) (y : E) (j : ι) :
    HasFDerivAt (fun y => ahead φ e y j) (aheadSlope φ e y j) y := by
  have h0 : ∑ i ∈ e.S, exp (φ i y) ≠ 0 := (Finset.sum_pos (fun i _ => exp_pos _) hS).ne'
  have h1 : HasFDerivAt (fun y => ∑ i ∈ e.S, exp (φ i y)) (∑ i ∈ e.S, exp (φ i y) • φ i) y :=
    HasFDerivAt.fun_sum fun i _ => (φ i).hasFDerivAt.exp
  have h2 := (φ j).hasFDerivAt (x := y) |>.sub (h1.log h0)
  refine h2.congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)
  simp [ahead, logSum]

lemma aheadSlope_le (hS : e.S.Nonempty) (y : E) (j : ι) : ‖aheadSlope φ e y j‖ ≤ ‖φ j‖ + ∑ i ∈ e.S, ‖φ i‖ := by
  refine (norm_sub_le _ _).trans (add_le_add le_rfl ?_)
  have h0 : 0 < ∑ i ∈ e.S, exp (φ i y) := Finset.sum_pos (fun i _ => exp_pos _) hS
  rw [norm_smul, norm_inv, norm_of_nonneg h0.le, inv_mul_le_iff₀ h0, Finset.mul_sum]
  refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [norm_smul, norm_of_nonneg (exp_pos _).le]
  exact mul_le_mul_of_nonneg_right (Finset.single_le_sum (f := fun i => exp (φ i y)) (fun i _ => (exp_pos _).le) hi) (norm_nonneg _)

/-- The log of the chance has a slope everywhere. -/
lemma exactTies_deriv (y : E) : ∃ L : E →L[ℝ] ℝ, HasFDerivAt (exactTies φ e) L y := by
  by_cases hS0 : e.S = ∅
  · refine ⟨0, (hasFDerivAt_const (0 : ℝ) y).congr_of_eventuallyEq (Eventually.of_forall fun y => ?_)⟩
    rw [exactTies, ite_eq_left hS0]
  have hS := Finset.nonempty_of_ne_empty hS0
  have hf : exactTies φ e = fun y => log (chance e.D (ahead φ e y)) := funext fun y => exact_eq hS0 y
  set C := ∑ j ∈ e.D, (‖φ j‖ + ∑ i ∈ e.S, ‖φ i‖) with hC
  set F' : E → ℝ → E →L[ℝ] ℝ := fun y w => exp (-U e.D (ahead φ e y) w) • ∑ j ∈ e.D, h1 (w + ahead φ e y j) • aheadSlope φ e y j
    with hF'
  have hd : ∀ w y, HasFDerivAt (fun y => exp (-U e.D (ahead φ e y) w)) (F' y w) y := fun w y => by
    have h2 : HasFDerivAt (fun y => ∑ j ∈ e.D, hlog (w + ahead φ e y j)) (∑ j ∈ e.D, h1 (w + ahead φ e y j) • aheadSlope φ e y j) y :=
      HasFDerivAt.fun_sum fun j _ => (hlog_deriv _).comp_hasFDerivAt y ((ahead_deriv hS y j).const_add w)
    have h3 := (h2.const_add (w - exp w)).exp
    have h4 : ∀ y, (w - exp w) + ∑ j ∈ e.D, hlog (w + ahead φ e y j) = -U e.D (ahead φ e y) w := fun y => by rw [U]; ring
    simp only [h4] at h3
    exact h3
  have hb : ∀ w y, ‖F' y w‖ ≤ C * exp (w - exp w) := fun w y => by
    rw [hF', norm_smul, norm_of_nonneg (exp_pos _).le, mul_comm]
    refine mul_le_mul ?_ (dens_le _ w) (exp_pos _).le (Finset.sum_nonneg fun j _ => by positivity)
    refine (norm_sum_le _ _).trans (Finset.sum_le_sum fun j _ => ?_)
    rw [norm_smul, norm_of_nonneg (h1_pos _).le]
    calc _ ≤ 1 * (‖φ j‖ + ∑ i ∈ e.S, ‖φ i‖) := mul_le_mul (h1_le _) (aheadSlope_le hS y j) (norm_nonneg _) zero_le_one
      _ = _ := one_mul _
  have hmain : HasFDerivAt (fun y => chance e.D (ahead φ e y)) (∫ w, F' y w) y := by
    refine hasFDerivAt_integral_of_dominated_of_fderiv_le (s := univ) (bound := fun w => C * exp (w - exp w)) univ_mem
      (Eventually.of_forall fun y => (dens_int _).aestronglyMeasurable) (dens_int _) ?_
      (Eventually.of_forall fun w y _ => hb w y) (base_int.const_mul C) (Eventually.of_forall fun w y _ => hd w y)
    refine Continuous.aestronglyMeasurable ?_
    exact (continuous_exp.comp (U_cont _).neg).smul (continuous_finsetSum _ fun j _ =>
      (h1_cont.comp (continuous_id.add continuous_const)).smul continuous_const)
  exact ⟨_, by rw [hf]; exact hmain.log (chance_pos _).ne'⟩

end slopes

/-! ## Theorem 8 -/

variable {ι σ : Type*} [DecidableEq ι] [Fintype ι] {p : ℕ} {r : Rows ι σ p}

/-- the partial likelihood with exact ties, in the units `q` of the fit's standard errors: `β = b + S q` -/
noncomputable def inUnits (r : Rows ι σ p) (b : Fin p → ℝ) (S : Matrix (Fin p) (Fin p) ℝ) (q : Params p) : ℝ :=
  r.logLik .exact (fun _ => 1) (b + S *ᵥ (WithLp.ofLp q))

/-- the units as an affine map -/
lemma units_concave (b : Fin p → ℝ) (S : Matrix (Fin p) (Fin p) ℝ) : ConcaveOn ℝ univ (inUnits r b S) := by
  refine ⟨convex_univ, fun x _ y _ a c ha hc hac => ?_⟩
  have h := (Rows.cox_concave (r := r) .exact (w := fun _ => 1) fun _ => one_pos).2 (mem_univ (b + S *ᵥ (WithLp.ofLp x)))
    (mem_univ (b + S *ᵥ (WithLp.ofLp y))) ha hc hac
  refine h.trans (le_of_eq ?_)
  unfold inUnits
  congr 1
  rw [WithLp.ofLp_add, WithLp.ofLp_smul, WithLp.ofLp_smul, mulVec_add, mulVec_smul, mulVec_smul, smul_add, smul_add]
  have : b = a • b + c • b := by rw [← add_smul, hac, one_smul]
  nth_rewrite 3 [this]; abel

lemma units_slope (b : Fin p → ℝ) (S : Matrix (Fin p) (Fin p) ℝ) (q : Params p) : DifferentiableAt ℝ (inUnits r b S) q := by
  have h1 : Differentiable ℝ (r.logLik .exact fun _ => 1) := fun y => by
    unfold Rows.logLik
    refine DifferentiableAt.fun_sum fun g _ => ?_
    obtain ⟨L, hL⟩ := exactTies_deriv (φ := fun i => lp (r.z i)) (e := r.event g) y
    exact hL.differentiableAt
  have h2 : Differentiable ℝ fun q : Params p => b + S *ᵥ (WithLp.ofLp q) := by
    have : (fun q : Params p => b + S *ᵥ (WithLp.ofLp q)) =
        fun q => b + (LinearMap.toContinuousLinearMap (S.mulVecLin)) ((PiLp.continuousLinearEquiv 2 ℝ fun _ : Fin p => ℝ) q) := by
      funext q; simp; rfl
    rw [this]; fun_prop
  exact (h1 _).comp q (h2 q)

/-- **Theorem 8** of cox.rst: with exact ties, Theorem 6 of "Proofs That a Fit Has a Solution" holds of the partial likelihood. `b`
is the fit, `β = b + S q` the units of its standard errors, `e` the corners of the simplex, `G₀` and `G` the slopes as computed at
the fit and at the points `G₀ + η e j`, each within `ρ < η / (2 p)` of the true one, and the check that the code makes holds. Then
the likelihood is nowhere more than `gap` above its value at the fit, `max_j (|G₀ - G j| + 2 ρ) |p j|`; and there is a best answer. -/
theorem exact_fit_in_hand {b : Fin p → ℝ} {S : Matrix (Fin p) (Fin p) ℝ} (hS : IsUnit S.det) (hp : 0 < p)
    {e : Fin (p + 1) → Params p} (he : RegularSimplex e) {eta rho : ℝ} {G₀ : Params p} {G : Fin (p + 1) → Params p}
    (h0 : ‖G₀ - gradient (inUnits r b S) 0‖ ≤ rho) (hG : ∀ j, ‖G j - gradient (inUnits r b S) (G₀ + eta • e j)‖ ≤ rho)
    (hsmall : rho < eta / (2 * p)) (hcheck : ∀ j, ‖G j + eta • e j‖ < eta / (2 * p)) :
    (∀ y, r.logLik .exact (fun _ => 1) y ≤ r.logLik .exact (fun _ => 1) b + gap e eta rho G₀ G) ∧
      ∃ best, Best (r.logLik .exact fun _ => 1) best := by
  have H : InHand univ (inUnits r b S) e eta rho G₀ (gradient (inUnits r b S) 0) G
      fun j => gradient (inUnits r b S) (G₀ + eta • e j) :=
    { d_pos := hp, concave := units_concave b S, simplex := he, fit_mem := mem_univ _, mem := fun _ => mem_univ _
      slope₀ := (units_slope b S 0).hasGradientAt, slope := fun j => (units_slope b S _).hasGradientAt
      near₀ := h0, near := hG, small := hsmall, check := hcheck }
  have hz : ∀ y, ∃ q : Params p, inUnits r b S q = r.logLik .exact (fun _ => 1) y := fun y =>
    ⟨WithLp.toLp 2 (S⁻¹ *ᵥ (y - b)), by
      unfold inUnits; rw [mulVec_mulVec, mul_nonsing_inv S hS, one_mulVec, add_sub_cancel]⟩
  have h00 : inUnits r b S 0 = r.logLik .exact (fun _ => 1) b := by simp [inUnits]
  constructor
  · intro y
    obtain ⟨q, hq⟩ := hz y
    rw [← hq, ← h00]; exact fit_gap H (mem_univ q)
  · obtain ⟨q, -, hq⟩ := fit_ball_highest H isOpen_univ (subset_univ _)
    refine ⟨b + S *ᵥ (WithLp.ofLp q), fun y => ?_⟩
    obtain ⟨q', hq'⟩ := hz y
    rw [← hq']; exact hq q' (mem_univ q')

/-! ## The ceiling of Theorem 7 where `y` is small -/

/-- "So it is no lower": for `y < 10⁻³` the code takes `λ² (1 + y / 3 + y² / 5) / 2` for the number of Theorem 7, `y = λ ρ`. -/
theorem ceiling_small {lam rho : ℝ} (hr : 0 < rho) (hl : 0 ≤ lam) (hy : lam * rho < 1 / 1000) :
    (lam * rho + (1 - lam * rho) * log (1 - lam * rho)) / rho ^ 2 ≤
      lam ^ 2 * (1 + lam * rho / 3 + (lam * rho) ^ 2 / 5) / 2 := by
  have hy0 : 0 ≤ lam * rho := by positivity
  rw [div_le_iff₀ (by positivity)]
  have hgoal : lam ^ 2 * (1 + lam * rho / 3 + (lam * rho) ^ 2 / 5) / 2 * rho ^ 2 =
      (lam * rho) ^ 2 * (1 + (lam * rho) / 3 + (lam * rho) ^ 2 / 5) / 2 := by ring
  rw [hgoal]
  generalize lam * rho = y at hy hy0
  -- the first slope of the difference is not below 0, as its own slope is not
  have d1 : ∀ x ∈ Icc (0 : ℝ) (1 / 1000), 0 ≤ x + x ^ 2 / 2 + 2 * x ^ 3 / 5 + log (1 - x) := by
    have hd : ∀ x ∈ Icc (0 : ℝ) (1 / 1000), HasDerivAt (fun x => x + x ^ 2 / 2 + 2 * x ^ 3 / 5 + log (1 - x))
        (1 + x + 6 * x ^ 2 / 5 - 1 / (1 - x)) x := fun x hx => by
      have h1 : 1 - x ≠ 0 := by have := hx.2; intro h; linarith
      have h2 := (((hasDerivAt_id x).const_sub 1).log h1)
      have h3 := (((hasDerivAt_id x).add ((hasDerivAt_pow 2 x).div_const 2)).add
        (((hasDerivAt_pow 3 x).const_mul 2).div_const 5)).add h2
      exact h3.congr_deriv (by simp; ring)
    have hm : MonotoneOn (fun x : ℝ => x + x ^ 2 / 2 + 2 * x ^ 3 / 5 + log (1 - x)) (Icc 0 (1 / 1000)) := by
      refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
        (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
      have hx' := interior_subset hx
      rw [(hd x hx').deriv, sub_nonneg, div_le_iff₀ (by linarith [hx'.2])]
      nlinarith [hx'.1, hx'.2, mul_nonneg hx'.1 hx'.1, mul_nonneg (mul_nonneg hx'.1 hx'.1) (sub_nonneg.mpr hx'.2)]
    intro x hx
    have := hm (left_mem_Icc.mpr (by norm_num)) hx hx.1
    simpa using this
  have hd : ∀ x ∈ Icc (0 : ℝ) (1 / 1000), HasDerivAt (fun x => x ^ 2 * (1 + x / 3 + x ^ 2 / 5) / 2 - (x + (1 - x) * log (1 - x)))
      (x + x ^ 2 / 2 + 2 * x ^ 3 / 5 + log (1 - x)) x := fun x hx => by
    have h1 : 1 - x ≠ 0 := by have := hx.2; intro h; linarith
    have a0 := (hasDerivAt_id x).const_sub 1
    have a1 := a0.mul (a0.log h1)
    have a2 := ((hasDerivAt_pow 2 x).mul ((((hasDerivAt_id x).div_const 3).const_add 1).add ((hasDerivAt_pow 2 x).div_const 5))).div_const 2
    refine (a2.sub ((hasDerivAt_id x).add a1)).congr_deriv ?_
    simp; field_simp; ring
  have hm : MonotoneOn (fun x : ℝ => x ^ 2 * (1 + x / 3 + x ^ 2 / 5) / 2 - (x + (1 - x) * log (1 - x))) (Icc 0 (1 / 1000)) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc _ _) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(hd x (interior_subset hx)).deriv]; exact d1 x (interior_subset hx)
  have := hm (left_mem_Icc.mpr (by norm_num)) ⟨hy0, hy.le⟩ hy0
  simp at this
  linarith

end Surpyval.CoxExactFit

#print axioms Surpyval.CoxExactFit.exact_fit_in_hand
#print axioms Surpyval.CoxExactFit.ceiling_small
