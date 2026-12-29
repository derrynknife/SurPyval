import SurpyvalProofs.RecurrentFrailtyMoments
import SurpyvalProofs.RecurrentFrailtyFinite
import SurpyvalProofs.FrailtyNear
import SurpyvalProofs.GeneralBest

/-!
# Recurrent events with a frailty: how far the best is from a point near it

Theorem 16 of `recurrent_frailty.rst`, for a baseline of jumps (any finite sums of exponentials) and a
gamma or a log-normal frailty.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyNear
open Surpyval.RecurrentFrailtyCeiling Surpyval.RecurrentFrailtyMoments

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNear

/-! ## A finite sum of exponentials along a line -/

section sums

variable {ι : Type*} (s : Finset ι) (p a : ι → ℝ)

/-- The mean of the slopes `a`, by the weights of the terms at `t`. -/
noncomputable def mean (t : ℝ) : ℝ := pow_sum s p a 1 t / pow_sum s p a 0 t

/-- Their variance. -/
noncomputable def var (t : ℝ) : ℝ := pow_sum s p a 2 t / pow_sum s p a 0 t - mean s p a t ^ 2

/-- Their third central moment. -/
noncomputable def skew (t : ℝ) : ℝ :=
  pow_sum s p a 3 t / pow_sum s p a 0 t - 3 * mean s p a t * (pow_sum s p a 2 t / pow_sum s p a 0 t) +
    2 * mean s p a t ^ 3

variable {s p a} (hp : ∀ i ∈ s, 0 < p i) (hs : s.Nonempty)
include hp hs

lemma log_slope (t : ℝ) : HasDerivAt (fun t => log (pow_sum s p a 0 t)) (mean s p a t) t :=
  (log_sum_deriv hp hs t).1

lemma mean_slope (t : ℝ) : HasDerivAt (mean s p a) (var s p a t) t := by
  have h0 := (pow_sum_pos (a := a) hp hs t).ne'
  refine ((pow_sum_deriv s p a 1 t).div (pow_sum_deriv s p a 0 t) h0).congr_deriv ?_
  unfold var mean; field_simp

lemma var_slope (t : ℝ) : HasDerivAt (var s p a) (skew s p a t) t := by
  have h0 := (pow_sum_pos (a := a) hp hs t).ne'
  refine (((pow_sum_deriv s p a 2 t).div (pow_sum_deriv s p a 0 t) h0).sub
    ((mean_slope hp hs t).pow 2)).congr_deriv ?_
  unfold skew var mean; push_cast; field_simp; ring

omit hp hs in
lemma central (t c : ℝ) : ∑ i ∈ s, p i * exp (a i * t) * (a i - c) ^ 2 =
    pow_sum s p a 2 t - 2 * c * pow_sum s p a 1 t + c ^ 2 * pow_sum s p a 0 t := by
  unfold pow_sum
  rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

omit hp hs in
lemma central_three (t c : ℝ) : ∑ i ∈ s, p i * exp (a i * t) * (a i - c) ^ 3 =
    pow_sum s p a 3 t - 3 * c * pow_sum s p a 2 t + 3 * c ^ 2 * pow_sum s p a 1 t - c ^ 3 * pow_sum s p a 0 t := by
  unfold pow_sum
  rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib,
    ← Finset.sum_sub_distrib]
  exact Finset.sum_congr rfl fun i _ => by ring

lemma var_eq (t : ℝ) : var s p a t =
    (∑ i ∈ s, p i * exp (a i * t) * (a i - mean s p a t) ^ 2) / pow_sum s p a 0 t := by
  have h0 := (pow_sum_pos (a := a) hp hs t).ne'
  rw [central]; unfold var mean; field_simp; ring

lemma skew_eq (t : ℝ) : skew s p a t =
    (∑ i ∈ s, p i * exp (a i * t) * (a i - mean s p a t) ^ 3) / pow_sum s p a 0 t := by
  have h0 := (pow_sum_pos (a := a) hp hs t).ne'
  rw [central_three]; unfold skew mean; field_simp; ring

lemma var_nonneg (t : ℝ) : 0 ≤ var s p a t := by
  rw [var_eq hp hs]
  exact div_nonneg (Finset.sum_nonneg fun i hi => mul_nonneg (mul_nonneg (hp i hi).le (exp_pos _).le) (sq_nonneg _))
    (pow_sum_pos (a := a) hp hs t).le

lemma mean_le {W : ℝ} (hW : ∀ i ∈ s, |a i| ≤ W) (t : ℝ) : |mean s p a t| ≤ W := by
  have h0 := pow_sum_pos (a := a) hp hs t
  unfold mean
  rw [abs_div, abs_of_pos h0, div_le_iff₀ h0]
  unfold pow_sum
  rw [Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  rw [abs_mul, abs_mul, abs_of_pos (hp i hi), abs_of_pos (exp_pos _), pow_one, pow_zero, mul_one]
  have := mul_le_mul_of_nonneg_left (hW i hi) (mul_pos (hp i hi) (exp_pos (a i * t))).le
  linarith

lemma skew_le {W : ℝ} (hW : ∀ i ∈ s, |a i| ≤ W) (t : ℝ) : |skew s p a t| ≤ 2 * W * var s p a t := by
  have h0 := pow_sum_pos (a := a) hp hs t
  have hm := mean_le hp hs hW t
  rw [skew_eq hp hs, var_eq hp hs, abs_div, abs_of_pos h0, ← mul_div_assoc]
  refine div_le_div_of_nonneg_right ?_ h0.le
  rw [Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  have h1 : 0 ≤ p i * exp (a i * t) := mul_nonneg (hp i hi).le (exp_pos _).le
  have h2 : |a i - mean s p a t| ≤ 2 * W := by
    have := abs_sub (a i) (mean s p a t); have := hW i hi; linarith
  rw [abs_mul, abs_of_nonneg h1, pow_succ, abs_mul, abs_of_nonneg (sq_nonneg _)]
  calc _ = p i * exp (a i * t) * (a i - mean s p a t) ^ 2 * |a i - mean s p a t| := by ring
    _ ≤ p i * exp (a i * t) * (a i - mean s p a t) ^ 2 * (2 * W) :=
        mul_le_mul_of_nonneg_left h2 (mul_nonneg h1 (sq_nonneg _))
    _ = _ := by ring

/-- The variance is at most the greatest square. -/
lemma var_le {W : ℝ} (hW : ∀ i ∈ s, |a i| ≤ W) (t : ℝ) : var s p a t ≤ W ^ 2 := by
  have h0 := pow_sum_pos (a := a) hp hs t
  have h1 : pow_sum s p a 2 t / pow_sum s p a 0 t ≤ W ^ 2 := by
    rw [div_le_iff₀ h0]
    unfold pow_sum
    rw [Finset.mul_sum]
    refine Finset.sum_le_sum fun i hi => ?_
    have h2 : a i ^ 2 ≤ W ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) (hW i hi) 2
    have := mul_le_mul_of_nonneg_left h2 (mul_pos (hp i hi) (exp_pos (a i * t))).le
    linarith
  unfold var; linarith [sq_nonneg (mean s p a t)]

/-- Where the mean and the variance are 0 every slope is. -/
lemma slopes_zero {t : ℝ} (h1 : var s p a t = 0) (h2 : mean s p a t = 0) : ∀ i ∈ s, a i = 0 := by
  have h0 := pow_sum_pos (a := a) hp hs t
  rw [var_eq hp hs, div_eq_zero_iff, h2] at h1
  have h3 := h1.resolve_right h0.ne'
  rw [Finset.sum_eq_zero_iff_of_nonneg fun i hi =>
    mul_nonneg (mul_nonneg (hp i hi).le (exp_pos _).le) (sq_nonneg _)] at h3
  intro i hi
  have h4 := (mul_eq_zero.1 (h3 i hi)).resolve_left (mul_pos (hp i hi) (exp_pos _)).ne'
  simpa using h4

end sums

/-! ## The likelihood along a line -/

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- The atoms of a cluster. -/
def own (g : γ) : Finset ι := Finset.univ.filter fun m => d.group m = g

/-- Minus the second derivative of the log-likelihood along `x`, at the point `φ`: the page's
`∑ g, [m_g v_g(x) + V_g e_g(x) ^ 2]`. -/
noncomputable def bend (μ : Measure ℝ) (φ x : κ → ℝ) (t : ℝ) : ℝ :=
  ∑ g, (pull μ (d.count g) (d.hazard (φ + t • x) g) * var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t +
    second μ (d.count g) (log (d.hazard (φ + t • x) g)) * mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t ^ 2)

/-- The slope of the log-likelihood along `x`. -/
noncomputable def slopeAlong (μ : Measure ℝ) (φ x : κ → ℝ) (t : ℝ) : ℝ :=
  ∑ f, d.y (d.at f) ⬝ᵥ x -
    ∑ g, pull μ (d.count g) (d.hazard (φ + t • x) g) * mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t

variable {d} (hsh : ∀ f, d.shape f = none) (hg : ∀ g, ∃ m, d.group m = g) {μ : Measure ℝ} (hμ : IsFrailty μ)

lemma own_pos (φ : κ → ℝ) (g : γ) : ∀ m ∈ own d g, 0 < d.atom φ m := fun _ _ => exp_pos _

include hg in
lemma own_nonempty (g : γ) : (own d g).Nonempty := by
  obtain ⟨m, hm⟩ := hg g; exact ⟨m, by simp [own, hm]⟩

lemma hazard_line (φ x : κ → ℝ) (g : γ) (t : ℝ) :
    d.hazard (φ + t • x) g = pow_sum (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) 0 t := by
  unfold Data.hazard Data.atom pow_sum own
  refine Finset.sum_congr rfl fun m _ => ?_
  rw [pow_zero, mul_one, ← exp_add, dotProduct_add, dotProduct_smul, smul_eq_mul]; ring_nf

include hg in
lemma hazard_line_pos (φ x : κ → ℝ) (g : γ) (t : ℝ) : 0 < d.hazard (φ + t • x) g := by
  rw [hazard_line]; exact pow_sum_pos (own_pos φ g) (own_nonempty hg g) t

include hg in
lemma log_hazard_slope (φ x : κ → ℝ) (g : γ) (t : ℝ) : HasDerivAt (fun t : ℝ => log (d.hazard (φ + t • x) g))
    (mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t) t := by
  simp only [hazard_line]; exact log_slope (own_pos φ g) (own_nonempty hg g) t

include hg hμ in
lemma pull_along (φ x : κ → ℝ) (g : γ) (t : ℝ) :
    HasDerivAt (fun t : ℝ => pull μ (d.count g) (d.hazard (φ + t • x) g))
      (second μ (d.count g) (log (d.hazard (φ + t • x) g)) *
        mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t) t := by
  have h := (pull_slope hμ (d.count g) (log (d.hazard (φ + t • x) g))).comp t (log_hazard_slope hg φ x g t)
  refine h.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
  simp only [Function.comp, exp_log (hazard_line_pos hg φ x g t)]

include hsh hg hμ in
lemma line_slope (φ x : κ → ℝ) (t : ℝ) :
    HasDerivAt (fun t : ℝ => d.logLik (φ + t • x) μ) (slopeAlong d μ φ x t) t := by
  have h1 : HasDerivAt (fun t : ℝ => d.failures (φ + t • x)) (∑ f, d.y (d.at f) ⬝ᵥ x) t := by
    have e : (fun t : ℝ => d.failures (φ + t • x)) =
        fun t => ∑ f, (d.y (d.at f) ⬝ᵥ φ + t * (d.y (d.at f) ⬝ᵥ x)) := by
      ext t
      refine Finset.sum_congr rfl fun f _ => ?_
      simp [Data.logShape, hsh, dotProduct_add, dotProduct_smul]
    rw [e]
    exact HasDerivAt.fun_sum fun f _ => by
      simpa using ((hasDerivAt_id' t).mul_const (d.y (d.at f) ⬝ᵥ x)).const_add (d.y (d.at f) ⬝ᵥ φ)
  have h2 : HasDerivAt (fun t : ℝ => ∑ g, psi μ (d.count g) (d.hazard (φ + t • x) g))
      (∑ g, -(pull μ (d.count g) (d.hazard (φ + t • x) g) *
        mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t)) t := HasDerivAt.fun_sum fun g _ => by
    have h := (psi_slope hμ (d.count g) (log (d.hazard (φ + t • x) g))).comp t (log_hazard_slope hg φ x g t)
    rw [exp_log (hazard_line_pos hg φ x g t)] at h
    rw [← neg_mul]
    refine h.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)
    simp only [Function.comp, exp_log (hazard_line_pos hg φ x g t)]
  rw [Finset.sum_neg_distrib] at h2
  exact (h1.add h2).congr_deriv (by unfold slopeAlong; ring)

include hg hμ in
lemma line_bend (φ x : κ → ℝ) (t : ℝ) : HasDerivAt (slopeAlong d μ φ x) (-bend d μ φ x t) t := by
  have h : HasDerivAt (fun t : ℝ => ∑ g, pull μ (d.count g) (d.hazard (φ + t • x) g) *
      mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t) (bend d μ φ x t) t := HasDerivAt.fun_sum fun g _ => by
    refine ((pull_along hg hμ φ x g t).mul (mean_slope (own_pos φ g) (own_nonempty hg g) t)).congr_deriv ?_
    ring
  exact (h.const_sub _)

/-- `V` is above 0 and at most `m`, as Lemma 8 has it for the gamma and the log-normal. -/
def Tame (μ : Measure ℝ) : Prop := ∀ n l, 0 < second μ n l ∧ second μ n l ≤ pull μ n (exp l)

include hg hμ in
lemma tame_at (ht : Tame μ) (φ x : κ → ℝ) (g : γ) (t : ℝ) :
    0 < second μ (d.count g) (log (d.hazard (φ + t • x) g)) ∧
      second μ (d.count g) (log (d.hazard (φ + t • x) g)) ≤ pull μ (d.count g) (d.hazard (φ + t • x) g) := by
  have := ht (d.count g) (log (d.hazard (φ + t • x) g))
  rwa [exp_log (hazard_line_pos hg φ x g t)] at this

include hg hμ in
lemma bend_pos (ht : Tame μ) (hs : d.Spans) (φ : κ → ℝ) {x : κ → ℝ} (hx : x ≠ 0) (t : ℝ) : 0 < bend d μ φ x t := by
  have h0 : ∀ g, 0 ≤ pull μ (d.count g) (d.hazard (φ + t • x) g) * var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t ∧
      0 ≤ second μ (d.count g) (log (d.hazard (φ + t • x) g)) *
        mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t ^ 2 := fun g => by
    obtain ⟨h1, h2⟩ := tame_at hg hμ ht φ x g t
    exact ⟨mul_nonneg (h1.le.trans h2) (var_nonneg (own_pos φ g) (own_nonempty hg g) t),
      mul_nonneg h1.le (sq_nonneg _)⟩
  refine lt_of_le_of_ne (Finset.sum_nonneg fun g _ => add_nonneg (h0 g).1 (h0 g).2) fun h => hx (hs x fun m => ?_)
  have h3 := (Finset.sum_eq_zero_iff_of_nonneg fun g _ => add_nonneg (h0 g).1 (h0 g).2).1 h.symm (d.group m)
    (Finset.mem_univ _)
  obtain ⟨h1, h2⟩ := tame_at hg hμ ht φ x (d.group m) t
  have h4 := h0 (d.group m)
  obtain ⟨z1, z2⟩ := (add_eq_zero_iff_of_nonneg h4.1 h4.2).1 h3
  have h5 := (mul_eq_zero.1 z1).resolve_left (h1.trans_le h2).ne'
  have h6 := (mul_eq_zero.1 z2).resolve_left h1.ne'
  exact slopes_zero (own_pos φ _) (own_nonempty hg _) h5 (by simpa using h6) m (by simp [own])

/-! ## Theorem 16 -/

include hg hμ in
/-- The second derivative changes along the line by at most `(4 + K) W` times itself. -/
lemma bend_falloff (ht : Tame μ) (φ x : κ → ℝ) {W K T : ℝ} (hW0 : 0 ≤ W) (hW : ∀ m, |d.y m ⬝ᵥ x| ≤ W)
    (hK : ∀ g l, |l - log (d.hazard φ g)| ≤ T * W →
      |third μ (d.count g) l| ≤ K * second μ (d.count g) l) {t : ℝ} (h : t ∈ Icc 0 T) :
    bend d μ φ x 0 * exp (-((4 + K) * W * t)) ≤ bend d μ φ x t := by
  -- the slope of the second derivative
  set D := fun t => ∑ g, (second μ (d.count g) (log (d.hazard (φ + t • x) g)) *
      mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t * var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t +
    pull μ (d.count g) (d.hazard (φ + t • x) g) * skew (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t +
    (third μ (d.count g) (log (d.hazard (φ + t • x) g)) * mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t *
        mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t ^ 2 +
      second μ (d.count g) (log (d.hazard (φ + t • x) g)) *
        (2 * mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t *
          var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t))) with hD
  have hd : ∀ t, HasDerivAt (bend d μ φ x) (D t) t := fun t => HasDerivAt.fun_sum fun g _ => by
    have a := pull_along hg hμ φ x g t
    have b := var_slope (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) t
    have c := (second_slope hμ (d.count g) (log (d.hazard (φ + t • x) g))).comp t (log_hazard_slope hg φ x g t)
    have e := (mean_slope (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) t).pow 2
    refine ((a.mul b).add (c.mul e)).congr_deriv ?_
    simp only [Function.comp, Pi.pow_apply]; push_cast; ring
  refine near_falloff (T := T) (fun t _ => (hd t).hasDerivWithinAt) (fun t ht' => ?_) h
  -- the bound, cluster by cluster
  rw [hD, bend, ← sub_nonneg, sub_neg_eq_add, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_nonneg fun g _ => ?_
  obtain ⟨v1, v2⟩ := tame_at hg hμ ht φ x g t
  have hWg : ∀ m ∈ own d g, |d.y m ⬝ᵥ x| ≤ W := fun m _ => hW m
  have e1 := mean_le (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) hWg t
  have e2 := var_nonneg (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) t
  have e3 := skew_le (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) hWg t
  have e4 := var_le (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) hWg t
  -- how far the log of the integrated intensity has moved
  have hmove : |log (d.hazard (φ + t • x) g) - log (d.hazard φ g)| ≤ T * W := by
    have h1 := Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (f := fun t : ℝ => log (d.hazard (φ + t • x) g))
      (C := W) (s := univ) (x := 0) (y := t) (fun t _ => (log_hazard_slope hg φ x g t).hasDerivWithinAt)
      (fun t _ => mean_le (a := fun m => d.y m ⬝ᵥ x) (own_pos φ g) (own_nonempty hg g) hWg t) convex_univ trivial trivial
    simp only [zero_smul, add_zero, sub_zero, norm_eq_abs, abs_of_nonneg ht'.1] at h1
    exact h1.trans (by have := mul_le_mul_of_nonneg_left ht'.2 hW0; linarith)
  have k1 := hK g _ hmove
  set m := pull μ (d.count g) (d.hazard (φ + t • x) g)
  set V := second μ (d.count g) (log (d.hazard (φ + t • x) g))
  set V' := third μ (d.count g) (log (d.hazard (φ + t • x) g))
  set e := mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t
  set v := var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t
  set q := skew (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) t
  have hm0 : 0 < m := v1.trans_le v2
  -- the four parts
  have b1 : -(W * (m * v)) ≤ V * e * v := by
    have h1 : -W ≤ e := (abs_le.1 e1).1
    have h2 : V * v * -W ≤ V * v * e := mul_le_mul_of_nonneg_left h1 (mul_nonneg v1.le e2)
    have h3 : V * v ≤ m * v := mul_le_mul_of_nonneg_right v2 e2
    have h4 := mul_le_mul_of_nonneg_left h3 hW0
    linarith
  have b2 : -(2 * W * (m * v)) ≤ m * q := by
    have := mul_le_mul_of_nonneg_left (abs_le.1 e3).1 hm0.le; linarith
  have b3 : -(K * W * (V * e ^ 2)) ≤ V' * e * e ^ 2 := by
    have h1 : |V' * e| ≤ K * V * W := by
      rw [abs_mul]; exact mul_le_mul k1 e1 (abs_nonneg _) ((abs_nonneg _).trans k1)
    have := mul_le_mul_of_nonneg_right (abs_le.1 h1).1 (sq_nonneg e); linarith
  have b4 : -(W * (V * e ^ 2) + W * (m * v)) ≤ V * (2 * e * v) := by
    -- `v ≤ W √v`, so `2 |e| v ≤ W (e² + v)`
    have h1 : 2 * |e| * v ≤ W * (e ^ 2 + v) := by
      have s1 := sqrt_nonneg v
      have s2 : √v ^ 2 = v := sq_sqrt e2
      have s3 : √v ≤ W := by rw [← sqrt_sq hW0]; exact sqrt_le_sqrt e4
      have s4 : v ≤ W * √v := by nlinarith
      have s5 : 2 * |e| * √v ≤ e ^ 2 + v := by rw [← sq_abs e]; nlinarith [sq_nonneg (|e| - √v)]
      calc 2 * |e| * v ≤ 2 * |e| * (W * √v) := mul_le_mul_of_nonneg_left s4 (by positivity)
        _ = W * (2 * |e| * √v) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left s5 hW0
    have h2 : -|e| ≤ e := neg_abs_le e
    have h3 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h2 (show 0 ≤ 2 * v by linarith)) v1.le
    have h4 := mul_le_mul_of_nonneg_left h1 v1.le
    have h5 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right v2 e2) hW0
    linarith
  have hK0 : 0 ≤ K := nonneg_of_mul_nonneg_left ((abs_nonneg _).trans k1) v1
  have c1 : 0 ≤ K * W * (m * v) := by positivity
  have c2 : 0 ≤ W * (V * e ^ 2) := by positivity
  linarith

/-- The second derivative in a direction `c` times as long. -/
lemma bend_smul (φ x : κ → ℝ) (c : ℝ) : bend d μ φ (c • x) 0 = c ^ 2 * bend d μ φ x 0 := by
  unfold bend
  rw [Finset.mul_sum]
  refine Finset.sum_congr rfl fun g _ => ?_
  have h : ∀ k, pow_sum (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ (c • x)) k 0 =
      c ^ k * pow_sum (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) k 0 := fun k => by
    unfold pow_sum
    rw [Finset.mul_sum]
    refine Finset.sum_congr rfl fun m _ => ?_
    simp only [dotProduct_smul, smul_eq_mul, mul_zero, mul_pow]; ring
  have e1 : mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ (c • x)) 0 =
      c * mean (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) 0 := by
    unfold mean; rw [h, h]; ring
  have e2 : var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ (c • x)) 0 =
      c ^ 2 * var (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) 0 := by
    unfold var; rw [e1, h, h]; ring
  rw [e1, e2, zero_smul, zero_smul]; ring

lemma slope_smul (φ x : κ → ℝ) (c : ℝ) : slopeAlong d μ φ (c • x) 0 = c * slopeAlong d μ φ x 0 := by
  unfold slopeAlong
  rw [mul_sub, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · exact Finset.sum_congr rfl fun f _ => by rw [dotProduct_smul, smul_eq_mul]
  · refine Finset.sum_congr rfl fun g _ => ?_
    have h : ∀ k, pow_sum (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ (c • x)) k 0 =
        c ^ k * pow_sum (own d g) (d.atom φ) (fun m => d.y m ⬝ᵥ x) k 0 := fun k => by
      unfold pow_sum
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun m _ => ?_
      simp only [dotProduct_smul, smul_eq_mul, mul_zero, mul_pow]; ring
    unfold mean; rw [h, h, zero_smul, zero_smul]; ring

include hsh hg hμ in
/-- **Theorem 16** of recurrent_frailty.rst, for finite sums of exponentials (a baseline of jumps) and a law
with `0 < V ≤ m` (`Tame`). `bend d μ φ₀ x 0` is `x ⬝ H x`, with `H` minus the second derivative at `φ₀`.
Let `lam ^ 2 ≥ ∇L ⬝ H⁻¹ ∇L` and `W ^ 2 ≥ w ⬝ H⁻¹ w` (said by their effect in every direction), and let
`|∂ log V / ∂ l| ≤ K` within `2 lam W` of its place. If `2 lam W (4 + K) ≤ 1 / 2`, nothing is more than
`lam ^ 2` above `φ₀`, and what is further than `2 lam` from it is not the best. -/
theorem recurrent_near (ht : Tame μ) (hs : d.Spans) {φ₀ : κ → ℝ} {lam W K : ℝ} (hlam0 : 0 ≤ lam) (hW0 : 0 ≤ W)
    (hlam : ∀ x, slopeAlong d μ φ₀ x 0 ^ 2 ≤ lam ^ 2 * bend d μ φ₀ x 0)
    (hW : ∀ m x, (d.y m ⬝ᵥ x) ^ 2 ≤ W ^ 2 * bend d μ φ₀ x 0)
    (hK : ∀ g l, |l - log (d.hazard φ₀ g)| ≤ 2 * lam * W →
      |third μ (d.count g) l| ≤ K * second μ (d.count g) l)
    (hsmall : 2 * lam * W * (4 + K) ≤ 1 / 2) (φ : κ → ℝ) :
    d.logLik φ μ ≤ d.logLik φ₀ μ + lam ^ 2 ∧
      ((2 * lam) ^ 2 < bend d μ φ₀ (φ - φ₀) 0 → ∃ φ', d.logLik φ μ < d.logLik φ' μ) := by
  by_cases hx : φ - φ₀ = 0
  · have : φ = φ₀ := sub_eq_zero.1 hx
    subst this
    refine ⟨by nlinarith [sq_nonneg lam], fun h => ?_⟩
    have h0 : bend d μ φ (φ - φ) 0 = 0 := by
      have := bend_smul (d := d) (μ := μ) φ (0 : κ → ℝ) 0
      simpa using this
    rw [h0] at h; exact absurd h (not_lt.2 (sq_nonneg _))
  set B := bend d μ φ₀ (φ - φ₀) 0 with hB
  have hB0 : 0 < B := bend_pos hg hμ ht hs φ₀ hx 0
  set r := √B with hr
  have hr0 : 0 < r := sqrt_pos.2 hB0
  have hr2 : r ^ 2 = B := sq_sqrt hB0.le
  -- the direction of length 1
  set x := r⁻¹ • (φ - φ₀) with hxd
  have hx0 : x ≠ 0 := smul_ne_zero (by positivity) hx
  have hφ : φ₀ + r • x = φ := by rw [hxd, smul_smul, mul_inv_cancel₀ hr0.ne', one_smul]; abel
  have hB1 : bend d μ φ₀ x 0 = 1 := by rw [hxd, bend_smul, ← hB, ← hr2]; field_simp
  have hWx : ∀ m, |d.y m ⬝ᵥ x| ≤ W := fun m => by
    have := hW m x
    rw [hB1, mul_one, ← sq_abs] at this
    exact (sq_le_sq₀ (abs_nonneg _) hW0).1 this
  have hlx : slopeAlong d μ φ₀ x 0 ≤ lam := by
    have := hlam x
    rw [hB1, mul_one, ← sq_abs] at this
    exact (le_abs_self _).trans ((sq_le_sq₀ (abs_nonneg _) hlam0).1 this)
  set g := fun t : ℝ => d.logLik (φ₀ + t • x) μ with hgd
  have d1 := fun t => line_slope hsh hg hμ φ₀ x t
  have d2 := fun t => line_bend hg hμ φ₀ x t
  have g0 : g 0 = d.logLik φ₀ μ := by simp [hgd]
  -- up to `2 lam` the second derivative is a half at least
  have hhalf : ∀ t ∈ Icc 0 (2 * lam), 1 / 2 ≤ bend d μ φ₀ x t := fun t h => by
    refine le_trans ?_ (bend_falloff hg hμ ht φ₀ x hW0 hWx hK h)
    rw [hB1, one_mul]
    have hK0 : 0 ≤ 4 + K ∨ 4 + K < 0 := le_or_gt 0 (4 + K)
    have h1 : (4 + K) * W * t ≤ 1 / 2 := by
      rcases hK0 with h2 | h2
      · have := mul_le_mul_of_nonneg_left h.2 (mul_nonneg h2 hW0); linarith
      · have := mul_nonpos_of_nonpos_of_nonneg (mul_nonpos_of_nonpos_of_nonneg h2.le hW0) h.1; linarith
    have h3 := add_one_le_exp (-((4 + K) * W * t))
    linarith
  have hs1 : ∀ t ∈ Icc 0 (2 * lam), slopeAlong d μ φ₀ x t ≤ lam - t / 2 := fun t h => by
    have := nonneg_of_deriv (f := fun t => lam - t / 2 - slopeAlong d μ φ₀ x t)
      (f' := fun t => -(1 / 2) - -bend d μ φ₀ x t) (T := 2 * lam) (by simpa using hlx)
      (fun t _ => ((((hasDerivAt_id' t).div_const 2).const_sub lam).sub (d2 t)).hasDerivWithinAt)
      (fun t h => by linarith [hhalf t h]) h
    linarith
  have hs2 : ∀ t ∈ Icc 0 (2 * lam), g t ≤ g 0 + lam * t - t ^ 2 / 4 := fun t h => by
    have hp : ∀ t : ℝ, HasDerivAt (fun t : ℝ => lam * t - t ^ 2 / 4) (lam - t / 2) t := fun t => by
      refine (((hasDerivAt_id' t).const_mul lam).sub ((hasDerivAt_pow 2 t).div_const 4)).congr_deriv ?_
      push_cast; ring
    have := nonneg_of_deriv (f := fun t => lam * t - t ^ 2 / 4 - (g t - g 0))
      (f' := fun t => lam - t / 2 - slopeAlong d μ φ₀ x t) (T := 2 * lam) (by simp)
      (fun t _ => ((hp t).sub ((d1 t).sub_const (g 0))).hasDerivWithinAt)
      (fun t h => by linarith [hs1 t h]) h
    linarith
  -- the whole line is strictly concave
  have hconc : StrictConcaveOn ℝ univ g := GeneralBest.strictConcaveOn_of_derivs convex_univ fun t _ =>
    ⟨d1 t, d2 t, by linarith [bend_pos hg hμ ht hs φ₀ hx0 t]⟩
  have hgr : g r = d.logLik φ μ := by simp only [hgd]; rw [hφ]
  have hT : 2 * lam ∈ Icc 0 (2 * lam) := ⟨by linarith, le_rfl⟩
  have hbeyond : ∀ t, 2 * lam ≤ t → g t ≤ g (2 * lam) := fun t h => by
    have h1 := FrailtyCeiling.le_tangent hconc.concaveOn (mem_univ (2 * lam)) (d1 (2 * lam)) (mem_univ t)
    have h2 := hs1 _ hT
    have h3 : slopeAlong d μ φ₀ x (2 * lam) * (t - 2 * lam) ≤ 0 :=
      mul_nonpos_of_nonpos_of_nonneg (by linarith) (by linarith)
    linarith
  rw [← g0, ← hgr]
  constructor
  · rcases le_total r (2 * lam) with h | h
    · have := hs2 r ⟨hr0.le, h⟩; nlinarith [sq_nonneg (r - 2 * lam)]
    · have h1 := hbeyond r h
      have h2 := hs2 _ hT
      nlinarith
  · intro h
    have hlt : 2 * lam < r := by rw [← hr2] at h; exact lt_of_pow_lt_pow_left₀ 2 hr0.le h
    refine ⟨φ₀ + (2 * lam) • x, ?_⟩
    show g r < g (2 * lam)
    refine lt_of_le_of_ne (hbeyond r hlt.le) fun he => ?_
    have h1 := hconc.2 (mem_univ (2 * lam)) (mem_univ r) hlt.ne (show (0 : ℝ) < 1 / 2 by norm_num)
      (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
    simp only [smul_eq_mul, he] at h1
    have h2 := hbeyond (1 / 2 * (2 * lam) + 1 / 2 * r) (by linarith)
    linarith

/-- The gamma has `K = 1`. -/
theorem recurrent_gamma_tame {θ : ℝ} (hθ : 0 ≤ θ) : Tame (gammaLaw θ) ∧
    ∀ n l, |third (gammaLaw θ) n l| ≤ 1 * second (gammaLaw θ) n l :=
  ⟨fun n l => ⟨(recurrent_gamma_second hθ n l).1, (recurrent_gamma_second hθ n l).2.1⟩, fun n l => by
    rw [one_mul]; exact (recurrent_gamma_second hθ n l).2.2⟩

theorem recurrent_lognormal_tame {θ : ℝ} (hθ : 0 ≤ θ) : Tame (lognormalLaw θ) :=
  fun n l => ⟨(recurrent_lognormal_second hθ n l).1, (recurrent_lognormal_second hθ n l).2.1⟩

end Surpyval.RecurrentFrailtyNear

#print axioms Surpyval.RecurrentFrailtyNear.recurrent_near
#print axioms Surpyval.RecurrentFrailtyNear.recurrent_gamma_tame
#print axioms Surpyval.RecurrentFrailtyNear.recurrent_lognormal_tame
