import SurpyvalProofs.CopulasCensored

/-!
# Lemma 9 of copulas.rst: the likelihood of a row has two derivatives along a line

`docs/proofs/copulas.rst`, Lemma 9: `nine_page` supposes that `log P` has the two derivatives along `R + t E`.
It has: both may be taken under the integral.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasCensored

open CopulasMatrices Matrix

section Under

variable {X ι : Type*} [Fintype ι] [MeasurableSpace X] {μ : Measure X}

/-- The exponent `sum of a_i / (1 + t d_i) / 2`, and its two derivatives in `t`. -/
noncomputable def ex0 (a : ι → X → ℝ) (d : ι → ℝ) (t : ℝ) (x : X) : ℝ := ∑ i, a i x / (1 + t * d i) / 2
noncomputable def ex1 (a : ι → X → ℝ) (d : ι → ℝ) (t : ℝ) (x : X) : ℝ := ∑ i, -(a i x * d i / (1 + t * d i) ^ 2) / 2
noncomputable def ex2 (a : ι → X → ℝ) (d : ι → ℝ) (t : ℝ) (x : X) : ℝ := ∑ i, a i x * d i ^ 2 / (1 + t * d i) ^ 3

/-- A size for `d`, above 1. -/
noncomputable def big (d : ι → ℝ) : ℝ := 1 + ∑ i, |d i|

lemma big_one (d : ι → ℝ) : 1 ≤ big d := le_add_of_nonneg_right (Finset.sum_nonneg fun i _ => abs_nonneg _)

lemma le_big (d : ι → ℝ) (i : ι) : |d i| ≤ big d :=
  (Finset.single_le_sum (f := fun i => |d i|) (fun i _ => abs_nonneg _) (Finset.mem_univ i)).trans
    (le_add_of_nonneg_left zero_le_one)

lemma mid (d : ι → ℝ) {t : ℝ} (ht : |t| < 1 / (2 * big d)) (i : ι) : 1 / 2 ≤ 1 + t * d i ∧ 1 + t * d i ≤ 3 / 2 := by
  have b := big_one d
  have : |t * d i| ≤ 1 / 2 := by
    rw [abs_mul]
    calc |t| * |d i| ≤ 1 / (2 * big d) * big d := mul_le_mul ht.le (le_big d i) (abs_nonneg _) (by positivity)
      _ = 1 / 2 := by field_simp
  obtain ⟨h1, h2⟩ := abs_le.mp this
  constructor <;> linarith

variable {a : ι → X → ℝ} (a0 : ∀ i x, 0 ≤ a i x) {d : ι → ℝ}

omit [MeasurableSpace X] in
lemma ex_slopes {t : ℝ} (ht : |t| < 1 / (2 * big d)) (x : X) :
    HasDerivAt (fun t => ex0 a d t x) (ex1 a d t x) t ∧ HasDerivAt (fun t => ex1 a d t x) (ex2 a d t x) t := by
  have l : ∀ i, HasDerivAt (fun t => 1 + t * d i) (d i) t := fun i => by
    simpa using ((hasDerivAt_id t).mul_const (d i)).const_add 1
  have n : ∀ i, 1 + t * d i ≠ 0 := fun i => by linarith [(mid d ht i).1]
  constructor
  · refine HasDerivAt.fun_sum fun i _ => ?_
    exact (((hasDerivAt_const t (a i x)).fun_div (l i) (n i)).div_const 2).congr_deriv (by ring)
  · refine HasDerivAt.fun_sum fun i _ => ?_
    have := (((hasDerivAt_const t (a i x * d i)).fun_div ((l i).fun_pow 2) (pow_ne_zero 2 (n i))).fun_neg).div_const 2
    refine this.congr_deriv ?_
    have := n i
    push_cast; field_simp; ring

include a0

omit [MeasurableSpace X] in
lemma ex_bounds {t : ℝ} (ht : |t| < 1 / (2 * big d)) (x : X) : (∑ i, a i x) / 3 ≤ ex0 a d t x ∧
    |ex1 a d t x| ≤ 2 * big d * ∑ i, a i x ∧ |ex2 a d t x| ≤ 8 * big d ^ 2 * ∑ i, a i x := by
  have b := big_one d
  refine ⟨?_, ?_, ?_⟩
  · rw [Finset.sum_div]
    refine Finset.sum_le_sum fun i _ => ?_
    obtain ⟨h1, h2⟩ := mid d ht i
    rw [div_div, div_le_div_iff₀ (by norm_num) (by linarith)]
    nlinarith [a0 i x]
  · rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    obtain ⟨h1, h2⟩ := mid d ht i
    have q : (1 / 2 : ℝ) ^ 2 ≤ (1 + t * d i) ^ 2 := pow_le_pow_left₀ (by norm_num) h1 2
    have q0 : 0 < (1 + t * d i) ^ 2 := by linarith
    rw [abs_div, abs_neg, abs_div, abs_mul, abs_of_nonneg (a0 i x), abs_of_pos q0, abs_of_pos (two_pos (α := ℝ)), div_div,
      div_le_iff₀ (by positivity)]
    have k := mul_le_mul_of_nonneg_left (le_big d i) (a0 i x)
    have ab : 0 ≤ a i x * big d := mul_nonneg (a0 i x) (by linarith)
    nlinarith
  · rw [Finset.mul_sum]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i _ => ?_)
    obtain ⟨h1, h2⟩ := mid d ht i
    have q : (1 / 2 : ℝ) ^ 3 ≤ (1 + t * d i) ^ 3 := pow_le_pow_left₀ (by norm_num) h1 3
    have q0 : 0 < (1 + t * d i) ^ 3 := by linarith
    have s : d i ^ 2 ≤ big d ^ 2 := by rw [← sq_abs (d i)]; exact pow_le_pow_left₀ (abs_nonneg _) (le_big d i) 2
    rw [abs_div, abs_mul, abs_of_nonneg (a0 i x), abs_of_nonneg (sq_nonneg (d i)), abs_of_pos q0, div_le_iff₀ q0]
    have k := mul_le_mul_of_nonneg_left s (a0 i x)
    have ab : 0 ≤ a i x * big d ^ 2 := mul_nonneg (a0 i x) (by positivity)
    nlinarith

/-- Both derivatives may be taken under the integral. -/
theorem twice_under (am : ∀ i, Measurable (a i)) (int : Integrable (fun x => Real.exp (-((∑ i, a i x) / 6))) μ) :
    ∃ p : ℝ → ℝ, ∃ q, (∀ t ∈ Metric.ball (0 : ℝ) (1 / (2 * big d)),
      HasDerivAt (fun t => ∫ x, Real.exp (-ex0 a d t x) ∂μ) (p t) t) ∧ HasDerivAt p q 0 := by
  have b := big_one d
  have r0 : 0 < 1 / (2 * big d) := by positivity
  set A : X → ℝ := fun x => ∑ i, a i x
  have A0 : ∀ x, 0 ≤ A x := fun x => Finset.sum_nonneg fun i _ => a0 i x
  have near : ∀ {t : ℝ}, t ∈ Metric.ball (0 : ℝ) (1 / (2 * big d)) → |t| < 1 / (2 * big d) := fun h => by
    simpa using h
  have m0 : ∀ t, Measurable (ex0 a d t) := fun t => Finset.measurable_fun_sum _ fun i _ => ((am i).div_const _).div_const _
  have m1 : ∀ t, Measurable (ex1 a d t) := fun t => Finset.measurable_fun_sum _ fun i _ =>
    ((((am i).mul_const _).div_const _).neg).div_const _
  have m2 : ∀ t, Measurable (ex2 a d t) := fun t => Finset.measurable_fun_sum _ fun i _ => ((am i).mul_const _).div_const _
  -- powers of `A` go into the exponential
  have p1 : ∀ x, A x * Real.exp (-(A x / 3)) ≤ 6 * Real.exp (-(A x / 6)) := fun x => by
    have h := Real.add_one_le_exp (A x / 6)
    have e : Real.exp (-(A x / 3)) = Real.exp (-(A x / 6)) * Real.exp (-(A x / 6)) := by rw [← Real.exp_add]; ring_nf
    have k : Real.exp (A x / 6) * Real.exp (-(A x / 6)) = 1 := by rw [← Real.exp_add]; norm_num
    have q := Real.exp_pos (-(A x / 6))
    have := mul_le_mul_of_nonneg_right (show A x ≤ 6 * Real.exp (A x / 6) by linarith) (mul_pos q q).le
    rw [e]
    calc _ ≤ 6 * Real.exp (A x / 6) * (Real.exp (-(A x / 6)) * Real.exp (-(A x / 6))) := this
      _ = 6 * (Real.exp (A x / 6) * Real.exp (-(A x / 6))) * Real.exp (-(A x / 6)) := by ring
      _ = _ := by rw [k, mul_one]
  have p2 : ∀ x, A x ^ 2 * Real.exp (-(A x / 3)) ≤ 144 * Real.exp (-(A x / 6)) := fun x => by
    have h := Real.add_one_le_exp (A x / 12)
    have s : A x ^ 2 ≤ (12 * Real.exp (A x / 12)) ^ 2 := pow_le_pow_left₀ (A0 x) (by linarith) 2
    have e : (Real.exp (A x / 12)) ^ 2 * Real.exp (-(A x / 3)) = Real.exp (-(A x / 6)) := by
      rw [← Real.exp_natCast_mul, ← Real.exp_add]; push_cast; ring_nf
    have := mul_le_mul_of_nonneg_right s (Real.exp_pos (-(A x / 3))).le
    calc _ ≤ (12 * Real.exp (A x / 12)) ^ 2 * Real.exp (-(A x / 3)) := this
      _ = 144 * (Real.exp (A x / 12) ^ 2 * Real.exp (-(A x / 3))) := by ring
      _ = _ := by rw [e]
  have down : ∀ {t : ℝ}, |t| < 1 / (2 * big d) → ∀ x, Real.exp (-ex0 a d t x) ≤ Real.exp (-(A x / 3)) := fun ht x =>
    Real.exp_le_exp.mpr (neg_le_neg (ex_bounds a0 ht x).1)
  have b1 : ∀ {t : ℝ}, |t| < 1 / (2 * big d) → ∀ x, ‖Real.exp (-ex0 a d t x) * -ex1 a d t x‖
      ≤ 12 * big d * Real.exp (-(A x / 6)) := fun ht x => by
    rw [norm_mul, Real.norm_of_nonneg (Real.exp_pos _).le, norm_neg, Real.norm_eq_abs]
    have k := mul_le_mul (down ht x) (ex_bounds a0 ht x).2.1 (abs_nonneg _) (Real.exp_pos _).le
    have := mul_le_mul_of_nonneg_left (p1 x) (show 0 ≤ 2 * big d by linarith)
    refine k.trans ?_
    calc Real.exp (-(A x / 3)) * (2 * big d * A x) = 2 * big d * (A x * Real.exp (-(A x / 3))) := by ring
      _ ≤ _ := this.trans (by linarith)
  have b2 : ∀ {t : ℝ}, |t| < 1 / (2 * big d) → ∀ x,
      ‖Real.exp (-ex0 a d t x) * -ex1 a d t x * -ex1 a d t x + Real.exp (-ex0 a d t x) * -ex2 a d t x‖
        ≤ 624 * big d ^ 2 * Real.exp (-(A x / 6)) := fun {t} ht x => by
    obtain ⟨-, h1, h2⟩ := ex_bounds a0 ht x
    have k : ‖Real.exp (-ex0 a d t x) * -ex1 a d t x * -ex1 a d t x + Real.exp (-ex0 a d t x) * -ex2 a d t x‖
        ≤ Real.exp (-(A x / 3)) * ((2 * big d * A x) ^ 2 + 8 * big d ^ 2 * A x) := by
      rw [show Real.exp (-ex0 a d t x) * -ex1 a d t x * -ex1 a d t x + Real.exp (-ex0 a d t x) * -ex2 a d t x
        = Real.exp (-ex0 a d t x) * (ex1 a d t x ^ 2 + -ex2 a d t x) by ring, norm_mul,
        Real.norm_of_nonneg (Real.exp_pos _).le]
      refine mul_le_mul (down ht x) ((norm_add_le _ _).trans (add_le_add ?_ ?_)) (norm_nonneg _) (Real.exp_pos _).le
      · rw [Real.norm_eq_abs, abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) h1 2
      · rw [norm_neg, Real.norm_eq_abs]; exact h2
    refine k.trans ?_
    have s1 := mul_le_mul_of_nonneg_left (p1 x) (show 0 ≤ 8 * big d ^ 2 by positivity)
    have s2 := mul_le_mul_of_nonneg_left (p2 x) (show 0 ≤ 4 * big d ^ 2 by positivity)
    calc Real.exp (-(A x / 3)) * ((2 * big d * A x) ^ 2 + 8 * big d ^ 2 * A x)
        = 4 * big d ^ 2 * (A x ^ 2 * Real.exp (-(A x / 3))) + 8 * big d ^ 2 * (A x * Real.exp (-(A x / 3))) := by ring
      _ ≤ 4 * big d ^ 2 * (144 * Real.exp (-(A x / 6))) + 8 * big d ^ 2 * (6 * Real.exp (-(A x / 6))) := add_le_add s2 s1
      _ = _ := by ring
  have d0 : ∀ {t : ℝ}, |t| < 1 / (2 * big d) → ∀ x,
      HasDerivAt (fun t => Real.exp (-ex0 a d t x)) (Real.exp (-ex0 a d t x) * -ex1 a d t x) t := fun ht x =>
    ((ex_slopes ht x).1.fun_neg).exp
  have mF0 : ∀ t, AEStronglyMeasurable (fun x => Real.exp (-ex0 a d t x)) μ := fun t => (m0 t).neg.exp.aestronglyMeasurable
  have mF1 : ∀ t, AEStronglyMeasurable (fun x => Real.exp (-ex0 a d t x) * -ex1 a d t x) μ := fun t =>
    ((m0 t).neg.exp.mul (m1 t).neg).aestronglyMeasurable
  have i0 : ∀ {t : ℝ}, |t| < 1 / (2 * big d) → Integrable (fun x => Real.exp (-ex0 a d t x)) μ := fun ht =>
    int.mono' (mF0 _) (Eventually.of_forall fun x => by
      rw [Real.norm_of_nonneg (Real.exp_pos _).le]
      exact (down ht x).trans (Real.exp_le_exp.mpr (by linarith [A0 x])))
  refine ⟨fun t => ∫ x, Real.exp (-ex0 a d t x) * -ex1 a d t x ∂μ, ∫ x, (Real.exp (-ex0 a d 0 x) * -ex1 a d 0 x * -ex1 a d 0 x
    + Real.exp (-ex0 a d 0 x) * -ex2 a d 0 x) ∂μ, fun t ht => ?_, ?_⟩
  · exact (hasDerivAt_integral_of_dominated_loc_of_deriv_le (Metric.isOpen_ball.mem_nhds ht)
      (F := fun t x => Real.exp (-ex0 a d t x)) (F' := fun t x => Real.exp (-ex0 a d t x) * -ex1 a d t x)
      (bound := fun x => 12 * big d * Real.exp (-(A x / 6))) (Eventually.of_forall mF0) (i0 (near ht)) (mF1 t)
      (Eventually.of_forall fun x s hs => b1 (near hs) x) (int.const_mul _)
      (Eventually.of_forall fun x s hs => d0 (near hs) x)).2
  · have z : |(0 : ℝ)| < 1 / (2 * big d) := by rw [abs_zero]; exact r0
    exact (hasDerivAt_integral_of_dominated_loc_of_deriv_le (Metric.ball_mem_nhds (0 : ℝ) r0)
      (F := fun t x => Real.exp (-ex0 a d t x) * -ex1 a d t x)
      (F' := fun t x => Real.exp (-ex0 a d t x) * -ex1 a d t x * -ex1 a d t x + Real.exp (-ex0 a d t x) * -ex2 a d t x)
      (bound := fun x => 624 * big d ^ 2 * Real.exp (-(A x / 6))) (Eventually.of_forall mF1)
      ((int.const_mul _).mono' (mF1 0) (Eventually.of_forall (b1 z)))
      (((m0 0).neg.exp.mul (m1 0).neg).mul (m1 0).neg |>.add ((m0 0).neg.exp.mul (m2 0).neg)).aestronglyMeasurable
      (Eventually.of_forall fun x s hs => b2 (near hs) x) (int.const_mul _)
      (Eventually.of_forall fun x s hs => (d0 (near hs) x).fun_mul (ex_slopes (near hs) x).2.fun_neg)).2

end Under

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **Lemma 9** of copulas.rst, with nothing supposed: along `R + t E` the log of the likelihood of a row has two
derivatives at `R`, and the second is at most `tr M² / 2`. -/
theorem nine_full (r : Row ι) {R E : Matrix ι ι ℝ} (hR : R.PosDef) (hE : E.IsHermitian) : ∃ p : ℝ → ℝ, ∃ q,
    (∀ᶠ t in 𝓝 (0 : ℝ), HasDerivAt (fun t => Real.log (r.like (R + t • E))) (p t) t) ∧ HasDerivAt p q 0 ∧
      q ≤ (R⁻¹ * E * (R⁻¹ * E)).trace / 2 := by
  obtain ⟨B, d, hB, eR, eE⟩ := together hR hE
  obtain ⟨f, e, e0, hf, hf2⟩ := log_det_bend hR hE
  -- the form along the line
  have line : ∀ t : ℝ, R + t • E = B * diagonal (fun i => 1 + t * d i) * Bᵀ := fun t => by
    have h1 : diagonal (fun i => 1 + t * d i) = (1 : Matrix ι ι ℝ) + t • diagonal d := by
      rw [← diagonal_one, ← diagonal_smul, diagonal_add]; congr 1
    rw [h1, Matrix.mul_add, Matrix.add_mul, Matrix.mul_one, Matrix.mul_smul, Matrix.smul_mul, ← eR, ← eE]
  let w : ι → (Fin r.n → ℝ) → ℝ := fun i y => (B⁻¹ *ᵥ r.scores y) i ^ 2
  have fm : ∀ t : ℝ, (∀ i, 1 + t * d i ≠ 0) → ∀ y, form (R + t • E) (r.scores y) / 2 = ex0 w d t y := by
    intro t ht y
    have uT : IsUnit Bᵀ.det := by rwa [det_transpose]
    have inv : (R + t • E)⁻¹ = (B⁻¹)ᵀ * diagonal (fun i => (1 + t * d i)⁻¹) * B⁻¹ := by
      rw [line, Matrix.mul_inv_rev, Matrix.mul_inv_rev, ← transpose_nonsing_inv, Matrix.mul_assoc]
      congr 2
      refine Matrix.inv_eq_right_inv ?_
      rw [diagonal_mul_diagonal, ← diagonal_one]; congr 1; funext i; exact mul_inv_cancel₀ (ht i)
    rw [form, inv, ex0, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose, dotProduct, Finset.sum_div]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [mulVec_diagonal]; simp only [w]; ring
  have wm : ∀ i, Measurable (w i) := fun i => by
    have c : Continuous fun y => (B⁻¹ *ᵥ r.scores y) i := by
      have := (Continuous.matrix_mulVec continuous_const (scores_cont r) : Continuous fun y => B⁻¹ *ᵥ r.scores y)
      exact (continuous_apply i).comp this
    exact (c.pow 2).measurable
  have int : Integrable (fun y => Real.exp (-((∑ i, w i y) / 6))) (volume.restrict r.box) := by
    have h3 : ((3 : ℝ) • R).PosDef := hR.smul (by norm_num)
    refine ((whole_integrable r h3).congr (Eventually.of_forall fun y => ?_)).integrableOn
    have s := fm 0 (fun i => by simp) y
    have i3 : ((3 : ℝ) • R)⁻¹ = (3 : ℝ)⁻¹ • R⁻¹ := by
      refine Matrix.inv_eq_right_inv ?_
      rw [Matrix.smul_mul, Matrix.mul_smul, smul_smul, mul_nonsing_inv _ hR.det_pos.ne'.isUnit]; norm_num
    have s' : form ((3 : ℝ) • R) (r.scores y) = form R (r.scores y) / 3 := by
      rw [form, i3, smul_mulVec, dotProduct_smul, form, smul_eq_mul]; ring
    have s'' : ∑ i, w i y = form R (r.scores y) := by
      simp only [ex0, zero_smul, add_zero, zero_mul, div_one, ← Finset.sum_div] at s; linarith
    simp only [s', s'']; congr 1; ring
  obtain ⟨P, Q, h1, h2⟩ := twice_under (μ := volume.restrict r.box) (a := w) (fun i y => sq_nonneg _) (d := d) wm int
  set M : ℝ → ℝ := fun t => ∫ y, Real.exp (-ex0 w d t y) ∂(volume.restrict r.box) with hM
  have ρ0 : 0 < min e (1 / (2 * big d)) := lt_min e0 (by have := big_one d; positivity)
  have ev : ∀ᶠ t in 𝓝 (0 : ℝ), |t| < min e (1 / (2 * big d)) := by
    filter_upwards [Metric.ball_mem_nhds (0 : ℝ) ρ0] with t ht using by simpa using ht
  have mass : ∀ t : ℝ, |t| < min e (1 / (2 * big d)) → r.mass (R + t • E) = M t := fun t ht => by
    rw [Row.mass, hM]
    refine integral_congr_ae (Eventually.of_forall fun y => ?_)
    simp only [fm t (fun i => by linarith [(mid d (ht.trans_le (min_le_right _ _)) i).1]) y]
  have pd : ∀ t : ℝ, |t| < min e (1 / (2 * big d)) → t ∈ Ioo (-e) e := fun t ht =>
    abs_lt.mp (ht.trans_le (min_le_left _ _))
  have M0 : ∀ t : ℝ, |t| < min e (1 / (2 * big d)) → M t ≠ 0 := fun t ht => by
    rw [← mass t ht]; exact (mass_pos r (hf t (pd t ht)).1).ne'
  have z : |(0 : ℝ)| < min e (1 / (2 * big d)) := by rw [abs_zero]; exact ρ0
  have loc : ∀ t : ℝ, |t| < min e (1 / (2 * big d)) →
      HasDerivAt (fun t => Real.log (r.like (R + t • E))) (P t / M t - f t) t := fun t ht => by
    have a := (h1 t (by simpa using ht.trans_le (min_le_right _ _))).log (M0 t ht)
    have b := (a.fun_sub (hf t (pd t ht)).2).add_const r.rest
    refine b.congr_of_eventuallyEq ?_
    have o : ∀ᶠ s in 𝓝 t, |s| < min e (1 / (2 * big d)) := (continuous_abs.tendsto t).eventually_lt_const ht
    filter_upwards [o] with s hs
    rw [log_like r (hf s (pd s hs)).1, mass s hs]
  have near0 : ∀ᶠ t in 𝓝 (0 : ℝ), HasDerivAt (fun t => Real.log (r.like (R + t • E))) (P t / M t - f t) t := by
    filter_upwards [ev] with t ht using loc t ht
  have dM := h1 0 (Metric.mem_ball_self (by have := big_one d; positivity))
  have d2 := (h2.fun_div dM (M0 0 z)).fun_sub hf2
  exact ⟨_, _, near0, d2, nine_page r hR hE near0 d2⟩

end Surpyval.CopulasCensored

#print axioms Surpyval.CopulasCensored.nine_full
