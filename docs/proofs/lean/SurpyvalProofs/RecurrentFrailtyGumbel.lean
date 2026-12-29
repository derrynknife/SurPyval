import SurpyvalProofs.FrailtyDefinitions

/-!
# A log-normal frailty seen from the ends

For Theorems 21 to 24 of `recurrent_frailty.rst`. With the log of the integrated intensity `b t` and the
standard deviation `ρ b` of the log of the frailty, what a cluster with one event or none adds is a mean, over
the law `gum` of the log of an exponential variable, of the Normal density or chance (`avg`). With `q = 1 / b` at
0 it is the Normal density or chance itself.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions

namespace Surpyval.RecurrentFrailtyGumbel

/-! ## The two laws -/

/-- The density of the log of an exponential variable of mean 1. -/
noncomputable def gum (x : ℝ) : ℝ := exp (x - exp x)

/-- The Normal density. -/
noncomputable def nor (y : ℝ) : ℝ := (√(2 * π))⁻¹ * exp (-(y ^ 2 / 2))

/-- The Normal chance to be below `y`. -/
noncomputable def cum (y : ℝ) : ℝ := ∫ z in Iic y, nor z

lemma gum_pos (x : ℝ) : 0 < gum x := exp_pos _

lemma nor_pos (x : ℝ) : 0 < nor x := by unfold nor; positivity

lemma gum_continuous : Continuous gum := by unfold gum; fun_prop

lemma nor_continuous : Continuous nor := by unfold nor; fun_prop

lemma gum_le (x : ℝ) : gum x ≤ exp (-|x|) := by
  refine exp_le_exp.2 ?_
  rcases le_total 0 x with h | h
  · rw [abs_of_nonneg h]
    have := quadratic_le_exp_of_nonneg h
    nlinarith [sq_nonneg (x - 1)]
  · rw [abs_of_nonpos h]; linarith [exp_pos x]

lemma sqrt_two_pi : 2 ≤ √(2 * π) := by
  exact Real.le_sqrt_of_sq_le (by nlinarith [pi_gt_three])

lemma nor_le (y : ℝ) : nor y ≤ exp (-|y|) := by
  have h1 : exp (-(y ^ 2 / 2)) ≤ exp (1 / 2) * exp (-|y|) := by
    rw [← exp_add, exp_le_exp, ← sq_abs y]; nlinarith [sq_nonneg (|y| - 1)]
  have h2 : exp (1 / 2 : ℝ) ≤ 2 := by
    have h3 : exp (1 / 2 : ℝ) * exp (1 / 2) = exp 1 := by rw [← exp_add]; norm_num
    nlinarith [exp_one_lt_d9, exp_pos (1 / 2 : ℝ)]
  have h4 := sqrt_two_pi
  unfold nor
  rw [inv_mul_le_iff₀ (by linarith)]
  calc _ ≤ exp (1 / 2) * exp (-|y|) := h1
    _ ≤ _ := by gcongr; linarith

lemma exp_abs_integrable {c : ℝ} (hc : 0 < c) : Integrable fun x : ℝ => exp (-(c * |x|)) := by
  rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
  refine IntegrableOn.union ?_ ?_
  · refine (integrableOn_exp_mul_Iic hc 0).congr_fun (fun x hx => ?_) measurableSet_Iic
    show exp (c * x) = exp (-(c * |x|))
    rw [abs_of_nonpos (mem_Iic.1 hx)]; ring_nf
  · refine (integrableOn_exp_mul_Ioi (show -c < 0 by linarith) 0).congr_fun (fun x hx => ?_) measurableSet_Ioi
    show exp (-c * x) = exp (-(c * |x|))
    rw [abs_of_pos (mem_Ioi.1 hx)]; ring_nf

lemma exp_abs_half : ∫ x : ℝ, exp (-(1 / 2 * |x|)) = 4 := by
  rw [integral_comp_abs (f := fun y => exp (-(1 / 2 * y)))]
  have h := integral_exp_mul_Ioi (show -(1 / 2 : ℝ) < 0 by norm_num) 0
  have e : ∀ x : ℝ, exp (-(1 / 2 * x)) = exp (-(1 / 2) * x) := fun x => by ring_nf
  simp only [e, h]
  norm_num

lemma gum_integrable : Integrable gum :=
  (exp_abs_integrable one_pos).mono' gum_continuous.aestronglyMeasurable (ae_of_all _ fun x => by
    rw [Real.norm_of_nonneg (gum_pos x).le]; simpa using gum_le x)

lemma nor_integrable : Integrable nor :=
  (exp_abs_integrable one_pos).mono' nor_continuous.aestronglyMeasurable (ae_of_all _ fun x => by
    rw [Real.norm_of_nonneg (nor_pos x).le]; simpa using nor_le x)

lemma gum_tail (y : ℝ) : ∫ x in Ioi y, gum x = exp (-exp y) := by
  have hd : ∀ x ∈ Ici y, HasDerivAt (fun x => -exp (-exp x)) (gum x) x := fun x _ => by
    have h1 : HasDerivAt (fun x => -exp x) (-exp x) x := (hasDerivAt_exp x).neg
    have h2 : HasDerivAt (fun x => exp (-exp x)) (exp (-exp x) * -exp x) x := h1.exp
    have h3 : HasDerivAt (fun x => -exp (-exp x)) (-(exp (-exp x) * -exp x)) x := h2.neg
    refine h3.congr_deriv ?_
    rw [gum, sub_eq_add_neg, exp_add]; ring
  have hl : Tendsto (fun x => -exp (-exp x)) atTop (𝓝 (-0)) :=
    (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).neg
  rw [integral_Ioi_of_hasDerivAt_of_tendsto' hd gum_integrable.integrableOn hl]
  ring

lemma gum_mass : ∫ x, gum x = 1 := by
  have h1 : Tendsto (fun n : ℕ => ∫ x in Ioi (-(n : ℝ)), gum x) atTop (𝓝 (∫ x, gum x)) := by
    have := (aecover_Ioi (μ := volume) (l := atTop) (a := fun n : ℕ => -(n : ℝ))
      (tendsto_neg_atTop_atBot.comp tendsto_natCast_atTop_atTop)).integral_tendsto_of_countably_generated gum_integrable
    exact this
  have h2 : Tendsto (fun n : ℕ => exp (-exp (-(n : ℝ)))) atTop (𝓝 1) := by
    have h3 : Tendsto (fun n : ℕ => exp (-(n : ℝ))) atTop (𝓝 0) :=
      tendsto_exp_neg_atTop_nhds_zero.comp tendsto_natCast_atTop_atTop
    have h4 : Tendsto (fun n : ℕ => exp (-exp (-(n : ℝ)))) atTop (𝓝 (exp (-0))) := h3.neg.rexp
    simpa using h4
  simp only [gum_tail] at h1
  exact tendsto_nhds_unique h1 h2

lemma nor_eq (y : ℝ) : nor y = gaussianPDFReal 0 1 y := by
  simp only [nor, gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero, neg_div]

lemma nor_mass : ∫ x, nor x = 1 := by
  simp only [nor_eq]; exact integral_gaussianPDFReal_eq_one 0 one_ne_zero

/-- A mean over the standard Normal law. -/
lemma normal_mean (f : ℝ → ℝ) : ∫ z, f z ∂(gaussianReal 0 1) = ∫ z, nor z * f z := by
  rw [integral_gaussianReal_eq_integral_smul one_ne_zero]
  simp only [nor_eq, smul_eq_mul]

lemma cum_pos (y : ℝ) : 0 < cum y := by
  have : 0 < volume (Iic y) := by simp
  exact setIntegral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun x => (nor_pos x).le) nor_integrable.integrableOn
    |>.2 (by rw [show Function.support nor = univ from Set.eq_univ_of_forall fun x => (nor_pos x).ne', univ_inter]; exact this)

lemma cum_mono {a b : ℝ} (h : a ≤ b) : cum a ≤ cum b :=
  setIntegral_mono_set nor_integrable.integrableOn (ae_of_all _ fun x => (nor_pos x).le) (ae_of_all _ (Iic_subset_Iic.2 h))

lemma cum_le_one (y : ℝ) : cum y ≤ 1 := by
  rw [← nor_mass]; exact setIntegral_le_integral nor_integrable (ae_of_all _ fun x => (nor_pos x).le)

/-- `cum y` falls at least as `exp y` to the left. -/
lemma cum_le (y : ℝ) : cum y ≤ exp (-max (-y) 0) := by
  rcases le_total 0 y with h | h
  · rw [max_eq_right (by linarith), neg_zero, exp_zero]; exact cum_le_one y
  · rw [max_eq_left (by linarith), neg_neg]
    calc cum y ≤ ∫ z in Iic y, exp z := by
          refine setIntegral_mono_on nor_integrable.integrableOn (integrableOn_exp_Iic y) measurableSet_Iic fun z hz => ?_
          have hz : z ≤ 0 := (mem_Iic.1 hz).trans h
          have := nor_le z
          rwa [abs_of_nonpos hz, neg_neg] at this
      _ = exp y := integral_exp_Iic y

/-! ## Both change no faster than their argument -/

lemma nor_lip (a b : ℝ) : |nor a - nor b| ≤ |a - b| := by
  have hd : ∀ y, HasDerivAt nor (-(y * nor y)) y := fun y => by
    have h1 : HasDerivAt (fun y : ℝ => -(y ^ 2 / 2)) (-(((2 : ℕ) : ℝ) * y ^ (2 - 1) / 2)) y :=
      ((hasDerivAt_pow 2 y).div_const 2).neg
    refine HasDerivAt.congr_deriv (f := nor) (h1.exp.const_mul (√(2 * π))⁻¹) ?_
    unfold nor; push_cast; ring
  have hb : ∀ y, ‖-(y * nor y)‖ ≤ 1 := fun y => by
    rw [norm_neg, norm_mul, Real.norm_eq_abs, Real.norm_of_nonneg (nor_pos y).le]
    have h1 := nor_le y
    have h2 := add_one_le_exp |y|
    have h3 : exp |y| * exp (-|y|) = 1 := by rw [← exp_add]; simp
    have h4 := exp_pos (-|y|)
    calc |y| * nor y ≤ |y| * exp (-|y|) := by gcongr
      _ ≤ 1 := by nlinarith
  have := convex_univ.norm_image_sub_le_of_norm_hasDerivWithin_le (f := nor) (C := 1)
    (fun y _ => (hd y).hasDerivWithinAt) (fun y _ => hb y) (mem_univ b) (mem_univ a)
  simpa [Real.norm_eq_abs] using this

lemma cum_lip (a b : ℝ) : |cum a - cum b| ≤ |a - b| := by
  have key : ∀ a b, a ≤ b → cum b - cum a ≤ b - a := fun a b h => by
    have h1 : cum b - cum a = ∫ z in Ioc a b, nor z := by
      have hd : Ioc a b = Iic b \ Iic a := by ext v; simp [and_comm]
      rw [hd, setIntegral_sdiff measurableSet_Iic nor_integrable.integrableOn (Iic_subset_Iic.2 h)]; rfl
    rw [h1]
    calc _ ≤ ∫ _z in Ioc a b, (1 : ℝ) := by
          refine setIntegral_mono_on nor_integrable.integrableOn (by simp) measurableSet_Ioc fun z _ => ?_
          exact (nor_le z).trans (exp_le_one_iff.2 (by simp))
      _ = b - a := by simp [h]
  rcases le_total a b with h | h
  · rw [abs_sub_comm, abs_of_nonneg (sub_nonneg.2 (cum_mono h)), abs_sub_comm, abs_of_nonneg (sub_nonneg.2 h)]
    exact key a b h
  · rw [abs_of_nonneg (sub_nonneg.2 (cum_mono h)), abs_of_nonneg (sub_nonneg.2 h)]
    exact key b a h

lemma cum_continuous : Continuous cum := by
  rw [Metric.continuous_iff]
  intro b ε hε
  exact ⟨ε, hε, fun a ha => by rw [dist_eq] at ha ⊢; exact (cum_lip a b).trans_lt ha⟩

/-! ## The mean over the exponential variable -/

/-- The mean of `h ((q x - t) / ρ)`, with `x` the log of an exponential variable. -/
noncomputable def avg (h : ℝ → ℝ) (q ρ t : ℝ) : ℝ := ∫ x, gum x * h ((q * x - t) / ρ)

section avg
variable {h : ℝ → ℝ}

lemma avg_integrable (hc : Continuous h) (h0 : ∀ y, 0 < h y) (h1 : ∀ y, h y ≤ 1) (q ρ t : ℝ) :
    Integrable fun x => gum x * h ((q * x - t) / ρ) := by
  refine gum_integrable.mono' (gum_continuous.mul (hc.comp (by fun_prop))).aestronglyMeasurable (ae_of_all _ fun x => ?_)
  rw [Real.norm_of_nonneg (mul_pos (gum_pos x) (h0 _)).le]
  exact mul_le_of_le_one_right (gum_pos x).le (h1 _)

lemma nor_le_one (y : ℝ) : nor y ≤ 1 := (nor_le y).trans (exp_le_one_iff.2 (by simp))

lemma avg_pos (hc : Continuous h) (h0 : ∀ y, 0 < h y) (h1 : ∀ y, h y ≤ 1) (q ρ t : ℝ) : 0 < avg h q ρ t := by
  refine (integral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun x => (mul_pos (gum_pos x) (h0 _)).le)
    (avg_integrable hc h0 h1 q ρ t)).2 ?_
  rw [show Function.support (fun x => gum x * h ((q * x - t) / ρ)) = univ from
    Set.eq_univ_of_forall fun x => (mul_pos (gum_pos x) (h0 _)).ne']
  simp

lemma avg_zero (h : ℝ → ℝ) (ρ t : ℝ) : avg h 0 ρ t = h (-t / ρ) := by
  simp only [avg, zero_mul, zero_sub]
  rw [integral_mul_const, gum_mass, one_mul]

lemma gum_abs : Integrable (fun x => gum x * |x|) ∧ ∫ x, gum x * |x| ≤ 4 := by
  have h1 : ∀ x, gum x * |x| ≤ exp (-(1 / 2 * |x|)) := fun x => by
    have h2 := gum_le x
    have h3 : |x| ≤ exp (1 / 2 * |x|) := by
      have := quadratic_le_exp_of_nonneg (show 0 ≤ 1 / 2 * |x| by positivity)
      nlinarith [sq_nonneg (|x| - 2)]
    calc _ ≤ exp (-|x|) * exp (1 / 2 * |x|) := by gcongr
      _ = _ := by rw [← exp_add]; ring_nf
  have i1 : Integrable fun x => gum x * |x| :=
    (exp_abs_integrable (by norm_num : (0 : ℝ) < 1 / 2)).mono' (by have := gum_continuous; fun_prop) (ae_of_all _ fun x => by
      rw [Real.norm_of_nonneg (mul_nonneg (gum_pos x).le (abs_nonneg x))]; exact h1 x)
  refine ⟨i1, (integral_mono i1 (exp_abs_integrable (by norm_num)) h1).trans exp_abs_half.le⟩

/-- Next to `q = 0` the mean is next to the Normal value. -/
lemma avg_near (hc : Continuous h) (h0 : ∀ y, 0 < h y) (h1 : ∀ y, h y ≤ 1) (hl : ∀ a b, |h a - h b| ≤ |a - b|)
    {q ρ : ℝ} (hq : 0 ≤ q) (hρ : 0 < ρ) (t s : ℝ) : |avg h q ρ t - h (-s / ρ)| ≤ (4 * q + |t - s|) / ρ := by
  obtain ⟨i1, i2⟩ := gum_abs
  have e : avg h q ρ t - h (-s / ρ) = ∫ x, gum x * (h ((q * x - t) / ρ) - h (-s / ρ)) := by
    simp only [mul_sub]
    rw [integral_sub (avg_integrable hc h0 h1 q ρ t) (gum_integrable.mul_const _), integral_mul_const, gum_mass, one_mul]
    rfl
  have i3 : Integrable fun x => gum x * (h ((q * x - t) / ρ) - h (-s / ρ)) := by
    simp only [mul_sub]; exact (avg_integrable hc h0 h1 q ρ t).sub (gum_integrable.mul_const _)
  rw [e]
  calc _ ≤ ∫ x, |gum x * (h ((q * x - t) / ρ) - h (-s / ρ))| := abs_integral_le_integral_abs
    _ ≤ ∫ x, (q / ρ * (gum x * |x|) + |t - s| / ρ * gum x) := by
        refine integral_mono i3.abs ((i1.const_mul _).add (gum_integrable.const_mul _)) fun x => ?_
        show |gum x * _| ≤ _
        rw [abs_mul, abs_of_pos (gum_pos x)]
        have h2 : |h ((q * x - t) / ρ) - h (-s / ρ)| ≤ q / ρ * |x| + |t - s| / ρ := by
          refine (hl _ _).trans ?_
          rw [← sub_div, abs_div, abs_of_pos hρ, show q * x - t - -s = q * x - (t - s) by ring,
            div_mul_eq_mul_div, ← add_div]
          gcongr
          have := abs_sub (q * x) (t - s)
          rwa [abs_mul, abs_of_nonneg hq] at this
        calc _ ≤ gum x * (q / ρ * |x| + |t - s| / ρ) := mul_le_mul_of_nonneg_left h2 (gum_pos x).le
          _ = _ := by ring
    _ = q / ρ * (∫ x, gum x * |x|) + |t - s| / ρ * 1 := by
        rw [integral_add (i1.const_mul _) (gum_integrable.const_mul _), integral_const_mul, integral_const_mul, gum_mass]
    _ ≤ q / ρ * 4 + |t - s| / ρ * 1 := by gcongr
    _ = _ := by ring

end avg

/-! ## The tails -/

section tails

lemma tail_abs {q ρ ε : ℝ} (hq : 0 ≤ q) (hρ : 0 < ρ) (hε : 0 < ε) (h1 : q ≤ ε) (h2 : ρ ≤ ε) (t x : ℝ) :
    |t| / (2 * ε) ≤ |(q * x - t) / ρ| / 2 + |x| / 2 := by
  have h3 : |t| ≤ ρ * |(q * x - t) / ρ| + q * |x| := by
    rw [abs_div, abs_of_pos hρ, mul_div_cancel₀ _ hρ.ne', ← abs_of_nonneg hq, ← abs_mul, abs_of_nonneg hq]
    have := abs_sub (q * x) (q * x - t)
    rw [sub_sub_cancel] at this; linarith
  have h4 : |t| ≤ ε * (|(q * x - t) / ρ| + |x|) := h3.trans (by
    rw [mul_add]; gcongr)
  rw [div_le_iff₀ (by positivity)]; linarith

/-- With an event: the density is at most `4 / ε`, and falls with `|t| / ε`, for `ε` the larger of `q` and
`ρ`. -/
lemma avg_nor_le {q ρ ε : ℝ} (hq : 0 ≤ q) (hρ : 0 < ρ) (hε : ε = max q ρ) (t : ℝ) :
    avg nor q ρ t / ρ ≤ 4 / ε * exp (-(|t| / (2 * ε))) := by
  have h1 : q ≤ ε := hε ▸ le_max_left _ _
  have h2 : ρ ≤ ε := hε ▸ le_max_right _ _
  have hε0 : 0 < ε := hρ.trans_le h2
  have i0 := avg_integrable nor_continuous nor_pos nor_le_one q ρ t
  have half : ∀ y : ℝ, exp (-|y|) = exp (-(1 / 2 * |y|)) * exp (-(|y| / 2)) := fun y => by
    rw [← exp_add]; ring_nf
  have key : ∀ x, gum x * nor ((q * x - t) / ρ) ≤ exp (-(|t| / (2 * ε))) *
      (exp (-(1 / 2 * |x|)) * exp (-(1 / 2 * |(q * x - t) / ρ|))) := fun x => by
    have h3 := tail_abs hq hρ hε0 h1 h2 t x
    calc _ ≤ exp (-|x|) * exp (-|(q * x - t) / ρ|) :=
          mul_le_mul (gum_le x) (nor_le _) (nor_pos _).le (exp_pos _).le
      _ = exp (-(1 / 2 * |x|)) * exp (-(1 / 2 * |(q * x - t) / ρ|)) * exp (-(|x| / 2) + -(|(q * x - t) / ρ| / 2)) := by
          rw [half x, half ((q * x - t) / ρ), exp_add]; ring
      _ ≤ exp (-(1 / 2 * |x|)) * exp (-(1 / 2 * |(q * x - t) / ρ|)) * exp (-(|t| / (2 * ε))) := by
          gcongr; linarith
      _ = _ := by ring
  have hx := exp_abs_integrable (show (0 : ℝ) < 1 / 2 by norm_num)
  have one : ∀ y : ℝ, exp (-(1 / 2 * |y|)) ≤ 1 := fun y => exp_le_one_iff.2 (by
    have := abs_nonneg y; linarith)
  rcases max_choice q ρ with hm | hm
  · -- `q` is the larger: the Normal density is the one that is integrated
    rw [hm] at hε
    have hq0 : 0 < q := hε ▸ hε0
    have e : ∀ x, exp (-(1 / 2 * |(q * x - t) / ρ|)) = exp (-(1 / 2 * |q / ρ * x + -t / ρ|)) := fun x => by
      congr 4; ring
    have hc : q / ρ ≠ 0 := by positivity
    have i1 : Integrable fun x => exp (-(1 / 2 * |(q * x - t) / ρ|)) := by
      simp only [e]
      exact (hx.comp_add_right (-t / ρ)).comp_mul_left' hc
    have v1 : ∫ x, exp (-(1 / 2 * |(q * x - t) / ρ|)) = ρ / q * 4 := by
      simp only [e]
      rw [Measure.integral_comp_mul_left (fun x => exp (-(1 / 2 * |x + -t / ρ|))) (q / ρ),
        integral_add_right_eq_self (fun x => exp (-(1 / 2 * |x|))), exp_abs_half, smul_eq_mul, abs_of_pos (by positivity),
        inv_div]
    calc _ ≤ (∫ x, exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |(q * x - t) / ρ|))) / ρ := by
          refine div_le_div_of_nonneg_right (integral_mono i0 (i1.const_mul _) fun x => (key x).trans ?_) hρ.le
          refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
          exact mul_le_of_le_one_left (exp_pos _).le (one x)
      _ = _ := by rw [integral_const_mul, v1, hε]; field_simp
  · rw [hm] at hε
    calc _ ≤ (∫ x, exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |x|))) / ρ := by
          refine div_le_div_of_nonneg_right (integral_mono i0 (hx.const_mul _) fun x => (key x).trans ?_) hρ.le
          refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
          exact mul_le_of_le_one_right (exp_pos _).le (one _)
      _ = _ := by rw [integral_const_mul, exp_abs_half, hε]; ring

/-- Without an event: the chance falls with `t / ε` where `t` is above 0. -/
lemma avg_cum_le {q ρ ε : ℝ} (hq : 0 ≤ q) (hρ : 0 < ρ) (hε : ε = max q ρ) (t : ℝ) :
    avg cum q ρ t ≤ 4 * exp (-(max t 0 / (2 * ε))) := by
  have h1 : q ≤ ε := hε ▸ le_max_left _ _
  have h2 : ρ ≤ ε := hε ▸ le_max_right _ _
  have hε0 : 0 < ε := hρ.trans_le h2
  have i0 := avg_integrable cum_continuous cum_pos cum_le_one q ρ t
  have hx := exp_abs_integrable (show (0 : ℝ) < 1 / 2 by norm_num)
  have key : ∀ x, gum x * cum ((q * x - t) / ρ) ≤ exp (-(max t 0 / (2 * ε))) * exp (-(1 / 2 * |x|)) := fun x => by
    set y := (q * x - t) / ρ with hy
    have h3 : max t 0 / (2 * ε) ≤ max (-y) 0 / 2 + |x| / 2 := by
      have hy0 : 0 ≤ max (-y) 0 := le_max_right _ _
      have h4 : max t 0 ≤ ε * (max (-y) 0 + |x|) := by
        refine max_le ?_ (by positivity)
        have e : t = ρ * -y + q * x := by rw [hy]; field_simp; ring
        have h5 : ρ * -y ≤ ε * max (-y) 0 :=
          (mul_le_mul_of_nonneg_left (le_max_left _ _) hρ.le).trans (mul_le_mul_of_nonneg_right h2 hy0)
        have h6 : q * x ≤ ε * |x| :=
          (mul_le_mul_of_nonneg_left (le_abs_self x) hq).trans (mul_le_mul_of_nonneg_right h1 (abs_nonneg x))
        rw [e]; linarith
      rw [div_le_iff₀ (by positivity)]; linarith
    calc _ ≤ exp (-|x|) * exp (-max (-y) 0) := mul_le_mul (gum_le x) (cum_le y) (cum_pos y).le (exp_pos _).le
      _ ≤ _ := by
          rw [← exp_add, ← exp_add, exp_le_exp]
          have := le_max_right (-y) 0
          linarith
  calc _ ≤ ∫ x, exp (-(max t 0 / (2 * ε))) * exp (-(1 / 2 * |x|)) := integral_mono i0 (hx.const_mul _) key
    _ = _ := by rw [integral_const_mul, exp_abs_half]; ring

end tails

/-! ## What a cluster adds -/

lemma mass_normal (σ : ℝ) (D : ℕ) (H : ℝ) :
    mass (lognormalLaw (σ ^ 2)) D H = ∫ z, nor z * exp (D * (σ * z) - H * exp (σ * z)) := by
  rw [mass_lognormal, ← normal_mean]
  have h := gaussianReal_map_const_mul (μ := 0) (v := 1) σ
  have e : (NNReal.mk (σ ^ 2) (sq_nonneg _) : NNReal) * 1 = (σ ^ 2).toNNReal := by
    ext; simp [Real.coe_toNNReal _ (sq_nonneg σ)]
  rw [mul_zero, e] at h
  rw [← h, integral_map (by fun_prop) (by fun_prop)]

/-- With one event, and the log of the integrated intensity `b t`. -/
theorem mass_one {b ρ : ℝ} (hb : 0 < b) (hρ : 0 < ρ) (t : ℝ) :
    exp (b * t) * mass (lognormalLaw ((ρ * b) ^ 2)) 1 (exp (b * t)) = 1 / b * (avg nor (1 / b) ρ t / ρ) := by
  have hσ : 0 < ρ * b := by positivity
  rw [mass_normal, ← integral_const_mul]
  have e1 : ∀ z, exp (b * t) * (nor z * exp (((1 : ℕ) : ℝ) * (ρ * b * z) - exp (b * t) * exp (ρ * b * z))) =
      (fun x => gum x * nor ((1 / b * x - t) / ρ)) (ρ * b * z + b * t) := fun z => by
    have e2 : (1 / b * (ρ * b * z + b * t) - t) / ρ = z := by field_simp; ring
    simp only [e2, gum]
    rw [show ρ * b * z + b * t - exp (ρ * b * z + b * t) = b * t + (ρ * b * z - exp (b * t) * exp (ρ * b * z)) by
      rw [exp_add]; ring, exp_add, Nat.cast_one, one_mul]
    ring
  simp only [e1]
  rw [Measure.integral_comp_mul_left (fun x => (fun x => gum x * nor ((1 / b * x - t) / ρ)) (x + b * t)) (ρ * b),
    integral_add_right_eq_self (fun x => gum x * nor ((1 / b * x - t) / ρ)), abs_of_pos (by positivity), smul_eq_mul]
  unfold avg
  field_simp

/-- With no event. -/
theorem mass_none {b ρ : ℝ} (hb : 0 < b) (hρ : 0 < ρ) (t : ℝ) :
    mass (lognormalLaw ((ρ * b) ^ 2)) 0 (exp (b * t)) = avg cum (1 / b) ρ t := by
  have hσ : 0 < ρ * b := by positivity
  rw [mass_normal]
  set f : ℝ → ℝ → ℝ := fun z x => (Iio x).indicator (fun _ => nor z * gum x) (ρ * b * z + b * t) with hf
  have hf' : ∀ z x, f z x = (Ioi (ρ * b * z + b * t)).indicator (fun x => nor z * gum x) x := fun z x => by
    simp only [hf, indicator, mem_Iio, mem_Ioi]
  have e1 : ∀ z, nor z * exp (((0 : ℕ) : ℝ) * (ρ * b * z) - exp (b * t) * exp (ρ * b * z)) = ∫ x, f z x := fun z => by
    simp only [hf']
    rw [integral_indicator measurableSet_Ioi, integral_const_mul, gum_tail, exp_add]
    congr 2; push_cast; ring
  have e2 : ∀ x, ∫ z, f z x = gum x * cum ((1 / b * x - t) / ρ) := fun x => by
    have e3 : ∀ z, f z x = (Iio ((1 / b * x - t) / ρ)).indicator (fun z => gum x * nor z) z := fun z => by
      have : ρ * b * z + b * t < x ↔ z < (1 / b * x - t) / ρ := by
        rw [lt_div_iff₀ hρ, lt_sub_iff_add_lt, one_div, ← div_eq_inv_mul, lt_div_iff₀ hb]
        constructor <;> intro h <;> linarith
      simp only [hf, indicator, mem_Iio, this]
      rw [mul_comm (nor z)]
    simp only [e3]
    rw [integral_indicator measurableSet_Iio, integral_const_mul, setIntegral_congr_set Iio_ae_eq_Iic]; rfl
  simp only [e1]
  rw [integral_integral_swap]
  · simp only [e2]; rfl
  · have hm : MeasurableSet {p : ℝ × ℝ | ρ * b * p.1 + b * t < p.2} :=
      measurableSet_lt (by fun_prop) (by fun_prop)
    have h1 : Integrable (fun p : ℝ × ℝ => nor p.1 * gum p.2) (volume.prod volume) :=
      nor_integrable.mul_prod gum_integrable
    refine (h1.indicator hm).congr (ae_of_all _ fun p => ?_)
    simp only [Function.uncurry, hf, indicator, mem_Iio, mem_ofPred_eq]

end Surpyval.RecurrentFrailtyGumbel

#print axioms Surpyval.RecurrentFrailtyGumbel.mass_one
#print axioms Surpyval.RecurrentFrailtyGumbel.mass_none
