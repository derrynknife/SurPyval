import SurpyvalProofs.TwoLawsKappa

/-!
# The slope of the log-likelihood of a Logistic

For the row "maximum likelihood" of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`: with
`h(w) = w - 2 log (1 + e^w)` the log of the density of a standard Logistic, its slope `psi`, its bend `-om`, how they change with `w`, and their means.
-/

open Real Set Filter Topology MeasureTheory
open Surpyval.TwoLawsKappa Surpyval.TwoLawsMoments

namespace Surpyval.TwoLawsScore

/-- the log of the density of a standard Logistic -/
noncomputable def logDens (w : ℝ) : ℝ := w - 2 * log (1 + exp w)
/-- its slope -/
noncomputable def psi (w : ℝ) : ℝ := (1 - exp w) / (1 + exp w)
/-- minus the slope of that -/
noncomputable def om (w : ℝ) : ℝ := 2 * exp w / (1 + exp w) ^ 2

lemma one_exp (w : ℝ) : 0 < 1 + exp w := by positivity

lemma hasDerivAt_logDens (w : ℝ) : HasDerivAt logDens (psi w) w := by
  have h1 := (((hasDerivAt_exp w).const_add 1).log (one_exp w).ne').const_mul 2
  refine ((hasDerivAt_id w).sub h1).congr_deriv ?_
  have := (one_exp w).ne'
  rw [psi]; field_simp; ring

lemma hasDerivAt_psi (w : ℝ) : HasDerivAt psi (-om w) w := by
  have h1 := ((hasDerivAt_exp w).const_sub 1).div ((hasDerivAt_exp w).const_add 1) (one_exp w).ne'
  refine h1.congr_deriv ?_
  have := (one_exp w).ne'
  rw [om]; field_simp; ring

lemma hasDerivAt_om (w : ℝ) : HasDerivAt om (om w * psi w) w := by
  have h1 := ((hasDerivAt_exp w).const_mul 2).div (((hasDerivAt_exp w).const_add 1).pow 2)
    (pow_ne_zero 2 (one_exp w).ne')
  refine h1.congr_deriv ?_
  have := (one_exp w).ne'
  simp only [Pi.pow_apply]
  rw [om, psi]; field_simp; ring

lemma om_pos (w : ℝ) : 0 < om w := by unfold om; positivity

lemma om_le (w : ℝ) : om w ≤ 1 := by
  rw [om, div_le_one (by positivity)]; nlinarith [sq_nonneg (1 - exp w), exp_pos w]

lemma psi_le (w : ℝ) : |psi w| ≤ 1 := by
  rw [psi, abs_div, abs_of_pos (one_exp w), div_le_one (one_exp w), abs_le]
  constructor <;> linarith [exp_pos w]

/-- The slope falls at least so much over `a`. -/
lemma psi_gain (w a : ℝ) : om w * a ^ 2 / (1 + |a|) ≤ (psi w - psi (w + a)) * a := by
  have hw := one_exp w
  have hwa := one_exp (w + a)
  have he : exp (w + a) = exp w * exp a := exp_add w a
  -- the fall is `om` times this share
  have h1 : (psi w - psi (w + a)) * a =
      om w * ((exp a - 1) * a * ((1 + exp w) / (1 + exp (w + a)))) := by
    rw [psi, psi, om]; field_simp; rw [he]; ring
  rw [h1, mul_div_assoc]
  refine mul_le_mul_of_nonneg_left ?_ (om_pos w).le
  rcases le_or_gt 0 a with h | h
  · rw [abs_of_nonneg h]
    have h2 : exp (-a) ≤ (1 + exp w) / (1 + exp (w + a)) := by
      rw [le_div_iff₀ hwa, he, mul_add, mul_one]
      have h3 : exp (-a) * (exp w * exp a) = exp w := by
        rw [mul_comm (exp w), ← mul_assoc, ← exp_add, neg_add_cancel, exp_zero, one_mul]
      rw [h3]; have := exp_le_one_iff.mpr (by linarith : -a ≤ 0); linarith
    have h4 : 0 ≤ (exp a - 1) * a := mul_nonneg (by linarith [one_le_exp h]) h
    have h5 : (exp a - 1) * a * exp (-a) = a * (1 - exp (-a)) := by
      have : exp a * exp (-a) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
      linear_combination a * this
    calc a ^ 2 / (1 + a) ≤ a * (1 - exp (-a)) := by
          have := TwoLawsSample.gain a; rwa [abs_of_nonneg h] at this
      _ = (exp a - 1) * a * exp (-a) := h5.symm
      _ ≤ _ := by gcongr
  · rw [abs_of_neg h]
    have h2 : 1 ≤ (1 + exp w) / (1 + exp (w + a)) := by
      rw [one_le_div hwa]; have := exp_le_exp.mpr (by linarith : w + a ≤ w); linarith
    have h4 : 0 ≤ (exp a - 1) * a := by
      have := exp_lt_one_iff.mpr h; nlinarith
    have h5 := TwoLawsSample.gain (-a)
    rw [abs_of_pos (by linarith), neg_sq, neg_neg] at h5
    calc a ^ 2 / (1 + -a) ≤ -a * (1 - exp a) := h5
      _ = (exp a - 1) * a * 1 := by ring
      _ ≤ _ := by gcongr

/-- The slope is a line but for `a²`. -/
lemma psi_line (w a : ℝ) : |psi (w + a) - psi w + om w * a| ≤ a ^ 2 := by
  have h1 : ∀ u, ‖deriv om u‖ ≤ 1 := by
    intro u
    rw [(hasDerivAt_om u).deriv, norm_eq_abs, abs_mul, abs_of_pos (om_pos u)]
    nlinarith [om_le u, om_pos u, psi_le u, abs_nonneg (psi u)]
  have h2 : ∀ t, |om (w + t) - om w| ≤ |t| := by
    intro t
    have := convex_univ.norm_image_sub_le_of_norm_deriv_le (f := om) (C := 1) (x := w) (y := w + t)
      (fun u _ => (hasDerivAt_om u).differentiableAt) (fun u _ => h1 u) (mem_univ _) (mem_univ _)
    simpa [norm_eq_abs] using this
  let r : ℝ → ℝ := fun t => psi (w + t) + om w * t
  have h3 : ∀ t, HasDerivAt r (-(om (w + t) - om w)) t := by
    intro t
    have h4 := ((hasDerivAt_psi (w + t)).comp_const_add w t).add ((hasDerivAt_id t).const_mul (om w))
    exact h4.congr_deriv (by ring)
  have h5 := (convex_uIcc 0 a).norm_image_sub_le_of_norm_hasDerivWithin_le (f := r) (C := |a|)
    (x := 0) (y := a) (fun t _ => (h3 t).hasDerivWithinAt) (fun t ht => by
      rw [norm_neg, norm_eq_abs]
      refine (h2 t).trans ?_
      have := abs_sub_left_of_mem_uIcc ht
      simpa using this) left_mem_uIcc right_mem_uIcc
  have h6 : r a - r 0 = psi (w + a) - psi w + om w * a := by simp only [r]; rw [add_zero]; ring
  rw [h6, norm_eq_abs, norm_eq_abs, sub_zero] at h5
  calc _ ≤ |a| * |a| := h5
    _ = a ^ 2 := by rw [abs_mul_abs_self, sq]

/-! ## Their means, over `y = e^w` with the density `1 / (1 + y)²` -/

lemma psi_log {y : ℝ} (hy : 0 < y) : psi (log y) = (1 - y) / (1 + y) := by rw [psi, exp_log hy]
lemma om_log {y : ℝ} (hy : 0 < y) : om (log y) = 2 * y / (1 + y) ^ 2 := by rw [om, exp_log hy]

/-- the share `y / (1 + y)` goes to 1 -/
lemma share_top : Tendsto (fun y : ℝ => y / (1 + y)) atTop (𝓝 1) := by
  have h : Tendsto (fun y : ℝ => 1 - (1 + y)⁻¹) atTop (𝓝 (1 - 0)) :=
    tendsto_const_nhds.sub (tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_left _ 1 tendsto_id))
  rw [sub_zero] at h
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with y hy; field_simp; ring

lemma share_deriv {y : ℝ} (hy : 0 ≤ y) : HasDerivAt (fun y : ℝ => y / (1 + y)) (1 / (1 + y) ^ 2) y := by
  have h : 1 + y ≠ 0 := by positivity
  exact ((hasDerivAt_id y).div ((hasDerivAt_id y).const_add 1) h).congr_deriv (by simp)

/-- An integral of a polynomial of the share. -/
lemma share_integral {g G : ℝ → ℝ} (hG : ∀ u, HasDerivAt G (g u) u)
    (hi : IntegrableOn (fun y : ℝ => g (y / (1 + y)) * (1 / (1 + y) ^ 2)) (Ioi 0)) :
    ∫ y in Ioi (0 : ℝ), g (y / (1 + y)) * (1 / (1 + y) ^ 2) = G 1 - G 0 := by
  have h := integral_Ioi_of_hasDerivAt_of_tendsto' (a := (0 : ℝ)) (f := fun y => G (y / (1 + y)))
    (m := G 1) (fun y hy => (hG _).comp y (share_deriv hy)) hi
    (((hG 1).continuousAt.tendsto).comp share_top)
  rw [h]; simp

lemma bounded_int {g : ℝ → ℝ} (hg : Measurable g) (hb : ∀ y : ℝ, 0 < y → |g y| ≤ 1) :
    IntegrableOn (fun y => g y / (1 + y) ^ 2) (Ioi 0) := by
  refine mass_one.1.mono' (Measurable.aestronglyMeasurable (by fun_prop)) ?_
  filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
  have hy : (0 : ℝ) < y := hy
  rw [norm_div, norm_eq_abs, norm_of_nonneg (by positivity : 0 ≤ (1 + y) ^ 2)]
  gcongr; exact hb y hy

lemma psi_meas : Measurable psi := by unfold psi; fun_prop
lemma om_meas : Measurable om := by unfold om; fun_prop

/-- the change to the share, for the three means -/
lemma to_share {g q : ℝ → ℝ} (h : ∀ y : ℝ, 0 < y → g y = q (y / (1 + y))) :
    ∀ y ∈ Ioi (0 : ℝ), g y / (1 + y) ^ 2 = q (y / (1 + y)) * (1 / (1 + y) ^ 2) := fun y hy => by
  rw [h y hy]; ring

lemma mean_share {g q G : ℝ → ℝ} (hg : Measurable g) (hb : ∀ y : ℝ, 0 < y → |g y| ≤ 1)
    (h : ∀ y : ℝ, 0 < y → g y = q (y / (1 + y))) (hG : ∀ u, HasDerivAt G (q u) u) :
    ∫ y in Ioi (0 : ℝ), g y / (1 + y) ^ 2 = G 1 - G 0 := by
  rw [setIntegral_congr_fun measurableSet_Ioi (to_share h)]
  refine share_integral hG ?_
  exact (integrableOn_congr_fun (to_share h) measurableSet_Ioi).mp (bounded_int hg hb)

/-- The mean of the slope is 0. -/
lemma psi_mean : ∫ y in Ioi (0 : ℝ), psi (log y) / (1 + y) ^ 2 = 0 := by
  have h := mean_share (g := fun y => psi (log y)) (q := fun u => 1 - 2 * u) (G := fun u => u - u ^ 2)
    (psi_meas.comp measurable_log) (fun y _ => psi_le _)
    (fun y hy => by rw [psi_log hy]; field_simp; ring)
    (fun u => ((hasDerivAt_id u).sub (hasDerivAt_pow 2 u)).congr_deriv (by push_cast; ring))
  rw [h]; norm_num

/-- The mean of its square is `1/3`. -/
lemma psi_sq_mean : ∫ y in Ioi (0 : ℝ), psi (log y) ^ 2 / (1 + y) ^ 2 = 1 / 3 := by
  have h := mean_share (g := fun y => psi (log y) ^ 2) (q := fun u => (1 - 2 * u) ^ 2)
    (G := fun u => u - 2 * u ^ 2 + 4 / 3 * u ^ 3)
    ((psi_meas.comp measurable_log).pow_const 2)
    (fun y _ => by rw [abs_of_nonneg (sq_nonneg _), ← sq_abs]; exact pow_le_one₀ (abs_nonneg _) (psi_le _))
    (fun y hy => by rw [psi_log hy]; field_simp; ring)
    (fun u => (((hasDerivAt_id u).sub ((hasDerivAt_pow 2 u).const_mul 2)).add
      ((hasDerivAt_pow 3 u).const_mul (4 / 3))).congr_deriv (by push_cast; ring))
  rw [h]; norm_num

/-- And so is that of minus its bend. -/
lemma om_mean : ∫ y in Ioi (0 : ℝ), om (log y) / (1 + y) ^ 2 = 1 / 3 := by
  have h := mean_share (g := fun y => om (log y)) (q := fun u => 2 * (u * (1 - u)))
    (G := fun u => u ^ 2 - 2 / 3 * u ^ 3)
    (om_meas.comp measurable_log) (fun y _ => by rw [abs_of_pos (om_pos _)]; exact om_le _)
    (fun y hy => by rw [om_log hy]; field_simp; ring)
    (fun u => ((hasDerivAt_pow 2 u).sub ((hasDerivAt_pow 3 u).const_mul (2 / 3))).congr_deriv
      (by push_cast; ring))
  rw [h]; norm_num

/-- The mean of `w psi(w)` is `-1`. -/
lemma w_psi_mean : IntegrableOn (fun y : ℝ => log y * psi (log y) / (1 + y) ^ 2) (Ioi 0) ∧
    ∫ y in Ioi (0 : ℝ), log y * psi (log y) / (1 + y) ^ 2 = -1 := by
  have hi : IntegrableOn (fun y : ℝ => log y * psi (log y) / (1 + y) ^ 2) (Ioi 0) := by
    have h1 := (mass_one.1.add logistic_moments.1)
    refine h1.mono' (Measurable.aestronglyMeasurable (by have := psi_meas; fun_prop)) ?_
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with y hy
    have hy : (0 : ℝ) < y := hy
    rw [norm_div, norm_eq_abs, norm_of_nonneg (by positivity : 0 ≤ (1 + y) ^ 2), abs_mul]
    show _ ≤ 1 / (1 + y) ^ 2 + log y ^ 2 / (1 + y) ^ 2
    rw [← add_div]
    gcongr
    have := psi_le (log y)
    nlinarith [sq_abs (log y), sq_nonneg (|log y| - 1), abs_nonneg (log y), abs_nonneg (psi (log y))]
  refine ⟨hi, ?_⟩
  -- the slope of `log y · y / (1 + y)²`
  let f : ℝ → ℝ := fun y => y * log y / (1 + y) ^ 2
  have hd : ∀ y ∈ Ioi (0 : ℝ), HasDerivAt f (1 / (1 + y) ^ 2 + log y * psi (log y) / (1 + y) ^ 2) y := by
    intro y hy
    have hy : (0 : ℝ) < y := hy
    have h1 := ((hasDerivAt_id y).mul (hasDerivAt_log hy.ne')).div (((hasDerivAt_id y).const_add 1).pow 2)
      (by simp only [Pi.pow_apply, id]; positivity)
    refine h1.congr_deriv ?_
    rw [psi_log hy]
    simp only [Pi.pow_apply, id, Pi.mul_apply]
    field_simp; ring
  have h0 : ContinuousWithinAt f (Ici 0) 0 := by
    have : Continuous fun y : ℝ => y * log y := continuous_mul_log
    exact ((this.continuousAt).div ((continuous_const.add continuous_id).pow 2).continuousAt
      (by show ((1 : ℝ) + 0) ^ 2 ≠ 0; norm_num)).continuousWithinAt
  have ht : Tendsto f atTop (𝓝 0) := by
    have h1 : Tendsto (fun y : ℝ => log y / y) atTop (𝓝 0) := by
      have := isLittleO_log_id_atTop.tendsto_div_nhds_zero; simpa using this
    refine squeeze_zero' ?_ ?_ h1
    · filter_upwards [eventually_ge_atTop 1] with y hy
      have := log_nonneg hy
      have : 0 ≤ y := by linarith
      positivity
    · filter_upwards [eventually_ge_atTop 1] with y hy
      have h2 := log_nonneg hy
      have h3 : 0 < y := by linarith
      rw [div_le_div_iff₀ (by positivity) h3]
      nlinarith [mul_nonneg h2 h3.le]
  have h := integral_Ioi_of_hasDerivAt_of_tendsto h0 hd (mass_one.1.add hi) ht
  have h2 := integral_add mass_one.1 hi
  rw [h2, mass_one.2] at h
  have h3 : f 0 = 0 := by simp [f]
  rw [h3] at h; linarith

end Surpyval.TwoLawsScore

#print axioms Surpyval.TwoLawsScore.w_psi_mean
#print axioms Surpyval.TwoLawsScore.psi_line
