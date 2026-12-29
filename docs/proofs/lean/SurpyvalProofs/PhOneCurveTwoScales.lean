import SurpyvalProofs.PhOneCurveScale

/-!
# The shape alone is not enough: the two examples

Theorem 10 of `docs/proofs/ph_one_curve.rst`: `loglogistic_two_peaks` and `lognormal_two_peaks`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveTwoScales

open Surpyval.PhOneCurveSmooth Surpyval.PhOneCurveBaseline Surpyval.PhOneCurveScale Surpyval.RegressionsCurves Surpyval.RegressionsLaw Surpyval.RegressionsNumbersNormal

/-! ## The LogLogistic -/

/-- What is left, in `u = -log α`. -/
noncomputable def leftLog (u : ℝ) : ℝ := (u - 2 * log (1 + exp (-20) * exp u)) + 8 * (u - log (1 + exp u) - log (log (1 + exp u)) - 1)
noncomputable def leftLog' (u : ℝ) : ℝ := 1 - 2 * (exp (-20) * exp u / (1 + exp (-20) * exp u)) + 8 * (1 / (1 + exp u) - exp u / (1 + exp u) / log (1 + exp u))

lemma leftLog_slope (u : ℝ) : HasDerivAt leftLog (leftLog' u) u ∧ AnalyticAt ℝ leftLog u := by
  have E := exp_pos u; have e := exp_pos (-20)
  have p1 : 0 < 1 + exp (-20) * exp u := by positivity
  have p2 : 0 < 1 + exp u := by positivity
  have L : 0 < log (1 + exp u) := log_pos (by linarith)
  constructor
  · have a := (((hasDerivAt_exp u).const_mul (exp (-20))).const_add 1).log p1.ne'
    have b := ((hasDerivAt_exp u).const_add 1).log p2.ne'
    have c := b.log L.ne'
    refine (((hasDerivAt_id u).sub (a.const_mul 2)).add ((((hasDerivAt_id u).sub b).sub c).sub_const 1 |>.const_mul 8)).congr_deriv ?_
    unfold leftLog'
    have : 1 - exp u / (1 + exp u) = 1 / (1 + exp u) := by field_simp; ring
    rw [← this]
  · have x : AnalyticAt ℝ (fun u : ℝ => exp u) u := analyticAt_rexp
    have a := analytic_log (analyticAt_const.add (analyticAt_const.mul x)) p1
    have b := analytic_log (analyticAt_const.add x) p2
    have c := analytic_log b L
    exact (analyticAt_id.sub (analyticAt_const.mul a)).add (analyticAt_const.mul (((analyticAt_id.sub b).sub c).sub analyticAt_const))

lemma left_of_log {α : ℝ} (ha : 0 < α) : profile (fun t => log (1 + (t / α) ^ (1 : ℝ))) (fun t => 1 / α * (t / α) ^ ((1 : ℝ) - 1) / (1 + (t / α) ^ (1 : ℝ))) (exp (-20)) 8 = leftLog (-log α) := by
  have w : exp (-log α) = 1 / α := by rw [exp_neg, exp_log ha, one_div]
  have e := exp_pos (-20)
  have p1 : 0 < 1 + exp (-20) / α := by positivity
  have p2 : 0 < 1 + 1 / α := by positivity
  simp only [profile, leftLog, rpow_one, sub_self, rpow_zero, mul_one, w]
  rw [log_div (by positivity) p1.ne', log_div (by positivity) p2.ne', log_div one_ne_zero ha.ne', log_one, mul_one_div]
  ring

/-- `log (1 + w) ≥ 2w / (2 + w)`, so `w / log (1 + w) ≤ 1 + w / 2`. -/
lemma log_low {w : ℝ} (hw : 0 < w) : 2 * w / (2 + w) ≤ log (1 + w) := by
  refine le_trans ?_ (RegressionsNumbers.log_bounds hw.le).1
  rw [div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith [pow_pos hw 2, pow_pos hw 3]

/-- **Theorem 10** of ph_one_curve.rst for the LogLogistic baseline. The shape is held at 1. One unit without the covariate failed at `e^(-20)`, and 8 with it failed at 1; no windows. The proportional hazards regression has two peaks in the scale and the coefficient. -/
theorem loglogistic_two_peaks : (∀ r ∈ twoAges (exp (-20)) 8, r.row.Legal) ∧ ∃ α γ α' γ' : ℝ, α ≠ α' ∧
    ∀ q ∈ ({(α, γ), (α', γ')} : Set (ℝ × ℝ)), IsPeakOf (fun q : ℝ × ℝ => baseLik (twoAges (exp (-20)) 8) coefficient (fun t => log (1 + (t / q.1) ^ (1 : ℝ))) (fun t => 1 / q.1 * (t / q.1) ^ ((1 : ℝ) - 1) / (1 + (t / q.1) ^ (1 : ℝ))) q.2) (Ioi 0 ×ˢ univ) q := by
  have e0 := exp_pos (-20)
  have e1 : exp (-20) < 1 := exp_lt_one_iff.2 (by norm_num)
  refine ⟨twoAges_legal e0 (by norm_num), ?_⟩
  -- the signs of the slope
  have s1 : 0 < leftLog' (log (1 / 10)) := by
    unfold leftLog'
    rw [exp_log (by norm_num)]
    have a : exp (-20) * (1 / 10) / (1 + exp (-20) * (1 / 10)) ≤ 1 / 10 := by rw [div_le_iff₀ (by positivity)]; nlinarith
    have b := log_low (show (0 : ℝ) < 1 / 10 by norm_num)
    have c : (1 / 10 : ℝ) / (1 + 1 / 10) / log (1 + 1 / 10) ≤ 21 / 22 := by
      rw [div_le_iff₀ (lt_of_lt_of_le (by norm_num) b)]; norm_num at b ⊢; linarith
    norm_num at a c ⊢; linarith
  have s2 : leftLog' (log 4) < 0 := by
    unfold leftLog'
    rw [exp_log (by norm_num)]
    have a : 0 ≤ exp (-20) * 4 / (1 + exp (-20) * 4) := by positivity
    have b : log (1 + 4) ≤ 2 := by
      rw [log_le_iff_le_exp (by norm_num)]
      have := sum_le_exp_of_nonneg (show (0 : ℝ) ≤ 2 by norm_num) 5
      norm_num [Finset.sum_range_succ, Nat.factorial] at this ⊢; linarith
    have L : 0 < log (1 + 4 : ℝ) := log_pos (by norm_num)
    have c : 2 / 5 ≤ (4 : ℝ) / (1 + 4) / log (1 + 4) := by rw [le_div_iff₀ L]; norm_num at b ⊢; linarith
    norm_num at c ⊢; linarith
  have s3 : 0 < leftLog' 10 := by
    unfold leftLog'
    have E := exp_pos (10 : ℝ)
    have k : exp (-20) * exp 10 < 1 / 11 := by
      rw [← exp_add, show (-20 : ℝ) + 10 = -10 by norm_num, exp_neg, inv_lt_comm₀ (exp_pos _) (by norm_num)]
      have := add_one_lt_exp (show (10 : ℝ) ≠ 0 by norm_num); norm_num at this ⊢; linarith
    have a : exp (-20) * exp 10 / (1 + exp (-20) * exp 10) < 1 / 11 := (div_le_self (by positivity) (by linarith [mul_pos e0 E])).trans_lt k
    have L : 10 < log (1 + exp 10) := by rw [lt_log_iff_exp_lt (by positivity)]; linarith
    have b : exp 10 / (1 + exp 10) / log (1 + exp 10) < 1 / 10 := by
      rw [div_lt_iff₀ (by linarith)]
      have : exp 10 / (1 + exp 10) < 1 := by rw [div_lt_one (by positivity)]; linarith
      linarith
    have c : 0 < 1 / (1 + exp 10) := by positivity
    linarith
  have s4 : leftLog' 40 < 0 := by
    unfold leftLog'
    have E := exp_pos (40 : ℝ)
    have big : ∀ x : ℝ, 0 < x → 1 / (1 + exp x) < 1 / x := fun x hx => one_div_lt_one_div_of_lt hx (by linarith [add_one_lt_exp hx.ne'])
    have a : 19 / 20 < exp (-20) * exp 40 / (1 + exp (-20) * exp 40) := by
      rw [← exp_add, show (-20 : ℝ) + 40 = 20 by norm_num]
      have := big 20 (by norm_num)
      have e : exp 20 / (1 + exp 20) = 1 - 1 / (1 + exp 20) := by have := exp_pos (20 : ℝ); field_simp; ring
      rw [e]; linarith
    have b := big 40 (by norm_num)
    have L : 0 < log (1 + exp 40) := log_pos (by linarith)
    have c : 0 < exp 40 / (1 + exp 40) / log (1 + exp 40) := by positivity
    norm_num at a b c ⊢; linarith
  have l1 : log (1 / 10) < log 4 := log_lt_log (by norm_num) (by norm_num)
  have l4 : log 4 < 10 := by rw [log_lt_iff_lt_exp (by norm_num)]; linarith [add_one_lt_exp (show (10 : ℝ) ≠ 0 by norm_num)]
  obtain ⟨u, hu, pu⟩ := peak_between (fun u => (leftLog_slope u).1) (fun u => (leftLog_slope u).2) l1 s1 s2
  obtain ⟨u', hu', pu'⟩ := peak_between (fun u => (leftLog_slope u).1) (fun u => (leftLog_slope u).2) (show (10 : ℝ) < 40 by norm_num) s3 s4
  have cont : ContinuousOn (fun q : ℝ × ℝ => baseLik (twoAges (exp (-20)) 8) coefficient (fun t => log (1 + (t / q.1) ^ (1 : ℝ))) (fun t => 1 / q.1 * (t / q.1) ^ ((1 : ℝ) - 1) / (1 + (t / q.1) ^ (1 : ℝ))) q.2) (Ioi 0 ×ˢ univ) := by
    have f : ContinuousOn (fun q : ℝ × ℝ => (log (1 / q.1 / (1 + exp (-20) / q.1)) - log (1 + exp (-20) / q.1)) + 8 * (log (1 / q.1 / (1 + 1 / q.1)) + q.2 - exp q.2 * log (1 + 1 / q.1))) (Ioi 0 ×ˢ univ) := by
      rintro q ⟨hq, -⟩
      have hq : 0 < q.1 := hq
      have n1 : q.1 ≠ 0 := hq.ne'
      have n2 : 1 + exp (-20) / q.1 ≠ 0 := by positivity
      have n3 : 1 + 1 / q.1 ≠ 0 := by positivity
      have n4 : 1 / q.1 / (1 + exp (-20) / q.1) ≠ 0 := by positivity
      have n5 : 1 / q.1 / (1 + 1 / q.1) ≠ 0 := by positivity
      refine ContinuousAt.continuousWithinAt ?_
      fun_prop (disch := assumption)
    refine f.congr fun q hq => ?_
    simp only
    rw [twoAges_lik (loglogistic_baseline (β := 1) hq.1 one_pos) e0]
    simp only [rpow_one, sub_self, rpow_zero, mul_one]
  have both : ∀ u, (∀ᶠ u' in 𝓝 u, u' ≠ u → leftLog u' < leftLog u) → IsPeakOf (fun q : ℝ × ℝ => baseLik (twoAges (exp (-20)) 8) coefficient (fun t => log (1 + (t / q.1) ^ (1 : ℝ))) (fun t => 1 / q.1 * (t / q.1) ^ ((1 : ℝ) - 1) / (1 + (t / q.1) ^ (1 : ℝ))) q.2) (Ioi 0 ×ˢ univ) (exp (-u), -log (log (1 + (1 / exp (-u)) ^ (1 : ℝ)))) := fun u pu => by
    have a0 := exp_pos (-u)
    refine twoAges_peak (I := Ioi 0) (a := exp (-u)) (Hs := fun a t => log (1 + (t / a) ^ (1 : ℝ))) (hs := fun a t => 1 / a * (t / a) ^ ((1 : ℝ) - 1) / (1 + (t / a) ^ (1 : ℝ))) isOpen_Ioi (fun a ha => loglogistic_baseline ha one_pos) e0 (by norm_num) cont a0 ?_
    have t : Tendsto (fun a => -log a) (𝓝 (exp (-u))) (𝓝 u) := by
      have := ((continuousAt_log a0.ne').tendsto).neg; rwa [log_exp, neg_neg] at this
    filter_upwards [t.eventually pu, lt_mem_nhds a0] with a h1 h2 hne
    rw [left_of_log h2, left_of_log a0, log_exp, neg_neg]
    exact h1 fun e => hne (by rw [← e, neg_neg, exp_log h2])
  refine ⟨_, _, _, _, ?_, forall_mem_insert.2 ⟨both u pu, forall_mem_singleton.2 (both u' pu')⟩⟩
  · intro e
    have := neg_injective (exp_injective e)
    linarith [hu.2, hu'.1]

/-! ## The LogNormal -/

/-- What is left, in `v = -μ`. -/
noncomputable def leftNormal (v : ℝ) : ℝ := (log (hazN (v - 40)) - cumHaz normalLaw (v - 40)) + 128 * (log (hazN v) - log (cumHaz normalLaw v) - 1)

/-- The log of the density of the normal law is a function of degree two. -/
lemma dens_square (v : ℝ) : log (hazN v) - cumHaz normalLaw v = -v ^ 2 / 2 - log allArea := by
  have q := one_sub normalLaw v
  rw [← normal_haz, cumHaz, log_div (normalLaw.f_pos v).ne' q.ne', sub_neg_eq_add, sub_add_cancel]
  exact log_exp _

noncomputable def leftNormal' (v : ℝ) : ℝ := 40 - v + 128 * (hazN v - v - hazN v / cumHaz normalLaw v)

/-- The area under the normal curve is analytic, and so is all that is made of it. -/
lemma area_analytic (v : ℝ) : AnalyticAt ℝ area v := by
  have d : Differentiable ℂ fun z : ℂ => Complex.exp (-z ^ 2 / 2) := by fun_prop
  obtain ⟨F, hF⟩ := d.isExactOn_univ
  have hF : ∀ z, HasDerivAt F (Complex.exp (-z ^ 2 / 2)) z := fun z => hF z (mem_univ z)
  have aF : AnalyticAt ℂ F (v : ℂ) := (show Differentiable ℂ F from fun z => (hF z).differentiableAt).analyticAt _
  have aR : AnalyticAt ℝ (fun t : ℝ => (F t).re) v := aF.re_ofReal
  have dR : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (F t).re) (bell t) t := fun t => by
    refine (hF t).real_of_complex.congr_deriv ?_
    unfold bell
    rw [← Complex.ofReal_re (rexp _)]; push_cast; rfl
  have dA : ∀ t : ℝ, HasDerivAt (fun t : ℝ => area t - (F t).re) 0 t := fun t => ((hasDeriv_area t).sub (dR t)).congr_deriv (sub_self _)
  have c : area = fun t : ℝ => (F t).re + (area v - (F v).re) := funext fun t => by
    have := is_const_of_deriv_eq_zero (fun t => (dA t).differentiableAt) (fun t => (dA t).deriv) t v
    linarith
  rw [c]; exact aR.add analyticAt_const

lemma leftNormal_slope (v : ℝ) : HasDerivAt leftNormal (leftNormal' v) v ∧ AnalyticAt ℝ leftNormal v := by
  have H := cumHaz_pos normalLaw v
  have form : leftNormal = fun v => (-(v - 40) ^ 2 / 2 - log allArea) + 128 * (log (hazN v) - log (cumHaz normalLaw v) - 1) := funext fun v => by rw [leftNormal, dens_square]
  constructor
  · rw [form]
    have a : HasDerivAt (fun v : ℝ => -(v - 40) ^ 2 / 2 - log allArea) (40 - v) v := by
      refine ((((((hasDerivAt_id v).sub_const 40).pow 2).neg).div_const 2).sub_const (log allArea)).congr_deriv ?_
      simp only [id]; push_cast; ring
    have b := (hasDeriv_hazN v).log (hazN_pos v).ne'
    have c := (cum_slope v).log H.ne'
    refine (a.add (((b.sub c).sub_const 1).const_mul 128)).congr_deriv ?_
    unfold leftNormal'; rw [mul_div_cancel_left₀ _ (hazN_pos v).ne']
  · rw [form]
    have tail : AnalyticAt ℝ tailN v := analyticAt_const.sub (area_analytic v)
    have bl : AnalyticAt ℝ bell v := analyticAt_rexp.comp_of_eq (((analyticAt_id.pow 2).neg).div analyticAt_const two_ne_zero) rfl
    have hz : AnalyticAt ℝ hazN v := bl.div tail (tailN_pos v).ne'
    have cm : AnalyticAt ℝ (cumHaz normalLaw) v := (analytic_log (analyticAt_const.sub ((area_analytic v).div analyticAt_const allArea_pos'.ne')) (one_sub normalLaw v)).neg
    exact (((((analyticAt_id.sub analyticAt_const).pow 2).neg).div analyticAt_const two_ne_zero).sub analyticAt_const).add
      (analyticAt_const.mul (((analytic_log hz (hazN_pos v)).sub (analytic_log cm H)).sub analyticAt_const))

lemma left_of_normal (μ : ℝ) : profile (lognormalH μ 1) (lognormalh μ 1) (exp (-40)) 128 = leftNormal (-μ) + 40 := by
  have e := exp_pos (-40)
  simp only [profile, leftNormal, lognormalH_of e, lognormalH_of one_pos, lognormalh, log_exp, log_one, div_one, one_mul, zero_sub]
  rw [log_div (hazN_pos _).ne' e.ne', log_exp, show -40 - μ = -μ - 40 by ring]; ring

/-- **Theorem 10** of ph_one_curve.rst for the LogNormal baseline. The spread is held at 1. One unit without the covariate failed at the log age -40, and 128 with it at the log age 0; no windows. The proportional hazards regression has two peaks in `μ` and the coefficient. -/
theorem lognormal_two_peaks : (∀ r ∈ twoAges (exp (-40)) 128, r.row.Legal) ∧ ∃ μ γ μ' γ' : ℝ, μ ≠ μ' ∧
    ∀ q ∈ ({(μ, γ), (μ', γ')} : Set (ℝ × ℝ)), IsPeakOf (fun q : ℝ × ℝ => baseLik (twoAges (exp (-40)) 128) coefficient (lognormalH q.1 1) (lognormalh q.1 1) q.2) (univ ×ˢ univ) q := by
  have e0 := exp_pos (-40)
  refine ⟨twoAges_legal e0 (by norm_num), ?_⟩
  have Hp := cumHaz_pos normalLaw
  have s1 : 0 < leftNormal' (-128) := by
    unfold leftNormal'
    have a := (cum_low (show (-128 : ℝ) ≤ 0 by norm_num)).2
    have b : hazN (-128) / cumHaz normalLaw (-128) ≤ (1 + (-128) ^ 2) / 128 := by rw [div_le_div_iff₀ (Hp _) (by norm_num)]; linarith
    have c := hazN_pos (-128)
    norm_num at b ⊢; linarith
  have s2 : leftNormal' 0 < 0 := by
    unfold leftNormal'
    rw [cum_half, sub_zero, sub_zero]
    -- `h(0) ≥ 0.79`, and `1 / log 2 > 1.44`
    have m := mil_zero
    have h0 := hazN_pos 0
    have hm : hazN 0 ^ 2 = 2 / π := by
      have : hazN 0 = (mil 0)⁻¹ := by unfold mil; rw [inv_inv]
      rw [this, inv_pow, m, inv_div]
    have lo : 0.79 < hazN 0 := by
      refine lt_of_pow_lt_pow_left₀ 2 h0.le ?_
      rw [hm, lt_div_iff₀ pi_pos]; nlinarith [pi_lt_d2]
    have k : 1.44 * hazN 0 < hazN 0 / log 2 := by
      rw [lt_div_iff₀ (log_pos one_lt_two)]; nlinarith [log_two_lt_d9]
    linarith
  have s3 : 0 < leftNormal' 20 := by
    unfold leftNormal'
    have a := (hazN_far (show (2 : ℝ) ≤ 20 by norm_num)).2
    have b := cum_ge (show (0 : ℝ) ≤ 20 by norm_num)
    have c : hazN 20 / cumHaz normalLaw 20 ≤ 1 / 8 := by rw [div_le_iff₀ (Hp _)]; norm_num at a b ⊢; linarith
    have d := lt_hazN 20
    linarith
  have s4 : leftNormal' 400 < 0 := by
    unfold leftNormal'
    have a := hazN_le (show (0 : ℝ) ≤ 400 by norm_num)
    have b := div_pos (hazN_pos 400) (Hp 400)
    linarith
  obtain ⟨u, hu, pu⟩ := peak_between (fun u => (leftNormal_slope u).1) (fun u => (leftNormal_slope u).2) (show (-128 : ℝ) < 0 by norm_num) s1 s2
  obtain ⟨u', hu', pu'⟩ := peak_between (fun u => (leftNormal_slope u).1) (fun u => (leftNormal_slope u).2) (show (20 : ℝ) < 400 by norm_num) s3 s4
  have cont : ContinuousOn (fun q : ℝ × ℝ => baseLik (twoAges (exp (-40)) 128) coefficient (lognormalH q.1 1) (lognormalh q.1 1) q.2) (univ ×ˢ univ) := by
    have ch : Continuous hazN := continuous_iff_continuousAt.2 fun v => (hasDeriv_hazN v).continuousAt
    have cc : Continuous (cumHaz normalLaw) := continuous_iff_continuousAt.2 fun v => (cum_slope v).continuousAt
    have f : Continuous fun q : ℝ × ℝ => (log (hazN (-40 - q.1) / exp (-40)) - cumHaz normalLaw (-40 - q.1)) + 128 * (log (hazN (0 - q.1)) + q.2 - exp q.2 * cumHaz normalLaw (0 - q.1)) := by
      have a1 : Continuous fun q : ℝ × ℝ => log (hazN (-40 - q.1) / exp (-40)) := ((ch.comp (continuous_const.sub continuous_fst)).div_const _).log fun q => (div_pos (hazN_pos _) e0).ne'
      have a2 : Continuous fun q : ℝ × ℝ => log (hazN (0 - q.1)) := (ch.comp (continuous_const.sub continuous_fst)).log fun q => (hazN_pos _).ne'
      have a3 : Continuous fun q : ℝ × ℝ => cumHaz normalLaw (-40 - q.1) := cc.comp (continuous_const.sub continuous_fst)
      have a4 : Continuous fun q : ℝ × ℝ => cumHaz normalLaw (0 - q.1) := cc.comp (continuous_const.sub continuous_fst)
      fun_prop
    refine f.continuousOn.congr fun q _ => ?_
    simp only
    rw [twoAges_lik (lognormal_baseline one_pos) e0]
    simp only [lognormalH_of e0, lognormalH_of one_pos, lognormalh, log_exp, log_one, div_one, one_mul]
  have both : ∀ u, (∀ᶠ u' in 𝓝 u, u' ≠ u → leftNormal u' < leftNormal u) → IsPeakOf (fun q : ℝ × ℝ => baseLik (twoAges (exp (-40)) 128) coefficient (lognormalH q.1 1) (lognormalh q.1 1) q.2) (univ ×ˢ univ) (-u, -log (lognormalH (-u) 1 1)) := fun u pu => by
    refine twoAges_peak (I := univ) (a := -u) (Hs := fun a => lognormalH a 1) (hs := fun a => lognormalh a 1) isOpen_univ (fun a _ => lognormal_baseline one_pos) e0 (by norm_num) cont trivial ?_
    have t : Tendsto (fun a : ℝ => -a) (𝓝 (-u)) (𝓝 u) := by have := (continuous_neg (G := ℝ)).tendsto (-u); rwa [neg_neg] at this
    filter_upwards [t.eventually pu] with a h1 hne
    rw [left_of_normal, left_of_normal, neg_neg]
    have := h1 fun e => hne (by rw [← e, neg_neg])
    linarith
  refine ⟨_, _, _, _, ?_, forall_mem_insert.2 ⟨both u pu, forall_mem_singleton.2 (both u' pu')⟩⟩
  · intro e
    have := neg_injective e
    linarith [hu.2, hu'.1]

end Surpyval.PhOneCurveTwoScales

#print axioms Surpyval.PhOneCurveTwoScales.loglogistic_two_peaks
#print axioms Surpyval.PhOneCurveTwoScales.lognormal_two_peaks
