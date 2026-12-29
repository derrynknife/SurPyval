import SurpyvalProofs.Definitions
import SurpyvalProofs.DirectLrBoundsMembers

/-!
# The four laws of `direct_lr_bounds.rst`, and the package's families

What the page says of its densities: that of the smallest of many (`smallest`: Weibull, Gumbel, Exponential, Rayleigh), of the
greatest (`greatest`: GumbelLEV), the normal and the logistic one are above 0, continuous, bounded, log-concave and densities,
and the second slope of the log of each is below 0 everywhere. `weibull_term` ties the terms of the page to the package's
Weibull (`Definitions.lean`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.DirectLrBoundsFamilies

open DirectLrBoundsLaw DirectLrBoundsMembers

section Build

variable {G f : ℝ → ℝ} (hd : ∀ v, HasDerivAt G (f v) v) (cont : Continuous f) (pos : ∀ v, 0 < f v)
  (bot : Tendsto G atBot (𝓝 0)) (top : Tendsto G atTop (𝓝 1))

include hd cont pos bot top

/-- The slope of a function that goes from 0 to 1 is integrable. -/
lemma integrable_slope : Integrable f := by
  have mono : Monotone G := (strictMono_of_hasDerivAt_pos hd pos).monotone
  refine integrable_of_intervalIntegral_norm_bounded 1 (a := fun n : ℝ => -n) (b := fun n : ℝ => n) (l := atTop)
    (fun n => (cont.integrableOn_Icc (a := -n) (b := n)).mono_set Ioc_subset_Icc_self) tendsto_neg_atTop_atBot tendsto_id ?_
  filter_upwards [eventually_ge_atTop 0] with n hn
  have e : ∫ x in (-n)..n, ‖f x‖ = G n - G (-n) := by
    rw [← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hd x) (cont.intervalIntegrable _ _)]
    exact intervalIntegral.integral_congr fun x _ => Real.norm_of_nonneg (pos x).le
  rw [e]
  linarith [mono.ge_of_tendsto top n, mono.le_of_tendsto bot (-n)]

lemma total_slope : ∫ v, f v = 1 := by
  have := integral_of_hasDerivAt_of_tendsto hd (integrable_slope hd cont pos bot top) bot top
  simpa using this

/-- The chance to be below is the function itself. -/
lemma below_is {L : Law} (h : L.f = f) (v : ℝ) : L.F v = G v := by
  have := integral_Iic_of_hasDerivAt_of_tendsto' (a := v) (fun x _ => hd x)
    (integrable_slope hd cont pos bot top).integrableOn bot
  rw [Law.F, h, this, sub_zero]

end Build

/-! ## The smallest of many: Weibull, Gumbel, Exponential, Rayleigh -/

lemma hasDeriv_smallest (v : ℝ) : HasDerivAt (fun v => 1 - exp (-exp v)) (exp (v - exp v)) v := by
  have := ((hasDerivAt_exp v).neg.exp).const_sub 1
  refine this.congr_deriv ?_
  simp only [Pi.neg_apply]
  rw [sub_eq_add_neg, exp_add]; ring

lemma smallest_bot : Tendsto (fun v => 1 - exp (-exp v)) atBot (𝓝 0) := by
  have := (continuous_exp.tendsto _).comp tendsto_exp_atBot.neg
  simpa [Function.comp_def] using this.const_sub 1

lemma smallest_top : Tendsto (fun v => 1 - exp (-exp v)) atTop (𝓝 1) := by
  have := (tendsto_exp_neg_atTop_nhds_zero.comp tendsto_exp_atTop).const_sub (1 : ℝ)
  simpa [Function.comp_def] using this

/-- The law with the density `e^(v - e^v)`. -/
noncomputable def smallest : Law where
  f v := exp (v - exp v)
  pos v := exp_pos _
  cont := by fun_prop
  bdd := ⟨1, fun v => exp_le_one_iff.2 (by linarith [add_one_le_exp v])⟩
  logConcave := by
    simp only [log_exp]
    exact (concaveOn_id convex_univ).sub convexOn_exp
  int := integrable_slope hasDeriv_smallest (by fun_prop) (fun _ => exp_pos _) smallest_bot smallest_top
  total := total_slope hasDeriv_smallest (by fun_prop) (fun _ => exp_pos _) smallest_bot smallest_top

lemma smallest_F (v : ℝ) : smallest.F v = 1 - exp (-exp v) :=
  below_is hasDeriv_smallest (by fun_prop) (fun _ => exp_pos _) smallest_bot smallest_top rfl v

lemma smallest_S (v : ℝ) : smallest.S v = exp (-exp v) := by rw [Law.S_eq, smallest_F]; ring

/-! ## The greatest of many: GumbelLEV -/

lemma hasDeriv_greatest (v : ℝ) : HasDerivAt (fun v => exp (-exp (-v))) (exp (-v - exp (-v))) v := by
  have := (((hasDerivAt_id' v).neg.exp).neg).exp
  refine this.congr_deriv ?_
  simp only [Pi.neg_apply]
  rw [sub_eq_add_neg, exp_add]; ring

lemma greatest_bot : Tendsto (fun v => exp (-exp (-v))) atBot (𝓝 0) := by
  have := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)
  simpa [Function.comp_def] using this

lemma greatest_top : Tendsto (fun v => exp (-exp (-v))) atTop (𝓝 1) := by
  have := (continuous_exp.tendsto _).comp tendsto_exp_neg_atTop_nhds_zero.neg
  simpa [Function.comp_def] using this

/-- The law with the density `e^(-v - e^(-v))`. -/
noncomputable def greatest : Law where
  f v := exp (-v - exp (-v))
  pos v := exp_pos _
  cont := by fun_prop
  bdd := ⟨1, fun v => exp_le_one_iff.2 (by linarith [add_one_le_exp (-v)])⟩
  logConcave := by
    have := ((concaveOn_id (𝕜 := ℝ) (β := ℝ) convex_univ).sub convexOn_exp).comp_linearMap (-LinearMap.id)
    refine this.congr fun v _ => ?_
    simp
  int := integrable_slope hasDeriv_greatest (by fun_prop) (fun _ => exp_pos _) greatest_bot greatest_top
  total := total_slope hasDeriv_greatest (by fun_prop) (fun _ => exp_pos _) greatest_bot greatest_top

lemma greatest_F (v : ℝ) : greatest.F v = exp (-exp (-v)) :=
  below_is hasDeriv_greatest (by fun_prop) (fun _ => exp_pos _) greatest_bot greatest_top rfl v

/-! ## The logistic law -/

lemma hasDeriv_logistic (v : ℝ) : HasDerivAt (fun v => 1 / (1 + exp (-v))) (exp v / (1 + exp v) ^ 2) v := by
  have h1 : HasDerivAt (fun v : ℝ => 1 + exp (-v)) (-exp (-v)) v := by
    simpa using ((hasDerivAt_id' v).neg.exp).const_add 1
  have h2 := h1.inv (by positivity)
  simp only [one_div]
  refine h2.congr_deriv ?_
  have : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
  have a := exp_pos v; have b := exp_pos (-v)
  rw [div_eq_div_iff (by positivity) (by positivity)]
  linear_combination (exp v - exp (-v)) * this

lemma logistic_bot : Tendsto (fun v : ℝ => 1 / (1 + exp (-v))) atBot (𝓝 0) := by
  have : Tendsto (fun v : ℝ => 1 + exp (-v)) atBot atTop :=
    tendsto_atTop_add_const_left _ _ (tendsto_exp_atTop.comp tendsto_neg_atBot_atTop)
  simp only [one_div]
  exact this.inv_tendsto_atTop

lemma logistic_top : Tendsto (fun v : ℝ => 1 / (1 + exp (-v))) atTop (𝓝 1) := by
  have := (tendsto_exp_neg_atTop_nhds_zero.const_add (1 : ℝ)).inv₀ (by norm_num)
  simpa using this

lemma logistic_pos (v : ℝ) : 0 < exp v / (1 + exp v) ^ 2 := by positivity

lemma logistic_cont : Continuous fun v : ℝ => exp v / (1 + exp v) ^ 2 :=
  (by fun_prop : Continuous exp).div (by fun_prop) fun v => by positivity

lemma log_logistic (v : ℝ) : log (exp v / (1 + exp v) ^ 2) = v - 2 * log (1 + exp v) := by
  rw [log_div (exp_pos v).ne' (by positivity), log_exp, log_pow]; push_cast; ring

lemma hasDeriv_log_one_add (v : ℝ) : HasDerivAt (fun v => log (1 + exp v)) (1 / (1 + exp (-v))) v := by
  have h : HasDerivAt (fun o : ℝ => 1 + exp o) (exp v) v := (hasDerivAt_exp v).const_add 1
  refine (h.log (by positivity)).congr_deriv ?_
  have : exp (-v) * exp v = 1 := by rw [← exp_add]; simp
  have a := exp_pos v; have b := exp_pos (-v)
  field_simp; linarith

lemma convex_log_one_add : ConvexOn ℝ univ fun v : ℝ => log (1 + exp v) := by
  refine Monotone.convexOn_univ_of_deriv (fun o => (hasDeriv_log_one_add o).differentiableAt) ?_
  rw [show deriv (fun v : ℝ => log (1 + exp v)) = fun v => 1 / (1 + exp (-v)) from
    funext fun o => (hasDeriv_log_one_add o).deriv]
  exact (strictMono_of_hasDerivAt_pos hasDeriv_logistic logistic_pos).monotone

/-- The law with the density `e^v / (1 + e^v)²`. -/
noncomputable def logistic : Law where
  f v := exp v / (1 + exp v) ^ 2
  pos := logistic_pos
  cont := logistic_cont
  bdd := ⟨1, fun v => by
    rw [div_le_one (by positivity)]; nlinarith [exp_pos v]⟩
  logConcave := by
    simp only [log_logistic]
    exact (concaveOn_id convex_univ).sub (convex_log_one_add.smul (by norm_num : (0 : ℝ) ≤ 2))
  int := integrable_slope hasDeriv_logistic logistic_cont logistic_pos logistic_bot logistic_top
  total := total_slope hasDeriv_logistic logistic_cont logistic_pos logistic_bot logistic_top

lemma logistic_F (v : ℝ) : logistic.F v = 1 / (1 + exp (-v)) :=
  below_is hasDeriv_logistic logistic_cont logistic_pos logistic_bot logistic_top rfl v

/-! ## The normal law -/

lemma log_normal (v : ℝ) : log ((√(2 * π))⁻¹ * exp (-v ^ 2 / 2)) = -(v ^ 2 / 2) - log √(2 * π) := by
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, log_inv]; ring

/-- The law with the normal density. -/
noncomputable def normal : Law where
  f v := (√(2 * π))⁻¹ * exp (-v ^ 2 / 2)
  pos v := by positivity
  cont := by fun_prop
  bdd := ⟨(√(2 * π))⁻¹, fun v => mul_le_of_le_one_right (by positivity) (exp_le_one_iff.2 (by nlinarith [sq_nonneg v]))⟩
  logConcave := by
    simp only [log_normal]
    have h : ConvexOn ℝ univ fun v : ℝ => v ^ 2 / 2 := by
      have := (even_two.convexOn_pow (𝕜 := ℝ)).smul (by norm_num : (0 : ℝ) ≤ 1 / 2)
      refine this.congr fun v _ => ?_
      simp only [smul_eq_mul]; ring
    exact h.neg.sub (convexOn_const _ convex_univ)
  int := by
    have := ProbabilityTheory.integrable_gaussianPDFReal 0 1
    simpa [ProbabilityTheory.gaussianPDFReal_def] using this
  total := by
    have := ProbabilityTheory.integral_gaussianPDFReal_eq_one 0 (v := 1) one_ne_zero
    simpa [ProbabilityTheory.gaussianPDFReal_def] using this

/-! ## The second slope of the log is below 0 everywhere -/

lemma second {g g' g'' : ℝ → ℝ} (h1 : ∀ v, HasDerivAt g (g' v) v) (h2 : ∀ v, HasDerivAt g' (g'' v) v) (v : ℝ) :
    deriv (deriv g) v = g'' v := by
  rw [show deriv g = g' from funext fun v => (h1 v).deriv]; exact (h2 v).deriv

/-- "Each has a second slope of its log that is below 0 everywhere." -/
theorem families_bend (v : ℝ) :
    deriv (deriv fun v => log (smallest.f v)) v < 0 ∧ deriv (deriv fun v => log (greatest.f v)) v < 0 ∧
      deriv (deriv fun v => log (logistic.f v)) v < 0 ∧ deriv (deriv fun v => log (normal.f v)) v < 0 := by
  refine ⟨?_, ?_, ?_, ?_⟩
  · have e : (fun v => log (smallest.f v)) = fun v => v - exp v := funext fun v => log_exp _
    rw [e, second (g := fun v => v - exp v) (g' := fun v => 1 - exp v) (g'' := fun v => -exp v)
      (fun v => (hasDerivAt_id' v).sub (hasDerivAt_exp v)) (fun v => (hasDerivAt_exp v).const_sub 1)]
    linarith [exp_pos v]
  · have e : (fun v => log (greatest.f v)) = fun v => -v - exp (-v) := funext fun v => log_exp _
    have n : ∀ v : ℝ, HasDerivAt (fun v => exp (-v)) (-exp (-v)) v := fun v => by
      simpa using (hasDerivAt_id' v).neg.exp
    rw [e, second (g := fun v => -v - exp (-v)) (g' := fun v => -1 + exp (-v)) (g'' := fun v => -exp (-v))
      (fun v => ((hasDerivAt_id' v).neg.sub (n v)).congr_deriv (by ring)) (fun v => (n v).const_add (-1))]
    linarith [exp_pos (-v)]
  · have e : (fun v => log (logistic.f v)) = fun v => v - 2 * log (1 + exp v) := funext log_logistic
    rw [e, second (g := fun v => v - 2 * log (1 + exp v)) (g' := fun v => 1 - 2 * (1 / (1 + exp (-v)))) (g'' := fun v => -(2 * (exp v / (1 + exp v) ^ 2)))
      (fun v => (hasDerivAt_id' v).sub ((hasDeriv_log_one_add v).const_mul 2))
      (fun v => ((hasDeriv_logistic v).const_mul 2).const_sub 1)]
    linarith [logistic_pos v]
  · have e : (fun v => log (normal.f v)) = fun v => -(v ^ 2 / 2) - log √(2 * π) := funext log_normal
    rw [e, second (g := fun v => -(v ^ 2 / 2) - log √(2 * π)) (g' := fun v => -v) (g'' := fun _ => -1)
      (fun v => ((((hasDerivAt_pow 2 v).div_const 2).neg).sub_const _).congr_deriv (by simp))
      (fun v => (hasDerivAt_id' v).neg)]
    norm_num

/-! ## The package's Weibull -/

/-- One over the scale of the log of a Weibull's age is its shape, and the constant is `-beta log alpha`: the two pairs are one
to one. -/
theorem weibull_unknowns {alpha beta alpha' beta' : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (ha' : 0 < alpha')
    (h : (beta, -beta * log alpha) = (beta', -beta' * log alpha')) : alpha = alpha' ∧ beta = beta' := by
  obtain ⟨rfl, h2⟩ := Prod.mk.injEq .. ▸ h
  exact ⟨log_injOn_pos ha ha' (mul_left_cancel₀ (neg_ne_zero.2 hb.ne') h2), rfl⟩

lemma weibull_power {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    (x / alpha) ^ beta = exp (beta * log x + -beta * log alpha) := by
  rw [rpow_def_of_pos (div_pos hx ha), log_div hx.ne' ha.ne']; ring_nf

lemma weibull_surv {alpha beta x : ℝ} (ha : 0 < alpha) (hx : 0 < x) :
    surv alpha beta x = smallest.S (beta * log x + -beta * log alpha) := by
  rw [smallest_S, surv, weibull_power ha hx]

/-- The terms of the page are those of the package's Weibull, at `y = log x`, `b = beta` and `a = -beta log alpha`: a failure at
a known age but for the log of the age, which does not hang on the parameters; units still running, found failed, and failed
between two ages as they stand. -/
theorem weibull_term {alpha beta x y : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hx : 0 < x) (hxy : x < y) :
    log (dens alpha beta x) = term smallest .failed (beta * log x + -beta * log alpha) beta - log x ∧
    log (surv alpha beta x) = term smallest .running (beta * log x + -beta * log alpha) beta ∧
    log (1 - surv alpha beta x) = term smallest .found (beta * log x + -beta * log alpha) beta ∧
    log (surv alpha beta x - surv alpha beta y) =
      term smallest (.between (log y - log x)) (beta * log x + -beta * log alpha) beta := by
  have hy := hx.trans hxy
  refine ⟨?_, ?_, ?_, ?_⟩
  · have e : dens alpha beta x = beta / x * smallest.f (beta * log x + -beta * log alpha) := by
      have p : (x / alpha) ^ (beta - 1) = (x / alpha) ^ beta * (alpha / x) := by
        rw [rpow_sub_one (div_pos hx ha).ne']; field_simp
      show _ = beta / x * exp (_ - exp _)
      rw [dens, p, sub_eq_add_neg, exp_add, ← weibull_power ha hx]; field_simp
    rw [e, log_mul (div_pos hb hx).ne' (smallest.pos _).ne', log_div hb.ne' hx.ne', term]; ring
  · rw [weibull_surv ha hx, term]
  · rw [weibull_surv ha hx, term, Law.S_eq]; ring_nf
  · rw [weibull_surv ha hx, weibull_surv ha hy, term, Law.S_eq, Law.S_eq]; ring_nf

end Surpyval.DirectLrBoundsFamilies

#print axioms Surpyval.DirectLrBoundsFamilies.smallest
#print axioms Surpyval.DirectLrBoundsFamilies.greatest
#print axioms Surpyval.DirectLrBoundsFamilies.logistic
#print axioms Surpyval.DirectLrBoundsFamilies.normal
#print axioms Surpyval.DirectLrBoundsFamilies.families_bend
#print axioms Surpyval.DirectLrBoundsFamilies.weibull_unknowns
#print axioms Surpyval.DirectLrBoundsFamilies.weibull_term
