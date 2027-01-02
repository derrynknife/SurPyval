import Mathlib

open Real Set

/-- `sinh x / x` does not fall on the positive half line. -/
lemma sinh_slope {x y : ℝ} (hx : 0 < x) (hxy : x ≤ y) : y * sinh x ≤ x * sinh y := by
  have hy : 0 < y := lt_of_lt_of_le hx hxy
  have hc : ConvexOn ℝ (Ici (0:ℝ)) sinh := by
    apply convexOn_of_deriv2_nonneg (convex_Ici 0) continuous_sinh.continuousOn
      differentiable_sinh.differentiableOn
    · rw [Real.deriv_sinh]; exact differentiable_cosh.differentiableOn
    · intro t ht
      rw [interior_Ici] at ht
      simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id,
        Real.deriv_sinh, Real.deriv_cosh]
      exact (sinh_pos_iff.mpr ht).le
  have h := hc.2 (mem_Ici.mpr hy.le) (mem_Ici.mpr (le_refl (0:ℝ)))
    (div_nonneg hx.le hy.le) (sub_nonneg.mpr ((div_le_one hy).mpr hxy)) (by ring)
  simp only [smul_eq_mul, sinh_zero, mul_zero, add_zero] at h
  rw [div_mul_cancel₀ x hy.ne'] at h
  calc y * sinh x ≤ y * (x / y * sinh y) := by gcongr
    _ = x * sinh y := by field_simp

/-- the slope in the rate of `log (1 - exp (-(d * r)))` -/
noncomputable def rateSlope (d r : ℝ) : ℝ := d / (exp (d * r) - 1)

lemma exp_sub_one_pos {d r : ℝ} (hd : 0 < d) (hr : 0 < r) : 0 < exp (d * r) - 1 := by
  have := add_one_lt_exp (mul_pos hd hr).ne'; nlinarith [mul_pos hd hr]

lemma hasDeriv_rateSlope {d r : ℝ} (hd : 0 < d) (hr : 0 < r) :
    HasDerivAt (rateSlope d) (-(d / (2 * sinh (d * r / 2))) ^ 2) r := by
  have hp := exp_sub_one_pos hd hr
  have h1 : HasDerivAt (fun r => exp (d * r) - 1) (exp (d * r) * d) r := by
    simpa using (((hasDerivAt_id r).const_mul d).exp).sub_const 1
  have h2 := (hasDerivAt_const r d).div h1 hp.ne'
  have hs : 0 < sinh (d * r / 2) := sinh_pos_iff.mpr (by positivity)
  have key : (2 * sinh (d * r / 2)) ^ 2 * exp (d * r) = (exp (d * r) - 1) ^ 2 := by
    have e1 : exp (d * r) = exp (d * r / 2) * exp (d * r / 2) := by rw [← exp_add]; ring_nf
    have e2 : exp (d * r / 2) * exp (-(d * r / 2)) = 1 := by rw [← exp_add]; simp
    rw [sinh_eq, e1]
    have : (2 * ((exp (d * r / 2) - exp (-(d * r / 2))) / 2)) * exp (d * r / 2)
        = exp (d * r / 2) * exp (d * r / 2) - 1 := by linear_combination -e2
    rw [← this]; ring
  have h3 : HasDerivAt (rateSlope d)
      ((0 * (exp (d * r) - 1) - d * (exp (d * r) * d)) / (exp (d * r) - 1) ^ 2) r := h2
  refine h3.congr_deriv ?_
  rw [← key]; field_simp; ring

/-- A narrower range never has the smaller fall of the slope. -/
lemma fall_le {d D r : ℝ} (hd : 0 < d) (hdD : d ≤ D) (hr : 0 < r) :
    (D / (2 * sinh (D * r / 2))) ^ 2 ≤ (d / (2 * sinh (d * r / 2))) ^ 2 := by
  have hD : 0 < D := lt_of_lt_of_le hd hdD
  have s1 : 0 < sinh (d * r / 2) := sinh_pos_iff.mpr (by positivity)
  have s2 : 0 < sinh (D * r / 2) := sinh_pos_iff.mpr (by positivity)
  have h := sinh_slope (x := d * r / 2) (y := D * r / 2) (by positivity) (by gcongr)
  have : D * sinh (d * r / 2) ≤ d * sinh (D * r / 2) := by
    have h' : (r / 2) * (D * sinh (d * r / 2)) ≤ (r / 2) * (d * sinh (D * r / 2)) := by
      linarith [h]
    exact le_of_mul_le_mul_left h' (by positivity)
  gcongr ?_ ^ 2
  rw [div_le_div_iff₀ (by positivity) (by positivity)]
  linarith

/-- the log of the chance of a stretch of length `d`, seen from its start -/
lemma hasDeriv_logMass {d r : ℝ} (hd : 0 < d) (hr : 0 < r) :
    HasDerivAt (fun r => log (1 - exp (-(d * r)))) (rateSlope d r) r := by
  have hp := exp_sub_one_pos hd hr
  have he : exp (-(d * r)) * exp (d * r) = 1 := by rw [← exp_add]; simp
  have hq : 0 < 1 - exp (-(d * r)) := by
    have : exp (-(d * r)) < 1 := by rw [exp_lt_one_iff]; nlinarith [mul_pos hd hr]
    linarith
  have h1 : HasDerivAt (fun r => 1 - exp (-(d * r))) (exp (-(d * r)) * d) r := by
    have := (((hasDerivAt_id r).const_mul d).neg.exp).const_sub 1
    simpa using this
  have h2 := h1.log hq.ne'
  convert h2 using 1
  unfold rateSlope
  rw [div_eq_div_iff hp.ne' hq.ne']
  linear_combination (-d) * he

/-- **One unit.** Its cumulative hazard at rate 1 is known to be between `a` and `b`, and it was
only seen because it is between `l` and `u`. The log of that chance is concave in the rate. -/
theorem row_concave {l a b u : ℝ} (hla : l ≤ a) (hab : a < b) (hbu : b ≤ u) :
    ConcaveOn ℝ (Ioi 0) (fun r => log ((exp (-(a * r)) - exp (-(b * r))) /
      (exp (-(l * r)) - exp (-(u * r))))) := by
  have hd : 0 < b - a := sub_pos.mpr hab
  have hD : 0 < u - l := by linarith
  have key : ConcaveOn ℝ (Ioi 0) (fun r => (l - a) * r +
      (log (1 - exp (-((b - a) * r))) - log (1 - exp (-((u - l) * r))))) := by
    have d1 : ∀ r ∈ Ioi (0:ℝ), HasDerivAt (fun r => (l - a) * r +
        (log (1 - exp (-((b - a) * r))) - log (1 - exp (-((u - l) * r)))))
        ((l - a) + (rateSlope (b - a) r - rateSlope (u - l) r)) r := by
      intro r hr
      have h0 : HasDerivAt (fun r : ℝ => (l - a) * r) (l - a) r := by
        simpa using (hasDerivAt_id r).const_mul (l - a)
      exact h0.add ((hasDeriv_logMass hd hr).sub (hasDeriv_logMass hD hr))
    have d2 : ∀ r ∈ Ioi (0:ℝ), HasDerivAt
        (fun r => (l - a) + (rateSlope (b - a) r - rateSlope (u - l) r))
        (-((b - a) / (2 * sinh ((b - a) * r / 2))) ^ 2 -
          -((u - l) / (2 * sinh ((u - l) * r / 2))) ^ 2) r := by
      intro r hr
      exact ((hasDeriv_rateSlope hd hr).sub (hasDeriv_rateSlope hD hr)).const_add (l - a)
    apply concaveOn_of_hasDerivWithinAt2_nonpos (convex_Ioi 0)
      (f' := fun r => (l - a) + (rateSlope (b - a) r - rateSlope (u - l) r))
      (f'' := fun r => -((b - a) / (2 * sinh ((b - a) * r / 2))) ^ 2 -
          -((u - l) / (2 * sinh ((u - l) * r / 2))) ^ 2)
    · exact fun r hr => (d1 r hr).continuousAt.continuousWithinAt
    · intro r hr; rw [interior_Ioi] at hr ⊢; exact (d1 r hr).hasDerivWithinAt
    · intro r hr; rw [interior_Ioi] at hr ⊢; exact (d2 r hr).hasDerivWithinAt
    · intro r hr
      rw [interior_Ioi] at hr
      have := fall_le (r := r) hd (show b - a ≤ u - l by linarith) hr
      linarith
  refine key.congr ?_
  intro r hr
  have hr' : (0:ℝ) < r := hr
  have pos : ∀ d : ℝ, 0 < d → 0 < 1 - exp (-(d * r)) := by
    intro d hd'
    have : exp (-(d * r)) < 1 := by rw [exp_lt_one_iff]; nlinarith [mul_pos hd' hr']
    linarith
  have e : ∀ p q : ℝ, exp (-(p * r)) - exp (-(q * r)) =
      exp (-(p * r)) * (1 - exp (-((q - p) * r))) := by
    intro p q; rw [mul_sub, mul_one, ← exp_add]; ring_nf
  simp only
  rw [e a b, e l u, log_div (mul_ne_zero (exp_ne_zero _) (pos _ hd).ne')
    (mul_ne_zero (exp_ne_zero _) (pos _ hD).ne'), log_mul (exp_ne_zero _) (pos _ hd).ne',
    log_mul (exp_ne_zero _) (pos _ hD).ne', log_exp, log_exp]
  ring

#print axioms row_concave
