import Mathlib

/-!
# The solved Gamma: the kernel of the digamma function

`η(t) = 1 / (1 - e⁻ᵗ) - 1 / t` of `docs/proofs/gamma_direct.rst` (and of Lemma 5 of
`docs/proofs/gamma_beta_gompertz.rst`): it rises strictly, from above 1/2 to below 1, its slope is at most 1/12, and `t η'(t)` is at
most `1 / √12`.
-/

open Real Set Filter Topology

namespace Surpyval.GammaDirectKernel

/-- `η(t) = 1 / (1 - e⁻ᵗ) - 1 / t`. -/
noncomputable def eta (t : ℝ) : ℝ := 1 / (1 - exp (-t)) - 1 / t

/-- Its slope, `1 / t² - 1 / (4 sinh² (t / 2))`. -/
noncomputable def etaSlope (t : ℝ) : ℝ := 1 / t ^ 2 - 1 / (4 * sinh (t / 2) ^ 2)

/-- A function that is 0 at 0 and rises from there is above 0. -/
lemma pos_of_rises {f f' : ℝ → ℝ} (h0 : f 0 = 0) (hd : ∀ x, HasDerivAt f (f' x) x) (hp : ∀ x, 0 < x → 0 < f' x) {x : ℝ} (hx : 0 < x) :
    0 < f x := by
  have mono : StrictMonoOn f (Ici 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ici 0) (fun y _ => (hd y).continuousAt.continuousWithinAt) fun y hy => ?_
    rw [interior_Ici] at hy
    rw [(hd y).deriv]; exact hp y hy
  have := mono self_mem_Ici (mem_Ici.2 hx.le) hx
  rwa [h0] at this

/-- The chance to fail by `t` at the rate 1 is above 0. -/
lemma one_sub_exp_pos {t : ℝ} (ht : 0 < t) : 0 < 1 - exp (-t) := by
  have : exp (-t) < 1 := exp_lt_one_iff.2 (by linarith)
  linarith

lemma sinh_half_pos {t : ℝ} (ht : 0 < t) : 0 < sinh (t / 2) := sinh_pos_iff.2 (by linarith)

/-- `e⁻ᵗ / (1 - e⁻ᵗ)² = 1 / (4 sinh² (t / 2))`. -/
lemma sinh_form {t : ℝ} (ht : 0 < t) : exp (-t) / (1 - exp (-t)) ^ 2 = 1 / (4 * sinh (t / 2) ^ 2) := by
  have h1 := one_sub_exp_pos ht
  have h2 := sinh_half_pos ht
  rw [div_eq_div_iff (pow_pos h1 2).ne' (by positivity), sinh_eq]
  have a : exp (-t) = exp (-(t / 2)) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
  have b : exp (t / 2) * exp (-(t / 2)) = 1 := by rw [← exp_add]; simp
  rw [a]
  linear_combination (exp (t / 2) * exp (-(t / 2)) + 1 - 2 * exp (-(t / 2)) ^ 2) * b

lemma hasDerivAt_eta {t : ℝ} (ht : 0 < t) : HasDerivAt eta (etaSlope t) t := by
  have h1 := one_sub_exp_pos ht
  have d1 : HasDerivAt (fun t : ℝ => 1 - exp (-t)) (exp (-t)) t := by
    simpa using ((hasDerivAt_neg t).exp).const_sub 1
  have d := (d1.inv h1.ne').sub (hasDerivAt_inv ht.ne')
  have e : eta = fun t => (1 - exp (-t))⁻¹ - t⁻¹ := by funext t; simp [eta]
  rw [e]
  refine d.congr_deriv ?_
  rw [etaSlope, ← sinh_form ht]; ring

/-- The slope is above 0: `t < 2 sinh (t / 2)`. -/
lemma etaSlope_pos {t : ℝ} (ht : 0 < t) : 0 < etaSlope t := by
  have h : t / 2 < sinh (t / 2) := self_lt_sinh_iff.2 (by linarith)
  have : t ^ 2 < 4 * sinh (t / 2) ^ 2 := by nlinarith
  exact sub_pos.2 (one_div_lt_one_div_of_lt (by positivity) this)

/-- `sinh² y (3 - y²) ≤ 3 y²`, as `z = 2 y`: `(cosh z - 1) (12 - z²) < 6 z²`. -/
lemma cosh_bound {z : ℝ} (hz : 0 < z) : (cosh z - 1) * (12 - z ^ 2) < 6 * z ^ 2 := by
  have p3 : ∀ x : ℝ, 0 < x → 0 < -6 * sinh x + 6 * x * cosh x + x ^ 2 * sinh x := by
    intro x hx
    have a : 0 < x * cosh x - sinh x := by
      refine pos_of_rises (f := fun x => x * cosh x - sinh x) (f' := fun x => x * sinh x) (by simp) (fun y => ?_) (fun y hy => mul_pos hy (sinh_pos_iff.2 hy)) hx
      refine (((hasDerivAt_id y).mul (hasDerivAt_cosh y)).sub (hasDerivAt_sinh y)).congr_deriv ?_
      simp
    have b : 0 < x ^ 2 * sinh x := mul_pos (by positivity) (sinh_pos_iff.2 hx)
    linarith
  have p2 : ∀ x : ℝ, 0 < x → 0 < 10 - 10 * cosh x + x ^ 2 * cosh x + 4 * x * sinh x := by
    intro x hx
    refine pos_of_rises (f := fun x => 10 - 10 * cosh x + x ^ 2 * cosh x + 4 * x * sinh x) (by simp) (fun y => ?_) p3 hx
    have d := ((((hasDerivAt_cosh y).const_mul 10).const_sub 10).add ((hasDerivAt_pow 2 y).mul (hasDerivAt_cosh y))).add
      (((hasDerivAt_id y).const_mul 4).mul (hasDerivAt_sinh y))
    refine d.congr_deriv ?_
    simp; ring
  have p1 : ∀ x : ℝ, 0 < x → 0 < 12 * x - sinh x * (12 - x ^ 2) + 2 * x * (cosh x - 1) := by
    intro x hx
    refine pos_of_rises (f := fun x => 12 * x - sinh x * (12 - x ^ 2) + 2 * x * (cosh x - 1)) (by simp) (fun y => ?_) p2 hx
    have d := (((hasDerivAt_id y).const_mul 12).sub ((hasDerivAt_sinh y).mul ((hasDerivAt_pow 2 y).const_sub 12))).add
      (((hasDerivAt_id y).const_mul 2).mul ((hasDerivAt_cosh y).sub_const 1))
    refine d.congr_deriv ?_
    simp; ring
  have p0 : 0 < 6 * z ^ 2 - (cosh z - 1) * (12 - z ^ 2) := by
    refine pos_of_rises (f := fun x => 6 * x ^ 2 - (cosh x - 1) * (12 - x ^ 2)) (by simp) (fun y => ?_) p1 hz
    have d := ((hasDerivAt_pow 2 y).const_mul 6).sub (((hasDerivAt_cosh y).sub_const 1).mul ((hasDerivAt_pow 2 y).const_sub 12))
    refine d.congr_deriv ?_
    simp; ring
  linarith

/-- The slope is at most 1/12. -/
lemma etaSlope_le {t : ℝ} (ht : 0 < t) : etaSlope t ≤ 1 / 12 := by
  have h2 := sinh_half_pos ht
  have c := cosh_bound ht
  have e : cosh t - 1 = 2 * sinh (t / 2) ^ 2 := by
    have := cosh_two_mul (t / 2)
    have s := cosh_sq (t / 2)
    rw [show 2 * (t / 2) = t by ring] at this
    linarith
  rw [e] at c
  have h : etaSlope t - 1 / 12 = (2 * sinh (t / 2) ^ 2 * (12 - t ^ 2) - 6 * t ^ 2) / (24 * t ^ 2 * sinh (t / 2) ^ 2) := by
    unfold etaSlope; field_simp; ring
  have : etaSlope t - 1 / 12 ≤ 0 := by
    rw [h]; exact div_nonpos_of_nonpos_of_nonneg (by linarith) (by positivity)
  linarith

/-- `t η'(t)` is at most `1 / √12`. -/
lemma mul_etaSlope_le {t : ℝ} (ht : 0 < t) : t * etaSlope t ≤ 1 / √12 := by
  have hs : 0 < √12 := by positivity
  have h12 : √12 * √12 = 12 := mul_self_sqrt (by norm_num)
  rcases le_total t √12 with h | h
  · calc t * etaSlope t ≤ √12 * (1 / 12) := mul_le_mul h (etaSlope_le ht) (etaSlope_pos ht).le hs.le
      _ = 1 / √12 := by rw [eq_div_iff hs.ne']; nlinarith
  · have : etaSlope t ≤ 1 / t ^ 2 := by unfold etaSlope; have := sinh_half_pos ht; have : 0 < 1 / (4 * sinh (t / 2) ^ 2) := by positivity
                                        linarith
    calc t * etaSlope t ≤ t * (1 / t ^ 2) := by gcongr
      _ = 1 / t := by field_simp
      _ ≤ 1 / √12 := one_div_le_one_div_of_le hs h

/-- `η` rises strictly. -/
lemma strictMonoOn_eta : StrictMonoOn eta (Ioi 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun y hy => (hasDerivAt_eta hy).continuousAt.continuousWithinAt) fun y hy => ?_
  rw [interior_Ioi] at hy
  rw [(hasDerivAt_eta hy).deriv]; exact etaSlope_pos hy

lemma eta_lt_one {t : ℝ} (ht : 0 < t) : eta t < 1 := by
  have h1 := one_sub_exp_pos ht
  have h2 : 1 + t < exp t := by linarith [add_one_lt_exp ht.ne']
  have h3 : exp t * exp (-t) = 1 := by rw [← exp_add]; simp
  have h4 := exp_pos (-t)
  have : 1 / (1 - exp (-t)) < 1 + 1 / t := by
    rw [div_lt_iff₀ h1]
    have : (1 + 1 / t) * (1 - exp (-t)) - 1 = (1 - (1 + t) * exp (-t)) / t := by field_simp; ring
    have p : 0 < (1 - (1 + t) * exp (-t)) / t := div_pos (by nlinarith) ht
    linarith
  unfold eta; linarith

lemma half_lt_eta {t : ℝ} (ht : 0 < t) : 1 / 2 < eta t := by
  have h1 := one_sub_exp_pos ht
  -- `(t - 2) + (t + 2) e⁻ᵗ > 0`
  have p : 0 < (t - 2) + (t + 2) * exp (-t) := by
    refine pos_of_rises (f := fun t => (t - 2) + (t + 2) * exp (-t)) (f' := fun t => 1 - (1 + t) * exp (-t)) (by simp) (fun y => ?_) (fun y hy => ?_) ht
    · have d := ((hasDerivAt_id y).sub_const 2).add (((hasDerivAt_id y).add_const 2).mul (hasDerivAt_neg y).exp)
      refine d.congr_deriv ?_
      simp; ring
    · have h2 : 1 + y < exp y := by linarith [add_one_lt_exp hy.ne']
      have h3 : exp y * exp (-y) = 1 := by rw [← exp_add]; simp
      have h4 := exp_pos (-y)
      nlinarith
  have e : eta t - 1 / 2 = ((t - 2) + (t + 2) * exp (-t)) / (2 * t * (1 - exp (-t))) := by
    unfold eta; field_simp; ring
  have : 0 < eta t - 1 / 2 := by rw [e]; positivity
  linarith

/-- `η(t)` is at most `1/2 + t / 12`. -/
lemma eta_le_half_add {t : ℝ} (ht : 0 < t) : eta t ≤ 1 / 2 + t / 12 := by
  have h1 := one_sub_exp_pos ht
  have hs := sinh_half_pos ht
  -- `y cosh y ≤ sinh y (1 + y² / 3)`
  have a : ∀ x : ℝ, 0 < x → 0 < x * cosh x - sinh x := by
    intro x hx
    refine pos_of_rises (f := fun x => x * cosh x - sinh x) (f' := fun x => x * sinh x) (by simp) (fun y => ?_) (fun y hy => mul_pos hy (sinh_pos_iff.2 hy)) hx
    refine (((hasDerivAt_id y).mul (hasDerivAt_cosh y)).sub (hasDerivAt_sinh y)).congr_deriv ?_
    simp
  have p : ∀ x : ℝ, 0 < x → 0 < sinh x * (1 + x ^ 2 / 3) - x * cosh x := by
    intro x hx
    refine pos_of_rises (f := fun x => sinh x * (1 + x ^ 2 / 3) - x * cosh x) (f' := fun x => x / 3 * (x * cosh x - sinh x)) (by simp) (fun y => ?_)
      (fun y hy => mul_pos (by positivity) (a y hy)) hx
    refine (((hasDerivAt_sinh y).mul (((hasDerivAt_pow 2 y).div_const 3).const_add 1)).sub ((hasDerivAt_id y).mul (hasDerivAt_cosh y))).congr_deriv ?_
    simp; ring
  have e : eta t = 1 / 2 + cosh (t / 2) / (2 * sinh (t / 2)) - 1 / t := by
    have c : 1 / (1 - exp (-t)) = 1 / 2 + cosh (t / 2) / (2 * sinh (t / 2)) := by
      have x1 : exp (-t) = exp (-(t / 2)) ^ 2 := by rw [← exp_natCast_mul]; congr 1; push_cast; ring
      have x2 : exp (t / 2) * exp (-(t / 2)) = 1 := by rw [← exp_add]; simp
      have x3 : sinh (t / 2) = exp (t / 2) * (1 - exp (-t)) / 2 := by rw [sinh_eq, x1]; linear_combination (exp (-(t / 2)) / 2) * x2
      have x4 : cosh (t / 2) = exp (t / 2) * (1 + exp (-t)) / 2 := by rw [cosh_eq, x1]; linear_combination (-exp (-(t / 2)) / 2) * x2
      rw [x3, x4]; have := exp_pos (t / 2); field_simp; ring
    unfold eta; rw [c]
  have q := p (t / 2) (by linarith)
  have f : 1 / 2 + t / 12 - eta t = (sinh (t / 2) * (1 + (t / 2) ^ 2 / 3) - t / 2 * cosh (t / 2)) / (t * sinh (t / 2)) := by
    rw [e]; field_simp; ring
  have : 0 < 1 / 2 + t / 12 - eta t := by rw [f]; exact div_pos q (mul_pos ht hs)
  linarith

/-- `η(t)` is at least `1 - 1 / t`. -/
lemma one_sub_inv_le_eta {t : ℝ} (ht : 0 < t) : 1 - 1 / t ≤ eta t := by
  have h1 := one_sub_exp_pos ht
  have : 1 ≤ 1 / (1 - exp (-t)) := by rw [le_div_iff₀ h1]; linarith [exp_pos (-t)]
  unfold eta; linarith

lemma eta_pos {t : ℝ} (ht : 0 < t) : 0 < eta t := by linarith [half_lt_eta ht]

lemma abs_eta_le {t : ℝ} (ht : 0 < t) : |eta t| ≤ 1 := by rw [abs_of_pos (eta_pos ht)]; exact (eta_lt_one ht).le

lemma measurable_eta : Measurable eta := by unfold eta; fun_prop

lemma measurable_etaSlope : Measurable etaSlope := by unfold etaSlope; fun_prop

end Surpyval.GammaDirectKernel
