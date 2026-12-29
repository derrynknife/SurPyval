import SurpyvalProofs.FrailtyInspected
import SurpyvalProofs.FrailtyRule
import SurpyvalProofs.FrailtyTilt

/-!
# The trapezoid rule for the likelihood of a group with units inspected

Lemma 5 of `docs/proofs/frailty.rst`.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyInspected Surpyval.FrailtyTrapezoid Surpyval.FrailtyRule Surpyval.FrailtyTilt

namespace Surpyval.FrailtyRuleInspected

variable {κ ι γ : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [DecidableEq γ]

/-- The likelihood of a unit at a complex frailty. -/
noncomputable def clik (φ : κ → ℝ) (z : ℂ) : Unit κ → ℂ
  | .failed y o => z * (exp (level φ y o) : ℝ) * Complex.exp (-(z * (exp (level φ y o) : ℝ)))
  | .running y o => Complex.exp (-(z * (exp (level φ y o) : ℝ)))
  | .between yL oL yR oR =>
      Complex.exp (-(z * (exp (level φ yL oL) : ℝ))) - Complex.exp (-(z * (exp (level φ yR oR) : ℝ)))
  | .foundFailed yR oR => 1 - Complex.exp (-(z * (exp (level φ yR oR) : ℝ)))

/-- 0 for a unit still running, and 1 for a failure or a unit inspected. -/
def seen : Unit κ → ℕ
  | .running _ _ => 0
  | _ => 1

lemma clik_real (φ : κ → ℝ) (u : ℝ) (x : Unit κ) : clik φ u x = (x.lik φ u : ℝ) := by
  cases x <;> simp [clik, Unit.lik]

lemma clik_differentiable (φ : κ → ℝ) (x : Unit κ) : Differentiable ℂ fun z => clik φ z x := by
  cases x <;> simp only [clik] <;> fun_prop

/-- The difference of two exponentials at a complex number is at most that at its real part, times the ratio of
the sizes. -/
lemma sub_exp_le {A B : ℝ} (hAB : A ≤ B) {z : ℂ} (hz : 0 < z.re) :
    ‖Complex.exp (-(z * A)) - Complex.exp (-(z * B))‖ ≤ ‖z‖ / z.re * (exp (-(z.re * A)) - exp (-(z.re * B))) := by
  have z0 : z ≠ 0 := by rintro rfl; simp at hz
  have d1 (t : ℝ) : HasDerivAt (fun t : ℝ => -Complex.exp (-(z * t))) (z * Complex.exp (-(z * t))) t := by
    have := (((Complex.ofRealCLM.hasDerivAt (x := t)).const_mul z).fun_neg.cexp).fun_neg
    refine this.congr_deriv ?_
    simp; ring
  have d2 (t : ℝ) : HasDerivAt (fun t : ℝ => -(‖z‖ / z.re * exp (-(z.re * t)))) (‖z‖ * exp (-(z.re * t))) t := by
    have := ((((hasDerivAt_id' t).const_mul z.re).fun_neg.exp).const_mul (‖z‖ / z.re)).fun_neg
    refine this.congr_deriv ?_
    field_simp
  have e1 := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := A) (b := B) (fun t _ => d1 t)
    ((by fun_prop : Continuous fun t : ℝ => z * Complex.exp (-(z * t))).intervalIntegrable _ _)
  have e2 := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := A) (b := B) (fun t _ => d2 t)
    ((by fun_prop : Continuous fun t : ℝ => ‖z‖ * exp (-(z.re * t))).intervalIntegrable _ _)
  have h := intervalIntegral.norm_integral_le_integral_norm (f := fun t : ℝ => z * Complex.exp (-(z * t)))
    (μ := volume) hAB
  have e3 : ∫ t in A..B, ‖z * Complex.exp (-(z * t))‖ = ∫ t in A..B, ‖z‖ * exp (-(z.re * t)) := by
    refine intervalIntegral.integral_congr fun t _ => ?_
    simp only [norm_mul, Complex.norm_exp]; congr 2; simp
  rw [e3, e1, e2] at h
  calc _ = ‖-Complex.exp (-(z * B)) - -Complex.exp (-(z * A))‖ := by congr 1; ring
    _ ≤ _ := h
    _ = _ := by ring

/-- The size of a unit's likelihood at `u exp (i y)` is at most that at `u cos y`, times `1 / cos y` for a
failure or a unit inspected. -/
lemma clik_le {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) {z : ℂ} (hz : 0 < z.re) :
    ‖clik φ z x‖ ≤ (‖z‖ / z.re) ^ seen x * x.lik φ z.re := by
  have ne (H : ℝ) : ‖Complex.exp (-(z * H))‖ = exp (-(z.re * H)) := by rw [Complex.norm_exp]; congr 1; simp
  cases x with
  | failed y o =>
    simp only [clik, seen, Unit.lik, pow_one]
    rw [norm_mul, norm_mul, ne, Complex.norm_real, Real.norm_of_nonneg (exp_pos _).le]
    refine le_of_eq ?_; field_simp
  | running y o => simp only [clik, seen, Unit.lik, pow_zero, one_mul]; exact (ne _).le
  | between yL oL yR oR =>
    simp only [clik, seen, Unit.lik, pow_one]
    exact sub_exp_le (exp_le_exp.mpr (hx φ hφ).le) hz
  | foundFailed yR oR =>
    simp only [clik, seen, Unit.lik, pow_one]
    simpa using sub_exp_le (A := 0) (exp_pos (level φ yR oR)).le hz

variable (d : Inspected κ ι γ)

/-- The likelihood of a group at a complex frailty. -/
noncomputable def groupLik (φ : κ → ℝ) (g : γ) (z : ℂ) : ℂ := ∏ i with d.group i = g, clik φ z (d.unit i)

/-- `m`: the failures and the units inspected of a group. -/
def number (g : γ) : ℕ := ∑ i with d.group i = g, seen (d.unit i)

lemma groupLik_real (φ : κ → ℝ) (g : γ) (u : ℝ) : groupLik d φ g u = (d.lik φ g u : ℝ) := by
  simp [groupLik, Inspected.lik, clik_real]

lemma groupLik_differentiable (φ : κ → ℝ) (g : γ) : Differentiable ℂ (groupLik d φ g) := by
  unfold groupLik
  exact Differentiable.fun_finsetProd fun i _ => clik_differentiable φ _

variable {d}

lemma groupLik_le (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {z : ℂ} (hz : 0 < z.re) :
    ‖groupLik d φ g z‖ ≤ (‖z‖ / z.re) ^ number d g * d.lik φ g z.re := by
  unfold groupLik Inspected.lik number
  rw [norm_prod, ← Finset.prod_pow_eq_pow_sum, ← Finset.prod_mul_distrib]
  exact Finset.prod_le_prod₀ (fun i _ => norm_nonneg _) fun i _ => clik_le (hd i) hφ hz

/-- On the line at the height `b`. -/
lemma groupLik_exp (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) (x : ℝ) {b : ℝ} (hb : 0 < cos b) :
    ‖groupLik d φ g (Complex.exp (x + b * Complex.I))‖ ≤ (cos b)⁻¹ ^ number d g * d.lik φ g (exp x * cos b) := by
  have e1 : (Complex.exp (x + b * Complex.I)).re = exp x * cos b := by
    rw [Complex.exp_re]; simp
  have e2 : ‖Complex.exp (x + b * Complex.I)‖ = exp x := by rw [Complex.norm_exp]; simp
  have h := groupLik_le hd hφ g (z := Complex.exp (x + b * Complex.I)) (by rw [e1]; positivity)
  rw [e1, e2] at h
  have : exp x / (exp x * cos b) = (cos b)⁻¹ := by field_simp
  rwa [this] at h

lemma cos_low {b : ℝ} {D : ℝ} (hD : D ≤ 1) (hb : |b| ≤ D) : cos D ≤ cos b ∧ 0 < cos D := by
  have hp := pi_gt_three
  have h0 := abs_nonneg b
  refine ⟨?_, cos_pos_of_mem_Ioo ⟨by linarith, by linarith⟩⟩
  rw [← cos_abs b]
  exact cos_le_cos_of_nonneg_of_le_pi h0 (by linarith) hb

/-- Anywhere in the strip of the height 1 the size is bounded. -/
lemma groupLik_bounded (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) (x : ℝ) {b D : ℝ} (hD : D ≤ 1)
    (hb : |b| ≤ D) : ‖groupLik d φ g (Complex.exp (x + b * Complex.I))‖ ≤ (cos D)⁻¹ ^ number d g := by
  obtain ⟨h1, h2⟩ := cos_low hD hb
  have h3 := h2.trans_le h1
  have h4 : 0 < exp x * cos b := by positivity
  have h5 : d.lik φ g (exp x * cos b) ≤ 1 := by
    unfold Inspected.lik
    exact Finset.prod_le_one₀ (fun i _ => (Unit.lik_pos (hd i) hφ h4).le) fun i _ => (d.unit i).lik_le_one h4
  calc _ ≤ _ := groupLik_exp hd hφ g x h3
    _ ≤ (cos b)⁻¹ ^ number d g * 1 := by gcongr
    _ ≤ _ := by rw [mul_one]; gcongr

/-! ## The integrands -/

/-- The integrand of a gamma frailty in `w = log u`. -/
noncomputable def gammaF (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) (ν w : ℝ) : ℝ :=
  d.lik φ g (exp w) * exp (ν * (w - exp w))

/-- The integrand of a lognormal frailty in `w = log u`. -/
noncomputable def lognormalF (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) (ν w : ℝ) : ℝ :=
  d.lik φ g (exp w) * exp (-(ν / 2 * w ^ 2))

lemma lik_exp_pos (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) (w : ℝ) : 0 < d.lik φ g (exp w) :=
  (d.likely hd hφ g).pos _ (exp_pos w)

/-- The log of the likelihood of a group is concave in the log of the frailty. -/
lemma log_lik_concave (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) :
    ConcaveOn ℝ univ fun w => log (d.lik φ g (exp w)) := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  rcases ha.eq_or_lt with rfl | ha
  · rw [show b = 1 by linarith]; simp
  rcases hb.eq_or_lt with rfl | hb
  · rw [show a = 1 by linarith]; simp
  unfold Inspected.lik
  simp only [smul_eq_mul]
  rw [log_prod fun i _ => (Unit.lik_pos (hd i) hφ (exp_pos _)).ne',
    log_prod fun i _ => (Unit.lik_pos (hd i) hφ (exp_pos _)).ne',
    log_prod fun i _ => (Unit.lik_pos (hd i) hφ (exp_pos _)).ne',
    Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_le_sum fun i _ => ?_
  have := Unit.log_lik_mean (hd i) hφ hφ ha hb hab x y
  rwa [← add_smul, hab, one_smul] at this

lemma log_lik_continuous (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) :
    Continuous fun w => log (d.lik φ g (exp w)) := by
  refine Continuous.log ?_ fun w => (lik_exp_pos hd hφ g w).ne'
  unfold Inspected.lik
  exact continuous_finsetProd _ fun i _ => ((d.unit i).lik_continuous φ).comp continuous_exp

/-! ## Lemma 5, the gamma -/

lemma im_le {z : ℂ} : (Complex.exp z = Complex.exp (z.re + z.im * Complex.I)) := by rw [Complex.re_add_im]

lemma gammaF_falls (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν D : ℝ} (hν : 0 < ν)
    (hD : D ≤ 1) (hD0 : 0 < D) : FallsOff (fun z => groupLik d φ g (Complex.exp z) *
      Complex.exp (ν * (z - Complex.exp z))) D := by
  obtain ⟨-, hc⟩ := cos_low (b := 0) hD (by simpa using hD0.le)
  refine ⟨(cos D)⁻¹ ^ number d g * exp (ν * (2 * |log (2 / cos D)|)), ν, hν, fun z hz => ?_⟩
  have h1 := groupLik_bounded hd hφ g z.re hD hz
  rw [Complex.re_add_im] at h1
  obtain ⟨h2, -⟩ := cos_low hD hz
  rw [norm_mul, mul_assoc]
  refine mul_le_mul h1 ?_ (norm_nonneg _) (by positivity)
  rw [Complex.norm_exp, ← exp_add]
  refine exp_le_exp.mpr ?_
  have e : ((ν : ℂ) * (z - Complex.exp z)).re = ν * (z.re - exp z.re * cos z.im) := by
    rw [Complex.re_ofReal_mul, Complex.sub_re, Complex.exp_re]
  rw [e]
  have h3 : z.re - exp z.re * cos z.im ≤ 2 * |log (2 / cos D)| - |z.re| := by
    have h4 : exp z.re * cos D ≤ exp z.re * cos z.im := by gcongr
    have h5 := le_abs_self (log (2 / cos D))
    rcases le_total 0 z.re with h | h
    · rw [abs_of_nonneg h]
      have h6 := add_one_le_exp (z.re - log (2 / cos D))
      rw [exp_sub, exp_log (by positivity)] at h6
      have : exp z.re / (2 / cos D) = exp z.re * cos D / 2 := by field_simp
      linarith
    · rw [abs_of_nonpos h]
      have : 0 < exp z.re * cos D := by positivity
      have := abs_nonneg (log (2 / cos D))
      linarith
  have := mul_le_mul_of_nonneg_left h3 hν.le
  linarith

lemma gammaF_real (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) (ν x : ℝ) : groupLik d φ g (Complex.exp x) *
    Complex.exp (ν * (x - Complex.exp x)) = (gammaF d φ g ν x : ℝ) := by
  rw [← Complex.ofReal_exp, groupLik_real, ← Complex.ofReal_sub, ← Complex.ofReal_mul, ← Complex.ofReal_exp,
    ← Complex.ofReal_mul, gammaF]

lemma gammaF_integrable (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν : ℝ} (hν : 0 < ν) :
    Integrable (gammaF d φ g ν) := by
  have hdiff : Differentiable ℂ fun z => groupLik d φ g (Complex.exp z) * Complex.exp (ν * (z - Complex.exp z)) :=
    ((groupLik_differentiable d φ g).comp Complex.differentiable_exp).mul (by fun_prop)
  have := (line_integrable hdiff.differentiableOn (gammaF_falls hd hφ g hν le_rfl one_pos) (b := 0) (by simp)).re
  refine this.congr (ae_of_all _ fun x => ?_)
  simp only [Complex.ofReal_zero, zero_mul, add_zero]
  rw [gammaF_real]; simp

/-- The integral of the size along an edge of the strip. -/
lemma gammaF_edge (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν b D : ℝ} (hν : 0 < ν)
    (hD : D ≤ 1) (hD0 : 0 < D) (hb : |b| = D) :
    ∫ x : ℝ, ‖groupLik d φ g (Complex.exp (x + b * Complex.I)) *
      Complex.exp (ν * ((x + b * Complex.I) - Complex.exp (x + b * Complex.I)))‖ ≤
      exp (0.62 * D ^ 2 * (number d g + ν)) * ∫ w, gammaF d φ g ν w := by
  obtain ⟨-, hc⟩ := cos_low (b := 0) hD (by simpa using hD0.le)
  have cb : cos b = cos D := by rw [← hb, cos_abs]
  have hdiff : Differentiable ℂ fun z => groupLik d φ g (Complex.exp z) * Complex.exp (ν * (z - Complex.exp z)) :=
    ((groupLik_differentiable d φ g).comp Complex.differentiable_exp).mul (by fun_prop)
  have fall := gammaF_falls hd hφ g hν hD hD0
  have iI := gammaF_integrable hd hφ g hν
  set δ := -log (cos D) with hδ
  have eδ : exp δ = (cos D)⁻¹ := by rw [hδ, exp_neg, exp_log hc]
  have bδ : δ ≤ 0.62 * D ^ 2 := by
    have := log_le_log (exp_pos _) (cos_ge_exp hD0.le hD)
    rw [log_exp] at this; linarith
  have pt (x : ℝ) : ‖groupLik d φ g (Complex.exp (x + b * Complex.I)) *
      Complex.exp (ν * ((x + b * Complex.I) - Complex.exp (x + b * Complex.I)))‖ ≤
      exp (δ * (number d g + ν)) * gammaF d φ g ν (x - δ) := by
    rw [norm_mul]
    have h1 := groupLik_exp hd hφ g x (b := b) (by rw [cb]; exact hc)
    have e1 : exp x * cos b = exp (x - δ) := by rw [exp_sub, eδ, cb, div_inv_eq_mul]
    have e2 : ‖Complex.exp (ν * ((x + b * Complex.I) - Complex.exp (x + b * Complex.I)))‖ =
        exp (ν * δ) * exp (ν * ((x - δ) - exp (x - δ))) := by
      rw [Complex.norm_exp, ← exp_add, Complex.re_ofReal_mul, Complex.sub_re, Complex.exp_re]
      congr 1
      have : (x + b * Complex.I : ℂ).re = x := by simp
      have h2 : (x + b * Complex.I : ℂ).im = b := by simp
      rw [this, h2, e1]; ring
    rw [e1, cb, ← eδ, ← exp_natCast_mul] at h1
    rw [e2]
    calc _ ≤ exp (number d g * δ) * d.lik φ g (exp (x - δ)) * (exp (ν * δ) * exp (ν * ((x - δ) - exp (x - δ)))) := by
          gcongr
      _ = _ := by
          rw [gammaF, show δ * (number d g + ν) = number d g * δ + ν * δ by ring, exp_add]; ring
  have i1 := line_integrable hdiff.differentiableOn fall hb.le
  refine (integral_mono i1.norm ((iI.comp_sub_right δ).const_mul _) pt).trans ?_
  rw [integral_const_mul, integral_sub_right_eq_self (gammaF d φ g ν) δ]
  have : 0 ≤ ∫ w, gammaF d φ g ν w := integral_nonneg fun w => (mul_pos (lik_exp_pos hd hφ g w) (exp_pos _)).le
  gcongr

/-- **Lemma 5** of `frailty.rst`, the gamma. *(The integral, units inspected.)* With `m` the failures and the
units inspected of the group, `K = m + ν` and `h ≤ min (0.33 / √K) 0.12`, the trapezoid rule with the step `h`
over the whole line, wherever its points begin, is off by less than `3 exp (-45)` of the integral. -/
theorem gamma_rule (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν h : ℝ} (hν : 0 < ν) (hh : 0 < h)
    (h1 : h ≤ 0.33 / √(number d g + ν)) (h2 : h ≤ 0.12) (c : ℝ) :
    (Summable fun k : ℤ => gammaF d φ g ν (c + k * h)) ∧
    |h * ∑' k : ℤ, gammaF d φ g ν (c + k * h) - ∫ w, gammaF d φ g ν w| <
      3 * exp (-45) * ∫ w, gammaF d φ g ν w := by
  have hK : 0 < (number d g : ℝ) + ν := by positivity
  obtain ⟨D, D0, D1, n1, -⟩ := step_number hK hh h1 h2
  have hdiff : Differentiable ℂ fun z => groupLik d φ g (Complex.exp z) * Complex.exp (ν * (z - Complex.exp z)) :=
    ((groupLik_differentiable d φ g).comp Complex.differentiable_exp).mul (by fun_prop)
  have fall := gammaF_falls hd hφ g hν D1 D0
  have iI := gammaF_integrable hd hφ g hν
  have pos : 0 < ∫ w, gammaF d φ g ν w := by
    refine (integral_pos_iff_support_of_nonneg (fun w => (mul_pos (lik_exp_pos hd hφ g w) (exp_pos _)).le) iI).mpr ?_
    have : (Function.support fun w => d.lik φ g (exp w) * exp (ν * (w - exp w))) = univ :=
      eq_univ_of_forall fun w => (mul_pos (lik_exp_pos hd hφ g w) (exp_pos _)).ne'
    rw [this]; simp
  obtain ⟨s, r⟩ := real_rule D0 hh (gammaF_real d φ g ν) hdiff fall
    (gammaF_edge hd hφ g hν D1 D0 (abs_of_pos D0))
    (by
      have := gammaF_edge hd hφ g hν D1 D0 (b := -D) (by rw [abs_neg, abs_of_pos D0])
      simpa [sub_eq_add_neg] using this) c
  refine ⟨s, r.trans_lt ?_⟩
  rw [← mul_assoc]
  refine mul_lt_mul_of_pos_right (leave (by norm_num) (by positivity) ?_) pos
  have : 0 ≤ 0.62 * D ^ 2 * √(number d g + ν) := by positivity
  linarith

/-! ## Lemma 5, the lognormal -/

lemma lognormalF_falls (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν D : ℝ} (hν : 0 < ν)
    (hD : D ≤ 1) (hD0 : 0 < D) : FallsOff (fun z => groupLik d φ g (Complex.exp z) *
      Complex.exp (-(ν / 2 * z ^ 2))) D := by
  obtain ⟨-, hc⟩ := cos_low (b := 0) hD (by simpa using hD0.le)
  refine ⟨(cos D)⁻¹ ^ number d g * exp ν, ν, hν, fun z hz => ?_⟩
  have h1 := groupLik_bounded hd hφ g z.re hD hz
  rw [Complex.re_add_im] at h1
  rw [norm_mul, mul_assoc]
  refine mul_le_mul h1 ?_ (norm_nonneg _) (by positivity)
  rw [Complex.norm_exp, ← exp_add]
  refine exp_le_exp.mpr ?_
  have e : (-((ν : ℂ) / 2 * z ^ 2)).re = -(ν / 2 * (z.re ^ 2 - z.im ^ 2)) := by
    rw [Complex.neg_re, show (ν : ℂ) / 2 = ((ν / 2 : ℝ) : ℂ) by push_cast; ring, Complex.re_ofReal_mul, sq z,
      Complex.mul_re]; ring
  rw [e]
  have h3 : z.im ^ 2 ≤ 1 := by rw [← sq_abs]; nlinarith [abs_nonneg z.im]
  have h4 : 2 * |z.re| ≤ z.re ^ 2 + 1 := by rw [← sq_abs]; nlinarith [sq_nonneg (|z.re| - 1)]
  nlinarith

lemma lognormalF_real (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) (ν x : ℝ) : groupLik d φ g (Complex.exp x) *
    Complex.exp (-(ν / 2 * (x : ℂ) ^ 2)) = (lognormalF d φ g ν x : ℝ) := by
  rw [← Complex.ofReal_exp, groupLik_real, lognormalF]; push_cast; rfl

lemma lognormalF_integrable (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν : ℝ} (hν : 0 < ν) :
    Integrable (lognormalF d φ g ν) := by
  have hdiff : Differentiable ℂ fun z : ℂ => groupLik d φ g (Complex.exp z) * Complex.exp (-(ν / 2 * z ^ 2)) :=
    ((groupLik_differentiable d φ g).comp Complex.differentiable_exp).mul (by fun_prop)
  have := (line_integrable hdiff.differentiableOn (lognormalF_falls hd hφ g hν le_rfl one_pos) (b := 0) (by simp)).re
  refine this.congr (ae_of_all _ fun x => ?_)
  simp only [Complex.ofReal_zero, zero_mul, add_zero]
  rw [lognormalF_real]; simp

lemma lognormalF_exp (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) (ν w : ℝ) :
    lognormalF d φ g ν w = exp (log (d.lik φ g (exp w)) - ν / 2 * w ^ 2) := by
  rw [sub_eq_add_neg, exp_add, exp_log (lik_exp_pos hd hφ g w), lognormalF]

/-- The integral of the size along an edge of the strip. `w₀` is the highest point of the integrand. -/
lemma lognormalF_edge (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν b D w₀ : ℝ} (hν : 0 < ν)
    (hD : D ≤ 1) (hD0 : 0 < D) (hb : |b| = D) (hw : ∀ w, lognormalF d φ g ν w ≤ lognormalF d φ g ν w₀) :
    ∫ x : ℝ, ‖groupLik d φ g (Complex.exp (x + b * Complex.I)) *
      Complex.exp (-(ν / 2 * (x + b * Complex.I) ^ 2))‖ ≤
      exp (0.62 * D ^ 2 * (number d g + ν + ν * max (-w₀) 0 + √ν)) * ∫ w, lognormalF d φ g ν w := by
  obtain ⟨-, hc⟩ := cos_low (b := 0) hD (by simpa using hD0.le)
  have cb : cos b = cos D := by rw [← hb, cos_abs]
  have hdiff : Differentiable ℂ fun z : ℂ => groupLik d φ g (Complex.exp z) * Complex.exp (-(ν / 2 * z ^ 2)) :=
    ((groupLik_differentiable d φ g).comp Complex.differentiable_exp).mul (by fun_prop)
  have fall := lognormalF_falls hd hφ g hν hD hD0
  set δ := -log (cos D) with hδ
  have eδ : exp δ = (cos D)⁻¹ := by rw [hδ, exp_neg, exp_log hc]
  have bδ : δ ≤ 0.62 * D ^ 2 := by
    have := log_le_log (exp_pos _) (cos_ge_exp hD0.le hD)
    rw [log_exp] at this; linarith
  have δ0 : 0 ≤ δ := by
    have := log_nonpos hc.le (cos_le_one D); linarith
  set p : ℝ → ℝ := fun w => log (d.lik φ g (exp w)) with hp
  have hw' : ∀ w, p w - ν / 2 * w ^ 2 ≤ p w₀ - ν / 2 * w₀ ^ 2 := fun w => by
    have := hw w
    rw [lognormalF_exp hd hφ, lognormalF_exp hd hφ] at this
    exact exp_le_exp.mp this
  have tilt := gauss_shift_le (log_lik_concave hd hφ g) (log_lik_continuous hd hφ g) hν hw' δ0
  have i2 : Integrable fun x => exp (p x - ν / 2 * (x + δ) ^ 2) := by
    refine ((gauss_tilt_integrable hν (-(ν * δ))).const_mul (exp (-(ν / 2 * δ ^ 2)))).mono'
      (((log_lik_continuous hd hφ g).sub (by fun_prop)).rexp.aestronglyMeasurable) (ae_of_all _ fun x => ?_)
    rw [Real.norm_of_nonneg (exp_pos _).le, ← exp_add]
    refine exp_le_exp.mpr ?_
    have : p x ≤ 0 := log_nonpos (lik_exp_pos hd hφ g x).le (by
      unfold Inspected.lik
      exact Finset.prod_le_one₀ (fun i _ => (Unit.lik_pos (hd i) hφ (exp_pos x)).le)
        fun i _ => (d.unit i).lik_le_one (exp_pos x))
    nlinarith
  have pt (x : ℝ) : ‖groupLik d φ g (Complex.exp (x + b * Complex.I)) *
      Complex.exp (-(ν / 2 * (x + b * Complex.I) ^ 2))‖ ≤
      exp (number d g * δ + ν / 2 * D ^ 2) * exp (p (x - δ) - ν / 2 * ((x - δ) + δ) ^ 2) := by
    rw [norm_mul]
    have h1 := groupLik_exp hd hφ g x (b := b) (by rw [cb]; exact hc)
    have e1 : exp x * cos b = exp (x - δ) := by rw [exp_sub, eδ, cb, div_inv_eq_mul]
    have e2 : ‖Complex.exp (-((ν : ℂ) / 2 * (x + b * Complex.I) ^ 2))‖ = exp (ν / 2 * D ^ 2) * exp (-(ν / 2 * x ^ 2)) := by
      rw [Complex.norm_exp, ← exp_add]
      congr 1
      rw [Complex.neg_re, show (ν : ℂ) / 2 = ((ν / 2 : ℝ) : ℂ) by push_cast; ring, Complex.re_ofReal_mul, sq,
        Complex.mul_re, ← hb, sq_abs]
      simp; ring
    rw [e1, cb, ← eδ, ← exp_natCast_mul] at h1
    rw [e2]
    calc _ ≤ exp (number d g * δ) * d.lik φ g (exp (x - δ)) * (exp (ν / 2 * D ^ 2) * exp (-(ν / 2 * x ^ 2))) := by
          gcongr
      _ = _ := by
          simp only [hp]
          rw [sub_add_cancel, sub_eq_add_neg _ (ν / 2 * x ^ 2), exp_add, exp_add,
            exp_log (lik_exp_pos hd hφ g _)]; ring
  have i1 := line_integrable hdiff.differentiableOn fall hb.le
  refine (integral_mono i1.norm ((i2.comp_sub_right δ).const_mul _) pt).trans ?_
  rw [integral_const_mul, integral_sub_right_eq_self (fun x => exp (p x - ν / 2 * (x + δ) ^ 2)) δ]
  have eI : ∫ w, lognormalF d φ g ν w = ∫ w, exp (p w - ν / 2 * w ^ 2) := by
    simp only [lognormalF_exp hd hφ, hp]
  rw [eI]
  have : 0 ≤ ∫ w, exp (p w - ν / 2 * w ^ 2) := integral_nonneg fun w => (exp_pos _).le
  refine (mul_le_mul_of_nonneg_left tilt (exp_pos _).le).trans ?_
  rw [← mul_assoc, ← exp_add]
  refine mul_le_mul_of_nonneg_right (exp_le_exp.mpr ?_) this
  have h1 : √ν - ν * w₀ ≤ ν * max (-w₀) 0 + √ν := by nlinarith [le_max_left (-w₀) 0]
  have h2 : 0 ≤ ν * max (-w₀) 0 + √ν := by positivity
  have h3 : δ * (√ν - ν * w₀) ≤ 0.62 * D ^ 2 * (ν * max (-w₀) 0 + √ν) := by
    calc _ ≤ δ * (ν * max (-w₀) 0 + √ν) := by gcongr
      _ ≤ _ := by gcongr
  have h4 : (number d g : ℝ) * δ ≤ number d g * (0.62 * D ^ 2) := by gcongr
  have h5 : ν / 2 * D ^ 2 ≤ 0.62 * D ^ 2 * ν := by nlinarith [mul_pos hν (pow_pos hD0 2)]
  linarith

/-- **Lemma 5** of `frailty.rst`, the lognormal: the same with
`K = m + ν + ν max (-w₀) 0 + √ν`, `w₀` the highest point of the integrand. -/
theorem lognormal_rule (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν h w₀ : ℝ} (hν : 0 < ν) (hh : 0 < h)
    (hw : ∀ w, lognormalF d φ g ν w ≤ lognormalF d φ g ν w₀)
    (h1 : h ≤ 0.33 / √(number d g + ν + ν * max (-w₀) 0 + √ν)) (h2 : h ≤ 0.12) (c : ℝ) :
    (Summable fun k : ℤ => lognormalF d φ g ν (c + k * h)) ∧
    |h * ∑' k : ℤ, lognormalF d φ g ν (c + k * h) - ∫ w, lognormalF d φ g ν w| <
      3 * exp (-45) * ∫ w, lognormalF d φ g ν w := by
  have hK : 0 < (number d g : ℝ) + ν + ν * max (-w₀) 0 + √ν := by positivity
  obtain ⟨D, D0, D1, n1, -⟩ := step_number hK hh h1 h2
  have hdiff : Differentiable ℂ fun z : ℂ => groupLik d φ g (Complex.exp z) * Complex.exp (-(ν / 2 * z ^ 2)) :=
    ((groupLik_differentiable d φ g).comp Complex.differentiable_exp).mul (by fun_prop)
  have fall := lognormalF_falls hd hφ g hν D1 D0
  have iI := lognormalF_integrable hd hφ g hν
  have pos : 0 < ∫ w, lognormalF d φ g ν w := by
    have i2 : Integrable fun w => exp (log (d.lik φ g (exp w)) - ν / 2 * w ^ 2) :=
      iI.congr (ae_of_all _ fun w => lognormalF_exp hd hφ g ν w)
    simp only [lognormalF_exp hd hφ]; exact integral_exp_pos i2
  obtain ⟨s, r⟩ := real_rule D0 hh (lognormalF_real d φ g ν) hdiff fall
    (lognormalF_edge hd hφ g hν D1 D0 (abs_of_pos D0) hw)
    (by
      have := lognormalF_edge hd hφ g hν D1 D0 (b := -D) (by rw [abs_neg, abs_of_pos D0]) hw
      simpa [sub_eq_add_neg] using this) c
  refine ⟨s, r.trans_lt ?_⟩
  rw [← mul_assoc]
  refine mul_lt_mul_of_pos_right (leave (by norm_num) (by positivity) ?_) pos
  have : 0 ≤ 0.62 * D ^ 2 * √(number d g + ν + ν * max (-w₀) 0 + √ν) := by positivity
  linarith

/-! ## Lemma 5, the ends -/

lemma gammaF_exp (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) (ν w : ℝ) :
    gammaF d φ g ν w = exp (log (d.lik φ g (exp w)) + ν * (w - exp w)) := by
  rw [exp_add, exp_log (lik_exp_pos hd hφ g w), gammaF]

/-- The ends, from any point `w₀`, the highest or not. -/
theorem ends_from (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν h w₀ T a : ℝ} (hν : 0 < ν)
    (hh : 0 < h) (hT : 0 < T) (ha : 0 ≤ a) {f : ℝ → ℝ} (hf : f = gammaF d φ g ν ∨ f = lognormalF d φ g ν) :
    (f (w₀ + T) ≤ exp (-45) * f w₀ →
      h * ∑' k : ℕ, f (w₀ + (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, f w) ∧
    (f (w₀ - T) ≤ exp (-45) * f w₀ →
      h * ∑' k : ℕ, f (w₀ - (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, f w) := by
  obtain ⟨q, qc, qf, qi⟩ : ∃ q : ℝ → ℝ, ConcaveOn ℝ univ q ∧ (∀ w, f w = exp (q w)) ∧ Integrable f := by
    rcases hf with rfl | rfl
    · refine ⟨_, (log_lik_concave hd hφ g).add (?_ : ConcaveOn ℝ univ fun w => ν * (w - exp w)),
        fun w => gammaF_exp hd hφ g ν w, gammaF_integrable hd hφ g hν⟩
      exact ((concaveOn_id convex_univ).sub convexOn_exp).smul hν.le
    · refine ⟨_, (log_lik_concave hd hφ g).sub (?_ : ConvexOn ℝ univ fun w => ν / 2 * w ^ 2),
        fun w => lognormalF_exp hd hφ g ν w, lognormalF_integrable hd hφ g hν⟩
      exact (even_two.convexOn_pow).smul (show (0 : ℝ) ≤ ν / 2 by positivity)
  -- along `s = 1` and `s = -1`
  have side (s : ℝ) (hs : s ^ 2 = 1) (hd : f (w₀ + s * T) ≤ exp (-45) * f w₀) :
      h * ∑' k : ℕ, f (w₀ + s * (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, f w := by
    have s0 : s ≠ 0 := by rintro rfl; norm_num at hs
    have sa : |s| = 1 := by rw [← sq_eq_sq₀ (abs_nonneg s) zero_le_one, sq_abs, hs, one_pow]
    have conv : ConvexOn ℝ univ fun t => -q (w₀ + s * t) := by
      refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
      have := qc.2 (mem_univ (w₀ + s * x)) (mem_univ (w₀ + s * y)) ha hb hab
      simp only [smul_eq_mul] at this ⊢
      rw [show a * (w₀ + s * x) + b * (w₀ + s * y) = w₀ + s * (a * x + b * y) by
        linear_combination w₀ * hab] at this
      linarith
    have e : ∫ t, f (w₀ + s * t) = ∫ w, f w := by
      have h1 := Measure.integral_comp_mul_left (fun x => f (w₀ + x)) s
      rw [h1, abs_inv, sa, inv_one, one_smul, integral_add_left_eq_self f w₀]
    have i : Integrable fun t => exp (-(-q (w₀ + s * t))) := by
      simp only [neg_neg, ← qf]
      exact (qi.comp_add_left w₀).comp_mul_left' s0
    have := (cut_off (G := fun t => -q (w₀ + s * t)) (T := T) (Δ := q w₀ - q (w₀ + s * T)) conv i hT ?_ ?_ hh ha).2
    · simp only [neg_neg, ← qf] at this
      rwa [e] at this
    · rw [qf, qf, ← exp_add] at hd
      have := exp_le_exp.mp hd; linarith
    · simp only [mul_zero, add_zero]; ring
  constructor
  · intro h1
    simpa using side 1 (by norm_num) (by simpa using h1)
  · intro h1
    simpa [sub_eq_add_neg] using side (-1) (by norm_num) (by simpa [sub_eq_add_neg] using h1)

/-- **Lemma 5, the ends**, of `frailty.rst`, for both laws: `f` is `gammaF d φ g ν` or `lognormalF d φ g ν`, and
`w₀` its highest point. Cut off where `f` has fallen to `exp (-45)` of its highest value or less, at the
distance `T`, the rule loses at most `1.01 exp (-45) (1 + 45 h / T)` of the integral, on the right and on the
left. (The first point past the end is at the distance `T + a`.) -/
theorem ends_inspected (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) {ν h w₀ T a : ℝ} (hν : 0 < ν)
    (hh : 0 < h) (hT : 0 < T) (ha : 0 ≤ a) {f : ℝ → ℝ} (hf : f = gammaF d φ g ν ∨ f = lognormalF d φ g ν)
    (_hw : ∀ w, f w ≤ f w₀) :
    (f (w₀ + T) ≤ exp (-45) * f w₀ →
      h * ∑' k : ℕ, f (w₀ + (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, f w) ∧
    (f (w₀ - T) ≤ exp (-45) * f w₀ →
      h * ∑' k : ℕ, f (w₀ - (T + a + k * h)) ≤ 1.01 * exp (-45) * (1 + 45 * h / T) * ∫ w, f w) :=
  ends_from hd hφ g hν hh hT ha hf

#print axioms gamma_rule
#print axioms ends_inspected
#print axioms lognormal_rule

end Surpyval.FrailtyRuleInspected
