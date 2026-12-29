import SurpyvalProofs.GammaDirectLaw
import SurpyvalProofs.GammaDirectDigamma

/-!
# The Gamma on the log of the age, from its mean

With the mean `m = k / r` and `w = log (x / m)` the density of `log x` is `e^{-P} / N(k)`, `P = k (e^w - 1 - w)` and `N(k) = Γ(k) e^k k^{-k}` (`docs/proofs/gamma_direct.rst`, *The unknowns*).

* `gammaDens_scaled`, `gammaSurv_scaled`: the density and the chance to live longer in these terms, and `integral_core`: `N(k) = ∫ e^{-P} dw`.
* `hasDerivAt_logN`: `log N` has the slope `-β(k)` in `log k`; `logN_small`, `logN_large`: how it grows on both ends.
* `upper_tail`, `lower_tail`: a tail that starts at `w` has at most the chance `e^{-P(w)}`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectScale

open GammaDirectLaw GammaDirectDigamma

/-- `e^w - 1 - w`. -/
noncomputable def phi (w : ℝ) : ℝ := exp w - 1 - w

/-- `e^{-P}`, `P = k (e^w - 1 - w)`. -/
noncomputable def core (k w : ℝ) : ℝ := exp (-(k * phi w))

/-- `N(k) = Γ(k) e^k k^{-k}`. -/
noncomputable def bigN (k : ℝ) : ℝ := Gamma k * exp k * k ^ (-k)

lemma phi_nonneg (w : ℝ) : 0 ≤ phi w := by unfold phi; linarith [add_one_le_exp w]

lemma phi_zero : phi 0 = 0 := by simp [phi]

lemma phi_pos {w : ℝ} (h : w ≠ 0) : 0 < phi w := by unfold phi; linarith [add_one_lt_exp h]

lemma continuous_phi : Continuous phi := by unfold phi; fun_prop

lemma hasDerivAt_phi (w : ℝ) : HasDerivAt phi (exp w - 1) w :=
  ((hasDerivAt_exp w).sub_const 1).sub (hasDerivAt_id w)

lemma phi_ge_abs (w : ℝ) : |w| - 1 ≤ phi w := by
  unfold phi
  rcases le_total 0 w with h | h
  · rw [abs_of_nonneg h]; linarith [quadratic_le_exp_of_nonneg h, sq_nonneg (w - 1), sq_nonneg w]
  · rw [abs_of_nonpos h]; linarith [exp_pos w]

lemma phi_mono_right {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) : phi a ≤ phi b := by
  refine monotoneOn_of_deriv_nonneg (convex_Ici 0) continuous_phi.continuousOn (fun x _ => (hasDerivAt_phi x).differentiableAt.differentiableWithinAt) (fun x hx => ?_) ha (ha.trans hab) hab
  rw [interior_Ici] at hx
  rw [(hasDerivAt_phi x).deriv]; linarith [add_one_le_exp x, mem_Ioi.1 hx]

lemma phi_mono_left {a b : ℝ} (hb : b ≤ 0) (hab : a ≤ b) : phi b ≤ phi a := by
  refine antitoneOn_of_deriv_nonpos (convex_Iic 0) continuous_phi.continuousOn (fun x _ => (hasDerivAt_phi x).differentiableAt.differentiableWithinAt) (fun x hx => ?_) (hab.trans hb) hb hab
  rw [interior_Iic] at hx
  rw [(hasDerivAt_phi x).deriv]; linarith [exp_lt_one_iff.2 (mem_Iio.1 hx)]

/-- `φ(a + b) ≥ φ(a) + φ(b)` for two numbers on the same side of 0. -/
lemma phi_add {a b : ℝ} (h : 0 ≤ (exp a - 1) * (exp b - 1)) : phi a + phi b ≤ phi (a + b) := by
  unfold phi; rw [exp_add]; nlinarith

lemma core_pos (k w : ℝ) : 0 < core k w := exp_pos _

lemma continuous_core (k : ℝ) : Continuous (core k) := by unfold core; have := continuous_phi; fun_prop

lemma core_le_one {k : ℝ} (hk : 0 < k) (w : ℝ) : core k w ≤ 1 := by
  unfold core; rw [exp_le_one_iff]; have := phi_nonneg w; nlinarith

lemma bigN_pos {k : ℝ} (hk : 0 < k) : 0 < bigN k := by have := Gamma_pos_of_pos hk; unfold bigN; positivity

lemma log_bigN {k : ℝ} (hk : 0 < k) : log (bigN k) = log (Gamma k) + k - k * log k := by
  have := (Gamma_pos_of_pos hk).ne'
  have b := (rpow_pos_of_pos hk (-k)).ne'
  unfold bigN; rw [log_mul (mul_ne_zero this (exp_ne_zero _)) b, log_mul this (exp_ne_zero _), log_exp, log_rpow hk]; ring

/-- The density of `log x`. -/
lemma gammaDens_scaled {k r x : ℝ} (hk : 0 < k) (hr : 0 < r) (hx : 0 < x) : gammaDens k r x * x = core k (log (x * r / k)) / bigN k := by
  have hq : 0 < x * r / k := by positivity
  have g := Gamma_pos_of_pos hk
  have l := log_div (mul_pos hx hr).ne' hk.ne'
  rw [log_mul hx.ne' hr.ne'] at l
  have ha : 0 < gammaDens k r x * x := mul_pos (gammaDens_pos hk hr hx) hx
  have hb : 0 < core k (log (x * r / k)) / bigN k := div_pos (core_pos _ _) (bigN_pos hk)
  have e : log (gammaDens k r x * x) = log (core k (log (x * r / k)) / bigN k) := by
    rw [log_mul (gammaDens_pos hk hr hx).ne' hx.ne', gamma_failed hk hr hx, log_div (core_pos _ _).ne' (bigN_pos hk).ne', log_bigN hk, core, log_exp, phi, exp_log hq, l]
    field_simp; ring
  exact log_injOn_pos ha hb e

/-- The map from `w` to the age. -/
lemma hasDerivAt_age (m w : ℝ) : HasDerivAt (fun w => m * exp w) (m * exp w) w := (hasDerivAt_exp w).const_mul m

lemma injective_age {m : ℝ} (hm : 0 < m) : Function.Injective fun w => m * exp w := fun a b h => exp_injective (mul_left_cancel₀ hm.ne' h)

lemma image_age {m c : ℝ} (hm : 0 < m) (hc : 0 < c) : (fun w => m * exp w) '' Ioi (log (c / m)) = Ioi c := by
  ext x; constructor
  · rintro ⟨w, hw, rfl⟩
    have := exp_lt_exp.2 (mem_Ioi.1 hw)
    rw [exp_log (div_pos hc hm), div_lt_iff₀ hm] at this
    exact mem_Ioi.2 (by simp only; linarith)
  · intro hx
    have hx : c < x := hx
    refine ⟨log (x / m), log_lt_log (div_pos hc hm) (by gcongr), ?_⟩
    simp only; rw [exp_log (div_pos (hc.trans hx) hm)]; field_simp

lemma image_age_all {m : ℝ} (hm : 0 < m) : (fun w => m * exp w) '' univ = Ioi 0 := by
  ext x; constructor
  · rintro ⟨w, -, rfl⟩; exact mem_Ioi.2 (by positivity)
  · intro hx
    have hx : 0 < x := hx
    refine ⟨log (x / m), mem_univ _, ?_⟩
    simp only; rw [exp_log (div_pos hx hm)]; field_simp

lemma scaled_integrand {k r : ℝ} (hk : 0 < k) (hr : 0 < r) (w : ℝ) : |k / r * exp w| • gammaDens k r (k / r * exp w) = core k w / bigN k := by
  have hx : 0 < k / r * exp w := by positivity
  have e : k / r * exp w * r / k = exp w := by field_simp
  rw [abs_of_pos hx, smul_eq_mul, mul_comm, gammaDens_scaled hk hr hx, e, log_exp]

/-- The chance to outlive `c > 0`. -/
lemma gammaSurv_scaled {k r c : ℝ} (hk : 0 < k) (hr : 0 < r) (hc : 0 < c) : gammaSurv k r c = (∫ w in Ioi (log (c * r / k)), core k w) / bigN k := by
  have hm : 0 < k / r := div_pos hk hr
  have h := integral_image_eq_integral_abs_deriv_smul (s := Ioi (log (c / (k / r)))) measurableSet_Ioi (fun w _ => (hasDerivAt_age (k / r) w).hasDerivWithinAt) (injective_age hm).injOn (gammaDens k r)
  rw [image_age hm hc] at h
  simp only [scaled_integrand hk hr] at h
  rw [integral_div] at h
  have e : c / (k / r) = c * r / k := by field_simp
  rw [e] at h; exact h

lemma integrable_core {k : ℝ} (hk : 0 < k) : Integrable (core k) := by
  have hm : 0 < k / 1 := div_pos hk one_pos
  have h := integrableOn_image_iff_integrableOn_abs_deriv_smul (s := univ) MeasurableSet.univ (fun w _ => (hasDerivAt_age (k / 1) w).hasDerivWithinAt) (injective_age hm).injOn (gammaDens k 1)
  rw [image_age_all hm] at h
  have := h.1 (integrable_gammaDens hk one_pos)
  simp only [scaled_integrand hk one_pos] at this
  rw [integrableOn_univ] at this
  have q := this.mul_const (bigN k)
  refine q.congr (Eventually.of_forall fun w => ?_)
  have := (bigN_pos hk).ne'
  simp only; field_simp

/-- `N(k) = ∫ e^{-P} dw`. -/
lemma integral_core {k : ℝ} (hk : 0 < k) : ∫ w, core k w = bigN k := by
  have hm : 0 < k / 1 := div_pos hk one_pos
  have h := integral_image_eq_integral_abs_deriv_smul (s := univ) MeasurableSet.univ (fun w _ => (hasDerivAt_age (k / 1) w).hasDerivWithinAt) (injective_age hm).injOn (gammaDens k 1)
  rw [image_age_all hm] at h
  simp only [scaled_integrand hk one_pos] at h
  rw [setIntegral_univ, integral_div] at h
  have e : (∫ y in Ioi 0, gammaDens k 1 y) = 1 := gammaSurv_zero hk one_pos
  rw [e] at h
  have := (bigN_pos hk).ne'
  field_simp at h; exact h.symm

/-! ## `log N` -/

/-- `log N` has the slope `-β(k)` in `log k`. -/
lemma hasDerivAt_logN (kappa : ℝ) : HasDerivAt (fun kappa => log (bigN (exp kappa))) (-beta (exp kappa)) kappa := by
  have hk := exp_pos kappa
  have d := (((hasDerivAt_logGamma hk).add (hasDerivAt_id _)).sub ((hasDerivAt_id (exp kappa)).mul (hasDerivAt_log hk.ne'))).comp kappa (hasDerivAt_exp kappa)
  have e : (fun kappa => log (bigN (exp kappa))) = ((fun x => log (Gamma x)) + id - id * log) ∘ exp := by
    funext t; simp [log_bigN (exp_pos t)]
  rw [e]; refine d.congr_deriv ?_
  unfold beta; simp; ring

lemma log_bigN_one : log (bigN 1) = 1 := by rw [log_bigN one_pos]; simp

lemma differentiable_logN : Differentiable ℝ fun kappa => log (bigN (exp kappa)) := fun x => (hasDerivAt_logN x).differentiableAt

/-- For a shape up to 1, `log N ≥ 1 - log k / 2`. -/
lemma logN_small {k : ℝ} (hk : 0 < k) (h1 : k ≤ 1) : 1 - log k / 2 ≤ log (bigN k) := by
  have m : Antitone fun kappa : ℝ => log (bigN (exp kappa)) + kappa / 2 := by
    refine antitone_of_deriv_nonpos (differentiable_logN.add (by fun_prop)) fun x => ?_
    have d : HasDerivAt (fun kappa : ℝ => log (bigN (exp kappa)) + kappa / 2) (-beta (exp x) + 1 / 2) x := (hasDerivAt_logN x).add ((hasDerivAt_id x).div_const 2)
    rw [d.deriv]
    linarith [(beta_bounds (exp_pos x)).1]
  have := m (log_nonpos hk.le h1)
  simp only [exp_log hk, exp_zero, log_bigN_one] at this; linarith

/-- For a shape from 1 on, `log N ≥ 1 - log k`. -/
lemma logN_large {k : ℝ} (h1 : 1 ≤ k) : 1 - log k ≤ log (bigN k) := by
  have hk : 0 < k := by linarith
  have m : Monotone fun kappa : ℝ => log (bigN (exp kappa)) + kappa := by
    refine monotone_of_deriv_nonneg (differentiable_logN.add (by fun_prop)) fun x => ?_
    have d : HasDerivAt (fun kappa : ℝ => log (bigN (exp kappa)) + kappa) (-beta (exp x) + 1) x := (hasDerivAt_logN x).add (hasDerivAt_id x)
    rw [d.deriv]
    linarith [(beta_bounds (exp_pos x)).2]
  have := m (log_nonneg h1)
  simp only [exp_log hk, exp_zero, log_bigN_one] at this; linarith

/-! ## Tails -/

lemma shift_Ioi (f : ℝ → ℝ) (q : ℝ) : (∫ w in Ioi q, f w) = ∫ v in Ioi 0, f (v + q) := by
  rw [← integral_indicator measurableSet_Ioi, ← integral_indicator measurableSet_Ioi, ← integral_add_right_eq_self _ q]
  refine integral_congr_ae (Eventually.of_forall fun v => ?_)
  simp [indicator]

lemma shift_Iic (f : ℝ → ℝ) (q : ℝ) : (∫ w in Iic q, f w) = ∫ v in Iic 0, f (v + q) := by
  rw [← integral_indicator measurableSet_Iic, ← integral_indicator measurableSet_Iic, ← integral_add_right_eq_self _ q]
  refine integral_congr_ae (Eventually.of_forall fun v => ?_)
  simp [indicator]

/-- A tail to the right of `q ≥ 0`. -/
lemma upper_tail {k q : ℝ} (hk : 0 < k) (hq : 0 ≤ q) : (∫ w in Ioi q, core k w) ≤ core k q * bigN k := by
  have i := integrable_core hk
  have sh : (∫ w in Ioi q, core k w) = ∫ v in Ioi 0, core k (v + q) := shift_Ioi _ q
  rw [sh, ← integral_core hk]
  have a : (∫ v in Ioi 0, core k (v + q)) ≤ ∫ v in Ioi 0, core k q * core k v := by
    refine setIntegral_mono_on (i.comp_add_right q).integrableOn (i.const_mul _).integrableOn measurableSet_Ioi fun v hv => ?_
    have hv : 0 < v := hv
    have := phi_add (a := v) (b := q) (mul_nonneg (by linarith [add_one_le_exp v]) (by linarith [add_one_le_exp q]))
    unfold core; rw [← exp_add]; exact exp_le_exp.2 (by nlinarith)
  refine a.trans ?_
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left (setIntegral_le_integral i (Eventually.of_forall fun w => (core_pos k w).le)) (core_pos _ _).le

/-- A tail to the left of `q ≤ 0`. -/
lemma lower_tail {k q : ℝ} (hk : 0 < k) (hq : q ≤ 0) : (∫ w in Iic q, core k w) ≤ core k q * bigN k := by
  have i := integrable_core hk
  have sh : (∫ w in Iic q, core k w) = ∫ v in Iic 0, core k (v + q) := shift_Iic _ q
  rw [sh, ← integral_core hk]
  have a : (∫ v in Iic 0, core k (v + q)) ≤ ∫ v in Iic 0, core k q * core k v := by
    refine setIntegral_mono_on (i.comp_add_right q).integrableOn (i.const_mul _).integrableOn measurableSet_Iic fun v hv => ?_
    have hv : v ≤ 0 := hv
    have := phi_add (a := v) (b := q) (mul_nonneg_of_nonpos_of_nonpos (by linarith [exp_le_one_iff.2 hv]) (by linarith [exp_le_one_iff.2 hq]))
    unfold core; rw [← exp_add]; exact exp_le_exp.2 (by nlinarith)
  refine a.trans ?_
  rw [integral_const_mul]
  exact mul_le_mul_of_nonneg_left (setIntegral_le_integral i (Eventually.of_forall fun w => (core_pos k w).le)) (core_pos _ _).le

end Surpyval.GammaDirectScale
