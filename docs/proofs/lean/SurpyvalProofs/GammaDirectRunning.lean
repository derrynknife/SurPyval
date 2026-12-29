import SurpyvalProofs.GammaDirectSlopes
import SurpyvalProofs.GammaBetaGompertzExists

/-!
# The slopes of a unit still running

Lemma 1 of `docs/proofs/gamma_direct.rst`, second half. A unit still running at `c` adds the log of the integral of `e^g` over the logs `τ` of the ages above `c` (`log_surv`). Along any line in `(κ, θ)` its first three slopes
are the mean of `g'`, the mean of `g''` and the variance of `g'`, and the mean of `g'''`, three times the covariance of `g'` and `g''` and the third central moment of `g'`: `running_slopes`. The means (`mean`) are those of the law cut off to the ages above `c`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectRunning

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaBetaGompertzExists

/-! ## A bound that holds all round -/

lemma cube_exp (x : ℝ) (hx : 0 ≤ x) : (1 + x) ^ 3 * exp (-x) ≤ 48 * exp (1 / 2) * exp (-(x / 2)) := by
  have h := pow_div_factorial_le_exp (x := (1 + x) / 2) (by linarith) 3
  have e : ((1 + x) / 2) ^ 3 / (Nat.factorial 3 : ℝ) = (1 + x) ^ 3 / 48 := by simp [Nat.factorial]; ring
  rw [e, div_le_iff₀ (by norm_num)] at h
  have := mul_le_mul_of_nonneg_right h (exp_pos (-x)).le
  refine this.trans (le_of_eq ?_)
  rw [show exp ((1 + x) / 2) * 48 * exp (-x) = 48 * (exp ((1 + x) / 2) * exp (-x)) by ring, mul_assoc 48, ← exp_add, ← exp_add]
  ring_nf

lemma integrable_exp_abs {c : ℝ} (hc : 0 < c) : Integrable fun x : ℝ => exp (-(c * |x|)) := by
  have h := integrable_pow_exp 0 hc
  have r : IntegrableOn (fun x : ℝ => exp (-(c * |x|))) (Ioi 0) := by
    refine IntegrableOn.congr_fun h (fun x hx => ?_) measurableSet_Ioi
    simp [abs_of_pos (mem_Ioi.1 hx)]
  have l : IntegrableOn (fun x : ℝ => exp (-(c * |x|))) (Iio 0) := by
    have := r.comp_neg
    simpa using this
  have l' : IntegrableOn (fun x : ℝ => exp (-(c * |x|))) (Iic 0) := (integrableOn_Iic_iff_integrableOn_Iio (by finiteness)).2 l
  have := l'.union r
  rwa [Iic_union_Ioi, integrableOn_univ] at this

/-- Over a box of the unknowns `(1 + P)³ e^g` is below one integrable function. -/
lemma box_bound (κ₁ κ₂ M : ℝ) : ∃ B : ℝ → ℝ, Integrable B ∧ ∀ κ θ τ, κ₁ ≤ κ → κ ≤ κ₂ → |θ| ≤ M → (1 + pOf κ θ τ) ^ 3 * exp (gOf κ θ τ) ≤ B τ := by
  have hc := exp_pos κ₁
  refine ⟨fun τ => exp (max κ₂ 0) * (48 * exp (1 / 2) * exp (exp κ₂ * (M + 1) / 2)) * exp (-(exp κ₁ / 2 * |τ|)), (integrable_exp_abs (by linarith)).const_mul _, fun κ θ τ h1 h2 h3 => ?_⟩
  have hk := exp_pos κ
  have hp := pOf_nonneg κ θ τ
  have n1 : -log (bigN (exp κ)) ≤ max κ₂ 0 := by
    rcases le_total 0 κ with h | h
    · have := logN_large (one_le_exp_iff.2 h); rw [log_exp] at this; have := le_max_left κ₂ 0; linarith
    · have := logN_small hk (exp_le_one_iff.2 h); rw [log_exp] at this; have := le_max_right κ₂ 0; linarith
  have n2 : exp κ₁ * |τ| - exp κ₂ * (M + 1) ≤ pOf κ θ τ := by
    have a := phi_ge_abs (τ - θ)
    have b : |τ| - |θ| ≤ |τ - θ| := abs_sub_abs_le_abs_sub τ θ
    have c := mul_le_mul_of_nonneg_left (by linarith : |τ| - (M + 1) ≤ phi (τ - θ)) hk.le
    have d := mul_le_mul_of_nonneg_right (exp_le_exp.2 h1) (abs_nonneg τ)
    have hM : 0 ≤ M + 1 := by linarith [abs_nonneg θ]
    have f := mul_le_mul_of_nonneg_right (exp_le_exp.2 h2) hM
    unfold pOf; linarith
  have e : exp (gOf κ θ τ) = exp (-log (bigN (exp κ))) * exp (-pOf κ θ τ) := by unfold gOf; rw [← exp_add]; ring_nf
  have m1 : exp (-(pOf κ θ τ / 2)) ≤ exp (exp κ₂ * (M + 1) / 2) * exp (-(exp κ₁ / 2 * |τ|)) := by rw [← exp_add]; exact exp_le_exp.2 (by linarith)
  calc (1 + pOf κ θ τ) ^ 3 * exp (gOf κ θ τ) = exp (-log (bigN (exp κ))) * ((1 + pOf κ θ τ) ^ 3 * exp (-pOf κ θ τ)) := by rw [e]; ring
    _ ≤ exp (max κ₂ 0) * (48 * exp (1 / 2) * exp (-(pOf κ θ τ / 2))) := mul_le_mul (exp_le_exp.2 n1) (cube_exp _ hp) (by positivity) (exp_pos _).le
    _ ≤ exp (max κ₂ 0) * (48 * exp (1 / 2) * (exp (exp κ₂ * (M + 1) / 2) * exp (-(exp κ₁ / 2 * |τ|)))) := by gcongr
    _ = _ := by ring

/-- The slopes of `g` are at most a number times `1 + P`, for shapes up to a given one. -/
lemma slopes_le (a b κ₂ : ℝ) : ∃ C, 1 ≤ C ∧ ∀ κ θ τ, κ ≤ κ₂ → |gOne a b κ θ τ| ≤ C * (1 + pOf κ θ τ) ∧ |gTwo a b κ θ τ| ≤ C * (1 + pOf κ θ τ) ∧ |gThree a b κ θ τ| ≤ C * (1 + pOf κ θ τ) := by
  set K := exp κ₂ with hK
  have hK0 : 0 < K := exp_pos _
  refine ⟨1 + (|a| + a ^ 2 + |a| ^ 3 + |b| + 2 * |a| * |b| + b ^ 2 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3) * (3 + 2 * K), by have := abs_nonneg a; have := abs_nonneg b; nlinarith [show 0 ≤ (|a| + a ^ 2 + |a| ^ 3 + |b| + 2 * |a| * |b| + b ^ 2 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3) * (3 + 2 * K) by positivity], fun κ θ τ h => ?_⟩
  have hk := exp_pos κ
  have hkK : exp κ ≤ K := exp_le_exp.2 h
  have hp := pOf_nonneg κ θ τ
  obtain ⟨b1, b2⟩ := beta_bounds hk
  obtain ⟨s1, s2⟩ := spread_bounds hk
  obtain ⟨t1, t2⟩ := spread_slope_bounds hk
  have t3 : 1 / √12 ≤ 1 := by rw [div_le_one (by positivity)]; exact one_le_sqrt.2 (by norm_num)
  set Q := 1 + pOf κ θ τ with hQ
  have hQ1 : 1 ≤ Q := by linarith
  have e1 : |eOf κ θ τ| ≤ (3 + 2 * K) * Q := (eOf_le κ θ τ).trans (mul_le_mul_of_nonneg_right (by linarith) (by linarith))
  have e2 : |exp κ + eOf κ θ τ| ≤ (3 + 2 * K) * Q := by
    refine (abs_add_le _ _).trans ?_
    rw [abs_of_pos hk]
    have := eOf_le κ θ τ
    have : exp κ ≤ K * Q := hkK.trans (le_mul_of_one_le_right hK0.le hQ1)
    have : (3 + exp κ) * Q ≤ (3 + K) * Q := by gcongr
    linarith
  have hB : Q ≤ (3 + 2 * K) * Q := le_mul_of_one_le_left (by linarith) (by linarith)
  have p1 : |beta (exp κ) - pOf κ θ τ| ≤ (3 + 2 * K) * Q := le_trans (abs_le.2 ⟨by linarith, by linarith⟩) hB
  have p2 : |beta (exp κ) - spread (exp κ) - pOf κ θ τ| ≤ (3 + 2 * K) * Q := le_trans (abs_le.2 ⟨by linarith, by linarith⟩) hB
  have p3 : |beta (exp κ) - spread (exp κ) - exp κ * spreadSlope (exp κ) - pOf κ θ τ| ≤ (3 + 2 * K) * Q := by
    have : 2 * Q ≤ (3 + 2 * K) * Q := by gcongr; linarith
    exact le_trans (abs_le.2 ⟨by linarith, by linarith⟩) this
  set Y := (3 + 2 * K) * Q with hY
  have hY0 : 0 ≤ Y := by positivity
  have ha := abs_nonneg a
  have hb := abs_nonneg b
  have fin : ∀ x S, |x| ≤ S * Y → S ≤ |a| + a ^ 2 + |a| ^ 3 + |b| + 2 * |a| * |b| + b ^ 2 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3 →
      |x| ≤ (1 + (|a| + a ^ 2 + |a| ^ 3 + |b| + 2 * |a| * |b| + b ^ 2 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3) * (3 + 2 * K)) * Q := fun x S h1 h2 => by
    have := mul_le_mul_of_nonneg_right h2 hY0
    rw [hY] at this h1; linarith
  refine ⟨fin _ (|a| + |b|) ?_ (by nlinarith [show 0 ≤ a ^ 2 + |a| ^ 3 + 2 * |a| * |b| + b ^ 2 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3 by positivity]),
    fin _ (a ^ 2 + 2 * |a| * |b| + b ^ 2) ?_ (by nlinarith [show 0 ≤ |a| + |b| + |a| ^ 3 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3 by positivity]),
    fin _ (|a| ^ 3 + 3 * a ^ 2 * |b| + 3 * |a| * b ^ 2 + |b| ^ 3) ?_ (by nlinarith [show 0 ≤ |a| + |b| + a ^ 2 + 2 * |a| * |b| + b ^ 2 by positivity])⟩
  · unfold gOne
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul]
    linarith [mul_le_mul_of_nonneg_left p1 ha, mul_le_mul_of_nonneg_left e1 hb]
  · unfold gTwo
    refine (abs_sub _ _).trans ((add_le_add_left (abs_add_le _ _) _).trans ?_)
    rw [abs_mul, abs_mul, abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg a), abs_of_nonneg (sq_nonneg b), abs_two]
    linarith [mul_le_mul_of_nonneg_left p2 (sq_nonneg a), mul_le_mul_of_nonneg_left e1 (by positivity : 0 ≤ 2 * |a| * |b|), mul_le_mul_of_nonneg_left e2 (sq_nonneg b)]
  · unfold gThree
    have q1 := mul_le_mul_of_nonneg_left p3 (by positivity : 0 ≤ |a| ^ 3)
    have q2 := mul_le_mul_of_nonneg_left e1 (by positivity : 0 ≤ 3 * a ^ 2 * |b|)
    have q3 := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ 3 * |a| * b ^ 2)
    have q4 := mul_le_mul_of_nonneg_left e2 (by positivity : 0 ≤ |b| ^ 3)
    have r1 := abs_mul (a ^ 3) (beta (exp κ) - spread (exp κ) - exp κ * spreadSlope (exp κ) - pOf κ θ τ)
    have r2 : |3 * a ^ 2 * b * eOf κ θ τ| = 3 * a ^ 2 * |b| * |eOf κ θ τ| := by rw [abs_mul, abs_mul, abs_of_nonneg (by positivity : 0 ≤ 3 * a ^ 2)]
    have r3 : |3 * a * b ^ 2 * (exp κ + eOf κ θ τ)| = 3 * |a| * b ^ 2 * |exp κ + eOf κ θ τ| := by rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg (sq_nonneg b), abs_of_pos (by norm_num : (0 : ℝ) < 3)]
    have r4 := abs_mul (b ^ 3) (exp κ + eOf κ θ τ)
    rw [abs_pow] at r1 r4
    refine (abs_add_le _ _).trans ?_
    refine (add_le_add_left ((abs_sub _ _).trans (add_le_add_left (abs_add_le _ _) _)) _).trans ?_
    linarith

/-! ## Integrals over the ages above `c` -/

/-- The integral of `W e^g` over a set `s` of logs of ages. -/
noncomputable def cutOn (s : Set ℝ) (W : ℝ → ℝ) (κ θ : ℝ) : ℝ := ∫ τ in s, W τ * exp (gOf κ θ τ)

/-- The integral of `W e^g` over the logs of the ages above `q`. -/
noncomputable def cut (q : ℝ) (W : ℝ → ℝ) (κ θ : ℝ) : ℝ := ∫ τ in Ioi q, W τ * exp (gOf κ θ τ)

/-- The mean of `W` under the law cut off to the ages above `q`. -/
noncomputable def mean (q : ℝ) (W : ℝ → ℝ) (κ θ : ℝ) : ℝ := cut q W κ θ / cut q (fun _ => 1) κ θ

lemma continuous_pOf (κ θ : ℝ) : Continuous (pOf κ θ) := by have := continuous_phi; unfold pOf; fun_prop
lemma continuous_eOf (κ θ : ℝ) : Continuous (eOf κ θ) := by unfold eOf; fun_prop
lemma continuous_gOf (κ θ : ℝ) : Continuous (gOf κ θ) := by have := continuous_pOf κ θ; unfold gOf; fun_prop
lemma continuous_gOne (a b κ θ : ℝ) : Continuous (gOne a b κ θ) := by have := continuous_pOf κ θ; have := continuous_eOf κ θ; unfold gOne; fun_prop
lemma continuous_gTwo (a b κ θ : ℝ) : Continuous (gTwo a b κ θ) := by have := continuous_pOf κ θ; have := continuous_eOf κ θ; unfold gTwo; fun_prop
lemma continuous_gThree (a b κ θ : ℝ) : Continuous (gThree a b κ θ) := by have := continuous_pOf κ θ; have := continuous_eOf κ θ; unfold gThree; fun_prop

/-- What is at most a number times `(1 + P)³` has an integral with `e^g`. -/
lemma integrable_cut {W : ℝ → ℝ} (hW : Continuous W) {C κ θ : ℝ} (h : ∀ τ, |W τ| ≤ C * (1 + pOf κ θ τ) ^ 3) : Integrable fun τ => W τ * exp (gOf κ θ τ) := by
  obtain ⟨B, hB, b⟩ := box_bound κ κ |θ|
  have hC : 0 ≤ C := by
    have h1 := (abs_nonneg _).trans (h 0)
    have : 0 < (1 + pOf κ θ 0) ^ 3 := by have := pOf_nonneg κ θ 0; positivity
    exact nonneg_of_mul_nonneg_left h1 this
  refine (hB.const_mul C).mono' (hW.mul (continuous_exp.comp (continuous_gOf κ θ))).aestronglyMeasurable (Eventually.of_forall fun τ => ?_)
  rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
  calc |W τ| * exp (gOf κ θ τ) ≤ C * (1 + pOf κ θ τ) ^ 3 * exp (gOf κ θ τ) := mul_le_mul_of_nonneg_right (h τ) (exp_pos _).le
    _ = C * ((1 + pOf κ θ τ) ^ 3 * exp (gOf κ θ τ)) := by ring
    _ ≤ C * B τ := mul_le_mul_of_nonneg_left (b κ θ τ le_rfl le_rfl le_rfl) hC

section MovingOn

variable (s : Set ℝ) (κ θ a b : ℝ)

/-- **The slope of an integral of `W e^g` along the line**, where `W` and its slope `W'` are at most a number times `1 + P` squared and cubed. -/
lemma hasDerivAt_cutOn {W W' : ℝ → ℝ → ℝ} (hW : ∀ h, Continuous (W h)) (hW' : ∀ h, Continuous (W' h)) (d : ∀ h τ, HasDerivAt (fun h => W h τ) (W' h τ) h) (h₀ C : ℝ)
    (c1 : ∀ h, |h - h₀| ≤ 1 → ∀ τ, |W h τ| ≤ C * (1 + pOf (κ + h * a) (θ + h * b) τ) ^ 2) (c2 : ∀ h, |h - h₀| ≤ 1 → ∀ τ, |W' h τ| ≤ C * (1 + pOf (κ + h * a) (θ + h * b) τ) ^ 3) :
    HasDerivAt (fun h => cutOn s (W h) (κ + h * a) (θ + h * b)) (cutOn s (fun τ => W' h₀ τ + W h₀ τ * gOne a b (κ + h₀ * a) (θ + h₀ * b) τ) (κ + h₀ * a) (θ + h₀ * b)) h₀ := by
  obtain ⟨K, hK, k1⟩ := slopes_le a b (κ + (|h₀| + 1) * |a|)
  obtain ⟨B, hB, bB⟩ := box_bound (κ - (|h₀| + 1) * |a|) (κ + (|h₀| + 1) * |a|) (|θ| + (|h₀| + 1) * |b|)
  have hC : 0 ≤ C := by
    have h1 := (abs_nonneg _).trans (c1 h₀ (by simp) 0)
    have : 0 < (1 + pOf (κ + h₀ * a) (θ + h₀ * b) 0) ^ 2 := by have := pOf_nonneg (κ + h₀ * a) (θ + h₀ * b) 0; positivity
    exact nonneg_of_mul_nonneg_left h1 this
  have near : ∀ h, |h - h₀| ≤ 1 → |h| ≤ |h₀| + 1 := fun h hh => by have := abs_sub_abs_le_abs_sub h h₀; linarith
  have box : ∀ h, |h - h₀| ≤ 1 → κ - (|h₀| + 1) * |a| ≤ κ + h * a ∧ κ + h * a ≤ κ + (|h₀| + 1) * |a| ∧ |θ + h * b| ≤ |θ| + (|h₀| + 1) * |b| := fun h hh => by
    have h1 : |h * a| ≤ (|h₀| + 1) * |a| := by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (near h hh) (abs_nonneg _)
    have h2 : |h * b| ≤ (|h₀| + 1) * |b| := by rw [abs_mul]; exact mul_le_mul_of_nonneg_right (near h hh) (abs_nonneg _)
    exact ⟨by linarith [(abs_le.1 h1).1], by linarith [(abs_le.1 h1).2], (abs_add_le _ _).trans (by linarith)⟩
  have hint : ∀ h, |h - h₀| ≤ 1 → Integrable fun τ => W h τ * exp (gOf (κ + h * a) (θ + h * b) τ) := fun h hh => by
    refine integrable_cut (hW h) (C := C) fun τ => (c1 h hh τ).trans ?_
    have hp := pOf_nonneg (κ + h * a) (θ + h * b) τ
    exact mul_le_mul_of_nonneg_left (pow_le_pow_right₀ (by linarith) (by norm_num)) hC
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict s) (F := fun h τ => W h τ * exp (gOf (κ + h * a) (θ + h * b) τ))
    (F' := fun h τ => (W' h τ + W h τ * gOne a b (κ + h * a) (θ + h * b) τ) * exp (gOf (κ + h * a) (θ + h * b) τ)) (x₀ := h₀) (s := Metric.ball h₀ 1) (bound := fun τ => (C + C * K) * B τ)
    (Metric.ball_mem_nhds h₀ one_pos) (Eventually.of_forall fun h => ((hW h).mul (continuous_exp.comp (continuous_gOf _ _))).aestronglyMeasurable) (hint h₀ (by simp)).integrableOn
    ((((hW' h₀).add ((hW h₀).mul (continuous_gOne _ _ _ _))).mul (continuous_exp.comp (continuous_gOf _ _))).aestronglyMeasurable) ?_ (hB.const_mul _).integrableOn ?_).2
  · refine Eventually.of_forall fun τ h hh => ?_
    have hh : |h - h₀| ≤ 1 := by rw [Metric.mem_ball, dist_eq] at hh; exact hh.le
    obtain ⟨x1, x2, x3⟩ := box h hh
    have hp := pOf_nonneg (κ + h * a) (θ + h * b) τ
    set Q := 1 + pOf (κ + h * a) (θ + h * b) τ with hQ
    have hQ1 : 1 ≤ Q := by linarith
    have g1 := (k1 (κ + h * a) (θ + h * b) τ x2).1
    rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
    have w : |W' h τ + W h τ * gOne a b (κ + h * a) (θ + h * b) τ| ≤ (C + C * K) * Q ^ 3 := by
      refine (abs_add_le _ _).trans ?_
      rw [abs_mul]
      have := mul_le_mul (c1 h hh τ) g1 (abs_nonneg _) (by positivity)
      linarith [c2 h hh τ]
    calc _ ≤ (C + C * K) * Q ^ 3 * exp (gOf (κ + h * a) (θ + h * b) τ) := mul_le_mul_of_nonneg_right w (exp_pos _).le
      _ = (C + C * K) * (Q ^ 3 * exp (gOf (κ + h * a) (θ + h * b) τ)) := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (bB _ _ τ x1 x2 x3) (by positivity)
  · refine Eventually.of_forall fun τ h _ => ?_
    refine ((d h τ).mul (slope_one κ θ a b τ h).exp).congr_deriv ?_
    ring

end MovingOn

section Moving

variable (q κ θ a b : ℝ)

/-- The same over the ages above `q`. -/
lemma hasDerivAt_cut {W W' : ℝ → ℝ → ℝ} (hW : ∀ h, Continuous (W h)) (hW' : ∀ h, Continuous (W' h)) (d : ∀ h τ, HasDerivAt (fun h => W h τ) (W' h τ) h) (h₀ C : ℝ)
    (c1 : ∀ h, |h - h₀| ≤ 1 → ∀ τ, |W h τ| ≤ C * (1 + pOf (κ + h * a) (θ + h * b) τ) ^ 2) (c2 : ∀ h, |h - h₀| ≤ 1 → ∀ τ, |W' h τ| ≤ C * (1 + pOf (κ + h * a) (θ + h * b) τ) ^ 3) :
    HasDerivAt (fun h => cut q (W h) (κ + h * a) (θ + h * b)) (cut q (fun τ => W' h₀ τ + W h₀ τ * gOne a b (κ + h₀ * a) (θ + h₀ * b) τ) (κ + h₀ * a) (θ + h₀ * b)) h₀ :=
  hasDerivAt_cutOn (Ioi q) κ θ a b hW hW' d h₀ C c1 c2

/-! ## The three slopes -/

lemma line_abs_one {κ θ : ℝ} (τ : ℝ) : |(1 : ℝ)| ≤ 1 * (1 + pOf κ θ τ) ^ 2 := by
  have hp := pOf_nonneg κ θ τ
  rw [abs_one, one_mul]; exact one_le_pow₀ (by linarith)

/-- Near `h₀` the shape has a ceiling. -/
lemma near_ceiling (κ a : ℝ) {h h₀ : ℝ} (hh : |h - h₀| ≤ 1) : κ + h * a ≤ κ + (|h₀| + 1) * |a| := by
  have h1 : |h| ≤ |h₀| + 1 := by have := abs_sub_abs_le_abs_sub h h₀; linarith
  have h2 : |h * a| ≤ (|h₀| + 1) * |a| := by rw [abs_mul]; exact mul_le_mul_of_nonneg_right h1 (abs_nonneg _)
  linarith [(abs_le.1 h2).2]

variable (s : Set ℝ)

/-- `J₀' = ∫ g' e^g`. -/
lemma cutOn_one (h₀ : ℝ) : HasDerivAt (fun h => cutOn s (fun _ => 1) (κ + h * a) (θ + h * b)) (cutOn s (gOne a b (κ + h₀ * a) (θ + h₀ * b)) (κ + h₀ * a) (θ + h₀ * b)) h₀ := by
  have d := hasDerivAt_cutOn s κ θ a b (W := fun _ _ => 1) (W' := fun _ _ => 0) (fun _ => continuous_const) (fun _ => continuous_const) (fun h τ => hasDerivAt_const h (1 : ℝ)) h₀ 1
    (fun h _ τ => line_abs_one τ) (fun h _ τ => by have := pOf_nonneg (κ + h * a) (θ + h * b) τ; rw [abs_zero]; positivity)
  simpa using d

/-- `J₁' = ∫ (g'' + g'²) e^g`. -/
lemma cutOn_two (h₀ : ℝ) : HasDerivAt (fun h => cutOn s (gOne a b (κ + h * a) (θ + h * b)) (κ + h * a) (θ + h * b))
    (cutOn s (fun τ => gTwo a b (κ + h₀ * a) (θ + h₀ * b) τ + gOne a b (κ + h₀ * a) (θ + h₀ * b) τ * gOne a b (κ + h₀ * a) (θ + h₀ * b) τ) (κ + h₀ * a) (θ + h₀ * b)) h₀ := by
  obtain ⟨K, hK, k1⟩ := slopes_le a b (κ + (|h₀| + 1) * |a|)
  refine hasDerivAt_cutOn s κ θ a b (fun h => continuous_gOne _ _ _ _) (fun h => continuous_gTwo _ _ _ _) (fun h τ => slope_two κ θ a b τ h) h₀ K (fun h hh τ => ?_) (fun h hh τ => ?_)
  · have hp := pOf_nonneg (κ + h * a) (θ + h * b) τ
    exact (k1 _ _ τ (near_ceiling κ a hh)).1.trans (mul_le_mul_of_nonneg_left (le_self_pow₀ (by linarith) (by norm_num)) (by linarith))
  · have hp := pOf_nonneg (κ + h * a) (θ + h * b) τ
    exact (k1 _ _ τ (near_ceiling κ a hh)).2.1.trans (mul_le_mul_of_nonneg_left (le_self_pow₀ (by linarith) (by norm_num)) (by linarith))

/-- `J₂' = ∫ (g''' + 3 g' g'' + g'³) e^g`. -/
lemma cutOn_three (h₀ : ℝ) : HasDerivAt (fun h => cutOn s (fun τ => gTwo a b (κ + h * a) (θ + h * b) τ + gOne a b (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ) (κ + h * a) (θ + h * b))
    (cutOn s (fun τ => gThree a b (κ + h₀ * a) (θ + h₀ * b) τ + 3 * (gOne a b (κ + h₀ * a) (θ + h₀ * b) τ * gTwo a b (κ + h₀ * a) (θ + h₀ * b) τ) + gOne a b (κ + h₀ * a) (θ + h₀ * b) τ ^ 3)
      (κ + h₀ * a) (θ + h₀ * b)) h₀ := by
  obtain ⟨K, hK, k1⟩ := slopes_le a b (κ + (|h₀| + 1) * |a|)
  have d := hasDerivAt_cutOn s κ θ a b (W := fun h τ => gTwo a b (κ + h * a) (θ + h * b) τ + gOne a b (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ)
    (W' := fun h τ => gThree a b (κ + h * a) (θ + h * b) τ + 2 * gOne a b (κ + h * a) (θ + h * b) τ * gTwo a b (κ + h * a) (θ + h * b) τ)
    (fun h => (continuous_gTwo _ _ _ _).add ((continuous_gOne _ _ _ _).mul (continuous_gOne _ _ _ _)))
    (fun h => (continuous_gThree _ _ _ _).add ((continuous_const.mul (continuous_gOne _ _ _ _)).mul (continuous_gTwo _ _ _ _)))
    (fun h τ => ((slope_three κ θ a b τ h).add ((slope_two κ θ a b τ h).mul (slope_two κ θ a b τ h))).congr_deriv (by ring)) h₀ (K + 2 * K ^ 2) (fun h hh τ => ?_) (fun h hh τ => ?_)
  · refine d.congr_deriv ?_
    congr 1; funext τ; ring
  · have hp := pOf_nonneg (κ + h * a) (θ + h * b) τ
    obtain ⟨g1, g2, -⟩ := k1 _ (θ + h * b) τ (near_ceiling κ a hh)
    set Q := 1 + pOf (κ + h * a) (θ + h * b) τ
    have hQ : 1 ≤ Q := by simp only [Q]; linarith
    have hK0 : 0 ≤ K := by linarith
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have m1 := mul_le_mul g1 g1 (abs_nonneg _) (by positivity)
    have m2 : K * Q ≤ K * Q ^ 2 := mul_le_mul_of_nonneg_left (le_self_pow₀ hQ (by norm_num)) hK0
    have m3 : 0 ≤ K ^ 2 * Q ^ 2 := by positivity
    linarith
  · have hp := pOf_nonneg (κ + h * a) (θ + h * b) τ
    obtain ⟨g1, g2, g3⟩ := k1 _ (θ + h * b) τ (near_ceiling κ a hh)
    set Q := 1 + pOf (κ + h * a) (θ + h * b) τ
    have hQ : 1 ≤ Q := by simp only [Q]; linarith
    have hK0 : 0 ≤ K := by linarith
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_two]
    have m1 := mul_le_mul g1 g2 (abs_nonneg _) (by positivity)
    have m2 : K * Q ≤ K * Q ^ 3 := mul_le_mul_of_nonneg_left (le_self_pow₀ hQ (by norm_num)) hK0
    have m3 : K ^ 2 * Q ^ 2 ≤ K ^ 2 * Q ^ 3 := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hQ (by norm_num)) (by positivity)
    linarith

/-- The same above `q`. -/
lemma cut_one (h₀ : ℝ) : HasDerivAt (fun h => cut q (fun _ => 1) (κ + h * a) (θ + h * b)) (cut q (gOne a b (κ + h₀ * a) (θ + h₀ * b)) (κ + h₀ * a) (θ + h₀ * b)) h₀ := cutOn_one κ θ a b (Ioi q) h₀

/-- The same above `q`. -/
lemma cut_two (h₀ : ℝ) : HasDerivAt (fun h => cut q (gOne a b (κ + h * a) (θ + h * b)) (κ + h * a) (θ + h * b))
    (cut q (fun τ => gTwo a b (κ + h₀ * a) (θ + h₀ * b) τ + gOne a b (κ + h₀ * a) (θ + h₀ * b) τ * gOne a b (κ + h₀ * a) (θ + h₀ * b) τ) (κ + h₀ * a) (θ + h₀ * b)) h₀ := cutOn_two κ θ a b (Ioi q) h₀

/-- The same above `q`. -/
lemma cut_three (h₀ : ℝ) : HasDerivAt (fun h => cut q (fun τ => gTwo a b (κ + h * a) (θ + h * b) τ + gOne a b (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ) (κ + h * a) (θ + h * b))
    (cut q (fun τ => gThree a b (κ + h₀ * a) (θ + h₀ * b) τ + 3 * (gOne a b (κ + h₀ * a) (θ + h₀ * b) τ * gTwo a b (κ + h₀ * a) (θ + h₀ * b) τ) + gOne a b (κ + h₀ * a) (θ + h₀ * b) τ ^ 3)
      (κ + h₀ * a) (θ + h₀ * b)) h₀ := cutOn_three κ θ a b (Ioi q) h₀

end Moving

lemma cut_pos (q κ θ : ℝ) : 0 < cut q (fun _ => 1) κ θ := by
  have hi : Integrable fun τ => (1 : ℝ) * exp (gOf κ θ τ) := integrable_cut continuous_const (C := 1) fun τ => by
    have hp := pOf_nonneg κ θ τ
    rw [abs_one, one_mul]; exact one_le_pow₀ (by linarith)
  unfold cut
  rw [setIntegral_pos_iff_support_of_nonneg_ae (Eventually.of_forall fun t => by positivity) hi.integrableOn]
  have : Function.support (fun τ => (1 : ℝ) * exp (gOf κ θ τ)) ∩ Ioi q = Ioi q := inter_eq_right.2 fun t _ => by simp
  rw [this]; simp

/-! ### Means are linear -/

/-- `W` has a mean: it is continuous and at most a number times `(1 + P)³`. -/
def Good (κ θ : ℝ) (W : ℝ → ℝ) : Prop := Continuous W ∧ ∃ C, ∀ τ, |W τ| ≤ C * (1 + pOf κ θ τ) ^ 3

variable {q κ θ : ℝ} {V W : ℝ → ℝ}

lemma Good.int (h : Good κ θ W) : Integrable fun τ => W τ * exp (gOf κ θ τ) := by obtain ⟨c, C, hC⟩ := h; exact integrable_cut c hC

lemma Good.add (h : Good κ θ V) (g : Good κ θ W) : Good κ θ fun τ => V τ + W τ := by
  obtain ⟨c, C, hC⟩ := h
  obtain ⟨c', C', hC'⟩ := g
  exact ⟨c.add c', C + C', fun τ => (abs_add_le _ _).trans (by linarith [hC τ, hC' τ])⟩

lemma Good.smul (h : Good κ θ W) (x : ℝ) : Good κ θ fun τ => x * W τ := by
  obtain ⟨c, C, hC⟩ := h
  exact ⟨continuous_const.mul c, |x| * C, fun τ => by rw [abs_mul, mul_assoc]; exact mul_le_mul_of_nonneg_left (hC τ) (abs_nonneg _)⟩

lemma good_const (x : ℝ) : Good κ θ fun _ => x := ⟨continuous_const, |x|, fun τ => by
  have hp := pOf_nonneg κ θ τ
  exact le_mul_of_one_le_right (abs_nonneg _) (one_le_pow₀ (by linarith))⟩

lemma mean_add (h : Good κ θ V) (g : Good κ θ W) : mean q (fun τ => V τ + W τ) κ θ = mean q V κ θ + mean q W κ θ := by
  have e : cut q (fun τ => V τ + W τ) κ θ = cut q V κ θ + cut q W κ θ := by
    unfold cut; rw [← integral_add h.int.integrableOn g.int.integrableOn]
    exact integral_congr_ae (Eventually.of_forall fun τ => by simp only; ring)
  unfold mean; rw [e, add_div]

lemma mean_smul (x : ℝ) : mean q (fun τ => x * W τ) κ θ = x * mean q W κ θ := by
  have e : cut q (fun τ => x * W τ) κ θ = x * cut q W κ θ := by
    unfold cut; rw [← integral_const_mul]
    exact integral_congr_ae (Eventually.of_forall fun τ => by simp only; ring)
  unfold mean; rw [e, mul_div_assoc]

lemma mean_const (x : ℝ) : mean q (fun _ => x) κ θ = x := by
  have := mean_smul (q := q) (κ := κ) (θ := θ) (W := fun _ => 1) x
  simp only [mul_one] at this
  rw [this]; unfold mean; rw [div_self (cut_pos q κ θ).ne', mul_one]

lemma mean_mono (h : Good κ θ V) (g : Good κ θ W) (le : ∀ τ, q < τ → V τ ≤ W τ) : mean q V κ θ ≤ mean q W κ θ := by
  refine div_le_div_of_nonneg_right ?_ (cut_pos q κ θ).le
  exact setIntegral_mono_on h.int.integrableOn g.int.integrableOn measurableSet_Ioi fun τ hτ => mul_le_mul_of_nonneg_right (le τ hτ) (exp_pos _).le

/-- `g'`, `g''`, `g'''` and their products up to the third order have means. -/
lemma good_slopes (a b κ θ : ℝ) : Good κ θ (gOne a b κ θ) ∧ Good κ θ (gTwo a b κ θ) ∧ Good κ θ (gThree a b κ θ) ∧ Good κ θ (fun τ => gOne a b κ θ τ ^ 2) ∧
    Good κ θ (fun τ => gOne a b κ θ τ * gTwo a b κ θ τ) ∧ Good κ θ (fun τ => gOne a b κ θ τ ^ 3) := by
  obtain ⟨K, hK, k⟩ := slopes_le a b κ
  have hK0 : 0 ≤ K := by linarith
  have c1 := continuous_gOne a b κ θ
  have c2 := continuous_gTwo a b κ θ
  have c3 := continuous_gThree a b κ θ
  have up : ∀ τ, ∀ n ≤ 3, (1 + pOf κ θ τ) ^ n ≤ (1 + pOf κ θ τ) ^ 3 := fun τ n hn => pow_le_pow_right₀ (by linarith [pOf_nonneg κ θ τ]) hn
  have one : ∀ τ, 0 ≤ 1 + pOf κ θ τ := fun τ => by linarith [pOf_nonneg κ θ τ]
  have lin : ∀ τ x, |x| ≤ K * (1 + pOf κ θ τ) → |x| ≤ K * (1 + pOf κ θ τ) ^ 3 := fun τ x h => h.trans (mul_le_mul_of_nonneg_left (by simpa using up τ 1 (by norm_num)) hK0)
  refine ⟨⟨c1, K, fun τ => lin τ _ (k κ θ τ le_rfl).1⟩, ⟨c2, K, fun τ => lin τ _ (k κ θ τ le_rfl).2.1⟩, ⟨c3, K, fun τ => lin τ _ (k κ θ τ le_rfl).2.2⟩, ⟨c1.pow 2, K ^ 2, fun τ => ?_⟩,
    ⟨c1.mul c2, K ^ 2, fun τ => ?_⟩, ⟨c1.pow 3, K ^ 3, fun τ => ?_⟩⟩
  · rw [abs_pow]
    calc _ ≤ (K * (1 + pOf κ θ τ)) ^ 2 := pow_le_pow_left₀ (abs_nonneg _) (k κ θ τ le_rfl).1 2
      _ = K ^ 2 * (1 + pOf κ θ τ) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (up τ 2 (by norm_num)) (by positivity)
  · rw [abs_mul]
    calc _ ≤ (K * (1 + pOf κ θ τ)) * (K * (1 + pOf κ θ τ)) := mul_le_mul (k κ θ τ le_rfl).1 (k κ θ τ le_rfl).2.1 (abs_nonneg _) (mul_nonneg hK0 (one τ))
      _ = K ^ 2 * (1 + pOf κ θ τ) ^ 2 := by ring
      _ ≤ _ := mul_le_mul_of_nonneg_left (up τ 2 (by norm_num)) (by positivity)
  · rw [abs_pow]
    calc _ ≤ (K * (1 + pOf κ θ τ)) ^ 3 := pow_le_pow_left₀ (abs_nonneg _) (k κ θ τ le_rfl).1 3
      _ = _ := by ring

section Moments

variable (q a b κ θ)

/-- The variance of `g'`. -/
lemma mean_square : mean q (fun τ => (gOne a b κ θ τ - mean q (gOne a b κ θ) κ θ) ^ 2) κ θ = mean q (fun τ => gOne a b κ θ τ ^ 2) κ θ - mean q (gOne a b κ θ) κ θ ^ 2 := by
  obtain ⟨h1, -, -, h11, -, -⟩ := good_slopes a b κ θ
  set m := mean q (gOne a b κ θ) κ θ with hm
  have e : (fun τ => (gOne a b κ θ τ - m) ^ 2) = fun τ => (gOne a b κ θ τ ^ 2 + -2 * m * gOne a b κ θ τ) + m ^ 2 := by funext τ; ring
  rw [e, mean_add (h11.add (h1.smul _)) (good_const _), mean_add h11 (h1.smul _), mean_smul, mean_const, ← hm]; ring

/-- The covariance of `g'` and `g''`. -/
lemma mean_cross : mean q (fun τ => (gOne a b κ θ τ - mean q (gOne a b κ θ) κ θ) * (gTwo a b κ θ τ - mean q (gTwo a b κ θ) κ θ)) κ θ =
    mean q (fun τ => gOne a b κ θ τ * gTwo a b κ θ τ) κ θ - mean q (gOne a b κ θ) κ θ * mean q (gTwo a b κ θ) κ θ := by
  obtain ⟨h1, h2, -, -, h12, -⟩ := good_slopes a b κ θ
  set m := mean q (gOne a b κ θ) κ θ with hm
  set p := mean q (gTwo a b κ θ) κ θ with hp
  have e : (fun τ => (gOne a b κ θ τ - m) * (gTwo a b κ θ τ - p)) = fun τ => (gOne a b κ θ τ * gTwo a b κ θ τ + -p * gOne a b κ θ τ) + (-m * gTwo a b κ θ τ + m * p) := by funext τ; ring
  rw [e, mean_add (h12.add (h1.smul _)) ((h2.smul _).add (good_const _)), mean_add h12 (h1.smul _), mean_add (h2.smul _) (good_const _), mean_smul, mean_smul, mean_const, ← hm, ← hp]; ring

/-- The third central moment of `g'`. -/
lemma mean_cube : mean q (fun τ => (gOne a b κ θ τ - mean q (gOne a b κ θ) κ θ) ^ 3) κ θ =
    mean q (fun τ => gOne a b κ θ τ ^ 3) κ θ - 3 * mean q (gOne a b κ θ) κ θ * mean q (fun τ => gOne a b κ θ τ ^ 2) κ θ + 2 * mean q (gOne a b κ θ) κ θ ^ 3 := by
  obtain ⟨h1, -, -, h11, -, h111⟩ := good_slopes a b κ θ
  set m := mean q (gOne a b κ θ) κ θ with hm
  have e : (fun τ => (gOne a b κ θ τ - m) ^ 3) = fun τ => (gOne a b κ θ τ ^ 3 + -3 * m * gOne a b κ θ τ ^ 2) + (3 * m ^ 2 * gOne a b κ θ τ + -m ^ 3) := by funext τ; ring
  rw [e, mean_add (h111.add (h11.smul _)) ((h1.smul _).add (good_const _)), mean_add h111 (h11.smul _), mean_add (h1.smul _) (good_const _), mean_smul, mean_smul, mean_const, ← hm]; ring

end Moments

section Slopes

variable (q κ θ a b : ℝ)

/-- What the unit adds along the line. -/
noncomputable def runningPart (h : ℝ) : ℝ := log (cut q (fun _ => 1) (κ + h * a) (θ + h * b))

/-- The mean of `g'`. -/
noncomputable def runOne (q a b κ θ : ℝ) : ℝ := mean q (gOne a b κ θ) κ θ

/-- The mean of `g''` and the variance of `g'`. -/
noncomputable def runTwo (q a b κ θ : ℝ) : ℝ := mean q (gTwo a b κ θ) κ θ + mean q (fun τ => (gOne a b κ θ τ - mean q (gOne a b κ θ) κ θ) ^ 2) κ θ

/-- The mean of `g'''`, three times the covariance of `g'` and `g''`, and the third central moment of `g'`. -/
noncomputable def runThree (q a b κ θ : ℝ) : ℝ :=
  mean q (gThree a b κ θ) κ θ + 3 * mean q (fun τ => (gOne a b κ θ τ - mean q (gOne a b κ θ) κ θ) * (gTwo a b κ θ τ - mean q (gTwo a b κ θ) κ θ)) κ θ +
    mean q (fun τ => (gOne a b κ θ τ - mean q (gOne a b κ θ) κ θ) ^ 3) κ θ

/-- **Lemma 1** of gamma_direct.rst for a unit still running. Along any line its first three slopes are `E[g']`, `E[g''] + Var(g')` and `E[g'''] + 3 Cov(g', g'') + E[(g' - E g')³]`, the means being those of the law
cut off to the ages above the unit's. -/
theorem running_slopes (h : ℝ) : HasDerivAt (runningPart q κ θ a b) (runOne q a b (κ + h * a) (θ + h * b)) h ∧
    HasDerivAt (fun h => runOne q a b (κ + h * a) (θ + h * b)) (runTwo q a b (κ + h * a) (θ + h * b)) h ∧
    HasDerivAt (fun h => runTwo q a b (κ + h * a) (θ + h * b)) (runThree q a b (κ + h * a) (θ + h * b)) h := by
  have p0 := fun h => cut_pos q (κ + h * a) (θ + h * b)
  have d0 := cut_one q κ θ a b h
  have d1 := cut_two q κ θ a b h
  have d2 := cut_three q κ θ a b h
  obtain ⟨h1, h2, h3, h11, h12, h111⟩ := good_slopes a b (κ + h * a) (θ + h * b)
  -- the integrals as means
  have e2 : ∀ h, mean q (fun τ => gTwo a b (κ + h * a) (θ + h * b) τ + gOne a b (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ) (κ + h * a) (θ + h * b) =
      mean q (gTwo a b (κ + h * a) (θ + h * b)) (κ + h * a) (θ + h * b) + mean q (fun τ => gOne a b (κ + h * a) (θ + h * b) τ ^ 2) (κ + h * a) (θ + h * b) := fun h => by
    obtain ⟨-, h2, -, h11, -, -⟩ := good_slopes a b (κ + h * a) (θ + h * b)
    rw [← mean_add h2 h11]; congr 1; funext τ; ring
  have e3 : mean q (fun τ => gThree a b (κ + h * a) (θ + h * b) τ + 3 * (gOne a b (κ + h * a) (θ + h * b) τ * gTwo a b (κ + h * a) (θ + h * b) τ) + gOne a b (κ + h * a) (θ + h * b) τ ^ 3)
      (κ + h * a) (θ + h * b) = mean q (gThree a b (κ + h * a) (θ + h * b)) (κ + h * a) (θ + h * b) +
        3 * mean q (fun τ => gOne a b (κ + h * a) (θ + h * b) τ * gTwo a b (κ + h * a) (θ + h * b) τ) (κ + h * a) (θ + h * b) + mean q (fun τ => gOne a b (κ + h * a) (θ + h * b) τ ^ 3) (κ + h * a) (θ + h * b) := by
    rw [mean_add (h3.add (h12.smul _)) h111, mean_add h3 (h12.smul _), mean_smul]
  have q0 := (p0 h).ne'
  have f3 : ∀ x y z w : ℝ, z ≠ 0 → (x * z - y * w) / z ^ 2 = x / z - y / z * (w / z) := fun x y z w hz => by field_simp
  have s1 : HasDerivAt (fun h => runOne q a b (κ + h * a) (θ + h * b)) (runTwo q a b (κ + h * a) (θ + h * b)) h := by
    refine (d1.div d0 q0).congr_deriv ?_
    rw [f3 _ _ _ _ q0]
    unfold runTwo; rw [mean_square]
    have := e2 h
    unfold mean at this ⊢
    rw [this]; ring
  refine ⟨d0.log q0, s1, ?_⟩
  have e : (fun h => runTwo q a b (κ + h * a) (θ + h * b)) = fun h => mean q (fun τ => gTwo a b (κ + h * a) (θ + h * b) τ + gOne a b (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ)
      (κ + h * a) (θ + h * b) - runOne q a b (κ + h * a) (θ + h * b) ^ 2 := by
    funext h; rw [e2 h]; unfold runTwo runOne; rw [mean_square]; ring
  rw [e]
  have d : HasDerivAt (fun h => mean q (fun τ => gTwo a b (κ + h * a) (θ + h * b) τ + gOne a b (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ) (κ + h * a) (θ + h * b)) _ h := d2.div d0 q0
  refine (d.sub (s1.pow 2)).congr_deriv ?_
  rw [f3 _ _ _ _ q0]
  have t3 := e3
  have t2 := e2 h
  unfold runThree runTwo runOne
  rw [mean_square, mean_cross, mean_cube]
  unfold mean at t3 t2 ⊢
  rw [t3, t2]; push_cast; ring

/-- What the unit adds: the log of its chance to outlive `c`. -/
lemma log_surv {c : ℝ} (hc : 0 < c) (κ θ : ℝ) : gammaSurv (exp κ) (exp (κ - θ)) c = cut (log c) (fun _ => 1) κ θ := by
  rw [surv_at hc]
  have s : above (exp κ) (log c - θ) = ∫ τ in Ioi (log c), core (exp κ) (τ - θ) := by
    unfold above; rw [shift_Ioi, shift_Ioi (fun τ => core (exp κ) (τ - θ)) (log c)]
    refine integral_congr_ae (Eventually.of_forall fun v => ?_)
    simp only; congr 1; ring
  rw [s, ← integral_div]; unfold cut
  refine integral_congr_ae (Eventually.of_forall fun τ => ?_)
  simp only [core, gOf, pOf]; rw [one_mul, exp_sub, exp_neg (log _), exp_log (bigN_pos (exp_pos κ)), exp_neg]; field_simp

end Slopes

end Surpyval.GammaDirectRunning

#print axioms Surpyval.GammaDirectRunning.running_slopes
#print axioms Surpyval.GammaDirectRunning.log_surv
