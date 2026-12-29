import SurpyvalProofs.GammaDirectLik

/-!
# The slopes of the log-likelihood in one direction, along another

For Theorem 2 (ii) of `docs/proofs/gamma_direct.rst`. `lik_mixed`: the slope along `(a, b)` of the first slope in the direction `(c, d)` is `a c X + (a d + b c) Y + b d Z`, with the three second slopes `X`, `Y`, `Z` of `GammaDirectLik.lean`, so that these are the entries of the
matrix of second slopes. `lik_third`: along any line the second slopes have a slope themselves, that depends on the place without a jump. So near any place they change by at most a number times the distance.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectMix

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaBetaGompertzExists GammaDirectRunning GammaDirectLik

/-- The slope of `g` in `(c, d)`, along `(a, b)`. -/
noncomputable def gMix (a b c d κ θ τ : ℝ) : ℝ :=
  a * c * (beta (exp κ) - spread (exp κ) - pOf κ θ τ) + (a * d + b * c) * eOf κ θ τ - b * d * (exp κ + eOf κ θ τ)

/-- The slope of the second slope of `g` in `(c, d)`, along `(a, b)`. -/
noncomputable def gMore (a b c d κ θ τ : ℝ) : ℝ :=
  c ^ 2 * a * (beta (exp κ) - spread (exp κ) - exp κ * spreadSlope (exp κ) - pOf κ θ τ) + c ^ 2 * b * eOf κ θ τ + 2 * c * d * a * eOf κ θ τ - 2 * c * d * b * (exp κ + eOf κ θ τ) -
    d ^ 2 * a * (exp κ + eOf κ θ τ) + d ^ 2 * b * (exp κ + eOf κ θ τ)

section Line

variable (κ θ a b c d τ h : ℝ)

lemma line_gOne : HasDerivAt (fun h => gOne c d (κ + h * a) (θ + h * b) τ) (gMix a b c d (κ + h * a) (θ + h * b) τ) h := by
  refine ((((line_beta κ a h).sub (line_p κ θ a b τ h)).const_mul c).add ((line_e κ θ a b τ h).const_mul d)).congr_deriv ?_
  unfold gMix; ring

lemma line_gTwo : HasDerivAt (fun h => gTwo c d (κ + h * a) (θ + h * b) τ) (gMore a b c d (κ + h * a) (θ + h * b) τ) h := by
  refine (((((line_beta κ a h).sub (line_spread κ a h)).sub (line_p κ θ a b τ h)).const_mul (c ^ 2)).add ((line_e κ θ a b τ h).const_mul (2 * c * d))).sub
    (((line_k κ a h).add (line_e κ θ a b τ h)).const_mul (d ^ 2)) |>.congr_deriv ?_
  unfold gMore; ring

end Line

/-- Both are at most a number times `1 + P`, for shapes up to a given one. -/
lemma mix_le (a b c d κ₂ : ℝ) : ∃ C, 1 ≤ C ∧ ∀ κ θ τ, κ ≤ κ₂ → |gMix a b c d κ θ τ| ≤ C * (1 + pOf κ θ τ) ∧ |gMore a b c d κ θ τ| ≤ C * (1 + pOf κ θ τ) := by
  set K := exp κ₂ with hK
  have hK0 : 0 < K := exp_pos _
  set S := |a * c| + |a * d + b * c| + |b * d| + |c ^ 2 * a| + |c ^ 2 * b| + |2 * c * d * a| + |2 * c * d * b| + |d ^ 2 * a| + |d ^ 2 * b| with hS
  have hS0 : 0 ≤ S := by positivity
  refine ⟨1 + S * (3 + 2 * K), by have : 0 ≤ S * (3 + 2 * K) := by positivity
                                  linarith, fun κ θ τ h => ?_⟩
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
  have p2 : |beta (exp κ) - spread (exp κ) - pOf κ θ τ| ≤ (3 + 2 * K) * Q := le_trans (abs_le.2 ⟨by linarith, by linarith⟩) hB
  have p3 : |beta (exp κ) - spread (exp κ) - exp κ * spreadSlope (exp κ) - pOf κ θ τ| ≤ (3 + 2 * K) * Q := by
    have : 2 * Q ≤ (3 + 2 * K) * Q := by gcongr; linarith
    exact le_trans (abs_le.2 ⟨by linarith, by linarith⟩) this
  set Y := (3 + 2 * K) * Q with hY
  have hY0 : 0 ≤ Y := by positivity
  have fin : ∀ x, |x| ≤ S * Y → |x| ≤ (1 + S * (3 + 2 * K)) * Q := fun x h1 => by rw [hY] at h1; linarith
  have m : ∀ x y, |y| ≤ Y → |x * y| ≤ |x| * Y := fun x y hy => by rw [abs_mul]; exact mul_le_mul_of_nonneg_left hy (abs_nonneg _)
  have pos : ∀ x : ℝ, 0 ≤ |x| * Y := fun x => mul_nonneg (abs_nonneg _) hY0
  constructor
  · refine fin _ ?_
    unfold gMix
    have q1 := abs_le.1 (m (a * c) _ p2)
    have q2 := abs_le.1 (m (a * d + b * c) _ e1)
    have q3 := abs_le.1 (m (b * d) _ e2)
    have r1 := pos (c ^ 2 * a); have r2 := pos (c ^ 2 * b); have r3 := pos (2 * c * d * a); have r4 := pos (2 * c * d * b); have r5 := pos (d ^ 2 * a); have r6 := pos (d ^ 2 * b)
    rw [hS, abs_le]; constructor <;> linarith [q1.1, q1.2, q2.1, q2.2, q3.1, q3.2]
  · refine fin _ ?_
    unfold gMore
    have q1 := abs_le.1 (m (c ^ 2 * a) _ p3)
    have q2 := abs_le.1 (m (c ^ 2 * b) _ e1)
    have q3 := abs_le.1 (m (2 * c * d * a) _ e1)
    have q4 := abs_le.1 (m (2 * c * d * b) _ e2)
    have q5 := abs_le.1 (m (d ^ 2 * a) _ e2)
    have q6 := abs_le.1 (m (d ^ 2 * b) _ e2)
    have r1 := pos (a * c); have r2 := pos (a * d + b * c); have r3 := pos (b * d)
    rw [hS, abs_le]; constructor <;> linarith [q1.1, q1.2, q2.1, q2.2, q3.1, q3.2, q4.1, q4.2, q5.1, q5.2, q6.1, q6.2]

lemma continuous_shapes : (Continuous fun p : ℝ × ℝ × ℝ => beta (exp p.1)) ∧ (Continuous fun p : ℝ × ℝ × ℝ => spread (exp p.1)) :=
  ⟨(continuous_iff_continuousAt.2 fun x => (hasDerivAt_beta x).continuousAt).comp continuous_fst,
    (continuous_iff_continuousAt.2 fun x => ContinuousAt.comp (f := exp) (g := spread) (hasDerivAt_spread (exp_pos x)).continuousAt continuous_exp.continuousAt : Continuous fun κ : ℝ => spread (exp κ)).comp continuous_fst⟩

lemma continuous_gMix_all (a b c d : ℝ) : Continuous fun p : ℝ × ℝ × ℝ => gMix a b c d p.1 p.2.1 p.2.2 := by
  obtain ⟨h1, h2⟩ := continuous_shapes
  have := continuous_phi
  unfold gMix pOf eOf; fun_prop

/-- At one place it is a function of the age without a jump. -/
lemma continuous_gMore (a b c d κ θ : ℝ) : Continuous (gMore a b c d κ θ) := by have := continuous_pOf κ θ; have := continuous_eOf κ θ; unfold gMore; fun_prop

lemma continuous_gMix (a b c d κ θ : ℝ) : Continuous (gMix a b c d κ θ) := by have := continuous_pOf κ θ; have := continuous_eOf κ θ; unfold gMix; fun_prop

/-! ## A running unit -/

section Running

variable (q κ θ a b c d h : ℝ)

lemma pow_up {Q : ℝ} (hQ : 1 ≤ Q) {m n : ℕ} (h : m ≤ n) {C : ℝ} (hC : 0 ≤ C) : C * Q ^ m ≤ C * Q ^ n := mul_le_mul_of_nonneg_left (pow_le_pow_right₀ hQ h) hC

/-- The slope of the mean of the slope in `(c, d)`, along `(a, b)`. -/
lemma run_one_along : HasDerivAt (fun h => runOne q c d (κ + h * a) (θ + h * b))
    (mean q (fun τ => gMix a b c d (κ + h * a) (θ + h * b) τ + gOne c d (κ + h * a) (θ + h * b) τ * gOne a b (κ + h * a) (θ + h * b) τ) (κ + h * a) (θ + h * b) -
      runOne q c d (κ + h * a) (θ + h * b) * runOne q a b (κ + h * a) (θ + h * b)) h := by
  obtain ⟨K1, hK1, k1⟩ := slopes_le c d (κ + (|h| + 1) * |a|)
  obtain ⟨K2, hK2, k2⟩ := mix_le a b c d (κ + (|h| + 1) * |a|)
  have d1 := hasDerivAt_cut q κ θ a b (W := fun h => gOne c d (κ + h * a) (θ + h * b)) (W' := fun h => gMix a b c d (κ + h * a) (θ + h * b)) (fun h => continuous_gOne _ _ _ _) (fun h => continuous_gMix _ _ _ _ _ _)
    (fun h τ => line_gOne κ θ a b c d τ h) h (K1 + K2)
    (fun h' hh τ => by
      have hQ : 1 ≤ 1 + pOf (κ + h' * a) (θ + h' * b) τ := by linarith [pOf_nonneg (κ + h' * a) (θ + h' * b) τ]
      have x1 := (k1 _ (θ + h' * b) τ (near_ceiling κ a hh)).1
      have x2 := pow_up hQ (by norm_num : 1 ≤ 2) (by linarith : 0 ≤ K1)
      have x3 : 0 ≤ K2 * (1 + pOf (κ + h' * a) (θ + h' * b) τ) ^ 2 := by positivity
      rw [pow_one] at x2; linarith)
    (fun h' hh τ => by
      have hQ : 1 ≤ 1 + pOf (κ + h' * a) (θ + h' * b) τ := by linarith [pOf_nonneg (κ + h' * a) (θ + h' * b) τ]
      have x1 := (k2 _ (θ + h' * b) τ (near_ceiling κ a hh)).1
      have x2 := pow_up hQ (by norm_num : 1 ≤ 3) (by linarith : 0 ≤ K2)
      have x3 : 0 ≤ K1 * (1 + pOf (κ + h' * a) (θ + h' * b) τ) ^ 3 := by positivity
      rw [pow_one] at x2; linarith)
  have p := (cut_pos q (κ + h * a) (θ + h * b)).ne'
  refine (d1.div (cut_one q κ θ a b h) p).congr_deriv ?_
  unfold runOne mean; field_simp

/-- It is `a c X + (a d + b c) Y + b d Z`. -/
lemma run_mixed : HasDerivAt (fun h => runOne q c d (κ + h * a) (θ + h * b))
    (a * c * runTwo q 1 0 (κ + h * a) (θ + h * b) + (a * d + b * c) * ((runTwo q 1 1 (κ + h * a) (θ + h * b) - runTwo q 1 0 (κ + h * a) (θ + h * b) - runTwo q 0 1 (κ + h * a) (θ + h * b)) / 2) +
      b * d * runTwo q 0 1 (κ + h * a) (θ + h * b)) h := by
  refine (run_one_along q κ θ a b c d h).congr_deriv ?_
  generalize κ + h * a = κ
  generalize θ + h * b = θ
  have g : ∀ a b, Good κ θ fun τ => gTwo a b κ θ τ + gOne a b κ θ τ ^ 2 := fun a b => (good_slopes a b κ θ).2.1.add (good_slopes a b κ θ).2.2.2.1
  have e : (fun τ => gMix a b c d κ θ τ + gOne c d κ θ τ * gOne a b κ θ τ) = fun τ =>
      ((a * c - (a * d + b * c) / 2) * (gTwo 1 0 κ θ τ + gOne 1 0 κ θ τ ^ 2) + (a * d + b * c) / 2 * (gTwo 1 1 κ θ τ + gOne 1 1 κ θ τ ^ 2)) + (b * d - (a * d + b * c) / 2) * (gTwo 0 1 κ θ τ + gOne 0 1 κ θ τ ^ 2) := by
    funext τ; unfold gMix gTwo gOne; ring
  rw [e, mean_add (((g 1 0).smul _).add ((g 1 1).smul _)) ((g 0 1).smul _), mean_add ((g 1 0).smul _) ((g 1 1).smul _), mean_smul, mean_smul, mean_smul, runOne_linear q a b, runOne_linear q c d]
  simp only [runTwo_eq]; rw [runOne_linear q 1 1]; ring

/-- `E[(1 + P)³]` is bounded over a box. -/
lemma cube_mean (R : ℝ) : ∃ B, 0 ≤ B ∧ ∀ κ θ, |κ| ≤ R → |θ| ≤ R → mean q (fun τ => (1 + pOf κ θ τ) ^ 3) κ θ ≤ B := by
  have c : Continuous fun p : ℝ × ℝ => mean q (fun τ => (1 + pOf p.1 p.2 τ) ^ 3) p.1 p.2 := by
    refine continuous_mean q (W := fun κ θ τ => (1 + pOf κ θ τ) ^ 3) (by have := continuous_phi; unfold pOf; fun_prop) fun _ => ⟨1, fun κ θ τ _ => ?_⟩
    have := pOf_nonneg κ θ τ
    rw [abs_of_nonneg (by positivity), one_mul]
  obtain ⟨B, hB⟩ := ((isCompact_Icc (a := -R) (b := R)).prod (isCompact_Icc (a := -R) (b := R))).exists_bound_of_continuousOn c.continuousOn
  exact ⟨max B 0, le_max_right _ _, fun κ θ h1 h2 => ((le_abs_self _).trans (hB (κ, θ) ⟨abs_le.1 h1, abs_le.1 h2⟩)).trans (le_max_left _ _)⟩

lemma mean_abs {κ θ : ℝ} {V : ℝ → ℝ} {C : ℝ} (hV : Continuous V) (h : ∀ τ, |V τ| ≤ C * (1 + pOf κ θ τ) ^ 3) : |mean q V κ θ| ≤ C * mean q (fun τ => (1 + pOf κ θ τ) ^ 3) κ θ := by
  have cP : Continuous fun τ => (1 + pOf κ θ τ) ^ 3 := by have := continuous_pOf κ θ; fun_prop
  have gP : Good κ θ fun τ => (1 + pOf κ θ τ) ^ 3 := ⟨cP, 1, fun τ => by have := pOf_nonneg κ θ τ; rw [abs_of_nonneg (by positivity), one_mul]⟩
  have gV : Good κ θ V := ⟨hV, C, h⟩
  rw [← mean_smul, abs_le]
  constructor
  · have := mean_mono (q := q) (gP.smul (-C)) gV fun τ _ => by have := (abs_le.1 (h τ)).1; linarith
    rw [mean_smul] at this ⊢; linarith
  · exact mean_mono gV (gP.smul C) fun τ _ => (abs_le.1 (h τ)).2

/-- Over a box the second slopes of a running unit in `(c, d)` have bounded slopes along `(a, b)`. -/
lemma run_third (a b c d R : ℝ) : ∃ C, 0 ≤ C ∧ ∀ κ θ, |κ| ≤ R → |θ| ≤ R → ∃ y, |y| ≤ C ∧ HasDerivAt (fun h => runTwo q c d (κ + h * a) (θ + h * b)) y 0 := by
  obtain ⟨B, hB, mB⟩ := cube_mean q R
  obtain ⟨K1, hK1, k1⟩ := slopes_le c d (R + 1 * |a|)
  obtain ⟨K2, hK2, k2⟩ := mix_le a b c d (R + 1 * |a|)
  obtain ⟨K3, hK3, k3⟩ := slopes_le a b (R + 1 * |a|)
  -- `U = g'' + g'²` and its slope
  set U : ℝ → ℝ → ℝ → ℝ := fun κ θ τ => gTwo c d κ θ τ + gOne c d κ θ τ ^ 2 with hU
  set V : ℝ → ℝ → ℝ → ℝ := fun κ θ τ => gMore a b c d κ θ τ + 2 * gOne c d κ θ τ * gMix a b c d κ θ τ with hV
  have cU : ∀ κ θ, Continuous (U κ θ) := fun κ θ => (continuous_gTwo _ _ _ _).add ((continuous_gOne _ _ _ _).pow 2)
  have cV : ∀ κ θ, Continuous (V κ θ) := fun κ θ => (continuous_gMore _ _ _ _ _ _).add ((continuous_const.mul (continuous_gOne _ _ _ _)).mul (continuous_gMix _ _ _ _ _ _))
  set C0 := K1 + K1 ^ 2 + K2 + 2 * K1 * K2 with hC0
  have hC00 : 0 ≤ C0 := by positivity
  have bU : ∀ κ θ τ, κ ≤ R + 1 * |a| → |U κ θ τ| ≤ C0 * (1 + pOf κ θ τ) ^ 2 := fun κ θ τ hκ => by
    have hQ : 1 ≤ 1 + pOf κ θ τ := by linarith [pOf_nonneg κ θ τ]
    obtain ⟨g1, g2, -⟩ := k1 κ θ τ hκ
    refine (abs_add_le _ _).trans ?_
    rw [abs_pow]
    have m1 := pow_le_pow_left₀ (abs_nonneg _) g1 2
    have m2 := pow_up hQ (by norm_num : 1 ≤ 2) (by linarith : 0 ≤ K1)
    have m3 : 0 ≤ (K2 + 2 * K1 * K2) * (1 + pOf κ θ τ) ^ 2 := by positivity
    rw [pow_one] at m2; rw [hC0]; linarith
  have bV : ∀ κ θ τ, κ ≤ R + 1 * |a| → |V κ θ τ| ≤ C0 * (1 + pOf κ θ τ) ^ 2 := fun κ θ τ hκ => by
    have hQ : 1 ≤ 1 + pOf κ θ τ := by linarith [pOf_nonneg κ θ τ]
    have g1 := (k1 κ θ τ hκ).1
    obtain ⟨g2, g3⟩ := k2 κ θ τ hκ
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul, abs_mul, abs_two]
    have m1 := mul_le_mul g1 g2 (abs_nonneg _) (by positivity)
    have m2 := pow_up hQ (by norm_num : 1 ≤ 2) (by linarith : 0 ≤ K2)
    have m3 : 0 ≤ (K1 + K1 ^ 2) * (1 + pOf κ θ τ) ^ 2 := by positivity
    rw [pow_one] at m2; rw [hC0]; linarith
  have cube : ∀ {κ θ τ C} {x : ℝ}, 0 ≤ C → |x| ≤ C * (1 + pOf κ θ τ) ^ 2 → |x| ≤ C * (1 + pOf κ θ τ) ^ 3 := fun {κ θ τ C x} hC h =>
    h.trans (pow_up (by linarith [pOf_nonneg κ θ τ]) (by norm_num) hC)
  refine ⟨(C0 + C0 * K3) * B + C0 * B * (K3 * B) + 2 * (K1 * B) * ((K2 + K1 * K3) * B + K1 * B * (K3 * B)), by positivity, fun κ θ hκ hθ => ?_⟩
  have hκ1 : κ ≤ R + 1 * |a| := by have := (abs_le.1 hκ).2; have := abs_nonneg a; linarith
  have near : ∀ h : ℝ, |h - 0| ≤ 1 → κ + h * a ≤ R + 1 * |a| := fun h hh => by
    rw [sub_zero] at hh
    have : |h * a| ≤ 1 * |a| := by rw [abs_mul]; gcongr
    linarith [(abs_le.1 hκ).2, (abs_le.1 this).2]
  have dU := hasDerivAt_cut q κ θ a b (W := fun h => U (κ + h * a) (θ + h * b)) (W' := fun h => V (κ + h * a) (θ + h * b)) (fun h => cU _ _) (fun h => cV _ _)
    (fun h τ => ((line_gTwo κ θ a b c d τ h).add ((line_gOne κ θ a b c d τ h).pow 2)).congr_deriv (by simp only [hV]; push_cast; ring)) 0 C0
    (fun h hh τ => bU _ _ τ (near h hh)) (fun h hh τ => cube hC00 (bV _ _ τ (near h hh)))
  have p := cut_pos q (κ + 0 * a) (θ + 0 * b)
  have f : ∀ h, runTwo q c d (κ + h * a) (θ + h * b) = cut q (U (κ + h * a) (θ + h * b)) (κ + h * a) (θ + h * b) / cut q (fun _ => 1) (κ + h * a) (θ + h * b) - runOne q c d (κ + h * a) (θ + h * b) ^ 2 := fun h => by
    rw [runTwo_eq]; rfl
  have dT := ((dU.div (cut_one q κ θ a b 0) p.ne').sub ((run_one_along q κ θ a b c d 0).pow 2)).congr_of_eventuallyEq (Eventually.of_forall f)
  refine ⟨_, ?_, dT⟩
  simp only [zero_mul, add_zero] at p ⊢
  have mP := mB κ θ hκ hθ
  have mP0 : 0 ≤ mean q (fun τ => (1 + pOf κ θ τ) ^ 3) κ θ := by
    unfold mean cut; refine div_nonneg (integral_nonneg fun τ => ?_) (cut_pos q κ θ).le
    have := pOf_nonneg κ θ τ
    simp only [Pi.zero_apply]; positivity
  -- each part is a mean
  have form : (cut q (fun τ => V κ θ τ + U κ θ τ * gOne a b κ θ τ) κ θ * cut q (fun _ => 1) κ θ - cut q (U κ θ) κ θ * cut q (gOne a b κ θ) κ θ) / cut q (fun _ => 1) κ θ ^ 2 =
      mean q (fun τ => V κ θ τ + U κ θ τ * gOne a b κ θ τ) κ θ - mean q (U κ θ) κ θ * runOne q a b κ θ := by unfold mean runOne mean; field_simp
  rw [form]
  have up : ∀ {C V}, 0 ≤ C → |mean q V κ θ| ≤ C * mean q (fun τ => (1 + pOf κ θ τ) ^ 3) κ θ → |mean q V κ θ| ≤ C * B := fun hC h => h.trans (mul_le_mul_of_nonneg_left mP hC)
  have hQ : ∀ τ, 1 ≤ 1 + pOf κ θ τ := fun τ => by linarith [pOf_nonneg κ θ τ]
  have lin : ∀ {τ C} {x : ℝ}, 0 ≤ C → |x| ≤ C * (1 + pOf κ θ τ) → |x| ≤ C * (1 + pOf κ θ τ) ^ 3 := fun {τ C x} hC h => by
    have := pow_up (hQ τ) (by norm_num : 1 ≤ 3) hC; rw [pow_one] at this; exact h.trans this
  have x1 : |mean q (fun τ => V κ θ τ + U κ θ τ * gOne a b κ θ τ) κ θ| ≤ (C0 + C0 * K3) * B := up (by positivity) (mean_abs q ((cV _ _).add ((cU _ _).mul (continuous_gOne _ _ _ _))) fun τ => by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have m := mul_le_mul (bU κ θ τ hκ1) (k3 κ θ τ hκ1).1 (abs_nonneg _) (by have := hQ τ; positivity)
    linarith [cube hC00 (bV κ θ τ hκ1)])
  have x2 : |mean q (U κ θ) κ θ| ≤ C0 * B := up hC00 (mean_abs q (cU _ _) fun τ => cube hC00 (bU κ θ τ hκ1))
  have x3 : |runOne q a b κ θ| ≤ K3 * B := up (by linarith) (mean_abs q (continuous_gOne _ _ _ _) fun τ => lin (by linarith) (k3 κ θ τ hκ1).1)
  have x4 : |runOne q c d κ θ| ≤ K1 * B := up (by linarith) (mean_abs q (continuous_gOne _ _ _ _) fun τ => lin (by linarith) (k1 κ θ τ hκ1).1)
  have x5 : |mean q (fun τ => gMix a b c d κ θ τ + gOne c d κ θ τ * gOne a b κ θ τ) κ θ| ≤ (K2 + K1 * K3) * B := up (by positivity) (mean_abs q ((continuous_gMix _ _ _ _ _ _).add ((continuous_gOne _ _ _ _).mul (continuous_gOne _ _ _ _))) fun τ => by
    refine (abs_add_le _ _).trans ?_
    rw [abs_mul]
    have m := mul_le_mul (k1 κ θ τ hκ1).1 (k3 κ θ τ hκ1).1 (abs_nonneg _) (by have := hQ τ; positivity)
    have m2 := pow_up (hQ τ) (by norm_num : 2 ≤ 3) (by positivity : 0 ≤ K1 * K3)
    linarith [lin (by linarith) (k2 κ θ τ hκ1).1])
  have y1 : |mean q (U κ θ) κ θ * runOne q a b κ θ| ≤ C0 * B * (K3 * B) := by rw [abs_mul]; exact mul_le_mul x2 x3 (abs_nonneg _) (by positivity)
  have y2 : |runOne q c d κ θ * runOne q a b κ θ| ≤ K1 * B * (K3 * B) := by rw [abs_mul]; exact mul_le_mul x4 x3 (abs_nonneg _) (by positivity)
  have y3 : |mean q (fun τ => gMix a b c d κ θ τ + gOne c d κ θ τ * gOne a b κ θ τ) κ θ - runOne q c d κ θ * runOne q a b κ θ| ≤ (K2 + K1 * K3) * B + K1 * B * (K3 * B) := (abs_sub _ _).trans (by linarith)
  have y4 : |2 * runOne q c d κ θ * (mean q (fun τ => gMix a b c d κ θ τ + gOne c d κ θ τ * gOne a b κ θ τ) κ θ - runOne q c d κ θ * runOne q a b κ θ)| ≤ 2 * (K1 * B) * ((K2 + K1 * K3) * B + K1 * B * (K3 * B)) := by
    rw [abs_mul, abs_mul, abs_two]
    exact mul_le_mul (by linarith) y3 (abs_nonneg _) (by positivity)
  refine (abs_sub _ _).trans (add_le_add ((abs_sub _ _).trans (add_le_add x1 y1)) ?_)
  refine le_trans (le_of_eq ?_) y4
  congr 1; push_cast; ring

end Running

/-! ## The rows -/

variable {rows : List Row}

/-- The three second slopes. -/
noncomputable def bendX (rows : List Row) (κ θ : ℝ) : ℝ := likTwo rows 1 0 κ θ
/-- The mixed one. -/
noncomputable def bendY (rows : List Row) (κ θ : ℝ) : ℝ := likCross rows κ θ
/-- The one in `θ`. -/
noncomputable def bendZ (rows : List Row) (κ θ : ℝ) : ℝ := likTwo rows 0 1 κ θ

/-- **The slope along `(a, b)` of the first slope in `(c, d)`.** -/
theorem lik_mixed (h : ∀ row ∈ rows, row.Watched) (κ θ a b c d t : ℝ) : HasDerivAt (fun t => likOne rows c d (κ + t * a) (θ + t * b))
    (a * c * bendX rows (κ + t * a) (θ + t * b) + (a * d + b * c) * bendY rows (κ + t * a) (θ + t * b) + b * d * bendZ rows (κ + t * a) (θ + t * b)) t := by
  have each : ∀ row ∈ rows, HasDerivAt (fun t => rowOne c d (κ + t * a) (θ + t * b) row) (a * c * rowTwo 1 0 (κ + t * a) (θ + t * b) row +
      (a * d + b * c) * ((rowTwo 1 1 (κ + t * a) (θ + t * b) row - rowTwo 1 0 (κ + t * a) (θ + t * b) row - rowTwo 0 1 (κ + t * a) (θ + t * b) row) / 2) + b * d * rowTwo 0 1 (κ + t * a) (θ + t * b) row) t := fun row hr => by
    have hw := h row hr
    obtain ⟨seen, l, r, n⟩ := row
    rcases hw.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
    · refine (line_gOne κ θ a b c d (log x) t).congr_deriv ?_
      simp only [rowTwo]; unfold gMix gTwo; ring
    · exact run_mixed (log x) κ θ a b c d t
  refine (hasDerivAt_listSum (f' := fun row t => a * c * rowTwo 1 0 (κ + t * a) (θ + t * b) row +
      (a * d + b * c) * ((rowTwo 1 1 (κ + t * a) (θ + t * b) row - rowTwo 1 0 (κ + t * a) (θ + t * b) row - rowTwo 0 1 (κ + t * a) (θ + t * b) row) / 2) + b * d * rowTwo 0 1 (κ + t * a) (θ + t * b) row) each).congr_deriv ?_
  unfold bendX bendY bendZ likCross likTwo
  clear each h
  induction rows with
  | nil => simp
  | cons row rest ih => simp only [List.map_cons, List.sum_cons]; rw [ih]; ring

/-- Over a box the second slopes in `(c, d)` have bounded slopes along `(a, b)`. -/
lemma lik_third (h : ∀ row ∈ rows, row.Watched) (a b c d R : ℝ) :
    ∃ C, 0 ≤ C ∧ ∀ κ θ, |κ| ≤ R → |θ| ≤ R → ∃ y, |y| ≤ C ∧ HasDerivAt (fun t => likTwo rows c d (κ + t * a) (θ + t * b)) y 0 := by
  unfold likTwo
  induction rows with
  | nil => exact ⟨0, le_rfl, fun κ θ _ _ => ⟨0, by simp, by simpa using hasDerivAt_const (0 : ℝ) (0 : ℝ)⟩⟩
  | cons row rest ih =>
    obtain ⟨C, hC, ih⟩ := ih fun q hq => h q (by simp [hq])
    have hw := h row (by simp)
    have one : ∃ C, 0 ≤ C ∧ ∀ κ θ, |κ| ≤ R → |θ| ≤ R → ∃ y, |y| ≤ C ∧ HasDerivAt (fun t => rowTwo c d (κ + t * a) (θ + t * b) row) y 0 := by
      obtain ⟨seen, l, r, n⟩ := row
      rcases hw.2 with ⟨x, e⟩ | ⟨x, e⟩ <;> simp only at e <;> subst e
      · obtain ⟨K, hK, k⟩ := mix_le a b c d R
        obtain ⟨B, hB⟩ := ((isCompact_Icc (a := -R) (b := R)).prod (isCompact_Icc (a := -R) (b := R))).exists_bound_of_continuousOn
          (f := fun p : ℝ × ℝ => pOf p.1 p.2 (log x)) (by have := continuous_phi; unfold pOf; exact (by fun_prop : Continuous _).continuousOn)
        refine ⟨K * (1 + |B|), by positivity, fun κ θ h1 h2 => ⟨_, ?_, line_gTwo κ θ a b c d (log x) 0⟩⟩
        simp only [zero_mul, add_zero]
        have := (le_abs_self _).trans ((hB (κ, θ) ⟨abs_le.1 h1, abs_le.1 h2⟩).trans (le_abs_self B))
        exact (k κ θ (log x) (abs_le.1 h1).2).2.trans (by gcongr)
      · exact run_third (log x) a b c d R
    obtain ⟨C1, hC1, one⟩ := one
    refine ⟨|row.n| * C1 + C, by positivity, fun κ θ h1 h2 => ?_⟩
    obtain ⟨y1, b1, d1⟩ := one κ θ h1 h2
    obtain ⟨y2, b2, d2⟩ := ih κ θ h1 h2
    refine ⟨row.n * y1 + y2, (abs_add_le _ _).trans (add_le_add (by rw [abs_mul]; gcongr) b2), ?_⟩
    simp only [List.map_cons, List.sum_cons]
    exact (d1.const_mul _).add d2

/-- **Over a box the second slopes change by at most a number times the distance.** -/
theorem lik_two_lipschitz (h : ∀ row ∈ rows, row.Watched) (c d R : ℝ) : ∃ C, 0 ≤ C ∧ ∀ κ θ κ' θ', |κ| ≤ R → |θ| ≤ R → |κ'| ≤ R → |θ'| ≤ R →
    |likTwo rows c d κ θ - likTwo rows c d κ' θ'| ≤ C * (|κ - κ'| + |θ - θ'|) := by
  obtain ⟨C1, hC1, t1⟩ := lik_third h 1 0 c d R
  obtain ⟨C2, hC2, t2⟩ := lik_third h 0 1 c d R
  refine ⟨C1 + C2, by positivity, fun κ θ κ' θ' h1 h2 h3 h4 => ?_⟩
  -- first `κ`, then `θ`
  have m1 : |likTwo rows c d κ θ - likTwo rows c d κ' θ| ≤ C1 * |κ - κ'| := by
    have ex : ∀ x ∈ Icc (-R) R, ∃ y, |y| ≤ C1 ∧ HasDerivAt (fun x => likTwo rows c d x θ) y x := fun x hx => by
      obtain ⟨y, b, e⟩ := t1 x θ (abs_le.2 hx) h2
      refine ⟨y, b, ?_⟩
      have := HasDerivAt.comp_sub_const (f := fun t => likTwo rows c d (x + t * 1) (θ + t * 0)) x x (by simpa using e)
      simpa using this
    choose! y b e using ex
    have := (convex_Icc (-R) R).norm_image_sub_le_of_norm_hasDerivWithin_le (C := C1) (fun x hx => (e x hx).hasDerivWithinAt) (fun x hx => b x hx) (abs_le.1 h3) (abs_le.1 h1)
    simpa using this
  have m2 : |likTwo rows c d κ' θ - likTwo rows c d κ' θ'| ≤ C2 * |θ - θ'| := by
    have ex : ∀ x ∈ Icc (-R) R, ∃ y, |y| ≤ C2 ∧ HasDerivAt (fun x => likTwo rows c d κ' x) y x := fun x hx => by
      obtain ⟨y, b, e⟩ := t2 κ' x h3 (abs_le.2 hx)
      refine ⟨y, b, ?_⟩
      have := HasDerivAt.comp_sub_const (f := fun t => likTwo rows c d (κ' + t * 0) (x + t * 1)) x x (by simpa using e)
      simpa using this
    choose! y b e using ex
    have := (convex_Icc (-R) R).norm_image_sub_le_of_norm_hasDerivWithin_le (C := C2) (fun x hx => (e x hx).hasDerivWithinAt) (fun x hx => b x hx) (abs_le.1 h4) (abs_le.1 h2)
    simpa using this
  have t := abs_sub_le (likTwo rows c d κ θ) (likTwo rows c d κ' θ) (likTwo rows c d κ' θ')
  have p1 : 0 ≤ C2 * |κ - κ'| := by positivity
  have p2 : 0 ≤ C1 * |θ - θ'| := by positivity
  linarith

end Surpyval.GammaDirectMix

#print axioms Surpyval.GammaDirectMix.lik_mixed
#print axioms Surpyval.GammaDirectMix.lik_two_lipschitz
