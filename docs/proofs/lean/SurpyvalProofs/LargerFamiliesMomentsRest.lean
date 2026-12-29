import SurpyvalProofs.LargerFamiliesMoments

/-!
**Lemma 7** of larger_families.rst, the rest: ranges that `w = 0` is in, and the second bound for an interval on one side of 0.
-/

open Real Set MeasureTheory intervalIntegral Filter Topology
open Surpyval.LargerFamiliesNormalShape Surpyval.LargerFamiliesMoments

namespace Surpyval.LargerFamiliesMomentsRest

variable {Q x y h : ℝ}

/-- The density over its value at 0. -/
lemma gw_ratio (Q t : ℝ) : gw Q t = gw Q 0 * exp ((Q * t + 1 - exp (Q * t)) / Q ^ 2) := by
  rw [gw, gw, ← exp_add]; congr 1; simp [fw]

lemma area_nonneg (Q : ℝ) (hxy : x ≤ y) : 0 ≤ ∫ t in x..y, gw Q t :=
  intervalIntegral.integral_nonneg hxy fun t _ => (gw_pos Q t).le

lemma split (hQ : 0 < Q) {φ : ℝ → ℝ} (hφ : Continuous φ) (a b c : ℝ) : (∫ t in a..c, φ t * gw Q t =
    (∫ t in a..b, φ t * gw Q t) + ∫ t in b..c, φ t * gw Q t) ∧ ∫ t in a..c, gw Q t = (∫ t in a..b, gw Q t) + ∫ t in b..c, gw Q t := by
  have hg := gw_cont hQ.ne'
  have h : Continuous fun t => φ t * gw Q t := hφ.mul hg
  exact ⟨(intervalIntegral.integral_add_adjacent_intervals (ii h a b) (ii h b c)).symm,
    (intervalIntegral.integral_add_adjacent_intervals (ii hg a b) (ii hg b c)).symm⟩

/-! ## The hazard at 0, to the right -/

/-- What `∫ u^15 e^{-16 u} du` has beside the exponential. -/
noncomputable def S (u : ℝ) : ℝ :=
  638512875 / 9007199254740992 * u ^ 0 + 638512875 / 562949953421312 * u ^ 1 + 638512875 / 70368744177664 * u ^ 2 + 212837625 /
  4398046511104 * u ^ 3 + 212837625 / 1099511627776 * u ^ 4 + 42567525 / 68719476736 * u ^ 5 + 14189175 / 8589934592 * u ^ 6 + 2027025 /
  536870912 * u ^ 7 + 2027025 / 268435456 * u ^ 8 + 225225 / 16777216 * u ^ 9 + 45045 / 2097152 * u ^ 10 + 4095 / 131072 * u ^ 11 + 1365 /
  32768 * u ^ 12 + 105 / 2048 * u ^ 13 + 15 / 256 * u ^ 14 + 1 / 16 * u ^ 15

lemma hasDeriv_S (u : ℝ) : HasDerivAt S (16 * S u - u ^ 15) u := by
  have p : ∀ (c : ℝ) (n : ℕ), HasDerivAt (fun u : ℝ => c * u ^ n) (c * (n * u ^ (n - 1))) u := fun c n => (hasDerivAt_pow n u).const_mul c
  have h := (((((((((((((((p (638512875 / 9007199254740992) 0).add (p (638512875 / 562949953421312) 1)).add (p (638512875 / 70368744177664) 2)).add
    (p (212837625 / 4398046511104) 3)).add (p (212837625 / 1099511627776) 4)).add (p (42567525 / 68719476736) 5)).add (p (14189175 /
    8589934592) 6)).add (p (2027025 / 536870912) 7)).add (p (2027025 / 268435456) 8)).add (p (225225 / 16777216) 9)).add (p (45045 /
    2097152) 10)).add (p (4095 / 131072) 11)).add (p (1365 / 32768) 12)).add (p (105 / 2048) 13)).add (p (15 / 256) 14)).add (p (1 / 16)
    15)
  refine h.congr_deriv ?_
  simp only [S]; push_cast; norm_num; ring

/-- `(e^x - 1 - x) / x²` rises for `x ≥ 0`: between `x` and `4 y` stretched. -/
lemma rise_sq {s r : ℝ} (hs : 0 < s) (hsr : s ≤ r) : (exp s - 1 - s) / s ^ 2 ≤ (exp r - 1 - r) / r ^ 2 := by
  have k1 : ∀ x : ℝ, 0 ≤ x → 0 ≤ (x - 1) * exp x + 1 := by
    intro x _
    have := add_one_le_exp (-x)
    have e : exp x * exp (-x) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos x]
  have k2 : ∀ x : ℝ, 0 ≤ x → 0 ≤ (x - 2) * exp x + x + 2 := by
    have hd : ∀ x : ℝ, HasDerivAt (fun x => (x - 2) * exp x + x + 2) ((x - 1) * exp x + 1) x := fun x =>
      ((((hasDerivAt_id x).sub_const 2).mul (hasDerivAt_exp x)).add (hasDerivAt_id x) |>.add_const 2).congr_deriv (by simp only [id]; ring)
    have m : MonotoneOn (fun x : ℝ => (x - 2) * exp x + x + 2) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (hd x).continuousAt.continuousWithinAt)
        (fun x _ => (hd x).differentiableAt.differentiableWithinAt) fun x hx => ?_
      rw [(hd x).deriv]; exact k1 x (interior_subset hx)
    intro x hx
    have := m (mem_Ici.2 le_rfl) (mem_Ici.2 hx) hx
    simpa using this
  have hd : ∀ x : ℝ, 0 < x → HasDerivAt (fun x => (exp x - 1 - x) / x ^ 2) (((x - 2) * exp x + x + 2) / x ^ 3) x := by
    intro x hx
    refine ((((hasDerivAt_exp x).sub_const 1).sub (hasDerivAt_id x)).div (hasDerivAt_pow 2 x) (by positivity)).congr_deriv ?_
    simp only [Pi.sub_apply, id]; push_cast; field_simp; ring
  have m : MonotoneOn (fun x : ℝ => (exp x - 1 - x) / x ^ 2) (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (hd x hx).continuousAt.continuousWithinAt)
      (fun x hx => (hd x (interior_subset hx)).differentiableAt.differentiableWithinAt) fun x hx => ?_
    have hx : 0 < x := interior_subset hx
    rw [(hd x hx).deriv]; exact div_nonneg (k2 x hx.le) (by positivity)
  exact m (mem_Ioi.2 hs) (mem_Ioi.2 (hs.trans_le hsr)) hsr

/-- So at each `t ≥ 0` the density over its value at 0 is least at `Q = 1/4`. -/
lemma ratio_right (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) {t : ℝ} (ht : 0 ≤ t) :
    16 * (t / 4 + 1 - exp (t / 4)) ≤ (Q * t + 1 - exp (Q * t)) / Q ^ 2 := by
  rcases ht.eq_or_lt with rfl | ht
  · simp
  have h := rise_sq (mul_pos hQ ht) (show Q * t ≤ t / 4 by nlinarith)
  have e1 : (Q * t + 1 - exp (Q * t)) / Q ^ 2 = -(t ^ 2 * ((exp (Q * t) - 1 - Q * t) / (Q * t) ^ 2)) := by field_simp; ring
  have e2 : 16 * (t / 4 + 1 - exp (t / 4)) = -(t ^ 2 * ((exp (t / 4) - 1 - t / 4) / (t / 4) ^ 2)) := by field_simp; ring
  rw [e1, e2]
  exact neg_le_neg (mul_le_mul_of_nonneg_left h (by positivity))

/-- The hazard at 0 is at most 0.851, of a range that ends far enough. -/
lemma hazard_right (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) {b : ℝ} (hb : 4 * log 3 ≤ b) : gw Q 0 ≤ 851 / 1000 * ∫ t in (0 : ℝ)..b, gw Q t := by
  have hg := gw_cont hQ.ne'
  have l3 : 0 < log 3 := log_pos (by norm_num)
  set b' := 4 * log 3 with hb'
  -- at `Q = 1/4` the integral is known
  let G : ℝ → ℝ := fun t => -(4 * S (exp (t / 4)) * exp (16 - 16 * exp (t / 4)))
  have hd : ∀ t, HasDerivAt G (exp (16 * (t / 4 + 1 - exp (t / 4)))) t := by
    intro t
    have h1 : HasDerivAt (fun t : ℝ => exp (t / 4)) (exp (t / 4) * (1 / 4)) t := ((hasDerivAt_id t).div_const 4).exp
    have h2 : HasDerivAt (fun t : ℝ => S (exp (t / 4))) ((16 * S (exp (t / 4)) - exp (t / 4) ^ 15) * (exp (t / 4) * (1 / 4))) t :=
      HasDerivAt.comp (h₂ := S) t (hasDeriv_S _) h1
    have h3 := ((h1.const_mul 16).const_sub 16).exp
    refine ((h2.const_mul 4).mul h3).neg.congr_deriv ?_
    have e : exp (16 * (t / 4 + 1 - exp (t / 4))) = exp (t / 4) ^ 16 * exp (16 - 16 * exp (t / 4)) := by
      rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
    rw [e]; ring
  have val := ftc hd (by fun_prop) 0 b'
  have e3 : exp (b' / 4) = 3 := by rw [hb', mul_div_cancel_left₀ _ (by norm_num : (4 : ℝ) ≠ 0), exp_log (by norm_num)]
  have small : exp (16 - 16 * 3) ≤ 1 / 10 ^ 13 := by
    have h1 : (27 / 10 : ℝ) ≤ exp 1 := by linarith [exp_one_gt_d9]
    have h2 : (27 / 10 : ℝ) ^ 32 ≤ exp 32 := by
      have := pow_le_pow_left₀ (by norm_num) h1 32
      rwa [← exp_natCast_mul, show ((32 : ℕ) : ℝ) * 1 = 32 by norm_num] at this
    rw [show (16 - 16 * 3 : ℝ) = -32 by norm_num, exp_neg, ← one_div]
    exact one_div_le_one_div_of_le (by norm_num) (le_trans (by norm_num) h2)
  have low : 1 / (851 / 1000) ≤ ∫ t in (0 : ℝ)..b', exp (16 * (t / 4 + 1 - exp (t / 4))) := by
    rw [val]
    simp only [G, e3, zero_div, exp_zero, mul_one, sub_self]
    have s3 : 0 ≤ S 3 := by simp only [S]; norm_num
    have t1 : 4 * S 3 * exp (16 - 16 * 3) ≤ 4 * S 3 * (1 / 10 ^ 13) := mul_le_mul_of_nonneg_left small (by positivity)
    have t2 : 1 / (851 / 1000) ≤ 4 * S 1 - 4 * S 3 * (1 / 10 ^ 13) := by simp only [S]; norm_num
    linarith
  have g0 := gw_pos Q 0
  have hle : gw Q 0 * ∫ t in (0 : ℝ)..b', exp (16 * (t / 4 + 1 - exp (t / 4))) ≤ ∫ t in (0 : ℝ)..b', gw Q t := by
    rw [← intervalIntegral.integral_const_mul]
    refine integral_mono_on (by positivity) (ii (by fun_prop) _ _) (ii hg _ _) fun t ht => ?_
    rw [gw_ratio Q t]
    exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (ratio_right hQ hQ1 ht.1)) g0.le
  have more : ∫ t in (0 : ℝ)..b', gw Q t ≤ ∫ t in (0 : ℝ)..b, gw Q t := by
    rw [← intervalIntegral.integral_add_adjacent_intervals (ii hg 0 b') (ii hg b' b)]
    have := area_nonneg Q hb
    linarith
  have := mul_le_mul_of_nonneg_left low g0.le
  rw [mul_one_div, div_le_iff₀ (by norm_num)] at this
  nlinarith

/-! ## And to the left -/

lemma ratio_left (hQ : 0 < Q) {t : ℝ} (ht : t ≤ 0) : -(1 / 2) * t ^ 2 ≤ (Q * t + 1 - exp (Q * t)) / Q ^ 2 := by
  -- `e^x ≤ 1 + x + x² / 2` for `x ≤ 0`
  have key : ∀ x : ℝ, 0 ≤ x → exp (-x) ≤ 1 - x + x ^ 2 / 2 := by
    have hd : ∀ x : ℝ, HasDerivAt (fun x => 1 - x + x ^ 2 / 2 - exp (-x)) (x - 1 + exp (-x)) x := by
      intro x
      refine ((((hasDerivAt_id x).const_sub 1).add ((hasDerivAt_pow 2 x).div_const 2)).sub (hasDerivAt_neg x).exp).congr_deriv ?_
      push_cast; ring
    have m : Monotone fun x : ℝ => 1 - x + x ^ 2 / 2 - exp (-x) :=
      monotone_of_deriv_nonneg (fun x => (hd x).differentiableAt) fun x => by
        rw [(hd x).deriv]; linarith [add_one_le_exp (-x)]
    intro x hx
    have := m hx
    simp only [neg_zero, exp_zero] at this
    norm_num at this; linarith
  have h := key (-(Q * t)) (by nlinarith)
  rw [neg_neg] at h
  rw [le_div_iff₀ (by positivity)]
  nlinarith

/-- The reversed hazard at 0 is at most 0.7979, of a range that begins far enough. -/
lemma hazard_left (hQ : 0 < Q) : ∃ c₀ : ℝ, 0 < c₀ ∧ ∀ c, c₀ ≤ c → gw Q 0 ≤ 7979 / 10000 * ∫ t in (-c)..0, gw Q t := by
  have hg := gw_cont hQ.ne'
  have hi : IntegrableOn (fun t : ℝ => exp (-(1 / 2) * t ^ 2)) (Ioi 0) := (integrable_exp_neg_mul_sq (by norm_num)).integrableOn
  have lim := intervalIntegral_tendsto_integral_Ioi 0 hi tendsto_id
  rw [integral_gaussian_Ioi] at lim
  have big : 1 / (7979 / 10000) < √(π / (1 / 2)) / 2 := by
    have h1 : (2 * (1 / (7979 / 10000)) : ℝ) < √(π / (1 / 2)) := by
      refine lt_sqrt_of_sq_lt ?_
      have := pi_gt_d6
      norm_num; linarith
    linarith
  obtain ⟨c₀, h₀⟩ := (eventually_atTop.1 ((lim.eventually (lt_mem_nhds big)).and (eventually_gt_atTop 0)))
  refine ⟨max c₀ 1, by positivity, fun c hc => ?_⟩
  obtain ⟨h1, h2⟩ := h₀ c ((le_max_left _ _).trans hc)
  simp only [id] at h1 h2
  have g0 := gw_pos Q 0
  have e : ∫ t in (0 : ℝ)..c, exp (-(1 / 2) * t ^ 2) = ∫ t in (-c)..0, exp (-(1 / 2) * t ^ 2) := by
    have := intervalIntegral.integral_comp_neg (a := 0) (b := c) fun t : ℝ => exp (-(1 / 2) * t ^ 2)
    simp only [neg_sq, neg_zero] at this
    exact this
  rw [e] at h1
  have hle : gw Q 0 * ∫ t in (-c)..0, exp (-(1 / 2) * t ^ 2) ≤ ∫ t in (-c)..0, gw Q t := by
    rw [← intervalIntegral.integral_const_mul]
    refine integral_mono_on (by linarith) (ii (by fun_prop) _ _) (ii hg _ _) fun t ht => ?_
    rw [gw_ratio Q t]
    exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (ratio_left hQ ht.2)) g0.le
  have := mul_le_mul_of_nonneg_left h1.le g0.le
  rw [mul_one_div, div_le_iff₀ (by norm_num)] at this
  nlinarith

/-! ## Ranges that 0 is in -/

lemma fourth_cont (hQ : 0 < Q) : Continuous (fourth Q) := by
  have hl := lam_cont hQ.ne'
  have h1 : Continuous fun t => 1 / (1 - lam Q t * Q) ^ 2 := by
    have hd : Continuous fun t => (1 - lam Q t * Q) ^ 2 := (continuous_const.sub (hl.mul continuous_const)).pow 2
    have hne : ∀ t, (1 - lam Q t * Q) ^ 2 ≠ 0 := fun t => by rw [one_sub_lam hQ.ne']; positivity
    exact continuous_const.div hd hne
  exact (hl.pow 4).mul (continuous_const.max h1)

/-- `λ⁴ max(1, (1 - λ Q)^{-2})` grows to both sides of 0. -/
lemma fourth_mono (hQ : 0 < Q) {s t : ℝ} : (0 ≤ s → s ≤ t → fourth Q s ≤ fourth Q t) ∧ (s ≤ t → t ≤ 0 → fourth Q t ≤ fourth Q s) := by
  constructor
  · intro hs hst
    rw [fourth_right hQ hs, fourth_right hQ (hs.trans hst)]
    exact pow_le_pow_left₀ (by linarith [(lam_sign hQ s).1 hs]) (neg_le_neg (lam_anti hQ hst)) 4
  · intro hst ht
    rw [fourth_left hQ ht, fourth_left hQ (hst.trans ht)]
    exact mul_le_mul (pow_le_pow_left₀ ((lam_sign hQ t).2 ht) (lam_anti hQ hst) 4)
      (exp_le_exp.2 (by nlinarith)) (exp_pos _).le (pow_nonneg ((lam_sign hQ s).2 (hst.trans ht)) 4)

/-- The larger of the two means about 0, as the page and the program have it. -/
noncomputable def boundC (Q : ℝ) : ℝ :=
  max (3 + 9 * (851 / 1000) * Q + 6 * Q ^ 2 + 6 * (851 / 1000) * Q ^ 3)
    (((3 + 2 * Q ^ 2) * (1 + 4 * (39895 / 100000) * Q) + 2 * (39895 / 100000) * Q) / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)))

/-- A mean over a part, of a function that is no less on the rest, is no more than over all. -/
lemma mean_part {φ : ℝ → ℝ} (hφ : Continuous φ) (hQ : 0 < Q) {a b c C M : ℝ} (hab : a ≤ b) (hbc : b ≤ c) (h1 : ∀ t ∈ Icc a b, φ t ≤ M)
    (h2 : ∀ t ∈ Icc b c, M ≤ φ t) (hac : a < c) (hC : ∫ t in a..c, φ t * gw Q t ≤ C * ∫ t in a..c, gw Q t) :
    ∫ t in a..b, φ t * gw Q t ≤ C * ∫ t in a..b, gw Q t := by
  have hg := gw_cont hQ.ne'
  have f1 : ∫ t in a..b, φ t * gw Q t ≤ M * ∫ t in a..b, gw Q t := by
    rw [← intervalIntegral.integral_const_mul]
    exact integral_mono_on hab (ii (by fun_prop) _ _) (ii (by fun_prop) _ _) fun t ht => mul_le_mul_of_nonneg_right (h1 t ht) (gw_pos Q t).le
  have f2 : M * ∫ t in b..c, gw Q t ≤ ∫ t in b..c, φ t * gw Q t := by
    rw [← intervalIntegral.integral_const_mul]
    exact integral_mono_on hbc (ii (by fun_prop) _ _) (ii (by fun_prop) _ _) fun t ht => mul_le_mul_of_nonneg_right (h2 t ht) (gw_pos Q t).le
  rw [(split hQ hφ a b c).1, (split hQ hφ a b c).2] at hC
  have A := area_nonneg Q hab
  have B := area_nonneg Q hbc
  have pos := area_pos hQ.ne' hac
  rw [(split hQ hφ a b c).2] at pos
  set Ia := ∫ t in a..b, gw Q t
  set Ib := ∫ t in b..c, gw Q t
  rcases le_total M C with h | h
  · exact f1.trans (mul_le_mul_of_nonneg_right h A)
  · have := mul_le_mul_of_nonneg_right h B
    nlinarith

lemma part_right (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) (hy : 0 ≤ y) : ∫ t in (0 : ℝ)..y, fourth Q t * gw Q t ≤ boundC Q * ∫ t in (0 : ℝ)..y, gw Q t := by
  have l3 : 0 < log 3 := log_pos (by norm_num)
  have hb : 4 * log 3 ≤ max y (4 * log 3) := le_max_right _ _
  have h0 : 0 < max y (4 * log 3) := lt_of_lt_of_le (by positivity) hb
  refine mean_part (fourth_cont hQ) hQ (M := fourth Q y) hy (le_max_left _ _) (fun t ht => (fourth_mono hQ).1 ht.1 ht.2)
    (fun t ht => (fourth_mono hQ).1 hy ht.1) h0 ?_
  have m := right_moment hQ le_rfl h0 (hazard_right hQ hQ1 hb) (b := 0) (by simp [lam]) le_rfl
  refine m.trans (mul_le_mul_of_nonneg_right ?_ (area_pos hQ.ne' h0).le)
  refine le_trans (le_of_eq ?_) (le_max_left _ _)
  ring

lemma part_left (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) (hx : x ≤ 0) : ∫ t in x..0, fourth Q t * gw Q t ≤ boundC Q * ∫ t in x..0, gw Q t := by
  obtain ⟨c₀, h₀, haz⟩ := hazard_left hQ
  set c := max c₀ (-x) with hc
  have hcx : -c ≤ x := by have := le_max_right c₀ (-x); linarith
  have c0 : -c < 0 := by have := le_max_left c₀ (-x); linarith
  have hh := haz c (le_max_left _ _)
  have hg := gw_cont hQ.ne'
  -- reversed, `mean_part`
  have whole : ∫ t in (-c)..0, fourth Q t * gw Q t ≤ boundC Q * ∫ t in (-c)..0, gw Q t := by
    have I0 := area_pos hQ.ne' c0
    set I := ∫ t in (-c)..0, gw Q t with hI
    have m := left_moment hQ hQ1 le_rfl c0 (b := 0) (B := gw Q 0) (by simp [lam]) (by simp) (by simp)
    have w := left_weight hQ hQ1 c0 hh (by norm_num) (u := 1) (by simp)
    rw [← hI] at w
    have q1 : 0 < 1 - Q ^ 2 := by nlinarith
    have q2 : 0 < 1 - 2 * Q ^ 2 := by nlinarith
    have w' := mul_le_mul_of_nonneg_left w (show 0 ≤ 3 + 2 * Q ^ 2 by positivity)
    have d1 : (1 - Q ^ 2) * (1 - 2 * Q ^ 2) ≤ 1 := by nlinarith [sq_nonneg Q]
    have B : gw Q 0 * Q ≤ 1 / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) * (7979 / 10000 * Q * I) := by
      have h1 : gw Q 0 * Q ≤ 7979 / 10000 * Q * I := by nlinarith
      refine h1.trans ?_
      rw [one_div, inv_mul_eq_div, le_div_iff₀ (by positivity)]
      exact mul_le_of_le_one_right (by positivity) d1
    refine m.trans (le_trans ?_ (mul_le_mul_of_nonneg_right (le_max_right _ _) I0.le))
    have e : ((3 + 2 * Q ^ 2) * (1 + 4 * (39895 / 100000) * Q) + 2 * (39895 / 100000) * Q) / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) * I =
        (3 + 2 * Q ^ 2) * (1 / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) * (1 + 7979 / 10000 * Q * 1 + 7979 / 10000 * Q * 1 ^ 2) * I) +
          1 / ((1 - Q ^ 2) * (1 - 2 * Q ^ 2)) * (7979 / 10000 * Q * I) := by field_simp; ring
    rw [e]
    linarith
  -- the part next to 0
  have f1 : ∫ t in x..0, fourth Q t * gw Q t ≤ fourth Q x * ∫ t in x..0, gw Q t := by
    rw [← intervalIntegral.integral_const_mul]
    exact integral_mono_on hx (ii ((fourth_cont hQ).mul hg) _ _) (ii (continuous_const.mul hg) _ _) fun t ht =>
      mul_le_mul_of_nonneg_right ((fourth_mono hQ).2 ht.1 ht.2) (gw_pos Q t).le
  have f2 : fourth Q x * ∫ t in (-c)..x, gw Q t ≤ ∫ t in (-c)..x, fourth Q t * gw Q t := by
    rw [← intervalIntegral.integral_const_mul]
    exact integral_mono_on hcx (ii (continuous_const.mul hg) _ _) (ii ((fourth_cont hQ).mul hg) _ _) fun t ht =>
      mul_le_mul_of_nonneg_right ((fourth_mono hQ).2 ht.2 hx) (gw_pos Q t).le
  rw [(split hQ (fourth_cont hQ) (-c) x 0).1, (split hQ (fourth_cont hQ) (-c) x 0).2] at whole
  have A := area_nonneg Q hx
  have B := area_nonneg Q hcx
  rcases le_total (fourth Q x) (boundC Q) with h | h
  · exact f1.trans (mul_le_mul_of_nonneg_right h A)
  · have := mul_le_mul_of_nonneg_right h B
    nlinarith

/-- **Lemma 7**, a range that `w = 0` is in. -/
theorem ggamma_fourth_about (hQ : 0 < Q) (hQ1 : Q ≤ 1 / 4) (hx : x ≤ 0) (hy : 0 ≤ y) :
    ∫ t in x..y, fourth Q t * gw Q t ≤ boundC Q * ∫ t in x..y, gw Q t := by
  rw [(split hQ (fourth_cont hQ) x 0 y).1, (split hQ (fourth_cont hQ) x 0 y).2, mul_add]
  exact add_le_add (part_left hQ hQ1 hx) (part_right hQ hQ1 hy)

/-! ## An interval on one side of 0, the second bound -/

/-- To the right: the slopes at the two ends are at most `h₁` and at least `h₂`; so `|λ|` is at most `x` with `x (1 - Q / h₂) = h₁ - h₂ + 1 / h₂`. -/
theorem ggamma_fourth_after (hQ : 0 < Q) (hx : 0 ≤ x) (hxy : x < y) {h₁ h₂ : ℝ} (h0 : 0 < h₂) (hq : Q / h₂ < 1)
    (hh : gw Q x ≤ h₁ * ∫ t in x..y, gw Q t) (hh2 : h₂ * (∫ t in x..y, gw Q t) ≤ gw Q y) :
    ∫ t in x..y, fourth Q t * gw Q t ≤ ((h₁ - h₂ + 1 / h₂) / (1 - Q / h₂)) ^ 4 * ∫ t in x..y, gw Q t := by
  have hg := gw_cont hQ.ne'
  have hl := lam_cont hQ.ne'
  have I0 := area_pos hQ.ne' hxy
  set I := ∫ t in x..y, gw Q t with hI
  have hy : 0 ≤ y := hx.trans hxy.le
  -- the density falls
  have fall : ∀ t ∈ Icc x y, gw Q y ≤ gw Q t := by
    have : AntitoneOn (gw Q) (Ici 0) := antitoneOn_of_deriv_nonpos (convex_Ici 0) hg.continuousOn
      (fun t _ => (hasDeriv_gw hQ.ne' t).differentiableAt.differentiableWithinAt) fun t ht => by
        rw [(hasDeriv_gw hQ.ne' t).deriv]
        exact mul_nonpos_of_nonpos_of_nonneg ((lam_sign hQ t).1 (interior_subset ht)) (gw_pos Q t).le
    exact fun t ht => this (mem_Ici.2 (hx.trans ht.1)) (mem_Ici.2 hy) ht.2
  have wide : (y - x) * h₂ ≤ 1 := by
    have h1 : (y - x) * gw Q y ≤ I := by
      have : ∫ _ in x..y, gw Q y ≤ I := integral_mono_on hxy.le (ii continuous_const _ _) (ii hg _ _) fall
      simpa using this
    have h2 := mul_le_mul_of_nonneg_left hh2 (show 0 ≤ y - x by linarith)
    have : (y - x) * h₂ * I ≤ 1 * I := by linarith
    exact le_of_mul_le_mul_right this I0
  have wide' : y - x ≤ 1 / h₂ := by rw [le_div_iff₀ h0]; exact wide
  -- `X = -λ` at the near end is at most its mean, and grows by at most the width times `1 + Q X(y)`
  have near : -lam Q x ≤ h₁ - h₂ := by
    have h1 := parts_one hQ x y
    have h2 : ∫ t in x..y, lam Q t * gw Q t ≤ ∫ t in x..y, lam Q x * gw Q t :=
      integral_mono_on hxy.le (ii (by fun_prop) x y) (ii (by fun_prop) x y) fun t ht =>
        mul_le_mul_of_nonneg_right (lam_anti hQ ht.1) (gw_pos Q t).le
    rw [intervalIntegral.integral_const_mul, h1] at h2
    exact le_of_mul_le_mul_right (show -lam Q x * I ≤ (h₁ - h₂) * I by linarith) I0
  have grow : -lam Q y - -lam Q x ≤ (y - x) * (1 + Q * -lam Q y) := by
    have h1 := ftc (hasDeriv_lam hQ.ne') (by fun_prop) x y
    have h2 : ∫ t in x..y, exp (Q * t) ≤ ∫ _ in x..y, exp (Q * y) :=
      integral_mono_on hxy.le (ii (by fun_prop) _ _) (ii continuous_const _ _) fun t ht =>
        exp_le_exp.2 (mul_le_mul_of_nonneg_left ht.2 hQ.le)
    rw [intervalIntegral.integral_neg] at h1
    rw [intervalIntegral.integral_const, smul_eq_mul] at h2
    have e := one_sub_lam (Q := Q) (w := y) hQ.ne'
    have e2 : 1 + Q * -lam Q y = exp (Q * y) := by linarith
    rw [e2]; linarith
  have y0 : 0 ≤ -lam Q y := by linarith [(lam_sign hQ y).1 hy]
  have top : -lam Q y ≤ (h₁ - h₂ + 1 / h₂) / (1 - Q / h₂) := by
    rw [le_div_iff₀ (by linarith)]
    have := mul_le_mul_of_nonneg_right wide' (show 0 ≤ 1 + Q * -lam Q y by positivity)
    have e : -lam Q y * (1 - Q / h₂) = -lam Q y - 1 / h₂ * (Q * -lam Q y) := by field_simp; ring
    rw [e]; linarith
  rw [← intervalIntegral.integral_const_mul]
  refine integral_mono_on hxy.le (ii ((fourth_cont hQ).mul hg) _ _) (ii (continuous_const.mul hg) _ _) fun t ht =>
    mul_le_mul_of_nonneg_right ?_ (gw_pos Q t).le
  refine ((fourth_mono hQ).1 (hx.trans ht.1) ht.2).trans ?_
  rw [fourth_right hQ hy]
  exact pow_le_pow_left₀ y0 top 4

/-- To the left: the slopes at the two ends are at least `h₁` and at most `h₂`; so `λ` is at most `h₂ - h₁ + 1 / h₁`. -/
theorem ggamma_fourth_before (hQ : 0 < Q) (hy : y ≤ 0) (hxy : x < y) {h₁ h₂ : ℝ} (h0 : 0 < h₁) (hq : Q * (h₂ - h₁ + 1 / h₁) < 1)
    (hh : gw Q y ≤ h₂ * ∫ t in x..y, gw Q t) (hh2 : h₁ * (∫ t in x..y, gw Q t) ≤ gw Q x) :
    ∫ t in x..y, fourth Q t * gw Q t ≤ (h₂ - h₁ + 1 / h₁) ^ 4 / (1 - Q * (h₂ - h₁ + 1 / h₁)) ^ 2 * ∫ t in x..y, gw Q t := by
  have hg := gw_cont hQ.ne'
  have hl := lam_cont hQ.ne'
  have I0 := area_pos hQ.ne' hxy
  set I := ∫ t in x..y, gw Q t with hI
  have hx : x ≤ 0 := hxy.le.trans hy
  have rises : ∀ t ∈ Icc x y, gw Q x ≤ gw Q t := by
    have : MonotoneOn (gw Q) (Iic 0) := monotoneOn_of_deriv_nonneg (convex_Iic 0) hg.continuousOn
      (fun t _ => (hasDeriv_gw hQ.ne' t).differentiableAt.differentiableWithinAt) fun t ht => by
        rw [(hasDeriv_gw hQ.ne' t).deriv]
        exact mul_nonneg ((lam_sign hQ t).2 (interior_subset ht)) (gw_pos Q t).le
    exact fun t ht => this (mem_Iic.2 hx) (mem_Iic.2 (ht.2.trans hy)) ht.1
  have wide : (y - x) * h₁ ≤ 1 := by
    have h1 : (y - x) * gw Q x ≤ I := by
      have : ∫ _ in x..y, gw Q x ≤ I := integral_mono_on hxy.le (ii continuous_const _ _) (ii hg _ _) rises
      simpa using this
    have h2 := mul_le_mul_of_nonneg_left hh2 (show 0 ≤ y - x by linarith)
    have : (y - x) * h₁ * I ≤ 1 * I := by linarith
    exact le_of_mul_le_mul_right this I0
  have wide' : y - x ≤ 1 / h₁ := by rw [le_div_iff₀ h0]; exact wide
  have near : lam Q y ≤ h₂ - h₁ := by
    have h1 := parts_one hQ x y
    have h2 : ∫ t in x..y, lam Q y * gw Q t ≤ ∫ t in x..y, lam Q t * gw Q t :=
      integral_mono_on hxy.le (ii (by fun_prop) x y) (ii (by fun_prop) x y) fun t ht =>
        mul_le_mul_of_nonneg_right (lam_anti hQ ht.2) (gw_pos Q t).le
    rw [intervalIntegral.integral_const_mul, h1] at h2
    exact le_of_mul_le_mul_right (show lam Q y * I ≤ (h₂ - h₁) * I by linarith) I0
  have grow : lam Q x - lam Q y ≤ y - x := by
    have h1 := ftc (hasDeriv_lam hQ.ne') (by fun_prop) x y
    have h2 : ∫ t in x..y, exp (Q * t) ≤ ∫ _ in x..y, (1 : ℝ) :=
      integral_mono_on hxy.le (ii (by fun_prop) _ _) (ii continuous_const _ _) fun t ht =>
        exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hQ.le (ht.2.trans hy))
    rw [intervalIntegral.integral_neg] at h1
    rw [intervalIntegral.integral_const, smul_eq_mul, mul_one] at h2
    linarith
  set M := h₂ - h₁ + 1 / h₁ with hM
  have x0 : 0 ≤ lam Q x := (lam_sign hQ x).2 hx
  have top : lam Q x ≤ M := by linarith
  have p0 : 0 < 1 - Q * M := by linarith
  rw [← intervalIntegral.integral_const_mul]
  refine integral_mono_on hxy.le (ii ((fourth_cont hQ).mul hg) _ _) (ii (continuous_const.mul hg) _ _) fun t ht =>
    mul_le_mul_of_nonneg_right ?_ (gw_pos Q t).le
  refine ((fourth_mono hQ).2 ht.1 (ht.2.trans hy)).trans ?_
  have e := one_sub_lam (Q := Q) (w := x) hQ.ne'
  have e2 : exp (-(2 * (Q * x))) = 1 / (1 - lam Q x * Q) ^ 2 := by
    rw [e, exp_neg, ← exp_natCast_mul, one_div]; norm_num
  rw [fourth_left hQ hx, e2, mul_one_div]
  refine div_le_div₀ (pow_nonneg (x0.trans top) 4) (pow_le_pow_left₀ x0 top 4) (by positivity) (pow_le_pow_left₀ p0.le ?_ 2)
  nlinarith

end Surpyval.LargerFamiliesMomentsRest

#print axioms Surpyval.LargerFamiliesMomentsRest.ggamma_fourth_about
#print axioms Surpyval.LargerFamiliesMomentsRest.ggamma_fourth_after
#print axioms Surpyval.LargerFamiliesMomentsRest.ggamma_fourth_before
