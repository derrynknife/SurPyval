import Mathlib

/-!
# The inequalities behind the one-way steps

Lemma 1 of `docs/proofs/weibull_one_way.rst`: four inequalities in one number (`range_one`, `range_two`, `range_three`, `range_four`), and what follows from them for
every `kappa` (`bendOf_ge`, `bendOf_low`). Values of `exp` are enclosed by interval arithmetic that Lean checks.
-/

open Real Set Filter Topology

namespace Surpyval

/-- A function with a second derivative that is not below 0 lies above its tangents. -/
lemma above_tangent {f f' f'' : ℝ → ℝ} {I : Set ℝ} (hI : Convex ℝ I) (d1 : ∀ x, HasDerivAt f (f' x) x) (d2 : ∀ x, HasDerivAt f' (f'' x) x)
    (h : ∀ x ∈ I, 0 ≤ f'' x) {x0 x : ℝ} (h0 : x0 ∈ I) (hx : x ∈ I) : f x0 + f' x0 * (x - x0) ≤ f x := by
  have mono : MonotoneOn f' I := monotoneOn_of_deriv_nonneg hI (fun c _ => (d2 c).continuousAt.continuousWithinAt)
    (fun c _ => (d2 c).differentiableAt.differentiableWithinAt) fun c hc => by rw [(d2 c).deriv]; exact h c (interior_subset hc)
  have cts : ∀ a b, ContinuousOn f (Icc a b) := fun a b c _ => (d1 c).continuousAt.continuousWithinAt
  rcases lt_trichotomy x0 x with hlt | rfl | hlt
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope f f' hlt (cts _ _) fun c _ => d1 c
    have hcI := hI.ordConnected.out h0 hx ⟨hc.1.le, hc.2.le⟩
    have := mono h0 hcI hc.1.le
    rw [e, le_div_iff₀ (sub_pos.mpr hlt)] at this
    linarith
  · simp
  · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope f f' hlt (cts _ _) fun c _ => d1 c
    have hcI := hI.ordConnected.out hx h0 ⟨hc.1.le, hc.2.le⟩
    have := mono hcI h0 hc.2.le
    rw [e, div_le_iff₀ (sub_pos.mpr hlt)] at this
    linarith

/-- A function with a second derivative that is not above 0 is not below the lower of its two ends. -/
lemma above_ends {f f' f'' : ℝ → ℝ} {a b c : ℝ} (d1 : ∀ x, HasDerivAt f (f' x) x) (d2 : ∀ x, HasDerivAt f' (f'' x) x)
    (h : ∀ x ∈ Icc a b, f'' x ≤ 0) (ha : c ≤ f a) (hb : c ≤ f b) {x : ℝ} (hx : x ∈ Icc a b) : c ≤ f x := by
  have hab := hx.1.trans hx.2
  have conc : ConcaveOn ℝ (Icc a b) f := concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc a b)
    (fun c _ => (d1 c).continuousAt.continuousWithinAt) (fun c _ => (d1 c).hasDerivWithinAt) (fun c _ => (d2 c).hasDerivWithinAt)
    fun c hc => h c (interior_subset hc)
  exact (le_min ha hb).trans (conc.min_le_of_mem_Icc (left_mem_Icc.mpr hab) (right_mem_Icc.mpr hab) hx)

/-- `exp` is above its polynomial of the third degree, on both sides of 0. -/
lemma cubic_le_exp (s : ℝ) : 1 + s + s ^ 2 / 2 + s ^ 3 / 6 ≤ exp s := by
  set g : ℝ → ℝ := fun s => exp (-s) * (1 + s + s ^ 2 / 2 + s ^ 3 / 6)
  have d : ∀ s, HasDerivAt g (-(exp (-s) * s ^ 3 / 6)) s := fun s => by
    have h1 : HasDerivAt (fun s : ℝ => 1 + s + s ^ 2 / 2 + s ^ 3 / 6) (1 + s + s ^ 2 / 2) s := by
      have := (((hasDerivAt_id s).const_add 1).add ((hasDerivAt_pow 2 s).div_const 2)).add ((hasDerivAt_pow 3 s).div_const 6)
      refine this.congr_deriv ?_
      norm_num; ring
    refine ((hasDerivAt_neg s).exp.mul h1).congr_deriv ?_
    ring
  have key : g s ≤ g 0 := by
    rcases le_total 0 s with h | h
    · refine antitoneOn_of_deriv_nonpos (convex_Ici 0) (fun c _ => (d c).continuousAt.continuousWithinAt)
        (fun c _ => (d c).differentiableAt.differentiableWithinAt) (fun c hc => ?_) (mem_Ici.mpr le_rfl) (mem_Ici.mpr h) h
      rw [interior_Ici] at hc
      have hc : 0 < c := hc
      rw [(d c).deriv]
      have : 0 < exp (-c) * c ^ 3 := by positivity
      linarith
    · refine monotoneOn_of_deriv_nonneg (convex_Iic 0) (fun c _ => (d c).continuousAt.continuousWithinAt)
        (fun c _ => (d c).differentiableAt.differentiableWithinAt) (fun c hc => ?_) (mem_Iic.mpr h) (mem_Iic.mpr le_rfl) h
      rw [interior_Iic] at hc
      have hc : c < 0 := hc
      rw [(d c).deriv]
      have : exp (-c) * c ^ 3 < 0 := mul_neg_of_pos_of_neg (exp_pos _) (Odd.pow_neg (by decide) hc)
      linarith
  have e : exp s * exp (-s) = 1 := by rw [← exp_add]; simp
  have k : g 0 = 1 := by simp [g]
  rw [k] at key
  calc 1 + s + s ^ 2 / 2 + s ^ 3 / 6 = exp s * g s := by simp only [g]; rw [← mul_assoc, e, one_mul]
    _ ≤ exp s * 1 := mul_le_mul_of_nonneg_left key (exp_pos s).le
    _ = exp s := mul_one _

lemma hasDeriv_expPoly {q q' : ℝ → ℝ} (h : ∀ x, HasDerivAt q (q' x) x) (x : ℝ) : HasDerivAt (fun v => exp v * q v) (exp x * (q x + q' x)) x :=
  ((hasDerivAt_exp x).mul (h x)).congr_deriv (by ring)

/-! ## The four inequalities -/

lemma range_one (v : ℝ) : 3.64 ≤ exp v * (v ^ 3 + v ^ 2 - 8 * v + 8) - v := by
  have d1 : ∀ x, HasDerivAt (fun v => exp v * (v ^ 3 + v ^ 2 - 8 * v + 8) - v) (exp x * (x ^ 3 + 4 * x ^ 2 - 6 * x) - 1) x := fun x => by
    have h : HasDerivAt (fun v : ℝ => v ^ 3 + v ^ 2 - 8 * v + 8) (3 * x ^ 2 + 2 * x - 8) x := by
      refine ((((hasDerivAt_pow 3 x).add (hasDerivAt_pow 2 x)).sub ((hasDerivAt_id x).const_mul 8)).add_const 8).congr_deriv ?_
      norm_num
    exact (((hasDerivAt_exp x).mul h).sub (hasDerivAt_id x)).congr_deriv (by ring)
  have d2 : ∀ x, HasDerivAt (fun x => exp x * (x ^ 3 + 4 * x ^ 2 - 6 * x) - 1) (exp x * (x ^ 3 + 7 * x ^ 2 + 2 * x - 6)) x := fun x => by
    have h : HasDerivAt (fun v : ℝ => v ^ 3 + 4 * v ^ 2 - 6 * v) (3 * x ^ 2 + 8 * x - 6) x := by
      refine (((hasDerivAt_pow 3 x).add ((hasDerivAt_pow 2 x).const_mul 4)).sub ((hasDerivAt_id x).const_mul 6)).congr_deriv ?_
      norm_num; ring
    exact (((hasDerivAt_exp x).mul h).sub_const 1).congr_deriv (by ring)
  rcases le_total v (-(13 / 2)) with h | h
  · have k1 := add_one_le_exp (-v / 3 - 1)
    have k2 : -v / 3 ≤ exp (-v / 3 - 1) := by linarith
    have k3 := pow_le_pow_left₀ (show 0 ≤ -v / 3 by linarith) k2 3
    rw [← exp_natCast_mul] at k3
    have k4 : exp v * exp (((3:ℕ):ℝ) * (-v / 3 - 1)) = exp (-3) := by rw [← exp_add]; congr 1; push_cast; ring
    have k5 : exp (-3 : ℝ) ≤ 5 / 100 := by dyadic_interval [prec := 60]
    have k6 := mul_le_mul_of_nonneg_left k3 (exp_pos v).le
    rw [k4] at k6
    have k7 : 0 ≤ exp v * (v ^ 2 - 8 * v + 8) := mul_nonneg (exp_pos v).le (by nlinarith)
    nlinarith
  rcases le_total v (-(5 / 4)) with h1 | h1
  · have k := above_tangent (convex_Icc (-(13 / 2)) (-(5 / 4))) d1 d2 (fun x hx => mul_nonneg (exp_pos x).le (by
      nlinarith [mul_nonneg (mul_nonneg (sub_nonneg.mpr hx.1) (sub_nonneg.mpr hx.2)) (show 0 ≤ 3 / 4 - x by linarith [hx.2]), hx.2]))
      (x0 := -3.311) (by constructor <;> norm_num) ⟨h, h1⟩
    have e1 : exp (-3.311 : ℝ) ≤ 0.036481 := by dyadic_interval [prec := 60]
    have e2 : 0.036479 ≤ exp (-3.311 : ℝ) := by dyadic_interval [prec := 60]
    norm_num at k e1 e2 ⊢
    nlinarith
  rcases le_total v (-(6 / 5)) with h2 | h2
  · have e : (0.28:ℝ) ≤ exp (-(5 / 4)) := by dyadic_interval [prec := 60]
    have e' := e.trans (exp_le_exp.mpr h1)
    have : 16 ≤ v ^ 3 + v ^ 2 - 8 * v + 8 := by nlinarith
    nlinarith
  rcases le_total v (3 / 4) with h3 | h3
  · refine above_ends d1 d2 (fun x hx => mul_nonpos_of_nonneg_of_nonpos (exp_pos x).le ?_) ?_ ?_ (⟨h2, h3⟩ : v ∈ Icc (-(6 / 5)) (3 / 4))
    · nlinarith [mul_nonneg (mul_nonneg (sub_nonneg.mpr hx.1) (sub_nonneg.mpr hx.2)) (show 0 ≤ x + 6 by linarith [hx.1]), mul_nonneg (sub_nonneg.mpr hx.1) (sub_nonneg.mpr hx.2)]
    · dyadic_interval [prec := 60]
    · dyadic_interval [prec := 60]
  rcases le_total v (19 / 25) with h4 | h4
  · have := add_one_le_exp v
    have : 2.9 ≤ v ^ 3 + v ^ 2 - 8 * v + 8 := by nlinarith
    nlinarith
  · have k := above_tangent (convex_Ici (19 / 25)) d1 d2 (fun x hx => mul_nonneg (exp_pos x).le (by
      have hx : (19 / 25) ≤ x := hx
      nlinarith [mul_nonneg (sub_nonneg.mpr hx) (sub_nonneg.mpr hx)])) (x0 := 1.21) (show ((19 / 25):ℝ) ≤ 1.21 by norm_num) h4
    have e1 : exp (1.21 : ℝ) ≤ 3.3536 := by dyadic_interval [prec := 60]
    have e2 : 3.3534 ≤ exp (1.21 : ℝ) := by dyadic_interval [prec := 60]
    norm_num at k e1 e2 h4 ⊢
    nlinarith

lemma range_two (v : ℝ) : 4.36 ≤ exp v * (2 * v ^ 2 - 6 * v + 6) - v := by
  have d1 : ∀ x, HasDerivAt (fun v => exp v * (2 * v ^ 2 - 6 * v + 6) - v) (exp x * (2 * x ^ 2 - 2 * x) - 1) x := fun x => by
    have h : HasDerivAt (fun v : ℝ => 2 * v ^ 2 - 6 * v + 6) (4 * x - 6) x := by
      refine ((((hasDerivAt_pow 2 x).const_mul 2).sub ((hasDerivAt_id x).const_mul 6)).add_const 6).congr_deriv ?_
      norm_num; ring
    exact (((hasDerivAt_exp x).mul h).sub (hasDerivAt_id x)).congr_deriv (by ring)
  have d2 : ∀ x, HasDerivAt (fun x => exp x * (2 * x ^ 2 - 2 * x) - 1) (exp x * (2 * x ^ 2 + 2 * x - 2)) x := fun x => by
    have h : HasDerivAt (fun v : ℝ => 2 * v ^ 2 - 2 * v) (4 * x - 2) x := by
      refine (((hasDerivAt_pow 2 x).const_mul 2).sub ((hasDerivAt_id x).const_mul 2)).congr_deriv ?_
      norm_num; ring
    exact (((hasDerivAt_exp x).mul h).sub_const 1).congr_deriv (by ring)
  rcases le_total v (-1.62) with h | h
  · have k := above_tangent (convex_Iic (-1.62)) d1 d2 (fun x hx => mul_nonneg (exp_pos x).le (by
      have hx : x ≤ -1.62 := hx
      nlinarith)) (x0 := -3.5) (show (-3.5:ℝ) ≤ -1.62 by norm_num) h
    have e1 : exp (-3.5 : ℝ) ≤ 0.0302 := by dyadic_interval [prec := 60]
    have e2 : 0.0301 ≤ exp (-3.5 : ℝ) := by dyadic_interval [prec := 60]
    norm_num at k e1 e2 h ⊢
    nlinarith
  rcases le_total v (-1.61) with h1 | h1
  · have e : (0.19:ℝ) ≤ exp (-1.62) := by dyadic_interval [prec := 60]
    have e' := e.trans (exp_le_exp.mpr h)
    have : 20 ≤ 2 * v ^ 2 - 6 * v + 6 := by nlinarith
    nlinarith
  rcases le_total v 0.61 with h2 | h2
  · refine above_ends d1 d2 (fun x hx => mul_nonpos_of_nonneg_of_nonpos (exp_pos x).le ?_) ?_ ?_ (⟨h1, h2⟩ : v ∈ Icc (-1.61) 0.61)
    · nlinarith [mul_nonneg (sub_nonneg.mpr hx.1) (sub_nonneg.mpr hx.2)]
    · dyadic_interval [prec := 60]
    · dyadic_interval [prec := 60]
  rcases le_total v 0.62 with h3 | h3
  · have := quadratic_le_exp_of_nonneg (show 0 ≤ v by linarith)
    have k1 : 1.79 ≤ exp v := by nlinarith
    have : 3 ≤ 2 * v ^ 2 - 6 * v + 6 := by nlinarith
    nlinarith
  have cv : ∀ x ∈ Ici (0.62:ℝ), 0 ≤ exp x * (2 * x ^ 2 + 2 * x - 2) := fun x hx => mul_nonneg (exp_pos x).le (by
    have hx : 0.62 ≤ x := hx
    nlinarith)
  rcases le_total v 1.14 with h4 | h4
  · have k := above_tangent (convex_Ici 0.62) d1 d2 cv (x0 := 1.14) (show (0.62:ℝ) ≤ 1.14 by norm_num) h3
    have e1 : exp (1.14 : ℝ) ≤ 3.1269 := by dyadic_interval [prec := 60]
    have e2 : 3.1267 ≤ exp (1.14 : ℝ) := by dyadic_interval [prec := 60]
    norm_num at k e1 e2 h4 ⊢
    nlinarith
  · have k := above_tangent (convex_Ici 0.62) d1 d2 cv (x0 := 1.1405) (show (0.62:ℝ) ≤ 1.1405 by norm_num) h3
    have e1 : exp (1.1405 : ℝ) ≤ 3.1284 := by dyadic_interval [prec := 60]
    have e2 : 3.1283 ≤ exp (1.1405 : ℝ) := by dyadic_interval [prec := 60]
    norm_num at k e1 e2 h4 ⊢
    nlinarith

lemma range_three {t : ℝ} (ht : 0 < t) : t * (1 + t) ^ 2 - 8 * (2 + t) ≤ 0.364 * exp (1 + t) := by
  have hp := exp_pos (1 + t)
  rcases le_total t 2.6 with h | h
  · nlinarith [mul_nonneg ht.le (sub_nonneg.mpr h), mul_nonneg (mul_nonneg ht.le ht.le) (sub_nonneg.mpr h)]
  · have e : exp (1 + t) = exp 5.2 * exp (t - 4.2) := by rw [← exp_add]; congr 1; ring
    have e1 : (181.2:ℝ) ≤ exp 5.2 := by dyadic_interval [prec := 60]
    have c := cubic_le_exp (t - 4.2)
    obtain ⟨s, rfl⟩ : ∃ s, t = s + 4.2 := ⟨t - 4.2, by ring⟩
    rw [add_sub_cancel_right] at c e
    have hs : -1.6 ≤ s := by norm_num at h ⊢; linarith
    have k : 181.2 * (1 + s + s ^ 2 / 2 + s ^ 3 / 6) ≤ exp (1 + (s + 4.2)) := by
      rcases le_total 0 (1 + s + s ^ 2 / 2 + s ^ 3 / 6) with c0 | c0
      · rw [e]; exact mul_le_mul e1 c c0 (exp_pos _).le
      · linarith [exp_pos (1 + (s + 4.2))]
    nlinarith [mul_nonneg (sq_nonneg s) (show 0 ≤ s + 1.6 by linarith), sq_nonneg (s + 1), sq_nonneg s]

lemma range_four {t : ℝ} (ht : 0 < t) : t * (17 + t) ^ 2 - 56 * (18 + t) ≤ 3.852 * exp (1 + t) := by
  have hp := exp_pos (1 + t)
  rcases le_total t 1.7 with h | h
  · nlinarith [mul_nonneg ht.le (sub_nonneg.mpr h), mul_nonneg (mul_nonneg ht.le ht.le) (sub_nonneg.mpr h)]
  · have e : exp (1 + t) = exp 5.05 * exp (t - 4.05) := by rw [← exp_add]; congr 1; ring
    have e1 : (156:ℝ) ≤ exp 5.05 := by dyadic_interval [prec := 60]
    have c := cubic_le_exp (t - 4.05)
    obtain ⟨s, rfl⟩ : ∃ s, t = s + 4.05 := ⟨t - 4.05, by ring⟩
    rw [add_sub_cancel_right] at c e
    have hs : -2.35 ≤ s := by norm_num at h ⊢; linarith
    have k : 156 * (1 + s + s ^ 2 / 2 + s ^ 3 / 6) ≤ exp (1 + (s + 4.05)) := by
      rcases le_total 0 (1 + s + s ^ 2 / 2 + s ^ 3 / 6) with c0 | c0
      · rw [e]; exact mul_le_mul e1 c c0 (exp_pos _).le
      · linarith [exp_pos (1 + (s + 4.05))]
    nlinarith [mul_nonneg (sq_nonneg s) (show 0 ≤ s + 2.35 by linarith), sq_nonneg (s + 1), sq_nonneg s]

/-! ## Lemma 1 -/

/-- `g` of Lemma 1. -/
noncomputable def bendOf (kappa v : ℝ) : ℝ := exp v * (v ^ 3 + (1 + 2 * kappa) * v ^ 2 - (8 + 6 * kappa) * (v - 1))

/-- `h` of Lemma 1. -/
noncomputable def spareOf (kappa : ℝ) : ℝ := 3.64 + 4.36 * kappa

/-- **Lemma 1 (a).** -/
theorem bendOf_ge {kappa : ℝ} (hk : 0 ≤ kappa) (v : ℝ) : (1 + kappa) * v + spareOf kappa ≤ bendOf kappa v := by
  have h1 := range_one v
  have h2 := mul_le_mul_of_nonneg_left (range_two v) hk
  unfold bendOf spareOf
  nlinarith

lemma bracket_grows {t kappa : ℝ} (a1 : 0 ≤ 4 * t ^ 2 - 2 * t - 28) (a0 : 0 ≤ t * (1 + t) ^ 2 - 8 * (2 + t)) (h8 : 8 ≤ kappa) :
    4 * (t - 3) * kappa ^ 2 + (4 * t ^ 2 - 2 * t - 28) * kappa + (t * (1 + t) ^ 2 - 8 * (2 + t)) ≤
      (kappa / 8) ^ 2 * (8 * (4 * t ^ 2 - 2 * t - 28) + (t * (1 + t) ^ 2 - 8 * (2 + t)) + 256 * (t - 3)) := by
  generalize 4 * t ^ 2 - 2 * t - 28 = c1 at *
  generalize t * (1 + t) ^ 2 - 8 * (2 + t) = c0 at *
  obtain ⟨y, rfl⟩ : ∃ y, kappa = 8 * y := ⟨kappa / 8, by ring⟩
  have hy : 1 ≤ y := by linarith
  have y2 : 0 ≤ y ^ 2 - y := by nlinarith
  have y3 : 0 ≤ y ^ 2 - 1 := by nlinarith
  have h1 := mul_nonneg a1 y2
  have h2 := mul_nonneg a0 y3
  rw [mul_div_cancel_left₀ _ (by norm_num : (8:ℝ) ≠ 0)]
  nlinarith

lemma bracket_small {t kappa E : ℝ} (ht : 0 < t) (h3 : t ≤ 3) (h8 : 8 ≤ kappa) (hE : 1 + (1 + t) + (1 + t) ^ 2 / 2 ≤ E) :
    4 * (t - 3) * kappa ^ 2 + (4 * t ^ 2 - 2 * t - 28) * kappa + (t * (1 + t) ^ 2 - 8 * (2 + t)) ≤ (3.64 + 4.36 * kappa) / 10 * E := by
  have hk : 0 ≤ kappa := by linarith
  have a2 : 4 * (t - 3) * kappa ^ 2 ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith) (sq_nonneg _)
  have hE0 : 0 < E := by nlinarith [sq_nonneg (1 + t)]
  rcases le_total t 2.6 with h4 | h4
  · have a1 : 4 * t ^ 2 - 2 * t - 28 ≤ 0 := by nlinarith
    have a0 : t * (1 + t) ^ 2 - 8 * (2 + t) ≤ 0 := by
      nlinarith [mul_nonneg ht.le (sub_nonneg.mpr h4), mul_nonneg (mul_nonneg ht.le ht.le) (sub_nonneg.mpr h4)]
    have k1 : (4 * t ^ 2 - 2 * t - 28) * kappa ≤ 0 := mul_nonpos_of_nonpos_of_nonneg a1 hk
    have k2 : 0 ≤ (3.64 + 4.36 * kappa) / 10 * E := by positivity
    linarith
  · have a1 : 4 * t ^ 2 - 2 * t - 28 ≤ 2 := by nlinarith
    have a0 : t * (1 + t) ^ 2 - 8 * (2 + t) ≤ 8 := by
      nlinarith [mul_nonneg (sub_nonneg.mpr h3) (show 0 ≤ t ^ 2 + 5 * t + 8 by positivity)]
    have j1 := mul_le_mul_of_nonneg_right a1 hk
    have j2 : 11 ≤ E := by nlinarith
    have j3 : (3.64 + 4.36 * kappa) / 10 * 11 ≤ (3.64 + 4.36 * kappa) / 10 * E := mul_le_mul_of_nonneg_left j2 (by positivity)
    linarith

/-- **Lemma 1 (b).** -/
theorem bendOf_low {kappa : ℝ} (hk : 0 ≤ kappa) (v : ℝ) : -(spareOf kappa / 10 * exp (-(2 * min kappa 8))) ≤ bendOf kappa v := by
  have hh : 0 < spareOf kappa := by unfold spareOf; positivity
  have hpos : 0 ≤ spareOf kappa / 10 * exp (-(2 * min kappa 8)) := by positivity
  have nonneg : 0 ≤ v ^ 3 + (1 + 2 * kappa) * v ^ 2 - (8 + 6 * kappa) * (v - 1) →
      -(spareOf kappa / 10 * exp (-(2 * min kappa 8))) ≤ bendOf kappa v := fun h => by
    have : 0 ≤ bendOf kappa v := mul_nonneg (exp_pos v).le h
    linarith
  rcases le_total 1 v with h1 | h1
  · refine nonneg ?_
    have k1 : 0 ≤ v ^ 3 + v ^ 2 - 8 * v + 8 := by nlinarith [mul_nonneg (sub_nonneg.mpr h1) (sq_nonneg (v - 1)), sq_nonneg (v - 1.3)]
    have k2 : 0 ≤ 2 * v ^ 2 - 6 * v + 6 := by nlinarith [sq_nonneg (v - 1.5)]
    nlinarith [mul_nonneg hk k2]
  rcases le_or_gt (-1 - 2 * kappa) v with h2 | h2
  · refine nonneg ?_
    nlinarith [mul_nonneg (sq_nonneg v) (show 0 ≤ v + 1 + 2 * kappa by linarith), mul_nonneg (show 0 ≤ 8 + 6 * kappa by linarith) (show 0 ≤ 1 - v by linarith)]
  obtain ⟨t, rfl⟩ : ∃ t, v = -1 - 2 * kappa - t := ⟨-1 - 2 * kappa - v, by ring⟩
  have ht : 0 < t := by linarith
  -- the bracket, in `t` and `kappa`
  set B := 4 * (t - 3) * kappa ^ 2 + (4 * t ^ 2 - 2 * t - 28) * kappa + (t * (1 + t) ^ 2 - 8 * (2 + t)) with hB
  have hE := exp_pos (1 + t)
  have e1 : bendOf kappa (-1 - 2 * kappa - t) = -(B * (exp (-(2 * kappa)) * exp (-(1 + t)))) := by
    unfold bendOf
    rw [show -1 - 2 * kappa - t = -(2 * kappa) + -(1 + t) by ring, exp_add]; ring
  have e2 : exp (-(1 + t)) * exp (1 + t) = 1 := by rw [← exp_add]; simp
  have k3 := range_three ht
  have k4 := range_four ht
  have q2 := quadratic_le_exp_of_nonneg (show 0 ≤ 1 + t by linarith)
  -- it is enough to bound the bracket
  suffices hs : B ≤ spareOf kappa / 10 * exp (2 * (kappa - min kappa 8)) * exp (1 + t) by
    rw [e1, neg_le_neg_iff]
    have := mul_le_mul_of_nonneg_right hs (mul_pos (exp_pos (-(2 * kappa))) (exp_pos (-(1 + t)))).le
    refine this.trans (le_of_eq ?_)
    calc _ = spareOf kappa / 10 * (exp (2 * (kappa - min kappa 8)) * exp (-(2 * kappa))) * (exp (-(1 + t)) * exp (1 + t)) := by ring
      _ = _ := by rw [e2, mul_one, ← exp_add]; congr 2; ring
  -- at `kappa = 8`
  have b8 : 8 * (4 * t ^ 2 - 2 * t - 28) + (t * (1 + t) ^ 2 - 8 * (2 + t)) + (if 3 ≤ t then 256 * (t - 3) else 0) ≤ 3.852 * exp (1 + t) := by
    split_ifs with h3
    · linarith
    · push Not at h3
      rcases le_total t 2.8 with h4 | h4
      · nlinarith [mul_nonneg ht.le (sub_nonneg.mpr h4), mul_nonneg (mul_nonneg ht.le ht.le) (sub_nonneg.mpr h4)]
      · nlinarith [mul_nonneg ht.le (sub_nonneg.mpr h3.le), mul_nonneg (mul_nonneg ht.le ht.le) (sub_nonneg.mpr h3.le)]
  rcases le_total kappa 8 with h8 | h8
  · rw [min_eq_left h8, sub_self, mul_zero, exp_zero, mul_one]
    have w1 : 0 ≤ 1 - kappa / 8 := by linarith
    have w2 : 0 ≤ kappa / 8 := by linarith
    have m1 := mul_le_mul_of_nonneg_left k3 w1
    have m2 := mul_le_mul_of_nonneg_left b8 w2
    unfold spareOf
    split_ifs at m2 with h3
    · have : 4 * (t - 3) * kappa ^ 2 ≤ kappa / 8 * (256 * (t - 3)) := by
        nlinarith [mul_nonneg (mul_nonneg hk (sub_nonneg.mpr h8)) (sub_nonneg.mpr h3)]
      nlinarith
    · push Not at h3
      have : 4 * (t - 3) * kappa ^ 2 ≤ 0 := by nlinarith [mul_nonneg (sq_nonneg kappa) (sub_nonneg.mpr h3.le)]
      nlinarith
  · rw [min_eq_right h8]
    have x1 : 1 + (kappa - 8) ≤ exp (kappa - 8) := by linarith [add_one_le_exp (kappa - 8)]
    have x2 : exp (2 * (kappa - 8)) = exp (kappa - 8) ^ 2 := by rw [← exp_natCast_mul]; congr 1
    have x3 : (kappa / 8) ^ 2 ≤ exp (2 * (kappa - 8)) := by
      rw [x2]; exact pow_le_pow_left₀ (by linarith) (by linarith) 2
    have x4 : 3.852 ≤ spareOf kappa / 10 := by unfold spareOf; linarith
    rcases le_total 3 t with h3 | h3
    · rw [ite_eq_left h3] at b8
      have a1 : 0 ≤ 4 * t ^ 2 - 2 * t - 28 := by nlinarith
      have a0 : 0 ≤ t * (1 + t) ^ 2 - 8 * (2 + t) := by nlinarith [mul_nonneg (sub_nonneg.mpr h3) (sq_nonneg t), mul_nonneg (sub_nonneg.mpr h3) ht.le]
      have hy1 : 1 ≤ kappa / 8 := by linarith
      have j1 := bracket_grows (t := t) a1 a0 h8
      refine j1.trans ((mul_le_mul_of_nonneg_left b8 (sq_nonneg (kappa / 8))).trans ?_)
      calc (kappa / 8) ^ 2 * (3.852 * exp (1 + t)) = 3.852 * (kappa / 8) ^ 2 * exp (1 + t) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_right (mul_le_mul x4 x3 (sq_nonneg _) (by linarith)) hE.le
    · have x5 : 1 ≤ exp (2 * (kappa - 8)) := one_le_exp (by linarith)
      have x6 : spareOf kappa / 10 * exp (1 + t) ≤ spareOf kappa / 10 * exp (2 * (kappa - 8)) * exp (1 + t) :=
        mul_le_mul_of_nonneg_right (le_mul_of_one_le_right (by linarith) x5) hE.le
      refine le_trans ?_ x6
      have := bracket_small ht h3 h8 q2
      unfold spareOf
      linarith

end Surpyval

#print axioms Surpyval.bendOf_ge
#print axioms Surpyval.bendOf_low
