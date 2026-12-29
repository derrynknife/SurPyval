import SurpyvalProofs.FrailtyConcave
import SurpyvalProofs.FrailtyNear

/-!
# What a shift of a log-concave function with a Gaussian factor does to its integral

For Lemmas 4 and 5 of `docs/proofs/frailty.rst`. With `f w = exp (p w - ν w ^ 2 / 2)`, `p` concave, the mean of
`w` under `f` is within `1 / √ν` of the highest point of `f`, and the mean of `exp (- σ (w - mean))` is at most
`exp (σ ^ 2 / 2 ν)`. The page has the second from Brascamp and Lieb; here it is from Prékopa's theorem.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.FrailtyConcave Surpyval.FrailtyNear

namespace Surpyval.FrailtyTilt

variable {q : ℝ → ℝ} {ν : ℝ}

lemma gauss_tilt_integrable (hν : 0 < ν) (s : ℝ) : Integrable fun y : ℝ => exp (-(ν / 2 * y ^ 2) + s * y) := by
  have h := ((integrable_exp_neg_mul_sq (b := ν / 2) (by positivity)).comp_sub_right (s / ν)).const_mul
    (exp (s ^ 2 / (2 * ν)))
  refine h.congr (ae_of_all _ fun y => ?_)
  simp only
  rw [← exp_add]; congr 1; field_simp; ring

lemma tilted_integrable (hc : Continuous q) (h0 : ∀ y, q y ≤ q 0) (hν : 0 < ν) (s : ℝ) :
    Integrable fun y => exp (q y - ν / 2 * y ^ 2 + s * y) := by
  refine ((gauss_tilt_integrable hν s).const_mul (exp (q 0))).mono' (by fun_prop) (ae_of_all _ fun y => ?_)
  rw [Real.norm_of_nonneg (exp_pos _).le, ← exp_add]
  exact exp_le_exp.mpr (by linarith [h0 y])

lemma even_integrable (hc : Continuous q) (h0 : ∀ y, q y ≤ q 0) (hν : 0 < ν) (n : ℕ) :
    Integrable fun y => (y ^ 2) ^ n * exp (q y - ν / 2 * y ^ 2) := by
  refine ((integrable_exp_neg_mul_sq (b := ν / 4) (by positivity)).const_mul
    (exp (q 0) * (n.factorial / (ν / 4) ^ n))).mono' (by fun_prop) (ae_of_all _ fun y => ?_)
  rw [Real.norm_of_nonneg (by positivity)]
  have h1 := FrailtyDefinitions.pow_mul_exp_le n (sq_nonneg y) (show 0 < ν / 4 by positivity)
  have h2 : exp (q y - ν / 2 * y ^ 2) ≤ exp (q 0) * exp (-(y ^ 2 * (ν / 4))) * exp (-(ν / 4) * y ^ 2) := by
    rw [← exp_add, ← exp_add]; exact exp_le_exp.mpr (by linarith [h0 y])
  calc _ ≤ (y ^ 2) ^ n * (exp (q 0) * exp (-(y ^ 2 * (ν / 4))) * exp (-(ν / 4) * y ^ 2)) := by gcongr
    _ = exp (q 0) * ((y ^ 2) ^ n * exp (-(y ^ 2 * (ν / 4)))) * exp (-(ν / 4) * y ^ 2) := by ring
    _ ≤ _ := by gcongr

/-- The second moment about the highest point is at most `1 / ν`. -/
lemma second_moment (hq : ConcaveOn ℝ univ q) (hc : Continuous q) (h0 : ∀ y, q y ≤ q 0) (hν : 0 < ν) :
    ∫ y, y ^ 2 * exp (q y - ν / 2 * y ^ 2) ≤ (∫ y, exp (q y - ν / 2 * y ^ 2)) / ν := by
  have i0 : Integrable fun y => exp (q y - ν / 2 * y ^ 2) := by simpa using even_integrable hc h0 hν 0
  have i1 : Integrable fun y => y ^ 2 * exp (q y - ν / 2 * y ^ 2) := by simpa using even_integrable hc h0 hν 1
  have i2 := even_integrable hc h0 hν 2
  set I := ∫ y, exp (q y - ν / 2 * y ^ 2)
  set A := ∫ y, y ^ 2 * exp (q y - ν / 2 * y ^ 2)
  set B := ∫ y, (y ^ 2) ^ 2 * exp (q y - ν / 2 * y ^ 2)
  have hI : 0 ≤ I := integral_nonneg fun y => (exp_pos _).le
  have key : ∀ t : ℝ, 1 < t → A ≤ I / ν + ν / 4 * (t ^ 2 - 1) * B := by
    intro t ht
    have t0 : 0 < t := by linarith
    set s := ν / 2 * (t ^ 2 - 1) with hs
    have hs0 : 0 < s := by have : 0 < t ^ 2 - 1 := by nlinarith
                           positivity
    have scale : I / t = ∫ y, exp (q (t * y) - ν / 2 * (t * y) ^ 2) := by
      have := Measure.integral_comp_mul_left (fun y => exp (q y - ν / 2 * y ^ 2)) t
      rw [this, abs_of_pos (by positivity), smul_eq_mul]; ring
    have up : ∀ y, q (t * y) ≤ q y := by
      intro y
      have h1 := hq.2 (mem_univ (t * y)) (mem_univ 0) (show 0 ≤ 1 / t by positivity)
        (show 0 ≤ 1 - 1 / t by rw [sub_nonneg, div_le_one t0]; exact ht.le) (by ring)
      simp only [smul_eq_mul, mul_zero, add_zero] at h1
      rw [show 1 / t * (t * y) = y by field_simp] at h1
      have h2 := mul_le_mul_of_nonneg_left (h0 (t * y)) (show 0 ≤ 1 - 1 / t by
        rw [sub_nonneg, div_le_one t0]; exact ht.le)
      linarith
    have b : I / t ≤ I - s * A + s ^ 2 / 2 * B := by
      rw [scale]
      have e : I - s * A + s ^ 2 / 2 * B = ∫ y, (exp (q y - ν / 2 * y ^ 2) - s * (y ^ 2 * exp (q y - ν / 2 * y ^ 2)) +
          s ^ 2 / 2 * ((y ^ 2) ^ 2 * exp (q y - ν / 2 * y ^ 2))) := by
        have j : Integrable fun y => exp (q y - ν / 2 * y ^ 2) - s * (y ^ 2 * exp (q y - ν / 2 * y ^ 2)) :=
          i0.sub (i1.const_mul s)
        rw [integral_add j (i2.const_mul _), integral_sub i0 (i1.const_mul s),
          integral_const_mul, integral_const_mul]
      rw [e]
      have i3 : Integrable fun y => exp (q (t * y) - ν / 2 * (t * y) ^ 2) := i0.comp_mul_left' t0.ne'
      refine integral_mono i3 ((i0.sub (i1.const_mul s)).add (i2.const_mul _)) fun y => ?_
      have h1 : exp (q (t * y) - ν / 2 * (t * y) ^ 2) ≤ exp (q y - ν / 2 * y ^ 2) * exp (-(s * y ^ 2)) := by
        rw [← exp_add]; exact exp_le_exp.mpr (by rw [hs]; nlinarith [up y])
      have h2 : exp (-(s * y ^ 2)) ≤ 1 - s * y ^ 2 + (s * y ^ 2) ^ 2 / 2 := by
        have := Real.quadratic_le_exp_of_nonneg (x := s * y ^ 2) (by positivity)
        have a0 : 0 ≤ s * y ^ 2 := by positivity
        rw [exp_neg, inv_le_iff_one_le_mul₀ (exp_pos _)]
        have a1 : 0 ≤ 1 - s * y ^ 2 + (s * y ^ 2) ^ 2 / 2 := by nlinarith [sq_nonneg (s * y ^ 2 - 1)]
        nlinarith [mul_le_mul_of_nonneg_left this a1, pow_nonneg a0 4]
      calc _ ≤ _ := h1
        _ ≤ exp (q y - ν / 2 * y ^ 2) * (1 - s * y ^ 2 + (s * y ^ 2) ^ 2 / 2) := by gcongr
        _ = _ := by ring
    have h3 : s * A ≤ I * (1 - 1 / t) + s ^ 2 / 2 * B := by
      have : I * (1 - 1 / t) = I - I / t := by ring
      linarith
    have h4 : 1 - 1 / t ≤ s / ν := by
      rw [hs]
      have : ν / 2 * (t ^ 2 - 1) / ν = (t ^ 2 - 1) / 2 := by field_simp
      rw [this, sub_le_iff_le_add, ← sub_le_iff_le_add', le_div_iff₀ t0]
      nlinarith [mul_pos (sub_pos.mpr ht) (sub_pos.mpr ht)]
    have h5 : s * A ≤ s * (I / ν + s / 2 * B) := by
      calc s * A ≤ I * (s / ν) + s ^ 2 / 2 * B := by
            have := mul_le_mul_of_nonneg_left h4 hI; linarith
        _ = _ := by ring
    have h6 := le_of_mul_le_mul_left h5 hs0
    rw [hs] at h6
    linarith
  have lim : Tendsto (fun t : ℝ => I / ν + ν / 4 * (t ^ 2 - 1) * B) (𝓝[>] 1) (𝓝 (I / ν)) := by
    have : Continuous fun t : ℝ => I / ν + ν / 4 * (t ^ 2 - 1) * B := by fun_prop
    simpa using (this.tendsto 1).mono_left nhdsWithin_le_nhds
  exact ge_of_tendsto lim (by filter_upwards [self_mem_nhdsWithin] with t ht using key t ht)

/-- The mean is within `1 / √ν` of the highest point. -/
lemma first_moment (hq : ConcaveOn ℝ univ q) (hc : Continuous q) (h0 : ∀ y, q y ≤ q 0) (hν : 0 < ν) :
    (Integrable fun y => y * exp (q y - ν / 2 * y ^ 2)) ∧
    |∫ y, y * exp (q y - ν / 2 * y ^ 2)| ≤ (∫ y, exp (q y - ν / 2 * y ^ 2)) / √ν := by
  have i0 : Integrable fun y => exp (q y - ν / 2 * y ^ 2) := by simpa using even_integrable hc h0 hν 0
  have i1 : Integrable fun y => y ^ 2 * exp (q y - ν / 2 * y ^ 2) := by simpa using even_integrable hc h0 hν 1
  have hs := sqrt_pos.mpr hν
  have hs2 := sq_sqrt hν.le
  have b (y : ℝ) : ‖y * exp (q y - ν / 2 * y ^ 2)‖ ≤ 1 / (2 * √ν) * exp (q y - ν / 2 * y ^ 2) +
      √ν / 2 * (y ^ 2 * exp (q y - ν / 2 * y ^ 2)) := by
    rw [norm_mul, Real.norm_of_nonneg (exp_pos _).le, Real.norm_eq_abs]
    have : |y| ≤ 1 / (2 * √ν) + √ν / 2 * y ^ 2 := by
      have h := sq_nonneg (√ν * |y| - 1)
      rw [← sq_abs y]
      have e : 1 / (2 * √ν) + √ν / 2 * |y| ^ 2 - |y| = (√ν * |y| - 1) ^ 2 / (2 * √ν) := by field_simp; ring
      have : 0 ≤ (√ν * |y| - 1) ^ 2 / (2 * √ν) := by positivity
      linarith
    calc _ ≤ (1 / (2 * √ν) + √ν / 2 * y ^ 2) * exp (q y - ν / 2 * y ^ 2) := by gcongr
      _ = _ := by ring
  have ib := (i0.const_mul (1 / (2 * √ν))).add (i1.const_mul (√ν / 2))
  refine ⟨ib.mono' (by fun_prop) (ae_of_all _ b), ?_⟩
  refine (norm_integral_le_of_norm_le ib (ae_of_all _ b)).trans ?_
  simp only [Pi.add_apply]
  rw [integral_add (i0.const_mul _) (i1.const_mul _), integral_const_mul, integral_const_mul]
  have h2 := mul_le_mul_of_nonneg_left (second_moment hq hc h0 hν) (show 0 ≤ √ν / 2 by positivity)
  refine (add_le_add le_rfl h2).trans_eq ?_
  have e (I : ℝ) : I / ν = I / √ν / √ν := by rw [div_div, mul_self_sqrt hν.le]
  rw [e]
  field_simp; ring

/-- The mean of `exp (- σ y)`, `σ ≥ 0`, about the highest point. -/
theorem tilt_le (hq : ConcaveOn ℝ univ q) (hc : Continuous q) (h0 : ∀ y, q y ≤ q 0) (hν : 0 < ν) {σ : ℝ}
    (hσ : 0 ≤ σ) : ∫ y, exp (q y - ν / 2 * y ^ 2 + -σ * y) ≤
      exp (σ ^ 2 / (2 * ν) + σ / √ν) * ∫ y, exp (q y - ν / 2 * y ^ 2) := by
  rcases hσ.eq_or_lt with rfl | hσ
  · simp
  have i0 : Integrable fun y => exp (q y - ν / 2 * y ^ 2) := by simpa using even_integrable hc h0 hν 0
  obtain ⟨i1, m1⟩ := first_moment hq hc h0 hν
  set I := ∫ y, exp (q y - ν / 2 * y ^ 2) with hI
  have hI0 : 0 < I := integral_exp_pos i0
  set P := ∫ y, y * exp (q y - ν / 2 * y ^ 2)
  -- the log of the integral, less its Gaussian part, is concave in the tilt
  let c : ℝ → ℝ := fun s => log (∫ y, exp (q y - ν / 2 * (y - s / ν) ^ 2))
  have ec (s : ℝ) : ∫ y, exp (q y - ν / 2 * (y - s / ν) ^ 2) =
      exp (-(s ^ 2 / (2 * ν))) * ∫ y, exp (q y - ν / 2 * y ^ 2 + s * y) := by
    rw [← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only
    rw [← exp_add]; congr 1; field_simp; ring
  have ic (s : ℝ) : Integrable fun y => exp (q y - ν / 2 * (y - s / ν) ^ 2) := by
    refine ((tilted_integrable hc h0 hν s).const_mul (exp (-(s ^ 2 / (2 * ν))))).congr (ae_of_all _ fun y => ?_)
    simp only
    rw [← exp_add]; congr 1; field_simp; ring
  have cc (s : ℝ) : c s = -(s ^ 2 / (2 * ν)) + log (∫ y, exp (q y - ν / 2 * y ^ 2 + s * y)) := by
    simp only [c]
    rw [ec, log_mul (exp_pos _).ne' (integral_exp_pos (tilted_integrable hc h0 hν s)).ne', log_exp]
  have c0 : c 0 = log I := by rw [cc]; simp [hI]
  have low (s : ℝ) (hs : 0 < s) : log I + s * (P / I) - s ^ 2 / (2 * ν) ≤ c s := by
    rw [cc]
    have h1 : exp (s * (P / I)) * I ≤ ∫ y, exp (q y - ν / 2 * y ^ 2 + s * y) := by
      have e : exp (s * (P / I)) * I = ∫ y, exp (s * (P / I)) * ((1 - s * (P / I)) * exp (q y - ν / 2 * y ^ 2) +
          s * (y * exp (q y - ν / 2 * y ^ 2))) := by
        rw [integral_const_mul, integral_add (i0.const_mul _) (i1.const_mul _), integral_const_mul,
          integral_const_mul]
        have : (1 - s * (P / I)) * I + s * P = I := by field_simp; ring
        rw [this]
      rw [e]
      refine integral_mono (((i0.const_mul _).add (i1.const_mul _)).const_mul _) (tilted_integrable hc h0 hν s)
        fun y => ?_
      have h2 := add_one_le_exp (s * y - s * (P / I))
      have h3 : exp (q y - ν / 2 * y ^ 2 + s * y) =
          exp (s * (P / I)) * (exp (s * y - s * (P / I)) * exp (q y - ν / 2 * y ^ 2)) := by
        rw [← exp_add, ← exp_add]; ring_nf
      simp only
      rw [h3]
      gcongr
      calc _ = (s * y - s * (P / I) + 1) * exp (q y - ν / 2 * y ^ 2) := by ring
        _ ≤ _ := by gcongr
    have := log_le_log (by positivity) h1
    rw [log_mul (exp_pos _).ne' hI0.ne', log_exp] at this
    linarith
  have conc (s : ℝ) (hs : 0 < s) : s * c (-σ) + σ * c s ≤ (σ + s) * log I := by
    have hd : 0 < σ + s := by positivity
    have := (log_integral_exp (p₁ := fun y => q y - ν / 2 * (y - -σ / ν) ^ 2)
      (p₂ := fun y => q y - ν / 2 * (y - s / ν) ^ 2) (p₃ := fun y => q y - ν / 2 * (y - 0 / ν) ^ 2)
      (by fun_prop) (by fun_prop) (ic (-σ)) (ic s) (ic 0) (a := s / (σ + s)) (b := σ / (σ + s))
      (by positivity) (by positivity) (by field_simp; ring) fun x y => ?_).1
    · change s / (σ + s) * c (-σ) + σ / (σ + s) * c s ≤ c 0 at this
      rw [c0] at this
      have h2 := mul_le_mul_of_nonneg_left this hd.le
      refine (le_of_eq ?_).trans h2
      field_simp
    · have ha : 0 < s / (σ + s) := by positivity
      have hb : 0 < σ / (σ + s) := by positivity
      have hab : s / (σ + s) + σ / (σ + s) = 1 := by field_simp; ring
      have k1 := hq.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
      simp only [smul_eq_mul] at k1
      have k0 : s / (σ + s) * (-σ / ν) + σ / (σ + s) * (s / ν) = 0 := by field_simp; ring
      have k2 : (s / (σ + s) * x + σ / (σ + s) * y - 0 / ν) ^ 2 ≤
          s / (σ + s) * (x - -σ / ν) ^ 2 + σ / (σ + s) * (y - s / ν) ^ 2 := by
        have e : s / (σ + s) * x + σ / (σ + s) * y - 0 / ν =
            s / (σ + s) * (x - -σ / ν) + σ / (σ + s) * (y - s / ν) := by
          rw [zero_div]; linear_combination k0
        rw [e]
        have := (even_two.convexOn_pow (𝕜 := ℝ)).2 (mem_univ (x - -σ / ν)) (mem_univ (y - s / ν)) ha.le hb.le hab
        simpa only [smul_eq_mul] using this
      have k3 := mul_le_mul_of_nonneg_left k2 (show 0 ≤ ν / 2 by positivity)
      linarith
  have hP : -(1 / √ν) ≤ P / I := by
    rw [le_div_iff₀ hI0]
    have := (abs_le.mp m1).1
    calc _ = -(I / √ν) := by ring
      _ ≤ _ := this
  have fin : c (-σ) ≤ log I + σ / √ν := by
    refine le_of_forall_pos_le_add fun ε hε => ?_
    have hs : 0 < 2 * ν * ε / σ := by positivity
    set s := 2 * ν * ε / σ with hsd
    have h1 := conc s hs
    have h2 := mul_le_mul_of_nonneg_left (low s hs) hσ.le
    have h3 : s * c (-σ) ≤ s * (log I - σ * (P / I) + σ * s / (2 * ν)) := by
      calc _ ≤ (σ + s) * log I - σ * (log I + s * (P / I) - s ^ 2 / (2 * ν)) := by linarith
        _ = _ := by ring
    have h4 := le_of_mul_le_mul_left h3 hs
    have h5 : σ * s / (2 * ν) = ε := by rw [hsd]; field_simp
    have h6 := mul_le_mul_of_nonneg_left hP hσ.le
    have h7 : σ * -(1 / √ν) = -(σ / √ν) := by ring
    linarith
  rw [cc] at fin
  have hJ := integral_exp_pos (tilted_integrable hc h0 hν (-σ))
  rw [← exp_log hJ, ← exp_log hI0, ← exp_add]
  refine exp_le_exp.mpr ?_
  rw [neg_sq] at fin
  linarith

/-- The same for `f w = exp (p w - ν w ^ 2 / 2)` with its highest point at `w₀`, and a shift by `δ ≥ 0`. -/
theorem gauss_shift_le {p : ℝ → ℝ} (hp : ConcaveOn ℝ univ p) (hc : Continuous p) (hν : 0 < ν) {w₀ : ℝ}
    (h0 : ∀ w, p w - ν / 2 * w ^ 2 ≤ p w₀ - ν / 2 * w₀ ^ 2) {δ : ℝ} (hδ : 0 ≤ δ) :
    ∫ x, exp (p x - ν / 2 * (x + δ) ^ 2) ≤ exp (δ * (√ν - ν * w₀)) * ∫ x, exp (p x - ν / 2 * x ^ 2) := by
  set q : ℝ → ℝ := fun y => p (y + w₀) - ν * w₀ * y - ν / 2 * w₀ ^ 2 with hqd
  have e (y : ℝ) : p (y + w₀) - ν / 2 * (y + w₀) ^ 2 = q y - ν / 2 * y ^ 2 := by simp only [hqd]; ring
  have hqc : ConcaveOn ℝ univ q := by
    refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
    have := hp.2 (mem_univ (x + w₀)) (mem_univ (y + w₀)) ha hb hab
    simp only [smul_eq_mul] at this ⊢
    rw [show a * (x + w₀) + b * (y + w₀) = a * x + b * y + w₀ by linear_combination w₀ * hab] at this
    simp only [hqd]
    have : (ν / 2 * w₀ ^ 2) * (a + b) = ν / 2 * w₀ ^ 2 := by rw [hab, mul_one]
    nlinarith
  have hq0 : ∀ y, q y ≤ q 0 := by
    intro y
    have base : ∀ y, q y - ν / 2 * y ^ 2 ≤ q 0 := by
      intro y
      have := h0 (y + w₀)
      rw [e] at this
      have e0 : q 0 = p w₀ - ν / 2 * w₀ ^ 2 := by simp [hqd]
      linarith
    refine le_of_forall_pos_le_add fun ε hε => ?_
    obtain ⟨t, ht0, ht1, ht⟩ : ∃ t : ℝ, 0 < t ∧ t ≤ 1 ∧ ν / 2 * t * y ^ 2 ≤ ε := by
      refine ⟨min 1 (ε / (ν / 2 * y ^ 2 + 1)), by positivity, min_le_left _ _, ?_⟩
      have h1 : min 1 (ε / (ν / 2 * y ^ 2 + 1)) ≤ ε / (ν / 2 * y ^ 2 + 1) := min_le_right _ _
      have h2 : ε / (ν / 2 * y ^ 2 + 1) * (ν / 2 * y ^ 2) ≤ ε := by
        rw [div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
      have h3 := mul_le_mul_of_nonneg_right h1 (show 0 ≤ ν / 2 * y ^ 2 by positivity)
      linarith
    have k1 := hqc.2 (mem_univ y) (mem_univ 0) ht0.le (show 0 ≤ 1 - t by linarith) (by ring)
    simp only [smul_eq_mul, mul_zero, add_zero] at k1
    have k2 := base (t * y)
    have k3 : t * q y ≤ t * (q 0 + ν / 2 * t * y ^ 2) := by nlinarith
    have := le_of_mul_le_mul_left k3 ht0
    linarith
  have t := tilt_le hqc (by fun_prop) hq0 hν (σ := ν * δ) (by positivity)
  have e1 : ∫ x, exp (p x - ν / 2 * x ^ 2) = ∫ y, exp (q y - ν / 2 * y ^ 2) := by
    rw [← integral_add_right_eq_self _ w₀]; simp only [e]
  have e2 : ∫ x, exp (p x - ν / 2 * (x + δ) ^ 2) =
      exp (-(ν / 2 * δ ^ 2) - ν * δ * w₀) * ∫ y, exp (q y - ν / 2 * y ^ 2 + -(ν * δ) * y) := by
    rw [← integral_add_right_eq_self _ w₀, ← integral_const_mul]
    refine integral_congr_ae (ae_of_all _ fun y => ?_)
    simp only
    rw [← exp_add]; congr 1
    have := e y
    linear_combination this
  rw [e1, e2]
  refine (mul_le_mul_of_nonneg_left t (exp_pos _).le).trans_eq ?_
  rw [← mul_assoc, ← exp_add]
  congr 2
  have hs := sqrt_pos.mpr hν
  have hs2 := sq_sqrt hν.le
  have : ν * δ / √ν = √ν * δ := by
    rw [div_eq_iff hs.ne']; nth_rewrite 1 [← hs2]; ring
  rw [this]; field_simp; ring

#print axioms tilt_le
#print axioms gauss_shift_le

end Surpyval.FrailtyTilt
