import SurpyvalProofs.RecurrentFrailtyCeiling
import SurpyvalProofs.RecurrentFrailtyUnbounded

/-!
# Recurrent events with a frailty: the second and third slopes of what a cluster adds

Lemma 8 of `recurrent_frailty.rst`. `x = u A` is the frailty of a cluster times its integrated intensity,
given its `n` events. The moments of `x` give the slopes in the log of `A` for every law; the gamma has them
in closed form, and for the log-normal they are bounded by integration by parts.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.RecurrentFrailtyCeiling

namespace Surpyval.RecurrentFrailtyMoments

/-! ## The moments, for any law -/

/-- `E x ^ k` for `x = u A` given the `n` events, at `A = exp l`. -/
noncomputable def moment (μ : Measure ℝ) (n k : ℕ) (l : ℝ) : ℝ :=
  exp l ^ k * mass μ (n + k) (exp l) / mass μ n (exp l)

/-- `V`: minus the second slope of `ψ` in the log of the integrated intensity. -/
noncomputable def second (μ : Measure ℝ) (n : ℕ) (l : ℝ) : ℝ :=
  moment μ n 1 l - (moment μ n 2 l - moment μ n 1 l ^ 2)

/-- The slope of `V`. -/
noncomputable def third (μ : Measure ℝ) (n : ℕ) (l : ℝ) : ℝ :=
  moment μ n 1 l - 3 * (moment μ n 2 l - moment μ n 1 l ^ 2) +
    (moment μ n 3 l - 3 * moment μ n 1 l * moment μ n 2 l + 2 * moment μ n 1 l ^ 3)

lemma moment_one (μ : Measure ℝ) (n : ℕ) (l : ℝ) : moment μ n 1 l = pull μ n (exp l) := by
  unfold moment pull; ring

variable {μ : Measure ℝ}

lemma moment_pos (hμ : IsFrailty μ) (n k : ℕ) (l : ℝ) : 0 < moment μ n k l :=
  div_pos (mul_pos (pow_pos (exp_pos _) _) (hμ.mass_pos _ (exp_pos _))) (hμ.mass_pos _ (exp_pos _))

/-- The slope of a moment: `k E x ^ k - Cov(x ^ k, x)`. -/
lemma moment_slope (hμ : IsFrailty μ) (n k : ℕ) (l : ℝ) :
    HasDerivAt (moment μ n k) (k * moment μ n k l - (moment μ n (k + 1) l - moment μ n k l * moment μ n 1 l)) l := by
  have h0 := (hμ.mass_pos n (exp_pos l)).ne'
  have e := Real.hasDerivAt_exp l
  have a := (FrailtyDerivative.mass_hasDerivAt hμ (n + k) (exp_pos l)).comp l e
  have b := (FrailtyDerivative.mass_hasDerivAt hμ n (exp_pos l)).comp l e
  have c := ((e.pow k).mul a).div b h0
  refine c.congr_deriv ?_
  simp only [Function.comp, moment, Pi.mul_apply, Pi.pow_apply]
  rcases k with _ | k
  · field_simp; ring_nf
  · rw [Nat.add_sub_cancel, show n + (k + 1) + 1 = n + (k + 1 + 1) by ring]
    field_simp; ring

/-- `V` is minus the slope of the slope of `ψ`, for every law. -/
lemma pull_slope (hμ : IsFrailty μ) (n : ℕ) (l : ℝ) :
    HasDerivAt (fun l => pull μ n (exp l)) (second μ n l) l := by
  have h := moment_slope hμ n 1 l
  have e : (fun l => pull μ n (exp l)) = moment μ n 1 := by ext l; rw [moment_one]
  rw [e]
  refine h.congr_deriv ?_
  unfold second; push_cast; ring

lemma second_slope (hμ : IsFrailty μ) (n : ℕ) (l : ℝ) : HasDerivAt (second μ n) (third μ n l) l := by
  have h1 := moment_slope hμ n 1 l
  have h2 := moment_slope hμ n 2 l
  refine (h1.sub (h2.sub (h1.pow 2))).congr_deriv ?_
  unfold third; push_cast; ring

/-! ## The gamma -/

/-- **Lemma 8, gamma**, of recurrent_frailty.rst: `0 < V ≤ m`, and the slope of `log V` is between -1 and
1. -/
theorem recurrent_gamma_second {θ : ℝ} (hθ : 0 ≤ θ) (n : ℕ) (l : ℝ) :
    0 < second (gammaLaw θ) n l ∧ second (gammaLaw θ) n l ≤ pull (gammaLaw θ) n (exp l) ∧
      |third (gammaLaw θ) n l| ≤ second (gammaLaw θ) n l := by
  set H := exp l with hH
  have hH0 : 0 < H := exp_pos l
  have h1 : 0 < 1 + θ * H := by positivity
  set N := 1 + n * θ with hN
  have hN0 : 0 < N := by positivity
  set s := H / (1 + θ * H) with hs
  have hs0 : 0 < s := by positivity
  have hs1 : 0 < 1 - θ * s := by
    have : 1 - θ * s = 1 / (1 + θ * H) := by rw [hs]; field_simp; ring
    rw [this]; positivity
  have hpr : ∀ D : ℕ, 0 < ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ) := fun D =>
    Finset.prod_pos fun k _ => by positivity
  have ratio : ∀ D : ℕ, mass (gammaLaw θ) (D + 1) H = (1 + D * θ) / (1 + θ * H) * mass (gammaLaw θ) D H :=
    fun D => by
      rw [FrailtyGamma.mass_gamma_form hθ _ hH0.le, FrailtyGamma.mass_gamma_form hθ _ hH0.le,
        Finset.prod_range_succ, pow_succ]
      have := (hpr D).ne'
      field_simp
      exact Finset.prod_congr rfl fun k _ => by ring
  have hm := ((gammaLaw_isFrailty hθ).mass_pos n hH0).ne'
  have m1 : moment (gammaLaw θ) n 1 l = N * s := by
    unfold moment; rw [← hH, ratio, hs, hN]; field_simp
  have m2 : moment (gammaLaw θ) n 2 l = N * (N + θ) * s ^ 2 := by
    unfold moment; rw [← hH, show n + 2 = n + 1 + 1 by ring, ratio, ratio, hs, hN]; push_cast; field_simp; ring
  have m3 : moment (gammaLaw θ) n 3 l = N * (N + θ) * (N + 2 * θ) * s ^ 3 := by
    unfold moment
    rw [← hH, show n + 3 = n + 1 + 1 + 1 by ring, ratio, ratio, ratio, hs, hN]; push_cast; field_simp; ring
  have v : second (gammaLaw θ) n l = N * s * (1 - θ * s) := by unfold second; rw [m1, m2]; ring
  have t : third (gammaLaw θ) n l = N * s * (1 - θ * s) * (1 - 2 * (θ * s)) := by
    unfold third; rw [m1, m2, m3]; ring
  have hv : 0 < N * s * (1 - θ * s) := by positivity
  have hts : 0 ≤ θ * s := by positivity
  refine ⟨by rw [v]; exact hv, ?_, ?_⟩
  · have h2 := moment_one (gammaLaw θ) n l
    rw [← hH] at h2
    rw [v, ← h2, m1]; nlinarith [mul_pos hN0 hs0]
  · rw [t, v, abs_mul, abs_of_pos hv]
    exact mul_le_of_le_one_right hv.le (abs_le.2 ⟨by linarith, by linarith⟩)

/-! ## The log-normal -/

lemma moment_two_ge {μ : Measure ℝ} (hμ : IsFrailty μ) (n : ℕ) (l : ℝ) : moment μ n 1 l ^ 2 ≤ moment μ n 2 l := by
  set H := exp l with hH
  have hH0 : 0 < H := exp_pos l
  have h0 := hμ.mass_pos n hH0
  set r := mass μ (n + 1) H / mass μ n H with hr
  have i0 := hμ.integrable n hH0
  have i1 := hμ.integrable (n + 1) hH0
  have i2 := hμ.integrable (n + 2) hH0
  have h1 : 0 ≤ ∫ u, (u ^ (n + 2) * exp (-(u * H)) - 2 * r * (u ^ (n + 1) * exp (-(u * H))) +
      r ^ 2 * (u ^ n * exp (-(u * H)))) ∂μ := by
    refine integral_nonneg_of_ae ?_
    filter_upwards [hμ.pos] with u hu
    have : u ^ (n + 2) * exp (-(u * H)) - 2 * r * (u ^ (n + 1) * exp (-(u * H))) + r ^ 2 * (u ^ n * exp (-(u * H))) =
        u ^ n * exp (-(u * H)) * (u - r) ^ 2 := by ring
    show 0 ≤ _
    rw [this]; positivity
  have j1 : Integrable (fun u => u ^ (n + 2) * exp (-(u * H)) - 2 * r * (u ^ (n + 1) * exp (-(u * H)))) μ :=
    i2.sub (i1.const_mul _)
  rw [integral_add j1 (i0.const_mul _), integral_sub i2 (i1.const_mul _), integral_const_mul,
    integral_const_mul] at h1
  have h2 : 0 ≤ mass μ (n + 2) H - 2 * r * mass μ (n + 1) H + r ^ 2 * mass μ n H := h1
  have h3 : mass μ (n + 1) H = r * mass μ n H := by rw [hr]; field_simp
  rw [h3] at h2
  have h4 : r ^ 2 ≤ mass μ (n + 2) H / mass μ n H := by rw [le_div_iff₀ h0]; linarith
  have h5 := mul_le_mul_of_nonneg_left h4 (sq_nonneg H)
  have e1 : moment μ n 1 l ^ 2 = H ^ 2 * r ^ 2 := by unfold moment; rw [← hH, hr]; ring
  have e2 : moment μ n 2 l = H ^ 2 * (mass μ (n + 2) H / mass μ n H) := by unfold moment; rw [← hH]; ring
  rw [e1, e2]; exact h5

section lognormal

variable {θ : ℝ}

/-- `exp (n w - exp (w + l) - w ^ 2 / 2 θ)`: the density of the log of the frailty given the data, but for a
constant. -/
noncomputable def post (n : ℕ) (l θ w : ℝ) : ℝ := exp (n * w - exp (w + l) - 1 / θ * (w ^ 2 / 2))

lemma post_pos (n : ℕ) (l θ w : ℝ) : 0 < post n l θ w := exp_pos _

lemma gauss_integrable (hθ : 0 < θ) (s : ℝ) : Integrable fun w : ℝ => exp (s * w) * exp (-(1 / θ * (w ^ 2 / 2))) := by
  have h := FrailtyCeiling.lognormal_mixes.integrable (1 / θ) (by positivity) (fun u => u ^ s)
    (FrailtyLognormal.integrable_exp_gauss _ s)
  refine h.congr (ae_of_all _ fun w => ?_)
  show exp w ^ s * exp 0 * _ = _
  rw [exp_zero, mul_one, ← exp_mul, mul_comm w s]

lemma post_integrable (hθ : 0 < θ) (n : ℕ) (l s : ℝ) :
    Integrable (fun w => exp (s * w) * post n l θ w) ∧ Integrable fun w => w * (exp (s * w) * post n l θ w) := by
  have hle : ∀ (t w : ℝ), exp (t * w) * post n l θ w ≤ exp ((n + t) * w) * exp (-(1 / θ * (w ^ 2 / 2))) := fun t w => by
    rw [post, ← exp_add, ← exp_add]
    exact exp_le_exp.2 (by linarith [exp_pos (w + l)])
  have hi : ∀ t, Integrable fun w => exp (t * w) * post n l θ w := fun t => by
    refine (gauss_integrable hθ (n + t)).mono' (Continuous.aestronglyMeasurable (by unfold post; fun_prop))
      (ae_of_all _ fun w => ?_)
    rw [norm_of_nonneg (mul_nonneg (exp_pos _).le (post_pos _ _ _ _).le)]; exact hle t w
  refine ⟨hi s, ((hi (s + 1)).add (hi (s - 1))).mono' (Continuous.aestronglyMeasurable (by unfold post; fun_prop))
    (ae_of_all _ fun w => ?_)⟩
  have h1 : |w| ≤ exp w + exp (-w) := by
    rcases le_total 0 w with h | h
    · rw [abs_of_nonneg h]; linarith [add_one_le_exp w, exp_pos (-w)]
    · rw [abs_of_nonpos h]; linarith [add_one_le_exp (-w), exp_pos w]
  have h2 : 0 ≤ exp (s * w) * post n l θ w := mul_nonneg (exp_pos _).le (post_pos _ _ _ _).le
  rw [norm_mul, norm_of_nonneg h2, norm_eq_abs]
  refine (mul_le_mul_of_nonneg_right h1 h2).trans (le_of_eq ?_)
  show _ = exp ((s + 1) * w) * post n l θ w + exp ((s - 1) * w) * post n l θ w
  rw [show (s + 1) * w = w + s * w by ring, show (s - 1) * w = -w + s * w by ring, exp_add, exp_add]; ring

/-- The moments without their constant: `∫ x ^ k` with `x = exp (w + l)`. -/
noncomputable def raw (n : ℕ) (l θ : ℝ) (k : ℕ) : ℝ := ∫ w, exp (w + l) ^ k * post n l θ w

lemma raw_integrable (hθ : 0 < θ) (n : ℕ) (l : ℝ) (k : ℕ) :
    Integrable (fun w => exp (w + l) ^ k * post n l θ w) ∧
      Integrable fun w => w * (exp (w + l) ^ k * post n l θ w) := by
  obtain ⟨h1, h2⟩ := post_integrable hθ n l k
  have e : ∀ w, exp (w + l) ^ k * post n l θ w = exp (k * l) * (exp (k * w) * post n l θ w) := fun w => by
    rw [← exp_natCast_mul, ← mul_assoc, ← exp_add]; ring_nf
  constructor
  · simp only [e]; exact h1.const_mul _
  · simp only [e]
    refine (h2.const_mul (exp (k * l))).congr (ae_of_all _ fun w => ?_)
    show exp (k * l) * (w * _) = w * (exp (k * l) * _)
    ring

lemma raw_pos (hθ : 0 < θ) (n : ℕ) (l : ℝ) (k : ℕ) : 0 < raw n l θ k := by
  refine (integral_pos_iff_support_of_nonneg (fun w => mul_nonneg (pow_nonneg (exp_pos _).le _) (post_pos _ _ _ _).le)
    (raw_integrable hθ n l k).1).2 ?_
  have : Function.support (fun w => exp (w + l) ^ k * post n l θ w) = univ := by
    ext w; simp [(post_pos n l θ w).ne']
  rw [this]; simp

lemma moment_raw (hθ : 0 < θ) (n : ℕ) (l : ℝ) (k : ℕ) :
    moment (lognormalLaw θ) n k l = raw n l θ k / raw n l θ 0 := by
  have h : ∀ j : ℕ, mass (lognormalLaw θ) (n + j) (exp l) =
      exp (1 / 2 * log (1 / θ) - 1 / 2 * log (2 * π)) * (exp (-(j * l)) * raw n l θ j) := fun j => by
    have h1 := FrailtyCeiling.lognormal_mixes.mean (1 / θ) (by positivity) fun u => u ^ (n + j) * exp (-(u * exp l))
    rw [one_div_one_div] at h1
    rw [mass, h1, raw, ← integral_const_mul]
    congr 1
    refine integral_congr_ae (ae_of_all _ fun w => ?_)
    simp only [post, exp_zero, mul_one]
    simp only [← exp_natCast_mul, ← exp_add]
    rw [exp_add w l]
    push_cast; ring_nf
  have h0 := h 0
  simp only [Nat.cast_zero, zero_mul, neg_zero, exp_zero, one_mul, add_zero] at h0
  unfold moment
  have hr := (raw_pos hθ n l 0).ne'
  have he : exp l ^ k * exp (-(k * l)) = 1 := by rw [← exp_natCast_mul, ← exp_add]; simp
  rw [h k, h0, mul_left_comm, ← mul_assoc (exp l ^ k), he, one_mul,
    mul_div_mul_left _ _ (exp_pos _).ne']

/-- Integration by parts: `(k + n) E x ^ k - E x ^ (k + 1) - E [w x ^ k] / θ = 0`. -/
lemma by_parts (hθ : 0 < θ) (n : ℕ) (l : ℝ) (k : ℕ) :
    (k + n) * raw n l θ k - raw n l θ (k + 1) - 1 / θ * ∫ w, w * (exp (w + l) ^ k * post n l θ w) = 0 := by
  obtain ⟨i1, i2⟩ := raw_integrable hθ n l k
  obtain ⟨i3, -⟩ := raw_integrable hθ n l (k + 1)
  have hG : ∀ w, exp (w + l) ^ k * post n l θ w =
      exp (k * (w + l) + (n * w - exp (w + l) - 1 / θ * (w ^ 2 / 2))) := fun w => by
    rw [post, ← exp_natCast_mul, ← exp_add]
  have hd : ∀ w, HasDerivAt (fun w => exp (w + l) ^ k * post n l θ w)
      ((k + n) * (exp (w + l) ^ k * post n l θ w) - exp (w + l) ^ (k + 1) * post n l θ w -
        1 / θ * (w * (exp (w + l) ^ k * post n l θ w))) w := fun w => by
    have h1 : HasDerivAt (fun w : ℝ => w + l) 1 w := (hasDerivAt_id' w).add_const l
    have h3 : HasDerivAt (fun w : ℝ => w ^ 2 / 2) w w := by
      have := (hasDerivAt_pow 2 w).div_const 2
      refine this.congr_deriv ?_
      push_cast; ring
    have hu : HasDerivAt (fun w : ℝ => k * (w + l) + (n * w - exp (w + l) - 1 / θ * (w ^ 2 / 2)))
        (k * 1 + (n * 1 - exp (w + l) * 1 - 1 / θ * w)) w :=
      (h1.const_mul (k : ℝ)).add ((((hasDerivAt_id' w).const_mul (n : ℝ)).sub h1.exp).sub (h3.const_mul (1 / θ)))
    have e3 : exp (w + l) ^ (k + 1) * post n l θ w = exp (w + l) * (exp (w + l) ^ k * post n l θ w) := by
      rw [pow_succ]; ring
    have e4 : (k + n) * (exp (w + l) ^ k * post n l θ w) - exp (w + l) ^ (k + 1) * post n l θ w -
        1 / θ * (w * (exp (w + l) ^ k * post n l θ w)) =
        exp (k * (w + l) + (n * w - exp (w + l) - 1 / θ * (w ^ 2 / 2))) *
          (k * 1 + (n * 1 - exp (w + l) * 1 - 1 / θ * w)) := by
      rw [e3, hG w]; ring
    rw [e4, funext hG]
    exact hu.exp
  have j1 : Integrable fun w => (k + n) * (exp (w + l) ^ k * post n l θ w) - exp (w + l) ^ (k + 1) * post n l θ w :=
    (i1.const_mul _).sub i3
  have j2 : Integrable fun w => (k + n) * (exp (w + l) ^ k * post n l θ w) - exp (w + l) ^ (k + 1) * post n l θ w -
      1 / θ * (w * (exp (w + l) ^ k * post n l θ w)) := j1.sub (i2.const_mul _)
  have h := integral_eq_zero_of_hasDerivAt_of_integrable hd j2 i1
  rw [integral_sub j1 (i2.const_mul _), integral_sub (i1.const_mul _) i3, integral_const_mul,
    integral_const_mul] at h
  exact h

/-- Every moment of `x` rises with the integrated intensity: `k E x ^ k > Cov(x ^ k, x)`. -/
lemma lognormal_moment_rises (hθ : 0 < θ) (n : ℕ) (l : ℝ) {k : ℕ} (hk : 0 < k) :
    0 < k * moment (lognormalLaw θ) n k l -
      (moment (lognormalLaw θ) n (k + 1) l - moment (lognormalLaw θ) n k l * moment (lognormalLaw θ) n 1 l) := by
  have p0 := raw_pos hθ n l 0
  have pk := raw_pos hθ n l k
  set c := raw n l θ k / raw n l θ 0 with hc
  have hc0 : 0 < c := div_pos pk p0
  have hk0 : (0 : ℝ) < k := by exact_mod_cast hk
  -- where `x ^ k` is at its mean
  set w₀ := log c / k - l with hw₀
  have hx₀ : exp (w₀ + l) ^ k = c := by
    rw [← exp_natCast_mul, hw₀, sub_add_cancel, mul_div_cancel₀ _ hk0.ne', exp_log hc0]
  obtain ⟨i1, i2⟩ := raw_integrable hθ n l k
  obtain ⟨j1, j2⟩ := raw_integrable hθ n l 0
  set f := fun w => (exp (w + l) ^ k - c) * (w - w₀) * post n l θ w with hf
  have ef : f = fun w => (w * (exp (w + l) ^ k * post n l θ w) - w₀ * (exp (w + l) ^ k * post n l θ w)) -
      (c * (w * (exp (w + l) ^ 0 * post n l θ w)) - c * w₀ * (exp (w + l) ^ 0 * post n l θ w)) := by
    ext w; simp only [hf, pow_zero, one_mul]; ring
  have hfi : Integrable f := by
    rw [ef]; exact (i2.sub (i1.const_mul _)).sub ((j2.const_mul _).sub (j1.const_mul _))
  have hsign : ∀ w, w ≠ w₀ → 0 < f w := fun w hw => by
    refine mul_pos ?_ (post_pos _ _ _ _)
    rcases lt_or_gt_of_ne hw with h | h
    · have : exp (w + l) ^ k < c := by
        rw [← hx₀]; exact pow_lt_pow_left₀ (exp_lt_exp.2 (by linarith)) (exp_pos _).le hk.ne'
      exact mul_pos_of_neg_of_neg (by linarith) (by linarith)
    · have : c < exp (w + l) ^ k := by
        rw [← hx₀]; exact pow_lt_pow_left₀ (exp_lt_exp.2 (by linarith)) (exp_pos _).le hk.ne'
      exact mul_pos (by linarith) (by linarith)
  have hfpos : 0 < ∫ w, f w := by
    refine (integral_pos_iff_support_of_nonneg (fun w => ?_) hfi).2 ?_
    · by_cases h : w = w₀
      · simp [hf, h]
      · exact (hsign w h).le
    · refine lt_of_lt_of_le (b := volume (univ \ {w₀})) ?_ (measure_mono fun w hw => ?_)
      · rw [measure_sdiff_null (by simp)]; simp
      · exact (hsign w (by simpa using hw.2)).ne'
  have a1 : Integrable fun w => w * (exp (w + l) ^ k * post n l θ w) - w₀ * (exp (w + l) ^ k * post n l θ w) :=
    i2.sub (i1.const_mul _)
  have a2 : Integrable fun w => c * (w * (exp (w + l) ^ 0 * post n l θ w)) - c * w₀ * (exp (w + l) ^ 0 * post n l θ w) :=
    (j2.const_mul _).sub (j1.const_mul _)
  have hI : ∫ w, f w = ((∫ w, w * (exp (w + l) ^ k * post n l θ w)) - w₀ * raw n l θ k) -
      (c * (∫ w, w * (exp (w + l) ^ 0 * post n l θ w)) - c * w₀ * raw n l θ 0) := by
    simp only [ef]
    rw [integral_sub a1 a2, integral_sub i2 (i1.const_mul _), integral_sub (j2.const_mul _) (j1.const_mul _),
      integral_const_mul, integral_const_mul, integral_const_mul]
    rfl
  rw [hI] at hfpos
  have b1 := by_parts hθ n l k
  have b2 := by_parts hθ n l 0
  set Wk := ∫ w, w * (exp (w + l) ^ k * post n l θ w)
  set W0 := ∫ w, w * (exp (w + l) ^ 0 * post n l θ w)
  have hck : raw n l θ k = c * raw n l θ 0 := by rw [hc]; field_simp
  have h1 : 0 < Wk - c * W0 := by rw [hck] at hfpos; linarith
  have h2 : 0 < 1 / θ * Wk - c * (1 / θ * W0) := by
    have := mul_pos (show 0 < 1 / θ by positivity) h1; linarith
  rw [moment_raw hθ, moment_raw hθ, moment_raw hθ, ← hc]
  simp only [Nat.cast_zero, zero_add] at b2
  have h3 : 0 < (k + n) * raw n l θ k - raw n l θ (k + 1) - c * (n * raw n l θ 0 - raw n l θ 1) := by
    rw [show n * raw n l θ 0 - raw n l θ 1 = 1 / θ * W0 by linarith]; linarith
  have h4 : k * c - (raw n l θ (k + 1) / raw n l θ 0 - c * (raw n l θ 1 / raw n l θ 0)) =
      ((k + n) * raw n l θ k - raw n l θ (k + 1) - c * (n * raw n l θ 0 - raw n l θ 1)) / raw n l θ 0 := by
    rw [hck]; field_simp; ring
  rw [h4]; exact div_pos h3 p0

/-- **Lemma 8, log-normal**, of recurrent_frailty.rst: `0 < V ≤ m`, and the slope of `V` is at most
`4 m + (2 + m) (m + m ^ 2) + 3 m (m + m ^ 2) + 2 m ^ 3` either way. -/
theorem recurrent_lognormal_second (hθ : 0 ≤ θ) (n : ℕ) (l : ℝ) :
    let m := pull (lognormalLaw θ) n (exp l)
    0 < second (lognormalLaw θ) n l ∧ second (lognormalLaw θ) n l ≤ m ∧
      |third (lognormalLaw θ) n l| ≤ 4 * m + (2 + m) * (m + m ^ 2) + 3 * m * (m + m ^ 2) + 2 * m ^ 3 := by
  intro m
  rcases hθ.eq_or_lt with rfl | hθ
  · obtain ⟨h1, h2, h3⟩ := recurrent_gamma_second le_rfl n l
    rw [gammaLaw_zero] at h1 h2 h3
    simp only [m, lognormalLaw_zero]
    set q := pull (Measure.dirac 1) n (exp l)
    have hq : 0 < q := h1.trans_le h2
    exact ⟨h1, h2, h3.trans (h2.trans (by nlinarith [pow_pos hq 2, pow_pos hq 3]))⟩
  · have hμ := lognormalLaw_isFrailty θ
    have hm : moment (lognormalLaw θ) n 1 l = m := moment_one _ n l
    have h1 := lognormal_moment_rises hθ n l one_pos
    have h2 := lognormal_moment_rises hθ n l two_pos
    have h3 := moment_two_ge hμ n l
    have hm0 := moment_pos hμ n 1 l
    have h30 := moment_pos hμ n 3 l
    norm_num at h1 h2
    unfold second third
    rw [hm] at h1 h2 h3 hm0 ⊢
    set m2 := moment (lognormalLaw θ) n 2 l
    set m3 := moment (lognormalLaw θ) n 3 l
    have k1 : m2 ≤ m + m ^ 2 := by nlinarith
    have k2 : m3 ≤ (2 + m) * (m + m ^ 2) := by
      have := mul_le_mul_of_nonneg_left k1 (show 0 ≤ 2 + m by linarith)
      nlinarith
    have k3 : m * m2 ≤ m * (m + m ^ 2) := mul_le_mul_of_nonneg_left k1 hm0.le
    have k4 : 0 ≤ m * m2 := mul_nonneg hm0.le (by nlinarith [sq_nonneg m])
    have k5 := pow_pos hm0 3
    refine ⟨by nlinarith, by linarith, abs_le.2 ⟨by nlinarith, by nlinarith⟩⟩

end lognormal

end Surpyval.RecurrentFrailtyMoments

#print axioms Surpyval.RecurrentFrailtyMoments.recurrent_gamma_second
#print axioms Surpyval.RecurrentFrailtyMoments.recurrent_lognormal_second
