import SurpyvalProofs.RecurrentFrailtyCeiling
import SurpyvalProofs.RecurrentFrailtyUnbounded

/-!
# Recurrent events with a frailty: the function `J`

Lemma 3 of `recurrent_frailty.rst` for any law, and Lemma 6: `J` of the gamma frailty in closed form,
its slope in the variance, and which way the parts of the slope go.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyGamma
open Surpyval.RecurrentFrailtyCeiling Surpyval.RecurrentFrailtyUnbounded

namespace Surpyval.RecurrentFrailtyJ

/-! ## Lemma 3 -/

lemma rpow_exp_le {m x : ℝ} (hm : 0 ≤ m) (hx : 0 < x) : m * log x - x ≤ m * log m - m := by
  rcases hm.eq_or_lt with rfl | hm
  · simp [hx.le]
  · have h := log_le_sub_one_of_pos (div_pos hx hm)
    rw [log_div hx.ne' hm.ne'] at h
    have := mul_le_mul_of_nonneg_left h hm.le
    have e : m * (x / m - 1) = x - m := by field_simp
    linarith

/-- **Lemma 3** of recurrent_frailty.rst. For every law of the frailty with a mean of `u ^ (n - m)`,
`ψ(n, exp l) + m l` is at most `m log m - m + log E[u ^ (n - m)]`. -/
theorem recurrent_J_bound {μ : Measure ℝ} (hμ : IsFrailty μ) (n : ℕ) {m : ℝ} (hm : 0 ≤ m)
    (hi : Integrable (fun u => u ^ ((n : ℝ) - m)) μ) (l : ℝ) :
    psi μ n (exp l) + m * l ≤ m * log m - m + log (∫ u, u ^ ((n : ℝ) - m) ∂μ) := by
  have hpos : 0 < ∫ u, u ^ ((n : ℝ) - m) ∂μ := hμ.integral_pos hi fun u hu => rpow_pos_of_pos hu _
  have key : mass μ n (exp l) ≤ exp (m * log m - m - m * l) * ∫ u, u ^ ((n : ℝ) - m) ∂μ := by
    rw [mass, ← integral_const_mul]
    refine integral_mono_ae (hμ.integrable n (exp_pos l)) (hi.const_mul _) ?_
    filter_upwards [hμ.pos] with u hu
    have h := rpow_exp_le hm (show 0 < u * exp l by positivity)
    rw [log_mul hu.ne' (exp_pos l).ne', log_exp] at h
    have h1 : u ^ n = exp (n * log u) := by rw [← log_pow, exp_log (by positivity)]
    show u ^ n * exp (-(u * exp l)) ≤ exp (m * log m - m - m * l) * u ^ ((n : ℝ) - m)
    rw [rpow_def_of_pos hu, h1, ← exp_add, ← exp_add, exp_le_exp]
    nlinarith
  have := log_le_log (hμ.mass_pos n (exp_pos l)) key
  rw [log_mul (exp_pos _).ne' hpos.ne', log_exp] at this
  rw [psi]
  linarith

/-! ## Lemma 6: the closed form -/

/-- `(c + 1 / θ) log (1 + c θ)`, and its limit `c` at `θ = 0`. -/
noncomputable def tail (c θ : ℝ) : ℝ := c * log (1 + c * θ) + c * logRatio (c * θ)

lemma tail_eq (c : ℝ) {θ : ℝ} (hθ : θ ≠ 0) : tail c θ = (c + 1 / θ) * log (1 + c * θ) := by
  have h := logRatio_mul (c * θ)
  unfold tail
  rw [← h]; field_simp

/-- `J(n, m, θ)` for the gamma frailty, for `θ ≥ 0` with `1 + (n - m) θ > 0`. -/
noncomputable def gammaJ (n : ℕ) (m θ : ℝ) : ℝ :=
  ∑ k ∈ Finset.range n, log (1 + k * θ) + m * log m - tail n θ + tail (n - m) θ

/-- `gammaJ` is the page's formula. -/
lemma gammaJ_eq (n : ℕ) (m : ℝ) {θ : ℝ} (hθ : θ ≠ 0) : gammaJ n m θ =
    ∑ k ∈ Finset.range n, log (1 + k * θ) + m * log m - (n + 1 / θ) * log (1 + n * θ) +
      ((n - m) + 1 / θ) * log (1 + (n - m) * θ) := by
  rw [gammaJ, tail_eq _ hθ, tail_eq _ hθ]

lemma gammaJ_zero (n : ℕ) (m : ℝ) : gammaJ n m 0 = m * log m - m := by
  simp [gammaJ, tail, logRatio_zero]

/-- Gibbs' inequality for two chances. -/
lemma gibbs {m c p : ℝ} (hm : 0 < m) (hc : 0 < c) (hp : 0 < p) (hp1 : p < 1) :
    m * log p + c * log (1 - p) ≤ m * log (m / (m + c)) + c * log (c / (m + c)) := by
  have hs : 0 < m + c := by positivity
  have h1' := sub_pos.2 hp1
  have h1 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (show 0 < p / (m / (m + c)) by positivity)) hm.le
  have h2 := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (show 0 < (1 - p) / (c / (m + c)) by positivity)) hc.le
  rw [log_div hp.ne' (by positivity)] at h1
  rw [log_div h1'.ne' (by positivity)] at h2
  have e : m * (p / (m / (m + c)) - 1) + c * ((1 - p) / (c / (m + c)) - 1) = 0 := by field_simp; ring
  linarith

/-- **Lemma 6, `J`**, of recurrent_frailty.rst. For the gamma frailty the supremum of
`ψ(n, exp l, θ) + m l` over `l` is `gammaJ n m θ`, wherever `1 + (n - m) θ > 0`. -/
theorem recurrent_gamma_J (n : ℕ) {m θ : ℝ} (hm : 0 ≤ m) (hθ : 0 ≤ θ) (hd : 0 < 1 + (n - m) * θ) :
    IsJ gammaLaw n m θ (gammaJ n m θ) := by
  rcases hθ.eq_or_lt with rfl | hθ
  · -- no frailty
    have hpsi : ∀ l, psi (gammaLaw 0) n (exp l) = -exp l := fun l => by
      rw [gammaLaw_zero, psi, mass_dirac, log_exp]
    rw [gammaJ_zero]
    constructor
    · rintro _ ⟨l, rfl⟩
      have := rpow_exp_le hm (exp_pos l)
      rw [log_exp] at this
      simp only [hpsi]; linarith
    · intro B hB
      rcases hm.eq_or_lt with rfl | hm
      · have ht : Tendsto (fun l => psi (gammaLaw 0) n (exp l) + 0 * l) atBot (𝓝 (0 * log 0 - 0)) := by
          simp only [hpsi, zero_mul, add_zero, sub_zero]
          simpa using tendsto_exp_atBot.neg
        exact le_of_tendsto' ht fun l => hB ⟨l, rfl⟩
      · have h : psi (gammaLaw 0) n (exp (log m)) + m * log m ≤ B := hB ⟨log m, rfl⟩
        rw [hpsi, exp_log hm] at h
        linarith
  · have hn : 0 < 1 + n * θ := by positivity
    set c := n - m + 1 / θ with hc
    have hc0 : 0 < c := by
      have : c = (1 + (n - m) * θ) / θ := by rw [hc]; field_simp; ring
      rw [this]; positivity
    have hpsi : ∀ l, psi (gammaLaw θ) n (exp l) + m * l =
        ∑ k ∈ Finset.range n, log (1 + k * θ) - m * log θ +
          (m * log (θ * exp l / (1 + θ * exp l)) + c * log (1 - θ * exp l / (1 + θ * exp l))) := fun l => by
      have h1 : 0 < 1 + θ * exp l := by positivity
      have h2 : 1 - θ * exp l / (1 + θ * exp l) = (1 + θ * exp l)⁻¹ := by field_simp; ring
      rw [recurrent_gamma_adds hθ n (exp_pos l).le, h2, log_div (by positivity) h1.ne', log_inv,
        log_mul hθ.ne' (exp_pos l).ne', log_exp, hc]
      ring
    have hmc : m + c = (1 + n * θ) / θ := by rw [hc]; field_simp; ring
    have hcd : c = (1 + (n - m) * θ) / θ := by rw [hc]; field_simp; ring
    rcases hm.eq_or_lt with rfl | hm
    · have hJ : gammaJ n 0 θ = ∑ k ∈ Finset.range n, log (1 + k * θ) := by
        rw [gammaJ_eq n 0 hθ.ne']; simp
      rw [hJ]
      constructor
      · rintro _ ⟨l, rfl⟩
        have h1 : 0 < 1 + θ * exp l := by positivity
        have h2 : 1 - θ * exp l / (1 + θ * exp l) = (1 + θ * exp l)⁻¹ := by field_simp; ring
        have h3 : 0 ≤ log (1 + θ * exp l) := log_nonneg (by have := exp_pos l; nlinarith)
        show psi (gammaLaw θ) n (exp l) + 0 * l ≤ _
        rw [hpsi, h2, log_inv]
        nlinarith
      · intro B hB
        have ht : Tendsto (fun l => ∑ k ∈ Finset.range n, log (1 + k * θ) +
            c * log (1 - θ * exp l / (1 + θ * exp l))) atBot
            (𝓝 (∑ k ∈ Finset.range n, log (1 + k * θ) + c * log (1 - θ * 0 / (1 + θ * 0)))) := by
          have h1 : Tendsto (fun l => θ * exp l) atBot (𝓝 (θ * 0)) := tendsto_exp_atBot.const_mul θ
          exact ((((h1.div (h1.const_add 1) (by simp)).const_sub 1).log (by simp)).const_mul c).const_add _
        have := le_of_tendsto' ht fun l => by
          have h : psi (gammaLaw θ) n (exp l) + 0 * l ≤ B := hB ⟨l, rfl⟩
          rw [hpsi, zero_mul, sub_zero, zero_mul, zero_add] at h
          exact h
        simpa using this
    · have hJ : gammaJ n m θ = ∑ k ∈ Finset.range n, log (1 + k * θ) - m * log θ +
          (m * log (m / (m + c)) + c * log (c / (m + c))) := by
        rw [gammaJ_eq n m hθ.ne', log_div hm.ne' (by positivity), log_div hc0.ne' (by positivity), hmc,
          log_div hn.ne' hθ.ne']
        conv_rhs => rw [show log c = log (1 + (n - m) * θ) - log θ by rw [hcd, log_div hd.ne' hθ.ne']]
        rw [hc]; ring
      constructor
      · rintro _ ⟨l, rfl⟩
        have h1 : 0 < 1 + θ * exp l := by positivity
        have := gibbs hm hc0 (show 0 < θ * exp l / (1 + θ * exp l) by positivity)
          ((div_lt_one h1).2 (by linarith))
        simp only [hpsi, hJ]; linarith
      · intro B hB
        have h1 := hB ⟨log (m / (c * θ)), rfl⟩
        have h2 : θ * exp (log (m / (c * θ))) / (1 + θ * exp (log (m / (c * θ)))) = m / (m + c) := by
          rw [exp_log (by positivity)]; field_simp; ring
        have h3 : 1 - m / (m + c) = c / (m + c) := by field_simp; ring
        simp only [hpsi, h2, h3] at h1
        rw [hJ]; exact h1

/-! ## Lemma 6: the slope in the variance -/

/-- The page's `f(x) = (x - log (1 + x)) / x ^ 2`, by its integral, which holds at 0 too. -/
noncomputable def bow (x : ℝ) : ℝ := ∫ t in (0 : ℝ)..1, t / (1 + t * x)

lemma bow_den {x t : ℝ} (hx : -1 < x) (ht : t ∈ Icc (0 : ℝ) 1) : 0 < 1 + t * x := by
  rcases le_or_gt 0 x with h | h
  · have := mul_nonneg ht.1 h; linarith
  · nlinarith [ht.1, ht.2]

lemma bow_continuousOn {x : ℝ} (hx : -1 < x) : ContinuousOn (fun t => t / (1 + t * x)) (Icc 0 1) :=
  ContinuousOn.div continuousOn_id
    (Continuous.continuousOn (show Continuous fun t : ℝ => 1 + t * x by fun_prop)) fun _ ht => (bow_den hx ht).ne'

lemma bow_integrable {x : ℝ} (hx : -1 < x) :
    IntervalIntegrable (fun t => t / (1 + t * x)) volume 0 1 :=
  ContinuousOn.intervalIntegrable (by rw [uIcc_of_le zero_le_one]; exact bow_continuousOn hx)

lemma bow_zero : bow 0 = 1 / 2 := by simp [bow]

/-- `x ^ 2 f(x) = x - log (1 + x)`. -/
lemma sq_bow {x : ℝ} (hx : -1 < x) : x ^ 2 * bow x = x - log (1 + x) := by
  have h : ∫ t in (0 : ℝ)..1, x ^ 2 * (t / (1 + t * x)) =
      (1 * x - log (1 + 1 * x)) - (0 * x - log (1 + 0 * x)) := by
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun t => t * x - log (1 + t * x)) (fun t ht => ?_) ((bow_integrable hx).const_mul _)
    rw [uIcc_of_le zero_le_one] at ht
    have hd := bow_den hx ht
    have h1 : HasDerivAt (fun t => t * x) x t := by simpa using (hasDerivAt_id' t).mul_const x
    have h2 := h1.sub ((h1.const_add 1).log hd.ne')
    have e : x ^ 2 * (t / (1 + t * x)) = x - x / (1 + t * x) := by
      rw [eq_sub_iff_add_eq, mul_div_assoc', ← add_div, div_eq_iff hd.ne']; ring
    rw [e]; exact h2
  rw [intervalIntegral.integral_const_mul] at h
  simpa [bow] using h

lemma bow_pos {x : ℝ} (hx : -1 < x) : 0 < bow x := by
  refine intervalIntegral.intervalIntegral_pos_of_pos_on (bow_integrable hx) (fun t ht => ?_) one_pos
  exact div_pos ht.1 (bow_den hx ⟨ht.1.le, ht.2.le⟩)

lemma bow_anti : AntitoneOn bow (Ioi (-1)) := by
  intro x hx y hy hxy
  refine intervalIntegral.integral_mono_on zero_le_one (bow_integrable hy) (bow_integrable hx) fun t ht => ?_
  have h1 := bow_den hx ht
  have h2 := mul_le_mul_of_nonneg_left hxy ht.1
  exact div_le_div_of_nonneg_left ht.1 h1 (by linarith)

/-- The slope of `J` in the variance, for the gamma frailty: the page's formula. -/
noncomputable def gammaJ' (n : ℕ) (m θ : ℝ) : ℝ :=
  (n - m) ^ 2 * bow ((n - m) * θ) - ∑ k ∈ Finset.range n, bow (θ / (1 + k * θ)) / (1 + k * θ) ^ 2

lemma tail_deriv (c : ℝ) {θ : ℝ} (hθ : 0 < θ) (hd : 0 < 1 + c * θ) :
    HasDerivAt (tail c) (c ^ 2 * bow (c * θ)) θ := by
  have h1 : HasDerivAt (fun θ => c * θ) c θ := by simpa using (hasDerivAt_id' θ).const_mul c
  have h2 := (((hasDerivAt_inv hθ.ne').const_add c).mul ((h1.const_add 1).log hd.ne'))
  have e : c ^ 2 * bow (c * θ) = -(θ ^ 2)⁻¹ * log (1 + c * θ) + (c + θ⁻¹) * (c / (1 + c * θ)) := by
    have h3 := sq_bow (show -1 < c * θ by linarith)
    have h4 : c ^ 2 * bow (c * θ) = (c * θ - log (1 + c * θ)) / θ ^ 2 := by
      rw [← h3]; field_simp
    have h5 : (c + θ⁻¹) * (c / (1 + c * θ)) = c / θ := by field_simp; ring
    rw [h4, h5]; field_simp; ring
  rw [e]
  refine h2.congr_of_eventuallyEq ?_
  filter_upwards [lt_mem_nhds hθ] with y hy
  rw [tail_eq c hy.ne', one_div]; rfl

lemma slope_sum (n : ℕ) {θ : ℝ} (hθ : 0 < θ) :
    (n : ℝ) ^ 2 * bow (n * θ) - ∑ k ∈ Finset.range n, (k : ℝ) / (1 + k * θ) =
      ∑ k ∈ Finset.range n, bow (θ / (1 + k * θ)) / (1 + k * θ) ^ 2 := by
  have hf : ∀ n : ℕ, (n : ℝ) ^ 2 * bow (n * θ) = (n * θ - log (1 + n * θ)) / θ ^ 2 := fun n => by
    have h0 : 0 ≤ (n : ℝ) * θ := by positivity
    rw [← sq_bow (show -1 < (n : ℝ) * θ by linarith)]
    field_simp
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, Finset.sum_range_succ, ← ih, hf, hf]
    have h1 : 0 < 1 + (n : ℝ) * θ := by positivity
    have h2 : 0 < 1 + ((n + 1 : ℕ) : ℝ) * θ := by positivity
    have h3 : bow (θ / (1 + n * θ)) / (1 + n * θ) ^ 2 =
        (θ / (1 + n * θ) - (log (1 + ((n + 1 : ℕ) : ℝ) * θ) - log (1 + n * θ))) / θ ^ 2 := by
      have h0 : 0 < θ / (1 + n * θ) := by positivity
      have h4 := sq_bow (show -1 < θ / (1 + n * θ) by linarith)
      have h5 : 1 + θ / (1 + n * θ) = (1 + ((n + 1 : ℕ) : ℝ) * θ) / (1 + n * θ) := by
        push_cast; field_simp; ring
      rw [h5, log_div h2.ne' h1.ne'] at h4
      rw [← h4]; field_simp
    rw [h3]; push_cast; field_simp; ring

/-- **Lemma 6, the slope**, of recurrent_frailty.rst: the slope of `J` in the variance is `gammaJ'`, at
every variance above 0 with `1 + (n - m) θ > 0`. -/
theorem recurrent_gamma_J_slope (n : ℕ) (m : ℝ) {θ : ℝ} (hθ : 0 < θ) (hd : 0 < 1 + (n - m) * θ) :
    HasDerivAt (gammaJ n m) (gammaJ' n m θ) θ := by
  have h1 : HasDerivAt (fun θ => ∑ k ∈ Finset.range n, log (1 + k * θ))
      (∑ k ∈ Finset.range n, (k : ℝ) / (1 + k * θ)) θ := HasDerivAt.fun_sum fun k _ => by
    have h : HasDerivAt (fun θ => (k : ℝ) * θ) k θ := by simpa using (hasDerivAt_id' θ).const_mul (k : ℝ)
    exact (h.const_add 1).log (by positivity)
  have h2 := ((h1.add_const (m * log m)).sub (tail_deriv n hθ (by positivity))).add (tail_deriv (n - m) hθ hd)
  have e : gammaJ' n m θ = ∑ k ∈ Finset.range n, (k : ℝ) / (1 + k * θ) - (n : ℝ) ^ 2 * bow (n * θ) +
      (n - m) ^ 2 * bow ((n - m) * θ) := by
    unfold gammaJ'; rw [← slope_sum n hθ]; ring
  rw [e]; exact h2

/-- **Lemma 6, which way the parts go**, of recurrent_frailty.rst. The first term of the slope falls in
the variance where `n > m`, and rises where `n < m`; the sum falls. -/
theorem recurrent_gamma_J_parts (n : ℕ) (m : ℝ) :
    (0 ≤ (n : ℝ) - m → AntitoneOn (fun θ => (n - m) ^ 2 * bow ((n - m) * θ)) (Ici 0)) ∧
    ((n : ℝ) - m ≤ 0 → MonotoneOn (fun θ => (n - m) ^ 2 * bow ((n - m) * θ)) {θ | 0 < 1 + (n - m) * θ}) ∧
    AntitoneOn (fun θ => ∑ k ∈ Finset.range n, bow (θ / (1 + k * θ)) / (1 + k * θ) ^ 2) (Ici 0) := by
  refine ⟨fun h x hx y hy hxy => ?_, fun h x hx y hy hxy => ?_, fun x hx y hy hxy => ?_⟩
  · have hx : 0 ≤ x := hx
    have hy : 0 ≤ y := hy
    have h1 := mul_nonneg h hx
    have h2 := mul_nonneg h hy
    exact mul_le_mul_of_nonneg_left (bow_anti (show -1 < (n - m) * x by linarith)
      (show -1 < (n - m) * y by linarith) (mul_le_mul_of_nonneg_left hxy h)) (sq_nonneg _)
  · have hx : 0 < 1 + (n - m) * x := hx
    have hy : 0 < 1 + (n - m) * y := hy
    exact mul_le_mul_of_nonneg_left (bow_anti (show -1 < (n - m) * y by linarith)
      (show -1 < (n - m) * x by linarith) (mul_le_mul_of_nonpos_left hxy h)) (sq_nonneg _)
  · have hx : 0 ≤ x := hx
    have hy : 0 ≤ y := hy
    refine Finset.sum_le_sum fun k _ => ?_
    have a1 : 0 < 1 + (k : ℝ) * x := by positivity
    have a2 : 0 < 1 + (k : ℝ) * y := by positivity
    have b1 : 0 ≤ x / (1 + k * x) := by positivity
    have b2 : x / (1 + k * x) ≤ y / (1 + k * y) := by
      rw [div_le_div_iff₀ a1 a2]; nlinarith
    have c1 := bow_anti (show -1 < x / (1 + k * x) by linarith) (show -1 < y / (1 + k * y) by linarith) b2
    have c2 := bow_pos (show -1 < x / (1 + k * x) by linarith)
    exact div_le_div₀ c2.le c1 (by positivity) (by gcongr)

lemma gammaJ'_zero (n : ℕ) (m : ℝ) : gammaJ' n m 0 = ((n - m) ^ 2 - n) / 2 := by
  simp [gammaJ', bow_zero]; ring

end Surpyval.RecurrentFrailtyJ

#print axioms Surpyval.RecurrentFrailtyJ.recurrent_J_bound
#print axioms Surpyval.RecurrentFrailtyJ.recurrent_gamma_J
#print axioms Surpyval.RecurrentFrailtyJ.recurrent_gamma_J_slope
#print axioms Surpyval.RecurrentFrailtyJ.recurrent_gamma_J_parts
