import Mathlib
import SurpyvalProofs.DirectMomentsOthers

/-!
# One member for each mean and variance: the counts

`docs/proofs/direct_moments_and_spacings.rst`, Theorem 7, for the Poisson (from 0 on) and the Geometric, NegativeBinomial and BetaGeometric (from 1 on), from the
probabilities that the package has.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.DirectMomentsCounts

open Surpyval.DirectMomentsLaws Surpyval.DirectMomentsOne Surpyval.DirectMomentsOthers

/-- The law that gives the number `n + s` the probability `p n`. -/
noncomputable def counts (s : ℝ) (p : ℕ → ℝ) : Measure ℝ :=
  ((Measure.count : Measure ℕ).withDensity fun n => ENNReal.ofReal (p n)).map fun n : ℕ => (n : ℝ) + s

/-- It does. -/
lemma counts_at {s : ℝ} {p : ℕ → ℝ} (h0 : ∀ n, 0 ≤ p n) (n : ℕ) : (counts s p).real {(n : ℝ) + s} = p n := by
  have hm : Measurable fun n : ℕ => (n : ℝ) + s := measurable_from_nat
  have e : (fun n : ℕ => (n : ℝ) + s) ⁻¹' {(n : ℝ) + s} = {n} := by ext k; simp
  rw [counts, map_measureReal_apply hm (measurableSet_singleton _), e, measureReal_def, withDensity_apply _ (measurableSet_singleton n),
    lintegral_singleton, Measure.count_singleton, mul_one, ENNReal.toReal_ofReal (h0 n)]

section

variable {s : ℝ} {p : ℕ → ℝ}

lemma counts_integrable (h0 : ∀ n, 0 ≤ p n) {g : ℝ → ℝ} (hg : Measurable g) :
    Integrable g (counts s p) ↔ Summable fun n : ℕ => |g (n + s)| * p n := by
  have hm : Measurable fun n : ℕ => (n : ℝ) + s := measurable_from_nat
  rw [counts, integrable_map_measure hg.aestronglyMeasurable hm.aemeasurable,
    integrable_withDensity_iff_integrable_smul' measurable_from_nat (ae_of_all _ fun _ => ENNReal.ofReal_lt_top), integrable_count_iff]
  refine summable_congr fun n => ?_
  simp only [Function.comp, smul_eq_mul, norm_mul, norm_eq_abs, ENNReal.toReal_ofReal (h0 n), abs_of_nonneg (h0 n)]
  ring

lemma counts_integral (h0 : ∀ n, 0 ≤ p n) {g : ℝ → ℝ} (hg : Measurable g) (hi : Integrable g (counts s p)) :
    ∫ x, g x ∂counts s p = ∑' n : ℕ, g (n + s) * p n := by
  have hm : Measurable fun n : ℕ => (n : ℝ) + s := measurable_from_nat
  rw [counts] at hi ⊢
  rw [integrable_map_measure hg.aestronglyMeasurable hm.aemeasurable] at hi
  rw [integral_map hm.aemeasurable hg.aestronglyMeasurable]
  change ∫ n, (g ∘ fun n : ℕ => (n : ℝ) + s) n ∂_ = _
  rw [integral_countable hi]
  refine tsum_congr fun n => ?_
  rw [measureReal_def, withDensity_apply _ (measurableSet_singleton n), lintegral_singleton, Measure.count_singleton, mul_one,
    ENNReal.toReal_ofReal (h0 n), smul_eq_mul, mul_comm]
  rfl

/-- From three sums over the count less `s`. -/
lemma counts_moments (h0 : ∀ n, 0 ≤ p n) {m e : ℝ} (s0 : HasSum p 1) (s1 : HasSum (fun n : ℕ => (n : ℝ) * p n) m)
    (s2 : HasSum (fun n : ℕ => (n : ℝ) ^ 2 * p n) e) : Moments (counts s p) (m + s) (e - m ^ 2) := by
  have t2 : HasSum (fun n : ℕ => ((n : ℝ) + s) ^ 2 * p n) (e + 2 * s * m + s ^ 2) := by
    have := (s2.add (s1.mul_left (2 * s))).add (s0.mul_left (s ^ 2))
    rw [mul_one] at this
    exact this.congr_fun fun n => by ring
  have t1 : HasSum (fun n : ℕ => ((n : ℝ) + s) * p n) (m + s) := by
    have := s1.add (s0.mul_left s)
    rw [mul_one] at this
    exact this.congr_fun fun n => by ring
  have i2 : Integrable (fun x : ℝ => x ^ 2) (counts s p) := (counts_integrable h0 (by fun_prop)).2
    (t2.summable.congr fun n => by rw [abs_of_nonneg (sq_nonneg _)])
  have i0 : Integrable (fun _ : ℝ => (1 : ℝ)) (counts s p) := (counts_integrable h0 (by fun_prop)).2 (s0.summable.congr fun n => by simp)
  have hone : (counts s p).real univ = 1 := by
    have h := counts_integral h0 measurable_const i0
    simp only [integral_const, smul_eq_mul, mul_one, one_mul] at h
    rw [h, s0.tsum_eq]
  have hf : IsFiniteMeasure (counts s p) := by
    have := (integrable_const_iff.1 i0).resolve_left one_ne_zero
    exact this
  have hp : IsProbabilityMeasure (counts s p) := ⟨by
    rw [measureReal_def] at hone
    rw [← ENNReal.ofReal_toReal (measure_ne_top (counts s p) univ), hone, ENNReal.ofReal_one]⟩
  have hL : MemLp id 2 (counts s p) := (memLp_two_iff_integrable_sq aestronglyMeasurable_id).2 i2
  have mean : ∫ x, x ∂counts s p = m + s := by
    rw [counts_integral (g := fun x => x) h0 measurable_id (hL.integrable (by norm_num))]; exact t1.tsum_eq
  refine ⟨hp, hL, mean, ?_⟩
  rw [variance_eq_sub hL]
  simp only [id, Pi.pow_apply]
  rw [counts_integral h0 (by fun_prop) i2, t2.tsum_eq, mean]; ring

end

/-- A sum from 0 on whose first term is 0. -/
lemma hasSum_shift {f g : ℕ → ℝ} {a : ℝ} (h0 : f 0 = 0) (h : ∀ n, f (n + 1) = g n) (hg : HasSum g a) : HasSum f a := by
  have := (hasSum_nat_add_iff (f := f) 1).1 (by simpa only [h] using hg)
  simpa [h0] using this

/-! ## The Poisson -/

noncomputable def poissonP (mu : ℝ) (n : ℕ) : ℝ := mu ^ n * exp (-mu) / n.factorial

lemma poisson_moments {mu : ℝ} (hm : 0 < mu) : Moments (counts 0 (poissonP mu)) mu mu := by
  have h0 : ∀ n, 0 ≤ poissonP mu n := fun n => by unfold poissonP; positivity
  have up : ∀ n : ℕ, ((n + 1 : ℕ) : ℝ) * poissonP mu (n + 1) = mu * poissonP mu n := fun n => by
    unfold poissonP; rw [Nat.factorial_succ]; push_cast; field_simp; ring
  have s0 : HasSum (poissonP mu) 1 := by
    have h := (NormedSpace.expSeries_div_hasSum_exp mu).mul_right (exp (-mu))
    rw [← Real.exp_eq_exp_ℝ, ← exp_add, add_neg_cancel, exp_zero] at h
    exact h.congr_fun fun n => by unfold poissonP; ring
  have s1 : HasSum (fun n : ℕ => (n : ℝ) * poissonP mu n) mu :=
    hasSum_shift (by simp) up (by simpa using s0.mul_left mu)
  have s2 : HasSum (fun n : ℕ => (n : ℝ) ^ 2 * poissonP mu n) (mu * (mu + 1)) := by
    refine hasSum_shift (g := fun n => mu * ((n : ℝ) * poissonP mu n + poissonP mu n)) (by simp) (fun n => ?_) ((s1.add s0).mul_left mu)
    rw [pow_two, mul_assoc, up]; push_cast; ring
  have := counts_moments (s := 0) h0 s0 s1 s2
  rwa [add_zero, show mu * (mu + 1) - mu ^ 2 = mu by ring] at this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Poisson: the variance is the mean, and no other has a member. -/
theorem poisson_one_member : OneMember (fun mu : ℝ => counts 0 (poissonP mu)) (fun mu => 0 < mu) (fun m v => 0 < m ∧ v = m) (fun m _ => m) := by
  refine one_member (fun mu => mu) (fun mu => mu) (fun mu hm => poisson_moments hm) (fun mu hm _ => ⟨⟨hm, rfl⟩, rfl⟩) ?_
  rintro m v - ⟨hm, rfl⟩
  exact ⟨hm, rfl, rfl⟩

/-! ## The NegativeBinomial and the Geometric -/

/-- The probability of the count `n + 1`. -/
noncomputable def negBinP (r p : ℝ) (n : ℕ) : ℝ := Gamma (n + r) / (Gamma r * n.factorial) * p ^ r * (1 - p) ^ n

lemma negBin_nonneg {r p : ℝ} (hr : 0 < r) (hp : 0 < p) (hp1 : p < 1) (n : ℕ) : 0 ≤ negBinP r p n := by
  have := Gamma_pos_of_pos hr
  have := Gamma_pos_of_pos (by positivity : 0 < (n : ℝ) + r)
  have : 0 < 1 - p := by linarith
  unfold negBinP; positivity

/-- The probabilities have the sum 1: a mean over a gamma law of the exponential series. -/
lemma negBin_sum {r p : ℝ} (hr : 0 < r) (hp : 0 < p) (hp1 : p < 1) : HasSum (negBinP r p) 1 := by
  set q := 1 - p with hq
  have hq0 : 0 < q := by linarith
  have gr := Gamma_pos_of_pos hr
  let F : ℕ → ℝ → ℝ := fun n x => q ^ n / n.factorial * (x ^ ((n : ℝ) + r - 1) * exp (-(1 * x)))
  have hi : ∀ n : ℕ, IntegrableOn (F n) (Ioi 0) ∧ ∫ x in Ioi (0 : ℝ), F n x = q ^ n / n.factorial * Gamma (n + r) := fun n => by
    have h := gamma_int (by positivity : 0 < (n : ℝ) + r) one_pos
    refine ⟨h.1.const_mul _, ?_⟩
    simp only [F]; rw [integral_const_mul, h.2]; simp
  have hF0 : ∀ n, ∀ x ∈ Ioi (0 : ℝ), 0 ≤ F n x := fun n x (hx : 0 < x) => by simp only [F]; positivity
  -- the sum of the integrals is finite, by the ratio of its terms
  have hs : Summable fun n : ℕ => q ^ n / n.factorial * Gamma (n + r) := by
    refine summable_of_ratio_test_tendsto_lt_one (l := q) (by linarith) (Eventually.of_forall fun n => ?_) ?_
    · have := Gamma_pos_of_pos (by positivity : 0 < (n : ℝ) + r); positivity
    · have e : ∀ n : ℕ, ‖q ^ (n + 1) / (n + 1).factorial * Gamma ((n + 1 : ℕ) + r)‖ / ‖q ^ n / n.factorial * Gamma (n + r)‖ =
          q * (((n : ℝ) + r) / (n + 1)) := fun n => by
        have hn : 0 < (n : ℝ) + r := by positivity
        have g := Gamma_pos_of_pos hn
        have e1 : Gamma ((n + 1 : ℕ) + r) = (n + r) * Gamma (n + r) := by
          rw [← Gamma_add_one hn.ne']; congr 1; push_cast; ring
        rw [e1, norm_of_nonneg (by positivity), norm_of_nonneg (by positivity), Nat.factorial_succ]
        push_cast; field_simp; ring
      simp only [e]
      have h1 : Tendsto (fun n : ℕ => ((n : ℝ) + r) / (n + 1)) atTop (𝓝 1) := by
        have := (tendsto_natCast_div_add_atTop (1 : ℝ)).add ((tendsto_const_nhds (x := r)).div_atTop
          (tendsto_atTop_add_const_right _ 1 (tendsto_natCast_atTop_atTop (R := ℝ))))
        rw [add_zero] at this
        exact this.congr fun n => by rw [add_div]
      simpa using h1.const_mul q
  have h := hasSum_integral_of_summable_integral_norm (fun n => (hi n).1)
    (hs.congr fun n => by rw [← (hi n).2]; exact setIntegral_congr_fun measurableSet_Ioi fun x hx => (norm_of_nonneg (hF0 n x hx)).symm)
  have e : ∫ x in Ioi (0 : ℝ), ∑' n, F n x = (1 / p) ^ r * Gamma r := by
    rw [← (gamma_int hr hp).2]
    refine setIntegral_congr_fun measurableSet_Ioi fun x (hx : 0 < x) => ?_
    have h1 := (NormedSpace.expSeries_div_hasSum_exp (q * x)).mul_left (x ^ (r - 1) * exp (-x))
    rw [← Real.exp_eq_exp_ℝ, mul_assoc, ← exp_add, show -x + q * x = -(p * x) by rw [hq]; ring] at h1
    refine (h1.congr_fun fun n => ?_).tsum_eq
    simp only [F]
    rw [show (n : ℝ) + r - 1 = n + (r - 1) by ring, rpow_add hx, rpow_natCast, mul_pow, one_mul]; ring
  rw [e] at h
  simp only [(hi _).2] at h
  have h2 := h.mul_left (p ^ r / Gamma r)
  have e2 : p ^ r / Gamma r * ((1 / p) ^ r * Gamma r) = 1 := by
    have : p ^ r * (1 / p) ^ r = 1 := by rw [← mul_rpow hp.le (by positivity), mul_one_div_cancel hp.ne', one_rpow]
    calc _ = (p ^ r * (1 / p) ^ r) * (Gamma r / Gamma r) := by ring
      _ = 1 := by rw [this, div_self gr.ne', one_mul]
  rw [e2] at h2
  exact h2.congr_fun fun n => by unfold negBinP; rw [← hq]; field_simp

lemma negBin_up {r p : ℝ} (hr : 0 < r) (hp : 0 < p) (n : ℕ) :
    ((n + 1 : ℕ) : ℝ) * negBinP r p (n + 1) = r * (1 - p) / p * negBinP (r + 1) p n := by
  have gr := Gamma_pos_of_pos hr
  unfold negBinP
  rw [Nat.factorial_succ, Gamma_add_one hr.ne', rpow_add_one hp.ne', pow_succ, show ((n + 1 : ℕ) : ℝ) + r = n + (r + 1) by push_cast; ring]
  push_cast; field_simp

lemma negBin_moments {r p : ℝ} (hr : 0 < r) (hp : 0 < p) (hp1 : p < 1) :
    Moments (counts 1 (negBinP r p)) (r * (1 - p) / p + 1) (r * (1 - p) / p ^ 2) := by
  have s0 : ∀ r : ℝ, 0 < r → HasSum (negBinP r p) 1 := fun r hr => negBin_sum hr hp hp1
  have s1 : ∀ r : ℝ, 0 < r → HasSum (fun n : ℕ => (n : ℝ) * negBinP r p n) (r * (1 - p) / p) := fun r hr =>
    hasSum_shift (by simp) (negBin_up hr hp) (by simpa using (s0 (r + 1) (by linarith)).mul_left (r * (1 - p) / p))
  have s2 : HasSum (fun n : ℕ => (n : ℝ) ^ 2 * negBinP r p n) (r * (1 - p) / p * ((r + 1) * (1 - p) / p + 1)) := by
    refine hasSum_shift (g := fun n => r * (1 - p) / p * ((n : ℝ) * negBinP (r + 1) p n + negBinP (r + 1) p n)) (by simp) (fun n => ?_)
      (((s1 (r + 1) (by linarith)).add (s0 (r + 1) (by linarith))).mul_left _)
    rw [pow_two, mul_assoc, negBin_up hr hp]; push_cast; ring
  have := counts_moments (s := 1) (negBin_nonneg hr hp hp1) (s0 r hr) (s1 r hr) s2
  rwa [show r * (1 - p) / p * ((r + 1) * (1 - p) / p + 1) - (r * (1 - p) / p) ^ 2 = r * (1 - p) / p ^ 2 by field_simp; ring] at this

/-- **Theorem 7** of direct_moments_and_spacings.rst for the NegativeBinomial, from 1 on. -/
theorem negative_binomial_one_member : OneMember (fun t : ℝ × ℝ => counts 1 (negBinP t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2 ∧ t.2 < 1)
    (fun m v => 1 < m ∧ m - 1 < v) (fun m v => ((m - 1) * ((m - 1) / v) / (1 - (m - 1) / v), (m - 1) / v)) := by
  refine one_member (fun t => t.1 * (1 - t.2) / t.2 + 1) (fun t => t.1 * (1 - t.2) / t.2 ^ 2) (fun t ht => negBin_moments ht.1 ht.2.1 ht.2.2) ?_ ?_
  · rintro ⟨r, p⟩ ⟨hr, hp, hp1⟩ -
    simp only at hr hp hp1 ⊢
    have hq : 0 < 1 - p := by linarith
    have h1 : 0 < r * (1 - p) / p := by positivity
    rw [add_sub_cancel_right]
    have e : r * (1 - p) / p / (r * (1 - p) / p ^ 2) = p := by field_simp
    refine ⟨⟨by linarith, ?_⟩, ?_⟩
    · rw [div_lt_div_iff_of_pos_left (by positivity) hp (by positivity)]; nlinarith
    · rw [e]; ext
      · simp only; field_simp
      · rfl
  · rintro m v hv ⟨hm, hv1⟩
    have h1 : 0 < m - 1 := by linarith
    have h2 : 0 < 1 - (m - 1) / v := by rw [sub_pos, div_lt_one hv]; exact hv1
    refine ⟨⟨by positivity, by positivity, by linarith⟩, ?_, ?_⟩
    · simp only; field_simp; ring
    · simp only; field_simp

/-- The probability of the count `n + 1` of a Geometric. -/
noncomputable def geometricP (p : ℝ) (n : ℕ) : ℝ := (1 - p) ^ n * p

/-- **Theorem 7** of direct_moments_and_spacings.rst for the Geometric, from 1 on: the variance is `m (m - 1)`, and no other has a member. -/
theorem geometric_one_member : OneMember (fun p : ℝ => counts 1 (geometricP p)) (fun p => 0 < p ∧ p < 1) (fun m v => 1 < m ∧ v = m * (m - 1)) (fun m _ => 1 / m) := by
  have e : ∀ p, geometricP p = negBinP 1 p := fun p => by
    funext n
    have : Gamma ((n : ℝ) + 1) = n.factorial := Gamma_nat_eq_factorial n
    have h : (n.factorial : ℝ) ≠ 0 := by positivity
    rw [geometricP, negBinP, this, Gamma_one, one_mul, div_self h, one_mul, rpow_one, mul_comm]
  refine one_member (fun p => 1 * (1 - p) / p + 1) (fun p => 1 * (1 - p) / p ^ 2) (fun p hp => by rw [e]; exact negBin_moments one_pos hp.1 hp.2) ?_ ?_
  · rintro p ⟨hp, hp1⟩ -
    have hq : 0 < 1 - p := by linarith
    have h1 : 0 < 1 * (1 - p) / p := by positivity
    refine ⟨⟨by linarith, by field_simp; ring⟩, by field_simp; ring⟩
  · rintro m v - ⟨hm, rfl⟩
    have hm0 : 0 < m := by linarith
    refine ⟨⟨by positivity, (div_lt_one hm0).2 hm⟩, by field_simp; ring, by field_simp⟩

/-! ## The BetaGeometric -/

/-- The probability of the count `n + 1`. -/
noncomputable def betaGeomP (a b : ℝ) (n : ℕ) : ℝ := beta (a + 1) (b + n) / beta a b

lemma beta_right {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : beta a (b + 1) = b / (a + b) * beta a b := by
  have := Gamma_pos_of_pos (add_pos ha hb)
  rw [beta, beta, Gamma_add_one hb.ne', ← add_assoc, Gamma_add_one (by positivity)]
  field_simp

/-- The chance to live on falls to 0. -/
lemma beta_goes {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : Tendsto (fun n : ℕ => beta a (b + n)) atTop (𝓝 0) := by
  have h1 := beta_int ha hb
  have e : ∀ n : ℕ, ∫ x in Ioo (0 : ℝ) 1, x ^ (a - 1) * (1 - x) ^ (b - 1) * (1 - x) ^ n = beta a (b + n) := fun n => by
    rw [← (beta_int ha (by positivity : 0 < b + n)).2]
    refine setIntegral_congr_fun measurableSet_Ioo fun x hx => ?_
    have hx1 : 0 < 1 - x := by linarith [hx.2]
    rw [show b + (n : ℝ) - 1 = (b - 1) + n by ring, rpow_add hx1, rpow_natCast]; ring
  have := tendsto_integral_of_dominated_convergence (μ := volume.restrict (Ioo (0 : ℝ) 1))
    (F := fun (n : ℕ) x => x ^ (a - 1) * (1 - x) ^ (b - 1) * (1 - x) ^ n) (f := fun _ => 0) (fun x => x ^ (a - 1) * (1 - x) ^ (b - 1))
    (fun n => by fun_prop) h1.1
    (fun n => (ae_restrict_iff' measurableSet_Ioo).2 (ae_of_all _ fun x hx => by
      have hx1 : 0 < 1 - x := by linarith [hx.2]
      have hx0 := hx.1
      rw [norm_of_nonneg (by positivity)]
      exact mul_le_of_le_one_right (by positivity) (pow_le_one₀ hx1.le (by linarith))))
    ((ae_restrict_iff' measurableSet_Ioo).2 (ae_of_all _ fun x hx => by
      have := (tendsto_pow_atTop_nhds_zero_of_lt_one (by linarith [hx.2] : 0 ≤ 1 - x) (by linarith [hx.1])).const_mul (x ^ (a - 1) * (1 - x) ^ (b - 1))
      simpa using this))
  simpa only [e, integral_zero] using this

/-- The sum of what is lost at each step. -/
lemma beta_sum {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : HasSum (fun n : ℕ => beta (a + 1) (b + n)) (beta a b) := by
  have hp : ∀ n : ℕ, 0 < b + n := fun n => by positivity
  have e : ∀ n : ℕ, beta (a + 1) (b + n) = beta a (b + n) - beta a (b + (n + 1 : ℕ)) := fun n => by
    have h := hp n
    rw [show b + ((n + 1 : ℕ) : ℝ) = b + n + 1 by push_cast; ring, beta_right ha h, beta_up ha h]; field_simp; ring
  rw [hasSum_iff_tendsto_nat_of_nonneg fun n => (beta_pos (by linarith) (hp n)).le]
  simp only [e, Finset.sum_range_sub' fun n : ℕ => beta a (b + n)]
  simpa using (beta_goes ha hb).const_sub (beta a (b + (0 : ℕ)))

lemma beta_trade {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : b * beta (a + 1) b = a * beta a (b + 1) := by
  rw [beta_up ha hb, beta_right ha hb]; ring

lemma betaGeom_nonneg {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (n : ℕ) : 0 ≤ betaGeomP a b n :=
  (div_pos (beta_pos (by linarith) (by positivity)) (beta_pos ha hb)).le

lemma betaGeom_sum {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : HasSum (betaGeomP a b) 1 := by
  have := (beta_sum ha hb).div_const (beta a b)
  rwa [div_self (beta_pos ha hb).ne'] at this

lemma betaGeom_moments {a b : ℝ} (ha : 2 < a) (hb : 0 < b) :
    Moments (counts 1 (betaGeomP a b)) (b / (a - 1) + 1) ((b / (a - 1) + 1) * (b / (a - 1)) * (a / (a - 2))) := by
  have a0 : 0 < a := by linarith
  have a1 : 0 < a - 1 := by linarith
  have a2 : 0 < a - 2 := by linarith
  have hB := beta_pos a0 hb
  have hB2 := beta_pos a2 hb
  -- `(b + n) p n` and `(b + n) (b + n + 1) p n`
  have t1 : HasSum (fun n : ℕ => (b + n) * betaGeomP a b n) (a * beta (a - 1) (b + 1) / beta a b) := by
    have h := ((beta_sum a1 (by linarith : 0 < b + 1)).mul_left a).div_const (beta a b)
    refine h.congr_fun fun n => ?_
    have hn : 0 < b + (n : ℝ) := by positivity
    rw [betaGeomP, mul_div_assoc', beta_trade a0 hn, sub_add_cancel, show b + 1 + (n : ℝ) = b + n + 1 by ring]
  have t2 : HasSum (fun n : ℕ => (b + n) * (b + n + 1) * betaGeomP a b n) (a * ((a - 1) * beta (a - 2) (b + 1 + 1)) / beta a b) := by
    have h := (((beta_sum a2 (by linarith : 0 < b + 1 + 1)).mul_left (a - 1)).mul_left a).div_const (beta a b)
    refine h.congr_fun fun n => ?_
    have hn : 0 < b + (n : ℝ) := by positivity
    have h1 := beta_trade a0 hn
    have h2 := beta_trade a1 (by linarith : 0 < b + n + 1)
    rw [sub_add_cancel] at h2
    rw [betaGeomP, show a - 2 + 1 = a - 1 by ring, show b + 1 + 1 + (n : ℝ) = b + n + 1 + 1 by ring, ← h2]
    rw [mul_div_assoc']; congr 1
    linear_combination (b + n + 1) * h1
  -- all in terms of one
  have r1 : beta (a - 1) b = (a - 2) / (a - 2 + b) * beta (a - 2) b := by
    have := beta_up a2 hb; rwa [show a - 2 + 1 = a - 1 by ring] at this
  have r0 : beta a b = (a - 1) / (a - 1 + b) * beta (a - 1) b := by
    have := beta_up a1 hb; rwa [sub_add_cancel] at this
  have v1 : a * beta (a - 1) (b + 1) / beta a b = a * b / (a - 1) := by
    have := beta_pos a1 hb
    rw [beta_right a1 hb, r0]; field_simp
  have v2 : a * ((a - 1) * beta (a - 2) (b + 1 + 1)) / beta a b = a * b * (b + 1) / (a - 2) := by
    have h3 : 0 < a - 2 + (b + 1) := by linarith
    have h4 : 0 < a - 2 + b := by linarith
    have h5 : 0 < a - 1 + b := by linarith
    rw [beta_right a2 (by linarith), beta_right a2 hb, r0, r1, show a - 2 + (b + 1) = a - 1 + b by ring]; field_simp
  rw [v1] at t1
  rw [v2] at t2
  have s0 := betaGeom_sum a0 hb
  have s1 : HasSum (fun n : ℕ => (n : ℝ) * betaGeomP a b n) (a * b / (a - 1) - b * 1) :=
    (t1.sub (s0.mul_left b)).congr_fun fun n => by ring
  have s2 : HasSum (fun n : ℕ => (n : ℝ) ^ 2 * betaGeomP a b n)
      (a * b * (b + 1) / (a - 2) - (2 * b + 1) * (a * b / (a - 1) - b * 1) - b * (b + 1) * 1) :=
    ((t2.sub (s1.mul_left (2 * b + 1))).sub (s0.mul_left (b * (b + 1)))).congr_fun fun n => by ring
  have := counts_moments (s := 1) (betaGeom_nonneg a0 hb) s0 s1 s2
  have e1 : a * b / (a - 1) - b * 1 = b / (a - 1) := by field_simp; ring
  rw [e1] at this
  rwa [show a * b * (b + 1) / (a - 2) - (2 * b + 1) * (b / (a - 1)) - b * (b + 1) * 1 - (b / (a - 1)) ^ 2 =
    (b / (a - 1) + 1) * (b / (a - 1)) * (a / (a - 2)) by field_simp; ring] at this

/-- With `a` of 2 or less it has no variance. -/
lemma betaGeom_no_moments {a b m v : ℝ} (ha : 0 < a) (ha2 : a ≤ 2) (hb : 0 < b) : ¬Moments (counts 1 (betaGeomP a b)) m v := by
  intro h
  have hB := beta_pos ha hb
  have h2 := (memLp_two_iff_integrable_sq aestronglyMeasurable_id).1 h.finite
  have h3 := (counts_integrable (betaGeom_nonneg ha hb) (by fun_prop : Measurable fun x : ℝ => id x ^ 2)).1 h2
  -- a beta function with a smaller first number is larger
  have low : ∀ c : ℝ, 0 < c → 1 / (c * (c + 1)) ≤ beta a c := fun c hc => by
    have e2 : beta 2 c = 1 / (c * (c + 1)) := by
      have g := Gamma_pos_of_pos hc
      rw [beta, Gamma_two, show 2 + c = c + 1 + 1 by ring, Gamma_add_one (by positivity), Gamma_add_one hc.ne']; field_simp
    rw [← e2, ← (beta_int ha hc).2, ← (beta_int two_pos hc).2]
    refine setIntegral_mono_on (beta_int two_pos hc).1 (beta_int ha hc).1 measurableSet_Ioo fun x hx => ?_
    have hx1 : 0 < 1 - x := by linarith [hx.2]
    have : x ^ ((2 : ℝ) - 1) ≤ x ^ (a - 1) := rpow_le_rpow_of_exponent_ge hx.1 hx.2.le (by linarith)
    gcongr
  -- so the terms are at least those of a harmonic sum
  set K := a / beta a b / (b + 1) ^ 2 / (b + 2) with hK
  have hK0 : 0 < K := by positivity
  have h4 : Summable fun n : ℕ => K * (1 / ((n : ℝ) + 1)) := by
    refine Summable.of_nonneg_of_le (fun n => by positivity) (fun n => ?_) h3
    have hn : 0 < b + (n : ℝ) := by positivity
    have hn0 : (0 : ℝ) ≤ n := n.cast_nonneg
    have t := beta_trade ha hn
    have l := low (b + n + 1) (by linarith)
    have e : betaGeomP a b n = a / beta a b * (beta a (b + n + 1) / (b + n)) := by
      rw [betaGeomP]
      have : beta (a + 1) (b + n) = a * beta a (b + n + 1) / (b + n) := by rw [eq_div_iff hn.ne', ← t]; ring
      rw [this]; ring
    simp only [id]
    rw [abs_of_nonneg (sq_nonneg _), e]
    have c1 : b + n + 1 ≤ (b + 1) * (n + 1) := by nlinarith
    have c2 : b + n ≤ (b + 1) * (n + 1) := by linarith
    have c3 : b + n + 1 + 1 ≤ (b + 2) * (n + 1) := by nlinarith
    calc K * (1 / ((n : ℝ) + 1)) = ((n : ℝ) + 1) ^ 2 * (a / beta a b * (1 / ((b + 1) * (n + 1) * ((b + 2) * (n + 1))) / ((b + 1) * (n + 1)))) := by
          rw [hK]; field_simp
      _ ≤ ((n : ℝ) + 1) ^ 2 * (a / beta a b * (1 / ((b + n + 1) * (b + n + 1 + 1)) / (b + n))) := by gcongr
      _ ≤ _ := by gcongr
  have h5 := (summable_mul_left_iff hK0.ne').1 h4
  have h6 := (summable_nat_add_iff (f := fun n : ℕ => 1 / (n : ℝ)) 1).1 (h5.congr fun n => by push_cast; rfl)
  exact Real.not_summable_one_div_natCast h6

/-- **Theorem 7** of direct_moments_and_spacings.rst for the BetaGeometric, from 1 on. Among all its members, those with `a` of 2 or less have no variance. -/
theorem beta_geometric_one_member : OneMember (fun t : ℝ × ℝ => counts 1 (betaGeomP t.1 t.2)) (fun t => 0 < t.1 ∧ 0 < t.2)
    (fun m v => 1 < m ∧ m * (m - 1) < v)
    (fun m v => (2 * (v / (m * (m - 1))) / (v / (m * (m - 1)) - 1), (2 * (v / (m * (m - 1))) / (v / (m * (m - 1)) - 1) - 1) * (m - 1))) := by
  have big : OneMember (fun t : ℝ × ℝ => counts 1 (betaGeomP t.1 t.2)) (fun t => 2 < t.1 ∧ 0 < t.2)
      (fun m v => 1 < m ∧ m * (m - 1) < v)
      (fun m v => (2 * (v / (m * (m - 1))) / (v / (m * (m - 1)) - 1), (2 * (v / (m * (m - 1))) / (v / (m * (m - 1)) - 1) - 1) * (m - 1))) := by
    refine one_member (fun t => t.2 / (t.1 - 1) + 1) (fun t => (t.2 / (t.1 - 1) + 1) * (t.2 / (t.1 - 1)) * (t.1 / (t.1 - 2)))
      (fun t ht => betaGeom_moments ht.1 ht.2) ?_ ?_
    · rintro ⟨a, b⟩ ⟨ha, hb⟩ -
      simp only at ha hb ⊢
      have a1 : 0 < a - 1 := by linarith
      have a2 : 0 < a - 2 := by linarith
      have a0 : 0 < a := by linarith
      have hm : 0 < b / (a - 1) := by positivity
      rw [add_sub_cancel_right]
      have hM : 0 < (b / (a - 1) + 1) * (b / (a - 1)) := by positivity
      rw [mul_div_cancel_left₀ _ hM.ne']
      have hk : 1 < a / (a - 2) := (one_lt_div a2).2 (by linarith)
      have e : 2 * (a / (a - 2)) / (a / (a - 2) - 1) = a := by
        have : a / (a - 2) - 1 = 2 / (a - 2) := by field_simp; ring
        rw [this]; field_simp
      refine ⟨⟨by linarith, lt_mul_of_one_lt_right hM hk⟩, ?_⟩
      rw [e]; ext
      · rfl
      · simp only; field_simp
    · rintro m v hv ⟨hm, hv1⟩
      have m1 : 0 < m - 1 := by linarith
      have hM : 0 < m * (m - 1) := by have : 0 < m := by linarith
                                      positivity
      set k := v / (m * (m - 1)) with hk
      have k1 : 1 < k := (one_lt_div hM).2 hv1
      have k2 : 0 < k - 1 := by linarith
      have e1 : 2 * k / (k - 1) - 1 = (k + 1) / (k - 1) := by field_simp; ring
      have e2 : 2 * k / (k - 1) - 2 = 2 / (k - 1) := by field_simp; ring
      have a1 : 0 < 2 * k / (k - 1) - 1 := by rw [e1]; have : 0 < k + 1 := by linarith
                                              positivity
      simp only
      rw [mul_div_cancel_left₀ _ a1.ne', sub_add_cancel]
      refine ⟨⟨by have : 0 < 2 / (k - 1) := by positivity
                  linarith, by positivity⟩, rfl, ?_⟩
      rw [e2, div_div_div_cancel_right₀ k2.ne', mul_div_cancel_left₀ _ two_ne_zero, hk]; field_simp
  intro m v hv
  obtain ⟨h1, h2⟩ := big m v hv
  have none : ∀ t : ℝ × ℝ, 0 < t.1 ∧ 0 < t.2 → Moments (counts 1 (betaGeomP t.1 t.2)) m v → 2 < t.1 ∧ 0 < t.2 := fun t ht hm =>
    ⟨by by_contra h; exact betaGeom_no_moments ht.1 (not_lt.1 h) ht.2 hm, ht.2⟩
  refine ⟨⟨fun ⟨t, ht, hm⟩ => h1.1 ⟨t, none t ht hm, hm⟩, fun hp => ?_⟩, fun hp => ?_⟩
  · obtain ⟨t, ht, hm⟩ := h1.2 hp
    exact ⟨t, ⟨by linarith [ht.1], ht.2⟩, hm⟩
  · obtain ⟨a1, a2, a3⟩ := h2 hp
    exact ⟨⟨by linarith [a1.1], a1.2⟩, a2, fun t ht hm => a3 t (none t ht hm) hm⟩

end Surpyval.DirectMomentsCounts

#print axioms Surpyval.DirectMomentsCounts.poisson_one_member
#print axioms Surpyval.DirectMomentsCounts.negative_binomial_one_member
#print axioms Surpyval.DirectMomentsCounts.geometric_one_member
#print axioms Surpyval.DirectMomentsCounts.beta_geometric_one_member
