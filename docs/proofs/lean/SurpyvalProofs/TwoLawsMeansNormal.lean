import SurpyvalProofs.TwoLawsNormal

/-!
# The two ways to the coefficients, in large samples

The first part of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`, for any law of `T`: from the
means `√N` times the error goes to a normal law with the variance matrix `kappa C⁻¹`, `kappa` the variance of `T`
over the square of its mean; from the logs with `kappa` the variance of `log T`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.TwoLawsSample Surpyval.TwoLawsMeans
open Surpyval.TwoLawsNormal

namespace Surpyval.TwoLawsMeansNormal

/-! ## One sample -/

section one
variable {p : ℕ} {r : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {S : Matrix (Fin (p + 1)) (Fin (p + 1)) ℝ} {M : ℝ}

/-- `0 ≤ e^(-a) - 1 + a ≤ a² e^|a|`. -/
lemma bend_le (a : ℝ) : |exp (-a) - 1 + a| ≤ a ^ 2 * exp |a| := by
  have h1 := add_one_le_exp (-a)
  rw [abs_of_nonneg (by linarith)]
  have h2 : ∀ b : ℝ, exp b - 1 - b ≤ b ^ 2 * exp |b| := by
    intro b
    -- `e^b - 1 ≤ b e^b`
    have h3 : exp b - 1 ≤ b * exp b := by
      have := add_one_le_exp (-b)
      have h4 : exp b * exp (-b) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
      nlinarith [exp_pos b]
    have h5 : b * (exp b - 1) ≤ b ^ 2 * exp |b| := by
      rcases le_or_gt 0 b with h | h
      · rw [abs_of_nonneg h]; nlinarith
      · have h6 := add_one_le_exp b
        have h7 : 1 ≤ exp |b| := one_le_exp (abs_nonneg b)
        nlinarith [mul_nonneg (neg_pos.mpr h).le (by linarith : 0 ≤ exp b - 1 - b), sq_nonneg b]
    linarith
  have h3 := h2 (-a)
  rw [neg_sq, abs_neg] at h3
  linarith

lemma meanOf_abs (f : ℕ → ℝ) (N : ℕ) : |meanOf f N| ≤ meanOf (fun k => |f k|) N := by
  unfold meanOf; rw [abs_div, Nat.abs_cast]; gcongr; exact Finset.abs_sum_le_sum_abs _ _

/-- What the equations from the means leave over, beside `S d = g`. -/
lemma left_over {truth theta : Fin (p + 1) → ℝ} {N : ℕ} (hr : ∀ k, 0 < r k)
    (hu : ∀ k i, |withOne (z k) i| ≤ M) (hs : SolvesFirst (ageOf truth r z) z N theta) {c : ℝ}
    (hA : ∀ i j, |bendOf r z N i j - S i j| ≤ c) (i : Fin (p + 1)) :
    |(S *ᵥ (theta - truth)) i - meanOf (fun k => (r k - 1) * withOne (z k) i) N| ≤
      ((p + 1) * c + M * (((p + 1) * M) ^ 2 * ‖theta - truth‖ *
        exp ((p + 1) * M * ‖theta - truth‖)) * meanOf r N) * ‖theta - truth‖ := by
  set d := theta - truth with hd
  set L := ((p : ℝ) + 1) * M with hL
  have hM : 0 ≤ M := (abs_nonneg _).trans (hu 0 0)
  set a := fun k => withOne (z k) ⬝ᵥ d with ha
  have haL : ∀ k, |a k| ≤ L * ‖d‖ := fun k => dot_le _ _ (hu k)
  -- the equation, opened up
  have h1 : meanOf (fun k => (r k * exp (-(a k)) - 1) * withOne (z k) i) N = 0 := by
    rw [meanOf, solves_iff.mp hs i, zero_div]
  have h2 : ∀ k, (r k * exp (-(a k)) - 1) * withOne (z k) i = (r k - 1) * withOne (z k) i +
      ((-1) * (r k * withOne (z k) i * a k) + r k * (exp (-(a k)) - 1 + a k) * withOne (z k) i) :=
    fun k => by ring
  simp only [h2] at h1
  rw [meanOf_add, meanOf_add, meanOf_mul] at h1
  have h3 : meanOf (fun k => r k * withOne (z k) i * a k) N = (bendOf r z N *ᵥ d) i := by
    have h4 : ∀ k, r k * withOne (z k) i * a k =
        ∑ j, d j * (r k * withOne (z k) i * withOne (z k) j) := by
      intro k; rw [ha]; simp only [dotProduct, Finset.mul_sum]
      exact Finset.sum_congr rfl fun j _ => by ring
    simp only [h4]; rw [meanOf_sum, mulVec, dotProduct]
    exact Finset.sum_congr rfl fun j _ => by rw [meanOf_mul, bendOf]; ring
  rw [h3] at h1
  set R := meanOf (fun k => r k * (exp (-(a k)) - 1 + a k) * withOne (z k) i) N with hR
  have h5 : (S *ᵥ d) i - meanOf (fun k => (r k - 1) * withOne (z k) i) N =
      -((bendOf r z N - S) *ᵥ d) i + R := by
    rw [sub_mulVec, Pi.sub_apply]; linarith
  have h6 : |((bendOf r z N - S) *ᵥ d) i| ≤ (p + 1) * c * ‖d‖ :=
    dot_le (fun j => (bendOf r z N - S) i j) d (fun j => by simpa using hA i j)
  have h7 : |R| ≤ M * (L ^ 2 * ‖d‖ * exp (L * ‖d‖)) * meanOf r N * ‖d‖ := by
    refine (meanOf_abs _ N).trans ?_
    have h8 : ∀ k, |r k * (exp (-(a k)) - 1 + a k) * withOne (z k) i| ≤
        (M * ((L * ‖d‖) ^ 2 * exp (L * ‖d‖))) * r k := by
      intro k
      rw [abs_mul, abs_mul, abs_of_pos (hr k)]
      have h9 : |exp (-(a k)) - 1 + a k| ≤ (L * ‖d‖) ^ 2 * exp (L * ‖d‖) := by
        refine (bend_le (a k)).trans ?_
        rw [← sq_abs (a k)]
        gcongr <;> exact haL k
      calc r k * |exp (-(a k)) - 1 + a k| * |withOne (z k) i|
          ≤ r k * ((L * ‖d‖) ^ 2 * exp (L * ‖d‖)) * M := by
            have := (hr k).le
            gcongr
            exact hu k i
        _ = _ := by ring
    refine (meanOf_mono h8 N).trans (le_of_eq ?_)
    rw [meanOf_mul]; ring
  rw [h5]
  refine (abs_add_le _ _).trans ?_
  rw [abs_neg]
  linarith

end one

/-! ## From the means -/

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω} [IsProbabilityMeasure Pr]
  {P' : Measure Ω'} [IsProbabilityMeasure P'] {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ}

/-- the covariates of all units are bounded -/
lemma all_bounded (h : RandomSample Pr T Z) :
    ∃ M : ℝ, ∀ᵐ ω ∂Pr, ∀ k i, |withOne (Z k ω) i| ≤ M := by
  obtain ⟨M, hM⟩ := h.bounded
  refine ⟨max 1 M, ?_⟩
  have h2 := all_units h (q := fun y => ∀ i, |y.1 i| ≤ M) (by
    have : {y : (Fin p → ℝ) × ℝ | ∀ i, |y.1 i| ≤ M} = ⋂ i, {y | |y.1 i| ≤ M} := by ext; simp
    rw [this]
    exact MeasurableSet.iInter fun i => measurableSet_le
      (((measurable_pi_apply i).comp measurable_fst).abs) measurable_const) hM
  filter_upwards [h2] with ω hω k i
  refine Fin.cases ?_ (fun j => ?_) i
  · simp [withOne]
  · simpa [withOne] using (hω k j).trans (le_max_right 1 M)

/-- The mean of the ratios themselves goes to 1. -/
lemma ratios_mean (h : RandomSample Pr T Z) {t0 : ℝ} (hi : Integrable (T 0) Pr)
    (hm : ∫ ω, T 0 ω ∂Pr = exp t0) :
    ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => T k ω * exp (-t0)) atTop (𝓝 1) := by
  have h1 := large_numbers h (f := fun y => y.2 * exp (-t0)) (by fun_prop) (hi.mul_const _)
  have h2 : ∫ ω, T 0 ω * exp (-t0) ∂Pr = 1 := by
    rw [integral_mul_const, hm, ← exp_add, add_neg_cancel, exp_zero]
  rwa [h2] at h1

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, from the means, for any law of `T` with a variance: `√N`
times the error of the coefficients goes in law to a normal one with the mean 0 and the variance matrix `kappa C⁻¹`,
`kappa` the variance of `T` over the square of its mean. `hat N` is any answer for the first `N` units. -/
theorem two_laws_means_normal (h : RandomSample Pr T Z) (gam : Fin p → ℝ) (h2 : MemLp (T 0) 2 Pr)
    {hat : ℕ → Ω → Fin (p + 1) → ℝ} (hmeas : ∀ N, AEMeasurable (hat N) Pr)
    (hs : ∀ᵐ ω ∂Pr, ∀ᶠ N in atTop,
      SolvesFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (hat N ω))
    {Y : Ω' → EuclideanSpace ℝ (Fin p)}
    (hY : HasLaw Y (multivariateGaussian 0
      ((Var[T 0; Pr] / (∫ ω, T 0 ω ∂Pr) ^ 2) • (spreadOf Pr Z)⁻¹)) P') :
    TendstoInDistribution (fun (N : ℕ) ω => √N • WithLp.toLp 2 fun j => hat N ω (Fin.succ j) - gam j)
      atTop Y (fun _ => Pr) P' := by
  have hi : Integrable (T 0) Pr := h2.integrable (by norm_num)
  have hpos : 0 < ∫ ω, T 0 ω ∂Pr := by
    rw [integral_pos_iff_support_of_nonneg_ae (h.pos.mono fun _ h => le_of_lt h) hi]
    have : Function.support (T 0) =ᵐ[Pr] univ := by
      filter_upwards [h.pos] with ω hω
      exact iff_of_true (ne_of_gt hω : T 0 ω ≠ 0) trivial
    rw [measure_congr this, measure_univ]; exact one_pos
  set t0 := log (∫ ω, T 0 ω ∂Pr) with ht0
  have hm : ∫ ω, T 0 ω ∂Pr = exp t0 := (exp_log hpos).symm
  have hem : Measurable fun t : ℝ => t * exp (-t0) - 1 := by fun_prop
  have hone : exp t0 * exp (-t0) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
  have he2 : MemLp (fun ω => T 0 ω * exp (-t0) - 1) 2 Pr := (h2.mul_const _).sub (memLp_const 1)
  have he0 : ∫ ω, (T 0 ω * exp (-t0) - 1) ∂Pr = 0 := by
    rw [integral_sub (hi.mul_const _) (integrable_const _), integral_mul_const, hm, hone]; simp
  have hk : ∫ ω, (T 0 ω * exp (-t0) - 1) ^ 2 ∂Pr = Var[T 0; Pr] / (∫ ω, T 0 ω ∂Pr) ^ 2 := by
    rw [variance_eq_integral h2.aemeasurable, hm, ← integral_div]
    congr 1; funext ω
    have h3 : T 0 ω * exp (-t0) - 1 = (T 0 ω - exp t0) / exp t0 := by rw [exp_neg]; field_simp
    rw [h3, div_pow]
  obtain ⟨M, hM⟩ := all_bounded h
  have hpos' := all_units h (q := fun y => 0 < y.2) (measurableSet_lt measurable_const measurable_snd) h.pos
  have key := error_goes_normal h hem he2 he0 hk (d := fun N ω => hat N ω - Fin.cons t0 gam)
    (fun N => (hmeas N).sub_const _) ?_ hY
  · refine key.congr (fun N => ?_) (Eventually.of_forall fun _ => rfl)
    exact Eventually.of_forall fun ω => by simp
  filter_upwards [hs, two_laws_means_arrive h gam hi hm, means_arrive h hi hm, hM, hpos',
    ratios_mean h hi hm] with ω hsω harr hmeans hu hT hr1
  have hrpos : ∀ k, 0 < T k ω * exp (-t0) := fun k => mul_pos (hT k) (exp_pos _)
  have hage : (fun k => ageAt gam T Z k ω) =
      ageOf (Fin.cons t0 gam) (fun k => T k ω * exp (-t0)) fun k => Z k ω :=
    funext fun k => ageAt_eq h gam t0 k ω
  have hlim := harr.2 _ hsω
  rw [hage] at hsω
  -- how far the matrix is from its limit
  set c : ℕ → ℝ := fun N => ∑ i, ∑ j,
    |bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j - second Pr Z i j| with hc
  have hc0 : Tendsto c atTop (𝓝 0) := by
    have h3 : ∀ i j, Tendsto (fun N => |bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j -
        second Pr Z i j|) atTop (𝓝 0) := fun i j => by
      simpa using ((hmeans.1 i j).sub_const (second Pr Z i j)).abs
    have := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) =>
      tendsto_finsetSum Finset.univ fun j (_ : j ∈ Finset.univ) => h3 i j
    simpa using this
  have hcle : ∀ N i j, |bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j - second Pr Z i j| ≤
      c N := fun N i j =>
    (Finset.single_le_sum (f := fun j => |bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j -
        second Pr Z i j|) (fun _ _ => abs_nonneg _) (Finset.mem_univ j)).trans
      (Finset.single_le_sum (f := fun i => ∑ j, |bendOf (fun k => T k ω * exp (-t0)) (fun k => Z k ω) N i j -
        second Pr Z i j|) (fun _ _ => Finset.sum_nonneg fun _ _ => abs_nonneg _) (Finset.mem_univ i))
  -- the distance, and how it is held by the right side
  set n1 : ℕ → ℝ := fun N => ‖hat N ω - Fin.cons t0 gam‖ with hn1
  have hn0 : Tendsto n1 atTop (𝓝 0) := tendsto_iff_norm_sub_tendsto_zero.mp hlim
  obtain ⟨l, hl, hbend⟩ := bends_at_last (second_posDef h) hmeans.1
  set G : ℕ → ℝ := fun N => ∑ i, |meanOf (fun k => (T k ω * exp (-t0) - 1) * withOne (Z k ω) i) N| with hG
  have hG0 : Tendsto G atTop (𝓝 0) := by
    have := tendsto_finsetSum Finset.univ fun i (_ : i ∈ Finset.univ) => (hmeans.2 i).abs
    simpa using this
  have hsmall : ∀ᶠ N in atTop, ((p : ℝ) + 1) * M * ((p + 1) * G N) < l / 2 := by
    have : Tendsto (fun N => ((p : ℝ) + 1) * M * ((p + 1) * G N)) atTop (𝓝 0) := by
      simpa using (hG0.const_mul ((p : ℝ) + 1)).const_mul (((p : ℝ) + 1) * M)
    exact this.eventually (gt_mem_nhds (half_pos hl))
  -- what is left over, as a share of it
  let s : ℕ → ℝ := fun N => ((p + 1) * c N + M * (((p + 1) * M) ^ 2 * n1 N * exp ((p + 1) * M * n1 N)) *
    meanOf (fun k => T k ω * exp (-t0)) N) * (2 * (p + 1) / l)
  refine ⟨s, ?_, ?_⟩
  · have h3 : Tendsto (fun N => exp (((p : ℝ) + 1) * M * n1 N)) atTop (𝓝 (exp (((p : ℝ) + 1) * M * 0))) :=
      (continuous_exp.tendsto _).comp (hn0.const_mul _)
    have h4 := ((hc0.const_mul ((p : ℝ) + 1)).add ((((hn0.const_mul ((((p : ℝ) + 1) * M) ^ 2)).mul h3).const_mul
      M).mul hr1)).mul_const (2 * ((p : ℝ) + 1) / l)
    simpa using h4
  · filter_upwards [hsω, hbend, hsmall] with N hN hbN hsN i
    have h5 := close hrpos hu hbN (G := G N)
      (fun i => Finset.single_le_sum
        (f := fun i => |meanOf (fun k => (T k ω * exp (-t0) - 1) * withOne (Z k ω) i) N|)
        (fun j _ => abs_nonneg _) (Finset.mem_univ i)) hN
    have h6 : n1 N ≤ 2 * (p + 1) / l * G N := by
      have h7 : n1 N * (l / 2) ≤ (p + 1) * G N :=
        (mul_le_mul_of_nonneg_left (by linarith) (norm_nonneg _)).trans h5
      rw [div_mul_eq_mul_div, le_div_iff₀ hl]; linarith
    have h8 := left_over hrpos hu hN (hcle N) i
    refine h8.trans ?_
    have hM0 : 0 ≤ M := (abs_nonneg _).trans (hu 0 0)
    have hc1 : 0 ≤ c N := (abs_nonneg _).trans (hcle N 0 0)
    have hr0 : 0 ≤ meanOf (fun k => T k ω * exp (-t0)) N :=
      div_nonneg (Finset.sum_nonneg fun k _ => (hrpos k).le) (Nat.cast_nonneg N)
    have hn1N : 0 ≤ n1 N := norm_nonneg _
    calc _ ≤ ((p + 1) * c N + M * (((p + 1) * M) ^ 2 * n1 N * exp ((p + 1) * M * n1 N)) *
          meanOf (fun k => T k ω * exp (-t0)) N) * (2 * (p + 1) / l * G N) := by gcongr
      _ = s N * G N := by simp only [s]; ring

end Surpyval.TwoLawsMeansNormal

#print axioms Surpyval.TwoLawsMeansNormal.two_laws_means_normal
