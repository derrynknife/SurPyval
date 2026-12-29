import SurpyvalProofs.TwoLawsMeans
import SurpyvalProofs.TwoLawsShape

/-!
# A LogLogistic without a variance

Theorem 4 (b) of `docs/proofs/regressions_by_moments_two_laws.rst`: if `T` is LogLogistic with a shape above 1
and at most 2, the variance of the ratios grows without limit with the sample, and the shape by moments goes to 2.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Matrix
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape
open Surpyval.TwoLawsSample Surpyval.TwoLawsMeans Surpyval.TwoLawsMoments Surpyval.TwoLawsShape

namespace Surpyval.TwoLawsInfinite

variable {Ω : Type*} [MeasurableSpace Ω] {Pr : Measure Ω} [IsProbabilityMeasure Pr]

/-- The mean of numbers that are independent and alike, not below 0 and without a finite mean, grows without
limit. -/
theorem large_numbers_infinite {Y : ℕ → Ω → ℝ} (hm : AEMeasurable (Y 0) Pr)
    (hind : Pairwise fun i j => IndepFun (Y i) (Y j) Pr) (hid : ∀ k, IdentDistrib (Y k) (Y 0) Pr Pr)
    (h0 : ∀ᵐ ω ∂Pr, 0 ≤ Y 0 ω) (hinf : ¬Integrable (Y 0) Pr) :
    ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => Y k ω) atTop atTop := by
  have hcut : ∀ K : ℕ, Measurable fun y : ℝ => min y K := fun K => measurable_id.min measurable_const
  have hint : ∀ K : ℕ, Integrable (fun ω => min (Y 0 ω) K) Pr := by
    intro K
    refine Integrable.of_bound ((hcut K).comp_aemeasurable hm).aestronglyMeasurable K ?_
    filter_upwards [h0] with ω hω
    rw [norm_of_nonneg (le_min hω (Nat.cast_nonneg K))]
    exact min_le_right _ _
  -- the means of the cut numbers have no limit
  have hgrow : ∀ B : ℝ, ∃ K : ℕ, B < ∫ ω, min (Y 0 ω) K ∂Pr := by
    intro B
    by_contra hcon
    push Not at hcon
    refine hinf ?_
    refine ⟨hm.aestronglyMeasurable, ?_⟩
    have hlim : ∀ᵐ ω ∂Pr, Tendsto (fun K : ℕ => min (Y 0 ω) K) atTop (𝓝 (Y 0 ω)) :=
      Eventually.of_forall fun ω => tendsto_const_nhds.congr' (by
        filter_upwards [eventually_ge_atTop ⌈Y 0 ω⌉₊] with K hK
        exact (min_eq_left ((Nat.le_ceil _).trans (Nat.cast_le.mpr hK))).symm)
    have hle : ∀ K : ℕ, ∫⁻ ω, ‖min (Y 0 ω) K‖ₑ ∂Pr ≤ ENNReal.ofReal B := by
      intro K
      have hpos : 0 ≤ᵐ[Pr] fun ω => min (Y 0 ω) (K : ℝ) := by
        filter_upwards [h0] with ω hω using le_min hω (Nat.cast_nonneg K)
      rw [lintegral_congr_ae (g := fun ω => ENNReal.ofReal (min (Y 0 ω) K)) (by
        filter_upwards [hpos] with ω hω using enorm_of_nonneg hω),
        ← ofReal_integral_eq_lintegral_ofReal (hint K) hpos]
      exact ENNReal.ofReal_le_ofReal (hcon K)
    have hfatou : ∫⁻ ω, ‖Y 0 ω‖ₑ ∂Pr ≤ liminf (fun K : ℕ => ∫⁻ ω, ‖min (Y 0 ω) K‖ₑ ∂Pr) atTop := by
      refine le_trans (le_of_eq ?_) (lintegral_liminf_le' fun K => ((hint K).aemeasurable).enorm)
      refine lintegral_congr_ae ?_
      filter_upwards [hlim] with ω hω
      exact (((continuous_enorm.tendsto _).comp hω).liminf_eq).symm
    refine lt_of_le_of_lt hfatou ?_
    refine lt_of_le_of_lt (liminf_le_of_frequently_le' (Eventually.of_forall hle).frequently) ENNReal.ofReal_lt_top
  have hall : ∀ᵐ ω ∂Pr, ∀ K : ℕ, Tendsto (meanOf fun k => min (Y k ω) K) atTop
      (𝓝 (∫ ω, min (Y 0 ω) K ∂Pr)) := ae_all_iff.mpr fun K =>
    strong_law_ae_real (fun k ω => min (Y k ω) K) (hint K)
      (fun _ _ hij => (hind hij).comp (hcut K) (hcut K)) fun k => (hid k).comp (hcut K)
  filter_upwards [hall] with ω hω
  rw [tendsto_atTop]
  intro B
  obtain ⟨K, hK⟩ := hgrow B
  filter_upwards [(hω K).eventually (lt_mem_nhds hK)] with N hN
  exact hN.le.trans (meanOf_mono (fun k => min_le_left _ _) N)

/-! ## The variance of the ratios of the sample -/

section
variable {p : ℕ} {truth theta : Fin (p + 1) → ℝ} {r : ℕ → ℝ} {z : ℕ → Fin p → ℝ} {N : ℕ}

/-- the variance `V` of the ratios of the first `N` units -/
noncomputable def varianceFirst (x : ℕ → ℝ) (z : ℕ → Fin p → ℝ) (N : ℕ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  ratioVariance (fun _ : Fin N => (1 : ℝ)) (fun k : Fin N => x k) (fun k : Fin N => z k) theta

lemma varianceFirst_eq (hN : 0 < N) (hs : SolvesFirst (ageOf truth r z) z N theta) :
    varianceFirst (ageOf truth r z) z N theta =
      meanOf (fun k => (r k * exp (-(withOne (z k) ⬝ᵥ (theta - truth)))) ^ 2) N - 1 := by
  have hN' : (0 : ℝ) < N := Nat.cast_pos.mpr hN
  set q := fun k => r k * exp (-(withOne (z k) ⬝ᵥ (theta - truth))) with hq
  have h1 : ∑ k ∈ Finset.range N, q k = N := by
    have h := solves_iff.mp hs 0
    have h0 : ∀ k, withOne (z k) 0 = 1 := fun k => rfl
    simp only [h0, mul_one, Finset.sum_sub_distrib, Finset.sum_const, Finset.card_range,
      nsmul_eq_mul] at h
    exact sub_eq_zero.mp h
  rw [varianceFirst, ratioVariance]
  simp only [ratio_ageOf, one_mul, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul,
    mul_one]
  rw [Fin.sum_univ_eq_sum_range (fun k => (q k - 1) ^ 2) N, meanOf]
  have h2 : ∑ k ∈ Finset.range N, (q k - 1) ^ 2 =
      ∑ k ∈ Finset.range N, q k ^ 2 - 2 * ∑ k ∈ Finset.range N, q k + N := by
    rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
    have : (N : ℝ) = ∑ _k ∈ Finset.range N, (1 : ℝ) := by simp
    conv_rhs => rw [this]
    rw [← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun k _ => by ring
  have h3 : ∀ k, (r k * exp (-(withOne (z k) ⬝ᵥ (theta - truth)))) ^ 2 = q k ^ 2 := fun k => rfl
  simp only [h3]
  rw [h2, h1]; field_simp; ring

/-- If the squares of the ages have no limit in the mean, neither has the variance of the ratios. -/
lemma variance_grows {theta : ℕ → Fin (p + 1) → ℝ} {M : ℝ} (hz : ∀ k i, |withOne (z k) i| ≤ M)
    (hs : ∀ᶠ N in atTop, SolvesFirst (ageOf truth r z) z N (theta N))
    (hlim : Tendsto theta atTop (𝓝 truth)) (hsq : Tendsto (meanOf fun k => r k ^ 2) atTop atTop) :
    Tendsto (fun N => varianceFirst (ageOf truth r z) z N (theta N)) atTop atTop := by
  have hM : 0 ≤ M := (abs_nonneg _).trans (hz 0 0)
  set c := exp (-(2 * ((p + 1) * M))) with hc
  have h1 : Tendsto (fun N => c * meanOf (fun k => r k ^ 2) N - 1) atTop atTop :=
    tendsto_atTop_add_const_right _ _ (hsq.const_mul_atTop (exp_pos _))
  refine tendsto_atTop_mono' _ ?_ h1
  have h2 : ∀ᶠ N in atTop, ‖theta N - truth‖ < 1 := by
    have := (tendsto_iff_norm_sub_tendsto_zero.mp hlim).eventually (gt_mem_nhds one_pos)
    exact this
  filter_upwards [hs, h2, eventually_gt_atTop 0] with N hsN h3 hN
  rw [varianceFirst_eq hN hsN]
  refine sub_le_sub_right ?_ 1
  rw [← meanOf_mul]
  refine meanOf_mono (fun k => ?_) N
  have h4 := dot_le (withOne (z k)) (theta N - truth) (hz k)
  have h5 : withOne (z k) ⬝ᵥ (theta N - truth) ≤ (p + 1) * M := by
    have : ((p : ℝ) + 1) * M * ‖theta N - truth‖ ≤ (p + 1) * M * 1 := by gcongr
    linarith [le_abs_self (withOne (z k) ⬝ᵥ (theta N - truth))]
  have h6 : (r k * exp (-(withOne (z k) ⬝ᵥ (theta N - truth)))) ^ 2 =
      exp (-(2 * (withOne (z k) ⬝ᵥ (theta N - truth)))) * r k ^ 2 := by
    rw [mul_pow, ← exp_nat_mul]; push_cast; ring_nf
  rw [h6, hc]
  gcongr

end

/-! ## The shape by moments when the variance grows -/

lemma shape_to_two {a b m V : ℕ → ℝ} (hV : Tendsto V atTop atTop)
    (h : ∀ᶠ N in atTop, 0 < m N ∧ HasMoments (a N) (b N) (m N) (V N)) : Tendsto b atTop (𝓝 2) := by
  -- the angle `w = π / b` goes to a right one
  have hw : Tendsto (fun N => π / b N) atTop (𝓝 (π / 2)) := by
    rw [Metric.tendsto_atTop']
    intro e he
    set d := min e (π / 4) with hd
    have hd0 : 0 < d := lt_min he (by positivity)
    have hd1 : d ≤ π / 4 := min_le_right _ _
    have hs : 0 < sin d := sin_pos_of_pos_of_lt_pi hd0 (by linarith [pi_pos])
    have h1 := h.and (hV.eventually (eventually_ge_atTop (1 / sin d)))
    obtain ⟨n, hn⟩ := eventually_atTop.mp h1
    refine ⟨n, fun N hN => ?_⟩
    obtain ⟨⟨hm, hq⟩, hVN⟩ := hn N hN.le
    obtain ⟨w, h0, hw, ht, hb, -⟩ := (two_laws_moments_iff hm).mp hq
    have hbw : π / b N = w := by rw [hb]; field_simp
    rw [hbw, Real.dist_eq, abs_sub_comm, abs_of_pos (by linarith)]
    by_contra hcon
    push Not at hcon
    have h2 : w ≤ π / 2 - d := by linarith [min_le_left e (π / 4)]
    have h3 : sin d ≤ cos w := by
      rw [← cos_pi_div_two_sub d]
      exact cos_le_cos_of_nonneg_of_le_pi h0.le (by linarith [pi_pos]) h2
    have h4 : tan w / w ≤ 1 / sin d := by
      rw [tan_eq_sin_div_cos, div_div, div_le_div_iff₀ (by have := hs.trans_le h3; positivity) hs]
      have h5 := sin_le h0.le
      have h6 := mul_le_mul h5 h3 hs.le h0.le
      linarith
    linarith
  have h1 : Tendsto (fun N => π / (π / b N)) atTop (𝓝 (π / (π / 2))) :=
    tendsto_const_nhds.div hw (by positivity)
  have h2 : π / (π / 2) = 2 := by field_simp
  rw [h2] at h1
  refine h1.congr fun N => ?_
  rcases eq_or_ne (b N) 0 with h3 | h3
  · simp [h3]
  · field_simp

/-! ## Theorem 4 (b) -/

/-- `T` has the law of a LogLogistic: its chances are those of the density. -/
def IsLogLogistic (Pr : Measure Ω) (T : Ω → ℝ) (alpha beta : ℝ) : Prop :=
  Pr.map T = (volume.restrict (Ioi 0)).withDensity fun x => ENNReal.ofReal (logLogisDens alpha beta x)

lemma logLogisDens_meas (alpha beta : ℝ) : Measurable (logLogisDens alpha beta) := by
  unfold logLogisDens; fun_prop

lemma dens_nonneg {alpha beta x : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hx : 0 < x) :
    0 ≤ logLogisDens alpha beta x := by unfold logLogisDens; positivity

omit [IsProbabilityMeasure Pr] in
lemma moment_of_law {T : Ω → ℝ} {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hT : AEMeasurable T Pr) (hl : IsLogLogistic Pr T alpha beta) (k : ℕ) :
    (Integrable (fun ω => T ω ^ k) Pr ↔ (k : ℝ) < beta) ∧
      ∫ ω, T ω ^ k ∂Pr = ∫ x in Ioi 0, x ^ k * logLogisDens alpha beta x := by
  have hpow : AEStronglyMeasurable (fun x : ℝ => x ^ k) (Pr.map T) := by fun_prop
  have hnn : ∀ᵐ x ∂(volume.restrict (Ioi (0 : ℝ))),
      (ENNReal.ofReal (logLogisDens alpha beta x)).toReal • x ^ k = x ^ k * logLogisDens alpha beta x := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    rw [ENNReal.toReal_ofReal (dens_nonneg ha hb hx), smul_eq_mul, mul_comm]
  have hfin : ∀ᵐ x ∂(volume.restrict (Ioi (0 : ℝ))), ENNReal.ofReal (logLogisDens alpha beta x) < ⊤ :=
    Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  have hmeas := (logLogisDens_meas alpha beta).ennreal_ofReal
  constructor
  · have h1 : Integrable (fun ω => T ω ^ k) Pr ↔ Integrable (fun x : ℝ => x ^ k) (Pr.map T) :=
      (integrable_map_measure hpow hT).symm
    rw [h1, hl, integrable_withDensity_iff_integrable_smul' hmeas hfin, integrable_congr hnn]
    exact moment_integrable_iff ha hb k
  · rw [← integral_map hT hpow, hl, integral_withDensity_eq_integral_toReal_smul hmeas hfin,
      integral_congr_ae hnn]

/-- **Theorem 4 (b)** of regressions_by_moments_two_laws.rst: if `T` is LogLogistic with a shape above 1 and at
most 2, then with probability 1 the variance of the ratios grows without limit, and the shape by moments goes
to 2. -/
theorem two_laws_shape_to_two {p : ℕ} {T : ℕ → Ω → ℝ} {Z : ℕ → Ω → Fin p → ℝ} (h : RandomSample Pr T Z)
    (gam : Fin p → ℝ) {alpha beta : ℝ} (ha : 0 < alpha) (h1 : 1 < beta) (h2 : beta ≤ 2)
    (hl : IsLogLogistic Pr (T 0) alpha beta) :
    ∀ᵐ ω ∂Pr, ∀ theta : ℕ → Fin (p + 1) → ℝ,
      (∀ᶠ N in atTop, SolvesFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (theta N)) →
        Tendsto (fun N => varianceFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (theta N))
          atTop atTop ∧
        ∀ a b m : ℕ → ℝ, (∀ᶠ N in atTop, 0 < m N ∧ HasMoments (a N) (b N) (m N)
            (varianceFirst (fun k => ageAt gam T Z k ω) (fun k => Z k ω) N (theta N))) →
          Tendsto b atTop (𝓝 2) := by
  have hb : 0 < beta := by linarith
  have hT := T_meas h
  have m1 := moment_of_law ha hb hT hl 1
  have m2 := moment_of_law ha hb hT hl 2
  simp only [pow_one] at m1
  have hi : Integrable (T 0) Pr := m1.1.mpr (by push_cast; exact h1)
  have hpos : 0 < ∫ ω, T 0 ω ∂Pr := by
    rw [integral_pos_iff_support_of_nonneg_ae (h.pos.mono fun _ h => le_of_lt h) hi]
    have : Function.support (T 0) =ᵐ[Pr] univ := by
      filter_upwards [h.pos] with ω hω
      exact iff_of_true (ne_of_gt hω : T 0 ω ≠ 0) trivial
    rw [measure_congr this, measure_univ]; exact one_pos
  set t0 := log (∫ ω, T 0 ω ∂Pr) with ht0
  have hm : ∫ ω, T 0 ω ∂Pr = exp t0 := (exp_log hpos).symm
  -- the squares have no mean
  have hsq : ∀ᵐ ω ∂Pr, Tendsto (meanOf fun k => (T k ω * exp (-t0)) ^ 2) atTop atTop := by
    have hf : Measurable fun y : (Fin p → ℝ) × ℝ => (y.2 * exp (-t0)) ^ 2 := by fun_prop
    refine large_numbers_infinite (Y := fun k ω => (T k ω * exp (-t0)) ^ 2)
      ((hT.mul_const _).pow_const 2) (fun i j hij => (h.units.indepFun hij).comp hf hf)
      (fun k => (h.alike k).comp hf) (Eventually.of_forall fun _ => sq_nonneg _) fun hcon => ?_
    have h3 := hcon.mul_const (exp t0 ^ 2)
    have h4 : (fun ω => (T 0 ω * exp (-t0)) ^ 2 * exp t0 ^ 2) = fun ω => T 0 ω ^ 2 := by
      funext ω
      have : exp (-t0) * exp t0 = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
      rw [← mul_pow, mul_assoc, this, mul_one]
    rw [h4] at h3
    have := m2.1.mp h3
    push_cast at this; linarith
  obtain ⟨M, hM⟩ := h.bounded
  have hbd := all_units h (q := fun y => ∀ i, |y.1 i| ≤ M) (by
    have : {y : (Fin p → ℝ) × ℝ | ∀ i, |y.1 i| ≤ M} = ⋂ i, {y | |y.1 i| ≤ M} := by ext; simp
    rw [this]
    exact MeasurableSet.iInter fun i => measurableSet_le
      (((measurable_pi_apply i).comp measurable_fst).abs) measurable_const) hM
  filter_upwards [two_laws_means_arrive h gam hi hm, hsq, hbd] with ω harr hsqω hZ theta hs
  have hage : (fun k => ageAt gam T Z k ω) =
      ageOf (Fin.cons t0 gam) (fun k => T k ω * exp (-t0)) fun k => Z k ω :=
    funext fun k => ageAt_eq h gam t0 k ω
  have hlim := harr.2 theta hs
  have hu : ∀ k i, |withOne (Z k ω) i| ≤ max 1 M := by
    intro k i
    refine Fin.cases ?_ (fun j => ?_) i
    · simp [withOne]
    · simpa [withOne] using (hZ k j).trans (le_max_right 1 M)
  rw [hage] at hs ⊢
  have hgrow := variance_grows hu hs hlim hsqω
  exact ⟨hgrow, fun a b m hab => shape_to_two hgrow hab⟩

end Surpyval.TwoLawsInfinite

#print axioms Surpyval.TwoLawsInfinite.two_laws_shape_to_two
#print axioms Surpyval.TwoLawsInfinite.large_numbers_infinite
