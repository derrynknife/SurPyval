import SurpyvalProofs.TwoLawsInfinite
import SurpyvalProofs.TwoLawsLogsNormal
import SurpyvalProofs.TwoLawsMeansNormal

/-!
# The table of Theorem 5

The numbers `kappa` of Theorem 5 of `docs/proofs/regressions_by_moments_two_laws.rst`, for a LogNormal and a
LogLogistic, from the means and from the logs, and that those of the logs are the smaller ones.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory
open Surpyval.TwoLawsMoments Surpyval.TwoLawsInfinite Surpyval.TwoLawsShape

namespace Surpyval.TwoLawsKappa

/-! ## The mean and the variance of a Logistic, as integrals over `y = e^w` -/

/-- `(y^(s/2) - y^(-s/2)) / s`, which goes to `log y` -/
noncomputable def near (s y : ℝ) : ℝ := (y ^ (s / 2) - y ^ (-(s / 2))) / s

lemma near_tendsto {y : ℝ} (hy : 0 < y) : Tendsto (fun s => near s y) (𝓝[≠] 0) (𝓝 (log y)) := by
  have h1 : HasDerivAt (fun s : ℝ => y ^ (s / 2) - y ^ (-(s / 2))) (log y) 0 := by
    have h2 : HasDerivAt (fun s : ℝ => s / 2) (1 / 2) 0 := (hasDerivAt_id 0).div_const 2
    have h3 := (h2.const_rpow hy).sub (h2.neg.const_rpow hy)
    refine h3.congr_deriv ?_
    simp; ring
  have h4 := hasDerivAt_iff_tendsto_slope.mp h1
  refine h4.congr fun s => ?_
  simp [slope, near, div_eq_inv_mul]

lemma near_sq {s y : ℝ} (hy : 0 < y) : near s y ^ 2 = (y ^ s + y ^ (-s) - 2) / s ^ 2 := by
  have h1 : y ^ (s / 2) * y ^ (s / 2) = y ^ s := by rw [← rpow_add hy]; ring_nf
  have h2 : y ^ (-(s / 2)) * y ^ (-(s / 2)) = y ^ (-s) := by rw [← rpow_add hy]; ring_nf
  have h3 : y ^ (s / 2) * y ^ (-(s / 2)) = 1 := by rw [← rpow_add hy]; simp
  rw [near, div_pow]; congr 1; nlinarith

lemma gap_le (u : ℝ) : |exp u - exp (-u)| ≤ 2 * |u| * exp |u| := by
  have key : ∀ v : ℝ, 0 ≤ v → |exp v - exp (-v)| ≤ 2 * v * exp v := by
    intro v hv
    have h1 := add_one_le_exp (-v)
    have h2 : exp v * exp (-v) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
    have h3 := one_le_exp hv
    have h4 : exp (-v) ≤ exp v := exp_le_exp.mpr (by linarith)
    rw [abs_of_nonneg (by linarith)]
    nlinarith [exp_pos v, exp_pos (-v)]
  rcases le_or_gt 0 u with h | h
  · rw [abs_of_nonneg h]; exact key u h
  · have := key (-u) (by linarith)
    rw [neg_neg, abs_sub_comm] at this
    rw [abs_of_neg h]; exact this

/-- What holds both `near` and its square, for small `s`. -/
lemma near_le {s y : ℝ} (hs : 0 < s) (h1 : s ≤ 1 / 4) (hy : 0 < y) :
    near s y ^ 2 ≤ 32 * (y ^ (1 / 2 : ℝ) + y ^ (-(1 / 2) : ℝ)) := by
  set L := |log y| with hL
  have hL0 : 0 ≤ L := abs_nonneg _
  have h2 : |near s y| ≤ L * exp (s * L / 2) := by
    have h3 : near s y = (exp (s / 2 * log y) - exp (-(s / 2 * log y))) / s := by
      rw [near, rpow_def_of_pos hy, rpow_def_of_pos hy]; ring_nf
    have h4 := gap_le (s / 2 * log y)
    have h5 : |s / 2 * log y| = s / 2 * L := by rw [abs_mul, abs_of_pos (by positivity)]
    rw [h5] at h4
    rw [h3, abs_div, abs_of_pos hs, div_le_iff₀ hs]
    calc _ ≤ _ := h4
      _ = _ := by ring_nf
  have h6 : near s y ^ 2 ≤ L ^ 2 * exp (L / 4) := by
    rw [← sq_abs]
    calc |near s y| ^ 2 ≤ (L * exp (s * L / 2)) ^ 2 := by gcongr
      _ = L ^ 2 * exp (s * L) := by rw [mul_pow, ← exp_natCast_mul]; push_cast; ring_nf
      _ ≤ _ := by gcongr; nlinarith
  have h7 : L ^ 2 ≤ 32 * exp (L / 4) := by
    have := quadratic_le_exp_of_nonneg (by positivity : 0 ≤ L / 4)
    nlinarith
  have h8 : exp (L / 2) ≤ y ^ (1 / 2 : ℝ) + y ^ (-(1 / 2) : ℝ) := by
    rw [rpow_def_of_pos hy, rpow_def_of_pos hy, hL]
    rcases le_or_gt 0 (log y) with h | h
    · rw [abs_of_nonneg h]
      have := exp_pos (log y * -(1 / 2))
      have h9 : log y / 2 = log y * (1 / 2) := by ring
      rw [h9]; linarith
    · rw [abs_of_neg h]
      have := exp_pos (log y * (1 / 2))
      have h9 : -log y / 2 = log y * -(1 / 2) := by ring
      rw [h9]; linarith
  calc near s y ^ 2 ≤ 32 * exp (L / 4) * exp (L / 4) := h6.trans (by gcongr)
    _ = 32 * exp (L / 2) := by rw [mul_assoc, ← exp_add]; ring_nf
    _ ≤ _ := by gcongr

/-- `J(s) = π s / sin (π s)`, the mean of `y^s`. -/
lemma share_sin {s : ℝ} (h0 : 0 < s) (h1 : s < 1) :
    ∫ y in Ioi (0 : ℝ), y ^ s / (1 + y) ^ 2 = π * s / sin (π * s) ∧
      ∫ y in Ioi (0 : ℝ), y ^ (-s) / (1 + y) ^ 2 = π * s / sin (π * s) := by
  have e1 := (share_moment (s := s) (by linarith) h1).2
  have e2 := (share_moment (s := -s) (by linarith) (by linarith)).2
  have h2 : Gamma (1 + s) * Gamma (1 - s) = π * s / sin (π * s) := by
    rw [add_comm, Gamma_add_one h0.ne', mul_assoc, Gamma_mul_Gamma_one_sub]; ring
  refine ⟨by rw [e1, h2], ?_⟩
  rw [e2, sub_neg_eq_add, ← sub_eq_add_neg, mul_comm, h2]

lemma mass_one : IntegrableOn (fun y : ℝ => 1 / (1 + y) ^ 2) (Ioi 0) ∧
    ∫ y in Ioi (0 : ℝ), 1 / (1 + y) ^ 2 = 1 := by
  have h := share_moment (s := 0) (by norm_num) (by norm_num)
  simpa using h

lemma right_ne : Ioi (0 : ℝ) ⊆ {0}ᶜ := fun _ hx => ne_of_gt hx

lemma ratio_limit : Tendsto (fun s : ℝ => 2 * (π * s / sin (π * s) - 1) / s ^ 2) (𝓝[>] 0)
    (𝓝 (π ^ 2 / 3)) := by
  -- `(x - sin x) / x³ → 1/6` and `sin x / x → 1`
  have h1 : Tendsto (fun x : ℝ => (x - sin x) / x ^ 3) (𝓝[>] 0) (𝓝 (1 / 6)) := by
    rw [tendsto_iff_norm_sub_tendsto_zero]
    have h2 : Tendsto (fun x : ℝ => x) (𝓝[>] 0) (𝓝 0) := tendsto_nhdsWithin_of_tendsto_nhds tendsto_id
    refine squeeze_zero' (Eventually.of_forall fun x => norm_nonneg _) ?_ h2
    filter_upwards [Ioo_mem_nhdsGT (one_pos : (0 : ℝ) < 1)] with x hx
    have h3 := sin_bound (x := x) (by rw [abs_of_pos hx.1]; exact hx.2.le)
    rw [abs_of_pos hx.1] at h3
    have h4 : (x - sin x) / x ^ 3 - 1 / 6 = -(sin x - (x - x ^ 3 / 6)) / x ^ 3 := by
      have := hx.1.ne'; field_simp; ring
    rw [h4, norm_div, norm_neg, norm_eq_abs, norm_eq_abs, abs_of_pos (pow_pos hx.1 3),
      div_le_iff₀ (pow_pos hx.1 3)]
    have h5 : x ^ 5 / 100 ≤ x * x ^ 3 := by nlinarith [pow_pos hx.1 4, pow_pos hx.1 5, hx.2]
    linarith
  have h6 : Tendsto (fun x : ℝ => sin x / x) (𝓝[>] 0) (𝓝 1) := by
    have := (hasDerivAt_sin 0).tendsto_slope.mono_left (nhdsWithin_mono 0 right_ne)
    simp only [cos_zero] at this
    refine this.congr fun x => ?_
    simp [slope, div_eq_inv_mul]
  have h7 : Tendsto (fun s : ℝ => π * s) (𝓝[>] 0) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Tendsto (fun s : ℝ => π * s) (𝓝 0) (𝓝 (π * 0)) := (continuous_const_mul π).tendsto 0
      rw [mul_zero] at this
      exact tendsto_nhdsWithin_of_tendsto_nhds this
    · filter_upwards [self_mem_nhdsWithin] with s hs using mul_pos pi_pos hs
  have h8 := (((h1.comp h7).div (h6.comp h7) one_ne_zero).const_mul (2 * π ^ 2))
  have h9 : 2 * π ^ 2 * (1 / 6 / 1) = π ^ 2 / 3 := by ring
  rw [h9] at h8
  refine h8.congr' ?_
  filter_upwards [Ioo_mem_nhdsGT (by norm_num : (0 : ℝ) < 1)] with s hs
  have hx : 0 < π * s := mul_pos pi_pos hs.1
  have hsin : 0 < sin (π * s) := sin_pos_of_pos_of_lt_pi hx (by nlinarith [pi_pos, hs.2])
  have := hs.1
  show 2 * π ^ 2 * ((π * s - sin (π * s)) / (π * s) ^ 3 / (sin (π * s) / (π * s))) = _
  field_simp

/-- The mean of `log y` is 0 and that of its square `π² / 3`: the moments of a standard Logistic. -/
lemma logistic_moments : IntegrableOn (fun y : ℝ => log y ^ 2 / (1 + y) ^ 2) (Ioi 0) ∧
    ∫ y in Ioi (0 : ℝ), log y ^ 2 / (1 + y) ^ 2 = π ^ 2 / 3 ∧
    ∫ y in Ioi (0 : ℝ), log y / (1 + y) ^ 2 = 0 := by
  set mu := (volume : Measure ℝ).restrict (Ioi 0) with hmu
  let s : ℕ → ℝ := fun k => 1 / ((k : ℝ) + 4)
  have s0 : ∀ k, 0 < s k := fun k => by positivity
  have s1 : ∀ k, s k ≤ 1 / 4 := fun k =>
    one_div_le_one_div_of_le (by norm_num) (by linarith [Nat.cast_nonneg (α := ℝ) k])
  have slim : Tendsto s atTop (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, Eventually.of_forall s0⟩
    exact tendsto_const_nhds.div_atTop (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)
  have ne : ∀ {r : ℝ}, 0 < r → r < 1 → IntegrableOn (fun y : ℝ => y ^ r / (1 + y) ^ 2) (Ioi 0) ∧
      IntegrableOn (fun y : ℝ => y ^ (-r) / (1 + y) ^ 2) (Ioi 0) := fun {r} h0 h1 =>
    ⟨(share_moment (by linarith) h1).1, (share_moment (by linarith) (by linarith)).1⟩
  let bd : ℝ → ℝ := fun y => 33 * (y ^ (1 / 2 : ℝ) / (1 + y) ^ 2 + y ^ (-(1 / 2) : ℝ) / (1 + y) ^ 2)
  obtain ⟨b1, b2⟩ := ne (r := 1 / 2) (by norm_num) (by norm_num)
  have ibd : Integrable bd mu := (b1.add b2).const_mul 33
  have meas1 : ∀ k, AEStronglyMeasurable (fun y => near (s k) y / (1 + y) ^ 2) mu := fun k =>
    Measurable.aestronglyMeasurable (by unfold near; fun_prop)
  have meas2 : ∀ k, AEStronglyMeasurable (fun y => near (s k) y ^ 2 / (1 + y) ^ 2) mu := fun k =>
    Measurable.aestronglyMeasurable (by unfold near; fun_prop)
  have hpos : ∀ᵐ y ∂mu, 0 < y := ae_restrict_mem measurableSet_Ioi
  have plus : ∀ y : ℝ, 0 < y → 1 ≤ y ^ (1 / 2 : ℝ) + y ^ (-(1 / 2) : ℝ) := by
    intro y hy
    have h1 : y ^ (1 / 2 : ℝ) * y ^ (-(1 / 2) : ℝ) = 1 := by rw [← rpow_add hy]; simp
    have h2 := rpow_pos_of_pos hy (1 / 2)
    have h3 := rpow_pos_of_pos hy (-(1 / 2))
    nlinarith [sq_nonneg (y ^ (1 / 2 : ℝ) - y ^ (-(1 / 2) : ℝ))]
  have dom2 : ∀ k, ∀ᵐ y ∂mu, ‖near (s k) y ^ 2 / (1 + y) ^ 2‖ ≤ bd y := by
    intro k; filter_upwards [hpos] with y hy
    rw [norm_of_nonneg (by positivity)]
    have h1 := near_le (s0 k) (s1 k) hy
    have h2 := plus y hy
    simp only [bd]; rw [← add_div, mul_div_assoc']
    gcongr; linarith
  have dom1 : ∀ k, ∀ᵐ y ∂mu, ‖near (s k) y / (1 + y) ^ 2‖ ≤ bd y := by
    intro k; filter_upwards [hpos] with y hy
    have h1 := near_le (s0 k) (s1 k) hy
    have h2 := plus y hy
    rw [norm_div, norm_eq_abs, norm_of_nonneg (by positivity : 0 ≤ (1 + y) ^ 2)]
    have h3 : |near (s k) y| ≤ 1 + near (s k) y ^ 2 := by
      nlinarith [sq_abs (near (s k) y), sq_nonneg (|near (s k) y| - 1)]
    simp only [bd]; rw [← add_div, mul_div_assoc']
    gcongr; linarith
  have pt : ∀ y : ℝ, 0 < y → Tendsto (fun k => near (s k) y) atTop (𝓝 (log y)) := fun y hy =>
    (near_tendsto hy).comp (slim.mono_right (nhdsWithin_mono 0 right_ne))
  have lim2 := tendsto_integral_of_dominated_convergence (f := fun y => log y ^ 2 / (1 + y) ^ 2) bd meas2 ibd dom2
    (by filter_upwards [hpos] with y hy using ((pt y hy).pow 2).div_const _)
  have lim1 := tendsto_integral_of_dominated_convergence (f := fun y => log y / (1 + y) ^ 2) bd meas1 ibd dom1
    (by filter_upwards [hpos] with y hy using (pt y hy).div_const _)
  -- what they are for each `s`
  have val2 : ∀ k, ∫ y, near (s k) y ^ 2 / (1 + y) ^ 2 ∂mu = 2 * (π * s k / sin (π * s k) - 1) / s k ^ 2 := by
    intro k
    have hs1 : s k < 1 := (s1 k).trans_lt (by norm_num)
    obtain ⟨i1, i2⟩ := ne (s0 k) hs1
    obtain ⟨e1, e2⟩ := share_sin (s0 k) hs1
    have h1 : ∫ y, near (s k) y ^ 2 / (1 + y) ^ 2 ∂mu = ∫ y, (1 / s k ^ 2) *
        ((y ^ s k / (1 + y) ^ 2 + y ^ (-s k) / (1 + y) ^ 2) - 2 * (1 / (1 + y) ^ 2)) ∂mu := by
      refine integral_congr_ae ?_
      filter_upwards [hpos] with y hy
      rw [near_sq hy]; field_simp
    have h2 := integral_sub (i1.add i2) (mass_one.1.const_mul 2)
    have h3 := integral_add i1 i2
    simp only [Pi.add_apply] at h2
    rw [h1, integral_const_mul, h2, h3, e1, e2, integral_const_mul, mass_one.2]; ring
  have val1 : ∀ k, ∫ y, near (s k) y / (1 + y) ^ 2 ∂mu = 0 := by
    intro k
    have hs0 : 0 < s k / 2 := half_pos (s0 k)
    have hs1 : s k / 2 < 1 := by linarith [s1 k]
    obtain ⟨i1, i2⟩ := ne hs0 hs1
    obtain ⟨e1, e2⟩ := share_sin hs0 hs1
    have h1 : ∫ y, near (s k) y / (1 + y) ^ 2 ∂mu = ∫ y, (1 / s k) *
        (y ^ (s k / 2) / (1 + y) ^ 2 - y ^ (-(s k / 2)) / (1 + y) ^ 2) ∂mu := by
      congr 1; funext y; rw [near]; ring
    rw [h1, integral_const_mul, integral_sub i1 i2, e1, e2, sub_self, mul_zero]
  simp only [val1] at lim1
  simp only [val2] at lim2
  refine ⟨?_, tendsto_nhds_unique lim2 (ratio_limit.comp slim), (tendsto_nhds_unique lim1 tendsto_const_nhds)⟩
  refine ibd.mono' (Measurable.aestronglyMeasurable (by fun_prop)) ?_
  filter_upwards [hpos, ae_all_iff.mpr dom2] with y hy hd
  exact le_of_tendsto ((((pt y hy).pow 2).div_const _).norm) (Eventually.of_forall hd)

/-! ## The law of `y = (T / alpha)^beta` -/

variable {Ω Ω' : Type*} [MeasurableSpace Ω] [MeasurableSpace Ω'] {Pr : Measure Ω}

/-- A mean over a LogLogistic, as an integral over `y`. -/
lemma mean_of_law {T : Ω → ℝ} {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hT : AEMeasurable T Pr) (hl : IsLogLogistic Pr T alpha beta) {G : ℝ → ℝ} (hG : Measurable G) :
    (Integrable (fun ω => G ((T ω / alpha) ^ beta)) Pr ↔
      IntegrableOn (fun y => G y / (1 + y) ^ 2) (Ioi 0)) ∧
      ∫ ω, G ((T ω / alpha) ^ beta) ∂Pr = ∫ y in Ioi 0, G y / (1 + y) ^ 2 := by
  have hGm : Measurable fun x : ℝ => G ((x / alpha) ^ beta) := by fun_prop
  have hmeas := (logLogisDens_meas alpha beta).ennreal_ofReal
  have hnn : ∀ᵐ x ∂(volume.restrict (Ioi (0 : ℝ))),
      (ENNReal.ofReal (logLogisDens alpha beta x)).toReal • G ((x / alpha) ^ beta) =
        alpha⁻¹ * ((beta * (alpha⁻¹ * x) ^ (beta - 1)) • (G ((alpha⁻¹ * x) ^ beta) /
          (1 + (alpha⁻¹ * x) ^ beta) ^ 2)) := by
    filter_upwards [ae_restrict_mem measurableSet_Ioi] with x hx
    rw [ENNReal.toReal_ofReal (dens_nonneg ha hb hx), smul_eq_mul, smul_eq_mul, logLogisDens,
      div_eq_inv_mul x alpha]
    field_simp
  have hfin : ∀ᵐ x ∂(volume.restrict (Ioi (0 : ℝ))), ENNReal.ofReal (logLogisDens alpha beta x) < ⊤ :=
    Eventually.of_forall fun _ => ENNReal.ofReal_lt_top
  constructor
  · have h1 : Integrable (fun ω => G ((T ω / alpha) ^ beta)) Pr ↔
        Integrable (fun x : ℝ => G ((x / alpha) ^ beta)) (Pr.map T) :=
      (integrable_map_measure hGm.aestronglyMeasurable hT).symm
    rw [h1, hl, integrable_withDensity_iff_integrable_smul' hmeas hfin, integrable_congr hnn]
    have h2 := integrableOn_Ioi_comp_rpow_iff (fun y : ℝ => G y / (1 + y) ^ 2) hb.ne'
    rw [abs_of_pos hb] at h2
    rw [← h2]
    have h3 := integrableOn_Ioi_comp_mul_left_iff (fun v : ℝ => (beta * v ^ (beta - 1)) •
      (G (v ^ beta) / (1 + v ^ beta) ^ 2)) 0 (inv_pos.mpr ha)
    rw [mul_zero] at h3
    rw [← h3]
    exact integrable_const_mul_iff (IsUnit.mk0 _ (by positivity)) _
  · have h1 : ∫ ω, G ((T ω / alpha) ^ beta) ∂Pr = ∫ x, G ((x / alpha) ^ beta) ∂(Pr.map T) :=
      (integral_map hT hGm.aestronglyMeasurable).symm
    rw [h1, hl, integral_withDensity_eq_integral_toReal_smul hmeas hfin, integral_congr_ae hnn,
      integral_const_mul]
    have h2 := integral_comp_mul_left_Ioi (fun v : ℝ => (beta * v ^ (beta - 1)) •
      (G (v ^ beta) / (1 + v ^ beta) ^ 2)) 0 (inv_pos.mpr ha)
    rw [mul_zero, integral_comp_rpow_Ioi_of_pos (g := fun y : ℝ => G y / (1 + y) ^ 2) hb, inv_inv] at h2
    rw [h2, smul_eq_mul]; field_simp

/-! ## The four numbers -/

variable [IsProbabilityMeasure Pr]

lemma logloglog {T : Ω → ℝ} {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (hT : AEMeasurable T Pr)
    (hpos : ∀ᵐ ω ∂Pr, 0 < T ω) (hl : IsLogLogistic Pr T alpha beta) :
    MemLp (fun ω => log (T ω)) 2 Pr ∧ Var[fun ω => log (T ω); Pr] = π ^ 2 / (3 * beta ^ 2) := by
  obtain ⟨j1, j2, j3⟩ := logistic_moments
  set W : Ω → ℝ := fun ω => log ((T ω / alpha) ^ beta) with hW
  have hWm : AEMeasurable W Pr := by fun_prop
  obtain ⟨k1, k2⟩ := mean_of_law ha hb hT hl (G := fun y => log y ^ 2) (by fun_prop)
  obtain ⟨-, k3⟩ := mean_of_law ha hb hT hl (G := log) measurable_log
  have W2 : MemLp W 2 Pr := (memLp_two_iff_integrable_sq hWm.aestronglyMeasurable).mpr (k1.mpr j1)
  have WV : Var[W; Pr] = π ^ 2 / 3 := by
    rw [variance_eq_sub W2]
    have h1 : Pr[W] = 0 := k3.trans j3
    have h2 : Pr[W ^ 2] = π ^ 2 / 3 := k2.trans j2
    rw [h1, h2]; ring
  have heq : (fun ω => log (T ω)) =ᵐ[Pr] fun ω => log alpha + 1 / beta * W ω := by
    filter_upwards [hpos] with ω hω
    rw [hW]; simp only
    rw [log_rpow (by positivity), log_div hω.ne' ha.ne']; field_simp; ring
  refine ⟨(memLp_congr_ae heq).mpr ((memLp_const _).add (W2.const_mul _)), ?_⟩
  rw [variance_congr heq, variance_const_add (hWm.const_mul _).aestronglyMeasurable, variance_const_mul, WV]
  field_simp

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, the number of a LogLogistic from the logs:
`π² / (3 beta²)`, at every shape. -/
theorem two_laws_kappa_logs_loglogistic {T : Ω → ℝ} {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta)
    (hT : AEMeasurable T Pr) (hpos : ∀ᵐ ω ∂Pr, 0 < T ω) (hl : IsLogLogistic Pr T alpha beta) :
    Var[fun ω => log (T ω); Pr] = π ^ 2 / (3 * beta ^ 2) := (logloglog ha hb hT hpos hl).2

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, the number of a LogLogistic from the means:
`tan w / w - 1`, `w = π / beta`, for a shape above 2. -/
theorem two_laws_kappa_means_loglogistic {T : Ω → ℝ} {alpha beta : ℝ} (ha : 0 < alpha) (hb : 2 < beta)
    (hT : AEMeasurable T Pr) (hl : IsLogLogistic Pr T alpha beta) :
    MemLp T 2 Pr ∧ Var[T; Pr] / (∫ ω, T ω ∂Pr) ^ 2 = tan (π / beta) / (π / beta) - 1 := by
  have hb0 : 0 < beta := by linarith
  have m1 := moment_of_law ha hb0 hT hl 1
  have m2 := moment_of_law ha hb0 hT hl 2
  have T2 : MemLp T 2 Pr := (memLp_two_iff_integrable_sq hT.aestronglyMeasurable).mpr
    (m2.1.mpr (by push_cast; exact hb))
  refine ⟨T2, ?_⟩
  have e1 := loglogistic_moment ha hb0 (k := 1) one_ne_zero (by push_cast; linarith)
  have e2 := loglogistic_moment ha hb0 (k := 2) two_ne_zero (by push_cast; linarith)
  have hw0 : 0 < π / beta := by positivity
  have hw1 : π / beta < π / 2 := by gcongr
  obtain ⟨hs, hc, -⟩ := half_angle hw0 hw1
  have h1 : ∫ ω, T ω ∂Pr = alpha * ((π / beta) / sin (π / beta)) := by
    have := m1.2; simp only [pow_one] at this e1
    rw [this, e1]; simp
  have h2 : Pr[T ^ 2] = alpha ^ 2 * ((2 * (π / beta)) / sin (2 * (π / beta))) := by
    have : Pr[T ^ 2] = ∫ ω, T ω ^ 2 ∂Pr := rfl
    rw [this, m2.2, e2]; simp
  rw [variance_eq_sub T2, h2, h1, sin_two_mul, tan_eq_sin_div_cos]
  set w := π / beta
  field_simp

section normal
variable {T : Ω → ℝ} {mu : ℝ} {v : NNReal}

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, the number of a LogNormal from the logs: `sigma²`. -/
theorem two_laws_kappa_logs_lognormal (hl : HasLaw (fun ω => log (T ω)) (gaussianReal mu v) Pr) :
    MemLp (fun ω => log (T ω)) 2 Pr ∧ Var[fun ω => log (T ω); Pr] = v := by
  refine ⟨?_, by rw [hl.variance_eq, variance_id_gaussianReal]⟩
  have h := memLp_id_gaussianReal' (μ := mu) (v := v) 2 (by norm_num)
  rw [← hl.map_eq] at h
  exact (memLp_map_measure_iff measurable_id.aestronglyMeasurable hl.aemeasurable).mp h

/-- **Theorem 5** of regressions_by_moments_two_laws.rst, the number of a LogNormal from the means:
`e^(sigma²) - 1`. -/
theorem two_laws_kappa_means_lognormal (hT : AEMeasurable T Pr) (hpos : ∀ᵐ ω ∂Pr, 0 < T ω)
    (hl : HasLaw (fun ω => log (T ω)) (gaussianReal mu v) Pr) :
    MemLp T 2 Pr ∧ Var[T; Pr] / (∫ ω, T ω ∂Pr) ^ 2 = exp v - 1 := by
  have key : ∀ t : ℝ, Integrable (fun ω => exp (t * log (T ω))) Pr ∧
      ∫ ω, exp (t * log (T ω)) ∂Pr = exp (mu * t + v * t ^ 2 / 2) := by
    intro t
    refine ⟨?_, ?_⟩
    · have h := integrable_exp_mul_gaussianReal (μ := mu) (v := v) t
      rw [← hl.map_eq] at h
      exact (integrable_map_measure (by fun_prop) hl.aemeasurable).mp h
    · exact mgf_gaussianReal hl t
  have e1 : (fun ω => exp (1 * log (T ω))) =ᵐ[Pr] T := by
    filter_upwards [hpos] with ω hω; rw [one_mul, exp_log hω]
  have e2 : (fun ω => exp (2 * log (T ω))) =ᵐ[Pr] fun ω => T ω ^ 2 := by
    filter_upwards [hpos] with ω hω
    rw [two_mul, exp_add, exp_log hω, sq]
  have T2 : MemLp T 2 Pr := (memLp_two_iff_integrable_sq hT.aestronglyMeasurable).mpr
    ((integrable_congr e2).mp (key 2).1)
  refine ⟨T2, ?_⟩
  have h1 : ∫ ω, T ω ∂Pr = exp (mu + v / 2) := by
    rw [← integral_congr_ae e1, (key 1).2]; ring_nf
  have h2 : Pr[T ^ 2] = exp (2 * mu + 2 * v) := by
    have : Pr[T ^ 2] = ∫ ω, T ω ^ 2 ∂Pr := rfl
    rw [this, ← integral_congr_ae e2, (key 2).2]; ring_nf
  rw [variance_eq_sub T2, h2, h1, ← exp_natCast_mul, sub_div, div_self (exp_pos _).ne', ← exp_sub]
  congr 2; push_cast; ring

end normal

/-- **Theorem 5** of regressions_by_moments_two_laws.rst: the number of the logs is below that of the means for a
LogNormal, at every `sigma`. -/
theorem two_laws_logs_below_lognormal {s : ℝ} (hs : 0 < s) : s ^ 2 < exp (s ^ 2) - 1 := by
  have := add_one_lt_exp (by positivity : s ^ 2 ≠ 0); linarith

/-- **Theorem 5** of regressions_by_moments_two_laws.rst: the number of the logs is below that of the means for a
LogLogistic, at every shape above 2. -/
theorem two_laws_logs_below_loglogistic {beta : ℝ} (hb : 2 < beta) :
    π ^ 2 / (3 * beta ^ 2) < tan (π / beta) / (π / beta) - 1 := by
  have hb0 : 0 < beta := by linarith
  set w := π / beta with hw
  have hw0 : 0 < w := by positivity
  have hw1 : w < π / 2 := by rw [hw]; gcongr
  have h1 : π ^ 2 / (3 * beta ^ 2) = w ^ 2 / 3 := by rw [hw]; field_simp
  rw [h1, lt_sub_iff_add_lt, lt_div_iff₀ hw0]
  -- `tan w - w - w³ / 3` rises from 0
  let f : ℝ → ℝ := fun x => tan x - x - x ^ 3 / 3
  have hd : ∀ x ∈ Ico (0 : ℝ) (π / 2), HasDerivAt f (tan x ^ 2 - x ^ 2) x := by
    intro x hx
    have hc : cos x ≠ 0 := (cos_pos_of_mem_Ioo ⟨by linarith [pi_pos, hx.1], hx.2⟩).ne'
    have h2 := ((hasDerivAt_tan hc).sub (hasDerivAt_id x)).sub ((hasDerivAt_pow 3 x).div_const 3)
    refine h2.congr_deriv ?_
    rw [tan_eq_sin_div_cos]
    have := sin_sq_add_cos_sq x
    push_cast; field_simp; linear_combination -this
  have hmono : StrictMonoOn f (Ico 0 (π / 2)) := by
    refine strictMonoOn_of_deriv_pos (convex_Ico _ _)
      (fun x hx => (hd x hx).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [interior_Ico] at hx
    rw [(hd x ⟨hx.1.le, hx.2⟩).deriv]
    have := lt_tan hx.1 hx.2
    have := hx.1
    nlinarith
  have h3 := hmono ⟨le_rfl, by positivity⟩ ⟨hw0.le, hw1⟩ hw0
  simp only [f, tan_zero] at h3
  nlinarith

end Surpyval.TwoLawsKappa

#print axioms Surpyval.TwoLawsKappa.two_laws_kappa_logs_loglogistic
#print axioms Surpyval.TwoLawsKappa.two_laws_kappa_means_loglogistic
#print axioms Surpyval.TwoLawsKappa.two_laws_kappa_logs_lognormal
#print axioms Surpyval.TwoLawsKappa.two_laws_kappa_means_lognormal
#print axioms Surpyval.TwoLawsKappa.two_laws_logs_below_lognormal
#print axioms Surpyval.TwoLawsKappa.two_laws_logs_below_loglogistic
#print axioms Surpyval.TwoLawsKappa.logistic_moments
