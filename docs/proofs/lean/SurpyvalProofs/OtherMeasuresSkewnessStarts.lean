import SurpyvalProofs.OtherMeasuresSkewnessPowers
import SurpyvalProofs.DirectMomentsOne
import SurpyvalProofs.DirectMomentsSeries

/-!
# The skewness of the logs, and that there is no upper limit

For Theorem 5 of other_measures.rst. The standard laws of the log of a LogNormal and of a LogLogistic are symmetrical: their skewness is 0. That of a Weibull's log (a Gumbel of smallest
values) is `-12 √6 ζ(3) / π³`: it is read from the powers of `log Γ(1 + 2t) - 2 log Γ(1 + t)`. And as the shape goes to its end the skewness of each grows without limit.
-/

open MeasureTheory Set Real Filter Topology ProbabilityTheory Asymptotics
open Surpyval.OtherMeasuresSkewness Surpyval.OtherMeasuresSkewnessPowers
open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.DirectMomentsLaws Surpyval.DirectMomentsCurve

namespace Surpyval.OtherMeasuresSkewnessStarts

lemma std_ac (K : Law) : std K ≪ volume := withDensity_absolutelyContinuous _ _

lemma std_single (K : Law) (c : ℝ) : std K {c} = 0 := std_ac K (by simp)

lemma std_all (K : Law) (a b : ℝ) (hab : a < b) : std K (Ioo a b) ≠ 0 := by
  intro h
  rw [std, withDensity_apply_eq_zero (meas_phi K)] at h
  have : {x | ENNReal.ofReal (K.phi x) ≠ 0} ∩ Ioo a b = Ioo a b := by
    refine inter_eq_right.2 fun x _ => ?_
    exact (ENNReal.ofReal_pos.2 (K.phi_pos x)).ne'
  rw [this, volume_Ioo, ENNReal.ofReal_eq_zero] at h
  linarith

/-- The Weibull: any `u = 1 / beta` above 0. -/
lemma smallest_powers : Powers (std smallest) (Ioi 0) where
  prob := inferInstance
  all := std_all _
  single := std_single _
  near s hs := (smallest_mgf hs.1).1
  pos _ hu := hu
  opened := isOpen_Ioi
  conn := ordConnected_Ioi
  start := ⟨1, one_pos, fun _ hu => hu.1⟩
  three u hu := (smallest_mgf (by have : 0 < u := hu; linarith)).1

/-- The LogNormal: any `sigma` above 0. -/
lemma normal_powers : Powers (std normal) (Ioi 0) where
  prob := inferInstance
  all := std_all _
  single := std_single _
  near s _ := (normal_mgf s).1
  pos _ hu := hu
  opened := isOpen_Ioi
  conn := ordConnected_Ioi
  start := ⟨1, one_pos, fun _ hu => hu.1⟩
  three u _ := (normal_mgf (3 * u)).1

/-- The LogLogistic: `u = 1 / beta` below `1 / 3`. -/
lemma logistic_powers : Powers (std logistic) (Ioo 0 (1 / 3)) where
  prob := inferInstance
  all := std_all _
  single := std_single _
  near s hs := (logistic_mgf hs.1 hs.2).1
  pos _ hu := hu.1
  opened := isOpen_Ioo
  conn := ordConnected_Ioo
  start := ⟨1 / 3, by norm_num, fun _ hu => hu⟩
  three u hu := (logistic_mgf (by linarith [hu.1]) (by linarith [hu.2])).1

/-! ## The symmetrical ones -/

lemma odd_mean {K : Law} (hK : ∀ w, K.h (-w) = K.h w) {j : ℕ} (hj : Odd j) : ∫ w, w ^ j ∂std K = 0 := by
  rw [integral_std]
  have h := integral_neg_eq_self (fun w => K.phi w * w ^ j) volume
  have e : (fun w => K.phi (-w) * (-w) ^ j) = fun w => -(K.phi w * w ^ j) := by
    funext w; rw [hj.neg_pow, Law.phi, Law.phi, hK]; ring
  rw [e, integral_neg] at h
  linarith

lemma skew_symmetrical {K : Law} {U : Set ℝ} (h : Powers (std K) U) (hK : ∀ w, K.h (-w) = K.h w) : skewOf (std K) (fun w => w) = 0 := by
  have h1 := odd_mean hK (j := 1) (by decide)
  have h3 := odd_mean hK (j := 3) (by decide)
  simp only [pow_one] at h1
  rw [skew_formula h.has3_id, h1, h3]; simp

lemma normal_start : skewOf (std normal) (fun w => w) = 0 :=
  skew_symmetrical normal_powers fun w => by simp [normal]

lemma logistic_start : skewOf (std logistic) (fun w => w) = 0 :=
  skew_symmetrical logistic_powers fun w => by
    have h : 1 + exp (-w) = (1 + exp w) * exp (-w) := by rw [add_mul, ← exp_add]; simp [add_comm]
    simp only [logistic]
    rw [h, log_mul (by positivity) (exp_pos _).ne', log_exp]; ring

/-! ## The Gumbel of smallest values -/

/-- Up to four powers. -/
abbrev Near (f g : ℝ → ℝ) : Prop := (fun t => f t - g t) =O[𝓝[>] 0] fun t : ℝ => t ^ 4

lemma near_coeffs {a b a' b' : ℝ} {f : ℝ → ℝ} (h : Near f fun t => a * t ^ 2 + b * t ^ 3) (h' : Near f fun t => a' * t ^ 2 + b' * t ^ 3) : a = a' ∧ b = b' := by
  have d : (fun t : ℝ => (a - a') * t ^ 2 + (b - b') * t ^ 3) =O[𝓝[>] 0] fun t => t ^ 4 :=
    (h'.sub h).congr_left fun t => by ring
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  obtain ⟨C, hC⟩ := d.bound
  have pos : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t := self_mem_nhdsWithin
  have e1 : a - a' = 0 := by
    have l1 : Tendsto (fun t : ℝ => (a - a') + (b - b') * t) (𝓝[>] 0) (𝓝 ((a - a') + (b - b') * 0)) := (t0.const_mul _).const_add _
    have l2 : Tendsto (fun t : ℝ => (a - a') + (b - b') * t) (𝓝[>] 0) (𝓝 0) := by
      refine squeeze_zero_norm' (a := fun t => C * t ^ 2) ?_ (by simpa using (t0.pow 2).const_mul C)
      filter_upwards [hC, pos] with t ht hp
      rw [norm_eq_abs, norm_eq_abs, abs_of_pos (pow_pos hp 4), show (a - a') * t ^ 2 + (b - b') * t ^ 3 = ((a - a') + (b - b') * t) * t ^ 2 by ring,
        abs_mul, abs_of_pos (pow_pos hp 2)] at ht
      rw [norm_eq_abs]
      exact le_of_mul_le_mul_right (by nlinarith) (pow_pos hp 2)
    simpa using tendsto_nhds_unique l1 l2
  refine ⟨sub_eq_zero.1 e1, sub_eq_zero.1 ?_⟩
  have l1 : Tendsto (fun _ : ℝ => b - b') (𝓝[>] 0) (𝓝 (b - b')) := tendsto_const_nhds
  have l2 : Tendsto (fun _ : ℝ => b - b') (𝓝[>] 0) (𝓝 0) := by
    refine squeeze_zero_norm' (a := fun t => C * t) ?_ (by simpa using t0.const_mul C)
    filter_upwards [hC, pos] with t ht hp
    rw [e1, norm_eq_abs, norm_eq_abs, abs_of_pos (pow_pos hp 4), zero_mul, zero_add, abs_mul, abs_of_pos (pow_pos hp 3)] at ht
    rw [norm_eq_abs]
    exact le_of_mul_le_mul_right (by nlinarith) (pow_pos hp 3)
  exact tendsto_nhds_unique l1 l2

/-- The powers of the log of the gamma function at 1, named by three numbers. -/
lemma logGamma_powers : ∃ c1 c2 c3 : ℝ, (fun t => log (Gamma (1 + t)) - (c1 * t + c2 * t ^ 2 + c3 * t ^ 3)) =O[𝓝 0] fun t : ℝ => t ^ 4 := by
  have an : AnalyticAt ℝ (fun t => log (Gamma (1 + t))) 0 := by
    have := analyticAt_cgf (X := id) (μ := std smallest) (inside fun s hs => (smallest_mgf hs.1).1)
    refine this.congr ?_
    filter_upwards [Ioo_mem_nhds (show (-1 : ℝ) < 0 by norm_num) (show (0 : ℝ) < 1 by norm_num)] with s hs
    change log (∫ w, exp (s * w) ∂std smallest) = _
    rw [(smallest_mgf hs.1).2]
  obtain ⟨p, hp⟩ := an
  have h := hp.isBigO_sub_partialSum_pow 4
  refine ⟨p.coeff 1, p.coeff 2, p.coeff 3, ?_⟩
  have h0 : p.coeff 0 = 0 := by
    have := hp.coeff_zero 1
    simp only [add_zero, Gamma_one, log_one] at this
    rw [FormalMultilinearSeries.coeff]
    rw [← this]
  refine (h.congr (fun t => ?_) fun t => ?_)
  · simp only [FormalMultilinearSeries.partialSum, FormalMultilinearSeries.apply_eq_pow_smul_coeff, Finset.sum_range_succ, Finset.sum_range_zero, h0, smul_eq_mul, zero_add]
    ring
  · rw [norm_eq_abs]; exact Even.pow_abs (by decide) t

lemma scaled {f : ℝ → ℝ} (h : f =O[𝓝 0] fun t : ℝ => t ^ 4) (k : ℝ) : (fun t => f (k * t)) =O[𝓝[>] 0] fun t : ℝ => t ^ 4 := by
  have ht : Tendsto (fun t : ℝ => k * t) (𝓝[>] 0) (𝓝 0) := by
    have : Tendsto (fun t : ℝ => k * t) (𝓝 0) (𝓝 (k * 0)) := tendsto_id.const_mul k
    rw [mul_zero] at this; exact this.mono_left nhdsWithin_le_nhds
  refine (h.comp_tendsto ht).trans ?_
  have : ((fun t : ℝ => t ^ 4) ∘ fun t => k * t) = fun t => k ^ 4 * t ^ 4 := by funext t; simp [mul_pow]
  rw [this]; exact isBigO_const_mul_self _ _ _

/-- The same curve by the sum over its powers: `ζ(2)` and `-2 ζ(3)`. -/
lemma curve_powers : Near G fun t => (riemannZeta 2).re * t ^ 2 + -(2 * (riemannZeta 3).re) * t ^ 3 := by
  refine IsBigO.of_bound 14 ?_
  filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 / 2 by norm_num)] with t ht
  have h0 : 0 < t := ht.1
  have h1 : t < 1 / 2 := ht.2
  have s := (DirectMomentsSeries.weibull_moment_series h0.le (by linarith)).2 3 (by norm_num)
  have e : ∑ k ∈ Finset.Icc (2 : ℕ) 3, (-1 : ℝ) ^ k * ((riemannZeta (k : ℂ)).re - 1) * ((2 ^ k - 2) / (k : ℝ)) * t ^ k =
      ((riemannZeta 2).re - 1) * t ^ 2 - 2 * ((riemannZeta 3).re - 1) * t ^ 3 := by
    rw [show Finset.Icc (2 : ℕ) 3 = {2, 3} by rfl, Finset.sum_pair (by norm_num)]
    push_cast; ring
  rw [e] at s
  -- the log of the first factor
  set x := t ^ 2 / (1 + 2 * t) with hx
  have hx0 : 0 < x := by positivity
  have hxt : x ≤ t ^ 2 := div_le_self (by positivity) (by linarith)
  have l1 : log (1 + x) ≤ x := by linarith [log_le_sub_one_of_pos (show 0 < 1 + x by linarith)]
  have l2 : x - x ^ 2 ≤ log (1 + x) := by
    have := one_sub_inv_le_log_of_pos (show 0 < 1 + x by linarith)
    have : x - x ^ 2 ≤ 1 - (1 + x)⁻¹ := by
      rw [show 1 - (1 + x)⁻¹ = x / (1 + x) by field_simp; ring, le_div_iff₀ (by linarith)]; nlinarith [pow_pos hx0 3]
    linarith
  have l3 : x = t ^ 2 - 2 * t ^ 3 + 4 * t ^ 4 / (1 + 2 * t) := by rw [hx]; field_simp; ring
  have l4 : 4 * t ^ 4 / (1 + 2 * t) ≤ 4 * t ^ 4 := div_le_self (by positivity) (by linarith)
  have l5 : 0 ≤ 4 * t ^ 4 / (1 + 2 * t) := by positivity
  have l6 : x ^ 2 ≤ t ^ 4 := by calc x ^ 2 ≤ (t ^ 2) ^ 2 := by gcongr
      _ = t ^ 4 := by ring
  have l7 : 2 * t ^ (3 + 1) / (1 - t) ≤ 4 * t ^ 4 := by
    rw [div_le_iff₀ (by linarith)]
    have := mul_pos (pow_pos h0 4) (show 0 < 1 / 2 - t by linarith)
    rw [show 3 + 1 = 4 by rfl]; linarith
  have p4 := pow_pos h0 4
  rw [norm_eq_abs, norm_eq_abs, abs_of_pos p4, abs_le]
  have s' := abs_le.1 (s.trans l7)
  constructor <;> linarith [s'.1, s'.2]

/-- `log Γ(1 + 3t) - 3 log Γ(1 + t)`, less three times the curve, is `-2 ζ(3) t³`. -/
lemma cube_powers : ∃ a b : ℝ, Near (fun t => log (Gamma (1 + 3 * t)) - 3 * log (Gamma (1 + t))) (fun t => a * t ^ 2 + b * t ^ 3) ∧
    b - 3 * -(2 * (riemannZeta 3).re) = -(2 * (riemannZeta 3).re) ∧ a = 3 * (riemannZeta 2).re := by
  obtain ⟨c1, c2, c3, h⟩ := logGamma_powers
  have h1 := scaled h 1
  have h2 := scaled h 2
  have h3 := scaled h 3
  have g : Near G fun t => 2 * c2 * t ^ 2 + 6 * c3 * t ^ 3 := by
    refine (h2.sub (h1.const_mul_left 2)).congr_left fun t => ?_
    simp only [G, one_mul]; ring
  obtain ⟨e2, e3⟩ := near_coeffs g curve_powers
  refine ⟨6 * c2, 24 * c3, ?_, by linarith, by linarith⟩
  refine (h3.sub (h1.const_mul_left 3)).congr_left fun t => ?_
  simp only [one_mul]; ring

lemma higher {k : ℕ} (hk : 2 ≤ k) : (fun t : ℝ => t ^ k) =O[𝓝[>] 0] fun t : ℝ => t ^ 2 := by
  refine IsBigO.of_bound 1 ?_
  filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht
  rw [one_mul, norm_eq_abs, norm_eq_abs, abs_of_pos (pow_pos ht.1 _), abs_of_pos (pow_pos ht.1 _)]
  exact pow_le_pow_of_le_one ht.1.le ht.2.le hk

lemma near_exp {f : ℝ → ℝ} {a b : ℝ} (h : Near f fun t => a * t ^ 2 + b * t ^ 3) : Near (fun t => exp (f t)) fun t => 1 + f t := by
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  -- `f` is of the order of `t²`
  have two : f =O[𝓝[>] 0] fun t : ℝ => t ^ 2 := by
    have p1 := higher (k := 3) (by norm_num)
    have p2 := higher (k := 4) (by norm_num)
    exact ((h.trans p2).add (((isBigO_refl _ _).const_mul_left a).add (p1.const_mul_left b))).congr_left fun t => by ring
  have fl : Tendsto f (𝓝[>] 0) (𝓝 0) := two.trans_tendsto (by simpa using t0.pow 2)
  have small : ∀ᶠ t in 𝓝[>] (0 : ℝ), |f t| ≤ 1 := by
    have := fl.abs; rw [abs_zero] at this
    exact this.eventually (ge_mem_nhds one_pos)
  have sq : (fun t => f t ^ 2) =O[𝓝[>] 0] fun t : ℝ => t ^ 4 := (two.pow 2).congr_right fun t => by ring
  refine IsBigO.trans (IsBigO.of_bound 1 ?_) sq
  filter_upwards [small] with t ht
  have := abs_exp_sub_one_sub_id_le ht
  rw [one_mul, norm_eq_abs, norm_eq_abs, abs_of_nonneg (sq_nonneg (f t)), show exp (f t) - (1 + f t) = exp (f t) - 1 - f t by ring]
  exact this

/-- **The third central moment of the Gumbel of smallest values is `-2 ζ(3)`.** -/
lemma smallest_third : ∫ w, w ^ 3 ∂std smallest - 3 * (∫ w, w ∂std smallest) * ∫ w, w ^ 2 ∂std smallest + 2 * (∫ w, w ∂std smallest) ^ 3 = -(2 * (riemannZeta 3).re) := by
  set P := std smallest with hP
  have h := smallest_powers
  have t1 := (h.dominated 1 (by norm_num)).2
  have t2 := (h.dominated 2 (by norm_num)).2
  have t3 := (h.dominated 3 le_rfl).2
  simp only [pow_one] at t1
  have lim := (t3.sub ((t1.const_mul 3).mul t2)).add ((t1.pow 3).const_mul 2)
  refine tendsto_nhds_unique lim ?_
  -- by the gamma function
  obtain ⟨a, b, hA, hb, ha⟩ := cube_powers
  have hB := curve_powers
  have nA := near_exp hA
  have nB := near_exp hB
  have all : Near (fun t => exp (log (Gamma (1 + 3 * t)) - 3 * log (Gamma (1 + t))) - 3 * exp (G t) + 2) fun t => -(2 * (riemannZeta 3).re) * t ^ 3 := by
    refine (((nA.add hA).sub ((nB.add hB).const_mul_left 3))).congr_left fun t => ?_
    simp only
    rw [ha, show b = 3 * -(2 * (riemannZeta 3).re) + -(2 * (riemannZeta 3).re) by linarith]; ring
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have l1 : Tendsto (fun t : ℝ => (exp (log (Gamma (1 + 3 * t)) - 3 * log (Gamma (1 + t))) - 3 * exp (G t) + 2) / t ^ 3) (𝓝[>] 0)
      (𝓝 (-(2 * (riemannZeta 3).re))) := by
    obtain ⟨C, hC⟩ := all.bound
    rw [← tendsto_sub_nhds_zero_iff]
    refine squeeze_zero_norm' (a := fun t => C * t) ?_ (by simpa using t0.const_mul C)
    filter_upwards [hC, self_mem_nhdsWithin] with t ht hp
    have hp : 0 < t := hp
    rw [norm_eq_abs, norm_eq_abs, abs_of_pos (pow_pos hp 4)] at ht
    rw [norm_eq_abs, show (exp (log (Gamma (1 + 3 * t)) - 3 * log (Gamma (1 + t))) - 3 * exp (G t) + 2) / t ^ 3 - -(2 * (riemannZeta 3).re) =
      (exp (log (Gamma (1 + 3 * t)) - 3 * log (Gamma (1 + t))) - 3 * exp (G t) + 2 - -(2 * (riemannZeta 3).re) * t ^ 3) / t ^ 3 by field_simp,
      abs_div, abs_of_pos (pow_pos hp 3), div_le_iff₀ (pow_pos hp 3)]
    linarith [show C * t ^ 4 = C * t * t ^ 3 by ring]
  have g1 : Tendsto (fun t : ℝ => Gamma (1 + t) ^ 3) (𝓝[>] 0) (𝓝 1) := by
    have hc : ContinuousAt (fun t : ℝ => Gamma (1 + t) ^ 3) 0 := by
      have : ContinuousAt Gamma (1 + (0 : ℝ)) := by rw [add_zero]; exact Real.hasDerivAt_Gamma_one.continuousAt
      exact (ContinuousAt.comp (f := fun t : ℝ => 1 + t) this (by fun_prop)).pow 3
    have := hc.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa using this
  have prod := g1.mul l1
  rw [one_mul] at prod
  refine prod.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with t ht
  have ht : 0 < t := ht
  have hh := h.has3 (u := t) ht
  have g0 : 0 < Gamma (1 + t) := Gamma_pos_of_pos (by linarith)
  have g2 : 0 < Gamma (1 + 2 * t) := Gamma_pos_of_pos (by linarith)
  have g3 : 0 < Gamma (1 + 3 * t) := Gamma_pos_of_pos (by linarith)
  have eA : exp (log (Gamma (1 + 3 * t)) - 3 * log (Gamma (1 + t))) = Gamma (1 + 3 * t) / Gamma (1 + t) ^ 3 := by
    rw [exp_sub, exp_log g3, show 3 * log (Gamma (1 + t)) = log (Gamma (1 + t) ^ 3) by rw [log_pow]; norm_num, exp_log (by positivity)]
  have eB : exp (G t) = Gamma (1 + 2 * t) / Gamma (1 + t) ^ 2 := by
    rw [G, exp_sub, exp_log g2, show 2 * log (Gamma (1 + t)) = log (Gamma (1 + t) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]
  have ea : (fun w => (exp (t * w) - 1) / t) = fun w => -1 / t + 1 / t * exp (t * w) := by funext w; ring
  have third : ∫ w, ((exp (t * w) - 1) / t - meanOf P fun w => (exp (t * w) - 1) / t) ^ 3 ∂P = (1 / t) ^ 3 * ∫ w, (exp (t * w) - meanOf P fun w => exp (t * w)) ^ 3 ∂P := by
    have m := meanOf_affine hh (-1 / t) (1 / t)
    rw [← ea] at m
    rw [m, ← integral_const_mul]
    exact integral_congr_ae (ae_of_all _ fun w => by simp only; ring)
  have h3 : Has3 P fun w => (exp (t * w) - 1) / t := by rw [ea]; exact hh.affine _ _
  rw [third_eq h3, third_eq hh, Powers.m2, Powers.m3] at third
  simp only [meanOf] at third
  rw [show ∫ w, exp (t * w) ∂P = Gamma (1 + t) from (smallest_mgf (by linarith)).2, show M P (2 * t) = Gamma (1 + 2 * t) from (smallest_mgf (by linarith)).2,
    show M P (3 * t) = Gamma (1 + 3 * t) from (smallest_mgf (by linarith)).2] at third
  rw [third, eA, eB]; field_simp

/-- **The skewness of a Gumbel of smallest values.** -/
lemma smallest_start : skewOf (std smallest) (fun w => w) = -(12 * √6 * (riemannZeta 3).re / π ^ 3) := by
  have h := smallest_powers.has3_id
  have hv : varOf (std smallest) (fun w => w) = π ^ 2 / 6 := by
    have m := std_smallest_moments
    have e := varOf_eq h
    have v := m.var
    rw [variance_eq_sub m.finite] at v
    rw [e, ← v]
    simp only [meanOf, id, Pi.pow_apply]
  rw [skewOf, third_eq h, hv]
  simp only [meanOf]
  rw [smallest_third, sqrt_div (by positivity), sqrt_sq pi_pos.le]
  have h6 : √6 ^ 2 = 6 := sq_sqrt (by norm_num)
  have s6 : 0 < √6 := by positivity
  have := pi_pos
  field_simp
  linear_combination -(2 * (riemannZeta 3).re) * h6

/-! ## No upper limit -/

/-- A `u` at which the mean of the squares is `r²` times the square of the mean is enough. -/
lemma big_of_ratio {P : Measure ℝ} {U : Set ℝ} (h : Powers P U) (hr : ∀ r : ℝ, 3 ≤ r → ∃ u ∈ U, M P (2 * u) = r ^ 2 * M P u ^ 2) (B : ℝ) : ∃ u ∈ U, B < skewAt P u := by
  have hB := abs_nonneg B
  obtain ⟨u, hu, e⟩ := hr (|B| + 3) (by linarith)
  refine ⟨u, hu, lt_of_lt_of_le ?_ (h.skew_ge hu (by linarith) (by nlinarith) e)⟩
  have : 3 / (|B| + 3) ≤ 1 := by rw [div_le_one (by linarith)]; linarith
  linarith [le_abs_self B]

lemma smallest_big (B : ℝ) : ∃ u ∈ Ioi (0 : ℝ), B < skewAt (std smallest) u := by
  refine big_of_ratio smallest_powers (fun r hr => ?_) B
  obtain ⟨u, ⟨hu, hG⟩, -⟩ := DirectMomentsWeibull.one_root (c := log (r ^ 2)) (log_pos (by nlinarith))
  refine ⟨u, hu, ?_⟩
  have g0 : 0 < Gamma (1 + u) := Gamma_pos_of_pos (by linarith)
  have g2 : 0 < Gamma (1 + 2 * u) := Gamma_pos_of_pos (by linarith)
  rw [show M (std smallest) (2 * u) = _ from (smallest_mgf (by linarith)).2, show M (std smallest) u = _ from (smallest_mgf (by linarith)).2]
  have e : log (Gamma (1 + 2 * u)) = log (r ^ 2 * Gamma (1 + u) ^ 2) := by
    rw [log_mul (by positivity) (by positivity), log_pow (n := 2) (x := Gamma (1 + u)), ← hG, G]; push_cast; ring
  have hr2 : 0 < r ^ 2 * Gamma (1 + u) ^ 2 := mul_pos (pow_pos (by linarith) 2) (pow_pos g0 2)
  exact log_injOn_pos g2 hr2 e

lemma normal_big (B : ℝ) : ∃ u ∈ Ioi (0 : ℝ), B < skewAt (std normal) u := by
  refine big_of_ratio normal_powers (fun r hr => ?_) B
  have hl : 0 < log (r ^ 2) := log_pos (by nlinarith)
  refine ⟨√(log (r ^ 2)), sqrt_pos.2 hl, ?_⟩
  rw [show M (std normal) (2 * √(log (r ^ 2))) = _ from (normal_mgf _).2, show M (std normal) (√(log (r ^ 2))) = _ from (normal_mgf _).2]
  rw [mul_pow, sq_sqrt hl.le, ← exp_natCast_mul]
  nth_rewrite 2 [← exp_log (show 0 < r ^ 2 by positivity)]
  rw [← exp_add]; congr 1; push_cast; ring

lemma logistic_big (B : ℝ) : ∃ u ∈ Ioo (0 : ℝ) (1 / 3), B < skewAt (std logistic) u := by
  set P := std logistic
  have h := logistic_powers
  have t0 : Tendsto (fun u : ℝ => u) (𝓝[<] (1 / 3)) (𝓝 (1 / 3)) := nhdsWithin_le_nhds
  have cM : ∀ s ∈ Ioo (-1 : ℝ) 1, ContinuousAt (M P) s := fun s hs => by
    have := (continuousOn_mgf (X := id) (μ := P)).continuousAt (isOpen_interior.mem_nhds
      (mem_interior.2 ⟨Ioo (-1) 1, fun t ht => h.near t ht, isOpen_Ioo, hs⟩))
    exact this
  have l1 : Tendsto (fun u => M P u) (𝓝[<] (1 / 3)) (𝓝 (M P (1 / 3))) := (cM _ (by norm_num)).tendsto.comp t0
  have l2 : Tendsto (fun u => M P (2 * u)) (𝓝[<] (1 / 3)) (𝓝 (M P (2 * (1 / 3)))) := (cM _ (by norm_num)).tendsto.comp (t0.const_mul 2)
  have l3 : Tendsto (fun u => M P (3 * u)) (𝓝[<] (1 / 3)) atTop := by
    have near : ∀ᶠ u : ℝ in 𝓝[<] (1 / 3), 0 < u ∧ u < 1 / 3 := Ioo_mem_nhdsLT (by norm_num)
    have g1 : Tendsto (fun u : ℝ => (1 - 3 * u)⁻¹) (𝓝[<] (1 / 3)) atTop := by
      refine tendsto_inv_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, ?_⟩)
      · have := (t0.const_mul 3).const_sub 1; norm_num at this; exact this
      · filter_upwards [near] with u hu; exact show 0 < 1 - 3 * u by linarith [hu.2]
    have hG : ContinuousAt Gamma 1 := Real.hasDerivAt_Gamma_one.continuousAt
    have g2 : Tendsto (fun u : ℝ => Gamma (1 + 3 * u) * Gamma (1 + (1 - 3 * u))) (𝓝[<] (1 / 3)) (𝓝 1) := by
      have hG2 : ContinuousAt Gamma 2 := (differentiableAt_Gamma fun m => by have : (0 : ℝ) ≤ m := m.cast_nonneg; linarith).continuousAt
      have a1 : Tendsto (fun u : ℝ => 1 + 3 * u) (𝓝[<] (1 / 3)) (𝓝 2) := by
        have := (t0.const_mul 3).const_add 1; norm_num at this; exact this
      have a2 : Tendsto (fun u : ℝ => 1 + (1 - 3 * u)) (𝓝[<] (1 / 3)) (𝓝 1) := by
        have := ((t0.const_mul 3).const_sub 1).const_add 1; norm_num at this; exact this
      have := (hG2.tendsto.comp a1).mul (hG.tendsto.comp a2)
      rw [Gamma_two, Gamma_one, one_mul] at this
      exact this
    refine (g1.atTop_mul_pos one_pos g2).congr' ?_
    filter_upwards [near] with u hu
    have hp : 0 < 1 - 3 * u := by linarith [hu.2]
    rw [show M P (3 * u) = _ from (logistic_mgf (by linarith [hu.1]) (by linarith [hu.2])).2, show 1 + (1 - 3 * u) = (1 - 3 * u) + 1 by ring, Gamma_add_one hp.ne']
    field_simp
  have p2 : 0 < M P (2 * (1 / 3)) := h.M_pos _ (h.near _ (by norm_num))
  have l4 : Tendsto (fun u => (M P (3 * u) - 3 * M P u * M P (2 * u)) * (√(M P (2 * u)) ^ 3)⁻¹) (𝓝[<] (1 / 3)) atTop := by
    refine Tendsto.atTop_mul_pos (C := (√(M P (2 * (1 / 3))) ^ 3)⁻¹) (by have := sqrt_pos.2 p2; positivity) ?_ ((l2.sqrt.pow 3).inv₀ (by have := sqrt_pos.2 p2; positivity))
    have := l3.atTop_add (((l1.const_mul 3).mul l2).neg)
    exact this.congr fun u => by ring
  have near : ∀ᶠ u : ℝ in 𝓝[<] (1 / 3), 0 < u ∧ u < 1 / 3 := Ioo_mem_nhdsLT (by norm_num)
  obtain ⟨u, hB, hu⟩ := ((l4.eventually (eventually_gt_atTop |B|)).and near).exists
  refine ⟨u, hu, (le_abs_self B).trans_lt (hB.trans_le ?_)⟩
  have p1 := h.M_pos u (h.near u ⟨by linarith [hu.1], by linarith [hu.2]⟩)
  have q2 := h.M_pos (2 * u) (h.near _ ⟨by linarith [hu.1], by linarith [hu.2]⟩)
  have v := h.var_pos (u := u) hu
  have s2 := sqrt_pos.2 q2
  have num : 0 < M P (3 * u) - 3 * M P u * M P (2 * u) := by
    have := (abs_nonneg B).trans_lt hB
    exact (pos_iff_pos_of_mul_pos this).2 (by positivity)
  rw [h.skew_eq (u := u) hu, ← div_eq_mul_inv]
  have hs := sqrt_pos.2 v
  have hle : √(M P (2 * u) - M P u ^ 2) ≤ √(M P (2 * u)) := sqrt_le_sqrt (by nlinarith [sq_nonneg (M P u)])
  gcongr
  nlinarith [pow_pos p1 3]

end Surpyval.OtherMeasuresSkewnessStarts

#print axioms Surpyval.OtherMeasuresSkewnessStarts.smallest_start
#print axioms Surpyval.OtherMeasuresSkewnessStarts.logistic_big
