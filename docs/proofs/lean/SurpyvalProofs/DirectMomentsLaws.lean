import Mathlib
import SurpyvalProofs.DirectMomentsCurve
import SurpyvalProofs.DirectSpacingsFit

/-!
# The means of `exp (s U)` for the three standard laws

For Theorem 7 of `docs/proofs/direct_moments_and_spacings.rst`: the smallest extreme value, the logistic and the normal law of `DirectSpacingsFit.lean`, and with them the mean and
the variance of each of the seven families.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.DirectMomentsLaws

open Surpyval.DirectSpacingsLaw Surpyval.DirectSpacingsFit Surpyval.DirectMomentsCurve

/-- The mean and the variance of a law on the line, which has both. -/
structure Moments (P : Measure ℝ) (m v : ℝ) : Prop where
  prob : IsProbabilityMeasure P
  finite : MemLp id 2 P
  mean : ∫ x, x ∂P = m
  var : Var[id; P] = v

/-- The standard law as a measure. -/
noncomputable def std (K : Law) : Measure ℝ := volume.withDensity fun w => ENNReal.ofReal (K.phi w)

lemma meas_phi (K : Law) : Measurable fun w => ENNReal.ofReal (K.phi w) := K.cont_phi.measurable.ennreal_ofReal

instance (K : Law) : IsProbabilityMeasure (std K) := ⟨by
  rw [std, withDensity_apply _ MeasurableSet.univ, setLIntegral_univ,
    ← ofReal_integral_eq_lintegral_ofReal K.integrable_phi (ae_of_all _ fun w => (K.phi_pos w).le)]
  rw [show ∫ w, K.phi w = 1 from K.one, ENNReal.ofReal_one]⟩

lemma integral_std (K : Law) (g : ℝ → ℝ) : ∫ w, g w ∂std K = ∫ w, K.phi w * g w := by
  rw [std, integral_withDensity_eq_integral_toReal_smul (meas_phi K) (ae_of_all _ fun w => ENNReal.ofReal_lt_top)]
  exact integral_congr_ae (ae_of_all _ fun w => by simp [ENNReal.toReal_ofReal (K.phi_pos w).le])

lemma integrable_std (K : Law) (g : ℝ → ℝ) : Integrable g (std K) ↔ Integrable fun w => K.phi w * g w := by
  rw [std, integrable_withDensity_iff_integrable_smul' (meas_phi K) (ae_of_all _ fun w => ENNReal.ofReal_lt_top)]
  refine integrable_congr (ae_of_all _ fun w => ?_)
  simp [ENNReal.toReal_ofReal (K.phi_pos w).le]

/-! ## The three means -/

/-- The smallest extreme value: a gamma function. -/
lemma smallest_mgf {s : ℝ} (hs : -1 < s) :
    Integrable (fun w => exp (s * w)) (std smallest) ∧ ∫ w, exp (s * w) ∂std smallest = Gamma (1 + s) := by
  have e : ∀ w, smallest.phi w * exp (s * w) = |exp w| • (exp (-exp w) * exp w ^ (1 + s - 1)) := fun w => by
    rw [abs_of_pos (exp_pos w), smul_eq_mul, Law.phi, smallest, ← exp_mul, ← exp_add, ← exp_add, ← exp_add]
    congr 1; ring
  have im : exp '' univ = Ioi 0 := by rw [image_univ, range_exp]
  have hd : ∀ w ∈ (univ : Set ℝ), HasDerivWithinAt exp (exp w) univ w := fun w _ => (hasDerivAt_exp w).hasDerivWithinAt
  have hi := GammaIntegral_convergent (by linarith : 0 < 1 + s)
  rw [integrable_std, integral_std]
  simp only [e]
  constructor
  · rw [← integrableOn_univ, ← integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ hd exp_injective.injOn
      (fun x => exp (-x) * x ^ (1 + s - 1)), im]
    exact hi
  · rw [Gamma_eq_integral (by linarith), ← im, integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ hd exp_injective.injOn
      (fun x => exp (-x) * x ^ (1 + s - 1)), setIntegral_univ]

/-- The logistic law: a product of two. -/
lemma logistic_mgf {s : ℝ} (hs : -1 < s) (hs1 : s < 1) :
    Integrable (fun w => exp (s * w)) (std logistic) ∧ ∫ w, exp (s * w) ∂std logistic = Gamma (1 + s) * Gamma (1 - s) := by
  let G : ℝ → ℝ := fun w => 1 - 1 / (1 + exp w)
  have hG : ∀ w, HasDerivAt G (logistic.phi w) w := logistic_slope
  have mono : StrictMono G := strictMono_of_deriv_pos fun w => by rw [(hG w).deriv]; exact logistic.phi_pos w
  have im : G '' univ = Ioo 0 1 := by
    rw [image_univ]
    ext p
    constructor
    · rintro ⟨w, rfl⟩
      have : 0 < exp w := exp_pos w
      have h1 : 1 / (1 + exp w) < 1 := (div_lt_one (by positivity)).2 (by linarith)
      have h2 : 0 < 1 / (1 + exp w) := by positivity
      exact ⟨by simp only [G]; linarith, by simp only [G]; linarith⟩
    · rintro ⟨h0, h1⟩
      have h2 : 0 < 1 - p := by linarith
      refine ⟨log (p / (1 - p)), ?_⟩
      simp only [G]
      rw [exp_log (by positivity)]
      field_simp
      ring
  have e : ∀ w, logistic.phi w * exp (s * w) = |logistic.phi w| • (G w ^ (1 + s - 1) * (1 - G w) ^ (1 - s - 1)) := fun w => by
    have hp : 0 < exp w := exp_pos w
    have h1 : 1 - G w = 1 / (1 + exp w) := by simp only [G]; ring
    have h2 : G w = exp w * (1 / (1 + exp w)) := by simp only [G]; field_simp; ring
    rw [abs_of_pos (logistic.phi_pos w), smul_eq_mul, h1, h2, mul_rpow hp.le (by positivity), add_sub_cancel_left,
      sub_sub_cancel_left, mul_assoc, ← rpow_add (by positivity), add_neg_cancel, rpow_zero, mul_one, ← exp_mul]
    ring_nf
  have hd : ∀ w ∈ (univ : Set ℝ), HasDerivWithinAt G (logistic.phi w) univ w := fun w _ => (hG w).hasDerivWithinAt
  have a1 : 0 < 1 + s := by linarith
  have a2 : 0 < 1 - s := by linarith
  -- the beta integral
  have hc := Complex.betaIntegral_convergent (u := ((1 + s : ℝ) : ℂ)) (v := ((1 - s : ℝ) : ℂ)) (by simpa using a1) (by simpa using a2)
  have ec : ∀ x ∈ Ioo (0 : ℝ) 1, (x : ℂ) ^ (((1 + s : ℝ) : ℂ) - 1) * (1 - (x : ℂ)) ^ (((1 - s : ℝ) : ℂ) - 1) =
      ((x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1) : ℝ) : ℂ) := fun x hx => by
    rw [Complex.ofReal_mul, Complex.ofReal_cpow hx.1.le, Complex.ofReal_cpow (by linarith [hx.2])]
    push_cast; rfl
  have hi : IntegrableOn (fun x : ℝ => x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1)) (Ioo 0 1) := by
    rw [intervalIntegrable_iff_integrableOn_Ioo_of_le zero_le_one] at hc
    have := (integrableOn_congr_fun ec measurableSet_Ioo).1 hc
    exact this.re
  have hv : ∫ x in Ioo (0 : ℝ) 1, x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1) = Gamma (1 + s) * Gamma (1 - s) := by
    have h := Complex.Gamma_mul_Gamma_eq_betaIntegral (s := ((1 + s : ℝ) : ℂ)) (t := ((1 - s : ℝ) : ℂ)) (by simpa using a1) (by simpa using a2)
    have hs2 : ((1 + s : ℝ) : ℂ) + ((1 - s : ℝ) : ℂ) = 2 := by push_cast; ring
    have hb : Complex.betaIntegral ((1 + s : ℝ) : ℂ) ((1 - s : ℝ) : ℂ) =
        ((∫ x in Ioo (0 : ℝ) 1, x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1) : ℝ) : ℂ) := by
      rw [Complex.betaIntegral, intervalIntegral.integral_of_le zero_le_one, integral_Ioc_eq_integral_Ioo,
        setIntegral_congr_fun measurableSet_Ioo ec, integral_complex_ofReal]
    rw [hs2, hb, Complex.Gamma_ofNat_eq_factorial, Complex.Gamma_ofReal, Complex.Gamma_ofReal] at h
    have h' : Gamma (1 + s) * Gamma (1 - s) = ((2 - 1).factorial : ℝ) * ∫ x in Ioo (0 : ℝ) 1, x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1) := by
      exact_mod_cast h
    simpa using h'.symm
  rw [integrable_std, integral_std]
  simp only [e]
  constructor
  · rw [← integrableOn_univ, ← integrableOn_image_iff_integrableOn_abs_deriv_smul MeasurableSet.univ hd mono.injective.injOn
      (fun x => x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1)), im]
    exact hi
  · rw [← hv, ← im, integral_image_eq_integral_abs_deriv_smul MeasurableSet.univ hd mono.injective.injOn
      (fun x => x ^ (1 + s - 1) * (1 - x) ^ (1 - s - 1)), setIntegral_univ]

lemma std_normal : std normal = gaussianReal 0 1 := by
  rw [gaussianReal_of_var_ne_zero _ one_ne_zero, std]
  congr 1
  funext w
  rw [gaussianPDF]
  congr 1
  have hp : 0 < √(2 * π) := by positivity
  simp only [Law.phi, normal, exp_sub, exp_log hp, gaussianPDFReal, NNReal.coe_one, mul_one, sub_zero]
  rw [div_eq_inv_mul]
  congr 2; ring

lemma normal_mgf (s : ℝ) : Integrable (fun w => exp (s * w)) (std normal) ∧ ∫ w, exp (s * w) ∂std normal = exp (s ^ 2 / 2) := by
  rw [std_normal]
  refine ⟨integrable_exp_mul_gaussianReal s, ?_⟩
  have := congrFun (mgf_id_gaussianReal (μ := 0) (v := 1)) s
  simpa [mgf] using this

/-! ## The mean and the variance of each standard law -/

lemma inside {P : Measure ℝ} (h : ∀ s ∈ Ioo (-1 : ℝ) 1, Integrable (fun w => exp (s * w)) P) :
    (0 : ℝ) ∈ interior (integrableExpSet id P) :=
  mem_interior.2 ⟨Ioo (-1) 1, fun s hs => h s hs, isOpen_Ioo, by norm_num⟩

/-- From the log of the mean of `exp (s U)`, and its slopes at 0. -/
lemma moments_of_cgf {P : Measure ℝ} [IsProbabilityMeasure P] (h : ∀ s ∈ Ioo (-1 : ℝ) 1, Integrable (fun w => exp (s * w)) P)
    {L L1 : ℝ → ℝ} {c : ℝ} (hL : ∀ s ∈ Ioo (-1 : ℝ) 1, log (∫ w, exp (s * w) ∂P) = L s)
    (d1 : ∀ s ∈ Ioo (-1 : ℝ) 1, HasDerivAt L (L1 s) s) (d2 : HasDerivAt L1 c 0) : Moments P (L1 0) c := by
  have h0 := inside h
  have near : Ioo (-1 : ℝ) 1 ∈ 𝓝 (0 : ℝ) := Ioo_mem_nhds (by norm_num) (by norm_num)
  have e : ∀ s ∈ Ioo (-1 : ℝ) 1, cgf id P s = L s := fun s hs => hL s hs
  have e1 : ∀ s ∈ Ioo (-1 : ℝ) 1, deriv (cgf id P) s = L1 s := fun s hs =>
    ((d1 s hs).congr_of_eventuallyEq (by filter_upwards [Ioo_mem_nhds hs.1 hs.2] using e)).deriv
  have m1 : ∫ w, w ∂P = L1 0 := by
    have := deriv_cgf_zero h0
    rw [e1 0 (by norm_num)] at this
    simpa using this.symm
  have hv : iteratedDeriv 2 (cgf id P) 0 = c := by
    rw [iteratedDeriv_succ, iteratedDeriv_one]
    exact (d2.congr_of_eventuallyEq (by filter_upwards [near] using e1)).deriv
  refine ⟨inferInstance, memLp_of_mem_interior_integrableExpSet h0 2, m1, ?_⟩
  rw [variance_eq_integral measurable_id.aemeasurable]
  have := iteratedDeriv_two_cgf_eq_integral h0
  rw [hv, e1 0 (by norm_num)] at this
  simpa [m1] using this.symm

lemma psi_slope : HasDerivAt psi (π ^ 2 / 6) 1 := by
  -- the log of the gamma function is smooth at 1
  have h0 : (0 : ℝ) ∈ interior (integrableExpSet id (std smallest)) := inside fun s hs => (smallest_mgf hs.1).1
  have near : Ioo (-1 : ℝ) 1 ∈ 𝓝 (0 : ℝ) := Ioo_mem_nhds (by norm_num) (by norm_num)
  have e1 : ∀ s ∈ Ioo (-1 : ℝ) 1, deriv (cgf id (std smallest)) s = psi (1 + s) := fun s hs => by
    have hd : HasDerivAt (fun s => log (Gamma (1 + s))) (psi (1 + s)) s := by
      simpa [Function.comp_def] using (hasDerivAt_logGamma (by linarith [hs.1] : 0 < 1 + s)).comp s ((hasDerivAt_id s).const_add 1)
    refine (hd.congr_of_eventuallyEq ?_).deriv
    filter_upwards [Ioo_mem_nhds hs.1 hs.2] with t ht
    exact congrArg log (smallest_mgf ht.1).2
  have hd : DifferentiableAt ℝ (fun s => psi (1 + s)) 0 := by
    have := (analyticAt_cgf h0).deriv.differentiableAt
    exact this.congr_of_eventuallyEq (by filter_upwards [near] with s hs using (e1 s hs).symm)
  set c := deriv (fun s => psi (1 + s)) 0 with hc
  have hp : HasDerivAt (fun s => psi (1 + s)) c 0 := hd.hasDerivAt
  have h2 : HasDerivAt (fun t : ℝ => psi (1 + 2 * t)) (c * 2) 0 := by
    have hl : HasDerivAt (fun t : ℝ => 2 * t) 2 0 := by simpa using (hasDerivAt_id (0 : ℝ)).const_mul 2
    exact HasDerivAt.comp (h₂ := fun s => psi (1 + s)) (0 : ℝ) (by simpa using hp) hl
  have h3 := (h2.const_mul 2).sub (hp.const_mul 2)
  have h4 : HasDerivAt G1 (2 * (c * 2) - 2 * c) 0 := h3.congr_of_eventuallyEq
    (by filter_upwards [isOpen_dom.mem_nhds zero_dom] with t ht using G1_eq ht)
  have h5 := h4.unique (hasDerivAt_G1 zero_dom)
  rw [G2_zero] at h5
  have h6 : c = π ^ 2 / 6 := by linarith
  have h7 : HasDerivAt (fun x => psi (1 + (x - 1))) c 1 := by
    have hl : HasDerivAt (fun x : ℝ => x - 1) 1 1 := (hasDerivAt_id (1 : ℝ)).sub_const 1
    simpa [Function.comp_def] using HasDerivAt.comp (h₂ := fun s => psi (1 + s)) (1 : ℝ) (by simpa using hp) hl
  rw [← h6]
  exact h7.congr_of_eventuallyEq (Eventually.of_forall fun x => by simp)

lemma psi_one : psi 1 = -eulerMascheroniConstant := by
  rw [psi, logDeriv_apply, Real.hasDerivAt_Gamma_one.deriv, Gamma_one, div_one]

lemma line_plus {f : ℝ → ℝ} {f' s : ℝ} (h : HasDerivAt f f' (1 + s)) : HasDerivAt (fun s => f (1 + s)) f' s := by
  simpa [Function.comp_def] using h.comp s ((hasDerivAt_id s).const_add 1)
lemma line_minus {f : ℝ → ℝ} {f' s : ℝ} (h : HasDerivAt f f' (1 - s)) : HasDerivAt (fun s => f (1 - s)) (-f') s := by
  simpa [Function.comp_def] using h.comp s ((hasDerivAt_id s).const_sub 1)

lemma std_smallest_moments : Moments (std smallest) (-eulerMascheroniConstant) (π ^ 2 / 6) := by
  have := moments_of_cgf (P := std smallest) (L := fun s => log (Gamma (1 + s))) (L1 := fun s => psi (1 + s)) (c := π ^ 2 / 6)
    (fun s hs => (smallest_mgf hs.1).1) (fun s hs => by rw [(smallest_mgf hs.1).2])
    (fun s hs => line_plus (hasDerivAt_logGamma (by linarith [hs.1]))) (line_plus (by simpa using psi_slope))
  simpa [psi_one] using this

lemma std_logistic_moments : Moments (std logistic) 0 (π ^ 2 / 3) := by
  have := moments_of_cgf (P := std logistic) (L := fun s => log (Gamma (1 + s)) + log (Gamma (1 - s)))
    (L1 := fun s => psi (1 + s) + -psi (1 - s)) (c := π ^ 2 / 6 + - -(π ^ 2 / 6))
    (fun s hs => (logistic_mgf hs.1 hs.2).1)
    (fun s hs => by
      rw [(logistic_mgf hs.1 hs.2).2, log_mul (Gamma_pos_of_pos (by linarith [hs.1])).ne' (Gamma_pos_of_pos (by linarith [hs.2])).ne'])
    (fun s hs => (line_plus (hasDerivAt_logGamma (by linarith [hs.1]))).add (line_minus (hasDerivAt_logGamma (by linarith [hs.2]))))
    ((line_plus (by simpa using psi_slope)).add (line_minus (by simpa using psi_slope)).neg)
  have e : π ^ 2 / 6 + - -(π ^ 2 / 6) = π ^ 2 / 3 := by ring
  rw [e] at this
  simpa using this

lemma std_normal_moments : Moments (std normal) 0 1 := by
  rw [std_normal]
  exact ⟨inferInstance, memLp_id_gaussianReal 2, integral_id_gaussianReal, by simp⟩

/-! ## The families -/

/-- The law of `mu + sigma U`. -/
lemma Moments.affine {P : Measure ℝ} {m v : ℝ} (h : Moments P m v) (mu sigma : ℝ) :
    Moments (P.map fun w => mu + sigma * w) (mu + sigma * m) (sigma ^ 2 * v) := by
  have := h.prob
  have hm : Measurable fun w : ℝ => mu + sigma * w := by fun_prop
  have hi : Integrable (fun w => w) P := h.finite.integrable (by norm_num)
  refine ⟨inferInstance, ?_, ?_, ?_⟩
  · rw [memLp_map_measure_iff aestronglyMeasurable_id hm.aemeasurable]
    exact (memLp_const mu).add (h.finite.const_mul sigma)
  · rw [integral_map (f := fun x => x) hm.aemeasurable aestronglyMeasurable_id, integral_add (integrable_const mu) (hi.const_mul sigma), integral_const_mul, h.mean]
    simp
  · rw [variance_map aemeasurable_id hm.aemeasurable]
    have e : (id ∘ fun w : ℝ => mu + sigma * w) = fun w => mu + sigma * id w := rfl
    rw [e, variance_const_add (h.finite.aestronglyMeasurable.const_mul sigma), variance_const_mul, h.var]

/-- The law of `exp (mu + sigma U)`. -/
lemma moments_exp {P : Measure ℝ} [IsProbabilityMeasure P] {sigma M1 M2 : ℝ} (mu : ℝ)
    (h1 : ∫ w, exp (sigma * w) ∂P = M1) (i2 : Integrable (fun w => exp (2 * sigma * w)) P) (h2 : ∫ w, exp (2 * sigma * w) ∂P = M2) :
    Moments (P.map fun w => exp (mu + sigma * w)) (exp mu * M1) (exp mu ^ 2 * (M2 - M1 ^ 2)) := by
  have hm : Measurable fun w : ℝ => exp (mu + sigma * w) := by fun_prop
  have hp := (inferInstance : IsProbabilityMeasure (P.map fun w => exp (mu + sigma * w)))
  have e1 : ∀ w, exp (mu + sigma * w) = exp mu * exp (sigma * w) := fun w => exp_add _ _
  have e2 : ∀ w, exp (mu + sigma * w) ^ 2 = exp mu ^ 2 * exp (2 * sigma * w) := fun w => by
    rw [e1, mul_pow, pow_two (exp (sigma * w)), ← exp_add]; ring_nf
  have hL : MemLp (fun w => exp (mu + sigma * w)) 2 P := by
    rw [memLp_two_iff_integrable_sq hm.aestronglyMeasurable]
    simp only [e2]; exact i2.const_mul _
  have hL' : MemLp id 2 (P.map fun w => exp (mu + sigma * w)) := by
    rw [memLp_map_measure_iff aestronglyMeasurable_id hm.aemeasurable]; exact hL
  have mean : ∫ x, x ∂(P.map fun w => exp (mu + sigma * w)) = exp mu * M1 := by
    rw [integral_map (f := fun x => x) hm.aemeasurable aestronglyMeasurable_id]
    simp only [e1]; rw [integral_const_mul, h1]
  refine ⟨hp, hL', mean, ?_⟩
  rw [variance_eq_sub hL']
  have : ∫ x, x ^ 2 ∂(P.map fun w => exp (mu + sigma * w)) = exp mu ^ 2 * M2 := by
    rw [integral_map hm.aemeasurable (by fun_prop)]
    simp only [e2]; rw [integral_const_mul, h2]
  simp only [id, Pi.pow_apply]
  rw [this, mean]; ring

/-- The law of a member of a family of `DirectSpacingsFit.lean`. -/
noncomputable def law (D : Family) (mu sigma : ℝ) : Measure ℝ :=
  (std D.law).map fun w => if D.logs then exp (mu + sigma * w) else mu + sigma * w

/-- It has the distribution function of the family, and so that of the package. -/
lemma law_ff (D : Family) (mu : ℝ) {sigma x : ℝ} (hs : 0 < sigma) (hx : D.logs = true → 0 < x) :
    (law D mu sigma).real (Iic x) = D.ff mu sigma x := by
  have hm : Measurable fun w : ℝ => if D.logs then exp (mu + sigma * w) else mu + sigma * w := by
    split_ifs <;> fun_prop
  have e : (fun w : ℝ => if D.logs then exp (mu + sigma * w) else mu + sigma * w) ⁻¹' Iic x = Iic ((D.line x - mu) / sigma) := by
    ext w
    simp only [mem_preimage, mem_Iic, Family.line, le_div_iff₀ hs]
    split_ifs with h
    · rw [← le_log_iff_exp_le (hx h)]; constructor <;> intro <;> linarith
    · constructor <;> intro <;> linarith
  rw [law, map_measureReal_apply hm measurableSet_Iic, e, Family.ff, Law.F, measureReal_def, std,
    withDensity_apply _ measurableSet_Iic, ← ofReal_integral_eq_lintegral_ofReal D.law.integrable_phi.integrableOn
      (ae_of_all _ fun w => (D.law.phi_pos w).le)]
  exact ENNReal.toReal_ofReal (D.law.F_nonneg _)

lemma weibull_moments {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) :
    Moments (law Weibull (log alpha) (1 / beta)) (alpha * Gamma (1 + 1 / beta))
      (alpha ^ 2 * (Gamma (1 + 2 * (1 / beta)) - Gamma (1 + 1 / beta) ^ 2)) := by
  have hb' : 0 < 1 / beta := by positivity
  have h1 := smallest_mgf (s := 1 / beta) (by linarith)
  have h2 := smallest_mgf (s := 2 * (1 / beta)) (by linarith)
  have := moments_exp (P := std smallest) (log alpha) h1.2 h2.1 h2.2
  rw [exp_log ha] at this
  simpa [law, Weibull] using this

/-- A LogLogistic of a shape above 2, with `w = π / beta`. -/
lemma loglogistic_moments {alpha beta : ℝ} (ha : 0 < alpha) (hb : 2 < beta) :
    Moments (law LogLogistic (log alpha) (1 / beta)) (alpha * ((π / beta) / sin (π / beta)))
      (alpha ^ 2 * (2 * (π / beta) / sin (2 * (π / beta)) - ((π / beta) / sin (π / beta)) ^ 2)) := by
  have hb0 : 0 < beta := by linarith
  have hb' : 0 < 1 / beta := by positivity
  have hb2 : 2 * (1 / beta) < 1 := by rw [mul_one_div, div_lt_one hb0]; exact hb
  have refl : ∀ s : ℝ, 0 < s → s < 1 → Gamma (1 + s) * Gamma (1 - s) = π * s / sin (π * s) := fun s h0 h1 => by
    rw [add_comm, Gamma_add_one h0.ne', mul_assoc, Real.Gamma_mul_Gamma_one_sub]; ring
  have h1 := logistic_mgf (s := 1 / beta) (by linarith) (by linarith)
  have h2 := logistic_mgf (s := 2 * (1 / beta)) (by linarith) hb2
  have := moments_exp (P := std logistic) (log alpha) h1.2 h2.1 h2.2
  rw [exp_log ha, refl _ hb' (by linarith), refl _ (by linarith) hb2] at this
  rw [show π * (1 / beta) = π / beta by ring, show π * (2 * (1 / beta)) = 2 * (π / beta) by ring] at this
  simpa [law, LogLogistic] using this

/-- With a shape of 2 or less it has no variance. -/
lemma loglogistic_no_moments {mu beta m v : ℝ} (hb0 : 0 < beta) (hb : beta ≤ 2) : ¬Moments (law LogLogistic mu (1 / beta)) m v := by
  intro h
  have hm : Measurable fun w : ℝ => exp (mu + 1 / beta * w) := by fun_prop
  have h1 := h.finite
  have e0 : law LogLogistic mu (1 / beta) = (std logistic).map fun w => exp (mu + 1 / beta * w) := by simp [law, LogLogistic]
  rw [e0, memLp_map_measure_iff aestronglyMeasurable_id hm.aemeasurable] at h1
  have h2 := (memLp_two_iff_integrable_sq hm.aestronglyMeasurable).1 h1
  rw [integrable_std] at h2
  have hc : 0 < exp mu ^ 2 / 4 := by positivity
  have h3 : IntegrableOn (fun _ : ℝ => exp mu ^ 2 / 4) (Ioi 0) := by
    refine Integrable.mono' h2.integrableOn aestronglyMeasurable_const ?_
    refine (ae_restrict_iff' measurableSet_Ioi).2 (Eventually.of_forall fun w (hw : 0 < w) => ?_)
    rw [norm_of_nonneg hc.le]
    have hs : 1 ≤ 2 * (1 / beta) := by rw [mul_one_div, le_div_iff₀ hb0]; linarith
    have e1 : exp (mu + 1 / beta * w) ^ 2 = exp mu ^ 2 * exp (2 * (1 / beta) * w) := by
      rw [← exp_natCast_mul, ← exp_natCast_mul, ← exp_add]; push_cast; ring_nf
    have e2 : logistic.phi w = exp w / (1 + exp w) ^ 2 := by
      simp only [Law.phi, logistic]
      rw [exp_sub, show 2 * log (1 + exp w) = log ((1 + exp w) ^ 2) by rw [log_pow]; norm_num, exp_log (by positivity)]
    have e3 : exp w ≤ exp (2 * (1 / beta) * w) := exp_le_exp.2 (by nlinarith)
    have e4 : 1 ≤ exp w := one_le_exp hw.le
    change _ ≤ logistic.phi w * exp (mu + 1 / beta * w) ^ 2
    rw [e1, e2, div_mul_eq_mul_div, le_div_iff₀ (by positivity)]
    calc exp mu ^ 2 / 4 * (1 + exp w) ^ 2 ≤ exp mu ^ 2 / 4 * (2 * exp w) ^ 2 := by gcongr; linarith
      _ = exp w * (exp mu ^ 2 * exp w) := by ring
      _ ≤ _ := by gcongr
  rw [integrableOn_const_iff] at h3
  rcases h3 with h4 | h4
  · exact hc.ne' (by simpa using h4)
  · simp at h4

lemma lognormal_moments (mu sigma : ℝ) :
    Moments (law LogNormal mu sigma) (exp (mu + sigma ^ 2 / 2)) (exp (mu + sigma ^ 2 / 2) ^ 2 * (exp (sigma ^ 2) - 1)) := by
  have h1 := normal_mgf sigma
  have h2 := normal_mgf (2 * sigma)
  have := moments_exp (P := std normal) mu h1.2 h2.1 h2.2
  have e1 : exp mu * exp (sigma ^ 2 / 2) = exp (mu + sigma ^ 2 / 2) := (exp_add _ _).symm
  have e2 : exp mu ^ 2 * (exp ((2 * sigma) ^ 2 / 2) - exp (sigma ^ 2 / 2) ^ 2) = exp (mu + sigma ^ 2 / 2) ^ 2 * (exp (sigma ^ 2) - 1) := by
    have e3 : exp ((2 * sigma) ^ 2 / 2) = exp (sigma ^ 2 / 2) ^ 2 * exp (sigma ^ 2) := by
      rw [← exp_natCast_mul, ← exp_add]; congr 1; push_cast; ring
    rw [e3, exp_add]; ring
  rw [e1, e2] at this
  simpa [law, LogNormal] using this

lemma normal_moments (mu sigma : ℝ) : Moments (law DirectSpacingsFit.Normal mu sigma) mu (sigma ^ 2) := by
  simpa [law, DirectSpacingsFit.Normal] using std_normal_moments.affine mu sigma

lemma logistic_moments (mu sigma : ℝ) : Moments (law Logistic mu sigma) mu (sigma ^ 2 * (π ^ 2 / 3)) := by
  simpa [law, Logistic] using std_logistic_moments.affine mu sigma

lemma gumbel_moments (mu sigma : ℝ) :
    Moments (law Gumbel mu sigma) (mu - eulerMascheroniConstant * sigma) (sigma ^ 2 * (π ^ 2 / 6)) := by
  have := std_smallest_moments.affine mu sigma
  rw [show mu + sigma * -eulerMascheroniConstant = mu - eulerMascheroniConstant * sigma by ring] at this
  simpa [law, Gumbel] using this

lemma std_mirror (K : Law) : std K.mirror = (std K).map fun w => 0 + -1 * w := by
  have hm : Measurable fun w : ℝ => 0 + -1 * w := by fun_prop
  ext s hs
  have hs' : MeasurableSet ((fun w : ℝ => 0 + -1 * w) ⁻¹' s) := hm hs
  rw [Measure.map_apply hm hs, std, std, withDensity_apply _ hs, withDensity_apply _ hs',
    ← lintegral_indicator hs, ← lintegral_indicator hs', ← lintegral_neg_eq_self]
  refine lintegral_congr fun w => ?_
  have h : (w ∈ (fun w : ℝ => 0 + -1 * w) ⁻¹' s) ↔ -w ∈ s := by simp
  by_cases hw : -w ∈ s
  · rw [indicator_of_mem hw, indicator_of_mem (h.2 hw), K.mirror_phi, neg_neg]
  · rw [indicator_of_notMem hw, indicator_of_notMem (fun h' => hw (h.1 h'))]

lemma gumbel_lev_moments (mu sigma : ℝ) :
    Moments (law GumbelLEV mu sigma) (mu + eulerMascheroniConstant * sigma) (sigma ^ 2 * (π ^ 2 / 6)) := by
  have h := (std_smallest_moments.affine 0 (-1)).affine mu sigma
  rw [← std_mirror] at h
  rw [show mu + sigma * (0 + -1 * -eulerMascheroniConstant) = mu + eulerMascheroniConstant * sigma by ring,
    show sigma ^ 2 * ((-1) ^ 2 * (π ^ 2 / 6)) = sigma ^ 2 * (π ^ 2 / 6) by ring] at h
  simpa [law, GumbelLEV] using h

end Surpyval.DirectMomentsLaws
