import SurpyvalProofs.FrailtyExists

/-!
# Shared frailty: the gamma

Lemma 1 and Theorem 2 of `docs/proofs/frailty.rst` for the gamma frailty.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyExists

namespace Surpyval.FrailtyGamma

/-- The rising product `Γ(D + ν) / Γ(ν)`. -/
lemma gamma_ratio {ν : ℝ} (hν : 0 < ν) (D : ℕ) :
    Gamma (D + ν) / Gamma ν = ∏ k ∈ Finset.range D, (ν + k) := by
  induction D with
  | zero => simp [(Gamma_pos_of_pos hν).ne']
  | succ D ih =>
    rw [Finset.prod_range_succ, ← ih, show ((D + 1 : ℕ) : ℝ) + ν = (D + ν) + 1 by push_cast; ring,
      Gamma_add_one (by positivity)]
    ring

/-- `log (1 + x) / x`, and 1 at 0. -/
noncomputable def logRatio (x : ℝ) : ℝ := dslope (fun x => log (1 + x)) 0 x

lemma logRatio_mul (x : ℝ) : x * logRatio x = log (1 + x) := by
  have := sub_smul_dslope (fun x : ℝ => log (1 + x)) 0 x
  simpa [logRatio] using this

lemma logRatio_zero : logRatio 0 = 1 := by
  have h : HasDerivAt (fun x : ℝ => log (1 + x)) 1 0 := by
    have := ((hasDerivAt_id' (0 : ℝ)).const_add 1).log (by norm_num)
    simpa using this
  rw [logRatio, dslope_same, h.deriv]

lemma logRatio_continuousOn : ContinuousOn logRatio (Ioi (-1)) := by
  refine (continuousOn_dslope (Ioi_mem_nhds (by norm_num))).mpr ⟨?_, ?_⟩
  · refine ContinuousOn.log (by fun_prop) fun x hx => ?_
    have : -1 < x := hx
    linarith
  · exact ((differentiableAt_id.const_add 1).log (by norm_num))

/-- What a group adds with a gamma frailty, in a form that holds at `θ = 0` too. -/
lemma mass_gamma_form {θ : ℝ} (hθ : 0 ≤ θ) (D : ℕ) {H : ℝ} (hH : 0 ≤ H) :
    mass (gammaLaw θ) D H = (∏ k ∈ Finset.range D, (1 + k * θ)) * ((1 + θ * H) ^ D)⁻¹ *
      exp (-(H * logRatio (θ * H))) := by
  rcases hθ.eq_or_lt with rfl | h
  · simp [gammaLaw_zero, mass_dirac, logRatio_zero]
  · have h1 : 0 < 1 + θ * H := by positivity
    rw [mass_gamma h D hH, gamma_ratio (by positivity)]
    have e1 : ∏ k ∈ Finset.range D, (1 + k * θ) = θ ^ D * ∏ k ∈ Finset.range D, (1 / θ + k) := by
      rw [show θ ^ D = ∏ k ∈ Finset.range D, θ by simp, ← Finset.prod_mul_distrib]
      refine Finset.prod_congr rfl fun k _ => ?_
      field_simp
    have e2 : H * logRatio (θ * H) = 1 / θ * log (1 + θ * H) := by
      rw [← logRatio_mul]; field_simp
    have e3 : 1 / θ + H = (1 / θ) * (1 + θ * H) := by field_simp
    rw [e1, e2, e3, mul_rpow (by positivity) h1.le, neg_add, rpow_add (by positivity),
      rpow_add h1, rpow_neg (by positivity) (D : ℝ), rpow_neg h1.le (D : ℝ), rpow_natCast,
      rpow_natCast, rpow_neg (by positivity) (1 / θ), rpow_def_of_pos h1 (-(1 / θ))]
    have : (0 : ℝ) < (1 / θ) ^ (1 / θ) := by positivity
    rw [show log (1 + θ * H) * -(1 / θ) = -(1 / θ * log (1 + θ * H)) by ring]
    field_simp
    rw [← mul_pow, one_div, inv_mul_cancel₀ h.ne', one_pow]

lemma gamma_continuousOn (D : ℕ) {H : ℝ} (hH : 0 < H) :
    ContinuousOn (fun θ => mass (gammaLaw θ) D H) (Ici 0) := by
  have c1 : ContinuousOn (fun θ : ℝ => ∏ k ∈ Finset.range D, (1 + (k : ℝ) * θ)) (Ici 0) :=
    (continuous_finsetProd _ fun k _ => by fun_prop).continuousOn
  have c2 : ContinuousOn (fun θ : ℝ => ((1 + θ * H) ^ D)⁻¹) (Ici 0) := by
    refine ContinuousOn.inv₀
      ((continuous_const.add (continuous_id.mul continuous_const)).pow D).continuousOn fun θ hθ => ?_
    have h0 : (0 : ℝ) ≤ θ := hθ
    have h1 : 0 < 1 + θ * H := by positivity
    exact (pow_pos h1 D).ne'
  have c3 : ContinuousOn (fun θ : ℝ => logRatio (θ * H)) (Ici 0) := by
    refine logRatio_continuousOn.comp (f := fun θ : ℝ => θ * H) (by fun_prop) fun θ hθ => ?_
    have : (0 : ℝ) ≤ θ := hθ
    have : 0 ≤ θ * H := by positivity
    exact mem_Ioi.mpr (by linarith)
  have this := (c1.mul c2).mul (continuousOn_const (c := H) |>.mul c3).neg.rexp
  exact this.congr fun θ hθ => mass_gamma_form hθ D hH.le

/-- The moments of a gamma frailty. -/
lemma gamma_moment {ν s : ℝ} (hν : 0 < ν) (hs : 0 < ν + s) :
    ∫ u, u ^ s ∂(gammaMeasure ν ν) = Gamma (ν + s) / Gamma ν * ν ^ (-s) := by
  rw [gammaMeasure,
    integral_withDensity_eq_integral_toReal_smul (measurable_gammaPDF' _ _) (by simp [gammaPDF])]
  have e : ∀ u ∈ Ioi (0 : ℝ), (gammaPDF ν ν u).toReal • u ^ s =
      ν ^ ν / Gamma ν * (u ^ (ν + s - 1) * exp (-(ν * u))) := by
    intro u hu
    have hu : 0 < u := hu
    rw [gammaPDF, gammaPDFReal, ite_eq_left hu.le, ENNReal.toReal_ofReal (by positivity), smul_eq_mul,
      show (ν + s - 1 : ℝ) = (ν - 1) + s by ring, rpow_add hu]
    ring
  rw [← setIntegral_eq_integral_of_ae_compl_eq_zero (s := Ioi (0 : ℝ)) (by
      have h0 : ∀ᵐ u : ℝ, u ≠ 0 := by simp [ae_iff]
      filter_upwards [h0] with u hu hn
      rw [gammaPDF_of_neg (lt_of_le_of_ne (not_lt.mp hn) hu)]; simp),
    setIntegral_congr_fun measurableSet_Ioi e, integral_const_mul,
    integral_rpow_mul_exp_neg_mul_Ioi hs hν, one_div, inv_rpow hν.le, rpow_add hν, rpow_neg hν.le]
  field_simp

lemma gamma_moment_integrable {ν s : ℝ} (hν : 0 < ν) (hs : 0 < ν + s) :
    Integrable (fun u => u ^ s) (gammaMeasure ν ν) := by
  by_contra h
  have h1 := gamma_moment hν hs
  rw [integral_undef h] at h1
  have := Gamma_pos_of_pos hs
  have := Gamma_pos_of_pos hν
  have : 0 < Gamma (ν + s) / Gamma ν * ν ^ (-s) := by positivity
  linarith

lemma gamma_down_bounded {a : ℝ} (ha : 0 < a) {c : ℝ} (hc : 0 < c) (hca : c ≤ a / 2) (hc1 : c ≤ 1) :
    ∃ B, ∀ ν, a ≤ ν → Gamma (ν + -c) / Gamma ν * ν ^ (- -c) ≤ B := by
  have hcont : ContinuousOn (fun ν : ℝ => Gamma (ν + -c) / Gamma ν * ν ^ (- -c)) (Icc a (max a 2)) := by
    intro ν hν
    have h1 : a ≤ ν := hν.1
    have h2 : 0 < ν := by linarith
    have h3 : 0 < ν + -c := by linarith
    have g (x : ℝ) (hx : 0 < x) : ContinuousAt Gamma x :=
      (differentiableAt_Gamma fun m => by
        have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
        linarith).continuousAt
    have g1 : ContinuousAt (fun x : ℝ => Gamma (x + -c)) ν :=
      ContinuousAt.comp (g := Gamma) (f := fun x : ℝ => x + -c) (g (ν + -c) h3)
        (continuousAt_id.add continuousAt_const)
    exact ((g1.div (g ν h2) (Gamma_pos_of_pos h2).ne').mul
      (continuousAt_rpow_const _ _ (Or.inl h2.ne'))).continuousWithinAt
  obtain ⟨B, hB⟩ := isCompact_Icc.bddAbove_image hcont
  refine ⟨max B 3, fun ν hν => ?_⟩
  have h2 : 0 < ν := by linarith
  rcases le_total ν (max a 2) with h | h
  · exact (hB ⟨ν, ⟨hν, h⟩, rfl⟩).trans (le_max_left _ _)
  · have h3 : 2 ≤ ν := (le_max_right _ _).trans h
    have := isProbabilityMeasure_gammaMeasure h2 h2
    rw [← gamma_moment h2 (by linarith)]
    have i1 := gamma_moment_integrable h2 (s := -1) (by linarith)
    have hpos : ∀ᵐ u ∂(gammaMeasure ν ν), 0 < u := by
      have := (gammaLaw_isFrailty (θ := 1 / ν) (by positivity)).pos
      rwa [gammaLaw, ite_eq_right (by positivity), one_div_one_div] at this
    calc _ ≤ ∫ u, (1 + u ^ (-1 : ℝ)) ∂(gammaMeasure ν ν) := by
          refine integral_mono_ae (gamma_moment_integrable h2 (by linarith)) ((integrable_const _).add i1) ?_
          filter_upwards [hpos] with u hu
          have p := rpow_pos_of_pos hu (-1)
          rcases le_total u 1 with h | h
          · have := rpow_le_rpow_of_exponent_ge hu h (show (-1 : ℝ) ≤ -c by linarith)
            show u ^ (-c) ≤ 1 + u ^ (-1 : ℝ); linarith
          · have := rpow_le_one_of_one_le_of_nonpos h (show -c ≤ 0 by linarith)
            show u ^ (-c) ≤ 1 + u ^ (-1 : ℝ); linarith
      _ = 1 + Gamma (ν + -1) / Gamma ν * ν ^ (- -1 : ℝ) := by
          rw [integral_add (integrable_const _) i1, gamma_moment h2 (by linarith)]; simp
      _ ≤ 3 := by
          have e : Gamma ν = (ν + -1) * Gamma (ν + -1) := by
            rw [← Gamma_add_one (by linarith)]; congr 1; ring
          have g := Gamma_pos_of_pos (show 0 < ν + -1 by linarith)
          rw [e, neg_neg, rpow_one]
          have : Gamma (ν + -1) / ((ν + -1) * Gamma (ν + -1)) * ν = ν / (ν + -1) := by field_simp
          rw [this]
          have : ν / (ν + -1) ≤ 2 := by rw [div_le_iff₀ (by linarith)]; linarith
          linarith
      _ ≤ _ := le_max_right _ _

/-- A small power of a gamma frailty, up and down, has a bounded mean over the variances up to `Θ`. -/
lemma gamma_moments (Θ : ℝ) :
    ∃ c B, 0 < c ∧ c ≤ 1 ∧ 1 ≤ B ∧ ∀ θ ∈ Icc 0 Θ, Moments (gammaLaw θ) c B := by
  set a := 1 / max Θ 1
  have hm : 0 < max Θ 1 := one_pos.trans_le (le_max_right _ _)
  have ha : 0 < a := by positivity
  have ha1 : a ≤ 1 := by
    rw [div_le_one hm]; exact le_max_right _ _
  obtain ⟨B, hB⟩ := gamma_down_bounded ha (c := a / 2) (by positivity) le_rfl (by linarith)
  refine ⟨a / 2, max B 2, by positivity, by linarith,
    (by norm_num : (1 : ℝ) ≤ 2).trans (le_max_right _ _), fun θ hθ => ?_⟩
  rcases hθ.1.eq_or_lt with rfl | h
  · rw [gammaLaw_zero]
    have : (1 : ℝ) ≤ max B 2 := (by norm_num : (1 : ℝ) ≤ 2).trans (le_max_right _ _)
    exact ⟨integrable_dirac (by simp), by simpa, integrable_dirac (by simp), by simpa⟩
  · have hν : 0 < 1 / θ := by positivity
    have hp := (gammaLaw_isFrailty h.le)
    rw [gammaLaw, ite_eq_right h.ne'] at hp ⊢
    have := hp.prob
    have haν : a ≤ 1 / θ := one_div_le_one_div_of_le h (hθ.2.trans (le_max_left _ _))
    have i1 := gamma_moment_integrable hν (s := 1) (by linarith)
    refine ⟨gamma_moment_integrable hν (by linarith), ?_, gamma_moment_integrable hν (by linarith), ?_⟩
    · calc _ ≤ ∫ u, (1 + u ^ (1 : ℝ)) ∂(gammaMeasure (1 / θ) (1 / θ)) := by
            refine integral_mono_ae (gamma_moment_integrable hν (by linarith)) ((integrable_const _).add i1) ?_
            filter_upwards [hp.pos] with u hu
            show u ^ (a / 2) ≤ 1 + u ^ (1 : ℝ)
            rw [rpow_one]
            rcases le_total u 1 with h | h
            · have := rpow_le_one hu.le h (show 0 ≤ a / 2 by linarith)
              linarith
            · have := rpow_le_rpow_of_exponent_le h (show a / 2 ≤ 1 by linarith)
              rw [rpow_one] at this; linarith
        _ = 2 := by
            rw [integral_add (integrable_const _) i1, gamma_moment hν (by linarith), Gamma_add_one hν.ne',
              rpow_neg_one]
            have := Gamma_pos_of_pos hν
            simp only [integral_const, probReal_univ, smul_eq_mul]
            field_simp; norm_num
        _ ≤ _ := le_max_right _ _
    · rw [gamma_moment hν (by linarith)]
      exact (hB _ haν).trans (le_max_left _ _)

/-- **Lemma 1** of `frailty.rst` for the gamma, over the variances up to `Θ`. -/
theorem gamma_tails (Θ : ℝ) (N : ℕ) :
    ∃ C c, 0 < c ∧ ∀ θ ∈ Icc 0 Θ, Tails (gammaLaw θ) N C c := by
  obtain ⟨c, B, h1, h2, h3, h⟩ := gamma_moments Θ
  exact ⟨_, c, h1, fun θ hθ => tails_of_moments (gammaLaw_isFrailty hθ.1) h1 h2 h3 (h θ hθ) N⟩

variable {κ ι γ F : Type*} [Fintype κ] [Fintype ι] [Fintype γ] [Fintype F] [DecidableEq γ]
  (d : Data κ ι γ F)

/-- **Theorem 2** of `frailty.rst` for the gamma: if no direction separates, there is a best answer
over all parameters and each compact set of variances: each range `[0, Θ]`, and each one variance. -/
theorem gamma_best_bounded (hs : d.Spans) (hn : ∀ v, ¬ d.Separates v) {K : Set ℝ} (hK : IsCompact K)
    (hK0 : K.Nonempty) (hKp : ∀ θ ∈ K, 0 ≤ θ) :
    ∃ φ ∈ d.range, ∃ θ ∈ K, ∀ φ' ∈ d.range, ∀ θ' ∈ K,
      d.logLik φ' (gammaLaw θ') ≤ d.logLik φ (gammaLaw θ) := by
  obtain ⟨Θ, hΘ⟩ := hK.bddAbove
  obtain ⟨C, c, hc, h⟩ := gamma_tails Θ (Fintype.card F)
  exact frailty_exists_best d hs hn hK hK0 (fun θ hθ => gammaLaw_isFrailty (hKp θ hθ)) hc
    (fun θ hθ => h θ ⟨hKp θ hθ, hΘ hθ⟩) fun D H hH => (gamma_continuousOn D hH).mono hKp

#print axioms gamma_tails
#print axioms gamma_best_bounded

end Surpyval.FrailtyGamma
