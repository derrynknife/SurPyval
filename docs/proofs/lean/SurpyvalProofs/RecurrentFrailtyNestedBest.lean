import SurpyvalProofs.RecurrentFrailtyNested
import SurpyvalProofs.FrailtyCeiling

/-!
# Recurrent events with nested frailties: there is a best answer

Theorem 18 of `recurrent_frailty.rst`, and the concavity at given variances that is said after it.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyTails Surpyval.FrailtyGamma
open Surpyval.RecurrentFrailtyData Surpyval.RecurrentFrailtyBounded Surpyval.RecurrentFrailtyNested

set_option linter.unusedSectionVars false

namespace Surpyval.RecurrentFrailtyNestedBest

/-! ## The gamma law -/

/-- The small moments of the gamma laws are bounded together, up to any variance. -/
lemma gamma_moments (Θ : ℝ) : ∃ B c, 0 < c ∧ c ≤ 1 ∧ 1 ≤ B ∧ ∀ θ ∈ Icc 0 Θ, Moments (gammaLaw θ) c B := by
  set a := 1 / max Θ 1
  have hm : 0 < max Θ 1 := one_pos.trans_le (le_max_right _ _)
  have ha : 0 < a := by positivity
  have ha1 : a ≤ 1 := by
    rw [div_le_one hm]; exact le_max_right _ _
  obtain ⟨B, hB⟩ := gamma_down_bounded ha (c := a / 2) (by positivity) le_rfl (by linarith)
  have hB2 : (1 : ℝ) ≤ max B 2 := (by norm_num : (1 : ℝ) ≤ 2).trans (le_max_right _ _)
  refine ⟨max B 2, a / 2, by positivity, by linarith, hB2, fun θ hθ => ?_⟩
  rcases hθ.1.eq_or_lt with rfl | h
  · rw [gammaLaw_zero]
    exact ⟨integrable_dirac (by simp), by simp, integrable_dirac (by simp), by simp⟩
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

/-- The variance of the gamma law is `θ`. -/
lemma gamma_variance {θ : ℝ} (hθ : 0 ≤ θ) :
    Integrable (fun v => (v - 1) ^ 2) (gammaLaw θ) ∧ ∫ v, (v - 1) ^ 2 ∂(gammaLaw θ) = θ := by
  rcases hθ.eq_or_lt with rfl | h
  · rw [gammaLaw_zero]
    exact ⟨integrable_dirac (by simp), by simp⟩
  · have hν : 0 < 1 / θ := by positivity
    have := (gammaLaw_isFrailty h.le).prob
    rw [gammaLaw, ite_eq_right h.ne'] at this ⊢
    have i1 := gamma_moment_integrable hν (s := 1) (by linarith)
    have i2 := gamma_moment_integrable hν (s := 2) (by linarith)
    have m1 := gamma_moment hν (s := 1) (by linarith)
    have m2 := gamma_moment hν (s := 2) (by linarith)
    have e : (fun v : ℝ => (v - 1) ^ 2) = fun v => (v ^ (2 : ℝ) - 2 * v ^ (1 : ℝ)) + 1 := by
      ext v; rw [rpow_one, rpow_two]; ring
    have i3 : Integrable (fun v : ℝ => v ^ (2 : ℝ) - 2 * v ^ (1 : ℝ)) (gammaMeasure (1 / θ) (1 / θ)) :=
      i2.sub (i1.const_mul 2)
    rw [e]
    refine ⟨i3.add (integrable_const _), ?_⟩
    have g := Gamma_pos_of_pos hν
    rw [integral_add i3 (integrable_const _), integral_sub i2 (i1.const_mul 2), integral_const_mul, m1, m2,
      show 1 / θ + 2 = (1 / θ + 1) + 1 by ring, Gamma_add_one (by positivity), Gamma_add_one hν.ne',
      rpow_neg_one, rpow_neg hν.le, rpow_two]
    simp only [integral_const, probReal_univ, smul_eq_mul]
    field_simp
    ring

/-- The mean over the gamma law of a bounded function goes on with its parameters and with the variance,
that of 0 included. -/
lemma gamma_mean_continuous {P : Type*} [TopologicalSpace P] [FirstCountableTopology P] {f : P → ℝ → ℝ}
    {S : Set P} {B : ℝ} (hf : ContinuousOn (fun q : P × ℝ => f q.1 q.2) (S ×ˢ Ioi 0))
    (hb : ∀ p ∈ S, ∀ v, 0 < v → |f p v| ≤ B) :
    ContinuousOn (fun q : ℝ × P => ∫ v, f q.2 v ∂(gammaLaw q.1)) (Ici 0 ×ˢ S) := by
  have hv : ∀ p ∈ S, ContinuousOn (f p) (Ioi 0) := fun p hp =>
    hf.comp (f := fun v : ℝ => (p, v)) (by fun_prop) fun v hv => ⟨hp, hv⟩
  rintro ⟨θ₀, p₀⟩ ⟨hθ₀, hp₀⟩
  have hθ₀ : 0 ≤ θ₀ := hθ₀
  have hp₀ : p₀ ∈ S := hp₀
  have hB : 0 ≤ B := (abs_nonneg _).trans (hb p₀ hp₀ 1 one_pos)
  rcases hθ₀.eq_or_lt with rfl | h0
  · -- next to a variance of 0 the law is near 1
    have h1 : ∫ v, f p₀ v ∂(gammaLaw 0) = f p₀ 1 := by rw [gammaLaw_zero, integral_dirac]
    rw [ContinuousWithinAt, Metric.tendsto_nhds]
    intro ε hε
    have h2 := Metric.tendsto_nhds.1 (hf (p₀, 1) ⟨hp₀, mem_Ioi.2 one_pos⟩) (ε / 2) (by positivity)
    rw [nhdsWithin_prod_eq] at h2
    obtain ⟨u, hu, w, hw, huw⟩ := Filter.eventually_prod_iff.1 h2
    obtain ⟨δ, hδ, hδw⟩ := Metric.eventually_nhds_iff.1 (eventually_nhdsWithin_iff.1 hw)
    have h3 : ∀ᶠ θ : ℝ in 𝓝[Ici 0] 0, 2 * B / δ ^ 2 * θ < ε / 2 := by
      have : Tendsto (fun θ : ℝ => 2 * B / δ ^ 2 * θ) (𝓝 0) (𝓝 (2 * B / δ ^ 2 * 0)) :=
        (continuous_const.mul continuous_id).tendsto 0
      rw [mul_zero] at this
      exact (this.eventually (gt_mem_nhds (by positivity))).filter_mono nhdsWithin_le_nhds
    rw [nhdsWithin_prod_eq]
    have h4 := (h3.and self_mem_nhdsWithin).prod_mk (hu.and self_mem_nhdsWithin)
    filter_upwards [h4] with q hq
    obtain ⟨⟨q1, q2⟩, q3, q4⟩ := hq
    have q2 : 0 ≤ q.1 := q2
    have hF := gammaLaw_isFrailty q2
    have := hF.prob
    obtain ⟨g1, g2⟩ := gamma_variance q2
    rw [h1, dist_eq]
    have i1 : Integrable (f q.2) (gammaLaw q.1) := by
      refine Integrable.of_bound ?_ B ?_
      · have := (hv q.2 q4).aestronglyMeasurable (μ := gammaLaw q.1) measurableSet_Ioi
        rwa [Measure.restrict_eq_self_of_ae_mem hF.pos] at this
      · filter_upwards [hF.pos] with v hv' using hb _ q4 _ hv'
    have e : ∫ v, f q.2 v ∂(gammaLaw q.1) - f p₀ 1 = ∫ v, (f q.2 v - f p₀ 1) ∂(gammaLaw q.1) := by
      rw [integral_sub i1 (integrable_const _)]; simp
    rw [e]
    calc _ ≤ ∫ v, |f q.2 v - f p₀ 1| ∂(gammaLaw q.1) := abs_integral_le_integral_abs
      _ ≤ ∫ v, (ε / 2 + 2 * B / δ ^ 2 * (v - 1) ^ 2) ∂(gammaLaw q.1) := by
          refine integral_mono_ae (i1.sub (integrable_const _)).abs
            ((integrable_const _).add (g1.const_mul _)) ?_
          filter_upwards [hF.pos] with v hv'
          show |f q.2 v - f p₀ 1| ≤ ε / 2 + 2 * B / δ ^ 2 * (v - 1) ^ 2
          by_cases hd : |v - 1| < δ
          · have h5 := huw q3 (hδw (by rwa [dist_eq]) hv')
            simp only [dist_eq] at h5
            have : 0 ≤ 2 * B / δ ^ 2 * (v - 1) ^ 2 := by positivity
            linarith
          · push Not at hd
            have h5 : δ ^ 2 ≤ (v - 1) ^ 2 := by rw [← sq_abs (v - 1)]; gcongr
            have h6 : 2 * B ≤ 2 * B / δ ^ 2 * (v - 1) ^ 2 := by
              rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; gcongr
            have h7 := abs_sub (f q.2 v) (f p₀ 1)
            have h8 := hb _ q4 _ hv'
            have h9 := hb _ hp₀ 1 one_pos
            linarith
      _ = ε / 2 + 2 * B / δ ^ 2 * q.1 := by
          rw [integral_add (integrable_const _) (g1.const_mul _), integral_const_mul, g2]; simp
      _ < ε := by linarith
  · -- elsewhere by dominated convergence over the log of the frailty
    have hA : ContinuousAt (fun ν : ℝ => ν * log ν - log (Gamma ν)) (1 / θ₀) := by
      have hν : 0 < 1 / θ₀ := by positivity
      have g : ContinuousAt Gamma (1 / θ₀) := (differentiableAt_Gamma fun m => by
        have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
        linarith).continuousAt
      exact (continuousAt_id.mul (continuousAt_log hν.ne')).sub (g.log (Gamma_pos_of_pos hν).ne')
    have hinv : ContinuousAt (fun q : ℝ × P => 1 / q.1) (θ₀, p₀) :=
      continuousAt_const.div continuousAt_fst h0.ne'
    have near : ∀ᶠ q : ℝ × P in 𝓝[Ici 0 ×ˢ S] (θ₀, p₀), 0 < q.1 ∧ q.1 < 2 * θ₀ ∧ q.2 ∈ S := by
      have h1 : ∀ᶠ q : ℝ × P in 𝓝 (θ₀, p₀), q.1 ∈ Ioo 0 (2 * θ₀) :=
        continuousAt_fst.eventually (Ioo_mem_nhds h0 (by linarith))
      filter_upwards [h1.filter_mono nhdsWithin_le_nhds, self_mem_nhdsWithin] with q a b
        using ⟨a.1, a.2, b.2⟩
    have form : ∀ q : ℝ × P, 0 < q.1 → ∫ v, f q.2 v ∂(gammaLaw q.1) =
        exp (1 / q.1 * log (1 / q.1) - log (Gamma (1 / q.1))) *
          ∫ w, f q.2 (exp w) * exp 0 * exp (-(1 / q.1 * (exp w - w))) := fun q hq => by
      have := FrailtyCeiling.gamma_mixes.mean (1 / q.1) (by positivity) (f q.2)
      rwa [one_div_one_div] at this
    have main : ContinuousWithinAt (fun q : ℝ × P => exp (1 / q.1 * log (1 / q.1) - log (Gamma (1 / q.1))) *
        ∫ w, f q.2 (exp w) * exp 0 * exp (-(1 / q.1 * (exp w - w)))) (Ici 0 ×ˢ S) (θ₀, p₀) := by
      refine ContinuousWithinAt.mul ?_ ?_
      · have := ContinuousAt.comp (g := fun ν : ℝ => ν * log ν - log (Gamma ν))
          (f := fun q : ℝ × P => 1 / q.1) (x := (θ₀, p₀)) hA hinv
        exact this.rexp.continuousWithinAt
      · have hν₁ : 0 < 1 / (2 * θ₀) := by positivity
        have hF := gammaLaw_isFrailty (θ := 1 / (1 / (2 * θ₀))) (by positivity)
        have := hF.prob
        have dom := FrailtyCeiling.gamma_mixes.integrable (1 / (2 * θ₀)) hν₁ (fun _ => B) (integrable_const _)
        refine continuousWithinAt_of_dominated ?_ ?_ dom ?_
        · filter_upwards [near] with q hq
          have c1 : Continuous fun w => f q.2 (exp w) := by
            rw [← continuousOn_univ]
            exact (hv q.2 hq.2.2).comp continuous_exp.continuousOn fun w _ => exp_pos w
          have c2 : Continuous fun w : ℝ => exp (-(1 / q.1 * (exp w - w))) := by fun_prop
          exact ((c1.mul continuous_const).mul c2).aestronglyMeasurable
        · filter_upwards [near] with q hq
          refine ae_of_all _ fun w => ?_
          have h1 : 1 / (2 * θ₀) ≤ 1 / q.1 := one_div_le_one_div_of_le hq.1 hq.2.1.le
          have h2 : 0 ≤ exp w - w := by have := add_one_le_exp w; linarith
          have h3 := hb q.2 hq.2.2 _ (exp_pos w)
          rw [norm_mul, norm_mul, Real.norm_eq_abs, Real.norm_of_nonneg (exp_pos _).le,
            Real.norm_of_nonneg (exp_pos _).le]
          gcongr
        · refine ae_of_all _ fun w => ?_
          have c1 : ContinuousWithinAt (fun q : ℝ × P => f q.2 (exp w)) (Ici 0 ×ˢ S) (θ₀, p₀) := by
            have h1 := hf (p₀, exp w) ⟨hp₀, exp_pos w⟩
            exact ContinuousWithinAt.comp (g := fun q : P × ℝ => f q.1 q.2) (f := fun q : ℝ × P => (q.2, exp w))
              (x := (θ₀, p₀)) h1 (by fun_prop) fun q hq => ⟨hq.2, exp_pos w⟩
          have c2 : ContinuousAt (fun q : ℝ × P => exp (-(1 / q.1 * (exp w - w)))) (θ₀, p₀) :=
            (hinv.mul continuousAt_const).neg.rexp
          exact (c1.mul continuousWithinAt_const).mul c2.continuousWithinAt
    refine main.congr_of_eventuallyEq ?_ (form _ h0)
    filter_upwards [near] with q hq using form q hq.1

/-! ## Theorem 18 -/

variable {E ι γ κ F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [FiniteDimensional ℝ E]
  [Fintype ι] [Fintype γ] [Fintype κ] [Fintype F] [DecidableEq γ] [DecidableEq κ]

/-- The log-likelihood goes on with the parameters and both variances, those of 0 included. -/
lemma nested_continuousOn {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d) :
    ContinuousOn (fun q : E × ℝ × ℝ => nestedLogLik d clus q.1 (gammaLaw q.2.1) (gammaLaw q.2.2))
      (d.range ×ˢ (Ici 0 ×ˢ Ici 0)) := by
  have ha : ∀ g, ContinuousOn (fun φ => d.area φ g) d.range := fun g =>
    ((log_area_continuousOn d g).rexp).congr fun φ hφ => (exp_log (seen_pos hw hφ g)).symm
  have hs : ∀ S : Finset γ, ContinuousOn (fun q : E × ℝ × ℝ => share (gammaLaw q.2.1) (gammaLaw q.2.2) S d.count
      (d.area q.1)) (d.range ×ˢ (Ici 0 ×ˢ Ici 0)) := fun S => by
    have h1 := gamma_mean_continuous (P := E × ℝ) (S := d.range ×ˢ Ici 0)
      (f := fun p v => exp (∑ g ∈ S, chi (gammaLaw p.2) (d.count g) (v * d.area p.1 g)))
      (B := exp (∑ g ∈ S, log (d.count g).factorial)) ?_ fun p hp v hv => by
        rw [abs_of_pos (exp_pos _)]
        exact exp_le_exp.2 (sum_chi_le (gammaLaw_isFrailty hp.2) (seen_pos hw hp.1) hv)
    · exact h1.comp (f := fun q : E × ℝ × ℝ => (q.2.1, q.1, q.2.2)) (by fun_prop)
        fun q hq => ⟨hq.2.1, hq.1, hq.2.2⟩
    · refine (continuousOn_finsetSum _ fun g _ => ?_).rexp
      have c1 : ContinuousOn (fun q : (E × ℝ) × ℝ => q.2 * d.area q.1.1 g) ((d.range ×ˢ Ici 0) ×ˢ Ioi 0) :=
        continuousOn_snd.mul ((ha g).comp (f := fun q : (E × ℝ) × ℝ => q.1.1) (by fun_prop) fun q hq => hq.1.1)
      have pos : ∀ q ∈ (d.range ×ˢ Ici (0 : ℝ)) ×ˢ Ioi (0 : ℝ), 0 < q.2 * d.area q.1.1 g := fun q hq =>
        mul_pos hq.2 (seen_pos hw hq.1.1 g)
      have c2 := (FrailtyExists.mass_continuousOn (law := gammaLaw) (K := Ici 0) (fun θ hθ => gammaLaw_isFrailty hθ)
        (d.count g) fun H hH => gamma_continuousOn (d.count g) hH).comp
        (f := fun q : (E × ℝ) × ℝ => (q.1.2, q.2 * d.area q.1.1 g))
        ((by fun_prop : ContinuousOn (fun q : (E × ℝ) × ℝ => q.1.2) ((d.range ×ˢ Ici 0) ×ˢ Ioi 0)).prodMk c1) fun q hq => ⟨hq.1.2, pos q hq⟩
      exact (c2.log fun q hq => ((gammaLaw_isFrailty hq.1.2).mass_pos _ (pos q hq)).ne').add
        (continuousOn_const.mul (c1.log fun q hq => (pos q hq).ne'))
  have h0 : ContinuousOn (fun q : E × ℝ × ℝ => (d.events q.1 - ∑ g, d.count g * log (d.area q.1 g)) +
      ∑ k, log (share (gammaLaw q.2.1) (gammaLaw q.2.2) (Finset.univ.filter fun g => clus g = k) d.count
        (d.area q.1))) (d.range ×ˢ (Ici 0 ×ˢ Ici 0)) := by
    refine ContinuousOn.add (ContinuousOn.sub ?_ ?_) (continuousOn_finsetSum _ fun k _ => (hs _).log fun q hq =>
      (share_pos (gammaLaw_isFrailty hq.2.1) (gammaLaw_isFrailty hq.2.2) (seen_pos hw hq.1)).ne')
    · refine continuousOn_finsetSum _ fun f _ => ?_
      have h1 : Continuous fun q : E × ℝ × ℝ => at' d (d.at f) (d.v f) q.1 :=
        (at' d (d.at f) (d.v f)).continuous_of_finiteDimensional.comp continuous_fst
      simpa only [at'_eq] using h1.continuousOn
    · exact continuousOn_finsetSum _ fun g _ => continuousOn_const.mul
        ((log_area_continuousOn d g).comp continuousOn_fst fun q hq => hq.1)
  exact h0.congr fun q hq =>
    nestedLogLik_eq clus hw (gammaLaw_isFrailty hq.2.1) (gammaLaw_isFrailty hq.2.2) hq.1

/-- `φ`, the variance `θc` of the clusters' factors and that `θi` of the items' are best over all. -/
def NestedBest (d : Watch E ι γ F) (clus : γ → κ) (φ : E) (θc θi : ℝ) : Prop :=
  φ ∈ d.range ∧ 0 ≤ θc ∧ 0 ≤ θi ∧ ∀ φ' ∈ d.range, ∀ θc' θi', 0 ≤ θc' → 0 ≤ θi' →
    nestedLogLik d clus φ' (gammaLaw θc') (gammaLaw θi') ≤ nestedLogLik d clus φ (gammaLaw θc) (gammaLaw θi)

theorem nested_best_of_early [Nonempty F] {d : Watch E ι γ F} (clus : γ → κ) (hw : Seen d)
    (hn : ∀ x, ¬ d.Direction x) (hf : Fresh d) (he : RecurrentFrailtyBest.Early d) (hr : d.range.Nonempty) :
    ∃ φ θc θi, NestedBest d clus φ θc θi := by
  obtain ⟨φ₀, hφ₀⟩ := hr
  obtain ⟨Θ, hΘ, h1⟩ := nested_falls clus hw he (fun θ hθ => gammaLaw_isFrailty hθ) FrailtyEnd.gamma_flattens
    (nestedLogLik d clus φ₀ (gammaLaw 0) (gammaLaw 0))
  obtain ⟨B, c, hc0, hc1, hB, hm⟩ := gamma_moments Θ
  set c' := c / (Fintype.card γ + 1) with hc'
  have hG : (0 : ℝ) ≤ Fintype.card γ := Nat.cast_nonneg _
  have hc'0 : 0 < c' := by positivity
  have hcS : c' * Fintype.card γ ≤ c := by
    rw [hc', div_mul_eq_mul_div, div_le_iff₀ (by positivity)]; nlinarith
  have hc'c : c' ≤ c := by
    rw [hc', div_le_iff₀ (by positivity)]; nlinarith
  obtain ⟨φ, hφ, ⟨θc, θi⟩, hθ, h2⟩ := best_of_capped d (T := ℝ × ℝ)
    (L := fun φ t => nestedLogLik d clus φ (gammaLaw t.1) (gammaLaw t.2)) hn hf isClosed_univ
    (by simpa using ⟨φ₀, hφ₀⟩) (isCompact_Icc.prod isCompact_Icc : IsCompact (Icc 0 Θ ×ˢ Icc 0 Θ))
    ⟨(0, 0), ⟨le_rfl, hΘ⟩, le_rfl, hΘ⟩ hc'0
    (fun φ hφ t ht => nested_capped clus hw (gammaLaw_isFrailty ht.1.1) (gammaLaw_isFrailty ht.2.1) hc'0.le hcS hB
      (tails_weaker (tails_of_moments (gammaLaw_isFrailty ht.2.1) hc0 hc1 hB (hm _ ht.2) _) hc'c) (hm _ ht.1) hφ)
    ((nested_continuousOn clus hw).mono (prod_mono le_rfl (prod_mono (fun x h => h.1) fun x h => h.1)))
  refine ⟨φ, θc, θi, hφ.2, hθ.1.1, hθ.2.1, fun φ' hφ' θc' θi' hc hi => ?_⟩
  have h0 := h2 φ₀ ⟨trivial, hφ₀⟩ (0, 0) ⟨⟨le_rfl, hΘ⟩, le_rfl, hΘ⟩
  by_cases h : θc' ≤ Θ ∧ θi' ≤ Θ
  · exact h2 φ' ⟨trivial, hφ'⟩ (θc', θi') ⟨⟨hc, h.1⟩, hi, h.2⟩
  · have h3 : Θ ≤ θc' ∨ Θ ≤ θi' := by
      by_contra hcon
      push Not at hcon
      exact h ⟨hcon.1.le, hcon.2.le⟩
    exact (h1 θc' θi' hc hi h3 φ' hφ').le.trans h0

/-- **Theorem 18** of recurrent_frailty.rst (enough). Let there be no direction, let some event be before
the end of its window, and for a power law let something be watched from age 0. Then there is a best answer
of the nested model, with both variances finite. (`group` gives the item of a window, and `clus` the cluster
of an item.) -/
theorem recurrent_nested_best {κ' : Type*} [Fintype κ'] {power : Prop} {z : ι → κ' → ℝ} {lo : ι → Option ℝ}
    {hi : ι → ℝ} {group : ι → γ} {«at» : F → ι} {v : F → ℝ} {h₁ : ¬ power → ∀ i, lo i ≠ none}
    {h₂ : ∀ i, ∀ p, lo i = some p → p < hi i}
    {h₃ : ∀ f, v f ≤ hi («at» f) ∧ ∀ p, lo («at» f) = some p → p < v f} (clus : γ → κ)
    (hw : ∀ g, ∃ i, group i = g) (hn : ∀ x, ¬ (shared power z lo hi group «at» v h₁ h₂ h₃).Direction x)
    (he : ∃ f, v f < hi («at» f)) (hf : power → ∃ i, lo i = none) :
    ∃ φ θc θi, NestedBest (shared power z lo hi group «at» v h₁ h₂ h₃) clus φ θc θi := by
  obtain ⟨f, hf'⟩ := he
  have : Nonempty F := ⟨f⟩
  exact nested_best_of_early clus hw hn (fun i hi' => by obtain ⟨i', h⟩ := hf hi'; exact ⟨i', h, rfl⟩)
    (fun _ => Or.inr ⟨f, rfl, RecurrentFrailtyBest.before_own _ hf'⟩) RecurrentFrailtyBest.shared_range

end Surpyval.RecurrentFrailtyNestedBest

#print axioms Surpyval.RecurrentFrailtyNestedBest.recurrent_nested_best
