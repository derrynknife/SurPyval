import SurpyvalProofs.RecurrentFrailtyGumbel

/-!
# A Normal variable and the log of an exponential one, mixed

For Theorems 23 and 24 of `recurrent_frailty.rst`: the mean of `h z`, with `z` Normal (its density is in `h`),
times the density at `t` of `-ρ z + q x`, where `x` is the log of an exponential variable (`mix`). It is given
in a form that holds for `q = 0` as well, where `t` tells `z` exactly, and it is continuous there.
-/

open MeasureTheory Real Set Filter Topology
open Surpyval.RecurrentFrailtyGumbel

namespace Surpyval.RecurrentFrailtyMix

/-- For `q > 0` it is `∫ z, h z * (gum ((t + ρ z) / q) / q)` (`mix_left`). -/
noncomputable def mix (h : ℝ → ℝ) (q ρ t : ℝ) : ℝ :=
  if ρ = 0 then ∫ z, h z * (gum (t / q) / q) else 1 / |ρ| * ∫ x, gum x * h ((q * x - t) / ρ)

lemma mix_right {h : ℝ → ℝ} {q ρ t : ℝ} (hρ : ρ ≠ 0) :
    mix h q ρ t = 1 / |ρ| * ∫ x, gum x * h ((q * x - t) / ρ) := by rw [mix, ite_eq_right hρ]

lemma mix_left {h : ℝ → ℝ} {q ρ t : ℝ} (hq : 0 < q) : mix h q ρ t = ∫ z, h z * (gum ((t + ρ * z) / q) / q) := by
  by_cases hρ : ρ = 0
  · rw [mix, ite_eq_left hρ]; simp only [hρ, zero_mul, add_zero]
  rw [mix_right hρ]
  set G : ℝ → ℝ := fun z => h z * (gum ((t + ρ * z) / q) / q) with hG
  have e1 : ∀ x, G (q / ρ * x + -t / ρ) = 1 / q * (gum x * h ((q * x - t) / ρ)) := fun x => by
    have a1 : q / ρ * x + -t / ρ = (q * x - t) / ρ := by field_simp; ring
    have a2 : (t + ρ * ((q * x - t) / ρ)) / q = x := by field_simp; ring
    simp only [hG, a1, a2]; ring
  have e2 : ∫ x, G (q / ρ * x + -t / ρ) = |(q / ρ)⁻¹| * ∫ z, G z := by
    rw [Measure.integral_comp_mul_left (fun x => G (x + -t / ρ)) (q / ρ), integral_add_right_eq_self G, smul_eq_mul]
  simp only [e1] at e2
  rw [integral_const_mul, inv_div, abs_div, abs_of_pos hq] at e2
  have h1 : 0 < |ρ| := abs_pos.2 hρ
  have h2 : 1 / |ρ| * ∫ x, gum x * h ((q * x - t) / ρ) = q / |ρ| * (1 / q * ∫ x, gum x * h ((q * x - t) / ρ)) := by
    field_simp
  rw [h2, e2]; field_simp

/-- Both signs together change nothing but the sign of `z`. -/
lemma mix_neg (h : ℝ → ℝ) (q ρ t : ℝ) : mix (fun z => h (-z)) q (-ρ) t = mix h q ρ t := by
  by_cases hρ : ρ = 0
  · simp only [mix, hρ, neg_zero, ite_true]
    rw [integral_mul_const, integral_mul_const, integral_neg_eq_self (f := h)]
  rw [mix_right hρ, mix_right (neg_ne_zero.2 hρ), abs_neg]
  congr 2; ext x; congr 2; field_simp

section bounds
variable {h : ℝ → ℝ} {q ρ t : ℝ}

lemma right_integrable {C : ℝ} (hc : Continuous h) (h0 : ∀ z, 0 ≤ h z) (h1 : ∀ z, h z ≤ C) :
    Integrable fun x => gum x * h ((q * x - t) / ρ) := by
  refine (gum_integrable.mul_const C).mono' (gum_continuous.mul (hc.comp (by fun_prop))).aestronglyMeasurable
    (ae_of_all _ fun x => ?_)
  rw [Real.norm_of_nonneg (mul_nonneg (gum_pos x).le (h0 _))]
  exact mul_le_mul_of_nonneg_left (h1 _) (gum_pos x).le

lemma left_integrable (hq : 0 < q) (hi : Integrable h) (h0 : ∀ z, 0 ≤ h z) :
    Integrable fun z => h z * (gum ((t + ρ * z) / q) / q) := by
  have hg : Continuous fun z => gum ((t + ρ * z) / q) / q := (gum_continuous.comp (by fun_prop)).div_const _
  refine (hi.mul_const (1 / q)).mono' (hi.aestronglyMeasurable.mul hg.aestronglyMeasurable) (ae_of_all _ fun z => ?_)
  have h1 : gum ((t + ρ * z) / q) ≤ 1 := (gum_le _).trans (exp_le_one_iff.2 (by simp))
  rw [Real.norm_of_nonneg (mul_nonneg (h0 z) (div_pos (gum_pos _) hq).le)]
  exact mul_le_mul_of_nonneg_left (by gcongr) (h0 z)

lemma mix_pos (hc : Continuous h) (h0 : ∀ z, 0 < h z) {C : ℝ} (h1 : ∀ z, h z ≤ C) (hi : Integrable h)
    (hq : 0 ≤ q) (hqρ : q ≠ 0 ∨ ρ ≠ 0) : 0 < mix h q ρ t := by
  by_cases hρ : ρ = 0
  · have hq' : 0 < q := lt_of_le_of_ne hq (hqρ.resolve_right (not_not.2 hρ)).symm
    rw [mix_left hq']
    refine (integral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun z =>
      (mul_pos (h0 z) (div_pos (gum_pos _) hq')).le) (left_integrable hq' hi fun z => (h0 z).le)).2 ?_
    rw [show Function.support (fun z => h z * (gum ((t + ρ * z) / q) / q)) = univ from
      Set.eq_univ_of_forall fun z => (mul_pos (h0 z) (div_pos (gum_pos _) hq')).ne']
    simp
  · rw [mix_right hρ]
    refine mul_pos (by have := abs_pos.2 hρ; positivity) ?_
    refine (integral_pos_iff_support_of_nonneg_ae (ae_of_all _ fun x => (mul_pos (gum_pos x) (h0 _)).le)
      (right_integrable hc (fun z => (h0 z).le) h1)).2 ?_
    rw [show Function.support (fun x => gum x * h ((q * x - t) / ρ)) = univ from
      Set.eq_univ_of_forall fun x => (mul_pos (gum_pos x) (h0 _)).ne']
    simp

/-- The density of the mixed variable is at most `4 / ε`, with `ε` the larger of `q` and `|ρ|`, and falls with
`|t| / ε`. -/
lemma mix_le {C ε : ℝ} (hc : Continuous h) (h0 : ∀ z, 0 ≤ h z) (h1 : ∀ z, h z ≤ C * exp (-|z|)) (hC : 0 ≤ C)
    (hq : 0 ≤ q) (hε : ε = max q |ρ|) (hε0 : 0 < ε) (t : ℝ) :
    mix h q ρ t ≤ C * (4 / ε * exp (-(|t| / (2 * ε)))) := by
  have hqε : q ≤ ε := hε ▸ le_max_left _ _
  have hρε : |ρ| ≤ ε := hε ▸ le_max_right _ _
  have hx := exp_abs_integrable (show (0 : ℝ) < 1 / 2 by norm_num)
  have tri : ∀ x z : ℝ, t = q * x - ρ * z → |t| / (2 * ε) ≤ |x| / 2 + |z| / 2 := fun x z e => by
    have h2 : |t| ≤ ε * (|x| + |z|) := by
      rw [e]
      calc _ ≤ |q * x| + |ρ * z| := abs_sub _ _
        _ = q * |x| + |ρ| * |z| := by rw [abs_mul, abs_mul, abs_of_nonneg hq]
        _ ≤ ε * |x| + ε * |z| := by gcongr
        _ = _ := by ring
    rw [div_le_iff₀ (by positivity)]; linarith
  have key : ∀ x z : ℝ, t = q * x - ρ * z → exp (-|z|) * gum x ≤
      exp (-(|t| / (2 * ε))) * (exp (-(1 / 2 * |z|)) * exp (-(1 / 2 * |x|))) := fun x z e => by
    have h2 := tri x z e
    calc _ ≤ exp (-|z|) * exp (-|x|) := by gcongr; exact gum_le x
      _ ≤ _ := by rw [← exp_add, ← exp_add, ← exp_add, exp_le_exp]; linarith
  have one : ∀ y : ℝ, exp (-(1 / 2 * |y|)) ≤ 1 := fun y => exp_le_one_iff.2 (by
    have := abs_nonneg y; linarith)
  have hb : ∀ z, h z ≤ C := fun z => (h1 z).trans (mul_le_of_le_one_right hC (exp_le_one_iff.2 (by simp)))
  rcases max_choice q |ρ| with hm | hm
  · rw [hm] at hε
    have hq0 : 0 < q := hε ▸ hε0
    rw [mix_left hq0]
    have hi : Integrable h := ((exp_abs_integrable one_pos).const_mul C).mono' hc.aestronglyMeasurable
      (ae_of_all _ fun z => by rw [Real.norm_of_nonneg (h0 z)]; simpa using h1 z)
    calc _ ≤ ∫ z, C * exp (-(|t| / (2 * ε))) / q * exp (-(1 / 2 * |z|)) := by
          refine integral_mono (left_integrable hq0 hi h0) (hx.const_mul _) fun z => ?_
          have h2 := key ((t + ρ * z) / q) z (by field_simp; ring)
          have h3 : exp (-|z|) * gum ((t + ρ * z) / q) ≤ exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |z|)) :=
            h2.trans (mul_le_mul_of_nonneg_left (mul_le_of_le_one_right (exp_pos _).le (one _)) (exp_pos _).le)
          show h z * (gum ((t + ρ * z) / q) / q) ≤ _
          calc _ ≤ C * exp (-|z|) * (gum ((t + ρ * z) / q) / q) :=
                mul_le_mul_of_nonneg_right (h1 z) (div_pos (gum_pos _) hq0).le
            _ = C / q * (exp (-|z|) * gum ((t + ρ * z) / q)) := by ring
            _ ≤ C / q * (exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |z|))) := by gcongr
            _ = _ := by ring
      _ = _ := by rw [integral_const_mul, exp_abs_half, hε]; ring
  · rw [hm] at hε
    have hρ0 : 0 < |ρ| := hε ▸ hε0
    have hρ : ρ ≠ 0 := abs_pos.1 hρ0
    rw [mix_right hρ]
    calc _ ≤ 1 / |ρ| * ∫ x, C * exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |x|)) := by
          refine mul_le_mul_of_nonneg_left (integral_mono (right_integrable hc h0 hb) (hx.const_mul _) fun x => ?_)
            (by positivity)
          have h2 := key x ((q * x - t) / ρ) (by field_simp; ring)
          have h3 : exp (-|(q * x - t) / ρ|) * gum x ≤ exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |x|)) :=
            h2.trans (mul_le_mul_of_nonneg_left (mul_le_of_le_one_left (exp_pos _).le (one _)) (exp_pos _).le)
          show gum x * h ((q * x - t) / ρ) ≤ _
          calc _ ≤ gum x * (C * exp (-|(q * x - t) / ρ|)) := mul_le_mul_of_nonneg_left (h1 _) (gum_pos x).le
            _ = C * (exp (-|(q * x - t) / ρ|) * gum x) := by ring
            _ ≤ C * (exp (-(|t| / (2 * ε))) * exp (-(1 / 2 * |x|))) := by gcongr
            _ = _ := by ring
      _ = _ := by rw [integral_const_mul, exp_abs_half, hε]; ring

/-- With the density of the log of the exponential variable at most 1. -/
lemma mix_le_mass (hq : 0 < q) (hi : Integrable h) (h0 : ∀ z, 0 ≤ h z) : mix h q ρ t ≤ 1 / q * ∫ z, h z := by
  rw [mix_left hq, ← integral_const_mul]
  refine integral_mono (left_integrable hq hi h0) (hi.const_mul _) fun z => ?_
  have h1 : gum ((t + ρ * z) / q) ≤ 1 := (gum_le _).trans (exp_le_one_iff.2 (by simp))
  show h z * (gum ((t + ρ * z) / q) / q) ≤ 1 / q * h z
  rw [mul_comm (1 / q)]
  exact mul_le_mul_of_nonneg_left (by gcongr) (h0 z)

/-- With `h` at most an exponential whose rate is small against `ρ / q`. -/
lemma mix_le_exp (hρ : ρ ≠ 0) {D s : ℝ} (hc : Continuous h) (h0 : ∀ z, 0 ≤ h z) {C : ℝ} (hb : ∀ z, h z ≤ C)
    (hD : 0 ≤ D) (h1 : ∀ z, h z ≤ D * exp (s * z)) (hs : |s * q / ρ| ≤ 1 / 2) :
    mix h q ρ t ≤ 4 * D / |ρ| * exp (s * (-t / ρ)) := by
  have hρ0 : 0 < |ρ| := abs_pos.2 hρ
  have hx := exp_abs_integrable (show (0 : ℝ) < 1 / 2 by norm_num)
  rw [mix_right hρ]
  calc _ ≤ 1 / |ρ| * ∫ x, D * exp (s * (-t / ρ)) * exp (-(1 / 2 * |x|)) := by
        refine mul_le_mul_of_nonneg_left (integral_mono (right_integrable hc h0 hb) (hx.const_mul _) fun x => ?_)
          (by positivity)
        show gum x * h ((q * x - t) / ρ) ≤ _
        have h2 : s * ((q * x - t) / ρ) = s * (-t / ρ) + s * q / ρ * x := by ring
        have h3 : s * q / ρ * x ≤ 1 / 2 * |x| := (le_abs_self _).trans (by rw [abs_mul]; gcongr)
        calc _ ≤ exp (-|x|) * (D * exp (s * ((q * x - t) / ρ))) :=
              mul_le_mul (gum_le x) (h1 _) (h0 _) (exp_pos _).le
          _ ≤ exp (-|x|) * (D * exp (s * (-t / ρ) + 1 / 2 * |x|)) := by rw [h2]; gcongr
          _ = D * exp (s * (-t / ρ)) * (exp (-|x|) * exp (1 / 2 * |x|)) := by rw [exp_add]; ring
          _ = _ := by rw [← exp_add]; ring_nf
    _ = _ := by rw [integral_const_mul, exp_abs_half]; ring

end bounds

/-- The mean goes on with all it depends on, `q = 0` included. -/
lemma mix_continuousOn {P : Type*} [TopologicalSpace P] [FirstCountableTopology P] {S : Set P} {h : P → ℝ → ℝ}
    {q ρ t C : P → ℝ} (hq : ContinuousOn q S) (hρ : ContinuousOn ρ S) (ht : ContinuousOn t S) (hC : ContinuousOn C S)
    (hq0 : ∀ p ∈ S, 0 ≤ q p) (hqρ : ∀ p ∈ S, q p ≠ 0 ∨ ρ p ≠ 0)
    (hh : ContinuousOn (fun x : P × ℝ => h x.1 x.2) (S ×ˢ univ)) (h0 : ∀ p ∈ S, ∀ z, 0 ≤ h p z)
    (hb : ∀ p ∈ S, ∀ z, h p z ≤ C p * exp (-|z|)) : ContinuousOn (fun p => mix (h p) (q p) (ρ p) (t p)) S := by
  intro p₀ hp₀
  have hh1 : ∀ p ∈ S, Continuous (h p) := fun p hp => by
    rw [← continuousOn_univ]
    exact hh.comp (f := fun z : ℝ => (p, z)) (by fun_prop) fun z _ => ⟨hp, mem_univ z⟩
  have hCn : ∀ᶠ p in 𝓝[S] p₀, C p ≤ C p₀ + 1 := (hC p₀ hp₀).eventually (ge_mem_nhds (by linarith))
  have hC0 : ∀ p ∈ S, 0 ≤ C p := fun p hp => by
    have := (h0 p hp 0).trans (hb p hp 0); simpa using this
  have le1 : ∀ z : ℝ, exp (-|z|) ≤ 1 := fun z => exp_le_one_iff.2 (by simp)
  by_cases h1 : ρ p₀ = 0
  · -- `q > 0`
    have hq1 : 0 < q p₀ := lt_of_le_of_ne (hq0 p₀ hp₀) ((hqρ p₀ hp₀).resolve_right (not_not.2 h1)).symm
    have near : ∀ᶠ p in 𝓝[S] p₀, q p₀ / 2 < q p := (hq p₀ hp₀).eventually (lt_mem_nhds (by linarith))
    have main : ContinuousWithinAt (fun p => ∫ z, h p z * (gum ((t p + ρ p * z) / q p) / q p)) S p₀ := by
      refine continuousWithinAt_of_dominated (bound := fun z => (C p₀ + 1) * exp (-(1 * |z|)) * (2 / q p₀)) ?_ ?_
        (((exp_abs_integrable one_pos).const_mul _).mul_const _) ?_
      · filter_upwards [self_mem_nhdsWithin] with p hp
        exact ((hh1 p hp).mul ((gum_continuous.comp (by fun_prop)).div_const _)).aestronglyMeasurable
      · filter_upwards [self_mem_nhdsWithin, hCn, near] with p hp h2 h3
        refine ae_of_all _ fun z => ?_
        have hqp : 0 < q p := by linarith
        have h4 : gum ((t p + ρ p * z) / q p) ≤ 1 := (gum_le _).trans (le1 _)
        rw [Real.norm_of_nonneg (mul_nonneg (h0 p hp z) (div_pos (gum_pos _) hqp).le), one_mul]
        have h5 : gum ((t p + ρ p * z) / q p) / q p ≤ 2 / q p₀ := by
          rw [div_le_div_iff₀ hqp hq1]; nlinarith [gum_pos ((t p + ρ p * z) / q p)]
        refine mul_le_mul ((hb p hp z).trans ?_) h5 (div_pos (gum_pos _) hqp).le
          (mul_nonneg (by linarith [hC0 p₀ hp₀]) (exp_pos _).le)
        gcongr
      · refine ae_of_all _ fun z => ?_
        have c1 : ContinuousWithinAt (fun p => h p z) S p₀ :=
          (hh.comp (f := fun p => (p, z)) (by fun_prop) fun p hp => ⟨hp, mem_univ z⟩) p₀ hp₀
        have c2 : ContinuousWithinAt (fun p => (t p + ρ p * z) / q p) S p₀ :=
          ((ht p₀ hp₀).add ((hρ p₀ hp₀).mul continuousWithinAt_const)).div (hq p₀ hp₀) hq1.ne'
        exact c1.mul ((gum_continuous.continuousAt.comp_continuousWithinAt c2).div (hq p₀ hp₀) hq1.ne')
    refine main.congr_of_eventuallyEq ?_ (mix_left hq1)
    filter_upwards [near] with p hp using mix_left (by linarith)
  · have h1' : 0 < |ρ p₀| := abs_pos.2 h1
    have near : ∀ᶠ p in 𝓝[S] p₀, |ρ p₀| / 2 < |ρ p| := (hρ p₀ hp₀).abs.eventually (lt_mem_nhds (by linarith))
    have main : ContinuousWithinAt (fun p => 1 / |ρ p| * ∫ x, gum x * h p ((q p * x - t p) / ρ p)) S p₀ := by
      refine ContinuousWithinAt.mul (continuousWithinAt_const.div (hρ p₀ hp₀).abs h1'.ne') ?_
      refine continuousWithinAt_of_dominated (bound := fun x => gum x * (C p₀ + 1)) ?_ ?_ (gum_integrable.mul_const _) ?_
      · filter_upwards [self_mem_nhdsWithin] with p hp
        exact (gum_continuous.mul ((hh1 p hp).comp (by fun_prop))).aestronglyMeasurable
      · filter_upwards [self_mem_nhdsWithin, hCn] with p hp h2
        refine ae_of_all _ fun x => ?_
        rw [Real.norm_of_nonneg (mul_nonneg (gum_pos x).le (h0 p hp _))]
        refine mul_le_mul_of_nonneg_left ((hb p hp _).trans ?_) (gum_pos x).le
        exact (mul_le_of_le_one_right (hC0 p hp) (le1 _)).trans h2
      · refine ae_of_all _ fun x => ?_
        have c2 : ContinuousWithinAt (fun p => (q p * x - t p) / ρ p) S p₀ :=
          (((hq p₀ hp₀).mul continuousWithinAt_const).sub (ht p₀ hp₀)).div (hρ p₀ hp₀) h1
        have c3 : ContinuousWithinAt (fun p => h p ((q p * x - t p) / ρ p)) S p₀ :=
          ContinuousWithinAt.comp (g := fun x : P × ℝ => h x.1 x.2) (f := fun p => (p, (q p * x - t p) / ρ p))
            (hh (p₀, _) ⟨hp₀, mem_univ _⟩) (continuousWithinAt_id.prodMk c2) fun p hp => ⟨hp, mem_univ _⟩
        exact continuousWithinAt_const.mul c3
    refine main.congr_of_eventuallyEq ?_ (mix_right h1)
    filter_upwards [near] with p hp
    exact mix_right (abs_pos.1 (by linarith))

end Surpyval.RecurrentFrailtyMix
