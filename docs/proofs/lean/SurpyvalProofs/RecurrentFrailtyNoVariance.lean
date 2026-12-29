import SurpyvalProofs.RecurrentFrailtyHeat

/-!
# Recurrent events with a log-normal frailty: `J` next to a variance of 0

Lemma 7 (a) of `recurrent_frailty.rst`, as the cover uses it: how much `J(n, m, ·)` can rise from a variance
of 0.
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.RecurrentFrailtyCeiling Surpyval.RecurrentFrailtyMoments
open Surpyval.RecurrentFrailtyConcave Surpyval.RecurrentFrailtySpread Surpyval.RecurrentFrailtyHeat

namespace Surpyval.RecurrentFrailtyNoVariance

variable {n : ℕ} {m : ℝ}

/-- What the supremum `J` is over. -/
noncomputable def term (n : ℕ) (m θ l : ℝ) : ℝ := psi (lognormalLaw θ) n (exp l) + m * l

/-- The mean of a power of a log-normal frailty, for the bound of Lemma 3. -/
lemma term_le (hm : 0 ≤ m) {θ : ℝ} (hθ : 0 ≤ θ) (l : ℝ) :
    term n m θ l ≤ m * log m - m + θ * ((n : ℝ) - m) ^ 2 / 2 := by
  have h := RecurrentFrailtyJ.recurrent_J_bound (lognormalLaw_isFrailty θ) n hm
    (FrailtyLognormal.integrable_exp_gauss θ _) l
  rwa [FrailtyLognormal.moment_lognormal hθ, log_exp] at h

lemma term_continuous (θ : ℝ) : Continuous (term n m θ) := by
  refine continuous_iff_continuousAt.2 fun l => ?_
  exact ((psi_slope (lognormalLaw_isFrailty θ) n l).add ((hasDerivAt_id' l).const_mul m)).continuousAt

/-- The supremum is reached, and there `m = A E[u | data]`. -/
lemma term_best (hm : 0 < m) {θ : ℝ} (hθ : 0 ≤ θ) :
    ∃ l₀, (∀ l, term n m θ l ≤ term n m θ l₀) ∧ pull (lognormalLaw θ) n (exp l₀) = m := by
  -- with a little more and a little less than `m` it is bounded, so it falls both ways
  have hlow : Tendsto (term n m θ) atTop atBot := by
    have h : ∀ l, term n m θ l ≤ (m + 1) * log (m + 1) - (m + 1) + θ * ((n : ℝ) - (m + 1)) ^ 2 / 2 - l := fun l => by
      have := term_le (n := n) (m := m + 1) (by linarith) hθ l
      unfold term at this ⊢; linarith
    refine tendsto_atBot_mono h ?_
    exact (tendsto_atBot_add_const_left atTop
      ((m + 1) * log (m + 1) - (m + 1) + θ * ((n : ℝ) - (m + 1)) ^ 2 / 2) tendsto_neg_atTop_atBot).congr
      fun l => (sub_eq_add_neg _ _).symm
  have hhigh : Tendsto (term n m θ) atBot atBot := by
    have h : ∀ l, term n m θ l ≤ m / 2 * log (m / 2) - m / 2 + θ * ((n : ℝ) - m / 2) ^ 2 / 2 + m / 2 * l := fun l => by
      have := term_le (n := n) (m := m / 2) (by linarith) hθ l
      unfold term at this ⊢; linarith
    exact tendsto_atBot_mono h (tendsto_atBot_add_const_left atBot _ (tendsto_id.const_mul_atBot (by positivity)))
  obtain ⟨l₀, -, hl₀⟩ := GeneralBest.exists_highest_line (term_continuous θ) hhigh hlow
  refine ⟨l₀, fun l => hl₀ l trivial, ?_⟩
  have h1 : IsLocalMax (term n m θ) l₀ := Eventually.of_forall fun l => hl₀ l trivial
  have := h1.hasDerivAt_eq_zero ((psi_slope (lognormalLaw_isFrailty θ) n l₀).add ((hasDerivAt_id' l₀).const_mul m))
  linarith

/-- Of a concave function of two numbers that is highest in the first at `(a, x)`, and has the slope `D` in the
second there: it is nowhere above the plane of that slope. -/
lemma above_plane {f : ℝ × ℝ → ℝ} (hf : ConcaveOn ℝ (univ ×ˢ Ioi (0 : ℝ)) f) {a x D : ℝ} (hx : 0 < x)
    (hbest : ∀ l, f (l, x) ≤ f (a, x)) (hd : HasDerivAt (fun t => f (a, t)) D x) (l : ℝ) {z : ℝ} (hz : 0 < z) :
    f (l, z) ≤ f (a, x) + D * (z - x) := by
  have h1 : HasDerivAt (fun t : ℝ => x + t * (x - z)) (x - z) 0 := by
    simpa using ((hasDerivAt_id' (0 : ℝ)).mul_const (x - z)).const_add x
  have h2 : HasDerivAt (fun t : ℝ => f (a, x + t * (x - z))) (D * (x - z)) 0 := by
    obtain ⟨g, hg⟩ : ∃ g : ℝ → ℝ, g = fun t => f (a, t) := ⟨_, rfl⟩
    rw [← hg] at hd
    have h5 : HasDerivAt (fun t : ℝ => g (x + t * (x - z))) (D * (x - z)) 0 :=
      HasDerivAt.comp_of_eq (0 : ℝ) hd h1 (by ring)
    rw [hg] at h5
    exact h5
  have h3 := (hasDerivAt_iff_tendsto_slope.1 h2).mono_left
    (nhdsWithin_mono 0 (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun t ht => ne_of_gt ht))
  have hin : ∀ᶠ t in 𝓝[>] (0 : ℝ), 0 < x + t * (x - z) :=
    nhdsWithin_le_nhds (h1.continuousAt.eventually (lt_mem_nhds (show 0 < x + 0 * (x - z) by simpa using hx)))
  have h4 : D * (x - z) ≤ f (a, x) - f (l, z) := by
    refine le_of_tendsto h3 ?_
    filter_upwards [hin, self_mem_nhdsWithin] with t ht ht0
    have ht0 : (0 : ℝ) < t := ht0
    have hc := hf.2 (x := (a, x + t * (x - z))) (y := (l, z)) ⟨trivial, ht⟩ ⟨trivial, hz⟩
      (show 0 ≤ 1 / (1 + t) by positivity) (show 0 ≤ t / (1 + t) by positivity) (by field_simp)
    have e : (1 / (1 + t)) • ((a, x + t * (x - z)) : ℝ × ℝ) + (t / (1 + t)) • ((l, z) : ℝ × ℝ) =
        (1 / (1 + t) * a + t / (1 + t) * l, x) := by
      simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul]
      congr 1; field_simp; ring
    rw [e] at hc
    have hc := hc.trans (hbest _)
    simp only [smul_eq_mul] at hc
    rw [slope_def_field, sub_zero, zero_mul, add_zero, div_le_iff₀ ht0]
    have := mul_le_mul_of_nonneg_left hc (show 0 ≤ 1 + t by positivity)
    have e2 : (1 + t) * (1 / (1 + t) * f (a, x + t * (x - z)) + t / (1 + t) * f (l, z)) =
        f (a, x + t * (x - z)) + t * f (l, z) := by field_simp
    linarith
  linarith

/-- The page's bound on the slope of `J`: `(d ^ 2 - m / (1 + θ m) + e) / 2` with `d = n - m`. -/
noncomputable def rate (n : ℕ) (m θ : ℝ) : ℝ :=
  (((n : ℝ) - m) ^ 2 - (m / (1 + θ * m) -
    θ * m ^ 2 / (1 + θ * m) * (θ / (1 + θ * m) ^ 2 / (1 - θ / (1 + θ * m) ^ 2)))) / 2

/-- From a variance `x` to another `z`: `J + log θ / 2` is below its tangent, whose slope is at most the
page's bound and `1 / (2 x)`. -/
lemma J_step (hm : 0 < m) {x z J J' : ℝ} (hx : 0 < x) (hz : 0 < z) (hxz : x ≤ z)
    (hβ : x / (1 + x * m) ^ 2 < 1) (hJ : IsJ lognormalLaw n m x J) (hJ' : IsJ lognormalLaw n m z J') :
    J' + 1 / 2 * log z ≤ J + 1 / 2 * log x + (rate n m x + 1 / (2 * x)) * (z - x) := by
  obtain ⟨a, ha, hma⟩ := term_best (n := n) hm hx.le
  have hc : ConcaveOn ℝ (univ ×ˢ Ioi (0 : ℝ)) fun s : ℝ × ℝ => term n m s.2 s.1 + 1 / 2 * log s.2 := by
    refine ⟨convex_univ.prod (convex_Ioi 0), fun s hs t ht p q hp hq hpq => ?_⟩
    have := (recurrent_lognormal_spread.concave n).2 hs ht hp hq hpq
    simp only [Prod.smul_fst, Prod.smul_snd, Prod.fst_add, Prod.snd_add, smul_eq_mul, term] at this ⊢
    linarith
  have hd := ((recurrent_lognormal_heat hx n a).add_const (m * a)).add ((hasDerivAt_log hx.ne').const_mul (1 / 2))
  have h1 : ((n - pull (lognormalLaw x) n (exp a)) ^ 2 - second (lognormalLaw x) n a) / 2 ≤ rate n m x := by
    have := recurrent_lognormal_second_ge hx n a hma.symm hβ
    rw [hma]; unfold rate; linarith
  have h2 : J' ≤ J + 1 / 2 * log x + (rate n m x + 1 / (2 * x)) * (z - x) - 1 / 2 * log z := by
    refine hJ'.2 ?_
    rintro _ ⟨l, rfl⟩
    have h3 := above_plane hc hx (fun l => by simp only; linarith [ha l]) hd l hz
    have h4 : term n m x a ≤ J := hJ.1 ⟨a, rfl⟩
    have h5 := mul_le_mul_of_nonneg_right h1 (sub_nonneg.2 hxz)
    have h6 : 1 / 2 * x⁻¹ = 1 / (2 * x) := by field_simp
    simp only [term] at h3 h4
    rw [h6] at h3
    show psi (lognormalLaw z) n (exp l) + m * l ≤ _
    linarith
  linarith

lemma J_zero (hm : 0 ≤ m) : IsJ lognormalLaw n m 0 (m * log m - m) := by
  have h := RecurrentFrailtyJ.recurrent_gamma_J n hm le_rfl (by simp)
  rw [RecurrentFrailtyJ.gammaJ_zero] at h
  unfold IsJ at h ⊢
  rwa [lognormalLaw_zero, ← gammaLaw_zero]

lemma rate_continuousOn (hm : 0 < m) {θ : ℝ} (hβ : ∀ t ∈ Icc 0 θ, t / (1 + t * m) ^ 2 < 1) :
    ContinuousOn (rate n m) (Icc 0 θ) := by
  have h1 : ∀ t ∈ Icc 0 θ, 1 + t * m ≠ 0 := fun t ht => by have := mul_nonneg ht.1 hm.le; positivity
  have h2 : ∀ t ∈ Icc 0 θ, 1 - t / (1 + t * m) ^ 2 ≠ 0 := fun t ht => by have := hβ t ht; linarith
  have c1 : ContinuousOn (fun t : ℝ => 1 + t * m) (Icc 0 θ) := by fun_prop
  have cβ : ContinuousOn (fun t : ℝ => t / (1 + t * m) ^ 2) (Icc 0 θ) :=
    continuousOn_id.div (c1.pow 2) fun t ht => pow_ne_zero 2 (h1 t ht)
  unfold rate
  refine ContinuousOn.div_const (continuousOn_const.sub ((continuousOn_const.div c1 h1).sub
    (ContinuousOn.mul (ContinuousOn.div (by fun_prop) c1 h1) (cβ.div (continuousOn_const.sub cβ) h2)))) 2

/-- **Lemma 7 (a)** of recurrent_frailty.rst (log-normal, next to a variance of 0). Let `β(t) = t / (1 + t m) ^ 2`
be below 1 up to `θ`. Then `J(n, m, θ)` is above `J(n, m, 0)` by at most the integral of `rate`, the page's
`(d ^ 2 - m / (1 + t m) + e) / 2`. -/
theorem recurrent_lognormal_near_zero (hm : 0 < m) {θ J : ℝ} (hθ : 0 < θ)
    (hβ : ∀ t ∈ Icc 0 θ, t / (1 + t * m) ^ 2 < 1) (hJ : IsJ lognormalLaw n m θ J) :
    IsJ lognormalLaw n m 0 (m * log m - m) ∧ J - (m * log m - m) ≤ ∫ t in (0 : ℝ)..θ, rate n m t := by
  refine ⟨J_zero hm.le, ?_⟩
  -- `J` as a function
  choose! top htop hmt using fun t (ht : 0 ≤ t) => term_best (n := n) (θ := t) hm ht
  set j := fun t => term n m t (top t) with hj
  have hjJ : ∀ t, 0 ≤ t → IsJ lognormalLaw n m t (j t) := fun t ht =>
    ⟨by rintro _ ⟨l, rfl⟩; exact htop t ht l, fun B hB => hB ⟨top t, rfl⟩⟩
  have hjθ : j θ = J := (hjJ θ hθ.le).unique hJ
  set R := fun x : ℝ => ∫ t in (0 : ℝ)..x, rate n m t with hR
  have hcr := rate_continuousOn (n := n) hm hβ
  have hint : ∀ x ∈ Icc 0 θ, IntervalIntegrable (rate n m) volume 0 x := fun x hx =>
    ContinuousOn.intervalIntegrable (by rw [uIcc_of_le hx.1]; exact hcr.mono (Icc_subset_Icc_right hx.2))
  have hRc : ContinuousOn R (Icc 0 θ) := by
    have := intervalIntegral.continuousOn_primitive_interval (a := (0 : ℝ)) (b := θ) (f := rate n m) (μ := volume)
      (by rw [uIcc_of_le hθ.le]; exact hcr.integrableOn_Icc)
    rwa [uIcc_of_le hθ.le] at this
  -- `J + log / 2` is concave, so `J` is continuous above 0
  have hjc : ContinuousOn j (Ioi 0) := by
    have hconc : ConcaveOn ℝ (Ioi 0) fun t => j t + 1 / 2 * log t := by
      refine ⟨convex_Ioi 0, fun s hs t ht p q hp hq hpq => ?_⟩
      have hs : 0 < s := hs
      have ht : 0 < t := ht
      have h1 := (recurrent_lognormal_spread.concave n).2 (x := (top s, s)) ⟨trivial, hs⟩ (y := (top t, t)) ⟨trivial, ht⟩ hp hq hpq
      have hpos : 0 < p * s + q * t := (convex_Ioi (0 : ℝ)) hs ht hp hq hpq
      have h2 := htop (p * s + q * t) hpos.le (p * top s + q * top t)
      simp only [Prod.smul_mk, Prod.mk_add_mk, smul_eq_mul, hj, term] at h1 h2 ⊢
      linarith
    have h1 := hconc.continuousOn isOpen_Ioi
    have h2 : ContinuousOn (fun t : ℝ => 1 / 2 * log t) (Ioi 0) :=
      continuousOn_const.mul (continuousOn_log.mono fun t ht => ne_of_gt ht)
    refine (h1.sub h2).congr fun t _ => ?_
    simp
  -- from any variance above 0 on
  have from_a : ∀ a, 0 < a → a ≤ θ → J ≤ j a + (R θ - R a) := by
    intro a ha haθ
    have h := image_le_of_liminf_slope_right_le_deriv_boundary (f := j) (a := a) (b := θ)
      (hjc.mono fun t ht => ha.trans_le ht.1) (B := fun x => j a + (R x - R a)) (B' := rate n m) (by simp)
      (continuousOn_const.add ((hRc.mono (Icc_subset_Icc_left ha.le)).sub continuousOn_const)) (fun x hx => ?_)
      (fun x hx r hr => ?_)
    · have := h (right_mem_Icc.2 haθ)
      rwa [hjθ] at this
    · have hx0 : x ∈ Icc 0 θ := ⟨ha.le.trans hx.1, hx.2.le⟩
      have hcx : ContinuousAt (rate n m) x := hcr.continuousAt (Icc_mem_nhds (ha.trans_le hx.1) hx.2)
      have hmeas : StronglyMeasurableAtFilter (rate n m) (𝓝 x) :=
        ContinuousOn.stronglyMeasurableAtFilter isOpen_Ioo (hcr.mono Ioo_subset_Icc_self) x ⟨ha.trans_le hx.1, hx.2⟩
      exact (((intervalIntegral.integral_hasDerivAt_right (hint x hx0) hmeas hcx).sub_const _).const_add _).hasDerivWithinAt
    · have hx0 : 0 < x := ha.trans_le hx.1
      -- the slope is at most `rate x + (1 / x - slope log) / 2`
      have hlog := (hasDerivAt_iff_tendsto_slope.1 (hasDerivAt_log hx0.ne')).mono_left
        (nhdsWithin_mono x (show Ioi x ⊆ {x}ᶜ from fun t ht => ne_of_gt ht))
      have hlim : Tendsto (fun z => rate n m x + 1 / (2 * x) - 1 / 2 * slope log x z) (𝓝[>] x)
          (𝓝 (rate n m x + 1 / (2 * x) - 1 / 2 * x⁻¹)) := tendsto_const_nhds.sub (hlog.const_mul (1 / 2))
      have e : rate n m x + 1 / (2 * x) - 1 / 2 * x⁻¹ = rate n m x := by field_simp; ring
      rw [e] at hlim
      refine Eventually.frequently ?_
      filter_upwards [hlim.eventually (gt_mem_nhds hr), self_mem_nhdsWithin] with z hz hxz
      have hxz : x < z := hxz
      refine lt_of_le_of_lt ?_ hz
      have h1 := J_step hm hx0 (hx0.trans hxz) hxz.le (hβ x ⟨hx0.le, hx.2.le⟩) (hjJ x hx0.le) (hjJ z (hx0.trans hxz).le)
      have h2 : 0 < z - x := sub_pos.2 hxz
      rw [slope_def_field, slope_def_field, div_le_iff₀ h2, sub_mul, mul_assoc, div_mul_cancel₀ _ h2.ne']
      linarith
  -- down to 0
  have hlim : Tendsto (fun a : ℝ => m * log m - m + a * ((n : ℝ) - m) ^ 2 / 2 + (R θ - R a)) (𝓝[>] 0)
      (𝓝 (m * log m - m + 0 * ((n : ℝ) - m) ^ 2 / 2 + (R θ - R 0))) := by
    have h1 : Tendsto (fun a : ℝ => m * log m - m + a * ((n : ℝ) - m) ^ 2 / 2) (𝓝[>] 0)
        (𝓝 (m * log m - m + 0 * ((n : ℝ) - m) ^ 2 / 2)) :=
      ((by fun_prop : Continuous fun a : ℝ => m * log m - m + a * ((n : ℝ) - m) ^ 2 / 2).tendsto 0).mono_left nhdsWithin_le_nhds
    have h2 : Tendsto R (𝓝[>] 0) (𝓝 (R 0)) := by
      have := (hRc 0 (left_mem_Icc.2 hθ.le)).tendsto
      refine this.mono_left (le_trans ?_ (nhdsWithin_mono 0 (Ioc_subset_Icc_self (a := (0 : ℝ)) (b := θ))))
      rw [nhdsWithin_Ioc_eq_nhdsGT hθ]
    exact h1.add (tendsto_const_nhds.sub h2)
  have hfin : J ≤ m * log m - m + 0 * ((n : ℝ) - m) ^ 2 / 2 + (R θ - R 0) := by
    refine ge_of_tendsto hlim ?_
    filter_upwards [Ioc_mem_nhdsGT hθ] with a ha
    have h1 := from_a a ha.1 ha.2
    have h2 := term_le (n := n) hm.le ha.1.le (top a)
    linarith
  have hR0 : R 0 = 0 := by simp [hR]
  rw [hR0] at hfin
  show J - _ ≤ R θ
  linarith

end Surpyval.RecurrentFrailtyNoVariance

#print axioms Surpyval.RecurrentFrailtyNoVariance.recurrent_lognormal_near_zero
