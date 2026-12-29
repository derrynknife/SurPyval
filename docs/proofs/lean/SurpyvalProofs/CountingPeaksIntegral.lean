import Mathlib

/-!
# The number of zeros as an integral

**Theorem 6** of `docs/proofs/counting_peaks.rst`. `G` is analytic on `[s₀, s₁]` and not 0 at the two ends.

`zeros_integral`: the zeros are finitely many, the fraction `(G' ^ 2 - G G'') / (G ^ 2 + G' ^ 2)` has an integral, and with the jump of `arctan (G' / G)` it gives `π` times the number of the different zeros.

The file `CountingPeaksSimple.lean` has the second formula: if all zeros are simple, twice the number of the peaks of a curve whose slope is `G` is that number, and 1 more if `G > 0` at the left end, and 1 less if `G > 0` at the right.

The integral is of the fraction as it stands: at a zero of a higher order that is `0 / 0`, and one point does not matter.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountingPeaksIntegral

/-- The fraction under the integral. -/
noncomputable def turn (G : ℝ → ℝ) (s : ℝ) : ℝ := (deriv G s ^ 2 - G s * deriv (deriv G) s) / (G s ^ 2 + deriv G s ^ 2)

/-! ## At one point -/

/-- Off the zeros the fraction is less the slope of `arctan (G' / G)`. -/
lemma hasDeriv_arc {G : ℝ → ℝ} {s : ℝ} (a : AnalyticAt ℝ G s) (h : G s ≠ 0) : HasDerivAt (fun t => deriv G t / G t) (-(turn G s * (1 + (deriv G s / G s) ^ 2))) s ∧ HasDerivAt (fun t => arctan (deriv G t / G t)) (-turn G s) s := by
  have d1 := (a.deriv.differentiableAt.hasDerivAt).div a.differentiableAt.hasDerivAt h
  have e : (deriv (deriv G) s * G s - deriv G s * deriv G s) / G s ^ 2 = -(turn G s * (1 + (deriv G s / G s) ^ 2)) := by
    have : G s ^ 2 + deriv G s ^ 2 ≠ 0 := by positivity
    unfold turn; field_simp; ring
  have d2 : HasDerivAt (fun t => deriv G t / G t) (-(turn G s * (1 + (deriv G s / G s) ^ 2))) s := e ▸ d1
  refine ⟨d2, ?_⟩
  have d3 := d2.arctan
  convert d3 using 1
  have : 1 + (deriv G s / G s) ^ 2 ≠ 0 := by positivity
  field_simp

/-- At a zero of the order `k`: `G' / G = k / (s - z) + r (s)` with `r` analytic, near it. -/
lemma order {G : ℝ → ℝ} {z : ℝ} (a : AnalyticAt ℝ G z) (hz : G z = 0) (hne : ¬∀ᶠ s in 𝓝 z, G s = 0) :
    ∃ (k : ℝ) (r : ℝ → ℝ), 0 < k ∧ AnalyticAt ℝ r z ∧ ∀ᶠ s in 𝓝[≠] z, G s ≠ 0 ∧ deriv G s / G s = k / (s - z) + r s := by
  obtain ⟨n, g, ga, g0, ev⟩ := a.exists_eventuallyEq_pow_smul_ne_zero_iff.mpr hne
  have hn : n ≠ 0 := by
    rintro rfl
    have := ev.self_of_nhds
    rw [hz] at this; simp at this; exact g0 this.symm
  obtain ⟨m, rfl⟩ := Nat.exists_eq_succ_of_ne_zero hn
  refine ⟨(m + 1 : ℝ), fun s => deriv g s / g s, by positivity, ga.deriv.div ga g0, ?_⟩
  have ev2 := (ev.eventually_nhds.and (ga.eventually_analyticAt.and (ga.continuousAt.eventually_ne g0))).filter_mono (nhdsWithin_le_nhds (s := {z}ᶜ))
  filter_upwards [ev2, self_mem_nhdsWithin] with s ⟨h1, h2, h3⟩ hs
  have hs : s - z ≠ 0 := sub_ne_zero.mpr hs
  have e : G s = (s - z) ^ (m + 1) * g s := h1.self_of_nhds
  have d : HasDerivAt G ((m + 1 : ℝ) * (s - z) ^ m * g s + (s - z) ^ (m + 1) * deriv g s) s := by
    have p : HasDerivAt (fun t : ℝ => (t - z) ^ (m + 1)) ((m + 1 : ℝ) * (s - z) ^ m) s := by
      exact (((hasDerivAt_id s).sub_const z).pow (m + 1)).congr_deriv (by simp)
    exact (p.mul h2.differentiableAt.hasDerivAt).congr_of_eventuallyEq h1
  have p0 : (s - z) ^ m ≠ 0 := pow_ne_zero _ hs
  refine ⟨by rw [e]; exact mul_ne_zero (pow_ne_zero _ hs) h3, ?_⟩
  rw [d.deriv, e, pow_succ]; field_simp

/-- Near each point the fraction tends to a number, with the point itself left out. -/
lemma turn_tends {G : ℝ → ℝ} {z : ℝ} (a : AnalyticAt ℝ G z) (hne : ¬∀ᶠ s in 𝓝 z, G s = 0) : ∃ L, Tendsto (turn G) (𝓝[≠] z) (𝓝 L) := by
  by_cases hz : G z = 0
  · obtain ⟨k, r, hk, ra, ev⟩ := order a hz hne
    refine ⟨(k - (z - z) ^ 2 * deriv r z) / ((z - z) ^ 2 + (k + (z - z) * r z) ^ 2), ?_⟩
    have c : ContinuousAt (fun s => (k - (s - z) ^ 2 * deriv r s) / ((s - z) ^ 2 + (k + (s - z) * r s) ^ 2)) z := by
      have c1 := ra.continuousAt
      have c2 := ra.deriv.continuousAt
      have c3 : ContinuousAt (fun s : ℝ => s - z) z := by fun_prop
      refine ((continuousAt_const.sub ((c3.pow 2).mul c2)).div ((c3.pow 2).add ((continuousAt_const.add (c3.mul c1)).pow 2)) ?_)
      simp; exact hk.ne'
    refine (c.tendsto.mono_left nhdsWithin_le_nhds).congr' ?_
    filter_upwards [eventually_eventually_nhdsWithin.mpr ev, self_mem_nhdsWithin, a.eventually_analyticAt.filter_mono nhdsWithin_le_nhds, ra.eventually_analyticAt.filter_mono nhdsWithin_le_nhds] with s h1 hs h2 h3
    have hsz : s - z ≠ 0 := sub_ne_zero.mpr hs
    have h4 : ∀ᶠ t in 𝓝 s, G t ≠ 0 ∧ deriv G t / G t = k / (t - z) + r t := by rwa [isOpen_compl_singleton.nhdsWithin_eq hs] at h1
    obtain ⟨g0, q⟩ := h4.self_of_nhds
    have d1 := (hasDeriv_arc h2 g0).1
    have d2 : HasDerivAt (fun t => k / (t - z) + r t) (-k / (s - z) ^ 2 + deriv r s) s := by
      exact (((hasDerivAt_const s k).div ((hasDerivAt_id s).sub_const z) hsz).add h3.differentiableAt.hasDerivAt).congr_deriv (by simp)
    have e := d1.unique (d2.congr_of_eventuallyEq (h4.mono fun t ht => ht.2))
    rw [q] at e
    have p : 1 + (k / (s - z) + r s) ^ 2 ≠ 0 := by positivity
    have e2 : turn G s = (k / (s - z) ^ 2 - deriv r s) / (1 + (k / (s - z) + r s) ^ 2) := by
      rw [eq_div_iff p]; linear_combination -e
    have p2 : (s - z) ^ 2 + (k + (s - z) * r s) ^ 2 ≠ 0 := by positivity
    rw [e2, div_eq_div_iff p2 p]; field_simp
  · have h0 : G z ^ 2 + deriv G z ^ 2 ≠ 0 := by positivity
    have c : ContinuousAt (turn G) z := by
      refine ContinuousAt.div ((a.deriv.continuousAt.pow 2).sub (a.continuousAt.mul a.deriv.deriv.continuousAt)) ((a.continuousAt.pow 2).add (a.deriv.continuousAt.pow 2)) ?_
      exact h0
    exact ⟨_, c.tendsto.mono_left nhdsWithin_le_nhds⟩

/-! ## Steps at the zeros -/

/-- A sum of steps at the points of a finite set, near a point. -/
lemma steps_near {R : Type*} [AddCommMonoid R] (Z : Finset ℝ) (w : ℝ → R) (s : ℝ) :
    ∀ᶠ t in 𝓝 s, ∑ z ∈ Z, (if z < t then w z else 0) = ∑ z ∈ Z, (if z < s then w z else 0) + if s ∈ Z ∧ s < t then w s else 0 := by
  have h : ∀ z ∈ Z, ∀ᶠ t in 𝓝 s, z ≠ s → (z < t ↔ z < s) := fun z _ => by
    rcases lt_trichotomy z s with h | h | h
    · filter_upwards [Ioi_mem_nhds h] with t ht _ using ⟨fun _ => h, fun _ => ht⟩
    · exact Eventually.of_forall fun t ht => absurd h ht
    · filter_upwards [Iio_mem_nhds h] with t ht _ using ⟨fun h' => absurd (h'.trans ht) (lt_irrefl _), fun h' => absurd (h'.trans h) (lt_irrefl _)⟩
  filter_upwards [(Filter.eventually_all_finset Z).mpr h] with t ht
  have e : ∀ z ∈ Z, (if z < t then w z else 0) = (if z < s then w z else 0) + if s = z then (if s < t then w s else 0) else 0 := fun z hz => by
    by_cases hs : z = s
    · subst hs; simp
    · rw [ite_eq_right (Ne.symm hs), add_zero]
      by_cases h1 : z < s
      · rw [ite_eq_left h1, ite_eq_left ((ht z hz hs).mpr h1)]
      · rw [ite_eq_right h1, ite_eq_right fun h2 => h1 ((ht z hz hs).mp h2)]
  rw [Finset.sum_congr rfl e, Finset.sum_add_distrib, Finset.sum_ite_eq]
  congr 1
  by_cases h1 : s ∈ Z <;> simp [h1]

/-! ## On the stretch -/

variable {G : ℝ → ℝ} {s₀ s₁ : ℝ}

/-- Nowhere on the stretch is `G` 0 all around a point. -/
lemma nowhere_flat (a : AnalyticOnNhd ℝ G (Icc s₀ s₁)) (h0 : G s₀ ≠ 0) {z : ℝ} (hz : z ∈ Icc s₀ s₁) : ¬∀ᶠ s in 𝓝 z, G s = 0 := fun h =>
  h0 (a.eqOn_zero_of_preconnected_of_eventuallyEq_zero isPreconnected_Icc hz h (left_mem_Icc.mpr (hz.1.trans hz.2)))

/-- The zeros are finitely many. -/
lemma zeros_finite (a : AnalyticOnNhd ℝ G (Icc s₀ s₁)) (h0 : G s₀ ≠ 0) : {z | z ∈ Icc s₀ s₁ ∧ G z = 0}.Finite := by
  have : (Icc s₀ s₁ ∩ {z | z ∈ Icc s₀ s₁ ∧ G z = 0}).Finite := by
    refine isCompact_Icc.induction_on (p := fun s => (s ∩ {z | z ∈ Icc s₀ s₁ ∧ G z = 0}).Finite) (by simp) (fun s t st h => h.subset (inter_subset_inter_left _ st)) (fun s t h1 h2 => by rw [union_inter_distrib_right]; exact h1.union h2) fun z hz => ?_
    have ev : ∀ᶠ s in 𝓝[≠] z, G s ≠ 0 := by
      rcases (a z hz).eventually_eq_zero_or_eventually_ne_zero with h | h
      · exact absurd h (nowhere_flat a h0 hz)
      · exact h
    refine ⟨{s | s ≠ z → G s ≠ 0}, mem_nhdsWithin_of_mem_nhds (eventually_nhdsWithin_iff.mp ev), (finite_singleton z).subset fun s hs => ?_⟩
    by_contra hne
    exact hs.1 hne hs.2.2
  exact this.subset fun z hz => ⟨hz.1, hz⟩

/-- The fraction has an integral over the stretch. -/
lemma turn_integrable (a : AnalyticOnNhd ℝ G (Icc s₀ s₁)) (h0 : G s₀ ≠ 0) : IntegrableOn (turn G) (Icc s₀ s₁) := by
  have c0 : ContinuousOn G (Icc s₀ s₁) := fun s hs => (a s hs).continuousAt.continuousWithinAt
  have c1 : ContinuousOn (deriv G) (Icc s₀ s₁) := fun s hs => (a s hs).deriv.continuousAt.continuousWithinAt
  have c2 : ContinuousOn (deriv (deriv G)) (Icc s₀ s₁) := fun s hs => (a s hs).deriv.deriv.continuousAt.continuousWithinAt
  have ms : AEStronglyMeasurable (turn G) (volume.restrict (Icc s₀ s₁)) :=
    (((c1.pow 2).sub (c0.mul c2)).aemeasurable measurableSet_Icc |>.div (((c0.pow 2).add (c1.pow 2)).aemeasurable measurableSet_Icc)).aestronglyMeasurable
  refine LocallyIntegrableOn.integrableOn_isCompact (fun z hz => ?_) isCompact_Icc
  obtain ⟨L, hL⟩ := turn_tends (a z hz) (nowhere_flat a h0 hz)
  refine Filter.Tendsto.integrableAtFilter_ae (b := L) ⟨_, self_mem_nhdsWithin, ms⟩ (volume.finiteAt_nhdsWithin z _) (hL.mono_left ?_)
  rw [nhdsWithin]
  exact inf_le_inf nhdsWithin_le_nhds (le_principal_iff.mpr (compl_mem_ae_iff.mpr (measure_singleton z)))

open Classical in
/-- **Theorem 6** of counting_peaks.rst, the first formula: `π` times the number of the different zeros is the jump of `arctan (G' / G)` and the integral of the fraction. -/
theorem zeros_integral (h01 : s₀ < s₁) (a : AnalyticOnNhd ℝ G (Icc s₀ s₁)) (h0 : G s₀ ≠ 0) (h1 : G s₁ ≠ 0) :
    {z | z ∈ Ioo s₀ s₁ ∧ G z = 0}.Finite ∧ IntervalIntegrable (turn G) volume s₀ s₁ ∧
      ({z | z ∈ Ioo s₀ s₁ ∧ G z = 0}.ncard : ℝ) = 1 / π * (arctan (deriv G s₁ / G s₁) - arctan (deriv G s₀ / G s₀) + ∫ s in s₀..s₁, turn G s) := by
  have same : {z | z ∈ Ioo s₀ s₁ ∧ G z = 0} = {z | z ∈ Icc s₀ s₁ ∧ G z = 0} := by
    ext z; constructor
    · rintro ⟨m, e⟩; exact ⟨Ioo_subset_Icc_self m, e⟩
    · rintro ⟨m, e⟩; exact ⟨⟨lt_of_le_of_ne m.1 fun h => h0 (h ▸ e), lt_of_le_of_ne m.2 fun h => h1 (h ▸ e)⟩, e⟩
  have fin := zeros_finite a h0
  have int : IntervalIntegrable (turn G) volume s₀ s₁ := (intervalIntegrable_iff_integrableOn_Icc_of_le h01.le).mpr (turn_integrable a h0)
  rw [same]
  refine ⟨fin, int, ?_⟩
  set Z := fin.toFinset with hZ
  have mZ : ∀ z, z ∈ Z ↔ z ∈ Icc s₀ s₁ ∧ G z = 0 := fun z => by rw [hZ, Set.Finite.mem_toFinset]; rfl
  set Ψ : ℝ → ℝ := fun s => (if G s = 0 then -(π / 2) else arctan (deriv G s / G s)) - ∑ z ∈ Z, if z < s then π else 0 with hΨ
  -- the angle goes on through the zeros
  have cont : ContinuousOn Ψ (Icc s₀ s₁) := fun s hs => by
    refine ContinuousAt.continuousWithinAt ?_
    have st := steps_near Z (fun _ => π) s
    by_cases hz : G s = 0
    · have sZ : s ∈ Z := (mZ s).mpr ⟨hs, hz⟩
      obtain ⟨k, r, hk, ra, ev⟩ := order (a s hs) hz (nowhere_flat a h0 hs)
      have rl : Tendsto r (𝓝 s) (𝓝 (r s)) := ra.continuousAt.tendsto
      have val : Ψ s = -(π / 2) - ∑ z ∈ Z, if z < s then π else 0 := by simp only [hΨ]; rw [ite_eq_left hz]
      refine continuousAt_iff_continuous_left'_right'.mpr ⟨?_, ?_⟩
      · have l1 : Tendsto (fun t => k / (t - s)) (𝓝[<] s) atBot := by
          have : Tendsto (fun t => t - s) (𝓝[<] s) (𝓝[<] 0) := by
            refine tendsto_nhdsWithin_iff.mpr ⟨?_, by filter_upwards [self_mem_nhdsWithin] with t ht using sub_neg.mpr (mem_Iio.mp ht)⟩
            have : Tendsto (fun t => t - s) (𝓝 s) (𝓝 (s - s)) := (continuous_id.sub continuous_const).tendsto s
            rw [sub_self] at this; exact this.mono_left nhdsWithin_le_nhds
          exact (this.inv_tendsto_nhdsLT_zero.const_mul_atBot hk).congr fun t => (div_eq_mul_inv _ _).symm
        have l2 := l1.atBot_add (rl.mono_left nhdsWithin_le_nhds)
        have l3 := ((tendsto_arctan_atBot.mono_right nhdsWithin_le_nhds).comp l2).sub_const (∑ z ∈ Z, if z < s then π else 0)
        show Tendsto Ψ (𝓝[<] s) (𝓝 (Ψ s))
        rw [val]
        refine l3.congr' ?_
        filter_upwards [st.filter_mono nhdsWithin_le_nhds, ev.filter_mono (nhdsWithin_mono _ fun t ht => ne_of_lt ht), self_mem_nhdsWithin] with t h2 h3 h4
        simp only [hΨ, Function.comp]
        rw [ite_eq_right h3.1, h2, h3.2, ite_eq_right fun h => lt_asymm h.2 h4, add_zero]
      · have l1 : Tendsto (fun t => k / (t - s)) (𝓝[>] s) atTop := by
          have : Tendsto (fun t => t - s) (𝓝[>] s) (𝓝[>] 0) := by
            refine tendsto_nhdsWithin_iff.mpr ⟨?_, by filter_upwards [self_mem_nhdsWithin] with t ht using sub_pos.mpr (mem_Ioi.mp ht)⟩
            have : Tendsto (fun t => t - s) (𝓝 s) (𝓝 (s - s)) := (continuous_id.sub continuous_const).tendsto s
            rw [sub_self] at this; exact this.mono_left nhdsWithin_le_nhds
          exact (this.inv_tendsto_nhdsGT_zero.const_mul_atTop hk).congr fun t => (div_eq_mul_inv _ _).symm
        have l2 := l1.atTop_add (rl.mono_left nhdsWithin_le_nhds)
        have l3 := ((tendsto_arctan_atTop.mono_right nhdsWithin_le_nhds).comp l2).sub_const (∑ z ∈ Z, (if z < s then π else 0) + π)
        have e : π / 2 - (∑ z ∈ Z, (if z < s then π else 0) + π) = -(π / 2) - ∑ z ∈ Z, if z < s then π else 0 := by ring
        show Tendsto Ψ (𝓝[>] s) (𝓝 (Ψ s))
        rw [val, ← e]
        refine l3.congr' ?_
        filter_upwards [st.filter_mono nhdsWithin_le_nhds, ev.filter_mono (nhdsWithin_mono _ fun t ht => ne_of_gt ht), self_mem_nhdsWithin] with t h2 h3 h4
        simp only [hΨ, Function.comp]
        rw [ite_eq_right h3.1, h2, h3.2, ite_eq_left ⟨sZ, h4⟩]
    · have sZ : s ∉ Z := fun h => hz ((mZ s).mp h).2
      have c := ((hasDeriv_arc (a s hs) hz).2.sub_const (∑ z ∈ Z, if z < s then π else 0)).continuousAt
      refine c.congr ?_
      filter_upwards [st, (a s hs).continuousAt.eventually_ne hz] with t h2 h3
      simp only [hΨ]
      rw [ite_eq_right h3, h2, ite_eq_right fun h => sZ h.1, add_zero]
  have der : ∀ s ∈ Ioo s₀ s₁ \ (Z : Set ℝ), HasDerivAt Ψ (-turn G s) s := fun s hs => by
    have hz : G s ≠ 0 := fun h => hs.2 ((mZ s).mpr ⟨Ioo_subset_Icc_self hs.1, h⟩)
    have sZ : s ∉ Z := hs.2
    refine ((hasDeriv_arc (a s (Ioo_subset_Icc_self hs.1)) hz).2.sub_const (∑ z ∈ Z, if z < s then π else 0)).congr_of_eventuallyEq ?_
    filter_upwards [steps_near Z (fun _ => π) s, (a s (Ioo_subset_Icc_self hs.1)).continuousAt.eventually_ne hz] with t h2 h3
    simp only [hΨ]
    rw [ite_eq_right h3, h2, ite_eq_right fun h => sZ h.1, add_zero]
  have ftc := integral_eq_of_hasDerivAt_off_countable_of_le Ψ (fun s => -turn G s) h01.le Z.countable_toSet cont der int.neg
  have v0 : Ψ s₀ = arctan (deriv G s₀ / G s₀) := by
    simp only [hΨ]
    rw [ite_eq_right h0, Finset.sum_eq_zero fun z hz => ite_eq_right (not_lt.mpr ((mZ z).mp hz).1.1), sub_zero]
  have v1 : Ψ s₁ = arctan (deriv G s₁ / G s₁) - Z.card * π := by
    simp only [hΨ]
    rw [ite_eq_right h1, Finset.sum_congr rfl fun z hz => ite_eq_left (lt_of_le_of_ne ((mZ z).mp hz).1.2 fun h => h1 (h ▸ ((mZ z).mp hz).2)), Finset.sum_const, nsmul_eq_mul]
  rw [v0, v1, intervalIntegral.integral_neg] at ftc
  rw [Set.ncard_eq_toFinset_card _ fin, ← hZ]
  have := pi_pos
  field_simp
  linarith

end Surpyval.CountingPeaksIntegral

#print axioms Surpyval.CountingPeaksIntegral.zeros_integral
