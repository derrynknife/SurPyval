import SurpyvalProofs.CountingPeaksIntegral

/-!
# The number of peaks where all zeros are simple

**Theorem 6** of `docs/proofs/counting_peaks.rst`, the second formula (`peaks_simple`): twice the number of the peaks of the curve `ℓ` on a stretch is the number of the zeros of its slope `G`, and 1 more if `G > 0` at the left end, and 1 less if `G > 0` at the
right. The curve is looked at through a variable `s`, with `b = β s` and `β' > 0`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CountingPeaksSimple

open CountingPeaksIntegral

/-- Where the slope `G` is 0 and falls, the curve has a strict peak. -/
lemma strict_top {ell G : ℝ → ℝ} {z d : ℝ} (hl : ∀ᶠ t in 𝓝 z, HasDerivAt ell (G t) t) (h0 : G z = 0) (hG : HasDerivAt G d z) (hd : d < 0) : ∀ᶠ t in 𝓝[≠] z, ell t < ell z := by
  have sl := (hasDerivAt_iff_tendsto_slope.mp hG).eventually_lt_const hd
  have sg : ∀ᶠ t in 𝓝 z, t ≠ z → slope G z t < 0 := eventually_nhdsWithin_iff.mp sl
  obtain ⟨ε, he, hb⟩ := Metric.eventually_nhds_iff_ball.mp (hl.and sg)
  refine eventually_nhdsWithin_iff.mpr (Metric.eventually_nhds_iff_ball.mpr ⟨ε, he, fun y hy hne => ?_⟩)
  have sign : ∀ c ∈ Metric.ball z ε, c ≠ z → (c - z) * G c < 0 := fun c hc hcz => by
    have h1 := (hb c hc).2 hcz
    rw [slope_def_field, h0, sub_zero, div_neg_iff] at h1
    rcases h1 with h1 | h1 <;> nlinarith [h1.1, h1.2]
  rw [Real.ball_eq_Ioo] at hy hb sign
  rcases lt_or_gt_of_ne (show y ≠ z from hne) with h | h
  · have hd : ∀ x ∈ Icc y z, HasDerivAt ell (G x) x := fun x hx => (hb x ⟨by linarith [hy.1, hx.1], by linarith [hx.2]⟩).1
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope ell G h (fun x hx => (hd x hx).continuousAt.continuousWithinAt) fun x hx => hd x (Ioo_subset_Icc_self hx)
    have h1 := sign c ⟨by linarith [hy.1, hc.1], by linarith [hc.2]⟩ hc.2.ne
    have h2 : 0 < G c := by nlinarith [hc.2]
    rw [e, div_pos_iff] at h2
    rcases h2 with h2 | h2 <;> linarith [h2.1, h2.2]
  · have hd : ∀ x ∈ Icc z y, HasDerivAt ell (G x) x := fun x hx => (hb x ⟨by linarith [hx.1], by linarith [hy.2, hx.2]⟩).1
    obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope ell G h (fun x hx => (hd x hx).continuousAt.continuousWithinAt) fun x hx => hd x (Ioo_subset_Icc_self hx)
    have h1 := sign c ⟨by linarith [hc.1], by linarith [hy.2, hc.2]⟩ hc.1.ne'
    have h2 : G c < 0 := by nlinarith [hc.1]
    rw [e, div_neg_iff] at h2
    rcases h2 with h2 | h2 <;> linarith [h2.1, h2.2]

/-- If the zero is simple, a peak is a zero at which the slope falls. -/
lemma peak_iff {ell G : ℝ → ℝ} {z d : ℝ} (hl : ∀ᶠ t in 𝓝 z, HasDerivAt ell (G t) t) (hG : HasDerivAt G d z) (simple : G z = 0 → d ≠ 0) : (∀ᶠ t in 𝓝[≠] z, ell t < ell z) ↔ G z = 0 ∧ d < 0 := by
  refine ⟨fun h => ?_, fun h => strict_top hl h.1 hG h.2⟩
  have hm : IsLocalMax ell z := by
    filter_upwards [eventually_nhdsWithin_iff.mp h] with t ht
    by_cases e : t = z
    · rw [e]
    · exact (ht e).le
  have h0 := hm.hasDerivAt_eq_zero hl.self_of_nhds
  refine ⟨h0, lt_of_not_ge fun hd => ?_⟩
  have hd : 0 < d := lt_of_le_of_ne hd (simple h0).symm
  have up := strict_top (ell := fun t => -ell t) (G := fun t => -G t) (hl.mono fun t ht => ht.neg) (by simp [h0]) hG.neg (neg_neg_of_pos hd)
  obtain ⟨t, h1, h2⟩ := (h.and up).exists
  linarith

variable {G : ℝ → ℝ} {s₀ s₁ : ℝ}

open Classical in
/-- Zeros at which `G` falls and zeros at which it rises take turns: their numbers differ by what the signs at the ends say. -/
lemma turns (h01 : s₀ < s₁) (a : AnalyticOnNhd ℝ G (Icc s₀ s₁)) (h0 : G s₀ ≠ 0) (h1 : G s₁ ≠ 0) (simple : ∀ z ∈ Icc s₀ s₁, G z = 0 → deriv G z ≠ 0) (Z : Finset ℝ) (mZ : ∀ z, z ∈ Z ↔ z ∈ Icc s₀ s₁ ∧ G z = 0) :
    ((Z.filter fun z => deriv G z < 0).card : ℤ) - (Z.filter fun z => ¬deriv G z < 0).card = (if 0 < G s₀ then 1 else 0) - if 0 < G s₁ then 1 else 0 := by
  set w : ℝ → ℤ := fun z => if deriv G z < 0 then 1 else -1 with hw
  set K : ℝ → ℤ := fun s => (if 0 < G s ∨ G s = 0 ∧ deriv G s < 0 then 1 else 0) + ∑ z ∈ Z, if z < s then w z else 0 with hK
  have cont : ContinuousOn K (Icc s₀ s₁) := fun s hs => by
    have st := steps_near Z w s
    refine ContinuousAt.continuousWithinAt ?_
    refine (tendsto_const_nhds (x := K s)).congr' ?_
    have c := (a s hs).continuousAt
    by_cases hz : G s = 0
    · have sZ : s ∈ Z := (mZ s).mpr ⟨hs, hz⟩
      have sg : ∀ᶠ t in 𝓝 s, t ≠ s → 0 < (t - s) * G t * deriv G s := by
        have d := (a s hs).differentiableAt.hasDerivAt
        have hd := simple s hs hz
        have e := ((hasDerivAt_iff_tendsto_slope.mp d).mul_const (deriv G s)).eventually_const_lt (mul_self_pos.mpr hd)
        filter_upwards [eventually_nhdsWithin_iff.mp e] with t ht hne
        have h2 := ht hne
        rw [slope_def_field, hz, sub_zero] at h2
        have h3 : 0 < (t - s) ^ 2 := by have := sub_ne_zero.mpr hne; positivity
        have h4 : G t / (t - s) * deriv G s * (t - s) ^ 2 = (t - s) * G t * deriv G s := by have := sub_ne_zero.mpr hne; field_simp
        rw [← h4]; exact mul_pos h2 h3
      filter_upwards [st, sg] with t h2 h3
      by_cases e : t = s
      · rw [e]
      have h3 := h3 e
      simp only [hK]; rw [h2]
      have hd := simple s hs hz
      have h5 : G t ≠ 0 := fun h => by rw [h] at h3; simp at h3
      rcases lt_or_gt_of_ne hd with d | d <;> rcases lt_or_gt_of_ne e with o | o
      · have g : 0 < G t := by
          by_contra hc
          have : G t < 0 := lt_of_le_of_ne (not_lt.mp hc) h5
          have : 0 < (t - s) * G t := mul_pos_of_neg_of_neg (sub_neg.mpr o) this
          nlinarith
        simp [hz, d, g, sZ, o.le, h5]
      · have g : G t < 0 := by
          by_contra hc
          have : 0 < G t := lt_of_le_of_ne (not_lt.mp hc) h5.symm
          have : 0 < (t - s) * G t := mul_pos (sub_pos.mpr o) this
          nlinarith
        simp [hz, d, g.not_gt, sZ, o, h5, hw]; ring
      · have g : G t < 0 := by
          by_contra hc
          have : 0 < G t := lt_of_le_of_ne (not_lt.mp hc) h5.symm
          have : 0 < (s - t) * G t := mul_pos (sub_pos.mpr o) this
          nlinarith
        simp [hz, d.not_gt, g.not_gt, sZ, o.le, h5]
      · have g : 0 < G t := by
          by_contra hc
          have : G t < 0 := lt_of_le_of_ne (not_lt.mp hc) h5
          have : 0 < (s - t) * G t := mul_pos_of_neg_of_neg (sub_neg.mpr o) this
          nlinarith
        simp [hz, d.not_gt, g, sZ, o, h5, hw]
    · have sZ : s ∉ Z := fun h => hz ((mZ s).mp h).2
      have sg : ∀ᶠ t in 𝓝 s, (0 < G t ↔ 0 < G s) ∧ G t ≠ 0 := by
        rcases lt_or_gt_of_ne hz with h | h
        · filter_upwards [c.eventually_lt_const h] with t ht using ⟨⟨fun h' => absurd h' ht.not_gt, fun h' => absurd h' h.not_gt⟩, ht.ne⟩
        · filter_upwards [c.eventually_const_lt h] with t ht using ⟨⟨fun _ => h, fun _ => ht⟩, ht.ne'⟩
      filter_upwards [st, sg] with t h2 h3
      simp only [hK]; rw [h2]; simp [h3.1, h3.2, hz, sZ]
  have same := isPreconnected_Icc.constant cont (left_mem_Icc.mpr h01.le) (right_mem_Icc.mpr h01.le)
  have v0 : K s₀ = if 0 < G s₀ then 1 else 0 := by
    simp only [hK]
    rw [Finset.sum_eq_zero fun z hz => ite_eq_right (not_lt.mpr ((mZ z).mp hz).1.1)]; simp [h0]
  have v1 : K s₁ = (if 0 < G s₁ then 1 else 0) + (((Z.filter fun z => deriv G z < 0).card : ℤ) - (Z.filter fun z => ¬deriv G z < 0).card) := by
    simp only [hK]
    rw [Finset.sum_congr rfl fun z hz => ite_eq_left (lt_of_le_of_ne ((mZ z).mp hz).1.2 fun h => h1 (h ▸ ((mZ z).mp hz).2)), hw, Finset.sum_ite]
    simp [h1]; ring
  rw [v0, v1] at same
  linarith

open Classical in
/-- **Theorem 6** of counting_peaks.rst, the second formula: `ell` is the curve, `b = β s`, and `G` the slope of `ell (β s)` in `s`, all of whose zeros on the stretch are simple. The number of peaks of `ell` between `β s₀` and `β s₁` is
`(N + [G s₀ > 0] - [G s₁ > 0]) / 2`. -/
theorem peaks_simple {ell β : ℝ → ℝ} (h01 : s₀ < s₁) (hβ : AnalyticOnNhd ℝ β (Icc s₀ s₁)) (up : ∀ s ∈ Icc s₀ s₁, 0 < deriv β s) (hl : ∀ s ∈ Icc s₀ s₁, HasDerivAt (fun t => ell (β t)) (G s) s) (a : AnalyticOnNhd ℝ G (Icc s₀ s₁)) (h0 : G s₀ ≠ 0) (h1 : G s₁ ≠ 0)
    (simple : ∀ z ∈ Icc s₀ s₁, G z = 0 → deriv G z ≠ 0) :
    {b | b ∈ Ioo (β s₀) (β s₁) ∧ ∀ᶠ y in 𝓝[≠] b, ell y < ell b}.Finite ∧
      ({b | b ∈ Ioo (β s₀) (β s₁) ∧ ∀ᶠ y in 𝓝[≠] b, ell y < ell b}.ncard : ℝ) = 1 / 2 * ({z | z ∈ Ioo s₀ s₁ ∧ G z = 0}.ncard + (if 0 < G s₀ then 1 else 0) - if 0 < G s₁ then 1 else 0) := by
  have fin := zeros_finite a h0
  set Z := fin.toFinset with hZ
  have mZ : ∀ z, z ∈ Z ↔ z ∈ Icc s₀ s₁ ∧ G z = 0 := fun z => by rw [hZ, Set.Finite.mem_toFinset]; rfl
  have inside : ∀ z, z ∈ Z → z ∈ Ioo s₀ s₁ := fun z hz => by
    obtain ⟨m, e⟩ := (mZ z).mp hz
    exact ⟨lt_of_le_of_ne m.1 fun h => h0 (h ▸ e), lt_of_le_of_ne m.2 fun h => h1 (h ▸ e)⟩
  have cβ : ContinuousOn β (Icc s₀ s₁) := fun s hs => (hβ s hs).continuousAt.continuousWithinAt
  have mono : StrictMonoOn β (Icc s₀ s₁) := strictMonoOn_of_deriv_pos (convex_Icc _ _) cβ fun s hs => up s (interior_subset hs)
  have L := left_mem_Icc.mpr h01.le
  have Rr := right_mem_Icc.mpr h01.le
  -- a peak in `b` is one in `s`
  have move : ∀ s ∈ Ioo s₀ s₁, (∀ᶠ y in 𝓝[≠] β s, ell y < ell (β s)) ↔ G s = 0 ∧ deriv G s < 0 := fun s hs => by
    have hs' := Ioo_subset_Icc_self hs
    have near : ∀ᶠ t in 𝓝 s, t ∈ Icc s₀ s₁ := Icc_mem_nhds hs.1 hs.2
    rw [← peak_iff (near.mono fun t ht => hl t ht) (a s hs').differentiableAt.hasDerivAt (simple s hs'), eventually_nhdsWithin_iff, eventually_nhdsWithin_iff,
      ← (hβ s hs').hasStrictDerivAt.map_nhds_eq (up s hs').ne', eventually_map]
    constructor <;> intro h <;> filter_upwards [h, near] with t ht m hne
    · exact ht fun e => hne (mono.injOn m hs' e)
    · exact ht fun e => hne (by rw [mem_singleton_iff] at e ⊢; rw [e])
  have set1 : {b | b ∈ Ioo (β s₀) (β s₁) ∧ ∀ᶠ y in 𝓝[≠] b, ell y < ell b} = ↑((Z.filter fun z => deriv G z < 0).image β) := by
    ext b
    simp only [mem_ofPred_eq, Finset.coe_image, Finset.coe_filter, mem_image]
    constructor
    · rintro ⟨hb, h⟩
      obtain ⟨s, hs, rfl⟩ := intermediate_value_Ioo h01.le cβ hb
      obtain ⟨g1, g2⟩ := (move s hs).mp h
      exact ⟨s, ⟨(mZ s).mpr ⟨Ioo_subset_Icc_self hs, g1⟩, g2⟩, rfl⟩
    · rintro ⟨s, ⟨hs, g2⟩, rfl⟩
      have hi := inside s hs
      exact ⟨⟨mono L (Ioo_subset_Icc_self hi) hi.1, mono (Ioo_subset_Icc_self hi) Rr hi.2⟩, (move s hi).mpr ⟨((mZ s).mp hs).2, g2⟩⟩
  have set2 : {z | z ∈ Ioo s₀ s₁ ∧ G z = 0} = ↑Z := by
    ext z; exact ⟨fun h => (mZ z).mpr ⟨Ioo_subset_Icc_self h.1, h.2⟩, fun h => ⟨inside z h, ((mZ z).mp h).2⟩⟩
  have t := turns h01 a h0 h1 simple Z mZ
  have sm := Finset.card_filter_add_card_filter_not (s := Z) fun z => deriv G z < 0
  rw [set1, set2, Set.ncard_coe_finset, Set.ncard_coe_finset]
  refine ⟨Finset.finite_toSet _, ?_⟩
  rw [Finset.card_image_of_injOn (mono.injOn.mono fun z hz => ((mZ z).mp (Finset.mem_filter.mp hz).1).1)]
  have t' : ((Z.filter fun z => deriv G z < 0).card : ℝ) - (Z.filter fun z => ¬deriv G z < 0).card = (if 0 < G s₀ then 1 else 0) - if 0 < G s₁ then 1 else 0 := by exact_mod_cast t
  have sm' : ((Z.filter fun z => deriv G z < 0).card : ℝ) + (Z.filter fun z => ¬deriv G z < 0).card = Z.card := by exact_mod_cast sm
  linarith

end Surpyval.CountingPeaksSimple

#print axioms Surpyval.CountingPeaksSimple.peaks_simple
