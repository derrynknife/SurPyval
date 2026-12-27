import SurpyvalProofs.Plotting

/-!
# An offset from a plot with three ages

Theorem 30 of `docs/proofs/other_measures.rst`. The plotted ages are `x1 < x2 < x3`, each perhaps of several points, and the mean positions at them rise. `ageRatio` is `ρ(γ)` of the page, and `meanRatio` is
`ρ*`. The correlation of the plot rises with the offset up to the one at which the two are equal, and falls after it (`three_ages_one_peak`). So that offset is the only best one (`three_ages_best_iff`), there the line goes through
all three mean points (`three_ages_line`), and `three_ages_best_exists_iff` says when there is one.
-/

open Real Set Filter Topology Finset

namespace Surpyval

variable {ι : Type*}

/-- The mean of `Y` over the points at the age `a`. -/
noncomputable def meanAt (S : Finset ι) (x Y : ι → ℝ) (a : ℝ) : ℝ := by classical exact avg (S.filter fun i => x i = a) Y

/-- The length of the later stretch over that of the earlier one, on the scale of the log of the age from `gam` on. At the first age it is its limit, 0. -/
noncomputable def ageRatio (x1 x2 x3 gam : ℝ) : ℝ :=
  if gam = x1 then 0 else (log (x3 - gam) - log (x2 - gam)) / (log (x2 - gam) - log (x1 - gam))

section Ratio

variable {x1 x2 x3 : ℝ} (h12 : x1 < x2) (h23 : x2 < x3)

include h12 h23

lemma ageRatio_logs {gam : ℝ} (h : gam < x1) : 0 < log (x2 - gam) - log (x1 - gam) ∧ 0 < log (x3 - gam) - log (x2 - gam) :=
  ⟨sub_pos.mpr (log_lt_log (by linarith) (by linarith)), sub_pos.mpr (log_lt_log (by linarith) (by linarith))⟩

lemma hasDeriv_ageRatio {gam : ℝ} (h : gam < x1) : ∃ d < 0, HasDerivAt (ageRatio x1 x2 x3) d gam := by
  obtain ⟨p1, p2⟩ := ageRatio_logs h12 h23 h
  have t1 : 0 < x1 - gam := by linarith
  have t2 : 0 < x2 - gam := by linarith
  have t3 : 0 < x3 - gam := by linarith
  have dl : ∀ y : ℝ, 0 < y - gam → HasDerivAt (fun g => log (y - g)) (-(1 / (y - gam))) gam := fun y hy =>
    (((hasDerivAt_id gam).const_sub y).log hy.ne').congr_deriv (by simp only [id]; ring)
  have d := ((dl x3 t3).sub (dl x2 t2)).div ((dl x2 t2).sub (dl x1 t1)) p1.ne'
  refine ⟨_, ?_, d.congr_of_eventuallyEq ?_⟩
  · refine div_neg_of_neg_of_pos ?_ (pow_pos p1 2)
    -- each log is on its side of a fraction
    have k1 : 1 / (x2 - gam) - 1 / (x3 - gam) < 1 / (x2 - gam) * (log (x3 - gam) - log (x2 - gam)) := by
      have := log_lt_sub_one_of_pos (div_pos t2 t3) (by rw [Ne, div_eq_one_iff_eq t3.ne']; intro h'; linarith)
      rw [log_div t2.ne' t3.ne'] at this
      have k := mul_lt_mul_of_pos_left this (one_div_pos.mpr t2)
      have e : 1 / (x2 - gam) * ((x2 - gam) / (x3 - gam) - 1) = 1 / (x3 - gam) - 1 / (x2 - gam) := by field_simp
      rw [e] at k; linarith
    have k2 : 1 / (x2 - gam) * (log (x2 - gam) - log (x1 - gam)) < 1 / (x1 - gam) - 1 / (x2 - gam) := by
      have := log_lt_sub_one_of_pos (div_pos t2 t1) (by rw [Ne, div_eq_one_iff_eq t1.ne']; intro h'; linarith)
      rw [log_div t2.ne' t1.ne'] at this
      have k := mul_lt_mul_of_pos_left this (one_div_pos.mpr t2)
      have e : 1 / (x2 - gam) * ((x2 - gam) / (x1 - gam) - 1) = 1 / (x1 - gam) - 1 / (x2 - gam) := by field_simp
      rw [e] at k; linarith
    have m1 := mul_lt_mul_of_pos_right k1 p1
    have m2 := mul_lt_mul_of_pos_right k2 p2
    simp only [Pi.sub_apply]
    linarith
  · filter_upwards [Iio_mem_nhds h] with g hg
    unfold ageRatio
    rw [ite_eq_right (ne_of_lt hg)]; rfl

lemma ageRatio_anti : StrictAntiOn (ageRatio x1 x2 x3) (Set.Iio x1) := by
  refine strictAntiOn_of_deriv_neg (convex_Iio x1) (fun g hg => ?_) fun g hg => ?_
  · obtain ⟨d, -, hd⟩ := hasDeriv_ageRatio h12 h23 hg; exact hd.continuousAt.continuousWithinAt
  · rw [interior_Iio] at hg
    obtain ⟨d, h0, hd⟩ := hasDeriv_ageRatio h12 h23 hg
    rw [hd.deriv]; exact h0

lemma ageRatio_continuousOn : ContinuousOn (ageRatio x1 x2 x3) (Set.Iio x1) := fun g hg => by
  obtain ⟨d, -, hd⟩ := hasDeriv_ageRatio h12 h23 hg; exact hd.continuousAt.continuousWithinAt

lemma ageRatio_pos {gam : ℝ} (h : gam < x1) : 0 < ageRatio x1 x2 x3 gam := by
  obtain ⟨p1, p2⟩ := ageRatio_logs h12 h23 h
  unfold ageRatio; rw [ite_eq_right h.ne]; exact div_pos p2 p1

/-- For offsets far below the ages it is the ratio of the lengths. -/
lemma ageRatio_far : Tendsto (ageRatio x1 x2 x3) atBot (𝓝 ((x3 - x2) / (x2 - x1))) := by
  have hs : Tendsto (fun g : ℝ => x2 - g) atBot atTop := tendsto_atTop_add_const_left _ x2 tendsto_neg_atBot_atTop
  have k3 := (tendsto_mul_log_one_add_div_atTop (x3 - x2)).comp hs
  have k1 := (tendsto_mul_log_one_add_div_atTop (x1 - x2)).comp hs
  have k := k3.div k1.neg (by linarith)
  rw [show -(x1 - x2) = x2 - x1 by ring] at k
  refine k.congr' ?_
  filter_upwards [eventually_lt_atBot x1] with g hg
  have t1 : 0 < x1 - g := by linarith
  have t2 : 0 < x2 - g := by linarith
  have t3 : 0 < x3 - g := by linarith
  have e3 : 1 + (x3 - x2) / (x2 - g) = (x3 - g) / (x2 - g) := by field_simp; ring
  have e1 : 1 + (x1 - x2) / (x2 - g) = (x1 - g) / (x2 - g) := by field_simp; ring
  obtain ⟨p1, -⟩ := ageRatio_logs h12 h23 hg
  unfold ageRatio
  rw [ite_eq_right (ne_of_lt hg)]
  simp only [Pi.div_apply, Function.comp]
  rw [e3, e1, log_div t3.ne' t2.ne', log_div t1.ne' t2.ne']
  rw [div_eq_div_iff (neg_ne_zero.mpr (mul_ne_zero t2.ne' (by linarith))) p1.ne']; ring

/-- Near the first age it goes to 0. -/
lemma ageRatio_near : Tendsto (ageRatio x1 x2 x3) (𝓝[<] x1) (𝓝 0) := by
  have c : ∀ y : ℝ, x1 < y → Tendsto (fun g => log (y - g)) (𝓝[<] x1) (𝓝 (log (y - x1))) := fun y hy =>
    (((continuous_const.sub continuous_id).tendsto x1).mono_left nhdsWithin_le_nhds).log (sub_pos.mpr hy).ne'
  have h0 : Tendsto (fun g => x1 - g) (𝓝[<] x1) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have := ((continuous_const.sub continuous_id).tendsto x1).mono_left (nhdsWithin_le_nhds (s := Set.Iio x1)) (f := fun g : ℝ => x1 - g)
      simpa using this
    · filter_upwards [self_mem_nhdsWithin] with g hg
      have hg : g < x1 := hg
      exact sub_pos.mpr hg
  have k := ((c x3 (h12.trans h23)).sub (c x2 h12)).div_atTop
    ((c x2 h12).add_atTop (tendsto_neg_atBot_atTop.comp (tendsto_log_nhdsGT_zero.comp h0)))
  refine k.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with g hg
  unfold ageRatio
  rw [ite_eq_right (ne_of_lt hg)]; rfl

/-- **Which ratios are there** for an offset below `E`. -/
theorem three_ages_exists_iff {E t : ℝ} (hE : E ≤ x1) (ht : 0 < t) :
    (∃ gam < E, ageRatio x1 x2 x3 gam = t) ↔ ageRatio x1 x2 x3 E < t ∧ t < (x3 - x2) / (x2 - x1) := by
  have anti := ageRatio_anti h12 h23
  have far := ageRatio_far h12 h23
  constructor
  · rintro ⟨g, hg, rfl⟩
    have hg1 := hg.trans_le hE
    constructor
    · rcases hE.eq_or_lt with rfl | hE
      · have : ageRatio E x2 x3 E = 0 := by unfold ageRatio; rw [ite_eq_left rfl]
        rw [this]; exact ht
      · exact anti hg1 hE hg
    · have k1 : ageRatio x1 x2 x3 g < ageRatio x1 x2 x3 (g - 1) := anti (show g - 1 < x1 by linarith) hg1 (sub_one_lt g)
      refine k1.trans_le (ge_of_tendsto far ?_)
      filter_upwards [eventually_lt_atBot (g - 1)] with g' hg'
      exact (anti (show g' < x1 by linarith) (show g - 1 < x1 by linarith) hg').le
  · rintro ⟨h1, h2⟩
    obtain ⟨g0, hg0, hg0'⟩ := ((far.eventually (lt_mem_nhds h2)).and (eventually_lt_atBot E)).exists
    obtain ⟨g1, hg1, hg1', hg01⟩ : ∃ g1, g1 < E ∧ ageRatio x1 x2 x3 g1 < t ∧ g0 < g1 := by
      have near : Tendsto (ageRatio x1 x2 x3) (𝓝[<] E) (𝓝 (ageRatio x1 x2 x3 E)) := by
        rcases hE.eq_or_lt with rfl | hE
        · have := ageRatio_near h12 h23
          rwa [show ageRatio E x2 x3 E = 0 by unfold ageRatio; rw [ite_eq_left rfl]]
        · exact ((ageRatio_continuousOn h12 h23).continuousAt (Iio_mem_nhds hE)).tendsto.mono_left nhdsWithin_le_nhds
      have side : ∀ᶠ g in 𝓝[<] E, g ∈ Set.Ioo g0 E := Ioo_mem_nhdsLT hg0'
      obtain ⟨g1, h1, h3⟩ := ((near.eventually (gt_mem_nhds h1)).and side).exists
      exact ⟨g1, h3.2, h1, h3.1⟩
    obtain ⟨g, hg, e⟩ := intermediate_value_Icc' hg01.le ((ageRatio_continuousOn h12 h23).mono fun y hy => (hy.2.trans_lt hg1).trans_le hE) ⟨hg1'.le, hg0.le⟩
    exact ⟨g, hg.2.trans_lt hg1, e⟩

end Ratio

/-! ## The correlation by the ratio -/

/-- The plot's ages, but for a shift and a stretch: 0, 1 and `1 + t`. -/
noncomputable def threeSteps (x1 x3 : ℝ) (x : ι → ℝ) (t : ℝ) (i : ι) : ℝ := by
  classical exact (if x i = x1 then 0 else 1) + t * if x i = x3 then 1 else 0

lemma cov_cauchy (S : Finset ι) (f g : ι → ℝ) : cov S f g ^ 2 ≤ cov S f f * cov S g g := by
  have := sum_mul_sq_le_sq_mul_sq S (fun i => f i - avg S f) (fun i => g i - avg S g)
  unfold cov
  simpa only [sq] using this

/-- A function of the age has with `Y` what it has with the means of `Y` at the ages. -/
lemma cov_meanAt {S : Finset ι} (hS : S.Nonempty) (x Y : ι → ℝ) (g : ℝ → ℝ) : cov S (fun i => g (x i)) Y = cov S (fun i => g (x i)) fun i => meanAt S x Y (x i) := by
  classical
  rw [cov_right hS, cov_right hS, ← sub_eq_zero, ← sum_sub_distrib]
  set c := avg S fun i => g (x i)
  rw [← sum_fiberwise_of_maps_to (g := x) (t := S.image x) (fun i hi => mem_image_of_mem x hi)]
  refine sum_eq_zero fun a ha => ?_
  obtain ⟨i, hi, rfl⟩ := mem_image.mp ha
  have hne : (S.filter fun j => x j = x i).Nonempty := ⟨i, mem_filter.mpr ⟨hi, rfl⟩⟩
  have k := sum_dev hne Y
  have e : ∑ j ∈ S with x j = x i, ((g (x j) - c) * Y j - (g (x j) - c) * meanAt S x Y (x j)) =
      ∑ j ∈ S with x j = x i, (g (x i) - c) * (Y j - avg (S.filter fun j => x j = x i) Y) := by
    refine sum_congr rfl fun j hj => ?_
    have hj := (mem_filter.mp hj).2
    rw [hj]
    unfold meanAt
    ring
  rw [e, ← mul_sum, k, mul_zero]

section Three

variable {S : Finset ι} {x Y : ι → ℝ} {x1 x2 x3 : ℝ} (h12 : x1 < x2) (h23 : x2 < x3) (hx : ∀ i ∈ S, x i = x1 ∨ x i = x2 ∨ x i = x3)
  (h1 : ∃ i ∈ S, x i = x1) (h2 : ∃ i ∈ S, x i = x2) (h3 : ∃ i ∈ S, x i = x3)
  (q12 : meanAt S x Y x1 < meanAt S x Y x2) (q23 : meanAt S x Y x2 < meanAt S x Y x3)

/-- `ρ*` of the page. -/
noncomputable def meanRatio (S : Finset ι) (x Y : ι → ℝ) (x1 x2 x3 : ℝ) : ℝ :=
  (meanAt S x Y x3 - meanAt S x Y x2) / (meanAt S x Y x2 - meanAt S x Y x1)

include h12 h23 hx

omit hx in
lemma steps_at (t : ℝ) (i : ι) : (x i = x1 → threeSteps x1 x3 x t i = 0) ∧ (x i = x2 → threeSteps x1 x3 x t i = 1) ∧ (x i = x3 → threeSteps x1 x3 x t i = 1 + t) := by
  unfold threeSteps
  refine ⟨fun h => ?_, fun h => ?_, fun h => ?_⟩
  · rw [ite_eq_left h, ite_eq_right (by rw [h]; linarith)]; ring
  · rw [ite_eq_right (by rw [h]; exact h12.ne'), ite_eq_right (by rw [h]; exact h23.ne)]; ring
  · rw [ite_eq_right (by rw [h]; exact (h12.trans h23).ne'), ite_eq_left h]; ring

lemma log_steps {gam : ℝ} (hg : gam < x1) {i : ι} (hi : i ∈ S) : log (x i - gam) =
    log (x1 - gam) + (log (x2 - gam) - log (x1 - gam)) * threeSteps x1 x3 x (ageRatio x1 x2 x3 gam) i := by
  obtain ⟨p1, p2⟩ := ageRatio_logs h12 h23 hg
  obtain ⟨s1, s2, s3⟩ := steps_at h12 h23 (x := x) (ageRatio x1 x2 x3 gam) i
  rcases hx i hi with h | h | h
  · rw [s1 h, h]; ring
  · rw [s2 h, h]; ring
  · rw [s3 h, h]; unfold ageRatio; rw [ite_eq_right hg.ne]; field_simp; ring

include q12 q23

omit h12 h23 hx in
lemma meanRatio_pos : 0 < meanRatio S x Y x1 x2 x3 := div_pos (by linarith) (by linarith)

omit q23 in
lemma mean_steps {i : ι} (hi : i ∈ S) : meanAt S x Y (x i) =
    meanAt S x Y x1 + (meanAt S x Y x2 - meanAt S x Y x1) * threeSteps x1 x3 x (meanRatio S x Y x1 x2 x3) i := by
  obtain ⟨s1, s2, s3⟩ := steps_at h12 h23 (x := x) (meanRatio S x Y x1 x2 x3) i
  have : meanAt S x Y x2 - meanAt S x Y x1 ≠ 0 := by linarith
  rcases hx i hi with h | h | h
  · rw [s1 h, h]; ring
  · rw [s2 h, h]; ring
  · rw [s3 h, h]; unfold meanRatio; field_simp; ring

omit q23 in
/-- **At the offset where the two ratios are equal the line goes through all three mean points.** -/
theorem three_ages_line {gam : ℝ} (hg : gam < x1) (he : ageRatio x1 x2 x3 gam = meanRatio S x Y x1 x2 x3) :
    ∃ s c, 0 < s ∧ ∀ i ∈ S, meanAt S x Y (x i) = c + s * log (x i - gam) := by
  obtain ⟨p1, -⟩ := ageRatio_logs h12 h23 hg
  have hq : 0 < meanAt S x Y x2 - meanAt S x Y x1 := by linarith
  refine ⟨(meanAt S x Y x2 - meanAt S x Y x1) / (log (x2 - gam) - log (x1 - gam)),
    meanAt S x Y x1 - (meanAt S x Y x2 - meanAt S x Y x1) / (log (x2 - gam) - log (x1 - gam)) * log (x1 - gam), div_pos hq p1, fun i hi => ?_⟩
  rw [mean_steps h12 h23 hx q12 hi, log_steps h12 h23 hx hg hi, he]
  field_simp; ring

include h1 h2 h3

omit q23 in
/-- The correlation of `threeSteps t` with `Y` rises strictly up to `t = meanRatio`, and falls strictly after it. -/
lemma steps_corr : StrictMonoOn (fun t => corr S (threeSteps x1 x3 x t) Y) (Set.Iic (meanRatio S x Y x1 x2 x3)) ∧
    StrictAntiOn (fun t => corr S (threeSteps x1 x3 x t) Y) (Set.Ici (meanRatio S x Y x1 x2 x3)) := by
  classical
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := h1; exact ⟨i, hi⟩
  set t0 := meanRatio S x Y x1 x2 x3 with ht0
  set k := meanAt S x Y x2 - meanAt S x Y x1 with hk
  have hk0 : 0 < k := by rw [hk]; linarith
  set f1 : ι → ℝ := fun i => if x i = x1 then 0 else 1 with hf1
  set f2 : ι → ℝ := fun i => if x i = x3 then 1 else 0 with hf2
  have hst : ∀ t, threeSteps x1 x3 x t = fun i => f1 i + t * f2 i := fun t => rfl
  set A := cov S f1 f1
  set B := cov S f1 f2
  set C := cov S f2 f2
  have lin : ∀ t (g : ι → ℝ), cov S (threeSteps x1 x3 x t) g = cov S f1 g + t * cov S f2 g := fun t g => by
    rw [hst, cov_add hS f1 (fun i => t * f2 i), cov_smul hS]
  -- the two steps are not one another's multiples
  have det : 0 < A * C - B ^ 2 := by
    obtain ⟨i1, m1, e1⟩ := h1
    obtain ⟨i2, m2, e2⟩ := h2
    obtain ⟨i3, m3, e3⟩ := h3
    have v1 : f1 i1 = 0 ∧ f2 i1 = 0 := ⟨by rw [hf1]; simp [e1], by rw [hf2]; simp only; rw [ite_eq_right (by rw [e1]; linarith)]⟩
    have v2 : f1 i2 = 1 ∧ f2 i2 = 0 := ⟨by rw [hf1]; simp only; rw [ite_eq_right (by rw [e2]; exact h12.ne')], by rw [hf2]; simp only; rw [ite_eq_right (by rw [e2]; exact h23.ne)]⟩
    have v3 : f1 i3 = 1 ∧ f2 i3 = 1 := ⟨by rw [hf1]; simp only; rw [ite_eq_right (by rw [e3]; linarith)], by rw [hf2]; simp [e3]⟩
    have hC : 0 < C := cov_self_pos m1 m3 (by rw [v1.2, v3.2]; norm_num)
    set g : ι → ℝ := fun i => f1 i + -(B / C) * f2 i with hg
    have cg : cov S g g = A - B ^ 2 / C := by
      have l : ∀ h : ι → ℝ, cov S g h = cov S f1 h + -(B / C) * cov S f2 h := fun h => by rw [hg, cov_add hS f1 (fun i => -(B / C) * f2 i), cov_smul hS]
      rw [l, cov_comm f1 g, cov_comm f2 g, l, l, cov_comm f2 f1]
      change A + -(B / C) * B + -(B / C) * (B + -(B / C) * C) = _
      field_simp; ring
    have pos : 0 < cov S g g := cov_self_pos m1 m2 (by rw [hg]; simp only; rw [v1.1, v1.2, v2.1, v2.2]; norm_num)
    rw [cg, sub_pos, div_lt_iff₀ hC] at pos
    linarith
  have hC : 0 < C := by
    have : 0 ≤ C := cov_self_nonneg f2
    refine lt_of_le_of_ne this fun h => ?_
    rw [← h] at det; nlinarith [sq_nonneg B]
  -- what they have with `Y`
  have eY : ∀ g : ℝ → ℝ, cov S (fun i => g (x i)) Y = k * cov S (threeSteps x1 x3 x t0) fun i => g (x i) := fun g => by
    rw [cov_meanAt hS x Y g, cov_comm]
    have : cov S (fun i => meanAt S x Y (x i)) (fun i => g (x i)) = cov S (fun i => meanAt S x Y x1 + k * threeSteps x1 x3 x t0 i) fun i => g (x i) := by
      have e : ∀ i ∈ S, meanAt S x Y (x i) = meanAt S x Y x1 + k * threeSteps x1 x3 x t0 i := fun i hi => mean_steps h12 h23 hx q12 hi
      have ea : avg S (fun i => meanAt S x Y (x i)) = avg S fun i => meanAt S x Y x1 + k * threeSteps x1 x3 x t0 i := by
        unfold avg; rw [sum_congr rfl e]
      unfold cov; rw [ea]
      exact sum_congr rfl fun i hi => by simp only; rw [e i hi]
    rw [this, cov_add hS (fun _ => meanAt S x Y x1), cov_const hS, cov_smul hS, zero_add]
  have e1 : cov S f1 Y = k * (A + t0 * B) := by rw [eY fun y => if y = x1 then 0 else 1, lin, cov_comm f2 f1]
  have e2 : cov S f2 Y = k * (B + t0 * C) := by rw [eY fun y => if y = x3 then 1 else 0, lin]
  set D : ℝ → ℝ := fun t => A + 2 * B * t + C * t ^ 2 with hD
  have eD : ∀ t, cov S (threeSteps x1 x3 x t) (threeSteps x1 x3 x t) = D t := fun t => by
    rw [lin, cov_comm f1, cov_comm f2, lin, lin, cov_comm f2 f1, hD]
    change A + t * B + t * (B + t * C) = _
    ring
  have D0 : ∀ t, 0 < D t := fun t => by
    have : C * D t = (B + C * t) ^ 2 + (A * C - B ^ 2) := by rw [hD]; ring
    have h' : 0 < C * D t := by rw [this]; positivity
    exact (mul_pos_iff_of_pos_left hC).mp h'
  have hY : 0 < cov S Y Y := by
    have c := cov_cauchy S (threeSteps x1 x3 x t0) Y
    have : cov S (threeSteps x1 x3 x t0) Y = k * D t0 := by rw [lin, e1, e2, hD]; ring
    rw [this, eD] at c
    have : 0 < (k * D t0) ^ 2 := pow_pos (mul_pos hk0 (D0 t0)) 2
    exact (mul_pos_iff_of_pos_left (D0 t0)).mp (this.trans_le c)
  -- the slope
  have d : ∀ t, HasDerivAt (fun t => corr S (threeSteps x1 x3 x t) Y)
      (k * (A * C - B ^ 2) * (t0 - t) / (D t * √(D t) * √(cov S Y Y))) t := fun t => by
    have ef : (fun t => corr S (threeSteps x1 x3 x t) Y) = fun t => k * ((A + t0 * B) + t * (B + t0 * C)) / (√(D t) * √(cov S Y Y)) := by
      funext t; unfold corr; rw [eD, lin, e1, e2]; congr 1; ring
    have s0 := sqrt_pos.mpr (D0 t)
    have sY := sqrt_pos.mpr hY
    have dD : HasDerivAt D (2 * B + 2 * C * t) t := by
      refine ((((hasDerivAt_id t).const_mul (2 * B)).const_add A).add ((hasDerivAt_pow 2 t).const_mul C)).congr_deriv ?_
      norm_num; ring
    have dN : HasDerivAt (fun t => k * ((A + t0 * B) + t * (B + t0 * C))) (k * (B + t0 * C)) t := by
      refine ((((hasDerivAt_id t).mul_const (B + t0 * C)).const_add (A + t0 * B)).const_mul k).congr_deriv ?_
      ring
    rw [ef]
    refine (dN.div ((dD.sqrt (D0 t).ne').mul_const _) (mul_pos s0 sY).ne').congr_deriv ?_
    have sq0 : √(D t) ^ 2 = D t := sq_sqrt (D0 t).le
    set s := √(D t)
    rw [← sq0]
    have hDt : s ^ 2 = A + 2 * B * t + C * t ^ 2 := sq0
    field_simp
    rw [hDt]; ring
  constructor
  · refine strictMonoOn_of_deriv_pos (convex_Iic t0) (fun t _ => (d t).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Iic] at ht
    rw [(d t).deriv]
    have := D0 t
    exact div_pos (mul_pos (mul_pos hk0 det) (sub_pos.mpr ht)) (by positivity)
  · refine strictAntiOn_of_deriv_neg (convex_Ici t0) (fun t _ => (d t).continuousAt.continuousWithinAt) fun t ht => ?_
    rw [interior_Ici] at ht
    rw [(d t).deriv]
    have := D0 t
    exact div_neg_of_neg_of_pos (mul_neg_of_pos_of_neg (mul_pos hk0 det) (sub_neg.mpr ht)) (by positivity)

omit q12 q23 h2 h3 in
lemma offset_steps {gam : ℝ} (hg : gam < x1) : offsetCorr S x Y gam = corr S (threeSteps x1 x3 x (ageRatio x1 x2 x3 gam)) Y := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := h1; exact ⟨i, hi⟩
  unfold offsetCorr
  rw [corr_congr fun i hi => log_steps h12 h23 hx hg hi]
  exact corr_shift hS (ageRatio_logs h12 h23 hg).1 _ _ _

omit q23 in
/-- **Theorem 30, one peak at most**: as the offset grows, the correlation rises strictly as long as `ageRatio` is not below `meanRatio`, and falls strictly from there on. (`ageRatio` falls strictly with the offset:
`ageRatio_anti`.) -/
theorem three_ages_one_peak : StrictMonoOn (offsetCorr S x Y) {gam | gam < x1 ∧ meanRatio S x Y x1 x2 x3 ≤ ageRatio x1 x2 x3 gam} ∧
    StrictAntiOn (offsetCorr S x Y) {gam | gam < x1 ∧ ageRatio x1 x2 x3 gam ≤ meanRatio S x Y x1 x2 x3} := by
  obtain ⟨m1, m2⟩ := steps_corr h12 h23 hx h1 h2 h3 q12
  have anti := ageRatio_anti h12 h23
  constructor
  · intro g hg g' hg' hlt
    rw [offset_steps h12 h23 hx h1 hg.1, offset_steps h12 h23 hx h1 hg'.1]
    exact m2 hg'.2 hg.2 (anti hg.1 hg'.1 hlt)
  · intro g hg g' hg' hlt
    rw [offset_steps h12 h23 hx h1 hg.1, offset_steps h12 h23 hx h1 hg'.1]
    exact m1 hg'.2 hg.2 (anti hg.1 hg'.1 hlt)

omit q23 in
/-- **Theorem 30, the best offset** below `E`, which is not after the first age: it is the one at which the two ratios are equal. When there is such an offset: `three_ages_best_exists_iff`. -/
theorem three_ages_best_iff {E gam : ℝ} (hE : E ≤ x1) :
    IsBestOffset S x Y E gam ↔ gam < E ∧ ageRatio x1 x2 x3 gam = meanRatio S x Y x1 x2 x3 := by
  obtain ⟨up, down⟩ := three_ages_one_peak h12 h23 hx h1 h2 h3 q12
  set t0 := meanRatio S x Y x1 x2 x3
  have cts := ageRatio_continuousOn h12 h23
  constructor
  · rintro ⟨hg, hbest⟩
    refine ⟨hg, ?_⟩
    have hg1 := hg.trans_le hE
    have ca := cts.continuousAt (Iio_mem_nhds hg1)
    rcases lt_trichotomy (ageRatio x1 x2 x3 gam) t0 with h | h | h
    · obtain ⟨g', h1, h2⟩ := (((ca.eventually (gt_mem_nhds h)).filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Set.Iio gam))).exists
      have h2 : g' < gam := h2
      exact absurd (hbest g' (h2.trans hg)) (not_le.mpr (down ⟨h2.trans hg1, le_of_lt h1⟩ ⟨hg1, h.le⟩ h2))
    · exact h
    · have side : ∀ᶠ g in 𝓝[>] gam, g ∈ Set.Ioo gam E := Ioo_mem_nhdsGT hg
      obtain ⟨g', h1, h2, h3⟩ := (((ca.eventually (lt_mem_nhds h)).filter_mono nhdsWithin_le_nhds).and side).exists
      exact absurd (hbest g' h3) (not_le.mpr (up ⟨hg1, h.le⟩ ⟨h3.trans_le hE, le_of_lt h1⟩ h2))
  · rintro ⟨hg, he⟩
    have hg1 := hg.trans_le hE
    refine ⟨hg, fun g' hg' => ?_⟩
    have hg1' := hg'.trans_le hE
    rcases le_total t0 (ageRatio x1 x2 x3 g') with h | h
    · have hle : g' ≤ gam := by
        by_contra hcon
        have := ageRatio_anti h12 h23 hg1 hg1' (not_le.mp hcon)
        linarith
      exact up.monotoneOn ⟨hg1', h⟩ ⟨hg1, he.ge⟩ hle
    · have hle : gam ≤ g' := by
        by_contra hcon
        have := ageRatio_anti h12 h23 hg1' hg1 (not_le.mp hcon)
        linarith
      exact down.antitoneOn ⟨hg1, he.le⟩ ⟨hg1', h⟩ hle

/-- **Theorem 30, when there is one.** -/
theorem three_ages_best_exists_iff {E : ℝ} (hE : E ≤ x1) : (∃ gam, IsBestOffset S x Y E gam) ↔
    ageRatio x1 x2 x3 E < meanRatio S x Y x1 x2 x3 ∧ meanRatio S x Y x1 x2 x3 < (x3 - x2) / (x2 - x1) := by
  rw [← three_ages_exists_iff h12 h23 hE (meanRatio_pos q12 q23)]
  exact exists_congr fun g => three_ages_best_iff h12 h23 hx h1 h2 h3 q12 hE

end Three

end Surpyval

#print axioms Surpyval.three_ages_exists_iff
#print axioms Surpyval.three_ages_line
#print axioms Surpyval.three_ages_one_peak
#print axioms Surpyval.three_ages_best_iff
#print axioms Surpyval.three_ages_best_exists_iff
