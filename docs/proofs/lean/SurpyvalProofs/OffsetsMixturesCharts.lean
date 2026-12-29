import SurpyvalProofs.OffsetsMixturesFiniteThree

/-!
# The coordinates of the three charts

What the text after Theorem 8 and the corner of `docs/proofs/offsets_mixtures.rst` say of `y` and its derivatives, from which the ranges on a cell are taken. `d` is an age less the first
failure `x₁`, of either sign: a unit still running can have been seen before it.
-/

open Set Filter Topology Real MeasureTheory

namespace Surpyval.OffsetsMixturesCharts

open OffsetsMixturesFiniteThree

/-! ## The far chart -/

/-- After Lemma 3, the coordinate `q`: with `w = d + e^(-q)` and `w' = d' + e^(-q)`, `0 ≤ d < d'`, the distance `log (w' / w)` rises with `q`; its slope is `r - r' = r (d' - d) / w'`
and its second `-(r - r') (1 - r - r')`. -/
theorem distance_near {d d' q : ℝ} (hw : 0 < d + exp (-q)) (hd : d < d') :
    let r := fun d q => exp (-q) / (d + exp (-q))
    HasDerivAt (fun q => log ((d' + exp (-q)) / (d + exp (-q)))) (r d q - r d' q) q ∧ r d q - r d' q = r d q * (d' - d) / (d' + exp (-q)) ∧ 0 < r d q - r d' q ∧
      HasDerivAt (fun q => r d q - r d' q) (-((r d q - r d' q) * (1 - r d q - r d' q))) q := by
  intro r
  have hw' : 0 < d' + exp (-q) := by linarith
  have he := exp_pos (-q)
  have dw (d : ℝ) : HasDerivAt (fun q => d + exp (-q)) (-exp (-q)) q := ((hasDerivAt_neg q).exp.const_add d).congr_deriv (by ring)
  have dr {d : ℝ} (h : 0 < d + exp (-q)) : HasDerivAt (fun q => r d q) (-(r d q * (1 - r d q))) q := by
    refine (((hasDerivAt_neg q).exp).div (dw d) h.ne').congr_deriv ?_
    simp only [r]; field_simp; ring
  have e : r d q - r d' q = r d q * (d' - d) / (d' + exp (-q)) := by simp only [r]; field_simp; ring
  refine ⟨?_, e, ?_, ((dr hw).sub (dr hw')).congr_deriv (by ring)⟩
  · have := ((dw d').div (dw d) hw.ne').log (div_pos hw' hw).ne'
    refine this.congr_deriv ?_
    simp only [Pi.div_apply, r]; field_simp; ring
  · rw [e]; have : 0 < d' - d := sub_pos.mpr hd
    simp only [r]; positivity

lemma kernel_moves {a b s : ℝ} (hab : a ≤ b) (h : ∀ v ∈ Icc a b, 0 < 1 + s * v) (j : ℕ) :
    HasDerivAt (fun s => ∫ v in a..b, v ^ j / (1 + s * v) ^ (j + 1)) (∫ v in a..b, -((j + 1) * v ^ (j + 1) / (1 + s * v) ^ (j + 2))) s := by
  -- the denominators stay away from 0 near `s`
  obtain ⟨m, hm, low⟩ : ∃ m > 0, ∀ v ∈ Icc a b, m ≤ 1 + s * v := by
    obtain ⟨v₀, hv₀, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hab) (show ContinuousOn (fun v => 1 + s * v) (Icc a b) by fun_prop)
    exact ⟨_, h v₀ hv₀, fun v hv => hmin hv⟩
  set B := |a| + |b| + 1 with hB
  have B0 : 0 < B := by positivity
  have vB {v : ℝ} (hv : v ∈ Icc a b) : |v| ≤ B := by
    rw [abs_le]; constructor
    · linarith [neg_abs_le a, abs_nonneg b, hv.1]
    · linarith [le_abs_self b, abs_nonneg a, hv.2]
  set δ := m / (2 * B) with hδ
  have δ0 : 0 < δ := by positivity
  have near {s' v : ℝ} (hs : s' ∈ Metric.ball s δ) (hv : v ∈ Icc a b) : m / 2 ≤ 1 + s' * v := by
    rw [Metric.mem_ball, Real.dist_eq] at hs
    have h1 : |(s' - s) * v| ≤ δ * B := by rw [abs_mul]; exact mul_le_mul hs.le (vB hv) (abs_nonneg _) δ0.le
    have h2 : δ * B = m / 2 := by rw [hδ]; field_simp
    have h3 := (abs_le.mp h1).1
    have := low v hv
    nlinarith
  have ne {s' v : ℝ} (hs : s' ∈ Metric.ball s δ) (hv : v ∈ Icc a b) : 0 < 1 + s' * v := (half_pos hm).trans_le (near hs hv)
  have cont {s' : ℝ} (hs : s' ∈ Metric.ball s δ) (k l : ℕ) (c : ℝ) : ContinuousOn (fun v : ℝ => c * v ^ k / (1 + s' * v) ^ l) (uIcc a b) := by
    rw [uIcc_of_le hab]
    have c1 : ContinuousOn (fun v : ℝ => c * v ^ k) (Icc a b) := (continuous_const.mul (continuous_pow k)).continuousOn
    have c2 : ContinuousOn (fun v : ℝ => (1 + s' * v) ^ l) (Icc a b) := ((continuous_const.add (continuous_const.mul continuous_id)).pow l).continuousOn
    exact c1.div c2 fun v hv => pow_ne_zero _ (ne hs hv).ne'
  have ms := Metric.mem_ball_self (x := s) δ0
  have toIcc {v : ℝ} (hv : v ∈ uIoc a b) : v ∈ Icc a b := by have := uIoc_subset_uIcc hv; rwa [uIcc_of_le hab] at this
  have one (k l : ℕ) (s' : ℝ) : (fun v : ℝ => 1 * v ^ k / (1 + s' * v) ^ l) = fun v => v ^ k / (1 + s' * v) ^ l := by funext v; rw [one_mul]
  have a1 : ∀ᶠ s' in 𝓝 s, AEStronglyMeasurable (fun v => v ^ j / (1 + s' * v) ^ (j + 1)) (volume.restrict (uIoc a b)) := by
    filter_upwards [Metric.ball_mem_nhds s δ0] with s' hs
    have := (cont hs j (j + 1) 1).mono (uIoc_subset_uIcc)
    rw [one] at this
    exact this.aestronglyMeasurable measurableSet_uIoc
  have a2 : IntervalIntegrable (fun v => v ^ j / (1 + s * v) ^ (j + 1)) volume a b := by
    have := (cont ms j (j + 1) 1).intervalIntegrable (μ := volume)
    rwa [one] at this
  have a3 : AEStronglyMeasurable (fun v => -((j + 1) * v ^ (j + 1) / (1 + s * v) ^ (j + 2))) (volume.restrict (uIoc a b)) :=
    ((cont ms (j + 1) (j + 2) (j + 1)).neg.mono uIoc_subset_uIcc).aestronglyMeasurable measurableSet_uIoc
  have a4 : ∀ᵐ v ∂volume, v ∈ uIoc a b → ∀ s' ∈ Metric.ball s δ, ‖-((j + 1) * v ^ (j + 1) / (1 + s' * v) ^ (j + 2))‖ ≤ (j + 1) * B ^ (j + 1) / (m / 2) ^ (j + 2) := by
    refine Eventually.of_forall fun v hv s' hs => ?_
    have p := near hs (toIcc hv)
    have p0 := ne hs (toIcc hv)
    have j0 : (0 : ℝ) < j + 1 := by positivity
    rw [norm_neg, norm_div, norm_mul, norm_pow, norm_pow, norm_eq_abs, norm_eq_abs, norm_eq_abs, abs_of_pos p0, abs_of_pos j0]
    exact div_le_div₀ (by positivity) (mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (abs_nonneg _) (vB (toIcc hv)) _) j0.le) (pow_pos (half_pos hm) _)
      (pow_le_pow_left₀ (half_pos hm).le p _)
  have a5 : ∀ᵐ v ∂volume, v ∈ uIoc a b → ∀ s' ∈ Metric.ball s δ, HasDerivAt (fun s => v ^ j / (1 + s * v) ^ (j + 1)) (-((j + 1) * v ^ (j + 1) / (1 + s' * v) ^ (j + 2))) s' := by
    refine Eventually.of_forall fun v hv s' hs => ?_
    have p0 := (ne hs (toIcc hv)).ne'
    have hl : HasDerivAt (fun s => 1 + s * v) v s' := by simpa using ((hasDerivAt_id' s').mul_const v).const_add 1
    refine ((hasDerivAt_const s' (v ^ j)).div (hl.pow (j + 1)) (pow_ne_zero _ p0)).congr_deriv ?_
    simp only [Pi.pow_apply, Nat.add_sub_cancel]; push_cast; field_simp; ring
  exact (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (a := a) (b := b) (F := fun s v => v ^ j / (1 + s * v) ^ (j + 1))
    (F' := fun s v => -((j + 1) * v ^ (j + 1) / (1 + s * v) ^ (j + 2))) (x₀ := s) (bound := fun _ => (j + 1) * B ^ (j + 1) / (m / 2) ^ (j + 2))
    (Metric.ball_mem_nhds s δ0) a1 a2 a3 a4 intervalIntegrable_const a5).2

/-- After Lemma 3, the far coordinate: `y' - y` and its first two derivatives in `s` are the integrals from the first time to the second of `1 / (1 + s d)`, `-d / (1 + s d)²` and
`2 d² / (1 + s d)³`. -/
theorem distance_far {a b s : ℝ} (hab : a ≤ b) (h : ∀ v ∈ Icc a b, 0 < 1 + s * v) :
    (s ≠ 0 → ∫ v in a..b, 1 / (1 + s * v) = log (1 + s * b) / s - log (1 + s * a) / s) ∧ (s = 0 → ∫ v in a..b, 1 / (1 + s * v) = b - a) ∧
      HasDerivAt (fun s => ∫ v in a..b, 1 / (1 + s * v)) (∫ v in a..b, -(v / (1 + s * v) ^ 2)) s ∧
      HasDerivAt (fun s => ∫ v in a..b, -(v / (1 + s * v) ^ 2)) (∫ v in a..b, 2 * v ^ 2 / (1 + s * v) ^ 3) s := by
  refine ⟨fun hs => ?_, fun hs => by simp [hs], ?_, ?_⟩
  · have d (v : ℝ) (hv : v ∈ uIcc a b) : HasDerivAt (fun v => log (1 + s * v) / s) (1 / (1 + s * v)) v := by
      rw [uIcc_of_le hab] at hv
      have hl : HasDerivAt (fun v => 1 + s * v) s v := by simpa using ((hasDerivAt_id' v).const_mul s).const_add 1
      refine ((hl.log (h v hv).ne').div_const s).congr_deriv ?_
      field_simp
    refine intervalIntegral.integral_eq_sub_of_hasDerivAt d (ContinuousOn.intervalIntegrable ?_)
    rw [uIcc_of_le hab]
    exact continuousOn_const.div (continuous_const.add (continuous_const.mul continuous_id)).continuousOn fun v hv => (h v hv).ne'
  · have := kernel_moves hab h 0
    simpa using this
  · have := (kernel_moves hab h 1).neg
    refine (this.congr_deriv ?_).congr_of_eventuallyEq (Eventually.of_forall fun s => ?_)
    · rw [← intervalIntegral.integral_neg]
      refine intervalIntegral.integral_congr fun v _ => ?_
      simp only [neg_neg]; try norm_num
    · simp only [Pi.neg_apply, intervalIntegral.integral_neg, pow_one]; try norm_num

/-- `y`, `y'` and `y''` as integrals from 0 to `d`. -/
noncomputable def y0 (d s : ℝ) : ℝ := ∫ v in (0)..d, 1 / (1 + s * v)
noncomputable def y1 (d s : ℝ) : ℝ := ∫ v in (0)..d, -(v / (1 + s * v) ^ 2)
noncomputable def y2 (d s : ℝ) : ℝ := ∫ v in (0)..d, 2 * v ^ 2 / (1 + s * v) ^ 3

lemma between_pos {d s v : ℝ} (hs : 0 < 1 + s * d) (hv : v ∈ uIcc 0 d) : 0 < 1 + s * v := by
  rcases le_total 0 d with h | h
  · rw [uIcc_of_le h] at hv
    rcases le_total 0 s with hs0 | hs0
    · have := mul_nonneg hs0 hv.1; linarith
    · have := mul_le_mul_of_nonpos_left hv.2 hs0; linarith
  · rw [uIcc_of_ge h] at hv
    rcases le_total 0 s with hs0 | hs0
    · have := mul_le_mul_of_nonneg_left hv.1 hs0; linarith
    · have := mul_nonneg_of_nonpos_of_nonpos hs0 hv.2; linarith

/-- The far chart: wherever `1 + s d > 0`, also through `s = 0` and for a unit seen before `x₁`, `y` is `log (1 + s d) / s`, or `d` at `s = 0`; it is analytic in `s`, with the first two derivatives
`y1` and `y2`. -/
theorem far_smooth {ι : Type*} [Fintype ι] (d : ι → ℝ) (i : ι) {s : ℝ} (hs : 0 < 1 + s * d i) :
    AnalyticAt ℝ (far d i) s ∧ far d i s = y0 (d i) s ∧ (s ≠ 0 → far d i s = log (1 + s * d i) / s) ∧ far d i 0 = d i ∧
      HasDerivAt (y0 (d i)) (y1 (d i) s) s ∧ HasDerivAt (y1 (d i)) (y2 (d i) s) s := by
  have an : AnalyticAt ℝ (far d i) s := ((analyticAt_const.add (analyticAt_id.mul analyticAt_const)).log hs).dslope 0
  -- for `d` of either sign, from the integrals of the other page
  have key : (s ≠ 0 → y0 (d i) s = log (1 + s * d i) / s) ∧ (s = 0 → y0 (d i) s = d i) ∧ HasDerivAt (y0 (d i)) (y1 (d i) s) s ∧ HasDerivAt (y1 (d i)) (y2 (d i) s) s := by
    rcases le_total 0 (d i) with h | h
    · obtain ⟨a, b, c, e⟩ := distance_far (s := s) h fun v hv => between_pos hs (by rwa [uIcc_of_le h])
      exact ⟨fun h0 => by rw [y0, a h0]; simp, fun h0 => by rw [y0, b h0]; simp, c, e⟩
    · obtain ⟨a, b, c, e⟩ := distance_far (s := s) h fun v hv => between_pos hs (by rwa [uIcc_of_ge h])
      refine ⟨fun h0 => ?_, fun h0 => ?_, ?_, ?_⟩
      · rw [y0, intervalIntegral.integral_symm, a h0]; simp
      · rw [y0, intervalIntegral.integral_symm, b h0]; simp
      · have := c.neg
        rw [y1, intervalIntegral.integral_symm]
        exact this.congr_of_eventuallyEq (Eventually.of_forall fun s => intervalIntegral.integral_symm _ _)
      · have := e.neg
        rw [y2, intervalIntegral.integral_symm]
        exact this.congr_of_eventuallyEq (Eventually.of_forall fun s => intervalIntegral.integral_symm _ _)
  refine ⟨an, ?_, fun h => far_is h i, far_zero i, key.2.2.1, key.2.2.2⟩
  rcases eq_or_ne s 0 with rfl | h
  · rw [far_zero, key.2.1 rfl]
  · rw [far_is h, key.1 h]

/-- "`y`, `-y'` and `y''` are the means over `u` in `(0, 1)` of `d (1 + s d u)⁻¹`, `d² u (1 + s d u)⁻²` and `2 d³ u² (1 + s d u)⁻³`." -/
theorem far_means (d s : ℝ) : y0 d s = ∫ u in (0 : ℝ)..1, d * (1 + s * d * u)⁻¹ ∧ -y1 d s = ∫ u in (0 : ℝ)..1, d ^ 2 * u * ((1 + s * d * u) ^ 2)⁻¹ ∧
    y2 d s = ∫ u in (0 : ℝ)..1, 2 * d ^ 3 * u ^ 2 * ((1 + s * d * u) ^ 3)⁻¹ := by
  have sub (f : ℝ → ℝ) : ∫ v in (0 : ℝ)..d, f v = ∫ u in (0 : ℝ)..1, d * f (d * u) := by
    have := intervalIntegral.smul_integral_comp_mul_left (a := 0) (b := 1) f d
    rw [mul_zero, mul_one, smul_eq_mul] at this
    rw [intervalIntegral.integral_const_mul, this]
  refine ⟨?_, ?_, ?_⟩
  · rw [y0, sub]
    refine intervalIntegral.integral_congr fun u _ => ?_
    rw [one_div]; ring_nf
  · rw [y1, intervalIntegral.integral_neg, neg_neg, sub]
    refine intervalIntegral.integral_congr fun u _ => ?_
    simp only [div_eq_mul_inv]; ring_nf
  · rw [y2, sub]
    refine intervalIntegral.integral_congr fun u _ => ?_
    simp only [div_eq_mul_inv]; ring_nf

lemma kernel_cont {d s : ℝ} (hs : 0 < 1 + s * d) (c : ℝ) (j l : ℕ) : IntervalIntegrable (fun v : ℝ => c * (v ^ j / (1 + s * v) ^ l)) volume 0 d := by
  have h1 : ContinuousOn (fun v : ℝ => (1 + s * v) ^ l) (uIcc 0 d) := ((continuous_const.add (continuous_const.mul continuous_id)).pow l).continuousOn
  exact (continuousOn_const.mul ((continuous_pow j).continuousOn.div h1 fun v hv => pow_ne_zero _ (between_pos hs hv).ne')).intervalIntegrable

/-- "In the far chart `y` and its first two derivatives are monotone in `s`": `y` falls and `y''` falls; `y'` rises for a time from `x₁` on, and falls for one before it. -/
theorem far_monotone {d s t : ℝ} (hs : 0 < 1 + s * d) (ht : 0 < 1 + t * d) (hst : s ≤ t) :
    y0 d t ≤ y0 d s ∧ y2 d t ≤ y2 d s ∧ (0 ≤ d → y1 d s ≤ y1 d t) ∧ (d ≤ 0 → y1 d t ≤ y1 d s) := by
  -- a kernel `c v^j / (1 + s v)^l`, `l ≥ 1`
  have pw {v : ℝ} (hv : v ∈ uIcc 0 d) (l : ℕ) : (0 ≤ v → 1 / (1 + t * v) ^ l ≤ 1 / (1 + s * v) ^ l) ∧ (v ≤ 0 → 1 / (1 + s * v) ^ l ≤ 1 / (1 + t * v) ^ l) := by
    have a := between_pos hs hv
    have b := between_pos ht hv
    exact ⟨fun h => one_div_le_one_div_of_le (pow_pos a l) (pow_le_pow_left₀ a.le (by have := mul_le_mul_of_nonneg_right hst h; linarith) l),
      fun h => one_div_le_one_div_of_le (pow_pos b l) (pow_le_pow_left₀ b.le (by have := mul_le_mul_of_nonpos_right hst h; linarith) l)⟩
  have even {c : ℝ} (hc : 0 ≤ c) (j l : ℕ) (hj : ∀ v : ℝ, 0 ≤ v ^ j) : ∫ v in (0 : ℝ)..d, c * (v ^ j / (1 + t * v) ^ l) ≤ ∫ v in (0 : ℝ)..d, c * (v ^ j / (1 + s * v) ^ l) := by
    rcases le_total 0 d with h | h
    · refine intervalIntegral.integral_mono_on h (kernel_cont ht c j l) (kernel_cont hs c j l) fun v hv => ?_
      have := (pw (by rwa [uIcc_of_le h]) l).1 hv.1
      rw [div_eq_mul_one_div (v ^ j), div_eq_mul_one_div (v ^ j) ((1 + s * v) ^ l)]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left this (hj v)) hc
    · rw [intervalIntegral.integral_symm, intervalIntegral.integral_symm (a := d)]
      refine neg_le_neg (intervalIntegral.integral_mono_on h (kernel_cont hs c j l).symm (kernel_cont ht c j l).symm fun v hv => ?_)
      have := (pw (by rwa [uIcc_of_ge h]) l).2 hv.2
      rw [div_eq_mul_one_div (v ^ j), div_eq_mul_one_div (v ^ j) ((1 + t * v) ^ l)]
      exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left this (hj v)) hc
  have e0 (s : ℝ) : y0 d s = ∫ v in (0 : ℝ)..d, 1 * (v ^ 0 / (1 + s * v) ^ 1) := by rw [y0]; exact intervalIntegral.integral_congr fun v _ => by simp
  have e1 (s : ℝ) : y1 d s = ∫ v in (0 : ℝ)..d, (-1) * (v ^ 1 / (1 + s * v) ^ 2) := by rw [y1]; exact intervalIntegral.integral_congr fun v _ => by simp only [pow_one]; ring
  have e2 (s : ℝ) : y2 d s = ∫ v in (0 : ℝ)..d, 2 * (v ^ 2 / (1 + s * v) ^ 3) := by rw [y2]; exact intervalIntegral.integral_congr fun v _ => by ring
  refine ⟨?_, ?_, fun h => ?_, fun h => ?_⟩
  · rw [e0, e0]; exact even zero_le_one 0 1 fun v => by simp
  · rw [e2, e2]; exact even zero_le_two 2 3 fun v => sq_nonneg v
  · rw [e1, e1]
    refine intervalIntegral.integral_mono_on h (kernel_cont hs _ 1 2) (kernel_cont ht _ 1 2) fun v hv => ?_
    have := mul_le_mul_of_nonneg_left ((pw (by rwa [uIcc_of_le h]) 2).1 hv.1) hv.1
    rw [pow_one, div_eq_mul_one_div v, div_eq_mul_one_div v ((1 + t * v) ^ 2)]; linarith
  · rw [e1, e1, intervalIntegral.integral_symm, intervalIntegral.integral_symm (a := d)]
    refine neg_le_neg (intervalIntegral.integral_mono_on h (kernel_cont hs _ 1 2).symm (kernel_cont ht _ 1 2).symm fun v hv => ?_)
    have := mul_le_mul_of_nonpos_left ((pw (by rwa [uIcc_of_ge h]) 2).2 hv.2) hv.2
    rw [pow_one, div_eq_mul_one_div v, div_eq_mul_one_div v ((1 + t * v) ^ 2)]; linarith

/-! ## The near chart -/

/-- `ρ = v / (d + v)`, `v = e^(-q)`. -/
noncomputable def rho (d q : ℝ) : ℝ := exp (-q) / (d + exp (-q))

/-- The near chart: `y = log (d + e^(-q))` has the derivatives `-ρ` and `ρ (1 - ρ)`, the second at most `1 / 4`, its value at `ρ = 1/2`; `ρ` moves by `-ρ (1 - ρ)`, so for `d ≥ 0` it falls and for
`d ≤ 0` it rises. -/
theorem near_slopes {d q : ℝ} (hw : 0 < d + exp (-q)) : HasDerivAt (fun q => log (d + exp (-q))) (-rho d q) q ∧ HasDerivAt (fun q => -rho d q) (rho d q * (1 - rho d q)) q ∧
    rho d q * (1 - rho d q) ≤ 1 / 4 ∧ 0 < rho d q ∧ (0 ≤ d → rho d q ≤ 1) ∧ (d ≤ 0 → 1 ≤ rho d q) := by
  have he := exp_pos (-q)
  have dw : HasDerivAt (fun q => d + exp (-q)) (-exp (-q)) q := ((hasDerivAt_neg q).exp.const_add d).congr_deriv (by ring)
  refine ⟨(dw.log hw.ne').congr_deriv (by unfold rho; ring), ?_, by nlinarith [sq_nonneg (rho d q - 1 / 2)], div_pos he hw, fun h => ?_, fun h => ?_⟩
  · refine (((hasDerivAt_neg q).exp.div dw hw.ne').neg).congr_deriv ?_
    unfold rho; field_simp; ring
  · rw [rho, div_le_one hw]; linarith
  · rw [rho, one_le_div hw]; linarith

/-! ## The corner -/

/-- The place of a later age in the corner chart: `y = e log (d + v)`, `v = e^(-1/e)`. -/
noncomputable def yc (d e : ℝ) : ℝ := e * log (d + exp (-(1 / e)))

/-- The corner, for `e > 0` and a later age `d ≥ 0`, `w = d + v`: `y' = log w + v / (e w)` and `y'' = v (1 - v / w) / (e³ w)`, between 0 and `v / (e³ w)`. -/
theorem corner_slopes {d e : ℝ} (hd : 0 ≤ d) (he : 0 < e) :
    let v := exp (-(1 / e))
    let w := d + v
    HasDerivAt (yc d) (log w + v / (e * w)) e ∧ HasDerivAt (fun e => log (d + exp (-(1 / e))) + exp (-(1 / e)) / (e * (d + exp (-(1 / e))))) (v / (e ^ 3 * w) * (1 - v / w)) e ∧
      0 ≤ v / (e ^ 3 * w) * (1 - v / w) ∧ v / (e ^ 3 * w) * (1 - v / w) ≤ v / (e ^ 3 * w) := by
  intro v w
  have hv : 0 < v := exp_pos _
  have hw : 0 < w := by positivity
  have dv : HasDerivAt (fun e : ℝ => exp (-(1 / e))) (v / e ^ 2) e := by
    have h1 : HasDerivAt (fun e : ℝ => -(1 / e)) (1 / e ^ 2) e := (((hasDerivAt_const e (1 : ℝ)).div (hasDerivAt_id' e) he.ne').neg).congr_deriv (by ring)
    exact h1.exp.congr_deriv (by simp only [v]; ring)
  have dw : HasDerivAt (fun e : ℝ => d + exp (-(1 / e))) (v / e ^ 2) e := dv.const_add d
  have dl : HasDerivAt (fun e : ℝ => log (d + exp (-(1 / e)))) (v / e ^ 2 / w) e := dw.log hw.ne'
  have hvw : v / w ≤ 1 := by rw [div_le_one hw]; simp only [w]; linarith
  have p : 0 < v / (e ^ 3 * w) := by positivity
  refine ⟨((hasDerivAt_id' e).mul dl).congr_deriv ?_, (dl.add (dv.div ((hasDerivAt_id' e).mul dw) (mul_pos he hw).ne')).congr_deriv ?_, mul_nonneg p.le (by linarith), ?_⟩
  · simp only [v, w]; field_simp
  · change v / e ^ 2 / w + (v / e ^ 2 * (e * w) - v * (1 * w + e * (v / e ^ 2))) / (e * w) ^ 2 = _
    field_simp; ring
  · have : 0 ≤ v / w := by positivity
    nlinarith

/-- So "for a later age `y` is convex in `e`, so highest at an end, and it is at least `min 0 (e₁ log d)`". -/
theorem corner_range {d e₁ : ℝ} (hd : 0 < d) : ConvexOn ℝ (Ioi 0) (yc d) ∧ (∀ a b e, 0 < a → e ∈ Icc a b → yc d e ≤ max (yc d a) (yc d b)) ∧
    ∀ e, 0 < e → e ≤ e₁ → min 0 (e₁ * log d) ≤ yc d e := by
  have cv : ConvexOn ℝ (Ioi 0) (yc d) := by
    refine MonotoneOn.convexOn_of_deriv (convex_Ioi 0) (fun e he => (corner_slopes hd.le he).1.continuousAt.continuousWithinAt)
      (fun e he => (corner_slopes hd.le (interior_subset he)).1.differentiableAt.differentiableWithinAt) ?_
    rw [interior_Ioi]
    have m : MonotoneOn (fun e => log (d + exp (-(1 / e))) + exp (-(1 / e)) / (e * (d + exp (-(1 / e))))) (Ioi 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun e he => (corner_slopes hd.le he).2.1.continuousAt.continuousWithinAt)
        (fun e he => (corner_slopes hd.le (interior_subset he)).2.1.differentiableAt.differentiableWithinAt) fun e he => ?_
      obtain ⟨-, h1, h2, -⟩ := corner_slopes hd.le (interior_subset he : e ∈ Ioi 0)
      rw [h1.deriv]; exact h2
    exact m.congr fun e he => (corner_slopes hd.le he).1.deriv.symm
  refine ⟨cv, fun a b e ha he => ?_, fun e he he1 => ?_⟩
  · have hb : 0 < b := ha.trans_le (he.1.trans he.2)
    exact cv.le_max_of_mem_segment ha hb (by rwa [segment_eq_Icc (he.1.trans he.2)])
  · have h1 : e * log d ≤ yc d e := mul_le_mul_of_nonneg_left (log_le_log hd (by linarith [exp_pos (-(1 / e))])) he.le
    refine le_trans ?_ h1
    rcases le_total 0 (log d) with h | h
    · exact (min_le_left _ _).trans (mul_nonneg he.le h)
    · exact (min_le_right _ _).trans (mul_le_mul_of_nonpos_right he1 h)

/-- "Bounds that rise with `e` while `1 / e > 3 / (1 - v / w)`, which `1 / e ≥ 4` and `v / w ≤ 10⁻³` make sure of": the slope of `v / (e³ w)` is `v / (e⁵ w) (1 - v / w - 3 e)`, and that of
`v / (e w)` is `v / (e³ w) (1 - v / w - e)`. -/
theorem corner_bounds_rise {d e : ℝ} (hd : 0 ≤ d) (he : 0 < e) :
    let v := exp (-(1 / e))
    let w := d + v
    HasDerivAt (fun e => exp (-(1 / e)) / (e ^ 3 * (d + exp (-(1 / e))))) (v / (e ^ 5 * w) * (1 - v / w - 3 * e)) e ∧
      HasDerivAt (fun e => exp (-(1 / e)) / (e * (d + exp (-(1 / e))))) (v / (e ^ 3 * w) * (1 - v / w - e)) e ∧
      (4 ≤ 1 / e → v / w ≤ 1 / 1000 → 3 / (1 - v / w) < 1 / e ∧ 0 < 1 - v / w - 3 * e ∧ 0 < 1 - v / w - e) := by
  intro v w
  have hv : 0 < v := exp_pos _
  have hw : 0 < w := by positivity
  have dv : HasDerivAt (fun e : ℝ => exp (-(1 / e))) (v / e ^ 2) e := by
    have h1 : HasDerivAt (fun e : ℝ => -(1 / e)) (1 / e ^ 2) e := (((hasDerivAt_const e (1 : ℝ)).div (hasDerivAt_id' e) he.ne').neg).congr_deriv (by ring)
    exact h1.exp.congr_deriv (by simp only [v]; ring)
  have dw : HasDerivAt (fun e : ℝ => d + exp (-(1 / e))) (v / e ^ 2) e := dv.const_add d
  have d3 : HasDerivAt (fun e : ℝ => e ^ 3) (3 * e ^ 2) e := by simpa using hasDerivAt_pow 3 e
  refine ⟨(dv.div (d3.mul dw) (mul_pos (pow_pos he 3) hw).ne').congr_deriv ?_, (dv.div ((hasDerivAt_id' e).mul dw) (mul_pos he hw).ne').congr_deriv ?_, fun h4 hq => ?_⟩
  · change (v / e ^ 2 * (e ^ 3 * w) - v * (3 * e ^ 2 * w + e ^ 3 * (v / e ^ 2))) / (e ^ 3 * w) ^ 2 = _
    field_simp; ring
  · change (v / e ^ 2 * (e * w) - v * (1 * w + e * (v / e ^ 2))) / (e * w) ^ 2 = _
    field_simp; ring
  · have e4 : e ≤ 1 / 4 := by rw [le_div_iff₀ he] at h4; linarith
    refine ⟨?_, by linarith, by linarith⟩
    refine lt_of_lt_of_le ?_ h4
    rw [div_lt_iff₀ (by linarith)]; linarith

end Surpyval.OffsetsMixturesCharts

#print axioms Surpyval.OffsetsMixturesCharts.far_smooth
#print axioms Surpyval.OffsetsMixturesCharts.far_means
#print axioms Surpyval.OffsetsMixturesCharts.far_monotone
#print axioms Surpyval.OffsetsMixturesCharts.near_slopes
#print axioms Surpyval.OffsetsMixturesCharts.corner_slopes
#print axioms Surpyval.OffsetsMixturesCharts.corner_range
#print axioms Surpyval.OffsetsMixturesCharts.corner_bounds_rise
