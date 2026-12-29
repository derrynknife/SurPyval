import SurpyvalProofs.CopulasStudentLimit

/-!
# The Student-t and the Gaussian as one family

`docs/proofs/copulas.rst`, Theorem 9 (b). With `nu = 1 / p²` the curve of the Student law is
`exp (-(1 + p²) z² H (p² z²) / 2)` with `H t = log (1 + t) / t`, which at `p = 0` is the normal curve. So
the likelihood of a row is a continuous function of all `p` and all `r` between -1 and 1.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudentPath

open CopulasAMH (Side)
open CopulasGauss (Score inside inside_nonneg inside_le measurable_inside)
open CopulasStudent

lemma slice_two {F : ℝ → ℝ → ℝ} (h : Continuous fun q : ℝ × ℝ => F q.1 q.2) (p : ℝ) : Continuous (F p) := by
  have f : Continuous fun z : ℝ => (p, z) := by fun_prop
  exact h.comp f

lemma slice_one {F : ℝ → ℝ → ℝ} (h : Continuous fun q : ℝ × ℝ => F q.1 q.2) (z : ℝ) :
    Continuous fun p => F p z := by
  have f : Continuous fun p : ℝ => (p, z) := by fun_prop
  exact h.comp f

/-! ## The curve -/

/-- `log (1 + t) / t`, and 1 at 0. -/
noncomputable def H (t : ℝ) : ℝ := dslope Real.log 1 (1 + t)

lemma H_zero : H 0 = 1 := by
  rw [H, add_zero, dslope_same, Real.deriv_log]; norm_num

lemma mul_H (t : ℝ) : t * H t = Real.log (1 + t) := by
  rcases eq_or_ne t 0 with rfl | h
  · simp
  · have h1 : 1 + t ≠ 1 := by simpa using h
    rw [H, dslope_of_ne _ h1, slope_def_field, Real.log_one, sub_zero, add_sub_cancel_left]
    field_simp

lemma H_cont {t : ℝ} (ht : 0 ≤ t) : ContinuousAt H t := by
  have h1 : (0 : ℝ) < 1 + t := by linarith
  have : ContinuousAt (dslope Real.log 1) (1 + t) := by
    rcases eq_or_ne (1 + t) 1 with e | e
    · rw [e]; exact continuousAt_dslope_same.mpr (Real.differentiableAt_log one_ne_zero)
    · exact (continuousAt_dslope_of_ne e).mpr (Real.continuousAt_log h1.ne')
  exact ContinuousAt.comp (g := dslope Real.log 1) (f := fun t => 1 + t) this (by fun_prop)

/-- The curve at `p`. -/
noncomputable def arc (p z : ℝ) : ℝ := Real.exp (-((1 + p ^ 2) * z ^ 2 * H (p ^ 2 * z ^ 2) / 2))

lemma arc_pos (p z : ℝ) : 0 < arc p z := Real.exp_pos _

lemma arc_cont : Continuous fun q : ℝ × ℝ => arc q.1 q.2 := by
  have h : Continuous fun q : ℝ × ℝ => H (q.1 ^ 2 * q.2 ^ 2) := continuous_iff_continuousAt.mpr fun q =>
    ContinuousAt.comp (g := H) (f := fun q : ℝ × ℝ => q.1 ^ 2 * q.2 ^ 2) (H_cont (by positivity)) (by fun_prop)
  unfold arc
  fun_prop

lemma arc_eq {p : ℝ} (hp : p ≠ 0) (z : ℝ) : arc p z = CopulasStudent.curve (1 / p ^ 2) z := by
  have p2 : 0 < p ^ 2 := by positivity
  have b : 1 + z ^ 2 / (1 / p ^ 2) = 1 + p ^ 2 * z ^ 2 := by field_simp
  have pos : 0 < 1 + p ^ 2 * z ^ 2 := by positivity
  rw [CopulasStudent.curve, b, Real.rpow_def_of_pos pos, ← mul_H, arc]
  congr 1; field_simp

lemma arc_zero (z : ℝ) : arc 0 z = bell z := by
  rw [arc, bell]; simp [H_zero]; ring_nf

/-- Near any `p` one function that can be integrated is above the curves. -/
lemma arc_bound (p₀ : ℝ) : ∃ g : ℝ → ℝ, Integrable g ∧ ∀ᶠ p in 𝓝 p₀, ∀ z, arc p z ≤ g z := by
  -- `exp (-(1 + 1/s) log (1 + s z²) / 2)` with `s = p²` between two numbers
  have key : ∀ s₁ m : ℝ, 0 < s₁ → 1 < m → Integrable fun z : ℝ => (1 + s₁ * z ^ 2) ^ (-m / 2) := by
    intro s₁ m h1 hm
    have b := integrable_rpow_neg_one_add_norm_sq (E := ℝ) (μ := volume) (r := m) (by simpa using hm)
    refine (b.comp_mul_left' (Real.sqrt_pos.mpr h1).ne').congr (Eventually.of_forall fun z => ?_)
    simp only [Real.norm_eq_abs, sq_abs, mul_pow, Real.sq_sqrt h1.le]
  rcases eq_or_ne p₀ 0 with rfl | h0
  · refine ⟨fun z => (1 + 1 / 4 * z ^ 2) ^ (-4 / 2 : ℝ), key (1 / 4) 4 (by norm_num) (by norm_num), ?_⟩
    have ev : ∀ᶠ p : ℝ in 𝓝 0, p ^ 2 < 1 / 4 := by
      have : Tendsto (fun p : ℝ => p ^ 2) (𝓝 0) (𝓝 (0 ^ 2)) := (continuous_pow 2).tendsto 0
      exact this.eventually_lt_const (by norm_num)
    filter_upwards [ev] with p hp z
    have w0 : 0 ≤ z ^ 2 := sq_nonneg z
    have pos : 0 < 1 + 1 / 4 * z ^ 2 := by positivity
    rw [arc, Real.rpow_def_of_pos pos]
    refine Real.exp_le_exp.mpr ?_
    -- `z² H (s z²) = log (1 + s z²) / s` falls in `s`
    have h1 : 4 * Real.log (1 + 1 / 4 * z ^ 2) ≤ z ^ 2 * H (p ^ 2 * z ^ 2) := by
      rcases eq_or_ne p 0 with rfl | hp0
      · simp only [ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_mul, H_zero, mul_one]
        linarith [Real.log_le_sub_one_of_pos pos]
      · have p2 : 0 < p ^ 2 := by positivity
        have e : z ^ 2 * H (p ^ 2 * z ^ 2) = Real.log (1 + p ^ 2 * z ^ 2) / p ^ 2 := by
          rw [← mul_H]; field_simp
        rw [e, le_div_iff₀ p2]
        -- concavity of the logarithm between 1 and `1 + z²/4`
        have c := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr one_pos) (mem_Ioi.mpr pos)
          (show (0 : ℝ) ≤ 1 - 4 * p ^ 2 by linarith) (show 0 ≤ 4 * p ^ 2 by positivity) (by ring)
        simp only [smul_eq_mul, Real.log_one, mul_zero, zero_add, mul_one] at c
        have : 1 - 4 * p ^ 2 + 4 * p ^ 2 * (1 + 1 / 4 * z ^ 2) = 1 + p ^ 2 * z ^ 2 := by ring
        rw [this] at c; linarith
    have h2 : 0 ≤ z ^ 2 * H (p ^ 2 * z ^ 2) := by
      have := Real.log_nonneg (show 1 ≤ 1 + 1 / 4 * z ^ 2 by linarith); linarith
    nlinarith [mul_nonneg (sq_nonneg p) h2]
  · have s0 : 0 < p₀ ^ 2 := by positivity
    refine ⟨fun z => (1 + p₀ ^ 2 / 2 * z ^ 2) ^ (-(1 + 1 / (2 * p₀ ^ 2)) / 2),
      key _ _ (by positivity) (by have : 0 < 1 / (2 * p₀ ^ 2) := by positivity
                                  linarith), ?_⟩
    have lim : Tendsto (fun p : ℝ => p ^ 2) (𝓝 p₀) (𝓝 (p₀ ^ 2)) := (continuous_pow 2).tendsto p₀
    filter_upwards [lim.eventually_const_lt (show p₀ ^ 2 / 2 < p₀ ^ 2 by linarith),
      lim.eventually_lt_const (show p₀ ^ 2 < 2 * p₀ ^ 2 by linarith)] with p h1 h2 z
    have p2 : 0 < p ^ 2 := by linarith
    have w0 : 0 ≤ z ^ 2 := sq_nonneg z
    have pos : 0 < 1 + p₀ ^ 2 / 2 * z ^ 2 := by positivity
    rw [arc, Real.rpow_def_of_pos pos]
    refine Real.exp_le_exp.mpr ?_
    have p0 : p ≠ 0 := by rintro rfl; norm_num at p2
    have e : (1 + p ^ 2) * z ^ 2 * H (p ^ 2 * z ^ 2) = (1 + 1 / p ^ 2) * Real.log (1 + p ^ 2 * z ^ 2) := by
      rw [← mul_H]; generalize H _ = k; field_simp
      ring
    rw [e]
    have l1 : Real.log (1 + p₀ ^ 2 / 2 * z ^ 2) ≤ Real.log (1 + p ^ 2 * z ^ 2) :=
      Real.log_le_log pos (by nlinarith)
    have l0 : 0 ≤ Real.log (1 + p₀ ^ 2 / 2 * z ^ 2) := Real.log_nonneg (by nlinarith)
    have i : 1 / (2 * p₀ ^ 2) ≤ 1 / p ^ 2 := one_div_le_one_div_of_le p2 h2.le
    have q : 0 < 1 / (2 * p₀ ^ 2) := by positivity
    have := mul_le_mul (show 1 + 1 / (2 * p₀ ^ 2) ≤ 1 + 1 / p ^ 2 by linarith) l1 l0 (by positivity)
    linarith

lemma arc_integrable (p : ℝ) : Integrable (arc p) := by
  obtain ⟨g, hg, h⟩ := arc_bound p
  have c : Continuous (arc p) := slice_two arc_cont p
  exact hg.mono' c.aestronglyMeasurable (Eventually.of_forall fun z => by
    rw [Real.norm_of_nonneg (arc_pos p z).le]; exact h.self_of_nhds z)

lemma arc_total (p : ℝ) : 0 < ∫ z, arc p z := by
  rw [integral_pos_iff_support_of_nonneg (fun z => (arc_pos p z).le) (arc_integrable p)]
  have : Function.support (arc p) = univ := by ext z; simp [(arc_pos p z).ne']
  rw [this]; simp

lemma total_cont : Continuous fun p : ℝ => ∫ z, arc p z := continuous_iff_continuousAt.mpr fun p => by
  obtain ⟨g, hg, h⟩ := arc_bound p
  refine continuousAt_of_dominated (bound := g) (Eventually.of_forall fun p => (arc_integrable p).aestronglyMeasurable)
    (h.mono fun q hq => Eventually.of_forall fun z => ?_) hg (Eventually.of_forall fun z => ?_)
  · rw [Real.norm_of_nonneg (arc_pos q z).le]; exact hq z
  · exact (slice_one arc_cont z).continuousAt

/-! ## The law -/

/-- The density at `p`: that of the Student law with `nu = 1 / p²`, or the normal one at `p = 0`. -/
noncomputable def law (p z : ℝ) : ℝ := arc p z / ∫ z, arc p z

lemma law_pos (p z : ℝ) : 0 < law p z := div_pos (arc_pos p z) (arc_total p)

lemma law_cont : Continuous fun q : ℝ × ℝ => law q.1 q.2 :=
  arc_cont.div (total_cont.comp continuous_fst) fun q => (arc_total q.1).ne'

lemma law_integrable (p : ℝ) : Integrable (law p) := (arc_integrable p).div_const _

lemma law_eq {p : ℝ} (hp : p ≠ 0) : law p = CopulasStudent.dens (1 / p ^ 2) := by
  funext z; simp only [law, CopulasStudent.dens, arc_eq hp]

lemma law_zero (z : ℝ) : law 0 z = bell z / allArea := by simp only [law, arc_zero, allArea]

lemma law_bound (p₀ : ℝ) : ∃ g : ℝ → ℝ, Integrable g ∧ ∀ᶠ p in 𝓝 p₀, ∀ z, law p z ≤ g z := by
  obtain ⟨g, hg, h⟩ := arc_bound p₀
  have t := arc_total p₀
  refine ⟨fun z => g z / ((∫ z, arc p₀ z) / 2), hg.div_const _, ?_⟩
  filter_upwards [h, (total_cont.tendsto p₀).eventually_const_lt (show (∫ z, arc p₀ z) / 2 < _ by linarith)]
    with p h1 h2 z
  exact div_le_div₀ ((arc_pos p z).le.trans (h1 z)) (h1 z) (by linarith) h2.le

/-- The chance to be at most `z`. -/
noncomputable def cum (p z : ℝ) : ℝ := ∫ y in Iic z, law p y

lemma cum_eq {p : ℝ} (hp : p ≠ 0) (z : ℝ) : cum p z = CopulasStudent.below (1 / p ^ 2) z := by
  simp only [cum, CopulasStudent.below, law_eq hp]

lemma cum_zero (z : ℝ) : cum 0 z = area z / allArea := by
  simp only [cum, law_zero, area]; rw [integral_div]

lemma cum_cont : Continuous fun q : ℝ × ℝ => cum q.1 q.2 := continuous_iff_continuousAt.mpr fun q => by
  obtain ⟨g, hg, h⟩ := law_bound q.1
  have e : ∀ q : ℝ × ℝ, cum q.1 q.2 = ∫ y, (Iic q.2).indicator (law q.1) y := fun q =>
    (integral_indicator measurableSet_Iic).symm
  simp only [e]
  refine continuousAt_of_dominated (bound := g)
    (Eventually.of_forall fun q => ((law_integrable q.1).indicator measurableSet_Iic).aestronglyMeasurable)
    ((continuous_fst.tendsto q).eventually h |>.mono fun s hs => Eventually.of_forall fun y => ?_) hg ?_
  · have p := law_pos s.1 y
    rw [Real.norm_of_nonneg (indicator_nonneg (fun _ _ => (law_pos _ _).le) y)]
    exact (indicator_le_self' (fun _ _ => (law_pos _ _).le) y).trans (hs y)
  · have ne : ∀ᵐ y : ℝ, y ≠ q.2 := by simp [ae_iff, measure_singleton]
    filter_upwards [ne] with y hy
    have c : ContinuousAt (fun q : ℝ × ℝ => law q.1 y) q :=
      ((slice_one law_cont y).comp continuous_fst).continuousAt
    rcases lt_or_gt_of_ne hy with k | k
    · refine c.congr ?_
      filter_upwards [(continuous_snd.tendsto q).eventually_const_lt k] with s hs
      exact (indicator_of_mem (mem_Iic.mpr hs.le) _).symm
    · refine (continuousAt_const (y := (0 : ℝ))).congr ?_
      filter_upwards [(continuous_snd.tendsto q).eventually_lt_const k] with s hs
      exact (indicator_of_notMem (by simpa using hs) _).symm

lemma cum_mono (p : ℝ) : StrictMono (cum p) := by
  intro a b hab
  have e := intervalIntegral.integral_Iic_sub_Iic (μ := volume) (f := law p) (a := a) (b := b)
    (law_integrable p).integrableOn (law_integrable p).integrableOn
  have c : Continuous (law p) := slice_two law_cont p
  have := intervalIntegral.intervalIntegral_pos_of_pos (c.intervalIntegrable a b) (law_pos p) hab
  simp only [cum]; linarith

lemma cum_atBot (p : ℝ) : Tendsto (cum p) atBot (𝓝 0) := tendsto_integral_Iic_zero tendsto_id

lemma cum_atTop (p : ℝ) : Tendsto (cum p) atTop (𝓝 1) := by
  have := (aecover_Iic (μ := volume)
    (tendsto_id (α := ℝ) (x := atTop))).integral_tendsto_of_countably_generated (law_integrable p)
  have w : ∫ z, law p z = 1 := by
    simp only [law]; rw [integral_div, div_self (arc_total p).ne']
  rwa [w] at this

lemma cum_mem (p z : ℝ) : cum p z ∈ Ioo (0 : ℝ) 1 := by
  have a : 0 ≤ cum p (z - 1) := le_of_tendsto (cum_atBot p) (by
    filter_upwards [eventually_le_atBot (z - 1)] with y hy using (cum_mono p).monotone hy)
  have b : cum p (z + 1) ≤ 1 := ge_of_tendsto (cum_atTop p) (by
    filter_upwards [eventually_ge_atTop (z + 1)] with y hy using (cum_mono p).monotone hy)
  exact ⟨a.trans_lt (cum_mono p (by linarith)), (cum_mono p (by linarith)).trans_le b⟩

/-- The score of a probability. -/
noncomputable def quant (p u : ℝ) : ℝ := Function.invFun (cum p) u

lemma quant_spec (p : ℝ) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : cum p (quant p u) = u := by
  refine Function.invFun_eq ?_
  obtain ⟨a, ha⟩ := ((cum_atBot p).eventually_lt_const hu.1).exists
  obtain ⟨b, hb⟩ := ((cum_atTop p).eventually_const_lt hu.2).exists
  have hab : a ≤ b := ((cum_mono p).lt_iff_lt.mp (ha.trans hb)).le
  have c : Continuous (cum p) := slice_two cum_cont p
  obtain ⟨z, -, hz⟩ := intermediate_value_Icc hab c.continuousOn ⟨ha.le, hb.le⟩
  exact ⟨z, hz⟩

lemma quant_eq {p : ℝ} (hp : p ≠ 0) {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : quant p u = CopulasStudent.score (1 / p ^ 2) u := by
  have n : 0 < 1 / p ^ 2 := by positivity
  refine (cum_mono p).injective ?_
  rw [quant_spec p hu, cum_eq hp, score_spec n hu]

lemma quant_cont {u : ℝ} (hu : u ∈ Ioo (0 : ℝ) 1) : Continuous fun p => quant p u :=
  continuous_iff_continuousAt.mpr fun p => by
    refine Metric.tendsto_nhds.mpr fun ε hε => ?_
    set q := quant p u with hq
    have c : ∀ z, Tendsto (fun s => cum s z) (𝓝 p) (𝓝 (cum p z)) := fun z =>
      (slice_one cum_cont z).tendsto p
    have e := quant_spec p hu
    have h1 : cum p (q - ε) < u := by rw [← e]; exact cum_mono p (by linarith)
    have h2 : u < cum p (q + ε) := by nth_rewrite 1 [← e]; exact cum_mono p (by linarith)
    filter_upwards [(c _).eventually_lt_const h1, (c _).eventually_const_lt h2] with s s1 s2
    have es := quant_spec s hu
    have k1 : q - ε < quant s u := (cum_mono s).lt_iff_lt.mp (by rw [es]; exact s1)
    have k2 : quant s u < q + ε := (cum_mono s).lt_iff_lt.mp (by rw [es]; exact s2)
    rw [Real.dist_eq, abs_lt]; constructor <;> linarith

end Surpyval.CopulasStudentPath
