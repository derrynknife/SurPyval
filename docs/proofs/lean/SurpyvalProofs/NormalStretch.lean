import Mathlib

/-!
# The variance of a normal law cut to a stretch

`spread_lt`: the variance of a normal law, given that it is in a stretch, grows strictly with the
stretch. (Lemma 1 of `docs/proofs/counting_peaks.rst`, for the normal law.) The ends of a stretch are
numbers of `EReal`: a stretch can go on without an end on either side.

The way: with `P(b)` the area up to `b`, `M₁` its integral and `M₂` that of `M₁`, the slope of the
variance in the upper end `b` is a positive number times `M₁ ^ 2 - P * M₂` (`first_step`,
`second_step`, `third_step`). The lower end is the mirror image.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-- The bell curve, not scaled to the area 1. -/
noncomputable def bell (x : ℝ) : ℝ := exp (-x ^ 2 / 2)

lemma bell_pos (x : ℝ) : 0 < bell x := exp_pos _

lemma bell_neg (x : ℝ) : bell (-x) = bell x := by simp [bell]

lemma hasDeriv_bell (x : ℝ) : HasDerivAt bell (-(x * bell x)) x := by
  have h : HasDerivAt (fun x : ℝ => -x ^ 2 / 2) (-x) x := by
    refine (((hasDerivAt_pow 2 x).neg).div_const 2).congr_deriv ?_
    norm_num; ring
  exact h.exp.congr_deriv (by unfold bell; ring)

lemma continuous_bell : Continuous bell := by unfold bell; fun_prop

lemma integrable_bell : Integrable bell := by
  have h := integrable_exp_neg_mul_sq (show (0:ℝ) < 1 / 2 by norm_num)
  refine h.congr (Eventually.of_forall fun x => ?_)
  simp only [bell]; congr 1; ring

/-- The area under the bell curve up to `x`. -/
noncomputable def area (x : ℝ) : ℝ := ∫ u in Iic x, bell u

/-- The whole area. -/
noncomputable def allArea : ℝ := ∫ u, bell u

lemma area_sub (x y : ℝ) : area y - area x = ∫ u in x..y, bell u :=
  intervalIntegral.integral_Iic_sub_Iic integrable_bell.integrableOn integrable_bell.integrableOn

lemma hasDeriv_area (x : ℝ) : HasDerivAt area (bell x) x := by
  have h := intervalIntegral.integral_hasDerivAt_right (a := 0) (b := x)
    (continuous_bell.intervalIntegrable _ _)
    continuous_bell.stronglyMeasurable.stronglyMeasurableAtFilter continuous_bell.continuousAt
  have e : area = fun x => area 0 + ∫ u in (0:ℝ)..x, bell u := by
    funext x; rw [← area_sub]; ring
  rw [e]; exact h.const_add _

lemma area_strictMono : StrictMono area :=
  strictMono_of_deriv_pos fun x => by rw [(hasDeriv_area x).deriv]; exact bell_pos x

lemma area_atBot : Tendsto area atBot (𝓝 0) := tendsto_integral_Iic_zero tendsto_id

lemma area_atTop : Tendsto area atTop (𝓝 allArea) := by
  have h := (aecover_Iic (μ := volume) (tendsto_id (α := ℝ) (x := atTop))).integral_tendsto_of_countably_generated
    integrable_bell
  exact h

lemma area_neg (x : ℝ) : area (-x) = allArea - area x := by
  have h1 : area (-x) = ∫ u in Ioi x, bell u := by
    have h := integral_comp_neg_Iic (-x) bell
    simp only [bell_neg, neg_neg] at h
    exact h
  have h2 := intervalIntegral.integral_Iic_add_Ioi (μ := volume) (b := x) (f := bell)
    integrable_bell.integrableOn integrable_bell.integrableOn
  rw [h1, allArea, ← h2, area]; ring

lemma area_pos (x : ℝ) : 0 < area x := by
  have h1 : 0 ≤ area (x - 1) := le_of_tendsto area_atBot (by
    filter_upwards [eventually_le_atBot (x - 1)] with y hy using area_strictMono.monotone hy)
  exact h1.trans_lt (area_strictMono (by linarith))

/-! ## Far out -/

lemma sq_bell (l : Filter ℝ) (h : Tendsto (fun x : ℝ => x ^ 2) l atTop) :
    Tendsto (fun x => x ^ 2 * bell x) l (𝓝 0) ∧ Tendsto bell l (𝓝 0) := by
  have hy : Tendsto (fun x : ℝ => x ^ 2 / 2) l atTop := h.atTop_div_const two_pos
  constructor
  · have h1 := ((tendsto_pow_mul_exp_neg_atTop_nhds_zero 1).comp hy).const_mul 2
    rw [mul_zero] at h1
    refine h1.congr fun x => ?_
    simp only [Function.comp, pow_one, bell]
    rw [neg_div]; ring
  · refine (tendsto_exp_neg_atTop_nhds_zero.comp hy).congr fun x => ?_
    simp only [Function.comp, bell]; rw [neg_div]

lemma id_bell (l : Filter ℝ) (h : Tendsto (fun x : ℝ => x ^ 2) l atTop) :
    Tendsto (fun x => x * bell x) l (𝓝 0) := by
  obtain ⟨h1, h2⟩ := sq_bell l h
  have h3 : Tendsto (fun x => x ^ 2 * bell x + bell x) l (𝓝 0) := by simpa using h1.add h2
  refine squeeze_zero_norm (fun x => ?_) h3
  rw [norm_eq_abs, abs_mul, abs_of_pos (bell_pos x)]
  have h4 : |x| ≤ x ^ 2 + 1 := by
    rw [← sq_abs]; nlinarith [sq_nonneg (|x| - 1), abs_nonneg x]
  nlinarith [mul_le_mul_of_nonneg_right h4 (bell_pos x).le]

lemma sq_atBot : Tendsto (fun x : ℝ => x ^ 2) atBot atTop := by
  refine (tendsto_pow_atTop (α := ℝ) two_ne_zero |>.comp tendsto_neg_atBot_atTop).congr fun x => ?_
  simp

lemma sq_atTop : Tendsto (fun x : ℝ => x ^ 2) atTop atTop := tendsto_pow_atTop two_ne_zero

lemma area_le_bell {x : ℝ} (hx : x ≤ -1) : area x ≤ bell x := by
  have mono : MonotoneOn (fun x => bell x - area x) (Iic (-1)) := by
    refine monotoneOn_of_deriv_nonneg (convex_Iic _)
      (fun x _ => ((hasDeriv_bell x).sub (hasDeriv_area x)).continuousAt.continuousWithinAt)
      (fun x _ => ((hasDeriv_bell x).sub (hasDeriv_area x)).differentiableAt.differentiableWithinAt)
      fun x hx => ?_
    rw [interior_Iic] at hx
    have hx : x < -1 := hx
    have h := ((hasDeriv_bell x).sub (hasDeriv_area x)).deriv
    have h' : deriv (fun x => bell x - area x) x = -(x * bell x) - bell x := h
    rw [h']
    nlinarith [bell_pos x]
  have h0 : Tendsto (fun x => bell x - area x) atBot (𝓝 0) := by
    simpa using (sq_bell _ sq_atBot).2.sub area_atBot
  have h := le_of_tendsto h0 (by
    filter_upwards [eventually_le_atBot x] with y hy
    exact mono (show y ≤ -1 by linarith) hx hy)
  linarith

lemma sq_area : Tendsto (fun x => x ^ 2 * area x) atBot (𝓝 0) := by
  refine squeeze_zero' (Eventually.of_forall fun x => mul_nonneg (sq_nonneg x) (area_pos x).le) ?_
    (sq_bell _ sq_atBot).1
  filter_upwards [eventually_le_atBot (-1)] with x hx
  exact mul_le_mul_of_nonneg_left (area_le_bell hx) (sq_nonneg x)

lemma id_area : Tendsto (fun x => x * area x) atBot (𝓝 0) := by
  refine squeeze_zero_norm' ?_ sq_area
  filter_upwards [eventually_le_atBot (-1)] with x hx
  rw [norm_eq_abs, abs_mul, abs_of_pos (area_pos x), abs_of_nonpos (by linarith)]
  exact mul_le_mul_of_nonneg_right (by nlinarith) (area_pos x).le

/-! ## The ends of a stretch -/

/-- The area up to an end. -/
noncomputable def areaE : EReal → ℝ
  | ⊥ => 0
  | ⊤ => allArea
  | (x : ℝ) => area x

/-- The bell curve at an end. -/
noncomputable def bellE : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (x : ℝ) => bell x

/-- The end times the bell curve there. -/
noncomputable def sideE : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 0
  | (x : ℝ) => x * bell x

@[simp] lemma areaE_coe (x : ℝ) : areaE (x : EReal) = area x := rfl
@[simp] lemma bellE_coe (x : ℝ) : bellE (x : EReal) = bell x := rfl
@[simp] lemma sideE_coe (x : ℝ) : sideE (x : EReal) = x * bell x := rfl
@[simp] lemma areaE_bot : areaE ⊥ = 0 := rfl
@[simp] lemma bellE_bot : bellE ⊥ = 0 := rfl
@[simp] lemma sideE_bot : sideE ⊥ = 0 := rfl
@[simp] lemma areaE_top : areaE ⊤ = allArea := rfl
@[simp] lemma bellE_top : bellE ⊤ = 0 := rfl
@[simp] lemma sideE_top : sideE ⊤ = 0 := rfl

lemma area_lt_all (x : ℝ) : area x < allArea := by
  have h := area_pos (-x)
  rw [area_neg] at h; linarith

lemma areaE_strictMono : StrictMono areaE := by
  intro a b hab
  induction a with
  | bot =>
    induction b with
    | bot => exact absurd hab (lt_irrefl _)
    | top => exact (area_pos 0).trans (area_lt_all 0)
    | coe b => exact area_pos b
  | top => exact absurd hab not_top_lt
  | coe a =>
    induction b with
    | bot => exact absurd hab not_lt_bot
    | top => exact area_lt_all a
    | coe b => exact area_strictMono (EReal.coe_lt_coe_iff.mp hab)

lemma areaE_neg (a : EReal) : areaE (-a) = allArea - areaE a := by
  induction a with
  | bot => simp
  | top => simp
  | coe a => rw [← EReal.coe_neg, areaE_coe, areaE_coe, area_neg]

lemma bellE_neg (a : EReal) : bellE (-a) = bellE a := by
  induction a with
  | bot => simp
  | top => simp
  | coe a => rw [← EReal.coe_neg, bellE_coe, bellE_coe, bell_neg]

lemma sideE_neg (a : EReal) : sideE (-a) = -sideE a := by
  induction a with
  | bot => simp
  | top => simp
  | coe a => rw [← EReal.coe_neg, sideE_coe, sideE_coe, bell_neg]; ring

/-- The variance of the standard normal law, given that it is between `a` and `b`. -/
noncomputable def spread (a b : EReal) : ℝ :=
  1 + (sideE a - sideE b) / (areaE b - areaE a) - ((bellE a - bellE b) / (areaE b - areaE a)) ^ 2

/-- The mirror image has the same variance. -/
lemma spread_neg (a b : EReal) : spread (-b) (-a) = spread a b := by
  unfold spread
  rw [areaE_neg, areaE_neg, bellE_neg, bellE_neg, sideE_neg, sideE_neg]
  have e : allArea - areaE a - (allArea - areaE b) = areaE b - areaE a := by ring
  rw [e, show bellE b - bellE a = -(bellE a - bellE b) by ring, neg_div, neg_sq]
  ring

/-! ## The upper end moves -/

/-- The area from `a` to `x`. -/
noncomputable def zeroth (a : EReal) (x : ℝ) : ℝ := area x - areaE a

/-- Its integral from `a`. -/
noncomputable def first (a : EReal) (x : ℝ) : ℝ := x * zeroth a x + bell x - bellE a

/-- The integral of that. -/
noncomputable def second (a : EReal) (x : ℝ) : ℝ :=
  ((x ^ 2 + 1) * zeroth a x + x * bell x - 2 * x * bellE a + sideE a) / 2

lemma hasDeriv_zeroth (a : EReal) (x : ℝ) : HasDerivAt (zeroth a) (bell x) x :=
  (hasDeriv_area x).sub_const _

lemma hasDeriv_first (a : EReal) (x : ℝ) : HasDerivAt (first a) (zeroth a x) x := by
  have h := (((hasDerivAt_id x).mul (hasDeriv_zeroth a x)).add (hasDeriv_bell x)).sub_const (bellE a)
  exact h.congr_deriv (by simp only [id]; ring)

lemma hasDeriv_second (a : EReal) (x : ℝ) : HasDerivAt (second a) (first a x) x := by
  have h1 : HasDerivAt (fun x : ℝ => x ^ 2 + 1) (2 * x) x := by
    simpa using (hasDerivAt_pow 2 x).add_const (1:ℝ)
  have h2 : HasDerivAt (fun x : ℝ => 2 * x * bellE a) (2 * bellE a) x := by
    simpa using ((hasDerivAt_id x).const_mul 2).mul_const (bellE a)
  have h := ((((h1.mul (hasDeriv_zeroth a x)).add ((hasDerivAt_id x).mul (hasDeriv_bell x))).sub
    h2).add_const (sideE a)).div_const 2
  exact h.congr_deriv (by simp only [id, first]; ring)

/-- The way to the lower end, from above. -/
def toEnd : EReal → Filter ℝ
  | ⊥ => atBot
  | ⊤ => ⊥
  | (x : ℝ) => 𝓝[>] x

lemma toEnd_neBot {a : EReal} (ha : a ≠ ⊤) : (toEnd a).NeBot := by
  induction a with
  | bot => exact (inferInstance : (atBot : Filter ℝ).NeBot)
  | top => exact absurd rfl ha
  | coe a => exact (inferInstance : (𝓝[>] a).NeBot)

/-- On the way there the points are above the end and below any point that is above it. -/
lemma toEnd_mem {a : EReal} {x : ℝ} (hx : a < x) : ∀ᶠ y : ℝ in toEnd a, a < (y : EReal) ∧ y < x := by
  induction a with
  | bot => filter_upwards [eventually_lt_atBot x] with y hy using ⟨EReal.bot_lt_coe y, hy⟩
  | top => exact absurd hx not_top_lt
  | coe a =>
    have hax : a < x := EReal.coe_lt_coe_iff.mp hx
    filter_upwards [Ioo_mem_nhdsGT hax] with y hy using ⟨EReal.coe_lt_coe_iff.mpr hy.1, hy.2⟩

lemma ends_zero {a : EReal} (ha : a ≠ ⊤) : Tendsto (zeroth a) (toEnd a) (𝓝 0) ∧
    Tendsto (first a) (toEnd a) (𝓝 0) ∧ Tendsto (second a) (toEnd a) (𝓝 0) := by
  induction a with
  | bot =>
    show Tendsto (zeroth ⊥) atBot (𝓝 0) ∧ Tendsto (first ⊥) atBot (𝓝 0) ∧
      Tendsto (second ⊥) atBot (𝓝 0)
    refine ⟨area_atBot.congr fun x => by simp [zeroth], ?_, ?_⟩
    · have h := id_area.add (sq_bell _ sq_atBot).2
      rw [add_zero] at h
      exact h.congr fun x => by simp [first, zeroth]
    · have h := ((sq_area.add area_atBot).add (id_bell _ sq_atBot)).div_const 2
      simp only [add_zero, zero_div] at h
      refine h.congr fun x => ?_
      simp only [second, zeroth, areaE_bot, bellE_bot, sideE_bot]; ring
  | top => exact absurd rfl ha
  | coe a =>
    have c0 := (hasDeriv_zeroth (a : EReal) a).continuousAt.tendsto
    have c1 := (hasDeriv_first (a : EReal) a).continuousAt.tendsto
    have c2 := (hasDeriv_second (a : EReal) a).continuousAt.tendsto
    have e0 : zeroth (a : EReal) a = 0 := by simp [zeroth]
    have e1 : first (a : EReal) a = 0 := by simp [first, zeroth]
    have e2 : second (a : EReal) a = 0 := by simp [second, zeroth]; ring
    rw [e0] at c0; rw [e1] at c1; rw [e2] at c2
    exact ⟨c0.mono_left nhdsWithin_le_nhds, c1.mono_left nhdsWithin_le_nhds,
      c2.mono_left nhdsWithin_le_nhds⟩

/-- A function that rises from 0 at the lower end is above 0. -/
lemma pos_of_rises {a : EReal} {b : ℝ} (hab : a < b) {h h' : ℝ → ℝ} (h0 : Tendsto h (toEnd a) (𝓝 0))
    (hd : ∀ x, HasDerivAt h (h' x) x) (hpos : ∀ x : ℝ, a < x → x < b → 0 < h' x) : 0 < h b := by
  have ha : a ≠ ⊤ := ne_top_of_lt hab
  have := toEnd_neBot ha
  have mono : StrictMonoOn h {x : ℝ | a < x ∧ x ≤ b} := by
    have hconv : Convex ℝ {x : ℝ | a < x ∧ x ≤ b} := by
      refine Set.OrdConnected.convex ⟨fun x hx y hy z hz => ⟨?_, hz.2.trans hy.2⟩⟩
      exact lt_of_lt_of_le hx.1 (EReal.coe_le_coe_iff.mpr hz.1)
    refine strictMonoOn_of_deriv_pos hconv
      (fun x _ => (hd x).continuousAt.continuousWithinAt) fun x hx => ?_
    rw [(hd x).deriv]
    have h1 := interior_subset hx
    refine hpos x h1.1 (lt_of_le_of_ne h1.2 ?_)
    rintro rfl
    obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp isOpen_interior x hx
    have h2 : x + ε / 2 ∈ interior {y : ℝ | a < y ∧ y ≤ x} := hball (by
      rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
    have h3 := (interior_subset h2).2
    linarith
  obtain ⟨x, hax, hxb⟩ := (toEnd_mem hab).exists
  have h1 : 0 ≤ h x := by
    refine le_of_tendsto h0 ?_
    filter_upwards [toEnd_mem hax] with y hy
    exact (mono ⟨hy.1, (hy.2.trans hxb).le⟩ ⟨hax, hxb.le⟩ hy.2).le
  exact h1.trans_lt (mono ⟨hax, hxb.le⟩ ⟨hab, le_rfl⟩ hxb)

variable {a : EReal} {b : ℝ}

lemma zeroth_pos (hab : a < b) : 0 < zeroth a b :=
  sub_pos.mpr (areaE_strictMono hab)

lemma first_pos (hab : a < b) : 0 < first a b :=
  pos_of_rises hab (ends_zero (ne_top_of_lt hab)).2.1 (hasDeriv_first a) fun _ hx _ => zeroth_pos hx

lemma second_pos (hab : a < b) : 0 < second a b :=
  pos_of_rises hab (ends_zero (ne_top_of_lt hab)).2.2 (hasDeriv_second a) fun _ hx _ => first_pos hx

/-- The bell curve over the area falls. -/
lemma first_step {x y : ℝ} (hx : a < x) (hxy : x < y) : bell y * zeroth a x < bell x * zeroth a y := by
  have hy : a < y := hx.trans (EReal.coe_lt_coe_iff.mpr hxy)
  have anti : StrictAntiOn (fun t => bell t / zeroth a t) (Icc x y) := by
    have hp : ∀ t ∈ Icc x y, 0 < zeroth a t := fun t ht =>
      zeroth_pos (hx.trans_le (EReal.coe_le_coe_iff.mpr ht.1))
    have hd : ∀ t ∈ Icc x y, HasDerivAt (fun t => bell t / zeroth a t)
        ((-(t * bell t) * zeroth a t - bell t * bell t) / zeroth a t ^ 2) t := fun t ht =>
      (hasDeriv_bell t).div (hasDeriv_zeroth a t) (hp t ht).ne'
    refine strictAntiOn_of_deriv_neg (convex_Icc x y)
      (fun t ht => (hd t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(hd t ht).deriv]
    refine div_neg_of_neg_of_pos ?_ (pow_pos (hp t ht) 2)
    -- `t * zeroth + bell` is `first + bell a`
    have h1 := first_pos (hx.trans_le (EReal.coe_le_coe_iff.mpr ht.1))
    have h2 : 0 ≤ bellE a := by
      induction a with
      | bot => exact le_rfl
      | top => exact le_rfl
      | coe a => exact (bell_pos a).le
    unfold first at h1
    nlinarith [bell_pos t]
  have h := anti ⟨le_rfl, hxy.le⟩ ⟨hxy.le, le_rfl⟩ hxy
  rwa [div_lt_div_iff₀ (zeroth_pos hy) (zeroth_pos hx)] at h

/-- The area over its integral falls. -/
lemma second_step {x y : ℝ} (hx : a < x) (hxy : x < y) :
    zeroth a y * first a x < zeroth a x * first a y := by
  have hy : a < y := hx.trans (EReal.coe_lt_coe_iff.mpr hxy)
  have low : ∀ t : ℝ, a < t → bell t * first a t < zeroth a t * zeroth a t := by
    intro t ht
    have ha := ends_zero (ne_top_of_lt ht)
    have h0 : Tendsto (fun s => zeroth a s * zeroth a t - bell t * first a s) (toEnd a) (𝓝 0) := by
      simpa using (ha.1.mul_const (zeroth a t)).sub (ha.2.1.const_mul (bell t))
    have h := pos_of_rises ht h0
      (fun s => ((hasDeriv_zeroth a s).mul_const _).sub ((hasDeriv_first a s).const_mul _))
      fun s hs hst => sub_pos.mpr (first_step hs hst)
    linarith
  have anti : StrictAntiOn (fun t => zeroth a t / first a t) (Icc x y) := by
    have hp : ∀ t ∈ Icc x y, a < (t : EReal) := fun t ht =>
      hx.trans_le (EReal.coe_le_coe_iff.mpr ht.1)
    have hd : ∀ t ∈ Icc x y, HasDerivAt (fun t => zeroth a t / first a t)
        ((bell t * first a t - zeroth a t * zeroth a t) / first a t ^ 2) t := fun t ht =>
      (hasDeriv_zeroth a t).div (hasDeriv_first a t) (first_pos (hp t ht)).ne'
    refine strictAntiOn_of_deriv_neg (convex_Icc x y)
      (fun t ht => (hd t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(hd t ht).deriv]
    exact div_neg_of_neg_of_pos (by linarith [low t (hp t ht)]) (pow_pos (first_pos (hp t ht)) 2)
  have h := anti ⟨le_rfl, hxy.le⟩ ⟨hxy.le, le_rfl⟩ hxy
  rwa [div_lt_div_iff₀ (first_pos hy) (first_pos hx)] at h

/-- The mean of the square of the way to `b` is below twice the square of its mean. -/
lemma third_step (hab : a < b) : zeroth a b * second a b < first a b ^ 2 := by
  have ha := ends_zero (ne_top_of_lt hab)
  have h0 : Tendsto (fun s => first a s * first a b - zeroth a b * second a s) (toEnd a) (𝓝 0) := by
    simpa using (ha.2.1.mul_const (first a b)).sub (ha.2.2.const_mul (zeroth a b))
  have h := pos_of_rises hab h0
    (fun s => ((hasDeriv_first a s).mul_const _).sub ((hasDeriv_second a s).const_mul _))
    fun s hs hsb => sub_pos.mpr (second_step hs hsb)
  nlinarith

/-- The variance, by the two integrals. -/
lemma spread_eq (hab : a < b) :
    spread a b = 2 * second a b / zeroth a b - (first a b / zeroth a b) ^ 2 := by
  have hp := (zeroth_pos hab).ne'
  have e : areaE (b : EReal) - areaE a = zeroth a b := rfl
  unfold spread
  rw [e, sideE_coe, bellE_coe]
  unfold second first
  field_simp
  ring

/-- It is above 0. -/
lemma spread_pos_coe (hab : a < b) : 0 < spread a b := by
  have hp := zeroth_pos hab
  have ha := ends_zero (ne_top_of_lt hab)
  have h0 : Tendsto (fun s => 2 * (second a s * zeroth a s) - first a s * first a s) (toEnd a)
      (𝓝 0) := by
    simpa using ((ha.2.2.mul ha.1).const_mul 2).sub (ha.2.1.mul ha.2.1)
  have h := pos_of_rises hab h0
    (fun s => (((hasDeriv_second a s).mul (hasDeriv_zeroth a s)).const_mul 2).sub
      ((hasDeriv_first a s).mul (hasDeriv_first a s)))
    fun s hs _ => by
      have := mul_pos (second_pos hs) (bell_pos s)
      nlinarith
  rw [spread_eq hab, div_pow, div_sub_div _ _ hp.ne' (by positivity)]
  refine div_pos ?_ (by positivity)
  nlinarith

/-- It grows with the upper end. -/
lemma spread_lt_coe {x y : ℝ} (hx : a < x) (hxy : x < y) : spread a x < spread a y := by
  have hp : ∀ t ∈ Icc x y, a < (t : EReal) := fun t ht => hx.trans_le (EReal.coe_le_coe_iff.mpr ht.1)
  have mono : StrictMonoOn
      (fun t => 2 * second a t / zeroth a t - (first a t / zeroth a t) ^ 2) (Icc x y) := by
    have hd : ∀ t ∈ Icc x y, HasDerivAt
        (fun t => 2 * second a t / zeroth a t - (first a t / zeroth a t) ^ 2)
        (2 * bell t / zeroth a t ^ 3 * (first a t ^ 2 - zeroth a t * second a t)) t := by
      intro t ht
      have h0 := (zeroth_pos (hp t ht)).ne'
      have h1 := ((hasDeriv_second a t).const_mul 2).div (hasDeriv_zeroth a t) h0
      have h2 := ((hasDeriv_first a t).div (hasDeriv_zeroth a t) h0).pow 2
      refine (h1.sub h2).congr_deriv ?_
      simp only [Nat.cast_ofNat, Nat.add_one_sub_one, pow_one, Pi.div_apply]
      field_simp
      ring
    refine strictMonoOn_of_deriv_pos (convex_Icc x y)
      (fun t ht => (hd t ht).continuousAt.continuousWithinAt) fun t ht => ?_
    have ht := interior_subset ht
    rw [(hd t ht).deriv]
    have h0 := zeroth_pos (hp t ht)
    have h1 := bell_pos t
    exact mul_pos (by positivity) (sub_pos.mpr (third_step (hp t ht)))
  have h := mono ⟨le_rfl, hxy.le⟩ ⟨hxy.le, le_rfl⟩ hxy
  simp only at h
  rwa [← spread_eq hx, ← spread_eq (hx.trans (EReal.coe_lt_coe_iff.mpr hxy))] at h

/-- Also to a stretch without an end. -/
lemma spread_lt_upper {b b' : EReal} (hab : a < b) (hbb : b < b') : spread a b < spread a b' := by
  induction b with
  | bot => exact absurd hab not_lt_bot
  | top => exact absurd hbb not_top_lt
  | coe b =>
    induction b' with
    | bot => exact absurd hbb not_lt_bot
    | coe b' => exact spread_lt_coe hab (EReal.coe_lt_coe_iff.mp hbb)
    | top =>
      have hlim : Tendsto (fun x : ℝ => spread a x) atTop (𝓝 (spread a ⊤)) := by
        have h0 : allArea - areaE a ≠ 0 := by
          have : areaE a < areaE ⊤ := areaE_strictMono (hab.trans hbb)
          rw [areaE_top] at this; linarith
        have h1 := area_atTop.sub_const (areaE a)
        have h2 := (tendsto_const_nhds (x := sideE a)).sub (id_bell _ sq_atTop)
        have h3 := (tendsto_const_nhds (x := bellE a)).sub (sq_bell _ sq_atTop).2
        exact ((tendsto_const_nhds (x := (1:ℝ))).add (h2.div h1 h0)).sub ((h3.div h1 h0).pow 2)
      have h1 := spread_lt_coe hab (show b < b + 1 by linarith)
      refine h1.trans_le (ge_of_tendsto hlim ?_)
      filter_upwards [eventually_gt_atTop (b + 1)] with x hx
      exact (spread_lt_coe (hab.trans (EReal.coe_lt_coe_iff.mpr (by linarith))) hx).le

/-- By the mirror image it grows as the lower end goes down. -/
lemma spread_lt_lower {a a' b : EReal} (haa : a' < a) (hab : a < b) : spread a b < spread a' b := by
  have h := spread_lt_upper (a := -b) (b := -a) (b' := -a') (EReal.neg_lt_neg_iff.mpr hab)
    (EReal.neg_lt_neg_iff.mpr haa)
  rwa [spread_neg, spread_neg] at h

/-- **The variance grows with the stretch.** -/
theorem spread_lt {l a b r : EReal} (hla : l ≤ a) (hab : a < b) (hbr : b ≤ r) (h : l < a ∨ b < r) :
    spread a b < spread l r := by
  rcases h with h | h
  · have h1 := spread_lt_lower h hab
    rcases hbr.eq_or_lt with rfl | h2
    · exact h1
    · exact h1.trans (spread_lt_upper (h.trans hab) h2)
  · have h1 := spread_lt_upper hab h
    rcases hla.eq_or_lt with rfl | h2
    · exact h1
    · exact h1.trans (spread_lt_lower h2 (hab.trans h))

/-- It is above 0. -/
theorem spread_pos {l r : EReal} (h : l < r) : 0 < spread l r := by
  obtain ⟨x, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp h
  exact (spread_pos_coe h1).trans (spread_lt_upper h1 h2)

end Surpyval

#print axioms Surpyval.spread_lt
#print axioms Surpyval.spread_pos
