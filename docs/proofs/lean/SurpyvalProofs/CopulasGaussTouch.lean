import SurpyvalProofs.CopulasGauss

/-!
# The Gaussian copula: ranges that touch, the two series exchanged, and a series turned

`docs/proofs/copulas.rst`, Lemma 4, the row seen in no series whose ranges share one score only. Its
likelihood over `√(1 - r²)` tends to `e^(-w²/2) / (2 π)`.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasGauss

/-! ## The integral of the tail -/

lemma tail_antideriv (y : ℝ) : HasDerivAt (fun y => y * tailN y - bell y) (tailN y) y := by
  refine (((hasDerivAt_id y).fun_mul (hasDeriv_tailN y)).fun_sub (hasDeriv_bell y)).congr_deriv ?_
  simp only [id]; ring

lemma tail_far : Tendsto (fun y => y * tailN y - bell y) atTop (𝓝 0) := by
  have h1 : Tendsto (fun y : ℝ => -(-y * area (-y))) atTop (𝓝 0) := by
    have := (id_area.comp tendsto_neg_atTop_atBot).neg
    rwa [neg_zero] at this
  have h2 := (sq_bell atTop sq_atTop).2
  have := h1.sub h2
  rw [sub_zero] at this
  refine this.congr fun y => ?_
  rw [area_neg, tailN]; ring

lemma tail_integrable : IntegrableOn tailN (Ioi 0) :=
  integrableOn_Ioi_deriv_of_nonneg (tail_antideriv 0).continuousAt.continuousWithinAt
    (fun y _ => tail_antideriv y) (fun y _ => (tailN_pos y).le) tail_far

lemma tail_integral : ∫ y in Ioi 0, tailN y = 1 := by
  rw [integral_Ioi_of_hasDerivAt_of_tendsto (tail_antideriv 0).continuousAt.continuousWithinAt
    (fun y _ => tail_antideriv y) tail_integrable tail_far]
  simp [bell]

/-! ## Ranges that touch -/

/-- Seen from the shared score `w`, `s y` below it. -/
noncomputable def beside (r : ℝ) (a : EReal) (w : ℝ) (d : EReal) (y : ℝ) : ℝ :=
  inside a w (w - spread r * y) * bell (w - spread r * y) * cond r (w - spread r * y) w d

/-- **Lemma 4** of copulas.rst: no series is seen, one range ends at `w` and the other starts
there. The likelihood over `√(1 - r²)` tends to `e^(-w²/2) / (2 π)`. -/
theorem gauss_touch {a d : EReal} {w : ℝ} (ha : a < w) (hd : (w : EReal) < d) :
    Tendsto (fun r => like r (.range a w) (.range w d) / spread r) (𝓝[<] 1)
      (𝓝 (Real.exp (-w ^ 2 / 2) / (2 * Real.pi))) := by
  have pA := allArea_pos
  -- the change of variables
  have change : ∀ᶠ r in 𝓝[<] (1 : ℝ), (∫ y, beside r a w d y) / allArea
      = like r (.range a w) (.range w d) / spread r := by
    filter_upwards [near_one'] with r hr
    have s := spread_pos hr
    have e := Measure.integral_comp_mul_left
      (fun z => inside a w (w - z) * bell (w - z) * cond r (w - z) w d) (spread r)
    have e' := integral_sub_left_eq_self
      (fun x => inside a w x * bell x * cond r x w d) volume w
    simp only [beside, like]
    rw [e, e', abs_of_pos (inv_pos.mpr s), smul_eq_mul]
    field_simp
  -- a bound that does not depend on `r`
  have bound : ∀ᶠ r in 𝓝[<] (1 : ℝ), ∀ y, ‖beside r a w d y‖
      ≤ (Ioi (0 : ℝ)).indicator (fun y => tailN (y / 2 - 1) / allArea) y := by
    have g := gap_to_zero.const_mul w
    rw [mul_zero] at g
    filter_upwards [near_one, g.eventually_const_le (show (-1 : ℝ) < 0 by norm_num)] with r hr h1 y
    have hr' : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
    have s := spread_pos hr'
    have c0 := (cond_nonneg (x := w - spread r * y) hr' hd).le
    have b0 := (bell_pos (w - spread r * y)).le
    rw [beside, Real.norm_of_nonneg (mul_nonneg (mul_nonneg (inside_nonneg _ _ _) b0) c0)]
    by_cases hy : 0 < y
    · rw [indicator_of_mem (mem_Ioi.mpr hy)]
      have z : y / 2 - 1 ≤ (w - r * (w - spread r * y)) / spread r := by
        have : (w - r * (w - spread r * y)) / spread r = w * ((1 - r) / spread r) + r * y := by
          field_simp; ring
        rw [this]; nlinarith [hr.1]
      have t : cond r (w - spread r * y) w d ≤ tailN (y / 2 - 1) / allArea := by
        refine (cond_le_above _ d).trans (div_le_div_of_nonneg_right ?_ pA.le)
        simp only [std_coe, areaE_coe, tailN]
        linarith [area_mono z]
      have b1 : bell (w - spread r * y) ≤ 1 := by
        rw [bell, ← Real.exp_zero]
        exact Real.exp_le_exp.mpr (by nlinarith [sq_nonneg (w - spread r * y)])
      calc _ ≤ 1 * 1 * (tailN (y / 2 - 1) / allArea) :=
            mul_le_mul (mul_le_mul (inside_le _ _ _) b1 b0 zero_le_one) t c0 (by norm_num)
        _ = _ := by ring
    · rw [indicator_of_notMem (by simpa using hy)]
      have : inside a w (w - spread r * y) = 0 := by
        unfold inside
        refine ite_eq_right fun h => ?_
        have := EReal.coe_lt_coe_iff.mp h.2
        nlinarith
      rw [this, zero_mul, zero_mul]
  have int : Integrable ((Ioi (0 : ℝ)).indicator fun y => tailN (y / 2 - 1) / allArea) := by
    rw [integrable_indicator_iff measurableSet_Ioi]
    refine Integrable.div_const ?_ _
    -- `2 F (y/2 - 1)` with `F` the antiderivative of the tail
    have der : ∀ y : ℝ, HasDerivAt (fun y => 2 * ((y / 2 - 1) * tailN (y / 2 - 1)
        - bell (y / 2 - 1))) (tailN (y / 2 - 1)) y := by
      intro y
      have i : HasDerivAt (fun y : ℝ => y / 2 - 1) (1 / 2) y :=
        ((hasDerivAt_id y).div_const 2).sub_const 1
      refine (((tail_antideriv (y / 2 - 1)).comp y i).const_mul 2).congr_deriv ?_
      ring
    have lim : Tendsto (fun y : ℝ => 2 * ((y / 2 - 1) * tailN (y / 2 - 1) - bell (y / 2 - 1)))
        atTop (𝓝 (2 * 0)) :=
      (tail_far.comp (tendsto_atTop_add_const_right _ _
        (tendsto_id.atTop_div_const two_pos))).const_mul 2
    exact integrableOn_Ioi_deriv_of_nonneg (der 0).continuousAt.continuousWithinAt
      (fun y _ => der y) (fun y _ => (tailN_pos _).le) lim
  have meas : ∀ᶠ r in 𝓝[<] (1 : ℝ), AEStronglyMeasurable (beside r a w d) volume := by
    filter_upwards [near_one'] with r hr
    have i : Measurable fun y : ℝ => w - spread r * y := by fun_prop
    exact ((((measurable_inside a w).comp i).mul (continuous_bell.measurable.comp i)).mul
      ((continuous_cond hr w d).measurable.comp i)).aestronglyMeasurable
  have lim : Tendsto (fun r => ∫ y, beside r a w d y) (𝓝[<] 1)
      (𝓝 (∫ y, (Ioi (0 : ℝ)).indicator (fun y => bell w * (tailN y / allArea)) y)) := by
    refine tendsto_integral_filter_of_dominated_convergence _ meas
      (bound.mono fun r h => Eventually.of_forall h) int ?_
    filter_upwards [compl_mem_ae_iff.mpr (measure_singleton (0 : ℝ))] with y hy0
    have s0 := spread_to_zero.mono_right nhdsWithin_le_nhds
    have xs : Tendsto (fun r => w - spread r * y) (𝓝[<] 1) (𝓝 w) := by
      simpa using (s0.mul_const y).const_sub w
    by_cases hy : 0 < y
    · rw [indicator_of_mem (mem_Ioi.mpr hy)]
      have in1 : ∀ᶠ r in 𝓝[<] (1 : ℝ), inside a w (w - spread r * y) = 1 := by
        have h1 : ∀ᶠ r in 𝓝[<] (1 : ℝ), a < ((w - spread r * y : ℝ) : EReal) :=
          ((continuous_coe_real_ereal.tendsto w).comp xs).eventually_const_lt ha
        filter_upwards [h1, near_one'] with r h2 hr
        unfold inside
        exact ite_eq_left ⟨h2, EReal.coe_lt_coe_iff.mpr (by nlinarith [spread_pos hr])⟩
      have b1 := (continuous_bell.tendsto w).comp xs
      have low : Tendsto (fun r => areaE (std (r * (w - spread r * y)) (spread r) w)) (𝓝[<] 1)
          (𝓝 (area y)) := by
        have g := (gap_to_zero.const_mul w).add (to_one.mul_const y)
        rw [mul_zero, zero_add, one_mul] at g
        refine (((hasDeriv_area y).continuousAt.tendsto).comp g).congr' ?_
        filter_upwards [near_one'] with r hr
        have := (spread_pos hr).ne'
        simp only [Function.comp, std_coe, areaE_coe]
        congr 1; field_simp; ring
      have high : Tendsto (fun r => areaE (std (r * (w - spread r * y)) (spread r) d)) (𝓝[<] 1)
          (𝓝 allArea) := by
        induction d with
        | bot => exact absurd hd not_lt_bot
        | top => exact tendsto_const_nhds
        | coe d =>
          have hd : w < d := EReal.coe_lt_coe_iff.mp hd
          have n : Tendsto (fun r : ℝ => d - r * (w - spread r * y)) (𝓝[<] 1) (𝓝 (d - w)) := by
            simpa using (to_one.mul xs).const_sub d
          have := n.pos_mul_atTop (sub_pos.mpr hd) (tendsto_inv_nhdsGT_zero.comp spread_to_zero)
          exact area_atTop.comp (this.congr fun r => (div_eq_mul_inv _ _).symm)
      have c1 := (high.sub low).div_const allArea
      have := b1.mul c1
      refine this.congr' ?_
      filter_upwards [in1] with r h
      simp only [beside, h, one_mul, cond, normalChance, Function.comp]
    · rw [indicator_of_notMem (by simpa using hy)]
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [near_one'] with r hr
      have : inside a w (w - spread r * y) = 0 := by
        unfold inside
        refine ite_eq_right fun h => ?_
        have := EReal.coe_lt_coe_iff.mp h.2
        nlinarith [spread_pos hr]
      rw [beside, this, zero_mul, zero_mul]
  have value : (∫ y, (Ioi (0 : ℝ)).indicator (fun y => bell w * (tailN y / allArea)) y) / allArea
      = Real.exp (-w ^ 2 / 2) / (2 * Real.pi) := by
    rw [integral_indicator measurableSet_Ioi, integral_const_mul, integral_div, tail_integral, bell]
    have sq : allArea * allArea = 2 * Real.pi := by
      rw [allArea_eq]; exact Real.mul_self_sqrt (by positivity)
    rw [← sq]
    have := pA.ne'
    field_simp
  rw [← value]
  exact (lim.div_const allArea).congr' change

/-! ## The two series exchanged -/

/-- The density of the pair of scores. -/
noncomputable def pair (r x y : ℝ) : ℝ := bell x * bell ((y - r * x) / spread r) / spread r

lemma pair_symm {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x y : ℝ) : pair r x y = pair r y x := by
  have s := (spread_pos hr).ne'
  have e := spread_sq hr
  simp only [pair, bell, ← Real.exp_add]
  congr 2
  rw [div_pow, div_pow, e]
  have := (one_sub_pos hr).ne'
  field_simp
  ring

/-- A stretch of the normal curve. -/
lemma stretch_integral (c d : EReal) (hcd : c ≤ d) :
    ∫ z, inside c d z * bell z = areaE d - areaE c := by
  have base : ∀ e : EReal, ∫ z, inside ⊥ e z * bell z = areaE e := by
    intro e
    induction e with
    | bot => simp [inside]
    | top => simp [inside, EReal.bot_lt_coe, EReal.coe_lt_top, allArea]
    | coe e =>
      rw [areaE_coe, area, integral_Iic_eq_integral_Iio, ← integral_indicator measurableSet_Iio]
      congr 1; funext z
      simp only [inside, EReal.bot_lt_coe, true_and, EReal.coe_lt_coe_iff, indicator, mem_Iio]
      split_ifs <;> simp
  have int : ∀ e : EReal, Integrable fun z => inside ⊥ e z * bell z := fun e => by
    refine integrable_bell.mono' ((measurable_inside ⊥ e).mul
      continuous_bell.measurable).aestronglyMeasurable (Eventually.of_forall fun z => ?_)
    have p := (bell_pos z).le
    rw [Real.norm_of_nonneg (mul_nonneg (inside_nonneg _ _ _) p)]
    exact mul_le_of_le_one_left p (inside_le _ _ _)
  rw [← base d, ← base c, ← integral_sub (int d) (int c)]
  refine integral_congr_ae ?_
  have ne : ∀ᵐ z : ℝ, (z : EReal) ≠ c := by
    induction c with
    | bot => exact Eventually.of_forall fun x => EReal.coe_ne_bot x
    | top => exact Eventually.of_forall fun x => EReal.coe_ne_top x
    | coe e =>
      filter_upwards [compl_mem_ae_iff.mpr (measure_singleton e)] with x hx h
      exact hx (EReal.coe_eq_coe_iff.mp h)
  filter_upwards [ne] with z hz
  simp only [inside, EReal.bot_lt_coe, true_and]
  rcases lt_or_gt_of_ne hz with h | h
  · have h1 : ¬c < z := not_lt.mpr h.le
    have h2 : (z : EReal) < d := h.trans_le hcd
    simp [h, h1, h2]
  · have h1 : ¬(z : EReal) < c := not_lt.mpr h.le
    simp [h, h1]

/-- Given `x`, the chance of a range is the integral of the pair's density over it. -/
lemma cond_integral {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) (c d : EReal) (hcd : c < d) :
    bell x * cond r x c d = (∫ y, inside c d y * pair r x y) / allArea := by
  have s := spread_pos hr
  have e1 := Measure.integral_comp_mul_left
    (fun z => inside c d (z + r * x) * bell (z / spread r)) (spread r)
  have e2 := integral_sub_right_eq_self (μ := volume)
    (fun z => inside c d (z + r * x) * bell (z / spread r)) (r * x)
  have e3 : ∀ z : ℝ, inside c d (spread r * z + r * x)
      = inside (std (r * x) (spread r) c) (std (r * x) (spread r) d) z := by
    intro z
    have k : ((z : ℝ) : EReal) = std (r * x) (spread r) ((spread r * z + r * x : ℝ) : EReal) := by
      rw [std_coe, add_sub_cancel_right, mul_div_cancel_left₀ _ s.ne']
    simp only [inside, k, (std_strictMono s).lt_iff_lt]
  have e4 : ∫ y, inside c d y * pair r x y
      = bell x / spread r * ∫ z, inside c d (z + r * x) * bell (z / spread r) := by
    rw [← e2, ← integral_const_mul]
    congr 1; funext y
    simp only [pair, sub_add_cancel]; ring
  have e5 : ∫ z, inside c d (z + r * x) * bell (z / spread r)
      = spread r * (areaE (std (r * x) (spread r) d) - areaE (std (r * x) (spread r) c)) := by
    rw [← stretch_integral _ _ ((std_strictMono s) hcd).le]
    rw [abs_of_pos (inv_pos.mpr s), smul_eq_mul] at e1
    have : ∫ z, inside c d (spread r * z + r * x) * bell (spread r * z / spread r)
        = ∫ z, inside (std (r * x) (spread r) c) (std (r * x) (spread r) d) z * bell z := by
      congr 1; funext z
      rw [e3, mul_div_cancel_left₀ _ s.ne']
    rw [this] at e1
    rw [e1, ← mul_assoc, mul_inv_cancel₀ s.ne', one_mul]
  rw [e4, e5, cond, normalChance]
  have := s.ne'
  field_simp

/-- A row seen in no series has the same likelihood with its two series exchanged. -/
theorem ranges_symm {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} (hab : a < b)
    (hcd : c < d) : like r (.range a b) (.range c d) = like r (.range c d) (.range a b) := by
  have s := spread_pos hr
  have A := allArea_pos.ne'
  have one : ∀ {a b c d : EReal}, c < d → ∫ x, inside a b x * bell x * cond r x c d
      = (∫ x, ∫ y, inside a b x * (inside c d y * pair r x y)) / allArea := by
    intro a b c d h
    rw [← integral_div]
    congr 1; funext x
    rw [mul_assoc, cond_integral hr x c d h, integral_const_mul]; ring
  -- the density of the pair can be integrated over the plane
  have pc : Continuous fun q : ℝ × ℝ => pair r q.1 q.2 := by
    unfold pair
    exact ((continuous_bell.comp continuous_fst).mul (continuous_bell.comp (by fun_prop))).div_const _
  have pp : ∀ x y, 0 ≤ pair r x y := fun x y =>
    div_nonneg (mul_nonneg (bell_pos _).le (bell_pos _).le) s.le
  have row : ∀ x, Integrable (fun y => pair r x y) := by
    intro x
    have := ((integrable_bell.comp_div s.ne').comp_sub_right (r * x)).const_mul (bell x / spread r)
    refine this.congr (Eventually.of_forall fun y => ?_)
    simp only [pair]; ring
  have whole : ∀ x, ∫ y, pair r x y = bell x * allArea := by
    intro x
    have := cond_integral hr x ⊥ ⊤ bot_lt_top
    simp only [cond, normalChance_all, mul_one, inside, EReal.bot_lt_coe, EReal.coe_lt_top,
      and_self, ite_true, one_mul] at this
    rw [eq_div_iff A] at this
    exact this.symm
  have ip : Integrable (fun q : ℝ × ℝ => pair r q.1 q.2) (volume.prod volume) := by
    rw [integrable_prod_iff pc.aestronglyMeasurable]
    refine ⟨Eventually.of_forall row, ?_⟩
    simp only [Real.norm_of_nonneg (pp _ _), whole]
    exact integrable_bell.mul_const _
  have im : AEStronglyMeasurable
      (fun q : ℝ × ℝ => inside a b q.1 * (inside c d q.2 * pair r q.1 q.2)) (volume.prod volume) :=
    (((measurable_inside a b).comp measurable_fst).mul
      (((measurable_inside c d).comp measurable_snd).mul pc.measurable)).aestronglyMeasurable
  have ib : ∀ q : ℝ × ℝ, ‖inside a b q.1 * (inside c d q.2 * pair r q.1 q.2)‖ ≤ pair r q.1 q.2 := by
    intro q
    have i1 := inside_nonneg a b q.1
    have i2 := inside_nonneg c d q.2
    have i3 := pp q.1 q.2
    rw [Real.norm_of_nonneg (mul_nonneg i1 (mul_nonneg i2 i3))]
    have j1 : inside c d q.2 * pair r q.1 q.2 ≤ pair r q.1 q.2 :=
      mul_le_of_le_one_left i3 (inside_le _ _ _)
    exact (mul_le_of_le_one_left (mul_nonneg i2 i3) (inside_le _ _ _)).trans j1
  have ig : Integrable (fun q : ℝ × ℝ => inside a b q.1 * (inside c d q.2 * pair r q.1 q.2))
      (volume.prod volume) := ip.mono' im (Eventually.of_forall ib)
  have sw := integral_integral_swap (f := fun x y => inside a b x * (inside c d y * pair r x y)) ig
  have e : (∫ y, ∫ x, inside a b x * (inside c d y * pair r x y))
      = ∫ y, ∫ x, inside c d y * (inside a b x * pair r y x) := by
    refine congrArg _ (funext fun y => congrArg _ (funext fun x => ?_))
    rw [pair_symm hr x y, mul_left_comm]
  change (∫ x, inside a b x * bell x * cond r x c d) / allArea
    = (∫ x, inside c d x * bell x * cond r x a b) / allArea
  rw [one hcd, one hab, sw, e]

/-! ## One series turned -/

/-- What is said of a series, read from its other end. -/
noncomputable def Score.turn : Score → Score
  | .at a => .at (-a)
  | .range a b => .range (-b) (-a)

lemma cond_turn (r x : ℝ) (a b : EReal) : cond (-r) x a b = cond r x (-b) (-a) := by
  have := chance_flip (r * x) (spread r) a b
  simp only [cond, spread, neg_sq] at this ⊢
  rw [neg_mul, ← chance_flip, neg_neg]

/-- **The Gaussian with `-r` is that with `r`, the second series turned.** -/
theorem like_turn {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Score} (hs : s.Legal) (ht : t.Legal) :
    like (-r) s t = like r s t.turn := by
  have hr' : -r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.2], by linarith [hr.1]⟩
  have both : ∀ a b c d : EReal, like (-r) (.range a b) (.range c d)
      = like r (.range a b) (.range (-d) (-c)) := by
    intro a b c d
    simp only [like, cond_turn]
  cases s with
  | «at» a => cases t with
    | «at» b =>
      simp only [like, Score.turn, CopulasPeaks.gauss, neg_sq]
      congr 2; ring
    | range c d => exact cond_turn r a c d
  | range a b => cases t with
    | «at» c =>
      simp only [like, Score.turn, cond, spread, neg_sq]
      ring_nf
    | range c d => exact both a b c d

end Surpyval.CopulasGauss

#print axioms Surpyval.CopulasGauss.gauss_touch
#print axioms Surpyval.CopulasGauss.ranges_symm
#print axioms Surpyval.CopulasGauss.like_turn
