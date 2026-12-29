import SurpyvalProofs.CopulasStudentTied

/-!
# The Student-t copula of two series: rows that are below their limit

`docs/proofs/copulas.rst`, Theorem 15. The rows are those of Theorem 1 (c): seen in one series, inside the
range of the other, or in none with ranges that all start at 0 or all end at 1. At every `nu` and `r` each
is below a limit that does not depend on `nu`, and tends to it as `r` tends to 1.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudent

open CopulasAMH (Side)
open CopulasGauss (Score inside inside_nonneg inside_le measurable_inside spread near_one' spread_to_zero)

variable {nu r : ℝ}

/-! ## The chance of a range, by its two ends -/

/-- The chance to be below `e`, which may be minus or plus infinity. -/
noncomputable def mass (nu : ℝ) (e : EReal) : ℝ := ∫ y, inside ⊥ e y * dens nu y

lemma mass_bot (nu : ℝ) : mass nu ⊥ = 0 := by simp [mass, inside]

lemma mass_top (h : 0 < nu) : mass nu ⊤ = 1 := by
  rw [← dens_whole h]; simp [mass, inside]

lemma mass_coe (nu z : ℝ) : mass nu (z : EReal) = below nu z := by
  rw [mass, below, integral_Iic_eq_integral_Iio, ← integral_indicator measurableSet_Iio]
  congr 1; funext y
  simp only [inside, EReal.bot_lt_coe, true_and, EReal.coe_lt_coe_iff, indicator, mem_Iio]
  split_ifs <;> simp

lemma mass_mono (h : 0 < nu) : StrictMono (mass nu) := by
  intro a b hab
  induction a with
  | bot =>
    induction b with
    | bot => exact absurd hab (lt_irrefl _)
    | top => rw [mass_bot, mass_top h]; exact one_pos
    | coe b => rw [mass_bot, mass_coe]; exact (below_mem h b).1
  | top => exact absurd hab not_top_lt
  | coe a =>
    induction b with
    | bot => exact absurd hab not_lt_bot
    | top => rw [mass_coe, mass_top h]; exact (below_mem h a).2
    | coe b => rw [mass_coe, mass_coe]; exact below_mono h (EReal.coe_lt_coe_iff.mp hab)

lemma two_ends (h : 0 < nu) {a b : EReal} (w : ¬(a = ⊥ ∧ b = ⊤)) :
    mass nu b - mass nu a < 1 := by
  have m := mass_mono h
  have a0 : 0 ≤ mass nu a := by rw [← mass_bot nu]; exact m.monotone bot_le
  have b1 : mass nu b ≤ 1 := by rw [← mass_top h]; exact m.monotone le_top
  rcases eq_or_ne a ⊥ with ha | ha
  · have := m (lt_top_iff_ne_top.mpr fun e => w ⟨ha, e⟩ : b < ⊤)
    rw [mass_top h] at this
    linarith
  · have := m (bot_lt_iff_ne_bot.mpr ha)
    rw [mass_bot] at this
    linarith

lemma mass_ends (h : 0 < nu) {u : ℝ} (hu : u ∈ Icc (0 : ℝ) 1) : mass nu (ends nu u) = u := by
  unfold ends
  split_ifs with h1 h2
  · rw [mass_bot]; linarith [hu.1]
  · rw [mass_top h]; linarith [hu.2]
  · rw [mass_coe]; exact score_spec h ⟨not_le.mp h1, not_le.mp h2⟩

/-- An integral over a range is the difference of two. -/
lemma range_split {f : ℝ → ℝ} (hf : Integrable f) {c d : EReal} (hcd : c < d) :
    ∫ y, inside c d y * f y = (∫ y, inside ⊥ d y * f y) - ∫ y, inside ⊥ c y * f y := by
  have int : ∀ e : EReal, Integrable fun y => inside ⊥ e y * f y := fun e =>
    hf.bdd_mul (c := 1) (measurable_inside ⊥ e).aestronglyMeasurable (Eventually.of_forall fun y => by
      rw [Real.norm_of_nonneg (inside_nonneg _ _ _)]; exact inside_le _ _ _)
  rw [← integral_sub (int d) (int c)]
  refine integral_congr_ae ?_
  have ne : ∀ᵐ y : ℝ, (y : EReal) ≠ c := by
    induction c with
    | bot => exact Eventually.of_forall fun y => EReal.coe_ne_bot y
    | top => exact Eventually.of_forall fun y => EReal.coe_ne_top y
    | coe c =>
      have : ∀ᵐ y : ℝ, y ≠ c := by simp [ae_iff, measure_singleton]
      filter_upwards [this] with y hy using fun h => hy (EReal.coe_eq_coe_iff.mp h)
  filter_upwards [ne] with y hy
  rcases lt_or_gt_of_ne hy with k | k
  · have : ¬c < (y : EReal) := not_lt.mpr k.le
    simp [inside, this, k, k.trans hcd]
  · have : ¬(y : EReal) < c := not_lt.mpr k.le
    simp [inside, this, k]

lemma chance_low (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) (d : EReal) :
    ∫ y, inside ⊥ d y * next nu r x y = mass (nu + 1) (std (r * x) (scale nu r x) d) := by
  have s := scale_pos h hr x
  have e : ∀ y : ℝ, inside ⊥ d y * next nu r x y = (fun z => (fun w => inside ⊥ (std (r * x) (scale nu r x) d) w
      * dens (nu + 1) w) (z / scale nu r x)) (y - r * x) / scale nu r x := fun y => by
    have i : inside ⊥ d y = inside ⊥ (std (r * x) (scale nu r x) d) ((y - r * x) / scale nu r x) := by
      have : ((y : EReal) < d) ↔ (((y - r * x) / scale nu r x : ℝ) : EReal) < std (r * x) (scale nu r x) d := by
        rw [← std_coe]; exact (std_strictMono s).lt_iff_lt.symm
      simp only [inside, EReal.bot_lt_coe, true_and, this]
    simp only [next, i]; ring
  simp only [e]
  rw [integral_div, integral_sub_right_eq_self (μ := volume) (fun z => (fun w =>
    inside ⊥ (std (r * x) (scale nu r x) d) w * dens (nu + 1) w) (z / scale nu r x)) (r * x),
    Measure.integral_comp_div (fun w => inside ⊥ (std (r * x) (scale nu r x) d) w * dens (nu + 1) w),
    abs_of_pos s, smul_eq_mul, mul_div_cancel_left₀ _ s.ne']
  rfl

/-- The chance of a range given the other score, by its two ends. -/
lemma chance_ends (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) {c d : EReal} (hcd : c < d) :
    chance nu r x c d = mass (nu + 1) (std (r * x) (scale nu r x) d)
      - mass (nu + 1) (std (r * x) (scale nu r x) c) := by
  rw [chance, range_split (next_integrable h hr x) hcd, chance_low h hr, chance_low h hr]

lemma chance_lt_one (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) {c d : EReal} (hcd : c < d)
    (w : ¬(c = ⊥ ∧ d = ⊤)) : chance nu r x c d < 1 := by
  have h' : 0 < nu + 1 := by linarith
  have st := std_strictMono (m := r * x) (scale_pos h hr x)
  rw [chance_ends h hr x hcd]
  refine two_ends h' fun e => w ⟨?_, ?_⟩
  · exact st.injective (e.1.trans (std_bot _ _).symm)
  · exact st.injective (e.2.trans (std_top _ _).symm)

/-! ## Towards `r = 1` -/

lemma scale_eq (h : 0 < nu) (r x : ℝ) : scale nu r x = √((nu + x ^ 2) / (nu + 1)) * CopulasGauss.spread r := by
  rw [scale, CopulasGauss.spread, ← Real.sqrt_mul (by positivity)]
  congr 1; ring

lemma scale_to_zero (h : 0 < nu) (x : ℝ) : Tendsto (fun r => scale nu r x) (𝓝[<] 1) (𝓝[>] 0) := by
  have c : 0 < √((nu + x ^ 2) / (nu + 1)) := Real.sqrt_pos.mpr (by positivity)
  simp only [scale_eq h]
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
  · simpa using (spread_to_zero.mono_right nhdsWithin_le_nhds).const_mul (√((nu + x ^ 2) / (nu + 1)))
  · filter_upwards [near_one'] with r hr using mul_pos c (CopulasGauss.spread_pos hr)

lemma end_above (h : 0 < nu) {x : ℝ} {d : EReal} (hd : (x : EReal) < d) :
    Tendsto (fun r => mass (nu + 1) (std (r * x) (scale nu r x) d)) (𝓝[<] 1) (𝓝 1) := by
  have h' : 0 < nu + 1 := by linarith
  induction d with
  | bot => exact absurd hd not_lt_bot
  | top => simp only [std_top, mass_top h']; exact tendsto_const_nhds
  | coe d =>
    have hd' : 0 < d - x := by have := EReal.coe_lt_coe_iff.mp hd; linarith
    simp only [std_coe, mass_coe]
    refine (below_atTop h').comp ?_
    have n : Tendsto (fun r : ℝ => d - r * x) (𝓝[<] 1) (𝓝 (d - x)) := by
      have : Tendsto (fun r : ℝ => d - r * x) (𝓝 1) (𝓝 (d - 1 * x)) := by
        exact (by fun_prop : Continuous fun r : ℝ => d - r * x).tendsto 1
      rw [one_mul] at this
      exact this.mono_left nhdsWithin_le_nhds
    exact (n.pos_mul_atTop hd' (tendsto_inv_nhdsGT_zero.comp (scale_to_zero h x))).congr fun r => by
      simp only [Function.comp, div_eq_mul_inv]

lemma end_below (h : 0 < nu) {x : ℝ} {c : EReal} (hc : c < x) :
    Tendsto (fun r => mass (nu + 1) (std (r * x) (scale nu r x) c)) (𝓝[<] 1) (𝓝 0) := by
  induction c with
  | bot => simp only [std_bot, mass_bot]; exact tendsto_const_nhds
  | top => exact absurd hc not_top_lt
  | coe c =>
    have hc' : c - x < 0 := by have := EReal.coe_lt_coe_iff.mp hc; linarith
    simp only [std_coe, mass_coe]
    refine (below_atBot (nu + 1)).comp ?_
    have n : Tendsto (fun r : ℝ => c - r * x) (𝓝[<] 1) (𝓝 (c - x)) := by
      have : Tendsto (fun r : ℝ => c - r * x) (𝓝 1) (𝓝 (c - 1 * x)) := by
        exact (by fun_prop : Continuous fun r : ℝ => c - r * x).tendsto 1
      rw [one_mul] at this
      exact this.mono_left nhdsWithin_le_nhds
    exact (n.neg_mul_atTop hc' (tendsto_inv_nhdsGT_zero.comp (scale_to_zero h x))).congr fun r => by
      simp only [Function.comp, div_eq_mul_inv]

/-- The law gathers at `u = v`. -/
lemma chance_tends (h : 0 < nu) {x : ℝ} {c d : EReal} (hcd : c < d) (h1 : (x : EReal) ≠ c)
    (h2 : (x : EReal) ≠ d) : Tendsto (fun r => chance nu r x c d) (𝓝[<] 1) (𝓝 (inside c d x)) := by
  have e : (fun r => mass (nu + 1) (std (r * x) (scale nu r x) d)
      - mass (nu + 1) (std (r * x) (scale nu r x) c)) =ᶠ[𝓝[<] 1] fun r => chance nu r x c d := by
    filter_upwards [near_one'] with r hr using (chance_ends h hr x hcd).symm
  refine Tendsto.congr' e ?_
  rcases lt_or_gt_of_ne h1 with k1 | k1
  · have := (end_above h (k1.trans hcd)).sub (end_above h k1)
    have i : inside c d x = 1 - 1 := by simp [inside, not_lt.mpr k1.le]
    rwa [i]
  · rcases lt_or_gt_of_ne h2 with k2 | k2
    · have := (end_above h k2).sub (end_below h k1)
      have i : inside c d x = 1 - 0 := by simp [inside, k1, k2]
      rwa [i]
    · have := (end_below h k2).sub (end_below h (hcd.trans k2))
      have i : inside c d x = 0 - 0 := by simp [inside, not_lt.mpr k2.le]
      rwa [i]

lemma ranges_tend (h : 0 < nu) (a b : EReal) {c d : EReal} (hcd : c < d) :
    Tendsto (fun r => like nu r (.range a b) (.range c d)) (𝓝[<] 1)
      (𝓝 (∫ x, inside a b x * dens nu x * inside c d x)) := by
  have ae : ∀ e : EReal, ∀ᵐ x : ℝ, (x : EReal) ≠ e := by
    intro e
    induction e with
    | bot => exact Eventually.of_forall fun y => EReal.coe_ne_bot y
    | top => exact Eventually.of_forall fun y => EReal.coe_ne_top y
    | coe c =>
      have : ∀ᵐ y : ℝ, y ≠ c := by simp [ae_iff, measure_singleton]
      filter_upwards [this] with y hy using fun h => hy (EReal.coe_eq_coe_iff.mp h)
  refine tendsto_integral_filter_of_dominated_convergence (dens nu)
    (near_one'.mono fun r hr => (both_integrable h hr a b c d).aestronglyMeasurable)
    (near_one'.mono fun r hr => Eventually.of_forall fun x => ?_) (dens_integrable h) ?_
  · have p := (dens_pos h x).le
    have q := chance_nonneg h hr x c d
    rw [Real.norm_of_nonneg (mul_nonneg (mul_nonneg (inside_nonneg _ _ _) p) q)]
    calc _ ≤ 1 * dens nu x * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (inside_le _ _ _) p)
          (chance_le_one h hr x c d) q (by linarith)
      _ = _ := by ring
  · filter_upwards [ae c, ae d] with x h1 h2
    exact (chance_tends h hcd h1 h2).const_mul _

/-! ## The two series can change places -/

/-- The density of the two scores. -/
noncomputable def pair (nu r x y : ℝ) : ℝ := dens nu x * next nu r x y

/-- It depends on `x² - 2 r x y + y²` alone. -/
lemma pair_symm (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x y : ℝ) : pair nu r x y = pair nu r y x := by
  have ee := CopulasGauss.one_sub_pos hr
  have form : ∀ x y : ℝ, pair nu r x y = nu ^ ((nu + 1) / 2) * √((nu + 1) / (1 - r ^ 2))
      / ((∫ z, curve nu z) * ∫ z, curve (nu + 1) z)
      * (nu + (x ^ 2 - 2 * r * x * y + y ^ 2) / (1 - r ^ 2)) ^ (-((nu + 2) / 2)) := by
    intro x y
    have a : 0 < nu + x ^ 2 := by positivity
    have q : 0 ≤ (y - r * x) ^ 2 / ((nu + x ^ 2) * (1 - r ^ 2)) := by positivity
    have c1 : curve nu x = nu ^ ((nu + 1) / 2) * (nu + x ^ 2) ^ (-((nu + 1) / 2)) := by
      have : 1 + x ^ 2 / nu = (nu + x ^ 2) * nu⁻¹ := by field_simp
      rw [curve, this, Real.mul_rpow a.le (inv_nonneg.mpr h.le), Real.inv_rpow h.le, Real.rpow_neg h.le,
        inv_inv]
      ring
    have s2 : scale nu r x ^ 2 = (nu + x ^ 2) * (1 - r ^ 2) / (nu + 1) := by
      rw [scale, Real.sq_sqrt (by positivity)]
    have c2 : curve (nu + 1) ((y - r * x) / scale nu r x)
        = (1 + (y - r * x) ^ 2 / ((nu + x ^ 2) * (1 - r ^ 2))) ^ (-((nu + 2) / 2)) := by
      rw [curve, div_pow, s2]
      congr 1
      · field_simp
      · ring
    have s1 : (scale nu r x)⁻¹ = √((nu + 1) / (1 - r ^ 2)) * (nu + x ^ 2) ^ (-(1 / 2) : ℝ) := by
      rw [Real.rpow_neg a.le, ← Real.sqrt_eq_rpow, scale, ← Real.sqrt_inv, ← Real.sqrt_inv,
        ← Real.sqrt_mul (by positivity)]
      congr 1; field_simp
    have join : (nu + x ^ 2) ^ (-((nu + 1) / 2)) * (nu + x ^ 2) ^ (-(1 / 2) : ℝ)
        * (1 + (y - r * x) ^ 2 / ((nu + x ^ 2) * (1 - r ^ 2))) ^ (-((nu + 2) / 2))
        = (nu + (x ^ 2 - 2 * r * x * y + y ^ 2) / (1 - r ^ 2)) ^ (-((nu + 2) / 2)) := by
      rw [← Real.rpow_add a, show -((nu + 1) / 2) + -(1 / 2) = -((nu + 2) / 2) by ring,
        ← Real.mul_rpow a.le (by linarith)]
      congr 1; field_simp; ring
    rw [← join, pair, next, dens, dens, c1, c2, div_eq_mul_inv _ (scale nu r x), s1]
    ring
  rw [form, form]
  congr 3; ring

lemma pair_cont (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) :
    Continuous fun q : ℝ × ℝ => pair nu r q.1 q.2 := by
  have a : Continuous fun q : ℝ × ℝ => dens nu q.1 := (dens_cont h).comp continuous_fst
  exact a.mul (next_cont h hr)

lemma pair_integrable (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) :
    Integrable (fun q : ℝ × ℝ => pair nu r q.1 q.2) (volume.prod volume) := by
  have pp : ∀ x y, 0 ≤ pair nu r x y := fun x y => (mul_pos (dens_pos h x) (next_pos h hr x y)).le
  have row : ∀ x, Integrable fun y => pair nu r x y := fun x => (next_integrable h hr x).const_mul (dens nu x)
  have whole : ∀ x, ∫ y, pair nu r x y = dens nu x := fun x => by
    simp only [pair]; rw [integral_const_mul, next_whole h hr, mul_one]
  rw [integrable_prod_iff (pair_cont h hr).aestronglyMeasurable]
  refine ⟨Eventually.of_forall row, ?_⟩
  simp only [Real.norm_of_nonneg (pp _ _), whole]
  exact dens_integrable h

/-- **A row seen in no series has the same likelihood with its two series exchanged.** -/
theorem student_symm (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (a b c d : EReal) :
    like nu r (.range a b) (.range c d) = like nu r (.range c d) (.range a b) := by
  have one : ∀ a b c d : EReal, like nu r (.range a b) (.range c d)
      = ∫ x, ∫ y, inside a b x * (inside c d y * pair nu r x y) := fun a b c d => by
    simp only [like, chance]
    congr 1; funext x
    rw [← integral_const_mul]
    congr 1; funext y; simp only [pair]; ring
  have im : Integrable (fun q : ℝ × ℝ => inside a b q.1 * (inside c d q.2 * pair nu r q.1 q.2))
      (volume.prod volume) := by
    have n : ∀ (a b : EReal) (y : ℝ), ‖inside a b y‖ ≤ 1 := fun a b y => by
      rw [Real.norm_of_nonneg (inside_nonneg _ _ _)]; exact inside_le _ _ _
    refine ((pair_integrable h hr).bdd_mul (c := 1) ?_ (Eventually.of_forall fun q => n c d q.2)).bdd_mul
      (c := 1) ?_ (Eventually.of_forall fun q => n a b q.1)
    · exact ((measurable_inside c d).comp measurable_snd).aestronglyMeasurable
    · exact ((measurable_inside a b).comp measurable_fst).aestronglyMeasurable
  rw [one, one, integral_integral_swap (f := fun x y => inside a b x * (inside c d y * pair nu r x y)) im]
  congr 1; funext y; congr 1; funext x
  rw [pair_symm h hr x y]; ring

/-! ## Rows below their limit -/

/-- A row seen in no series is less likely than one of its ranges, if the other says something. -/
lemma ranges_lt (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} (hab : a < b) (hcd : c < d)
    (w : ¬(c = ⊥ ∧ d = ⊤)) : like nu r (.range a b) (.range c d) < mass nu b - mass nu a := by
  rw [mass, mass, ← range_split (dens_integrable h) hab, ← sub_pos]
  have i1 : Integrable fun x => inside a b x * dens nu x :=
    (dens_integrable h).bdd_mul (c := 1) (measurable_inside a b).aestronglyMeasurable
      (Eventually.of_forall fun y => by
        rw [Real.norm_of_nonneg (inside_nonneg _ _ _)]; exact inside_le _ _ _)
  have i2 := both_integrable h hr a b c d
  simp only [like]
  rw [← integral_sub i1 i2]
  have nn : ∀ x, 0 ≤ inside a b x * dens nu x - inside a b x * dens nu x * chance nu r x c d := fun x => by
    have p := mul_nonneg (inside_nonneg a b x) (dens_pos h x).le
    nlinarith [chance_le_one h hr x c d]
  rw [integral_pos_iff_support_of_nonneg nn (i1.sub i2)]
  obtain ⟨p, q, hpq, h1, h2⟩ := real_between hab
  refine lt_of_lt_of_le (by simp [hpq] : (0 : ENNReal) < volume (Ioo p q)) (measure_mono fun z hz => ?_)
  have e1 : inside a b z = 1 := by
    simp only [inside]
    rw [ite_eq_left]
    exact ⟨h1.trans_lt (EReal.coe_lt_coe_iff.mpr hz.1), (EReal.coe_lt_coe_iff.mpr hz.2).trans_le h2⟩
  have c1 := chance_lt_one h hr z hcd w
  have := dens_pos h z
  simp only [Function.mem_support, e1, one_mul]
  nlinarith

/-- What the rows of the theorem say, and their limits. -/
inductive Short : Side → Side → ℝ → Prop
  | first (u a b : ℝ) (h1 : a < u) (h2 : u < b) (h3 : ¬(a = 0 ∧ b = 1)) : Short (Side.seen u) (Side.range a b) 1
  | second (u a b : ℝ) (h1 : a < u) (h2 : u < b) (h3 : ¬(a = 0 ∧ b = 1)) : Short (Side.range a b) (Side.seen u) 1
  | low (b d : ℝ) (hb : b ≠ 1) (hd : d ≠ 1) : Short (Side.range 0 b) (Side.range 0 d) (min b d)
  | high (a c : ℝ) (ha : a ≠ 0) (hc : c ≠ 0) : Short (Side.range a 1) (Side.range c 1) (1 - max a c)

lemma ends_whole (h : 0 < nu) {a b : ℝ} (ha : a ∈ Icc (0 : ℝ) 1) (hb : b ∈ Icc (0 : ℝ) 1)
    (w : ¬(a = 0 ∧ b = 1)) : ¬(ends nu a = ⊥ ∧ ends nu b = ⊤) := by
  rintro ⟨h1, h2⟩
  have e1 := mass_ends h ha
  have e2 := mass_ends h hb
  rw [h1, mass_bot] at e1
  rw [h2, mass_top h] at e2
  exact w ⟨e1.symm, e2.symm⟩

lemma ends_zero (nu : ℝ) : ends nu 0 = ⊥ := by simp [ends]
lemma ends_one (nu : ℝ) : ends nu 1 = ⊤ := by simp [ends]

/-- Every row is below its limit, at every `nu`. -/
lemma short_lt (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Side} {L : ℝ} (hs : s.Legal) (ht : t.Legal)
    (H : Short s t L) : like nu r (toScore nu s) (toScore nu t) < L := by
  have ls := toScore_legal h hs
  have lt := toScore_legal h ht
  cases H with
  | first u a b h1 h2 h3 =>
    exact chance_lt_one h hr _ lt
      (ends_whole h ⟨ht.1, ht.2.1.le.trans ht.2.2⟩ ⟨ht.1.trans ht.2.1.le, ht.2.2⟩ h3)
  | second u a b h1 h2 h3 =>
    exact chance_lt_one h hr _ ls
      (ends_whole h ⟨hs.1, hs.2.1.le.trans hs.2.2⟩ ⟨hs.1.trans hs.2.1.le, hs.2.2⟩ h3)
  | low b d hb hd =>
    have ib : b ∈ Icc (0 : ℝ) 1 := ⟨hs.2.1.le, hs.2.2⟩
    have id : d ∈ Icc (0 : ℝ) 1 := ⟨ht.2.1.le, ht.2.2⟩
    have z : (0 : ℝ) ∈ Icc (0 : ℝ) 1 := ⟨le_rfl, zero_le_one⟩
    have w1 := ranges_lt h hr ls lt (ends_whole h z id fun e => hd e.2)
    have w2 := ranges_lt h hr lt ls (ends_whole h z ib fun e => hb e.2)
    rw [student_symm h hr] at w2
    rw [mass_ends h ib, mass_ends h z, sub_zero] at w1
    rw [mass_ends h id, mass_ends h z, sub_zero] at w2
    exact lt_min w1 w2
  | high a c ha hc =>
    have ia : a ∈ Icc (0 : ℝ) 1 := ⟨hs.1, hs.2.1.le⟩
    have ic : c ∈ Icc (0 : ℝ) 1 := ⟨ht.1, ht.2.1.le⟩
    have z : (1 : ℝ) ∈ Icc (0 : ℝ) 1 := ⟨zero_le_one, le_rfl⟩
    have w1 := ranges_lt h hr ls lt (ends_whole h ic z fun e => hc e.1)
    have w2 := ranges_lt h hr lt ls (ends_whole h ia z fun e => ha e.1)
    rw [student_symm h hr] at w2
    rw [mass_ends h ia, mass_ends h z] at w1
    rw [mass_ends h ic, mass_ends h z] at w2
    simp only [toScore]
    rcases max_choice a c with e | e <;> rw [e] <;> assumption

lemma chance_pos (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) {c d : EReal} (hcd : c < d) :
    0 < chance nu r x c d := by
  rw [chance_ends h hr x hcd]
  exact sub_pos.mpr (mass_mono (by linarith) (std_strictMono (scale_pos h hr x) hcd))

/-- And above 0. -/
lemma short_pos (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) {s t : Side} {L : ℝ} (hs : s.Legal) (ht : t.Legal)
    (H : Short s t L) : 0 < like nu r (toScore nu s) (toScore nu t) := by
  have both : ∀ {a b c d : EReal}, a < b → c < d → 0 < like nu r (.range a b) (.range c d) := by
    intro a b c d hab hcd
    simp only [like]
    rw [integral_pos_iff_support_of_nonneg (fun x => mul_nonneg (mul_nonneg (inside_nonneg _ _ _)
      (dens_pos h x).le) (chance_nonneg h hr x c d)) (both_integrable h hr a b c d)]
    obtain ⟨p, q, hpq, h1, h2⟩ := real_between hab
    refine lt_of_lt_of_le (by simp [hpq] : (0 : ENNReal) < volume (Ioo p q)) (measure_mono fun z hz => ?_)
    have e1 : inside a b z = 1 := by
      simp only [inside]
      rw [ite_eq_left]
      exact ⟨h1.trans_lt (EReal.coe_lt_coe_iff.mpr hz.1), (EReal.coe_lt_coe_iff.mpr hz.2).trans_le h2⟩
    simp only [Function.mem_support, e1, one_mul]
    exact (mul_pos (dens_pos h z) (chance_pos h hr z hcd)).ne'
  have ls := toScore_legal h hs
  have lt := toScore_legal h ht
  cases H with
  | first u a b h1 h2 h3 => exact chance_pos h hr _ lt
  | second u a b h1 h2 h3 => exact chance_pos h hr _ ls
  | low b d hb hd => exact both ls lt
  | high a c ha hc => exact both ls lt

/-- And tends to it as `r` tends to 1. -/
lemma short_tends (h : 0 < nu) {s t : Side} {L : ℝ} (hs : s.Legal) (ht : t.Legal) (H : Short s t L) :
    0 < L ∧ Tendsto (fun r => like nu r (toScore nu s) (toScore nu t)) (𝓝[<] 1) (𝓝 L) := by
  have ls := toScore_legal h hs
  have lt := toScore_legal h ht
  have mono := ends_mono h
  have seen : ∀ {u a b : ℝ}, a < u → u < b → 0 ≤ a → b ≤ 1 → Tendsto
      (fun r => chance nu r (score nu u) (ends nu a) (ends nu b)) (𝓝[<] 1) (𝓝 1) := by
    intro u a b h1 h2 h3 h4
    have iu : u ∈ Ioo (0 : ℝ) 1 := ⟨by linarith, by linarith⟩
    have k1 := mono ⟨h3, by linarith⟩ ⟨iu.1.le, iu.2.le⟩ h1
    have k2 := mono ⟨iu.1.le, iu.2.le⟩ ⟨by linarith, h4⟩ h2
    rw [ends_in iu] at k1 k2
    have := chance_tends h (k1.trans k2) k1.ne' k2.ne
    simpa [inside, k1, k2] using this
  have mm : ∀ e f : EReal, e < f → ∫ x, inside e f x * dens nu x = mass nu f - mass nu e := fun e f hef => by
    rw [mass, mass, range_split (dens_integrable h) hef]
  have mn : ∀ a b : ℝ, a ∈ Icc (0 : ℝ) 1 → b ∈ Icc (0 : ℝ) 1 →
      ends nu (min a b) = min (ends nu a) (ends nu b) ∧ ends nu (max a b) = max (ends nu a) (ends nu b) := by
    intro a b ha hb
    rcases le_total a b with k | k
    · have := mono.monotoneOn ha hb k
      rw [min_eq_left k, max_eq_right k, min_eq_left this, max_eq_right this]; exact ⟨rfl, rfl⟩
    · have := mono.monotoneOn hb ha k
      rw [min_eq_right k, max_eq_left k, min_eq_right this, max_eq_left this]; exact ⟨rfl, rfl⟩
  cases H with
  | first u a b h1 h2 h3 => exact ⟨one_pos, seen h1 h2 ht.1 ht.2.2⟩
  | second u a b h1 h2 h3 => exact ⟨one_pos, seen h1 h2 hs.1 hs.2.2⟩
  | low b d hb hd =>
    have ib : b ∈ Icc (0 : ℝ) 1 := ⟨hs.2.1.le, hs.2.2⟩
    have id : d ∈ Icc (0 : ℝ) 1 := ⟨ht.2.1.le, ht.2.2⟩
    have p : 0 < min b d := lt_min hs.2.1 ht.2.1
    have im : min b d ∈ Icc (0 : ℝ) 1 := ⟨p.le, (min_le_left _ _).trans hs.2.2⟩
    refine ⟨p, ?_⟩
    have := ranges_tend h (ends nu 0) (ends nu b) lt
    have e : ∫ x, inside (ends nu 0) (ends nu b) x * dens nu x * inside (ends nu 0) (ends nu d) x = min b d := by
      have k := mm ⊥ (ends nu (min b d)) (by
        rw [← ends_zero nu]; exact mono ⟨le_rfl, zero_le_one⟩ im p)
      rw [mass_ends h im, mass_bot, sub_zero] at k
      rw [← k]
      congr 1; funext x
      rw [(mn b d ib id).1, ends_zero]
      simp only [inside, EReal.bot_lt_coe, true_and, lt_min_iff]
      by_cases k1 : (x : EReal) < ends nu b <;> by_cases k2 : (x : EReal) < ends nu d <;> simp [k1, k2]
    rw [e] at this
    exact this
  | high a c ha hc =>
    have ia : a ∈ Icc (0 : ℝ) 1 := ⟨hs.1, hs.2.1.le⟩
    have ic : c ∈ Icc (0 : ℝ) 1 := ⟨ht.1, ht.2.1.le⟩
    have p : max a c < 1 := max_lt hs.2.1 ht.2.1
    have im : max a c ∈ Icc (0 : ℝ) 1 := ⟨hs.1.trans (le_max_left _ _), p.le⟩
    refine ⟨by linarith, ?_⟩
    have := ranges_tend h (ends nu a) (ends nu 1) lt
    have e : ∫ x, inside (ends nu a) (ends nu 1) x * dens nu x * inside (ends nu c) (ends nu 1) x
        = 1 - max a c := by
      have k := mm (ends nu (max a c)) ⊤ (by
        rw [← ends_one nu]; exact mono im ⟨zero_le_one, le_rfl⟩ p)
      rw [mass_ends h im, mass_top h] at k
      rw [← k]
      congr 1; funext x
      rw [(mn a c ia ic).2, ends_one]
      simp only [inside, EReal.coe_lt_top, and_true, max_lt_iff]
      by_cases k1 : ends nu a < (x : EReal) <;> by_cases k2 : ends nu c < (x : EReal) <;> simp [k1, k2]
    rw [e] at this
    exact this

/-! ## Theorem 15 -/

/-- A row without a window. -/
structure Plain where
  one : Side
  two : Side
  n : ℝ

def Plain.Legal (q : Plain) : Prop := q.one.Legal ∧ q.two.Legal ∧ 0 < q.n

/-- The log-likelihood without truncation. -/
noncomputable def bare (rows : List Plain) (nu r : ℝ) : ℝ :=
  (rows.map fun q => q.n * Real.log (like nu r (toScore nu q.one) (toScore nu q.two))).sum

/-- **Theorem 15** of copulas.rst: with rows that are below their limits towards `u = v` or, one series
turned, towards `u + v = 1`, no Student-t copula is the best. (Rows that say nothing of one of the two
series do not depend on the copula and are left out, as on the page.) -/
theorem student_limit {rows : List Plain} (h : ∀ q ∈ rows, q.Legal) (h0 : rows ≠ [])
    (hb : (∀ q ∈ rows, ∃ L, Short q.one q.two L) ∨ ∀ q ∈ rows, ∃ L, Short q.one (turn q.two) L) :
    ¬∃ nu > 0, ∃ r ∈ Ioo (-1 : ℝ) 1, ∀ m > 0, ∀ s ∈ Ioo (-1 : ℝ) 1, bare rows m s ≤ bare rows nu r := by
  have first : ∀ rows : List Plain, (∀ q ∈ rows, q.Legal) → rows ≠ [] →
      (∀ q ∈ rows, ∃ L, Short q.one q.two L) → ∀ nu > 0, ∀ r ∈ Ioo (-1 : ℝ) 1,
        ∃ s ∈ Ioo (-1 : ℝ) 1, bare rows nu r < bare rows nu s := by
    intro rows h h0 hb nu hnu r hr
    have sum : ∃ L, Tendsto (bare rows nu) (𝓝[<] 1) (𝓝 L) ∧ bare rows nu r ≤ L ∧
        (rows ≠ [] → bare rows nu r < L) := by
      clear h0
      induction rows with
      | nil => exact ⟨0, by
          have : bare [] nu = fun _ => 0 := by funext t; simp [bare]
          rw [this]; exact tendsto_const_nhds, by simp [bare]⟩
      | cons q rows ih =>
        obtain ⟨L, l1, l2, -⟩ := ih (fun x hx => h x (List.mem_cons_of_mem _ hx))
          fun x hx => hb x (List.mem_cons_of_mem _ hx)
        obtain ⟨g1, g2, g3⟩ := h q List.mem_cons_self
        obtain ⟨B, hB⟩ := hb q List.mem_cons_self
        obtain ⟨B0, lim⟩ := short_tends hnu g1 g2 hB
        have pos := short_pos hnu hr g1 g2 hB
        have a := Real.log_lt_log pos (short_lt hnu hr g1 g2 hB)
        have lt : bare (q :: rows) nu r < q.n * Real.log B + L := by
          simp only [bare, List.map_cons, List.sum_cons] at l2 ⊢
          nlinarith
        refine ⟨q.n * Real.log B + L, ?_, lt.le, fun _ => lt⟩
        refine (((lim.log B0.ne').const_mul q.n).add l1).congr fun r => ?_
        simp [bare]
    obtain ⟨L, l1, -, l3⟩ := sum
    obtain ⟨s, hs1, hs2⟩ := ((l1.eventually_const_lt (l3 h0)).and near_one').exists
    exact ⟨s, hs2, hs1⟩
  rintro ⟨nu, hn, r, hr, hmax⟩
  rcases hb with hb | hb
  · obtain ⟨s, hs, lt⟩ := first rows h h0 hb nu hn r hr
    exact absurd (hmax nu hn s hs) (not_le.mpr lt)
  · let flip : Plain → Plain := fun q => ⟨q.one, turn q.two, q.n⟩
    have eq : ∀ s, bare rows nu (-s) = bare (rows.map flip) nu s := by
      intro s
      simp only [bare, List.map_map]
      congr 1
      refine List.map_congr_left fun q hq => ?_
      simp only [Function.comp, flip]
      rw [student_turn, turn_score hn (h q hq).2.1]
    have neg : ∀ s ∈ Ioo (-1 : ℝ) 1, -s ∈ Ioo (-1 : ℝ) 1 := fun s hs =>
      ⟨by linarith [hs.2], by linarith [hs.1]⟩
    obtain ⟨s, hs, lt⟩ := first (rows.map flip) (fun x hx => by
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
        exact ⟨(h q hq).1, turn_legal (h q hq).2.1, (h q hq).2.2⟩) (by simpa using h0)
      (fun x hx => by
        obtain ⟨q, hq, rfl⟩ := List.mem_map.mp hx
        exact hb q hq) nu hn (-r) (neg r hr)
    rw [← eq, ← eq, neg_neg] at lt
    exact absurd (hmax nu hn (-s) (neg s hs)) (not_le.mpr lt)

end Surpyval.CopulasStudent

#print axioms Surpyval.CopulasStudent.student_symm
#print axioms Surpyval.CopulasStudent.student_limit
