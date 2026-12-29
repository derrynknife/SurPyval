import SurpyvalProofs.CopulasGaussBest

/-!
# The Student-t copula of two series: the law and what bounds its rows from below

`docs/proofs/copulas.rst`, Theorem 9 (a). At a fixed `nu` what a row says is put in the scores of
the Student law with `nu`. Given the score `x` of one series, that of the other has the Student law
with `nu + 1`, about `r x`, with the scale `√((nu + x²) (1 - r²) / (nu + 1))`.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasStudent

open CopulasGauss (Score inside inside_nonneg inside_le measurable_inside)

/-- The curve of the Student law, without its constant. -/
noncomputable def curve (nu z : ℝ) : ℝ := (1 + z ^ 2 / nu) ^ (-((nu + 1) / 2))

/-- Its density. -/
noncomputable def dens (nu z : ℝ) : ℝ := curve nu z / ∫ z, curve nu z

/-- The scale of one score given the other, `x`. -/
noncomputable def scale (nu r x : ℝ) : ℝ := √((nu + x ^ 2) * (1 - r ^ 2) / (nu + 1))

/-- The density of the other score at `y`, given `x`. -/
noncomputable def next (nu r x y : ℝ) : ℝ :=
  dens (nu + 1) ((y - r * x) / scale nu r x) / scale nu r x

/-- The chance that it is between `c` and `d`. -/
noncomputable def chance (nu r x : ℝ) (c d : EReal) : ℝ := ∫ y, inside c d y * next nu r x y

/-- The likelihood of a row. -/
noncomputable def like (nu r : ℝ) : Score → Score → ℝ
  | .at a, .at b => next nu r a b / dens nu b
  | .at a, .range c d => chance nu r a c d
  | .range a b, .at c => chance nu r c a b
  | .range a b, .range c d => ∫ x, inside a b x * dens nu x * chance nu r x c d

/-! ## The law -/

variable {nu : ℝ}

lemma base_ge_one (h : 0 < nu) (z : ℝ) : 1 ≤ 1 + z ^ 2 / nu := by
  have : 0 ≤ z ^ 2 / nu := by positivity
  linarith

lemma curve_pos (h : 0 < nu) (z : ℝ) : 0 < curve nu z :=
  Real.rpow_pos_of_pos (by linarith [base_ge_one h z]) _

lemma curve_cont (h : 0 < nu) : Continuous (curve nu) := by
  unfold curve
  exact Continuous.rpow_const (by fun_prop) fun z => Or.inl (by linarith [base_ge_one h z])

lemma curve_integrable (h : 0 < nu) : Integrable (curve nu) := by
  have b := integrable_rpow_neg_one_add_norm_sq (E := ℝ) (μ := volume) (r := nu + 1)
    (by simp; linarith)
  have s : 0 < √nu := Real.sqrt_pos.mpr h
  refine (b.comp_div s.ne').congr (Eventually.of_forall fun z => ?_)
  simp only [curve, Real.norm_eq_abs, sq_abs, div_pow, Real.sq_sqrt h.le]
  congr 1; ring

lemma total_pos (h : 0 < nu) : 0 < ∫ z, curve nu z := by
  rw [integral_pos_iff_support_of_nonneg (fun z => (curve_pos h z).le) (curve_integrable h)]
  have : Function.support (curve nu) = univ := by ext z; simp [(curve_pos h z).ne']
  rw [this]; simp

lemma dens_pos (h : 0 < nu) (z : ℝ) : 0 < dens nu z := div_pos (curve_pos h z) (total_pos h)

lemma dens_cont (h : 0 < nu) : Continuous (dens nu) := (curve_cont h).div_const _

lemma dens_integrable (h : 0 < nu) : Integrable (dens nu) := (curve_integrable h).div_const _

lemma dens_whole (h : 0 < nu) : ∫ z, dens nu z = 1 := by
  simp only [dens]; rw [integral_div, div_self (total_pos h).ne']

/-- Nearer to 0 it is higher. -/
lemma dens_anti (h : 0 < nu) {y z : ℝ} (hyz : y ^ 2 ≤ z ^ 2) : dens nu z ≤ dens nu y := by
  refine div_le_div_of_nonneg_right ?_ (total_pos h).le
  refine Real.rpow_le_rpow_of_nonpos (by linarith [base_ge_one h y]) ?_ (by linarith)
  have := div_le_div_of_nonneg_right hyz h.le
  linarith

/-! ## Given a score -/

variable {r : ℝ}

lemma scale_pos (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) : 0 < scale nu r x := by
  have := CopulasGauss.one_sub_pos hr
  exact Real.sqrt_pos.mpr (by positivity)

lemma next_pos (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x y : ℝ) : 0 < next nu r x y :=
  div_pos (dens_pos (by linarith) _) (scale_pos h hr x)

lemma next_integrable (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) :
    Integrable fun y => next nu r x y :=
  (((dens_integrable (by linarith : 0 < nu + 1)).comp_div (scale_pos h hr x).ne').comp_sub_right
    (r * x)).div_const _

/-- It is a law: the whole is 1. -/
lemma next_whole (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) : ∫ y, next nu r x y = 1 := by
  have s := scale_pos h hr x
  have e1 := integral_sub_right_eq_self (μ := volume)
    (fun z => dens (nu + 1) (z / scale nu r x)) (r * x)
  have e2 := Measure.integral_comp_div (fun z => dens (nu + 1) z) (scale nu r x)
  simp only [next]
  rw [integral_div, e1, e2, dens_whole (by linarith), abs_of_pos s, smul_eq_mul, mul_one,
    div_self s.ne']

lemma part_integrable (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) (c d : EReal) :
    Integrable fun y => inside c d y * next nu r x y := by
  refine (next_integrable h hr x).mono' ((measurable_inside c d).aestronglyMeasurable.mul
    (next_integrable h hr x).aestronglyMeasurable) (Eventually.of_forall fun y => ?_)
  have p := (next_pos h hr x y).le
  rw [Real.norm_of_nonneg (mul_nonneg (inside_nonneg _ _ _) p)]
  exact mul_le_of_le_one_left p (inside_le _ _ _)

lemma chance_nonneg (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) (c d : EReal) :
    0 ≤ chance nu r x c d :=
  integral_nonneg fun y => mul_nonneg (inside_nonneg _ _ _) (next_pos h hr x y).le

lemma chance_le_one (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (x : ℝ) (c d : EReal) :
    chance nu r x c d ≤ 1 := by
  rw [← next_whole h hr x]
  exact integral_mono (part_integrable h hr x c d) (next_integrable h hr x) fun y =>
    mul_le_of_le_one_left (next_pos h hr x y).le (inside_le _ _ _)

lemma next_cont (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) :
    Continuous fun q : ℝ × ℝ => next nu r q.1 q.2 := by
  have s : Continuous fun q : ℝ × ℝ => scale nu r q.1 := by unfold scale; fun_prop
  have ne : ∀ q : ℝ × ℝ, scale nu r q.1 ≠ 0 := fun q => (scale_pos h hr q.1).ne'
  have n : Continuous fun q : ℝ × ℝ => q.2 - r * q.1 := by fun_prop
  have c : Continuous fun q : ℝ × ℝ => (q.2 - r * q.1) / scale nu r q.1 := n.div s ne
  exact ((dens_cont (by linarith : 0 < nu + 1)).comp c).div s ne

lemma chance_measurable (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (c d : EReal) :
    StronglyMeasurable fun x => chance nu r x c d := by
  have : StronglyMeasurable (Function.uncurry fun x y => inside c d y * next nu r x y) :=
    (((measurable_inside c d).comp measurable_snd).mul (next_cont h hr).measurable).stronglyMeasurable
  exact this.integral_prod_right

lemma both_integrable (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (a b c d : EReal) :
    Integrable fun x => inside a b x * dens nu x * chance nu r x c d := by
  refine (dens_integrable h).mono' (((measurable_inside a b).aestronglyMeasurable.mul
    (dens_cont h).aestronglyMeasurable).mul (chance_measurable h hr c d).aestronglyMeasurable)
    (Eventually.of_forall fun x => ?_)
  have p := (dens_pos h x).le
  have q := chance_nonneg h hr x c d
  rw [Real.norm_of_nonneg (mul_nonneg (mul_nonneg (inside_nonneg _ _ _) p) q)]
  calc _ ≤ 1 * dens nu x * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (inside_le _ _ _) p)
        (chance_le_one h hr x c d) q (by linarith)
    _ = _ := by ring

/-- A row seen in no series is a chance. -/
lemma ranges_le_one (h : 0 < nu) (hr : r ∈ Ioo (-1 : ℝ) 1) (a b c d : EReal) :
    like nu r (.range a b) (.range c d) ≤ 1 := by
  rw [← dens_whole h]
  refine integral_mono (both_integrable h hr a b c d) (dens_integrable h) fun x => ?_
  have p := (dens_pos h x).le
  calc _ ≤ 1 * dens nu x * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (inside_le _ _ _) p)
        (chance_le_one h hr x c d) (chance_nonneg h hr x c d) (by linarith)
    _ = _ := by ring

/-! ## From below, near `r = 1` -/

/-- `√(1 - r²)`. -/
noncomputable abbrev e (r : ℝ) : ℝ := CopulasGauss.spread r

/-- For scores up to `M`: near the diagonal the density is at least a number over `√(1 - r²)`, and
anywhere at least a number times its power `nu + 1`. -/
lemma next_low (h : 0 < nu) {M : ℝ} (hM : 0 < M) : ∃ g > 0, ∀ r ∈ Ioo (1 / 2 : ℝ) 1, ∀ x y : ℝ,
    |x| ≤ M → |y| ≤ M → (|y - x| ≤ e r → g / e r ≤ next nu r x y) ∧
      g * e r ^ (nu + 1) ≤ next nu r x y := by
  have h1 : 0 < nu + 1 := by linarith
  set Z := ∫ z, curve (nu + 1) z with hZ
  have Z0 : 0 < Z := total_pos h1
  -- the scale is at most `S e` and at least `s e`
  set S := √((nu + M ^ 2) / (nu + 1)) with hS
  set s := √(nu / (nu + 1)) with hs
  have S0 : 0 < S := Real.sqrt_pos.mpr (by positivity)
  have s0 : 0 < s := Real.sqrt_pos.mpr (by positivity)
  have sc : ∀ r ∈ Ioo (1 / 2 : ℝ) 1, ∀ x : ℝ, |x| ≤ M →
      s * e r ≤ scale nu r x ∧ scale nu r x ≤ S * e r := by
    intro r hr x hx
    have p := CopulasGauss.one_sub_pos (r := r) ⟨by linarith [hr.1], hr.2⟩
    have x2 : x ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) hx 2
    have d : (nu + x ^ 2) * (1 - r ^ 2) / (nu + 1) = (nu + x ^ 2) / (nu + 1) * (1 - r ^ 2) := by ring
    rw [scale, d, Real.sqrt_mul (by positivity)]
    refine ⟨mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ?_) (Real.sqrt_nonneg _),
      mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt ?_) (Real.sqrt_nonneg _)⟩
    · exact div_le_div_of_nonneg_right (by nlinarith [sq_nonneg x]) h1.le
    · exact div_le_div_of_nonneg_right (by linarith) h1.le
  -- the density at `z`, from a bound on `|z|`
  have dn : ∀ z B : ℝ, |z| ≤ B → curve (nu + 1) B / Z ≤ dens (nu + 1) z := by
    intro z B hz
    refine dens_anti h1 (y := z) (z := B) ?_
    rw [← sq_abs z]; exact pow_le_pow_left₀ (abs_nonneg _) hz 2
  set g1 := curve (nu + 1) ((1 + M) / s) / Z / S with hg1
  have g10 : 0 < g1 := div_pos (div_pos (curve_pos h1 _) Z0) S0
  -- far from the diagonal: `curve ≥ (C / e²)^(-(nu + 2)/2)`
  set C := 1 + (2 * M / s) ^ 2 / (nu + 1) with hC
  have C1 : 1 ≤ C := by have : 0 ≤ (2 * M / s) ^ 2 / (nu + 1) := by positivity
                        linarith
  set g2 := C ^ (-((nu + 1 + 1) / 2)) / Z / S with hg2
  have g20 : 0 < g2 := div_pos (div_pos (Real.rpow_pos_of_pos (by linarith) _) Z0) S0
  refine ⟨min g1 g2, lt_min g10 g20, fun r hr x y hx hy => ?_⟩
  have hr' : r ∈ Ioo (-1 : ℝ) 1 := ⟨by linarith [hr.1], hr.2⟩
  have e0 : 0 < e r := CopulasGauss.spread_pos hr'
  have e2 : e r ^ 2 = 1 - r ^ 2 := CopulasGauss.spread_sq hr'
  have e1 : e r ≤ 1 := by nlinarith [sq_nonneg r]
  obtain ⟨l1, l2⟩ := sc r hr x hx
  have sp := scale_pos h hr' x
  have near : 1 - r ≤ e r := by nlinarith [hr.1, hr.2]
  constructor
  · intro hxy
    -- `|y - r x| ≤ (1 + M) e`
    have a : |(y - r * x) / scale nu r x| ≤ (1 + M) / s := by
      rw [abs_div, abs_of_pos sp, div_le_div_iff₀ sp s0]
      have k : |y - r * x| ≤ (1 + M) * e r := by
        have : y - r * x = (y - x) + (1 - r) * x := by ring
        rw [this]
        refine (abs_add_le _ _).trans ?_
        rw [abs_mul, abs_of_pos (show 0 < 1 - r by linarith [hr.2])]
        have := mul_le_mul near hx (abs_nonneg _) e0.le
        linarith
      calc |y - r * x| * s ≤ (1 + M) * e r * s := mul_le_mul_of_nonneg_right k s0.le
        _ = (1 + M) * (s * e r) := by ring
        _ ≤ _ := mul_le_mul_of_nonneg_left l1 (by linarith)
    have d := dn _ _ a
    calc min g1 g2 / e r ≤ g1 / e r := div_le_div_of_nonneg_right (min_le_left _ _) e0.le
      _ = curve (nu + 1) ((1 + M) / s) / Z / (S * e r) := by rw [hg1, div_div]
      _ ≤ curve (nu + 1) ((1 + M) / s) / Z / scale nu r x :=
          div_le_div_of_nonneg_left (div_pos (curve_pos h1 _) Z0).le sp l2
      _ ≤ _ := div_le_div_of_nonneg_right d sp.le
  · have a : |(y - r * x) / scale nu r x| ≤ 2 * M / s / e r := by
      rw [abs_div, abs_of_pos sp, div_div, div_le_div_iff₀ sp (by positivity)]
      have k : |y - r * x| ≤ 2 * M := by
        have : y - r * x = y + -(r * x) := by ring
        rw [this]
        refine (abs_add_le _ _).trans ?_
        rw [abs_neg, abs_mul, abs_of_pos (show 0 < r by linarith [hr.1])]
        nlinarith [abs_nonneg x, hr.2]
      calc |y - r * x| * (s * e r) ≤ 2 * M * (s * e r) :=
            mul_le_mul_of_nonneg_right k (by positivity)
        _ ≤ _ := mul_le_mul_of_nonneg_left l1 (by linarith)
    have d := dn _ _ a
    -- `1 + (B / e)² / (nu + 1) ≤ C / e²`
    have cv : C ^ (-((nu + 1 + 1) / 2)) * e r ^ (nu + 1 + 1) ≤ curve (nu + 1) (2 * M / s / e r) := by
      have k1 : 1 + (2 * M / s / e r) ^ 2 / (nu + 1) ≤ C * (e r ^ 2)⁻¹ := by
        have i1 : 1 ≤ (e r ^ 2)⁻¹ := (one_le_inv₀ (by positivity)).mpr (by nlinarith)
        have : (2 * M / s / e r) ^ 2 / (nu + 1) = (2 * M / s) ^ 2 / (nu + 1) * (e r ^ 2)⁻¹ := by
          rw [div_pow]; ring
        rw [this, hC, add_mul]; linarith
      have k2 := Real.rpow_le_rpow_of_nonpos (z := -((nu + 1 + 1) / 2))
        (show 0 < 1 + (2 * M / s / e r) ^ 2 / (nu + 1) by positivity) k1 (by linarith)
      refine le_trans (le_of_eq ?_) k2
      rw [Real.mul_rpow (by linarith) (by positivity), Real.inv_rpow (by positivity),
        ← Real.rpow_neg (x := e r ^ 2) (by positivity), neg_neg, ← Real.rpow_natCast,
        ← Real.rpow_mul e0.le]
      congr 2; push_cast; ring
    have pw : e r ^ (nu + 1 + 1) = e r ^ (nu + 1) * e r := by
      rw [Real.rpow_add e0, Real.rpow_one]
    calc min g1 g2 * e r ^ (nu + 1) ≤ g2 * e r ^ (nu + 1) :=
          mul_le_mul_of_nonneg_right (min_le_right _ _) (Real.rpow_nonneg e0.le _)
      _ = C ^ (-((nu + 1 + 1) / 2)) * e r ^ (nu + 1 + 1) / Z / (S * e r) := by
          rw [hg2, pw]; field_simp
      _ ≤ curve (nu + 1) (2 * M / s / e r) / Z / (S * e r) :=
          div_le_div_of_nonneg_right (div_le_div_of_nonneg_right cv Z0.le) (by positivity)
      _ ≤ curve (nu + 1) (2 * M / s / e r) / Z / scale nu r x :=
          div_le_div_of_nonneg_left (div_pos (curve_pos h1 _) Z0).le sp l2
      _ ≤ _ := div_le_div_of_nonneg_right d sp.le

/-- An integral over a range is at least that over a stretch inside it on which the terms are at
least `m`. -/
lemma stretch_low {f : ℝ → ℝ} (hf : ∀ y, 0 ≤ f y) {c d : EReal}
    (hi : Integrable fun y => inside c d y * f y) {p q m : ℝ} (hpq : p ≤ q)
    (hc : c ≤ p) (hd : (q : EReal) ≤ d) (hm : ∀ y ∈ Ioo p q, m ≤ f y) :
    m * (q - p) ≤ ∫ y, inside c d y * f y := by
  have e1 : ∀ y ∈ Ioo p q, inside c d y = 1 := fun y hy => by
    unfold inside
    exact ite_eq_left ⟨hc.trans_lt (EReal.coe_lt_coe_iff.mpr hy.1),
      (EReal.coe_lt_coe_iff.mpr hy.2).trans_le hd⟩
  calc m * (q - p) = ∫ _ in Ioo p q, m := by
        rw [setIntegral_const, Measure.real, Real.volume_Ioo, ENNReal.toReal_ofReal (by linarith),
          smul_eq_mul, mul_comm]
    _ ≤ ∫ y in Ioo p q, inside c d y * f y := by
        refine setIntegral_mono_on (integrableOn_const (by simp)) hi.integrableOn measurableSet_Ioo
          fun y hy => ?_
        rw [e1 y hy, one_mul]; exact hm y hy
    _ ≤ _ := setIntegral_le_integral hi (Eventually.of_forall fun y =>
        mul_nonneg (inside_nonneg _ _ _) (hf y))

end Surpyval.CopulasStudent
