import SurpyvalProofs.GeneralZeroMore
import SurpyvalProofs.CopulasWindowsTwo
import SurpyvalProofs.CopulasOrderTwo
import SurpyvalProofs.CopulasFarGauss
import SurpyvalProofs.CopulasCovariates
import Mathlib.Analysis.SpecialFunctions.Artanh

/-!
# Theorem 3 of copulas.rst for the Gaussian of two series

`docs/proofs/copulas.rst`, Theorem 3, with `z = artanh ρ` for the variable. The chance of two ranges has the
slope of Plackett (1954) in `z`, which is an exponential over `cosh z`; that is shown here.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CopulasCount

open GeneralZeroCount CopulasGauss CopulasWindowsTwo

/-- The score of the second series from the end `b`, given `x` in the first: `(b - ρ x) / √(1 - ρ²)`. -/
noncomputable def wz (b z x : ℝ) : ℝ := b * cosh z - x * sinh z

lemma tanh_mem (z : ℝ) : tanh z ∈ Ioo (-1 : ℝ) 1 := ⟨neg_one_lt_tanh z, tanh_lt_one z⟩

lemma spread_tanh (z : ℝ) : CopulasGauss.spread (tanh z) = (cosh z)⁻¹ := by
  have c := cosh_pos z
  have h := cosh_sq z
  rw [CopulasGauss.spread, show 1 - tanh z ^ 2 = ((cosh z)⁻¹) ^ 2 by
    rw [tanh_eq_sinh_div_cosh]; field_simp; linarith, sqrt_sq (inv_pos.mpr c).le]

lemma place_tanh (b z x : ℝ) : (b - tanh z * x) / CopulasGauss.spread (tanh z) = wz b z x := by
  have c := (cosh_pos z).ne'
  rw [spread_tanh, tanh_eq_sinh_div_cosh, wz]; field_simp

lemma wz_cont (b z : ℝ) : Continuous fun x => wz b z x := by unfold wz; fun_prop

lemma area_cont : Continuous area := continuous_iff_continuousAt.mpr fun w => (hasDeriv_area w).continuousAt

lemma area_bounds (w : ℝ) : 0 ≤ area w ∧ area w ≤ allArea := ⟨(area_pos w).le, (area_lt_all w).le⟩

/-- Both below: `allArea²` times the chance. -/
noncomputable def Q (a b z : ℝ) : ℝ := ∫ x in Iic a, bell x * area (wz b z x)

/-- `x² + w² = (x cosh z - b sinh z)² + b²`. -/
lemma bell_pair (b z x : ℝ) : bell x * bell (wz b z x) = exp (-b ^ 2 / 2) * bell (x * cosh z - b * sinh z) := by
  unfold bell wz
  rw [← exp_add, ← exp_add]; congr 1
  have h := cosh_sq z
  linear_combination ((x ^ 2 - b ^ 2) / 2) * h

lemma bell_even_le (x : ℝ) : bell x ≤ 1 := by
  unfold bell; rw [exp_le_one_iff]; nlinarith [sq_nonneg x]

lemma integrable_abs_bell : Integrable fun x : ℝ => |x| * bell x := by
  have h := (integrable_mul_exp_neg_mul_sq (show (0 : ℝ) < 1 / 2 by norm_num)).abs
  refine h.congr (Eventually.of_forall fun x => ?_)
  simp only [abs_mul, abs_of_pos (exp_pos _), bell]
  congr 2; ring

lemma small_near {z s : ℝ} (hs : s ∈ Metric.ball z 1) :
    |sinh s| ≤ cosh (|z| + 1) ∧ |cosh s| ≤ cosh (|z| + 1) := by
  have h1 : |s| ≤ |z| + 1 := by
    rw [Metric.mem_ball, Real.dist_eq] at hs
    have := abs_sub_abs_le_abs_sub s z; linarith
  have c : cosh s ≤ cosh (|z| + 1) := by
    rw [cosh_le_cosh, abs_of_nonneg (show 0 ≤ |z| + 1 by positivity)]; exact h1
  have d : |sinh s| ≤ cosh s := abs_le.mpr ⟨by
    have := sinh_add_cosh s; have := exp_pos s; linarith, (sinh_lt_cosh s).le⟩
  exact ⟨d.trans c, by rw [abs_of_pos (cosh_pos s)]; exact c⟩

/-- What is under the integral, and its slope in `z`. -/
noncomputable def under (b z x : ℝ) : ℝ := bell x * area (wz b z x)
noncomputable def under' (b z x : ℝ) : ℝ := bell x * (bell (wz b z x) * (b * sinh z - x * cosh z))
noncomputable def cap (b z x : ℝ) : ℝ := |b| * cosh (|z| + 1) * bell x + cosh (|z| + 1) * (|x| * bell x)

lemma under_cont (b z : ℝ) : Continuous (under b z) := continuous_bell.mul (area_cont.comp (wz_cont b z))

lemma under'_cont (b z : ℝ) : Continuous (under' b z) :=
  continuous_bell.mul ((continuous_bell.comp (wz_cont b z)).mul (by fun_prop))

lemma under_int (b z : ℝ) : Integrable (under b z) := by
  refine (integrable_bell.mul_const allArea).mono' (under_cont b z).aestronglyMeasurable (Eventually.of_forall fun x => ?_)
  obtain ⟨h0, h1⟩ := area_bounds (wz b z x)
  unfold under
  rw [Real.norm_of_nonneg (mul_nonneg (bell_pos x).le h0)]
  exact mul_le_mul_of_nonneg_left h1 (bell_pos x).le

lemma cap_int (b z : ℝ) : Integrable (cap b z) :=
  (integrable_bell.const_mul _).add (integrable_abs_bell.const_mul _)

lemma under'_le {b z s : ℝ} (hs : s ∈ Metric.ball z 1) (x : ℝ) : ‖under' b s x‖ ≤ cap b z x := by
  obtain ⟨h1, h2⟩ := small_near hs
  have p := bell_pos x
  have q := bell_pos (wz b s x)
  unfold under' cap
  set C := cosh (|z| + 1)
  rw [Real.norm_eq_abs, abs_mul, abs_mul, abs_of_pos p, abs_of_pos q]
  have r : |b * sinh s - x * cosh s| ≤ |b| * C + |x| * C := by
    refine (abs_sub _ _).trans (add_le_add ?_ ?_) <;> rw [abs_mul]
    · exact mul_le_mul_of_nonneg_left h1 (abs_nonneg b)
    · exact mul_le_mul_of_nonneg_left h2 (abs_nonneg x)
  have t : bell (wz b s x) * |b * sinh s - x * cosh s| ≤ 1 * (|b| * C + |x| * C) :=
    mul_le_mul (bell_even_le _) r (abs_nonneg _) zero_le_one
  calc bell x * (bell (wz b s x) * |b * sinh s - x * cosh s|) ≤ bell x * (1 * (|b| * C + |x| * C)) :=
        mul_le_mul_of_nonneg_left t p.le
    _ = _ := by ring

lemma under_slope (b x s : ℝ) : HasDerivAt (fun s => under b s x) (under' b s x) s := by
  have d : HasDerivAt (fun s => wz b s x) (b * sinh s - x * cosh s) s :=
    ((hasDerivAt_cosh s).const_mul b).fun_sub ((hasDerivAt_sinh s).const_mul x)
  have k : HasDerivAt (fun s => area (wz b s x)) (bell (wz b s x) * (b * sinh s - x * cosh s)) s :=
    HasDerivAt.comp (h₂ := area) (h := fun s => wz b s x) s (hasDeriv_area _) d
  exact k.const_mul (bell x)

lemma Q_slope (a b z : ℝ) : HasDerivAt (Q a b) (∫ x in Iic a, under' b z x) z :=
  (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume.restrict (Iic a))
    (F := under b) (F' := under' b) (bound := cap b z) (Metric.ball_mem_nhds z one_pos)
    (Eventually.of_forall fun s => (under_cont b s).aestronglyMeasurable) (under_int b z).integrableOn
    (under'_cont b z).aestronglyMeasurable (Eventually.of_forall fun x _ hs => under'_le hs x)
    (cap_int b z).integrableOn (Eventually.of_forall fun x s _ => under_slope b x s)).2

lemma bell_slope (y : ℝ) : HasDerivAt bell (bell y * -y) y := by
  have : HasDerivAt (fun x : ℝ => exp (-x ^ 2 / 2)) (exp (-y ^ 2 / 2) * (-(((2 : ℕ) : ℝ) * y ^ (2 - 1)) / 2)) y :=
    ((hasDerivAt_pow 2 y).fun_neg.div_const 2).exp
  refine this.congr_deriv ?_
  unfold bell; norm_num; ring

lemma bell_far : Tendsto bell atBot (𝓝 0) := by
  have : Tendsto (fun x : ℝ => x ^ 2 / 2) atBot atTop := by
    have h : Tendsto (fun x : ℝ => (-x) ^ 2) atBot atTop := (tendsto_pow_atTop two_ne_zero).comp tendsto_neg_atBot_atTop
    exact (h.congr fun x => by ring).atTop_div_const two_pos
  refine (tendsto_exp_neg_atTop_nhds_zero.comp this).congr fun x => ?_
  simp only [Function.comp, bell]; congr 1; ring

/-- An antiderivative in `x` of that slope. -/
lemma under'_primitive (b z x : ℝ) :
    HasDerivAt (fun x => exp (-b ^ 2 / 2) * bell (x * cosh z - b * sinh z) / cosh z) (under' b z x) x := by
  have c := (cosh_pos z).ne'
  have d1 : HasDerivAt (fun x => x * cosh z - b * sinh z) (cosh z) x := by
    simpa using ((hasDerivAt_id x).mul_const (cosh z)).sub_const (b * sinh z)
  have d2 := (((bell_slope _).comp x d1).const_mul (exp (-b ^ 2 / 2))).div_const (cosh z)
  refine d2.congr_deriv ?_
  unfold under'
  rw [← mul_assoc (bell x), bell_pair]; field_simp; ring

/-- **Plackett's slope** in `z = artanh ρ`. -/
theorem plackett (a b z : ℝ) : HasDerivAt (Q a b) (exp (-b ^ 2 / 2) * bell (a * cosh z - b * sinh z) / cosh z) z := by
  refine (Q_slope a b z).congr_deriv ?_
  have l1 : Tendsto (fun x => x * cosh z - b * sinh z) atBot atBot :=
    tendsto_atBot_add_const_right _ _ (tendsto_id.atBot_mul_const (cosh_pos z))
  have lim : Tendsto (fun x => exp (-b ^ 2 / 2) * bell (x * cosh z - b * sinh z) / cosh z) atBot (𝓝 0) := by
    have := ((bell_far.comp l1).const_mul (exp (-b ^ 2 / 2))).div_const (cosh z)
    simpa using this
  have int : Integrable (under' b z) := (cap_int b z).mono' (under'_cont b z).aestronglyMeasurable
    (Eventually.of_forall (under'_le (Metric.mem_ball_self one_pos)))
  rw [integral_Iic_of_hasDerivAt_of_tendsto' (fun x _ => under'_primitive b z x) int.integrableOn lim, sub_zero]

/-! ## The likelihood of a row -/

/-- Both below an end. -/
noncomputable def corner (r : ℝ) (a c : EReal) : ℝ := like r (.range ⊥ a) (.range ⊥ c)

lemma corner_bot (r : ℝ) (c : EReal) : corner r ⊥ c = 0 := by simp [corner, like, inside]

lemma corner_bot' (r : ℝ) (a : EReal) : corner r a ⊥ = 0 := by simp [corner, like, CopulasGauss.cond, normalChance]

lemma cond_split (r x : ℝ) (c d : EReal) : cond r x c d = cond r x ⊥ d - cond r x ⊥ c := by
  simp only [CopulasGauss.cond, normalChance, std_bot]; ring

lemma corner_int {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) (a c : EReal) :
    Integrable fun x => inside ⊥ a x * bell x * cond r x ⊥ c := by
  rcases (bot_le : ⊥ ≤ c).eq_or_lt with h | h
  · have : ∀ x, cond r x ⊥ c = 0 := fun x => by rw [← h]; simp [CopulasGauss.cond, normalChance]
    simp only [this, mul_zero]; exact integrable_zero _ _ _
  · exact under_integrable hr ⊥ a ⊥ c h

/-- Two ranges, from the four corners. -/
lemma rect {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} (hab : a < b) :
    like r (.range a b) (.range c d) = corner r b d - corner r a d - (corner r b c - corner r a c) := by
  have ae : ∀ᵐ x : ℝ, inside a b x = inside ⊥ b x - inside ⊥ a x := by
    have ne : ∀ᵐ x : ℝ, (x : EReal) ≠ a := by
      induction a with
      | bot => exact ae_of_all _ fun x => EReal.coe_ne_bot x
      | top => exact ae_of_all _ fun x => EReal.coe_ne_top x
      | coe y =>
        have : ∀ᵐ x : ℝ, x ≠ y := by simp [ae_iff, measure_singleton]
        filter_upwards [this] with x hx using fun e => hx (EReal.coe_injective e)
    filter_upwards [ne] with x hx
    simp only [inside, EReal.bot_lt_coe, true_and]
    rcases lt_or_gt_of_ne hx with h | h
    · have h' := h.trans hab
      simp [h, h', not_lt.mpr h.le]
    · simp [h, not_lt.mpr h.le]
  have hA := corner_int hr b d
  have hB := corner_int hr a d
  have hC := corner_int hr b c
  have hD := corner_int hr a c
  have e1 := integral_sub hA hB
  have e2 := integral_sub hC hD
  have e3 := integral_sub (hA.sub hB) (hC.sub hD)
  simp only [Pi.sub_apply] at e1 e2 e3
  simp only [corner, like]
  rw [← sub_div, ← sub_div, ← sub_div, ← e1, ← e2, ← e3]
  congr 1
  refine integral_congr_ae ?_
  filter_upwards [ae] with x hx
  rw [hx, cond_split]; ring

lemma corner_real (z a c : ℝ) : corner (tanh z) a c = Q a c z / allArea / allArea := by
  have e : ∀ x : ℝ, inside ⊥ (a : EReal) x * bell x * cond (tanh z) x ⊥ (c : EReal)
      = (Iio a).indicator (fun x => bell x * area (wz c z x) / allArea) x := fun x => by
    have : cond (tanh z) x ⊥ (c : EReal) = area (wz c z x) / allArea := by
      simp only [CopulasGauss.cond, normalChance, std_bot]
      show (area ((c - tanh z * x) / CopulasGauss.spread (tanh z)) - 0) / allArea = _
      rw [sub_zero, place_tanh]
    rw [this]
    by_cases h : x < a
    · simp [inside, h]; ring
    · simp [inside, h]
  simp only [corner, like, e]
  rw [integral_indicator measurableSet_Iio, integral_div, ← integral_Iic_eq_integral_Iio, Q]

variable {L : Type}

lemma corner_built (a c : L → EReal) : Built univ fun l z => corner (tanh z) (a l) (c l) := by
  classical
  have oc : (univ : Set ℝ).OrdConnected := ordConnected_univ
  have v := Built.var (L := L) oc isOpen_univ
  have e := v.exp oc isOpen_univ
  have e' := v.neg.exp oc isOpen_univ
  have ch : Built (L := L) univ fun _ z => cosh z := ((e.add e').mul (Built.const fun _ => 1 / 2)).congr fun _ z _ => by
    rw [cosh_eq]; ring
  have sh : Built (L := L) univ fun _ z => sinh z := ((e.sub e').mul (Built.const fun _ => 1 / 2)).congr fun _ z _ => by
    rw [sinh_eq]; ring
  -- both ends finite
  have real : Built univ fun l z => Q (a l).toReal (c l).toReal z := by
    refine Built.of_slope oc isOpen_univ ?_ fun l z _ => plackett _ _ z
    have y := (ch.mul (Built.const fun l => (a l).toReal)).sub (sh.mul (Built.const fun l => (c l).toReal))
    refine (((Built.const fun l => exp (-(c l).toReal ^ 2 / 2)).mul (((y.pow 2).mul (Built.const fun _ => -(1 / 2))).exp oc isOpen_univ)).div
      ch fun _ z _ => (cosh_pos z).ne').congr fun l z _ => ?_
    unfold bell; congr 3; ring
  refine ((Built.const fun _ => 0).cases ((Built.const fun l => (∫ x, inside ⊥ (c l) x * bell x) / allArea).cases
    ((Built.const fun l => (∫ x, inside ⊥ (a l) x * bell x) / allArea).cases
      (real.mul (Built.const fun _ => 1 / allArea / allArea)) fun l => c l = ⊤) fun l => a l = ⊤)
    fun l => a l = ⊥ ∨ c l = ⊥).congr fun l z _ => ?_
  by_cases h : a l = ⊥ ∨ c l = ⊥
  · rw [ite_eq_left h]
    rcases h with h | h <;> rw [h]
    · exact corner_bot _ _
    · exact corner_bot' _ _
  · rw [ite_eq_right h]
    push Not at h
    by_cases h1 : a l = ⊤
    · rw [ite_eq_left h1, h1]
      exact CopulasGauss.alone (tanh_mem z) (bot_lt_iff_ne_bot.mpr h.2)
    · rw [ite_eq_right h1]
      by_cases h2 : c l = ⊤
      · rw [ite_eq_left h2, h2, corner, like]
        congr 2; funext x
        have : cond (tanh z) x ⊥ ⊤ = 1 := by
          simp only [CopulasGauss.cond, normalChance, std_bot, std_top]
          show (allArea - 0) / allArea = 1
          rw [sub_zero, div_self allArea_pos.ne']
        rw [this, mul_one]
      · rw [ite_eq_right h2]
        have ea := EReal.coe_toReal h1 h.1
        have ec := EReal.coe_toReal h2 h.2
        rw [← ea, ← ec, corner_real]
        simp only [EReal.toReal_coe]; ring

/-- What a score or an end says, by kind. -/
lemma gauss_built (s q : L → Score) (hs : ∀ l, (s l).Legal) (hq : ∀ l, (q l).Legal) :
    Built univ fun l z => like (tanh z) (s l) (q l) := by
  classical
  have oc : (univ : Set ℝ).OrdConnected := ordConnected_univ
  have v := Built.var (L := L) oc isOpen_univ
  have e := v.exp oc isOpen_univ
  have e' := v.neg.exp oc isOpen_univ
  have ch : Built (L := L) univ fun _ z => cosh z := ((e.add e').mul (Built.const fun _ => 1 / 2)).congr fun _ z _ => by
    rw [cosh_eq]; ring
  have sh : Built (L := L) univ fun _ z => sinh z := ((e.sub e').mul (Built.const fun _ => 1 / 2)).congr fun _ z _ => by
    rw [sinh_eq]; ring
  -- the pieces of a side
  let x : Score → ℝ := fun s => match s with | .at a => a | .range _ _ => 0
  let a : Score → EReal := fun s => match s with | .at _ => ⊥ | .range a _ => a
  let b : Score → EReal := fun s => match s with | .at _ => ⊤ | .range _ b => b
  let S : Score → Prop := fun s => match s with | .at _ => True | .range _ _ => False
  have hab : ∀ s : Score, s.Legal → a s < b s := fun s h => by
    cases s with
    | «at» y => exact bot_lt_top
    | range c d => exact h
  -- both seen
  have h1 : ∀ x y : L → ℝ, Built univ fun l z => CopulasPeaks.gauss (tanh z) (x l) (y l) := fun x y => by
    refine (ch.mul ((((((sh.pow 2).mul (Built.const fun l => x l ^ 2 + y l ^ 2)).sub
      ((sh.mul ch).mul (Built.const fun l => 2 * x l * y l))).mul (Built.const fun _ => -(1 / 2)))).exp oc isOpen_univ)).congr
      fun l z _ => ?_
    have c := cosh_pos z
    have r := one_sub_pos (tanh_mem z)
    have sq1 : 1 - tanh z ^ 2 = (cosh z ^ 2)⁻¹ := by
      have h := cosh_sq z
      rw [tanh_eq_sinh_div_cosh]; field_simp; linarith
    have p1 : (1 - tanh z ^ 2) ^ (-(1 / 2) : ℝ) = cosh z := by
      rw [sq1, inv_rpow (by positivity), rpow_neg (by positivity), inv_inv, ← sqrt_eq_rpow, sqrt_sq c.le]
    rw [CopulasPeaks.gauss, p1, sq1, tanh_eq_sinh_div_cosh]
    congr 2; field_simp
  -- one seen
  have area' : ∀ (x : L → ℝ) (c : L → EReal), Built univ fun l z => areaE (std (tanh z * x l) (CopulasGauss.spread (tanh z)) (c l)) := by
    intro x c
    have w : Built univ fun l z => area (wz (c l).toReal z (x l)) := by
      refine Built.of_slope oc isOpen_univ (G := fun l z => bell (wz (c l).toReal z (x l)) * ((c l).toReal * sinh z - x l * cosh z)) ?_
        fun l z _ => HasDerivAt.comp (h₂ := area) (h := fun z => wz (c l).toReal z (x l)) z (hasDeriv_area _)
          (((hasDerivAt_cosh z).const_mul _).fun_sub ((hasDerivAt_sinh z).const_mul _))
      have y := ((Built.const fun l => (c l).toReal).mul ch).sub ((Built.const x).mul sh)
      refine ((((y.pow 2).mul (Built.const fun _ => -(1 / 2))).exp oc isOpen_univ).mul
        (((Built.const fun l => (c l).toReal).mul sh).sub ((Built.const x).mul ch))).congr fun l z _ => ?_
      unfold bell wz; congr 2; ring
    refine ((Built.const fun _ => 0).cases ((Built.const fun _ => allArea).cases w fun l => c l = ⊤) fun l => c l = ⊥).congr
      fun l z _ => ?_
    by_cases h : c l = ⊥
    · rw [ite_eq_left h, h]; rfl
    · rw [ite_eq_right h]
      by_cases k : c l = ⊤
      · rw [ite_eq_left k, k]; rfl
      · rw [ite_eq_right k]
        have ec := EReal.coe_toReal k h
        nth_rw 1 [← ec]
        show area (((c l).toReal - tanh z * x l) / CopulasGauss.spread (tanh z)) = _
        rw [place_tanh]
  have h2 : ∀ (x : L → ℝ) (c d : L → EReal), Built univ fun l z => CopulasGauss.cond (tanh z) (x l) (c l) (d l) := fun x c d =>
    ((area' x d).sub (area' x c)).mul (Built.const fun _ => 1 / allArea) |>.congr fun l z _ => by
      simp only [CopulasGauss.cond, normalChance]; ring
  have h4 : ∀ a b c d : L → EReal, (∀ l, a l < b l) → Built univ fun l z => like (tanh z) (.range (a l) (b l)) (.range (c l) (d l)) :=
    fun a b c d h => (((corner_built b d).sub (corner_built a d)).sub ((corner_built b c).sub (corner_built a c))).congr
      fun l z _ => rect (tanh_mem z) (h l)
  refine (((h1 (fun l => x (s l)) fun l => x (q l)).cases (h2 (fun l => x (s l)) (fun l => a (q l)) fun l => b (q l))
    fun l => S (q l)).cases ((h2 (fun l => x (q l)) (fun l => a (s l)) fun l => b (s l)).cases
      (h4 (fun l => a (s l)) (fun l => b (s l)) (fun l => a (q l)) (fun l => b (q l)) fun l => hab _ (hs l))
        fun l => S (q l)) fun l => S (s l)).congr fun l z _ => ?_
  rcases s l with _ | _ <;> rcases q l with _ | _ <;> simp [S, x, a, b, like]

/-- **Theorem 3** of copulas.rst, the Gaussian of two series, windows included. -/
theorem gauss_count (K : ℕ) : ∃ N : ℕ, ∀ rows : List WRow, rows.length ≤ K → (∀ r ∈ rows, r.Legal) →
    FewPeaks (Ioo (-1) 1) (gLik rows) N := by
  classical
  let D := {rows : List WRow // rows.length ≤ K ∧ ∀ r ∈ rows, r.Legal}
  have h0 : WRow.Legal ⟨⟨.at 0, .at 0, 1⟩, ⊥, ⊤, ⊥, ⊤⟩ := ⟨⟨trivial, trivial, one_pos⟩, bot_lt_top, bot_lt_top⟩
  have oc : (univ : Set ℝ).OrdConnected := ordConnected_univ
  have all : Built (L := D) univ fun l z => gLik l.1 (tanh z) := by
    refine Built.list_sum (P := WRow.Legal) h0 (φ := fun z q => q.row.n * log (like (tanh z) q.row.one q.row.two
      / like (tanh z) (.range q.l q.r) (.range q.l' q.r'))) (fun r hr => ?_) K (fun l : D => l.1) fun l => l.2
    have a := gauss_built (fun l => (r l).row.one) (fun l => (r l).row.two) (fun l => (hr l).1.1) fun l => (hr l).1.2.1
    have b := gauss_built (fun l => Score.range (r l).l (r l).r) (fun l => Score.range (r l).l' (r l).r')
      (fun l => (hr l).2.1) fun l => (hr l).2.2
    have a0 := fun l z => like_pos (tanh_mem z) (hr l).1.1 (hr l).1.2.1
    have b0 := fun l z => like_pos (tanh_mem z) (s := .range (r l).l (r l).r) (t := .range (r l).l' (r l).r') (hr l).2.1 (hr l).2.2
    exact (Built.const fun l => (r l).row.n).mul ((a.div b fun l z _ => (b0 l z).ne').log oc isOpen_univ fun l z _ =>
      (div_pos (a0 l z) (b0 l z)).ne')
  obtain ⟨N, hN⟩ := all.peaks oc isOpen_univ
  refine ⟨N, fun rows hK hr => (hN ⟨rows, hK, hr⟩).imp (fun k s hs t ht => ?_) fun k S hS => ?_⟩
  · have := k (artanh s) (mem_univ _) (artanh t) (mem_univ _)
    simpa only [tanh_artanh hs, tanh_artanh ht] using this
  · have inj : (S.image artanh).card = S.card := Finset.card_image_of_injOn fun s hs t ht e => by
      have := congrArg tanh e
      rwa [tanh_artanh (hS s hs).1, tanh_artanh (hS t ht).1] at this
    rw [← inj]
    refine k _ fun z hz => ⟨mem_univ _, ?_⟩
    obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp hz
    have m := (hS s hs).2.isLocalMax (isOpen_Ioo.mem_nhds (hS s hs).1)
    have c : ContinuousAt tanh (artanh s) := CopulasCovariates.tanh_cont.continuousAt
    have e := tanh_artanh (hS s hs).1
    exact (show IsLocalMax (gLik rows) (tanh (artanh s)) by rw [e]; exact m).comp_continuous c

end Surpyval.CopulasCount

#print axioms Surpyval.CopulasCount.plackett
#print axioms Surpyval.CopulasCount.gauss_count
