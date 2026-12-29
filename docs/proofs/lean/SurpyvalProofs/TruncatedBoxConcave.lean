import SurpyvalProofs.TruncatedBox
import SurpyvalProofs.TruncatedLimitsRight

/-!
# The ceiling of a box from concavity

For **Theorem 12** of `docs/proofs/truncated.rst`: (3) of "The ceiling of a box", and the numbers of chart 1 for it.

In `(a, b)` what a row's own part adds is concave (`log_range_concave`, `log_density_concave`), so a row bends up at most as minus the log of its window's chance does. `window_bend` is the second derivative of that, written out with the
density and its slope at the two ends as the code does, and (3), its bound: `(da / a)²` and the mean of `|h''| dz²` in the window. `mean_bend_smallest` is the page's `exp z_l + 1` for the smallest value's law; for the other two `|h''|` is
at most 1 and 1/2. `live_bend_*` and `below_bend_smallest` are the bounds for a window with one limit. `concave_ceiling` puts it together.
-/

open Real Set MeasureTheory

namespace Surpyval.TruncatedBoxConcave

open GeneralLogConcave

variable {F g ψ χ : ℝ → ℝ}

/-- The place of an age `y` in the law, and how fast it moves along the step `(da, db)`. -/
def place (a b y : ℝ) : ℝ := a * y + b

/-- The chance of the window `[l, r]`, its first and its second derivative along the step `(da, db)`. -/
noncomputable def P (F : ℝ → ℝ) (a b l r : ℝ) : ℝ := F (place a b r) - F (place a b l)
noncomputable def P₁ (g : ℝ → ℝ) (a b l r da db : ℝ) : ℝ := g (place a b r) * place da db r - g (place a b l) * place da db l
noncomputable def P₂ (g ψ : ℝ → ℝ) (a b l r da db : ℝ) : ℝ := g (place a b r) * ψ (place a b r) * place da db r ^ 2 - g (place a b l) * ψ (place a b l) * place da db l ^ 2

lemma place_step (a b da db y s : ℝ) : HasDerivAt (fun s => place (a + s * da) (b + s * db) y) (place da db y) s := by
  unfold place
  exact ((((hasDerivAt_id s).mul_const da).const_add a).mul_const y |>.add (((hasDerivAt_id s).mul_const db).const_add b)).congr_deriv (by ring)

lemma P_step (h : LogConcaveLaw F g ψ) (a b l r da db s : ℝ) : HasDerivAt (fun s => P F (a + s * da) (b + s * db) l r) (P₁ g (a + s * da) (b + s * db) l r da db) s :=
  ((h.density _).comp s (place_step a b da db r s)).sub ((h.density _).comp s (place_step a b da db l s))

lemma P₁_step (h : LogConcaveLaw F g ψ) (a b l r da db s : ℝ) : HasDerivAt (fun s => P₁ g (a + s * da) (b + s * db) l r da db) (P₂ g ψ (a + s * da) (b + s * db) l r da db) s :=
  ((((h.slope _).comp s (place_step a b da db r s)).mul_const (place da db r)).sub (((h.slope _).comp s (place_step a b da db l s)).mul_const (place da db l))).congr_deriv (by unfold P₂; ring)

lemma place_age (a b y : ℝ) : HasDerivAt (place a b) a y := by
  unfold place; simpa using ((hasDerivAt_id y).const_mul a).add_const b

/-- The chance and its two derivatives as integrals over the window: `a g` is the density of the age, `q = da / a + ψ dz` the slope of its log and `χ dz² - (da / a)²` its second derivative. -/
lemma as_integrals (h : LogConcaveLaw F g ψ) (hχ : ∀ z, HasDerivAt ψ (χ z) z) (cχ : Continuous χ) {a b l r da db : ℝ} (ha : a ≠ 0) :
    (∫ y in l..r, a * g (place a b y) = P F a b l r) ∧ (∫ y in l..r, a * g (place a b y) * (da / a + ψ (place a b y) * place da db y) = P₁ g a b l r da db) ∧
      ∫ y in l..r, a * g (place a b y) * (χ (place a b y) * place da db y ^ 2 - (da / a) ^ 2 + (da / a + ψ (place a b y) * place da db y) ^ 2) = P₂ g ψ a b l r da db := by
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun z => (h.slope z).continuousAt
  have cψ : Continuous ψ := continuous_iff_continuousAt.mpr fun z => (hχ z).continuousAt
  have cp : ∀ a b, Continuous (place a b) := fun a b => by unfold place; fun_prop
  have := cp a b; have := cp da db
  refine ⟨?_, ?_, ?_⟩
  · refine intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => ((h.density _).comp y (place_age a b y)).congr_deriv (by ring)) (Continuous.intervalIntegrable (by fun_prop) _ _)
  · refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun y => g (place a b y) * place da db y) (fun y _ => (((h.slope _).comp y (place_age a b y)).mul (place_age da db y)).congr_deriv ?_) (Continuous.intervalIntegrable (by fun_prop) _ _)
    simp only [Function.comp]; field_simp; ring
  · refine intervalIntegral.integral_eq_sub_of_hasDerivAt (f := fun y => g (place a b y) * ψ (place a b y) * place da db y ^ 2)
      (fun y _ => ((((h.slope _).comp y (place_age a b y)).mul ((hχ _).comp y (place_age a b y))).mul ((place_age da db y).pow 2)).congr_deriv ?_) (Continuous.intervalIntegrable (by fun_prop) _ _)
    simp only [Function.comp, Pi.mul_apply, Pi.pow_apply]; field_simp; push_cast; ring

/-- **(3) of "The ceiling of a box".** Minus the log of the window's chance has, along a step, the second derivative `(P₁ / P)² - P₂ / P`, which is at most `(da / a)²` and the mean of `|h''| dz²` in the window. -/
theorem window_bend (h : LogConcaveLaw F g ψ) (hχ : ∀ z, HasDerivAt ψ (χ z) z) (cχ : Continuous χ) {a b l r da db : ℝ} (ha : 0 < a) (hlr : l < r) :
    0 < P F a b l r ∧ (P₁ g a b l r da db / P F a b l r) ^ 2 - P₂ g ψ a b l r da db / P F a b l r ≤ (da / a) ^ 2 + (∫ y in l..r, a * g (place a b y) * (-χ (place a b y) * place da db y ^ 2)) / P F a b l r := by
  obtain ⟨i0, i1, i2⟩ := as_integrals h hχ cχ (b := b) (l := l) (r := r) (da := da) (db := db) ha.ne'
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun z => (h.slope z).continuousAt
  have cψ : Continuous ψ := continuous_iff_continuousAt.mpr fun z => (hχ z).continuousAt
  have cp : ∀ a b, Continuous (place a b) := fun a b => by unfold place; fun_prop
  have := cp a b; have := cp da db
  have pos : 0 < P F a b l r := by
    rw [← i0]
    exact intervalIntegral.intervalIntegral_pos_of_pos (Continuous.intervalIntegrable (by fun_prop) _ _) (fun y => mul_pos ha (h.pos _)) hlr
  refine ⟨pos, ?_⟩
  set p := P F a b l r
  set p1 := P₁ g a b l r da db
  set p2 := P₂ g ψ a b l r da db
  set J := ∫ y in l..r, a * g (place a b y) * (-χ (place a b y) * place da db y ^ 2) with hJ
  -- the variance is not below 0
  have v : 0 ≤ ∫ y in l..r, a * g (place a b y) * (da / a + ψ (place a b y) * place da db y - p1 / p) ^ 2 :=
    intervalIntegral.integral_nonneg hlr.le fun y _ => mul_nonneg (mul_nonneg ha.le (h.pos _).le) (sq_nonneg _)
  have e : ∫ y in l..r, a * g (place a b y) * (da / a + ψ (place a b y) * place da db y - p1 / p) ^ 2 = p2 + J + (da / a) ^ 2 * p - 2 * (p1 / p) * p1 + (p1 / p) ^ 2 * p := by
    have ex : ∀ y, a * g (place a b y) * (da / a + ψ (place a b y) * place da db y - p1 / p) ^ 2 = (a * g (place a b y) * (χ (place a b y) * place da db y ^ 2 - (da / a) ^ 2 + (da / a + ψ (place a b y) * place da db y) ^ 2) +
        a * g (place a b y) * (-χ (place a b y) * place da db y ^ 2)) + (((da / a) ^ 2 + (p1 / p) ^ 2) * (a * g (place a b y)) - 2 * (p1 / p) * (a * g (place a b y) * (da / a + ψ (place a b y) * place da db y))) := fun y => by ring
    simp only [ex]
    rw [intervalIntegral.integral_add (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_add (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _),
      intervalIntegral.integral_sub (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _), intervalIntegral.integral_const_mul ((da / a) ^ 2 + (p1 / p) ^ 2), intervalIntegral.integral_const_mul (2 * (p1 / p)), i0, i1, i2]
    ring
  rw [e] at v
  have e2 : p2 + J + (da / a) ^ 2 * p - 2 * (p1 / p) * p1 + (p1 / p) ^ 2 * p = p * ((da / a) ^ 2 + J / p - ((p1 / p) ^ 2 - p2 / p)) := by field_simp; ring
  rw [e2] at v
  have := nonneg_of_mul_nonneg_right v pos
  linarith

/-! ## The mean of `|h''|` for the three laws, and windows with one limit -/

/-- In chart 1 the mean in (3) is bounded with the highest `|dz|` over the window and the highest `|h''|`, or its mean. -/
theorem mean_bend_flat (h : LogConcaveLaw F g ψ) (hχ : ∀ z, HasDerivAt ψ (χ z) z) (cχ : Continuous χ) {a b l r da db H M : ℝ} (ha : 0 < a) (hlr : l < r) (hH : ∀ z, 0 ≤ -χ z ∧ -χ z ≤ H) (hM : ∀ y ∈ Icc l r, |place da db y| ≤ M) :
    (∫ y in l..r, a * g (place a b y) * (-χ (place a b y) * place da db y ^ 2)) / P F a b l r ≤ H * M ^ 2 := by
  obtain ⟨pos, -⟩ := window_bend h hχ cχ (da := da) (db := db) (b := b) ha hlr
  obtain ⟨i0, -, -⟩ := as_integrals h hχ cχ (b := b) (l := l) (r := r) (da := da) (db := db) ha.ne'
  have cg : Continuous g := continuous_iff_continuousAt.mpr fun z => (h.slope z).continuousAt
  have cp : ∀ a b, Continuous (place a b) := fun a b => by unfold place; fun_prop
  have := cp a b; have := cp da db
  rw [div_le_iff₀ pos, ← i0, ← intervalIntegral.integral_const_mul]
  refine intervalIntegral.integral_mono_on hlr.le (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _) fun y hy => ?_
  have k : place da db y ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; have := hM y hy; gcongr
  have := mul_le_mul (hH (place a b y)).2 k (sq_nonneg _) ((hH (place a b y)).1.trans (hH _).2)
  rw [mul_comm]; exact mul_le_mul_of_nonneg_right this (mul_nonneg ha.le (h.pos _).le)

/-- The smallest value's law: beyond `z_l` the mean of `|h''| = exp z` is `exp z_l + 1` at most. -/
theorem mean_bend_smallest {a b l r da db M : ℝ} (ha : 0 < a) (hlr : l < r) (hM : ∀ y ∈ Icc l r, |place da db y| ≤ M) :
    (∫ y in l..r, a * TruncatedDefinitions.smallest.f (place a b y) * (-(-exp (place a b y)) * place da db y ^ 2)) / P TruncatedDefinitions.smallest.F a b l r ≤ (exp (place a b l) + 1) * M ^ 2 := by
  have cp : ∀ a b, Continuous (place a b) := fun a b => by unfold place; fun_prop
  have := cp a b; have := cp da db
  have lt : place a b l < place a b r := by unfold place; nlinarith
  set x := exp (place a b l) with hx
  set x' := exp (place a b r) with hx'
  have xx : x < x' := exp_lt_exp.mpr lt
  have e0 : P TruncatedDefinitions.smallest.F a b l r = exp (-x) - exp (-x') := by simp only [P, TruncatedDefinitions.smallest]; ring
  have pos : 0 < exp (-x) - exp (-x') := sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg xx))
  -- the mean of `exp z` in closed form
  have e1 : ∫ y in l..r, a * TruncatedDefinitions.smallest.f (place a b y) * exp (place a b y) = (x + 1) * exp (-x) - (x' + 1) * exp (-x') := by
    have d : ∀ y, HasDerivAt (fun y => -((exp (place a b y) + 1) * exp (-exp (place a b y)))) (a * TruncatedDefinitions.smallest.f (place a b y) * exp (place a b y)) y := fun y => by
      have k := (place_age a b y).exp
      exact ((k.add_const 1).mul k.neg.exp).neg.congr_deriv (by simp only [TruncatedDefinitions.smallest, Pi.neg_apply]; ring)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => d y) (Continuous.intervalIntegrable (by simp only [TruncatedDefinitions.smallest]; fun_prop) _ _)]; ring
  rw [e0, div_le_iff₀ pos]
  have M0 : 0 ≤ M ^ 2 := sq_nonneg M
  calc _ ≤ ∫ y in l..r, M ^ 2 * (a * TruncatedDefinitions.smallest.f (place a b y) * exp (place a b y)) := by
        refine intervalIntegral.integral_mono_on hlr.le (Continuous.intervalIntegrable (by simp only [TruncatedDefinitions.smallest]; fun_prop) _ _) (Continuous.intervalIntegrable (by simp only [TruncatedDefinitions.smallest]; fun_prop) _ _) fun y hy => ?_
        have k : place da db y ^ 2 ≤ M ^ 2 := by rw [← sq_abs]; have := hM y hy; gcongr
        have w : 0 ≤ a * TruncatedDefinitions.smallest.f (place a b y) * exp (place a b y) := mul_nonneg (mul_nonneg ha.le (TruncatedDefinitions.smallest.pos _).le) (exp_pos _).le
        nlinarith [mul_le_mul_of_nonneg_left k w]
    _ = M ^ 2 * ((x + 1) * exp (-x) - (x' + 1) * exp (-x')) := by rw [intervalIntegral.integral_const_mul, e1]
    _ ≤ M ^ 2 * ((x + 1) * (exp (-x) - exp (-x'))) := mul_le_mul_of_nonneg_left (by nlinarith [mul_pos (sub_pos.mpr xx) (exp_pos (-x'))]) M0
    _ = _ := by ring

/-- `h''` of the normal law is -1, of the logistic `-2 f`, from `-1/2` to 0; of the smallest value's `-exp z`. -/
lemma bend_normal (z : ℝ) : HasDerivAt (fun z : ℝ => -z) (-1) z := hasDerivAt_neg z

lemma bend_logistic (z : ℝ) : HasDerivAt (fun z => 1 - 2 * TruncatedDefinitions.logistic.F z) (-(2 * TruncatedDefinitions.logistic.f z)) z ∧ 0 ≤ 2 * TruncatedDefinitions.logistic.f z ∧ 2 * TruncatedDefinitions.logistic.f z ≤ 1 / 2 := by
  refine ⟨((TruncatedDefinitions.logistic.deriv z).const_mul 2).const_sub 1, by have := TruncatedDefinitions.logistic.pos z; positivity, ?_⟩
  simp only [TruncatedDefinitions.logistic]
  have := exp_pos (-z)
  rw [← mul_div_assoc, div_le_div_iff₀ (by positivity) (by norm_num)]
  nlinarith [sq_nonneg (1 - exp (-z))]

lemma bend_smallest (z : ℝ) : HasDerivAt (fun z => 1 - exp z) (-exp z) z := (Real.hasDerivAt_exp z).const_sub 1

open TruncatedDefinitions TruncatedRates in
/-- **A window with a start alone:** minus the log of the chance beyond it has the hazard as its slope, and a second derivative of at most 1 (normal), 1/4 (logistic), and `exp z` (smallest value). -/
theorem live_bend (z : ℝ) : (HasDerivAt (haz normal) (hazN z * (hazN z - z)) z ∧ hazN z * (hazN z - z) ≤ 1) ∧ (HasDerivAt (haz logistic) (logistic.f z) z ∧ logistic.f z ≤ 1 / 4) ∧ HasDerivAt (haz smallest) (exp z) z := by
  refine ⟨⟨?_, (hazN_slope z).2.le⟩, ⟨?_, by linarith [(bend_logistic z).2.2]⟩, ?_⟩
  · rw [show haz normal = hazN from funext haz_normal]; exact hasDeriv_hazN z
  · have : haz logistic = logistic.F := funext fun z => by simp only [haz, logistic]; have := exp_pos (-z); field_simp; ring
    rw [this]; exact logistic.deriv z
  · rw [show haz smallest = exp from funext haz_smallest]; exact Real.hasDerivAt_exp z

/-- `2 x (x eˣ - eˣ + 1) ≤ (eˣ - 1)²`. -/
lemma half_bound {x : ℝ} (hx : 0 ≤ x) : 2 * x * (x * exp x - exp x + 1) ≤ (exp x - 1) ^ 2 := by
  have k : ∀ x : ℝ, 0 ≤ x → 0 ≤ exp x - exp (-x) - x - x ^ 2 := by
    have d : ∀ x, HasDerivAt (fun x => exp x - exp (-x) - x - x ^ 2) (exp x + exp (-x) - 1 - 2 * x) x := fun x => ((((Real.hasDerivAt_exp x).fun_sub (hasDerivAt_neg x).exp).fun_sub (hasDerivAt_id x)).fun_sub (hasDerivAt_pow 2 x)).congr_deriv (by simp)
    intro x hx
    have m : MonotoneOn (fun x => exp x - exp (-x) - x - x ^ 2) (Ici 0) := by
      refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
      have hx : 0 ≤ x := interior_subset hx
      rw [(d x).deriv]
      have a := self_le_sinh_iff.mpr (show 0 ≤ x / 2 by linarith)
      rw [sinh_eq] at a
      have e1 : exp x = exp (x / 2) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
      have e2 : exp (-x) = exp (-(x / 2)) ^ 2 := by rw [← exp_nat_mul]; congr 1; push_cast; ring
      have e3 : exp (x / 2) * exp (-(x / 2)) = 1 := by rw [← exp_add]; simp
      have : x ^ 2 ≤ (exp (x / 2) - exp (-(x / 2))) ^ 2 := by gcongr; linarith
      rw [e1, e2]; nlinarith [sq_nonneg (x - 1)]
    have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr hx) hx
    simpa using this
  have d : ∀ x, HasDerivAt (fun x => (exp x - 1) ^ 2 - 2 * x * (x * exp x - exp x + 1)) (2 * exp x * (exp x - exp (-x) - x - x ^ 2)) x := fun x => by
    have e := Real.hasDerivAt_exp x
    refine (((e.sub_const 1).pow 2).fun_sub (((hasDerivAt_id x).const_mul 2).mul ((((hasDerivAt_id x).mul e).fun_sub e).add_const 1))).congr_deriv ?_
    have : exp x * exp (-x) = 1 := by rw [← exp_add]; simp
    simp only [id, Pi.mul_apply]; push_cast; linear_combination 2 * this
  have m : MonotoneOn (fun x => (exp x - 1) ^ 2 - 2 * x * (x * exp x - exp x + 1)) (Ici 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (d x).continuousAt.continuousWithinAt) (fun x _ => (d x).differentiableAt.differentiableWithinAt) fun x hx => ?_
    rw [(d x).deriv]; exact mul_nonneg (by positivity) (k x (interior_subset hx))
  have := m (mem_Ici.mpr le_rfl) (mem_Ici.mpr hx) hx
  simp at this; linarith

open TruncatedDefinitions TruncatedRates in
/-- **A window with an end alone, the smallest value's law:** the slope of the log of the chance before it falls by at most 1/2 a unit. (The other two laws are their own mirror images.) -/
theorem below_bend_smallest (z : ℝ) : ∃ B, HasDerivAt (rev smallest) (-B) z ∧ B ≤ 1 / 2 := by
  set x := exp z with hx
  have x0 : 0 < x := exp_pos z
  have k : 1 < exp x := one_lt_exp_iff.mpr x0
  refine ⟨x * (x * exp x - exp x + 1) / (exp x - 1) ^ 2, ?_, ?_⟩
  · have e : rev smallest = fun z => exp z / (exp (exp z) - 1) := funext fun z => by
      have : 1 < exp (exp z) := one_lt_exp_iff.mpr (exp_pos z)
      simp only [rev, smallest]; rw [exp_neg]; field_simp
    rw [e]
    refine ((Real.hasDerivAt_exp z).div ((Real.hasDerivAt_exp z).exp.sub_const 1) (by linarith)).congr_deriv ?_
    rw [← hx]; ring
  · have := half_bound x0.le
    rw [div_le_iff₀ (by have : 0 < exp x - 1 := by linarith
                        positivity)]
    linarith

/-- **The ceiling of a box from concavity:** a row is a concave function of the step, `u`, and minus the log of its window's chance, `G`, whose second derivative is at most `Q`. -/
theorem concave_ceiling {u u' G G' G'' : ℝ → ℝ} {Q : ℝ} (hu : ConcaveOn ℝ (Icc 0 1) u) (hu' : HasDerivWithinAt u (u' 0) (Icc 0 1) 0) (h1 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt G (G' s) s) (h2 : ∀ s ∈ Icc (0 : ℝ) 1, HasDerivAt G' (G'' s) s)
    (h : ∀ s ∈ Icc (0 : ℝ) 1, G'' s ≤ Q) : u 1 + G 1 ≤ u 0 + G 0 + (u' 0 + G' 0) + Q / 2 := by
  have a := TruncatedBox.rest_above (g := fun s => -G s) (g' := fun s => -G' s) (g'' := fun s => -G'' s) (k := -Q) (fun s hs => (h1 s hs).neg) (fun s hs => (h2 s hs).neg) fun s hs => neg_le_neg (h s hs)
  have b := hu.slope_le_of_hasDerivWithinAt (left_mem_Icc.mpr zero_le_one) (right_mem_Icc.mpr zero_le_one) zero_lt_one hu'
  rw [slope_def_field] at b
  simp only [sub_zero, div_one] at b
  linarith

end Surpyval.TruncatedBoxConcave

#print axioms Surpyval.TruncatedBoxConcave.window_bend
#print axioms Surpyval.TruncatedBoxConcave.mean_bend_flat
#print axioms Surpyval.TruncatedBoxConcave.mean_bend_smallest
#print axioms Surpyval.TruncatedBoxConcave.live_bend
#print axioms Surpyval.TruncatedBoxConcave.below_bend_smallest
#print axioms Surpyval.TruncatedBoxConcave.concave_ceiling
