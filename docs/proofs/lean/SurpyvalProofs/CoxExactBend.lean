import SurpyvalProofs.CoxVariance
import SurpyvalProofs.DirectSpacingsFit

/-!
# How the chance of exact ties bends

The proof of Theorem 1 of `docs/proofs/cox.rst` for exact ties. With `w` the log of the age of the first survivor, in units of
its mean, and `b j` the log of the rate of the death `j` over that of the survivors together, the chance that all deaths come
first is `∫ e^(-U)`, `U = e^w - w - ∑ log (1 - e^(-e^(w + b j)))`. If the `b j` move along a line of coefficients its log is strictly
concave unless they stand still.
-/

open Real Set Filter Topology MeasureTheory Surpyval.CoxVariance

namespace Surpyval.CoxExactBend

/-! ## The function `h` -/

/-- the page's `h` -/
noncomputable def hlog (y : ℝ) : ℝ := log (1 - exp (-exp y))
/-- its slope, `x / (e^x - 1)`, `x = e^y` -/
noncomputable def h1 (y : ℝ) : ℝ := exp y / (exp (exp y) - 1)
/-- minus its second derivative -/
noncomputable def pp (y : ℝ) : ℝ := h1 y * (exp y + h1 y - 1)

lemma one_sub_pos (y : ℝ) : 0 < 1 - exp (-exp y) := by
  rw [sub_pos, exp_lt_one_iff]; exact neg_lt_zero.mpr (exp_pos y)

lemma expm1_pos (y : ℝ) : 0 < exp (exp y) - 1 := by
  rw [sub_pos]; exact one_lt_exp_iff.mpr (exp_pos y)

lemma hlog_deriv (y : ℝ) : HasDerivAt hlog (h1 y) y := by
  have h := (((hasDerivAt_exp y).fun_neg.exp).const_sub 1).log (one_sub_pos y).ne'
  refine h.congr_deriv ?_
  have h2 := expm1_pos y
  have h3 : exp (exp y) * exp (-exp y) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
  have h4 := one_sub_pos y
  rw [h1, div_eq_div_iff h4.ne' h2.ne']
  linear_combination exp y * h3

lemma h1_deriv (y : ℝ) : HasDerivAt h1 (-pp y) y := by
  have h2 := expm1_pos y
  have h := (hasDerivAt_exp y).div (((hasDerivAt_exp y).exp).sub_const 1) h2.ne'
  refine h.congr_deriv ?_
  rw [pp, h1]; field_simp; ring

lemma h1_pos (y : ℝ) : 0 < h1 y := div_pos (exp_pos y) (expm1_pos y)

lemma h1_le (y : ℝ) : h1 y ≤ 1 := by
  rw [h1, div_le_one (expm1_pos y)]; linarith [add_one_le_exp (exp y)]

lemma pp_pos (y : ℝ) : 0 < pp y := by
  refine mul_pos (h1_pos y) ?_
  set x := exp y with hx
  have hx0 : 0 < x := exp_pos y
  have h2 : 0 < exp x - 1 := expm1_pos y
  have h3 : h1 y = x / (exp x - 1) := rfl
  -- `x e^x > e^x - 1`
  have h4 : x + h1 y - 1 = (x * exp x - (exp x - 1)) / (exp x - 1) := by rw [h3]; field_simp; ring
  rw [h4]
  refine div_pos ?_ h2
  have h5 := add_one_lt_exp (neg_ne_zero.mpr hx0.ne')
  have h6 : exp x * exp (-x) = 1 := by rw [← exp_add, add_neg_cancel, exp_zero]
  nlinarith [exp_pos x]

lemma pp_le (y : ℝ) : pp y ≤ 1 := by
  set x := exp y with hx
  have hx0 : 0 < x := exp_pos y
  have h2 : 0 < exp x - 1 := expm1_pos y
  have h3 : pp y ≤ h1 y * x := by
    rw [pp]; have := h1_le y; have := (h1_pos y).le; gcongr; linarith
  refine h3.trans ?_
  rw [h1, ← hx, div_mul_eq_mul_div, div_le_one h2]
  -- `x² ≤ e^x - 1`
  have h4 := quadratic_le_exp_of_nonneg hx0.le
  have h5 : 1 + x + x ^ 2 / 2 + x ^ 3 / 6 ≤ exp x := by
    have := sum_le_exp_of_nonneg hx0.le 4
    simpa [Finset.sum_range_succ, Nat.factorial] using this
  nlinarith [sq_nonneg (x - 3 / 2), mul_pos hx0 hx0]

lemma h1_cont : Continuous h1 := continuous_iff_continuousAt.mpr fun y => (h1_deriv y).continuousAt
lemma pp_cont : Continuous pp := by unfold pp; have := h1_cont; fun_prop
lemma hlog_cont : Continuous hlog := continuous_iff_continuousAt.mpr fun y => (hlog_deriv y).continuousAt
lemma hlog_neg (y : ℝ) : hlog y ≤ 0 := log_nonpos (one_sub_pos y).le (by linarith [exp_pos (-exp y)])

/-! ## The chance, for given `b` -/

variable {ι : Type*} (D : Finset ι)

/-- the page's `U` -/
noncomputable def U (b : ι → ℝ) (w : ℝ) : ℝ := exp w - w - ∑ j ∈ D, hlog (w + b j)

/-- the chance that all deaths come before the first survivor -/
noncomputable def chance (b : ι → ℝ) : ℝ := ∫ w, exp (-U D b w)

variable {D}

lemma dens_eq (b : ι → ℝ) (w : ℝ) :
    exp (-U D b w) = exp (w - exp w) * ∏ j ∈ D, (1 - exp (-exp (w + b j))) := by
  have : -U D b w = (w - exp w) + ∑ j ∈ D, hlog (w + b j) := by rw [U]; ring
  rw [this, exp_add, exp_sum]
  congr 1
  exact Finset.prod_congr rfl fun j _ => exp_log (one_sub_pos _)

lemma dens_le (b : ι → ℝ) (w : ℝ) : exp (-U D b w) ≤ exp (w - exp w) := by
  refine exp_le_exp.mpr ?_
  rw [U]; have := Finset.sum_nonpos fun j (_ : j ∈ D) => hlog_neg (w + b j); linarith

lemma base_int : Integrable fun w : ℝ => exp (w - exp w) := DirectSpacingsFit.smallest.whole
lemma base_one : ∫ w : ℝ, exp (w - exp w) = 1 := DirectSpacingsFit.smallest.one

lemma U_cont (b : ι → ℝ) : Continuous (U D b) := by
  unfold U
  exact (continuous_exp.sub continuous_id).sub (continuous_finsetSum _ fun j _ =>
    hlog_cont.comp (continuous_id.add continuous_const))

/-- anything bounded times the density has an integral -/
lemma int_mul (b : ι → ℝ) {g : ℝ → ℝ} (hg : Continuous g) {C : ℝ} (hC : ∀ w, |g w| ≤ C) :
    Integrable fun w => g w * exp (-U D b w) := by
  refine (base_int.const_mul C).mono' ((hg.mul (continuous_exp.comp (U_cont b).neg)).aestronglyMeasurable)
    (Eventually.of_forall fun w => ?_)
  rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
  have := dens_le (D := D) b w
  have h0 : 0 ≤ C := (abs_nonneg _).trans (hC w)
  exact mul_le_mul (hC w) this (exp_pos _).le h0

lemma dens_int (b : ι → ℝ) : Integrable fun w => exp (-U D b w) := by
  simpa using int_mul (D := D) b (g := fun _ => 1) continuous_const (C := 1) (by simp)

lemma chance_pos (b : ι → ℝ) : 0 < chance D b := by
  refine (integral_pos_iff_support_of_nonneg (fun w => (exp_pos _).le) (dens_int b)).mpr ?_
  have : Function.support (fun w => exp (-U D b w)) = univ := by ext w; simp
  rw [this]; simp

lemma chance_le_one (b : ι → ℝ) : chance D b ≤ 1 := by
  rw [← base_one]; exact integral_mono (dens_int b) base_int fun w => dens_le b w

/-- The chance is at most the rate of any one death over that of the survivors. -/
lemma chance_le (b : ι → ℝ) {j : ι} (hj : j ∈ D) : chance D b ≤ exp (b j) := by
  classical
  -- `∫ e^w e^(w - e^w) = Γ(2) = 1`
  have h1 : ∀ w, exp (-U D b w) ≤ exp (b j) * (exp w * exp (w - exp w)) := by
    intro w
    rw [dens_eq]
    have h2 : ∏ i ∈ D, (1 - exp (-exp (w + b i))) ≤ exp (w + b j) := by
      rw [← Finset.mul_prod_erase _ _ hj]
      have h3 : 1 - exp (-exp (w + b j)) ≤ exp (w + b j) := by linarith [add_one_le_exp (-exp (w + b j))]
      have h4 : ∏ i ∈ D.erase j, (1 - exp (-exp (w + b i))) ≤ 1 :=
        Finset.prod_le_one₀ (fun i _ => (one_sub_pos _).le) fun i _ => by linarith [exp_pos (-exp (w + b i))]
      have h5 : 0 ≤ ∏ i ∈ D.erase j, (1 - exp (-exp (w + b i))) := Finset.prod_nonneg fun i _ => (one_sub_pos _).le
      calc _ ≤ exp (w + b j) * 1 := mul_le_mul h3 h4 h5 (exp_pos _).le
        _ = _ := mul_one _
    calc _ ≤ exp (w - exp w) * exp (w + b j) := by gcongr
      _ = _ := by rw [exp_add]; ring
  -- `(-(1 + e^w) e^(-e^w))' = e^(2w) e^(-e^w)`
  have hd : ∀ w, HasDerivAt (fun w => -((1 + exp w) * exp (-exp w))) (exp w * exp (w - exp w)) w := by
    intro w
    have := (((hasDerivAt_exp w).const_add 1).mul ((hasDerivAt_exp w).fun_neg.exp)).neg
    refine this.congr_deriv ?_
    rw [sub_eq_add_neg, exp_add]; ring
  have lim1 : Tendsto (fun w => -((1 + exp w) * exp (-exp w))) atTop (𝓝 0) := by
    have h2 : Tendsto (fun x : ℝ => (1 + x) * exp (-x)) atTop (𝓝 0) := by
      have a1 := tendsto_exp_neg_atTop_nhds_zero
      have a2 := tendsto_pow_mul_exp_neg_atTop_nhds_zero 1
      simp only [pow_one] at a2
      have := a1.add a2
      simp only [add_zero] at this
      exact this.congr fun x => by ring
    simpa using (h2.comp tendsto_exp_atTop).neg
  have lim2 : Tendsto (fun w => -((1 + exp w) * exp (-exp w))) atBot (𝓝 (-1)) := by
    have h2 : Continuous fun x : ℝ => -((1 + x) * exp (-x)) := by fun_prop
    have h3 : -((1 + 0) * exp (-0)) = (-1 : ℝ) := by simp
    have h4 := (h2.tendsto 0).comp tendsto_exp_atBot
    rw [h3] at h4; exact h4
  have hi : Integrable fun w : ℝ => exp w * exp (w - exp w) := by
    rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ))]
    refine IntegrableOn.union ?_ (integrableOn_Ioi_deriv_of_nonneg' (fun w _ => hd w) (fun w _ => by positivity) lim1)
    refine base_int.integrableOn.mono' (Continuous.aestronglyMeasurable (by fun_prop)) ?_
    filter_upwards [ae_restrict_mem measurableSet_Iic] with w hw
    rw [norm_of_nonneg (by positivity)]
    have : exp w ≤ 1 := exp_le_one_iff.mpr hw
    nlinarith [exp_pos (w - exp w)]
  have h2 : ∫ w : ℝ, exp w * exp (w - exp w) = 1 := by
    rw [integral_of_hasDerivAt_of_tendsto hd hi lim2 lim1]; norm_num
  calc chance D b ≤ ∫ w, exp (b j) * (exp w * exp (w - exp w)) := integral_mono (dens_int b) (hi.const_mul _) h1
    _ = exp (b j) := by rw [integral_const_mul, h2, mul_one]

/-- More of each rate, more of the chance. -/
lemma chance_mono {b b' : ι → ℝ} (h : ∀ j ∈ D, b j ≤ b' j) : chance D b ≤ chance D b' := by
  refine integral_mono (dens_int b) (dens_int b') fun w => ?_
  rw [dens_eq, dens_eq]
  refine mul_le_mul_of_nonneg_left ?_ (exp_pos _).le
  refine Finset.prod_le_prod₀ (fun j _ => (one_sub_pos _).le) fun j hj => ?_
  have := h j hj
  gcongr

/-! ## Along a line -/

section line
variable {b b1 b2 : ℝ → ι → ℝ}

/-- the slope of `-U` in `s` -/
noncomputable def slopeOf (D : Finset ι) (b b1 : ℝ → ι → ℝ) (s w : ℝ) : ℝ := ∑ j ∈ D, h1 (w + b s j) * b1 s j

/-- and its slope in `s` -/
noncomputable def slopeOf' (D : Finset ι) (b b1 b2 : ℝ → ι → ℝ) (s w : ℝ) : ℝ :=
  ∑ j ∈ D, (-pp (w + b s j) * b1 s j ^ 2 + h1 (w + b s j) * b2 s j)

/-- What is asked of the way: two slopes, the second continuous. -/
structure Way (D : Finset ι) (b b1 b2 : ℝ → ι → ℝ) : Prop where
  first : ∀ j ∈ D, ∀ s, HasDerivAt (fun s => b s j) (b1 s j) s
  second : ∀ j ∈ D, ∀ s, HasDerivAt (fun s => b1 s j) (b2 s j) s
  cont : ∀ j ∈ D, Continuous fun s => b2 s j

lemma dens_moves (h : Way D b b1 b2) (s w : ℝ) :
    HasDerivAt (fun s => exp (-U D (b s) w)) (slopeOf D b b1 s w * exp (-U D (b s) w)) s := by
  have h2 : HasDerivAt (fun s => U D (b s) w) (-slopeOf D b b1 s w) s := by
    have h3 : HasDerivAt (fun s => ∑ j ∈ D, hlog (w + b s j)) (slopeOf D b b1 s w) s :=
      HasDerivAt.fun_sum fun j hj => (hlog_deriv _).comp s ((h.first j hj s).const_add w)
    exact h3.const_sub _
  exact (h2.fun_neg.exp).congr_deriv (by ring)

lemma slope_moves (h : Way D b b1 b2) (s w : ℝ) :
    HasDerivAt (fun s => slopeOf D b b1 s w) (slopeOf' D b b1 b2 s w) s := by
  refine HasDerivAt.fun_sum fun j hj => ?_
  exact (((h1_deriv _).comp s ((h.first j hj s).const_add w)).mul (h.second j hj s)).congr_deriv (by
    simp only [Function.comp]; ring)

/-- near any `s` the slopes are held by one number, for every `w` -/
lemma held_near (h : Way D b b1 b2) (s : ℝ) : ∃ C : ℝ, 0 ≤ C ∧ ∀ s' ∈ Metric.closedBall s 1, ∀ w,
    |slopeOf D b b1 s' w| ≤ C ∧ |slopeOf D b b1 s' w ^ 2 + slopeOf' D b b1 b2 s' w| ≤ C := by
  have c1 : Continuous fun s => ∑ j ∈ D, |b1 s j| := continuous_finsetSum _ fun j hj =>
    (continuous_iff_continuousAt.mpr fun s => (h.second j hj s).continuousAt).abs
  have c2 : Continuous fun s => ∑ j ∈ D, (b1 s j ^ 2 + |b2 s j|) := continuous_finsetSum _ fun j hj =>
    ((continuous_iff_continuousAt.mpr fun s => (h.second j hj s).continuousAt).pow 2).add (h.cont j hj).abs
  obtain ⟨C1, h1'⟩ := ((isCompact_closedBall s 1).image c1).bddAbove
  obtain ⟨C2, h2'⟩ := ((isCompact_closedBall s 1).image c2).bddAbove
  have p1 : ∀ s' ∈ Metric.closedBall s 1, ∑ j ∈ D, |b1 s' j| ≤ C1 := fun s' hs => h1' ⟨s', hs, rfl⟩
  have p2 : ∀ s' ∈ Metric.closedBall s 1, ∑ j ∈ D, (b1 s' j ^ 2 + |b2 s' j|) ≤ C2 := fun s' hs => h2' ⟨s', hs, rfl⟩
  have hs0 : s ∈ Metric.closedBall s 1 := Metric.mem_closedBall_self zero_le_one
  have n1 : 0 ≤ C1 := (Finset.sum_nonneg fun j _ => abs_nonneg _).trans (p1 s hs0)
  have n2 : 0 ≤ C2 := (Finset.sum_nonneg fun j _ => by positivity).trans (p2 s hs0)
  have q1 : ∀ s' ∈ Metric.closedBall s 1, ∀ w, |slopeOf D b b1 s' w| ≤ C1 := fun s' hs w => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun j _ => ?_).trans (p1 s' hs))
    rw [abs_mul, abs_of_pos (h1_pos _)]
    exact mul_le_of_le_one_left (abs_nonneg _) (h1_le _)
  have q2 : ∀ s' ∈ Metric.closedBall s 1, ∀ w, |slopeOf' D b b1 b2 s' w| ≤ C2 := fun s' hs w => by
    refine (Finset.abs_sum_le_sum_abs _ _).trans ((Finset.sum_le_sum fun j _ => ?_).trans (p2 s' hs))
    refine (abs_add_le _ _).trans (add_le_add ?_ ?_)
    · rw [abs_mul, abs_neg, abs_of_pos (pp_pos _), abs_of_nonneg (sq_nonneg _)]
      exact mul_le_of_le_one_left (sq_nonneg _) (pp_le _)
    · rw [abs_mul, abs_of_pos (h1_pos _)]
      exact mul_le_of_le_one_left (abs_nonneg _) (h1_le _)
  refine ⟨C1 + C1 ^ 2 + C2, by positivity, fun s' hs w => ⟨?_, ?_⟩⟩
  · have := q1 s' hs w; nlinarith [sq_nonneg C1]
  · refine (abs_add_le _ _).trans ?_
    have h3 : |slopeOf D b b1 s' w ^ 2| ≤ C1 ^ 2 := by
      rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (q1 s' hs w) 2
    linarith [q2 s' hs w]

lemma slope_cont (s : ℝ) : Continuous (slopeOf D b b1 s) := by
  unfold slopeOf
  exact continuous_finsetSum _ fun j _ => (h1_cont.comp (continuous_id.add continuous_const)).mul continuous_const

lemma slope'_cont (s : ℝ) : Continuous (slopeOf' D b b1 b2 s) := by
  unfold slopeOf'
  exact continuous_finsetSum _ fun j _ =>
    (((pp_cont.comp (continuous_id.add continuous_const)).neg).mul continuous_const).add
      ((h1_cont.comp (continuous_id.add continuous_const)).mul continuous_const)

/-- The first slope of the chance, under the integral sign. -/
lemma chance_deriv (h : Way D b b1 b2) (s : ℝ) :
    HasDerivAt (fun s => chance D (b s)) (∫ w, slopeOf D b b1 s w * exp (-U D (b s) w)) s := by
  obtain ⟨C, hC0, hC⟩ := held_near h s
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume) (F := fun s w => exp (-U D (b s) w))
    (F' := fun s w => slopeOf D b b1 s w * exp (-U D (b s) w)) (bound := fun w => C * exp (w - exp w))
    (Metric.closedBall_mem_nhds s one_pos) (Eventually.of_forall fun s' => (dens_int (b s')).aestronglyMeasurable)
    (dens_int (b s)) ((slope_cont s).mul (continuous_exp.comp (U_cont (b s)).neg)).aestronglyMeasurable ?_
    (base_int.const_mul C) (Eventually.of_forall fun w s' _ => dens_moves h s' w)).2
  refine Eventually.of_forall fun w s' hs' => ?_
  rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
  exact mul_le_mul (hC s' hs' w).1 (dens_le _ w) (exp_pos _).le hC0

/-- And the second. -/
lemma chance_deriv2 (h : Way D b b1 b2) (s : ℝ) :
    HasDerivAt (fun s => ∫ w, slopeOf D b b1 s w * exp (-U D (b s) w))
      (∫ w, (slopeOf D b b1 s w ^ 2 + slopeOf' D b b1 b2 s w) * exp (-U D (b s) w)) s := by
  obtain ⟨C, hC0, hC⟩ := held_near h s
  have hs0 : s ∈ Metric.closedBall s 1 := Metric.mem_closedBall_self zero_le_one
  refine (hasDerivAt_integral_of_dominated_loc_of_deriv_le (μ := volume)
    (F := fun s w => slopeOf D b b1 s w * exp (-U D (b s) w))
    (F' := fun s w => (slopeOf D b b1 s w ^ 2 + slopeOf' D b b1 b2 s w) * exp (-U D (b s) w))
    (bound := fun w => C * exp (w - exp w)) (Metric.closedBall_mem_nhds s one_pos)
    (Eventually.of_forall fun s' => ((slope_cont s').mul (continuous_exp.comp (U_cont (b s')).neg)).aestronglyMeasurable)
    (int_mul (b s) (slope_cont s) fun w => (hC s hs0 w).1)
    ((((slope_cont s).pow 2).add (slope'_cont s)).mul (continuous_exp.comp (U_cont (b s)).neg)).aestronglyMeasurable ?_
    (base_int.const_mul C) (Eventually.of_forall fun w s' _ =>
      ((slope_moves h s' w).mul (dens_moves h s' w)).congr_deriv (by ring))).2
  refine Eventually.of_forall fun w s' hs' => ?_
  rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
  exact mul_le_mul (hC s' hs' w).2 (dens_le _ w) (exp_pos _).le hC0

/-- The setting of Lemma D at one `s`. -/
lemma setting (hD : D.Nonempty) (h : Way D b b1 b2) (s : ℝ) : ∃ M, Setting (U D (b s)) (fun w => exp w - 1 - ∑ j ∈ D, h1 (w + b s j))
    (fun w => exp w + ∑ j ∈ D, pp (w + b s j)) (slopeOf D b b1 s) (fun w => -∑ j ∈ D, pp (w + b s j) * b1 s j) M ∧
    ∀ w, (-∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 / (exp w + ∑ j ∈ D, pp (w + b s j)) ≤
      (∑ j ∈ D, pp (w + b s j)) * (∑ j ∈ D, pp (w + b s j) * b1 s j ^ 2) / (exp w + ∑ j ∈ D, pp (w + b s j)) := by
  obtain ⟨C, hC0, hC⟩ := held_near h s
  have hs0 : s ∈ Metric.closedBall s 1 := Metric.mem_closedBall_self zero_le_one
  have shift : ∀ (j : ι) (w : ℝ), HasDerivAt (fun w => w + b s j) 1 w := fun j w => (hasDerivAt_id w).add_const _
  have pos : ∀ w, 0 < exp w + ∑ j ∈ D, pp (w + b s j) := fun w =>
    add_pos_of_pos_of_nonneg (exp_pos w) (Finset.sum_nonneg fun j _ => (pp_pos _).le)
  -- Cauchy and Schwarz
  have cs : ∀ w, (∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 ≤
      (∑ j ∈ D, pp (w + b s j)) * ∑ j ∈ D, pp (w + b s j) * b1 s j ^ 2 := fun w =>
    Finset.sum_sq_le_sum_mul_sum_of_sq_le_mul _ (fun j _ => (pp_pos _).le)
      (fun j _ => mul_nonneg (pp_pos _).le (sq_nonneg _)) fun j _ => le_of_eq (by ring)
  have c2 : Continuous fun w => exp w + ∑ j ∈ D, pp (w + b s j) :=
    continuous_exp.add (continuous_finsetSum _ fun j _ => pp_cont.comp (continuous_id.add continuous_const))
  have cf1 : Continuous fun w => -∑ j ∈ D, pp (w + b s j) * b1 s j :=
    (continuous_finsetSum _ fun j _ => (pp_cont.comp (continuous_id.add continuous_const)).mul continuous_const).neg
  refine ⟨C, ⟨?_, ?_, pos, c2, ?_, ?_, dens_int (b s), ?_, cf1, fun w => (hC s hs0 w).1, ?_⟩, fun w => ?_⟩
  · intro w
    have h3 : HasDerivAt (fun w => ∑ j ∈ D, hlog (w + b s j)) (∑ j ∈ D, h1 (w + b s j)) w :=
      HasDerivAt.fun_sum fun j _ => ((hlog_deriv _).comp w (shift j w)).congr_deriv (mul_one _)
    exact ((hasDerivAt_exp w).sub (hasDerivAt_id w)).sub h3
  · intro w
    have h3 : HasDerivAt (fun w => ∑ j ∈ D, h1 (w + b s j)) (∑ j ∈ D, -pp (w + b s j)) w :=
      HasDerivAt.fun_sum fun j _ => ((h1_deriv _).comp w (shift j w)).congr_deriv (mul_one _)
    exact (((hasDerivAt_exp w).sub_const 1).sub h3).congr_deriv (by rw [Finset.sum_neg_distrib]; ring)
  · refine ⟨-1, ?_⟩
    have h3 : 0 ≤ ∑ j ∈ D, h1 (-1 + b s j) := Finset.sum_nonneg fun j _ => (h1_pos _).le
    have h4 : exp (-1 : ℝ) < 1 := exp_lt_one_iff.mpr (by norm_num)
    linarith
  · refine ⟨log (D.card + 2), ?_⟩
    have h3 : ∑ j ∈ D, h1 (log (D.card + 2) + b s j) ≤ D.card := by
      calc _ ≤ ∑ _j ∈ D, (1 : ℝ) := Finset.sum_le_sum fun j _ => h1_le _
        _ = _ := by simp
    rw [exp_log (by positivity)]; linarith
  · intro w
    have h3 : HasDerivAt (slopeOf D b b1 s) (∑ j ∈ D, -pp (w + b s j) * b1 s j) w :=
      HasDerivAt.fun_sum fun j _ => (((h1_deriv _).comp w (shift j w)).mul_const _).congr_deriv (by ring)
    exact h3.congr_deriv (by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun j _ => by ring)
  · refine int_mul (b s) (g := fun w => (-∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 / (exp w + ∑ j ∈ D, pp (w + b s j)))
      ((cf1.pow 2).div c2 fun w => (pos w).ne') (C := ∑ j ∈ D, b1 s j ^ 2) fun w => ?_
    rw [neg_sq, abs_of_nonneg (div_nonneg (sq_nonneg _) (pos w).le), div_le_iff₀ (pos w)]
    refine (cs w).trans ?_
    have h3 : ∑ j ∈ D, pp (w + b s j) * b1 s j ^ 2 ≤ ∑ j ∈ D, b1 s j ^ 2 :=
      Finset.sum_le_sum fun j _ => mul_le_of_le_one_left (sq_nonneg _) (pp_le _)
    have h4 : 0 ≤ ∑ j ∈ D, pp (w + b s j) := Finset.sum_nonneg fun j _ => (pp_pos _).le
    have h5 : 0 ≤ ∑ j ∈ D, b1 s j ^ 2 := Finset.sum_nonneg fun j _ => sq_nonneg _
    calc _ ≤ (∑ j ∈ D, pp (w + b s j)) * ∑ j ∈ D, b1 s j ^ 2 := by gcongr
      _ ≤ (exp w + ∑ j ∈ D, pp (w + b s j)) * ∑ j ∈ D, b1 s j ^ 2 := by gcongr; linarith [exp_pos w]
      _ = _ := mul_comm _ _
  · rw [neg_sq]
    exact div_le_div_of_nonneg_right (cs w) (pos w).le

/-- **Theorem 1** of cox.rst for exact ties, along a line: where the second slopes of the `b j` are all minus one number
`V ≥ 0`, the second derivative of the log of the chance is below 0 unless `V = 0` and no `b j` moves. -/
theorem log_chance_bends (hD : D.Nonempty) (h : Way D b b1 b2) {V : ℝ → ℝ} (hV : ∀ s, 0 ≤ V s)
    (hb : ∀ s, ∀ j ∈ D, b2 s j = -V s) : ∃ g1 g2 : ℝ → ℝ, ∀ s,
      HasDerivAt (fun s => log (chance D (b s))) (g1 s) s ∧ HasDerivAt g1 (g2 s) s ∧
        ((0 < V s ∨ ∃ j ∈ D, b1 s j ≠ 0) → g2 s < 0) := by
  set P : ℝ → ℝ := fun s => chance D (b s) with hP
  set P1 : ℝ → ℝ := fun s => ∫ w, slopeOf D b b1 s w * exp (-U D (b s) w) with hP1
  set P2 : ℝ → ℝ := fun s => ∫ w, (slopeOf D b b1 s w ^ 2 + slopeOf' D b b1 b2 s w) * exp (-U D (b s) w) with hP2
  have pos : ∀ s, 0 < P s := fun s => chance_pos _
  refine ⟨fun s => P1 s / P s, fun s => (P2 s * P s - P1 s * P1 s) / P s ^ 2, fun s =>
    ⟨(chance_deriv h s).log (pos s).ne', (chance_deriv2 h s).div (chance_deriv h s) (pos s).ne', fun hne => ?_⟩⟩
  refine div_neg_of_neg_of_pos ?_ (pow_pos (pos s) 2)
  obtain ⟨C, hC0, hC⟩ := held_near h s
  have hs0 : s ∈ Metric.closedBall s 1 := Metric.mem_closedBall_self zero_le_one
  obtain ⟨M, hset, hcs⟩ := setting hD h s
  set F := slopeOf D b b1 s with hF
  set F' := slopeOf' D b b1 b2 s with hF'
  set E : ℝ → ℝ := fun w => exp (-U D (b s) w) with hE
  set m := P1 s / P s with hm
  have cF := slope_cont (D := D) (b := b) (b1 := b1) s
  have cF' := slope'_cont (D := D) (b := b) (b1 := b1) (b2 := b2) s
  have iF : Integrable fun w => F w * E w := int_mul (b s) cF fun w => (hC s hs0 w).1
  have iE : Integrable E := dens_int (b s)
  have iF2 : Integrable fun w => F w ^ 2 * E w := int_mul (b s) (cF.pow 2) (C := C ^ 2) fun w => by
    rw [abs_pow]; exact pow_le_pow_left₀ (abs_nonneg _) (hC s hs0 w).1 2
  have iAll : Integrable fun w => (F w ^ 2 + F' w) * E w :=
    int_mul (b s) ((cF.pow 2).add cF') fun w => (hC s hs0 w).2
  have iF' : Integrable fun w => F' w * E w := by
    refine (iAll.sub iF2).congr (Eventually.of_forall fun w => ?_)
    simp only [Pi.sub_apply]; ring
  -- `F` about its mean
  have hmean : ∫ w, (F w - m) * E w = 0 := by
    have h2 : (fun w => (F w - m) * E w) = fun w => F w * E w - m * E w := by funext w; ring
    rw [h2, integral_sub iF (iE.const_mul m), integral_const_mul]
    show P1 s - m * P s = 0
    rw [hm, div_mul_cancel₀ _ (pos s).ne', sub_self]
  have hvar := hset.cox_variance hmean
  have h3 : ∫ w, (F w - m) ^ 2 * E w = (∫ w, F w ^ 2 * E w) - P1 s * P1 s / P s := by
    have h2 : (fun w => (F w - m) ^ 2 * E w) = fun w => (F w ^ 2 * E w - 2 * m * (F w * E w)) + m ^ 2 * E w := by
      funext w; ring
    have h4 := integral_add (iF2.sub (iF.const_mul (2 * m))) (iE.const_mul (m ^ 2))
    have h5 := integral_sub iF2 (iF.const_mul (2 * m))
    simp only [Pi.sub_apply] at h4
    rw [h2, h4, h5, integral_const_mul, integral_const_mul]
    show _ - 2 * m * P1 s + m ^ 2 * P s = _
    rw [hm]; have := (pos s).ne'; field_simp; ring
  have h4 : P2 s = (∫ w, F w ^ 2 * E w) + ∫ w, F' w * E w := by
    show ∫ w, (F w ^ 2 + F' w) * E w = _
    rw [← integral_add iF2 iF']; congr 1; funext w; ring
  -- what is left is below 0 at every `w`
  have key : (∫ w, (-∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 / (exp w + ∑ j ∈ D, pp (w + b s j)) * E w) +
      ∫ w, F' w * E w < 0 := by
    rw [← integral_add hset.finite iF']
    have hneg : ∀ w, (-∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 / (exp w + ∑ j ∈ D, pp (w + b s j)) * E w + F' w * E w < 0 := by
      intro w
      rw [← add_mul]
      refine mul_neg_of_neg_of_pos ?_ (exp_pos _)
      set S1 := ∑ j ∈ D, pp (w + b s j) with hS1
      set S2 := ∑ j ∈ D, pp (w + b s j) * b1 s j ^ 2 with hS2
      set S3 := ∑ j ∈ D, h1 (w + b s j) with hS3
      have p1 : 0 ≤ S1 := Finset.sum_nonneg fun j _ => (pp_pos _).le
      have p2 : 0 ≤ S2 := Finset.sum_nonneg fun j _ => mul_nonneg (pp_pos _).le (sq_nonneg _)
      have p3 : 0 < S3 := Finset.sum_pos (fun j _ => h1_pos _) hD
      have e1 : F' w = -S2 - V s * S3 := by
        show ∑ j ∈ D, (-pp (w + b s j) * b1 s j ^ 2 + h1 (w + b s j) * b2 s j) = _
        rw [hS2, hS3, Finset.mul_sum, ← Finset.sum_neg_distrib, ← Finset.sum_sub_distrib]
        exact Finset.sum_congr rfl fun j hj => by rw [hb s j hj]; ring
      have h5 := hcs w
      have hx := exp_pos w
      have e2 : S1 * S2 / (exp w + S1) = S2 - exp w / (exp w + S1) * S2 := by field_simp; ring
      rw [← hS1, ← hS2, e2] at h5
      have h6 : 0 < exp w / (exp w + S1) * S2 + V s * S3 := by
        rcases hne with hv | ⟨j, hj, hjne⟩
        · have : 0 < V s * S3 := mul_pos hv p3
          have : 0 ≤ exp w / (exp w + S1) * S2 := by positivity
          linarith
        · have h7 : 0 < S2 := Finset.sum_pos' (fun j _ => mul_nonneg (pp_pos _).le (sq_nonneg _))
            ⟨j, hj, mul_pos (pp_pos _) (by positivity)⟩
          have h8 : 0 < exp w / (exp w + S1) * S2 := by positivity
          have : 0 ≤ V s * S3 := mul_nonneg (hV s) p3.le
          linarith
      rw [e1]; linarith
    have h5 : 0 < ∫ w, -((-∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 / (exp w + ∑ j ∈ D, pp (w + b s j)) * E w + F' w * E w) := by
      refine (integral_pos_iff_support_of_nonneg (fun w => (neg_pos.mpr (hneg w)).le) (hset.finite.add iF').neg).mpr ?_
      have : Function.support (fun w => -((-∑ j ∈ D, pp (w + b s j) * b1 s j) ^ 2 /
          (exp w + ∑ j ∈ D, pp (w + b s j)) * E w + F' w * E w)) = univ := by
        ext w; simp only [Function.mem_support, mem_univ, iff_true]; exact (neg_pos.mpr (hneg w)).ne'
      rw [this]; simp
    rw [integral_neg] at h5; linarith
  have h6 : P2 s - P1 s * P1 s / P s < 0 := by rw [h4]; linarith
  have h7 : P2 s * P s - P1 s * P1 s = (P2 s - P1 s * P1 s / P s) * P s := by
    have := (pos s).ne'; field_simp
  rw [h7]; exact mul_neg_of_neg_of_pos h6 (pos s)

end line

end Surpyval.CoxExactBend

#print axioms Surpyval.CoxExactBend.log_chance_bends
#print axioms Surpyval.CoxExactBend.chance_le
