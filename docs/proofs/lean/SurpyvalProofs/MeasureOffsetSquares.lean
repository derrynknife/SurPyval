import Mathlib

/-!
# A Weibull with an offset fitted by least squares: the box

The definitions of the section "A Weibull with an offset" of `docs/proofs/other_measures.rst` (`how="MSE"`), and its Theorem 40. The chance of failure by the age `x` is
`1 - exp (-((x - γ) / α) ^ β)`, and 0 up to the offset `γ` (`offsetWeibull`). The points are any finite number of ages `x i` up to the last one, `m`, with weights `w i > 0`
and chances `p i` from 0 to 1 (`Points`). Ages can be equal (but see part 4), and can lie before `E`, at it and after it; the offset has to be below `E`. One of the points after `E` is the
pivot `k`.

The coordinates are `b`, `λ` (`l` here) and `s`. With the shares `u i = (m - x i) / (m - E)` (`share`), and `v = u k < 1`, a point has the integral `N` (`N`, with the closed
form `N_closed`), and the chance `G (b - λ N s)` where `s u i < 1` and 0 elsewhere (`chance`). `squaresAt` is `S (b, λ, s)`, and `squares` that of the law itself.

* **Theorem 40, part 1**, `members_are_the_box`: the Weibulls with an offset below `E` are the points of the box, each once, and the chance is the law's at every age;
  `squares_over_the_box`: so is the sum of squares.
* **Part 2**, `side_of_gumbels` and `side_of_offset_E`: the sides `s = 0` and `s = 1` are all Gumbels, and all Weibulls with the offset `E`, each once.
  `sides_are_no_members`: none of these is a Weibull with an offset below `E`. `squares_to_the_sides`: the two limits of `S`; `squares_continuous`: `S` is continuous up to
  the two sides, where `s u i = 1` too.
* **Part 3**, `chance_rises_with_b`, `chance_falls_above` (for `u i > v`), `chance_rises_below` (`u i < v`) and `chance_level` (`u i = v`): which way the chance goes. It does so
  strictly while it is above 0. `offset_chance_between`: over a cell it lies between its values at two corners, where `λ1` can be infinite (`chanceTo`, which is the limit,
  `chance_to_infinity`). `corners_bound`: the lower bound of `S`.
* **Part 4**, `points_at_one_age`, and for the whole sum `squares_together`: the data's own `S` is that of the points taken together (`weightOf`, `meanOf`) and a fixed sum
  (`restOf`). `Points.together`: these are points as before. `ages_in_order`: the ages can be made all different, and in their order.
* **Theorem 41, part 1**, its first sentence: `N_slope` and `N1_slope`, that `N'` and `N''` are the slopes; `N1_closed` and `N2_closed`, their closed forms; `N_rises` and
  `N_falls`, their sign, and that they grow in size with `s`.

All of it is about exact numbers.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetSquares

set_option linter.unusedSectionVars false

/-! ## The law, and the numbers of the page -/

/-- The chance of failure by the age `x` of a Weibull with the offset `γ`, the scale `α` and the shape `β`: `1 - exp (-((x - γ) / α) ^ β)`, and 0 up to the offset. -/
noncomputable def offsetWeibull (γ α β x : ℝ) : ℝ := if x ≤ γ then 0 else 1 - exp (-((x - γ) / α) ^ β)

/-- A Gumbel's chance of failure by the age `x`, with the place `μ` and the scale `σ`: `1 - exp (-exp ((x - μ) / σ))`. -/
noncomputable def gumbel (μ σ x : ℝ) : ℝ := 1 - exp (-exp ((x - μ) / σ))

/-- `G z = 1 - exp (-exp z)`. -/
noncomputable def G (z : ℝ) : ℝ := 1 - exp (-exp z)

/-- `u = (m - x) / (m - E)`: 0 at the last age `m`, 1 at `E`, and more at an age before it. -/
noncomputable def share (E m x : ℝ) : ℝ := (m - x) / (m - E)

/-- `N s = ∫ dt / (1 - s t)` from `v` to `u`. -/
noncomputable def N (v u s : ℝ) : ℝ := ∫ t in v..u, 1 / (1 - s * t)

/-- `N' s = ∫ t / (1 - s t) ^ 2 dt` from `v` to `u`. -/
noncomputable def N1 (v u s : ℝ) : ℝ := ∫ t in v..u, t / (1 - s * t) ^ 2

/-- `N'' s = ∫ 2 t ^ 2 / (1 - s t) ^ 3 dt` from `v` to `u`. -/
noncomputable def N2 (v u s : ℝ) : ℝ := ∫ t in v..u, 2 * t ^ 2 / (1 - s * t) ^ 3

/-- `F (b, λ, s) = G (b - λ N s)` where `s u < 1`, and 0 elsewhere. -/
noncomputable def chance (v u b l s : ℝ) : ℝ := if s * u < 1 then G (b - l * N v u s) else 0

section Basic

variable {v u s b l : ℝ}

lemma G_pos (z : ℝ) : 0 < G z := by rw [G, sub_pos]; exact exp_lt_one_iff.mpr (neg_lt_zero.mpr (exp_pos z))
lemma G_lt_one (z : ℝ) : G z < 1 := by rw [G]; linarith [exp_pos (-exp z)]
lemma G_mono : StrictMono G := fun a b h => by rw [G, G]; linarith [exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr h))]
lemma G_continuous : Continuous G := by unfold G; fun_prop

lemma chance_from_zero : 0 ≤ chance v u b l s := by
  rw [chance]; split_ifs
  exacts [(G_pos _).le, le_rfl]

lemma chance_lt_one : chance v u b l s < 1 := by
  rw [chance]; split_ifs
  exacts [G_lt_one _, one_pos]

lemma chance_in (h : s * u < 1) : chance v u b l s = G (b - l * N v u s) := ite_eq_left h
lemma chance_out (h : 1 ≤ s * u) : chance v u b l s = 0 := ite_eq_right (not_lt.mpr h)

/-! ## The integrals `N`, `N'` and `N''` -/

/-- Between `v` and `u` the number `1 - s t` is above 0. -/
lemma proper_inside (hv : s * v < 1) (hu : s * u < 1) {t : ℝ} (ht : t ∈ uIcc v u) : 0 < 1 - s * t := by
  have c : Convex ℝ {t : ℝ | s * t < 1} := (convex_Iio (1 : ℝ)).linear_preimage (LinearMap.mulLeft ℝ s)
  have := c.ordConnected.uIcc_subset hv hu ht
  simpa using this

/-- An integral of a function that depends on `s` has the integral of the slope as its slope. -/
lemma integral_slope {f f' : ℝ → ℝ → ℝ} {D : Set ℝ} (hD : IsOpen D) (hs : s ∈ D) (hc : ∀ r ∈ D, ContinuousOn (f r) (uIcc v u))
    (hc' : ContinuousOn (Function.uncurry f') (D ×ˢ uIcc v u)) (hd : ∀ r ∈ D, ∀ t ∈ uIcc v u, HasDerivAt (fun r => f r t) (f' r t) r) :
    HasDerivAt (fun r => ∫ t in v..u, f r t) (∫ t in v..u, f' s t) s := by
  obtain ⟨ε, ε0, hε⟩ := Metric.nhds_basis_closedBall.mem_iff.mp (hD.mem_nhds hs)
  obtain ⟨B, hB⟩ := ((isCompact_closedBall s ε).prod isCompact_uIcc).exists_bound_of_continuousOn (hc'.mono (prod_mono hε Subset.rfl))
  have c : ContinuousOn (f' s) (uIcc v u) := hc'.comp (f := fun t => (s, t)) (by fun_prop) fun t ht => ⟨hs, ht⟩
  refine (intervalIntegral.hasDerivAt_integral_of_dominated_loc_of_deriv_le (bound := fun _ => B) (Metric.ball_mem_nhds s ε0) ?_ ((hc s hs).intervalIntegrable)
    c.intervalIntegrable.def'.aestronglyMeasurable ?_ intervalIntegrable_const ?_).2
  · filter_upwards [hD.mem_nhds hs] with r hr
    exact (hc r hr).intervalIntegrable.def'.aestronglyMeasurable
  · exact MeasureTheory.ae_of_all _ fun t ht r hr => hB (r, t) ⟨Metric.ball_subset_closedBall hr, uIoc_subset_uIcc ht⟩
  · exact MeasureTheory.ae_of_all _ fun t ht r hr => hd r (hε (Metric.ball_subset_closedBall hr)) t (uIoc_subset_uIcc ht)

/-- The `s` at which the integrals from `v` to `u` are proper. -/
def Proper (v u : ℝ) : Set ℝ := {s | s * v < 1 ∧ s * u < 1}

lemma proper_open : IsOpen (Proper v u) := by
  change IsOpen ({s : ℝ | s * v < 1} ∩ {s : ℝ | s * u < 1})
  exact (isOpen_lt (by fun_prop) continuous_const).inter (isOpen_lt (by fun_prop) continuous_const)

/-- For `k = 0, 1, ...` the slope of `∫ t ^ k / (1 - s t) ^ (k + 1)` by `s` is `∫ (k + 1) t ^ (k + 1) / (1 - s t) ^ (k + 2)`. -/
lemma power_slope (k : ℕ) (hs : s ∈ Proper v u) :
    HasDerivAt (fun r => ∫ t in v..u, t ^ k / (1 - r * t) ^ (k + 1)) (∫ t in v..u, (k + 1) * t ^ (k + 1) / (1 - s * t) ^ (k + 2)) s := by
  refine integral_slope (f := fun r t => t ^ k / (1 - r * t) ^ (k + 1)) (f' := fun r t => (k + 1) * t ^ (k + 1) / (1 - r * t) ^ (k + 2)) proper_open hs ?_ ?_ ?_
  · intro r hr
    have c1 : Continuous fun t : ℝ => t ^ k := continuous_pow k
    have c2 : Continuous fun t : ℝ => (1 - r * t) ^ (k + 1) := Continuous.pow (by fun_prop) _
    exact c1.continuousOn.div c2.continuousOn fun t ht => pow_ne_zero _ (proper_inside hr.1 hr.2 ht).ne'
  · have c1 : Continuous fun q : ℝ × ℝ => ((k : ℝ) + 1) * q.2 ^ (k + 1) := continuous_const.mul ((continuous_pow (k + 1)).comp continuous_snd)
    have c2 : Continuous fun q : ℝ × ℝ => (1 - q.1 * q.2) ^ (k + 2) := Continuous.pow (by fun_prop) _
    exact c1.continuousOn.div c2.continuousOn fun q hq => pow_ne_zero _ (proper_inside hq.1.1 hq.1.2 hq.2).ne'
  · intro r hr t ht
    have p := (proper_inside hr.1 hr.2 ht).ne'
    have d : HasDerivAt (fun r : ℝ => (1 - r * t) ^ (k + 1)) (((k + 1 : ℕ) : ℝ) * (1 - r * t) ^ k * (-(1 * t))) r :=
      (((hasDerivAt_id r).mul_const t).const_sub 1).pow (k + 1)
    refine ((hasDerivAt_const r (t ^ k)).div d (pow_ne_zero _ p)).congr_deriv ?_
    rw [div_eq_div_iff (pow_ne_zero _ (pow_ne_zero _ p)) (pow_ne_zero _ p)]
    push_cast; ring

/-- **Theorem 41, part 1**: `N'` is the slope of `N` by `s`. -/
theorem N_slope (hv : s * v < 1) (hu : s * u < 1) : HasDerivAt (N v u) (N1 v u s) s := by
  have k := power_slope 0 (v := v) (u := u) ⟨hv, hu⟩
  have e1 : (fun r => ∫ t in v..u, t ^ 0 / (1 - r * t) ^ (0 + 1)) = N v u := by ext r; simp [N]
  have e2 : (∫ t in v..u, (((0 : ℕ) : ℝ) + 1) * t ^ (0 + 1) / (1 - s * t) ^ (0 + 2)) = N1 v u s := by simp [N1]
  rwa [e1, e2] at k

/-- **Theorem 41, part 1**: `N''` is the slope of `N'` by `s`. -/
theorem N1_slope (hv : s * v < 1) (hu : s * u < 1) : HasDerivAt (N1 v u) (N2 v u s) s := by
  have k := power_slope 1 (v := v) (u := u) ⟨hv, hu⟩
  have e1 : (fun r => ∫ t in v..u, t ^ 1 / (1 - r * t) ^ (1 + 1)) = N1 v u := by ext r; simp [N1]
  have e2 : (∫ t in v..u, (((1 : ℕ) : ℝ) + 1) * t ^ (1 + 1) / (1 - s * t) ^ (1 + 2)) = N2 v u s := by simp only [N2]; norm_num
  rwa [e1, e2] at k

/-- At `s = 0` `N` is `u - v`. -/
theorem N_zero : N v u 0 = u - v := by simp [N]

/-- **The closed form** of `N`: `1 / s · log ((1 - s v) / (1 - s u))`. -/
theorem N_closed (h0 : s ≠ 0) (hv : s * v < 1) (hu : s * u < 1) : N v u s = 1 / s * log ((1 - s * v) / (1 - s * u)) := by
  have d : ∀ t ∈ uIcc v u, HasDerivAt (fun t => -(1 / s) * log (1 - s * t)) (1 / (1 - s * t)) t := fun t ht => by
    have p := (proper_inside hv hu ht).ne'
    refine (((((hasDerivAt_id t).const_mul s).const_sub 1).log p).const_mul (-(1 / s))).congr_deriv ?_
    simp only [id]
    field_simp
  rw [N, intervalIntegral.integral_eq_sub_of_hasDerivAt d, log_div (sub_pos.mpr hv).ne' (sub_pos.mpr hu).ne']
  · ring
  · exact (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => (proper_inside hv hu ht).ne').intervalIntegrable

/-- The closed form of `N'`, for an `s` other than 0. -/
theorem N1_closed (h0 : s ≠ 0) (hv : s * v < 1) (hu : s * u < 1) : N1 v u s = 1 / s * (u / (1 - s * u) - v / (1 - s * v) - N v u s) := by
  have d : ∀ t ∈ uIcc v u, HasDerivAt (fun t => 1 / s ^ 2 * (log (1 - s * t) + (1 - s * t)⁻¹)) (t / (1 - s * t) ^ 2) t := fun t ht => by
    have p := (proper_inside hv hu ht).ne'
    have l := ((hasDerivAt_id t).const_mul s).const_sub 1
    refine (((l.log p).add (l.fun_inv p)).const_mul (1 / s ^ 2)).congr_deriv ?_
    simp only [id]
    field_simp; ring
  rw [N_closed h0 hv hu, N1, intervalIntegral.integral_eq_sub_of_hasDerivAt d, log_div (sub_pos.mpr hv).ne' (sub_pos.mpr hu).ne']
  · have := (sub_pos.mpr hv).ne'; have := (sub_pos.mpr hu).ne'
    field_simp; ring
  · exact (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => pow_ne_zero _ (proper_inside hv hu ht).ne').intervalIntegrable

/-- The closed form of `N''`, for an `s` other than 0. -/
theorem N2_closed (h0 : s ≠ 0) (hv : s * v < 1) (hu : s * u < 1) :
    N2 v u s = 1 / s * (u ^ 2 / (1 - s * u) ^ 2 - v ^ 2 / (1 - s * v) ^ 2 - 2 * N1 v u s) := by
  have d : ∀ t ∈ uIcc v u, HasDerivAt (fun t => 1 / s ^ 3 * (((1 - s * t)⁻¹) ^ 2 - 4 * (1 - s * t)⁻¹ - 2 * log (1 - s * t))) (2 * t ^ 2 / (1 - s * t) ^ 3) t := fun t ht => by
    have p := (proper_inside hv hu ht).ne'
    have l := ((hasDerivAt_id t).const_mul s).const_sub 1
    refine (((((l.fun_inv p).pow 2).sub ((l.fun_inv p).const_mul 4)).sub ((l.log p).const_mul 2)).const_mul (1 / s ^ 3)).congr_deriv ?_
    simp only [id] at p ⊢
    push_cast
    have e : t = (1 - (1 - s * t)) / s := by field_simp; ring
    generalize 1 - s * t = y at p e
    rw [e]
    field_simp; ring
  rw [N1_closed h0 hv hu, N_closed h0 hv hu, N2, intervalIntegral.integral_eq_sub_of_hasDerivAt d, log_div (sub_pos.mpr hv).ne' (sub_pos.mpr hu).ne']
  · have := (sub_pos.mpr hv).ne'; have := (sub_pos.mpr hu).ne'
    field_simp; ring
  · exact (ContinuousOn.div (by fun_prop) (by fun_prop) fun t ht => pow_ne_zero _ (proper_inside hv hu ht).ne').intervalIntegrable

/-- At `s = 0`: `N' = (u ^ 2 - v ^ 2) / 2` and `N'' = 2 (u ^ 3 - v ^ 3) / 3`. -/
theorem N_slopes_zero : N1 v u 0 = (u ^ 2 - v ^ 2) / 2 ∧ N2 v u 0 = 2 * (u ^ 3 - v ^ 3) / 3 := by
  constructor
  · simp [N1]
  · simp [N2]; ring

lemma N_turned : N v u s = -N u v s := intervalIntegral.integral_symm _ _
lemma N1_turned : N1 v u s = -N1 u v s := intervalIntegral.integral_symm _ _
lemma N2_turned : N2 v u s = -N2 u v s := intervalIntegral.integral_symm _ _
lemma N_same : N v v s = 0 := intervalIntegral.integral_same
lemma N1_same : N1 v v s = 0 := intervalIntegral.integral_same
lemma N2_same : N2 v v s = 0 := intervalIntegral.integral_same

/-- For `k = 0, 1, ...` and `0 ≤ v < u` the integral of `t ^ k / (1 - s t) ^ (k + 1)` is above 0 and rises with `s`. -/
lemma power_rises (k : ℕ) (hv : 0 ≤ v) (h : v < u) {s r : ℝ} (hs : s * u < 1) (hr : r * u < 1) :
    0 < ∫ t in v..u, t ^ k / (1 - s * t) ^ (k + 1) ∧
      (s < r → ∫ t in v..u, t ^ k / (1 - s * t) ^ (k + 1) < ∫ t in v..u, t ^ k / (1 - r * t) ^ (k + 1)) := by
  have u0 := hv.trans_lt h
  have p : ∀ {s : ℝ}, s * u < 1 → ∀ t ∈ Icc v u, 0 < 1 - s * t := fun {s} hs t ht => by
    have t0 := hv.trans ht.1
    rcases le_total s 0 with k | k
    · linarith [mul_nonneg_of_nonpos_of_nonpos k (neg_nonpos.mpr t0), mul_neg s t]
    · linarith [mul_le_mul_of_nonneg_left ht.2 k]
  have c : ∀ {s : ℝ}, s * u < 1 → ContinuousOn (fun t => t ^ k / (1 - s * t) ^ (k + 1)) (Icc v u) := fun {s} hs => by
    have c1 : Continuous fun t : ℝ => t ^ k := continuous_pow k
    have c2 : Continuous fun t : ℝ => (1 - s * t) ^ (k + 1) := Continuous.pow (by fun_prop) _
    exact c1.continuousOn.div c2.continuousOn fun t ht => pow_ne_zero _ (p hs t ht).ne'
  constructor
  · have k0 := intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt h (f := fun _ => 0) continuousOn_const (c hs)
      (fun t ht => div_nonneg (pow_nonneg (hv.trans ht.1.le) _) (pow_pos (p hs t (Ioc_subset_Icc_self ht)) _).le)
      ⟨u, right_mem_Icc.mpr h.le, div_pos (pow_pos u0 _) (pow_pos (p hs u (right_mem_Icc.mpr h.le)) _)⟩
    simpa using k0
  · intro hsr
    have le : ∀ t ∈ Icc v u, 1 - r * t ≤ 1 - s * t := fun t ht => by linarith [mul_le_mul_of_nonneg_right hsr.le (hv.trans ht.1)]
    refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt h (c hs) (c hr) (fun t ht => ?_) ⟨u, right_mem_Icc.mpr h.le, ?_⟩
    · have ht := Ioc_subset_Icc_self ht
      exact div_le_div_of_nonneg_left (pow_nonneg (hv.trans ht.1) _) (pow_pos (p hr t ht) _) (pow_le_pow_left₀ (p hr t ht).le (le t ht) _)
    · have m := right_mem_Icc.mpr h.le
      refine div_lt_div_of_pos_left (pow_pos u0 _) (pow_pos (p hr u m) _) (pow_lt_pow_left₀ ?_ (p hr u m).le (Nat.succ_ne_zero k))
      linarith [mul_lt_mul_of_pos_right hsr u0]

/-- **The sign of `N`, `N'` and `N''`, and that they grow in size with `s`** (Theorem 40, part 3 and Theorem 41, part 1), for `u > v`: above 0, and rising. -/
theorem N_rises (hv : 0 ≤ v) (h : v < u) {s r : ℝ} (hsr : s < r) (hr : r * u < 1) :
    (0 < N v u s ∧ N v u s < N v u r) ∧ (0 < N1 v u s ∧ N1 v u s < N1 v u r) ∧ 0 < N2 v u s ∧ N2 v u s < N2 v u r := by
  have hs : s * u < 1 := (mul_lt_mul_of_pos_right hsr (hv.trans_lt h)).trans hr
  have a0 := power_rises 0 hv h hs hr
  have a1 := power_rises 1 hv h hs hr
  have a2 := power_rises 2 hv h hs hr
  have e : ∀ s, N2 v u s = 2 * ∫ t in v..u, t ^ 2 / (1 - s * t) ^ (2 + 1) := fun s => by
    rw [N2, ← intervalIntegral.integral_const_mul]
    exact intervalIntegral.integral_congr fun t _ => by change _ = 2 * (t ^ 2 / (1 - s * t) ^ 3); ring
  rw [e, e]
  simp only [pow_zero, zero_add, pow_one, Nat.reduceAdd] at a0 a1 a2
  exact ⟨⟨a0.1, a0.2 hsr⟩, ⟨a1.1, a1.2 hsr⟩, by linarith [a2.1], by linarith [a2.2 hsr]⟩

/-- The same for `u < v`: below 0, and falling. -/
theorem N_falls (hu : 0 ≤ u) (h : u < v) {s r : ℝ} (hsr : s < r) (hr : r * v < 1) :
    (N v u s < 0 ∧ N v u r < N v u s) ∧ (N1 v u s < 0 ∧ N1 v u r < N1 v u s) ∧ N2 v u s < 0 ∧ N2 v u r < N2 v u s := by
  have k := N_rises hu h hsr hr
  rw [N_turned, N_turned (s := r), N1_turned, N1_turned (s := r), N2_turned, N2_turned (s := r)]
  refine ⟨⟨?_, ?_⟩, ⟨?_, ?_⟩, ?_, ?_⟩ <;> linarith [k.1.1, k.1.2, k.2.1.1, k.2.1.2, k.2.2.1, k.2.2.2]

/-! ## The chance over the box -/

/-- Where `s > 0`, `exp z = exp b · ((1 - s u) / (1 - s v)) ^ (λ / s)`. -/
lemma exp_z (h0 : 0 < s) (hv : s * v < 1) (hu : s * u < 1) : exp (b - l * N v u s) = exp b * ((1 - s * u) / (1 - s * v)) ^ (l / s) := by
  have pv := sub_pos.mpr hv
  have pu := sub_pos.mpr hu
  rw [rpow_def_of_pos (div_pos pu pv), ← exp_add, N_closed h0.ne' hv hu, log_div pv.ne' pu.ne', log_div pu.ne' pv.ne']
  congr 1; field_simp; ring

/-- The chance for `0 < s` and `λ > 0` in one formula, past the age at which it becomes 0 too. -/
lemma chance_formula (h0 : 0 < s) (hl : 0 < l) (hv : s * v < 1) :
    chance v u b l s = 1 - exp (-(exp b * (max (1 - s * u) 0 / (1 - s * v)) ^ (l / s))) := by
  rcases lt_or_ge (s * u) 1 with h | h
  · rw [chance_in h, G, exp_z h0 hv h, max_eq_left (sub_pos.mpr h).le]
  · rw [chance_out h, max_eq_right (by linarith), zero_div, zero_rpow (div_pos hl h0).ne']; simp

/-- **The chance is continuous** over the box with its sides `s = 0` and `s = 1`, for `λ > 0`: also where `s u = 1`. -/
theorem chance_continuous (hv0 : 0 ≤ v) (hv : v < 1) : ContinuousOn (fun q : ℝ × ℝ × ℝ => chance v u q.1 q.2.1 q.2.2) {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1} := by
  rintro ⟨b, l, s⟩ ⟨hl, h0, h1⟩
  simp only at hl h0 h1
  have in1 : ∀ {s : ℝ}, 0 ≤ s → s ≤ 1 → s * v < 1 := fun h0 h1 => (mul_le_of_le_one_left hv0 h1).trans_lt hv
  rcases h0.eq_or_lt with rfl | h0
  · refine ContinuousAt.continuousWithinAt ?_
    have n : ContinuousAt (fun q : ℝ × ℝ × ℝ => G (q.1 - q.2.1 * N v u q.2.2)) (b, l, 0) := by
      have c : ContinuousAt (N v u) 0 := (N_slope (v := v) (u := u) (by simp) (by simp)).continuousAt
      have c' : ContinuousAt (fun q : ℝ × ℝ × ℝ => N v u q.2.2) (b, l, 0) := ContinuousAt.comp (f := fun q : ℝ × ℝ × ℝ => q.2.2) (g := N v u) c (by fun_prop)
      exact G_continuous.continuousAt.comp (continuousAt_fst.sub ((by fun_prop : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1) (b, l, 0)).mul c'))
    refine n.congr ?_
    have o : IsOpen {q : ℝ × ℝ × ℝ | q.2.2 * u < 1} := isOpen_lt (by fun_prop) continuous_const
    filter_upwards [o.mem_nhds (show (b, l, (0 : ℝ)) ∈ {q : ℝ × ℝ × ℝ | q.2.2 * u < 1} by simp)] with q hq
    exact (chance_in hq).symm
  · have d : 1 - s * v ≠ 0 := (sub_pos.mpr (in1 h0.le h1)).ne'
    have c : ContinuousAt (fun q : ℝ × ℝ × ℝ => 1 - exp (-(exp q.1 * (max (1 - q.2.2 * u) 0 / (1 - q.2.2 * v)) ^ (q.2.1 / q.2.2)))) (b, l, s) := by
      have c1 : ContinuousAt (fun q : ℝ × ℝ × ℝ => max (1 - q.2.2 * u) 0 / (1 - q.2.2 * v)) (b, l, s) := by
        have t1 : Continuous fun q : ℝ × ℝ × ℝ => max (1 - q.2.2 * u) 0 := by fun_prop
        have t2 : Continuous fun q : ℝ × ℝ × ℝ => 1 - q.2.2 * v := by fun_prop
        exact t1.continuousAt.div t2.continuousAt d
      have c2 : ContinuousAt (fun q : ℝ × ℝ × ℝ => q.2.1 / q.2.2) (b, l, s) := ContinuousAt.div (by fun_prop) (by fun_prop) h0.ne'
      have c3 := c1.rpow c2 (Or.inr (div_pos hl h0))
      have c4 : ContinuousAt (fun q : ℝ × ℝ × ℝ => exp q.1) (b, l, s) := by fun_prop
      exact continuousAt_const.sub (continuous_exp.continuousAt.comp (c4.mul c3).neg)
    refine c.continuousWithinAt.congr_of_eventuallyEq ?_ (chance_formula h0 hl (in1 h0.le h1))
    have o : IsOpen {q : ℝ × ℝ × ℝ | 0 < q.2.2} := isOpen_lt continuous_const (by fun_prop)
    filter_upwards [self_mem_nhdsWithin, mem_nhdsWithin_of_mem_nhds (o.mem_nhds (show (b, l, s) ∈ {q : ℝ × ℝ × ℝ | 0 < q.2.2} from h0))] with q hq hq0
    exact chance_formula hq0 hq.1 (in1 hq.2.1 hq.2.2)

/-- **Theorem 40, part 3, `b`**: the chance rises with `b` (and is 0 for every `b` where `s u ≥ 1`). -/
theorem chance_rises_with_b {b' : ℝ} (h : b ≤ b') : chance v u b l s ≤ chance v u b' l s ∧ (b < b' → s * u < 1 → chance v u b l s < chance v u b' l s) := by
  refine ⟨?_, fun h hu => ?_⟩
  · rw [chance, chance]
    split_ifs
    exacts [G_mono.monotone (by linarith), le_rfl]
  · rw [chance_in hu, chance_in hu]; exact G_mono (by linarith)

/-- **Theorem 40, part 3, a point with `u > v`**: the chance falls as `λ` and as `s` rise (and stays at 0 from `s u = 1` on). -/
theorem chance_falls_above (hv : 0 ≤ v) (h : v < u) {l l' s s' : ℝ} (l0 : 0 ≤ l) (hl : l ≤ l') (hs : s ≤ s') :
    chance v u b l' s' ≤ chance v u b l s ∧ (s * u < 1 → l < l' ∨ s < s' ∧ 0 < l → chance v u b l' s' < chance v u b l s) := by
  have u0 := hv.trans_lt h
  rcases lt_or_ge (s' * u) 1 with hu | hu
  · have hu' : s * u < 1 := (mul_le_mul_of_nonneg_right hs u0.le).trans_lt hu
    have n0 := (power_rises 0 hv h hu' hu).1
    simp only [pow_zero, zero_add, pow_one] at n0
    have n0 : 0 < N v u s := n0
    have n1 : N v u s ≤ N v u s' := by
      rcases hs.eq_or_lt with rfl | hs
      exacts [le_rfl, (N_rises hv h hs hu).1.2.le]
    rw [chance_in hu, chance_in hu']
    refine ⟨G_mono.monotone (sub_le_sub_left (mul_le_mul hl n1 n0.le (l0.trans hl)) _), fun _ k => G_mono (sub_lt_sub_left ?_ _)⟩
    rcases k with k | ⟨k, k'⟩
    · exact (mul_lt_mul_of_pos_right k n0).trans_le (mul_le_mul_of_nonneg_left n1 (l0.trans hl))
    · exact (mul_lt_mul_of_pos_left (N_rises hv h k hu).1.2 k').trans_le (mul_le_mul_of_nonneg_right hl (n0.le.trans n1))
  · rw [chance_out hu]
    exact ⟨chance_from_zero, fun hu' _ => by rw [chance_in hu']; exact G_pos _⟩

/-- **Theorem 40, part 3, a point with `u < v`**: the chance rises with `λ` and with `s`. -/
theorem chance_rises_below (hu : 0 ≤ u) (h : u < v) {l l' s s' : ℝ} (l0 : 0 ≤ l) (s0 : 0 ≤ s) (hl : l ≤ l') (hs : s ≤ s') (hv : s' * v < 1) :
    chance v u b l s ≤ chance v u b l' s' ∧ (l < l' ∨ s < s' ∧ 0 < l → chance v u b l s < chance v u b l' s') := by
  have v0 := hu.trans_lt h
  have hv' : s * v < 1 := (mul_le_mul_of_nonneg_right hs v0.le).trans_lt hv
  have hu1 : s' * u < 1 := (mul_le_mul_of_nonneg_left h.le (s0.trans hs)).trans_lt hv
  have hu2 : s * u < 1 := (mul_le_mul_of_nonneg_left h.le s0).trans_lt hv'
  have n0 := (power_rises 0 hu h hv' hv).1
  simp only [pow_zero, zero_add, pow_one] at n0
  have n0 : 0 < N u v s := n0
  have n1 : N u v s ≤ N u v s' := by
    rcases hs.eq_or_lt with rfl | hs
    exacts [le_rfl, (N_rises hu h hs hv).1.2.le]
  rw [chance_in hu1, chance_in hu2, N_turned, N_turned (s := s'), mul_neg, mul_neg, sub_neg_eq_add, sub_neg_eq_add]
  refine ⟨G_mono.monotone (add_le_add_right (mul_le_mul hl n1 n0.le (l0.trans hl)) _), fun k => G_mono (add_lt_add_right ?_ _)⟩
  rcases k with k | ⟨k, k'⟩
  · exact (mul_lt_mul_of_pos_right k n0).trans_le (mul_le_mul_of_nonneg_left n1 (l0.trans hl))
  · exact (mul_lt_mul_of_pos_left (N_rises hu h k hv).1.2 k').trans_le (mul_le_mul_of_nonneg_right hl (n0.le.trans n1))

/-- **Theorem 40, part 3, a point with `u = v`**, as the pivot: the chance is `G b`. -/
theorem chance_level (hv : s * v < 1) : chance v v b l s = G b := by rw [chance_in hv, N_same, mul_zero, sub_zero]

/-- The chance with a `λ` that can be infinite: with `λ = ∞` it is 0 for `u > v`, 1 for `u < v` and `G b` for `u = v`. -/
noncomputable def chanceTo (v u b : ℝ) (l : WithTop ℝ) (s : ℝ) : ℝ :=
  match l with
  | ⊤ => if v < u then 0 else if u < v then 1 else G b
  | (l : ℝ) => chance v u b l s

lemma chanceTo_top : chanceTo v u b ⊤ s = if v < u then 0 else if u < v then 1 else G b := rfl
lemma chanceTo_coe (l : ℝ) : chanceTo v u b l s = chance v u b l s := rfl

/-- The chance with `λ = ∞` is the limit of that with `λ → ∞`. -/
theorem chance_to_infinity (hv : 0 ≤ v) (hu : 0 ≤ u) (s0 : 0 ≤ s) (h : s * v < 1) : Tendsto (fun l => chance v u b l s) atTop (𝓝 (chanceTo v u b ⊤ s)) := by
  have bot : Tendsto G atBot (𝓝 0) := by
    have k : Tendsto (fun z : ℝ => 1 - exp (-exp z)) atBot (𝓝 (1 - exp (-0))) := tendsto_const_nhds.sub ((continuous_exp.tendsto _).comp tendsto_exp_atBot.neg)
    rwa [neg_zero, exp_zero, sub_self] at k
  have top : Tendsto G atTop (𝓝 1) := by
    have k : Tendsto (fun z : ℝ => 1 - exp (-exp z)) atTop (𝓝 (1 - 0)) := tendsto_const_nhds.sub (tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp tendsto_exp_atTop))
    rwa [sub_zero] at k
  rcases lt_trichotomy v u with k | rfl | k
  · rw [chanceTo_top, ite_eq_left k]
    rcases lt_or_ge (s * u) 1 with q | q
    · have n0 := (power_rises 0 hv k q q).1
      simp only [pow_zero, zero_add, pow_one] at n0
      have n0 : 0 < N v u s := n0
      simp only [chance_in q, sub_eq_add_neg]
      exact bot.comp (tendsto_atBot_add_const_left _ _ (tendsto_neg_atTop_atBot.comp (tendsto_id.atTop_mul_const n0)))
    · simp only [chance_out q]; exact tendsto_const_nhds
  · simp only [chance_level h]; simp [chanceTo_top]
  · rw [chanceTo_top, ite_eq_right k.not_gt, ite_eq_left k]
    have q : s * u < 1 := (mul_le_mul_of_nonneg_left k.le s0).trans_lt h
    have n0 := (power_rises 0 hu k h h).1
    simp only [pow_zero, zero_add, pow_one] at n0
    have n0 : 0 < N u v s := n0
    simp only [chance_in q, N_turned (v := v), mul_neg, sub_neg_eq_add]
    exact top.comp (tendsto_atTop_add_const_left _ _ (tendsto_id.atTop_mul_const n0))

end Basic

/-! ## The box and its two sides -/

section Law

variable {E m c γ α β x : ℝ}

/-- The chance over the box, at the `s`, `λ` and `b` of a law with an offset up to `E`, is the law's. Here `c` is the age of the pivot, and `x` any age. -/
lemma chance_of_law (hm : E < m) (hc : E < c) (hγ : γ ≤ E) (hα : 0 < α) :
    chance (share E m c) (share E m x) (β * log ((c - γ) / α)) (β * ((m - E) / (m - γ))) ((m - E) / (m - γ)) = offsetWeibull γ α β x := by
  have d1 : 0 < m - E := sub_pos.mpr hm
  have d2 : 0 < m - γ := by linarith
  have d3 : 0 < c - γ := by linarith
  have e : ∀ y, (m - E) / (m - γ) * share E m y = (m - y) / (m - γ) := fun y => by rw [share]; field_simp
  have e1 : ∀ y, 1 - (m - E) / (m - γ) * share E m y = (y - γ) / (m - γ) := fun y => by rw [e]; field_simp; ring
  have s0 : 0 < (m - E) / (m - γ) := div_pos d1 d2
  have hv : (m - E) / (m - γ) * share E m c < 1 := by have := div_pos d3 d2; rw [← e1] at this; linarith
  rw [offsetWeibull]
  split_ifs with hx
  · refine chance_out ?_
    have := div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr hx) d2.le
    rw [← e1] at this; linarith
  · have d4 : 0 < x - γ := sub_pos.mpr (not_le.mp hx)
    have hu : (m - E) / (m - γ) * share E m x < 1 := by have := div_pos d4 d2; rw [← e1] at this; linarith
    rw [chance_in hu, G, exp_z s0 hv hu, e1, e1, div_div_div_cancel_right₀ d2.ne', mul_div_cancel_right₀ _ s0.ne', mul_comm β, ← rpow_def_of_pos (div_pos d3 hα),
      ← mul_rpow (div_pos d3 hα).le (div_pos d4 d3).le, div_mul_div_comm, mul_comm α, mul_div_mul_left _ _ d3.ne']

/-- The Weibulls with an offset below `E`, as the triples `(γ, α, β)`. -/
def members (E : ℝ) : Set (ℝ × ℝ × ℝ) := {θ | θ.1 < E ∧ 0 < θ.2.1 ∧ 0 < θ.2.2}

/-- The box of `(b, λ, s)`, without its sides: `b` any number, `λ > 0` and `0 < s < 1`. -/
def box : Set (ℝ × ℝ × ℝ) := {q | 0 < q.2.1 ∧ 0 < q.2.2 ∧ q.2.2 < 1}

/-- From `(γ, α, β)` to `(b, λ, s)`: `s = (m - E) / (m - γ)`, `λ = β s` and `b = β log ((c - γ) / α)`, with the age `c` of the pivot. -/
noncomputable def toBox (E m c : ℝ) (θ : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ := (θ.2.2 * log ((c - θ.1) / θ.2.1), θ.2.2 * ((m - E) / (m - θ.1)), (m - E) / (m - θ.1))

/-- And back: `γ = m - (m - E) / s`, `β = λ / s` and `α = (c - γ) exp (-b / β)`. -/
noncomputable def fromBox (E m c : ℝ) (q : ℝ × ℝ × ℝ) : ℝ × ℝ × ℝ :=
  (m - (m - E) / q.2.2, (c - (m - (m - E) / q.2.2)) * exp (-(q.1 / (q.2.1 / q.2.2))), q.2.1 / q.2.2)

/-- **Theorem 40, part 1.** The Weibulls with an offset below `E` are the points of the box, each once, and the chance over the box is the law's chance of failure, at every
age `x`. (`c > E` is the age of the pivot.) -/
theorem members_are_the_box (hm : E < m) (hc : E < c) :
    BijOn (toBox E m c) (members E) box ∧
      ∀ θ ∈ members E, ∀ x, chance (share E m c) (share E m x) (toBox E m c θ).1 (toBox E m c θ).2.1 (toBox E m c θ).2.2 = offsetWeibull θ.1 θ.2.1 θ.2.2 x := by
  have d1 : 0 < m - E := sub_pos.mpr hm
  refine ⟨InvOn.bijOn (f' := fromBox E m c) ⟨?_, ?_⟩ ?_ ?_, fun θ hθ x => chance_of_law hm hc hθ.1.le hθ.2.1⟩
  · rintro ⟨γ, α, β⟩ ⟨hγ, hα, hβ⟩
    simp only at hγ hα hβ
    have d2 : 0 < m - γ := by linarith
    have d3 : 0 < c - γ := by linarith
    have e1 : m - (m - E) / ((m - E) / (m - γ)) = γ := by rw [div_div_cancel₀ d1.ne']; ring
    have e2 : β * ((m - E) / (m - γ)) / ((m - E) / (m - γ)) = β := mul_div_cancel_right₀ _ (div_pos d1 d2).ne'
    simp only [toBox, fromBox, e1, e2]
    rw [mul_div_cancel_left₀ _ hβ.ne', exp_neg, exp_log (div_pos d3 hα), inv_div, mul_div_cancel₀ _ d3.ne']
  · rintro ⟨b, l, s⟩ ⟨hl, h0, h1⟩
    simp only at hl h0 h1
    have g : m - (m - E) / s < E := by have := (lt_div_iff₀ h0).mpr (mul_lt_of_lt_one_right d1 h1); linarith
    have d3 : 0 < c - (m - (m - E) / s) := by linarith
    have e1 : (m - E) / (m - (m - (m - E) / s)) = s := by rw [sub_sub_cancel, div_div_cancel₀ d1.ne']
    simp only [toBox, fromBox, e1, div_mul_cancel₀ _ h0.ne']
    rw [div_mul_cancel_left₀ d3.ne', ← exp_neg, neg_neg, log_exp, mul_div_cancel₀ _ (div_pos hl h0).ne']
  · rintro ⟨γ, α, β⟩ ⟨hγ, hα, hβ⟩
    simp only at hγ hα hβ
    have d2 : 0 < m - γ := by linarith
    exact ⟨mul_pos hβ (div_pos d1 d2), div_pos d1 d2, (div_lt_one d2).mpr (by linarith)⟩
  · rintro ⟨b, l, s⟩ ⟨hl, h0, h1⟩
    simp only at hl h0 h1
    have g : m - (m - E) / s < E := by have := (lt_div_iff₀ h0).mpr (mul_lt_of_lt_one_right d1 h1); linarith
    exact ⟨g, mul_pos (by simp only; linarith) (exp_pos _), div_pos hl h0⟩

/-- **Theorem 40, part 2, the side `s = 0`** with `λ > 0` is all Gumbels, each once: that with the place `μ` and the scale `σ` is at `b = (c - μ) / σ` and
`λ = (m - E) / σ`. (A Gumbel's `log (-log (1 - F))` is the line `(x - μ) / σ` in the age.) -/
theorem side_of_gumbels (hm : E < m) :
    BijOn (fun q : ℝ × ℝ => ((c - q.1) / q.2, (m - E) / q.2)) {q | 0 < q.2} {r : ℝ × ℝ | 0 < r.2} ∧
      ∀ μ σ : ℝ, 0 < σ → ∀ x, chance (share E m c) (share E m x) ((c - μ) / σ) ((m - E) / σ) 0 = gumbel μ σ x := by
  have d1 : 0 < m - E := sub_pos.mpr hm
  refine ⟨InvOn.bijOn (f' := fun r : ℝ × ℝ => (c - r.1 * ((m - E) / r.2), (m - E) / r.2)) ⟨?_, ?_⟩ (fun q hq => div_pos d1 hq) fun r hr => div_pos d1 hr, ?_⟩
  · rintro ⟨μ, σ⟩ h
    have h : 0 < σ := h
    have e : (m - E) / ((m - E) / σ) = σ := div_div_cancel₀ d1.ne'
    simp only [e, div_mul_cancel₀ _ h.ne', sub_sub_cancel]
  · rintro ⟨b, l⟩ h
    have h : 0 < l := h
    have e : (m - E) / ((m - E) / l) = l := div_div_cancel₀ d1.ne'
    simp only [e, sub_sub_cancel, mul_div_cancel_right₀ _ (div_pos d1 h).ne']
  · intro μ σ hσ x
    rw [chance_in (by simp), N_zero, gumbel, G, share, share]
    congr 4; field_simp; ring

/-- **Theorem 40, part 2, the side `s = 1`** with `λ > 0` is all Weibulls with the offset `E`, each once: that with the scale `α` and the shape `β` is at
`b = β log ((c - E) / α)` and `λ = β`. -/
theorem side_of_offset_E (hm : E < m) (hc : E < c) :
    BijOn (fun q : ℝ × ℝ => (q.2 * log ((c - E) / q.1), q.2)) {q | 0 < q.1 ∧ 0 < q.2} {r : ℝ × ℝ | 0 < r.2} ∧
      ∀ α β : ℝ, 0 < α → 0 < β → ∀ x, chance (share E m c) (share E m x) (β * log ((c - E) / α)) β 1 = offsetWeibull E α β x := by
  have d1 : 0 < m - E := sub_pos.mpr hm
  have d3 : 0 < c - E := sub_pos.mpr hc
  refine ⟨InvOn.bijOn (f' := fun r : ℝ × ℝ => ((c - E) * exp (-(r.1 / r.2)), r.2)) ⟨?_, ?_⟩ (fun q hq => hq.2) fun r hr => ⟨mul_pos d3 (exp_pos _), hr⟩, ?_⟩
  · rintro ⟨α, β⟩ ⟨hα, hβ⟩
    simp only at hα hβ
    simp only [mul_div_cancel_left₀ _ hβ.ne']
    rw [exp_neg, exp_log (div_pos d3 hα), inv_div, mul_div_cancel₀ _ d3.ne']
  · rintro ⟨b, l⟩ h
    have h : 0 < l := h
    simp only
    rw [div_mul_cancel_left₀ d3.ne', ← exp_neg, neg_neg, log_exp, mul_div_cancel₀ _ h.ne']
  · intro α β hα _ x
    have k := chance_of_law (β := β) (x := x) hm hc le_rfl hα
    rwa [div_self d1.ne', mul_one] at k

/-- **These are no members**: no Weibull with an offset has the chances of a Gumbel, or of a Weibull with another offset, at every age. -/
theorem sides_are_no_members (hα : 0 < α) :
    (∀ μ σ, gumbel μ σ ≠ offsetWeibull γ α β) ∧ ∀ α' β', γ < E → offsetWeibull E α' β' ≠ offsetWeibull γ α β := by
  refine ⟨fun μ σ h => ?_, fun α' β' hγ h => ?_⟩
  · have k := congrFun h γ
    rw [offsetWeibull, ite_eq_left le_rfl] at k
    exact (G_pos ((γ - μ) / σ)).ne' k
  · have k := congrFun h E
    rw [offsetWeibull, ite_eq_left le_rfl, offsetWeibull, ite_eq_right (not_le.mpr hγ)] at k
    have : 0 < ((E - γ) / α) ^ β := rpow_pos_of_pos (div_pos (sub_pos.mpr hγ) hα) β
    have := exp_lt_one_iff.mpr (neg_lt_zero.mpr this)
    linarith

end Law

/-! ## The points, and the sum of squares -/

variable {ι : Type*} [Fintype ι]

/-- What the plotted points are: ages `x i` up to the last one `m`, weights `w i` above 0 and chances `p i` from 0 to 1, and a pivot `k` after `E`. Ages can be equal, and
can be before, at and after `E`. -/
structure Points (E m : ℝ) (x w p : ι → ℝ) (k : ι) : Prop where
  start : E < m
  last : ∀ i, x i ≤ m
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1
  pivot : E < x k

/-- The sum of squares of the Weibull with the offset `γ`, the scale `α` and the shape `β`. -/
noncomputable def squares (x w p : ι → ℝ) (γ α β : ℝ) : ℝ := ∑ i, w i * (offsetWeibull γ α β (x i) - p i) ^ 2

/-- What the box needs of the points: the shares `u i ≥ 0`, with `u k < 1` for the pivot `k`, the weights and the chances. -/
structure Shares (u w p : ι → ℝ) (k : ι) : Prop where
  nonneg : ∀ i, 0 ≤ u i
  pivot : u k < 1
  weight : ∀ i, 0 < w i
  chance : ∀ i, p i ∈ Icc (0 : ℝ) 1

/-- `S (b, λ, s) = Σ w i (F i - p i) ^ 2`. -/
noncomputable def squaresAt (u w p : ι → ℝ) (k : ι) (b l s : ℝ) : ℝ := ∑ i, w i * (chance (u k) (u i) b l s - p i) ^ 2

section Sum

variable {E m : ℝ} {x u w p : ι → ℝ} {k : ι}

lemma Points.shares (h : Points E m x w p k) : Shares (fun i => share E m (x i)) w p k where
  nonneg i := div_nonneg (sub_nonneg.mpr (h.last i)) (sub_pos.mpr h.start).le
  pivot := (div_lt_one (sub_pos.mpr h.start)).mpr (by linarith [h.pivot])
  weight := h.weight
  chance := h.chance

/-- **Theorem 40, part 1, for the sum of squares**: over the box it is that of the law. -/
theorem squares_over_the_box (h : Points E m x w p k) {θ : ℝ × ℝ × ℝ} (hθ : θ ∈ members E) :
    squaresAt (fun i => share E m (x i)) w p k (toBox E m (x k) θ).1 (toBox E m (x k) θ).2.1 (toBox E m (x k) θ).2.2 = squares x w p θ.1 θ.2.1 θ.2.2 :=
  Finset.sum_congr rfl fun _ _ => by rw [(members_are_the_box h.start h.pivot).2 θ hθ]

lemma squaresAt_nonneg (h : Shares u w p k) (b l s : ℝ) : 0 ≤ squaresAt u w p k b l s :=
  Finset.sum_nonneg fun i _ => mul_nonneg (h.weight i).le (sq_nonneg _)

/-- `S` is continuous over the box with its sides `s = 0` and `s = 1`, for `λ > 0`. -/
theorem squares_continuous (h : Shares u w p k) :
    ContinuousOn (fun q : ℝ × ℝ × ℝ => squaresAt u w p k q.1 q.2.1 q.2.2) {q | 0 < q.2.1 ∧ 0 ≤ q.2.2 ∧ q.2.2 ≤ 1} :=
  continuousOn_finsetSum _ fun _ _ => continuousOn_const.mul (((chance_continuous (h.nonneg k) h.pivot).sub continuousOn_const).pow 2)

/-- **Theorem 40, part 2, the limits**: `S (b, λ, s)` goes to `S (b, λ, 0)` as `s → 0`, and to `S (b, λ, 1)` as `s → 1`. -/
theorem squares_to_the_sides (h : Shares u w p k) (b : ℝ) {l : ℝ} (hl : 0 < l) :
    Tendsto (squaresAt u w p k b l) (𝓝[>] 0) (𝓝 (squaresAt u w p k b l 0)) ∧ Tendsto (squaresAt u w p k b l) (𝓝[<] 1) (𝓝 (squaresAt u w p k b l 1)) := by
  have c : ContinuousOn (squaresAt u w p k b l) (Icc 0 1) :=
    (squares_continuous h).comp (f := fun s => (b, l, s)) (by fun_prop) fun s hs => ⟨hl, hs.1, hs.2⟩
  constructor
  · have := (c 0 (by simp)).mono_left (nhdsWithin_le_of_mem (Icc_mem_nhdsGT one_pos))
    exact this
  · have := (c 1 (by simp)).mono_left (nhdsWithin_le_of_mem (Icc_mem_nhdsLT one_pos))
    exact this

end Sum

/-! ## Cells, and the bound by their corners -/

/-- A cell `b0 ≤ b ≤ b1`, `l0 ≤ λ ≤ l1`, `s0 ≤ s ≤ s1`. `l1` can be infinity, `⊤`. -/
structure Cell where
  b0 : ℝ
  b1 : ℝ
  l0 : ℝ
  l1 : WithTop ℝ
  s0 : ℝ
  s1 : ℝ

/-- The point `(b, λ, s)` is in the cell. -/
def Cell.Has (C : Cell) (b l s : ℝ) : Prop := (C.b0 ≤ b ∧ b ≤ C.b1) ∧ (C.l0 ≤ l ∧ (l : WithTop ℝ) ≤ C.l1) ∧ C.s0 ≤ s ∧ s ≤ C.s1

/-- The cell is in the box with its sides: `0 ≤ λ`, `0 ≤ s` and `s ≤ 1`. -/
structure Cell.InBox (C : Cell) : Prop where
  l0 : 0 ≤ C.l0
  s0 : 0 ≤ C.s0
  s1 : C.s1 ≤ 1

/-- The lower end of the chances over the cell of a point `u`: at the corner `(b0, l1, s1)` for `u > v`, and `(b0, l0, s0)` else. -/
noncomputable def low (v u : ℝ) (C : Cell) : ℝ := if v < u then chanceTo v u C.b0 C.l1 C.s1 else chanceTo v u C.b0 C.l0 C.s0

/-- The upper end: at the corner `(b1, l0, s0)` for `u > v`, and `(b1, l1, s1)` else. -/
noncomputable def high (v u : ℝ) (C : Cell) : ℝ := if v < u then chanceTo v u C.b1 C.l0 C.s0 else chanceTo v u C.b1 C.l1 C.s1

/-- The sum over the points in `J` of `w i · max (0, l i - p i, p i - h i) ^ 2`, with the lower and upper ends `l i` and `h i`. -/
noncomputable def cornerSum (u w p : ι → ℝ) (k : ι) (C : Cell) (J : Finset ι) : ℝ :=
  ∑ i ∈ J, w i * max 0 (max (low (u k) (u i) C - p i) (p i - high (u k) (u i) C)) ^ 2

section Corners

variable {v u b l s : ℝ} {C : Cell}

/-- **Theorem 40, part 3, a cell**: the chance lies between its values at two corners, where `λ1` can be infinite. -/
theorem offset_chance_between (hC : C.InBox) (hv : 0 ≤ v) (hv1 : v < 1) (hu : 0 ≤ u) (h : C.Has b l s) : low v u C ≤ chance v u b l s ∧ chance v u b l s ≤ high v u C := by
  obtain ⟨⟨b0, b1⟩, ⟨l0, l1⟩, s0, s1⟩ := h
  have in1 : ∀ {s : ℝ}, 0 ≤ s → s ≤ 1 → s * v < 1 := fun h0 h1 => (mul_le_of_le_one_left hv h1).trans_lt hv1
  have t0 := hC.s0.trans s0
  have l0' := hC.l0.trans l0
  rw [low, high]
  rcases lt_trichotomy v u with k | rfl | k
  · rw [ite_eq_left k, ite_eq_left k]
    refine ⟨?_, ((chance_falls_above hv k hC.l0 l0 s0).1).trans (chance_rises_with_b b1).1⟩
    rcases hL : C.l1 with _ | L
    · exact (chanceTo_top.trans (ite_eq_left k)).le.trans chance_from_zero
    · rw [hL] at l1
      exact (chance_rises_with_b b0).1.trans (chance_falls_above hv k l0' (WithTop.coe_le_coe.mp l1) s1).1
  · rw [ite_eq_right (lt_irrefl v), ite_eq_right (lt_irrefl v), chanceTo_coe, chance_level (in1 hC.s0 (s0.trans (s1.trans hC.s1))), chance_level (in1 t0 (s1.trans hC.s1))]
    refine ⟨G_mono.monotone b0, (G_mono.monotone b1).trans (le_of_eq ?_)⟩
    rcases C.l1 with _ | L
    · exact (chanceTo_top.trans (by simp)).symm
    · exact (chance_level (in1 (t0.trans s1) hC.s1)).symm
  · rw [ite_eq_right k.not_gt, ite_eq_right k.not_gt]
    refine ⟨(chance_rises_with_b b0).1.trans (chance_rises_below hu k hC.l0 hC.s0 l0 s0 (in1 t0 (s1.trans hC.s1))).1, ?_⟩
    rcases hL : C.l1 with _ | L
    · exact chance_lt_one.le.trans (chanceTo_top.trans ((ite_eq_right k.not_gt).trans (ite_eq_left k))).symm.le
    · rw [hL] at l1
      exact (chance_rises_with_b b1).1.trans (chance_rises_below hu k l0' t0 (WithTop.coe_le_coe.mp l1) s1 (in1 (t0.trans s1) hC.s1)).1

lemma square_between {a l h p w : ℝ} (hw : 0 ≤ w) (h1 : l ≤ a) (h2 : a ≤ h) : w * max 0 (max (l - p) (p - h)) ^ 2 ≤ w * (a - p) ^ 2 := by
  refine mul_le_mul_of_nonneg_left ?_ hw
  rw [← sq_abs (a - p)]
  refine pow_le_pow_left₀ (le_max_left _ _) (max_le (abs_nonneg _) (max_le ((sub_le_sub_right h1 _).trans (le_abs_self _)) ?_)) 2
  rw [abs_sub_comm]; exact (sub_le_sub_left h2 _).trans (le_abs_self _)

variable {u w p : ι → ℝ} {k : ι}

/-- **Theorem 40, part 3, the bound**, for the squares of any of the points: over a cell they add up to at least the sum by its corners. -/
theorem corners_bound_part (h : Shares u w p k) (hC : C.InBox) (hq : C.Has b l s) (J : Finset ι) :
    cornerSum u w p k C J ≤ ∑ i ∈ J, w i * (chance (u k) (u i) b l s - p i) ^ 2 :=
  Finset.sum_le_sum fun i _ =>
    have c := offset_chance_between hC (h.nonneg k) h.pivot (h.nonneg i) hq
    square_between (h.weight i).le c.1 c.2

/-- **Theorem 40, part 3, the bound**: over a cell `S ≥ Σ w i · max (0, l i - p i, p i - h i) ^ 2`. -/
theorem corners_bound (h : Shares u w p k) (hC : C.InBox) (hq : C.Has b l s) : cornerSum u w p k C Finset.univ ≤ squaresAt u w p k b l s :=
  corners_bound_part h hC hq _

end Corners

/-! ## Theorem 40, part 4: points at one age taken together -/

section Together

variable {δ ι : Type*} [Fintype δ] [Fintype ι] [DecidableEq ι]

/-- **Theorem 40, part 4, for the points `J` at one age**, at which a law has the chance `F`. With `W` the sum of their weights and `p̄` the mean of their chances with these
weights, their part of `S` is `W (F - p̄) ^ 2` and the sum `Σ w j (p j - p̄) ^ 2`, in which there is no `F`. -/
theorem points_at_one_age (J : Finset δ) (w p : δ → ℝ) (hW : ∑ j ∈ J, w j ≠ 0) (F : ℝ) :
    ∑ j ∈ J, w j * (F - p j) ^ 2 =
      (∑ j ∈ J, w j) * (F - (∑ j ∈ J, w j * p j) / ∑ j ∈ J, w j) ^ 2 + ∑ j ∈ J, w j * (p j - (∑ j ∈ J, w j * p j) / ∑ j ∈ J, w j) ^ 2 := by
  set P := (∑ j ∈ J, w j * p j) / ∑ j ∈ J, w j with hP
  have e : ∑ j ∈ J, w j * p j = (∑ j ∈ J, w j) * P := by rw [hP]; field_simp
  have z : ∑ j ∈ J, w j * (p j - P) = 0 := by
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul]; rw [e, sub_self]
  have t : ∑ j ∈ J, w j * (F - p j) ^ 2 = ∑ j ∈ J, (w j * (F - P) ^ 2 + w j * (p j - P) ^ 2 - 2 * (F - P) * (w j * (p j - P))) :=
    Finset.sum_congr rfl fun j _ => by ring
  rw [t, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.mul_sum, z, mul_zero, sub_zero]

/-- The data's points `j` are taken together as the points `of j`: the sum `W` of the weights of those that are the point `i`. -/
noncomputable def weightOf (of : δ → ι) (w : δ → ℝ) (i : ι) : ℝ := ∑ j with of j = i, w j

/-- The mean `p̄` of their chances, with their weights. -/
noncomputable def meanOf (of : δ → ι) (w p : δ → ℝ) (i : ι) : ℝ := (∑ j with of j = i, w j * p j) / weightOf of w i

/-- The sum `Σ w j (p j - p̄) ^ 2` over all of the data's points, that no law changes. -/
noncomputable def restOf (of : δ → ι) (w p : δ → ℝ) : ℝ := ∑ j, w j * (p j - meanOf of w p (of j)) ^ 2

/-- **Theorem 40, part 4, for the whole sum**: with any chances `F`, one for each age. -/
theorem sum_together (of : δ → ι) {w : δ → ℝ} (hw : ∀ j, 0 < w j) (p : δ → ℝ) (F : ι → ℝ) :
    ∑ j, w j * (F (of j) - p j) ^ 2 = restOf of w p + ∑ i, weightOf of w i * (F i - meanOf of w p i) ^ 2 := by
  have each : ∀ i, ∑ j with of j = i, w j * (F (of j) - p j) ^ 2 =
      weightOf of w i * (F i - meanOf of w p i) ^ 2 + ∑ j with of j = i, w j * (p j - meanOf of w p (of j)) ^ 2 := fun i => by
    have c1 : ∑ j with of j = i, w j * (F (of j) - p j) ^ 2 = ∑ j with of j = i, w j * (F i - p j) ^ 2 :=
      Finset.sum_congr rfl fun j hj => by rw [(Finset.mem_filter.mp hj).2]
    have c2 : ∑ j with of j = i, w j * (p j - meanOf of w p (of j)) ^ 2 = ∑ j with of j = i, w j * (p j - meanOf of w p i) ^ 2 :=
      Finset.sum_congr rfl fun j hj => by rw [(Finset.mem_filter.mp hj).2]
    rw [c1, c2]
    rcases (Finset.univ.filter fun j => of j = i).eq_empty_or_nonempty with e | e
    · simp [weightOf, e]
    · exact points_at_one_age _ w p (Finset.sum_pos (fun j _ => hw j) e).ne' (F i)
  rw [← Finset.sum_fiberwise (s := Finset.univ) (g := of), Finset.sum_congr rfl fun i _ => each i, Finset.sum_add_distrib,
    Finset.sum_fiberwise (s := Finset.univ) (g := of) (f := fun j => w j * (p j - meanOf of w p (of j)) ^ 2), restOf, add_comm]

variable {E m : ℝ} {y w p : δ → ℝ} {k : δ} {of : δ → ι} {x : ι → ℝ}

/-- **The data's own `S` is the fixed sum and that of the points taken together**: for a law with an offset, and over the box. -/
theorem squares_together (hw : ∀ j, 0 < w j) (hy : ∀ j, y j = x (of j)) (p : δ → ℝ) :
    (∀ γ α β, squares y w p γ α β = restOf of w p + squares x (weightOf of w) (meanOf of w p) γ α β) ∧
      ∀ b l s, squaresAt (fun j => share E m (y j)) w p k b l s =
        restOf of w p + squaresAt (fun i => share E m (x i)) (weightOf of w) (meanOf of w p) (of k) b l s := by
  refine ⟨fun γ α β => ?_, fun b l s => ?_⟩
  · rw [squares, squares, ← sum_together of hw p fun i => offsetWeibull γ α β (x i)]
    exact Finset.sum_congr rfl fun j _ => by rw [hy]
  · rw [squaresAt, squaresAt, ← sum_together of hw p fun i => chance (share E m (x (of k))) (share E m (x i)) b l s]
    exact Finset.sum_congr rfl fun j _ => by rw [hy, hy]

/-- The points taken together are points as the page asks for them, where each of them stands for some of the data's. -/
theorem Points.together (h : Points E m y w p k) (hof : Function.Surjective of) (hy : ∀ j, y j = x (of j)) :
    Points E m x (weightOf of w) (meanOf of w p) (of k) where
  start := h.start
  last i := by obtain ⟨j, rfl⟩ := hof i; rw [← hy]; exact h.last j
  weight i := by
    obtain ⟨j, hj⟩ := hof i
    exact Finset.sum_pos (fun j _ => h.weight j) ⟨j, by simp [hj]⟩
  chance i := by
    obtain ⟨j, hj⟩ := hof i
    have W : 0 < weightOf of w i := Finset.sum_pos (fun j _ => h.weight j) ⟨j, by simp [hj]⟩
    refine ⟨div_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (h.weight j).le (h.chance j).1) W.le, (div_le_one W).mpr ?_⟩
    exact Finset.sum_le_sum fun j _ => mul_le_of_le_one_right (h.weight j).le (h.chance j).2
  pivot := by rw [← hy]; exact h.pivot

/-- Any data can be taken together so that the ages are all different, and in their order. (So their shares fall: `u 1 > u 2 > ... > u n`.) -/
theorem ages_in_order (y : δ → ℝ) : ∃ (n : ℕ) (x : Fin n → ℝ) (of : δ → Fin n), StrictMono x ∧ Function.Surjective of ∧ ∀ j, y j = x (of j) := by
  classical
  set A := Finset.univ.image y
  set e := A.orderIsoOfFin rfl
  refine ⟨_, fun i => e i, fun j => e.symm ⟨y j, Finset.mem_image_of_mem y (Finset.mem_univ j)⟩, fun a b h => e.strictMono h, fun i => ?_, fun j => by simp⟩
  obtain ⟨j, -, hj⟩ := Finset.mem_image.mp (e i).2
  exact ⟨j, by rw [OrderIso.symm_apply_eq]; exact Subtype.ext hj⟩

end Together

end Surpyval.MeasureOffsetSquares
