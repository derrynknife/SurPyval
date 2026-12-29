import SurpyvalProofs.GammaDirectDigamma

/-!
# The solved Gamma: one equation for the shape, and Newton's steps for it

The equation is `f(k) = s`, `f(k) = log k - ψ(k)`, and in `u = 1 / k` it is `g(u) = s`. For Theorem 1 of `docs/proofs/gamma_direct.rst`:

* `root_exists`, `root_unique`: there is one `u* > 0` with `g(u*) = s`, and `s ≤ u* ≤ 2 s`.
* `newton_falls`, `newton_above`, `newton_share`: the steps from `2 s` fall, never pass the root, and the share by which they are off goes from `e` to `0.289 e²` at most.
* `newton_five`: the first five shares.
-/

open Real Set Filter Topology

namespace Surpyval.GammaDirectNewton

open GammaDirectKernel GammaDirectDigamma

/-- `g(u) = f(1 / u) = log (1 / u) - ψ(1 / u)`. -/
noncomputable def side (u : ℝ) : ℝ := gap (1 / u)

/-- Its slope is `A(1 / u)`. -/
lemma hasDerivAt_side {u : ℝ} (hu : 0 < u) : HasDerivAt side (spread (1 / u)) u := by
  have a : HasDerivAt (fun u : ℝ => 1 / u) (-1 / u ^ 2) u := by simpa [neg_div] using hasDerivAt_inv hu.ne'
  refine ((hasDerivAt_gap (one_div_pos.2 hu)).comp u a).congr_deriv ?_
  field_simp

lemma side_bounds {u : ℝ} (hu : 0 < u) : u / 2 < side u ∧ side u < u := by
  have e : side u = u * beta (1 / u) := by unfold side gap beta; field_simp
  obtain ⟨h1, h2⟩ := beta_bounds (one_div_pos.2 hu)
  rw [e]; constructor <;> nlinarith

lemma strictMonoOn_side : StrictMonoOn side (Ioi 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun y hy => (hasDerivAt_side hy).continuousAt.continuousWithinAt) fun y hy => ?_
  rw [interior_Ioi] at hy
  rw [(hasDerivAt_side hy).deriv]; linarith [(spread_bounds (one_div_pos.2 hy)).1]

/-- There is a root, between `s` and `2 s`. -/
lemma root_exists {s : ℝ} (hs : 0 < s) : ∃ u, s ≤ u ∧ u ≤ 2 * s ∧ side u = s := by
  have c : ContinuousOn side (Icc s (2 * s)) := fun y hy => (hasDerivAt_side (hs.trans_le hy.1)).continuousAt.continuousWithinAt
  have h := intermediate_value_Icc (by linarith : s ≤ 2 * s) c
  obtain ⟨u, hu, e⟩ := h ⟨(side_bounds hs).2.le, by have := (side_bounds (by linarith : 0 < 2 * s)).1; linarith⟩
  exact ⟨u, hu.1, hu.2, e⟩

lemma root_unique {s u v : ℝ} (hu : 0 < u) (hv : 0 < v) (h1 : side u = s) (h2 : side v = s) : u = v :=
  strictMonoOn_side.injOn hu hv (h1.trans h2.symm)

/-- One step of Newton for `g(u) = s`. -/
noncomputable def step (s u : ℝ) : ℝ := u - (side u - s) / spread (1 / u)

/-- The steps, from `2 s`. -/
noncomputable def steps (s : ℝ) : ℕ → ℝ
  | 0 => 2 * s
  | j + 1 => step s (steps s j)

lemma sqrt_twelve : 1 / √12 ≤ 0.289 := by
  have : (1 / 0.289 : ℝ) ≤ √12 := le_sqrt_of_sq_le (by norm_num)
  have h := one_div_le_one_div_of_le (by norm_num) this
  simpa using h

/-- The slope of `g` rises, and between `v ≤ u` by at most `0.289 (u - v) / a` if `a ≤ v`. -/
lemma slope_rises {a v u : ℝ} (ha : 0 < a) (hav : a ≤ v) (hvu : v ≤ u) :
    spread (1 / v) ≤ spread (1 / u) ∧ spread (1 / u) - spread (1 / v) ≤ 0.289 / a * (u - v) := by
  have hv : 0 < v := ha.trans_le hav
  constructor
  · rcases eq_or_lt_of_le hvu with rfl | h
    · exact le_rfl
    · exact (gamma_spread_falls (one_div_pos.2 (hv.trans h)) (one_div_pos.2 hv) (one_div_lt_one_div_of_lt hv h)).le
  · have d : ∀ x ∈ Icc v u, HasDerivWithinAt (fun x => spread (1 / x)) (-(1 / x * (1 / x * spreadSlope (1 / x)))) (Icc v u) x := fun x hx => by
      have hx0 : 0 < x := hv.trans_le hx.1
      have b : HasDerivAt (fun u : ℝ => 1 / u) (-1 / x ^ 2) x := by simpa [neg_div] using hasDerivAt_inv hx0.ne'
      refine (((hasDerivAt_spread (one_div_pos.2 hx0)).comp x b).congr_deriv ?_).hasDerivWithinAt
      field_simp
    have h := (convex_Icc v u).norm_image_sub_le_of_norm_hasDerivWithin_le (C := 0.289 / a) d (fun x hx => by
      have hx0 : 0 < x := hv.trans_le hx.1
      obtain ⟨l1, l2⟩ := spread_slope_bounds (one_div_pos.2 hx0)
      rw [norm_neg, norm_mul, norm_eq_abs, norm_eq_abs, abs_of_pos (one_div_pos.2 hx0), abs_of_nonpos l2, show 0.289 / a = 1 / a * 0.289 by ring]
      exact mul_le_mul (one_div_le_one_div_of_le ha (hav.trans hx.1)) (by linarith [sqrt_twelve]) (by linarith) (one_div_pos.2 ha).le)
      (left_mem_Icc.2 hvu) (right_mem_Icc.2 hvu)
    rw [norm_eq_abs, norm_eq_abs, abs_of_nonneg (by linarith : 0 ≤ u - v)] at h
    exact (le_abs_self _).trans h

section Step

variable {s a u : ℝ} (ha : 0 < a) (hroot : side a = s) (hu : a ≤ u)

include ha hroot hu

lemma rise_nonneg : 0 ≤ side u - s := by
  rw [← hroot]; exact sub_nonneg.2 (strictMonoOn_side.monotoneOn ha (ha.trans_le hu) hu)

/-- The slope at `u` times the way to the root is at least the rise, and at most that and `0.289 (u - a)² / (2 a)` more. -/
lemma rise_and_slope : side u - s ≤ spread (1 / u) * (u - a) ∧ spread (1 / u) * (u - a) - (side u - s) ≤ 0.289 / a * (u - a) ^ 2 / 2 := by
  have hd : ∀ x ∈ Icc a u, HasDerivAt side (spread (1 / x)) x := fun x hx => hasDerivAt_side (ha.trans_le hx.1)
  constructor
  · have m : MonotoneOn (fun x => spread (1 / u) * x - side x) (Icc a u) := by
      refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc a u) (f' := fun x => spread (1 / u) - spread (1 / x))
        (fun x hx => ((continuousAt_const.mul continuousAt_id).sub (hd x hx).continuousAt).continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
      · exact ((((hasDerivAt_id x).const_mul _).sub (hd x (interior_subset hx))).congr_deriv (by simp)).hasDerivWithinAt
      · have := interior_subset hx; exact sub_nonneg.2 (slope_rises ha this.1 this.2).1
    have := m (left_mem_Icc.2 hu) (right_mem_Icc.2 hu) hu
    simp only [hroot] at this; linarith
  · have m : MonotoneOn (fun x => side x - spread (1 / u) * x - 0.289 / a * (u - x) ^ 2 / 2) (Icc a u) := by
      refine monotoneOn_of_hasDerivWithinAt_nonneg (convex_Icc a u) (f' := fun x => spread (1 / x) - spread (1 / u) + 0.289 / a * (u - x))
        (fun x hx => (((hd x hx).continuousAt.sub (continuousAt_const.mul continuousAt_id)).sub (by fun_prop)).continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
      · have q : HasDerivAt (fun x : ℝ => 0.289 / a * (u - x) ^ 2 / 2) (-(0.289 / a * (u - x))) x := by
          refine (((((hasDerivAt_id x).const_sub u).pow 2).const_mul (0.289 / a)).div_const 2).congr_deriv ?_
          simp; ring
        exact ((((hd x (interior_subset hx)).sub ((hasDerivAt_id x).const_mul _)).sub q).congr_deriv (by simp)).hasDerivWithinAt
      · have := interior_subset hx; linarith [(slope_rises ha this.1 this.2).2]
    have := m (left_mem_Icc.2 hu) (right_mem_Icc.2 hu) hu
    simp only [hroot, sub_self] at this; linarith

/-- **A step goes down, does not pass the root, and squares the share.** -/
lemma one_step : a ≤ step s u ∧ step s u ≤ u ∧ step s u / a - 1 ≤ 0.289 * (u / a - 1) ^ 2 := by
  obtain ⟨h1, h2⟩ := rise_and_slope ha hroot hu
  have hA := (spread_bounds (one_div_pos.2 (ha.trans_le hu))).1
  have hA0 : 0 < spread (1 / u) := by linarith
  have h0 := rise_nonneg ha hroot hu
  have e1 : (side u - s) / spread (1 / u) ≤ u - a := by rw [div_le_iff₀ hA0]; linarith
  refine ⟨by unfold step; linarith, by unfold step; linarith [div_nonneg h0 hA0.le], ?_⟩
  have e2 : step s u - a ≤ 0.289 / a * (u - a) ^ 2 := by
    have e : step s u - a = (spread (1 / u) * (u - a) - (side u - s)) / spread (1 / u) := by unfold step; field_simp; ring
    have q : 0 ≤ 0.289 / a * (u - a) ^ 2 := by positivity
    rw [e, div_le_iff₀ hA0]; nlinarith
  have e3 : step s u / a - 1 = (step s u - a) / a := by field_simp
  have e4 : 0.289 * (u / a - 1) ^ 2 = 0.289 / a * (u - a) ^ 2 / a := by field_simp
  rw [e3, e4]; exact div_le_div_of_nonneg_right e2 ha.le

end Step

variable {s a : ℝ} (ha : 0 < a) (hroot : side a = s)

include ha hroot

lemma root_bounds : s ≤ a ∧ a ≤ 2 * s := by
  obtain ⟨h1, h2⟩ := side_bounds ha
  rw [hroot] at h1 h2; constructor <;> linarith

/-- The steps never pass the root. -/
lemma newton_above (j : ℕ) : a ≤ steps s j := by
  induction j with
  | zero => exact (root_bounds ha hroot).2
  | succ j ih => exact (one_step ha hroot ih).1

/-- The steps fall. -/
lemma newton_falls (j : ℕ) : steps s (j + 1) ≤ steps s j := (one_step ha hroot (newton_above ha hroot j)).2.1

/-- The first is off by its own size at most. -/
lemma newton_first : steps s 0 / a - 1 ≤ 1 := by
  have := (root_bounds ha hroot).1
  rw [sub_le_iff_le_add, div_le_iff₀ ha]; simp only [steps]; linarith

/-- The share by which a step is off is at most 0.289 times the square of the one before. -/
lemma newton_share (j : ℕ) : steps s (j + 1) / a - 1 ≤ 0.289 * (steps s j / a - 1) ^ 2 := (one_step ha hroot (newton_above ha hroot j)).2.2

/-- The shares of the first five steps. -/
lemma newton_five : steps s 1 / a - 1 ≤ 0.29 ∧ steps s 2 / a - 1 ≤ 0.025 ∧ steps s 3 / a - 1 ≤ 1.8e-4 ∧ steps s 4 / a - 1 ≤ 9e-9 ∧ steps s 5 / a - 1 ≤ 3e-17 := by
  have nn : ∀ j, 0 ≤ steps s j / a - 1 := fun j => by
    have := newton_above ha hroot j
    rw [sub_nonneg, le_div_iff₀ ha]; linarith
  have go : ∀ j (b c : ℝ), steps s j / a - 1 ≤ b → 0.289 * b ^ 2 ≤ c → steps s (j + 1) / a - 1 ≤ c := fun j b c hb hc =>
    (newton_share ha hroot j).trans ((mul_le_mul_of_nonneg_left (pow_le_pow_left₀ (nn j) hb 2) (by norm_num)).trans hc)
  have h1 := go 0 1 0.289 (newton_first ha hroot) (by norm_num)
  have h2 := go 1 0.289 0.02414 h1 (by norm_num)
  have h3 := go 2 0.02414 1.685e-4 h2 (by norm_num)
  have h4 := go 3 1.685e-4 8.3e-9 h3 (by norm_num)
  have h5 := go 4 8.3e-9 3e-17 h4 (by norm_num)
  exact ⟨by linarith, by linarith, by linarith, by linarith, h5⟩

end Surpyval.GammaDirectNewton

#print axioms Surpyval.GammaDirectNewton.newton_five
