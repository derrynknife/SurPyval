import Mathlib

/-!
# Rows that say nothing in Turnbull's estimate: Theorem 5 (c)

`docs/proofs/rows.rst`, Theorem 5 (c). `p` is the estimate on finitely many pieces of the line. The masses at rest don't move with the
rows that say nothing; Kaplan-Meier's and Nelson-Aalen's numbers don't either, and Fleming-Harrington's become Kaplan-Meier's. The
steps of Fleming-Harrington are those of `fh_h` and `fh_var_h` in `surpyval/univariate/nonparametric/fleming_harrington.py`.
-/

open Finset Filter Topology

namespace Surpyval.RowsSilentTurnbull

/-! ## The masses at rest -/

section
variable {J : Type*} [Fintype J]

open Classical in
/-- What a row of `n` units puts on the piece `j`: its units in proportion to `p` on the pieces `A` of the row, and the units that the
window `W` kept out, `n (1 - P(W)) / P(W)` of them, in proportion to `p` on the pieces outside. -/
noncomputable def share (p : J → ℝ) (n : ℝ) (A W : Finset J) (j : J) : ℝ :=
  n * ((if j ∈ A then p j / ∑ i ∈ A, p i else 0)
    + (1 - ∑ i ∈ W, p i) / (∑ i ∈ W, p i) * if j ∈ W then 0 else p j / (1 - ∑ i ∈ W, p i))

/-- A row that says nothing, `A = W`, is given to all the pieces in proportion to `p`. -/
theorem turnbull_silent_share {p : J → ℝ} (hp : ∀ j, 0 ≤ p j) (h1 : ∑ j, p j = 1) (n : ℝ) {W : Finset J} (hW : 0 < ∑ i ∈ W, p i)
    (j : J) : share p n W W j = n / (∑ i ∈ W, p i) * p j := by
  classical
  unfold share
  by_cases hj : j ∈ W
  · simp only [hj, ite_true, mul_zero, add_zero]; ring
  · simp only [hj, ite_false, zero_add]
    rcases eq_or_ne (1 - ∑ i ∈ W, p i) 0 with h0 | h0
    · -- nothing is outside
      have h2 : ∑ i ∈ insert j W, p i ≤ 1 := h1 ▸ sum_le_sum_of_subset_of_nonneg (subset_univ _) fun i _ _ => hp i
      rw [sum_insert hj] at h2
      have : p j = 0 := le_antisymm (by linarith) (hp j)
      simp [this]
    · field_simp

/-- The estimate is at rest: the new masses, in proportion to the counts, are the old. -/
def AtRest (p C : J → ℝ) : Prop := ∀ j, p j = C j / ∑ i, C i

/-- **Theorem 5 (c)** of rows.rst, the masses. With `D_j` the counts of the other rows and `λ` what the silent ones add, the masses at rest
are the same with and without them. -/
theorem turnbull_silent_rest {p D : J → ℝ} (h1 : ∑ j, p j = 1) (hD : 0 < ∑ j, D j) {lam : ℝ} (hl : 0 ≤ lam) :
    AtRest p (fun j => D j + lam * p j) ↔ AtRest p D := by
  unfold AtRest
  have e : ∑ i, (D i + lam * p i) = ∑ i, D i + lam := by rw [sum_add_distrib, ← mul_sum, h1, mul_one]
  refine forall_congr' fun j => ?_
  rw [e, eq_div_iff (by linarith), eq_div_iff hD.ne']
  constructor <;> intro h <;> linarith

/-- There the counts are `D_j = ν p_j`, and those reported `d_j = (ν + λ) p_j`. -/
theorem turnbull_silent_counts {p D : J → ℝ} (hD : 0 < ∑ j, D j) (h : AtRest p D) (lam : ℝ) (j : J) :
    D j + lam * p j = (∑ i, D i + lam) * p j := by
  have := h j
  rw [eq_div_iff hD.ne'] at this
  linarith
end

/-! ## What is made of them -/

/-- **Theorem 5 (c)**, Kaplan-Meier's and Nelson-Aalen's. For `d = k p` and `r = k s` the parts `d / r` and `1 - d / r` don't see
`k = ν + λ`, and the terms of their variances are in proportion to `1 / k`. -/
theorem turnbull_silent_km_na {k : ℝ} (hk : 0 < k) (p s : ℝ) :
    k * p / (k * s) = p / s ∧ 1 - k * p / (k * s) = 1 - p / s ∧
    k * p / (k * s * (k * s - k * p)) = 1 / k * (p / (s * (s - p))) ∧ k * p / (k * s) ^ 2 = 1 / k * (p / s ^ 2) := by
  have h : k * p / (k * s) = p / s := mul_div_mul_left _ _ hk.ne'
  have e1 : k * s * (k * s - k * p) = k * (k * (s * (s - p))) := by ring
  have e2 : (k * s) ^ 2 = k * (k * s ^ 2) := by ring
  refine ⟨h, by rw [h], ?_, ?_⟩
  · rw [e1, mul_div_mul_left _ _ hk.ne', div_mul_eq_div_div_swap, one_div, ← div_eq_inv_mul]
  · rw [e2, mul_div_mul_left _ _ hk.ne', div_mul_eq_div_div_swap, one_div, ← div_eq_inv_mul]

/-- The whole steps before the last, `ceil(d) - 1`. -/
noncomputable def steps (d : ℝ) : ℕ := ⌈d⌉₊ - 1

/-- Fleming-Harrington's `h`: `1/r + 1/(r - 1) + ...`, `d` terms, the last in part. -/
noncomputable def fh (r d : ℝ) : ℝ := ∑ k ∈ range (steps d), 1 / (r - k) + (d - steps d) / (r - steps d)

/-- The variance: the squares of the terms, the last in part. -/
noncomputable def fhVar (r d : ℝ) : ℝ := ∑ k ∈ range (steps d), 1 / (r - k) ^ 2 + (d - steps d) / (r - steps d) ^ 2

lemma steps_spec {d : ℝ} (hd : 0 < d) : (steps d : ℝ) < d ∧ d ≤ steps d + 1 := by
  have h1 : 0 < ⌈d⌉₊ := Nat.ceil_pos.mpr hd
  have e : (steps d : ℝ) = (⌈d⌉₊ : ℝ) - 1 := by unfold steps; rw [Nat.cast_sub h1]; simp
  have h2 := Nat.ceil_lt_add_one hd.le
  have h3 := Nat.le_ceil d
  constructor <;> rw [e] <;> linarith

/-- `log(a / b)` between `(a - b) / a` and `(a - b) / b`. -/
lemma log_between {a b : ℝ} (hb : 0 < b) (hab : b ≤ a) : (a - b) / a ≤ Real.log a - Real.log b ∧ Real.log a - Real.log b ≤ (a - b) / b := by
  have ha := hb.trans_le hab
  constructor
  · have := Real.log_le_sub_one_of_pos (div_pos hb ha)
    rw [Real.log_div hb.ne' ha.ne'] at this
    have e : (a - b) / a = 1 - b / a := by field_simp
    rw [e]; linarith
  · have := Real.log_le_sub_one_of_pos (div_pos ha hb)
    rw [Real.log_div ha.ne' hb.ne'] at this
    have e : (a - b) / b = a / b - 1 := by field_simp
    rw [e]; linarith

/-- `h` lies between the area under `1 / u` from `r - d` to `r` and the same moved up by one unit. -/
theorem fh_between {r d : ℝ} (hd : 0 < d) (hdr : d ≤ r) :
    Real.log (r + 1) - Real.log (r - d + 1) ≤ fh r d ∧ (d < r → fh r d ≤ Real.log r - Real.log (r - d)) := by
  obtain ⟨h1, h2⟩ := steps_spec hd
  unfold fh
  constructor
  · have a : ∀ n : ℕ, (n : ℝ) < r → Real.log (r + 1) - Real.log (r - n + 1) ≤ ∑ k ∈ range n, 1 / (r - k) := by
      intro n
      induction n with
      | zero => intro _; simp
      | succ n ih =>
        intro hn
        push_cast at hn
        have h3 := (log_between (a := r - n + 1) (b := r - n) (by linarith) (by linarith)).2
        have h4 := ih (by linarith)
        rw [sum_range_succ]
        have e1 : r - n + 1 - (r - n) = 1 := by ring
        have e2 : r - ((n + 1 : ℕ) : ℝ) + 1 = r - n := by push_cast; ring
        rw [e1] at h3; rw [e2]; linarith
    have b := a (steps d) (by linarith)
    have c := (log_between (a := r - steps d + 1) (b := r - d + 1) (by linarith) (by linarith)).2
    have e1 : r - steps d + 1 - (r - d + 1) = d - steps d := by ring
    have c' : (d - steps d) / (r - d + 1) ≤ (d - steps d) / (r - steps d) := by
      exact div_le_div_of_nonneg_left (by linarith) (by linarith) (by linarith)
    rw [e1] at c; linarith
  · intro hlt
    have a : ∀ n : ℕ, (n : ℝ) < r → ∑ k ∈ range n, 1 / (r - k) ≤ Real.log r - Real.log (r - n) := by
      intro n
      induction n with
      | zero => intro _; simp
      | succ n ih =>
        intro hn
        push_cast at hn
        have h3 := (log_between (a := r - n) (b := r - n - 1) (by linarith) (by linarith)).1
        have h4 := ih (by linarith)
        rw [sum_range_succ]
        have e1 : r - n - (r - n - 1) = 1 := by ring
        have e2 : r - ((n + 1 : ℕ) : ℝ) = r - n - 1 := by push_cast; ring
        rw [e1] at h3; rw [e2]; linarith
    have b := a (steps d) (by linarith)
    have c := (log_between (a := r - steps d) (b := r - d) (by linarith) (by linarith)).1
    have e1 : r - steps d - (r - d) = d - steps d := by ring
    rw [e1] at c; linarith

private lemma log_ratio_limit {s : ℝ} (hs : 0 < s) (c : ℝ) : Tendsto (fun k : ℝ => Real.log (k * s + c) - Real.log k) atTop (𝓝 (Real.log s)) := by
  have h1 : Tendsto (fun k : ℝ => s + c / k) atTop (𝓝 (s + 0)) := tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)
  rw [add_zero] at h1
  refine ((Real.continuousAt_log hs.ne').tendsto.comp h1).congr' ?_
  have h2 : ∀ᶠ k : ℝ in atTop, 0 < k * s + c :=
    (tendsto_atTop_add_const_right _ c (tendsto_id.atTop_mul_const hs)).eventually_gt_atTop 0
  filter_upwards [eventually_gt_atTop 0, h2] with k hk hk2
  simp only [Function.comp]
  rw [← Real.log_div hk2.ne' hk.ne']
  congr 1; field_simp

/-- **Theorem 5 (c)**, Fleming-Harrington's. As the silent rows grow in number, `h` becomes `-log(1 - d / r)`. -/
theorem turnbull_silent_fh {p s : ℝ} (hp : 0 < p) (hs : p < s) :
    Tendsto (fun k => fh (k * s) (k * p)) atTop (𝓝 (-Real.log (1 - p / s))) := by
  have e : -Real.log (1 - p / s) = Real.log s - Real.log (s - p) := by
    have : 1 - p / s = (s - p) / s := by field_simp [(hp.trans hs).ne']
    rw [this, Real.log_div (by linarith) (by linarith)]; ring
  have h1 := (log_ratio_limit (hp.trans hs) 1).sub (log_ratio_limit (sub_pos.mpr hs) 1)
  have h2 := (log_ratio_limit (hp.trans hs) 0).sub (log_ratio_limit (sub_pos.mpr hs) 0)
  rw [e]
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' h1 h2 ?_ ?_ <;> filter_upwards [eventually_gt_atTop 0] with k hk
  · have := (fh_between (mul_pos hk hp) (mul_le_mul_of_nonneg_left hs.le hk.le)).1
    have e1 : k * s - k * p = k * (s - p) := by ring
    rw [e1] at this; linarith
  · have := (fh_between (mul_pos hk hp) (mul_le_mul_of_nonneg_left hs.le hk.le)).2 (mul_lt_mul_of_pos_left hs hk)
    have e1 : k * s - k * p = k * (s - p) := by ring
    rw [e1] at this; simp only [add_zero]; linarith

/-- **Theorem 5 (c)**: and `exp(-h)` becomes Kaplan-Meier's `1 - d / r`, at the last age too, where all that are left fail. -/
theorem turnbull_silent_fh_km {p s : ℝ} (hp : 0 < p) (hs : p ≤ s) :
    Tendsto (fun k => Real.exp (-fh (k * s) (k * p))) atTop (𝓝 (1 - p / s)) := by
  rcases hs.lt_or_eq with h | rfl
  · have h1 : 0 < 1 - p / s := by rw [sub_pos, div_lt_one (hp.trans h)]; exact h
    have := (Real.continuous_exp.tendsto _).comp (turnbull_silent_fh hp h).neg
    rw [neg_neg, Real.exp_log h1] at this
    exact this
  · rw [div_self hp.ne', sub_self]
    refine Real.tendsto_exp_neg_atTop_nhds_zero.comp ?_
    refine tendsto_atTop_mono' _ ?_ (Real.tendsto_log_atTop.comp (tendsto_atTop_add_const_right _ 1 (tendsto_id.atTop_mul_const hp)))
    filter_upwards [eventually_gt_atTop 0] with k hk
    have := (fh_between (mul_pos hk hp) le_rfl).1
    simpa using this

/-- **Theorem 5 (c)**, the variance: Fleming-Harrington's squares come to the proportion `1 / (ν + λ)`, as those of Kaplan-Meier's
`d / (r (r - d))`. -/
theorem turnbull_silent_fh_var {p s : ℝ} (hp : 0 < p) (hs : p < s) :
    Tendsto (fun k => k * fhVar (k * s) (k * p)) atTop (𝓝 (p / (s * (s - p)))) := by
  have hs0 := hp.trans hs
  have hsp := sub_pos.mpr hs
  -- `1 / a²` between neighbours
  have between : ∀ {r d : ℝ}, 0 < d → d + 1 < r →
      1 / (r - d + 2) - 1 / (r + 1) ≤ fhVar r d ∧ fhVar r d ≤ 1 / (r - d) - 1 / r + 1 / (r - d) ^ 2 := by
    intro r d hd hr
    obtain ⟨h1, h2⟩ := steps_spec hd
    have a : ∀ n : ℕ, (n : ℝ) + 1 < r → 1 / (r - n + 1) - 1 / (r + 1) ≤ ∑ k ∈ range n, 1 / (r - k) ^ 2 ∧
        ∑ k ∈ range n, 1 / (r - k) ^ 2 ≤ 1 / (r - n) - 1 / r := by
      intro n
      induction n with
      | zero => intro _; simp
      | succ n ih =>
        intro hn
        push_cast at hn
        obtain ⟨h3, h4⟩ := ih (by linarith)
        have hx : 1 < r - n := by linarith
        generalize ex : r - n = x at *
        have e1 : r - ((n + 1 : ℕ) : ℝ) = x - 1 := by push_cast; linarith
        rw [sum_range_succ, ex, e1]
        have b1 : 1 / x - 1 / (x + 1) ≤ 1 / x ^ 2 := by
          rw [div_sub_div _ _ (by linarith) (by linarith), div_le_div_iff₀ (by positivity) (by positivity)]; nlinarith
        have b2 : 1 / x ^ 2 ≤ 1 / (x - 1) - 1 / x := by
          rw [div_sub_div _ _ (by linarith) (by linarith), div_le_div_iff₀ (by positivity) (mul_pos (by linarith) (by linarith))]
          nlinarith
        have e2 : x - 1 + 1 = x := by ring
        rw [e2]
        exact ⟨by linarith, by linarith⟩
    obtain ⟨b1, b2⟩ := a (steps d) (by linarith)
    have hq : 0 < r - d := by linarith
    have hq2 : 0 < r - steps d := by linarith
    unfold fhVar
    constructor
    · have c1 : 1 / (r - d + 2) ≤ 1 / (r - steps d + 1) := one_div_le_one_div_of_le (by linarith) (by linarith)
      have c2 : 0 ≤ (d - steps d) / (r - steps d) ^ 2 := div_nonneg (by linarith) (by positivity)
      linarith
    · have c1 : 1 / (r - steps d) ≤ 1 / (r - d) := one_div_le_one_div_of_le hq (by linarith)
      have c2 : (d - steps d) / (r - steps d) ^ 2 ≤ 1 / (r - d) ^ 2 :=
        div_le_div₀ zero_le_one (by linarith) (by positivity) (pow_le_pow_left₀ hq.le (by linarith) 2)
      linarith
  have lim : ∀ {u : ℝ} (c : ℝ), 0 < u → Tendsto (fun k : ℝ => k * (1 / (k * u + c))) atTop (𝓝 (1 / u)) := by
    intro u c hu
    have h1 : Tendsto (fun k : ℝ => 1 / (u + c / k)) atTop (𝓝 (1 / (u + 0))) :=
      tendsto_const_nhds.div (tendsto_const_nhds.add (tendsto_const_nhds.div_atTop tendsto_id)) (by simpa using hu.ne')
    rw [add_zero] at h1
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with k hk
    have : k * u + c = k * (u + c / k) := by field_simp
    rw [this, one_div, one_div, mul_inv, ← mul_assoc, mul_inv_cancel₀ hk.ne', one_mul]
  have e : p / (s * (s - p)) = 1 / (s - p) - 1 / s := by field_simp; ring
  have l1 := (lim 2 hsp).sub (lim 1 hs0)
  have l2 := ((lim 0 hsp).sub (lim 0 hs0)).add ((lim 0 hsp).mul ((tendsto_inv_atTop_zero).mul ((lim 0 hsp))))
  rw [zero_mul, mul_zero, add_zero] at l2
  rw [e]
  have big : ∀ᶠ k : ℝ in atTop, 0 < k ∧ k * p + 1 < k * s := by
    filter_upwards [eventually_gt_atTop 0, (tendsto_id.atTop_mul_const hsp).eventually_gt_atTop 1] with k hk hk2
    simp only [id] at hk2
    exact ⟨hk, by linarith⟩
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' l1 l2 ?_ ?_ <;> filter_upwards [big] with k ⟨hk, hk2⟩ <;>
    have e1 : k * (s - p) = k * s - k * p := by ring
  · have := mul_le_mul_of_nonneg_left (between (mul_pos hk hp) hk2).1 hk.le
    rw [e1]; linarith
  · have := mul_le_mul_of_nonneg_left (between (mul_pos hk hp) hk2).2 hk.le
    refine this.trans (le_of_eq ?_)
    have : k * s - k * p ≠ 0 := by linarith
    simp only [add_zero]; rw [e1]; field_simp

end Surpyval.RowsSilentTurnbull

#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_share
#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_rest
#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_counts
#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_km_na
#print axioms Surpyval.RowsSilentTurnbull.fh_between
#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_fh
#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_fh_km
#print axioms Surpyval.RowsSilentTurnbull.turnbull_silent_fh_var
