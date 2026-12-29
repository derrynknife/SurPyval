import SurpyvalProofs.GrowthChangeModel

/-!
# A change at a time: one number is left

Theorem 14 of `docs/proofs/growth.rst`. At a given `τ` put `v` for the clock's time watched times `b`, and `p` for the share of it before the change (`change_coords`). Then `P` is `bracket v p + n w(v)` and what depends on `τ` alone; `hh v` is the greatest of the bracket over `p`. `v` may be any real number here: below 0 the rate rises.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthChangeShares

open GrowthInflectionModel GrowthInflectionLimits GrowthChangeModel GrowthCeiling

/-- The bracket of `h`. -/
noncomputable def bracket (n₁ n₂ a₁ a₂ v p : ℝ) : ℝ := n₁ * log p + n₂ * log (1 - p) - v * (p * a₁ + (1 - p) * a₂)

/-- `w` of the page, `-log ((1 - e^(-v)) / v)`, which is 0 at `v = 0`. -/
noncomputable def ww (v : ℝ) : ℝ := -log (ee (-v) 1)

/-- `h` of the page. -/
noncomputable def hh (n₁ n₂ a₁ a₂ v : ℝ) : ℝ := sSup (bracket n₁ n₂ a₁ a₂ v '' Ioo 0 1)

lemma ww_eq {v : ℝ} (hv : v ≠ 0) : ww v = -log ((1 - exp (-v)) / v) := by
  unfold ww; rw [ee_eq (neg_ne_zero.2 hv), mul_one, div_neg, ← neg_div, neg_sub]

lemma ww_zero : ww 0 = 0 := by unfold ww; rw [neg_zero, ee_flat, log_one, neg_zero]

/-- The rate that rises is the same seen from the other end. -/
lemma ww_neg (v : ℝ) : ww (-v) = ww v - v := by
  unfold ww; rw [neg_neg, ee_neg, mul_one, log_mul (exp_pos _).ne' (ee_pos _ one_pos).ne', log_exp]; ring

variable {ι : Type*} [Fintype ι] {D : OneSystem ι}

/-- What depends on `τ` alone. -/
noncomputable def fixedC (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := -(D.many E * log (τ - D.s)) - (D.N - D.many E) * log (D.T - τ)

/-- The page's `a_1` and `a_2`. -/
noncomputable def aa1 (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := A1 D E τ / (τ - D.s)
noncomputable def aa2 (D : OneSystem ι) (E : Finset ι) (τ : ℝ) : ℝ := A2 D E τ / (D.T - τ)

/-- `P` in `v` and `p`. -/
noncomputable def shareP (D : OneSystem ι) (E : Finset ι) (τ v p : ℝ) : ℝ := bracket (D.many E) (D.N - D.many E) (aa1 D E τ) (aa2 D E τ) v p + D.N * ww v + fixedC D E τ

section
variable {τ : ℝ} (h1 : D.s < τ) (h2 : τ < D.T)
include h1 h2

/-- **Theorem 14** of growth.rst, the coordinates: with `b (τ - s) = v p` and `c (T - τ) = v (1 - p)`. -/
theorem change_coords (E : Finset ι) {b k : ℝ} (hk : 0 < k) :
    let p := (τ - D.s) / len D k τ
    let v := b * len D k τ
    0 < p ∧ p < 1 ∧ b * (τ - D.s) = v * p ∧ b * k * (D.T - τ) = v * (1 - p) ∧ changeP D E b k τ = shareP D E τ v p := by
  classical
  intro p v
  have u1 := sub_pos.2 h1
  have u2 := sub_pos.2 h2
  have L : 0 < len D k τ := by unfold len; positivity
  have eL : len D k τ = (τ - D.s) + k * (D.T - τ) := rfl
  have q : 1 - p = k * (D.T - τ) / len D k τ := by simp only [p]; rw [eq_div_iff L.ne', sub_mul, div_mul_cancel₀ _ L.ne', eL]; ring
  have p0 : 0 < p := div_pos u1 L
  have q0 : 0 < 1 - p := by rw [q]; positivity
  have e1 : b * (τ - D.s) = v * p := by simp only [v, p]; field_simp
  have e2 : b * k * (D.T - τ) = v * (1 - p) := by rw [q]; simp only [v]; field_simp
  refine ⟨p0, by linarith, e1, e2, ?_⟩
  have sc : ee (-b) (len D k τ) = len D k τ * ee (-v) 1 := by
    rcases eq_or_ne b 0 with z | z
    · simp only [v, z, zero_mul, neg_zero, ee_flat, mul_one]
    · have m1 := ee_mul (-b) (len D k τ)
      have m2 := ee_mul (-v) 1
      have : -v * 1 = -b * len D k τ := by simp only [v]; ring
      rw [this, ← m1] at m2
      refine mul_left_cancel₀ (neg_ne_zero.2 z) ?_
      rw [← m2]; simp only [v]; ring
  have t1 : b * A1 D E τ = v * (p * aa1 D E τ) := by unfold aa1; rw [← mul_assoc, ← e1]; field_simp
  have t2 : b * k * A2 D E τ = v * ((1 - p) * aa2 D E τ) := by unfold aa2; rw [← mul_assoc, ← e2]; field_simp
  have l1 : log p = log (τ - D.s) - log (len D k τ) := log_div u1.ne' L.ne'
  have l2 : log (1 - p) = log k + log (D.T - τ) - log (len D k τ) := by rw [q, log_div (by positivity) L.ne', log_mul hk.ne' u2.ne']
  have n2 : D.many Eᶜ = D.N - D.many E := by have := many_add (D := D) E; linarith
  unfold changeP shareP bracket ww fixedC
  rw [t1, t2, sc, log_mul L.ne' (ee_pos _ one_pos).ne', l1, l2, n2]; ring

/-- And back: every `v` and `p` is a `b` and a `k`. -/
theorem change_back (E : Finset ι) (v : ℝ) {p : ℝ} (p0 : 0 < p) (p1 : p < 1) : ∃ b k, 0 < k ∧ (0 < v → 0 < b) ∧ (v = 0 → b = 0) ∧ (v < 0 → b < 0) ∧ changeP D E b k τ = shareP D E τ v p := by
  have u1 := sub_pos.2 h1
  have u2 := sub_pos.2 h2
  have q0 : 0 < 1 - p := by linarith
  have k0 : 0 < (1 - p) * (τ - D.s) / (p * (D.T - τ)) := by positivity
  have L : len D ((1 - p) * (τ - D.s) / (p * (D.T - τ))) τ = (τ - D.s) / p := by unfold len; field_simp; ring
  refine ⟨v * p / (τ - D.s), _, k0, fun hv => by positivity, fun hv => by rw [hv]; simp, fun hv => div_neg_of_neg_of_pos (mul_neg_of_neg_of_pos hv p0) u1, ?_⟩
  obtain ⟨-, -, -, -, e⟩ := change_coords (D := D) h1 h2 E (b := v * p / (τ - D.s)) k0
  rw [e, L]
  congr 1 <;> field_simp
end

/-! ## `h` and `w` -/

section
variable {n₁ n₂ a₁ a₂ : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂)
include h1 h2

lemma bracket_cont (v : ℝ) : ContinuousOn (bracket n₁ n₂ a₁ a₂ v) (Ioo 0 1) := fun p hp => by
  have a : p ≠ 0 := hp.1.ne'
  have b : 1 - p ≠ 0 := by linarith [hp.2]
  have c : ContinuousAt (fun p => bracket n₁ n₂ a₁ a₂ v p) p := by
    unfold bracket
    have l1 : ContinuousAt (fun p : ℝ => log p) p := continuousAt_log a
    have l2 : ContinuousAt (fun p : ℝ => log (1 - p)) p := (by fun_prop : ContinuousAt (fun p : ℝ => 1 - p) p).log b
    have l3 : Continuous fun p : ℝ => v * (p * a₁ + (1 - p) * a₂) := by fun_prop
    exact ((l1.const_mul n₁).add (l2.const_mul n₂)).sub l3.continuousAt
  exact c.continuousWithinAt

/-- The bracket is strictly concave in `p`. -/
lemma bracket_concave (v : ℝ) : StrictConcaveOn ℝ (Ioo 0 1) (bracket n₁ n₂ a₁ a₂ v) := by
  refine ⟨convex_Ioo 0 1, fun x hx y hy hxy p q hp hq hpq => ?_⟩
  have c1 := strictConcaveOn_log_Ioi.2 (show x ∈ Ioi (0:ℝ) from hx.1) (show y ∈ Ioi (0:ℝ) from hy.1) hxy hp hq hpq
  have c2 := strictConcaveOn_log_Ioi.2 (show 1 - x ∈ Ioi (0:ℝ) from sub_pos.2 hx.2) (show 1 - y ∈ Ioi (0:ℝ) from sub_pos.2 hy.2) (fun e => hxy (by linarith)) hp hq hpq
  simp only [smul_eq_mul] at c1 c2 ⊢
  have q1 : q = 1 - p := by linarith
  have e : p * (1 - x) + q * (1 - y) = 1 - (p * x + q * y) := by rw [q1]; ring
  rw [e] at c2
  have d1 := mul_lt_mul_of_pos_left c1 h1
  have d2 := mul_lt_mul_of_pos_left c2 h2
  unfold bracket
  have : v * ((p * x + q * y) * a₁ + (1 - (p * x + q * y)) * a₂) = p * (v * (x * a₁ + (1 - x) * a₂)) + q * (v * (y * a₁ + (1 - y) * a₂)) := by rw [q1]; ring
  rw [this]; linarith

/-- **Theorem 14** of growth.rst: the maximum over `p` is reached, at one `p`. -/
theorem growth_change_top (v : ℝ) : ∃ p ∈ Ioo (0:ℝ) 1, hh n₁ n₂ a₁ a₂ v = bracket n₁ n₂ a₁ a₂ v p ∧ (∀ q ∈ Ioo (0:ℝ) 1, bracket n₁ n₂ a₁ a₂ v q ≤ bracket n₁ n₂ a₁ a₂ v p) ∧ ∀ q ∈ Ioo (0:ℝ) 1, bracket n₁ n₂ a₁ a₂ v q = bracket n₁ n₂ a₁ a₂ v p → q = p := by
  -- the logs go to minus infinity at the ends
  set B := |v| * (|a₁| + |a₂|) with eB
  have lin : ∀ p ∈ Ioo (0:ℝ) 1, |v * (p * a₁ + (1 - p) * a₂)| ≤ B := fun p hp => by
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans ?_) (abs_nonneg v)
    rw [abs_mul, abs_mul, abs_of_pos hp.1, abs_of_pos (sub_pos.2 hp.2)]
    exact add_le_add (mul_le_of_le_one_left (abs_nonneg _) hp.2.le) (mul_le_of_le_one_left (abs_nonneg _) (by linarith [hp.1]))
  set c := bracket n₁ n₂ a₁ a₂ v (1 / 2) with ec
  have half : (1/2:ℝ) ∈ Ioo (0:ℝ) 1 := by constructor <;> norm_num
  set δ := min (1 / 4) (min (exp ((c - B) / n₁)) (exp ((c - B) / n₂))) with eδ
  have δ0 : 0 < δ := lt_min (by norm_num) (lt_min (exp_pos _) (exp_pos _))
  have δ4 : δ ≤ 1 / 4 := min_le_left _ _
  have out : ∀ p ∈ Ioo (0:ℝ) 1, p < δ ∨ 1 - δ < p → bracket n₁ n₂ a₁ a₂ v p ≤ c := fun p hp hh => by
    have l1 := log_nonpos hp.1.le hp.2.le
    have l2 := log_nonpos (sub_pos.2 hp.2).le (by linarith [hp.1] : 1 - p ≤ 1)
    have b := (abs_le.1 (lin p hp)).1
    unfold bracket
    rcases hh with e | e
    · have : log p ≤ (c - B) / n₁ := by rw [log_le_iff_le_exp hp.1]; exact e.le.trans ((min_le_right _ _).trans (min_le_left _ _))
      rw [le_div_iff₀ h1] at this
      have := mul_nonpos_of_nonneg_of_nonpos h2.le l2; linarith
    · have : log (1 - p) ≤ (c - B) / n₂ := by rw [log_le_iff_le_exp (sub_pos.2 hp.2)]; exact (by linarith : 1 - p ≤ δ).trans ((min_le_right _ _).trans (min_le_right _ _))
      rw [le_div_iff₀ h2] at this
      have := mul_nonpos_of_nonneg_of_nonpos h1.le l1; linarith
  have sub : Icc δ (1 - δ) ⊆ Ioo 0 1 := fun p hp => ⟨δ0.trans_le hp.1, by linarith [hp.2]⟩
  obtain ⟨p, hp, top⟩ := isCompact_Icc.exists_isMaxOn (s := Icc δ (1 - δ)) ⟨1 / 2, by linarith, by linarith⟩ ((bracket_cont (a₁ := a₁) (a₂ := a₂) h1 h2 v).mono sub)
  have top := isMaxOn_iff.1 top
  have best : ∀ q ∈ Ioo (0:ℝ) 1, bracket n₁ n₂ a₁ a₂ v q ≤ bracket n₁ n₂ a₁ a₂ v p := fun q hq => by
    by_cases hi : δ ≤ q ∧ q ≤ 1 - δ
    · exact top q hi
    · refine (out q hq ?_).trans (top (1 / 2) ⟨by linarith, by linarith⟩)
      rcases lt_or_ge q δ with l | l
      · exact Or.inl l
      · exact Or.inr (not_le.1 fun m => hi ⟨l, m⟩)
  refine ⟨p, sub hp, ?_, best, fun q hq e => ?_⟩
  · have gr : IsGreatest (bracket n₁ n₂ a₁ a₂ v '' Ioo 0 1) (bracket n₁ n₂ a₁ a₂ v p) := ⟨⟨p, sub hp, rfl⟩, by rintro _ ⟨q, hq, rfl⟩; exact best q hq⟩
    exact gr.csSup_eq
  · exact (bracket_concave (a₁ := a₁) (a₂ := a₂) h1 h2 v).eq_of_isMaxOn (isMaxOn_iff.2 fun r hr => by rw [e]; exact best r hr) (isMaxOn_iff.2 best) hq (sub hp)

lemma bracket_le (v : ℝ) {p : ℝ} (hp : p ∈ Ioo (0:ℝ) 1) : bracket n₁ n₂ a₁ a₂ v p ≤ hh n₁ n₂ a₁ a₂ v := by
  obtain ⟨q, -, e, top, -⟩ := growth_change_top (a₁ := a₁) (a₂ := a₂) h1 h2 v
  rw [e]; exact top p hp

/-- **Theorem 14** of growth.rst: `h` is convex. -/
theorem growth_change_h_convex : ConvexOn ℝ univ (hh n₁ n₂ a₁ a₂) := by
  refine ⟨convex_univ, fun x _ y _ p q hp hq hpq => ?_⟩
  obtain ⟨r, hr, e, -, -⟩ := growth_change_top (a₁ := a₁) (a₂ := a₂) h1 h2 (p • x + q • y)
  rw [e]
  simp only [smul_eq_mul]
  have a := mul_le_mul_of_nonneg_left (bracket_le (a₁ := a₁) (a₂ := a₂) h1 h2 x hr) hp
  have b := mul_le_mul_of_nonneg_left (bracket_le (a₁ := a₁) (a₂ := a₂) h1 h2 y hr) hq
  refine le_trans (le_of_eq ?_) (add_le_add a b)
  have q1 : q = 1 - p := by linarith
  unfold bracket; rw [q1]; ring
end

/-- **Theorem 14** of growth.rst: `w` is concave. -/
theorem growth_change_w_concave : ConcaveOn ℝ univ ww := by
  refine ⟨convex_univ, fun x _ y _ p q hp hq hpq => ?_⟩
  have c := (growth_late_span_convex one_pos).2 (mem_univ (-x)) (mem_univ (-y)) hp hq hpq
  simp only [smul_eq_mul] at c ⊢
  rw [show p * -x + q * -y = -(p * x + q * y) by ring] at c
  unfold ww; linarith

/-- The slope of `w` is below `1 / v`. -/
lemma ww_rise {x y : ℝ} (hx : 0 < x) (hxy : x < y) : ww y - ww x < (y - x) / x := by
  have hy := hx.trans hxy
  have e : ∀ v, 0 < v → ww v = log v - log (1 - exp (-v)) := fun v hv => by
    have : exp (-v) < 1 := Real.exp_lt_one_iff.2 (by linarith)
    rw [ww_eq hv.ne', log_div (by linarith) hv.ne']; ring
  have ex : exp (-x) < 1 := Real.exp_lt_one_iff.2 (by linarith)
  have g : log (1 - exp (-x)) < log (1 - exp (-y)) := log_lt_log (by linarith) (by have := exp_lt_exp.2 (neg_lt_neg hxy); linarith)
  have l := log_le_sub_one_of_pos (div_pos hy hx)
  rw [log_div hy.ne' hx.ne'] at l
  have : y / x - 1 = (y - x) / x := by field_simp
  rw [e x hx, e y hy]; linarith

/-- **Theorem 14** of growth.rst: from `V = n / min(a₁, a₂)` on `h + n w` falls. -/
theorem growth_change_falls {n₁ n₂ a₁ a₂ : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂) (ha : 0 < min a₁ a₂) {x y : ℝ} (hx : (n₁ + n₂) / min a₁ a₂ ≤ x) (hxy : x < y) :
    hh n₁ n₂ a₁ a₂ y + (n₁ + n₂) * ww y < hh n₁ n₂ a₁ a₂ x + (n₁ + n₂) * ww x := by
  have N : 0 < n₁ + n₂ := add_pos h1 h2
  have x0 : 0 < x := (div_pos N ha).trans_le hx
  obtain ⟨p, hp, e, -, -⟩ := growth_change_top (a₁ := a₁) (a₂ := a₂) h1 h2 y
  have a := bracket_le (a₁ := a₁) (a₂ := a₂) h1 h2 x hp
  have m : min a₁ a₂ ≤ p * a₁ + (1 - p) * a₂ := by
    have i1 := mul_le_mul_of_nonneg_left (min_le_left a₁ a₂) hp.1.le
    have i2 := mul_le_mul_of_nonneg_left (min_le_right a₁ a₂) (sub_pos.2 hp.2).le
    linarith
  have d : bracket n₁ n₂ a₁ a₂ y p = bracket n₁ n₂ a₁ a₂ x p - (y - x) * (p * a₁ + (1 - p) * a₂) := by unfold bracket; ring
  have r := mul_lt_mul_of_pos_left (ww_rise x0 hxy) N
  have s := mul_le_mul_of_nonneg_left m (sub_pos.2 hxy).le
  have t : (n₁ + n₂) * ((y - x) / x) ≤ (y - x) * min a₁ a₂ := by
    rw [div_le_iff₀ ha] at hx
    rw [mul_div_assoc', div_le_iff₀ x0]
    have := mul_le_mul_of_nonneg_left hx (sub_pos.2 hxy).le; linarith
  rw [e, d]; linarith

/-- The ceiling after Theorem 15 of growth.rst, Theorem 6 with `h` and `-n w`: from `a` to `b`, `d` the slope of `w` at the middle. -/
theorem growth_change_ceiling {n₁ n₂ a₁ a₂ : ℝ} (h1 : 0 < n₁) (h2 : 0 < n₂) {a b d v : ℝ} (hab : a < b) (hd : HasDerivAt ww d ((a + b) / 2)) (hv : v ∈ Icc a b) :
    hh n₁ n₂ a₁ a₂ v + (n₁ + n₂) * ww v ≤ max (hh n₁ n₂ a₁ a₂ a - (n₁ + n₂) * d * ((b - a) / 2)) (hh n₁ n₂ a₁ a₂ b + (n₁ + n₂) * d * ((b - a) / 2)) + (n₁ + n₂) * ww ((a + b) / 2) := by
  have N : 0 < n₁ + n₂ := add_pos h1 h2
  have c := chord_ceiling (C := hh n₁ n₂ a₁ a₂) (E := fun v => -((n₁ + n₂) * ww v)) (d := -((n₁ + n₂) * d)) hab ((growth_change_h_convex h1 h2).subset (subset_univ _) (convex_Icc a b))
    (((growth_change_w_concave.smul N.le).neg).subset (subset_univ _) (convex_Icc a b)) (hd.const_mul _).neg hv
  simp only [sub_neg_eq_add, neg_mul, ← sub_eq_add_neg] at c
  exact c

end Surpyval.GrowthChangeShares

#print axioms Surpyval.GrowthChangeShares.change_coords
#print axioms Surpyval.GrowthChangeShares.change_back
#print axioms Surpyval.GrowthChangeShares.growth_change_top
#print axioms Surpyval.GrowthChangeShares.growth_change_h_convex
#print axioms Surpyval.GrowthChangeShares.growth_change_w_concave
#print axioms Surpyval.GrowthChangeShares.growth_change_falls
#print axioms Surpyval.GrowthChangeShares.growth_change_ceiling
