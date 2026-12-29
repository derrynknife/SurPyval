import SurpyvalProofs.LargerFamiliesGamma
import SurpyvalProofs.LargerFamiliesExpoShape
import SurpyvalProofs.LargerFamiliesCeilings

/-!
Lemma 3 of larger_families.rst at work, with Theorems 4 and 8: what no member with a shape between two others is above, from bounds on the
members at some shapes and the values of single members at others. It is one part of the ceilings of Theorems 6 and 11.
-/

open Real Set
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape
open Surpyval.LargerFamiliesCeilings

namespace Surpyval.LargerFamiliesShapes

variable {W : ℝ × ℝ × ℝ → ℝ} {C : ℝ → ℝ} {N : ℝ}

/-- What stays of `W` when the part of the shape is taken off. -/
def Rest (W : ℝ × ℝ × ℝ → ℝ) (C : ℝ → ℝ) (N : ℝ) : ℝ × ℝ × ℝ → ℝ := fun p => W p - N * C p.1

/-- Between two members, one at each side of the shape `q`, there is a member at `q`, and `Rest` is no lower there than on the line between
the two. -/
lemma at_shape (hc : ConcaveOn ℝ Params (Rest W C N)) {x y : ℝ × ℝ × ℝ} (hx : x ∈ Params) (hy : y ∈ Params) {q : ℝ} (h1 : x.1 < q)
    (h2 : q ≤ y.1) : ∃ z ∈ Params, z.1 = q ∧
      (y.1 - q) * Rest W C N x + (q - x.1) * Rest W C N y ≤ (y.1 - x.1) * Rest W C N z := by
  have hd : 0 < y.1 - x.1 := by linarith
  have ha : 0 ≤ (y.1 - q) / (y.1 - x.1) := div_nonneg (by linarith) hd.le
  have hb : 0 ≤ (q - x.1) / (y.1 - x.1) := div_nonneg (by linarith) hd.le
  have hab : (y.1 - q) / (y.1 - x.1) + (q - x.1) / (y.1 - x.1) = 1 := by field_simp; ring
  refine ⟨((y.1 - q) / (y.1 - x.1)) • x + ((q - x.1) / (y.1 - x.1)) • y, hc.1 hx hy ha hb hab, ?_, ?_⟩
  · simp only [Prod.fst_add, Prod.smul_fst, smul_eq_mul]; field_simp; ring
  · have h := mul_le_mul_of_nonneg_left (hc.2 hx hy ha hb hab) hd.le
    refine le_trans (le_of_eq ?_) h
    simp only [smul_eq_mul]; field_simp

/-- To the right of the shape `q`: if no member there has a `Rest` above `U`, and one at the shape `p < q` has `L` or more, no member at a
shape from `q` on has more than the line through the two. -/
theorem families_ceiling_right (hc : ConcaveOn ℝ Params (Rest W C N)) {p q U L : ℝ} (hpq : p < q)
    (hU : ∀ z ∈ Params, z.1 = q → Rest W C N z ≤ U) {x : ℝ × ℝ × ℝ} (hx : x ∈ Params) (hxp : x.1 = p) (hL : L ≤ Rest W C N x)
    {y : ℝ × ℝ × ℝ} (hy : y ∈ Params) (hqy : q ≤ y.1) : Rest W C N y ≤ line p L q U y.1 := by
  obtain ⟨z, hz, hz1, h⟩ := at_shape hc hx hy (by rw [hxp]; exact hpq) hqy
  have hu := hU z hz hz1
  rw [hxp] at h
  have hd : 0 < q - p := by linarith
  have h1 := mul_le_mul_of_nonneg_left hL (show 0 ≤ y.1 - q by linarith)
  have h2 := mul_le_mul_of_nonneg_left hu (show 0 ≤ y.1 - p by linarith)
  have e : line p L q U y.1 = ((y.1 - p) * U - (y.1 - q) * L) / (q - p) := by simp only [line]; field_simp; ring
  rw [e, le_div_iff₀ hd]; linarith

/-- To the left of the shape `r`, in the same way from a member at `s > r`; it holds down to the shape 0. -/
theorem families_ceiling_left (hc : ConcaveOn ℝ Params (Rest W C N)) {r s U L : ℝ} (hrs : r < s)
    (hU : ∀ z ∈ Params, z.1 = r → Rest W C N z ≤ U) {x : ℝ × ℝ × ℝ} (hx : x ∈ Params) (hxs : x.1 = s) (hL : L ≤ Rest W C N x)
    {y : ℝ × ℝ × ℝ} (hy : y ∈ Params) (hyr : y.1 ≤ r) : Rest W C N y ≤ line r U s L y.1 := by
  rcases hyr.eq_or_lt with h0 | h0
  · refine (hU y hy h0).trans (le_of_eq ?_); simp [line, h0]
  obtain ⟨z, hz, hz1, h⟩ := at_shape hc hy hx h0 (by rw [hxs]; exact hrs.le)
  have hu := hU z hz hz1
  rw [hxs] at h
  have hd : 0 < s - r := by linarith
  have h1 := mul_le_mul_of_nonneg_left hL (show 0 ≤ r - y.1 by linarith)
  have h2 := mul_le_mul_of_nonneg_left hu (show 0 ≤ s - y.1 by linarith)
  have e : line r U s L y.1 = ((s - y.1) * U - (r - y.1) * L) / (s - r) := by simp only [line]; field_simp; ring
  rw [e, le_div_iff₀ hd]; linarith

/-- What is known at the shapes about a cell `[k₁, k₂]`: a line on each side, each from a bound on all members at the near shape and one
member at the far one. -/
structure Known2 (W : ℝ × ℝ × ℝ → ℝ) (C : ℝ → ℝ) (N k₁ k₂ : ℝ) where
  /-- the shapes: `p < q ≤ k₁` and `k₂ ≤ r < s` -/
  (p q r s : ℝ)
  /-- the values -/
  (Lp Uq Ur Ls : ℝ)
  hpq : p < q
  hq : q ≤ k₁
  hr : k₂ ≤ r
  hrs : r < s
  below_q : ∀ z ∈ Params, z.1 = q → Rest W C N z ≤ Uq
  below_r : ∀ z ∈ Params, z.1 = r → Rest W C N z ≤ Ur
  at_p : ∃ x ∈ Params, x.1 = p ∧ Lp ≤ Rest W C N x
  at_s : ∃ x ∈ Params, x.1 = s ∧ Ls ≤ Rest W C N x

/-- `C` plus the lower of the two lines. -/
noncomputable def Known2.top {k₁ k₂ : ℝ} (c : Known2 W C N k₁ k₂) (k : ℝ) : ℝ :=
  N * C k + min (line c.p c.Lp c.q c.Uq k) (line c.r c.Ur c.s c.Ls k)

/-- **Lemma 3** of larger_families.rst for members: in the cell none is above `N C(k)` plus the lower of the two lines; and that is nowhere in
the cell above its values at the two ends and, where the lines cross in it, at the crossing. -/
theorem families_cell {k₁ k₂ : ℝ} (hc : ConcaveOn ℝ Params (Rest W C N)) (hC : ConvexOn ℝ (Icc k₁ k₂) fun k => N * C k)
    (c : Known2 W C N k₁ k₂) {B : ℝ} (h1 : c.top k₁ ≤ B) (h2 : c.top k₂ ≤ B)
    (hcross : ∀ k ∈ Icc k₁ k₂, line c.p c.Lp c.q c.Uq k = line c.r c.Ur c.s c.Ls k → c.top k ≤ B)
    {y : ℝ × ℝ × ℝ} (hy : y ∈ Params) (hk : y.1 ∈ Icc k₁ k₂) : W y ≤ B := by
  obtain ⟨x, hx, hxp, hL⟩ := c.at_p
  obtain ⟨x', hx', hxs, hL'⟩ := c.at_s
  have a := families_ceiling_right hc c.hpq c.below_q hx hxp hL hy (c.hq.trans hk.1)
  have b := families_ceiling_left hc c.hrs c.below_r hx' hxs hL' hy (hk.2.trans c.hr)
  have t : W y ≤ c.top y.1 := by
    have := le_min a b
    simp only [Rest] at this; simp only [Known2.top]; linarith
  refine t.trans ?_
  rcases families_highest_of_lines hC c.p c.Lp c.q c.Uq c.r c.Ur c.s c.Ls hk with h | ⟨z, hz, he, h⟩
  · exact h.trans (max_le h1 h2)
  · exact h.trans (max_le (max_le h1 h2) (hcross z hz he))

/-- Below the least shape looked at, `k₂`, down to 0, where only the line from the right is known. -/
theorem families_cell_at_zero {k₂ r s U L : ℝ} (hc : ConcaveOn ℝ Params (Rest W C N)) (hC : ConvexOn ℝ (Ioc 0 k₂) fun k => N * C k)
    (hr : k₂ ≤ r) (hrs : r < s) (hU : ∀ z ∈ Params, z.1 = r → Rest W C N z ≤ U) {x : ℝ × ℝ × ℝ} (hx : x ∈ Params) (hxs : x.1 = s)
    (hL : L ≤ Rest W C N x) {B : ℝ} (h2 : N * C k₂ + line r U s L k₂ ≤ B)
    (h0 : ∀ e > 0, ∃ d > 0, ∀ k, 0 < k → k < d → N * C k + line r U s L k ≤ B + e)
    {y : ℝ × ℝ × ℝ} (hy : y ∈ Params) (hk : y.1 ≤ k₂) : W y ≤ B := by
  have b := families_ceiling_left hc hrs hU hx hxs hL hy (hk.trans hr)
  have t : W y ≤ N * C y.1 + line r U s L y.1 := by simp only [Rest] at b; linarith
  refine t.trans (le_of_forall_pos_le_add fun e he => ?_)
  obtain ⟨d, hd, hd2⟩ := h0 e he
  have hy0 : 0 < y.1 := hy.1
  -- convex between a shape next to 0 and `k₂`
  set k := min (d / 2) y.1 with hkd
  have k0 : 0 < k := lt_min (by linarith) hy0
  have hconv := convex_add_line hC r U s L
  have := hconv.le_max_of_mem_Icc (x := k) (y := k₂) (z := y.1) ⟨k0, (min_le_right _ _).trans hk⟩ ⟨hy0.trans_le hk, le_rfl⟩
    ⟨min_le_right _ _, hk⟩
  exact this.trans (max_le (hd2 k k0 (lt_of_le_of_lt (min_le_left _ _) (by linarith))) (by linarith))

/-! ## The two families -/

/-- The log-likelihood of the `GeneralizedGamma` with `Q > 0` in `(k, ρ, a)`. -/
noncomputable def ggW (rows : List Row) (p : ℝ × ℝ × ℝ) : ℝ := logLik rows (ggamma (p.2.2 / p.2.1) (√p.1 / p.2.1) (1 / √p.1))

/-- That of the `ExpoWeibull` in `(μ, ρ, a)`. -/
noncomputable def ewW (rows : List Row) (p : ℝ × ℝ × ℝ) : ℝ :=
  logLik rows (expow (exp ((p.2.2 - p.1 * log p.1) / p.2.1)) (p.2.1 / p.1) p.1)

theorem gg_rest_concave {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ConcaveOn ℝ Params (Rest (ggW rows) gc (total rows)) :=
  ggamma_jointly_concave h

theorem ew_rest_concave {rows : List Row} (h : ∀ row ∈ rows, row.Legal) :
    ConcaveOn ℝ Params (Rest (ewW rows) (fun m => m * log m - m) (total rows)) :=
  expow_jointly_concave h

lemma total_nonneg {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : 0 ≤ total rows :=
  List.sum_nonneg fun x hx => by obtain ⟨r, hr', rfl⟩ := List.mem_map.1 hx; exact (h r hr').1.le

/-- The parts of the shape are convex, so `families_cell` and `families_cell_at_zero` hold for both. -/
theorem gg_shape_convex {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ConvexOn ℝ (Ioi 0) fun k => total rows * gc k :=
  ggamma_constant_convex.smul (total_nonneg h)

theorem ew_shape_convex {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ConvexOn ℝ (Ioi 0) fun m => total rows * (m * log m - m) :=
  (families_constant_convex efamily fun s hs => expow_integral s hs).smul (total_nonneg h)

end Surpyval.LargerFamiliesShapes

#print axioms Surpyval.LargerFamiliesShapes.families_ceiling_right
#print axioms Surpyval.LargerFamiliesShapes.families_ceiling_left
#print axioms Surpyval.LargerFamiliesShapes.families_cell
#print axioms Surpyval.LargerFamiliesShapes.families_cell_at_zero
#print axioms Surpyval.LargerFamiliesShapes.gg_rest_concave
#print axioms Surpyval.LargerFamiliesShapes.ew_rest_concave
