import SurpyvalProofs.LargerFamiliesExpoShape
import SurpyvalProofs.LargerFamiliesExpoSecond

/-!
Theorem 9 of larger_families.rst, the paths. Between a member with the shape `m₁` and one with `m₂` the place `z` of each age is led not
along a line but along a solution of `z'' = -2 z' / μ + p (z - z₀) / μ²`. Along it the log density bends no more than Theorem 9 says, at every
age, and Fact 1 then gives the same for the chance of a range. (The page does this with second derivatives at the best point.)
-/

open Real Set MeasureTheory
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesExpoWeibull Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesPrekopa

namespace Surpyval.LargerFamiliesExpoPaths

/-- The log density of `z`, `μ (1 - e^{-v})^{μ - 1} v e^{-v}` with `v = e^z`. -/
noncomputable def Phi (m z : ℝ) : ℝ := log m + ((m - 1) * ell z + z - exp z)

/-- Two powers of `μ`, a solution of the equation (without `z₀`). -/
noncomputable def sol (α β c e m : ℝ) : ℝ := c * m ^ α + e * m ^ β

lemma hasDeriv_sol (α β c e : ℝ) {m : ℝ} (hm : 0 < m) :
    HasDerivAt (sol α β c e) (sol α β (α * c) (β * e) m / m) m := by
  have h1 := (hasDerivAt_rpow_const (x := m) (p := α) (Or.inl hm.ne')).const_mul c
  have h2 := (hasDerivAt_rpow_const (x := m) (p := β) (Or.inl hm.ne')).const_mul e
  refine (h1.add h2).congr_deriv ?_
  rw [rpow_sub_one hm.ne', rpow_sub_one hm.ne', sol]; ring

attribute [local irreducible] sol ell kap bend in
/-- Along a path the log density, with the log of the spread, bends by at most `K / μ²`. -/
theorem path_concave {m₁ m₂ α β p z₀ K : ℝ} (hm₁ : 0 < m₁) (hα : α ^ 2 + α = p) (hβ : β ^ 2 + β = p)
    (core : ∀ m ∈ Icc m₁ m₂, ∀ z, cee (exp z) ^ 2 / bend m (exp z) + p * (z - z₀) * rise m (exp z) + p ≤ K) (c e j k : ℝ)
    (hJ : ∀ m ∈ Icc m₁ m₂, 0 < sol α β j k m) :
    ConcaveOn ℝ (Icc m₁ m₂) fun m => log (sol α β j k m) + Phi m (z₀ + sol α β c e m) + K * log m := by
  have pos : ∀ m ∈ Icc m₁ m₂, 0 < m := fun m hm => hm₁.trans_le hm.1
  -- the first derivative
  let S := sol α β c e
  let S' := fun m => sol α β (α * c) (β * e) m / m
  let R := fun m => sol α β (α * j) (β * k) m / m / sol α β j k m
  let G' := fun m => R m + (1 / m + (ell (z₀ + S m) + rise m (exp (z₀ + S m)) * S' m)) + K * (1 / m)
  have hS : ∀ m ∈ Icc m₁ m₂, HasDerivAt (fun m => z₀ + S m) (S' m) m := fun m hm => (hasDeriv_sol α β c e (pos m hm)).const_add z₀
  have second : ∀ (c e : ℝ), ∀ m ∈ Icc m₁ m₂, HasDerivAt (fun m => sol α β (α * c) (β * e) m / m)
      (-2 * (sol α β (α * c) (β * e) m / m) / m + p * sol α β c e m / m ^ 2) m := by
    intro c e m hm
    have h0 := pos m hm
    refine ((hasDeriv_sol α β (α * c) (β * e) h0).div (hasDerivAt_id m) h0.ne').congr_deriv ?_
    simp only [id, sol]
    field_simp
    linear_combination (c * m ^ α) * hα + (e * m ^ β) * hβ
  have h1 : ∀ m ∈ Icc m₁ m₂, HasDerivAt (fun m => log (sol α β j k m) + Phi m (z₀ + sol α β c e m) + K * log m) (G' m) m := by
    intro m hm
    have h0 := pos m hm
    have hz := hS m hm
    have a1 := (hasDeriv_sol α β j k h0).log (hJ m hm).ne'
    have a2 := (hasDerivAt_log h0.ne').add
      (((((hasDerivAt_id m).sub_const 1).mul ((hasDeriv_ell (z₀ + S m)).comp m hz)).add hz).sub hz.exp)
    have a3 := (hasDerivAt_log h0.ne').const_mul K
    refine ((a1.add a2).add a3).congr_deriv ?_
    simp only [G', R, id, rise, Function.comp, one_div]; ring
  let G'' := fun m => ((-2 * (sol α β (α * j) (β * k) m / m) / m + p * sol α β j k m / m ^ 2) * sol α β j k m -
      sol α β (α * j) (β * k) m / m * (sol α β (α * j) (β * k) m / m)) / sol α β j k m ^ 2 +
    (-(1 / m ^ 2) + (kap (exp (z₀ + S m)) * S' m + ((kap (exp (z₀ + S m)) - bend m (exp (z₀ + S m)) * S' m) * S' m +
      rise m (exp (z₀ + S m)) * (-2 * S' m / m + p * S m / m ^ 2)))) + K * (-(1 / m ^ 2))
  have h2 : ∀ m ∈ Icc m₁ m₂, HasDerivAt G' (G'' m) m := by
    intro m hm
    have h0 := pos m hm
    have hz := hS m hm
    have hinv : HasDerivAt (fun m : ℝ => 1 / m) (-(1 / m ^ 2)) m := by
      simpa only [one_div] using hasDerivAt_inv h0.ne'
    have a1 : HasDerivAt R (((-2 * (sol α β (α * j) (β * k) m / m) / m + p * sol α β j k m / m ^ 2) * sol α β j k m -
        sol α β (α * j) (β * k) m / m * (sol α β (α * j) (β * k) m / m)) / sol α β j k m ^ 2) m :=
      (second j k m hm).div (hasDeriv_sol α β j k h0) (hJ m hm).ne'
    have hk := (hasDeriv_kap (z₀ + S m)).comp m hz
    have hr : HasDerivAt (fun m => rise m (exp (z₀ + S m))) (kap (exp (z₀ + S m)) - bend m (exp (z₀ + S m)) * S' m) m := by
      have h := ((((hasDerivAt_id m).sub_const 1).mul hk).add_const 1).sub hz.exp
      refine h.congr_deriv ?_
      simp only [id, bend, Function.comp]; ring
    have hs2 : HasDerivAt S' (-2 * S' m / m + p * S m / m ^ 2) m := second c e m hm
    have hl : HasDerivAt (fun m => ell (z₀ + S m)) (kap (exp (z₀ + S m)) * S' m) m := (hasDeriv_ell (z₀ + S m)).comp m hz
    have a2 := hinv.add (hl.add (hr.mul hs2))
    exact (a1.add a2).add (hinv.const_mul K)
  have hle : ∀ m ∈ Icc m₁ m₂, G'' m ≤ 0 := by
    intro m hm
    have h0 := pos m hm
    have hj := hJ m hm
    set z := z₀ + S m with hz
    have hvp : 0 < exp z := exp_pos _
    have hB : 0 < bend m (exp z) := lt_of_lt_of_le (expoweibull_bend_ge hvp h0).2 (expoweibull_bend_ge hvp h0).1
    have hcore := core m hm z
    have hc : m * kap (exp z) - rise m (exp z) = cee (exp z) := by rw [rise, cee]; ring
    have e1 : z - z₀ = S m := by rw [hz]; ring
    rw [e1] at hcore
    set u := m * S' m with hu
    have hu' : S' m = u / m := by rw [hu]; field_simp
    set ρ := sol α β (α * j) (β * k) m / sol α β j k m with hρ
    have hρ' : sol α β (α * j) (β * k) m = ρ * sol α β j k m := by rw [hρ]; field_simp
    have e2 : m ^ 2 * G'' m = -(1 + ρ) ^ 2 + p + (2 * cee (exp z) * u - bend m (exp z) * u ^ 2) + p * S m * rise m (exp z) - K := by
      simp only [G'', ← hz, hu', hρ', ← hc]; field_simp; ring
    have e3 : 2 * cee (exp z) * u - bend m (exp z) * u ^ 2 ≤ cee (exp z) ^ 2 / bend m (exp z) := by
      rw [le_div_iff₀ hB]; nlinarith [sq_nonneg (bend m (exp z) * u - cee (exp z))]
    have h3 : m ^ 2 * G'' m ≤ 0 := by rw [e2]; nlinarith [sq_nonneg (1 + ρ)]
    by_contra! h4
    exact absurd (mul_pos (pow_pos h0 2) h4) (not_lt.2 h3)
  have int : interior (Icc m₁ m₂) = Ioo m₁ m₂ := interior_Icc
  refine concaveOn_of_hasDerivWithinAt2_nonpos (convex_Icc _ _) (fun m hm => (h1 m hm).continuousAt.continuousWithinAt)
    (f' := G') (f'' := G'') ?_ ?_ ?_ <;> rw [int]
  · exact fun m hm => (h1 m (Ioo_subset_Icc_self hm)).hasDerivWithinAt
  · exact fun m hm => (h2 m (Ioo_subset_Icc_self hm)).hasDerivWithinAt
  · exact fun m hm => hle m (Ioo_subset_Icc_self hm)

/-! ## Fact 1 with weights that do not add up to 1 -/

/-- If `k` at `w₁ x + w₂ y + c` is at least `E (a / w₁)^a (b / w₂)^b` times the geometric mean of `k₁ x` and `k₂ y`, its integral is at least
`E` times that of theirs. -/
theorem prekopa_weights {k₁ k₂ k : ℝ → ℝ} (h1 : LogConcave k₁) (h2 : LogConcave k₂) (h0 : ∀ x, 0 ≤ k x) (hb1 : BddAbove (range k₁))
    (hb2 : BddAbove (range k₂)) (hi1 : Integrable k₁) (hi2 : Integrable k₂) (hi : Integrable k) {a b w₁ w₂ c E : ℝ} (ha : 0 < a) (hb : 0 < b)
    (hab : a + b = 1) (hw1 : 0 < w₁) (hw2 : 0 < w₂) (hE : 0 < E)
    (H : ∀ x y, E * ((a / w₁) ^ a * (b / w₂) ^ b) * (k₁ x ^ a * k₂ y ^ b) ≤ k (w₁ * x + w₂ * y + c)) :
    E * ((∫ x, k₁ x) ^ a * (∫ x, k₂ x) ^ b) ≤ ∫ x, k x := by
  have s1 : 0 < a / w₁ := by positivity
  have s2 : 0 < b / w₂ := by positivity
  set M := E * ((a / w₁) ^ a * (b / w₂) ^ b) with hM
  have hM0 : 0 < M := by positivity
  have scale : ∀ {f : ℝ → ℝ} {t : ℝ}, LogConcave f → LogConcave fun x => f (t * x) := fun {f t} hf =>
    ⟨fun x => hf.1 _, fun x y a b ha hb hab => by
      have := hf.2 (t * x) (t * y) a b ha hb hab
      have e : a • (t * x) + b • (t * y) = t * (a • x + b • y) := by simp only [smul_eq_mul]; ring
      rwa [e] at this⟩
  have bdd : ∀ {f : ℝ → ℝ} {t : ℝ}, BddAbove (range f) → BddAbove (range fun x => f (t * x)) := fun {f t} hf =>
    hf.mono (by rintro _ ⟨x, rfl⟩; exact ⟨t * x, rfl⟩)
  have key := families_prekopa_line (h := fun x => M⁻¹ * k (x + c)) (scale (t := a / w₁) h1) (scale (t := b / w₂) h2)
    (fun x => mul_nonneg (inv_pos.2 hM0).le (h0 _)) (bdd hb1) (bdd hb2) (hi1.comp_mul_left' s1.ne') (hi2.comp_mul_left' s2.ne')
    ((hi.comp_add_right c).const_mul _) ha hb hab fun x y => by
      have := H (a / w₁ * x) (b / w₂ * y)
      have e : w₁ * (a / w₁ * x) + w₂ * (b / w₂ * y) + c = a * x + b * y + c := by field_simp
      rw [e] at this
      rw [inv_mul_eq_div, le_div_iff₀ hM0]; linarith
  rw [Measure.integral_comp_mul_left, Measure.integral_comp_mul_left, integral_const_mul, integral_add_right_eq_self k c,
    abs_of_pos (inv_pos.2 s1), abs_of_pos (inv_pos.2 s2), smul_eq_mul, smul_eq_mul] at key
  have i1 : 0 ≤ ∫ x, k₁ x := integral_nonneg h1.1
  have i2 : 0 ≤ ∫ x, k₂ x := integral_nonneg h2.1
  rw [mul_rpow (inv_pos.2 s1).le i1, mul_rpow (inv_pos.2 s2).le i2, inv_rpow s1.le, inv_rpow s2.le, le_inv_mul_iff₀ hM0] at key
  have p1 : 0 < (a / w₁) ^ a := rpow_pos_of_pos s1 _
  have p2 : 0 < (b / w₂) ^ b := rpow_pos_of_pos s2 _
  refine le_trans (le_of_eq ?_) key
  rw [hM]; field_simp

end Surpyval.LargerFamiliesExpoPaths

#print axioms Surpyval.LargerFamiliesExpoPaths.path_concave
#print axioms Surpyval.LargerFamiliesExpoPaths.prekopa_weights
