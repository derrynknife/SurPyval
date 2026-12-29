import Mathlib

/-!
# Near enough to a peak: Theorem 1

`docs/proofs/weibull_direct_any.rst`, Theorem 1, for any function `ℓ` of finitely many numbers with continuous third slopes on an open convex set, and the known fact that it uses (Banach 1938, `weibullAny_cubic_mixed`): a bound of the
third slope along one direction three times is one along any three directions.

`slope ℓ p v`, `bend ℓ p v w` and `third ℓ p u v w` are the slopes of `ℓ` at `p` along the directions given. Lengths are `len ℓ p0 v = √(v'Jv)` with `J` minus the second slopes at `p0`.
-/

open Real Set Filter Topology

namespace Surpyval.WeibullAnyNear

variable {V : Type*} [NormedAddCommGroup V] [NormedSpace ℝ V]

/-! ## A symmetric form with a length that comes from a product -/

/-- A product: symmetric, and above 0 on each vector but 0. -/
structure Product (B : V →L[ℝ] V →L[ℝ] ℝ) : Prop where
  symm : ∀ v w, B v w = B w v
  pos : ∀ v, v ≠ 0 → 0 < B v v

/-- The length. -/
noncomputable def size (B : V →L[ℝ] V →L[ℝ] ℝ) (v : V) : ℝ := √(B v v)

section
variable {B : V →L[ℝ] V →L[ℝ] ℝ} (hB : Product B)
include hB

lemma Product.nonneg (v : V) : 0 ≤ B v v := by
  rcases eq_or_ne v 0 with rfl | h
  · simp
  · exact (hB.pos v h).le

lemma size_sq (v : V) : size B v ^ 2 = B v v := sq_sqrt (hB.nonneg v)

omit hB in
lemma size_nonneg (v : V) : 0 ≤ size B v := sqrt_nonneg _

omit hB in
lemma size_zero : size B 0 = 0 := by simp [size]

lemma size_pos {v : V} (h : v ≠ 0) : 0 < size B v := sqrt_pos.mpr (hB.pos v h)

omit hB in
lemma size_smul (c : ℝ) (v : V) : size B (c • v) = |c| * size B v := by
  have : B (c • v) (c • v) = c ^ 2 * B v v := by simp; ring
  rw [size, this, sqrt_mul (sq_nonneg c), sqrt_sq_eq_abs, size]

/-- The inequality of Cauchy and Schwarz. -/
lemma product_le (v w : V) : |B v w| ≤ size B v * size B w := by
  refine abs_le_of_sq_le_sq ?_ (mul_nonneg (size_nonneg v) (size_nonneg w))
  rw [mul_pow, size_sq hB, size_sq hB]
  rcases eq_or_ne w 0 with rfl | h
  · simp
  · have p := hB.pos w h
    have k := hB.nonneg (B w w • v - B v w • w)
    have e : B (B w w • v - B v w • w) (B w w • v - B v w • w) = B w w * (B v v * B w w - B v w ^ 2) := by
      simp only [map_sub, map_smul, sub_apply, smul_apply, smul_eq_mul]; rw [hB.symm w v]; ring
    rw [e] at k
    linarith [(mul_nonneg_iff_of_pos_left p).mp k]

lemma size_add_le (v w : V) : size B (v + w) ≤ size B v + size B w := by
  refine (abs_le.mp (abs_le_of_sq_le_sq ?_ (add_nonneg (size_nonneg v) (size_nonneg w)))).2
  have e : B (v + w) (v + w) = B v v + 2 * B v w + B w w := by simp only [map_add, add_apply]; rw [hB.symm w v]; ring
  rw [size_sq hB, e, add_sq, size_sq hB, size_sq hB]
  linarith [(abs_le.mp (product_le hB v w)).2]

omit hB in
lemma size_neg (v : V) : size B (-v) = size B v := by simp [size]

omit hB in
lemma size_sub_comm (v w : V) : size B (v - w) = size B (w - v) := by rw [← size_neg, neg_sub]

/-- Two unequal vectors have a mean that is no longer than the longer. -/
lemma size_seg {v w : V} {r t : ℝ} (hv : size B v ≤ r) (hw : size B w ≤ r) (h0 : 0 ≤ t) (h1 : t ≤ 1) : size B (v + t • (w - v)) ≤ r := by
  have e : v + t • (w - v) = (1 - t) • v + t • w := by module
  rw [e]
  refine (size_add_le hB _ _).trans ?_
  rw [size_smul, size_smul, abs_of_nonneg h0, abs_of_nonneg (sub_nonneg.mpr h1)]
  nlinarith

omit hB in
/-- **The inequality behind it**: a form of degree three in two numbers that is at most `Λ` in size on the circle has `x A + y B` at most `Λ` on it, `A` and `B` its first two coefficients. It is a mean of three values of the form
with weights of sum 1, at a third of the angle and 60 degrees from each other. -/
lemma circle_cubic {A b C D Λ : ℝ} (h : ∀ c s : ℝ, c ^ 2 + s ^ 2 = 1 → |A * c ^ 3 + 3 * b * c ^ 2 * s + 3 * C * c * s ^ 2 + D * s ^ 3| ≤ Λ) {x y : ℝ} (hxy : x ^ 2 + y ^ 2 = 1) :
    x * A + y * b ≤ Λ := by
  obtain ⟨t, hx, hy⟩ : ∃ t, x = cos (3 * t) ∧ y = sin (3 * t) := by
    have hx : -1 ≤ x ∧ x ≤ 1 := abs_le.mp (abs_le_of_sq_le_sq (b := 1) (by nlinarith) (by norm_num))
    have e : √(1 - x ^ 2) = |y| := by rw [← hxy, add_sub_cancel_left, sqrt_sq_eq_abs]
    rcases le_total 0 y with h0 | h0
    · exact ⟨arccos x / 3, by rw [mul_div_cancel₀ _ (by norm_num), cos_arccos hx.1 hx.2], by rw [mul_div_cancel₀ _ (by norm_num), sin_arccos, e, abs_of_nonneg h0]⟩
    · exact ⟨-(arccos x / 3), by rw [mul_neg, cos_neg, mul_div_cancel₀ _ (by norm_num), cos_arccos hx.1 hx.2],
        by rw [mul_neg, sin_neg, mul_div_cancel₀ _ (by norm_num), sin_arccos, e, abs_of_nonpos h0, neg_neg]⟩
  rw [cos_three_mul] at hx
  rw [sin_three_mul] at hy
  have cs := cos_sq_add_sin_sq t
  set c := cos t
  set s := sin t
  obtain ⟨r, hr⟩ : ∃ r : ℝ, r ^ 2 = 3 := ⟨√3, sq_sqrt (by norm_num)⟩
  have k0 := (abs_le.mp (h c s cs)).2
  have k1 := (abs_le.mp (h (c / 2 - r / 2 * s) (s / 2 + r / 2 * c) (by linear_combination (1 / 4 * (s ^ 2 + c ^ 2)) * hr + cs))).1
  have k2 := (abs_le.mp (h (-c / 2 - r / 2 * s) (-s / 2 + r / 2 * c) (by linear_combination (1 / 4 * (s ^ 2 + c ^ 2)) * hr + cs))).2
  have m0 := mul_le_mul_of_nonneg_left k0 (sq_nonneg (4 * (s / 2 + r / 2 * c) * (-s / 2 + r / 2 * c) / 3))
  have m1 := mul_le_mul_of_nonneg_left k1 (sq_nonneg (4 * s * (-s / 2 + r / 2 * c) / 3))
  have m2 := mul_le_mul_of_nonneg_left k2 (sq_nonneg (4 * s * (s / 2 + r / 2 * c) / 3))
  have r3 : r ^ 3 = 3 * r := by linear_combination r * hr
  have r4 : r ^ 4 = 9 := by linear_combination (r ^ 2 + 3) * hr
  have r5 : r ^ 5 = 9 * r := by linear_combination r * r4
  have r6 : r ^ 6 = 27 := by linear_combination r ^ 2 * r4 + 9 * hr
  have r7 : r ^ 7 = 27 * r := by linear_combination r * r6
  have one : (4 * (s / 2 + r / 2 * c) * (-s / 2 + r / 2 * c) / 3) ^ 2 + (4 * s * (-s / 2 + r / 2 * c) / 3) ^ 2 + (4 * s * (s / 2 + r / 2 * c) / 3) ^ 2 = 1 := by
    have : (4 * (s / 2 + r / 2 * c) * (-s / 2 + r / 2 * c) / 3) ^ 2 + (4 * s * (-s / 2 + r / 2 * c) / 3) ^ 2 + (4 * s * (s / 2 + r / 2 * c) / 3) ^ 2 = (c ^ 2 + s ^ 2) ^ 2 := by
      ring_nf; simp only [hr, r4]; ring
    rw [this, cs, one_pow]
  have all : x * A + y * b = (4 * (s / 2 + r / 2 * c) * (-s / 2 + r / 2 * c) / 3) ^ 2 * (A * c ^ 3 + 3 * b * c ^ 2 * s + 3 * C * c * s ^ 2 + D * s ^ 3)
      - (4 * s * (-s / 2 + r / 2 * c) / 3) ^ 2 * (A * (c / 2 - r / 2 * s) ^ 3 + 3 * b * (c / 2 - r / 2 * s) ^ 2 * (s / 2 + r / 2 * c) + 3 * C * (c / 2 - r / 2 * s) * (s / 2 + r / 2 * c) ^ 2 + D * (s / 2 + r / 2 * c) ^ 3)
      + (4 * s * (s / 2 + r / 2 * c) / 3) ^ 2 * (A * (-c / 2 - r / 2 * s) ^ 3 + 3 * b * (-c / 2 - r / 2 * s) ^ 2 * (-s / 2 + r / 2 * c) + 3 * C * (-c / 2 - r / 2 * s) * (-s / 2 + r / 2 * c) ^ 2 + D * (-s / 2 + r / 2 * c) ^ 3) := by
    have hx' : x = c * (c ^ 2 - 3 * s ^ 2) := by rw [hx]; linear_combination (3 * c) * cs
    have hy' : y = s * (3 * c ^ 2 - s ^ 2) := by rw [hy]; linear_combination (-3 * s) * cs
    have : x * A + y * b = (c ^ 2 + s ^ 2) ^ 2 * (c * (c ^ 2 - 3 * s ^ 2) * A + s * (3 * c ^ 2 - s ^ 2) * b) := by rw [cs, hx', hy']; ring
    rw [this]; ring_nf; simp only [hr, r4]; ring
  rw [all]
  have : Λ = Λ * ((4 * (s / 2 + r / 2 * c) * (-s / 2 + r / 2 * c) / 3) ^ 2 + (4 * s * (-s / 2 + r / 2 * c) / 3) ^ 2 + (4 * s * (s / 2 + r / 2 * c) / 3) ^ 2) := by rw [one, mul_one]
  linarith

/-- A symmetric form of three vectors. -/
structure Triple (T : V →L[ℝ] V →L[ℝ] V →L[ℝ] ℝ) : Prop where
  first : ∀ u v w, T u v w = T v u w
  last : ∀ u v w, T u v w = T u w v

omit hB in
lemma quad_split {Q : V →L[ℝ] V →L[ℝ] ℝ} (hQ : ∀ v w, Q v w = Q w v) (v w : V) : Q v w = (Q (v + w) (v + w) - Q (v - w) (v - w)) / 4 := by
  simp only [map_add, map_sub, add_apply, sub_apply]; rw [hQ w v]; ring

/-- A symmetric form of two vectors, bounded along one direction twice, is so along any two. -/
lemma square_mixed {Q : V →L[ℝ] V →L[ℝ] ℝ} (hQ : ∀ v w, Q v w = Q w v) {C : ℝ} (hC : 0 ≤ C) (h : ∀ v, |Q v v| ≤ C * size B v ^ 2) (v w : V) : |Q v w| ≤ C * size B v * size B w := by
  rcases eq_or_ne v 0 with rfl | hv
  · simp [size_zero]
  rcases eq_or_ne w 0 with rfl | hw
  · simp [size_zero]
  have a := size_pos hB hv
  have b := size_pos hB hw
  -- of the same length
  have k : |Q (size B w • v) (size B v • w)| ≤ C * (size B v * size B w) ^ 2 := by
    rw [quad_split hQ]
    have h1 := h (size B w • v + size B v • w)
    have h2 := h (size B w • v - size B v • w)
    have e : size B (size B w • v + size B v • w) ^ 2 + size B (size B w • v - size B v • w) ^ 2 = 4 * (size B v * size B w) ^ 2 := by
      rw [size_sq hB, size_sq hB]
      simp only [map_add, map_sub, map_smul, add_apply, sub_apply, smul_apply, smul_eq_mul]
      rw [← size_sq hB v, ← size_sq hB w]; ring
    have e' := congrArg (C * ·) e
    rw [abs_le] at h1 h2 ⊢
    constructor <;> linarith [h1.1, h1.2, h2.1, h2.2]
  have e : Q (size B w • v) (size B v • w) = size B v * size B w * Q v w := by simp only [map_smul, smul_apply, smul_eq_mul]; ring
  rw [e, abs_mul, abs_of_pos (mul_pos a b)] at k
  have : size B v * size B w * |Q v w| ≤ size B v * size B w * (C * size B v * size B w) := k.trans (le_of_eq (by ring))
  exact le_of_mul_le_mul_left this (mul_pos a b)

lemma cubic_two {T : V →L[ℝ] V →L[ℝ] V →L[ℝ] ℝ} (hT : Triple T) {Λ : ℝ} (hL : 0 ≤ Λ) (h : ∀ v, |T v v v| ≤ Λ * size B v ^ 3) {e u : V} (he : size B e = 1) (hu : size B u = 1) : T u e e ≤ Λ := by
  have he2 : B e e = 1 := by rw [← size_sq hB, he, one_pow]
  have hu2 : B u u = 1 := by rw [← size_sq hB, hu, one_pow]
  set x := B u e
  have hw : B (u - x • e) (u - x • e) = 1 - x ^ 2 := by
    simp only [map_sub, map_smul, sub_apply, smul_apply, smul_eq_mul]; rw [hB.symm e u, he2, hu2]; ring
  rcases eq_or_ne (u - x • e) 0 with h0 | h0
  · -- `u` is `e` or `-e`
    have ux : u = x • e := sub_eq_zero.mp h0
    have x1 : |x| = 1 := by rw [ux, size_smul, he, mul_one] at hu; exact hu
    have k := h e
    rw [he, one_pow, mul_one] at k
    rw [ux]; simp only [map_smul, smul_apply, smul_eq_mul]
    calc x * T e e e ≤ |x * T e e e| := le_abs_self _
      _ = |T e e e| := by rw [abs_mul, x1, one_mul]
      _ ≤ Λ := k
  · set y := size B (u - x • e)
    have y0 : 0 < y := size_pos hB h0
    have y2 : x ^ 2 + y ^ 2 = 1 := by rw [size_sq hB, hw]; ring
    set f := y⁻¹ • (u - x • e)
    have uf : u = x • e + y • f := by simp only [f]; rw [smul_inv_smul₀ y0.ne']; abel
    have ef : B e f = 0 := by simp only [f, map_smul, map_sub, smul_eq_mul]; rw [hB.symm e u, he2]; simp [x]
    have ff : B f f = 1 := by
      have : size B f = 1 := by simp only [f]; rw [size_smul, abs_of_pos (inv_pos.mpr y0)]; exact inv_mul_cancel₀ y0.ne'
      rw [← size_sq hB, this, one_pow]
    have key := circle_cubic (A := T e e e) (b := T f e e) (C := T f f e) (D := T f f f) (Λ := Λ) (fun c s hcs => by
      have k := h (c • e + s • f)
      have l1 : size B (c • e + s • f) = 1 := by
        have : B (c • e + s • f) (c • e + s • f) = 1 := by
          simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]; rw [hB.symm f e, ef, he2, ff]; linarith
        rw [size, this, sqrt_one]
      rw [l1, one_pow, mul_one] at k
      refine (le_of_eq ?_).trans k
      congr 1
      simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
      have a1 := hT.first e f e; have a2 := hT.last e e f; have a3 := hT.last f e f; have a4 := hT.first e f f
      rw [a2, a1, a4, a3]; ring) y2
    rw [uf]; simp only [map_add, map_smul, add_apply, smul_apply, smul_eq_mul]
    exact key

/-- **The known fact** (Banach 1938): a symmetric form of three vectors, bounded along one direction three times, is so along any three. -/
theorem weibullAny_cubic_mixed {T : V →L[ℝ] V →L[ℝ] V →L[ℝ] ℝ} (hT : Triple T) {Λ : ℝ} (hL : 0 ≤ Λ) (h : ∀ v, |T v v v| ≤ Λ * size B v ^ 3) (u v w : V) : |T u v w| ≤ Λ * size B u * size B v * size B w := by
  refine square_mixed hB (hT.last u) (mul_nonneg hL (size_nonneg u)) (fun v => ?_) v w
  rcases eq_or_ne u 0 with rfl | hu
  · simp [size_zero]
  rcases eq_or_ne v 0 with rfl | hv
  · simp [size_zero]
  have a := size_pos hB hu
  have b := size_pos hB hv
  have unit : ∀ {x : V}, 0 < size B x → size B ((size B x)⁻¹ • x) = 1 := fun {x} hx => by rw [size_smul, abs_of_pos (inv_pos.mpr hx), inv_mul_cancel₀ hx.ne']
  have k1 := cubic_two hB hT hL h (unit b) (unit a)
  have k2 := cubic_two hB hT hL h (unit b) (u := -((size B u)⁻¹ • u)) (by rw [size_neg]; exact unit a)
  simp only [map_neg, neg_apply, map_smul, smul_apply, smul_eq_mul] at k1 k2
  have e : T u v v = size B u * size B v ^ 2 * ((size B u)⁻¹ * ((size B v)⁻¹ * ((size B v)⁻¹ * T u v v))) := by field_simp
  have p : 0 < size B u * size B v ^ 2 := by positivity
  rw [e, abs_mul, abs_of_pos p]
  calc _ ≤ size B u * size B v ^ 2 * Λ := mul_le_mul_of_nonneg_left (abs_le.mpr ⟨by linarith, by linarith⟩) p.le
    _ = _ := by ring
end

end Surpyval.WeibullAnyNear

#print axioms Surpyval.WeibullAnyNear.weibullAny_cubic_mixed
