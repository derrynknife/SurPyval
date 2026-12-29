import SurpyvalProofs.GeneralBest

/-!
# A symmetric form in three directions is largest along one of them

A theorem of Banach (1938), quoted in the proof of Theorem 16 of `docs/proofs/offsets_mixtures.rst`, for the case that is used
there, with a proof: if `|T u u u| ≤ K` for each `u` of length 1 then `|T x x v| ≤ K` for all `x` and `v` of length 1.

The proof: with `v` at the angle `3 ψ` from `x`, `T x x v` is a sum of `T w w w` at the three angles `ψ`, `ψ + π / 3` and
`ψ + 2 π / 3`, with weights whose sizes add to 1.
-/

open Real

namespace Surpyval.OffsetsMixturesThird

/-- The three weights and the five identities, for `c = cos ψ`, `s = sin ψ` and `q = √3`. -/
lemma three_angles {c s q : ℝ} (h : c ^ 2 + s ^ 2 - 1 = 0) (hq : q ^ 2 - 3 = 0) (p0 p1 p2 p3 : ℝ) {K : ℝ}
    (hK : ∀ a b : ℝ, a ^ 2 + b ^ 2 = 1 → |a ^ 3 * p0 + 3 * a ^ 2 * b * p1 + 3 * a * b ^ 2 * p2 + b ^ 3 * p3| ≤ K) :
    |(4 * c ^ 3 - 3 * c) * p0 + (3 * s - 4 * s ^ 3) * p1| ≤ K := by
  have a1 : (3 - 4 * s ^ 2) ^ 2 / 9 * (c ^ 3 * s ^ 0) - (3 - 4 * (s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((c / 2 - q * s / 2) ^ 3 * (s / 2 + q * c / 2) ^ 0) + (3 - 4 * (-s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((-c / 2 - q * s / 2) ^ 3 * (-s / 2 + q * c / 2) ^ 0) = 4 * c ^ 3 - 3 * c := by
    linear_combination (-c^5*q^4/36 - c^3*q^6*s^2/12 + 13*c^3*q^4*s^2/36 - c^3*q^4/36 - c^3*q^2*s^2/6 + c^3*q^2/6 + 7*c*q^6*s^4/36 - c*q^6*s^2/12 - 31*c*q^4*s^4/36 + 8*c*q^4*s^2/9 - c*q^4/36 + c*q^2*s^4/2 - 4*c*q^2*s^2/3 + c*q^2/6 + 7*c*s^4/4 - 5*c*s^2/2 - 13*c/4) * h + (-7*c*q^4*s^6/36 + 5*c*q^4*s^4/18 - c*q^4*s^2/12 + 7*c*q^2*s^6/18 - 5*c*q^2*s^4/4 + 2*c*q^2*s^2/3 - c*q^2/36 + 7*c*s^6/12 - 17*c*s^4/12 - c*s^2/4 + c/12) * hq
  have a2 : (3 - 4 * s ^ 2) ^ 2 / 9 * (c ^ 2 * s ^ 1) - (3 - 4 * (s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((c / 2 - q * s / 2) ^ 2 * (s / 2 + q * c / 2) ^ 1) + (3 - 4 * (-s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((-c / 2 - q * s / 2) ^ 2 * (-s / 2 + q * c / 2) ^ 1) = (3 * s - 4 * s ^ 3) / 3 := by
    linear_combination (c^4*q^6*s/18 - 5*c^4*q^4*s/36 - 7*c^2*q^6*s^3/36 + c^2*q^6*s/18 + 25*c^2*q^4*s^3/36 - 17*c^2*q^4*s/36 - 5*c^2*q^2*s^3/18 + c^2*q^2*s/2 + 7*q^6*s^5/36 - q^6*s^3/4 + q^6*s/18 - 35*q^4*s^5/36 + 5*q^4*s^3/3 - 17*q^4*s/36 + 5*q^2*s^5/9 - 16*q^2*s^3/9 + q^2*s + 7*s^5/4 - 5*s^3/2 + 3*s/4) * h + (-7*q^4*s^7/36 + 4*q^4*s^5/9 - 11*q^4*s^3/36 + q^4*s/18 + 7*q^2*s^7/18 - 47*q^2*s^5/36 + 11*q^2*s^3/9 - 11*q^2*s/36 + 7*s^7/12 - 17*s^5/12 + 23*s^3/36 + s/12) * hq
  have a3 : (3 - 4 * s ^ 2) ^ 2 / 9 * (c ^ 1 * s ^ 2) - (3 - 4 * (s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((c / 2 - q * s / 2) ^ 1 * (s / 2 + q * c / 2) ^ 2) + (3 - 4 * (-s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((-c / 2 - q * s / 2) ^ 1 * (-s / 2 + q * c / 2) ^ 2) = 0 := by
    linear_combination (-c^5*q^6/36 + 7*c^3*q^6*s^2/36 - c^3*q^6/36 - 5*c^3*q^4*s^2/12 + c^3*q^4/6 - 7*c*q^6*s^4/36 + 2*c*q^6*s^2/9 - c*q^6/36 + 35*c*q^4*s^4/36 - 5*c*q^4*s^2/4 + c*q^4/6 - 5*c*q^2*s^4/12 + c*q^2*s^2 - c*q^2/4) * h + (7*c*q^4*s^6/36 - 5*c*q^4*s^4/12 + c*q^4*s^2/4 - c*q^4/36 - 7*c*q^2*s^6/18 + 35*c*q^2*s^4/36 - 2*c*q^2*s^2/3 + c*q^2/12 - 7*c*s^6/12 + 5*c*s^4/6 - c*s^2/4) * hq
  have a4 : (3 - 4 * s ^ 2) ^ 2 / 9 * (c ^ 0 * s ^ 3) - (3 - 4 * (s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((c / 2 - q * s / 2) ^ 0 * (s / 2 + q * c / 2) ^ 3) + (3 - 4 * (-s / 2 + q * c / 2) ^ 2) ^ 2 / 9 * ((-c / 2 - q * s / 2) ^ 0 * (-s / 2 + q * c / 2) ^ 3) = 0 := by
    linear_combination (-7*c^4*q^6*s/36 + 7*c^2*q^6*s^3/36 - 7*c^2*q^6*s/36 - 35*c^2*q^4*s^3/36 + 5*c^2*q^4*s/6 - 7*q^6*s^5/36 + 7*q^6*s^3/18 - 7*q^6*s/36 + 35*q^4*s^5/36 - 65*q^4*s^3/36 + 5*q^4*s/6 - 7*q^2*s^5/12 + 5*q^2*s^3/3 - 3*q^2*s/4) * h + (7*q^4*s^7/36 - 7*q^4*s^5/12 + 7*q^4*s^3/12 - 7*q^4*s/36 - 7*q^2*s^7/18 + 37*q^2*s^5/36 - 8*q^2*s^3/9 + q^2*s/4 - 7*s^7/12 + 5*s^5/6 - s^3/4) * hq
  have a5 : (3 - 4 * s ^ 2) ^ 2 / 9 + (3 - 4 * (s / 2 + q * c / 2) ^ 2) ^ 2 / 9 + (3 - 4 * (-s / 2 + q * c / 2) ^ 2) ^ 2 / 9 = 1 := by
    linear_combination (2*c^2*q^4/9 - 2*q^4*s^2/9 + 2*q^4/9 + 4*q^2*s^2/3 - 4*q^2/3) * h + (2*q^2*s^4/9 - 4*q^2*s^2/9 + 2*q^2/9 - 2*s^4/3 + 4*s^2/3 - 2/3) * hq
  have u0 : c ^ 2 + s ^ 2 = 1 := by linarith
  have u1 : (c / 2 - q * s / 2) ^ 2 + (s / 2 + q * c / 2) ^ 2 = 1 := by linear_combination (1 + q ^ 2) / 4 * h + hq / 4
  have u2 : (-c / 2 - q * s / 2) ^ 2 + (-s / 2 + q * c / 2) ^ 2 = 1 := by linear_combination (1 + q ^ 2) / 4 * h + hq / 4
  have k0 := hK _ _ u0
  have k1 := hK _ _ u1
  have k2 := hK _ _ u2
  generalize (c / 2 - q * s / 2) = c1 at *
  generalize (s / 2 + q * c / 2) = s1 at *
  generalize (-c / 2 - q * s / 2) = c2 at *
  generalize (-s / 2 + q * c / 2) = s2 at *
  have w0 : 0 ≤ (3 - 4 * s ^ 2) ^ 2 / 9 := by positivity
  have w1 : 0 ≤ (3 - 4 * s1 ^ 2) ^ 2 / 9 := by positivity
  have w2 : 0 ≤ (3 - 4 * s2 ^ 2) ^ 2 / 9 := by positivity
  generalize (3 - 4 * s ^ 2) ^ 2 / 9 = d0 at *
  generalize (3 - 4 * s1 ^ 2) ^ 2 / 9 = d1 at *
  generalize (3 - 4 * s2 ^ 2) ^ 2 / 9 = d2 at *
  have e : (4 * c ^ 3 - 3 * c) * p0 + (3 * s - 4 * s ^ 3) * p1 = d0 * (c ^ 3 * p0 + 3 * c ^ 2 * s * p1 + 3 * c * s ^ 2 * p2 + s ^ 3 * p3) -
      d1 * (c1 ^ 3 * p0 + 3 * c1 ^ 2 * s1 * p1 + 3 * c1 * s1 ^ 2 * p2 + s1 ^ 3 * p3) +
      d2 * (c2 ^ 3 * p0 + 3 * c2 ^ 2 * s2 * p1 + 3 * c2 * s2 ^ 2 * p2 + s2 ^ 3 * p3) := by
    linear_combination -p0 * a1 - 3 * p1 * a2 - 3 * p2 * a3 - p3 * a4
  rw [e, abs_le]
  obtain ⟨x0, y0⟩ := abs_le.mp k0
  obtain ⟨x1, y1⟩ := abs_le.mp k1
  obtain ⟨x2, y2⟩ := abs_le.mp k2
  constructor <;> nlinarith [mul_le_mul_of_nonneg_left x0 w0, mul_le_mul_of_nonneg_left y0 w0, mul_le_mul_of_nonneg_left x1 w1,
    mul_le_mul_of_nonneg_left y1 w1, mul_le_mul_of_nonneg_left x2 w2, mul_le_mul_of_nonneg_left y2 w2]

variable {E : Type*} [NormedAddCommGroup E] [InnerProductSpace ℝ E]

open scoped InnerProductSpace

/-- Banach's theorem for two equal directions. -/
theorem along_two (T : E →ₗ[ℝ] E →ₗ[ℝ] E →ₗ[ℝ] ℝ) (h12 : ∀ u v w, T u v w = T v u w) (h23 : ∀ u v w, T u v w = T u w v) {K : ℝ}
    (hK : ∀ u, ‖u‖ = 1 → |T u u u| ≤ K) (x v : E) : |T v x x| ≤ K * ‖v‖ * ‖x‖ ^ 2 := by
  -- for lengths 1
  have unit : ∀ x v : E, ‖x‖ = 1 → ‖v‖ = 1 → |T v x x| ≤ K := by
    intro x v hx hv
    -- the part of `v` across `x`
    set α := ⟪x, v⟫_ℝ with hα
    set y := v - α • x with hy
    have hxx : ⟪x, x⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, hx]; norm_num
    have hvv : ⟪v, v⟫_ℝ = 1 := by rw [real_inner_self_eq_norm_sq, hv]; norm_num
    have hxy : ⟪x, y⟫_ℝ = 0 := by rw [hy, inner_sub_right, inner_smul_right, hxx, ← hα]; ring
    have hyy : ‖y‖ ^ 2 = 1 - α ^ 2 := by
      rw [← real_inner_self_eq_norm_sq, hy, inner_sub_left, inner_sub_right, inner_sub_right, inner_smul_left, inner_smul_left,
        inner_smul_right, inner_smul_right, hvv, hxx, real_inner_comm x v, ← hα]
      simp only [conj_trivial]; ring
    have hv' : v = α • x + y := by rw [hy]; abel
    by_cases h0 : y = 0
    · -- `v` is along `x`
      rw [h0, add_zero] at hv'
      have h1 : |α| = 1 := by
        have := congrArg norm hv'
        rw [norm_smul, hx, hv, mul_one, Real.norm_eq_abs] at this; exact this.symm
      rw [hv', map_smul, LinearMap.smul_apply, LinearMap.smul_apply, smul_eq_mul, abs_mul, h1, one_mul]
      exact hK x hx
    · have hβ : 0 < ‖y‖ := norm_pos_iff.mpr h0
      set β := ‖y‖ with hβdef
      set z := β⁻¹ • y with hz
      have hyz : y = β • z := by rw [hz, smul_smul, mul_inv_cancel₀ hβ.ne', one_smul]
      have hzz : ⟪z, z⟫_ℝ = 1 := by
        rw [hz, inner_smul_left, inner_smul_right, real_inner_self_eq_norm_sq, ← hβdef]
        simp only [conj_trivial]; field_simp
      have hxz : ⟪x, z⟫_ℝ = 0 := by rw [hz, inner_smul_right, hxy, mul_zero]
      -- the angle
      have hα1 : α ^ 2 ≤ 1 := by nlinarith [sq_nonneg β]
      have hαr := abs_le.mp ((sq_le_one_iff_abs_le_one α).mp hα1)
      set θ := arccos α with hθ
      have hcos : cos θ = α := cos_arccos hαr.1 hαr.2
      have hsin : sin θ = β := by
        rw [hθ, sin_arccos, ← hyy, sqrt_sq hβ.le]
      set ψ := θ / 3 with hψ
      have e3 : θ = 3 * ψ := by rw [hψ]; ring
      have line (a b : ℝ) (hab : a ^ 2 + b ^ 2 = 1) :
          |a ^ 3 * T x x x + 3 * a ^ 2 * b * T z x x + 3 * a * b ^ 2 * T x z z + b ^ 3 * T z z z| ≤ K := by
        have hn : ‖a • x + b • z‖ = 1 := by
          have : ‖a • x + b • z‖ ^ 2 = 1 := by
            rw [← real_inner_self_eq_norm_sq]
            simp only [inner_add_left, inner_add_right, real_inner_smul_left, real_inner_smul_right, hxx, hzz, hxz, real_inner_comm x z]
            linarith
          exact (pow_eq_one_iff_of_nonneg (norm_nonneg _) two_ne_zero).mp this
        have := hK _ hn
        have e : T (a • x + b • z) (a • x + b • z) (a • x + b • z) =
            a ^ 3 * T x x x + 3 * a ^ 2 * b * T z x x + 3 * a * b ^ 2 * T x z z + b ^ 3 * T z z z := by
          simp only [map_add, map_smul, LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
          have s1 : T x z x = T z x x := h12 x z x
          have s2 : T x x z = T z x x := (h23 x x z).trans s1
          have s3 : T z x z = T x z z := h12 z x z
          have s4 : T z z x = T x z z := (h23 z z x).trans s3
          rw [s1, s2, s3, s4]; ring
        rwa [e] at this
      have key := three_angles (c := cos ψ) (s := sin ψ) (q := √3) (by linarith [cos_sq_add_sin_sq ψ]) (by rw [sq_sqrt (by norm_num)]; ring)
        (T x x x) (T z x x) (T x z z) (T z z z) line
      rw [← cos_three_mul, ← sin_three_mul, ← e3, hcos, hsin] at key
      have e : T v x x = α * T x x x + β * T z x x := by
        rw [hv', hyz, map_add, map_smul, map_smul]
        simp only [LinearMap.add_apply, LinearMap.smul_apply, smul_eq_mul]
      rw [e]; exact key
  by_cases hx : x = 0
  · simp [hx]
  by_cases hv : v = 0
  · simp [hv]
  have hx' := norm_pos_iff.mpr hx
  have hv' := norm_pos_iff.mpr hv
  have h1 := unit (‖x‖⁻¹ • x) (‖v‖⁻¹ • v) (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hx'.ne'])
    (by rw [norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ hv'.ne'])
  simp only [map_smul, LinearMap.smul_apply, smul_eq_mul] at h1
  have e : T v x x = ‖v‖ * ‖x‖ ^ 2 * (‖v‖⁻¹ * (‖x‖⁻¹ * (‖x‖⁻¹ * T v x x))) := by field_simp
  rw [e, abs_mul, abs_of_pos (by positivity)]
  calc _ ≤ ‖v‖ * ‖x‖ ^ 2 * K := by
        refine mul_le_mul_of_nonneg_left ?_ (by positivity)
        refine le_trans (le_of_eq ?_) h1
        congr 1; ring
    _ = _ := by ring

end Surpyval.OffsetsMixturesThird

#print axioms Surpyval.OffsetsMixturesThird.along_two
