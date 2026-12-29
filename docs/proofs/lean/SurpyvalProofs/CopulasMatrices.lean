import Mathlib

/-!
# The Gaussian of several series, rows seen in every series

`docs/proofs/copulas.rst`, Theorem 7. `f R = log det R + tr (R⁻¹ W)`. The page takes second
derivatives of matrices; here `R` and another matrix are made diagonal together, `R = B Bᵀ` and
`S = B diag d Bᵀ`, and everything is a sum of functions of one number.
-/

open Set Matrix

namespace Surpyval.CopulasMatrices

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ## Two matrices made diagonal together -/

omit [DecidableEq ι] in
lemma posDef_def {M : Matrix ι ι ℝ} : M.PosDef ↔ M.IsHermitian ∧ ∀ x ≠ 0, 0 < x ⬝ᵥ (M *ᵥ x) := by
  constructor
  · intro h; exact ⟨h.1, fun x hx => by simpa using h.dotProduct_mulVec_pos hx⟩
  · intro h; exact .of_dotProduct_mulVec_pos h.1 fun x hx => by simpa using h.2 x hx

/-- A symmetric matrix is `U diag d Uᵀ` with `U Uᵀ = 1`. -/
lemma turn_diag {S : Matrix ι ι ℝ} (hS : S.IsHermitian) :
    ∃ (U : Matrix ι ι ℝ) (d : ι → ℝ), U * Uᵀ = 1 ∧ S = U * diagonal d * Uᵀ := by
  refine ⟨hS.eigenvectorUnitary, hS.eigenvalues, ?_, ?_⟩
  · have := Unitary.coe_mul_star_self hS.eigenvectorUnitary
    simpa [star_eq_conjTranspose] using this
  · have := hS.spectral_theorem
    rw [Unitary.conjStarAlgAut_apply] at this
    simpa [star_eq_conjTranspose, Function.comp_def] using this

/-- `R = B Bᵀ` and `S = B diag d Bᵀ`, with `B` invertible. -/
theorem together {R S : Matrix ι ι ℝ} (hR : R.PosDef) (hS : S.IsHermitian) :
    ∃ (B : Matrix ι ι ℝ) (d : ι → ℝ), IsUnit B.det ∧ R = B * Bᵀ ∧ S = B * diagonal d * Bᵀ := by
  obtain ⟨U, l, hU, eR⟩ := turn_diag hR.1
  have hU' : Uᵀ * U = 1 := mul_eq_one_comm.mp hU
  have l0 : ∀ i, 0 < l i := by
    have e : diagonal l = Uᵀ * R * U := by
      rw [eR]
      calc diagonal l = (Uᵀ * U) * diagonal l * (Uᵀ * U) := by rw [hU']; simp
        _ = _ := by simp only [Matrix.mul_assoc]
    have uU : IsUnit U := IsUnit.of_mul_eq_one Uᵀ hU
    have : (diagonal l).PosDef := by
      rw [e]
      have := hR.conjTranspose_mul_mul_same (B := U) (mulVec_injective_of_isUnit uU)
      simpa using this
    exact posDef_diagonal_iff.mp this
  set C := U * diagonal fun i => √(l i) with hC
  have hCC : R = C * Cᵀ := by
    rw [eR, hC, transpose_mul, diagonal_transpose]
    calc U * diagonal l * Uᵀ = U * (diagonal (fun i => √(l i)) * diagonal fun i => √(l i)) * Uᵀ := by
          rw [diagonal_mul_diagonal]; simp [Real.mul_self_sqrt (l0 _).le]
      _ = _ := by simp only [Matrix.mul_assoc]
  have uC : IsUnit C.det := by
    have : IsUnit R.det := hR.isUnit.map detMonoidHom
    rw [hCC, det_mul] at this
    exact isUnit_of_mul_isUnit_left this
  have c1 : C * C⁻¹ = 1 := mul_nonsing_inv _ uC
  have c2 : C⁻¹ * C = 1 := nonsing_inv_mul _ uC
  have c3 : (C⁻¹)ᵀ * Cᵀ = 1 := by rw [← transpose_mul, c1, transpose_one]
  have hA : (C⁻¹ * S * (C⁻¹)ᵀ).IsHermitian := by
    have hs : Sᵀ = S := by simpa [IsHermitian] using hS
    simp [IsHermitian, transpose_mul, hs, Matrix.mul_assoc]
  obtain ⟨V, d, hV, eA⟩ := turn_diag hA
  refine ⟨C * V, d, ?_, ?_, ?_⟩
  · rw [det_mul]
    refine uC.mul ?_
    have : IsUnit (V * Vᵀ).det := by rw [hV]; simp
    rw [det_mul] at this; exact isUnit_of_mul_isUnit_left this
  · rw [transpose_mul, hCC]
    calc C * Cᵀ = C * (V * Vᵀ) * Cᵀ := by rw [hV, Matrix.mul_one]
      _ = _ := by simp only [Matrix.mul_assoc]
  · rw [transpose_mul]
    calc S = (C * C⁻¹) * S * ((C⁻¹)ᵀ * Cᵀ) := by rw [c1, c3, Matrix.one_mul, Matrix.mul_one]
      _ = C * (C⁻¹ * S * (C⁻¹)ᵀ) * Cᵀ := by simp only [Matrix.mul_assoc]
      _ = C * (V * diagonal d * Vᵀ) * Cᵀ := by rw [eA]
      _ = _ := by simp only [Matrix.mul_assoc]

section frame

variable {B : Matrix ι ι ℝ} (hB : IsUnit B.det)
include hB

lemma diag_pos (d : ι → ℝ) : (B * diagonal d * Bᵀ).PosDef ↔ ∀ i, 0 < d i := by
  have b1 : B * B⁻¹ = 1 := mul_nonsing_inv _ hB
  have b2 : B⁻¹ * B = 1 := nonsing_inv_mul _ hB
  have uB : IsUnit Bᵀ := (isUnit_iff_isUnit_det _).mpr (by simpa using hB)
  have uB' : IsUnit (B⁻¹)ᵀ :=
    (isUnit_iff_isUnit_det _).mpr (by rw [det_transpose, det_nonsing_inv]; exact hB.ringInverse)
  constructor
  · intro h
    have := h.conjTranspose_mul_mul_same (B := (B⁻¹)ᵀ) (mulVec_injective_of_isUnit uB')
    have e : ((B⁻¹)ᵀ)ᴴ * (B * diagonal d * Bᵀ) * (B⁻¹)ᵀ = diagonal d := by
      have b3 : Bᵀ * (B⁻¹)ᵀ = 1 := by rw [← transpose_mul, b2, transpose_one]
      simp only [conjTranspose_eq_transpose_of_trivial, transpose_transpose]
      calc B⁻¹ * (B * diagonal d * Bᵀ) * (B⁻¹)ᵀ = (B⁻¹ * B) * diagonal d * (Bᵀ * (B⁻¹)ᵀ) := by
            simp only [Matrix.mul_assoc]
        _ = _ := by rw [b2, b3]; simp
    rw [e] at this
    exact posDef_diagonal_iff.mp this
  · intro h
    have := (posDef_diagonal_iff.mpr h).conjTranspose_mul_mul_same (B := Bᵀ) (mulVec_injective_of_isUnit uB)
    simpa using this

omit hB in
lemma diag_det (d : ι → ℝ) : (B * diagonal d * Bᵀ).det = B.det ^ 2 * ∏ i, d i := by
  rw [det_mul, det_mul, det_diagonal, det_transpose]; ring

omit hB in
/-- The entries that go with `W` in the frame of `B`. -/
noncomputable def share (B W : Matrix ι ι ℝ) (i : ι) : ℝ := (B⁻¹ * W * (B⁻¹)ᵀ) i i

lemma diag_trace {d : ι → ℝ} (hd : ∀ i, 0 < d i) (W : Matrix ι ι ℝ) :
    ((B * diagonal d * Bᵀ)⁻¹ * W).trace = ∑ i, share B W i / d i := by
  have b1 : B * B⁻¹ = 1 := mul_nonsing_inv _ hB
  have b3 : (B⁻¹)ᵀ * Bᵀ = 1 := by rw [← transpose_mul, b1, transpose_one]
  have e : (B * diagonal d * Bᵀ)⁻¹ = (B⁻¹)ᵀ * diagonal (fun i => (d i)⁻¹) * B⁻¹ := by
    refine inv_eq_left_inv ?_
    calc (B⁻¹)ᵀ * diagonal (fun i => (d i)⁻¹) * B⁻¹ * (B * diagonal d * Bᵀ)
        = (B⁻¹)ᵀ * (diagonal (fun i => (d i)⁻¹) * (B⁻¹ * B) * diagonal d) * Bᵀ := by
          simp only [Matrix.mul_assoc]
      _ = (B⁻¹)ᵀ * Bᵀ := by
          rw [nonsing_inv_mul _ hB, Matrix.mul_one, diagonal_mul_diagonal]
          simp [inv_mul_cancel₀ (hd _).ne']
      _ = 1 := b3
  calc _ = ((B⁻¹)ᵀ * (diagonal (fun i => (d i)⁻¹) * B⁻¹ * W)).trace := by
        rw [e]; simp only [Matrix.mul_assoc]
    _ = (diagonal (fun i => (d i)⁻¹) * (B⁻¹ * W * (B⁻¹)ᵀ)).trace := by
        rw [trace_mul_comm]; simp only [Matrix.mul_assoc]
    _ = _ := by
        simp only [trace, diag_apply, share, diagonal_mul]
        exact Finset.sum_congr rfl fun i _ => by rw [div_eq_inv_mul]

end frame

/-! ## The function of one number -/

/-- `p log x + q w / x`, is strictly convex up to `2 q w / p`. -/
lemma one_convex {p q w : ℝ} :
    StrictConvexOn ℝ {x : ℝ | 0 < x ∧ p * x < 2 * (q * w)} fun x => p * Real.log x + q * w / x := by
  have cv : Convex ℝ {x : ℝ | 0 < x ∧ p * x < 2 * (q * w)} := by
    intro x hx y hy s t hs ht hst
    simp only [mem_ofPred_eq, smul_eq_mul] at hx hy ⊢
    rcases hs.eq_or_lt with rfl | hs
    · simp only [zero_add] at hst; subst hst; simpa using hy
    · have h1 := mul_pos hs hx.1
      have h2 := mul_nonneg ht hy.1.le
      have h3 := mul_lt_mul_of_pos_left hx.2 hs
      have h4 := mul_le_mul_of_nonneg_left hy.2.le ht
      have h5 : 2 * (q * w) = s * (2 * (q * w)) + t * (2 * (q * w)) := by rw [← add_mul, hst, one_mul]
      constructor <;> nlinarith
  have d1 : ∀ x : ℝ, 0 < x → HasDerivAt (fun x => p * Real.log x + q * w / x) (p / x - q * w / x ^ 2) x :=
    fun x hx => by
      refine (((Real.hasDerivAt_log hx.ne').const_mul p).add
        ((hasDerivAt_const x (q * w)).fun_div (hasDerivAt_id x) hx.ne')).congr_deriv ?_
      simp only [id]; field_simp; ring
  refine strictConvexOn_of_deriv2_pos' cv
    (fun x hx => (d1 x hx.1).continuousAt.continuousWithinAt) fun x hx => ?_
  have e : deriv (fun x => p * Real.log x + q * w / x) =ᶠ[nhds x] fun x => p / x - q * w / x ^ 2 := by
    filter_upwards [lt_mem_nhds hx.1] with y hy using (d1 y hy).deriv
  have x0 := hx.1.ne'
  have d2 : HasDerivAt (fun x => p / x - q * w / x ^ 2) (-(p / x ^ 2) + 2 * (q * w) / x ^ 3) x := by
    refine (((hasDerivAt_const x p).fun_div (hasDerivAt_id x) x0).sub
      ((hasDerivAt_const x (q * w)).fun_div (hasDerivAt_pow 2 x) (pow_ne_zero 2 x0))).congr_deriv ?_
    simp only [id]; field_simp; ring
  simp only [Function.iterate_succ, Function.iterate_zero, Function.comp, id]
  rw [e.deriv_eq, d2.deriv]
  have : -(p / x ^ 2) + 2 * (q * w) / x ^ 3 = (2 * (q * w) - p * x) / x ^ 3 := by field_simp; ring
  rw [this]
  exact div_pos (by linarith [hx.2]) (pow_pos hx.1 3)

/-! ## The function of the matrix -/

/-- `p log det R + q tr (R⁻¹ W)`; with `p = q = 1` the `f` of the page. -/
noncomputable def fit (p q : ℝ) (W R : Matrix ι ι ℝ) : ℝ := p * Real.log R.det + q * (R⁻¹ * W).trace

/-- Where it curves up: `R` and `2 q W - p R` positive definite. -/
def Bowl (p q : ℝ) (W : Matrix ι ι ℝ) : Set (Matrix ι ι ℝ) :=
  {R | R.PosDef ∧ (((2 * q) • W - p • R).PosDef)}

lemma fit_frame {B : Matrix ι ι ℝ} (hB : IsUnit B.det) {d : ι → ℝ} (hd : ∀ i, 0 < d i) (p q : ℝ)
    (W : Matrix ι ι ℝ) : fit p q W (B * diagonal d * Bᵀ)
      = p * Real.log (B.det ^ 2) + ∑ i, (p * Real.log (d i) + q * share B W i / d i) := by
  have b0 : B.det ^ 2 ≠ 0 := pow_ne_zero 2 hB.ne_zero
  rw [fit, diag_det, diag_trace hB hd, Real.log_mul b0 (Finset.prod_pos fun i _ => hd i).ne',
    Real.log_prod fun i _ => (hd i).ne', Finset.sum_add_distrib, mul_add, Finset.mul_sum, Finset.mul_sum]
  simp only [mul_div_assoc]
  ring

lemma share_sub (B W R : Matrix ι ι ℝ) (a b : ℝ) (i : ι) :
    share B (a • W - b • R) i = a * share B W i - b * share B R i := by
  simp [share, Matrix.mul_sub, Matrix.sub_mul]

lemma share_diag {B : Matrix ι ι ℝ} (hB : IsUnit B.det) (d : ι → ℝ) (i : ι) :
    share B (B * diagonal d * Bᵀ) i = d i := by
  have b2 : B⁻¹ * B = 1 := nonsing_inv_mul _ hB
  have b3 : Bᵀ * (B⁻¹)ᵀ = 1 := by rw [← transpose_mul, b2, transpose_one]
  have : B⁻¹ * (B * diagonal d * Bᵀ) * (B⁻¹)ᵀ = diagonal d := by
    calc _ = (B⁻¹ * B) * diagonal d * (Bᵀ * (B⁻¹)ᵀ) := by simp only [Matrix.mul_assoc]
      _ = _ := by rw [b2, b3]; simp
  simp [share, this]

lemma share_pos {B M : Matrix ι ι ℝ} (hB : IsUnit B.det) (hM : M.PosDef) (i : ι) : 0 < share B M i := by
  have uB' : IsUnit (B⁻¹)ᵀ :=
    (isUnit_iff_isUnit_det _).mpr (by rw [det_transpose, det_nonsing_inv]; exact hB.ringInverse)
  have := hM.conjTranspose_mul_mul_same (B := (B⁻¹)ᵀ) (mulVec_injective_of_isUnit uB')
  have := this.diag_pos (i := i)
  simpa [share] using this

omit [Fintype ι] [DecidableEq ι] in
lemma bowl_convex (p q : ℝ) (W : Matrix ι ι ℝ) : Convex ℝ (Bowl p q W) := by
  have pd : Convex ℝ {R : Matrix ι ι ℝ | R.PosDef} := by
    intro R hR S hS a b ha hb hab
    rcases ha.eq_or_lt with rfl | ha
    · simp only [zero_add] at hab; subst hab; simpa using hS
    · exact (hR.smul ha).add_posSemidef (hS.posSemidef.smul hb)
  intro R hR S hS a b ha hb hab
  refine ⟨pd hR.1 hS.1 ha hb hab, ?_⟩
  have := pd hR.2 hS.2 ha hb hab
  simp only [mem_ofPred_eq] at this
  convert this using 1
  have : (2 * q) • W = a • ((2 * q) • W) + b • ((2 * q) • W) := by rw [← add_smul, hab, one_smul]
  rw [smul_sub, smul_sub, smul_add]
  nth_rewrite 1 [this]
  rw [smul_comm p a R, smul_comm p b S]
  abel

/-- **The second derivative of the page, without derivatives**: `p log det R + q tr (R⁻¹ W)` is strictly
convex on the bowl. For `p = q = 1` that is where all eigenvalues of `R⁻¹ W` are above a half. -/
theorem fit_convex (p q : ℝ) (W : Matrix ι ι ℝ) :
    StrictConvexOn ℝ (Bowl p q W) (fit p q W) := by
  refine ⟨bowl_convex p q W, fun R hR S hS hne a b ha hb hab => ?_⟩
  obtain ⟨B, d, hB, eR, eS⟩ := together hR.1 hS.1.1
  have eR' : R = B * diagonal (fun _ => (1 : ℝ)) * Bᵀ := by simpa using eR
  have hd := (diag_pos hB d).mp (eS ▸ hS.1)
  have eM : a • R + b • S = B * diagonal (fun i => a * 1 + b * d i) * Bᵀ := by
    have : diagonal (fun i => a * 1 + b * d i) = a • diagonal (fun _ : ι => (1 : ℝ)) + b • diagonal d := by
      ext i j; by_cases h : i = j <;> simp [h]
    rw [this, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.mul_smul, Matrix.smul_mul,
      Matrix.smul_mul, ← eR', ← eS]
  have m1 : ∀ i, (1 : ℝ) ∈ {x : ℝ | 0 < x ∧ p * x < 2 * (q * share B W i)} := fun i => by
    have := share_pos hB hR.2 i
    rw [share_sub, eR', share_diag hB] at this
    exact ⟨one_pos, by linarith⟩
  have m2 : ∀ i, d i ∈ {x : ℝ | 0 < x ∧ p * x < 2 * (q * share B W i)} := fun i => by
    have := share_pos hB hS.2 i
    rw [share_sub, eS, share_diag hB] at this
    exact ⟨hd i, by linarith⟩
  have ex : ∃ i, (1 : ℝ) ≠ d i := by
    by_contra h
    push Not at h
    exact hne (by rw [eR', eS]; congr 3; funext i; exact h i)
  have pos : ∀ i, 0 < a * 1 + b * d i := fun i => by have := mul_pos hb (hd i); linarith
  rw [eM, eS, eR', fit_frame hB pos, fit_frame hB hd, fit_frame hB fun _ => one_pos]
  have key : ∑ i, (p * Real.log (a * 1 + b * d i) + q * share B W i / (a * 1 + b * d i))
      < ∑ i, (a * (p * Real.log 1 + q * share B W i / 1) + b * (p * Real.log (d i) + q * share B W i / d i)) := by
    refine Finset.sum_lt_sum (fun i _ => ?_) ?_
    · simpa only [smul_eq_mul] using (one_convex (w := share B W i)).convexOn.2 (m1 i) (m2 i) ha.le hb.le hab
    · obtain ⟨i, hi⟩ := ex
      exact ⟨i, Finset.mem_univ i, by
        simpa only [smul_eq_mul] using (one_convex (w := share B W i)).2 (m1 i) (m2 i) hi ha hb hab⟩
  have rhs : ∑ i, (a * (p * Real.log 1 + q * share B W i / 1) + b * (p * Real.log (d i) + q * share B W i / d i))
      = a * ∑ i, (p * Real.log 1 + q * share B W i / 1)
        + b * ∑ i, (p * Real.log (d i) + q * share B W i / d i) := by
    rw [Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
  rw [rhs] at key
  simp only [smul_eq_mul]
  have : p * Real.log (B.det ^ 2) = a * (p * Real.log (B.det ^ 2)) + b * (p * Real.log (B.det ^ 2)) := by
    rw [← add_mul, hab, one_mul]
  linarith

/-! ## Theorem 7 -/

/-- `m - log m - 1` is not below 0, and is below `log 2 - 1/2` above a half only. -/
lemma gap_nonneg {m : ℝ} (hm : 0 < m) : 0 ≤ m - Real.log m - 1 := by
  linarith [Real.log_le_sub_one_of_pos hm]

lemma above_half {m : ℝ} (hm : 0 < m) (h : m - Real.log m - 1 < Real.log 2 - 1 / 2) : 1 / 2 < m := by
  by_contra hn
  push Not at hn
  have := Real.log_le_sub_one_of_pos (show 0 < 2 * m by linarith)
  have l := Real.log_mul two_ne_zero hm.ne'
  -- `log (2 m) ≤ 2 m - 1 ≤ m - 1/2`
  linarith

/-- `d` of the page: `∑ (m - log m - 1)` over the eigenvalues `m` of `R⁻¹ W`, by its trace and its
determinant. -/
noncomputable def gap (W R : Matrix ι ι ℝ) : ℝ :=
  (R⁻¹ * W).trace - Real.log (R⁻¹ * W).det - Fintype.card ι

/-- In the frame in which both are diagonal. -/
lemma gap_frame {B : Matrix ι ι ℝ} (hB : IsUnit B.det) {m : ι → ℝ} (hm : ∀ i, 0 < m i) :
    gap (B * diagonal m * Bᵀ) (B * Bᵀ) = ∑ i, (m i - Real.log (m i) - 1) := by
  have e : B * Bᵀ = B * diagonal (fun _ => (1 : ℝ)) * Bᵀ := by simp
  have b0 : B.det ^ 2 ≠ 0 := pow_ne_zero 2 hB.ne_zero
  have dt : ((B * Bᵀ)⁻¹ * (B * diagonal m * Bᵀ)).det = ∏ i, m i := by
    rw [det_mul, diag_det, det_nonsing_inv, Ring.inverse_eq_inv', det_mul, det_transpose]
    have := hB.ne_zero
    field_simp
  rw [gap, dt, e, diag_trace hB fun _ => one_pos, Real.log_prod fun i _ => (hm i).ne',
    Finset.sum_sub_distrib, Finset.sum_sub_distrib]
  simp [share_diag hB]

/-- With all rows seen, the log-likelihood is `-(N/2) f` but for a constant, and `f R = f W + gap`. -/
lemma fit_gap {W R : Matrix ι ι ℝ} (hW : W.PosDef) (hR : R.PosDef) :
    fit 1 1 W R = Real.log W.det + Fintype.card ι + gap W R := by
  rw [fit, gap, det_mul, det_nonsing_inv, Ring.inverse_eq_inv',
    Real.log_mul (inv_ne_zero hR.det_pos.ne') hW.det_pos.ne', Real.log_inv]
  ring

/-- **Theorem 7** of copulas.rst, first half: if `d < log 2 - 1/2` at `R₀`, every `R` at least as good is
in the bowl, a convex set on which `f` is strictly convex (`fit_convex`). -/
theorem seven_bowl {W R₀ R : Matrix ι ι ℝ} (hW : W.PosDef) (h0 : R₀.PosDef) (hR : R.PosDef)
    (hd : gap W R₀ < Real.log 2 - 1 / 2) (le : fit 1 1 W R ≤ fit 1 1 W R₀) : R ∈ Bowl 1 1 W := by
  rw [fit_gap hW hR, fit_gap hW h0] at le
  obtain ⟨B, m, hB, eR, eW⟩ := together hR hW.1
  have hm := (diag_pos hB m).mp (eW ▸ hW)
  have g := gap_frame hB hm
  rw [← eR, ← eW] at g
  have half : ∀ i, 1 / 2 < m i := fun i => above_half (hm i) <| by
    have := Finset.single_le_sum (fun j _ => gap_nonneg (hm j)) (Finset.mem_univ i)
    linarith
  refine ⟨hR, ?_⟩
  have e : ((2 * 1 : ℝ) • W - (1 : ℝ) • R) = B * diagonal (fun i => 2 * m i - 1) * Bᵀ := by
    have : diagonal (fun i => 2 * m i - 1) = (2 : ℝ) • diagonal m - (1 : Matrix ι ι ℝ) := by
      ext i j; by_cases h : i = j <;> simp [h]
    rw [this, Matrix.mul_sub, Matrix.sub_mul, Matrix.mul_smul, Matrix.smul_mul, ← eW, Matrix.mul_one, ← eR]
    simp
  rw [e, diag_pos hB]
  intro i; linarith [half i]

/-- **Theorem 7** of copulas.rst: with `d < log 2 - 1/2` at the fit `R₀`, there is at most one best
answer, in any convex set `T` of matrices: the correlation matrices, or those with all correlations
equal. (That there is one is Theorem 6.) -/
theorem seven_one {W R₀ : Matrix ι ι ℝ} (hW : W.PosDef) {T : Set (Matrix ι ι ℝ)} (hT : Convex ℝ T)
    (pd : ∀ R ∈ T, R.PosDef) (h0 : R₀ ∈ T) (hd : gap W R₀ < Real.log 2 - 1 / 2) {R S : Matrix ι ι ℝ}
    (hR : R ∈ T) (hS : S ∈ T) (bR : ∀ Q ∈ T, fit 1 1 W R ≤ fit 1 1 W Q)
    (bS : ∀ Q ∈ T, fit 1 1 W S ≤ fit 1 1 W Q) : R = S := by
  by_contra hne
  have k1 := seven_bowl hW (pd _ h0) (pd _ hR) hd (bR _ h0)
  have k2 := seven_bowl hW (pd _ h0) (pd _ hS) hd (bS _ h0)
  have h := (fit_convex 1 1 W).2 k1 k2 hne (show (0 : ℝ) < 1 / 2 by norm_num)
    (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have h1 := bR _ (hT hR hS (a := 1 / 2) (b := 1 / 2) (by norm_num) (by norm_num) (by norm_num))
  have h2 := bS _ hR
  simp only [smul_eq_mul] at h
  linarith

end Surpyval.CopulasMatrices

#print axioms Surpyval.CopulasMatrices.fit_convex
#print axioms Surpyval.CopulasMatrices.seven_bowl
#print axioms Surpyval.CopulasMatrices.seven_one
