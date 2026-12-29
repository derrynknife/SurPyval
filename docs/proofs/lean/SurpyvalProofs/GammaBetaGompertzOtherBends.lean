import SurpyvalProofs.GammaBetaGompertzStretch
import SurpyvalProofs.GammaBetaGompertzInvGauss

/-!
# How fast the slope falls at one shape: the Gompertz and the InverseGaussian

What `docs/proofs/gamma_beta_gompertz.rst` says after Lemma 7, for Theorem 16 (b). At one shape `s` of a Gompertz an exact failure or a unit still running has minus its summed hazard as its second derivative in `θ`, which is proportional to `e^θ`; the other rows are concave. At one `w = v + h` of an InverseGaussian an exact failure at `x` has a second derivative in `u = v - h` of at most `-(1/x + 2 + x) / 4`.
-/

open Real Set

namespace Surpyval.GammaBetaGompertzOtherBends

open GammaBetaGompertzStretch GammaBetaGompertzPassage GammaBetaGompertzInvGauss

/-- The page's `W_i` for the Gompertz at `θ₀`, with `|θ - θ₀| ≤ δ`: the summed hazard of a row that is an exact failure or still running, times `e^{-δ}`, and 0 for the others. -/
noncomputable def hazardBend (row : Row) (s θ₀ δ : ℝ) : ℝ := match row.seen with
  | .failedAt x => exp θ₀ * ageSize row.l x s * exp (-δ)
  | .running x => exp θ₀ * ageSize row.l x s * exp (-δ)
  | _ => 0

/-- **After Lemma 7** of gamma_beta_gompertz.rst, the Gompertz at one shape `s`, with late entry or without. A row that is an exact failure or still running has the second derivative `-e^θ W(l, x)` in `θ`, so its size is at least `hazardBend` while `θ` moves by at most `δ`; and every row is concave in `θ`. -/
theorem gompertz_row_bends {row : Row} (h : row.Legal) (s : ℝ) : ConcaveOn ℝ univ (fun θ => rowPart row s θ) ∧
    ∀ x, row.seen = .failedAt x ∨ row.seen = .running x → ∀ θ₀ δ θ, |θ - θ₀| ≤ δ → ∃ slope : ℝ → ℝ, (∀ v, HasDerivAt (fun θ => rowPart row s θ) (slope v) v) ∧ HasDerivAt slope (-(exp θ * ageSize row.l x s)) θ ∧ hazardBend row s θ₀ δ ≤ exp θ * ageSize row.l x s := by
  constructor
  · have c := rowPart_concave h
    refine ⟨convex_univ, fun a _ b _ p q hp hq hpq => ?_⟩
    have := c.2 (mem_univ (s, a)) (mem_univ (s, b)) hp hq hpq
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk] at this ⊢
    rw [show p * s + q * s = s by rw [← add_mul, hpq, one_mul]] at this
    have e : p * climb (s * span row) + q * climb (s * span row) = climb (s * span row) := by rw [← add_mul, hpq, one_mul]
    linarith
  · intro x hx θ₀ δ θ hθ
    have lx : row.l ≤ x := by
      obtain ⟨-, -, h⟩ := h
      rcases hx with hx | hx <;> rw [hx] at h
      · exact h.1.le
      · exact h.1
    have A : 0 ≤ ageSize row.l x s := by
      rcases eq_or_lt_of_le lx with e | e
      · rw [e, ageSize_self]
      · exact (ageSize_pos e s).le
    have le : exp θ₀ * ageSize row.l x s * exp (-δ) ≤ exp θ * ageSize row.l x s := by
      rw [mul_right_comm, ← exp_add]
      exact mul_le_mul_of_nonneg_right (exp_le_exp.2 (by linarith [(abs_le.1 hθ).1])) A
    have dh : ∀ v, HasDerivAt (fun θ => exp θ * ageSize row.l x s) (exp v * ageSize row.l x s) v := fun v => (hasDerivAt_exp v).mul_const _
    obtain ⟨seen, l, r, n⟩ := row
    rcases hx with hx | hx <;> simp only at hx <;> subst hx
    · refine ⟨fun v => 1 - exp v * ageSize l x s, fun v => ?_, (dh θ).const_sub 1, le⟩
      exact ((hasDerivAt_id v).add_const (s * x)).sub (dh v)
    · exact ⟨fun v => -(exp v * ageSize l x s), fun v => (dh v).neg, (dh θ).neg, le⟩

/-- **After Lemma 7** of gamma_beta_gompertz.rst, the InverseGaussian at one `w = v + h`. The term of an exact failure at `x` has a second derivative in `u = v - h`, and that is at most `-(1/x + 2 + x) / 4`, wherever `h = (w - u) / 2` is above 0. -/
theorem invgauss_exact_bends {x w u : ℝ} (hx : 0 < x) (hu : u < w) : ∃ slope : ℝ → ℝ, (∀ t < w, HasDerivAt (fun u => log (pasDens ((w + u) / 2) ((w - u) / 2) x)) (slope t) t) ∧
    ∃ c, HasDerivAt slope c u ∧ c ≤ -(1 / x + 2 + x) / 4 := by
  set C := log (x * √x) + log √(2 * π) with hC
  have form : ∀ t < w, log (pasDens ((w + t) / 2) ((w - t) / 2) x) = log ((w - t) / 2) - ((w - t) / 2 - (w + t) / 2 * x) ^ 2 / (2 * x) + -C := fun t ht => by
    rw [exact_form (by linarith) hx, hC]; ring
  have d1 : ∀ t < w, HasDerivAt (fun u => log ((w - u) / 2) - ((w - u) / 2 - (w + u) / 2 * x) ^ 2 / (2 * x) + -C) (-(w - t)⁻¹ + (1 + x) * ((w - t) / 2 - (w + t) / 2 * x) / (2 * x)) t := fun t ht => by
    have h0 : 0 < (w - t) / 2 := by linarith
    have a : HasDerivAt (fun u : ℝ => (w - u) / 2) (-1 / 2) t := ((hasDerivAt_id t).const_sub w).div_const 2
    have b : HasDerivAt (fun u : ℝ => (w - u) / 2 - (w + u) / 2 * x) (-1 / 2 - 1 / 2 * x) t := a.sub ((((hasDerivAt_id t).const_add w).div_const 2).mul_const x)
    refine (((a.log h0.ne').sub ((b.pow 2).div_const (2 * x))).add_const _).congr_deriv ?_
    have : w - t ≠ 0 := by linarith
    field_simp; push_cast; ring
  refine ⟨_, fun t ht => (d1 t ht).congr_of_eventuallyEq ?_, -((w - u) ^ 2)⁻¹ - (1 + x) ^ 2 / (4 * x), ?_, ?_⟩
  · filter_upwards [gt_mem_nhds ht] with t ht using form t ht
  · have : w - u ≠ 0 := by linarith
    have a := (((hasDerivAt_id u).const_sub w).inv this).neg
    have b : HasDerivAt (fun u : ℝ => (1 + x) * ((w - u) / 2 - (w + u) / 2 * x) / (2 * x)) ((1 + x) * (-1 / 2 - 1 / 2 * x) / (2 * x)) u :=
      (((((hasDerivAt_id u).const_sub w).div_const 2).sub ((((hasDerivAt_id u).const_add w).div_const 2).mul_const x)).const_mul (1 + x)).div_const (2 * x)
    refine (a.add b).congr_deriv ?_
    simp only [id]; field_simp; ring
  · have p : 0 < ((w - u) ^ 2)⁻¹ := by have : 0 < w - u := by linarith
                                       positivity
    have e : (1 + x) ^ 2 / (4 * x) = (1 / x + 2 + x) / 4 := by field_simp; ring
    rw [e]; linarith

end Surpyval.GammaBetaGompertzOtherBends

#print axioms Surpyval.GammaBetaGompertzOtherBends.gompertz_row_bends
#print axioms Surpyval.GammaBetaGompertzOtherBends.invgauss_exact_bends
