import SurpyvalProofs.CopulasFar
import SurpyvalProofs.CopulasFarGauss
import SurpyvalProofs.CopulasSix

/-!
# What the code puts into Theorem 5 of copulas.rst, and three remarks on the Gaussian of several series

`docs/proofs/copulas.rst`, "What the code puts into it": a chance of ranges as an integral of positive terms, a
mass above the lines from its two ends, the mass of the Gaussian's window. And after Theorems 7 and 8: the
eigenvalues of `R⁻¹ W`, and `W` averaged over the orders of the series.
-/

open Set Filter Topology MeasureTheory

namespace Surpyval.CopulasRows

/-- The chance of a row as an integral of positive terms: over `z` in `[0, 1]` for each range, with
`s = tau a - tau b` its length on the scale of `psi⁻¹`. A range that starts at 0 has one term only. -/
noncomputable def cube (D : ℕ → ℝ → ℝ) (tau : ℝ → ℝ) : ℕ → List (ℝ × ℝ) → ℝ → ℝ
  | k, [], t => D k t
  | k, (a, b) :: r, t => if a = 0 then cube D tau k r (t + tau b) else
      ∫ z in (0 : ℝ)..1, (tau a - tau b) * cube D tau (k + 1) r (t + tau b + z * (tau a - tau b))

/-- **The integral of the positive terms** (copulas.rst, after Theorem 5) is the chance. -/
theorem cube_eq {G : Gen} (hG : G.Good) (r : List (ℝ × ℝ)) (hr : Legal r) :
    ∀ k, ∀ t > 0, cube G.D G.tau k r t = rng G.D G.tau k r t := by
  induction r with
  | nil => intro k t _; rfl
  | cons p r ih =>
    obtain ⟨a, b⟩ := p
    obtain ⟨h1, h2, h3⟩ := hr.head
    simp only at h1 h2 h3
    intro k t ht
    have mb : b ∈ Ioc (0 : ℝ) 1 := ⟨h1.trans_lt h2, h3⟩
    have tb := hG.falls.nonneg mb
    by_cases a0 : a = 0
    · simp only [cube, rng, ite_eq_left a0, sub_zero]
      exact ih hr.tail k _ (by linarith)
    · have ma : a ∈ Ioc (0 : ℝ) 1 := ⟨lt_of_le_of_ne h1 (Ne.symm a0), (h2.trans_le h3).le⟩
      have s0 : 0 < G.tau a - G.tau b := sub_pos.mpr (hG.falls.anti ma mb h2)
      simp only [cube, rng, ite_eq_right a0]
      set s := G.tau a - G.tau b with hs
      have at0 : ∀ z ∈ Icc (0 : ℝ) 1, 0 < t + G.tau b + z * s := fun z hz => by
        have := mul_nonneg hz.1 s0.le; linarith
      have d : ∀ z ∈ uIcc (0 : ℝ) 1, HasDerivAt (fun z => -rng G.D G.tau k r (t + G.tau b + z * s))
          (s * rng G.D G.tau (k + 1) r (t + G.tau b + z * s)) z := by
        intro z hz
        rw [uIcc_of_le zero_le_one] at hz
        have e : HasDerivAt (fun z => t + G.tau b + z * s) s z := by
          simpa using ((hasDerivAt_id z).mul_const s).const_add (t + G.tau b)
        have := (HasDerivAt.comp (h₂ := rng G.D G.tau k r) (h := fun z => t + G.tau b + z * s) z
          (rng_slope hG.chain hG.falls k r hr.tail _ (at0 z hz)) e).fun_neg
        exact this.congr_deriv (by ring)
      have c : ContinuousOn (fun z => s * rng G.D G.tau (k + 1) r (t + G.tau b + z * s)) (uIcc 0 1) := by
        rw [uIcc_of_le zero_le_one]
        refine continuousOn_const.mul fun z hz => ?_
        refine ContinuousAt.continuousWithinAt ?_
        exact ContinuousAt.comp (g := rng G.D G.tau (k + 1) r) (f := fun z => t + G.tau b + z * s)
          (rng_slope hG.chain hG.falls (k + 1) r hr.tail _ (at0 z hz)).continuousAt (by fun_prop)
      have e : ∫ z in (0 : ℝ)..1, s * cube G.D G.tau (k + 1) r (t + G.tau b + z * s)
          = ∫ z in (0 : ℝ)..1, s * rng G.D G.tau (k + 1) r (t + G.tau b + z * s) := by
        refine intervalIntegral.integral_congr fun z hz => ?_
        rw [uIcc_of_le zero_le_one] at hz
        simp only [ih hr.tail (k + 1) _ (at0 z hz)]
      rw [e, intervalIntegral.integral_eq_sub_of_hasDerivAt d c.intervalIntegrable]
      have q : t + G.tau b + 1 * s = t + G.tau a := by rw [hs]; ring
      rw [q, zero_mul, add_zero]; ring

/-- **A mass is above the lines from its values at the two ends of a cell** with the steepest slopes that the
range of its derivative allows (copulas.rst, after Theorem 5). -/
theorem above_lines {f f' : ℝ → ℝ} {a b l u : ℝ} (hf : ∀ x ∈ Icc a b, HasDerivAt f (f' x) x)
    (h : ∀ x ∈ Icc a b, l ≤ f' x ∧ f' x ≤ u) : ∀ x ∈ Icc a b, max (f a + l * (x - a)) (f b - u * (b - x)) ≤ f x := by
  have slope : ∀ x ∈ Icc a b, ∀ y ∈ Icc a b, x ≤ y → l * (y - x) ≤ f y - f x ∧ f y - f x ≤ u * (y - x) := by
    intro x hx y hy xy
    rcases xy.eq_or_lt with rfl | lt
    · simp
    · obtain ⟨z, hz, e⟩ := exists_hasDerivAt_eq_slope f f' lt
        (fun z hz => (hf z ⟨hx.1.trans hz.1, hz.2.trans hy.2⟩).continuousAt.continuousWithinAt)
        fun z hz => hf z ⟨hx.1.trans hz.1.le, hz.2.le.trans hy.2⟩
      obtain ⟨h1, h2⟩ := h z ⟨hx.1.trans hz.1.le, hz.2.le.trans hy.2⟩
      have p := sub_pos.mpr lt
      rw [e, le_div_iff₀ p] at h1
      rw [e, div_le_iff₀ p] at h2
      exact ⟨h1, h2⟩
  intro x hx
  have ab := hx.1.trans hx.2
  have h1 := (slope a ⟨le_rfl, ab⟩ x hx hx.1).1
  have h2 := (slope x hx b ⟨ab, le_rfl⟩ hx.2).2
  exact max_le (by linarith) (by linarith)

end Surpyval.CopulasRows

namespace Surpyval.CopulasGauss

/-- **The Gaussian's window** (copulas.rst, after Theorem 5): its mass is at least 1 less the mass outside,
series by series. -/
theorem gauss_window_outside {r : ℝ} (hr : r ∈ Ioo (-1 : ℝ) 1) {a b c d : EReal} (hab : a < b) (hcd : c < d) :
    1 - (1 - (areaE b - areaE a) / allArea) - (1 - (areaE d - areaE c) / allArea)
      ≤ like r (.range a b) (.range c d) := by
  have p := allArea_pos
  have full : like r (.range ⊥ ⊤) (.range c d) = (areaE d - areaE c) / allArea := by
    rw [alone hr hcd, stretch_integral c d hcd.le]
  -- what is lost by the first range is at most its mass outside
  have key : like r (.range ⊥ ⊤) (.range c d) - like r (.range a b) (.range c d)
      ≤ 1 - (areaE b - areaE a) / allArea := by
    have i1 := under_integrable hr ⊥ ⊤ c d hcd
    have i2 := under_integrable hr a b c d hcd
    have i3 : Integrable fun x => inside a b x * bell x := by
      refine integrable_bell.mono' ((measurable_inside a b).mul continuous_bell.measurable).aestronglyMeasurable
        (Eventually.of_forall fun x => ?_)
      rw [Real.norm_of_nonneg (mul_nonneg (inside_nonneg a b x) (bell_pos x).le)]
      exact mul_le_of_le_one_left (bell_pos x).le (inside_le a b x)
    have m : ∫ x, (inside ⊥ ⊤ x * bell x * cond r x c d - inside a b x * bell x * cond r x c d)
        ≤ ∫ x, (bell x - inside a b x * bell x) := by
      refine integral_mono (i1.sub i2) (integrable_bell.sub i3) fun x => ?_
      have e : inside ⊥ ⊤ x = 1 := by simp [inside]
      have q := inside_le a b x
      have k0 := cond_nonneg (x := x) hr hcd
      have k1 := cond_le_one (r := r) (x := x) c d
      simp only [e]
      have : (1 - inside a b x) * bell x * CopulasGauss.cond r x c d ≤ (1 - inside a b x) * bell x :=
        mul_le_of_le_one_right (mul_nonneg (by linarith) (bell_pos x).le) k1
      linarith
    rw [integral_sub i1 i2, integral_sub integrable_bell i3, stretch_integral a b hab.le] at m
    simp only [like]
    rw [← sub_div, div_le_iff₀ p, sub_mul, div_mul_cancel₀ _ p.ne', one_mul]
    exact m
  rw [full] at key
  linarith

end Surpyval.CopulasGauss

namespace Surpyval.CopulasMatrices

open Matrix

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- **The eigenvalues of `R⁻¹ W`** are at least `m0` exactly if `W - m0 R` has no negative eigenvalue
(copulas.rst, Theorem 8). -/
theorem eigen_at_least {R W : Matrix ι ι ℝ} (hR : R.PosDef) (hW : W.IsHermitian) (m0 : ℝ) :
    (∀ (μ : ℝ) (x : ι → ℝ), x ≠ 0 → (R⁻¹ * W) *ᵥ x = μ • x → m0 ≤ μ) ↔ (W - m0 • R).PosSemidef := by
  have u : IsUnit R.det := hR.det_pos.ne'.isUnit
  constructor
  · intro h
    obtain ⟨B, d, hB, eR, eW⟩ := together hR hW
    have uT : IsUnit Bᵀ.det := by rwa [det_transpose]
    have all : ∀ i, m0 ≤ d i := fun i => by
      refine h (d i) ((Bᵀ)⁻¹ *ᵥ Pi.single i 1) (fun k => ?_) ?_
      · have := congrArg (Bᵀ *ᵥ ·) k
        simp only [mulVec_mulVec, mul_nonsing_inv _ uT, one_mulVec, mulVec_zero] at this
        have := congrFun this i
        simp at this
      · have e : R⁻¹ * W * (Bᵀ)⁻¹ = (Bᵀ)⁻¹ * diagonal d := by
          rw [eR, eW, Matrix.mul_inv_rev]
          calc Bᵀ⁻¹ * B⁻¹ * (B * diagonal d * Bᵀ) * Bᵀ⁻¹ = Bᵀ⁻¹ * (B⁻¹ * B) * diagonal d * (Bᵀ * Bᵀ⁻¹) := by
                simp only [Matrix.mul_assoc]
            _ = _ := by rw [nonsing_inv_mul _ hB, mul_nonsing_inv _ uT, Matrix.mul_one, Matrix.mul_one]
        rw [mulVec_mulVec, e, ← mulVec_mulVec, ← mulVec_smul]
        congr 1; ext j
        rw [mulVec_diagonal]
        rcases eq_or_ne j i with rfl | hj
        · simp
        · simp [hj]
    have e : W - m0 • R = B * diagonal (fun i => d i - m0) * Bᵀ := by
      rw [eR, eW, ← diagonal_sub, Matrix.mul_sub, Matrix.sub_mul]
      congr 1
      rw [show (diagonal fun _ : ι => m0) = m0 • (1 : Matrix ι ι ℝ) by rw [smul_one_eq_diagonal], Matrix.mul_smul,
        Matrix.mul_one, Matrix.smul_mul]
    rw [e]
    have := (PosSemidef.diagonal (d := fun i => d i - m0) fun i => sub_nonneg.mpr (all i)).mul_mul_conjTranspose_same B
    simpa using this
  · intro h μ x hx e
    have k : W *ᵥ x = μ • (R *ᵥ x) := by
      have := congrArg (R *ᵥ ·) e
      simp only [mulVec_mulVec, ← Matrix.mul_assoc, mul_nonsing_inv _ u, Matrix.one_mul, mulVec_smul] at this
      exact this
    have q := h.dotProduct_mulVec_nonneg x
    rw [sub_mulVec, smul_mulVec, k, dotProduct_sub, dotProduct_smul, dotProduct_smul] at q
    have r : 0 < x ⬝ᵥ (R *ᵥ x) := by simpa using hR.dotProduct_mulVec_pos hx
    simp only [star_trivial, smul_eq_mul] at q
    have : 0 ≤ (μ - m0) * (x ⬝ᵥ (R *ᵥ x)) := by linarith
    linarith [nonneg_of_mul_nonneg_left this r]

/-- `W` averaged over all orders of the series. -/
noncomputable def averaged (W : Matrix ι ι ℝ) : Matrix ι ι ℝ :=
  ((Fintype.card (Equiv.Perm ι) : ℝ)⁻¹) • ∑ σ : Equiv.Perm ι, W.submatrix σ σ

/-- **`W` may first be averaged over the orders of the series** (copulas.rst, after Theorem 7): for a matrix
with all correlations equal `f` stays the same. -/
theorem averaged_fit (p q : ℝ) (W : Matrix ι ι ℝ) {R : Matrix ι ι ℝ} (hR : ∀ σ : Equiv.Perm ι, R.submatrix σ σ = R) :
    fit p q (averaged W) R = fit p q W R := by
  have one : ∀ σ : Equiv.Perm ι, (R⁻¹ * W.submatrix σ σ).trace = (R⁻¹ * W).trace := fun σ => by
    have e : R⁻¹ * W.submatrix σ σ = (R⁻¹ * W).submatrix σ σ := by
      have : R⁻¹ = R⁻¹.submatrix σ σ := by
        conv_lhs => rw [← hR σ]
        exact inv_submatrix_equiv R σ σ
      conv_lhs => rw [this]
      exact submatrix_mul_equiv R⁻¹ W σ σ σ
    rw [e]
    simp only [trace, diag_apply, submatrix_apply]
    exact Equiv.sum_comp σ fun i => (R⁻¹ * W) i i
  have c : (Fintype.card (Equiv.Perm ι) : ℝ) ≠ 0 := by exact_mod_cast Fintype.card_ne_zero
  have : (R⁻¹ * averaged W).trace = (R⁻¹ * W).trace := by
    rw [averaged, Matrix.mul_smul, trace_smul, Matrix.mul_sum, trace_sum, Finset.sum_congr rfl fun σ _ => one σ,
      Finset.sum_const, Finset.card_univ, nsmul_eq_mul, smul_eq_mul, inv_mul_cancel_left₀ c]
  rw [fit, fit, this]

omit [Fintype ι] in
/-- The matrices with all correlations equal are such. -/
theorem equal_order {R : Matrix ι ι ℝ} {d r : ℝ} (h : ∀ i j, R i j = if i = j then d else r) (σ : Equiv.Perm ι) :
    R.submatrix σ σ = R := by
  ext i j; rw [submatrix_apply, h, h]; simp

end Surpyval.CopulasMatrices

#print axioms Surpyval.CopulasRows.cube_eq
#print axioms Surpyval.CopulasRows.above_lines
#print axioms Surpyval.CopulasGauss.gauss_window_outside
#print axioms Surpyval.CopulasMatrices.eigen_at_least
#print axioms Surpyval.CopulasMatrices.averaged_fit
