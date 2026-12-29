import SurpyvalProofs.CopulasSix

/-!
# The Gaussian of three or more series can have two best answers

`docs/proofs/copulas.rst`, the paragraph on peaks after Theorem 6: with every row seen and `W = s I`, `s < 1/2`,
at least two correlation matrices are equally good and the best.
-/

open Set Matrix

namespace Surpyval.CopulasSix

open CopulasMatrices CopulasCensored

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- `-1` at one series, `1` at the others. -/
def flip (i : ι) (j : ι) : ℝ := if j = i then -1 else 1

omit [Fintype ι] in
lemma flip_sq (i j : ι) : flip i j * flip i j = 1 := by unfold flip; split_ifs <;> norm_num

lemma flip_mul (i : ι) : (diagonal (flip i) : Matrix ι ι ℝ) * diagonal (flip i) = 1 := by
  rw [diagonal_mul_diagonal, ← diagonal_one]; congr 1; funext j; exact flip_sq i j

/-- One series turned. -/
noncomputable def turned (i : ι) (R : Matrix ι ι ℝ) : Matrix ι ι ℝ := diagonal (flip i) * R * diagonal (flip i)

lemma turned_corr (i : ι) {R : Matrix ι ι ℝ} (hR : Corr R) : Corr (turned i R) := by
  constructor
  · have inj : Function.Injective (Matrix.vecMul · (diagonal (flip i) : Matrix ι ι ℝ)) := by
      intro x y h
      have := congrArg (Matrix.vecMul · (diagonal (flip i) : Matrix ι ι ℝ)) h
      simp only [Matrix.vecMul_vecMul, flip_mul, Matrix.vecMul_one] at this
      exact this
    have := hR.1.mul_mul_conjTranspose_same (B := diagonal (flip i)) inj
    simpa [turned, diagonal_conjTranspose] using this
  · intro j
    rw [turned, mul_diagonal, diagonal_mul, hR.2 j, mul_one, flip_sq]

lemma turned_det (i : ι) (R : Matrix ι ι ℝ) : (turned i R).det = R.det := by
  have h := congrArg det (flip_mul i)
  rw [det_mul, det_one] at h
  rw [turned, det_mul, det_mul]; linear_combination R.det * h

lemma turned_trace (i : ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) : ((turned i R)⁻¹).trace = (R⁻¹).trace := by
  have u : IsUnit R.det := hR.det_pos.ne'.isUnit
  have e : (turned i R)⁻¹ = diagonal (flip i) * R⁻¹ * diagonal (flip i) := by
    refine Matrix.inv_eq_right_inv ?_
    calc turned i R * (diagonal (flip i) * R⁻¹ * diagonal (flip i))
        = diagonal (flip i) * R * (diagonal (flip i) * diagonal (flip i)) * R⁻¹ * diagonal (flip i) := by
          simp only [turned, Matrix.mul_assoc]
      _ = diagonal (flip i) * (R * R⁻¹) * diagonal (flip i) := by
          rw [flip_mul, Matrix.mul_one, Matrix.mul_assoc (diagonal (flip i)) R]
      _ = 1 := by rw [Matrix.mul_nonsing_inv _ u, Matrix.mul_one, flip_mul]
  rw [e, trace_mul_comm, ← Matrix.mul_assoc, flip_mul, Matrix.one_mul]

/-- Two series with the correlation `r`, all others independent, scaled by `c` on the diagonal. -/
noncomputable def pairOf (i j : ι) (c r : ℝ) : Matrix ι ι ℝ :=
  c • (1 : Matrix ι ι ℝ) + r • (single i j 1 + single j i 1)

lemma pairOf_pos {i j : ι} (hij : i ≠ j) {c r : ℝ} (h : |r| < c) : (pairOf i j c r).PosDef := by
  rw [posDef_def]
  constructor
  · unfold pairOf
    rw [IsHermitian, conjTranspose_add, conjTranspose_smul, conjTranspose_smul, conjTranspose_add, conjTranspose_one,
      conjTranspose_single, conjTranspose_single]
    simp [add_comm]
  · intro x hx
    have e : x ⬝ᵥ (pairOf i j c r *ᵥ x) = c * (x ⬝ᵥ x) + r * (2 * (x i * x j)) := by
      have u : ∀ (k : ι) (y : ℝ), x ⬝ᵥ Function.update 0 k y = x k * y := fun k y => dotProduct_single x y k
      unfold pairOf
      rw [add_mulVec, smul_mulVec, smul_mulVec, one_mulVec, add_mulVec, dotProduct_add, dotProduct_smul, dotProduct_smul,
        dotProduct_add, single_mulVec, single_mulVec]
      simp only [one_mul, smul_eq_mul, u]; ring
    rw [e]
    have p : 0 < x ⬝ᵥ x := by simpa using dotProduct_star_self_pos_iff.mpr hx
    have two : x i ^ 2 + x j ^ 2 ≤ x ⬝ᵥ x := by
      have := Finset.sum_le_sum_of_subset_of_nonneg (f := fun k => x k * x k) (Finset.subset_univ {i, j})
        fun k _ _ => mul_self_nonneg (x k)
      rw [Finset.sum_pair hij] at this
      simp only [dotProduct]; linarith
    have q : |2 * (x i * x j)| ≤ x ⬝ᵥ x := by
      refine le_trans ?_ two
      rw [abs_le]; constructor <;> nlinarith [sq_nonneg (x i - x j), sq_nonneg (x i + x j)]
    have r1 : -(|r| * (x ⬝ᵥ x)) ≤ r * (2 * (x i * x j)) := by
      have := neg_abs_le (r * (2 * (x i * x j)))
      rw [abs_mul] at this
      have := mul_le_mul_of_nonneg_left q (abs_nonneg r)
      linarith
    nlinarith

lemma pairOf_turned {i j : ι} (hij : i ≠ j) (r : ℝ) : turned i (pairOf i j 1 r) = pairOf i j 1 (-r) := by
  ext k l
  simp only [turned, mul_diagonal, diagonal_mul, pairOf, add_apply, smul_apply, single_apply, one_apply, smul_eq_mul, flip]
  by_cases a : k = i <;> by_cases b : l = i <;> by_cases c : k = l <;> simp_all <;> grind

/-- Independence is not the best: `f` is strictly concave around it, and the same at `r` and `-r`. -/
lemma not_one {i j : ι} (hij : i ≠ j) {s : ℝ} (s0 : 0 < s) (s1 : s < 1 / 2) : ∃ T : Matrix ι ι ℝ, Corr T ∧
    fit 1 1 (s • (1 : Matrix ι ι ℝ)) T < fit 1 1 (s • (1 : Matrix ι ι ℝ)) 1 := by
  set r := (1 - 2 * s) / 2 with hr
  have r0 : 0 < r := by rw [hr]; linarith
  have bowl : ∀ q : ℝ, |q| = r → pairOf i j 1 q ∈ Bowl (-1) (-1) (s • (1 : Matrix ι ι ℝ)) := fun q hq => by
    refine ⟨pairOf_pos hij (by rw [hq]; linarith), ?_⟩
    have : (2 * (-1 : ℝ)) • (s • (1 : Matrix ι ι ℝ)) - (-1 : ℝ) • pairOf i j 1 q = pairOf i j (1 - 2 * s) q := by
      unfold pairOf; module
    rw [this]; exact pairOf_pos hij (by rw [hq]; linarith)
  have c : ∀ q : ℝ, |q| = r → Corr (pairOf i j 1 q) := fun q hq => by
    refine ⟨(bowl q hq).1, fun k => ?_⟩
    simp only [pairOf, add_apply, smul_apply, one_apply_eq, single_apply, smul_eq_mul]
    have h1 : ¬(i = k ∧ j = k) := fun h => hij (h.1.trans h.2.symm)
    have h2 : ¬(j = k ∧ i = k) := fun h => hij (h.2.trans h.1.symm)
    simp [h1, h2]
  have a1 : |r| = r := abs_of_pos r0
  have a2 : |-r| = r := by rw [abs_neg, a1]
  have tr : ∀ T : Matrix ι ι ℝ, fit 1 1 (s • (1 : Matrix ι ι ℝ)) T = Real.log T.det + s * (T⁻¹).trace := fun T => by
    simp [fit]
  have same : fit 1 1 (s • (1 : Matrix ι ι ℝ)) (pairOf i j 1 (-r)) = fit 1 1 (s • (1 : Matrix ι ι ℝ)) (pairOf i j 1 r) := by
    rw [← pairOf_turned hij, tr, tr, turned_det, turned_trace i (c r a1).1]
  have ne : pairOf i j 1 r ≠ pairOf i j 1 (-r) := fun e => by
    have := congrFun (congrFun e i) j
    simp [pairOf, hij, hij.symm, single_apply] at this
    linarith
  have mid : (1 / 2 : ℝ) • pairOf i j 1 r + (1 / 2 : ℝ) • pairOf i j 1 (-r) = 1 := by unfold pairOf; module
  have := (fit_convex (-1) (-1) (s • (1 : Matrix ι ι ℝ))).2 (bowl r a1) (bowl (-r) a2) ne
    (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  rw [mid] at this
  have neg : ∀ T : Matrix ι ι ℝ, fit (-1) (-1) (s • (1 : Matrix ι ι ℝ)) T = -fit 1 1 (s • (1 : Matrix ι ι ℝ)) T := fun T => by
    unfold fit; ring
  rw [neg, neg, neg, same] at this
  simp only [smul_eq_mul] at this
  exact ⟨_, c r a1, by linarith⟩

/-- **Peaks**, after Theorem 6 of copulas.rst: with every row seen and the mean products `s I` of the scores,
`0 < s < 1/2`, there are two different correlation matrices that are the best (`fit` is to be least). -/
theorem six_two_best {i j : ι} (hij : i ≠ j) {s : ℝ} (s0 : 0 < s) (s1 : s < 1 / 2) :
    ∃ R S : Matrix ι ι ℝ, R ≠ S ∧ Corr R ∧ Corr S ∧ fit 1 1 (s • (1 : Matrix ι ι ℝ)) R = fit 1 1 (s • (1 : Matrix ι ι ℝ)) S ∧
      ∀ T, Corr T → fit 1 1 (s • (1 : Matrix ι ι ℝ)) R ≤ fit 1 1 (s • (1 : Matrix ι ι ℝ)) T := by
  have : Nonempty ι := ⟨i⟩
  have hW : (s • (1 : Matrix ι ι ℝ)).PosDef := PosDef.one.smul s0
  have one : Corr (1 : Matrix ι ι ℝ) := ⟨PosDef.one, fun i => one_apply_eq i⟩
  obtain ⟨R, -, hR, best⟩ := six (I := Empty) (rows := fun e => e.elim) (n := fun e => e.elim) (N := 1)
    (W := s • (1 : Matrix ι ι ℝ)) one_pos (fun e => e.elim) hW isClosed_univ ⟨1, mem_univ _, one⟩
  have least : ∀ T, Corr T → fit 1 1 (s • (1 : Matrix ι ι ℝ)) R ≤ fit 1 1 (s • (1 : Matrix ι ι ℝ)) T := fun T hT => by
    have := best T (mem_univ _) hT
    simp only [logLik, Finset.univ_eq_empty, Finset.sum_empty, add_zero] at this
    linarith
  have tr : ∀ T : Matrix ι ι ℝ, fit 1 1 (s • (1 : Matrix ι ι ℝ)) T = Real.log T.det + s * (T⁻¹).trace := fun T => by
    simp [fit]
  -- independence is not the best
  have ne : R ≠ 1 := by
    rintro rfl
    obtain ⟨T, hT, h⟩ := not_one hij s0 s1
    exact absurd (least T hT) (not_le.mpr h)
  -- so some correlation is not 0
  obtain ⟨k, l, kl, hkl⟩ : ∃ k l, k ≠ l ∧ R k l ≠ 0 := by
    by_contra h
    push Not at h
    refine ne (Matrix.ext fun k l => ?_)
    rcases eq_or_ne k l with rfl | e
    · rw [hR.2, one_apply_eq]
    · rw [h k l e, one_apply_ne e]
  refine ⟨R, turned k R, fun e => ?_, hR, turned_corr k hR, by rw [tr, tr, turned_det, turned_trace k hR.1], least⟩
  have := congrFun (congrFun e k) l
  rw [turned, mul_diagonal, diagonal_mul] at this
  simp only [flip, ite_true, ite_eq_right kl.symm, mul_one] at this
  exact hkl (by linarith)

end Surpyval.CopulasSix

#print axioms Surpyval.CopulasSix.six_two_best
