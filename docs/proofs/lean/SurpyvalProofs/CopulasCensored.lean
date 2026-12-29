import SurpyvalProofs.CopulasMatrices
import SurpyvalProofs.GeneralLeindler

/-!
# The Gaussian of several series, rows with censored series

`docs/proofs/copulas.rst`, Lemma 9 and Theorem 8. The page takes the inequality of Brascamp and Lieb on
the variance under a log-concave law. What it says of a line `R + t E` is that `log P + (log det R) / 2`
is concave, and that is Prékopa's theorem: `zᵀ R⁻¹ z` is convex in `(R, z)` together.
-/

open Set Matrix MeasureTheory

namespace Surpyval.CopulasCensored

open CopulasMatrices

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- `zᵀ R⁻¹ z`. -/
noncomputable def form (R : Matrix ι ι ℝ) (z : ι → ℝ) : ℝ := z ⬝ᵥ (R⁻¹ *ᵥ z)

omit [DecidableEq ι] in
lemma swap_dot {R : Matrix ι ι ℝ} (h : R.IsHermitian) (x y : ι → ℝ) : x ⬝ᵥ (R *ᵥ y) = y ⬝ᵥ (R *ᵥ x) := by
  have hs : Rᵀ = R := by simpa [IsHermitian] using h
  rw [dotProduct_mulVec, dotProduct_comm, ← mulVec_transpose, hs]

/-- `zᵀ R⁻¹ z` is the highest value of `2 yᵀ z - yᵀ R y`. -/
lemma le_form {R : Matrix ι ι ℝ} (hR : R.PosDef) (z y : ι → ℝ) :
    2 * (y ⬝ᵥ z) - y ⬝ᵥ (R *ᵥ y) ≤ form R z := by
  set w := R⁻¹ *ᵥ z with hw
  have e : R *ᵥ w = z := by
    rw [hw, mulVec_mulVec, mul_nonsing_inv _ (hR.isUnit.map detMonoidHom), one_mulVec]
  have h := hR.posSemidef.dotProduct_mulVec_nonneg (y - w)
  simp only [star_trivial, mulVec_sub, dotProduct_sub, sub_dotProduct, e] at h
  have s := swap_dot hR.1 w y
  rw [e] at s
  have f : form R z = w ⬝ᵥ z := by rw [form, dotProduct_comm]
  rw [f]; linarith

lemma form_eq {R : Matrix ι ι ℝ} (hR : R.PosDef) (z : ι → ℝ) :
    form R z = 2 * ((R⁻¹ *ᵥ z) ⬝ᵥ z) - (R⁻¹ *ᵥ z) ⬝ᵥ (R *ᵥ (R⁻¹ *ᵥ z)) := by
  have e : R *ᵥ (R⁻¹ *ᵥ z) = z := by
    rw [mulVec_mulVec, mul_nonsing_inv _ (hR.isUnit.map detMonoidHom), one_mulVec]
  rw [e, form, dotProduct_comm]; ring

omit [Fintype ι] [DecidableEq ι] in
lemma posDef_convex : Convex ℝ {R : Matrix ι ι ℝ | R.PosDef} := by
  intro R hR S hS a b ha hb hab
  rcases ha.eq_or_lt with rfl | ha
  · simp only [zero_add] at hab; subst hab; simpa using hS
  · exact (hR.smul ha).add_posSemidef (hS.posSemidef.smul hb)

/-- It is convex in the matrix and the scores together. -/
lemma form_convex {R S : Matrix ι ι ℝ} (hR : R.PosDef) (hS : S.PosDef) {a b : ℝ} (ha : 0 ≤ a)
    (hb : 0 ≤ b) (hab : a + b = 1) (x y : ι → ℝ) :
    form (a • R + b • S) (a • x + b • y) ≤ a * form R x + b * form S y := by
  rw [form_eq (posDef_convex hR hS ha hb hab)]
  set w := (a • R + b • S)⁻¹ *ᵥ (a • x + b • y)
  have h1 := mul_le_mul_of_nonneg_left (le_form hR x w) ha
  have h2 := mul_le_mul_of_nonneg_left (le_form hS y w) hb
  simp only [dotProduct_add, dotProduct_smul, add_mulVec, smul_mulVec, smul_eq_mul]
  linarith

/-- It is at least a multiple of the sum of the squares. -/
lemma form_large {R : Matrix ι ι ℝ} (hR : R.PosDef) : ∃ c > 0, ∀ z, c * (z ⬝ᵥ z) ≤ form R z := by
  obtain ⟨B, d, hB, eR, e1⟩ := together hR.inv (isHermitian_one (n := ι) (α := ℝ))
  have hd := (diag_pos hB d).mp (e1 ▸ PosDef.one)
  have D0 : 0 ≤ ∑ i, d i := Finset.sum_nonneg fun i _ => (hd i).le
  refine ⟨1 / (∑ i, d i + 1), by positivity, fun z => ?_⟩
  have f1 : form R z = ∑ i, (Bᵀ *ᵥ z) i ^ 2 := by
    rw [form, eR, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
    simp [dotProduct, sq]
  have f2 : z ⬝ᵥ z = ∑ i, d i * (Bᵀ *ᵥ z) i ^ 2 := by
    calc z ⬝ᵥ z = z ⬝ᵥ ((1 : Matrix ι ι ℝ) *ᵥ z) := by rw [one_mulVec]
      _ = (Bᵀ *ᵥ z) ⬝ᵥ (Matrix.diagonal d *ᵥ (Bᵀ *ᵥ z)) := by
          rw [e1, ← mulVec_mulVec, ← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose]
      _ = _ := by
          simp only [dotProduct, mulVec_diagonal]
          exact Finset.sum_congr rfl fun i _ => by ring
  rw [f1, f2, one_div, inv_mul_le_iff₀ (by linarith), Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_right ?_ (sq_nonneg _)
  linarith [Finset.single_le_sum (fun j _ => (hd j).le) (Finset.mem_univ i)]

/-! ## A row -/

/-- A row of `ι` series: each is seen, at a score, or is one of `n` that are known to ranges. `who` says
which it is; every one of the `n` belongs to one series. -/
structure Row (ι : Type*) where
  /-- how many are seen, and how many known to ranges -/
  k : ℕ
  n : ℕ
  who : ι ≃ Fin k ⊕ Fin n
  seen : Fin k → ℝ
  low : Fin n → EReal
  high : Fin n → EReal
  legal : ∀ j, low j < high j

/-- The scores of all series, with `y` for those that are not seen. -/
def Row.scores (r : Row ι) (y : Fin r.n → ℝ) (i : ι) : ℝ := Sum.elim r.seen y (r.who i)

/-- What the row says of them. -/
def Row.box (r : Row ι) : Set (Fin r.n → ℝ) := {y | ∀ j, r.low j < y j ∧ (y j : EReal) < r.high j}

/-- The likelihood: the normal density of the scores with the correlations `R`, integrated over what is
not seen, over the densities of the scores seen, each on its own. -/
noncomputable def Row.like (r : Row ι) (R : Matrix ι ι ℝ) : ℝ :=
  (√((2 * Real.pi) ^ Fintype.card ι * R.det))⁻¹ * (∫ y in r.box, Real.exp (-(form R (r.scores y) / 2)))
    / ∏ i, ((√(2 * Real.pi))⁻¹ * Real.exp (-(r.seen i ^ 2 / 2)))

omit [Fintype ι] [DecidableEq ι] in
lemma scores_mix (r : Row ι) {a b : ℝ} (hab : a + b = 1) (x y : Fin r.n → ℝ) :
    r.scores (a • x + b • y) = a • r.scores x + b • r.scores y := by
  funext i
  simp only [Row.scores, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  cases r.who i with
  | inl j => simp only [Sum.elim_inl]; rw [← add_mul, hab, one_mul]
  | inr j => simp

omit [DecidableEq ι] in
lemma scores_sq (r : Row ι) (y : Fin r.n → ℝ) :
    r.scores y ⬝ᵥ r.scores y = ∑ i, r.seen i ^ 2 + ∑ j, y j ^ 2 := by
  have : r.scores y ⬝ᵥ r.scores y = ∑ s : Fin r.k ⊕ Fin r.n, Sum.elim r.seen y s ^ 2 := by
    rw [← r.who.sum_comp]
    exact Finset.sum_congr rfl fun i _ => (sq _).symm
  rw [this, Fintype.sum_sum_type]; rfl

omit [Fintype ι] [DecidableEq ι] in
lemma scores_cont (r : Row ι) : Continuous r.scores := by
  refine continuous_pi fun i => ?_
  simp only [Row.scores]
  cases r.who i with
  | inl j => exact continuous_const
  | inr j => exact continuous_apply j

omit [Fintype ι] [DecidableEq ι] in
lemma box_open (r : Row ι) : IsOpen r.box := by
  have : r.box = ⋂ j, {y : Fin r.n → ℝ | r.low j < y j} ∩ {y | (y j : EReal) < r.high j} := by
    ext y; simp [Row.box]
  rw [this]
  refine isOpen_iInter_of_finite fun j => IsOpen.inter ?_ ?_
  · exact isOpen_lt continuous_const (continuous_coe_real_ereal.comp (continuous_apply j))
  · exact isOpen_lt (continuous_coe_real_ereal.comp (continuous_apply j)) continuous_const

omit [Fintype ι] [DecidableEq ι] in
lemma box_some (r : Row ι) : r.box.Nonempty := by
  choose f h1 h2 using fun j => EReal.lt_iff_exists_real_btwn.mp (r.legal j)
  exact ⟨f, fun j => ⟨h1 j, h2 j⟩⟩

omit [Fintype ι] [DecidableEq ι] in
lemma box_mix (r : Row ι) {x y : Fin r.n → ℝ} (hx : x ∈ r.box) (hy : y ∈ r.box) {a b : ℝ} (ha : 0 < a)
    (hb : 0 < b) (hab : a + b = 1) : a • x + b • y ∈ r.box := by
  intro j
  obtain ⟨x1, x2⟩ := hx j
  obtain ⟨y1, y2⟩ := hy j
  have e : (a • x + b • y) j = a * x j + b * y j := rfl
  have lo : min (x j) (y j) ≤ a * x j + b * y j := by
    have h1 := mul_le_mul_of_nonneg_left (min_le_left (x j) (y j)) ha.le
    have h2 := mul_le_mul_of_nonneg_left (min_le_right (x j) (y j)) hb.le
    calc min (x j) (y j) = a * min (x j) (y j) + b * min (x j) (y j) := by rw [← add_mul, hab, one_mul]
      _ ≤ _ := by linarith
  have hi : a * x j + b * y j ≤ max (x j) (y j) := by
    have h1 := mul_le_mul_of_nonneg_left (le_max_left (x j) (y j)) ha.le
    have h2 := mul_le_mul_of_nonneg_left (le_max_right (x j) (y j)) hb.le
    calc _ ≤ a * max (x j) (y j) + b * max (x j) (y j) := by linarith
      _ = _ := by rw [← add_mul, hab, one_mul]
  rw [e]
  constructor
  · refine lt_of_lt_of_le ?_ (EReal.coe_le_coe_iff.mpr lo)
    rcases min_choice (x j) (y j) with h | h <;> rw [h] <;> assumption
  · refine lt_of_le_of_lt (EReal.coe_le_coe_iff.mpr hi) ?_
    rcases max_choice (x j) (y j) with h | h <;> rw [h] <;> assumption

/-- What is under the integral, as a function of all numbers. -/
noncomputable def Row.under (r : Row ι) (R : Matrix ι ι ℝ) : (Fin r.n → ℝ) → ℝ :=
  r.box.indicator fun y => Real.exp (-(form R (r.scores y) / 2))

omit [DecidableEq ι] in
lemma form_cont' (M : Matrix ι ι ℝ) : Continuous fun z : ι → ℝ => z ⬝ᵥ (M *ᵥ z) := by
  simp only [dotProduct, mulVec]
  fun_prop

lemma whole_cont (r : Row ι) (R : Matrix ι ι ℝ) :
    Continuous fun y => Real.exp (-(form R (r.scores y) / 2)) := by
  have h : Continuous fun y => form R (r.scores y) := (form_cont' R⁻¹).comp (scores_cont r)
  fun_prop

lemma whole_le (r : Row ι) {R : Matrix ι ι ℝ} {c : ℝ} (c0 : 0 < c) (hc : ∀ z, c * (z ⬝ᵥ z) ≤ form R z)
    (y : Fin r.n → ℝ) : Real.exp (-(form R (r.scores y) / 2)) ≤ ∏ j, Real.exp (-(c / 2) * y j ^ 2) := by
  rw [← Real.exp_sum, ← Finset.mul_sum]
  refine Real.exp_le_exp.mpr ?_
  have h1 := hc (r.scores y)
  rw [scores_sq, mul_add] at h1
  have h2 := mul_nonneg c0.le (Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => sq_nonneg (r.seen i))
  linarith

lemma whole_integrable (r : Row ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) :
    Integrable fun y => Real.exp (-(form R (r.scores y) / 2)) := by
  obtain ⟨c, c0, hc⟩ := form_large hR
  have g1 : ∀ _ : Fin r.n, Integrable fun x : ℝ => Real.exp (-(c / 2) * x ^ 2) := fun _ =>
    integrable_exp_neg_mul_sq (by positivity)
  have g : Integrable fun y : Fin r.n → ℝ => ∏ j, Real.exp (-(c / 2) * y j ^ 2) :=
    Integrable.fintype_prod (f := fun _ x => Real.exp (-(c / 2) * x ^ 2)) g1
  refine g.mono' (whole_cont r R).aestronglyMeasurable (Filter.Eventually.of_forall fun y => ?_)
  rw [Real.norm_of_nonneg (Real.exp_pos _).le]
  exact whole_le r c0 hc y

lemma whole_measurable (r : Row ι) (R : Matrix ι ι ℝ) :
    Measurable fun y => Real.exp (-(form R (r.scores y) / 2)) := (whole_cont r R).measurable

/-- The integral of the row. -/
noncomputable def Row.mass (r : Row ι) (R : Matrix ι ι ℝ) : ℝ :=
  ∫ y in r.box, Real.exp (-(form R (r.scores y) / 2))

lemma mass_pos (r : Row ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) : 0 < r.mass R := by
  rw [Row.mass, setIntegral_pos_iff_support_of_nonneg_ae
    (Filter.Eventually.of_forall fun y => (Real.exp_pos _).le) (whole_integrable r hR).integrableOn]
  have : (Function.support fun y => Real.exp (-(form R (r.scores y) / 2))) = univ := by
    ext y; simp [(Real.exp_pos _).ne']
  rw [this, univ_inter]
  exact (box_open r).measure_pos _ (box_some r)

/-- **Lemma 9** of copulas.rst, the heart of it: the log of the integral is concave in the matrix. -/
theorem mass_concave (r : Row ι) :
    ConcaveOn ℝ {R : Matrix ι ι ℝ | R.PosDef} fun R => Real.log (r.mass R) := by
  have e : ∀ R, r.mass R = ∫ y, r.under R y := fun R =>
    (integral_indicator (box_open r).measurableSet).symm
  simp only [e]
  refine GeneralLeindler.integral_logConcave posDef_convex
    (fun R y => indicator_nonneg (fun _ _ => (Real.exp_pos _).le) y)
    (fun R _ => (whole_measurable r R).indicator (box_open r).measurableSet)
    (fun R hR => (whole_integrable r hR).indicator (box_open r).measurableSet)
    (fun R hR => by rw [← e]; exact mass_pos r hR)
    fun R hR S hS a b ha hb hab x y => ?_
  have nn : 0 ≤ r.under (a • R + b • S) (a • x + b • y) :=
    indicator_nonneg (fun _ _ => (Real.exp_pos _).le) _
  by_cases hx : x ∈ r.box
  · by_cases hy : y ∈ r.box
    · simp only [Row.under, indicator_of_mem hx, indicator_of_mem hy, indicator_of_mem (box_mix r hx hy ha hb hab)]
      rw [← Real.exp_mul, ← Real.exp_mul, ← Real.exp_add, scores_mix r hab]
      refine Real.exp_le_exp.mpr ?_
      have := form_convex hR hS ha.le hb.le hab (r.scores x) (r.scores y)
      linarith
    · simp only [Row.under] at nn ⊢
      rw [indicator_of_notMem hy, Real.zero_rpow hb.ne', mul_zero]; exact nn
  · simp only [Row.under] at nn ⊢
    rw [indicator_of_notMem hx, Real.zero_rpow ha.ne', zero_mul]; exact nn

/-- What does not depend on the matrix in the log-likelihood of a row. -/
noncomputable def Row.rest (r : Row ι) : ℝ :=
  -(Fintype.card ι * Real.log (2 * Real.pi) / 2)
    - ∑ i, (-(Real.log (2 * Real.pi) / 2) - r.seen i ^ 2 / 2)

lemma log_like (r : Row ι) {R : Matrix ι ι ℝ} (hR : R.PosDef) :
    Real.log (r.like R) = Real.log (r.mass R) - Real.log R.det / 2 + r.rest := by
  have p : 0 < 2 * Real.pi := by positivity
  have d := hR.det_pos
  have f : ∀ i, 0 < (√(2 * Real.pi))⁻¹ * Real.exp (-(r.seen i ^ 2 / 2)) := fun i => by positivity
  have M := mass_pos r hR
  have e : r.like R = (√((2 * Real.pi) ^ Fintype.card ι * R.det))⁻¹ * r.mass R
    / ∏ i, ((√(2 * Real.pi))⁻¹ * Real.exp (-(r.seen i ^ 2 / 2))) := rfl
  rw [e, Real.log_div (by positivity)
      (Finset.prod_pos fun i _ => f i).ne',
    Real.log_mul (by positivity) (mass_pos r hR).ne', Real.log_inv, Real.log_sqrt (by positivity),
    Real.log_mul (by positivity) d.ne', Real.log_pow, Real.log_prod fun i _ => (f i).ne', Row.rest]
  have g : ∀ i, Real.log ((√(2 * Real.pi))⁻¹ * Real.exp (-(r.seen i ^ 2 / 2)))
      = -(Real.log (2 * Real.pi) / 2) - r.seen i ^ 2 / 2 := fun i => by
    rw [Real.log_mul (by positivity) (Real.exp_ne_zero _), Real.log_inv, Real.log_sqrt p.le, Real.log_exp]
    ring
  simp only [g]
  ring

/-- **Lemma 9** of copulas.rst: `log P + (log det R) / 2` is concave in the matrix, over all positive
definite ones. The second derivative of `(log det (R + t E)) / 2` is `-tr M² / 2` (`log_det_bend`), so
along a line that of `log P` is at most `tr M² / 2`. -/
theorem nine (r : Row ι) : ConcaveOn ℝ {R : Matrix ι ι ℝ | R.PosDef}
    fun R => Real.log (r.like R) + Real.log R.det / 2 := by
  refine ((mass_concave r).add_const r.rest).congr fun R hR => ?_
  have hR : R.PosDef := hR
  simp only [Pi.add_apply]
  rw [log_like r hR]; ring

/-- The second derivative of `(log det (R + t E)) / 2`: `-tr M² / 2`, as `tr M² = tr (R⁻¹ E R⁻¹ E)`. -/
lemma log_det_bend {R E : Matrix ι ι ℝ} (hR : R.PosDef) (hE : E.IsHermitian) : ∃ f : ℝ → ℝ, ∃ e > 0,
    (∀ t ∈ Ioo (-e) e, (R + t • E).PosDef ∧ HasDerivAt (fun t => Real.log (R + t • E).det / 2) (f t) t) ∧
      HasDerivAt f (-((R⁻¹ * E * (R⁻¹ * E)).trace / 2)) 0 := by
  obtain ⟨B, d, hB, eR, eE⟩ := together hR hE
  have eR' : R = B * Matrix.diagonal (fun _ => (1 : ℝ)) * Bᵀ := by simpa using eR
  have line : ∀ t : ℝ, R + t • E = B * Matrix.diagonal (fun i => 1 + t * d i) * Bᵀ := fun t => by
    have : Matrix.diagonal (fun i => 1 + t * d i) = Matrix.diagonal (fun _ : ι => (1 : ℝ)) + t • Matrix.diagonal d := by
      ext i j; by_cases h : i = j <;> simp [h]
    rw [this, Matrix.mul_add, Matrix.add_mul, Matrix.mul_smul, Matrix.smul_mul, ← eR', ← eE]
  set K := ∑ i, |d i| + 1 with hK
  have K0 : 0 < K := by have := Finset.sum_nonneg fun i (_ : i ∈ Finset.univ) => abs_nonneg (d i); linarith
  have pos : ∀ t ∈ Ioo (-(1 / K)) (1 / K), ∀ i, 0 < 1 + t * d i := fun t ht i => by
    have h1 : |t| * |d i| < 1 := by
      have a : |t| < 1 / K := abs_lt.mpr ht
      have b : |d i| ≤ K := by
        have := Finset.single_le_sum (fun j _ => abs_nonneg (d j)) (Finset.mem_univ i); linarith
      calc |t| * |d i| ≤ |t| * K := mul_le_mul_of_nonneg_left b (abs_nonneg t)
        _ < 1 / K * K := mul_lt_mul_of_pos_right a K0
        _ = 1 := by field_simp
    rw [← abs_mul] at h1
    linarith [(abs_lt.mp h1).1]
  have tr : (R⁻¹ * E * (R⁻¹ * E)).trace = ∑ i, d i ^ 2 := by
    have b1 : B * B⁻¹ = 1 := mul_nonsing_inv _ hB
    have b2 : B⁻¹ * B = 1 := nonsing_inv_mul _ hB
    have b3 : Bᵀ * (B⁻¹)ᵀ = 1 := by rw [← transpose_mul, b2, transpose_one]
    have iR : R⁻¹ * E = (B⁻¹)ᵀ * Matrix.diagonal d * Bᵀ := by
      have : R⁻¹ = (B⁻¹)ᵀ * B⁻¹ := by rw [eR, Matrix.mul_inv_rev, transpose_nonsing_inv]
      rw [this, eE]
      calc _ = (B⁻¹)ᵀ * (B⁻¹ * B) * Matrix.diagonal d * Bᵀ := by simp only [Matrix.mul_assoc]
        _ = _ := by rw [b2, Matrix.mul_one]
    rw [iR]
    calc _ = ((B⁻¹)ᵀ * (Matrix.diagonal d * (Bᵀ * (B⁻¹)ᵀ) * Matrix.diagonal d * Bᵀ)).trace := by
          simp only [Matrix.mul_assoc]
      _ = (Matrix.diagonal d * Matrix.diagonal d * (Bᵀ * (B⁻¹)ᵀ)).trace := by
          rw [trace_mul_comm, b3]; simp only [Matrix.mul_assoc, b3, Matrix.mul_one]
      _ = _ := by rw [b3, Matrix.mul_one, diagonal_mul_diagonal, trace_diagonal]; simp only [sq]
  refine ⟨fun t => ∑ i, d i / (1 + t * d i) / 2, 1 / K, by positivity, fun t ht => ⟨?_, ?_⟩, ?_⟩
  · rw [line, diag_pos hB]; exact pos t ht
  · have near : ∀ᶠ s in nhds t, Real.log (R + s • E).det / 2
        = Real.log (B.det ^ 2) / 2 + ∑ i, Real.log (1 + s * d i) / 2 := by
      filter_upwards [isOpen_Ioo.mem_nhds ht] with s hs
      rw [line, diag_det, Real.log_mul (pow_ne_zero 2 hB.ne_zero)
        (Finset.prod_pos fun i _ => pos s hs i).ne', Real.log_prod fun i _ => (pos s hs i).ne',
        add_div, Finset.sum_div]
    refine HasDerivAt.congr_of_eventuallyEq ?_ near
    refine (HasDerivAt.fun_sum fun i _ => ?_).const_add _
    have l : HasDerivAt (fun s : ℝ => 1 + s * d i) (d i) t := by
      simpa using ((hasDerivAt_id t).mul_const (d i)).const_add 1
    exact (l.log (pos t ht i).ne').div_const 2
  · rw [tr, Finset.sum_div, ← Finset.sum_neg_distrib]
    refine HasDerivAt.fun_sum fun i _ => ?_
    have l : HasDerivAt (fun s : ℝ => 1 + s * d i) (d i) 0 := by
      simpa using ((hasDerivAt_id (0 : ℝ)).mul_const (d i)).const_add 1
    refine (((hasDerivAt_const (0 : ℝ) (d i)).fun_div l (by simp)).div_const 2).congr_deriv ?_
    simp; ring

/-- **Lemma 9** of copulas.rst in its words: along `R + t E` the second derivative of `log P` is at most
`tr M² / 2`. -/
theorem nine_page (r : Row ι) {R E : Matrix ι ι ℝ} (hR : R.PosDef) (hE : E.IsHermitian) {p : ℝ → ℝ}
    {q : ℝ} (h1 : ∀ᶠ t in nhds (0 : ℝ), HasDerivAt (fun t => Real.log (r.like (R + t • E))) (p t) t)
    (h2 : HasDerivAt p q 0) : q ≤ (R⁻¹ * E * (R⁻¹ * E)).trace / 2 := by
  obtain ⟨f, e, e0, hf, hf2⟩ := log_det_bend hR hE
  obtain ⟨e', e0', he'⟩ := Metric.eventually_nhds_iff_ball.mp h1
  set S := Ioo (-(min e e')) (min e e') with hS
  have m0 : 0 < min e e' := lt_min e0 e0'
  have s1 : ∀ t ∈ S, t ∈ Ioo (-e) e := fun t ht =>
    ⟨by linarith [ht.1, min_le_left e e'], ht.2.trans_le (min_le_left _ _)⟩
  have s2 : ∀ t ∈ S, HasDerivAt (fun t => Real.log (r.like (R + t • E))) (p t) t := fun t ht =>
    he' t (by
      rw [Metric.mem_ball, dist_zero_right, Real.norm_eq_abs, abs_lt]
      exact ⟨by linarith [ht.1, min_le_right e e'], ht.2.trans_le (min_le_right _ _)⟩)
  set g : ℝ → ℝ := fun t => Real.log (r.like (R + t • E)) + Real.log (R + t • E).det / 2 with hg
  have cg : ConcaveOn ℝ S g := by
    refine ⟨convex_Ioo _ _, fun x hx y hy a b ha hb hab => ?_⟩
    have := (nine r).2 (hf x (s1 x hx)).1 (hf y (s1 y hy)).1 ha hb hab
    have e : a • (R + x • E) + b • (R + y • E) = R + (a • x + b • y) • E := by
      have h1 : R = a • R + b • R := by rw [← add_smul, hab, one_smul]
      simp only [smul_add, smul_smul, smul_eq_mul, add_smul]
      nth_rewrite 3 [h1]
      abel
    rw [e] at this
    exact this
  have dg : ∀ t ∈ S, HasDerivAt g (p t + f t) t := fun t ht => (s2 t ht).add (hf t (s1 t ht)).2
  have anti : AntitoneOn (fun t => p t + f t) S := fun x hx y hy hxy => by
    rcases hxy.eq_or_lt with rfl | hxy
    · exact le_rfl
    · exact (cg.le_slope_of_hasDerivAt hx hy hxy (dg y hy)).trans (cg.slope_le_of_hasDerivAt hx hy hxy (dg x hx))
  have d2 := h2.add hf2
  have m : (0 : ℝ) ∈ S := ⟨by linarith, m0⟩
  have le : q + -((R⁻¹ * E * (R⁻¹ * E)).trace / 2) ≤ 0 := by
    have lim := hasDerivAt_iff_tendsto_slope.mp d2
    have lim' := lim.mono_left (nhdsWithin_mono (0 : ℝ) (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun x hx => ne_of_gt hx))
    refine le_of_tendsto lim' ?_
    filter_upwards [Ioo_mem_nhdsGT m0] with t ht
    rw [slope_def_field]
    exact div_nonpos_of_nonpos_of_nonneg
      (sub_nonpos.mpr (anti m ⟨by linarith [ht.1], ht.2⟩ ht.1.le)) (by linarith [ht.1])
  linarith

/-! ## Theorem 8 -/

section eight

variable {I : Type*} [Fintype I] (rows : I → Row ι) (n : I → ℝ) (N : ℝ) (W : Matrix ι ι ℝ)

/-- The log-likelihood: `N` (by weight) rows seen in every series, with the mean products `W` of their
scores, and the others. What does not depend on `R` is left out for the first. -/
noncomputable def logLik (R : Matrix ι ι ℝ) : ℝ :=
  -(N / 2) * fit 1 1 W R + ∑ i, n i * Real.log ((rows i).like R)

omit N W in
lemma sum_nine (hn : ∀ i, 0 ≤ n i) : ConcaveOn ℝ {R : Matrix ι ι ℝ | R.PosDef} fun R =>
    ∑ i, 2 * n i * (Real.log ((rows i).like R) + Real.log R.det / 2) := by
  classical
  induction (Finset.univ : Finset I) using Finset.induction_on with
  | empty => simpa using concaveOn_const (0 : ℝ) posDef_convex
  | insert i s hi ih =>
    simp only [Finset.sum_insert hi]
    exact ((nine (rows i)).smul (mul_nonneg two_pos.le (hn i))).add ih

/-- With `C` the weight of the others: strictly concave where `2 N W - (N + C) R` is positive definite. -/
theorem logLik_concave (hn : ∀ i, 0 ≤ n i) :
    StrictConcaveOn ℝ (Bowl (N + ∑ i, n i) N W) (logLik rows n N W) := by
  have h1 := (fit_convex (N + ∑ i, n i) N W).neg
  have h3 := h1.add_concaveOn ((sum_nine rows n hn).subset (fun R hR => hR.1)
    (bowl_convex (N + ∑ i, n i) N W))
  have e : ∀ R, logLik rows n N W R = 1 / 2 * ((-fit (N + ∑ i, n i) N W
      + fun R => ∑ i, 2 * n i * (Real.log ((rows i).like R) + Real.log R.det / 2)) R) := fun R => by
    simp only [Pi.add_apply, Pi.neg_apply, logLik, fit, mul_add, Finset.sum_add_distrib]
    have s1 : ∑ i, 2 * n i * (Real.log R.det / 2) = (∑ i, n i) * Real.log R.det := by
      rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i _ => by ring
    have s2 : ∑ i, 2 * n i * Real.log ((rows i).like R) = 2 * ∑ i, n i * Real.log ((rows i).like R) := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [s1, s2]; ring
  refine ⟨h3.1, fun R hR S hS hne a b ha hb hab => ?_⟩
  have := h3.2 hR hS hne ha hb hab
  rw [e, e, e]
  simp only [smul_eq_mul] at this ⊢
  linarith

omit [Fintype ι] [DecidableEq ι] in
/-- `W - m₀ R` without a negative eigenvalue (all eigenvalues of `R⁻¹ W` are at least `m₀`), with
`m₀ > (1 + C / N) / 2`, is in that set. -/
lemma in_bowl {C m₀ : ℝ} {R : Matrix ι ι ℝ} (hN : 0 < N) (hm : 1 / 2 * (1 + C / N) < m₀)
    (hR : R.PosDef) (h : (W - m₀ • R).PosSemidef) : R ∈ Bowl (N + C) N W := by
  refine ⟨hR, ?_⟩
  have k : 0 < 2 * N * m₀ - (N + C) := by
    have : 2 * N * (1 / 2 * (1 + C / N)) = N + C := by field_simp
    nlinarith
  have := (hR.smul k).add_posSemidef (h.smul (show 0 ≤ 2 * N by linarith))
  convert this using 1
  rw [smul_sub, smul_smul, sub_smul]; abel

/-- **Theorem 8** of copulas.rst. `T` is any convex set of positive definite matrices: the correlation
matrices, or those with all correlations equal. If at every `R` of it at least as good as the fit `R₀`
all eigenvalues of `R⁻¹ W` are at least `m₀ > (1 + C / N) / 2`, these `R` are in a convex set on which the
log-likelihood is strictly concave, and there is at most one best answer. (That there is one is
Theorem 6.) -/
theorem eight (hN : 0 < N) (hn : ∀ i, 0 ≤ n i) {m₀ : ℝ} (hm : 1 / 2 * (1 + (∑ i, n i) / N) < m₀)
    {T : Set (Matrix ι ι ℝ)} (hT : Convex ℝ T) (pd : ∀ R ∈ T, R.PosDef) {R₀ : Matrix ι ι ℝ} (h0 : R₀ ∈ T)
    (h : ∀ R ∈ T, logLik rows n N W R₀ ≤ logLik rows n N W R → (W - m₀ • R).PosSemidef) :
    (∀ R ∈ T, logLik rows n N W R₀ ≤ logLik rows n N W R → R ∈ Bowl (N + ∑ i, n i) N W) ∧
    ∀ R ∈ T, ∀ S ∈ T, (∀ Q ∈ T, logLik rows n N W Q ≤ logLik rows n N W R) →
      (∀ Q ∈ T, logLik rows n N W Q ≤ logLik rows n N W S) → R = S := by
  have inn : ∀ R ∈ T, logLik rows n N W R₀ ≤ logLik rows n N W R → R ∈ Bowl (N + ∑ i, n i) N W :=
    fun R hR le => in_bowl N W hN hm (pd R hR) (h R hR le)
  refine ⟨inn, fun R hR S hS bR bS => ?_⟩
  by_contra hne
  have c := (logLik_concave rows n N W hn).2 (inn R hR (bR _ h0)) (inn S hS (bS _ h0)) hne
    (show (0 : ℝ) < 1 / 2 by norm_num) (show (0 : ℝ) < 1 / 2 by norm_num) (by norm_num)
  have h1 := bR _ (hT hR hS (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num)
    (by norm_num))
  have h2 := bS R hR
  have h3 := bR S hS
  simp only [smul_eq_mul] at c
  linarith

end eight

end Surpyval.CopulasCensored

#print axioms Surpyval.CopulasCensored.nine
#print axioms Surpyval.CopulasCensored.nine_page
#print axioms Surpyval.CopulasCensored.logLik_concave
#print axioms Surpyval.CopulasCensored.eight
