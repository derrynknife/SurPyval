import SurpyvalProofs.CoxHill

/-!
# The log of a sum of exponentials, and the terms made of it

For Theorems 1, 5 and 7 and Lemma E of `docs/proofs/cox.rst`. Along a line the slope of `log ∑ a e^(x + s v)` is the mean of
`v` under weights above 0, its second derivative the variance, and its third the third central moment. `logSumTerm` is a linear function less
a sum of such logs, over one set of rows: Breslow's term, Efron's, and that of Kalbfleisch and Prentice, whose rows are groups.
-/

open Real Set Filter Topology Surpyval.CoxHill

namespace Surpyval.CoxLogSum

variable {ι : Type*} {R : Finset ι} {a x v : ι → ℝ}

/-- `log ∑ a e^x` over the rows of `R` -/
noncomputable def logSum (a : ι → ℝ) (R : Finset ι) (x : ι → ℝ) : ℝ := log (∑ i ∈ R, a i * exp (x i))

/-- the sum of `a e^x g` -/
noncomputable def total (a : ι → ℝ) (R : Finset ι) (x g : ι → ℝ) : ℝ := ∑ i ∈ R, a i * exp (x i) * g i

/-- the mean of `g` under the weights `a e^x` -/
noncomputable def mean (a : ι → ℝ) (R : Finset ι) (x g : ι → ℝ) : ℝ := total a R x g / total a R x fun _ => 1

/-- the variance of `v` -/
noncomputable def var (a : ι → ℝ) (R : Finset ι) (x v : ι → ℝ) : ℝ := mean a R x fun i => (v i - mean a R x v) ^ 2

/-- its third central moment -/
noncomputable def third (a : ι → ℝ) (R : Finset ι) (x v : ι → ℝ) : ℝ := mean a R x fun i => (v i - mean a R x v) ^ 3

lemma total_pos (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) : 0 < total a R x fun _ => 1 :=
  Finset.sum_pos (fun i hi => by have := ha i hi; positivity) hR

lemma logSum_eq (a : ι → ℝ) (R : Finset ι) (x : ι → ℝ) : logSum a R x = log (total a R x fun _ => 1) := by
  simp [logSum, total]

lemma mean_mono (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) {g h : ι → ℝ} (hgh : ∀ i ∈ R, g i ≤ h i) :
    mean a R x g ≤ mean a R x h := by
  unfold mean
  have := total_pos hR ha x
  gcongr
  exact Finset.sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (hgh i hi) (by have := ha i hi; positivity)

lemma mean_const (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) (c : ℝ) : mean a R x (fun _ => c) = c := by
  have h := total_pos hR ha x
  have h1 : total a R x (fun _ => c) = c * total a R x fun _ => 1 := by
    rw [total, total, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [mean, h1, mul_div_cancel_right₀ _ h.ne']

lemma mean_congr {g h : ι → ℝ} (hgh : ∀ i ∈ R, g i = h i) (x : ι → ℝ) : mean a R x g = mean a R x h := by
  unfold mean total; rw [Finset.sum_congr rfl fun i hi => by rw [hgh i hi]]

lemma mean_mul (c : ℝ) (g : ι → ℝ) (x : ι → ℝ) : mean a R x (fun i => c * g i) = c * mean a R x g := by
  have : total a R x (fun i => c * g i) = c * total a R x g := by
    rw [total, total, Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [mean, this, mul_div_assoc, mean]

/-- Every total moves along `v` at the total of `g v`. -/
lemma total_deriv (a : ι → ℝ) (R : Finset ι) (x v : ι → ℝ) {g : ℝ → ι → ℝ} {g' : ι → ℝ} {s : ℝ}
    (hg : ∀ i, HasDerivAt (fun s => g s i) (g' i) s) :
    HasDerivAt (fun s => total a R (fun i => x i + s * v i) (g s))
      (total a R (fun i => x i + s * v i) fun i => g s i * v i + g' i) s := by
  have h : ∀ i ∈ R, HasDerivAt (fun s => a i * exp (x i + s * v i) * g s i)
      (a i * exp (x i + s * v i) * (g s i * v i + g' i)) s := fun i _ => by
    have h1 : HasDerivAt (fun s : ℝ => x i + s * v i) (v i) s :=
      (((hasDerivAt_id s).mul_const (v i)).const_add (x i)).congr_deriv (by ring)
    exact ((h1.exp.const_mul (a i)).mul (hg i)).congr_deriv (by ring)
  exact HasDerivAt.fun_sum h

/-- The slope of the log is the mean. -/
lemma logSum_deriv (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x v : ι → ℝ) (s : ℝ) :
    HasDerivAt (fun s => logSum a R fun i => x i + s * v i) (mean a R (fun i => x i + s * v i) v) s := by
  have h1 := total_deriv a R x v (g := fun _ _ => 1) (g' := fun _ => 0) (s := s) fun i => hasDerivAt_const s 1
  have h2 := h1.log (total_pos hR ha _).ne'
  simp only [logSum_eq]
  refine h2.congr_deriv ?_
  simp [mean]

/-- How the mean of something that moves moves. -/
lemma mean_deriv (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x v : ι → ℝ) {g : ℝ → ι → ℝ} {g' : ι → ℝ} {s : ℝ}
    (hg : ∀ i, HasDerivAt (fun s => g s i) (g' i) s) :
    HasDerivAt (fun s => mean a R (fun i => x i + s * v i) (g s))
      (mean a R (fun i => x i + s * v i) (fun i => g s i * v i + g' i) -
        mean a R (fun i => x i + s * v i) (g s) * mean a R (fun i => x i + s * v i) v) s := by
  have h1 := total_deriv a R x v hg
  have h2 := total_deriv a R x v (g := fun _ _ => 1) (g' := fun _ => 0) (s := s) fun i => hasDerivAt_const s 1
  have h3 := total_pos hR ha fun i => x i + s * v i
  refine (h1.div h2 h3.ne').congr_deriv ?_
  simp only [mean, one_mul, add_zero]
  field_simp

lemma mean_add (g h : ι → ℝ) (x : ι → ℝ) : mean a R x (fun i => g i + h i) = mean a R x g + mean a R x h := by
  have : total a R x (fun i => g i + h i) = total a R x g + total a R x h := by
    rw [total, total, total, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [mean, this, add_div, mean, mean]

lemma var_eq (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x v : ι → ℝ) :
    var a R x v = mean a R x (fun i => v i * v i) - mean a R x v * mean a R x v := by
  set m := mean a R x v with hm
  have h1 : ∀ i, (v i - m) ^ 2 = v i * v i + ((-(2 * m)) * v i + m ^ 2) := fun i => by ring
  rw [var, ← hm]
  simp only [h1]
  rw [mean_add, mean_add, mean_mul, mean_const hR ha, ← hm]; ring

/-- Its second derivative is the variance. -/
lemma logSum_deriv2 (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x v : ι → ℝ) (s : ℝ) :
    HasDerivAt (fun s => mean a R (fun i => x i + s * v i) v) (var a R (fun i => x i + s * v i) v) s := by
  have h := mean_deriv hR ha x v (g := fun _ => v) (g' := fun _ => 0) (s := s) fun i => hasDerivAt_const s _
  refine h.congr_deriv ?_
  rw [var_eq hR ha]; simp

/-- And its third the third central moment. -/
lemma logSum_deriv3 (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x v : ι → ℝ) (s : ℝ) :
    HasDerivAt (fun s => var a R (fun i => x i + s * v i) v) (third a R (fun i => x i + s * v i) v) s := by
  set y : ι → ℝ := fun i => x i + s * v i with hy
  set m := mean a R y v with hm
  have hmean := logSum_deriv2 hR ha x v s
  rw [← hy] at hmean
  have h := mean_deriv hR ha x v (g := fun s i => (v i - mean a R (fun i => x i + s * v i) v) ^ 2)
    (g' := fun i => 2 * (v i - m) * -var a R y v) (s := s) fun i => by
      have := ((hmean.const_sub (v i)).pow 2)
      refine this.congr_deriv ?_
      rw [← hy, ← hm]; push_cast; ring
  refine h.congr_deriv ?_
  rw [← hy, ← hm]
  -- `E[(v - m)² v] - 2 V E[v - m] - E[(v - m)²] m = E[(v - m)³]`
  have h1 : mean a R y (fun i => v i - m) = 0 := by
    have : ∀ i, v i - m = v i + -m := fun i => by ring
    simp only [this]; rw [mean_add, mean_const hR ha, ← hm]; ring
  have h2 : ∀ i, (v i - m) ^ 2 * v i + 2 * (v i - m) * -var a R y v =
      (v i - m) ^ 3 + (m * (v i - m) ^ 2 + -(2 * var a R y v) * (v i - m)) := fun i => by ring
  simp only [h2]
  rw [mean_add, mean_add, mean_mul, mean_mul, h1, third, ← hm]; ring

lemma var_nonneg (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x v : ι → ℝ) : 0 ≤ var a R x v := by
  have := mean_mono hR ha x (g := fun _ => 0) (h := fun i => (v i - mean a R x v) ^ 2) fun i _ => sq_nonneg _
  rwa [mean_const hR ha] at this

/-- The variance is above 0 unless `v` is one number. -/
lemma var_pos (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) (hv : ¬∀ i ∈ R, ∀ j ∈ R, v i = v j) :
    0 < var a R x v := by
  have h0 := total_pos hR ha x
  refine div_pos (Finset.sum_pos' (fun i hi => ?_) ?_) h0
  · have := ha i hi; positivity
  · by_contra hcon
    push Not at hcon
    refine hv fun i hi j hj => ?_
    have key : ∀ i ∈ R, v i = mean a R x v := fun i hi => by
      have h1 := hcon i hi
      have h2 := ha i hi
      have h3 : 0 < a i * exp (x i) := by positivity
      have h4 : (v i - mean a R x v) ^ 2 ≤ 0 := by by_contra h5; push Not at h5; exact absurd h1 (not_le.mpr (mul_pos h3 h5))
      have h5 := pow_eq_zero_iff two_ne_zero |>.mp (le_antisymm h4 (sq_nonneg _))
      linarith
    rw [key i hi, key j hj]

/-- A third central moment is at most the variance times the range. -/
lemma third_le (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) {r : ℝ}
    (hr : ∀ i ∈ R, ∀ j ∈ R, v i - v j ≤ r) : |third a R x v| ≤ r * var a R x v := by
  set m := mean a R x v with hm
  have h1 : ∀ i ∈ R, |v i - m| ≤ r := by
    intro i hi
    have lo : v i - r ≤ m := by
      have := mean_mono hR ha x (g := fun _ => v i - r) (h := v) fun j hj => by linarith [hr i hi j hj]
      rwa [mean_const hR ha] at this
    have hi' : m ≤ v i + r := by
      have := mean_mono hR ha x (g := v) (h := fun _ => v i + r) fun j hj => by linarith [hr j hj i hi]
      rwa [mean_const hR ha] at this
    rw [abs_le]; constructor <;> linarith
  have h2 : ∀ i ∈ R, |(v i - m) ^ 3| ≤ r * (v i - m) ^ 2 := fun i hi => by
    rw [abs_pow, pow_succ, sq_abs, mul_comm]
    exact mul_le_mul_of_nonneg_right (h1 i hi) (sq_nonneg _)
  have h3 : r * var a R x v = mean a R x fun i => r * (v i - m) ^ 2 := by rw [mean_mul, var]
  rw [abs_le, h3, third, ← hm]
  constructor
  · have := mean_mono hR ha x (g := fun i => -1 * (r * (v i - m) ^ 2)) (h := fun i => (v i - m) ^ 3)
      fun i hi => by linarith [(abs_le.mp (h2 i hi)).1]
    rw [mean_mul] at this; linarith
  · exact mean_mono hR ha x fun i hi => (abs_le.mp (h2 i hi)).2

/-! ## Bounds along a line -/

lemma logSum_const (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) {y : ι → ℝ} {c : ℝ}
    (hc : ∀ i ∈ R, y i = c) : logSum a R (fun i => x i + y i) = logSum a R x + c := by
  have h1 : ∑ i ∈ R, a i * exp (x i + y i) = (∑ i ∈ R, a i * exp (x i)) * exp c := by
    rw [Finset.sum_mul]; exact Finset.sum_congr rfl fun i hi => by rw [hc i hi, exp_add]; ring
  have h2 : 0 < ∑ i ∈ R, a i * exp (x i) := Finset.sum_pos (fun i hi => by have := ha i hi; positivity) hR
  rw [logSum, h1, log_mul h2.ne' (exp_pos c).ne', log_exp, logSum]

lemma logSum_le (hR : R.Nonempty) (ha : ∀ i ∈ R, 0 < a i) (x : ι → ℝ) {y : ι → ℝ} {c : ℝ}
    (hc : ∀ i ∈ R, y i ≤ c) : logSum a R (fun i => x i + y i) ≤ logSum a R x + c := by
  rw [← logSum_const hR ha x (y := fun _ => c) fun _ _ => rfl]
  refine log_le_log (Finset.sum_pos (fun i hi => by have := ha i hi; positivity) hR) ?_
  refine Finset.sum_le_sum fun i hi => ?_
  have h1 := (ha i hi).le; have h2 := hc i hi
  show a i * exp (x i + y i) ≤ a i * exp (x i + c)
  gcongr

lemma logSum_ge (ha : ∀ i ∈ R, 0 < a i) (y : ι → ℝ) {j : ι} (hj : j ∈ R) : log (a j) + y j ≤ logSum a R y := by
  have h1 : 0 < a j * exp (y j) := by have := ha j hj; positivity
  have h2 : log (a j) + y j = log (a j * exp (y j)) := by
    rw [log_mul (ha j hj).ne' (exp_pos _).ne', log_exp]
  rw [logSum, h2]
  exact log_le_log h1 (Finset.single_le_sum (f := fun i => a i * exp (y i))
    (fun i hi => by have := ha i hi; positivity) hj)

/-! ## The terms -/

section terms
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {κ : Type*} [Fintype κ]

/-- The directions along which the rows of `R` all move by the same. -/
def levelOn (φ : ι → E →L[ℝ] ℝ) (R : Finset ι) : Submodule ℝ E where
  carrier := {d | ∀ i ∈ R, ∀ j ∈ R, φ i d = φ j d}
  add_mem' ha hb i hi j hj := by simp [ha i hi j hj, hb i hi j hj]
  zero_mem' i _ j _ := by simp
  smul_mem' c d hd i hi j hj := by simp [hd i hi j hj]

/-- a linear function less a sum of logs of sums of exponentials over `R` -/
noncomputable def logSumTerm (lin : E →L[ℝ] ℝ) (c : κ → ℝ) (a : κ → ι → ℝ) (φ : ι → E →L[ℝ] ℝ) (R : Finset ι) (y : E) : ℝ :=
  lin y - ∑ k, c k * logSum (a k) R fun i => φ i y

/-- the slope that such a term tends to along `d` -/
noncomputable def endSlope (lin : E →L[ℝ] ℝ) (c : κ → ℝ) (φ : ι → E →L[ℝ] ℝ) (R : Finset ι) (hR : R.Nonempty) (d : E) : ℝ :=
  lin d - (∑ k, c k) * R.sup' hR fun i => φ i d

variable {lin : E →L[ℝ] ℝ} {c : κ → ℝ} {a : κ → ι → ℝ} {φ : ι → E →L[ℝ] ℝ}

lemma line_arg (φ : ι → E →L[ℝ] ℝ) (y d : E) (t : ℝ) : (fun i => φ i (y + t • d)) = fun i => φ i y + t * φ i d := by
  funext i; simp

/-- Along a line: the slopes of a term. -/
lemma logSumTerm_deriv (hR : R.Nonempty) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) (y d : E) (t : ℝ) :
    HasDerivAt (fun t : ℝ => logSumTerm lin c a φ R (y + t • d))
      (lin d - ∑ k, c k * mean (a k) R (fun i => φ i y + t * φ i d) fun i => φ i d) t ∧
    HasDerivAt (fun t : ℝ => lin d - ∑ k, c k * mean (a k) R (fun i => φ i y + t * φ i d) fun i => φ i d)
      (-∑ k, c k * var (a k) R (fun i => φ i y + t * φ i d) fun i => φ i d) t := by
  constructor
  · simp only [logSumTerm, line_arg]
    have h1 : HasDerivAt (fun t : ℝ => lin (y + t • d)) (lin d) t := by
      have : (fun t : ℝ => lin (y + t • d)) = fun t => lin y + t * lin d := by funext t; simp
      rw [this]
      exact (((hasDerivAt_id t).mul_const (lin d)).const_add (lin y)).congr_deriv (by ring)
    exact h1.sub (HasDerivAt.fun_sum fun k _ =>
      (logSum_deriv hR (ha k) (fun i => φ i y) (fun i => φ i d) t).const_mul (c k))
  · exact (HasDerivAt.fun_sum fun k _ =>
      (logSum_deriv2 hR (ha k) (fun i => φ i y) (fun i => φ i d) t).const_mul (c k)).const_sub (lin d)

lemma logSumTerm_level (hR : R.Nonempty) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) {d : E} (hd : d ∈ levelOn φ R) (y : E) :
    logSumTerm lin c a φ R (y + d) = logSumTerm lin c a φ R y + endSlope lin c φ R hR d := by
  obtain ⟨j, hj⟩ := id hR
  have h1 : ∀ i ∈ R, φ i d = φ j d := fun i hi => hd i hi j hj
  have h2 : R.sup' hR (fun i => φ i d) = φ j d :=
    le_antisymm (Finset.sup'_le _ _ fun i hi => (h1 i hi).le) (Finset.le_sup' (fun i => φ i d) hj)
  have h3 : ∀ k, logSum (a k) R (fun i => φ i (y + d)) = logSum (a k) R (fun i => φ i y) + φ j d := fun k => by
    simp only [map_add]; exact logSum_const hR (ha k) _ h1
  rw [logSumTerm, logSumTerm, endSlope, h2, map_add, Finset.sum_mul]
  simp only [h3, mul_add, Finset.sum_add_distrib]; ring

/-- For `t ≥ 0` the term is not below the line with its last slope. -/
lemma logSumTerm_ge (hR : R.Nonempty) (hc : ∀ k, 0 ≤ c k) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) (y d : E) {t : ℝ} (ht : 0 ≤ t) :
    logSumTerm lin c a φ R y + t * endSlope lin c φ R hR d ≤ logSumTerm lin c a φ R (y + t • d) := by
  set M := R.sup' hR fun i => φ i d with hM
  have h1 : ∀ k, logSum (a k) R (fun i => φ i (y + t • d)) ≤ logSum (a k) R (fun i => φ i y) + t * M := fun k => by
    rw [line_arg]
    exact logSum_le hR (ha k) _ fun i hi => mul_le_mul_of_nonneg_left (Finset.le_sup' (fun i => φ i d) hi) ht
  have h2 : ∑ k, c k * logSum (a k) R (fun i => φ i (y + t • d)) ≤
      ∑ k, c k * (logSum (a k) R (fun i => φ i y) + t * M) :=
    Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left (h1 k) (hc k)
  rw [logSumTerm, logSumTerm, endSlope, ← hM, map_add, map_smul, smul_eq_mul]
  simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul] at h2
  linarith

/-- And it stays below a line with that slope. -/
lemma logSumTerm_le (hR : R.Nonempty) (hc : ∀ k, 0 ≤ c k) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) (y d : E) :
    ∃ C, ∀ t : ℝ, logSumTerm lin c a φ R (y + t • d) ≤ C + t * endSlope lin c φ R hR d := by
  obtain ⟨j, hj, hmax⟩ := Finset.exists_mem_eq_sup' hR fun i => φ i d
  refine ⟨lin y - ∑ k, c k * (log (a k j) + φ j y), fun t => ?_⟩
  have h2 : ∑ k, c k * (log (a k j) + (φ j y + t * φ j d)) ≤ ∑ k, c k * logSum (a k) R (fun i => φ i (y + t • d)) := by
    refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ (hc k)
    rw [line_arg]; exact logSum_ge (ha k) (fun i => φ i y + t * φ i d) hj
  rw [logSumTerm, endSlope, hmax, map_add, map_smul, smul_eq_mul]
  have h3 : ∑ k, c k * (log (a k j) + (φ j y + t * φ j d)) =
      ∑ k, c k * (log (a k j) + φ j y) + (∑ k, c k) * (t * φ j d) := by
    rw [Finset.sum_mul, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun k _ => by ring
  rw [h3] at h2; linarith

/-- the bend along a direction that is not level -/
lemma logSumTerm_bends [Nonempty κ] (hR : R.Nonempty) (hc : ∀ k, 0 < c k) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) {d : E}
    (hd : d ∉ levelOn φ R) (y : E) (t : ℝ) :
    0 < ∑ k, c k * var (a k) R (fun i => φ i y + t * φ i d) fun i => φ i d :=
  Finset.sum_pos (fun k _ => mul_pos (hc k) (var_pos hR (ha k) _ hd)) Finset.univ_nonempty

lemma logSumTerm_cont (hR : R.Nonempty) (ha : ∀ k, ∀ i ∈ R, 0 < a k i) : Continuous (logSumTerm lin c a φ R) := by
  refine lin.continuous.sub (continuous_finsetSum _ fun k _ => continuous_const.mul ?_)
  refine Continuous.log (continuous_finsetSum _ fun i _ => continuous_const.mul
    (continuous_exp.comp (φ i).continuous)) fun y => ?_
  exact (Finset.sum_pos (fun i hi => by have := ha k i hi; positivity) hR).ne'

/-- **Theorem 1** and **Lemma E** of cox.rst for such a term, if its last slope is never above 0, and is 0 along a level direction. -/
theorem logSum_term [Nonempty κ] (hR : R.Nonempty) (hc : ∀ k, 0 < c k) (ha : ∀ k, ∀ i ∈ R, 0 < a k i)
    (h0 : ∀ d, endSlope lin c φ R hR d ≤ 0) (h1 : ∀ d ∈ levelOn φ R, endSlope lin c φ R hR d = 0) :
    Term (logSumTerm lin c a φ R) (levelOn φ R) {d | endSlope lin c φ R hR d = 0} where
  cont := logSumTerm_cont hR ha
  stays d hd y := by rw [logSumTerm_level hR ha hd, h1 d hd, add_zero]
  bends d hd y := ⟨_, _, fun t => ⟨(logSumTerm_deriv hR ha y d t).1, (logSumTerm_deriv hR ha y d t).2,
    neg_neg_of_pos (logSumTerm_bends hR hc ha hd y t)⟩⟩
  level_never d hd := h1 d hd
  rises d hd y s t hst := by
    have hd : endSlope lin c φ R hR d = 0 := hd
    have h2 := logSumTerm_ge (lin := lin) (φ := φ) hR (fun k => (hc k).le) ha (y + s • d) d (sub_nonneg.mpr hst)
    rw [hd, mul_zero, add_zero] at h2
    have h3 : y + s • d + (t - s) • d = y + t • d := by rw [sub_smul]; abel
    rwa [h3] at h2
  falls d hd y := by
    have h2 : endSlope lin c φ R hR d < 0 := lt_of_le_of_ne (h0 d) hd
    obtain ⟨C, hC⟩ := logSumTerm_le (lin := lin) (φ := φ) hR (fun k => (hc k).le) ha y d
    exact tendsto_atBot_mono hC (tendsto_atBot_add_const_left _ _ (tendsto_id.atTop_mul_const_of_neg h2))
  above := by
    refine ⟨∑ k, c k * R.sup' hR fun i => -log (a k i), fun y => ?_⟩
    obtain ⟨j, hj, hmax⟩ := Finset.exists_mem_eq_sup' hR fun i => φ i y
    have h2 := h0 y
    rw [endSlope, hmax] at h2
    have h3 : ∑ k, c k * (φ j y - R.sup' hR fun i => -log (a k i)) ≤ ∑ k, c k * logSum (a k) R fun i => φ i y := by
      refine Finset.sum_le_sum fun k _ => mul_le_mul_of_nonneg_left ?_ (hc k).le
      have h4 := logSum_ge (ha k) (fun i => φ i y) hj
      have h5 := Finset.le_sup' (fun i => -log (a k i)) hj
      linarith
    simp only [mul_sub, Finset.sum_sub_distrib, ← Finset.sum_mul] at h3
    rw [logSumTerm]; linarith

end terms

end Surpyval.CoxLogSum

#print axioms Surpyval.CoxLogSum.logSum_term
#print axioms Surpyval.CoxLogSum.third_le
