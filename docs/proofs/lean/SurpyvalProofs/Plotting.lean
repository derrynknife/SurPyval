import Mathlib

/-!
# Probability plots: the line, and the offset

Theorems 1 and 2 of `docs/proofs/other_measures.rst`, on `how="MPP"`. The plotted points are `(X i, Y i)`: the age, or its log, and the plotting
position on the scale of the family. The positions can be any numbers that do not fall with the age (`Rises`).

* `line_best`, `line_excess`: with two different ages the least-squares line exists, is the only one, and has a slope above 0; and how far any other line
  is from it. `ray_best`: the line through the origin, for the Exponential and the Rayleigh.
* `offset_best_iff_first`, `offset_best_iff_before`: when some offset has the highest correlation.
* `offset_best_of_bend`: it is enough that the plot against the ages bends down.
-/

open Real Set Filter Topology Finset

namespace Surpyval

variable {ι : Type*}

/-! ## Sums about the mean -/

noncomputable def avg (S : Finset ι) (f : ι → ℝ) : ℝ := (∑ i ∈ S, f i) / #S

/-- The sum of the products about the means. -/
noncomputable def cov (S : Finset ι) (f g : ι → ℝ) : ℝ := ∑ i ∈ S, (f i - avg S f) * (g i - avg S g)

/-- The correlation. -/
noncomputable def corr (S : Finset ι) (f g : ι → ℝ) : ℝ := cov S f g / (√(cov S f f) * √(cov S g g))

section Sums

variable {S : Finset ι} {f g h : ι → ℝ}

lemma sum_avg (hS : S.Nonempty) (f : ι → ℝ) : ∑ i ∈ S, f i = #S * avg S f := by
  have : (0:ℝ) < #S := by exact_mod_cast hS.card_pos
  unfold avg; field_simp

lemma sum_dev (hS : S.Nonempty) (f : ι → ℝ) : ∑ i ∈ S, (f i - avg S f) = 0 := by
  rw [sum_sub_distrib, sum_avg hS, sum_const, nsmul_eq_mul, sub_self]

lemma cov_right (hS : S.Nonempty) (f g : ι → ℝ) : cov S f g = ∑ i ∈ S, (f i - avg S f) * g i := by
  have : ∑ i ∈ S, (f i - avg S f) * g i = cov S f g + (∑ i ∈ S, (f i - avg S f)) * avg S g := by
    unfold cov; rw [sum_mul, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
  rw [this, sum_dev hS]; ring

lemma cov_comm (f g : ι → ℝ) : cov S f g = cov S g f := sum_congr rfl fun i _ => by ring

lemma cov_add (hS : S.Nonempty) (f g h : ι → ℝ) : cov S (fun i => f i + g i) h = cov S f h + cov S g h := by
  rw [cov_comm, cov_comm f, cov_comm g, cov_right hS, cov_right hS, cov_right hS, ← sum_add_distrib]
  exact sum_congr rfl fun i _ => by ring

lemma cov_smul (hS : S.Nonempty) (k : ℝ) (f h : ι → ℝ) : cov S (fun i => k * f i) h = k * cov S f h := by
  rw [cov_comm, cov_comm f, cov_right hS, cov_right hS, mul_sum]
  exact sum_congr rfl fun i _ => by ring

lemma cov_const (hS : S.Nonempty) (c : ℝ) (h : ι → ℝ) : cov S (fun _ => c) h = 0 := by
  rw [cov_comm, cov_right hS, ← sum_mul, sum_dev hS, zero_mul]

lemma cov_self_nonneg (f : ι → ℝ) : 0 ≤ cov S f f := sum_nonneg fun _ _ => mul_self_nonneg _

/-- The sum over all pairs. -/
lemma cov_pairs (hS : S.Nonempty) (f g : ι → ℝ) : ∑ i ∈ S, ∑ j ∈ S, (f i - f j) * (g i - g j) = 2 * #S * cov S f g := by
  have e1 : ∀ i ∈ S, ∑ j ∈ S, (f i - f j) * (g i - g j) =
      #S * ((f i - avg S f) * (g i - avg S g)) + cov S f g := by
    intro i _
    have : ∀ j ∈ S, (f i - f j) * (g i - g j) = (f i - avg S f) * (g i - avg S g) - (f i - avg S f) * (g j - avg S g) -
        (g i - avg S g) * (f j - avg S f) + (f j - avg S f) * (g j - avg S g) := fun j _ => by ring
    rw [sum_congr rfl this, sum_add_distrib, sum_sub_distrib, sum_sub_distrib, sum_const, nsmul_eq_mul, ← mul_sum, ← mul_sum, sum_dev hS,
      sum_dev hS]
    unfold cov; ring
  rw [sum_congr rfl e1, sum_add_distrib, ← mul_sum, sum_const, nsmul_eq_mul]
  unfold cov; ring

/-- The plot rises: no point has a larger `f` and a smaller `g` than another, and some two points differ in both. -/
def Rises (S : Finset ι) (f g : ι → ℝ) : Prop :=
  (∀ i ∈ S, ∀ j ∈ S, f i < f j → g i ≤ g j) ∧ ∃ i ∈ S, ∃ j ∈ S, f i < f j ∧ g i < g j

lemma Rises.nonempty (h : Rises S f g) : S.Nonempty := by obtain ⟨-, i, hi, -⟩ := h; exact ⟨i, hi⟩

/-- **Lemma A.** -/
lemma Rises.cov_pos (h : Rises S f g) : 0 < cov S f g := by
  have hS := h.nonempty
  obtain ⟨h1, i, hi, j, hj, hf, hg⟩ := h
  have term : ∀ i ∈ S, ∀ j ∈ S, 0 ≤ (f i - f j) * (g i - g j) := by
    intro i hi j hj
    rcases lt_trichotomy (f i) (f j) with h | h | h
    · exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [h1 i hi j hj h])
    · rw [h, sub_self, zero_mul]
    · exact mul_nonneg (by linarith) (by linarith [h1 j hj i hi h])
  have pos : 0 < ∑ i ∈ S, ∑ j ∈ S, (f i - f j) * (g i - g j) :=
    sum_pos' (fun i hi => sum_nonneg (term i hi)) ⟨i, hi, sum_pos' (term i hi) ⟨j, hj, mul_pos_of_neg_of_neg (by linarith) (by linarith)⟩⟩
  rw [cov_pairs hS] at pos
  have : (0:ℝ) < #S := by exact_mod_cast hS.card_pos
  exact (mul_pos_iff_of_pos_left (by positivity : (0:ℝ) < 2 * #S)).mp pos

/-- With the names of `f` and `g` changed (`rr="x"`). -/
lemma Rises.symm (h : Rises S f g) : Rises S g f := by
  obtain ⟨h1, i, hi, j, hj, hf, hg⟩ := h
  refine ⟨fun i hi j hj hlt => ?_, i, hi, j, hj, hg, hf⟩
  by_contra hcon
  exact absurd (h1 j hj i hi (not_le.mp hcon)) (not_le.mpr hlt)

/-- On another scale of the age. -/
lemma Rises.scale {f' : ι → ℝ} (h : Rises S f g) (hf : ∀ i ∈ S, ∀ j ∈ S, f i < f j ↔ f' i < f' j) : Rises S f' g := by
  obtain ⟨h1, i, hi, j, hj, hf1, hg⟩ := h
  exact ⟨fun i hi j hj hlt => h1 i hi j hj ((hf i hi j hj).mpr hlt), i, hi, j, hj, (hf i hi j hj).mp hf1, hg⟩

lemma cov_self_pos {i j : ι} (hi : i ∈ S) (hj : j ∈ S) (hne : f i ≠ f j) : 0 < cov S f f := by
  rcases lt_or_gt_of_ne hne with h | h
  · exact Rises.cov_pos ⟨fun _ _ _ _ h => h.le, i, hi, j, hj, h, h⟩
  · exact Rises.cov_pos ⟨fun _ _ _ _ h => h.le, j, hj, i, hi, h, h⟩

lemma Rises.left_pos (h : Rises S f g) : 0 < cov S f f := by obtain ⟨-, i, hi, j, hj, hf, -⟩ := h; exact cov_self_pos hi hj hf.ne
lemma Rises.right_pos (h : Rises S f g) : 0 < cov S g g := h.symm.left_pos

end Sums

/-- **What is plotted rises.** The failures (`F`) have positions that rise strictly from one age of failure to the next, and there are two different
ages of failure. A unit still running, if it is plotted, has the position of the last failure before it: that of a failure not after it, and no failure up to its age has a
higher one. -/
lemma rises_of_plot {S : Finset ι} {x Y : ι → ℝ} {F : ι → Prop} (h1 : ∀ i ∈ S, F i → ∀ j ∈ S, F j → x i < x j → Y i < Y j)
    (h2 : ∃ i ∈ S, F i ∧ ∃ j ∈ S, F j ∧ x i < x j)
    (h3 : ∀ j ∈ S, ¬F j → ∃ i ∈ S, F i ∧ x i ≤ x j ∧ Y j = Y i ∧ ∀ k ∈ S, F k → x k ≤ x j → Y k ≤ Y i) : Rises S x Y := by
  refine ⟨fun i hi j hj hlt => ?_, ?_⟩
  · -- each point has the position of a failure not after it
    obtain ⟨i', hi', fi, xi, yi⟩ : ∃ i' ∈ S, F i' ∧ x i' ≤ x i ∧ Y i = Y i' := by
      by_cases hf : F i
      · exact ⟨i, hi, hf, le_rfl, rfl⟩
      · obtain ⟨i', a, b, c, d, -⟩ := h3 i hi hf; exact ⟨i', a, b, c, d⟩
    by_cases hf : F j
    · rw [yi]; exact (h1 i' hi' fi j hj hf (xi.trans_lt hlt)).le
    · obtain ⟨j', -, -, -, yj, top⟩ := h3 j hj hf
      rw [yi, yj]; exact top i' hi' fi (xi.trans hlt.le)
  · obtain ⟨i, hi, fi, j, hj, fj, hlt⟩ := h2
    exact ⟨i, hi, j, hj, hlt, h1 i hi fi j hj fj hlt⟩

/-! ## The line -/

/-- The sum of the squares that the line `Y = s X + c` leaves. -/
noncomputable def lineLoss (S : Finset ι) (X Y : ι → ℝ) (s c : ℝ) : ℝ := ∑ i ∈ S, (Y i - s * X i - c) ^ 2

/-- The slope of the least-squares line. -/
noncomputable def lineSlopeLS (S : Finset ι) (X Y : ι → ℝ) : ℝ := cov S X Y / cov S X X
/-- And its height at 0. -/
noncomputable def lineStartLS (S : Finset ι) (X Y : ι → ℝ) : ℝ := avg S Y - lineSlopeLS S X Y * avg S X

section Line

variable {S : Finset ι} {X Y : ι → ℝ}

/-- **How far a line is from the best one** (Theorem 1), from what it leaves, `e`. -/
theorem line_excess (hS : S.Nonempty) (hX : 0 < cov S X X) (s c : ℝ) : lineLoss S X Y s c - lineLoss S X Y (lineSlopeLS S X Y) (lineStartLS S X Y) =
    #S * avg S (fun i => Y i - s * X i - c) ^ 2 + (∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c)) ^ 2 / ∑ i ∈ S, (X i - avg S X) ^ 2 := by
  have hn : (0:ℝ) < #S := by exact_mod_cast hS.card_pos
  have v : ∑ i ∈ S, (X i - avg S X) ^ 2 = cov S X X := sum_congr rfl fun i _ => by ring
  -- any line, by its distance from the means
  have loss : ∀ s c, lineLoss S X Y s c = cov S Y Y - 2 * s * cov S X Y + s ^ 2 * cov S X X + #S * (avg S Y - s * avg S X - c) ^ 2 := by
    intro s c
    have : ∀ i ∈ S, (Y i - s * X i - c) ^ 2 = (Y i - avg S Y) * (Y i - avg S Y) - 2 * s * ((X i - avg S X) * (Y i - avg S Y)) +
        s ^ 2 * ((X i - avg S X) * (X i - avg S X)) + 2 * (avg S Y - s * avg S X - c) * (Y i - avg S Y) -
        2 * (avg S Y - s * avg S X - c) * s * (X i - avg S X) + (avg S Y - s * avg S X - c) ^ 2 := fun i _ => by ring
    unfold lineLoss
    rw [sum_congr rfl this, sum_add_distrib, sum_sub_distrib, sum_add_distrib, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, ← mul_sum, ← mul_sum,
      sum_dev hS, sum_dev hS, sum_const, nsmul_eq_mul]
    unfold cov; ring
  have e1 : avg S (fun i => Y i - s * X i - c) = avg S Y - s * avg S X - c := by
    unfold avg; rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, sum_const, nsmul_eq_mul]; field_simp
  have e2 : ∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c) = cov S X Y - s * cov S X X := by
    rw [cov_right hS, cov_right hS, mul_sum, ← sum_sub_distrib]
    have : ∀ i ∈ S, (X i - avg S X) * (Y i - s * X i - c) = (X i - avg S X) * Y i - s * ((X i - avg S X) * X i) - c * (X i - avg S X) := fun i _ => by ring
    rw [sum_congr rfl this, sum_sub_distrib, ← mul_sum, sum_dev hS]; ring
  rw [loss, loss, e1, e2, v]
  unfold lineStartLS lineSlopeLS
  field_simp; ring

/-- **The line of a probability plot** (Theorem 1). If the plot rises, one line leaves the least; no other line leaves as little, and none has slopes of 0 in `s` and in `c`; and the best
line rises, so that it is a member of the family. -/
theorem line_best (h : Rises S X Y) :
    0 < lineSlopeLS S X Y ∧ (∀ s c, lineLoss S X Y (lineSlopeLS S X Y) (lineStartLS S X Y) ≤ lineLoss S X Y s c) ∧
      (∀ s c, lineLoss S X Y s c ≤ lineLoss S X Y (lineSlopeLS S X Y) (lineStartLS S X Y) → s = lineSlopeLS S X Y ∧ c = lineStartLS S X Y) ∧
      ∀ s c, HasDerivAt (fun s => lineLoss S X Y s c) 0 s → HasDerivAt (fun c => lineLoss S X Y s c) 0 c →
        s = lineSlopeLS S X Y ∧ c = lineStartLS S X Y := by
  have hS := h.nonempty
  have hX := h.left_pos
  have hn : (0:ℝ) < #S := by exact_mod_cast hS.card_pos
  have v : ∑ i ∈ S, (X i - avg S X) ^ 2 = cov S X X := sum_congr rfl fun i _ => by ring
  have ex := fun s c => line_excess (Y := Y) hS hX s c
  have e2 : ∀ s c, ∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c) = cov S X Y - s * cov S X X := fun s c => by
    rw [cov_right hS, cov_right hS, mul_sum, ← sum_sub_distrib]
    have : ∀ i ∈ S, (X i - avg S X) * (Y i - s * X i - c) = (X i - avg S X) * Y i - s * ((X i - avg S X) * X i) - c * (X i - avg S X) := fun i _ => by ring
    rw [sum_congr rfl this, sum_sub_distrib, ← mul_sum, sum_dev hS]; ring
  -- a line with neither part is the best one
  have only : ∀ s c, avg S (fun i => Y i - s * X i - c) = 0 → ∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c) = 0 →
      s = lineSlopeLS S X Y ∧ c = lineStartLS S X Y := by
    intro s c k1 k2
    rw [e2] at k2
    have hs : s = lineSlopeLS S X Y := by unfold lineSlopeLS; rw [eq_div_iff hX.ne']; linarith
    have e1 : avg S (fun i => Y i - s * X i - c) = avg S Y - s * avg S X - c := by
      unfold avg; rw [sum_sub_distrib, sum_sub_distrib, ← mul_sum, sum_const, nsmul_eq_mul]; field_simp
    rw [e1] at k1
    exact ⟨hs, by unfold lineStartLS; rw [← hs]; linarith⟩
  refine ⟨div_pos h.cov_pos hX, fun s c => ?_, fun s c hle => ?_, fun s c ds dc => ?_⟩
  · have := ex s c
    rw [v] at this
    have : 0 ≤ (#S : ℝ) * avg S (fun i => Y i - s * X i - c) ^ 2 + (∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c)) ^ 2 / cov S X X := by positivity
    linarith
  · have k := ex s c
    rw [v] at k
    have p1 : 0 ≤ (#S : ℝ) * avg S (fun i => Y i - s * X i - c) ^ 2 := by positivity
    have p2 : 0 ≤ (∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c)) ^ 2 / cov S X X := by positivity
    refine only s c ?_ ?_
    · have : (#S : ℝ) * avg S (fun i => Y i - s * X i - c) ^ 2 = 0 := by linarith
      simpa [hn.ne'] using this
    · have : (∑ i ∈ S, (X i - avg S X) * (Y i - s * X i - c)) ^ 2 / cov S X X = 0 := by linarith
      simpa [hX.ne'] using this
  · have d1 : HasDerivAt (fun s => lineLoss S X Y s c) (∑ i ∈ S, -(2 * (X i * (Y i - s * X i - c)))) s := by
      unfold lineLoss
      refine HasDerivAt.fun_sum fun i _ => ?_
      exact (((((hasDerivAt_id s).mul_const (X i)).const_sub (Y i)).sub_const c).pow 2).congr_deriv (by simp only [id]; ring)
    have d2 : HasDerivAt (fun c => lineLoss S X Y s c) (∑ i ∈ S, -(2 * (Y i - s * X i - c))) c := by
      unfold lineLoss
      refine HasDerivAt.fun_sum fun i _ => ?_
      exact (((hasDerivAt_id c).const_sub (Y i - s * X i)).pow 2).congr_deriv (by simp only [id]; ring)
    have k1 := ds.unique d1
    have k2 := dc.unique d2
    rw [sum_neg_distrib, ← mul_sum] at k1 k2
    have k2' : ∑ i ∈ S, (Y i - s * X i - c) = 0 := by linarith
    refine only s c (by unfold avg; rw [k2', zero_div]) ?_
    have : ∀ i ∈ S, (X i - avg S X) * (Y i - s * X i - c) = X i * (Y i - s * X i - c) - avg S X * (Y i - s * X i - c) := fun i _ => by ring
    rw [sum_congr rfl this, sum_sub_distrib, ← mul_sum, k2']; linarith

/-- With all failures at one age every line through one point of the plot is as good: no single member is the best. -/
theorem line_one_age {x0 : ℝ} (h : ∀ i ∈ S, X i = x0) (s c t : ℝ) : lineLoss S X Y (s + t) (c - t * x0) = lineLoss S X Y s c :=
  sum_congr rfl fun i hi => by rw [h i hi]; ring

/-- With units still running plotted beside them all positions are the same, and for each line that rises another that rises leaves less. -/
theorem line_one_position {y0 : ℝ} (hY : ∀ i ∈ S, Y i = y0) {i j : ι} (hi : i ∈ S) (hj : j ∈ S) (hne : X i ≠ X j) {s : ℝ} (hs : 0 < s) (c : ℝ) :
    ∃ s' c', 0 < s' ∧ lineLoss S X Y s' c' < lineLoss S X Y s c := by
  refine ⟨s / 2, (c + y0) / 2, half_pos hs, ?_⟩
  have e : lineLoss S X Y (s / 2) ((c + y0) / 2) = lineLoss S X Y s c / 4 := by
    unfold lineLoss; rw [sum_div]
    exact sum_congr rfl fun i hi => by rw [hY i hi]; ring
  have pos : 0 < lineLoss S X Y s c := by
    by_cases h0 : Y i - s * X i - c = 0
    · refine sum_pos' (fun i _ => sq_nonneg _) ⟨j, hj, ?_⟩
      have : Y j - s * X j - c ≠ 0 := fun h1 => hne (by
        rw [hY i hi] at h0; rw [hY j hj] at h1
        exact mul_left_cancel₀ hs.ne' (by linarith))
      positivity
    · exact sum_pos' (fun i _ => sq_nonneg _) ⟨i, hi, by positivity⟩
  rw [e]; linarith

/-- **The line through the origin** (the Exponential and the Rayleigh). All ages are above 0, no position is below 0, and some position is above 0. One slope leaves the least, it is above 0, and any other
leaves `(∑ X e) ^ 2 / ∑ X ^ 2` more. -/
theorem ray_best (hX : ∀ i ∈ S, 0 < X i) (hY : ∀ i ∈ S, 0 ≤ Y i) (h0 : ∃ i ∈ S, 0 < Y i) :
    0 < (∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2 ∧
      (∀ s, lineLoss S X Y s 0 - lineLoss S X Y ((∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2) 0 =
        (∑ i ∈ S, X i * (Y i - s * X i)) ^ 2 / ∑ i ∈ S, X i ^ 2) ∧
      ∀ s, lineLoss S X Y s 0 ≤ lineLoss S X Y ((∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2) 0 → s = (∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2 := by
  obtain ⟨i, hi, hyi⟩ := h0
  have pX : 0 < ∑ i ∈ S, X i ^ 2 := sum_pos' (fun i _ => sq_nonneg _) ⟨i, hi, pow_pos (hX i hi) 2⟩
  have pY : 0 < ∑ i ∈ S, X i * Y i := sum_pos' (fun i hi => mul_nonneg (hX i hi).le (hY i hi)) ⟨i, hi, mul_pos (hX i hi) hyi⟩
  have loss : ∀ s, lineLoss S X Y s 0 = ∑ i ∈ S, Y i ^ 2 - 2 * s * ∑ i ∈ S, X i * Y i + s ^ 2 * ∑ i ∈ S, X i ^ 2 := fun s => by
    unfold lineLoss
    rw [mul_sum, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by ring
  have e : ∀ s, ∑ i ∈ S, X i * (Y i - s * X i) = ∑ i ∈ S, X i * Y i - s * ∑ i ∈ S, X i ^ 2 := fun s => by
    rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring
  have ex : ∀ s, lineLoss S X Y s 0 - lineLoss S X Y ((∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2) 0 =
      (∑ i ∈ S, X i * (Y i - s * X i)) ^ 2 / ∑ i ∈ S, X i ^ 2 := fun s => by
    rw [loss, loss, e]; field_simp; ring
  refine ⟨div_pos pY pX, ex, fun s hle => ?_⟩
  have k := ex s
  have p : 0 ≤ (∑ i ∈ S, X i * (Y i - s * X i)) ^ 2 / ∑ i ∈ S, X i ^ 2 := by positivity
  have : (∑ i ∈ S, X i * (Y i - s * X i)) ^ 2 / ∑ i ∈ S, X i ^ 2 = 0 := by linarith
  have k2 : ∑ i ∈ S, X i * (Y i - s * X i) = 0 := by simpa [pX.ne'] using this
  rw [e] at k2
  rw [eq_div_iff pX.ne']; linarith

end Line

/-! ## The correlation -/

section Correlation

variable {S : Finset ι} {f g : ι → ℝ}

/-- A shift and a stretch do not change it. -/
lemma corr_shift (hS : S.Nonempty) {k : ℝ} (hk : 0 < k) (c : ℝ) (f g : ι → ℝ) : corr S (fun i => c + k * f i) g = corr S f g := by
  have e1 : ∀ h, cov S (fun i => c + k * f i) h = k * cov S f h := fun h => by
    rw [cov_add hS (fun _ => c) (fun i => k * f i), cov_const hS, cov_smul hS, zero_add]
  have e2 : cov S (fun i => c + k * f i) (fun i => c + k * f i) = k ^ 2 * cov S f f := by
    rw [e1, cov_comm, e1]; ring
  unfold corr
  rw [e1, e2, sqrt_mul (sq_nonneg k), sqrt_sq hk.le, mul_assoc, mul_div_mul_left _ _ hk.ne']

lemma corr_congr {f' : ι → ℝ} (h : ∀ i ∈ S, f i = f' i) : corr S f g = corr S f' g := by
  have e0 : avg S f = avg S f' := by unfold avg; rw [sum_congr rfl h]
  have e1 : cov S f g = cov S f' g := by unfold cov; rw [e0]; exact sum_congr rfl fun i hi => by rw [h i hi]
  have e2 : cov S f f = cov S f' f' := by unfold cov; rw [e0]; exact sum_congr rfl fun i hi => by rw [h i hi]
  unfold corr; rw [e1, e2]

lemma tendsto_avg {α : Type*} {l : Filter α} {F : α → ι → ℝ} (h : ∀ i ∈ S, Tendsto (fun a => F a i) l (𝓝 (f i))) :
    Tendsto (fun a => avg S (F a)) l (𝓝 (avg S f)) := (tendsto_finsetSum S h).div_const _

lemma tendsto_cov {α : Type*} {l : Filter α} {F G : α → ι → ℝ} (h : ∀ i ∈ S, Tendsto (fun a => F a i) l (𝓝 (f i)))
    (h' : ∀ i ∈ S, Tendsto (fun a => G a i) l (𝓝 (g i))) : Tendsto (fun a => cov S (F a) (G a)) l (𝓝 (cov S f g)) :=
  tendsto_finsetSum S fun i hi => ((h i hi).sub (tendsto_avg h)).mul ((h' i hi).sub (tendsto_avg h'))

lemma tendsto_corr {α : Type*} {l : Filter α} {F : α → ι → ℝ} (h : ∀ i ∈ S, Tendsto (fun a => F a i) l (𝓝 (f i))) (hf : 0 < cov S f f)
    (hg : 0 < cov S g g) : Tendsto (fun a => corr S (F a) g) l (𝓝 (corr S f g)) := by
  have hg' : ∀ i ∈ S, Tendsto (fun _ : α => g i) l (𝓝 (g i)) := fun i _ => tendsto_const_nhds
  refine (tendsto_cov (G := fun _ => g) h hg').div (((tendsto_cov h h).sqrt).mul tendsto_const_nhds) ?_
  have := sqrt_pos.mpr hf
  have := sqrt_pos.mpr hg
  positivity

/-- What is left of `f` when its parts along a constant and along `u` are taken away. -/
noncomputable def left (S : Finset ι) (u f : ι → ℝ) (i : ι) : ℝ := f i - avg S f - cov S u f / cov S u u * (u i - avg S u)

/-- **A part at right angles that goes with `g`** makes the correlation higher than that of `u` alone, if it is not too large. -/
lemma corr_gt {u : ι → ℝ} (hS : S.Nonempty) (hu : 0 < cov S u u) (hg : 0 < cov S g g) (hug : 0 < cov S u g) (hk : 0 < cov S u f)
    (hq : 0 < cov S (left S u f) g)
    (hsmall : cov S u g * cov S (left S u f) (left S u f) ≤ 2 * cov S u f * cov S (left S u f) g) :
    corr S u g < corr S f g := by
  set V := cov S u u
  set k := cov S u f / V with hkdef
  have hk0 : 0 < k := div_pos hk hu
  set z := left S u f with hz
  have fz : ∀ i, f i = (avg S f - k * avg S u) + (k * u i + z i) := fun i => by rw [hz]; unfold left; rw [← hkdef]; ring
  have e1 : ∀ h, cov S f h = k * cov S u h + cov S z h := fun h => by
    have : f = fun i => (avg S f - k * avg S u) + (k * u i + z i) := funext fz
    rw [this, cov_add hS (fun _ => avg S f - k * avg S u) (fun i => k * u i + z i), cov_const hS, cov_add hS (fun i => k * u i), cov_smul hS, zero_add]
  have zu : cov S z u = 0 := by
    have := e1 u
    rw [cov_comm f u] at this
    have h2 : k * V = cov S u f := by rw [hkdef]; field_simp
    linarith
  have ff : cov S f f = k ^ 2 * V + cov S z z := by
    rw [e1 f, cov_comm u f, e1 u, cov_comm z f, e1 z, cov_comm u z, zu]; ring
  have fg : cov S f g = k * cov S u g + cov S z g := e1 g
  set P := cov S u g
  set Q := cov S z g
  set W := cov S z z with hW
  have hW0 : 0 ≤ W := cov_self_nonneg _
  have hF : 0 < cov S f f := by rw [ff]; positivity
  have key : P ^ 2 * cov S f f < (cov S f g) ^ 2 * V := by
    rw [ff, fg]
    have h2 : cov S u f = k * V := by rw [hkdef]; field_simp
    rw [h2] at hsmall
    have h4 := mul_le_mul_of_nonneg_left hsmall hug.le
    have h5 : 0 < Q ^ 2 * V := by positivity
    nlinarith
  have s1 := sqrt_pos.mpr hu
  have s2 := sqrt_pos.mpr hF
  have s3 := sqrt_pos.mpr hg
  have hN : 0 < cov S f g := by rw [fg]; positivity
  have key2 : P * √(cov S f f) < cov S f g * √V := by
    refine lt_of_pow_lt_pow_left₀ 2 (by positivity) ?_
    rw [mul_pow, mul_pow, sq_sqrt hF.le, sq_sqrt hu.le]; exact key
  show P / (√V * √(cov S g g)) < cov S f g / (√(cov S f f) * √(cov S g g))
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  nlinarith

end Correlation

/-! ## The offset -/

/-- The correlation of the plot at the offset `gam`: of the log of the age from there on with the positions. -/
noncomputable def offsetCorr (S : Finset ι) (x Y : ι → ℝ) (gam : ℝ) : ℝ := corr S (fun i => log (x i - gam)) Y

/-- `gam` is a best offset among those below `E`, the earliest age by which some unit is known to have failed. -/
def IsBestOffset (S : Finset ι) (x Y : ι → ℝ) (E gam : ℝ) : Prop :=
  gam < E ∧ ∀ gam' < E, offsetCorr S x Y gam' ≤ offsetCorr S x Y gam

/-- A continuous function on the numbers below `E`, with a limit at either end: it has a highest value if and only if it is somewhere at least as high as
both limits. -/
lemma highest_between_iff {r : ℝ → ℝ} {E l0 l1 : ℝ} (hc : ContinuousOn r (Iio E)) (h0 : Tendsto r atBot (𝓝 l0)) (h1 : Tendsto r (𝓝[<] E) (𝓝 l1)) :
    (∃ g < E, ∀ g' < E, r g' ≤ r g) ↔ ∃ g < E, max l0 l1 ≤ r g := by
  constructor
  · rintro ⟨g, hg, hmax⟩
    refine ⟨g, hg, max_le (le_of_tendsto h0 ?_) (le_of_tendsto h1 ?_)⟩
    · filter_upwards [eventually_lt_atBot E] with y hy using hmax y hy
    · filter_upwards [self_mem_nhdsWithin] with y hy using hmax y hy
  · rintro ⟨g, hg, hge⟩
    by_cases hall : ∀ g' < E, r g' ≤ r g
    · exact ⟨g, hg, hall⟩
    push Not at hall
    obtain ⟨g1, hg1, hlt⟩ := hall
    -- outside a closed stretch the values are below that at `g1`
    obtain ⟨a, ha⟩ := (h0.eventually (gt_mem_nhds ((le_max_left _ _).trans_lt (hge.trans_lt hlt)))).exists_forall_of_atBot
    obtain ⟨c, hc1, hc2⟩ := mem_nhdsLT_iff_exists_Ioo_subset.mp (h1.eventually (gt_mem_nhds ((le_max_right _ _).trans_lt (hge.trans_lt hlt))))
    have hc1 : c < E := hc1
    have i1 : a < g1 := by
      by_contra hcon; exact lt_irrefl _ (ha g1 (not_lt.mp hcon))
    have i2 : g1 ≤ c := by
      by_contra hcon
      have k : r g1 < r g1 := hc2 (show g1 ∈ Set.Ioo c E from ⟨not_le.mp hcon, hg1⟩)
      exact lt_irrefl _ k
    obtain ⟨m, hm, hmax⟩ := isCompact_Icc.exists_isMaxOn (nonempty_Icc.mpr (i1.le.trans i2)) (hc.mono fun y hy => lt_of_le_of_lt hy.2 hc1 : ContinuousOn r (Icc a c))
    have top := isMaxOn_iff.mp hmax
    refine ⟨m, lt_of_le_of_lt hm.2 hc1, fun y hy => ?_⟩
    have t1 := top g1 ⟨i1.le, i2⟩
    by_cases k1 : a ≤ y
    · by_cases k2 : y ≤ c
      · exact top y ⟨k1, k2⟩
      · exact (le_of_lt (hc2 (show y ∈ Set.Ioo c E from ⟨not_le.mp k2, hy⟩))).trans t1
    · exact (ha y (not_le.mp k1).le).le.trans t1

section Offset

variable {S : Finset ι} {x Y : ι → ℝ} {E : ℝ}

/-- On the log of the age from the offset on, the plot rises as well. -/
lemma rises_log (h : Rises S x Y) {gam : ℝ} (hg : ∀ i ∈ S, gam < x i) : Rises S (fun i => log (x i - gam)) Y :=
  h.scale fun i hi j hj => by
    rw [log_lt_log_iff (sub_pos.mpr (hg i hi)) (sub_pos.mpr (hg j hj))]
    exact ⟨fun h => by linarith, fun h => by linarith⟩

/-- Whatever the offset, the best line has a slope above 0. -/
theorem offset_line_rises (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) {gam : ℝ} (hg : gam < E) :
    0 < lineSlopeLS S (fun i => log (x i - gam)) Y := (line_best (rises_log h fun i hi => hg.trans_le (hE i hi))).1

lemma continuousOn_offsetCorr (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) : ContinuousOn (offsetCorr S x Y) (Iio E) := by
  intro g hg
  have hg : g < E := hg
  refine ContinuousAt.continuousWithinAt (tendsto_corr (fun i hi => ?_) (rises_log h fun i hi => hg.trans_le (hE i hi)).left_pos h.right_pos)
  have : 0 < x i - g := by linarith [hE i hi]
  exact ((continuousAt_const.sub continuousAt_id).log this.ne')

/-- Far below the ages the log is as good as the age itself: `t log (1 + x / t)` tends to `x`. -/
lemma offset_far (hS : S.Nonempty) (x Y : ι → ℝ) : ∀ᶠ t in atTop, offsetCorr S x Y (-t) = corr S (fun i => t * log (1 + x i / t)) Y ∧ ∀ i ∈ S, 0 < 1 + x i / t := by
  have pos : ∀ᶠ t in atTop, ∀ i ∈ S, 0 < t + x i := by
    rw [Filter.eventually_all_finset]
    intro i _
    filter_upwards [eventually_gt_atTop (-x i)] with t ht; linarith
  filter_upwards [pos, eventually_gt_atTop 0] with t h1 ht
  have h2 : ∀ i ∈ S, 0 < 1 + x i / t := fun i hi => by
    have : 1 + x i / t = (t + x i) / t := by field_simp
    rw [this]; exact div_pos (h1 i hi) ht
  refine ⟨?_, h2⟩
  rw [← corr_shift hS (inv_pos.mpr ht) (log t) (fun i => t * log (1 + x i / t)) Y]
  refine corr_congr fun i hi => ?_
  rw [← mul_assoc, inv_mul_cancel₀ ht.ne', one_mul, ← log_mul ht.ne' (h2 i hi).ne']
  congr 1; field_simp; ring

lemma tendsto_offset_far (h : Rises S x Y) : Tendsto (offsetCorr S x Y) atBot (𝓝 (corr S x Y)) := by
  have k : Tendsto (fun t => corr S (fun i => t * log (1 + x i / t)) Y) atTop (𝓝 (corr S x Y)) :=
    tendsto_corr (fun i _ => tendsto_mul_log_one_add_div_atTop (x i)) h.left_pos h.right_pos
  have k2 : Tendsto (fun t => offsetCorr S x Y (-t)) atTop (𝓝 (corr S x Y)) :=
    k.congr' ((offset_far h.nonempty x Y).mono fun t ht => ht.1.symm)
  refine (k2.comp tendsto_neg_atBot_atTop).congr fun t => ?_
  simp

/-- **When a unit is known to have failed before the first plotted age** (Theorem 2, 2). `E` is below every plotted age. There is a best offset if and only if some offset has a correlation at least as high as
that with the ages themselves, and as that at the offset `E`. -/
theorem offset_best_iff_before (h : Rises S x Y) (hE : ∀ i ∈ S, E < x i) :
    (∃ gam, IsBestOffset S x Y E gam) ↔ ∃ gam < E, max (corr S x Y) (offsetCorr S x Y E) ≤ offsetCorr S x Y gam := by
  refine highest_between_iff (continuousOn_offsetCorr h fun i hi => (hE i hi).le) (tendsto_offset_far h) ?_
  refine Tendsto.mono_left (tendsto_corr (fun i hi => ?_) (rises_log h hE).left_pos h.right_pos) nhdsWithin_le_nhds
  exact ((continuousAt_const.sub continuousAt_id).log (sub_pos.mpr (hE i hi)).ne')

/-! ### At the first age -/

/-- 0 at the first age, and 1 after it. -/
noncomputable def laterThan (E : ℝ) (x : ι → ℝ) (i : ι) : ℝ := by classical exact if x i = E then 0 else 1

/-- The plot at the first age: the limit there is that of the first age against all later ones, and nearer to it the correlation is higher. -/
lemma offset_first (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (h1 : ∃ i ∈ S, x i = E)
    (h3 : ∃ i ∈ S, ∃ j ∈ S, E < x i ∧ x i < x j ∧ Y i < Y j) :
    Tendsto (offsetCorr S x Y) (𝓝[<] E) (𝓝 (corr S (laterThan E x) Y)) ∧ ∃ gam < E, corr S (laterThan E x) Y < offsetCorr S x Y gam := by
  classical
  have hS := h.nonempty
  set J := laterThan E x with hJ
  have J0 : ∀ i, x i = E → J i = 0 := fun i hi => by rw [hJ]; unfold laterThan; exact ite_eq_left hi
  have J1 : ∀ i, x i ≠ E → J i = 1 := fun i hi => by rw [hJ]; unfold laterThan; exact ite_eq_right hi
  obtain ⟨i0, hi0, e0⟩ := h1
  obtain ⟨i, hi, j, hj, hiE, hij, hY⟩ := h3
  -- the later ages, and the plot of them
  set B := S.filter fun i => x i ≠ E with hB
  have mB : ∀ i, i ∈ B ↔ i ∈ S ∧ x i ≠ E := fun i => mem_filter
  have iB : i ∈ B := (mB i).mpr ⟨hi, hiE.ne'⟩
  have jB : j ∈ B := (mB j).mpr ⟨hj, (hiE.trans hij).ne'⟩
  have hBne : B.Nonempty := ⟨i, iB⟩
  have riseJ : Rises S J Y := by
    refine ⟨fun a ha b hb hlt => ?_, i0, hi0, j, hj, ?_, ?_⟩
    · have ha' : x a = E := by
        by_contra hne
        rw [J1 a hne] at hlt
        by_cases hb' : x b = E
        · rw [J0 b hb'] at hlt; linarith
        · rw [J1 b hb'] at hlt; linarith
      have hb' : x b ≠ E := fun hb' => by rw [J0 a ha', J0 b hb'] at hlt; linarith
      exact h.1 a ha b hb (by rw [ha']; exact lt_of_le_of_ne (hE b hb) (Ne.symm hb'))
    · rw [J0 i0 e0, J1 j (hiE.trans hij).ne']; exact one_pos
    · exact (h.1 i0 hi0 i hi (by rw [e0]; exact hiE)).trans_lt hY
  have riseB : ∀ gam, gam ≤ E → Rises B (fun i => log (x i - gam)) Y := fun gam hg => by
    have pos : ∀ i ∈ B, 0 < x i - gam := fun i hi => by
      have := (mB i).mp hi
      have := lt_of_le_of_ne (hE i this.1) (Ne.symm this.2); linarith
    refine Rises.scale (f := x) ⟨fun a ha b hb hlt => h.1 a ((mB a).mp ha).1 b ((mB b).mp hb).1 hlt, i, iB, j, jB, hij, hY⟩ fun a ha b hb => ?_
    rw [log_lt_log_iff (pos a ha) (pos b hb)]
    exact ⟨fun h => by linarith, fun h => by linarith⟩
  -- the plot in two parts: `m` and `w` are the mean and the deviations at the later ages
  set X : ℝ → ι → ℝ := fun gam i => log (x i - gam) with hX
  set m : ℝ → ℝ := fun gam => avg B (X gam) with hm
  set K : ℝ → ℝ := fun gam => m gam - log (E - gam) with hK
  set w : ℝ → ι → ℝ := fun gam i => J i * (X gam i - m gam) with hw
  have parts : ∀ gam, ∀ i ∈ S, X gam i = log (E - gam) + (K gam * J i + w gam i) := fun gam i _ => by
    by_cases hxi : x i = E
    · simp only [hw, hX, J0 i hxi, hxi]; ring
    · simp only [hw, hK, J1 i hxi]; ring
  have split : ∀ F : ι → ℝ, ∑ i ∈ S, J i * F i = ∑ i ∈ B, F i := fun F => by
    rw [hB, sum_filter]
    refine sum_congr rfl fun i _ => ?_
    by_cases hxi : x i = E
    · rw [J0 i hxi, zero_mul, ite_eq_right (not_not.mpr hxi)]
    · rw [J1 i hxi, one_mul, ite_eq_left hxi]
  have w0 : ∀ gam, avg S (w gam) = 0 := fun gam => by
    unfold avg; rw [show ∑ i ∈ S, w gam i = 0 from (split _).trans (sum_dev hBne _), zero_div]
  have wJ : ∀ gam, cov S (w gam) J = 0 := fun gam => by
    rw [cov_right hS]; simp only [w0, sub_zero]
    have : ∀ i ∈ S, w gam i * J i = J i * (X gam i - m gam) := fun i _ => by
      by_cases hxi : x i = E
      · rw [J0 i hxi]; ring
      · simp only [hw, J1 i hxi]; ring
    rw [sum_congr rfl this, split]; exact sum_dev hBne _
  have wY : ∀ gam, cov S (w gam) Y = cov B (X gam) Y := fun gam => by
    rw [cov_right hS, cov_right hBne]; simp only [w0, sub_zero]
    rw [← split]; exact sum_congr rfl fun i _ => by simp only [hw]; ring
  have ww : ∀ gam, cov S (w gam) (w gam) = cov B (X gam) (X gam) := fun gam => by
    unfold cov; simp only [w0, sub_zero]
    rw [← split]
    refine sum_congr rfl fun i _ => ?_
    by_cases hxi : x i = E
    · simp only [hw, J0 i hxi]; ring
    · simp only [hw, J1 i hxi]; ring
  have hV := riseJ.left_pos
  -- at `J`
  have eq : ∀ gam, offsetCorr S x Y gam = corr S (fun i => K gam * J i + w gam i) Y := fun gam => by
    rw [← corr_shift hS one_pos (log (E - gam)) (fun i => K gam * J i + w gam i) Y]
    refine corr_congr fun i hi => ?_
    have := parts gam i hi
    simp only [hX] at this
    rw [this]; ring
  have near : Tendsto (fun gam => E - gam) (𝓝[<] E) (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ?_⟩
    · have : Continuous fun gam : ℝ => E - gam := by fun_prop
      have := this.tendsto E
      rw [sub_self] at this
      exact this.mono_left nhdsWithin_le_nhds
    · filter_upwards [self_mem_nhdsWithin] with g hg using sub_pos.mpr (show g < E from hg)
  have limX : ∀ i ∈ B, Tendsto (fun gam => X gam i) (𝓝[<] E) (𝓝 (X E i)) := fun i hi => by
    have := (mB i).mp hi
    have pos : 0 < x i - E := sub_pos.mpr (lt_of_le_of_ne (hE i this.1) (Ne.symm this.2))
    exact ((continuousAt_const.sub continuousAt_id).log pos.ne').tendsto.mono_left nhdsWithin_le_nhds
  have limm : Tendsto m (𝓝[<] E) (𝓝 (m E)) := tendsto_avg limX
  have limK : Tendsto K (𝓝[<] E) atTop := by
    have := tendsto_log_nhdsGT_zero.comp near
    have k := limm.add_atTop (tendsto_neg_atBot_atTop.comp this)
    exact k.congr fun gam => by simp only [Function.comp, hK]; ring
  have limQ : Tendsto (fun gam => cov S (w gam) Y) (𝓝[<] E) (𝓝 (cov B (X E) Y)) := by
    simp only [wY]; exact tendsto_cov (G := fun _ => Y) limX fun i _ => tendsto_const_nhds
  have limW : Tendsto (fun gam => cov S (w gam) (w gam)) (𝓝[<] E) (𝓝 (cov B (X E) (X E))) := by
    simp only [ww]; exact tendsto_cov limX limX
  have Q0 := (riseB E le_rfl).cov_pos
  constructor
  · -- divided by `K` the deviations go to 0
    have lim : ∀ i ∈ S, Tendsto (fun gam => J i + (K gam)⁻¹ * w gam i) (𝓝[<] E) (𝓝 (J i)) := fun i hi => by
      have k1 : Tendsto (fun gam => w gam i) (𝓝[<] E) (𝓝 (J i * (X E i - m E))) := by
        by_cases hxi : x i = E
        · simp only [hw, J0 i hxi, zero_mul]; exact tendsto_const_nhds
        · exact ((limX i ((mB i).mpr ⟨hi, hxi⟩)).sub limm).const_mul _
      have k2 := (tendsto_inv_atTop_zero.comp limK).mul k1
      rw [zero_mul] at k2
      simpa using k2.const_add (J i)
    refine (tendsto_corr lim hV h.right_pos).congr' ?_
    filter_upwards [limK.eventually_gt_atTop 0] with gam hK0
    rw [eq, ← corr_shift hS hK0 0 (fun i => J i + (K gam)⁻¹ * w gam i) Y]
    refine corr_congr fun i _ => ?_
    have := hK0.ne'
    field_simp; ring
  · have P0 := riseJ.cov_pos
    -- far enough up the deviations are small beside `K`
    have big : ∀ᶠ gam in 𝓝[<] E, cov S J Y * cov S (w gam) (w gam) ≤ 2 * (K gam * cov S J J) * cov S (w gam) Y := by
      have k1 : Tendsto (fun gam => K gam * (2 * cov S J J * cov S (w gam) Y)) (𝓝[<] E) atTop :=
        limK.atTop_mul_pos (show 0 < 2 * cov S J J * cov B (X E) Y by positivity) (limQ.const_mul _)
      have k2 := limW.const_mul (cov S J Y)
      filter_upwards [k1.eventually_gt_atTop (cov S J Y * cov B (X E) (X E) + 1), k2.eventually (gt_mem_nhds (lt_add_one _))] with gam a1 a2
      linarith
    obtain ⟨gam, ⟨⟨hbig, hK0⟩, hg⟩⟩ := ((big.and (limK.eventually_gt_atTop 0)).and self_mem_nhdsWithin).exists
    have hg : gam < E := hg
    refine ⟨gam, hg, ?_⟩
    rw [eq]
    have cJ : cov S J (fun i => K gam * J i + w gam i) = K gam * cov S J J := by
      rw [cov_comm, cov_add hS (fun i => K gam * J i), cov_smul hS, wJ]; ring
    have lft : ∀ i ∈ S, left S J (fun i => K gam * J i + w gam i) i = w gam i := fun i _ => by
      unfold left
      have a1 : avg S (fun i => K gam * J i + w gam i) = K gam * avg S J := by
        have := w0 gam
        unfold avg at this ⊢
        rw [sum_add_distrib, ← mul_sum, add_div, this]; ring
      rw [cJ, a1, mul_div_cancel_right₀ _ hV.ne']; ring
    have c1 : cov S (left S J fun i => K gam * J i + w gam i) Y = cov S (w gam) Y := by
      have a : avg S (left S J fun i => K gam * J i + w gam i) = avg S (w gam) := by unfold avg; rw [sum_congr rfl lft]
      unfold cov; rw [a]; exact sum_congr rfl fun i hi => by rw [lft i hi]
    have c2 : cov S (left S J fun i => K gam * J i + w gam i) (left S J fun i => K gam * J i + w gam i) = cov S (w gam) (w gam) := by
      have a : avg S (left S J fun i => K gam * J i + w gam i) = avg S (w gam) := by unfold avg; rw [sum_congr rfl lft]
      unfold cov; rw [a]; exact sum_congr rfl fun i hi => by rw [lft i hi]
    refine corr_gt hS hV h.right_pos P0 (by rw [cJ]; positivity) ?_ ?_
    · rw [c1, wY]; exact (riseB gam hg.le).cov_pos
    · rw [c1, c2, cJ]; exact hbig

/-- **When the offset is held below the first plotted age only** (Theorem 2, 1). There are plotted failures at three different ages: at the first, `E`, and at two later ones with different positions. There is a best
offset if and only if some offset has a correlation at least as high as that with the ages themselves. -/
theorem offset_best_iff_first (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (h1 : ∃ i ∈ S, x i = E)
    (h3 : ∃ i ∈ S, ∃ j ∈ S, E < x i ∧ x i < x j ∧ Y i < Y j) :
    (∃ gam, IsBestOffset S x Y E gam) ↔ ∃ gam < E, corr S x Y ≤ offsetCorr S x Y gam := by
  obtain ⟨lim, g1, hg1, hgt⟩ := offset_first h hE h1 h3
  have key := highest_between_iff (continuousOn_offsetCorr h hE) (tendsto_offset_far h) lim
  refine key.trans ⟨fun ⟨g, hg, hle⟩ => ⟨g, hg, (le_max_left _ _).trans hle⟩, fun ⟨g, hg, hle⟩ => ?_⟩
  -- the better of the two offsets is above both limits
  rcases le_total (offsetCorr S x Y g) (offsetCorr S x Y g1) with hc | hc
  · exact ⟨g1, hg1, max_le (hle.trans hc) hgt.le⟩
  · exact ⟨g, hg, max_le hle (hgt.le.trans hc)⟩

/-! ### If the plot bends down -/

/-- `t (t log (1 + v / t) - v)` tends to `-v ^ 2 / 2`. -/
lemma tendsto_second (v : ℝ) : Tendsto (fun t : ℝ => t * (t * log (1 + v / t) - v)) atTop (𝓝 (-(v ^ 2) / 2)) := by
  have lim : Tendsto (fun t : ℝ => 2 * |v| ^ 3 / t) atTop (𝓝 0) := tendsto_const_nhds.div_atTop tendsto_id
  rw [tendsto_iff_norm_sub_tendsto_zero]
  refine squeeze_zero' (Eventually.of_forall fun _ => norm_nonneg _) ?_ lim
  filter_upwards [eventually_gt_atTop (2 * |v| + 1)] with t ht
  have hv := abs_nonneg v
  have ht0 : 0 < t := by linarith
  have hy : |-(v / t)| ≤ 1 / 2 := by
    rw [abs_neg, abs_div, abs_of_pos ht0, div_le_iff₀ ht0]; linarith
  have k := abs_log_sub_add_sum_range_le (show |-(v / t)| < 1 by linarith) 2
  simp only [sum_range_succ, range_zero, sum_empty, sub_neg_eq_add] at k
  norm_num at k
  have e : t * (t * log (1 + v / t) - v) - -(v ^ 2) / 2 = t ^ 2 * (-(v / t) + (v / t) ^ 2 / 2 + log (1 + v / t)) := by field_simp; ring
  rw [e, norm_eq_abs, abs_mul, abs_of_pos (pow_pos ht0 2)]
  have hq : |v| / t ≤ 1 / 2 := by rw [abs_neg, abs_div, abs_of_pos ht0] at hy; exact hy
  have k2 : (|v| / t) ^ 3 / (1 - |v| / t) ≤ 2 * (|v| / t) ^ 3 := by
    rw [div_le_iff₀ (by linarith)]
    have : 0 ≤ (|v| / t) ^ 3 := by positivity
    nlinarith
  rw [abs_div, abs_of_pos ht0] at k
  calc t ^ 2 * |-(v / t) + (v / t) ^ 2 / 2 + log (1 + v / t)| ≤ t ^ 2 * (2 * (|v| / t) ^ 3) :=
        mul_le_mul_of_nonneg_left (k.trans k2) (sq_nonneg t)
    _ = 2 * |v| ^ 3 / t := by field_simp

/-- What the parabola `Y = A + B x + C x ^ 2` leaves. -/
noncomputable def bendLoss (S : Finset ι) (x Y : ι → ℝ) (A B C : ℝ) : ℝ := ∑ i ∈ S, (Y i - A - B * x i - C * x i ^ 2) ^ 2

/-- For the least-squares parabola `C` has the sign of what `x ^ 2`, less its line, has in common with `Y`. -/
lemma bend_sign (h : Rises S x Y) {A B C : ℝ} (hmin : ∀ A' B' C', bendLoss S x Y A B C ≤ bendLoss S x Y A' B' C') :
    cov S (left S x fun i => x i ^ 2) Y = C * cov S (left S x fun i => x i ^ 2) (left S x fun i => x i ^ 2) := by
  have hS := h.nonempty
  have hV := h.left_pos
  -- what is left is at right angles to the constant, to `x` and to `x ^ 2`
  have right : ∀ q : ι → ℝ, (∀ t, bendLoss S x Y A B C ≤ ∑ i ∈ S, (Y i - A - B * x i - C * x i ^ 2 - t * q i) ^ 2) →
      ∑ i ∈ S, q i * (Y i - A - B * x i - C * x i ^ 2) = 0 := by
    intro q hq
    have d : HasDerivAt (fun t : ℝ => ∑ i ∈ S, (Y i - A - B * x i - C * x i ^ 2 - t * q i) ^ 2)
        (∑ i ∈ S, -(2 * (q i * (Y i - A - B * x i - C * x i ^ 2)))) 0 := by
      refine HasDerivAt.fun_sum fun i _ => ?_
      exact ((((hasDerivAt_id (0:ℝ)).mul_const (q i)).const_sub (Y i - A - B * x i - C * x i ^ 2)).pow 2).congr_deriv (by simp only [id]; ring)
    have m : IsLocalMin (fun t : ℝ => ∑ i ∈ S, (Y i - A - B * x i - C * x i ^ 2 - t * q i) ^ 2) 0 := by
      refine Eventually.of_forall fun t => ?_
      have := hq t
      simp only [zero_mul, sub_zero]; exact this
    have := m.hasDerivAt_eq_zero d
    rw [sum_neg_distrib, ← mul_sum] at this; linarith
  have r0 := right (fun _ => 1) fun t => (hmin (A + t) B C).trans (le_of_eq (sum_congr rfl fun i _ => by ring))
  have r1 := right x fun t => (hmin A (B + t) C).trans (le_of_eq (sum_congr rfl fun i _ => by ring))
  have r2 := right (fun i => x i ^ 2) fun t => (hmin A B (C + t)).trans (le_of_eq (sum_congr rfl fun i _ => by ring))
  set z := left S x fun i => x i ^ 2 with hz
  set k := cov S x (fun i => x i ^ 2) / cov S x x with hk
  have zi : ∀ i, z i = x i ^ 2 - k * x i - (avg S (fun i => x i ^ 2) - k * avg S x) := fun i => by rw [hz]; unfold left; rw [← hk]; ring
  have z0 : ∑ i ∈ S, z i = 0 := by
    have : ∀ i ∈ S, z i = (x i ^ 2 - avg S (fun i => x i ^ 2)) - k * (x i - avg S x) := fun i _ => by rw [zi]; ring
    rw [sum_congr rfl this, sum_sub_distrib, ← mul_sum, sum_dev hS x, sum_dev hS (fun i => x i ^ 2)]; ring
  have za : avg S z = 0 := by unfold avg; rw [z0, zero_div]
  have zx : ∑ i ∈ S, z i * x i = 0 := by
    have e1 : ∑ i ∈ S, z i * x i = cov S (fun i => x i ^ 2) x - k * cov S x x := by
      rw [cov_right hS, cov_right hS x x, mul_sum, ← sum_sub_distrib]
      exact sum_congr rfl fun i _ => by rw [zi]; ring
    rw [e1, hk, cov_comm (fun i => x i ^ 2) x]; field_simp; ring
  have zz : cov S z z = ∑ i ∈ S, z i * x i ^ 2 := by
    rw [cov_right hS, za]; simp only [sub_zero]
    have : ∀ i ∈ S, z i * z i = z i * x i ^ 2 - k * (z i * x i) - (avg S (fun i => x i ^ 2) - k * avg S x) * z i := fun i _ => by
      nth_rewrite 2 [zi i]; ring
    rw [sum_congr rfl this, sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, zx, z0]; ring
  have zr : ∑ i ∈ S, z i * (Y i - A - B * x i - C * x i ^ 2) = 0 := by
    have : ∀ i ∈ S, z i * (Y i - A - B * x i - C * x i ^ 2) = x i ^ 2 * (Y i - A - B * x i - C * x i ^ 2) - k * (x i * (Y i - A - B * x i - C * x i ^ 2)) -
        (avg S (fun i => x i ^ 2) - k * avg S x) * (1 * (Y i - A - B * x i - C * x i ^ 2)) := fun i _ => by rw [zi]; ring
    rw [sum_congr rfl this, sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, r0, r1, r2]; ring
  rw [cov_right hS, za, zz]; simp only [sub_zero]
  have : ∀ i ∈ S, z i * (Y i - A - B * x i - C * x i ^ 2) = z i * Y i - A * z i - B * (z i * x i) - C * (z i * x i ^ 2) := fun i _ => by ring
  rw [sum_congr rfl this, sum_sub_distrib, sum_sub_distrib, sum_sub_distrib, ← mul_sum, ← mul_sum, ← mul_sum, z0, zx] at zr
  linarith

/-- **It is enough that the plot bends down** (Theorem 2, 3): if the least-squares parabola of the positions on the ages themselves has a second coefficient below 0, some offset has a higher correlation than
the ages, and so there is a best offset. -/
theorem offset_best_of_bend (h : Rises S x Y) (hE : ∀ i ∈ S, E ≤ x i) (h1 : ∃ i ∈ S, x i = E)
    (h3 : ∃ i ∈ S, ∃ j ∈ S, E < x i ∧ x i < x j ∧ Y i < Y j) {A B C : ℝ}
    (hmin : ∀ A' B' C', bendLoss S x Y A B C ≤ bendLoss S x Y A' B' C') (hC : C < 0) : ∃ gam, IsBestOffset S x Y E gam := by
  rw [offset_best_iff_first h hE h1 h3]
  have hS := h.nonempty
  have hV := h.left_pos
  set z2 : ι → ℝ := left S x fun i => x i ^ 2 with hz2
  -- `x ^ 2` is on no line, as there are three different ages
  have wpos : 0 < cov S z2 z2 := by
    obtain ⟨i0, hi0, e0⟩ := h1
    obtain ⟨i, hi, j, hj, a1, a2, -⟩ := h3
    by_contra hcon
    have zero : cov S z2 z2 = 0 := le_antisymm (not_lt.mp hcon) (cov_self_nonneg _)
    have each := (sum_eq_zero_iff_of_nonneg fun i _ => mul_self_nonneg (z2 i - avg S z2)).mp zero
    have v : ∀ i ∈ S, z2 i = avg S z2 := fun i hi => by have := mul_self_eq_zero.mp (each i hi); linarith
    have q0 := v i0 hi0
    have qi := v i hi
    have qj := v j hj
    rw [hz2] at q0 qi qj
    unfold left at q0 qi qj
    set k := cov S x (fun i => x i ^ 2) / cov S x x
    set c := avg S (left S x fun i => x i ^ 2)
    have p1 : (x i - x i0) * (x i + x i0 - k) = 0 := by linarith [show (x i - x i0) * (x i + x i0 - k) = x i ^ 2 - x i0 ^ 2 - k * x i + k * x i0 by ring]
    have p2 : (x j - x i) * (x j + x i - k) = 0 := by linarith [show (x j - x i) * (x j + x i - k) = x j ^ 2 - x i ^ 2 - k * x j + k * x i by ring]
    have r1 := (mul_eq_zero.mp p1).resolve_left (by rw [e0]; exact (sub_pos.mpr a1).ne')
    have r2 := (mul_eq_zero.mp p2).resolve_left (sub_pos.mpr a2).ne'
    rw [e0] at r1; linarith
  have neg : cov S z2 Y < 0 := by rw [hz2, bend_sign h hmin]; exact mul_neg_of_neg_of_pos hC wpos
  -- the plot far below the ages
  set v : ℝ → ι → ℝ := fun t i => t * log (1 + x i / t) with hv
  set d : ℝ → ι → ℝ := fun t i => t * (v t i - x i) with hd
  have limv : ∀ i ∈ S, Tendsto (fun t => v t i) atTop (𝓝 (x i)) := fun i _ => tendsto_mul_log_one_add_div_atTop (x i)
  have limd : ∀ i ∈ S, Tendsto (fun t => d t i) atTop (𝓝 (-(x i ^ 2) / 2)) := fun i _ => tendsto_second (x i)
  have linear : ∀ t : ℝ, t ≠ 0 → ∀ i, left S x (v t) i = t⁻¹ * left S x (d t) i := by
    intro t ht i
    have e1 : v t = fun i => x i + t⁻¹ * d t i := funext fun i => by simp only [hd]; field_simp; ring
    have a1 : avg S (v t) = avg S x + t⁻¹ * avg S (d t) := by
      rw [e1]; unfold avg; rw [sum_add_distrib, ← mul_sum]; ring
    have c1 : cov S x (v t) = cov S x x + t⁻¹ * cov S x (d t) := by
      rw [e1, cov_comm, cov_add hS x fun i => t⁻¹ * d t i, cov_smul hS, cov_comm (d t) x]
    unfold left
    rw [a1, c1, show v t i = x i + t⁻¹ * d t i from congrFun e1 i, add_div, div_self hV.ne']; ring
  have limz : ∀ i ∈ S, Tendsto (fun t => left S x (d t) i) atTop (𝓝 (left S x (fun i => -(x i ^ 2) / 2) i)) := fun i hi => by
    unfold left
    exact ((limd i hi).sub (tendsto_avg limd)).sub (((tendsto_cov (F := fun _ => x) (fun i _ => tendsto_const_nhds) limd).div_const _).mul tendsto_const_nhds)
  have half : ∀ i, left S x (fun i => -(x i ^ 2) / 2) i = -(1 / 2) * z2 i := fun i => by
    have e1 : (fun i => -(x i ^ 2) / 2) = fun i => -(1 / 2) * x i ^ 2 := funext fun i => by ring
    have a1 : avg S (fun i => -(x i ^ 2) / 2) = -(1 / 2) * avg S fun i => x i ^ 2 := by rw [e1]; unfold avg; rw [← mul_sum]; ring
    have c1 : cov S x (fun i => -(x i ^ 2) / 2) = -(1 / 2) * cov S x fun i => x i ^ 2 := by
      rw [e1, cov_comm, cov_smul hS, cov_comm (fun i => x i ^ 2) x]
    rw [hz2]; unfold left; rw [a1, c1]; ring
  set P := cov S x Y
  have hP : 0 < P := h.cov_pos
  have lQ : Tendsto (fun t => cov S (left S x (d t)) Y) atTop (𝓝 (-(1 / 2) * cov S z2 Y)) := by
    have := tendsto_cov (g := Y) (G := fun _ => Y) limz fun i _ => tendsto_const_nhds
    rwa [show left S x (fun i => -(x i ^ 2) / 2) = fun i => -(1 / 2) * z2 i from funext half, cov_smul hS] at this
  have lW := (tendsto_cov limz limz).const_mul P
  have lk : Tendsto (fun t => cov S x (v t)) atTop (𝓝 (cov S x x)) := tendsto_cov (F := fun _ => x) (fun i _ => tendsto_const_nhds) limv
  have hQ : 0 < -(1 / 2) * cov S z2 Y := by linarith
  have lb : Tendsto (fun t => t * (2 * cov S x (v t) * cov S (left S x (d t)) Y)) atTop atTop :=
    tendsto_id.atTop_mul_pos (show 0 < 2 * cov S x x * (-(1 / 2) * cov S z2 Y) by positivity) ((lk.const_mul 2).mul lQ)
  have e1 := lb.eventually_gt_atTop (P * cov S (left S x fun i => -(x i ^ 2) / 2) (left S x fun i => -(x i ^ 2) / 2) + 1)
  have e2 := lW.eventually (gt_mem_nhds (lt_add_one _))
  have e3 := lQ.eventually (lt_mem_nhds hQ)
  have e4 := lk.eventually (lt_mem_nhds hV)
  obtain ⟨t, c1, c2, c3, c4, c5, c6, c7⟩ := (e1.and (e2.and (e3.and (e4.and ((offset_far hS x Y).and
    ((eventually_gt_atTop 0).and (eventually_gt_atTop (-E)))))))).exists
  have z1 : cov S (left S x (v t)) Y = t⁻¹ * cov S (left S x (d t)) Y := by
    rw [show left S x (v t) = fun i => t⁻¹ * left S x (d t) i from funext (linear t c6.ne'), cov_smul hS]
  have z3 : cov S (left S x (v t)) (left S x (v t)) = t⁻¹ * (t⁻¹ * cov S (left S x (d t)) (left S x (d t))) := by
    rw [show left S x (v t) = fun i => t⁻¹ * left S x (d t) i from funext (linear t c6.ne'), cov_smul hS, cov_comm, cov_smul hS]
  refine ⟨-t, by linarith, ?_⟩
  rw [c5.1]
  refine (corr_gt hS hV h.right_pos hP c4 (by rw [z1]; positivity) ?_).le
  rw [z1, z3]
  have ti : 0 < t⁻¹ := inv_pos.mpr c6
  have key : P * cov S (left S x (d t)) (left S x (d t)) ≤ t * (2 * cov S x (v t) * cov S (left S x (d t)) Y) := by linarith
  calc P * (t⁻¹ * (t⁻¹ * cov S (left S x (d t)) (left S x (d t)))) = t⁻¹ * t⁻¹ * (P * cov S (left S x (d t)) (left S x (d t))) := by ring
    _ ≤ t⁻¹ * t⁻¹ * (t * (2 * cov S x (v t) * cov S (left S x (d t)) Y)) := mul_le_mul_of_nonneg_left key (by positivity)
    _ = 2 * cov S x (v t) * (t⁻¹ * cov S (left S x (d t)) Y) := by field_simp

end Offset

end Surpyval

#print axioms Surpyval.line_excess
#print axioms Surpyval.line_best
#print axioms Surpyval.line_one_position
#print axioms Surpyval.ray_best
#print axioms Surpyval.corr_gt
#print axioms Surpyval.offset_best_iff_before
#print axioms Surpyval.offset_best_iff_first
#print axioms Surpyval.offset_best_of_bend
#print axioms Surpyval.offset_line_rises
