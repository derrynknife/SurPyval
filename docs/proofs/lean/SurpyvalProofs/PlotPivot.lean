import SurpyvalProofs.Plotting

/-!
# Probability plots: the pivot, and the two directions of the line

The first half of Theorem 27, and Theorem 28, of `docs/proofs/other_measures.rst`. There is no chance in this file.

* `pivot`: with positions that depend on the order of the rows and on which of them failed alone, the line of the ages `u + b z` is that of the `z`, moved by `u` and
  stretched by `b`. So the ratios of `pivot_ratios` are the same for every `u` and `b`. For a Weibull, with the scale `alpha = exp u` and the shape `beta = 1 / b`, they are `beta / betaHat`,
  `betaHat * log (alphaHat / alpha)` and the like for an age (`pivot_weibull`).
* `slope_two_ways`, `slope_two_ways_eq`: the slope of the line by y on x is the square of the correlation times that by x on y.
-/

open Real Set Finset

namespace Surpyval

variable {ι : Type*}

/-! ## The two lines -/

/-- The spread of the fitted member with y on x (`rr="y"`): the line is `Y = X / spread - place / spread`. -/
noncomputable def spreadYX (S : Finset ι) (X q : ι → ℝ) : ℝ := 1 / lineSlopeLS S X q
/-- Its place. -/
noncomputable def placeYX (S : Finset ι) (X q : ι → ℝ) : ℝ := -lineStartLS S X q / lineSlopeLS S X q
/-- The spread with x on y (`rr="x"`): the line is `X = place + spread * Y`. -/
noncomputable def spreadXY (S : Finset ι) (X q : ι → ℝ) : ℝ := lineSlopeLS S q X
/-- Its place. -/
noncomputable def placeXY (S : Finset ι) (X q : ι → ℝ) : ℝ := lineStartLS S q X

section Pivot

variable {S : Finset ι} {z q : ι → ℝ}

lemma avg_move (hS : S.Nonempty) (u b : ℝ) (z : ι → ℝ) : avg S (fun i => u + b * z i) = u + b * avg S z := by
  have : (0:ℝ) < #S := by exact_mod_cast hS.card_pos
  unfold avg; rw [sum_add_distrib, ← mul_sum, sum_const, nsmul_eq_mul]; field_simp

lemma cov_move (hS : S.Nonempty) (u b : ℝ) (z g : ι → ℝ) : cov S (fun i => u + b * z i) g = b * cov S z g := by
  rw [cov_add hS (fun _ => u) fun i => b * z i, cov_const hS, cov_smul hS, zero_add]

/-- With x on y. -/
lemma pivot_XY (hS : S.Nonempty) (u b : ℝ) (z q : ι → ℝ) :
    spreadXY S (fun i => u + b * z i) q = b * spreadXY S z q ∧ placeXY S (fun i => u + b * z i) q = u + b * placeXY S z q := by
  have e : lineSlopeLS S q (fun i => u + b * z i) = b * lineSlopeLS S q z := by
    unfold lineSlopeLS; rw [cov_comm, cov_move hS, cov_comm z q]; ring
  refine ⟨e, ?_⟩
  unfold placeXY lineStartLS; rw [e, avg_move hS]; ring

/-- With y on x. -/
lemma pivot_YX (h : Rises S z q) (u : ℝ) {b : ℝ} (hb : 0 < b) :
    spreadYX S (fun i => u + b * z i) q = b * spreadYX S z q ∧ placeYX S (fun i => u + b * z i) q = u + b * placeYX S z q := by
  have hS := h.nonempty
  have hs := (line_best h).1
  have e : lineSlopeLS S (fun i => u + b * z i) q = lineSlopeLS S z q / b := by
    have v := h.left_pos.ne'
    unfold lineSlopeLS; rw [cov_move hS, cov_move hS, cov_comm z fun i => u + b * z i, cov_move hS]; field_simp
  constructor
  · unfold spreadYX; rw [e]; field_simp
  · unfold placeYX lineStartLS; rw [e, avg_move hS]; field_simp; ring

/-- A rule that says which rows are plotted, and at what positions, from the ages and from which rows failed. -/
abbrev PlotRule (ι : Type*) := (ι → ℝ) → (ι → Prop) → Finset ι × (ι → ℝ)

/-- It looks at the order of the ages alone. -/
def PlotRule.ByOrder (rule : PlotRule ι) : Prop :=
  ∀ (x y : ι → ℝ) (F : ι → Prop), (∀ i j, x i < x j ↔ y i < y j) → rule x F = rule y F

lemma plot_move {rule : PlotRule ι} (hr : rule.ByOrder) (F : ι → Prop) (u : ℝ) {b : ℝ} (hb : 0 < b) (z : ι → ℝ) :
    rule (fun i => u + b * z i) F = rule z F :=
  hr _ _ F fun i j => ⟨fun h => lt_of_mul_lt_mul_left (by linarith) hb.le, fun h => by linarith [mul_lt_mul_of_pos_left h hb]⟩

/-- **The pivot** (Theorem 27, first half). The positions and the choice of the points depend on the order of the rows and on which of them failed, and on nothing else. Then the
line of the ages `u + b z` has the place `u + b U` and the spread `b B`, with `U` and `B` those of the `z`, for either direction of the line. -/
theorem pivot {rule : PlotRule ι} (hr : rule.ByOrder) (F : ι → Prop) (u : ℝ) {b : ℝ} (hb : 0 < b) (z : ι → ℝ)
    (hz : Rises (rule z F).1 z (rule z F).2) :
    (spreadXY (rule (fun i => u + b * z i) F).1 (fun i => u + b * z i) (rule (fun i => u + b * z i) F).2 = b * spreadXY (rule z F).1 z (rule z F).2 ∧
      placeXY (rule (fun i => u + b * z i) F).1 (fun i => u + b * z i) (rule (fun i => u + b * z i) F).2 = u + b * placeXY (rule z F).1 z (rule z F).2) ∧
    spreadYX (rule (fun i => u + b * z i) F).1 (fun i => u + b * z i) (rule (fun i => u + b * z i) F).2 = b * spreadYX (rule z F).1 z (rule z F).2 ∧
      placeYX (rule (fun i => u + b * z i) F).1 (fun i => u + b * z i) (rule (fun i => u + b * z i) F).2 = u + b * placeYX (rule z F).1 z (rule z F).2 := by
  rw [plot_move hr F u hb z]
  exact ⟨pivot_XY hz.nonempty u b z _, pivot_YX hz u hb⟩

/-- The spreads are above 0. -/
lemma spread_pos_both (h : Rises S z q) : 0 < spreadXY S z q ∧ 0 < spreadYX S z q :=
  ⟨(line_best h.symm).1, one_div_pos.mpr (line_best h).1⟩

/-- What follows for the ratios: if the fitted place is `u + b U` and the spread `b B`, three ratios have neither `u` nor `b` in them. The third is for the age `u + b c`, by which a share
of the units has failed that `c` alone decides. -/
theorem pivot_ratios {u b U B uHat bHat : ℝ} (hb : 0 < b) (hu : uHat = u + b * U) (hB : bHat = b * B) :
    bHat / b = B ∧ (uHat - u) / bHat = U / B ∧ ∀ c, (uHat - (u + b * c)) / bHat = (U - c) / B := by
  subst hu hB
  refine ⟨by field_simp, ?_, fun c => ?_⟩
  · rw [add_sub_cancel_left, mul_div_mul_left _ _ hb.ne']
  · rw [show u + b * U - (u + b * c) = b * (U - c) by ring, mul_div_mul_left _ _ hb.ne']

/-- The same for a Weibull, with the scale `alpha = exp u` and the shape `beta = 1 / b`. -/
theorem pivot_weibull {alpha beta U B uHat bHat : ℝ} (ha : 0 < alpha) (hbeta : 0 < beta) (hB0 : 0 < B)
    (hu : uHat = log alpha + 1 / beta * U) (hB : bHat = 1 / beta * B) :
    (1 / bHat) / beta = 1 / B ∧ 1 / bHat * log (exp uHat / alpha) = U / B := by
  subst hB
  constructor
  · field_simp
  · rw [log_div (exp_ne_zero _) ha.ne', log_exp, hu]; field_simp; ring

/-- Through the origin (the Exponential and the Rayleigh) the spread is stretched by `b` as well. -/
theorem pivot_ray {b : ℝ} (hb : 0 < b) (z q : ι → ℝ) :
    (∑ i ∈ S, (b * z i) ^ 2) / ∑ i ∈ S, q i * (b * z i) = b * ((∑ i ∈ S, z i ^ 2) / ∑ i ∈ S, q i * z i) ∧
      (∑ i ∈ S, q i * (b * z i)) / ∑ i ∈ S, q i ^ 2 = b * ((∑ i ∈ S, q i * z i) / ∑ i ∈ S, q i ^ 2) := by
  have e1 : ∑ i ∈ S, (b * z i) ^ 2 = b * (b * ∑ i ∈ S, z i ^ 2) := by rw [mul_sum, mul_sum]; exact sum_congr rfl fun i _ => by ring
  have e2 : ∑ i ∈ S, q i * (b * z i) = b * ∑ i ∈ S, q i * z i := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
  rw [e1, e2]
  exact ⟨by rw [mul_div_mul_left _ _ hb.ne', mul_div_assoc], mul_div_assoc _ _ _⟩

end Pivot

/-! ## The two directions -/

section Directions

variable {S : Finset ι} {X Y : ι → ℝ}

/-- What the best line leaves. -/
lemma line_least (h : Rises S X Y) :
    lineLoss S X Y (lineSlopeLS S X Y) (lineStartLS S X Y) = cov S Y Y - cov S X Y ^ 2 / cov S X X := by
  have hS := h.nonempty
  have k := line_excess (Y := Y) hS h.left_pos 0 (avg S Y)
  have e1 : lineLoss S X Y 0 (avg S Y) = cov S Y Y := sum_congr rfl fun i _ => by ring
  have e2 : avg S (fun i => Y i - 0 * X i - avg S Y) = 0 := by
    have : ∑ i ∈ S, (Y i - 0 * X i - avg S Y) = 0 := by
      have k := sum_dev hS Y
      refine Eq.trans (sum_congr rfl fun i _ => ?_) k; ring
    unfold avg at this ⊢; rw [this, zero_div]
  have e3 : ∑ i ∈ S, (X i - avg S X) * (Y i - 0 * X i - avg S Y) = cov S X Y := sum_congr rfl fun i _ => by ring
  have e4 : ∑ i ∈ S, (X i - avg S X) ^ 2 = cov S X X := sum_congr rfl fun i _ => by ring
  rw [e1, e2, e3, e4] at k
  linarith

lemma corr_sq (h : Rises S X Y) : corr S X Y ^ 2 = cov S X Y ^ 2 / (cov S X X * cov S Y Y) := by
  unfold corr
  rw [div_pow, mul_pow, sq_sqrt h.left_pos.le, sq_sqrt h.right_pos.le]

/-- The square of the correlation is above 0 and at most 1, and 1 exactly if the points are on a line. -/
lemma corr_sq_le (h : Rises S X Y) : 0 < corr S X Y ^ 2 ∧ corr S X Y ^ 2 ≤ 1 ∧ (corr S X Y ^ 2 = 1 ↔ ∃ s c, ∀ i ∈ S, Y i = s * X i + c) := by
  have hX := h.left_pos
  have hY := h.right_pos
  have hP := h.cov_pos
  have low := line_least h
  have nonneg : ∀ s c, 0 ≤ lineLoss S X Y s c := fun s c => sum_nonneg fun i _ => sq_nonneg _
  have n0 := nonneg (lineSlopeLS S X Y) (lineStartLS S X Y)
  rw [low] at n0
  have key : corr S X Y ^ 2 = cov S X Y ^ 2 / cov S X X / cov S Y Y := by rw [corr_sq h, div_div]
  refine ⟨by rw [corr_sq h]; positivity, by rw [key, div_le_one hY]; linarith, fun h1 => ?_, ?_⟩
  · rw [key, div_eq_one_iff_eq hY.ne'] at h1
    rw [h1, sub_self] at low
    refine ⟨lineSlopeLS S X Y, lineStartLS S X Y, fun i hi => ?_⟩
    have := (sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg _).mp low i hi
    have := pow_eq_zero_iff (two_ne_zero) |>.mp this
    linarith
  · rintro ⟨s, c, hsc⟩
    have z : lineLoss S X Y s c = 0 := sum_eq_zero fun i hi => by rw [hsc i hi]; ring
    have := (line_best h).2.1 s c
    rw [z, low] at this
    rw [key, div_eq_one_iff_eq hY.ne']; linarith

/-- **The two directions** (Theorem 28). The slope of the line by y on x is the square of the correlation times that by x on y, which is `1 / spreadXY`; both go through the mean point. So the
spread by y on x is never the smaller, and the shape of a Weibull never the larger. -/
theorem slope_two_ways (h : Rises S X Y) :
    lineSlopeLS S X Y = corr S X Y ^ 2 * (1 / spreadXY S X Y) ∧
      avg S Y = lineSlopeLS S X Y * avg S X + lineStartLS S X Y ∧ avg S X = placeXY S X Y + spreadXY S X Y * avg S Y ∧
      lineSlopeLS S X Y ≤ 1 / spreadXY S X Y ∧ spreadXY S X Y ≤ spreadYX S X Y := by
  have hX := h.left_pos.ne'
  have hY := h.right_pos.ne'
  have hP := h.cov_pos.ne'
  have hs := spread_pos_both h
  have e : lineSlopeLS S X Y = corr S X Y ^ 2 * (1 / spreadXY S X Y) := by
    rw [corr_sq h]; unfold spreadXY lineSlopeLS; rw [cov_comm Y X]; field_simp
  have le : lineSlopeLS S X Y ≤ 1 / spreadXY S X Y := by
    rw [e]; exact mul_le_of_le_one_left (one_div_pos.mpr hs.1).le (corr_sq_le h).2.1
  refine ⟨e, by unfold lineStartLS; ring, by unfold placeXY spreadXY lineStartLS; ring, le, ?_⟩
  unfold spreadYX
  rw [le_div_iff₀ (line_best h).1]
  rwa [le_div_iff₀ hs.1, mul_comm] at le

/-- They are the same exactly if the points are on a line. -/
theorem slope_two_ways_eq (h : Rises S X Y) : spreadYX S X Y = spreadXY S X Y ↔ ∃ s c, ∀ i ∈ S, Y i = s * X i + c := by
  have hs := (spread_pos_both h).1
  have e := (slope_two_ways h).1
  have r0 := (corr_sq_le h).1
  rw [← (corr_sq_le h).2.2]
  unfold spreadYX
  rw [e]
  constructor
  · intro k; field_simp at k; rw [div_eq_one_iff_eq r0.ne'] at k; exact k.symm
  · intro k; rw [k]; field_simp

/-- Through the origin: the ratio of the two slopes, at most 1, and 1 exactly if the points are on a line through the origin. -/
theorem ray_two_ways (hX : ∀ i ∈ S, 0 < X i) (hY : ∀ i ∈ S, 0 ≤ Y i) (h0 : ∃ i ∈ S, 0 < Y i) :
    (∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2 =
        (∑ i ∈ S, X i * Y i) ^ 2 / ((∑ i ∈ S, X i ^ 2) * ∑ i ∈ S, Y i ^ 2) * ((∑ i ∈ S, Y i ^ 2) / ∑ i ∈ S, X i * Y i) ∧
      (∑ i ∈ S, X i * Y i) ^ 2 / ((∑ i ∈ S, X i ^ 2) * ∑ i ∈ S, Y i ^ 2) ≤ 1 ∧
      ((∑ i ∈ S, X i * Y i) ^ 2 / ((∑ i ∈ S, X i ^ 2) * ∑ i ∈ S, Y i ^ 2) = 1 ↔ ∃ s, ∀ i ∈ S, Y i = s * X i) := by
  obtain ⟨-, ex, only⟩ := ray_best hX hY h0
  obtain ⟨i, hi, hyi⟩ := h0
  have pX : 0 < ∑ i ∈ S, X i ^ 2 := sum_pos' (fun i _ => sq_nonneg _) ⟨i, hi, pow_pos (hX i hi) 2⟩
  have pY : 0 < ∑ i ∈ S, Y i ^ 2 := sum_pos' (fun i _ => sq_nonneg _) ⟨i, hi, pow_pos hyi 2⟩
  have pP : 0 < ∑ i ∈ S, X i * Y i := sum_pos' (fun i hi => mul_nonneg (hX i hi).le (hY i hi)) ⟨i, hi, mul_pos (hX i hi) hyi⟩
  have nonneg : ∀ s, 0 ≤ lineLoss S X Y s 0 := fun s => sum_nonneg fun i _ => sq_nonneg _
  -- what the best line leaves
  have k := ex 0
  have e1 : lineLoss S X Y 0 0 = ∑ i ∈ S, Y i ^ 2 := sum_congr rfl fun i _ => by ring
  have e2 : ∑ i ∈ S, X i * (Y i - 0 * X i) = ∑ i ∈ S, X i * Y i := sum_congr rfl fun i _ => by ring
  rw [e1, e2] at k
  have key : (∑ i ∈ S, X i * Y i) ^ 2 / ((∑ i ∈ S, X i ^ 2) * ∑ i ∈ S, Y i ^ 2) = (∑ i ∈ S, X i * Y i) ^ 2 / (∑ i ∈ S, X i ^ 2) / ∑ i ∈ S, Y i ^ 2 := by rw [div_div]
  have n0 := nonneg ((∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2)
  refine ⟨by field_simp, by rw [key, div_le_one pY]; linarith, fun h1 => ?_, ?_⟩
  · rw [key, div_eq_one_iff_eq pY.ne'] at h1
    have z : lineLoss S X Y ((∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2) 0 = 0 := by linarith
    refine ⟨(∑ i ∈ S, X i * Y i) / ∑ i ∈ S, X i ^ 2, fun i hi => ?_⟩
    have := (sum_eq_zero_iff_of_nonneg fun i _ => sq_nonneg _).mp z i hi
    have := pow_eq_zero_iff (two_ne_zero) |>.mp this
    linarith
  · rintro ⟨s, hsc⟩
    have z : lineLoss S X Y s 0 = 0 := sum_eq_zero fun i hi => by rw [hsc i hi]; ring
    have hle := only s (by rw [z]; exact n0)
    rw [← hle, z] at k
    rw [key, div_eq_one_iff_eq pY.ne']; linarith

end Directions

end Surpyval

#print axioms Surpyval.pivot
#print axioms Surpyval.pivot_ratios
#print axioms Surpyval.pivot_weibull
#print axioms Surpyval.pivot_ray
#print axioms Surpyval.slope_two_ways
#print axioms Surpyval.slope_two_ways_eq
#print axioms Surpyval.ray_two_ways
