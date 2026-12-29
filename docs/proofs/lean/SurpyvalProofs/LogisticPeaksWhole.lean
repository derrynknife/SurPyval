import SurpyvalProofs.LogisticPeaksEdges

/-!
# A ceiling over all members

Theorems 7 and 8 of `docs/proofs/logistic_peaks.rst`: the bound beside the boxes, and that bounds below the fit on parts that cover all members prove a best answer, and that no member is `ε` or more above the fit.
-/

open Real Set Filter Topology

namespace Surpyval.LogisticPeaksWhole

open LogisticPeaksRows LogisticPeaksOneShape LogisticPeaksCurves LogisticPeaksCeiling LogisticPeaksTaylor LogisticPeaksEdges

set_option linter.unusedSectionVars false

variable {ι : Type*} [Fintype ι]

/-- `f_1`: the tangent of `N log b + Σ m L(b d)` at `b0`. -/
noncomputable def lineAt (W : WholeForm ι) (b0 b : ℝ) : ℝ :=
  W.N * log b0 + ∑ i, W.m i * logGap (b0 * W.d i) + (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i))) * (b - b0)

/-- The bound of Theorem 7 below the boxes, at one `b`; `y1` is the first age. -/
noncomputable def belowBound (W : WholeForm ι) (b0 A y1 b : ℝ) : ℝ :=
  lineAt W b0 b - ∑ i, W.w i * logGap (b * W.e i) + exp (-A) * ∑ y ∈ W.A, down W y + (W.V * (b * y1 - A) - b * W.V1)

/-- The bound of Theorem 7 above the boxes, at one `b`; `yJ` is the last age. -/
noncomputable def aboveBound (W : WholeForm ι) (b0 A yJ b : ℝ) : ℝ :=
  lineAt W b0 b - ∑ i, W.w i * logGap (b * W.e i) + exp (-A) * ∑ y ∈ W.A, down W y + (-(allC W - W.V) * (b * yJ + A) + b * (∑ y ∈ W.A, W.c y * y - W.V1))

lemma lineAt_ge {W : WholeForm ι} (hF : W.Fair) {b b0 : ℝ} (hb : 0 < b) (hb0 : 0 < b0) : W.N * log b + ∑ i, W.m i * logGap (b * W.d i) ≤ lineAt W b0 b := by
  have h1 := mul_le_mul_of_nonneg_left (log_tangent hb0 hb) hF.N
  have h2 : ∑ i, W.m i * logGap (b * W.d i) ≤ ∑ i, (W.m i * logGap (b0 * W.d i) + W.m i * (W.d i * gapSlope (b0 * W.d i)) * (b - b0)) := Finset.sum_le_sum fun i _ => by
    have := mul_le_mul_of_nonneg_left (logGap_tangent (mul_pos hb0 (hF.d i)) (mul_pos hb (hF.d i))) (hF.m i)
    refine this.trans (le_of_eq ?_); ring
  rw [Finset.sum_add_distrib, ← Finset.sum_mul] at h2
  have e : W.N * (log b0 + 1 / b0 * (b - b0)) = W.N * log b0 + W.N / b0 * (b - b0) := by ring
  unfold lineAt
  linarith

/-- `0 ≤ s(t) ≤ e^t`. -/
lemma soft_small (t : ℝ) : 0 ≤ soft t ∧ soft t ≤ exp t := by
  have h := exp_pos t
  exact ⟨log_nonneg (by linarith), (log_le_sub_one_of_pos (by linarith : 0 < 1 + exp t)).trans (by linarith)⟩

lemma neg_soft_sum {W : WholeForm ι} {A : ℝ} {t : ℝ → ℝ} (ht : ∀ y ∈ W.A, t y ≤ -A) : -∑ y ∈ W.A, W.c y * soft (t y) ≤ exp (-A) * ∑ y ∈ W.A, down W y := by
  rw [Finset.mul_sum, ← Finset.sum_neg_distrib]
  refine Finset.sum_le_sum fun y hy => ?_
  obtain ⟨s1, s2⟩ := soft_small (t y)
  have s3 := s2.trans (exp_le_exp.mpr (ht y hy))
  have k1 := mul_nonneg (up_nonneg W y) s1
  have k2 := mul_le_mul_of_nonneg_left s3 (down_nonneg W y)
  rw [up_sub_down W y]; linarith

/-- The windows' part is convex in `b`. -/
lemma windows_convex {W : WholeForm ι} (hF : W.Fair) : ConvexOn ℝ (Ioi 0) fun b => ∑ i, W.w i * -logGap (b * W.e i) :=
  convex_sum (convex_Ioi 0) Finset.univ fun i => (convex_gap (hF.e i)).smul (hF.w i)

/-- **Theorem 7** of logistic_peaks.rst (beside the boxes), below: `a ≤ b y1 - A`, with `y1` no later than any age. -/
theorem logisticPeaks_below {W : WholeForm ι} (hF : W.Fair) {b0 h b a A y1 : ℝ} (hh : h < b0) (hb : |b - b0| ≤ h) (hy : ∀ y ∈ W.A, y1 ≤ y) (ha : a ≤ b * y1 - A) :
    W.val b a ≤ belowBound W b0 A y1 (b0 - h) ∨ W.val b a ≤ belowBound W b0 A y1 (b0 + h) := by
  have hh0 : 0 ≤ h := (abs_nonneg _).trans hb
  rw [abs_le] at hb
  have hb1 : 0 < b := by linarith
  have i1 := lineAt_ge hF hb1 (by linarith : 0 < b0)
  have i2 := neg_soft_sum (W := W) (A := A) (t := fun y => a - b * y) fun y hyA => by
    have := mul_le_mul_of_nonneg_left (hy y hyA) hb1.le
    linarith
  have i3 := mul_le_mul_of_nonneg_left ha hF.V
  have i4 : W.val b a ≤ belowBound W b0 A y1 b := by unfold WholeForm.val belowBound; linarith
  have e : ∀ x, belowBound W b0 A y1 x = (W.N * log b0 + ∑ i, W.m i * logGap (b0 * W.d i) - (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i))) * b0 + exp (-A) * ∑ y ∈ W.A, down W y - W.V * A) +
      (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i)) + W.V * y1 - W.V1) * x + ∑ i, W.w i * -logGap (x * W.e i) := fun x => by
    unfold belowBound lineAt; simp only [mul_neg, Finset.sum_neg_distrib]; ring
  have := convex_end (windows_convex hF) (W.N * log b0 + ∑ i, W.m i * logGap (b0 * W.d i) - (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i))) * b0 + exp (-A) * ∑ y ∈ W.A, down W y - W.V * A)
    (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i)) + W.V * y1 - W.V1) (x := b0 - h) (y := b0 + h) (z := b) (show 0 < b0 - h by linarith) (show 0 < b0 + h by linarith) ⟨by linarith, by linarith⟩
  rw [← e, ← e, ← e] at this
  exact this.imp i4.trans i4.trans

/-- **Theorem 7** of logistic_peaks.rst (beside the boxes), above: `a ≥ b yJ + A`, with `yJ` no earlier than any age. -/
theorem logisticPeaks_above {W : WholeForm ι} (hF : W.Fair) {b0 h b a A yJ : ℝ} (hh : h < b0) (hb : |b - b0| ≤ h) (hy : ∀ y ∈ W.A, y ≤ yJ) (ha : b * yJ + A ≤ a) :
    W.val b a ≤ aboveBound W b0 A yJ (b0 - h) ∨ W.val b a ≤ aboveBound W b0 A yJ (b0 + h) := by
  have hh0 : 0 ≤ h := (abs_nonneg _).trans hb
  rw [abs_le] at hb
  have hb1 : 0 < b := by linarith
  have i1 := lineAt_ge hF hb1 (by linarith : 0 < b0)
  have i2 := neg_soft_sum (W := W) (A := A) (t := fun y => -(a - b * y)) fun y hyA => by
    have := mul_le_mul_of_nonneg_left (hy y hyA) hb1.le
    linarith
  have i5 : ∑ y ∈ W.A, W.c y * soft (a - b * y) = allC W * a - b * ∑ y ∈ W.A, W.c y * y + ∑ y ∈ W.A, W.c y * soft (-(a - b * y)) := by
    unfold allC
    rw [Finset.sum_mul, Finset.mul_sum, ← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun y _ => by rw [soft_neg]; ring
  have hC : 0 ≤ allC W - W.V := sub_nonneg.mpr hF.C
  have i3 := mul_le_mul_of_nonneg_left ha hC
  have i4 : W.val b a ≤ aboveBound W b0 A yJ b := by unfold WholeForm.val aboveBound; rw [i5]; linarith
  have e : ∀ x, aboveBound W b0 A yJ x = (W.N * log b0 + ∑ i, W.m i * logGap (b0 * W.d i) - (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i))) * b0 + exp (-A) * ∑ y ∈ W.A, down W y - (allC W - W.V) * A) +
      (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i)) - (allC W - W.V) * yJ + (∑ y ∈ W.A, W.c y * y - W.V1)) * x + ∑ i, W.w i * -logGap (x * W.e i) := fun x => by
    unfold aboveBound lineAt; simp only [mul_neg, Finset.sum_neg_distrib]; ring
  have := convex_end (windows_convex hF) (W.N * log b0 + ∑ i, W.m i * logGap (b0 * W.d i) - (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i))) * b0 + exp (-A) * ∑ y ∈ W.A, down W y - (allC W - W.V) * A)
    (W.N / b0 + ∑ i, W.m i * (W.d i * gapSlope (b0 * W.d i)) - (allC W - W.V) * yJ + (∑ y ∈ W.A, W.c y * y - W.V1)) (x := b0 - h) (y := b0 + h) (z := b) (show 0 < b0 - h by linarith) (show 0 < b0 + h by linarith) ⟨by linarith, by linarith⟩
  rw [← e, ← e, ← e] at this
  exact this.imp i4.trans i4.trans

/-! ## Theorem 8 -/

/-- A box, or a strip of `b` (where `a0` and `k` are not used): the middle and the half sides. -/
structure Box where
  b0 : ℝ
  a0 : ℝ
  h : ℝ
  k : ℝ

/-- The bound of Theorem 4 (a) on the box is below `M`: it is at each of the four corners. -/
def Box.CornersBelow (B : Box) (W : WholeForm ι) (M : ℝ) : Prop :=
  ∀ b' ∈ ({B.b0 - B.h, B.b0 + B.h} : Set ℝ), ∀ a' ∈ ({B.a0 - B.k, B.a0 + B.k} : Set ℝ), plane W B.b0 B.a0 b' a' + rest W b' a' < M

/-- The bound of Theorem 4 (b) on the box is below `M`, for some `P⁻` and `P⁺` that are what the page asks for. -/
def Box.ParabolaBelow (B : Box) (W : WholeForm ι) (M : ℝ) : Prop :=
  0 < B.h ∧ 0 < B.k ∧ ∃ Pm Pp : ℝ → ℝ, (∀ y ∈ W.A, ∀ t, |t - (B.a0 - B.b0 * y)| ≤ B.k + B.h * |y| → Pm y ≤ bell t ∧ bell t ≤ Pp y) ∧
    ∀ x z, |x| ≤ B.h → |z| ≤ B.k → W.val B.b0 B.a0 + (valB W B.b0 B.a0 * x + slopeA W B.b0 B.a0 * z) + boxJ W Pm Pp B.b0 B.h B.k x z / 2 < M

/-- The bound of Theorem 7 on the strip is below `M`, on both sides. -/
def Box.SidesBelow (B : Box) (W : WholeForm ι) (A y1 yJ M : ℝ) : Prop :=
  ∀ b' ∈ ({B.b0 - B.h, B.b0 + B.h} : Set ℝ), belowBound W B.b0 A y1 b' < M ∧ aboveBound W B.b0 A yJ b' < M

/-- The members between `b0` and `b1` and no more than `A` beside the ages are a closed and bounded set. -/
lemma members_compact {b0 b1 A y1 yJ : ℝ} (h0 : 0 < b0) : IsCompact {q : ℝ × ℝ | b0 ≤ q.1 ∧ q.1 ≤ b1 ∧ q.1 * y1 - A ≤ q.2 ∧ q.2 ≤ q.1 * yJ + A} := by
  have hKc : IsClosed {q : ℝ × ℝ | b0 ≤ q.1 ∧ q.1 ≤ b1 ∧ q.1 * y1 - A ≤ q.2 ∧ q.2 ≤ q.1 * yJ + A} := by
    have c1 : IsClosed {q : ℝ × ℝ | b0 ≤ q.1} := isClosed_le (by fun_prop) (by fun_prop)
    have c2 : IsClosed {q : ℝ × ℝ | q.1 ≤ b1} := isClosed_le (by fun_prop) (by fun_prop)
    have c3 : IsClosed {q : ℝ × ℝ | q.1 * y1 - A ≤ q.2} := isClosed_le (by fun_prop) (by fun_prop)
    have c4 : IsClosed {q : ℝ × ℝ | q.2 ≤ q.1 * yJ + A} := isClosed_le (by fun_prop) (by fun_prop)
    exact c1.inter (c2.inter (c3.inter c4))
  refine (isCompact_Icc.prod isCompact_Icc).of_isClosed_subset hKc (?_ : _ ⊆ Icc b0 b1 ×ˢ Icc (-(b1 * |y1| + A)) (b1 * |yJ| + A))
  rintro ⟨b, a⟩ ⟨k1, k2, k3, k4⟩
  simp only at k1 k2 k3 k4
  have hbp : 0 < b := h0.trans_le k1
  have j1 : -(b1 * |y1|) ≤ b * y1 := by nlinarith [neg_abs_le y1, abs_nonneg y1]
  have j2 : b * yJ ≤ b1 * |yJ| := by nlinarith [le_abs_self yJ, abs_nonneg yJ]
  exact ⟨⟨k1, k2⟩, ⟨by linarith, by linarith⟩⟩

/-- **Theorem 8** of logistic_peaks.rst. Let a fit `(bf, af)` of legal rows have the log-likelihood `ℓ_0`. Let the bounds of Theorems 5 and 6 at some `b0 < b1` be below `ℓ_0`, and that of Theorem 7 on strips that cover `[b0, b1]`, with one `A`. Let boxes cover all `b0 ≤ b ≤ b1`,
`b y1 - A ≤ a ≤ b yJ + A`, each with one of the two bounds of Theorem 4 below `ℓ_0 + ε`. Then there is a best answer, and no member is `ε` or more above the fit. -/
theorem logisticPeaks_ceiling {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {bf af ε b0 b1 A τ y1 yJ : ℝ} (hbf : 0 < bf) (hε : 0 < ε)
    -- the first age and the last
    (hy1 : y1 ∈ agesOf D ∧ ∀ y ∈ agesOf D, y1 ≤ y) (hyJ : yJ ∈ agesOf D ∧ ∀ y ∈ agesOf D, y ≤ yJ)
    -- Theorem 5
    (h0 : 0 < b0) (h01 : b0 ≤ 1) (h5 : smallBound (wholeOf D) b0 < ageLik D bf af)
    -- Theorem 6
    (hb : b0 < b1) (hτ : ∀ y ∈ agesOf D, drop (wholeOf D) y ≤ τ) (hneg : τ < 0) (hN : (wholeOf D).N / |τ| ≤ b1) (h6 : largeBound (wholeOf D) τ b1 < ageLik D bf af)
    -- Theorem 7, on strips
    (strips : Set Box) (hs : ∀ b, b0 ≤ b → b ≤ b1 → ∃ B ∈ strips, |b - B.b0| ≤ B.h) (h7 : ∀ B ∈ strips, B.h < B.b0 ∧ B.SidesBelow (wholeOf D) A y1 yJ (ageLik D bf af))
    -- Theorem 4, on boxes
    (boxes : Set Box) (hc : ∀ b a, b0 ≤ b → b ≤ b1 → b * y1 - A ≤ a → a ≤ b * yJ + A → ∃ B ∈ boxes, |b - B.b0| ≤ B.h ∧ |a - B.a0| ≤ B.k)
    (h4 : ∀ B ∈ boxes, B.h < B.b0 ∧ (B.CornersBelow (wholeOf D) (ageLik D bf af + ε) ∨ B.ParabolaBelow (wholeOf D) (ageLik D bf af + ε))) :
    (∃ b a, 0 < b ∧ ∀ b' a', 0 < b' → ageLik D b' a' ≤ ageLik D b a) ∧ ∀ b a, 0 < b → ageLik D b a < ageLik D bf af + ε := by
  have hF := wholeOf_fair hD
  set W := wholeOf D with hW
  have hA : W.A = agesOf D := rfl
  -- outside the set below, a member is below the fit
  have out : ∀ b a, 0 < b → ¬ (b0 ≤ b ∧ b ≤ b1 ∧ b * y1 - A ≤ a ∧ a ≤ b * yJ + A) → ageLik D b a < ageLik D bf af := by
    intro b a hbp hn
    rw [ageLik_eq hD hbp]
    by_cases c0 : b0 ≤ b
    · by_cases c1 : b ≤ b1
      · obtain ⟨B, hB, hBb⟩ := hs b c0 c1
        obtain ⟨hBh, hBs⟩ := h7 B hB
        by_cases c2 : b * y1 - A ≤ a
        · have c3 : b * yJ + A ≤ a := by
            by_contra hc3
            exact hn ⟨c0, c1, c2, (not_le.mp hc3).le⟩
          rcases logisticPeaks_above hF hBh hBb hyJ.2 c3 with h | h
          · exact h.trans_lt (hBs _ (by simp)).2
          · exact h.trans_lt (hBs _ (by simp)).2
        · rcases logisticPeaks_below hF hBh hBb hy1.2 (not_le.mp c2).le with h | h
          · exact h.trans_lt (hBs _ (by simp)).1
          · exact h.trans_lt (hBs _ (by simp)).1
      · exact (logisticPeaks_large hF ⟨y1, hy1.1⟩ hτ hneg (h0.trans hb) hN (not_le.mp c1).le a).trans_lt h6
    · exact (logisticPeaks_small hF hbp (not_le.mp c0).le h01 a).trans_lt h5
  constructor
  · set K : Set (ℝ × ℝ) := {q | b0 ≤ q.1 ∧ q.1 ≤ b1 ∧ q.1 * y1 - A ≤ q.2 ∧ q.2 ≤ q.1 * yJ + A} with hK
    have hKk : IsCompact K := members_compact h0
    have hfit : (bf, af) ∈ K := by
      by_contra h
      exact lt_irrefl _ (out bf af hbf h)
    obtain ⟨⟨b, a⟩, hq, hmax⟩ := hKk.exists_isMaxOn ⟨_, hfit⟩ ((continuousOn_ageLik hD).mono fun q hq => ⟨h0.trans_le hq.1, trivial⟩)
    refine ⟨b, a, h0.trans_le hq.1, fun b' a' hb' => ?_⟩
    by_cases hin : (b', a') ∈ K
    · exact isMaxOn_iff.mp hmax (b', a') hin
    · exact (out b' a' hb' hin).le.trans (isMaxOn_iff.mp hmax (bf, af) hfit)
  · intro b a hbp
    by_cases hin : b0 ≤ b ∧ b ≤ b1 ∧ b * y1 - A ≤ a ∧ a ≤ b * yJ + A
    · obtain ⟨B, hB, k1, k2⟩ := hc b a hin.1 hin.2.1 hin.2.2.1 hin.2.2.2
      obtain ⟨hBh, h | ⟨hh, hk, Pm, Pp, hP, h⟩⟩ := h4 B hB
      · obtain ⟨b', hb', a', ha', hle⟩ := logisticPeaks_corner hF hBh k1 k2
        rw [ageLik_eq hD hbp]
        exact hle.trans_lt (h b' hb' a' ha')
      · have hle := logisticPeaks_taylor hF hh hBh hk k1 k2 hP
        rw [ageLik_eq hD hbp]
        rw [add_sub_cancel, add_sub_cancel] at hle
        exact hle.trans_lt (h _ _ k1 k2)
    · linarith [out b a hbp hin]

end Surpyval.LogisticPeaksWhole

#print axioms Surpyval.LogisticPeaksWhole.logisticPeaks_below
#print axioms Surpyval.LogisticPeaksWhole.logisticPeaks_above
#print axioms Surpyval.LogisticPeaksWhole.logisticPeaks_ceiling
