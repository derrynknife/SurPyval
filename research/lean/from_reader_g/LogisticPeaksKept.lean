import SurpyvalProofs.LogisticPeaksWhole
open Real Set Filter Topology
namespace Surpyval.LogisticPeaksWhole
open LogisticPeaksRows LogisticPeaksOneShape LogisticPeaksCurves LogisticPeaksCeiling LogisticPeaksTaylor LogisticPeaksEdges
variable {ι : Type*} [Fintype ι]

/-- The same without the ages at which `c` is 0. -/
noncomputable def kept (W : WholeForm ι) : WholeForm ι := { W with A := W.A.filter fun y => W.c y ≠ 0 }

lemma mem_kept {W : WholeForm ι} {y : ℝ} : y ∈ (kept W).A ↔ y ∈ W.A ∧ W.c y ≠ 0 := Finset.mem_filter
lemma kept_mem {W : WholeForm ι} {y : ℝ} (h : y ∈ (kept W).A) : y ∈ W.A ∧ W.c y ≠ 0 := mem_kept.1 h

lemma kept_sum (W : WholeForm ι) (φ : ℝ → ℝ) (h : ∀ y, W.c y = 0 → φ y = 0) : ∑ y ∈ (kept W).A, φ y = ∑ y ∈ W.A, φ y :=
  Finset.sum_filter_of_ne fun y _ hy hc => hy (h y hc)

lemma kept_val (W : WholeForm ι) (b a : ℝ) : (kept W).val b a = W.val b a := by
  have := kept_sum W (fun y => W.c y * soft (a - b * y)) fun y h => by simp [h]
  unfold WholeForm.val; rw [show (kept W).c = W.c from rfl, this]; rfl

lemma kept_c (W : WholeForm ι) : allC (kept W) = allC W := kept_sum W W.c fun _ h => h
lemma kept_cy (W : WholeForm ι) : ∑ y ∈ (kept W).A, W.c y * y = ∑ y ∈ W.A, W.c y * y := kept_sum W (fun y => W.c y * y) fun y h => by simp [h]
lemma kept_down (W : WholeForm ι) : ∑ y ∈ (kept W).A, down (kept W) y = ∑ y ∈ W.A, down W y := kept_sum W (down W) fun y h => by simp [down, h]

lemma kept_fair {W : WholeForm ι} (h : W.Fair) : (kept W).Fair := by
  refine ⟨h.N, h.m, h.d, h.w, h.e, h.V, ?_, h.K⟩
  have := kept_c W; unfold allC at this
  change W.V ≤ _; rw [this]; exact h.C

lemma kept_drop (W : WholeForm ι) (u : ℝ) : drop (kept W) u = drop W u := by
  have := kept_sum W (fun y => W.c y * max (u - y) 0) fun y h => by simp [h]
  unfold drop; rw [show (kept W).c = W.c from rfl, this]; rfl

lemma kept_large (W : WholeForm ι) (τ b1 : ℝ) : largeBound (kept W) τ b1 = largeBound W τ b1 := by
  unfold largeBound; rw [kept_down]; rfl

lemma kept_below (W : WholeForm ι) (b0 A y1 b : ℝ) : belowBound (kept W) b0 A y1 b = belowBound W b0 A y1 b := by
  unfold belowBound; rw [kept_down]; rfl

lemma kept_above (W : WholeForm ι) (b0 A yJ b : ℝ) : aboveBound (kept W) b0 A yJ b = aboveBound W b0 A yJ b := by
  unfold aboveBound; rw [kept_down, kept_c, show (kept W).c = W.c from rfl, kept_cy]; rfl

/-- **Theorem 8** as a fit uses it: an age at which `c` is 0 need not lie between `y1` and `yJ`, nor be looked at for `τ`. -/
theorem logisticPeaks_ceiling_kept {D : ι → AgeRow} (hD : ∀ i, (D i).Legal) {bf af ε b0 b1 A τ y1 yJ : ℝ} (hbf : 0 < bf) (hε : 0 < ε)
    -- no later than the first age that counts, and no earlier than the last
    (hy1 : ∀ y ∈ agesOf D, cOf D y ≠ 0 → y1 ≤ y) (hyJ : ∀ y ∈ agesOf D, cOf D y ≠ 0 → y ≤ yJ) (some : ∃ y ∈ agesOf D, cOf D y ≠ 0)
    -- Theorem 5
    (h0 : 0 < b0) (h01 : b0 ≤ 1) (h5 : smallBound (wholeOf D) b0 < ageLik D bf af)
    -- Theorem 6
    (hb : b0 < b1) (hτ : ∀ y ∈ agesOf D, cOf D y ≠ 0 → drop (wholeOf D) y ≤ τ) (hneg : τ < 0) (hN : (wholeOf D).N / |τ| ≤ b1) (h6 : largeBound (wholeOf D) τ b1 < ageLik D bf af)
    -- Theorem 7, on strips
    (strips : Set Box) (hs : ∀ b, b0 ≤ b → b ≤ b1 → ∃ B ∈ strips, |b - B.b0| ≤ B.h) (h7 : ∀ B ∈ strips, B.h < B.b0 ∧ B.SidesBelow (wholeOf D) A y1 yJ (ageLik D bf af))
    -- Theorem 4, on boxes
    (boxes : Set Box) (hc : ∀ b a, b0 ≤ b → b ≤ b1 → b * y1 - A ≤ a → a ≤ b * yJ + A → ∃ B ∈ boxes, |b - B.b0| ≤ B.h ∧ |a - B.a0| ≤ B.k)
    (h4 : ∀ B ∈ boxes, B.h < B.b0 ∧ (B.CornersBelow (wholeOf D) (ageLik D bf af + ε) ∨ B.ParabolaBelow (wholeOf D) (ageLik D bf af + ε))) :
    (∃ b a, 0 < b ∧ ∀ b' a', 0 < b' → ageLik D b' a' ≤ ageLik D b a) ∧ ∀ b a, 0 < b → ageLik D b a < ageLik D bf af + ε := by
  have hF := wholeOf_fair hD
  set W := wholeOf D with hW
  have hF' := kept_fair hF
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
          rcases logisticPeaks_above hF' hBh hBb (fun y hy => hyJ y (kept_mem hy).1 (kept_mem hy).2) c3 with h | h
          · rw [kept_val, kept_above] at h; exact h.trans_lt (hBs _ (by simp)).2
          · rw [kept_val, kept_above] at h; exact h.trans_lt (hBs _ (by simp)).2
        · rcases logisticPeaks_below hF' hBh hBb (fun y hy => hy1 y (kept_mem hy).1 (kept_mem hy).2) (not_le.mp c2).le with h | h
          · rw [kept_val, kept_below] at h; exact h.trans_lt (hBs _ (by simp)).1
          · rw [kept_val, kept_below] at h; exact h.trans_lt (hBs _ (by simp)).1
      · have h := logisticPeaks_large hF' (some.imp fun y hy => mem_kept.2 hy) (τ := τ)
          (fun y hy => by rw [kept_drop]; exact hτ y (kept_mem hy).1 (kept_mem hy).2) hneg (h0.trans hb) hN (not_le.mp c1).le a
        rw [kept_val, kept_large] at h
        exact h.trans_lt h6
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
#print axioms Surpyval.LogisticPeaksWhole.logisticPeaks_ceiling_kept
