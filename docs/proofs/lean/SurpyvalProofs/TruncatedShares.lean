import SurpyvalProofs.TruncatedFour
import SurpyvalProofs.TruncatedTouch

/-!
# Zeros and a limited share

**Theorem 19** of `docs/proofs/truncated.rst`.

A share `w0` of the units fails at 0, before every age, a share `wi` never, and `w = 1 - w0 - wi > 0` by the
law. In SurPyval `w0` is `f0` (`zi=True`), `wi` is `1 - p` (`lfp=True`), and `ff = f0 + (p - f0) F`, which is
`w0 + w F`. A row is a unit that failed at 0 (`zero`), in a window from the start, or a row above 0.

* `truncated_zeros_split`, `truncated_zeros_best_iff` (**Theorem 19**): with zeros alone, no unit only found failed and no window from
  the start with an upper limit, the share and the law come apart.
* `limited_cancels`: with an upper limit on every window a limited share changes nothing.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedShares

open TruncatedDefinitions TruncatedGather TruncatedRates TruncatedOneTime TruncatedLosses TruncatedEnough TruncatedFour

/-- A row of data that can have zeros. -/
inductive ShareRow where
  /-- `n` units that failed at 0, in a window from the start to `r` -/
  | zero (r : EReal) (n : ℝ)
  /-- a row above 0 -/
  | above (row : LineRow)

def ShareRow.Legal : ShareRow → Prop
  | .zero r n => 0 < n ∧ ⊥ < r
  | .above row => row.Legal

/-- The shares that fail at 0 and never. -/
structure Shares where
  w0 : ℝ
  wi : ℝ

/-- The share that fails by the law. -/
def Shares.w (s : Shares) : ℝ := 1 - s.w0 - s.wi

open Classical in
/-- The chance of a range. One that starts with the window from the start holds 0, and one without an end holds *never*. -/
noncomputable def chanceS (L : Law) (a b : ℝ) (s : Shares) (p q : EReal) : ℝ :=
  s.w * L.chance a b p q + (if p = ⊥ then s.w0 else 0) + (if q = ⊤ then s.wi else 0)

noncomputable def seenS (L : Law) (a b : ℝ) (s : Shares) : LineSeen → ℝ
  | .at y => s.w * L.dens a b y
  | .within p q => chanceS L a b s p q

/-- What a row adds to the log-likelihood. -/
noncomputable def addS (L : Law) (a b : ℝ) (s : Shares) : ShareRow → ℝ
  | .zero r n => n * (log s.w0 - log (chanceS L a b s ⊥ r))
  | .above row => row.n * (log (seenS L a b s row.seen) - log (chanceS L a b s row.l row.r))

noncomputable def likS {ι : Type*} [Fintype ι] (L : Law) (D : ι → ShareRow) (a b : ℝ) (s : Shares) : ℝ := ∑ i, addS L a b s (D i)

variable {L : Law} {ι : Type*} [Fintype ι] {D : ι → ShareRow}

/-- The shares that a fit can have: `zi` and `lfp` say which are free, and with a zero in the data the share of zeros is above 0
(the likelihood is 0 without it). -/
structure Allowed (D : ι → ShareRow) (zi lfp : Bool) (s : Shares) : Prop where
  low0 : 0 ≤ s.w0
  lowi : 0 ≤ s.wi
  rest : 0 < s.w
  fixed0 : zi = false → s.w0 = 0
  fixedi : lfp = false → s.wi = 0
  zeros : (∃ i r n, D i = .zero r n) → 0 < s.w0

/-- A highest point: the law and the shares. -/
def IsBestS (L : Law) (D : ι → ShareRow) (zi lfp : Bool) (a b : ℝ) (s : Shares) : Prop :=
  0 < a ∧ Allowed D zi lfp s ∧ ∀ a' b' s', 0 < a' → Allowed D zi lfp s' → likS L D a' b' s' ≤ likS L D a b s

/-! ## Chances -/

lemma chanceS_pos {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (h0 : 0 ≤ s.w0) (hi : 0 ≤ s.wi) (hw : 0 < s.w) {p q : EReal} (h : p < q) :
    0 < chanceS L a b s p q := by
  have := mul_pos hw (L.chance_pos ha b h)
  unfold chanceS; split_ifs <;> linarith

lemma chanceS_mono {a : ℝ} (ha : 0 < a) (b : ℝ) {s : Shares} (h0 : 0 ≤ s.w0) (hi : 0 ≤ s.wi) (hw : 0 < s.w) {p q l r : EReal} (h1 : l ≤ p) (h2 : q ≤ r) :
    chanceS L a b s p q ≤ chanceS L a b s l r := by
  have := mul_le_mul_of_nonneg_left (L.chance_mono ha b h1 h2) hw.le
  have e1 : (if p = ⊥ then s.w0 else 0) ≤ if l = ⊥ then s.w0 else 0 := by
    split_ifs with c1 c2
    · exact le_rfl
    · exact absurd (le_bot_iff.mp (c1 ▸ h1)) c2
    · exact h0
    · exact le_rfl
  have e2 : (if q = ⊤ then s.wi else 0) ≤ if r = ⊤ then s.wi else 0 := by
    split_ifs with c1 c2
    · exact le_rfl
    · exact absurd (top_le_iff.mp (c1 ▸ h2)) c2
    · exact hi
    · exact le_rfl
  unfold chanceS; linarith

/-! ## Theorem 19 -/

section Zeros

open Classical in
/-- The weight of the zeros. -/
noncomputable def zeroWeight (D : ι → ShareRow) : ℝ := ∑ i, match D i with | .zero _ n => n | .above _ => 0

open Classical in
/-- The weight of the other units that were watched from the start. -/
noncomputable def startedWeight (D : ι → ShareRow) : ℝ := ∑ i, match D i with | .zero _ _ => 0 | .above row => if row.l = ⊥ then row.n else 0

/-- The log-likelihood of the rows above 0, without the shares. -/
noncomputable def likAbove (L : Law) (D : ι → ShareRow) (a b : ℝ) : ℝ := ∑ i, match D i with | .zero _ _ => 0 | .above row => L.add a b row

/-- What Theorem 19 asks: no window from the start has an upper limit, and no unit is only found failed. -/
structure Apart (D : ι → ShareRow) : Prop where
  legal : ∀ i, (D i).Legal
  zeros : ∀ i r n, D i = .zero r n → r = ⊤
  open_end : ∀ i row, D i = .above row → row.l = ⊥ → row.r = ⊤
  running : ∀ i row, D i = .above row → row.starts ≠ ⊥

/-- **Theorem 19: the share of zeros and the law come apart.** -/
theorem truncated_zeros_split (h : Apart D) {a b f0 : ℝ} (ha : 0 < a) (h1 : f0 < 1) :
    likS L D a b ⟨f0, 0⟩ = zeroWeight D * log f0 + startedWeight D * log (1 - f0) + likAbove L D a b := by
  have hw : (⟨f0, 0⟩ : Shares).w = 1 - f0 := by simp [Shares.w]
  have hw0 : 0 < 1 - f0 := by linarith
  unfold likS zeroWeight startedWeight likAbove
  rw [Finset.sum_mul, Finset.sum_mul, ← Finset.sum_add_distrib, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have whole : chanceS L a b ⟨f0, 0⟩ ⊥ ⊤ = 1 := by simp [chanceS, hw, Law.chance]
  cases e : D i with
  | zero r n =>
    obtain rfl := h.zeros i r n e
    simp only [addS, whole, log_one]; ring
  | above row =>
    have hl : row.Legal := by have := h.legal i; rwa [e] at this
    have o := h.open_end i row e
    have g := h.running i row e
    obtain ⟨o1, o2, o3, o4⟩ := legal_order hl
    -- the law's part of what is known
    have hseen : seenS L a b ⟨f0, 0⟩ row.seen = (1 - f0) * L.seen a b row.seen := by
      revert g; obtain ⟨seen, l, r, n⟩ := row
      intro g
      cases seen with
      | «at» y => simp only [seenS, hw, Law.seen]
      | within p q =>
        have : p ≠ ⊥ := g
        simp [seenS, chanceS, hw, this, Law.seen]
    have pseen : 0 < L.seen a b row.seen := by
      cases es : row.seen with
      | «at» y => exact L.dens_pos ha b y
      | within p q => exact L.chance_pos ha b (o4 p q es)
    simp only [addS, hseen]
    rw [log_mul hw0.ne' pseen.ne']
    by_cases c : row.l = ⊥
    · have w1 : chanceS L a b ⟨f0, 0⟩ row.l row.r = 1 := by rw [c, o c]; exact whole
      have w2 : L.chance a b row.l row.r = 1 := by rw [c, o c]; simp [Law.chance]
      simp only [w1, Law.add, w2, log_one]
      rw [ite_eq_left c]; ring
    · have hlr : row.l < row.r := by
        revert hl; obtain ⟨seen, l, r, n⟩ := row
        intro hl
        cases seen with
        | «at» y => exact hl.2.1.trans_le hl.2.2
        | within p q => exact (hl.2.1.trans_lt hl.2.2.1).trans_le hl.2.2.2
      have w1 : chanceS L a b ⟨f0, 0⟩ row.l row.r = (1 - f0) * L.chance a b row.l row.r := by simp [chanceS, hw, c]
      simp only [w1, Law.add, c, ite_false]
      rw [log_mul hw0.ne' (L.chance_pos ha b hlr).ne']; ring

/-- The best share: the weight of the zeros over that of all units watched from the start. -/
lemma best_f0 {Z W : ℝ} (hZ : 0 ≤ Z) (hW : 0 < W) {f : ℝ} (h0 : 0 ≤ f) (h1 : f < 1) (hz : 0 < Z → 0 < f) :
    Z * log f + W * log (1 - f) ≤ Z * log (Z / (Z + W)) + W * log (1 - Z / (Z + W)) ∧
      (f ≠ Z / (Z + W) → Z * log f + W * log (1 - f) < Z * log (Z / (Z + W)) + W * log (1 - Z / (Z + W))) := by
  rcases hZ.eq_or_lt with rfl | hZ
  · simp only [zero_div, zero_mul, zero_add, sub_zero, log_one, mul_zero]
    refine ⟨mul_nonpos_of_nonneg_of_nonpos hW.le (log_nonpos (by linarith) (by linarith)), fun hne => ?_⟩
    exact mul_neg_of_pos_of_neg hW (log_neg (by linarith) (by have := lt_of_le_of_ne h0 (Ne.symm hne); linarith))
  · have := TruncatedTouch.split_best hZ hW (hz hZ) h1
    have e : 1 - Z / (Z + W) = W / (Z + W) := by have : Z + W ≠ 0 := by positivity
                                                 field_simp; ring
    rw [e]; exact this

lemma zeroWeight_pos_iff (h : ∀ i, (D i).Legal) : 0 ≤ zeroWeight D ∧ (0 < zeroWeight D ↔ ∃ i r n, D i = .zero r n) := by
  classical
  have g : ∀ i, 0 ≤ (match D i with | .zero _ n => n | .above _ => 0 : ℝ) := fun i => by
    have := h i
    cases e : D i with
    | zero r n => rw [e] at this; exact this.1.le
    | above row => exact le_rfl
  refine ⟨Finset.sum_nonneg fun i _ => g i, fun hp => ?_, fun ⟨i, r, n, e⟩ => ?_⟩
  · obtain ⟨i, -, hi⟩ := Finset.exists_ne_zero_of_sum_ne_zero hp.ne'
    cases e : D i with
    | zero r n => exact ⟨i, r, n, e⟩
    | above row => simp [e] at hi
  · refine Finset.sum_pos' (fun i _ => g i) ⟨i, Finset.mem_univ i, ?_⟩
    have := h i
    rw [e] at this ⊢; exact this.1

/-- **Theorem 19.** With some unit above 0 that was watched from the start: a member is a highest point exactly if its law is one for the
rows above 0 alone, and its share of zeros is the weight of the zeros over that of the units watched from the start. -/
theorem truncated_zeros_best_iff (h : Apart D) (hW : 0 < startedWeight D) {a b f0 : ℝ} (ha : 0 < a) (hs : Allowed D true false ⟨f0, 0⟩) :
    IsBestS L D true false a b ⟨f0, 0⟩ ↔
      (∀ a' b', 0 < a' → likAbove L D a' b' ≤ likAbove L D a b) ∧ f0 = zeroWeight D / (zeroWeight D + startedWeight D) := by
  obtain ⟨hZ, hZ'⟩ := zeroWeight_pos_iff h.legal
  set Z := zeroWeight D with eZ
  set W := startedWeight D with eW
  have range : ∀ s, Allowed D true false s → s = ⟨s.w0, 0⟩ ∧ 0 ≤ s.w0 ∧ s.w0 < 1 ∧ (0 < Z → 0 < s.w0) := fun s hs => by
    have e : s.wi = 0 := hs.fixedi rfl
    refine ⟨by cases s; simp_all, hs.low0, ?_, fun hz => hs.zeros (hZ'.mp hz)⟩
    have := hs.rest; simp only [Shares.w, e] at this; linarith
  have best : Allowed D true false ⟨Z / (Z + W), 0⟩ := by
    have p : 0 < Z + W := by linarith
    refine ⟨by positivity, le_rfl, ?_, by simp, fun _ => rfl, fun hz => div_pos (hZ'.mpr hz) p⟩
    have : Z / (Z + W) < 1 := (div_lt_one p).mpr (by linarith)
    simp only [Shares.w]; linarith
  have r0 := range _ hs
  have r1 := range _ best
  constructor
  · rintro ⟨-, -, hb⟩
    constructor
    · intro a' b' ha'
      have := hb a' b' _ ha' hs
      rw [truncated_zeros_split h ha' r0.2.2.1, truncated_zeros_split h ha r0.2.2.1] at this
      linarith
    · by_contra hne
      have := hb a b _ ha best
      rw [truncated_zeros_split h ha r1.2.2.1, truncated_zeros_split h ha r0.2.2.1] at this
      have := (best_f0 hZ hW r0.2.1 r0.2.2.1 r0.2.2.2).2 hne
      simp only [← eZ, ← eW] at *
      linarith
  · rintro ⟨h1, rfl⟩
    refine ⟨ha, hs, fun a' b' s' ha' hs' => ?_⟩
    obtain ⟨e, g0, g1, g2⟩ := range s' hs'
    rw [e, truncated_zeros_split h ha' g1, truncated_zeros_split h ha r1.2.2.1]
    have := (best_f0 hZ hW g0 g1 g2).1
    have := h1 a' b' ha'
    simp only [← eZ, ← eW] at *
    linarith

/-- So there is a highest point with zeros exactly if there is one for the rows above 0. -/
theorem zeros_exists_iff (h : Apart D) (hW : 0 < startedWeight D) :
    (∃ a b s, IsBestS L D true false a b s) ↔ ∃ a b, 0 < a ∧ ∀ a' b', 0 < a' → likAbove L D a' b' ≤ likAbove L D a b := by
  constructor
  · rintro ⟨a, b, s, hb⟩
    have e : s = ⟨s.w0, 0⟩ := by have := hb.2.1.fixedi rfl; cases s; simp_all
    rw [e] at hb
    exact ⟨a, b, hb.1, ((truncated_zeros_best_iff h hW hb.1 hb.2.1).mp hb).1⟩
  · rintro ⟨a, b, ha, hb⟩
    obtain ⟨hZ, hZ'⟩ := zeroWeight_pos_iff h.legal
    have p : 0 < zeroWeight D + startedWeight D := by linarith
    have best : Allowed D true false ⟨zeroWeight D / (zeroWeight D + startedWeight D), 0⟩ := by
      refine ⟨by positivity, le_rfl, ?_, by simp, fun _ => rfl, fun hz => div_pos (hZ'.mpr hz) p⟩
      have : zeroWeight D / (zeroWeight D + startedWeight D) < 1 := (div_lt_one p).mpr (by linarith)
      simp only [Shares.w]; linarith
    exact ⟨a, b, _, (truncated_zeros_best_iff h hW ha best).mpr ⟨hb, rfl⟩⟩

/-- **Theorem 19, its last words, first.** Zeros, and no other unit that was watched from the start: no member is the highest, as a larger share of zeros is always better. -/
theorem zeros_all_failed (h : Apart D) (hZ : 0 < zeroWeight D) (hW : startedWeight D = 0) : ¬ ∃ a b s, IsBestS L D true false a b s := by
  rintro ⟨a, b, s, ha, hs, hb⟩
  have e : s = ⟨s.w0, 0⟩ := by have := hs.fixedi rfl; cases s; simp_all
  have h0 : 0 < s.w0 := hs.zeros ((zeroWeight_pos_iff h.legal).2.mp hZ)
  have h1 : s.w0 < 1 := by have := hs.rest; rw [e] at this; simp only [Shares.w] at this; linarith
  have A : Allowed D true false ⟨(1 + s.w0) / 2, 0⟩ := ⟨by simp only; linarith, le_rfl, by simp only [Shares.w]; linarith, by simp, fun _ => rfl, fun _ => by simp only; linarith⟩
  have := hb a b _ ha A
  rw [e, truncated_zeros_split h ha h1, truncated_zeros_split h ha (by linarith), hW] at this
  have := mul_lt_mul_of_pos_left (log_lt_log h0 (show s.w0 < (1 + s.w0) / 2 by linarith)) hZ
  linarith

/-- **Theorem 19, its last words, second.** No unit at all watched from the start, so no zeros either: the share is in no row, and every share is as good as any other. -/
theorem zeros_no_matter (h : Apart D) (hZ : zeroWeight D = 0) (hW : startedWeight D = 0) {a b f0 : ℝ} (ha : 0 < a) (h1 : f0 < 1) : likS L D a b ⟨f0, 0⟩ = likAbove L D a b := by
  rw [truncated_zeros_split h ha h1, hZ, hW]; ring

end Zeros

/-- **A limited share where every window has an upper limit:** it cancels, so every share is as good as any other. -/
theorem limited_cancels (hr : ∀ i, ∃ row, D i = .above row ∧ row.Legal ∧ row.r ≠ ⊤) {a b wi wi' : ℝ} (ha : 0 < a) (h : wi < 1) (h' : wi' < 1) :
    likS L D a b ⟨0, wi⟩ = likS L D a b ⟨0, wi'⟩ := by
  have key : ∀ v, v < 1 → likS L D a b ⟨0, v⟩ = likAbove L D a b := fun v hv => by
    refine Finset.sum_congr rfl fun i _ => ?_
    obtain ⟨row, e, hl, hrow⟩ := hr i
    obtain ⟨o1, o2, o3, o4⟩ := legal_order hl
    have hw : (⟨0, v⟩ : Shares).w = 1 - v := by simp [Shares.w]
    have hw0 : 0 < 1 - v := by linarith
    have hstop : row.stops ≠ ⊤ := fun c => hrow (top_le_iff.mp (c ▸ o3))
    have hlr : row.l < row.r := by
      revert hl; obtain ⟨seen, l, r, n⟩ := row
      intro hl
      cases seen with
      | «at» y => exact hl.2.1.trans_le hl.2.2
      | within p q => exact (hl.2.1.trans_lt hl.2.2.1).trans_le hl.2.2.2
    have w1 : chanceS L a b ⟨0, v⟩ row.l row.r = (1 - v) * L.chance a b row.l row.r := by simp [chanceS, hw, hrow]
    have hseen : seenS L a b ⟨0, v⟩ row.seen = (1 - v) * L.seen a b row.seen := by
      revert hstop; obtain ⟨seen, l, r, n⟩ := row
      intro g
      cases seen with
      | «at» y => simp only [seenS, hw, Law.seen]
      | within p q =>
        have : q ≠ ⊤ := g
        simp [seenS, chanceS, hw, this, Law.seen]
    have pseen : 0 < L.seen a b row.seen := by
      cases es : row.seen with
      | «at» y => exact L.dens_pos ha b y
      | within p q => exact L.chance_pos ha b (o4 p q es)
    simp only [e, addS, Law.add, w1, hseen]
    rw [log_mul hw0.ne' pseen.ne', log_mul hw0.ne' (L.chance_pos ha b hlr).ne']; ring
  rw [key wi h, key wi' h']

end Surpyval.TruncatedShares

#print axioms Surpyval.TruncatedShares.truncated_zeros_split
#print axioms Surpyval.TruncatedShares.truncated_zeros_best_iff
#print axioms Surpyval.TruncatedShares.zeros_exists_iff
#print axioms Surpyval.TruncatedShares.limited_cancels
#print axioms Surpyval.TruncatedShares.zeros_all_failed
#print axioms Surpyval.TruncatedShares.zeros_no_matter
