import SurpyvalProofs.StressBest

/-!
# `AcceleratedLife`: what the code has checked when it says "verified"

The part "The fit in hand" at the end of `docs/proofs/additive_distributional.rst`, for a life that is a line in one stress. The code cuts the shares `t` between 0 and 1 into ranges, and has a ceiling on each by Theorems L1 and L2
(`RangeDone`, `LowDone`, `HighDone`). `stress_verified`: if each is at most the level, no answer is above it, and if those next to the two ends are below the fit, there is a best answer.

The ceilings are taken as real numbers: the rounding of the sums, and numbers `s` that add only nearly to 0, are not here.
-/

open Real Set Filter Topology

namespace Surpyval.StressCovered

open SpreadLaws SpreadCeiling StressLine StressBest

variable {ι : Type*} [Fintype ι]

/-- The ceiling of Theorem L1 from numbers `s`, with ceilings `P` for their rows, and a `K0` that `K` is never below: it is at most `M`. -/
def CeilingAt (L : SpreadLaw) (D : StressData ι) (held : Prop) (M K0 : ℝ) (s : ι → ℝ) : Prop :=
  ∑ i, D.n i * s i = 0 ∧ ∃ P : ι → ℝ, (∀ i, Caps (L.add (D.known i)) (s i) (P i)) ∧
    ((¬ held ∧ 0 < K0 ∧ D.R * log (D.R / K0) - D.R + ∑ i, D.n i * P i ≤ M) ∨ (held ∧ ∑ i, D.n i * P i - K0 ≤ M))

/-- The check of a range `t1 ≤ t ≤ t2` inside `(0, 1)`: `K0` is the smaller of the two values of Theorem L2 at the ends, or less, each tangent being taken at some place in `(0, 1)`. -/
def RangeDone (L : SpreadLaw) (D : StressData ι) (held : Prop) (M t1 t2 : ℝ) : Prop :=
  0 < t1 ∧ t2 < 1 ∧ ∃ s τ K0, (∀ w, 0 < τ w ∧ τ w < 1) ∧ K0 ≤ min (mended D s (withTangents D s τ) t1) (mended D s (withTangents D s τ) t2) ∧ CeilingAt L D held M K0 s

/-- The check of the range next to 0, `0 < t ≤ t2`. -/
def LowDone (L : SpreadLaw) (D : StressData ι) (held : Prop) (M t2 : ℝ) : Prop :=
  t2 < 1 ∧ ∃ s τ K0, (∀ w, 0 < τ w ∧ τ w < 1) ∧ qAt D s 1 ≤ 0 ∧ K0 ≤ min (mended D s (withHeld D s τ 1 t2) 0) (mended D s (withHeld D s τ 1 t2) t2) ∧ CeilingAt L D held M K0 s

/-- The check of the range next to 1, `t1 ≤ t < 1`. -/
def HighDone (L : SpreadLaw) (D : StressData ι) (held : Prop) (M t1 : ℝ) : Prop :=
  0 < t1 ∧ ∃ s τ K0, (∀ w, 0 < τ w ∧ τ w < 1) ∧ qAt D s 0 ≤ 0 ∧ K0 ≤ min (mended D s (withHeld D s τ 0 t1) t1) (mended D s (withHeld D s τ 0 t1) 1) ∧ CeilingAt L D held M K0 s

/-- Where `K` is not below `K0` the ceiling holds. -/
lemma CeilingAt.below {L : SpreadLaw} {D : StressData ι} (hD : D.Legal) {held : Prop} {M K0 : ℝ} {s : ι → ℝ} (h : CeilingAt L D held M K0 s) {t : ℝ} (hK : K0 ≤ K D s t) {a b : ℝ} (hb : 0 < b) (h1 : held → b = 1) :
    tLik L D t a b ≤ M := by
  obtain ⟨hs, P, hP, ⟨-, h0, hM⟩ | ⟨hh, hM⟩⟩ := h
  · have h2 := stress_ceiling L hD hP hs (h0.trans_le hK) (a := a) hb
    have hR := stress_R_pos hD
    have h3 : log (D.R / K D s t) ≤ log (D.R / K0) := log_le_log (div_pos hR (h0.trans_le hK)) (div_le_div_of_nonneg_left hR.le h0 hK)
    linarith [mul_le_mul_of_nonneg_left h3 hR.le]
  · rw [h1 hh]
    linarith [stress_ceiling_held L hD hP hs t a]

lemma RangeDone.below {L : SpreadLaw} {D : StressData ι} (hD : D.Legal) {held : Prop} {M t1 t2 : ℝ} (h : RangeDone L D held M t1 t2) {t : ℝ} (ht1 : t1 ≤ t) (ht2 : t ≤ t2) {a b : ℝ} (hb : 0 < b) (h1 : held → b = 1) :
    tLik L D t a b ≤ M := by
  obtain ⟨h0, h2, s, τ, K0, hτ, hK, hc⟩ := h
  exact hc.below hD (hK.trans (stress_range hD s hτ h0 h2 ht1 ht2)) hb h1

lemma LowDone.below {L : SpreadLaw} {D : StressData ι} (hD : D.Legal) {held : Prop} {M t2 : ℝ} (h : LowDone L D held M t2) {t : ℝ} (ht1 : 0 < t) (ht2 : t ≤ t2) {a b : ℝ} (hb : 0 < b) (h1 : held → b = 1) :
    tLik L D t a b ≤ M := by
  obtain ⟨h2, s, τ, K0, hτ, hq, hK, hc⟩ := h
  exact hc.below hD (hK.trans (stress_range_low hD s hτ hq h2 ht1 ht2)) hb h1

lemma HighDone.below {L : SpreadLaw} {D : StressData ι} (hD : D.Legal) {held : Prop} {M t1 : ℝ} (h : HighDone L D held M t1) {t : ℝ} (ht1 : t1 ≤ t) (ht2 : t < 1) {a b : ℝ} (hb : 0 < b) (h1 : held → b = 1) :
    tLik L D t a b ≤ M := by
  obtain ⟨h0, s, τ, K0, hτ, hq, hK, hc⟩ := h
  exact hc.below hD (hK.trans (stress_range_high hD s hτ hq h0 ht1 ht2)) hb h1

/-- **The fit in hand** of additive_distributional.rst, for `AcceleratedLife` with a life on a line. Let the ranges of the code next to 0 and to 1 have ceilings at most `lo`, and those between, which cover the rest, at most `lvl + δ`, with `lo < lvl`, `δ ≥ 0`, and `lvl` the
log-likelihood of the fit. Then no answer is more than `δ` higher than the fit. -/
theorem stress_verified (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) (held : Prop) {t1 t2 lo lvl δ : ℝ} (hlo : lo < lvl) (hδ : 0 ≤ δ) (hlow : LowDone L D held lo t1) (hhigh : HighDone L D held lo t2) {ranges : List (ℝ × ℝ)}
    (hcover : ∀ t, t1 ≤ t → t ≤ t2 → ∃ x ∈ ranges, x.1 ≤ t ∧ t ≤ x.2) (hdone : ∀ x ∈ ranges, RangeDone L D held (lvl + δ) x.1 x.2) :
    ∀ α0 α1 b, Member held α0 α1 b → lifeLik L D α0 α1 b ≤ lvl + δ := by
  intro α0 α1 b hm
  obtain ⟨ht, e⟩ := life_t' L hD (b := b) hm.1 hm.2.1
  rw [e]
  rcases le_or_gt (α1 / (α0 + α1)) t1 with h1 | h1
  · linarith [hlow.below hD ht.1 h1 (a := b * log (α0 + α1)) hm.2.2.1 hm.2.2.2]
  rcases le_or_gt t2 (α1 / (α0 + α1)) with h2 | h2
  · linarith [hhigh.below hD h2 ht.2 (a := b * log (α0 + α1)) hm.2.2.1 hm.2.2.2]
  · obtain ⟨x, hx, x1, x2⟩ := hcover _ h1.le h2.le
    exact (hdone x hx).below hD x1 x2 hm.2.2.1 hm.2.2.2

/-- What else the same checks give, by Theorem L3: a best answer, if each `s` is a slope that its row has somewhere (the code takes the slopes at a point, made level). -/
theorem stress_exists_checked (L : SpreadLaw) {D : StressData ι} (hD : D.Legal) (held : Prop) {t1 t2 lo : ℝ} (ht1 : 0 < t1) (ht2 : t2 < 1) (hlow : LowDone L D held lo t1) (hhigh : HighDone L D held lo t2)
    (hfit : ∃ α0 α1 b, Member held α0 α1 b ∧ lo < lifeLik L D α0 α1 b) {ranges : List (ℝ × ℝ × (ι → ℝ))} (hcover : ∀ t, t1 ≤ t → t ≤ t2 → ∃ x ∈ ranges, x.1 ≤ t ∧ t ≤ x.2.1)
    (hdone : ∀ x ∈ ranges, 0 < x.1 ∧ x.2.1 < 1 ∧ (∀ i, ∃ z, L.slope (D.known i) z = x.2.2 i) ∧ ∑ i, D.n i * x.2.2 i = 0 ∧ ∃ τ : ℝ → ℝ, (∀ w, 0 < τ w ∧ τ w < 1) ∧
      (¬ held → 0 < min (mended D x.2.2 (withTangents D x.2.2 τ) x.1) (mended D x.2.2 (withTangents D x.2.2 τ) x.2.1))) : ∃ α0 α1 b, IsStressBest L D held α0 α1 b := by
  refine stress_best_from_ceilings L hD held ht1 ht2 hfit (fun t a b h1 h2 hb h => hlow.below hD h1 h2 hb h) (fun t a b h1 h2 hb h => hhigh.below hD h1 h2 hb h) hcover fun x hx => ?_
  obtain ⟨h1, h2, h3, h4, τ, hτ, h5⟩ := hdone x hx
  exact ⟨h3, h4, fun hh t a1 a2 _ _ => (h5 hh).trans_le (stress_range hD x.2.2 hτ h1 h2 a1 a2)⟩

end Surpyval.StressCovered

#print axioms Surpyval.StressCovered.stress_verified
#print axioms Surpyval.StressCovered.stress_exists_checked
