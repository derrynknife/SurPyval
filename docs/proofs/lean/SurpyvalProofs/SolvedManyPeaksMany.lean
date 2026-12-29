import SurpyvalProofs.SolvedManyPeaksWeibull

/-!
# A piece that holds a high top is short

The first half of Theorem 2 (c) of `docs/proofs/solved_many_peaks.rst`, for any curve: with the ceilings of Lemma 1 a piece whose ceiling is at most `L + ε` cannot hold two
tops within `ε` of `L` with a valley lower than `L - 17 ε` between them (`one_top`). So where there are `K` such tops the method looks at `K` pieces at least before it
stops (`looks_at_least`). The data are in `SolvedManyPeaksLevel.lean`.
-/

open Set Filter Topology

namespace Surpyval.SolvedManyPeaksMany

open SolvedManyPeaksMethod SolvedManyPeaksLooks SolvedManyPeaksCeiling

variable {f d : ℝ → ℝ}

/-- The ceilings are those of Lemma 1: `ℓ*(m) + |slope| h + C h ^ 2 / 2`, with a `C` for the piece with which the curve is within `C (b - m) ^ 2 / 2` of its tangents there. -/
def OfLemma1 (f d : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (b₀ B : ℝ) : Prop :=
  ∀ x y, b₀ ≤ x → x < y → y ≤ B → ∃ C, 0 ≤ C ∧ U x y = ceiling f d C x y ∧ ∀ m ∈ Icc x y, ∀ b ∈ Icc x y, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2

/-- The ceiling of a piece is above a shape on it with the slope 0 by a quarter of `C h ^ 2` at least, and no point of the piece is lower than that shape by more than
`2 C h ^ 2`. -/
lemma top_on_piece {C x y t : ℝ} (hC : 0 ≤ C) (hf : ∀ m ∈ Icc x y, ∀ b ∈ Icc x y, |f b - (f m + d m * (b - m))| ≤ C / 2 * (b - m) ^ 2) (hxy : x < y) (ht : t ∈ Icc x y) (h0 : d t = 0) :
    f t + C / 4 * ((y - x) / 2) ^ 2 ≤ ceiling f d C x y ∧ ∀ b ∈ Icc x y, f t - 2 * C * ((y - x) / 2) ^ 2 ≤ f b := by
  set m := (x + y) / 2 with hm
  set w := (y - x) / 2 with hw
  have w0 : 0 < w := by linarith
  have hx : x = m - w := by linarith
  have hy : y = m + w := by linarith
  have mm : m ∈ Icc x y := ⟨by linarith, by linarith⟩
  constructor
  · -- the shape half way between the middle and the top
    have hz : (m + t) / 2 ∈ Icc x y := ⟨by linarith [ht.1, mm.1], by linarith [ht.2, mm.2]⟩
    have h₁ := (abs_le.mp (hf t ht _ hz)).1
    have h₂ := (abs_le.mp (hf m mm _ hz)).2
    rw [h0, zero_mul, add_zero] at h₁
    have e₁ : (m + t) / 2 - t = -((t - m) / 2) := by ring
    have e₂ : (m + t) / 2 - m = (t - m) / 2 := by ring
    rw [e₁, neg_sq] at h₁
    rw [e₂] at h₂
    have a : |t - m| ≤ w := abs_le.mpr ⟨by linarith [ht.1], by linarith [ht.2]⟩
    have h₃ : d m * ((t - m) / 2) ≤ |d m| * w := by
      have : d m * ((t - m) / 2) ≤ |d m| * (|t - m| / 2) := by
        calc _ ≤ |d m * ((t - m) / 2)| := le_abs_self _
          _ = _ := by rw [abs_mul, abs_div, abs_two]
      have := mul_le_mul_of_nonneg_left (show |t - m| / 2 ≤ w by linarith [abs_nonneg (t - m)]) (abs_nonneg (d m))
      linarith
    have h₄ : C * (t - m) ^ 2 ≤ C * w ^ 2 := by rw [← sq_abs (t - m)]; gcongr
    simp only [ceiling, ← hm, ← hw]
    nlinarith
  · intro b hb
    have h₁ := (abs_le.mp (hf t ht b hb)).1
    rw [h0, zero_mul, add_zero] at h₁
    have a : |b - t| ≤ 2 * w := abs_le.mpr ⟨by linarith [hb.1, ht.2], by linarith [hb.2, ht.1]⟩
    have h₄ : C * (b - t) ^ 2 ≤ C * (2 * w) ^ 2 := by rw [← sq_abs (b - t)]; gcongr
    nlinarith

/-- **A piece with a ceiling of at most `L + ε` does not hold two high tops** with a valley between them. -/
theorem one_top {U : ℝ → ℝ → ℝ} {b₀ B L ε x y t t' z : ℝ} (hU : OfLemma1 f d U b₀ B) (hx : b₀ ≤ x) (hxy : x < y) (hy : y ≤ B) (hle : U x y ≤ L + ε) (ht : t ∈ Icc x y)
    (ht' : t' ∈ Icc x y) (h0 : d t = 0) (high : L - ε ≤ f t) (hz : z ∈ Icc t t') (low : f z < L - 17 * ε) : False := by
  obtain ⟨C, hC, e, hf⟩ := hU x y hx hxy hy
  obtain ⟨h₁, h₂⟩ := top_on_piece hC hf hxy ht h0
  have := h₂ z ⟨ht.1.trans hz.1, hz.2.trans ht'.2⟩
  rw [e] at hle
  linarith

/-- **As many looks as such tops.** The rounds are those on the stretch from `b₀` to `B`, `s 0` to `s N`, and after the looks at `s N`, which give `H`, every piece left has a
ceiling of at most `H + ε`, so that the method stops. If there are `K` shapes `t 0 < t 1 < ...` on the stretch with the slope 0 and values of `L - ε` or more, and between
each two neighbours a shape `z` with a value below `L - 17 ε`, then at least `K` pieces were looked at. -/
theorem looks_at_least {U : ℝ → ℝ → ℝ} {b₀ B L ε H : ℝ} {s : ℕ → State} {N K : ℕ} (hB : b₀ < B) (hU : OfLemma1 f d U b₀ B) (hR : Rounds f U b₀ B L s N) (hH : H ≤ L) (hε : 0 < ε)
    (hstop : ∀ p ∈ kept U (s N) H, U p.1 p.2 ≤ H + ε) {t z : ℕ → ℝ} (ht : ∀ i < K, t i ∈ Icc b₀ B ∧ d (t i) = 0 ∧ L - ε ≤ f (t i))
    (hz : ∀ i, i + 1 < K → z i ∈ Icc (t i) (t (i + 1)) ∧ f (z i) < L - 17 * ε) : K ≤ ∑ k ∈ Finset.range (N + 1), (s k).pieces.length := by
  classical
  have inside : ∀ k ≤ N, ∀ p ∈ (s k).pieces, b₀ ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ B := fun k hk p hp => by
    obtain ⟨h₁, h₂, h₃, -⟩ := mem_level hB ((hR.sub hk).subset hp); exact ⟨h₁, h₂, h₃⟩
  -- each top is in a piece looked at with a low ceiling
  have found : ∀ i < K, ∃ q : (_ : ℕ) × (ℝ × ℝ), q.1 ≤ N ∧ q.2 ∈ (s q.1).pieces ∧ t i ∈ Icc q.2.1 q.2.2 ∧ U q.2.1 q.2.2 ≤ L + ε := fun i hi => by
    obtain ⟨hti, -, -⟩ := ht i hi
    have key : ∀ k ≤ N, (∃ q : (_ : ℕ) × (ℝ × ℝ), q.1 ≤ N ∧ q.2 ∈ (s q.1).pieces ∧ t i ∈ Icc q.2.1 q.2.2 ∧ U q.2.1 q.2.2 ≤ L + ε) ∨ ∃ p ∈ (s k).pieces, t i ∈ Icc p.1 p.2 := fun k => by
      induction k with
      | zero => exact fun _ => Or.inr ⟨(b₀, B), by rw [hR.one]; simp, hti⟩
      | succ k ih =>
        intro hk
        rcases ih (by omega) with c | ⟨p, hp, hpt⟩
        · exact Or.inl c
        · obtain ⟨H', -, e, -, -, e'⟩ := hR.goes k (by omega)
          by_cases hkeep : p ∈ kept U (s k) H'
          · refine Or.inr ?_
            rw [e']
            rcases le_total (t i) (mid p) with c | c
            · exact ⟨(p.1, mid p), List.mem_flatMap.mpr ⟨p, hkeep, by simp [halves]⟩, hpt.1, c⟩
            · exact ⟨(mid p, p.2), List.mem_flatMap.mpr ⟨p, hkeep, by simp [halves]⟩, c, hpt.2⟩
          · refine Or.inl ⟨⟨k, p⟩, by simp only; omega, hp, hpt, ?_⟩
            have : ¬H' ≤ U p.1 p.2 := fun hc => hkeep (List.mem_filter.mpr ⟨hp, by simpa using hc⟩)
            have := hR.low (k + 1) hk
            simp only; linarith
    rcases key N le_rfl with c | ⟨p, hp, hpt⟩
    · exact c
    · refine ⟨⟨N, p⟩, le_rfl, hp, hpt, ?_⟩
      by_cases hkeep : p ∈ kept U (s N) H
      · have := hstop p hkeep; simp only; linarith
      · have : ¬H ≤ U p.1 p.2 := fun hc => hkeep (List.mem_filter.mpr ⟨hp, by simpa using hc⟩)
        simp only; linarith
  have ex : ∀ i, ∃ q : (_ : ℕ) × (ℝ × ℝ), i < K → q.1 ≤ N ∧ q.2 ∈ (s q.1).pieces ∧ t i ∈ Icc q.2.1 q.2.2 ∧ U q.2.1 q.2.2 ≤ L + ε := fun i => by
    by_cases hi : i < K
    · obtain ⟨q, hq⟩ := found i hi; exact ⟨q, fun _ => hq⟩
    · exact ⟨⟨0, 0⟩, fun hc => absurd hc hi⟩
  choose q hq using ex
  have up : ∀ i j, i ≤ j → j < K → t i ≤ t j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans ((hz j hj).1.1.trans (hz j hj).1.2)
  have apart : ∀ i j, i < j → j < K → q i ≠ q j := fun i j hij hj e => by
    obtain ⟨h₁, h₂, h₃, h₄⟩ := hq i (hij.trans hj)
    obtain ⟨-, -, h₅, -⟩ := hq j hj
    rw [← e] at h₅
    obtain ⟨i₁, i₂, i₃⟩ := inside _ h₁ _ h₂
    obtain ⟨z₁, z₂⟩ := hz i (by omega)
    exact one_top hU i₁ i₂ i₃ h₄ h₃ h₅ (ht i (hij.trans hj)).2.1 (ht i (hij.trans hj)).2.2 ⟨z₁.1, z₁.2.trans (up _ _ hij hj)⟩ z₂
  have card : (Finset.range K).card ≤ ((Finset.range (N + 1)).sigma fun k => (s k).pieces.toFinset).card := by
    refine Finset.card_le_card_of_injOn q (fun i hi => ?_) fun i hi j hj e => ?_
    · obtain ⟨h₁, h₂, -, -⟩ := hq i (Finset.mem_range.mp hi)
      exact Finset.mem_coe.mpr (Finset.mem_sigma.mpr ⟨Finset.mem_range.mpr (by omega), List.mem_toFinset.mpr h₂⟩)
    · have hi := Finset.mem_range.mp (Finset.mem_coe.mp hi)
      have hj := Finset.mem_range.mp (Finset.mem_coe.mp hj)
      rcases lt_trichotomy i j with c | c | c
      · exact absurd e (apart i j c hj)
      · exact c
      · exact absurd e.symm (apart j i c hi)
  rw [Finset.card_range, Finset.card_sigma] at card
  exact card.trans (Finset.sum_le_sum fun k _ => List.toFinset_card_le _)

end Surpyval.SolvedManyPeaksMany

#print axioms Surpyval.SolvedManyPeaksMany.top_on_piece
#print axioms Surpyval.SolvedManyPeaksMany.looks_at_least
