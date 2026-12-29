import Mathlib

/-!
# The method for several peaks: it ends, and it is right

The method of `docs/proofs/solved_many_peaks.rst`, for any curve `f` over the shapes `b > 0` (there the best
log-likelihood at a shape, `ℓ*`), any ceiling `U` of a piece and any ceilings `E₀`, `E₁` beyond the two ends that
do what `Ceilings` asks for. That those of the rows do is shown in other files.

* `State`, `Looked`, `next`, `Stops`: the method, round by round. What a look gives is held only to what the page
  says: the highest value seen, at the middles of the pieces and wherever else one likes.
* `method_right`: when it stops, `L - ε ≤ H ≤ L`, and no shape is higher than `H + ε`.
* `method_ends`: it does not go on without end.
* `curve_bounded`: the least upper bound that the page calls `L` is a number.
-/

open Set Filter Topology

namespace Surpyval.SolvedManyPeaksMethod

/-- Where the method is: the two ends, the highest value seen, and the pieces between the ends that are not
dropped. -/
structure State where
  /-- the lower end, `b₀` -/
  lo : ℝ
  /-- the upper end, `B` -/
  hi : ℝ
  /-- the highest value seen, `H` -/
  H : ℝ
  /-- the pieces to look at, each by its two ends -/
  pieces : List (ℝ × ℝ)

/-- The middle of a piece. -/
noncomputable def mid (p : ℝ × ℝ) : ℝ := (p.1 + p.2) / 2

/-- The two halves of a piece. -/
noncomputable def halves (p : ℝ × ℝ) : List (ℝ × ℝ) := [(p.1, mid p), (mid p, p.2)]

/-- What the ceilings have to do. `best` is the best limit of the likelihood, `B^∞`; it may be minus infinity. `E₀` and `E₁` may be
infinite: there is no ceiling beyond that end yet. -/
structure Ceilings (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (best : EReal) : Prop where
  /-- the curve has no jumps -/
  smooth : ContinuousOn f (Ioi 0)
  /-- a piece is nowhere above its ceiling -/
  above : ∀ x y b, 0 < x → x ≤ b → b ≤ y → f b ≤ U x y
  /-- as pieces shrink to a shape, the ceilings tend to no more than the larger of the curve there and `best` -/
  tends : ∀ b M, 0 < b → f b ≤ M → best ≤ M → ∀ η > 0,
    ∃ δ > 0, ∀ x y, 0 < x → x < y → b - δ < x → y < b + δ → U x y ≤ M + η
  /-- up to the lower end the curve is not above `E₀` -/
  above₀ : ∀ v b, 0 < b → b ≤ v → (f b : EReal) ≤ E₀ v
  /-- from the upper end on it is not above `E₁` -/
  above₁ : ∀ v b, 0 < v → v ≤ b → (f b : EReal) ≤ E₁ v
  /-- `limsup E₀ ≤ limsup f` as the lower end goes to 0 -/
  tends₀ : ∀ M, (∀ᶠ b in 𝓝[>] 0, f b ≤ M) → ∀ η > 0, ∀ᶠ v in 𝓝[>] 0, E₀ v ≤ ((M + η : ℝ) : EReal)
  /-- `limsup E₁ ≤ limsup f` as the upper end grows -/
  tends₁ : ∀ M, (∀ᶠ b in atTop, f b ≤ M) → ∀ η > 0, ∀ᶠ v in atTop, E₁ v ≤ ((M + η : ℝ) : EReal)
  /-- some lower end has a ceiling below it -/
  some₀ : ∃ v > 0, E₀ v ≠ ⊤
  /-- and some upper end one above it -/
  some₁ : ∃ v > 0, E₁ v ≠ ⊤

/-- How the method begins: two ends, the piece between them, and a value that the likelihood has or comes as near
to as one likes, the best limit or a higher one. -/
structure Begins (f : ℝ → ℝ) (best : EReal) (s : State) : Prop where
  pos : 0 < s.lo
  lt : s.lo < s.hi
  one : s.pieces = [(s.lo, s.hi)]
  value : (s.H : EReal) = best ∨ ∃ b > 0, s.H = f b
  high : best ≤ s.H

/-- `H'` is the highest value seen after the looks of a round: at the middle of each piece, and anywhere else. -/
structure Looked (f : ℝ → ℝ) (s : State) (H' : ℝ) : Prop where
  rises : s.H ≤ H'
  seen : ∀ p ∈ s.pieces, f (mid p) ≤ H'
  value : H' = s.H ∨ ∃ b > 0, H' = f b

/-- The pieces left: those whose ceiling is not below `H'`. -/
noncomputable def kept (U : ℝ → ℝ → ℝ) (s : State) (H' : ℝ) : List (ℝ × ℝ) :=
  s.pieces.filter fun p => H' ≤ U p.1 p.2

/-- No end is moved, and every piece left has a ceiling of at most `H' + ε`. -/
def Stops (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (ε : ℝ) (s : State) (H' : ℝ) : Prop :=
  E₀ s.lo ≤ ((H' + ε : ℝ) : EReal) ∧ E₁ s.hi ≤ ((H' + ε : ℝ) : EReal) ∧ ∀ p ∈ kept U s H', U p.1 p.2 ≤ H' + ε

open Classical in
/-- The next round: an end whose ceiling is above `H' + ε` is moved, and what comes in is a new piece; every piece
left is halved. -/
noncomputable def next (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (ε : ℝ) (s : State) (H' : ℝ) : State where
  lo := if ((H' + ε : ℝ) : EReal) < E₀ s.lo then s.lo / 2 else s.lo
  hi := if ((H' + ε : ℝ) : EReal) < E₁ s.hi then 2 * s.hi else s.hi
  H := H'
  pieces := (if ((H' + ε : ℝ) : EReal) < E₀ s.lo then [(s.lo / 2, s.lo)] else []) ++
    ((if ((H' + ε : ℝ) : EReal) < E₁ s.hi then [(s.hi, 2 * s.hi)] else []) ++ (kept U s H').flatMap halves)

/-- A round after which the method goes on. -/
def Goes (f : ℝ → ℝ) (U : ℝ → ℝ → ℝ) (E₀ E₁ : ℝ → EReal) (ε : ℝ) (s t : State) : Prop :=
  ∃ H', Looked f s H' ∧ ¬Stops U E₀ E₁ ε s H' ∧ t = next U E₀ E₁ ε s H'

variable {f : ℝ → ℝ} {U : ℝ → ℝ → ℝ} {E₀ E₁ : ℝ → EReal} {best : EReal} {ε L : ℝ}

/-- What is true at every round. -/
structure Sound (f : ℝ → ℝ) (best : EReal) (L : ℝ) (s : State) : Prop where
  pos : 0 < s.lo
  lt : s.lo < s.hi
  inside : ∀ p ∈ s.pieces, s.lo ≤ p.1 ∧ p.1 < p.2 ∧ p.2 ≤ s.hi
  high : best ≤ s.H
  low : s.H ≤ L
  covers : ∀ b, s.lo ≤ b → b ≤ s.hi → f b ≤ s.H ∨ ∃ p ∈ s.pieces, p.1 ≤ b ∧ b ≤ p.2

lemma looked_low {s : State} {H' : ℝ} (hL : ∀ b > 0, f b ≤ L) (hs : s.H ≤ L) (h : Looked f s H') : H' ≤ L := by
  rcases h.value with h | ⟨b, hb, h⟩
  · exact h ▸ hs
  · exact h ▸ hL b hb

lemma begins_sound {s : State} (hL : ∀ b > 0, f b ≤ L) (hbest : best ≤ L) (h : Begins f best s) : Sound f best L s where
  pos := h.pos
  lt := h.lt
  inside := by
    intro p hp
    rw [h.one, List.mem_singleton] at hp
    subst hp
    exact ⟨le_rfl, h.lt, le_rfl⟩
  high := h.high
  low := by
    rcases h.value with h | ⟨b, hb, h⟩
    · exact EReal.coe_le_coe_iff.mp (h ▸ hbest)
    · exact h ▸ hL b hb
  covers := fun b h₀ h₁ => Or.inr ⟨(s.lo, s.hi), by rw [h.one]; exact List.mem_singleton_self _, h₀, h₁⟩

lemma mem_halves {p : ℝ × ℝ} (h : p.1 < p.2) {q : ℝ × ℝ} (hq : q ∈ halves p) :
    p.1 ≤ q.1 ∧ q.1 < q.2 ∧ q.2 ≤ p.2 ∧ q.2 - q.1 = (p.2 - p.1) / 2 := by
  simp only [halves, mid, List.mem_cons, List.not_mem_nil, or_false] at hq
  rcases hq with rfl | rfl <;> refine ⟨?_, ?_, ?_, ?_⟩ <;> dsimp only <;> linarith

lemma half_with {p : ℝ × ℝ} {b : ℝ} (h₀ : p.1 ≤ b) (h₁ : b ≤ p.2) :
    ∃ q ∈ halves p, q.1 ≤ b ∧ b ≤ q.2 ∧ q.2 - q.1 = (p.2 - p.1) / 2 := by
  rcases le_total b (mid p) with h | h
  · exact ⟨(p.1, mid p), by simp [halves], h₀, h, by simp only [mid]; ring⟩
  · exact ⟨(mid p, p.2), by simp [halves], h, h₁, by simp only [mid]; ring⟩

lemma mem_next {s : State} {H' : ℝ} {q : ℝ × ℝ} (hq : q ∈ (next U E₀ E₁ ε s H').pieces) :
    (((H' + ε : ℝ) : EReal) < E₀ s.lo ∧ q = (s.lo / 2, s.lo)) ∨ (((H' + ε : ℝ) : EReal) < E₁ s.hi ∧ q = (s.hi, 2 * s.hi)) ∨
      ∃ p ∈ kept U s H', q ∈ halves p := by
  simp only [next, List.mem_append, List.mem_flatMap] at hq
  rcases hq with hq | hq | hq
  · split_ifs at hq with h
    · exact Or.inl ⟨h, by simpa using hq⟩
    · simp at hq
  · split_ifs at hq with h
    · exact Or.inr (Or.inl ⟨h, by simpa using hq⟩)
    · simp at hq
  · exact Or.inr (Or.inr hq)

lemma half_in_next {s : State} {H' : ℝ} {p q : ℝ × ℝ} (hp : p ∈ kept U s H') (hq : q ∈ halves p) :
    q ∈ (next U E₀ E₁ ε s H').pieces := by
  simp only [next, List.mem_append, List.mem_flatMap]
  exact Or.inr (Or.inr ⟨p, hp, hq⟩)

lemma mem_kept {s : State} {H' : ℝ} {p : ℝ × ℝ} : p ∈ kept U s H' ↔ p ∈ s.pieces ∧ H' ≤ U p.1 p.2 := by
  simp [kept]

/-- A shape between the ends is no higher than `H'`, or in a piece left: a piece is dropped only below `H'`. -/
lemma left_or_low (hc : Ceilings f U E₀ E₁ best) {s : State} (hs : Sound f best L s) {H' : ℝ} (h : Looked f s H') {b : ℝ}
    (h₀ : s.lo ≤ b) (h₁ : b ≤ s.hi) : f b ≤ H' ∨ ∃ p ∈ kept U s H', p.1 ≤ b ∧ b ≤ p.2 := by
  rcases hs.covers b h₀ h₁ with hb | ⟨p, hp, hb₀, hb₁⟩
  · exact Or.inl (hb.trans h.rises)
  · by_cases hU : H' ≤ U p.1 p.2
    · exact Or.inr ⟨p, mem_kept.mpr ⟨hp, hU⟩, hb₀, hb₁⟩
    · exact Or.inl ((hc.above _ _ _ (hs.pos.trans_le (hs.inside p hp).1) hb₀ hb₁).trans (not_le.mp hU).le)

lemma next_sound (hc : Ceilings f U E₀ E₁ best) (hL : ∀ b > 0, f b ≤ L) {s : State} (hs : Sound f best L s) {H' : ℝ}
    (h : Looked f s H') : Sound f best L (next U E₀ E₁ ε s H') := by
  have hlo : (next U E₀ E₁ ε s H').lo ≤ s.lo := by
    simp only [next]; split_ifs <;> linarith [hs.pos]
  have hhi : s.hi ≤ (next U E₀ E₁ ε s H').hi := by
    simp only [next]; split_ifs <;> linarith [hs.pos, hs.lt]
  have hpos : 0 < (next U E₀ E₁ ε s H').lo := by
    simp only [next]; split_ifs <;> linarith [hs.pos]
  refine ⟨hpos, hlo.trans_lt (hs.lt.trans_le hhi), ?_, ?_, looked_low hL hs.low h, ?_⟩
  · intro q hq
    rcases mem_next hq with ⟨hE, rfl⟩ | ⟨hE, rfl⟩ | ⟨p, hp, hq⟩
    · refine ⟨by simp [-EReal.coe_add, next, hE], ?_, ?_⟩
      · dsimp only; linarith [hs.pos]
      · exact hs.lt.le.trans hhi
    · refine ⟨hlo.trans hs.lt.le, ?_, by simp [-EReal.coe_add, next, hE]⟩
      dsimp only; linarith [hs.pos, hs.lt]
    · obtain ⟨i₀, i₁, i₂⟩ := hs.inside p (mem_kept.mp hp).1
      obtain ⟨j₀, j₁, j₂, -⟩ := mem_halves i₁ hq
      exact ⟨hlo.trans (i₀.trans j₀), j₁, j₂.trans (i₂.trans hhi)⟩
  · exact hs.high.trans (EReal.coe_le_coe_iff.mpr h.rises)
  · intro b h₀ h₁
    by_cases hb₀ : s.lo ≤ b
    · by_cases hb₁ : b ≤ s.hi
      · rcases left_or_low hc hs h hb₀ hb₁ with hb | ⟨p, hp, hb₀, hb₁⟩
        · exact Or.inl hb
        · obtain ⟨q, hq, i₀, i₁, -⟩ := half_with hb₀ hb₁
          exact Or.inr ⟨q, half_in_next hp hq, i₀, i₁⟩
      · rw [not_le] at hb₁
        have hE : ((H' + ε : ℝ) : EReal) < E₁ s.hi := by
          by_contra hE
          simp only [next, hE, ite_false] at h₁
          linarith
        simp only [next, hE, ite_true] at h₁
        exact Or.inr ⟨(s.hi, 2 * s.hi), by simp [-EReal.coe_add, next, hE], hb₁.le, h₁⟩
    · rw [not_le] at hb₀
      have hE : ((H' + ε : ℝ) : EReal) < E₀ s.lo := by
        by_contra hE
        simp only [next, hE, ite_false] at h₀
        linarith
      simp only [next, hE, ite_true] at h₀
      exact Or.inr ⟨(s.lo / 2, s.lo), by simp [-EReal.coe_add, next, hE], h₀, hb₀.le⟩

/-- Every round that is reached is sound. -/
lemma reached_sound (hc : Ceilings f U E₀ E₁ best) (hL : ∀ b > 0, f b ≤ L) (hbest : best ≤ L) {s t : State}
    (hs : Begins f best s) (h : Relation.ReflTransGen (Goes f U E₀ E₁ ε) s t) : Sound f best L t := by
  induction h with
  | refl => exact begins_sound hL hbest hs
  | tail _ h ih =>
    obtain ⟨H', h, -, rfl⟩ := h
    exact next_sound hc hL ih h

/-- **Theorem 1** of solved_many_peaks.rst, that the method is right when it stops: no shape is higher than `H + ε`, and `H` is
within `ε` of the least upper bound `L` and not above it. -/
theorem method_right (hc : Ceilings f U E₀ E₁ best) (hL : IsLUB (f '' Ioi 0) L) (hbest : best ≤ L) {s t : State}
    (hs : Begins f best s) (h : Relation.ReflTransGen (Goes f U E₀ E₁ ε) s t) {H' : ℝ} (hlook : Looked f t H')
    (hε : 0 < ε) (hstop : Stops U E₀ E₁ ε t H') : (∀ b > 0, f b ≤ H' + ε) ∧ L - ε ≤ H' ∧ H' ≤ L := by
  have hL' : ∀ b > 0, f b ≤ L := fun b hb => hL.1 ⟨b, hb, rfl⟩
  have ht := reached_sound hc hL' hbest hs h
  have all : ∀ b > 0, f b ≤ H' + ε := by
    intro b hb
    rcases le_total b t.lo with h₀ | h₀
    · exact EReal.coe_le_coe_iff.mp ((hc.above₀ _ _ hb h₀).trans hstop.1)
    rcases le_total t.hi b with h₁ | h₁
    · exact EReal.coe_le_coe_iff.mp ((hc.above₁ _ _ (ht.pos.trans ht.lt) h₁).trans hstop.2.1)
    rcases left_or_low hc ht hlook h₀ h₁ with h | ⟨p, hp, i₀, i₁⟩
    · linarith
    · exact (hc.above _ _ _ (ht.pos.trans_le (ht.inside p (mem_kept.mp hp).1).1) i₀ i₁).trans (hstop.2.2 p hp)
  refine ⟨all, ?_, looked_low hL' ht.low hlook⟩
  have : L ≤ H' + ε := hL.2 (by rintro _ ⟨b, hb, rfl⟩; exact all b hb)
  linarith

/-- The curve is bounded above, so that `L` is a number. -/
theorem curve_bounded (hc : Ceilings f U E₀ E₁ best) : BddAbove (f '' Ioi 0) := by
  obtain ⟨v, hv, h₀⟩ := hc.some₀
  obtain ⟨w, hw, h₁⟩ := hc.some₁
  obtain ⟨M, hM⟩ := (isCompact_Icc (a := v) (b := w)).bddAbove_image
    (hc.smooth.mono fun x hx => lt_of_lt_of_le hv hx.1)
  refine ⟨max (max (E₀ v).toReal (E₁ w).toReal) M, ?_⟩
  rintro _ ⟨b, hb, rfl⟩
  have real : ∀ {x : ℝ} {E : EReal}, E ≠ ⊤ → (x : EReal) ≤ E → x ≤ E.toReal := fun {x E} hE hx => by
    have := EReal.toReal_le_toReal hx (EReal.coe_ne_bot x) hE
    rwa [EReal.toReal_coe] at this
  rcases le_total b v with h | h
  · exact (real h₀ (hc.above₀ _ _ hb h)).trans ((le_max_left _ _).trans (le_max_left _ _))
  rcases le_total w b with h' | h'
  · exact (real h₁ (hc.above₁ _ _ hw h')).trans ((le_max_right _ _).trans (le_max_left _ _))
  · exact (hM ⟨b, ⟨h, h'⟩, rfl⟩).trans (le_max_right _ _)

/-! ## It ends -/

section Ends

variable {s : ℕ → State}

lemma run_sound (hc : Ceilings f U E₀ E₁ best) (hL : ∀ b > 0, f b ≤ L) (hbest : best ≤ L) (h₀ : Begins f best (s 0))
    (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1))) (n : ℕ) : Sound f best L (s n) := by
  induction n with
  | zero => exact begins_sound hL hbest h₀
  | succ n ih =>
    obtain ⟨H', h, -, e⟩ := h n
    rw [e]
    exact next_sound hc hL ih h

lemma run_mono (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1))) : Monotone fun n => (s n).H := by
  refine monotone_nat_of_le_succ fun n => ?_
  obtain ⟨H', h, -, e⟩ := h n
  rw [e]
  exact h.rises

lemma run_lo (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1))) (hs : ∀ n, Sound f best L (s n)) : Antitone fun n => (s n).lo := by
  refine antitone_nat_of_succ_le fun n => ?_
  obtain ⟨H', -, -, e⟩ := h n
  rw [e]
  simp only [next]
  split_ifs <;> linarith [(hs n).pos]

lemma run_hi (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1))) (hs : ∀ n, Sound f best L (s n)) : Monotone fun n => (s n).hi := by
  refine monotone_nat_of_le_succ fun n => ?_
  obtain ⟨H', -, -, e⟩ := h n
  rw [e]
  simp only [next]
  split_ifs <;> linarith [(hs n).pos, (hs n).lt]

/-- A shape that is between the ends from some round on is no higher than all that is ever seen. -/
lemma inside_low (hc : Ceilings f U E₀ E₁ best) (hs : ∀ n, Sound f best L (s n)) (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1)))
    {M : ℝ} (hM : ∀ n, (s n).H ≤ M) {b : ℝ} {n₀ : ℕ} (h₀ : (s n₀).lo ≤ b) (h₁ : b ≤ (s n₀).hi) : f b ≤ M := by
  by_contra hb
  rw [not_le] at hb
  -- it is in a piece that is halved in every round
  obtain ⟨p₀, hp₀, i₀, i₁⟩ : ∃ p ∈ (s n₀).pieces, p.1 ≤ b ∧ b ≤ p.2 := by
    rcases (hs n₀).covers b h₀ h₁ with h | h
    · exact absurd (h.trans (hM n₀)) (not_le.mpr hb)
    · exact h
  have track : ∀ k : ℕ, ∃ p ∈ (s (n₀ + k)).pieces, p.1 ≤ b ∧ b ≤ p.2 ∧ p.2 - p.1 = (p₀.2 - p₀.1) / 2 ^ k := by
    intro k
    induction k with
    | zero => exact ⟨p₀, hp₀, i₀, i₁, by simp⟩
    | succ k ih =>
      obtain ⟨p, hp, j₀, j₁, j₂⟩ := ih
      obtain ⟨H', hl, -, e⟩ := h (n₀ + k)
      have hH : H' ≤ M := by have := hM (n₀ + k + 1); rw [e] at this; exact this
      have hU : f b ≤ U p.1 p.2 := hc.above _ _ _ ((hs _).pos.trans_le ((hs _).inside p hp).1) j₀ j₁
      obtain ⟨q, hq, l₀, l₁, l₂⟩ := half_with j₀ j₁
      refine ⟨q, ?_, l₀, l₁, ?_⟩
      · rw [show n₀ + (k + 1) = n₀ + k + 1 from rfl, e]
        exact half_in_next (mem_kept.mpr ⟨hp, by linarith⟩) hq
      · rw [l₂, j₂, pow_succ]; field_simp
  choose p hp j₀ j₁ j₂ using track
  have hbpos : 0 < b := (hs n₀).pos.trans_le h₀
  -- the middles tend to it, and what is seen there is at most `M`
  have small : Tendsto (fun k : ℕ => (p₀.2 - p₀.1) / 2 ^ k) atTop (𝓝 0) := by
    have := (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1/2 : ℝ)) (by norm_num) (by norm_num)).const_mul (p₀.2 - p₀.1)
    simpa [div_eq_mul_inv] using this
  have middles : Tendsto (fun k => mid (p k)) atTop (𝓝 b) := by
    refine tendsto_iff_dist_tendsto_zero.mpr (squeeze_zero (fun _ => dist_nonneg) (fun k => ?_) small)
    rw [Real.dist_eq, abs_le, mid]
    constructor <;> linarith [j₀ k, j₁ k, j₂ k]
  have hcont : Tendsto (fun k => f (mid (p k))) atTop (𝓝 (f b)) :=
    ((hc.smooth.continuousAt (Ioi_mem_nhds hbpos)).tendsto).comp middles
  refine absurd (le_of_tendsto' hcont fun k => ?_) (not_le.mpr hb)
  obtain ⟨H', hl, -, e⟩ := h (n₀ + k)
  have hH : H' ≤ M := by have := hM (n₀ + k + 1); rw [e] at this; exact this
  exact (hl.seen _ (hp k)).trans hH

/-- If the lower end is moved, from there on it is at most half of what it was. -/
lemma moved_lo (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1))) {n : ℕ} (hn : (s (n + 1)).lo ≠ (s n).lo) :
    (s (n + 1)).lo = (s n).lo / 2 ∧ (((s (n + 1)).H + ε : ℝ) : EReal) < E₀ (s n).lo := by
  obtain ⟨H', -, -, e⟩ := h n
  rw [e] at hn ⊢
  simp only [next] at hn ⊢
  split_ifs at hn ⊢ with hE
  · exact ⟨rfl, hE⟩
  · exact absurd rfl hn

lemma moved_hi (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1))) {n : ℕ} (hn : (s (n + 1)).hi ≠ (s n).hi) :
    (s (n + 1)).hi = 2 * (s n).hi ∧ (((s (n + 1)).H + ε : ℝ) : EReal) < E₁ (s n).hi := by
  obtain ⟨H', -, -, e⟩ := h n
  rw [e] at hn ⊢
  simp only [next] at hn ⊢
  split_ifs at hn ⊢ with hE
  · exact ⟨rfl, hE⟩
  · exact absurd rfl hn

/-- A sequence of numbers above 0 that falls, and is halved again and again, goes to 0. -/
lemma halved_to_zero {a : ℕ → ℝ} (pos : ∀ n, 0 < a n) (anti : Antitone a) (hm : ∃ᶠ n in atTop, a (n + 1) = a n / 2) :
    Tendsto a atTop (𝓝 0) := by
  have bdd : BddBelow (range a) := ⟨0, by rintro _ ⟨n, rfl⟩; exact (pos n).le⟩
  have lim := tendsto_atTop_ciInf anti bdd
  have hle : (⨅ n, a n) ≤ (⨅ n, a n) / 2 := by
    refine le_of_forall_pos_le_add fun η hη => ?_
    obtain ⟨n, hn, hm⟩ := (hm.and_eventually (lim.eventually (gt_mem_nhds (lt_add_of_pos_right _ hη)))).exists
    have := ciInf_le bdd (n + 1)
    rw [hn] at this
    linarith
  have h0 : 0 ≤ ⨅ n, a n := le_ciInf fun n => (pos n).le
  rwa [show (⨅ n, a n) = 0 by linarith] at lim

/-- The lower end stands still from some round on. -/
lemma lo_stands (hc : Ceilings f U E₀ E₁ best) (hs : ∀ n, Sound f best L (s n)) (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1)))
    (hε : 0 < ε) : ∃ N, ∀ n ≥ N, (s n).lo = (s N).lo := by
  by_contra hno
  have often : ∃ᶠ n in atTop, (s (n + 1)).lo ≠ (s n).lo := by
    by_contra hev
    simp only [Filter.not_frequently, not_not, eventually_atTop] at hev
    obtain ⟨N, hN⟩ := hev
    exact hno ⟨N, fun n hn => Nat.le_induction rfl (fun k hk ih => (hN k hk).trans ih) n hn⟩
  have to0 : Tendsto (fun n => (s n).lo) atTop (𝓝 0) :=
    halved_to_zero (fun n => (hs n).pos) (run_lo h hs) (often.mono fun n hn => (moved_lo h hn).1)
  have bdd : BddAbove (range fun n => (s n).H) := ⟨L, by rintro _ ⟨n, rfl⟩; exact (hs n).low⟩
  have hM : ∀ n, (s n).H ≤ ⨆ n, (s n).H := fun n => le_ciSup bdd n
  have low : ∀ᶠ b in 𝓝[>] (0:ℝ), f b ≤ ⨆ n, (s n).H := by
    filter_upwards [Ioc_mem_nhdsGT (hs 0).pos] with b hb
    obtain ⟨n, hn⟩ := (to0.eventually (gt_mem_nhds hb.1)).exists
    exact inside_low hc hs h hM hn.le (hb.2.trans ((hs 0).lt.le.trans (run_hi h hs (Nat.zero_le n))))
  have hE := hc.tends₀ _ low (ε / 2) (half_pos hε)
  have hE' : ∀ᶠ n in atTop, E₀ (s n).lo ≤ (((⨆ n, (s n).H) + ε / 2 : ℝ) : EReal) :=
    (tendsto_nhdsWithin_iff.mpr ⟨to0, Eventually.of_forall fun n => (hs n).pos⟩).eventually hE
  have hH : ∀ᶠ n in atTop, (⨆ n, (s n).H) - ε / 2 < (s (n + 1)).H :=
    ((tendsto_add_atTop_iff_nat 1).mpr (tendsto_atTop_ciSup (run_mono h) bdd)).eventually (lt_mem_nhds (by linarith))
  obtain ⟨n, hn, h₁, h₂⟩ := (often.and_eventually (hE'.and hH)).exists
  have := EReal.coe_lt_coe_iff.mp ((moved_lo h hn).2.trans_le h₁)
  linarith

/-- The upper end stands still from some round on. -/
lemma hi_stands (hc : Ceilings f U E₀ E₁ best) (hs : ∀ n, Sound f best L (s n)) (h : ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1)))
    (hε : 0 < ε) : ∃ N, ∀ n ≥ N, (s n).hi = (s N).hi := by
  by_contra hno
  have often : ∃ᶠ n in atTop, (s (n + 1)).hi ≠ (s n).hi := by
    by_contra hev
    simp only [Filter.not_frequently, not_not, eventually_atTop] at hev
    obtain ⟨N, hN⟩ := hev
    exact hno ⟨N, fun n hn => Nat.le_induction rfl (fun k hk ih => (hN k hk).trans ih) n hn⟩
  have pos : ∀ n, 0 < (s n).hi := fun n => (hs n).pos.trans (hs n).lt
  have to0 : Tendsto (fun n => ((s n).hi)⁻¹) atTop (𝓝 0) := by
    refine halved_to_zero (fun n => inv_pos.mpr (pos n)) (fun m n hmn => inv_anti₀ (pos m) (run_hi h hs hmn))
      (often.mono fun n hn => ?_)
    rw [(moved_hi h hn).1, mul_inv]; ring
  have toTop : Tendsto (fun n => (s n).hi) atTop atTop := by
    have := (tendsto_nhdsWithin_iff.mpr ⟨to0, Eventually.of_forall fun n => inv_pos.mpr (pos n)⟩ :
      Tendsto (fun n => ((s n).hi)⁻¹) atTop (𝓝[>] 0)).inv_tendsto_nhdsGT_zero
    exact this.congr fun n => by simp
  have bdd : BddAbove (range fun n => (s n).H) := ⟨L, by rintro _ ⟨n, rfl⟩; exact (hs n).low⟩
  have hM : ∀ n, (s n).H ≤ ⨆ n, (s n).H := fun n => le_ciSup bdd n
  have low : ∀ᶠ b in atTop, f b ≤ ⨆ n, (s n).H := by
    filter_upwards [eventually_ge_atTop (s 0).lo] with b hb
    obtain ⟨n, hn⟩ := (toTop.eventually_ge_atTop b).exists
    exact inside_low hc hs h hM ((run_lo h hs (Nat.zero_le n)).trans hb) hn
  have hE' : ∀ᶠ n in atTop, E₁ (s n).hi ≤ (((⨆ n, (s n).H) + ε / 2 : ℝ) : EReal) :=
    toTop.eventually (hc.tends₁ _ low (ε / 2) (half_pos hε))
  have hH : ∀ᶠ n in atTop, (⨆ n, (s n).H) - ε / 2 < (s (n + 1)).H :=
    ((tendsto_add_atTop_iff_nat 1).mpr (tendsto_atTop_ciSup (run_mono h) bdd)).eventually (lt_mem_nhds (by linarith))
  obtain ⟨n, hn, h₁, h₂⟩ := (often.and_eventually (hE'.and hH)).exists
  have := EReal.coe_lt_coe_iff.mp ((moved_hi h hn).2.trans_le h₁)
  linarith

/-- On a closed stretch the ceilings come down evenly as the pieces grow short. -/
lemma evenly (hc : Ceilings f U E₀ E₁ best) {a B M : ℝ} (ha : 0 < a) (hf : ∀ b, a ≤ b → b ≤ B → f b ≤ M) (hbest : best ≤ M)
    {η : ℝ} (hη : 0 < η) : ∃ δ > 0, ∀ x y, a ≤ x → x < y → y ≤ B → y - x < δ → U x y ≤ M + η := by
  by_contra hno
  push Not at hno
  have hpos : ∀ n : ℕ, (0:ℝ) < 1 / (n + 1) := fun n => by positivity
  choose x y h₀ h₁ h₂ h₃ h₄ using fun n : ℕ => hno _ (hpos n)
  obtain ⟨b, hb, φ, hφ, lim⟩ := isCompact_Icc.tendsto_subseq fun n => (⟨h₀ n, (h₁ n).le.trans (h₂ n)⟩ : x n ∈ Icc a B)
  obtain ⟨δ, hδ, hU⟩ := hc.tends b M (ha.trans_le hb.1) (hf b hb.1 hb.2) hbest η hη
  have small : Tendsto (fun n => (1:ℝ) / ((φ n : ℕ) + 1)) atTop (𝓝 0) :=
    tendsto_one_div_add_atTop_nhds_zero_nat.comp hφ.tendsto_atTop
  obtain ⟨n, hn, hs⟩ := ((lim.eventually (Ioo_mem_nhds (a := b - δ) (b := b + δ / 2) (by linarith) (by linarith))).and
    (small.eventually (gt_mem_nhds (half_pos hδ)))).exists
  have hn' : b - δ < x (φ n) ∧ x (φ n) < b + δ / 2 := hn
  exact absurd (hU _ _ (ha.trans_le (h₀ _)) (h₁ _) hn'.1 (by linarith [h₃ (φ n), hn'.2])) (not_le.mpr (h₄ _))

/-- **Theorem 1** of solved_many_peaks.rst, that the method stops: for every `ε > 0` there is no way for it to go on without
end, however the values that raise `H` besides are chosen. -/
theorem method_ends (hc : Ceilings f U E₀ E₁ best) (hL : IsLUB (f '' Ioi 0) L) (hbest : best ≤ L) (hε : 0 < ε) :
    ¬∃ s : ℕ → State, Begins f best (s 0) ∧ ∀ n, Goes f U E₀ E₁ ε (s n) (s (n + 1)) := by
  rintro ⟨s, h₀, h⟩
  have hs := run_sound hc (fun b hb => hL.1 ⟨b, hb, rfl⟩) hbest h₀ h
  obtain ⟨N₀, hlo⟩ := lo_stands hc hs h hε
  obtain ⟨N₁, hhi⟩ := hi_stands hc hs h hε
  set N := max N₀ N₁
  have hlo' : ∀ n ≥ N, (s n).lo = (s N).lo := fun n hn =>
    (hlo n ((le_max_left _ _).trans hn)).trans (hlo N (le_max_left _ _)).symm
  have hhi' : ∀ n ≥ N, (s n).hi = (s N).hi := fun n hn =>
    (hhi n ((le_max_right _ _).trans hn)).trans (hhi N (le_max_right _ _)).symm
  have bdd : BddAbove (range fun n => (s n).H) := ⟨L, by rintro _ ⟨n, rfl⟩; exact (hs n).low⟩
  have hM : ∀ n, (s n).H ≤ ⨆ n, (s n).H := fun n => le_ciSup bdd n
  set M := ⨆ n, (s n).H
  have hbM : best ≤ M := (hs 0).high.trans (EReal.coe_le_coe_iff.mpr (hM 0))
  obtain ⟨δ, hδ, hU⟩ := evenly hc (hs N).pos (fun b i₀ i₁ => inside_low hc hs h hM i₀ i₁) hbM (half_pos hε)
  -- from then on every piece is halved in every round
  have still : ∀ n ≥ N, ¬(s (n + 1)).H + ε < E₀ (s n).lo ∧ ¬(((s (n + 1)).H + ε : ℝ) : EReal) < E₁ (s n).hi := by
    intro n hn
    obtain ⟨H', -, -, e⟩ := h n
    have hl : (s (n + 1)).lo = (s n).lo := (hlo' _ (hn.trans n.le_succ)).trans (hlo' n hn).symm
    have hr : (s (n + 1)).hi = (s n).hi := (hhi' _ (hn.trans n.le_succ)).trans (hhi' n hn).symm
    rw [e] at hl hr ⊢
    simp only [next] at hl hr ⊢
    constructor
    · intro hE; rw [← EReal.coe_add] at hE; rw [ite_eq_left hE] at hl; linarith [(hs n).pos]
    · intro hE; rw [ite_eq_left hE] at hr; linarith [(hs n).pos, (hs n).lt]
  have short : ∀ k : ℕ, ∀ p ∈ (s (N + k)).pieces, p.2 - p.1 ≤ ((s N).hi - (s N).lo) / 2 ^ k := by
    intro k
    induction k with
    | zero => intro p hp; obtain ⟨i₀, -, i₁⟩ := (hs N).inside p hp; simp only [pow_zero, div_one]; linarith
    | succ k ih =>
      intro q hq
      obtain ⟨H', -, -, e⟩ := h (N + k)
      have hst := still (N + k) (Nat.le_add_right _ _)
      rw [show N + (k + 1) = N + k + 1 from rfl, e] at hq
      rw [e] at hst
      rcases mem_next hq with ⟨hE, -⟩ | ⟨hE, -⟩ | ⟨p, hp, hq⟩
      · exact absurd hE hst.1
      · exact absurd hE hst.2
      · have hp' := (mem_kept.mp hp).1
        obtain ⟨-, -, -, e'⟩ := mem_halves ((hs _).inside p hp').2.1 hq
        rw [e', pow_succ, ← div_div]
        linarith [ih p hp']
  have small : Tendsto (fun k : ℕ => ((s N).hi - (s N).lo) / 2 ^ k) atTop (𝓝 0) := by
    have := (tendsto_pow_atTop_nhds_zero_of_lt_one (r := (1/2 : ℝ)) (by norm_num) (by norm_num)).const_mul ((s N).hi - (s N).lo)
    simpa [div_eq_mul_inv] using this
  have hH : ∀ᶠ k in atTop, M - ε / 2 < (s (N + k + 1)).H := by
    have := ((tendsto_add_atTop_iff_nat (N + 1)).mpr (tendsto_atTop_ciSup (run_mono h) bdd)).eventually
      (lt_mem_nhds (show M - ε / 2 < M by linarith))
    filter_upwards [this] with k hk
    rwa [show N + k + 1 = k + (N + 1) by ring]
  obtain ⟨k, hk, hk'⟩ := ((small.eventually (gt_mem_nhds hδ)).and hH).exists
  -- and in one round all of them are done
  obtain ⟨H', hl, hno, e⟩ := h (N + k)
  have hst := still (N + k) (Nat.le_add_right _ _)
  rw [e] at hst hk'
  refine hno ⟨not_lt.mp hst.1, not_lt.mp hst.2, fun p hp => ?_⟩
  have hp' := (mem_kept.mp hp).1
  obtain ⟨i₀, i₁, i₂⟩ := (hs (N + k)).inside p hp'
  rw [hlo' _ (Nat.le_add_right _ _)] at i₀
  rw [hhi' _ (Nat.le_add_right _ _)] at i₂
  have := hU p.1 p.2 i₀ i₁ i₂ ((short k p hp').trans_lt hk)
  change M - ε / 2 < H' at hk'
  linarith

end Ends

end Surpyval.SolvedManyPeaksMethod

#print axioms Surpyval.SolvedManyPeaksMethod.method_right
#print axioms Surpyval.SolvedManyPeaksMethod.method_ends
#print axioms Surpyval.SolvedManyPeaksMethod.curve_bounded
