import Mathlib

/-!
# A search that ends: the frame of Theorem 4

`docs/proofs/weibull_direct_any.rst`, Theorem 4, for any function `val` of a shape `b > 0` and a second number, and any tests (`Tools`): a ceiling `C u v` of a piece of the shapes, one for all shapes up to an end and one for all from an end on, and a test
`T u v p` that finds the one highest place `p` over a piece. `Round` is one turn through the ends and the pieces that are open. In a turn they can be taken in any order, with the highest value found so far at that moment.

`weibullAny_frame_right`: when nothing is open the highest of the places found is best, and every best one is among them. `weibullAny_frame_ends`: every search comes to that, if each small piece passes one of the two tests.
-/

open Set Filter Topology

namespace Surpyval.WeibullAnySearch

/-- The tests, and that they are right. -/
structure Tools (val : ℝ × ℝ → ℝ) (C : ℝ → ℝ → ℝ) (below above : ℝ → ℝ) (T : ℝ → ℝ → ℝ × ℝ → Prop) : Prop where
  piece : ∀ u v, 0 < u → u < v → ∀ b ∈ Icc u v, ∀ φ, val (b, φ) ≤ C u v
  low : ∀ a, 0 < a → ∀ b, 0 < b → b ≤ a → ∀ φ, val (b, φ) ≤ below a
  high : ∀ a, 0 < a → ∀ b, a ≤ b → ∀ φ, val (b, φ) ≤ above a
  /-- the place found is over a shape above 0, and it is the only highest one over the piece -/
  test : ∀ u v p, 0 < u → u < v → T u v p → 0 < p.1 ∧ ∀ b ∈ Icc u v, ∀ φ, val (b, φ) ≤ val p ∧ (val (b, φ) = val p → (b, φ) = p)

/-- What the search keeps: the highest value found, the two ends and whether they are open, the open pieces, and the peaks found. -/
structure State where
  h : ℝ
  lo : ℝ
  hi : ℝ
  loOpen : Prop
  hiOpen : Prop
  pieces : List (ℝ × ℝ)
  found : List (ℝ × ℝ)

section
variable (val : ℝ × ℝ → ℝ) (C : ℝ → ℝ → ℝ) (below above : ℝ → ℝ) (T : ℝ → ℝ → ℝ × ℝ → Prop)

/-- The start: two ends, the shapes between them cut into pieces, and some value found. -/
structure Start (S : State) : Prop where
  pos : 0 < S.lo
  order : S.lo < S.hi
  value : ∃ x : ℝ × ℝ, 0 < x.1 ∧ val x = S.h
  open1 : S.loOpen
  open2 : S.hiOpen
  cut : ∀ b ∈ Icc S.lo S.hi, ∃ P ∈ S.pieces, b ∈ Icc P.1 P.2
  inside : ∀ P ∈ S.pieces, S.lo ≤ P.1 ∧ P.1 < P.2 ∧ P.2 ≤ S.hi
  none : S.found = []

/-- A piece that no test settles when the highest value found is `h`. -/
def Stays (h : ℝ) (P : ℝ × ℝ) : Prop := ¬C P.1 P.2 < h ∧ ∀ p, ¬T P.1 P.2 p

/-- The two halves of a piece. -/
noncomputable def halves (P : ℝ × ℝ) : List (ℝ × ℝ) := [(P.1, (P.1 + P.2) / 2), ((P.1 + P.2) / 2, P.2)]

/-- One turn. -/
structure Round (S S' : State) : Prop where
  rises : S.h ≤ S'.h
  value : ∃ x : ℝ × ℝ, 0 < x.1 ∧ val x = S'.h
  keeps : S.found ⊆ S'.found
  peaks : ∀ p ∈ S'.found, p ∈ S.found ∨ (∃ P ∈ S.pieces, T P.1 P.2 p) ∧ val p ≤ S'.h
  /-- the lower end is settled, or moved to half its shape if its ceiling is not below `h` -/
  lower : (¬S.loOpen ∧ ¬S'.loOpen ∧ S'.lo = S.lo) ∨ (S.loOpen ∧ below S.lo < S'.h ∧ ¬S'.loOpen ∧ S'.lo = S.lo) ∨ (S.loOpen ∧ ¬below S.lo < S.h ∧ S'.loOpen ∧ S'.lo = S.lo / 2 ∧ (S'.lo, S.lo) ∈ S'.pieces)
  upper : (¬S.hiOpen ∧ ¬S'.hiOpen ∧ S'.hi = S.hi) ∨ (S.hiOpen ∧ above S.hi < S'.h ∧ ¬S'.hiOpen ∧ S'.hi = S.hi) ∨ (S.hiOpen ∧ ¬above S.hi < S.h ∧ S'.hiOpen ∧ S'.hi = 2 * S.hi ∧ (S.hi, S'.hi) ∈ S'.pieces)
  /-- each open piece is settled, by its ceiling or with a peak, or cut in two -/
  each : ∀ P ∈ S.pieces, C P.1 P.2 < S'.h ∨ (∃ p ∈ S'.found, T P.1 P.2 p) ∨ (Stays C T S.h P ∧ halves P ⊆ S'.pieces)
  /-- and no other pieces are open after it -/
  only : ∀ Q ∈ S'.pieces, (∃ P ∈ S.pieces, Stays C T S.h P ∧ Q ∈ halves P) ∨ (S'.loOpen ∧ Q = (S'.lo, S.lo)) ∨ (S'.hiOpen ∧ Q = (S.hi, S'.hi))

/-- Nothing is open. -/
def Finished (S : State) : Prop := ¬S.loOpen ∧ ¬S.hiOpen ∧ S.pieces = []

/-- A search: a start and turns from it. -/
structure Search (S : ℕ → State) : Prop where
  start : Start val (S 0)
  turn : ∀ n, Round val C below above T (S n) (S (n + 1))
end

section
variable {val : ℝ × ℝ → ℝ} {C : ℝ → ℝ → ℝ} {below above : ℝ → ℝ} {T : ℝ → ℝ → ℝ × ℝ → Prop} (hT : Tools val C below above T)

/-- A shape is dealt with: all over it is below `h`, or no higher than a peak found. -/
def Dealt (val : ℝ × ℝ → ℝ) (S : State) (b : ℝ) : Prop := (∀ φ, val (b, φ) < S.h) ∨ ∃ p ∈ S.found, ∀ φ, val (b, φ) ≤ val p ∧ (val (b, φ) = val p → (b, φ) = p)

/-- What holds all along. -/
structure Holds (val : ℝ × ℝ → ℝ) (S : State) : Prop where
  pos : 0 < S.lo
  order : S.lo < S.hi
  value : ∃ x : ℝ × ℝ, 0 < x.1 ∧ val x = S.h
  inside : ∀ P ∈ S.pieces, S.lo ≤ P.1 ∧ P.1 < P.2 ∧ P.2 ≤ S.hi
  peaks : ∀ p ∈ S.found, 0 < p.1 ∧ val p ≤ S.h
  cover : ∀ b, 0 < b → Dealt val S b ∨ (∃ P ∈ S.pieces, b ∈ Icc P.1 P.2) ∨ (S.loOpen ∧ b ≤ S.lo) ∨ (S.hiOpen ∧ S.hi ≤ b)

lemma start_holds {S : State} (h : Start val S) : Holds val S where
  pos := h.pos
  order := h.order
  value := h.value
  inside := h.inside
  peaks p hp := by rw [h.none] at hp; exact absurd hp List.not_mem_nil
  cover b hb := by
    rcases le_total b S.lo with k | k
    · exact .inr (.inr (.inl ⟨h.open1, k⟩))
    rcases le_total S.hi b with k' | k'
    · exact .inr (.inr (.inr ⟨h.open2, k'⟩))
    · exact .inr (.inl (h.cut b ⟨k, k'⟩))

include hT in
lemma round_holds {S S' : State} (h : Holds val S) (r : Round val C below above T S S') : Holds val S' := by
  have lo' : 0 < S'.lo ∧ S'.lo ≤ S.lo := by
    have := h.pos
    rcases r.lower with ⟨-, -, e⟩ | ⟨-, -, -, e⟩ | ⟨-, -, -, e, -⟩ <;> rw [e] <;> constructor <;> linarith
  have hi' : S.hi ≤ S'.hi := by
    have := h.pos; have := h.order
    rcases r.upper with ⟨-, -, e⟩ | ⟨-, -, -, e⟩ | ⟨-, -, -, e, -⟩ <;> linarith
  refine ⟨lo'.1, lo'.2.trans_lt (h.order.trans_le hi'), r.value, fun Q hQ => ?_, fun p hp => ?_, fun b hb => ?_⟩
  · rcases r.only Q hQ with ⟨P, hP, -, hh⟩ | ⟨o, rfl⟩ | ⟨o, rfl⟩
    · obtain ⟨a1, a2, a3⟩ := h.inside P hP
      simp only [halves, List.mem_cons, List.not_mem_nil, or_false] at hh
      rcases hh with rfl | rfl <;> refine ⟨?_, ?_, ?_⟩ <;> simp only <;> linarith [lo'.2]
    · have := h.order
      rcases r.lower with ⟨-, k, -⟩ | ⟨-, -, k, -⟩ | ⟨-, -, -, e, -⟩
      · exact absurd o k
      · exact absurd o k
      · have := h.pos
        refine ⟨le_rfl, ?_, ?_⟩ <;> simp only <;> linarith
    · have := h.order; have := h.pos
      rcases r.upper with ⟨-, k, -⟩ | ⟨-, -, k, -⟩ | ⟨-, -, -, e, -⟩
      · exact absurd o k
      · exact absurd o k
      · refine ⟨?_, ?_, le_rfl⟩ <;> simp only <;> linarith [lo'.2]
  · rcases r.peaks p hp with k | ⟨⟨P, hP, t⟩, k⟩
    · exact ⟨(h.peaks p k).1, (h.peaks p k).2.trans r.rises⟩
    · obtain ⟨a1, a2, -⟩ := h.inside P hP
      exact ⟨(hT.test _ _ _ (h.pos.trans_le a1) a2 t).1, k⟩
  · rcases h.cover b hb with (k | ⟨p, hp, k⟩) | ⟨P, hP, k⟩ | ⟨o, k⟩ | ⟨o, k⟩
    · exact .inl (.inl fun φ => (k φ).trans_le r.rises)
    · exact .inl (.inr ⟨p, r.keeps hp, k⟩)
    · obtain ⟨a1, a2, -⟩ := h.inside P hP
      have u0 := h.pos.trans_le a1
      rcases r.each P hP with c | ⟨p, hp, t⟩ | ⟨-, c⟩
      · exact .inl (.inl fun φ => (hT.piece _ _ u0 a2 b k φ).trans_lt c)
      · exact .inl (.inr ⟨p, hp, fun φ => (hT.test _ _ _ u0 a2 t).2 b k φ⟩)
      · refine .inr (.inl ?_)
        rcases le_total b ((P.1 + P.2) / 2) with m | m
        · exact ⟨(P.1, (P.1 + P.2) / 2), c (by simp [halves]), k.1, m⟩
        · exact ⟨(((P.1 + P.2) / 2), P.2), c (by simp [halves]), m, k.2⟩
    · rcases r.lower with ⟨n, -⟩ | ⟨-, c, -⟩ | ⟨-, -, o', e, m⟩
      · exact absurd o n
      · exact .inl (.inl fun φ => (hT.low _ h.pos b hb k φ).trans_lt c)
      · rcases le_total b S'.lo with j | j
        · exact .inr (.inr (.inl ⟨o', j⟩))
        · exact .inr (.inl ⟨_, m, j, k⟩)
    · rcases r.upper with ⟨n, -⟩ | ⟨-, c, -⟩ | ⟨-, -, o', e, m⟩
      · exact absurd o n
      · exact .inl (.inl fun φ => (hT.high _ (h.pos.trans h.order) b k φ).trans_lt c)
      · rcases le_total S'.hi b with j | j
        · exact .inr (.inr (.inr ⟨o', j⟩))
        · exact .inr (.inl ⟨_, m, k, j⟩)

include hT in
lemma search_holds {S : ℕ → State} (h : Search val C below above T S) (n : ℕ) : Holds val (S n) := by
  induction n with
  | zero => exact start_holds h.start
  | succ n ih => exact round_holds hT ih (h.turn n)

include hT in
/-- **It is right when it ends.** -/
theorem weibullAny_frame_right {S : ℕ → State} (h : Search val C below above T S) {n : ℕ} (hf : Finished (S n)) :
    (∃ p ∈ (S n).found, 0 < p.1 ∧ ∀ x : ℝ × ℝ, 0 < x.1 → val x ≤ val p) ∧ ∀ x : ℝ × ℝ, 0 < x.1 → (∀ y : ℝ × ℝ, 0 < y.1 → val y ≤ val x) → x ∈ (S n).found := by
  have H := search_holds hT h n
  obtain ⟨f1, f2, f3⟩ := hf
  have dealt : ∀ b, 0 < b → Dealt val (S n) b := fun b hb => by
    rcases H.cover b hb with k | ⟨P, hP, -⟩ | ⟨o, -⟩ | ⟨o, -⟩
    · exact k
    · rw [f3] at hP; exact absurd hP List.not_mem_nil
    · exact absurd o f1
    · exact absurd o f2
  -- the place with the value `h` is no higher than some peak
  obtain ⟨x0, p0, v0⟩ := H.value
  obtain ⟨q, hq, qv⟩ : ∃ q ∈ (S n).found, (S n).h ≤ val q := by
    rcases dealt x0.1 p0 with k | ⟨p, hp, k⟩
    · exact absurd (k x0.2) (by rw [← v0]; exact lt_irrefl _)
    · exact ⟨p, hp, by rw [← v0]; exact (k x0.2).1⟩
  have all : ∀ x : ℝ × ℝ, 0 < x.1 → val x ≤ val q := fun x hx => by
    rcases dealt x.1 hx with k | ⟨p, hp, k⟩
    · exact (k x.2).le.trans qv
    · exact ((k x.2).1.trans (H.peaks p hp).2).trans qv
  refine ⟨⟨q, hq, (H.peaks q hq).1, all⟩, fun x hx best => ?_⟩
  rcases dealt x.1 hx with k | ⟨p, hp, k⟩
  · have := best x0 p0; rw [v0] at this; exact absurd (k x.2) (not_lt.mpr this)
  · have e := (k x.2).2 (le_antisymm (k x.2).1 (best p (H.peaks p hp).1))
    have : x = p := e
    rw [this]; exact hp

/-! ## It ends -/

/-- What is asked for the end: a highest value `x` that is reached, ceilings of the ends that come below it, and that each piece that is short enough passes a test once the highest value is found. -/
structure Ends (val : ℝ × ℝ → ℝ) (C : ℝ → ℝ → ℝ) (below above : ℝ → ℝ) (T : ℝ → ℝ → ℝ × ℝ → Prop) (x : ℝ × ℝ) : Prop where
  pos : 0 < x.1
  best : ∀ y : ℝ × ℝ, 0 < y.1 → val y ≤ val x
  low : ∃ A, 0 < A ∧ ∀ a, 0 < a → a ≤ A → below a < val x
  high : ∃ A, ∀ a, A ≤ a → above a < val x
  small : ∀ lo hi, 0 < lo → ∃ δ, 0 < δ ∧ ∀ u v, lo ≤ u → u < v → v ≤ hi → v - u < δ → C u v < val x ∨ ∃ p, T u v p

variable {x : ℝ × ℝ} (hE : Ends val C below above T x)

include hE in
lemma h_le {S : State} (H : Holds val S) : S.h ≤ val x := by obtain ⟨y, y0, e⟩ := H.value; rw [← e]; exact hE.best y y0

include hE in
/-- Once the shape of a highest place is dealt with, its value is found. -/
lemma dealt_best {S : State} (H : Holds val S) (d : Dealt val S x.1) : S.h = val x := by
  refine le_antisymm (h_le hE H) ?_
  rcases d with k | ⟨p, hp, k⟩
  · exact (k x.2).le
  · exact ((k x.2).1).trans (H.peaks p hp).2

lemma halves_short {P Q : ℝ × ℝ} (h : Q ∈ halves P) : Q.2 - Q.1 = (P.2 - P.1) / 2 ∧ (P.1 < P.2 → P.1 ≤ Q.1 ∧ Q.2 ≤ P.2) := by
  simp only [halves, List.mem_cons, List.not_mem_nil, or_false] at h
  rcases h with rfl | rfl
  · refine ⟨by simp only; ring, fun h => ⟨le_rfl, by simp only; linarith⟩⟩
  · refine ⟨by simp only; ring, fun h => ⟨by simp only; linarith, le_rfl⟩⟩

lemma longest (l : List (ℝ × ℝ)) : ∃ L, 0 < L ∧ ∀ P ∈ l, P.2 - P.1 ≤ L := by
  induction l with
  | nil => exact ⟨1, one_pos, fun P hP => absurd hP List.not_mem_nil⟩
  | cons P l ih =>
    obtain ⟨L, L0, hL⟩ := ih
    refine ⟨max L (P.2 - P.1), lt_max_of_lt_left L0, fun Q hQ => ?_⟩
    rcases List.mem_cons.mp hQ with rfl | h
    · exact le_max_right _ _
    · exact (hL Q h).trans (le_max_left _ _)

lemma halving (L : ℝ) {δ : ℝ} (hδ : 0 < δ) : ∃ n : ℕ, L / 2 ^ n < δ := by
  obtain ⟨n, hn⟩ := pow_unbounded_of_one_lt (L / δ) (one_lt_two (α := ℝ))
  exact ⟨n, by rw [div_lt_iff₀ (by positivity)]; rw [div_lt_iff₀ hδ] at hn; linarith⟩

include hT hE in
/-- The highest value is found. -/
lemma finds {S : ℕ → State} (h : Search val C below above T S) : ∃ n, (S n).h = val x := by
  by_contra hn
  push Not at hn
  have H := search_holds hT h
  have nd : ∀ n, ¬Dealt val (S n) x.1 := fun n d => hn n (dealt_best hE (H n) d)
  -- the ends leave it between them
  have lows : ∀ n, x.1 ≤ (S n).lo → (S n).loOpen ∧ (S n).lo = (S 0).lo / 2 ^ n := fun n => by
    induction n with
    | zero => exact fun _ => ⟨h.start.open1, by simp⟩
    | succ n ih =>
      intro k
      rcases (h.turn n).lower with ⟨a, b, e⟩ | ⟨a, b, c, e⟩ | ⟨a, b, c, e, -⟩
      · rw [e] at k; exact absurd (ih k).1 a
      · rw [e] at k
        exact absurd (.inl fun φ => (hT.low _ (H n).pos x.1 hE.pos k φ).trans_lt b) (nd (n + 1))
      · have p := (H n).pos
        obtain ⟨-, e2⟩ := ih (k.trans (by rw [e]; linarith))
        exact ⟨c, by rw [e, e2, pow_succ]; ring⟩
  have highs : ∀ n, (S n).hi ≤ x.1 → (S n).hiOpen ∧ (S n).hi = (S 0).hi * 2 ^ n := fun n => by
    induction n with
    | zero => exact fun _ => ⟨h.start.open2, by simp⟩
    | succ n ih =>
      intro k
      have p := (H n).pos.trans (H n).order
      rcases (h.turn n).upper with ⟨a, b, e⟩ | ⟨a, b, c, e⟩ | ⟨a, b, c, e, -⟩
      · rw [e] at k; exact absurd (ih k).1 a
      · rw [e] at k
        exact absurd (.inl fun φ => (hT.high _ p x.1 k φ).trans_lt b) (nd (n + 1))
      · obtain ⟨-, e2⟩ := ih (le_trans (by rw [e]; linarith) k)
        exact ⟨c, by rw [e, e2, pow_succ]; ring⟩
  have mono : ∀ n, (S (n + 1)).lo ≤ (S n).lo ∧ (S n).hi ≤ (S (n + 1)).hi := fun n => by
    have p := (H n).pos; have q := (H n).order
    constructor
    · rcases (h.turn n).lower with ⟨-, -, e⟩ | ⟨-, -, -, e⟩ | ⟨-, -, -, e, -⟩ <;> linarith
    · rcases (h.turn n).upper with ⟨-, -, e⟩ | ⟨-, -, -, e⟩ | ⟨-, -, -, e, -⟩ <;> linarith
  have anti : ∀ m n, m ≤ n → (S n).lo ≤ (S m).lo ∧ (S m).hi ≤ (S n).hi := fun m n hmn => by
    induction n, hmn using Nat.le_induction with
    | base => exact ⟨le_rfl, le_rfl⟩
    | succ n _ ih => exact ⟨(mono n).1.trans ih.1, ih.2.trans (mono n).2⟩
  obtain ⟨n1, h1⟩ : ∃ n, (S n).lo < x.1 := by
    obtain ⟨n, k⟩ := halving (S 0).lo hE.pos
    exact ⟨n, by by_contra c; rw [not_lt] at c; rw [(lows n c).2] at c; linarith⟩
  obtain ⟨n2, h2⟩ : ∃ n, x.1 < (S n).hi := by
    have p := h.start.pos.trans h.start.order
    obtain ⟨n, k⟩ := pow_unbounded_of_one_lt (x.1 / (S 0).hi) (one_lt_two (α := ℝ))
    exact ⟨n, by by_contra c; rw [not_lt] at c; rw [(highs n c).2] at c; rw [div_lt_iff₀ p] at k; linarith⟩
  set m := max n1 n2
  have l1 : (S m).lo < x.1 := (anti n1 m (le_max_left _ _)).1.trans_lt h1
  have l2 : x.1 < (S m).hi := h2.trans_le (anti n2 m (le_max_right _ _)).2
  -- the pieces over it, from there on
  obtain ⟨L, L0, hL⟩ := longest (S m).pieces
  have short : ∀ n, ∀ P ∈ (S (m + n)).pieces, x.1 ∈ Icc P.1 P.2 → (S m).lo ≤ P.1 ∧ P.2 ≤ (S m).hi ∧ P.2 - P.1 ≤ L / 2 ^ n := fun n => by
    induction n with
    | zero => exact fun P hP _ => ⟨((H m).inside P hP).1, ((H m).inside P hP).2.2, by simpa using hL P hP⟩
    | succ n ih =>
      intro Q hQ hx
      obtain ⟨a1, a2⟩ := anti m (m + n) (Nat.le_add_right _ _)
      rcases (h.turn (m + n)).only Q hQ with ⟨P, hP, -, hh⟩ | ⟨-, rfl⟩ | ⟨-, rfl⟩
      · obtain ⟨s1, s2⟩ := halves_short hh
        obtain ⟨t1, t2⟩ := s2 ((H (m + n)).inside P hP).2.1
        obtain ⟨i1, i2, i3⟩ := ih P hP ⟨t1.trans hx.1, hx.2.trans t2⟩
        refine ⟨i1.trans t1, t2.trans i2, ?_⟩
        rw [s1, pow_succ, ← div_div]; linarith
      · exact absurd hx.2 (not_le.mpr (a1.trans_lt l1))
      · exact absurd hx.1 (not_le.mpr (l2.trans_le a2))
  obtain ⟨δ, δ0, hδ⟩ := hE.small (S m).lo (S m).hi (H m).pos
  obtain ⟨n, hn'⟩ := halving L δ0
  obtain ⟨a1, a2⟩ := anti m (m + n) (Nat.le_add_right _ _)
  rcases (H (m + n)).cover x.1 hE.pos with d | ⟨P, hP, hx⟩ | ⟨-, k⟩ | ⟨-, k⟩
  · exact nd _ d
  · obtain ⟨i1, i2, i3⟩ := short n P hP hx
    obtain ⟨-, lt, -⟩ := (H (m + n)).inside P hP
    have u0 := (H m).pos.trans_le i1
    have top : ¬C P.1 P.2 < val x := not_lt.mpr (hT.piece _ _ u0 lt x.1 hx x.2)
    rcases (h.turn (m + n)).each P hP with c | ⟨p, hp, t⟩ | ⟨st, -⟩
    · exact top (c.trans_le (h_le hE (H (m + n + 1))))
    · exact nd (m + n + 1) (.inr ⟨p, hp, fun φ => (hT.test _ _ _ u0 lt t).2 x.1 hx φ⟩)
    · rcases hδ P.1 P.2 i1 lt i2 (i3.trans_lt hn') with c | ⟨p, t⟩
      · exact top c
      · exact st.2 p t
  · exact absurd k (not_le.mpr (a1.trans_lt l1))
  · exact absurd k (not_le.mpr (l2.trans_le a2))

include hT hE in
/-- **It ends.** -/
theorem weibullAny_frame_ends {S : ℕ → State} (h : Search val C below above T S) : ∃ n, Finished (S n) := by
  have H := search_holds hT h
  obtain ⟨N, hN⟩ := finds hT hE h
  have top : ∀ n, N ≤ n → (S n).h = val x := fun n hn => by
    induction n, hn using Nat.le_induction with
    | base => exact hN
    | succ n _ ih => exact le_antisymm (h_le hE (H (n + 1))) (ih ▸ (h.turn n).rises)
  -- the ends are settled
  have loShut : ∃ n, N ≤ n ∧ ¬(S n).loOpen := by
    by_contra c
    push Not at c
    obtain ⟨A, A0, hA⟩ := hE.low
    have e : ∀ k, (S (N + k)).lo = (S N).lo / 2 ^ k := fun k => by
      induction k with
      | zero => simp
      | succ k ih =>
        rcases (h.turn (N + k)).lower with ⟨-, b, -⟩ | ⟨-, -, b, -⟩ | ⟨-, -, -, e, -⟩
        · exact absurd (c (N + k + 1) (by omega)) b
        · exact absurd (c (N + k + 1) (by omega)) b
        · change (S (N + k + 1)).lo = _; rw [e, ih, pow_succ]; ring
    obtain ⟨k, hk⟩ := halving (S N).lo A0
    rcases (h.turn (N + k)).lower with ⟨-, b, -⟩ | ⟨-, -, b, -⟩ | ⟨-, b, -⟩
    · exact b (c (N + k + 1) (by omega))
    · exact b (c (N + k + 1) (by omega))
    · refine b ?_
      rw [top _ (Nat.le_add_right _ _)]
      exact hA _ (H (N + k)).pos (by rw [e]; exact hk.le)
  have hiShut : ∃ n, N ≤ n ∧ ¬(S n).hiOpen := by
    by_contra c
    push Not at c
    obtain ⟨A, hA⟩ := hE.high
    have e : ∀ k, (S (N + k)).hi = (S N).hi * 2 ^ k := fun k => by
      induction k with
      | zero => simp
      | succ k ih =>
        rcases (h.turn (N + k)).upper with ⟨-, b, -⟩ | ⟨-, -, b, -⟩ | ⟨-, -, -, e, -⟩
        · exact absurd (c (N + k + 1) (by omega)) b
        · exact absurd (c (N + k + 1) (by omega)) b
        · change (S (N + k + 1)).hi = _; rw [e, ih, pow_succ]; ring
    have p := (H N).pos.trans (H N).order
    obtain ⟨k, hk⟩ := pow_unbounded_of_one_lt (A / (S N).hi) (one_lt_two (α := ℝ))
    rw [div_lt_iff₀ p] at hk
    rcases (h.turn (N + k)).upper with ⟨-, b, -⟩ | ⟨-, -, b, -⟩ | ⟨-, b, -⟩
    · exact b (c (N + k + 1) (by omega))
    · exact b (c (N + k + 1) (by omega))
    · refine b ?_
      rw [top _ (Nat.le_add_right _ _)]
      exact hA _ (by rw [e]; linarith)
  obtain ⟨n1, N1, s1⟩ := loShut
  obtain ⟨n2, N2, s2⟩ := hiShut
  have stay : ∀ {n k : ℕ}, n ≤ k → (¬(S n).loOpen → ¬(S k).loOpen ∧ (S k).lo = (S n).lo) ∧ (¬(S n).hiOpen → ¬(S k).hiOpen ∧ (S k).hi = (S n).hi) := fun {n k} hk => by
    induction k, hk using Nat.le_induction with
    | base => exact ⟨fun a => ⟨a, rfl⟩, fun a => ⟨a, rfl⟩⟩
    | succ k _ ih =>
      constructor
      · intro a
        obtain ⟨b, e⟩ := ih.1 a
        rcases (h.turn k).lower with ⟨-, c, e'⟩ | ⟨c, -⟩ | ⟨c, -⟩
        · exact ⟨c, e'.trans e⟩
        · exact absurd c b
        · exact absurd c b
      · intro a
        obtain ⟨b, e⟩ := ih.2 a
        rcases (h.turn k).upper with ⟨-, c, e'⟩ | ⟨c, -⟩ | ⟨c, -⟩
        · exact ⟨c, e'.trans e⟩
        · exact absurd c b
        · exact absurd c b
  set m := max n1 n2
  obtain ⟨a1, -⟩ := (stay (le_max_left n1 n2)).1 s1
  obtain ⟨a2, -⟩ := (stay (le_max_right n1 n2)).2 s2
  -- from there on all pieces are halves of those before
  obtain ⟨L, L0, hL⟩ := longest (S m).pieces
  have short : ∀ n, ∀ P ∈ (S (m + n)).pieces, P.2 - P.1 ≤ L / 2 ^ n := fun n => by
    induction n with
    | zero => exact fun P hP => by simpa using hL P hP
    | succ n ih =>
      intro Q hQ
      rcases (h.turn (m + n)).only Q hQ with ⟨P, hP, -, hh⟩ | ⟨o, -⟩ | ⟨o, -⟩
      · rw [(halves_short hh).1, pow_succ, ← div_div]; linarith [ih P hP]
      · exact absurd o ((stay (n := m) (k := m + n + 1) (by omega)).1 a1).1
      · exact absurd o ((stay (n := m) (k := m + n + 1) (by omega)).2 a2).1
  obtain ⟨δ, δ0, hδ⟩ := hE.small (S m).lo (S m).hi (H m).pos
  obtain ⟨n, hn⟩ := halving L δ0
  have k0 := stay (n := m) (k := m + n) (by omega)
  have k1 := stay (n := m) (k := m + n + 1) (by omega)
  refine ⟨m + n + 1, (k1.1 a1).1, (k1.2 a2).1, List.eq_nil_iff_forall_not_mem.mpr fun Q hQ => ?_⟩
  rcases (h.turn (m + n)).only Q hQ with ⟨P, hP, st, -⟩ | ⟨o, -⟩ | ⟨o, -⟩
  · obtain ⟨i1, lt, i2⟩ := (H (m + n)).inside P hP
    rw [(k0.1 a1).2] at i1
    rw [(k0.2 a2).2] at i2
    rcases hδ P.1 P.2 i1 lt i2 ((short n P hP).trans_lt hn) with c | ⟨p, t⟩
    · exact st.1 (by rw [top (m + n) (by have := le_max_left n1 n2; omega)]; exact c)
    · exact st.2 p t
  · exact absurd o (k1.1 a1).1
  · exact absurd o (k1.2 a2).1
end

end Surpyval.WeibullAnySearch

#print axioms Surpyval.WeibullAnySearch.weibullAny_frame_right
#print axioms Surpyval.WeibullAnySearch.weibullAny_frame_ends
