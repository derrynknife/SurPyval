import Mathlib

/-!
# Ranges, and how far a slope's range says that a value moves

For `docs/proofs/general_prover.rst`, Theorem 1 and Lemma 5 (b). A range (`Span`) has two ends in `[-∞, ∞]`. `Rises S w a b` says that going from the value `a` to the value `b` over a way `w > 0` is as slopes in `S` allow: `b` is at least `a + δ w` for every number `δ` not above the lower end, and at most that for every `δ` not
below the upper one. For numbers that is that `(b - a) / w` is in `S` (`rises_real`), and it is met where both are the same infinity (`rises_same`): the claim in the proof of Lemma 5 (b).

It is carried through a sum (`rises_plus`, with `∞ - ∞ = ∞`), a product (`rises_mul`, with `0 * ∞ = 0`) and a function (`rises_through`).
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

/-- A range of numbers, its ends included; they can be infinite. -/
structure Span where
  lo : EReal
  hi : EReal

namespace Span

def has (S : Span) (a : EReal) : Prop := S.lo ≤ a ∧ a ≤ S.hi
/-- everything -/
noncomputable def all : Span := ⟨⊥, ⊤⟩
noncomputable def zero : Span := ⟨0, 0⟩
noncomputable def neg (S : Span) : Span := ⟨-S.hi, -S.lo⟩
def Bounded (S : Span) : Prop := ⊥ < S.lo ∧ S.hi < ⊤

lemma has_neg {S : Span} {a : EReal} : S.neg.has a ↔ S.has (-a) := by
  unfold has neg
  constructor
  · rintro ⟨h1, h2⟩; exact ⟨EReal.le_neg_of_le_neg h2, EReal.neg_le.mp h1⟩
  · rintro ⟨h1, h2⟩; exact ⟨EReal.neg_le.mp h2, EReal.le_neg_of_le_neg h1⟩

lemma neg_neg (S : Span) : S.neg.neg = S := by simp [neg]

lemma has_between {S : Span} {a b c : EReal} (ha : S.has a) (hb : S.has b) (h1 : a ≤ c) (h2 : c ≤ b) : S.has c := ⟨ha.1.trans h1, h2.trans hb.2⟩

lemma has_lo {S : Span} {a : EReal} (ha : S.has a) : S.has S.lo := ⟨le_rfl, ha.1.trans ha.2⟩
lemma has_hi {S : Span} {a : EReal} (ha : S.has a) : S.has S.hi := ⟨ha.1.trans ha.2, le_rfl⟩

end Span

/-- The sum, with `∞ - ∞ = ∞`. (In Mathlib it is `-∞`.) -/
noncomputable def plus (a b : EReal) : EReal := -(-a + -b)

lemma plus_real (a b : ℝ) : plus a b = ((a + b : ℝ) : EReal) := by
  unfold plus; rw [← EReal.coe_neg, ← EReal.coe_neg, ← EReal.coe_add, ← EReal.coe_neg]; congr 1; ring

lemma plus_comm (a b : EReal) : plus a b = plus b a := by unfold plus; rw [add_comm]

lemma plus_top (a : EReal) : plus a ⊤ = ⊤ := by unfold plus; simp
lemma top_plus (a : EReal) : plus ⊤ a = ⊤ := by rw [plus_comm, plus_top]

lemma plus_bot {a : EReal} (h : a ≠ ⊤) : plus a ⊥ = ⊥ := by
  unfold plus
  rw [EReal.neg_bot, EReal.add_top_of_ne_bot (by simpa using h), EReal.neg_top]

lemma plus_mono {a b c d : EReal} (h1 : a ≤ b) (h2 : c ≤ d) : plus a c ≤ plus b d := by
  unfold plus; exact EReal.neg_le_neg_iff.mpr (add_le_add (EReal.neg_le_neg_iff.mpr h1) (EReal.neg_le_neg_iff.mpr h2))

lemma plus_shift (a b : EReal) (x y : ℝ) : plus (a + (x : EReal)) (b + (y : EReal)) = plus a b + ((x + y : ℝ) : EReal) := by
  induction a with
  | top => rw [EReal.top_add_coe, top_plus, top_plus, EReal.top_add_coe]
  | bot =>
    rw [EReal.bot_add]
    induction b with
    | top => rw [EReal.top_add_coe, plus_top, EReal.top_add_coe]
    | bot => rw [EReal.bot_add, plus_bot (by simp), EReal.bot_add]
    | coe b => rw [← EReal.coe_add, plus_comm, plus_comm ⊥, plus_bot (EReal.coe_ne_top _), plus_bot (EReal.coe_ne_top _), EReal.bot_add]
  | coe a =>
    induction b with
    | top => rw [EReal.top_add_coe, plus_top, plus_top, EReal.top_add_coe]
    | bot => rw [EReal.bot_add, ← EReal.coe_add, plus_bot (EReal.coe_ne_top _), plus_bot (EReal.coe_ne_top _), EReal.bot_add]
    | coe b =>
      rw [← EReal.coe_add, ← EReal.coe_add, plus_real, plus_real, ← EReal.coe_add]; congr 1; ring

/-! ## The claim -/

/-- From `a` to `b` over a way `w`, as slopes in `S` allow. -/
def Rises (S : Span) (w : ℝ) (a b : EReal) : Prop := ∀ δ : ℝ, ((δ : EReal) ≤ S.lo → a + ((δ * w : ℝ) : EReal) ≤ b) ∧ (S.hi ≤ δ → b ≤ a + ((δ * w : ℝ) : EReal))

variable {S T V P Q : Span} {w : ℝ} {a b c d : EReal}

lemma shift_neg (a : EReal) (x : ℝ) : -(a + (x : EReal)) = -a + ((-x : ℝ) : EReal) := by
  induction a with
  | top => simp
  | bot => simp
  | coe a => rw [← EReal.coe_add, ← EReal.coe_neg, ← EReal.coe_neg, ← EReal.coe_add]; congr 1; ring

lemma rises_neg : Rises S.neg w (-a) (-b) ↔ Rises S w a b := by
  have key : ∀ {S : Span} {a b : EReal}, Rises S w a b → Rises S.neg w (-a) (-b) := fun {S a b} h δ => by
    obtain ⟨h1, h2⟩ := h (-δ)
    constructor
    · intro hδ
      have : S.hi ≤ ((-δ : ℝ) : EReal) := by rw [EReal.coe_neg]; exact EReal.le_neg_of_le_neg hδ
      have := EReal.neg_le_neg_iff.mpr (h2 this)
      rw [shift_neg] at this
      convert this using 3; ring
    · intro hδ
      have : ((-δ : ℝ) : EReal) ≤ S.lo := by rw [EReal.coe_neg]; exact EReal.neg_le.mp hδ
      have := EReal.neg_le_neg_iff.mpr (h1 this)
      rw [shift_neg] at this
      convert this using 3; ring
  refine ⟨fun h => ?_, key⟩
  have := key h
  rwa [Span.neg_neg, _root_.neg_neg, _root_.neg_neg] at this

/-- Where there is nothing to say: it starts at the bottom or ends at the top, or the range has no such end. -/
lemma rises_of (h1 : S.lo = ⊥ ∨ a = ⊥ ∨ b = ⊤) (h2 : S.hi = ⊤ ∨ b = ⊥ ∨ a = ⊤) : Rises S w a b := by
  intro δ
  constructor
  · intro hδ
    rcases h1 with h | h | h
    · rw [h] at hδ; exact absurd (le_bot_iff.mp hδ) (EReal.coe_ne_bot _)
    · rw [h, EReal.bot_add]; exact bot_le
    · rw [h]; exact le_top
  · intro hδ
    rcases h2 with h | h | h
    · rw [h] at hδ; exact absurd (top_le_iff.mp hδ) (EReal.coe_ne_top _)
    · rw [h]; exact bot_le
    · rw [h, EReal.top_add_coe]; exact le_top

lemma rises_same (h : a = ⊤ ∨ a = ⊥) : Rises S w a a := rises_of (by tauto) (by tauto)

/-- **For numbers** it says that the quotient is in the range. -/
lemma rises_real {x y : ℝ} (hw : 0 < w) : Rises S w x y ↔ S.has (((y - x) / w : ℝ) : EReal) := by
  have e : ∀ δ : ℝ, (x : EReal) + ((δ * w : ℝ) : EReal) = ((x + δ * w : ℝ) : EReal) := fun δ => (EReal.coe_add _ _).symm
  constructor
  · intro h
    constructor
    · by_contra hc
      obtain ⟨δ, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
      have := (h δ).1 h2.le
      rw [e, EReal.coe_le_coe_iff] at this
      rw [EReal.coe_lt_coe_iff, div_lt_iff₀ hw] at h1; linarith
    · by_contra hc
      obtain ⟨δ, h1, h2⟩ := EReal.lt_iff_exists_real_btwn.mp (not_le.mp hc)
      have := (h δ).2 h1.le
      rw [e, EReal.coe_le_coe_iff] at this
      rw [EReal.coe_lt_coe_iff, lt_div_iff₀ hw] at h2; linarith
  · rintro ⟨h1, h2⟩ δ
    rw [e, EReal.coe_le_coe_iff, EReal.coe_le_coe_iff]
    constructor
    · intro hδ
      have := EReal.coe_le_coe_iff.mp (hδ.trans h1)
      rw [le_div_iff₀ hw] at this; linarith
    · intro hδ
      have := EReal.coe_le_coe_iff.mp (h2.trans hδ)
      rw [div_le_iff₀ hw] at this; linarith

/-- Up over an infinite way: the range has no upper end. -/
lemma rises_far (h : Rises S w a b) (hab : a < b) (hi : a = ⊥ ∨ b = ⊤) : S.hi = ⊤ := by
  by_contra hc
  obtain ⟨δ, h1, -⟩ := EReal.lt_iff_exists_real_btwn.mp (lt_top_iff_ne_top.mpr hc)
  have := (h δ).2 h1.le
  rcases hi with rfl | rfl
  · rw [EReal.bot_add] at this; exact absurd (le_bot_iff.mp this) hab.ne'
  · have k := top_le_iff.mp this
    induction a with
    | top => exact lt_irrefl _ hab
    | bot => rw [EReal.bot_add] at k; exact bot_ne_top k
    | coe a => rw [← EReal.coe_add] at k; exact EReal.coe_ne_top _ k

lemma rises_stay (hw : 0 < w) (h : S.has 0) (a : EReal) : Rises S w a a := by
  induction a with
  | top => exact rises_same (Or.inl rfl)
  | bot => exact rises_same (Or.inr rfl)
  | coe a => rw [rises_real hw]; simpa using h

/-- Up, with a range that goes from 0 or below without an upper end. -/
lemma rises_up (hw : 0 < w) (hab : a ≤ b) (h1 : S.lo ≤ 0) (h2 : S.hi = ⊤) : Rises S w a b := fun δ => by
  constructor
  · intro hδ
    have : δ ≤ 0 := by have := hδ.trans h1; exact_mod_cast this
    have k : ((δ * w : ℝ) : EReal) ≤ 0 := by exact_mod_cast mul_nonpos_of_nonpos_of_nonneg this hw.le
    calc a + ((δ * w : ℝ) : EReal) ≤ a + 0 := add_le_add le_rfl k
      _ = a := add_zero a
      _ ≤ b := hab
  · intro hδ; rw [h2] at hδ; exact absurd (top_le_iff.mp hδ) (EReal.coe_ne_top _)

/-- No slope at all. -/
lemma rises_none (hw : 0 < w) : Rises Span.zero w a b ↔ a = b := by
  constructor
  · intro h
    obtain ⟨h1, h2⟩ := h 0
    simp only [Span.zero, EReal.coe_zero, le_refl, zero_mul, add_zero, true_implies] at h1 h2
    exact le_antisymm h1 h2
  · rintro rfl; exact rises_stay hw ⟨le_rfl, le_rfl⟩ a

lemma rises_wider (h : Rises S w a b) (h1 : T.lo ≤ S.lo) (h2 : S.hi ≤ T.hi) : Rises T w a b := fun δ => ⟨fun hδ => (h δ).1 (hδ.trans h1), fun hδ => (h δ).2 (h2.trans hδ)⟩

/-- What two ranges say together: their overlap. -/
lemma rises_both (h : Rises S w a b) (h' : Rises T w a b) : Rises ⟨max S.lo T.lo, min S.hi T.hi⟩ w a b := fun δ =>
  ⟨fun hδ => (le_max_iff.mp hδ).elim (h δ).1 (h' δ).1, fun hδ => (min_le_iff.mp hδ).elim (h δ).2 (h' δ).2⟩

/-- A number below a sum is a sum of numbers below the two. -/
lemma split_below {x y : EReal} {δ : ℝ} (h : (δ : EReal) ≤ x + y) : ∃ δ₁ δ₂ : ℝ, (δ₁ : EReal) ≤ x ∧ (δ₂ : EReal) ≤ y ∧ δ₁ + δ₂ = δ := by
  induction x with
  | bot => rw [EReal.bot_add] at h; exact absurd (le_bot_iff.mp h) (EReal.coe_ne_bot _)
  | top =>
    have hy : y ≠ ⊥ := by rintro rfl; rw [EReal.add_bot] at h; exact absurd (le_bot_iff.mp h) (EReal.coe_ne_bot _)
    obtain ⟨z, -, hz⟩ := EReal.lt_iff_exists_real_btwn.mp (bot_lt_iff_ne_bot.mpr hy)
    exact ⟨δ - z, z, le_top, hz.le, by ring⟩
  | coe x =>
    refine ⟨x, δ - x, le_rfl, ?_, by ring⟩
    induction y with
    | bot => rw [EReal.add_bot] at h; exact absurd (le_bot_iff.mp h) (EReal.coe_ne_bot _)
    | top => exact le_top
    | coe y => rw [← EReal.coe_add, EReal.coe_le_coe_iff] at h; rw [EReal.coe_le_coe_iff]; linarith

lemma split_above {x y : EReal} {δ : ℝ} (h : plus x y ≤ (δ : EReal)) : ∃ δ₁ δ₂ : ℝ, x ≤ (δ₁ : EReal) ∧ y ≤ (δ₂ : EReal) ∧ δ₁ + δ₂ = δ := by
  have : ((-δ : ℝ) : EReal) ≤ -x + -y := by rw [EReal.coe_neg]; exact EReal.neg_le.mp h
  obtain ⟨δ₁, δ₂, h1, h2, h3⟩ := split_below this
  exact ⟨-δ₁, -δ₂, by rw [EReal.coe_neg]; exact EReal.le_neg_of_le_neg h1, by rw [EReal.coe_neg]; exact EReal.le_neg_of_le_neg h2, by linarith⟩

/-- **A sum.** -/
lemma rises_plus (hS : Rises S w a b) (hT : Rises T w c d) (h1 : Q.lo ≤ S.lo + T.lo) (h2 : plus S.hi T.hi ≤ Q.hi) : Rises Q w (plus a c) (plus b d) := fun δ => by
  constructor
  · intro hδ
    obtain ⟨x, y, hx, hy, rfl⟩ := split_below (hδ.trans h1)
    rw [add_mul, ← plus_shift]; exact plus_mono ((hS x).1 hx) ((hT y).1 hy)
  · intro hδ
    obtain ⟨x, y, hx, hy, rfl⟩ := split_above (h2.trans hδ)
    rw [add_mul, ← plus_shift]; exact plus_mono ((hS x).2 hx) ((hT y).2 hy)

/-- One step after the other. -/
lemma rises_trans (hS : Rises S w a b) (hT : Rises T w b c) (h1 : Q.lo ≤ S.lo + T.lo) (h2 : plus S.hi T.hi ≤ Q.hi) : Rises Q w a c := fun δ => by
  have e : ∀ x y : ℝ, a + (((x + y) * w : ℝ) : EReal) = a + ((x * w : ℝ) : EReal) + ((y * w : ℝ) : EReal) := fun x y => by rw [add_mul, EReal.coe_add, add_assoc]
  constructor
  · intro hδ
    obtain ⟨x, y, hx, hy, rfl⟩ := split_below (hδ.trans h1)
    rw [e]; exact (add_le_add ((hS x).1 hx) le_rfl).trans ((hT y).1 hy)
  · intro hδ
    obtain ⟨x, y, hx, hy, rfl⟩ := split_above (h2.trans hδ)
    rw [e]; exact ((hT y).2 hy).trans (add_le_add ((hS x).2 hx) le_rfl)

/-! ## A product -/

/-- Where a value of one factor is infinite and the other is above 0: the lower end. -/
lemma mul_low (ha : 0 < a) (hb : 0 < b) (hT : Rises T w c d) (hcd : (c = ⊤ ∨ c = ⊥) ∨ d = ⊤ ∨ d = ⊥) (hQ : T.lo = ⊥ → Q.lo = ⊥) : Q.lo = ⊥ ∨ a * c = ⊥ ∨ b * d = ⊤ := by
  by_cases h1 : a * c = ⊥
  · exact Or.inr (Or.inl h1)
  by_cases h2 : b * d = ⊤
  · exact Or.inr (Or.inr h2)
  refine Or.inl (hQ ?_)
  have c1 : c ≠ ⊥ := by rintro rfl; exact h1 (EReal.mul_bot_of_pos ha)
  have d1 : d ≠ ⊤ := by rintro rfl; exact h2 (EReal.mul_top_of_pos hb)
  have hlt : d < c := by
    rcases hcd with (rfl | rfl) | rfl | rfl
    · exact lt_top_iff_ne_top.mpr d1
    · exact absurd rfl c1
    · exact absurd rfl d1
    · exact bot_lt_iff_ne_bot.mpr c1
  have := rises_far (rises_neg.mpr hT) (EReal.neg_lt_neg_iff.mpr hlt) (by
    rcases hcd with (rfl | rfl) | rfl | rfl
    · left; simp
    · exact absurd rfl c1
    · exact absurd rfl d1
    · right; simp)
  simpa [Span.neg] using this

/-- What the ranges of the two factors `V`, `U` and of their slopes `S`, `T` have to give for that of the product, `Q`: any range that holds `s u + v t`. -/
def MulSpan (V U S T Q : Span) : Prop := ∀ s u v t, S.has s → U.has u → V.has v → T.has t → Q.lo ≤ s * u + v * t ∧ plus (s * u) (v * t) ≤ Q.hi

lemma MulSpan.comm {V U S T Q : Span} (h : MulSpan V U S T Q) : MulSpan U V T S Q := fun s u v t hs hu hv ht => by
  have := h t v u s ht hv hu hs
  rw [add_comm, mul_comm s, mul_comm v, plus_comm]; exact this

lemma plus_neg_neg (a b : EReal) : plus (-a) (-b) = -(a + b) := by unfold plus; simp
lemma neg_plus (a b : EReal) : -(plus a b) = -a + -b := by unfold plus; simp

/-- With one factor turned round. -/
lemma MulSpan.turn {V U S T Q : Span} (h : MulSpan V U S T Q) : MulSpan V.neg U S.neg T Q.neg := fun s u v t hs hu hv ht => by
  obtain ⟨h1, h2⟩ := h (-s) u (-v) t (Span.has_neg.mp hs) hu (Span.has_neg.mp hv) ht
  rw [EReal.neg_mul, EReal.neg_mul] at h1 h2
  rw [plus_neg_neg] at h2
  constructor
  · exact EReal.neg_le.mp h2
  · have : -(plus (s * u) (v * t)) = -(s * u) + -(v * t) := neg_plus _ _
    rw [← this] at h1; exact EReal.le_neg_of_le_neg h1

lemma mul_low_end {V U S T Q : Span} (h : MulSpan V U S T Q) {s u v : EReal} (hs : S.has s) (hu : U.has u) (hv : V.has v) (v0 : 0 < v) (hT : T.lo = ⊥) : Q.lo = ⊥ := by
  have := (h s u v ⊥ hs hu hv ⟨by rw [hT], bot_le⟩).1
  rw [EReal.mul_bot_of_pos v0, EReal.add_bot] at this
  exact le_bot_iff.mp this

/-- Two values of a range that does not hold 0 have one sign. -/
lemma one_sign {V : Span} (h0 : ¬V.has 0) (ha : V.has a) (hb : V.has b) : (0 < a ∧ 0 < b) ∨ (a < 0 ∧ b < 0) := by
  rcases lt_trichotomy a 0 with h | h | h <;> rcases lt_trichotomy b 0 with k | k | k
  · exact Or.inr ⟨h, k⟩
  · exact absurd (k ▸ hb) h0
  · exact absurd (Span.has_between ha hb h.le k.le) h0
  · exact absurd (h ▸ ha) h0
  · exact absurd (h ▸ ha) h0
  · exact absurd (h ▸ ha) h0
  · exact absurd (Span.has_between hb ha k.le h.le) h0
  · exact absurd (k ▸ hb) h0
  · exact Or.inl ⟨h, k⟩

/-- **A product**, where the third jump, 0 times infinity, does not come up. -/
lemma rises_mul {U : Span} (hw : 0 < w) (hS : Rises S w a b) (hT : Rises T w c d) (ha : V.has a) (hb : V.has b) (hc : U.has c) (hd : U.has d) {s t : EReal} (hs : S.has s) (ht : T.has t) (h : MulSpan V U S T Q)
    (j1 : U.has ⊤ ∨ U.has ⊥ → ¬V.has 0) (j2 : V.has ⊤ ∨ V.has ⊥ → ¬U.has 0) : Rises Q w (a * c) (b * d) := by
  -- a value of the second factor is infinite, the first is above 0
  have pos : ∀ {S T V U Q : Span} {a b c d s t : EReal}, Rises S w a b → Rises T w c d → V.has a → V.has b → U.has c → U.has d → S.has s → T.has t → MulSpan V U S T Q → 0 < a → 0 < b →
      ((c = ⊤ ∨ c = ⊥) ∨ d = ⊤ ∨ d = ⊥) → Rises Q w (a * c) (b * d) := by
    intro S T V U Q a b c d s t hS hT ha hb hc hd hs ht h a0 b0 hcd
    refine rises_of (mul_low a0 b0 hT hcd fun hl => mul_low_end h hs hc ha a0 hl) ?_
    -- the upper end, with the second factor turned round
    have hT' := rises_neg.mpr hT
    have h' : MulSpan V U.neg S T.neg Q.neg := h.comm.turn.comm
    have := mul_low (Q := Q.neg) a0 b0 hT' (by simpa [EReal.neg_eq_top_iff, EReal.neg_eq_bot_iff, or_comm] using hcd) fun hl =>
      mul_low_end h' hs (Span.has_neg.mpr (by rw [neg_neg]; exact hc)) ha a0 hl
    rw [mul_neg, mul_neg] at this
    simp only [Span.neg, EReal.neg_eq_bot_iff, EReal.neg_eq_top_iff] at this
    tauto
  -- the first factor of either sign
  have either : ∀ {S T V U Q : Span} {a b c d s t : EReal}, Rises S w a b → Rises T w c d → V.has a → V.has b → U.has c → U.has d → S.has s → T.has t → MulSpan V U S T Q → ¬V.has 0 →
      ((c = ⊤ ∨ c = ⊥) ∨ d = ⊤ ∨ d = ⊥) → Rises Q w (a * c) (b * d) := by
    intro S T V U Q a b c d s t hS hT ha hb hc hd hs ht h h0 hcd
    rcases one_sign h0 ha hb with ⟨a0, b0⟩ | ⟨a0, b0⟩
    · exact pos hS hT ha hb hc hd hs ht h a0 b0 hcd
    · have := pos (rises_neg.mpr hS) hT (Span.has_neg.mpr (by rwa [neg_neg])) (Span.has_neg.mpr (by rwa [neg_neg])) hc hd (Span.has_neg.mpr (by rwa [neg_neg])) ht h.turn
        (by rw [← EReal.neg_lt_neg_iff] at a0; simpa using a0) (by rw [← EReal.neg_lt_neg_iff] at b0; simpa using b0) hcd
      rw [EReal.neg_mul, EReal.neg_mul] at this
      exact rises_neg.mp this
  by_cases hcd : (c = ⊤ ∨ c = ⊥) ∨ d = ⊤ ∨ d = ⊥
  · refine either hS hT ha hb hc hd hs ht h (j1 ?_) hcd
    rcases hcd with (rfl | rfl) | rfl | rfl <;> tauto
  by_cases hab : (a = ⊤ ∨ a = ⊥) ∨ b = ⊤ ∨ b = ⊥
  · have := either hT hS hc hd ha hb ht hs h.comm (j2 (by rcases hab with (rfl | rfl) | rfl | rfl <;> tauto)) hab
    rwa [mul_comm c, mul_comm d] at this
  -- all four are numbers
  push Not at hcd hab
  lift a to ℝ using hab.1
  lift b to ℝ using hab.2
  lift c to ℝ using hcd.1
  lift d to ℝ using hcd.2
  have q1 := (rises_real hw).mp hS
  have q2 := (rises_real hw).mp hT
  obtain ⟨k1, k2⟩ := h _ _ _ _ q1 hd ha q2
  have e : ((((b * d : ℝ) - (a * c : ℝ)) / w : ℝ) : EReal) = (((b - a) / w * d + a * ((d - c) / w) : ℝ) : EReal) := by congr 1; field_simp; ring
  rw [← EReal.coe_mul, ← EReal.coe_mul, rises_real hw, e]
  rw [← EReal.coe_mul, ← EReal.coe_mul] at k1 k2
  rw [← EReal.coe_add] at k1
  rw [plus_real] at k2
  exact ⟨k1, k2⟩

/-! ## A function -/

/-- What is asked of a function on a range `V` of its argument, with the range `P` of its slopes there: it is continuous, its values at two numbers are as far apart as slopes in `P` allow, and where it has a finite value at an infinity of `V`, `P` holds 0. -/
structure Through (φ : EReal → EReal) (V P : Span) : Prop where
  cont : ContinuousOn φ {t | V.has t}
  sec : ∀ s t : ℝ, s < t → V.has s → V.has t → Rises P (t - s) (φ s) (φ t)
  flat : ∀ c, V.has c → c = ⊤ ∨ c = ⊥ → φ c ≠ ⊤ → φ c ≠ ⊥ → P.has 0

/-- The function turned over. -/
lemma Through.over {φ : EReal → EReal} (h : Through φ V P) : Through (fun t => -φ t) V P.neg where
  cont := continuous_neg.comp_continuousOn h.cont
  sec := fun s t hst hs ht => rises_neg.mpr (h.sec s t hst hs ht)
  flat := fun c hc hc' h1 h2 => by
    rw [Span.has_neg, neg_zero]
    exact h.flat c hc hc' (fun e => h2 (by rw [e]; rfl)) (fun e => h1 (by rw [e]; rfl))

/-- Its argument turned round. -/
lemma Through.back {φ : EReal → EReal} (h : Through φ V P) : Through (fun t => φ (-t)) V.neg P.neg where
  cont := h.cont.comp continuous_neg.continuousOn fun t ht => Span.has_neg.mp ht
  sec := fun s t hst hs ht => by
    have := h.sec (-t) (-s) (by linarith) (by rw [EReal.coe_neg]; exact Span.has_neg.mp ht) (by rw [EReal.coe_neg]; exact Span.has_neg.mp hs)
    intro δ
    obtain ⟨h1, h2⟩ := this (-δ)
    have e : ∀ a b : EReal, a + (((-δ) * (-s - -t) : ℝ) : EReal) ≤ b → a ≤ b + ((δ * (t - s) : ℝ) : EReal) := fun a b hab => by
      have k := add_le_add hab (le_refl (((δ * (t - s) : ℝ)) : EReal))
      rw [add_assoc, ← EReal.coe_add] at k
      have z : (-δ) * (-s - -t) + δ * (t - s) = 0 := by ring
      rwa [z, EReal.coe_zero, add_zero] at k
    have e' : ∀ a b : EReal, b ≤ a + (((-δ) * (-s - -t) : ℝ) : EReal) → b + ((δ * (t - s) : ℝ) : EReal) ≤ a := fun a b hab => by
      have k := add_le_add hab (le_refl (((δ * (t - s) : ℝ)) : EReal))
      rw [add_assoc a, ← EReal.coe_add] at k
      have z : (-δ) * (-s - -t) + δ * (t - s) = 0 := by ring
      rwa [z, EReal.coe_zero, add_zero] at k
    rw [EReal.coe_neg, EReal.coe_neg] at h1 h2
    constructor
    · intro hδ
      exact e' _ _ (h2 (EReal.le_neg_of_le_neg hδ))
    · intro hδ
      exact e _ _ (h1 (EReal.neg_le.mp hδ))
  flat := fun c hc hc' h1 h2 => by
    rw [Span.has_neg, neg_zero]
    exact h.flat (-c) (Span.has_neg.mp hc) (by rcases hc' with rfl | rfl <;> simp) h1 h2

/-- Close above the lower of two arguments there is a number at which a continuous function is next to its value there. -/
lemma number_near {φ : EReal → EReal} (hc : ContinuousOn φ {t | V.has t}) (ha : V.has a) (hb : V.has b) (hab : a < b) {m : EReal} (hm : φ a < m) : ∃ s : ℝ, a ≤ s ∧ (s : EReal) < b ∧ φ s < m := by
  induction a with
  | top => exact absurd hab not_top_lt
  | coe a => exact ⟨a, le_rfl, hab, hm⟩
  | bot =>
    have sub : Ioo ⊥ b ⊆ {t | V.has t} := fun t ht => Span.has_between ha hb ht.1.le ht.2.le
    have k : Tendsto φ (𝓝[Ioo ⊥ b] ⊥) (𝓝 (φ ⊥)) := (hc ⊥ ha).mono sub
    rw [nhdsWithin_Ioo_eq_nhdsGT hab] at k
    have : (𝓝[>] (⊥ : EReal)).NeBot := nhdsGT_neBot_of_exists_gt ⟨b, hab⟩
    obtain ⟨t, h1, h2⟩ := ((k.eventually (gt_mem_nhds hm)).and (Ioo_mem_nhdsGT hab)).exists
    lift t to ℝ using ⟨(h2.2.trans_le le_top).ne, h2.1.ne'⟩
    exact ⟨t, bot_le, h2.2, h1⟩

/-- With values that rise there is a slope above 0. -/
lemma up_somewhere {φ : EReal → EReal} (h : Through φ V P) (ha : V.has a) (hb : V.has b) (hab : a < b) (hφ : φ a < φ b) : 0 < P.hi := by
  obtain ⟨c, hac, hcb⟩ := exists_between hab
  obtain ⟨m, hm1, hm2⟩ := exists_between hφ
  have hc := Span.has_between ha hb hac.le hcb.le
  -- a number on either side of the middle
  obtain ⟨s, s1, s2, s3⟩ := number_near h.cont ha hc hac hm1
  obtain ⟨t', t1, t2, t3⟩ := number_near (a := -b) (b := -c) (m := -m) (φ := fun t => -φ (-t)) h.over.back.cont (Span.has_neg.mpr (by rwa [neg_neg])) (Span.has_neg.mpr (by rwa [neg_neg]))
    (EReal.neg_lt_neg_iff.mpr hcb) (by rw [neg_neg]; exact EReal.neg_lt_neg_iff.mpr hm2)
  have t3' : m < φ ((-t' : ℝ) : EReal) := by rw [EReal.coe_neg]; exact EReal.neg_lt_neg_iff.mp t3
  have t2' : c < ((-t' : ℝ) : EReal) := by rw [EReal.coe_neg]; exact EReal.lt_neg_comm.mp t2
  have t1' : ((-t' : ℝ) : EReal) ≤ b := by rw [EReal.coe_neg]; exact EReal.neg_le.mp t1
  have st : s < -t' := EReal.coe_lt_coe_iff.mp (s2.trans t2')
  have k := h.sec s (-t') st (Span.has_between ha hb s1 (s2.le.trans hcb.le)) (Span.has_between ha hb (hac.le.trans t2'.le) t1')
  by_contra hcon
  have := (k 0).2 (by simpa using hcon)
  rw [zero_mul, EReal.coe_zero, add_zero] at this
  exact absurd (s3.trans t3') (not_lt.mpr this)

/-- **A function of a part**: `Q` holds every product of a slope of the function and one of the part. -/
lemma rises_through {φ : EReal → EReal} (hw : 0 < w) (h : Through φ V P) (hS : Rises S w a b) (ha : V.has a) (hb : V.has b) {p s : EReal} (hp : P.has p) (hs : S.has s) (hQ : ∀ p s, P.has p → S.has s → Q.has (p * s)) :
    Rises Q w (φ a) (φ b) := by
  -- the function and the part rise
  have up : ∀ {φ : EReal → EReal} {S V P Q : Span} {a b p s : EReal}, Through φ V P → Rises S w a b → V.has a → V.has b → P.has p → S.has s → (∀ p s, P.has p → S.has s → Q.has (p * s)) → a < b → φ a < φ b → Rises Q w (φ a) (φ b) := by
    intro φ S V P Q a b p s h hS ha hb hp hs hQ hab hφ
    have p0 := up_somewhere h ha hb hab hφ
    by_cases far : a = ⊥ ∨ b = ⊤
    · have top := rises_far hS hab far
      have qt : Q.hi = ⊤ := by
        have := (hQ P.hi ⊤ (Span.has_hi hp) ⟨le_top, by rw [top]⟩).2
        rw [EReal.mul_top_of_pos p0] at this; exact top_le_iff.mp this
      by_cases ends : φ b = ⊤ ∨ φ a = ⊥
      · exact rises_of (by tauto) (Or.inl qt)
      push Not at ends
      have z : P.has 0 := by
        rcases far with rfl | rfl
        · exact h.flat _ ha (Or.inr rfl) (ne_top_of_lt hφ) ends.2
        · exact h.flat _ hb (Or.inl rfl) ends.1 (ne_bot_of_gt hφ)
      have := (hQ 0 s z hs).1
      rw [zero_mul] at this
      exact rises_up hw hφ.le this qt
    · push Not at far
      lift a to ℝ using ⟨ne_top_of_lt hab, far.1⟩
      lift b to ℝ using ⟨far.2, ne_bot_of_gt hab⟩
      have ab : a < b := EReal.coe_lt_coe_iff.mp hab
      have q := (rises_real hw).mp hS
      have q0 : 0 < (b - a) / w := div_pos (sub_pos.mpr ab) hw
      have k := h.sec a b ab ha hb
      by_cases inf : φ b = ⊤ ∨ φ a = ⊥
      · have top := rises_far k hφ inf.symm
        have hP : P.has ⊤ := ⟨le_top, by rw [top]⟩
        have := (hQ ⊤ _ hP q).2
        rw [EReal.top_mul_of_pos (by exact_mod_cast q0)] at this
        exact rises_of (by tauto) (Or.inl (top_le_iff.mp this))
      · push Not at inf
        obtain ⟨x, hx⟩ : ∃ x : ℝ, φ a = x := ⟨_, (EReal.coe_toReal (ne_top_of_lt hφ) inf.2).symm⟩
        obtain ⟨y, hy⟩ : ∃ y : ℝ, φ b = y := ⟨_, (EReal.coe_toReal inf.1 (ne_bot_of_gt hφ)).symm⟩
        rw [hx, hy] at k ⊢
        have := hQ _ _ ((rises_real (sub_pos.mpr ab)).mp k) q
        rw [← EReal.coe_mul] at this
        rw [rises_real hw]
        convert this using 2
        have := (sub_pos.mpr ab).ne'
        field_simp
  -- then of any sign
  have any : ∀ {φ : EReal → EReal} {S V P Q : Span} {a b p s : EReal}, Through φ V P → Rises S w a b → V.has a → V.has b → P.has p → S.has s → (∀ p s, P.has p → S.has s → Q.has (p * s)) → a < b → Rises Q w (φ a) (φ b) := by
    intro φ S V P Q a b p s h hS ha hb hp hs hQ hab
    rcases lt_trichotomy (φ a) (φ b) with hφ | hφ | hφ
    · exact up h hS ha hb hp hs hQ hab hφ
    · rw [← hφ]
      by_cases inf : φ a = ⊤ ∨ φ a = ⊥
      · exact rises_same inf
      · push Not at inf
        refine rises_stay hw ?_ _
        have z : P.has 0 := by
          by_cases far : a = ⊥ ∨ b = ⊤
          · rcases far with rfl | rfl
            · exact h.flat _ ha (Or.inr rfl) inf.1 inf.2
            · exact h.flat _ hb (Or.inl rfl) (hφ ▸ inf.1) (hφ ▸ inf.2)
          · push Not at far
            lift a to ℝ using ⟨ne_top_of_lt hab, far.1⟩
            lift b to ℝ using ⟨far.2, ne_bot_of_gt hab⟩
            have ab : a < b := EReal.coe_lt_coe_iff.mp hab
            have k := h.sec a b ab ha hb
            rw [← hφ] at k
            obtain ⟨x, hx⟩ : ∃ x : ℝ, φ a = x := ⟨_, (EReal.coe_toReal inf.1 inf.2).symm⟩
            rw [hx, rises_real (sub_pos.mpr ab)] at k
            simpa using k
        simpa using hQ 0 s z hs
    · have := up h.over hS ha hb (Span.has_neg.mpr (by rwa [neg_neg]) : P.neg.has (-p)) hs (Q := Q.neg) (fun p s hp hs => by rw [Span.has_neg, ← EReal.neg_mul]; exact hQ _ _ (Span.has_neg.mp hp) hs) hab (EReal.neg_lt_neg_iff.mpr hφ)
      exact rises_neg.mp this
  rcases lt_trichotomy a b with hab | rfl | hab
  · exact any h hS ha hb hp hs hQ hab
  · by_cases inf : a = ⊤ ∨ a = ⊥
    · by_cases inf' : φ a = ⊤ ∨ φ a = ⊥
      · exact rises_same inf'
      · push Not at inf'
        exact rises_stay hw (by simpa using hQ 0 s (h.flat _ ha inf inf'.1 inf'.2) hs) _
    · push Not at inf
      lift a to ℝ using inf
      have := (rises_real hw).mp hS
      rw [sub_self, zero_div, EReal.coe_zero] at this
      exact rises_stay hw (by simpa using hQ p 0 hp this) _
  · have := any h.back (rises_neg.mpr hS) (Span.has_neg.mpr (by rwa [neg_neg])) (Span.has_neg.mpr (by rwa [neg_neg])) (Span.has_neg.mpr (by rwa [neg_neg])) (Span.has_neg.mpr (by rwa [neg_neg])) (Q := Q)
      (fun p s hp hs => by have := hQ _ _ (Span.has_neg.mp hp) (Span.has_neg.mp hs); rwa [EReal.neg_mul, mul_neg, neg_neg] at this) (EReal.neg_lt_neg_iff.mpr hab)
    simpa using this

end Surpyval.GeneralProver
