import SurpyvalProofs.UniformAnyDefinitions

/-!
# The Uniform as a line

With `u = 1 / (b - a)` and `v = -a / (b - a)` the share failed by `x` is `u * x + v`, held between 0 and 1: formula (1) of `docs/proofs/uniform_any.rst`.

* `lineOf a b` is the point `(u, v)` of the law on `[a, b]`, and `startOf`, `endOf` read the ends off it.
* `mass P s e` is the formula (1) for the chance of `(s, e]`: the smaller of two lines less the larger of two. `chance_eq_mass`: the chance is `max 0 (mass ..)`.
* `alpha rows` and `beta rows` are the page's `α` and `β`, with `⊤` and `⊥` where there is none.
* `Tri α β` is the closed triangle `T` with its side `u = 0`. It is compact (`tri_compact`), and the laws in it are those with `a ≤ α` and `β ≤ b` (`mem_tri`).
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyLines

open UniformAnyDefinitions

/-! ## Laws and lines -/

/-- `(u, v)` of the law on `[a, b]`. -/
noncomputable def lineOf (a b : ℝ) : ℝ × ℝ := (1 / (b - a), -a / (b - a))

/-- The end `a` of the law with the line `P`. -/
noncomputable def startOf (P : ℝ × ℝ) : ℝ := -P.2 / P.1

/-- The end `b` of the law with the line `P`. -/
noncomputable def endOf (P : ℝ × ℝ) : ℝ := (1 - P.2) / P.1

lemma lineOf_pos {a b : ℝ} (h : a < b) : 0 < (lineOf a b).1 := one_div_pos.2 (sub_pos.2 h)

lemma start_lt_end {P : ℝ × ℝ} (h : 0 < P.1) : startOf P < endOf P :=
  div_lt_div_of_pos_right (by linarith) h

lemma startOf_lineOf {a b : ℝ} (h : a < b) : startOf (lineOf a b) = a := by
  have : b - a ≠ 0 := (sub_pos.2 h).ne'
  unfold startOf lineOf; field_simp

lemma endOf_lineOf {a b : ℝ} (h : a < b) : endOf (lineOf a b) = b := by
  have : b - a ≠ 0 := (sub_pos.2 h).ne'
  unfold endOf lineOf; field_simp; ring

lemma lineOf_ends {P : ℝ × ℝ} (h : 0 < P.1) : lineOf (startOf P) (endOf P) = P := by
  have h1 : endOf P - startOf P = 1 / P.1 := by unfold startOf endOf; field_simp; ring
  ext
  · show 1 / (endOf P - startOf P) = P.1
    rw [h1, one_div_one_div]
  · show -startOf P / (endOf P - startOf P) = P.2
    rw [h1]; unfold startOf; field_simp

/-- The height of the line at `x`. -/
def height (P : ℝ × ℝ) (x : ℝ) : ℝ := P.1 * x + P.2

lemma height_lineOf {a b x : ℝ} (h : a < b) : height (lineOf a b) x = (x - a) / (b - a) := by
  have : b - a ≠ 0 := (sub_pos.2 h).ne'
  unfold height lineOf; field_simp; ring

/-- The share failed by the end `e`. -/
def high (P : ℝ × ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (e : ℝ) => min 1 (height P e)

/-- The share failed by the start `s`. -/
def low (P : ℝ × ℝ) : WithBot ℝ → ℝ
  | ⊥ => 0
  | (s : ℝ) => max 0 (height P s)

/-- Formula (1): the chance of `(s, e]`, where it is above 0. -/
def mass (P : ℝ × ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : ℝ := high P e - low P s

lemma high_lineOf {a b : ℝ} (h : a < b) (e : WithTop ℝ) : high (lineOf a b) e = (upper b e - a) / (b - a) := by
  have hd : 0 < b - a := sub_pos.2 h
  induction e with
  | top => exact (div_self hd.ne').symm
  | coe e =>
    show min 1 (height (lineOf a b) e) = (min b e - a) / (b - a)
    rw [height_lineOf h, ← min_sub_sub_right, ← min_div_div_right hd.le, div_self hd.ne']

lemma low_lineOf {a b : ℝ} (h : a < b) (s : WithBot ℝ) : low (lineOf a b) s = (lower a s - a) / (b - a) := by
  have hd : 0 < b - a := sub_pos.2 h
  induction s with
  | bot => show 0 = (a - a) / (b - a); simp
  | coe s =>
    show max 0 (height (lineOf a b) s) = (max a s - a) / (b - a)
    rw [height_lineOf h, ← max_sub_sub_right, ← max_div_div_right hd.le, sub_self, zero_div]

/-- Formula (1) of uniform_any.rst. -/
theorem chance_eq_mass {a b : ℝ} (h : a < b) (s : WithBot ℝ) (e : WithTop ℝ) : chance a b s e = max 0 (mass (lineOf a b) s e) := by
  have hd : 0 < b - a := sub_pos.2 h
  rw [mass, high_lineOf h, low_lineOf h, ← sub_div, chance, len, ← zero_div (b - a), max_div_div_right hd.le, zero_div]
  congr 2; ring

lemma len_eq_mass {a b : ℝ} (h : a < b) (s : WithBot ℝ) (e : WithTop ℝ) : len a b s e = (b - a) * max 0 (mass (lineOf a b) s e) := by
  have hd : b - a ≠ 0 := (sub_pos.2 h).ne'
  rw [← chance_eq_mass h, chance]; field_simp

/-! ## The formula is concave -/

lemma height_comb (P Q : ℝ × ℝ) (x : ℝ) {p q : ℝ} (hpq : p + q = 1) : height (p • P + q • Q) x = p * height P x + q * height Q x := by
  obtain rfl : q = 1 - p := by linarith
  simp only [height, Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, smul_eq_mul]; ring

lemma high_concave (P Q : ℝ × ℝ) (e : WithTop ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) :
    p * high P e + q * high Q e ≤ high (p • P + q • Q) e := by
  induction e with
  | top => show p * 1 + q * 1 ≤ 1; linarith
  | coe e =>
    show p * min 1 _ + q * min 1 _ ≤ min 1 _
    rw [height_comb _ _ _ hpq]
    refine le_min ?_ (add_le_add (mul_le_mul_of_nonneg_left (min_le_right _ _) hp) (mul_le_mul_of_nonneg_left (min_le_right _ _) hq))
    have := mul_le_mul_of_nonneg_left (min_le_left 1 (height P e)) hp
    have := mul_le_mul_of_nonneg_left (min_le_left 1 (height Q e)) hq
    linarith

lemma low_convex (P Q : ℝ × ℝ) (s : WithBot ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) :
    low (p • P + q • Q) s ≤ p * low P s + q * low Q s := by
  induction s with
  | bot => show (0:ℝ) ≤ p * 0 + q * 0; simp
  | coe s =>
    show max 0 _ ≤ p * max 0 _ + q * max 0 _
    rw [height_comb _ _ _ hpq]
    refine max_le ?_ (add_le_add (mul_le_mul_of_nonneg_left (le_max_right _ _) hp) (mul_le_mul_of_nonneg_left (le_max_right _ _) hq))
    have := mul_nonneg hp (le_max_left 0 (height P s))
    have := mul_nonneg hq (le_max_left 0 (height Q s))
    linarith

/-- The chance of a range is concave in `(u, v)`. -/
lemma mass_concave (P Q : ℝ × ℝ) (s : WithBot ℝ) (e : WithTop ℝ) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) :
    p * mass P s e + q * mass Q s e ≤ mass (p • P + q • Q) s e := by
  have h1 := high_concave P Q e hp hq hpq
  have h2 := low_convex P Q s hp hq hpq
  unfold mass; linarith

lemma height_continuous (x : ℝ) : Continuous fun P : ℝ × ℝ => height P x := by unfold height; fun_prop

lemma mass_continuous (s : WithBot ℝ) (e : WithTop ℝ) : Continuous fun P => mass P s e := by
  have h1 : Continuous fun P => high P e := by
    induction e with
    | top => exact continuous_const
    | coe e => exact continuous_const.min (height_continuous e)
  have h2 : Continuous fun P => low P s := by
    induction s with
    | bot => exact continuous_const
    | coe s => exact continuous_const.max (height_continuous s)
  exact h1.sub h2

/-! ## The two ages -/

/-- What a row says of the latest age at which its units could have failed: `⊤` for units still running. -/
noncomputable def stop (row : Row) : EReal :=
  match row.seen with
  | .failedAt x => (x : EReal)
  | .within _ ⊤ => ⊤
  | .within _ (e : ℝ) => (e : EReal)

/-- What a row says of the age after which its units failed: `⊥` for units found failed. -/
noncomputable def begin (row : Row) : EReal :=
  match row.seen with
  | .failedAt x => (x : EReal)
  | .within ⊥ _ => ⊥
  | .within (s : ℝ) _ => (s : EReal)

/-- The page's `α`: the least known age, or end of a range. -/
noncomputable def alpha (rows : List Row) : EReal := (rows.map stop).foldr min ⊤

/-- The page's `β`: the greatest known age, or start of a range. -/
noncomputable def beta (rows : List Row) : EReal := (rows.map begin).foldr max ⊥

lemma le_alpha {rows : List Row} {c : EReal} : c ≤ alpha rows ↔ ∀ row ∈ rows, c ≤ stop row := by
  induction rows with
  | nil => simp [alpha]
  | cons row rest ih =>
    have : alpha (row :: rest) = min (stop row) (alpha rest) := rfl
    rw [this, le_min_iff, ih]; simp

lemma beta_le {rows : List Row} {c : EReal} : beta rows ≤ c ↔ ∀ row ∈ rows, begin row ≤ c := by
  induction rows with
  | nil => simp [beta]
  | cons row rest ih =>
    have : beta (row :: rest) = max (begin row) (beta rest) := rfl
    rw [this, max_le_iff, ih]; simp

lemma alpha_mem (rows : List Row) : alpha rows = ⊤ ∨ ∃ row ∈ rows, stop row = alpha rows := by
  induction rows with
  | nil => exact Or.inl rfl
  | cons row rest ih =>
    have e : alpha (row :: rest) = min (stop row) (alpha rest) := rfl
    rcases min_choice (stop row) (alpha rest) with h | h
    · exact Or.inr ⟨row, by simp, by rw [e, h]⟩
    · rcases ih with h1 | ⟨q, hq, h1⟩
      · exact Or.inl (by rw [e, h, h1])
      · exact Or.inr ⟨q, by simp [hq], by rw [e, h, h1]⟩

lemma beta_mem (rows : List Row) : beta rows = ⊥ ∨ ∃ row ∈ rows, begin row = beta rows := by
  induction rows with
  | nil => exact Or.inl rfl
  | cons row rest ih =>
    have e : beta (row :: rest) = max (begin row) (beta rest) := rfl
    rcases max_choice (begin row) (beta rest) with h | h
    · exact Or.inr ⟨row, by simp, by rw [e, h]⟩
    · rcases ih with h1 | ⟨q, hq, h1⟩
      · exact Or.inl (by rw [e, h, h1])
      · exact Or.inr ⟨q, by simp [hq], by rw [e, h, h1]⟩

lemma stop_ne_bot (row : Row) : stop row ≠ ⊥ := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact EReal.coe_ne_bot x
  | within s e =>
    induction e with
    | top => exact top_ne_bot
    | coe e => exact EReal.coe_ne_bot e

lemma begin_ne_top (row : Row) : begin row ≠ ⊤ := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact EReal.coe_ne_top x
  | within s e =>
    induction s with
    | bot => exact bot_ne_top
    | coe s => exact EReal.coe_ne_top s

/-- Where `α ≤ β` both are ages, and both are taken. -/
lemma real_ages {rows : List Row} (h : alpha rows ≤ beta rows) :
    ∃ α β : ℝ, alpha rows = α ∧ beta rows = β ∧ (∃ row ∈ rows, stop row = α) ∧ ∃ row ∈ rows, begin row = β := by
  have hb : beta rows ≠ ⊤ := by
    rcases beta_mem rows with h1 | ⟨q, -, h1⟩
    · rw [h1]; exact bot_ne_top
    · rw [← h1]; exact begin_ne_top q
  have ha : alpha rows ≠ ⊥ := by
    rcases alpha_mem rows with h1 | ⟨q, -, h1⟩
    · rw [h1]; exact top_ne_bot
    · rw [← h1]; exact stop_ne_bot q
  have ha' : alpha rows ≠ ⊤ := fun h1 => hb (top_le_iff.1 (h1 ▸ h))
  have hb' : beta rows ≠ ⊥ := fun h1 => ha (le_bot_iff.1 (h1 ▸ h))
  refine ⟨(alpha rows).toReal, (beta rows).toReal, (EReal.coe_toReal ha' ha).symm, (EReal.coe_toReal hb hb').symm, ?_, ?_⟩
  · rw [EReal.coe_toReal ha' ha]; exact (alpha_mem rows).resolve_left ha'
  · rw [EReal.coe_toReal hb hb']; exact (beta_mem rows).resolve_left hb'

/-- A law in `[a, b]` allows every row only if `a ≤ α` and `β ≤ b`. -/
lemma ends_of_possible {rows : List Row} {a b : ℝ} (h : ∀ row ∈ rows, row.Possible a b) :
    (a : EReal) ≤ alpha rows ∧ beta rows ≤ (b : EReal) := by
  rw [le_alpha, beta_le]
  refine ⟨fun row hrow => ?_, fun row hrow => ?_⟩ <;>
  · have hp := h row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => first | exact EReal.coe_le_coe_iff.2 hp.1 | exact EReal.coe_le_coe_iff.2 hp.2
    | within s e =>
      have hp' : lower a s < upper b e := len_pos_iff.1 hp
      have h1 := le_lower a s
      have h2 := upper_le b e
      first
      | (induction e with
          | top => exact le_top
          | coe e => exact EReal.coe_le_coe_iff.2 ((h1.trans hp'.le).trans (min_le_right _ _)))
      | (induction s with
          | bot => exact bot_le
          | coe s => exact EReal.coe_le_coe_iff.2 ((le_max_right _ _).trans (hp'.le.trans h2)))

/-! ## The triangle -/

/-- The closed triangle `T`, its side `u = 0` with it. -/
def Tri (α β : ℝ) : Set (ℝ × ℝ) := {P | 0 ≤ P.1 ∧ 0 ≤ height P α ∧ height P β ≤ 1}

lemma mem_tri {α β a b : ℝ} (hab : a < b) : lineOf a b ∈ Tri α β ↔ a ≤ α ∧ β ≤ b := by
  have hd : 0 < b - a := sub_pos.2 hab
  show 0 ≤ (lineOf a b).1 ∧ 0 ≤ height (lineOf a b) α ∧ height (lineOf a b) β ≤ 1 ↔ _
  rw [height_lineOf hab, height_lineOf hab, div_le_one hd, le_div_iff₀ hd, zero_mul]
  constructor
  · rintro ⟨-, h1, h2⟩; constructor <;> linarith
  · rintro ⟨h1, h2⟩; exact ⟨(lineOf_pos hab).le, by linarith, by linarith⟩

lemma tri_compact {α β : ℝ} (h : α < β) : IsCompact (Tri α β) := by
  have hd : 0 < β - α := sub_pos.2 h
  refine IsCompact.of_isClosed_subset (isCompact_Icc (a := ((0:ℝ), -(|α| / (β - α)))) (b := (1 / (β - α), 1 + |β| / (β - α)))) ?_ ?_
  · exact (isClosed_le continuous_const continuous_fst).inter
      ((isClosed_le continuous_const (height_continuous α)).inter (isClosed_le (height_continuous β) continuous_const))
  · rintro ⟨u, v⟩ ⟨h0, h1, h2⟩
    simp only [height] at h0 h1 h2
    have hu : u ≤ 1 / (β - α) := by rw [le_div_iff₀ hd]; nlinarith
    have k1 : u * α ≤ |α| / (β - α) := by
      calc u * α ≤ u * |α| := mul_le_mul_of_nonneg_left (le_abs_self α) h0
        _ ≤ 1 / (β - α) * |α| := mul_le_mul_of_nonneg_right hu (abs_nonneg α)
        _ = _ := by ring
    have k2 : -(u * β) ≤ |β| / (β - α) := by
      calc -(u * β) = u * (-β) := by ring
        _ ≤ u * |β| := mul_le_mul_of_nonneg_left (neg_le_abs β) h0
        _ ≤ 1 / (β - α) * |β| := mul_le_mul_of_nonneg_right hu (abs_nonneg β)
        _ = _ := by ring
    exact ⟨⟨h0, by simp only; linarith⟩, ⟨hu, by simp only; linarith⟩⟩

end Surpyval.UniformAnyLines

#print axioms Surpyval.UniformAnyLines.chance_eq_mass
#print axioms Surpyval.UniformAnyLines.tri_compact
