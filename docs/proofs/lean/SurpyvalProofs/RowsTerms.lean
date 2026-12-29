import Mathlib

/-!
# From a row as it is typed to the terms of the likelihood

`docs/proofs/rows.rst`, Lemma 1 and Theorem 1. The first part is `SurpyvalData` for one row, step by step as in
`surpyval/utils/data_formats.py` and `_split_to_observation_types` of `surpyval/utils/surpyval_data.py`: `take` gives the terms, or
`none` where the row is refused. The second is the page's table: what a row says, and when it is legal. The third is what the terms
are worth under any law. An age is a number or infinite, in `EReal`.
-/

open MeasureTheory Set

set_option linter.unusedSimpArgs false
set_option linter.unnecessarySeqFocus false
set_option linter.unusedTactic false

namespace Surpyval.RowsTerms

/-! ## The program -/

/-- The ways to type a row: one column `x`; two columns, or `xl` and `xr`, or `x` with two columns; and cells of `x`, `xl` and `xr`
side by side, where a row has either an `x` or a range. -/
inductive Form where
  | one
  | two
  | cells
  deriving DecidableEq

/-- A row as typed: two ages (the same twice, for a single age), a flag `c` or none, and a window. -/
structure Typed where
  a : EReal
  b : EReal
  c : Option ℤ
  tl : EReal
  tr : EReal

/-- The term of what is known: the density at an age, or the chance to fail after `x`, by `x`, or after `a` and by `b`. -/
inductive Term where
  /-- `x_o` -/
  | dens (x : EReal)
  /-- `x_r` -/
  | above (x : EReal)
  /-- `x_l` -/
  | below (x : EReal)
  /-- `x_il` and `x_ir` -/
  | inside (a b : EReal)

/-- What the likelihood is given for one row: the term, and the window if one end of it is finite. -/
structure Terms where
  term : Term
  window : Option (EReal × EReal)

/-- `np.isfinite` of an age. -/
def Finite (x : EReal) : Prop := x ≠ ⊥ ∧ x ≠ ⊤

@[simp] lemma not_finite_bot : ¬Finite ⊥ := fun h => h.1 rfl
@[simp] lemma not_finite_top : ¬Finite ⊤ := fun h => h.2 rfl

open Classical in
/-- `_xcnt_censoring`, with `_check_interval_flags` for two columns and `exact_or_range` before it for cells: the flag of the row,
or `none` where it is refused. -/
noncomputable def flag (form : Form) (r : Typed) : Option ℤ :=
  match form with
  | .one =>
    match r.c with
    | none => some 0
    | some c => if c = 0 ∨ c = 1 ∨ c = -1 then some c else none
  | .two =>
    match r.c with
    | none => if r.a = r.b then some 0 else some 2
    | some c =>
      if r.a = r.b then (if c = 2 then some 0 else if c = 0 ∨ c = 1 ∨ c = -1 then some c else none)
      else if c = 2 then some 2 else none
  | .cells =>
    match r.c with
    | none => if r.a = r.b then some 0 else some 2
    | some c =>
      if r.a = r.b then (if c = 0 ∨ c = 1 ∨ c = -1 then some c else none)
      else
        -- the flag must be 2, or what the open range says
        if c = 2 ∨ c = (if r.b = ⊤ then 1 else if r.a = ⊥ then -1 else 2) then some 2 else none

open Classical in
/-- `_one_sided_rows`: a range with an infinite end is a unit still running, or found failed; one with two is refused. -/
noncomputable def oneSided (a b : EReal) (c : ℤ) : Option (EReal × EReal × ℤ) :=
  if ¬Finite a ∧ ¬Finite b then none
  else if ¬Finite b then some (a, a, 1)
  else if ¬Finite a then some (b, b, -1)
  else some (a, b, c)

/-- `_check_truncation_bounds` refuses the row. -/
def Outside (lo hi : EReal) (c : ℤ) (tl tr : EReal) : Prop :=
  (Finite tl ∧ lo = hi ∧ lo ≤ tl) ∨ (Finite tl ∧ lo ≠ hi ∧ lo < tl) ∨ (Finite tr ∧ tr < hi) ∨
    (Finite tr ∧ lo = hi ∧ c = 1 ∧ tr ≤ lo)

open Classical in
/-- `_split_to_observation_types`, for one row. -/
noncomputable def split (lo hi : EReal) (c : ℤ) (tl tr : EReal) : Terms :=
  ⟨if c = 0 then .dens lo
    else if c = 1 then (if Finite tr then .inside lo tr else .above lo)
    else if c = -1 then (if Finite tl then .inside tl lo else .below lo)
    else .inside lo hi,
   if Finite tl ∨ Finite tr then some (tl, tr) else none⟩

open Classical in
/-- `SurpyvalData` for one row: the terms, or `none` where it is refused. The two ends of a range are in order (`coerce_xcnt_x`), and
so are those of the window (`xcnt_handler`). -/
noncomputable def take (form : Form) (r : Typed) : Option Terms :=
  if r.b < r.a then none
  else match flag form r with
    | none => none
    | some c =>
      if r.tr ≤ r.tl then none
      else match oneSided r.a r.b c with
        | none => none
        | some (lo, hi, c) => if Outside lo hi c r.tl r.tr then none else some (split lo hi c r.tl r.tr)

/-! ## What a row says: the page's table -/

/-- The four things that can be known. -/
inductive Known where
  | failedAt (x : EReal)
  | running (x : EReal)
  | failedBy (x : EReal)
  | between (a b : EReal)

open Classical in
/-- What the ages and the flag say, or `none` where they do not go together: `c = 2` is for two ages (two columns take it on one age
typed twice, as that age), and a range of two finite ages has no other flag. -/
noncomputable def told (form : Form) (r : Typed) : Option Known :=
  if r.b < r.a then none
  else if r.a = r.b then
    match r.c with
    | none => some (.failedAt r.a)
    | some c =>
      if c = 0 then some (.failedAt r.a) else if c = 1 then some (.running r.a) else if c = -1 then some (.failedBy r.a)
      else if c = 2 ∧ form = .two then some (.failedAt r.a) else none
  else if r.a = ⊥ ∧ r.b = ⊤ then none
  else
    let k : Known := if r.b = ⊤ then .running r.a else if r.a = ⊥ then .failedBy r.b else .between r.a r.b
    match r.c with
    | none => some k
    | some c =>
      if c = 2 ∨ (form = .cells ∧ ((c = 1 ∧ r.b = ⊤) ∨ (c = -1 ∧ r.a = ⊥))) then some k else none

/-- The last column of the table, for a window from `l` to `r`. -/
def Known.Legal (l r : EReal) : Known → Prop
  | .failedAt x => l < x ∧ x ≤ r
  | .running x => l ≤ x ∧ x < r
  | .failedBy x => l < x ∧ x ≤ r
  | .between a b => l ≤ a ∧ a < b ∧ b ≤ r

/-! ## What the terms are worth -/

/-- A way for a life to be spread over the ages: any probability on the ages with none at `-∞`. What is at `∞` never fails. -/
structure Life (P : Measure EReal) : Prop where
  prob : IsProbabilityMeasure P
  bot : P {⊥} = 0

/-- The log of what is known, given the window from `l` to `r`: the chance of the set `K` of the table, or the density `f`. -/
noncomputable def Known.value (P : Measure EReal) (f : EReal → ℝ) (l r : EReal) (k : Known) : ℝ :=
  (match k with
    | .failedAt x => Real.log (f x)
    | .running x => Real.log (P.real (Ioc x r))
    | .failedBy x => Real.log (P.real (Ioc l x))
    | .between a b => Real.log (P.real (Ioc a b))) - Real.log (P.real (Ioc l r))

/-- The terms of the likelihood: `log f(x)`, `log S(x)`, `log P(X ≤ x)`, `log P(a < X ≤ b)`, less `log P(l < X ≤ r)`. -/
noncomputable def Terms.value (P : Measure EReal) (f : EReal → ℝ) (t : Terms) : ℝ :=
  (match t.term with
    | .dens x => Real.log (f x)
    | .above x => Real.log (P.real (Ioi x))
    | .below x => Real.log (P.real (Iic x))
    | .inside a b => Real.log (P.real (Ioc a b))) -
  (match t.window with
    | none => 0
    | some (l, r) => Real.log (P.real (Ioc l r)))

/-! ## Lemma 1 -/

/-- The terms with a function of each age. -/
def Terms.map (g : EReal → EReal) (t : Terms) : Terms :=
  ⟨match t.term with
    | .dens x => .dens (g x)
    | .above x => .above (g x)
    | .below x => .below (g x)
    | .inside a b => .inside (g a) (g b),
   t.window.map fun w => (g w.1, g w.2)⟩

section
variable {g : EReal → EReal}

private lemma flag_map (hg : StrictMono g) (h0 : g ⊥ = ⊥) (h1 : g ⊤ = ⊤) (form : Form) (a b : EReal) (c : Option ℤ) (tl tr) :
    flag form ⟨g a, g b, c, g tl, g tr⟩ = flag form ⟨a, b, c, tl, tr⟩ := by
  have e1 : ∀ x, g x = ⊥ ↔ x = ⊥ := fun x => ⟨fun h => hg.injective (h.trans h0.symm), fun h => h ▸ h0⟩
  have e2 : ∀ x, g x = ⊤ ↔ x = ⊤ := fun x => ⟨fun h => hg.injective (h.trans h1.symm), fun h => h ▸ h1⟩
  cases form <;> cases c <;> simp only [flag, hg.injective.eq_iff, e1, e2]

private lemma finite_map (hg : StrictMono g) (h0 : g ⊥ = ⊥) (h1 : g ⊤ = ⊤) (x : EReal) : Finite (g x) ↔ Finite x := by
  unfold Finite
  conv_lhs => rw [← h0, ← h1, hg.injective.ne_iff, hg.injective.ne_iff]

/-- **Lemma 1** of rows.rst. What is done with a row depends on its flag, on the order of its ages with ties, and on which of them are
infinite, and on nothing else: an increasing function that leaves the infinite ages where they are can be put in before or after. -/
theorem rows_order_only (hg : StrictMono g) (h0 : g ⊥ = ⊥) (h1 : g ⊤ = ⊤) (form : Form) (r : Typed) :
    take form ⟨g r.a, g r.b, r.c, g r.tl, g r.tr⟩ = (take form r).map (Terms.map g) := by
  classical
  obtain ⟨a, b, c, tl, tr⟩ := r
  have F := finite_map hg h0 h1
  unfold take
  simp only [flag_map hg h0 h1, hg.lt_iff_lt, hg.le_iff_le]
  by_cases h : b < a
  · simp [h]
  simp only [h, ite_false]
  cases flag form ⟨a, b, c, tl, tr⟩ with
  | none => rfl
  | some c =>
    by_cases h' : tr ≤ tl
    · simp [h']
    simp only [h', ite_false]
    -- the three numbers after the open ends
    have last : ∀ lo hi : EReal, ∀ c : ℤ,
        (if Outside (g lo) (g hi) c (g tl) (g tr) then none else some (split (g lo) (g hi) c (g tl) (g tr)))
          = (if Outside lo hi c tl tr then none else some (split lo hi c tl tr)).map (Terms.map g) := by
      intro lo hi c
      have o : Outside (g lo) (g hi) c (g tl) (g tr) ↔ Outside lo hi c tl tr := by
        unfold Outside; simp only [F, hg.injective.eq_iff, hg.injective.ne_iff, hg.lt_iff_lt, hg.le_iff_le]
      simp only [o]
      by_cases ho : Outside lo hi c tl tr
      · simp [ho]
      simp only [ho, ite_false, Option.map_some, split, F, Terms.map]
      congr 2
      · split_ifs <;> rfl
      · split_ifs <;> rfl
    unfold oneSided
    simp only [F]
    by_cases fa : Finite a <;> by_cases fb : Finite b <;> simp only [fa, fb, not_true, not_false_iff, and_true, and_false, and_self,
      ite_true, ite_false]
    · exact last _ _ _
    · exact last _ _ _
    · exact last _ _ _
    · rfl
end

/-! ## Theorem 1 -/

/-- What is known, as two ages and a flag. -/
private def Known.triple : Known → EReal × EReal × ℤ
  | .failedAt x => (x, x, 0)
  | .running x => (x, x, 1)
  | .failedBy x => (x, x, -1)
  | .between a b => (a, b, 2)

/-- Its ages are numbers, and those of a range in order. -/
private def Known.Good : Known → Prop
  | .failedAt x => Finite x
  | .running x => Finite x
  | .failedBy x => Finite x
  | .between a b => Finite a ∧ Finite b ∧ a < b

/-- The flag and the open ends together read a row as the table does. -/
private lemma reads {form : Form} {a b : EReal} {c : Option ℤ} {tl tr : EReal} (hab : ¬b < a) (hx : a = b → Finite a)
    (hf : form = .one → a = b) :
    (told form ⟨a, b, c, tl, tr⟩).map Known.triple = (flag form ⟨a, b, c, tl, tr⟩).bind (oneSided a b) ∧
    ∀ k, told form ⟨a, b, c, tl, tr⟩ = some k → k.Good := by
  rcases (not_lt.mp hab).eq_or_lt with rfl | h
  · -- one age
    have fx := hx rfl
    have os : ∀ c, oneSided a a c = some (a, a, c) := fun c => by simp [oneSided, fx]
    cases c with
    | none => cases form <;> simp [told, flag, os, Known.triple, Known.Good, fx]
    | some c =>
      by_cases h0 : c = 0
      · subst h0; cases form <;> simp [told, flag, os, Known.triple, Known.Good, fx]
      by_cases h1 : c = 1
      · subst h1; cases form <;> simp [told, flag, os, Known.triple, Known.Good, fx]
      by_cases h2 : c = -1
      · subst h2; cases form <;> simp [told, flag, os, Known.triple, Known.Good, fx]
      by_cases h3 : c = 2
      · subst h3; cases form <;> simp [told, flag, os, Known.triple, Known.Good, fx]
      · cases form <;> simp [told, flag, h0, h1, h2, h3]
  · -- a range
    have hne := h.ne
    have ha : a ≠ ⊤ := ne_top_of_lt h
    have hb : b ≠ ⊥ := ne_bot_of_gt h
    have h1 : form ≠ .one := fun e => hne (hf e)
    by_cases ea : a = ⊥ <;> by_cases eb : b = ⊤
    · -- both ends open
      have os : ∀ c, oneSided a b c = none := fun c => by simp [oneSided, Finite, ea, eb]
      have t : told form ⟨a, b, c, tl, tr⟩ = none := by simp [told, hab, hne, ea, eb]
      rw [t]
      refine ⟨?_, by simp⟩
      cases flag form ⟨a, b, c, tl, tr⟩ <;> simp [os]
    all_goals
      have fa : Finite a ↔ a ≠ ⊥ := ⟨fun h => h.1, fun h => ⟨h, ha⟩⟩
      have fb : Finite b ↔ b ≠ ⊤ := ⟨fun h => h.2, fun h => ⟨hb, h⟩⟩
      cases form with
      | one => exact absurd rfl h1
      | two =>
        cases c with
        | none => simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, Known.triple, Known.Good]
        | some c =>
          by_cases h3 : c = 2 <;> simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, h3, Known.triple, Known.Good]
      | cells =>
        cases c with
        | none => simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, Known.triple, Known.Good]
        | some c =>
          by_cases h3 : c = 2
          · simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, h3, Known.triple, Known.Good]
          by_cases h4 : c = 1
          · simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, h4, Known.triple, Known.Good]
          by_cases h5 : c = -1
          · simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, h5, Known.triple, Known.Good]
          · simp [told, flag, oneSided, fa, fb, hab, hne, hb.symm, ha, ea, eb, h, h3, h4, h5]

/-- The two checks on the window say what the table's last column does, but for a unit running at its own entry age. -/
private lemma checks {k : Known} (hk : k.Good) (l r : EReal) :
    (¬r ≤ l ∧ ¬Outside k.triple.1 k.triple.2.1 k.triple.2.2 l r) ↔ k.Legal l r ∧ k ≠ .running l := by
  cases k with
  | failedAt x =>
    lift x to ℝ using ⟨hk.2, hk.1⟩
    induction l <;> induction r <;> simp [Outside, Finite, Known.triple, Known.Legal] <;> grind
  | running x =>
    lift x to ℝ using ⟨hk.2, hk.1⟩
    induction l <;> induction r <;> simp [Outside, Finite, Known.triple, Known.Legal] <;> grind
  | failedBy x =>
    lift x to ℝ using ⟨hk.2, hk.1⟩
    induction l <;> induction r <;> simp [Outside, Finite, Known.triple, Known.Legal] <;> grind
  | between a b =>
    obtain ⟨ha, hb, hab⟩ := hk
    lift a to ℝ using ⟨ha.2, ha.1⟩
    lift b to ℝ using ⟨hb.2, hb.1⟩
    have hab : a < b := EReal.coe_lt_coe_iff.mp hab
    induction l <;> induction r <;> simp [Outside, Finite, Known.triple, Known.Legal, hab, hab.ne] <;> grind

/-- What `SurpyvalData` does with a row, in the words of the table. -/
private lemma take_told {form : Form} {r : Typed} (hx : r.a = r.b → Finite r.a) (hf : form = .one → r.a = r.b) :
    (∀ t, take form r = some t ↔ ∃ k, told form r = some k ∧ (k.Legal r.tl r.tr ∧ k ≠ .running r.tl) ∧
      t = split k.triple.1 k.triple.2.1 k.triple.2.2 r.tl r.tr) ∧ ∀ k, told form r = some k → k.Good := by
  obtain ⟨a, b, c, tl, tr⟩ := r
  simp only at hx hf ⊢
  by_cases hab : b < a
  · have t0 : told form ⟨a, b, c, tl, tr⟩ = none := by simp [told, hab]
    exact ⟨fun t => by simp [take, hab, t0], by simp [t0]⟩
  obtain ⟨r1, r2⟩ := reads (c := c) (tl := tl) (tr := tr) hab hx hf
  refine ⟨fun t => ?_, r2⟩
  have e : take form ⟨a, b, c, tl, tr⟩ = if tr ≤ tl then none else
      ((flag form ⟨a, b, c, tl, tr⟩).bind (oneSided a b)).bind fun q => open Classical in
        if Outside q.1 q.2.1 q.2.2 tl tr then none else some (split q.1 q.2.1 q.2.2 tl tr) := by
    unfold take
    simp only [hab, ite_false]
    cases flag form ⟨a, b, c, tl, tr⟩ with
    | none => simp
    | some c =>
      simp only [Option.bind_some]
      by_cases h : tr ≤ tl
      · simp [h]
      · simp only [h, ite_false]
        cases oneSided a b c <;> rfl
  rw [e, ← r1]
  cases hk : told form ⟨a, b, c, tl, tr⟩ with
  | none => simp
  | some k =>
    have ck := checks (r2 k hk) tl tr
    simp only [Option.map_some, Option.bind_some, Option.some.injEq, exists_eq_left']
    rw [← ck]
    by_cases h1 : tr ≤ tl <;> by_cases h2 : Outside k.triple.1 k.triple.2.1 k.triple.2.2 tl tr <;> simp [h1, h2, eq_comm]

/-- **Theorem 1** of rows.rst, which rows are taken. The ages are numbers, or infinite where a range or a window is open. A row is
taken exactly if its flag goes with its ages, it is legal, and it is not a unit running at its own entry age. -/
theorem row_taken_iff {form : Form} {r : Typed} (hx : r.a = r.b → Finite r.a) (hf : form = .one → r.a = r.b) :
    (take form r).isSome ↔ ∃ k, told form r = some k ∧ k.Legal r.tl r.tr ∧ k ≠ .running r.tl := by
  rw [Option.isSome_iff_exists]
  constructor
  · rintro ⟨t, ht⟩
    obtain ⟨k, h1, h2, -⟩ := ((take_told hx hf).1 t).mp ht
    exact ⟨k, h1, h2⟩
  · rintro ⟨k, h1, h2⟩
    exact ⟨_, ((take_told hx hf).1 _).mpr ⟨k, h1, h2, rfl⟩⟩

/-- **Theorem 1** of rows.rst, what a row that is taken adds: the log of the chance of what is known, given its window, for every law. -/
theorem row_value {form : Form} {r : Typed} (hx : r.a = r.b → Finite r.a) (hf : form = .one → r.a = r.b) {t : Terms}
    (ht : take form r = some t) {P : Measure EReal} (hP : Life P) (f : EReal → ℝ) :
    ∃ k, told form r = some k ∧ k.Legal r.tl r.tr ∧ t.value P f = k.value P f r.tl r.tr := by
  obtain ⟨k, h1, ⟨h2, -⟩, rfl⟩ := ((take_told hx hf).1 t).mp ht
  refine ⟨k, h1, h2, ?_⟩
  obtain ⟨a, b, c, l, r⟩ := r
  have := hP.prob
  -- the ages up to `x` are those after `-∞` and up to `x`
  have low : ∀ x : EReal, P.real (Iic x) = P.real (Ioc ⊥ x) := fun x => by
    have e : Ioc ⊥ x = Iic x \ {⊥} := by ext y; simp [bot_lt_iff_ne_bot, and_comm]
    rw [e, measureReal_def, measureReal_def, measure_sdiff_null hP.bot]
  have up : ∀ x : EReal, Ioi x = Ioc x ⊤ := fun x => by ext y; simp
  have all : P.real (Ioc ⊥ ⊤) = 1 := by
    rw [← low]; simp
  have win : ∀ q : ℝ, q - (match (split k.triple.1 k.triple.2.1 k.triple.2.2 l r).window with
      | none => (0 : ℝ)
      | some (l, r) => Real.log (P.real (Ioc l r))) = q - Real.log (P.real (Ioc l r)) := by
    intro q
    unfold split
    by_cases h : Finite l ∨ Finite r
    · simp [h]
    · simp only [h, ite_false]
      have hlr : l < r := by
        cases k with
        | failedAt x => exact h2.1.trans_le h2.2
        | running x => exact h2.1.trans_lt h2.2
        | failedBy x => exact h2.1.trans_le h2.2
        | between a b => exact h2.1.trans_lt (h2.2.1.trans_le h2.2.2)
      have hl : l = ⊥ := by
        by_contra hc; exact h (Or.inl ⟨hc, ne_top_of_lt hlr⟩)
      have hr : r = ⊤ := by
        by_contra hc; exact h (Or.inr ⟨ne_bot_of_gt hlr, hc⟩)
      rw [hl, hr, all, Real.log_one]
  unfold Terms.value Known.value
  rw [win]
  congr 1
  cases k with
  | failedAt x => simp [split, Known.triple]
  | running x =>
    by_cases hr : Finite r
    · simp [split, Known.triple, hr]
    · have hr' : r = ⊤ := by
        by_contra hc; exact hr ⟨ne_bot_of_gt h2.2, hc⟩
      have e : (split x x 1 l r).term = .above x := by simp [split, hr]
      simp only [Known.triple, e]
      rw [up, hr']
  | failedBy x =>
    by_cases hl : Finite l
    · simp [split, Known.triple, hl]
    · have hl' : l = ⊥ := by
        by_contra hc; exact hl ⟨hc, ne_top_of_lt h2.1⟩
      have e : (split x x (-1) l r).term = .below x := by simp [split, hl]
      simp only [Known.triple, e]
      rw [low, hl']
  | between a b => simp [split, Known.triple]

end Surpyval.RowsTerms

#print axioms Surpyval.RowsTerms.rows_order_only
#print axioms Surpyval.RowsTerms.row_taken_iff
#print axioms Surpyval.RowsTerms.row_value
