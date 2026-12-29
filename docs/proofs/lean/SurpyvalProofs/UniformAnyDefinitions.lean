import Mathlib

/-!
# The Uniform: the rows, the law and the likelihood

What the theorems of `docs/proofs/uniform_any.rst` are about.

* The law on `[a, b]`, `a < b`, has the density `1 / (b - a)` there (`dens`), and an interval `(s, e]` has the chance `len a b s e / (b - a)`: the length of what of it lies in `[a, b]`, over `b - a` (`chance`). An interval may be open to a side:
  its start is `⊥` or its end `⊤`. (`chance_eq_ff`: it is the difference of two values of `Uniform.ff`.)
* A row is a failure at a known age `x`, or in a range `(s, e]`; it is seen through the window `(t, r]` and has the weight `w`. In SurPyval's words a unit still running at `x` is the range `(x, r]`, one found failed at `x` is `(t, x]`. A range that
  is all of its window says nothing and is no row (`Row.Legal`).
* `lik rows a b` is the likelihood, a product of powers, 0 where a row is impossible. **Lemma 1** is `uniform_log_lik`, `lik_eq_zero` and `lik_pos_iff`.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyDefinitions

/-! ## The law -/

/-- The larger of `a` and the start `s` of an interval; `a` where it has none. -/
def lower (a : ℝ) : WithBot ℝ → ℝ
  | ⊥ => a
  | (s : ℝ) => max a s

/-- The smaller of `b` and the end `e` of an interval; `b` where it has none. -/
def upper (b : ℝ) : WithTop ℝ → ℝ
  | ⊤ => b
  | (e : ℝ) => min b e

/-- The length of what of the interval `(s, e]` lies in `[a, b]`. -/
def len (a b : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : ℝ := max 0 (upper b e - lower a s)

/-- The chance to fail in `(s, e]`. -/
noncomputable def chance (a b : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : ℝ := len a b s e / (b - a)

open Classical in
/-- The density at the age `x` (`Uniform.df`). -/
noncomputable def dens (a b x : ℝ) : ℝ := if a ≤ x ∧ x ≤ b then 1 / (b - a) else 0

/-! ## The data -/

/-- What is known of a unit. -/
inductive Seen where
  /-- it failed at the age `x` -/
  | failedAt (x : ℝ)
  /-- it failed after `s` and by `e` -/
  | within (s : WithBot ℝ) (e : WithTop ℝ)

/-- A line of the data: `w` units, each seen through the window `(t, r]`. -/
structure Row where
  /-- what is known -/
  seen : Seen
  /-- the start of the window (`tl`), `⊥` without one -/
  t : WithBot ℝ
  /-- the end of the window (`tr`), `⊤` without one -/
  r : WithTop ℝ
  /-- the count or weight -/
  w : ℝ

/-- `x` comes after the start `s`. -/
def After (s : WithBot ℝ) (x : ℝ) : Prop := s < (x : WithBot ℝ)

/-- `x` comes by the end `e`. -/
def By (x : ℝ) (e : WithTop ℝ) : Prop := (x : WithTop ℝ) ≤ e

/-- The interval `(s, e]` holds some age. -/
def Proper (s : WithBot ℝ) (e : WithTop ℝ) : Prop := ∃ x, After s x ∧ By x e

/-- The rows that make sense and say something. -/
def Row.Legal (row : Row) : Prop :=
  0 < row.w ∧
    match row.seen with
    | .failedAt x => After row.t x ∧ By x row.r
    | .within s e => row.t ≤ s ∧ e ≤ row.r ∧ Proper s e ∧ (row.t < s ∨ e < row.r)

/-! ## The likelihood -/

/-- The chance of what is known, the density for a failure at a known age. -/
noncomputable def Row.seenChance (a b : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => dens a b x
  | .within s e => chance a b s e

/-- The chance of what is known, given the window. -/
noncomputable def Row.share (a b : ℝ) (row : Row) : ℝ := row.seenChance a b / chance a b row.t row.r

/-- The likelihood of the data. -/
noncomputable def lik (rows : List Row) (a b : ℝ) : ℝ := (rows.map fun row => row.share a b ^ row.w).prod

/-- `(a, b)` is a best answer. -/
def IsBest (rows : List Row) (a b : ℝ) : Prop := a < b ∧ ∀ a' b', a' < b' → lik rows a' b' ≤ lik rows a b

/-- What a row adds to the formula of Lemma 1. -/
noncomputable def Row.term (a b : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => row.w * (-log (len a b row.t row.r))
  | .within s e => row.w * (log (len a b s e) - log (len a b row.t row.r))

/-- The log-likelihood in the form of Lemma 1. -/
noncomputable def logLik (rows : List Row) (a b : ℝ) : ℝ := (rows.map (Row.term a b)).sum

/-- A law on `[a, b]` allows the row. -/
def Row.Possible (a b : ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt x => a ≤ x ∧ x ≤ b
  | .within s e => 0 < len a b s e

/-! ## Lengths -/

lemma le_lower (a : ℝ) (s : WithBot ℝ) : a ≤ lower a s := by
  induction s with
  | bot => exact le_rfl
  | coe s => exact le_max_left _ _

lemma upper_le (b : ℝ) (e : WithTop ℝ) : upper b e ≤ b := by
  induction e with
  | top => exact le_rfl
  | coe e => exact min_le_left _ _

lemma lower_mono {a a' : ℝ} (h : a ≤ a') (s : WithBot ℝ) : lower a s ≤ lower a' s := by
  induction s with
  | bot => exact h
  | coe s => exact max_le_max_right _ h

lemma upper_mono {b b' : ℝ} (h : b ≤ b') (e : WithTop ℝ) : upper b e ≤ upper b' e := by
  induction e with
  | top => exact h
  | coe e => exact min_le_min_right _ h

lemma lower_mono_right (a : ℝ) {s s' : WithBot ℝ} (h : s ≤ s') : lower a s ≤ lower a s' := by
  induction s' with
  | bot => rw [le_bot_iff.1 h]
  | coe s' =>
    induction s with
    | bot => exact le_max_left _ _
    | coe s => exact max_le_max_left _ (WithBot.coe_le_coe.1 h)

lemma upper_mono_right (b : ℝ) {e e' : WithTop ℝ} (h : e ≤ e') : upper b e ≤ upper b e' := by
  induction e with
  | top => rw [top_le_iff.1 h]
  | coe e =>
    induction e' with
    | top => exact min_le_left _ _
    | coe e' => exact min_le_min_left _ (WithTop.coe_le_coe.1 h)

lemma lower_le_of_after {a x : ℝ} {s : WithBot ℝ} (h : After s x) (ha : a ≤ x) : lower a s ≤ x := by
  induction s with
  | bot => exact ha
  | coe s => exact max_le ha (WithBot.coe_lt_coe.1 h).le

lemma lower_lt_of_after {a x : ℝ} {s : WithBot ℝ} (h : After s x) (ha : a < x) : lower a s < x := by
  induction s with
  | bot => exact ha
  | coe s => exact max_lt ha (WithBot.coe_lt_coe.1 h)

lemma le_upper_of_by {b x : ℝ} {e : WithTop ℝ} (h : By x e) (hb : x ≤ b) : x ≤ upper b e := by
  induction e with
  | top => exact hb
  | coe e => exact le_min hb (WithTop.coe_le_coe.1 h)

lemma len_nonneg (a b : ℝ) (s : WithBot ℝ) (e : WithTop ℝ) : 0 ≤ len a b s e := le_max_left _ _

lemma len_pos_iff {a b : ℝ} {s : WithBot ℝ} {e : WithTop ℝ} : 0 < len a b s e ↔ lower a s < upper b e := by
  simp [len]

lemma len_eq {a b : ℝ} {s : WithBot ℝ} {e : WithTop ℝ} (h : lower a s ≤ upper b e) : len a b s e = upper b e - lower a s :=
  max_eq_right (sub_nonneg.2 h)

/-- A wider interval has no less in `[a, b]`. -/
lemma len_mono {a b : ℝ} {s t : WithBot ℝ} {e r : WithTop ℝ} (hs : t ≤ s) (he : e ≤ r) : len a b s e ≤ len a b t r :=
  max_le_max_left _ (sub_le_sub (upper_mono_right b he) (lower_mono_right a hs))

/-- A narrower `[a, b]` has no more of an interval. -/
lemma len_anti {a a' b b' : ℝ} (ha : a ≤ a') (hb : b' ≤ b) (s : WithBot ℝ) (e : WithTop ℝ) : len a' b' s e ≤ len a b s e :=
  max_le_max_left _ (sub_le_sub (upper_mono hb e) (lower_mono ha s))

lemma len_whole {a b : ℝ} (h : a ≤ b) : len a b ⊥ ⊤ = b - a := by
  simp [len, lower, upper, h]

/-- The window of a failure at a known age in `[a, b]` has a chance above 0, but for a window that ends at `a`. -/
lemma len_pos_of_known {a b x : ℝ} {t : WithBot ℝ} {r : WithTop ℝ} (hab : a < b) (ht : After t x) (hr : By x r) (ha : a ≤ x)
    (hb : x ≤ b) (h : a < x ∨ (x : WithTop ℝ) < r) : 0 < len a b t r := by
  rw [len_pos_iff]
  rcases ha.lt_or_eq with ha' | rfl
  · exact (lower_lt_of_after ht ha').trans_le (le_upper_of_by hr hb)
  · have hr' : (a : WithTop ℝ) < r := h.resolve_left (lt_irrefl a)
    refine (lower_le_of_after ht le_rfl).trans_lt ?_
    induction r with
    | top => exact hab
    | coe r => exact lt_min hab (WithTop.coe_lt_coe.1 hr')

/-! ## Checks of the law -/

/-- The share failed by `x`, `Uniform.ff`. -/
noncomputable def ff (a b x : ℝ) : ℝ := min 1 (max 0 ((x - a) / (b - a)))

/-- The chance of an interval between two ages is the difference of the shares failed. -/
theorem chance_eq_ff {a b s e : ℝ} (hab : a < b) (hse : s ≤ e) : chance a b (s : WithBot ℝ) (e : WithTop ℝ) = ff a b e - ff a b s := by
  have h : 0 < b - a := sub_pos.2 hab
  have key : ∀ x, ff a b x = (min b (max a x) - a) / (b - a) := by
    intro x
    unfold ff
    rcases le_total x a with hx | hx
    · rw [max_eq_left (div_nonpos_of_nonpos_of_nonneg (by linarith) h.le), max_eq_left hx, min_eq_right hab.le, min_eq_right zero_le_one]; simp
    · rw [max_eq_right (div_nonneg (by linarith) h.le), max_eq_right hx]
      rcases le_total x b with hb | hb
      · rw [min_eq_right hb, min_eq_right ((div_le_one h).2 (by linarith))]
      · rw [min_eq_left hb, min_eq_left ((one_le_div h).2 (by linarith)), div_self h.ne']
  rw [chance, key, key, ← sub_div]
  congr 1
  show max 0 (min b e - max a s) = _
  rcases le_total e a with h1 | h1 <;> rcases le_total s a with h2 | h2 <;> rcases le_total e b with h3 | h3 <;> rcases le_total s b with h4 | h4 <;>
    simp only [max_def, min_def] <;> split_ifs <;> linarith

lemma chance_nonneg {a b : ℝ} (hab : a < b) (s : WithBot ℝ) (e : WithTop ℝ) : 0 ≤ chance a b s e :=
  div_nonneg (len_nonneg _ _ _ _) (sub_pos.2 hab).le

/-! ## Lemma 1 -/

/-- A row's share without the `b - a`, which cancel. -/
lemma share_failedAt {a b x w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ} (hab : a < b) (h : a ≤ x ∧ x ≤ b) :
    Row.share a b ⟨.failedAt x, t, r, w⟩ = 1 / len a b t r := by
  have : b - a ≠ 0 := (sub_pos.2 hab).ne'
  show dens a b x / chance a b t r = _
  rw [dens, ite_eq_left h, chance]
  rcases eq_or_ne (len a b t r) 0 with h0 | h0
  · simp [h0]
  · field_simp

lemma share_within {a b w : ℝ} {s t : WithBot ℝ} {e r : WithTop ℝ} (hab : a < b) :
    Row.share a b ⟨.within s e, t, r, w⟩ = len a b s e / len a b t r := by
  have : b - a ≠ 0 := (sub_pos.2 hab).ne'
  show chance a b s e / chance a b t r = _
  rw [chance, chance, div_div_div_cancel_right₀ this]

lemma share_nonneg {a b : ℝ} (hab : a < b) (row : Row) : 0 ≤ row.share a b := by
  obtain ⟨seen, t, r, w⟩ := row
  refine div_nonneg ?_ (chance_nonneg hab _ _)
  cases seen with
  | failedAt x =>
    show 0 ≤ dens a b x
    unfold dens; split_ifs
    · exact one_div_nonneg.2 (sub_pos.2 hab).le
    · exact le_rfl
  | within s e => exact chance_nonneg hab _ _

/-- A row that is not possible has the share 0. -/
lemma share_eq_zero {a b : ℝ} {row : Row} (h : ¬row.Possible a b) : row.share a b = 0 := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x =>
    show dens a b x / _ = 0
    rw [dens, ite_eq_right (show ¬(a ≤ x ∧ x ≤ b) from h), zero_div]
  | within s e =>
    have h0 : len a b s e = 0 := le_antisymm (not_lt.1 h) (len_nonneg _ _ _ _)
    show chance a b s e / _ = 0
    rw [chance, h0, zero_div, zero_div]

/-- No failure at a known age sits both at the start `a` of the law and at the end of its own window. (There its density, given the window, has no limit.) -/
def Row.Clear (a : ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt x => a < x ∨ (x : WithTop ℝ) < row.r
  | .within _ _ => True

/-- The window of a row that is possible has a length above 0 in `[a, b]`. -/
lemma window_pos {a b : ℝ} (hab : a < b) {row : Row} (hl : row.Legal) (hp : row.Possible a b) (hc : row.Clear a) : 0 < len a b row.t row.r := by
  obtain ⟨seen, t, r, w⟩ := row
  obtain ⟨-, hl⟩ := hl
  cases seen with
  | failedAt x => exact len_pos_of_known hab hl.1 hl.2 hp.1 hp.2 hc
  | within s e => exact lt_of_lt_of_le hp (len_mono hl.1 hl.2.1)

lemma share_pos {a b : ℝ} (hab : a < b) {row : Row} (hl : row.Legal) (hp : row.Possible a b) (hc : row.Clear a) : 0 < row.share a b := by
  have hw := window_pos hab hl hp hc
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => rw [share_failedAt hab hp]; exact one_div_pos.2 hw
  | within s e => rw [share_within hab]; exact div_pos hp hw

lemma log_share {a b : ℝ} (hab : a < b) {row : Row} (hl : row.Legal) (hp : row.Possible a b) (hc : row.Clear a) :
    row.w * log (row.share a b) = row.term a b := by
  have hw := window_pos hab hl hp hc
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => rw [share_failedAt hab hp, one_div, log_inv]; rfl
  | within s e => rw [share_within hab, log_div (ne_of_gt hp) hw.ne']; rfl

/-- **Lemma 1** of uniform_any.rst. Where every known age lies in `[a, b]` and every range has a length above 0 in it, the log of the likelihood is the sum of the logs of the lengths of the ranges less that of the windows. -/
theorem uniform_log_lik {rows : List Row} {a b : ℝ} (hab : a < b) (hl : ∀ row ∈ rows, row.Legal) (hp : ∀ row ∈ rows, row.Possible a b)
    (hc : ∀ row ∈ rows, row.Clear a) : 0 < lik rows a b ∧ log (lik rows a b) = logLik rows a b := by
  induction rows with
  | nil => simp [lik, logLik]
  | cons row rest ih =>
    obtain ⟨h1, h2⟩ := ih (fun q hq => hl q (by simp [hq])) (fun q hq => hp q (by simp [hq])) (fun q hq => hc q (by simp [hq]))
    have hr := share_pos hab (hl row (by simp)) (hp row (by simp)) (hc row (by simp))
    have e1 : lik (row :: rest) a b = row.share a b ^ row.w * lik rest a b := by simp [lik]
    have e2 : logLik (row :: rest) a b = row.term a b + logLik rest a b := by simp [logLik]
    rw [e1, e2]
    refine ⟨mul_pos (rpow_pos_of_pos hr _) h1, ?_⟩
    rw [log_mul (rpow_pos_of_pos hr _).ne' h1.ne', log_rpow hr, h2, log_share hab (hl row (by simp)) (hp row (by simp)) (hc row (by simp))]

/-- **Lemma 1** of uniform_any.rst, the other half. Elsewhere the likelihood is 0, and its log minus infinity. -/
theorem lik_eq_zero {rows : List Row} {a b : ℝ} (hl : ∀ row ∈ rows, row.Legal) (hp : ¬∀ row ∈ rows, row.Possible a b) : lik rows a b = 0 := by
  push Not at hp
  obtain ⟨row, hrow, h⟩ := hp
  exact List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, by rw [share_eq_zero h, zero_rpow (hl row hrow).1.ne']⟩)

lemma lik_nonneg {rows : List Row} {a b : ℝ} (hab : a < b) : 0 ≤ lik rows a b :=
  List.prod_nonneg (by simpa using fun row _ => rpow_nonneg (share_nonneg hab row) _)

end Surpyval.UniformAnyDefinitions

#print axioms Surpyval.UniformAnyDefinitions.uniform_log_lik
#print axioms Surpyval.UniformAnyDefinitions.lik_eq_zero
#print axioms Surpyval.UniformAnyDefinitions.chance_eq_ff
