import SurpyvalProofs.UniformAnyLines

/-!
# The Uniform without windows: the shape of the likelihood

For **Theorem 3** of `docs/proofs/uniform_any.rst`, on failures at known ages, units found failed, units still running and failures between two ages, all without a window. In `(u, v)` the likelihood is the product `value rows P` of the powers of the
`Row.value`, a lineal formula that is concave.

* `lik_eq_value`: that this is the likelihood of the law with the line `P`.
* `no_windows_concave`: the log-likelihood is concave in `(u, v)`.
* `value_continuous`, `exists_best_of_above`: a best answer exists if some law is above all that is reached on the side `u = 0`.
* `one_only`: with `α < β` two laws cannot both be best.
-/

open Real Set Filter Topology

namespace Surpyval.UniformAnyNoWindows

open UniformAnyDefinitions UniformAnyLines

/-- No row has a window. -/
def NoWindows (rows : List Row) : Prop := ∀ row ∈ rows, row.t = ⊥ ∧ row.r = ⊤

/-- What a row multiplies the likelihood by, before its power: the density `u`, or formula (1). -/
def rowValue (P : ℝ × ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt _ => P.1
  | .within s e => mass P s e

/-- The likelihood in `(u, v)`. -/
noncomputable def value (rows : List Row) (P : ℝ × ℝ) : ℝ := (rows.map fun row => rowValue P row ^ row.w).prod

variable {rows : List Row} {α β : ℝ} {P Q : ℝ × ℝ}

/-- The two ages, as real numbers. -/
structure Ages (rows : List Row) (α β : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  plain : NoWindows rows
  low : alpha rows = α
  high : beta rows = β
  lt : α < β

/-! ## Heights on the triangle -/

lemma height_mono (h : 0 ≤ P.1) {x y : ℝ} (hxy : x ≤ y) : height P x ≤ height P y :=
  add_le_add_left (mul_le_mul_of_nonneg_left hxy h) _

lemma height_strict (h : 0 < P.1) {x y : ℝ} (hxy : x < y) : height P x < height P y :=
  add_lt_add_left (mul_lt_mul_of_pos_left hxy h) _

lemma end_ge (h : Ages rows α β) {s : WithBot ℝ} {e w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : α ≤ e := by
  have := le_alpha.1 h.low.ge _ hrow
  exact EReal.coe_le_coe_iff.1 this

lemma start_le (h : Ages rows α β) {s : ℝ} {e : WithTop ℝ} {w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within (s : WithBot ℝ) e, t, r, w⟩ : Row) ∈ rows) : s ≤ β := by
  have := beta_le.1 h.high.le _ hrow
  exact EReal.coe_le_coe_iff.1 this

lemma proper_lt {s e : ℝ} (h : Proper (s : WithBot ℝ) (e : WithTop ℝ)) : s < e := by
  obtain ⟨x, h1, h2⟩ := h
  exact (WithBot.coe_lt_coe.1 h1).trans_le (WithTop.coe_le_coe.1 h2)

lemma high_nonneg (h : Ages rows α β) (hP : P ∈ Tri α β) {s : WithBot ℝ} {e : WithTop ℝ} {w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : 0 ≤ high P e := by
  induction e with
  | top => exact zero_le_one
  | coe e => exact le_min zero_le_one (hP.2.1.trans (height_mono hP.1 (end_ge h hrow)))

lemma low_le_one (h : Ages rows α β) (hP : P ∈ Tri α β) {s : WithBot ℝ} {e : WithTop ℝ} {w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : low P s ≤ 1 := by
  induction s with
  | bot => exact zero_le_one
  | coe s => exact max_le zero_le_one ((height_mono hP.1 (start_le h hrow)).trans hP.2.2)

lemma mass_nonneg (h : Ages rows α β) (hP : P ∈ Tri α β) {s : WithBot ℝ} {e : WithTop ℝ} {w : ℝ} {t : WithBot ℝ} {r : WithTop ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) : 0 ≤ mass P s e := by
  have h1 := high_nonneg h hP hrow
  have h2 := low_le_one h hP hrow
  have hpr := (h.legal _ hrow).2.2.2.1
  refine sub_nonneg.2 ?_
  induction s with
  | bot => exact h1
  | coe s =>
    induction e with
    | top => exact h2
    | coe e =>
      refine max_le h1 (le_min ?_ (height_mono hP.1 (proper_lt hpr).le))
      exact (le_max_right _ _).trans h2

lemma rowValue_nonneg (h : Ages rows α β) (hP : P ∈ Tri α β) {row : Row} (hrow : row ∈ rows) : 0 ≤ rowValue P row := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact hP.1
  | within s e => exact mass_nonneg h hP hrow

lemma high_le_one (P : ℝ × ℝ) (e : WithTop ℝ) : high P e ≤ 1 := by
  induction e with
  | top => exact le_rfl
  | coe e => exact min_le_left _ _

lemma low_nonneg (P : ℝ × ℝ) (s : WithBot ℝ) : 0 ≤ low P s := by
  induction s with
  | bot => exact le_rfl
  | coe s => exact le_max_left _ _

/-! ## The likelihood -/

lemma chance_window {a b : ℝ} (hab : a < b) : chance a b ⊥ ⊤ = 1 := by
  rw [chance, len_whole hab.le, div_self (sub_pos.2 hab).ne']

lemma share_eq (h : Ages rows α β) {a b : ℝ} (hab : a < b) (hT : lineOf a b ∈ Tri α β) {row : Row} (hrow : row ∈ rows) :
    row.share a b = rowValue (lineOf a b) row := by
  have hw := h.plain row hrow
  have ha := le_alpha.1 h.low.ge row hrow
  have hb := beta_le.1 h.high.le row hrow
  have hT' := (mem_tri hab).1 hT
  obtain ⟨seen, t, r, w⟩ := row
  obtain ⟨rfl, rfl⟩ : t = ⊥ ∧ r = ⊤ := hw
  cases seen with
  | failedAt x =>
    show dens a b x / chance a b ⊥ ⊤ = 1 / (b - a)
    rw [chance_window hab, div_one, dens, ite_eq_left ⟨hT'.1.trans (EReal.coe_le_coe_iff.1 ha), (EReal.coe_le_coe_iff.1 hb).trans hT'.2⟩]
  | within s e =>
    show chance a b s e / chance a b ⊥ ⊤ = mass _ s e
    rw [chance_window hab, div_one, chance_eq_mass hab, max_eq_right (mass_nonneg h hT hrow)]

/-- The likelihood of a law in the triangle is `value` at its line. -/
theorem lik_eq_value (h : Ages rows α β) {a b : ℝ} (hab : a < b) (hT : lineOf a b ∈ Tri α β) : lik rows a b = value rows (lineOf a b) := by
  unfold lik value
  congr 1
  exact List.map_congr_left fun row hrow => by rw [share_eq h hab hT hrow]

/-- A law outside the triangle has the likelihood 0. -/
lemma lik_outside (h : Ages rows α β) {a b : ℝ} (hab : a < b) (hT : lineOf a b ∉ Tri α β) : lik rows a b = 0 := by
  refine lik_eq_zero h.legal fun hp => hT ?_
  obtain ⟨h1, h2⟩ := ends_of_possible hp
  rw [h.low] at h1
  rw [h.high] at h2
  exact (mem_tri hab).2 ⟨EReal.coe_le_coe_iff.1 h1, EReal.coe_le_coe_iff.1 h2⟩

lemma rowValue_continuous (row : Row) : Continuous fun P => rowValue P row := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact continuous_fst
  | within s e => exact mass_continuous s e

lemma value_continuous (h : ∀ row ∈ rows, row.Legal) : Continuous (value rows) :=
  continuous_list_prod _ fun row hrow => (rowValue_continuous row).rpow_const fun _ => Or.inr (h row hrow).1.le

lemma value_nonneg (h : Ages rows α β) (hP : P ∈ Tri α β) : 0 ≤ value rows P :=
  List.prod_nonneg (by simpa using fun row hrow => rpow_nonneg (rowValue_nonneg h hP hrow) _)

lemma value_pos_iff (h : Ages rows α β) (hP : P ∈ Tri α β) : 0 < value rows P ↔ ∀ row ∈ rows, 0 < rowValue P row := by
  constructor
  · intro hv row hrow
    refine (rowValue_nonneg h hP hrow).lt_of_ne fun h0 => hv.ne' ?_
    exact List.prod_eq_zero (List.mem_map.2 ⟨row, hrow, by rw [← h0, zero_rpow (h.legal row hrow).1.ne']⟩)
  · intro hr
    exact List.prod_pos (by simpa using fun row hrow => rpow_pos_of_pos (hr row hrow) _)

lemma log_value (hr : ∀ row ∈ rows, 0 < rowValue P row) : log (value rows P) = (rows.map fun row => row.w * log (rowValue P row)).sum := by
  induction rows with
  | nil => simp [value]
  | cons row rest ih =>
    have h1 := hr row (by simp)
    have h2 : ∀ q ∈ rest, 0 < rowValue P q := fun q hq => hr q (by simp [hq])
    have e1 : value (row :: rest) P = rowValue P row ^ row.w * value rest P := by simp [value]
    have pos : 0 < value rest P := List.prod_pos (by simpa using fun q hq => rpow_pos_of_pos (h2 q hq) _)
    rw [e1, log_mul (rpow_pos_of_pos h1 _).ne' pos.ne', log_rpow h1, ih h2]; simp

/-! ## Concave -/

lemma rowValue_concave (P Q : ℝ × ℝ) (row : Row) {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) (hpq : p + q = 1) :
    p * rowValue P row + q * rowValue Q row ≤ rowValue (p • P + q • Q) row := by
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact le_of_eq (by simp [rowValue])
  | within s e => exact mass_concave P Q s e hp hq hpq

/-- **Theorem 3** of uniform_any.rst, concave. Without windows the log-likelihood is concave in `u = 1 / (b - a)` and `v = -a / (b - a)`, on the set where every row is possible. -/
theorem no_windows_concave (hw : ∀ row ∈ rows, 0 < row.w) :
    ConcaveOn ℝ {P : ℝ × ℝ | ∀ row ∈ rows, 0 < rowValue P row} fun P => (rows.map fun row => row.w * log (rowValue P row)).sum := by
  have mix : ∀ {x y p q : ℝ}, 0 < x → 0 < y → 0 ≤ p → 0 ≤ q → p + q = 1 → 0 < p * x + q * y := by
    intro x y p q hx hy hp hq hpq
    rcases hp.lt_or_eq with h | rfl
    · have := mul_pos h hx; have := mul_nonneg hq hy.le; linarith
    · have : q = 1 := by linarith
      simp [this, hy]
  refine ⟨fun P hP Q hQ p q hp hq hpq row hrow => ?_, fun P hP Q hQ p q hp hq hpq => ?_⟩
  · exact (mix (hP row hrow) (hQ row hrow) hp hq hpq).trans_le (rowValue_concave P Q row hp hq hpq)
  · have key : ∀ row ∈ rows, p * (row.w * log (rowValue P row)) + q * (row.w * log (rowValue Q row)) ≤ row.w * log (rowValue (p • P + q • Q) row) := by
      intro row hrow
      have h1 := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 (hP row hrow)) (mem_Ioi.2 (hQ row hrow)) hp hq hpq
      have h2 := log_le_log (mix (hP row hrow) (hQ row hrow) hp hq hpq) (rowValue_concave P Q row hp hq hpq)
      simp only [smul_eq_mul] at h1
      have := mul_le_mul_of_nonneg_left (h1.trans h2) (hw row hrow).le
      linarith
    have split : p • (rows.map fun row => row.w * log (rowValue P row)).sum + q • (rows.map fun row => row.w * log (rowValue Q row)).sum
        = (rows.map fun row => p * (row.w * log (rowValue P row)) + q * (row.w * log (rowValue Q row))).sum := by
      clear * -
      induction rows with
      | nil => simp
      | cons r l ih => simp only [List.map_cons, List.sum_cons, smul_eq_mul] at ih ⊢; rw [← ih]; ring
    simp only
    rw [split]
    exact List.sum_le_sum key

/-! ## A best answer exists -/

/-- A law about the whole of `[α, β]` allows every row. -/
lemma wide_possible (h : Ages rows α β) : 0 < value rows (lineOf (α - 1) (β + 1)) := by
  have hab : α - 1 < β + 1 := by linarith [h.lt]
  have hT : lineOf (α - 1) (β + 1) ∈ Tri α β := (mem_tri hab).2 ⟨by linarith, by linarith⟩
  rw [value_pos_iff h hT]
  intro row hrow
  have hl := h.legal row hrow
  obtain ⟨seen, t, r, w⟩ := row
  cases seen with
  | failedAt x => exact lineOf_pos hab
  | within s e =>
    have : 0 < len (α - 1) (β + 1) s e := by
      rw [len_pos_iff]
      have h1 : ∀ x : ℝ, x ≤ β → x < upper (β + 1) e ∨ (e : WithTop ℝ) ≤ x := by
        intro x hx
        induction e with
        | top => exact Or.inl (show x < β + 1 by linarith)
        | coe e =>
          rcases lt_or_ge x e with h3 | h3
          · exact Or.inl (lt_min (by linarith) h3)
          · exact Or.inr (WithTop.coe_le_coe.2 h3)
      have h2 : α - 1 < upper (β + 1) e := by
        induction e with
        | top => exact hab
        | coe e => exact lt_min hab (by linarith [end_ge h hrow])
      induction s with
      | bot => exact h2
      | coe s =>
        refine max_lt h2 ((h1 s (start_le h hrow)).resolve_right fun h3 => ?_)
        obtain ⟨x, h4, h5⟩ := hl.2.2.2.1
        exact absurd (WithTop.coe_le_coe.1 (h5.trans h3)) (not_le.2 (WithBot.coe_lt_coe.1 h4))
    rw [len_eq_mass hab] at this
    have h3 : 0 < max 0 (mass (lineOf (α - 1) (β + 1)) s e) := (mul_pos_iff_of_pos_left (by linarith)).1 this
    exact (lt_max_iff.1 h3).resolve_left (lt_irrefl _)

/-- A line of the triangle with `u > 0` that no other such line is above gives a best answer. -/
lemma best_of_line (h : Ages rows α β) (hP : P ∈ Tri α β) (h0 : 0 < P.1) (hm : ∀ Q ∈ Tri α β, 0 < Q.1 → value rows Q ≤ value rows P) :
    IsBest rows (startOf P) (endOf P) := by
  have hab := start_lt_end h0
  have e : lineOf (startOf P) (endOf P) = P := lineOf_ends h0
  refine ⟨hab, fun a b h' => ?_⟩
  rw [lik_eq_value h hab (by rw [e]; exact hP), e]
  by_cases hT : lineOf a b ∈ Tri α β
  · rw [lik_eq_value h h' hT]; exact hm _ hT (lineOf_pos h')
  · rw [lik_outside h h' hT]; exact value_nonneg h hP

/-- The line of a best answer is in the triangle, and no other is above it. -/
lemma line_of_best (h : Ages rows α β) {a b : ℝ} (hB : IsBest rows a b) :
    lineOf a b ∈ Tri α β ∧ 0 < value rows (lineOf a b) ∧ ∀ Q ∈ Tri α β, 0 < Q.1 → value rows Q ≤ value rows (lineOf a b) := by
  have hab : α - 1 < β + 1 := by linarith [h.lt]
  have hT' : lineOf (α - 1) (β + 1) ∈ Tri α β := (mem_tri hab).2 ⟨by linarith, by linarith⟩
  have h1 := hB.2 _ _ hab
  rw [lik_eq_value h hab hT'] at h1
  have h2 := (wide_possible h).trans_le h1
  have hT : lineOf a b ∈ Tri α β := by
    by_contra hn
    rw [lik_outside h hB.1 hn] at h2
    exact lt_irrefl _ h2
  rw [lik_eq_value h hB.1 hT] at h2
  refine ⟨hT, h2, fun Q hQ h0 => ?_⟩
  have h3 := hB.2 _ _ (start_lt_end h0)
  have e := lineOf_ends h0
  rwa [lik_eq_value h (start_lt_end h0) (by rw [e]; exact hQ), e, lik_eq_value h hB.1 hT] at h3

/-- If a law is above everything on the side `u = 0`, there is a best answer. -/
lemma exists_best_of_above (h : Ages rows α β) (hs : ∃ Q ∈ Tri α β, 0 < Q.1 ∧ ∀ P ∈ Tri α β, P.1 = 0 → value rows P < value rows Q) :
    ∃ a b, IsBest rows a b := by
  obtain ⟨Q, hQ, hQ0, hQ1⟩ := hs
  obtain ⟨P, hP, hm⟩ := (tri_compact h.lt).exists_isMaxOn ⟨Q, hQ⟩ (value_continuous h.legal).continuousOn
  have h0 : 0 < P.1 := by
    refine hP.1.lt_of_ne fun h1 => ?_
    exact absurd (hm hQ) (not_le.2 (hQ1 P hP h1.symm))
  exact ⟨_, _, best_of_line h hP h0 fun Q hQ _ => hm hQ⟩

/-! ## One only -/

lemma eq_of_sum {f g : Row → ℝ} {l : List Row} (h : ∀ row ∈ l, f row ≤ g row) (hs : (l.map g).sum ≤ (l.map f).sum) : ∀ row ∈ l, f row = g row := by
  intro row hrow
  by_contra hne
  exact absurd (List.sum_lt_sum _ _ h ⟨row, hrow, lt_of_le_of_ne (h row hrow) hne⟩) (not_lt.2 hs)

/-- The middle of two lines. -/
noncomputable def mid (P Q : ℝ × ℝ) : ℝ × ℝ := (1 / 2 : ℝ) • P + (1 / 2 : ℝ) • Q

lemma mid_fst (P Q : ℝ × ℝ) : (mid P Q).1 = (P.1 + Q.1) / 2 := by simp [mid]; ring

lemma mid_height (P Q : ℝ × ℝ) (x : ℝ) : height (mid P Q) x = (height P x + height Q x) / 2 := by
  rw [mid, height_comb _ _ _ (by norm_num)]; ring

lemma mid_mem (hP : P ∈ Tri α β) (hQ : Q ∈ Tri α β) : mid P Q ∈ Tri α β := by
  refine ⟨by rw [mid_fst]; linarith [hP.1, hQ.1], ?_, ?_⟩
  · rw [mid_height]; linarith [hP.2.1, hQ.2.1]
  · rw [mid_height]; linarith [hP.2.2, hQ.2.2]

/-- Between two best lines every row has the same chance. -/
lemma level (h : Ages rows α β) (hP : P ∈ Tri α β) (hQ : Q ∈ Tri α β) (hv : 0 < value rows P) (he : value rows P = value rows Q)
    (hm : value rows (mid P Q) ≤ value rows P) :
    ∀ row ∈ rows, rowValue P row = rowValue Q row ∧ rowValue (mid P Q) row = rowValue P row := by
  have rP := (value_pos_iff h hP).1 hv
  have rQ := (value_pos_iff h hQ).1 (he ▸ hv)
  have avg : ∀ row, (rowValue P row + rowValue Q row) / 2 ≤ rowValue (mid P Q) row := by
    intro row
    have := rowValue_concave P Q row (p := 1 / 2) (q := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
    rw [← mid] at this; linarith
  have rM : ∀ row ∈ rows, 0 < rowValue (mid P Q) row := fun row hrow => lt_of_lt_of_le (by linarith [rP row hrow, rQ row hrow]) (avg row)
  have hM : 0 < value rows (mid P Q) := (value_pos_iff h (mid_mem hP hQ)).2 rM
  have two : ∀ x y : ℝ, 0 < x → 0 < y → (log x + log y) / 2 ≤ log ((x + y) / 2) ∧ (x ≠ y → (log x + log y) / 2 < log ((x + y) / 2)) := by
    intro x y hx hy
    have e : (x + y) / 2 = 1 / 2 * x + 1 / 2 * y := by ring
    constructor
    · have := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) (show (0:ℝ) ≤ 1 / 2 by norm_num) (show (0:ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at this
      rw [e]; linarith
    · intro hxy
      have := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) hxy (show (0:ℝ) < 1 / 2 by norm_num) (show (0:ℝ) < 1 / 2 by norm_num) (by norm_num)
      simp only [smul_eq_mul] at this
      rw [e]; linarith
  have key := eq_of_sum (l := rows) (f := fun row => row.w * ((log (rowValue P row) + log (rowValue Q row)) / 2)) (g := fun row => row.w * log (rowValue (mid P Q) row))
    (fun row hrow => mul_le_mul_of_nonneg_left ((two _ _ (rP row hrow) (rQ row hrow)).1.trans
      (log_le_log (by linarith [rP row hrow, rQ row hrow]) (avg row))) (h.legal row hrow).1.le) (by
      have e1 := log_value rM
      have e2 := log_value rP
      have e3 := log_value rQ
      have e4 : (rows.map fun row => row.w * ((log (rowValue P row) + log (rowValue Q row)) / 2)).sum
          = ((rows.map fun row => row.w * log (rowValue P row)).sum + (rows.map fun row => row.w * log (rowValue Q row)).sum) / 2 := by
        clear * -
        induction rows with
        | nil => simp
        | cons r l ih => simp only [List.map_cons, List.sum_cons, ih]; ring
      rw [e4, ← e1, ← e2, ← e3, ← he]
      have := log_le_log hM hm
      linarith)
  intro row hrow
  have k := mul_left_cancel₀ (h.legal row hrow).1.ne' (key row hrow)
  have hP' := rP row hrow
  have hQ' := rQ row hrow
  have same : rowValue P row = rowValue Q row := by
    by_contra hne
    have := (two _ _ hP' hQ').2 hne
    have := log_le_log (by linarith) (avg row)
    linarith
  exact ⟨same, log_injOn_pos (rM row hrow) hP' (k.symm.trans (by rw [← same]; ring))⟩

/-- Where the middle's share failed is the mean of the two, both are 1 or both are on the line. -/
lemma high_kind {e : WithTop ℝ} (h : high (mid P Q) e = (high P e + high Q e) / 2) :
    (high P e = 1 ∧ high Q e = 1) ∨ ∃ x : ℝ, e = x ∧ high P e = height P x ∧ high Q e = height Q x := by
  induction e with
  | top => exact Or.inl ⟨rfl, rfl⟩
  | coe x =>
    change min 1 (height (mid P Q) x) = (min 1 (height P x) + min 1 (height Q x)) / 2 at h
    rw [mid_height] at h
    change (min 1 (height P x) = 1 ∧ min 1 (height Q x) = 1) ∨ ∃ y : ℝ, (x : WithTop ℝ) = y ∧ min 1 (height P x) = height P y ∧ min 1 (height Q x) = height Q y
    rcases le_total 1 (height P x) with h1 | h1 <;> rcases le_total 1 (height Q x) with h2 | h2
    · exact Or.inl ⟨min_eq_left h1, min_eq_left h2⟩
    · rw [min_eq_left h1, min_eq_right h2] at h
      rcases le_total 1 ((height P x + height Q x) / 2) with h3 | h3
      · rw [min_eq_left h3] at h; exact Or.inl ⟨min_eq_left h1, by rw [min_eq_right h2]; linarith⟩
      · rw [min_eq_right h3] at h
        exact Or.inr ⟨x, rfl, min_eq_right (by linarith), min_eq_right h2⟩
    · rw [min_eq_right h1, min_eq_left h2] at h
      rcases le_total 1 ((height P x + height Q x) / 2) with h3 | h3
      · rw [min_eq_left h3] at h; exact Or.inl ⟨by rw [min_eq_right h1]; linarith, min_eq_left h2⟩
      · rw [min_eq_right h3] at h
        exact Or.inr ⟨x, rfl, min_eq_right h1, min_eq_right (by linarith)⟩
    · exact Or.inr ⟨x, rfl, min_eq_right h1, min_eq_right h2⟩

lemma low_kind {s : WithBot ℝ} (h : low (mid P Q) s = (low P s + low Q s) / 2) :
    (low P s = 0 ∧ low Q s = 0) ∨ ∃ x : ℝ, s = x ∧ low P s = height P x ∧ low Q s = height Q x := by
  induction s with
  | bot => exact Or.inl ⟨rfl, rfl⟩
  | coe x =>
    change max 0 (height (mid P Q) x) = (max 0 (height P x) + max 0 (height Q x)) / 2 at h
    rw [mid_height] at h
    change (max 0 (height P x) = 0 ∧ max 0 (height Q x) = 0) ∨ ∃ y : ℝ, (x : WithBot ℝ) = y ∧ max 0 (height P x) = height P y ∧ max 0 (height Q x) = height Q y
    rcases le_total 0 (height P x) with h1 | h1 <;> rcases le_total 0 (height Q x) with h2 | h2
    · exact Or.inr ⟨x, rfl, max_eq_right h1, max_eq_right h2⟩
    · rw [max_eq_right h1, max_eq_left h2] at h
      rcases le_total 0 ((height P x + height Q x) / 2) with h3 | h3
      · rw [max_eq_right h3] at h; exact Or.inr ⟨x, rfl, max_eq_right h1, max_eq_right (by linarith)⟩
      · rw [max_eq_left h3] at h; exact Or.inl ⟨by rw [max_eq_right h1]; linarith, max_eq_left h2⟩
    · rw [max_eq_left h1, max_eq_right h2] at h
      rcases le_total 0 ((height P x + height Q x) / 2) with h3 | h3
      · rw [max_eq_right h3] at h; exact Or.inr ⟨x, rfl, max_eq_right (by linarith), max_eq_right h2⟩
      · rw [max_eq_left h3] at h; exact Or.inl ⟨max_eq_left h1, by rw [max_eq_right h2]; linarith⟩
    · exact Or.inl ⟨max_eq_left h1, max_eq_left h2⟩

/-- The two ways of a range between two best lines. -/
lemma kinds (h : Ages rows α β) (hP : P ∈ Tri α β) (hQ : Q ∈ Tri α β) (hv : 0 < value rows P) (he : value rows P = value rows Q)
    (hm : value rows (mid P Q) ≤ value rows P) {s : WithBot ℝ} {e : WithTop ℝ} {t : WithBot ℝ} {r : WithTop ℝ} {w : ℝ}
    (hrow : (⟨.within s e, t, r, w⟩ : Row) ∈ rows) :
    ((high P e = 1 ∧ high Q e = 1) ∨ ∃ x : ℝ, e = x ∧ high P e = height P x ∧ high Q e = height Q x) ∧
      ((low P s = 0 ∧ low Q s = 0) ∨ ∃ x : ℝ, s = x ∧ low P s = height P x ∧ low Q s = height Q x) ∧ mass P s e = mass Q s e := by
  obtain ⟨h1, h2⟩ := level h hP hQ hv he hm _ hrow
  change mass P s e = mass Q s e at h1
  change mass (mid P Q) s e = mass P s e at h2
  have h3 := high_concave P Q e (p := 1 / 2) (q := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  have h4 := low_convex P Q s (p := 1 / 2) (q := 1 / 2) (by norm_num) (by norm_num) (by norm_num)
  rw [← mid] at h3 h4
  unfold mass at h1 h2
  exact ⟨high_kind (by linarith), low_kind (by linarith), h1⟩

/-- `(s, e]` holds all of the law with the line `P`. -/
def Certain (P : ℝ × ℝ) (row : Row) : Prop :=
  match row.seen with
  | .failedAt _ => False
  | .within s e => high P e = 1 ∧ low P s = 0

/-- Not every row is certain where `α < β`. -/
lemma not_all_certain (h : Ages rows α β) (h0 : 0 < P.1) : ∃ row ∈ rows, ¬Certain P row := by
  by_contra hn
  push Not at hn
  have hab := start_lt_end h0
  have h1 : (endOf P : EReal) ≤ alpha rows := by
    rw [le_alpha]
    intro row hrow
    have := hn row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => exact this.elim
    | within s e =>
      induction e with
      | top => exact le_top
      | coe e =>
        have h2 : 1 ≤ height P e := min_eq_left_iff.1 this.1
        refine EReal.coe_le_coe_iff.2 ?_
        rw [endOf, div_le_iff₀ h0]
        unfold height at h2; linarith
  have h2 : beta rows ≤ (startOf P : EReal) := by
    rw [beta_le]
    intro row hrow
    have := hn row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => exact this.elim
    | within s e =>
      induction s with
      | bot => exact bot_le
      | coe s =>
        have h2 : height P s ≤ 0 := max_eq_left_iff.1 this.2
        refine EReal.coe_le_coe_iff.2 ?_
        rw [startOf, le_div_iff₀ h0]
        unfold height at h2; linarith
  rw [h.low] at h1
  rw [h.high] at h2
  have := EReal.coe_le_coe_iff.1 h1
  have := EReal.coe_le_coe_iff.1 h2
  linarith [h.lt]

lemma high_one_cases {e : WithTop ℝ} (h : high P e = 1) : e = ⊤ ∨ ∃ x : ℝ, e = x ∧ 1 ≤ height P x := by
  induction e with
  | top => exact Or.inl rfl
  | coe x => exact Or.inr ⟨x, rfl, min_eq_left_iff.1 h⟩

lemma low_zero_cases {s : WithBot ℝ} (h : low P s = 0) : s = ⊥ ∨ ∃ x : ℝ, s = x ∧ height P x ≤ 0 := by
  induction s with
  | bot => exact Or.inl rfl
  | coe x => exact Or.inr ⟨x, rfl, max_eq_left_iff.1 h⟩

/-- Two best lines with the same `u` are one. -/
lemma same_width (h : Ages rows α β) (hP : P ∈ Tri α β) (hQ : Q ∈ Tri α β) (h0 : 0 < P.1) (hv : 0 < value rows P) (he : value rows P = value rows Q)
    (hm : ∀ R ∈ Tri α β, 0 < R.1 → value rows R ≤ value rows P) (h1 : P.1 = Q.1) (h2 : P.2 < Q.2) : False := by
  have hM := hm _ (mid_mem hP hQ) (by rw [mid_fst]; linarith)
  -- the law on what the two have in common
  have hQ0 : 0 < Q.1 := h1 ▸ h0
  set a := startOf P with ha
  set b := endOf Q with hb
  have a1 : a ≤ α := by have := hP.2.1; rw [ha, startOf, div_le_iff₀ h0]; unfold height at this; linarith
  have b1 : β ≤ b := by have := hQ.2.2; rw [hb, endOf, le_div_iff₀ hQ0]; unfold height at this; linarith
  have hab : a < b := by linarith [h.lt]
  have hbP : b < endOf P := by rw [hb, endOf, endOf, h1]; exact div_lt_div_of_pos_right (by linarith) hQ0
  have hJ : lineOf a b ∈ Tri α β := (mem_tri hab).2 ⟨a1, b1⟩
  have hu : P.1 < (lineOf a b).1 := by
    have : P.1 = 1 / (endOf P - a) := (congrArg Prod.fst (lineOf_ends h0)).symm
    rw [this]; exact one_div_lt_one_div_of_lt (sub_pos.2 hab) (by linarith)
  -- heights of the new line
  have up : ∀ x, b ≤ x → 1 ≤ height (lineOf a b) x := by
    intro x hx; rw [height_lineOf hab, one_le_div (sub_pos.2 hab)]; linarith
  have dn : ∀ x, x ≤ a → height (lineOf a b) x ≤ 0 := by
    intro x hx; rw [height_lineOf hab]; exact div_nonpos_of_nonpos_of_nonneg (by linarith) (sub_pos.2 hab).le
  have key : ∀ row ∈ rows, rowValue P row ≤ rowValue (lineOf a b) row ∧ (¬Certain P row → rowValue P row < rowValue (lineOf a b) row) := by
    intro row hrow
    have hl := h.legal row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => exact ⟨hu.le, fun _ => hu⟩
    | within s e =>
      obtain ⟨k1, k2, k3⟩ := kinds h hP hQ hv he hM hrow
      show mass P s e ≤ mass (lineOf a b) s e ∧ (_ → mass P s e < mass (lineOf a b) s e)
      have hdiff : ∀ x, height P x ≠ height Q x := by intro x hx; unfold height at hx; rw [h1] at hx; linarith
      rcases k1 with ⟨p1, q1⟩ | ⟨x, rfl, p1, q1⟩ <;> rcases k2 with ⟨p2, q2⟩ | ⟨y, rfl, p2, q2⟩
      · -- all of both
        have : mass (lineOf a b) s e = 1 := by
          have e1 : high (lineOf a b) e = 1 := by
            rcases high_one_cases q1 with rfl | ⟨x, rfl, hx⟩
            · rfl
            · exact min_eq_left (up x (by rw [hb, endOf, div_le_iff₀ hQ0]; unfold height at hx; linarith))
          have e2 : low (lineOf a b) s = 0 := by
            rcases low_zero_cases p2 with rfl | ⟨x, rfl, hx⟩
            · rfl
            · exact max_eq_left (dn x (by rw [ha, startOf, le_div_iff₀ h0]; unfold height at hx; linarith))
          rw [mass, e1, e2, sub_zero]
        refine ⟨by rw [this, mass, p1, p2, sub_zero], fun hn => (hn ⟨p1, p2⟩).elim⟩
      · exact (hdiff y (by unfold mass at k3; rw [p1, q1, p2, q2] at k3; linarith)).elim
      · exact (hdiff x (by unfold mass at k3; rw [p1, q1, p2, q2] at k3; linarith)).elim
      · -- inside both
        have hxy : y < x := proper_lt hl.2.2.2.1
        have hy : 0 ≤ height P y := by rw [← p2]; exact low_nonneg P _
        have hx : height Q x ≤ 1 := by rw [← q1]; exact high_le_one Q _
        have y1 : a ≤ y := by rw [ha, startOf, div_le_iff₀ h0]; unfold height at hy; linarith
        have x1 : x ≤ b := by rw [hb, endOf, le_div_iff₀ hQ0]; unfold height at hx; linarith
        have e1 : high (lineOf a b) (x : WithTop ℝ) = height (lineOf a b) x :=
          min_eq_right (by rw [height_lineOf hab, div_le_one (sub_pos.2 hab)]; linarith)
        have e2 : low (lineOf a b) (y : WithBot ℝ) = height (lineOf a b) y :=
          max_eq_right (by rw [height_lineOf hab]; exact div_nonneg (by linarith) (sub_pos.2 hab).le)
        have : mass P (y : WithBot ℝ) (x : WithTop ℝ) < mass (lineOf a b) (y : WithBot ℝ) (x : WithTop ℝ) := by
          rw [mass, mass, p1, p2, e1, e2]
          have := mul_lt_mul_of_pos_right hu (sub_pos.2 hxy)
          unfold height; linarith
        exact ⟨this.le, fun _ => this⟩
  obtain ⟨row, hrow, hc⟩ := not_all_certain h h0
  have rP := (value_pos_iff h hP).1 hv
  have rJ : ∀ row ∈ rows, 0 < rowValue (lineOf a b) row := fun row hrow => (rP row hrow).trans_le (key row hrow).1
  have hlt : log (value rows P) < log (value rows (lineOf a b)) := by
    rw [log_value rP, log_value rJ]
    exact List.sum_lt_sum _ _ (fun q hq => mul_le_mul_of_nonneg_left (log_le_log (rP q hq) (key q hq).1) (h.legal q hq).1.le)
      ⟨row, hrow, mul_lt_mul_of_pos_left (log_lt_log (rP row hrow) ((key row hrow).2 hc)) (h.legal row hrow).1⟩
  exact absurd (log_le_log ((value_pos_iff h hJ).2 rJ) (hm _ hJ (h0.trans hu))) (not_le.2 hlt)

/-- Two best lines have the same `u`. -/
lemma same_slope (h : Ages rows α β) (hP : P ∈ Tri α β) (hQ : Q ∈ Tri α β) (h0 : 0 < P.1) (hv : 0 < value rows P) (he : value rows P = value rows Q)
    (hm : value rows (mid P Q) ≤ value rows P) : P.1 = Q.1 := by
  by_contra hne
  have rP := (value_pos_iff h hP).1 hv
  obtain ⟨row, hrow, hc⟩ := not_all_certain h h0
  -- the two lines cross at one age only
  have cross : ∀ x y, height P x = height Q x → height P y = height Q y → x = y := by
    intro x y hx hy
    unfold height at hx hy
    have : (P.1 - Q.1) * (x - y) = 0 := by linarith
    rcases mul_eq_zero.1 this with h1 | h1
    · exact (hne (by linarith)).elim
    · linarith
  -- a range is certain, or ends, or starts, where they cross
  have way : ∀ row ∈ rows, ∃ s e t r w, row = ⟨.within s e, t, r, w⟩ ∧ ((high P e = 1 ∧ low P s = 0) ∨
      (∃ y : ℝ, s = y ∧ high P e = 1 ∧ low P s = height P y ∧ height P y = height Q y) ∨
        ∃ x : ℝ, e = x ∧ low P s = 0 ∧ high P e = height P x ∧ height P x = height Q x) := by
    intro row hrow
    have hl := h.legal row hrow
    obtain ⟨seen, t, r, w⟩ := row
    cases seen with
    | failedAt x => exact (hne (level h hP hQ hv he hm _ hrow).1).elim
    | within s e =>
      refine ⟨s, e, t, r, w, rfl, ?_⟩
      obtain ⟨k1, k2, k3⟩ := kinds h hP hQ hv he hm hrow
      unfold mass at k3
      rcases k1 with ⟨p1, q1⟩ | ⟨x, rfl, p1, q1⟩ <;> rcases k2 with ⟨p2, q2⟩ | ⟨y, rfl, p2, q2⟩
      · exact Or.inl ⟨p1, p2⟩
      · exact Or.inr (Or.inl ⟨y, rfl, p1, p2, by rw [p1, q1, p2, q2] at k3; linarith⟩)
      · exact Or.inr (Or.inr ⟨x, rfl, p2, p1, by rw [p1, q1, p2, q2] at k3; linarith⟩)
      · exfalso
        rw [p1, q1, p2, q2] at k3
        have hxy : y < x := proper_lt hl.2.2.2.1
        unfold height at k3
        have : (P.1 - Q.1) * (x - y) = 0 := by linarith
        rcases mul_eq_zero.1 this with h1 | h1
        · exact hne (by linarith)
        · linarith
  -- where the row that is not certain has it, the share failed is inside `(0, 1)`
  obtain ⟨c, hcross, c0, c1⟩ : ∃ c, height P c = height Q c ∧ 0 < height P c ∧ height P c < 1 := by
    have hpos := rP row hrow
    obtain ⟨s, e, t, r, w, rfl, k⟩ := way row hrow
    change 0 < high P e - low P s at hpos
    rcases k with ⟨p1, p2⟩ | ⟨y, rfl, p1, p2, hy⟩ | ⟨x, rfl, p2, p1, hx⟩
    · exact (hc ⟨p1, p2⟩).elim
    · refine ⟨y, hy, ?_, by linarith⟩
      rw [← p2]
      exact (low_nonneg P _).lt_of_ne fun h3 => hc ⟨p1, h3.symm⟩
    · refine ⟨x, hx, by linarith, ?_⟩
      rw [← p1]
      exact (high_le_one P _).lt_of_ne fun h3 => hc ⟨h3, p2⟩
  have le_of : ∀ x, height P x ≤ height P c → x ≤ c := fun x hx => by
    by_contra h3
    exact absurd (height_strict h0 (not_le.1 h3)) (not_lt.2 hx)
  have ge_of : ∀ x, height P c ≤ height P x → c ≤ x := fun x hx => by
    by_contra h3
    exact absurd (height_strict h0 (not_le.1 h3)) (not_lt.2 hx)
  have low_ok : ∀ s : WithBot ℝ, low P s = 0 → ∀ {e t r w}, begin ⟨.within s e, t, r, w⟩ ≤ (c : EReal) := by
    intro s hs e t r w
    rcases low_zero_cases hs with rfl | ⟨x, rfl, hx⟩
    · exact bot_le
    · exact EReal.coe_le_coe_iff.2 (le_of x (by linarith))
  have high_ok : ∀ e : WithTop ℝ, high P e = 1 → ∀ {s t r w}, (c : EReal) ≤ stop ⟨.within s e, t, r, w⟩ := by
    intro e hs s t r w
    rcases high_one_cases hs with rfl | ⟨x, rfl, hx⟩
    · exact le_top
    · exact EReal.coe_le_coe_iff.2 (ge_of x (by linarith))
  have h1 : (c : EReal) ≤ alpha rows := by
    rw [le_alpha]
    intro row hrow
    obtain ⟨s, e, t, r, w, rfl, k⟩ := way row hrow
    rcases k with ⟨p1, -⟩ | ⟨y, rfl, p1, -, -⟩ | ⟨x, rfl, -, -, hx⟩
    · exact high_ok e p1
    · exact high_ok e p1
    · exact EReal.coe_le_coe_iff.2 (cross _ _ hcross hx).le
  have h2 : beta rows ≤ (c : EReal) := by
    rw [beta_le]
    intro row hrow
    obtain ⟨s, e, t, r, w, rfl, k⟩ := way row hrow
    rcases k with ⟨-, p2⟩ | ⟨y, rfl, -, -, hy⟩ | ⟨x, rfl, p2, -, -⟩
    · exact low_ok s p2
    · exact EReal.coe_le_coe_iff.2 (cross _ _ hy hcross).le
    · exact low_ok s p2
  rw [h.low] at h1
  rw [h.high] at h2
  linarith [h.lt, EReal.coe_le_coe_iff.1 h1, EReal.coe_le_coe_iff.1 h2]

/-- With `α < β` there is one best answer at most. -/
theorem one_only (h : Ages rows α β) {a b a' b' : ℝ} (h1 : IsBest rows a b) (h2 : IsBest rows a' b') : a = a' ∧ b = b' := by
  obtain ⟨hP, hv, hm⟩ := line_of_best h h1
  obtain ⟨hQ, hv', hm'⟩ := line_of_best h h2
  have hP0 := lineOf_pos h1.1
  have hQ0 := lineOf_pos h2.1
  have he : value rows (lineOf a b) = value rows (lineOf a' b') := le_antisymm (hm' _ hP hP0) (hm _ hQ hQ0)
  have hs := same_slope h hP hQ hP0 hv he (hm _ (mid_mem hP hQ) (by rw [mid_fst]; linarith))
  have : lineOf a b = lineOf a' b' := by
    refine Prod.ext hs ?_
    rcases lt_trichotomy (lineOf a b).2 (lineOf a' b').2 with h3 | h3 | h3
    · exact (same_width h hP hQ hP0 hv he hm hs h3).elim
    · exact h3
    · exact (same_width h hQ hP hQ0 hv' he.symm hm' hs.symm h3).elim
  exact ⟨by rw [← startOf_lineOf h1.1, this, startOf_lineOf h2.1], by rw [← endOf_lineOf h1.1, this, endOf_lineOf h2.1]⟩

end Surpyval.UniformAnyNoWindows

#print axioms Surpyval.UniformAnyNoWindows.no_windows_concave
#print axioms Surpyval.UniformAnyNoWindows.one_only
