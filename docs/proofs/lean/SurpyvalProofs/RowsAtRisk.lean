import Mathlib

/-!
# The numbers at risk: Theorem 3

`docs/proofs/rows.rst`, Theorem 3, on `to_xrd` and `from_xrd`. The units failed at a known age or were running at one, perhaps entered
late, with no upper end to a window. `x 0 < ... < x (m - 1)` are the different ages of the rows, and `x m = ∞` stands behind them.
`toR` and `fromRunning` are the program's formulas (`_handled_xcnt_to_xrd` and `xrd_to_xcnt` in `surpyval/utils/data_formats.py`).
-/

open Finset

namespace Surpyval.RowsAtRisk

/-- `n` units with the same ages: failed, or running, at `age`, and entered after `entry` (`⊥`: at no known age). -/
structure Unit' where
  entry : EReal
  age : ℝ
  failed : Bool
  n : ℕ

/-- The data and their ages. `SurpyvalData` takes only units that entered before their last age. -/
structure Ages {ι : Type*} (D : ι → Unit') {m : ℕ} (x : Fin (m + 1) → EReal) : Prop where
  mono : StrictMono x
  last : x (Fin.last m) = ⊤
  /-- the ages of the rows are among them -/
  has : ∀ i, ∃ j : Fin m, x j.castSucc = ((D i).age : EReal)
  /-- and each is the age of a unit -/
  used : ∀ j : Fin m, ∃ i, x j.castSucc = ((D i).age : EReal) ∧ 0 < (D i).n
  entered : ∀ i, (D i).entry < ((D i).age : EReal)

section
variable {ι : Type*} [Fintype ι] (D : ι → Unit') {m : ℕ} (x : Fin (m + 1) → EReal)

open Classical in
/-- `d_j`, the units failed at `x_j`. -/
noncomputable def d (j : Fin m) : ℤ := ∑ i, if (D i).failed = true ∧ x j.castSucc = ((D i).age : EReal) then ((D i).n : ℤ) else 0

open Classical in
/-- `q_j`, the units running at `x_j`. -/
noncomputable def q (j : Fin m) : ℤ := ∑ i, if (D i).failed = false ∧ x j.castSucc = ((D i).age : EReal) then ((D i).n : ℤ) else 0

open Classical in
/-- `e_j`, the units that entered from `x_j` on and before the next age. -/
noncomputable def e (j : Fin m) : ℤ :=
  ∑ i, if x j.castSucc ≤ (D i).entry ∧ (D i).entry < x j.succ then ((D i).n : ℤ) else 0

open Classical in
/-- `r_j`: the units that entered before `x_j` and were seen at it or later; for the place behind the last age too. -/
noncomputable def r (j : Fin (m + 1)) : ℤ := ∑ i, if (D i).entry < x j ∧ x j ≤ ((D i).age : EReal) then ((D i).n : ℤ) else 0

open Classical in
/-- What `to_xrd` works out: those entered before `x_j`, plus those that left at it, less all that left up to it. -/
noncomputable def toR (j : Fin m) : ℤ :=
  (∑ i, if (D i).entry < x j.castSucc then ((D i).n : ℤ) else 0) + d D x j - ∑ i ∈ univ.filter (· ≤ j), d D x i
    + q D x j - ∑ i ∈ univ.filter (· ≤ j), q D x i

/-- The number at risk at the next age in a table `(r, d)`, and 0 behind the last: what `np.diff(np.hstack([r, [0]]))` goes by. -/
def next (R : Fin m → ℤ) (j : Fin m) : ℤ := if h : j.val + 1 < m then R ⟨j.val + 1, h⟩ else 0

/-- `from_xrd` refuses a table: the risk set grows from one age to the next, by more than failed. -/
def Refused (R δ : Fin m → ℤ) : Prop := ∃ j : Fin m, j.val + 1 < m ∧ 0 < next R j - R j + δ j

/-- The units that `from_xrd` calls running at `x_j`. -/
def fromRunning (R δ : Fin m → ℤ) (j : Fin m) : ℤ := |next R j - R j| - δ j
end

section
variable {ι : Type*} [Fintype ι] {D : ι → Unit'} {m : ℕ} {x : Fin (m + 1) → EReal}

omit [Fintype ι] in
/-- No age of a unit is between two neighbours. -/
lemma Ages.gap (h : Ages D x) (i : ι) (j : Fin m) : ((D i).age : EReal) ≤ x j.castSucc ∨ x j.succ ≤ ((D i).age : EReal) := by
  obtain ⟨k, hk⟩ := h.has i
  rw [← hk]
  rcases le_or_gt k j with hkj | hkj
  · exact Or.inl (h.mono.monotone (Fin.castSucc_le_castSucc_iff.mpr hkj))
  · exact Or.inr (h.mono.monotone (Fin.succ_le_castSucc_iff.mpr hkj))

/-- From one age to the next the units failed and running there leave, and `e_j` come. -/
theorem risk_step (h : Ages D x) (j : Fin m) : r D x j.succ = r D x j.castSucc - d D x j - q D x j + e D x j := by
  classical
  unfold r d q e
  rw [← sum_sub_distrib, ← sum_sub_distrib, ← sum_add_distrib]
  refine sum_congr rfl fun i _ => ?_
  have h1 := h.gap i j
  have h2 := h.entered i
  have h3 : x j.castSucc < x j.succ := h.mono (Fin.castSucc_lt_succ)
  cases hf : (D i).failed <;> simp only [true_and, false_and, ite_false, reduceCtorEq] <;>
  · by_cases a1 : x j.castSucc = ((D i).age : EReal)
    · have a2 : (D i).entry < x j.castSucc := a1 ▸ h2
      have a3 : ¬x j.succ ≤ ((D i).age : EReal) := not_le.mpr (a1 ▸ h3)
      simp [a1.symm ▸ a2, a1, a3, not_le.mpr h2]
    · by_cases a2 : x j.succ ≤ ((D i).age : EReal)
      · have a3 : x j.castSucc ≤ ((D i).age : EReal) := h3.le.trans a2
        by_cases a4 : (D i).entry < x j.castSucc
        · simp [a1, a2, a3, a4, a4.trans h3, not_le.mpr a4]
        · by_cases a5 : (D i).entry < x j.succ <;> simp [a1, a2, a3, a4, a5, not_lt.mp a4]
      · have a3 : ((D i).age : EReal) < x j.castSucc :=
          lt_of_le_of_ne (h1.resolve_right a2) (Ne.symm a1)
        have a4 := h2.trans a3
        simp [a1, a2, not_le.mpr a3, not_le.mpr a4]

/-- Behind the last age nobody is at risk. -/
theorem risk_last (h : Ages D x) : r D x (Fin.last m) = 0 := by
  classical
  unfold r
  refine sum_eq_zero fun i _ => ?_
  rw [h.last]
  simp

/-- The units that left before an age. -/
private lemma left_before (h : Ages D x) (j : Fin m) :
    ∑ i ∈ univ.filter (· < j), (d D x i + q D x i) = ∑ i, open Classical in if ((D i).age : EReal) < x j.castSucc then ((D i).n : ℤ) else 0 := by
  classical
  unfold d q
  simp only [← sum_add_distrib]
  rw [sum_comm]
  refine sum_congr rfl fun i _ => ?_
  obtain ⟨k, hk⟩ := h.has i
  have inj : ∀ l : Fin m, x l.castSucc = ((D i).age : EReal) ↔ l = k := fun l => by
    rw [← hk, h.mono.injective.eq_iff]; exact Fin.castSucc_inj
  have hlt : ((D i).age : EReal) < x j.castSucc ↔ k < j := by rw [← hk, h.mono.lt_iff_lt]; exact Fin.castSucc_lt_castSucc_iff
  simp only [inj, hlt]
  have one : ∀ l : Fin m, ((if (D i).failed = true ∧ l = k then ((D i).n : ℤ) else 0) + if (D i).failed = false ∧ l = k then ((D i).n : ℤ) else 0)
      = if l = k then ((D i).n : ℤ) else 0 := fun l => by
    cases (D i).failed <;> by_cases hl : l = k <;> simp [hl]
  simp only [one, sum_ite_eq', mem_filter, mem_univ, true_and]

/-- **Theorem 3 (a)** of rows.rst. `to_xrd` gives the units at risk from after their entry up to and with their last age. -/
theorem risk_to_xrd (h : Ages D x) (j : Fin m) : toR D x j = r D x j.castSucc := by
  classical
  have e1 : ∀ g : Fin m → ℤ, ∑ i ∈ univ.filter (· ≤ j), g i = ∑ i ∈ univ.filter (· < j), g i + g j := fun g => by
    have : univ.filter (· ≤ j) = insert j (univ.filter (· < j)) := by ext i; simp [le_iff_eq_or_lt]
    rw [this, sum_insert (by simp), add_comm]
  have e2 := left_before h j
  rw [sum_add_distrib] at e2
  have e3 : toR D x j = (∑ i, if (D i).entry < x j.castSucc then ((D i).n : ℤ) else 0)
      - ∑ i, if ((D i).age : EReal) < x j.castSucc then ((D i).n : ℤ) else 0 := by
    unfold toR; rw [e1, e1]; linarith
  rw [e3, ← sum_sub_distrib]
  unfold r
  refine sum_congr rfl fun i _ => ?_
  by_cases a1 : ((D i).age : EReal) < x j.castSucc
  · simp [a1, (h.entered i).trans a1, not_le.mpr a1]
  · simp [a1, not_lt.mp a1]

/-- The next number at risk in the table is `r` at the next place. -/
lemma next_eq (h : Ages D x) (j : Fin m) : next (toR D x) j = r D x j.succ := by
  unfold next
  split_ifs with hj
  · rw [risk_to_xrd h]; rfl
  · have : j.succ = Fin.last m := Fin.ext (by simp; omega)
    rw [this, risk_last h]

lemma step_table (h : Ages D x) (j : Fin m) : next (toR D x) j - toR D x j + d D x j = e D x j - q D x j := by
  rw [next_eq h, risk_to_xrd h, risk_step h]; ring

/-- Nobody enters from the last age on. -/
lemma none_after_last (h : Ages D x) {j : Fin m} (hj : ¬j.val + 1 < m) : e D x j = 0 := by
  classical
  unfold e
  refine sum_eq_zero fun i _ => ?_
  have hs : j.succ = Fin.last m := Fin.ext (by simp; omega)
  have h1 : ((D i).age : EReal) ≤ x j.castSucc := (h.gap i j).resolve_right (by rw [hs, h.last]; simp)
  simp [not_le.mpr ((h.entered i).trans_le h1)]

lemma d_nonneg (j : Fin m) : 0 ≤ d D x j := by classical exact sum_nonneg fun i _ => by split_ifs <;> positivity
lemma q_nonneg (j : Fin m) : 0 ≤ q D x j := by classical exact sum_nonneg fun i _ => by split_ifs <;> positivity
lemma e_nonneg (j : Fin m) : 0 ≤ e D x j := by classical exact sum_nonneg fun i _ => by split_ifs <;> positivity

/-- **Theorem 3 (b)**, first half. `from_xrd` refuses the table exactly if at some age more came than were running. -/
theorem risk_refused_iff (h : Ages D x) : Refused (toR D x) (d D x) ↔ ∃ j, q D x j < e D x j := by
  constructor
  · rintro ⟨j, -, hj⟩
    exact ⟨j, by rw [step_table h] at hj; linarith⟩
  · rintro ⟨j, hj⟩
    refine ⟨j, ?_, by rw [step_table h]; linarith⟩
    by_contra hc
    rw [none_after_last h hc] at hj
    exact absurd hj (not_lt.mpr (q_nonneg j))

/-- **Theorem 3 (b)**, second half. Otherwise it gives `d_j` units failed at `x_j` (the table has them) and `q_j - e_j` running there. -/
theorem risk_given_back (h : Ages D x) (hr : ¬Refused (toR D x) (d D x)) (j : Fin m) :
    fromRunning (toR D x) (d D x) j = q D x j - e D x j ∧ 0 ≤ q D x j - e D x j := by
  have hj : e D x j ≤ q D x j := by
    by_contra! hc; exact hr ((risk_refused_iff h).mpr ⟨j, hc⟩)
  have s := step_table h j
  refine ⟨?_, by linarith⟩
  unfold fromRunning
  rw [abs_of_nonpos (by linarith [d_nonneg (D := D) (x := x) j])]
  linarith

/-- **Theorem 3 (c)**. It gives back the counts at each age, failed and running, exactly if every unit entered before the first age. -/
theorem risk_counts_back_iff (h : Ages D x) (hn : ∀ i, 0 < (D i).n) :
    (¬Refused (toR D x) (d D x) ∧ ∀ j, fromRunning (toR D x) (d D x) j = q D x j) ↔ ∀ i, (D i).entry < x 0 := by
  classical
  -- `e = 0` everywhere, or not
  have key : (∀ j, e D x j = 0) ↔ ∀ i, (D i).entry < x 0 := by
    constructor
    · intro h0 i
      by_contra! hc
      -- the last age that is at the entry or before it
      have hm : 0 < m := by
        obtain ⟨k, -⟩ := h.has i; exact k.pos
      let S := univ.filter fun j : Fin m => x j.castSucc ≤ (D i).entry
      have hS : S.Nonempty := ⟨⟨0, hm⟩, by simpa [S] using hc⟩
      set j := S.max' hS with ej
      have hj : x j.castSucc ≤ (D i).entry := (mem_filter.mp (S.max'_mem hS)).2
      have hj' : (D i).entry < x j.succ := by
        by_contra! hc'
        by_cases hl : j.val + 1 < m
        · have e1 : j.succ = (⟨j.val + 1, hl⟩ : Fin m).castSucc := rfl
          have := S.le_max' ⟨j.val + 1, hl⟩ (by simpa [S, ← e1] using hc')
          rw [← ej, Fin.le_def] at this; simp at this
        · have hs : j.succ = Fin.last m := Fin.ext (by simp; omega)
          rw [hs, h.last, top_le_iff] at hc'
          have := h.entered i
          rw [hc'] at this; exact absurd this not_top_lt
      have := (sum_eq_zero_iff_of_nonneg fun k _ => by split_ifs <;> positivity).mp (h0 j) i (mem_univ i)
      rw [ite_eq_left ⟨hj, hj'⟩] at this
      exact absurd (Int.natCast_eq_zero.mp this) (hn i).ne'
    · intro h0 j
      unfold e
      refine sum_eq_zero fun i _ => ?_
      have : (D i).entry < x j.castSucc := (h0 i).trans_le (h.mono.monotone (Fin.zero_le _))
      simp [not_le.mpr this]
  rw [← key]
  constructor
  · rintro ⟨hr, hq⟩ j
    have := (risk_given_back h hr j).1
    rw [hq j] at this; linarith
  · intro h0
    have hr : ¬Refused (toR D x) (d D x) := fun hc => by
      obtain ⟨j, hj⟩ := (risk_refused_iff h).mp hc
      rw [h0 j] at hj; exact absurd hj (not_lt.mpr (q_nonneg j))
    exact ⟨hr, fun j => by rw [(risk_given_back h hr j).1, h0 j, sub_zero]⟩

open Classical in
/-- How many units of the data are `u` but for their count: failed or running, at an age, entered at an age. -/
noncomputable def howMany (D : ι → Unit') (entry : EReal) (age : ℝ) (failed : Bool) : ℤ :=
  ∑ i, if (D i).entry = entry ∧ (D i).age = age ∧ (D i).failed = failed then ((D i).n : ℤ) else 0

/-- **Theorem 3 (c)**, the rows themselves. The units that `from_xrd` gives entered at no known age: `δ_j` failed at `x_j` and the
running ones of `fromRunning`. They are the units of the data exactly if none of these entered late. -/
theorem risk_rows_back_iff (h : Ages D x) (hn : ∀ i, 0 < (D i).n) :
    (¬Refused (toR D x) (d D x) ∧ ∀ (j : Fin m) (a : ℝ), x j.castSucc = (a : EReal) →
      howMany D ⊥ a true = d D x j ∧ howMany D ⊥ a false = fromRunning (toR D x) (d D x) j ∧
      ∀ en ≠ ⊥, ∀ b, howMany D en a b = 0) ↔ ∀ i, (D i).entry = ⊥ := by
  classical
  constructor
  · rintro ⟨-, hall⟩ i
    by_contra hc
    obtain ⟨j, hj⟩ := h.has i
    have := (hall j _ hj).2.2 _ hc (D i).failed
    have := (sum_eq_zero_iff_of_nonneg fun k _ => by split_ifs <;> positivity).mp this i (mem_univ i)
    simp only [and_self, ite_true] at this
    exact absurd (Int.natCast_eq_zero.mp this) (hn i).ne'
  · intro h0
    have hb : ∀ i, (D i).entry < x 0 := fun i => by
      rw [h0 i, bot_lt_iff_ne_bot]
      obtain ⟨j, hj⟩ := h.has i
      have hm : 0 < m := j.pos
      obtain ⟨k, hk, -⟩ := h.used ⟨0, hm⟩
      have : x 0 = ((D k).age : EReal) := hk
      rw [this]; exact EReal.coe_ne_bot _
    obtain ⟨hr, hq⟩ := (risk_counts_back_iff h hn).mpr hb
    refine ⟨hr, fun j a ha => ⟨?_, ?_, fun en hen b => sum_eq_zero fun i _ => ?_⟩⟩
    · unfold howMany d
      refine sum_congr rfl fun i _ => ?_
      simp only [h0 i, true_and, ha, EReal.coe_eq_coe_iff]
      congr 1; rw [eq_iff_iff, and_comm, eq_comm (a := a)]
    · rw [hq j]
      unfold howMany q
      refine sum_congr rfl fun i _ => ?_
      simp only [h0 i, true_and, ha, EReal.coe_eq_coe_iff]
      congr 1; rw [eq_iff_iff, and_comm, eq_comm (a := a)]
    · simp [h0 i, hen.symm]

/-- The numbers at risk of the rows that `from_xrd` gives: none entered late, so those that failed or ran at `x_j` or later. -/
noncomputable def newR (D : ι → Unit') (x : Fin (m + 1) → EReal) (j : Fin m) : ℤ :=
  ∑ i ∈ univ.filter (j ≤ ·), (d D x i + fromRunning (toR D x) (d D x) i)

/-- **Theorem 3 (d)**. Where it does not refuse, the rows it gives have the same number at risk at every age, and the same failures. So
every function of the `(x_j, r_j, d_j)` with `d_j > 0`, as the Kaplan-Meier and the Nelson-Aalen estimate and their variances, is the same. -/
theorem risk_same_table (h : Ages D x) (hr : ¬Refused (toR D x) (d D x)) (j : Fin m) : newR D x j = toR D x j := by
  classical
  have step : ∀ i, d D x i + fromRunning (toR D x) (d D x) i = r D x i.castSucc - r D x i.succ := fun i => by
    rw [(risk_given_back h hr i).1, risk_step h]; ring
  have tele : ∀ k : ℕ, ∀ hk : k ≤ m, ∑ i ∈ univ.filter (fun i : Fin m => k ≤ i.val), (r D x i.castSucc - r D x i.succ)
      = r D x ⟨k, by omega⟩ := by
    intro k hk
    induction hk' : m - k generalizing k with
    | zero =>
      obtain rfl : k = m := by omega
      rw [filter_false_of_mem (fun i _ => by have := i.isLt; omega), sum_empty]
      exact (risk_last h).symm
    | succ l ih =>
      have hkm : k < m := by omega
      have : univ.filter (fun i : Fin m => k ≤ i.val) = insert ⟨k, hkm⟩ (univ.filter fun i : Fin m => k + 1 ≤ i.val) := by
        ext i; simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.ext_iff]; omega
      rw [this, sum_insert (by simp), ih (k + 1) (by omega) (by omega)]
      have e1 : r D x (⟨k, hkm⟩ : Fin m).succ = r D x ⟨k + 1, by omega⟩ := rfl
      have e2 : r D x (⟨k, hkm⟩ : Fin m).castSucc = r D x ⟨k, by omega⟩ := rfl
      rw [e1, e2]; ring
  unfold newR
  rw [risk_to_xrd h, sum_congr rfl fun i _ => step i]
  exact tele j.val j.isLt.le

/-- The ages that the new rows do not have are those at which nobody failed, and as many came as were running: the estimates do not use
them. -/
theorem risk_ages_gone (h : Ages D x) (hr : ¬Refused (toR D x) (d D x)) (j : Fin m) :
    (d D x j = 0 ∧ fromRunning (toR D x) (d D x) j = 0) ↔ d D x j = 0 ∧ q D x j = e D x j := by
  rw [(risk_given_back h hr j).1, sub_eq_zero]
end

end Surpyval.RowsAtRisk

#print axioms Surpyval.RowsAtRisk.risk_step
#print axioms Surpyval.RowsAtRisk.risk_to_xrd
#print axioms Surpyval.RowsAtRisk.risk_refused_iff
#print axioms Surpyval.RowsAtRisk.risk_given_back
#print axioms Surpyval.RowsAtRisk.risk_counts_back_iff
#print axioms Surpyval.RowsAtRisk.risk_rows_back_iff
#print axioms Surpyval.RowsAtRisk.risk_same_table
#print axioms Surpyval.RowsAtRisk.risk_ages_gone
