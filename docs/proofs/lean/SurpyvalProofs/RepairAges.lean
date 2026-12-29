import Mathlib

/-!
# Imperfect repair: the ages of an item (`docs/proofs/repair.rst`)

An item is watched from new. Its gaps come in order; each ends in a failure, but for the last, which may end with the item still
running. A row (a gap) starts at the age that the repairs before it left the item at. `kijimaI`, `kijimaII` and `ara` are those
ages as the page (and SurPyval's `GeneralizedRenewal` and `ARA`) has them, as functions of `q` and of the gaps before the row,
**the latest first**. For ARA `q = 1 - ρ`.

`age` is one rule that gives all three (`kijimaI_eq`, `kijimaII_eq`, `ara_eq`), and **Lemma 1** of the page is said of each.
-/

open Finset

namespace Surpyval.RepairAges

/-- Kijima I: `q` times the time of the last failure. -/
def kijimaI (q : ℝ) (h : List ℝ) : ℝ := q * h.sum

/-- Kijima II: `q` times the age at the end of the row before. -/
def kijimaII (q : ℝ) : List ℝ → ℝ
  | [] => 0
  | x :: h => q * (kijimaII q h + x)

/-- How many failures a memory (`none`: all of them) reaches back to, of `n`. -/
def reach (m : Option ℕ) (n : ℕ) : ℕ := m.elim n fun k => min k n

/-- ARA with the memory `m`: `T_p - (1 - q) ∑_{j < d} q ^ j T_{p - j}`, with `T_{p - j}` the time of the failure `j` before the last. -/
def ara (m : Option ℕ) (q : ℝ) (h : List ℝ) : ℝ :=
  h.sum - (1 - q) * ∑ j ∈ range (reach m h.length), q ^ j * (h.drop j).sum

/-- The one rule behind the three: `d` steps back `q` times what the row before ended at, and beyond them the time itself. -/
def age (q : ℝ) : ℕ → List ℝ → ℝ
  | 0, h => h.sum
  | _ + 1, [] => 0
  | d + 1, x :: h => q * (age q d h + x)

lemma age_nil (q : ℝ) (d : ℕ) : age q d [] = 0 := by cases d <;> simp [age]

lemma kijimaI_eq (q : ℝ) (h : List ℝ) : kijimaI q h = age q (min 1 h.length) h := by
  cases h with
  | nil => simp [kijimaI, age]
  | cons x h => simp [kijimaI, age, add_comm]

lemma kijimaII_eq (q : ℝ) (h : List ℝ) : kijimaII q h = age q h.length h := by
  induction h with
  | nil => simp [kijimaII, age]
  | cons x h ih => simp [kijimaII, age, ih]

lemma age_eq_sum (q : ℝ) (d : ℕ) (h : List ℝ) :
    age q d h = h.sum - (1 - q) * ∑ j ∈ range d, q ^ j * (h.drop j).sum := by
  induction d generalizing h with
  | zero => simp [age]
  | succ d ih =>
    cases h with
    | nil => simp [age]
    | cons x h =>
      have e : ∑ j ∈ range (d + 1), q ^ j * ((x :: h).drop j).sum =
          (x + h.sum) + q * ∑ j ∈ range d, q ^ j * (h.drop j).sum := by
        rw [sum_range_succ', mul_sum, add_comm]
        congr 1
        · simp
        · exact sum_congr rfl fun j _ => by rw [List.drop_succ_cons]; ring
      rw [age, ih, e, List.sum_cons]
      ring

lemma ara_eq (m : Option ℕ) (q : ℝ) (h : List ℝ) : ara m q h = age q (reach m h.length) h := (age_eq_sum _ _ _).symm

/-- The age at the start of a row, as a function of `q`: a polynomial with no constant and no negative coefficient, of the degree
`d` with the last coefficient `a`; 0 throughout if `d = 0`. -/
structure AgeAt (v : ℝ → ℝ) (d : ℕ) (a : ℝ) : Prop where
  poly : ∃ c : ℕ → ℝ, (∀ j, 0 ≤ c j) ∧ c d = a ∧ ∀ q, v q = ∑ j ∈ Icc 1 d, c j * q ^ j
  lead : 0 < a

/-- An item's gaps before a row, the latest first: none below 0, and the item's first gap (the last of the list) above 0. -/
def Before (h : List ℝ) : Prop := (∀ x ∈ h, 0 ≤ x) ∧ ∀ x ∈ h.getLast?, 0 < x

lemma Before.tail {x : ℝ} {h : List ℝ} (H : Before (x :: h)) : Before h := by
  refine ⟨fun y hy => H.1 y (List.mem_cons_of_mem _ hy), fun y hy => H.2 y ?_⟩
  cases h with
  | nil => simp at hy
  | cons w h => simpa using hy

lemma Before.sum_pos {h : List ℝ} (H : Before h) (hne : h ≠ []) : 0 < h.sum := by
  induction h with
  | nil => exact absurd rfl hne
  | cons x h ih =>
    rw [List.sum_cons]
    rcases eq_or_ne h [] with rfl | h'
    · have := H.2 x (by simp)
      simpa using this
    · linarith [ih H.tail h', H.1 x List.mem_cons_self]

/-- What `age` is as a polynomial, with the constant that it has while the memory reaches no further. -/
lemma age_poly {d : ℕ} {h : List ℝ} (H : Before h) (hd : d ≤ h.length) (hne : h ≠ []) :
    ∃ c : ℕ → ℝ, (∀ j, 0 ≤ c j) ∧ 0 < c d ∧ (0 < d → c 0 = 0) ∧ ∀ q, age q d h = ∑ j ∈ range (d + 1), c j * q ^ j := by
  induction d generalizing h with
  | zero =>
    exact ⟨fun _ => h.sum, fun _ => (H.sum_pos hne).le, H.sum_pos hne, fun h0 => absurd h0 (lt_irrefl 0), fun q => by simp [age]⟩
  | succ d ih =>
    cases h with
    | nil => exact absurd rfl hne
    | cons x h =>
      have hx : 0 ≤ x := H.1 x List.mem_cons_self
      rcases eq_or_ne h [] with rfl | h'
      · obtain rfl : d = 0 := by simpa using hd
        refine ⟨fun j => if j = 1 then x else 0, fun j => ?_, ?_, fun _ => by simp, fun q => ?_⟩
        · dsimp only; split_ifs <;> simp [hx]
        · simpa using H.2 x (by simp)
        · simp [age, mul_comm]
      · obtain ⟨c, c0, cd, -, e⟩ := ih H.tail (by simpa using hd) h'
        refine ⟨fun j => if j = 0 then 0 else if j = 1 then c 0 + x else c (j - 1), fun j => ?_, ?_, fun _ => by simp, fun q => ?_⟩
        · dsimp only
          split_ifs
          · exact le_rfl
          · exact add_nonneg (c0 0) hx
          · exact c0 _
        · rcases Nat.eq_zero_or_pos d with rfl | hd'
          · simpa using add_pos_of_pos_of_nonneg cd hx
          · simpa [hd'.ne'] using cd
        · rw [age, e, sum_range_succ' _ (d + 1), sum_range_succ' _ d, sum_range_succ' _ d]
          have : ∀ j, (if j + 1 + 1 = 0 then 0 else if j + 1 + 1 = 1 then c 0 + x else c (j + 1 + 1 - 1)) * q ^ (j + 1 + 1) =
              q * (c (j + 1) * q ^ (j + 1)) := fun j => by simp; ring
          simp only [this, ← mul_sum]
          simp
          ring

lemma age_at {d : ℕ} {h : List ℝ} (H : Before h) (hd : d ≤ h.length) (h0 : 0 < d) :
    ∃ a, AgeAt (fun q => age q d h) d a := by
  have hne : h ≠ [] := fun e => by subst e; simp at hd; omega
  obtain ⟨c, c0, cd, c1, e⟩ := age_poly H hd hne
  refine ⟨c d, ⟨c, c0, rfl, fun q => ?_⟩, cd⟩
  show age q d h = _
  rw [e, range_eq_Ico, sum_eq_sum_Ico_succ_bot (by omega), c1 h0, zero_mul, zero_add]
  rfl

/-- **Lemma 1** of repair.rst, Kijima I: the age is `q` times a number above 0, for a row that is not the item's first. -/
theorem repair_age_kijimaI {h : List ℝ} (H : Before h) (hne : h ≠ []) : ∃ a, AgeAt (fun q => kijimaI q h) 1 a := by
  have h1 : min 1 h.length = 1 := min_eq_left (List.length_pos_iff.2 hne)
  simp only [kijimaI_eq, h1]
  exact age_at H (List.length_pos_iff.2 hne) one_pos

/-- **Lemma 1** of repair.rst, Kijima II: the degree is the number of failures before the row. -/
theorem repair_age_kijimaII {h : List ℝ} (H : Before h) (hne : h ≠ []) : ∃ a, AgeAt (fun q => kijimaII q h) h.length a := by
  simp only [kijimaII_eq]
  exact age_at H le_rfl (List.length_pos_iff.2 hne)

/-- **Lemma 1** of repair.rst, ARA with any memory of 1 or more: the degree is the lesser of the memory and the failures before. -/
theorem repair_age_ara {m : Option ℕ} (hm : m ≠ some 0) {h : List ℝ} (H : Before h) (hne : h ≠ []) :
    ∃ a, AgeAt (fun q => ara m q h) (reach m h.length) a := by
  have hl := List.length_pos_iff.2 hne
  simp only [ara_eq]
  refine age_at H ?_ ?_
  · cases m <;> simp [reach]
  · cases m with
    | none => simpa [reach] using hl
    | some k => exact lt_min (Nat.pos_of_ne_zero fun e => hm (by rw [e])) hl

/-- **Lemma 1** of repair.rst: an item's first row starts at the age 0. -/
theorem repair_age_first (m : Option ℕ) (q : ℝ) : kijimaI q [] = 0 ∧ kijimaII q [] = 0 ∧ ara m q [] = 0 := by
  simp [kijimaI, kijimaII, ara]

namespace AgeAt

variable {v : ℝ → ℝ} {d : ℕ} {a : ℝ}

lemma continuous (h : AgeAt v d a) : Continuous v := by
  obtain ⟨⟨c, -, -, e⟩, -⟩ := h
  rw [funext e]; fun_prop

lemma at_zero (h : AgeAt v d a) : v 0 = 0 := by
  obtain ⟨⟨c, -, -, e⟩, -⟩ := h
  rw [e]
  exact sum_eq_zero fun j hj => by rw [zero_pow (by have := (mem_Icc.1 hj).1; omega), mul_zero]

lemma nonneg (h : AgeAt v d a) {q : ℝ} (hq : 0 ≤ q) : 0 ≤ v q := by
  obtain ⟨⟨c, c0, -, e⟩, -⟩ := h
  rw [e]; exact sum_nonneg fun j _ => mul_nonneg (c0 j) (pow_nonneg hq j)

/-- **Lemma 1** of repair.rst: the last power is a floor of the age. -/
lemma lead_le (h : AgeAt v d a) (hd : 0 < d) {q : ℝ} (hq : 0 ≤ q) : a * q ^ d ≤ v q := by
  obtain ⟨⟨c, c0, rfl, e⟩, -⟩ := h
  rw [e]
  exact single_le_sum (f := fun j => c j * q ^ j) (fun j _ => mul_nonneg (c0 j) (pow_nonneg hq j)) (mem_Icc.2 ⟨hd, le_rfl⟩)

lemma pos (h : AgeAt v d a) (hd : 0 < d) {q : ℝ} (hq : 0 < q) : 0 < v q :=
  lt_of_lt_of_le (mul_pos h.lead (pow_pos hq d)) (h.lead_le hd hq.le)

/-- **Lemma 1** of repair.rst: the age rises strictly with `q`. -/
lemma strictMonoOn (h : AgeAt v d a) (hd : 0 < d) : StrictMonoOn v (Set.Ici 0) := by
  obtain ⟨⟨c, c0, rfl, e⟩, ha⟩ := h
  intro q hq q' _ hlt
  rw [e, e]
  exact sum_lt_sum (fun j _ => mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hq hlt.le j) (c0 j))
    ⟨d, mem_Icc.2 ⟨hd, le_rfl⟩, mul_lt_mul_of_pos_left (pow_lt_pow_left₀ hlt hq hd.ne') ha⟩

lemma monotoneOn (h : AgeAt v d a) : MonotoneOn v (Set.Ici 0) := by
  obtain ⟨⟨c, c0, -, e⟩, -⟩ := h
  intro q hq q' _ hle
  rw [e, e]
  exact sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (pow_le_pow_left₀ hq hle j) (c0 j)

/-- **Lemma 1** of repair.rst: the first two slopes of the age are not below 0 for `q ≥ 0`. -/
theorem repair_age_slopes (h : AgeAt v d a) : ∃ v' v'' : ℝ → ℝ, (∀ q, HasDerivAt v (v' q) q) ∧ (∀ q, HasDerivAt v' (v'' q) q) ∧
    ∀ q, 0 ≤ q → 0 ≤ v' q ∧ 0 ≤ v'' q := by
  obtain ⟨⟨c, c0, -, e⟩, -⟩ := h
  refine ⟨fun q => ∑ j ∈ Icc 1 d, c j * (j * q ^ (j - 1)), fun q => ∑ j ∈ Icc 1 d, c j * (j * ((j - 1 : ℕ) * q ^ (j - 1 - 1))),
    fun q => ?_, fun q => ?_, fun q hq => ⟨?_, ?_⟩⟩
  · rw [funext e]
    exact HasDerivAt.fun_sum fun j _ => (hasDerivAt_pow j q).const_mul (c j)
  · exact HasDerivAt.fun_sum fun j _ => ((hasDerivAt_pow (j - 1) q).const_mul (j : ℝ)).const_mul (c j)
  · exact sum_nonneg fun j _ => mul_nonneg (c0 j) (by positivity)
  · exact sum_nonneg fun j _ => mul_nonneg (c0 j) (by positivity)

end AgeAt

#print axioms repair_age_kijimaI
#print axioms repair_age_kijimaII
#print axioms repair_age_ara
#print axioms repair_age_first
#print axioms AgeAt.repair_age_slopes

end Surpyval.RepairAges
