import SurpyvalProofs.ProductShape

/-!
# Numbers with their price

The model of `docs/proofs/direct_method_its_cost.rst`: numbers are real and held without error, and an operation costs one. `Paid α` is a result with what it cost: the number of operations, and the
number of looks at all the rows. A program here is written with the operations below, each of which charges 1, and with `>>=`, which adds the prices up. **To read a program is to see that every
number in it is one that was given, a fixed one, or came out of one of these.** Lean checks what the program gives and what the prices add up to.

Reading a number that was given or kept costs nothing extra: each operation has at most two numbers to read.
-/

open Real Set Finset

namespace Surpyval.DirectCost

/-- A result, how many operations it took, and how many looks. -/
structure Paid (α : Type*) where
  val : α
  ops : ℕ
  looks : ℕ

namespace Paid

instance : Monad Paid where
  pure a := ⟨a, 0, 0⟩
  bind p f := ⟨(f p.val).val, p.ops + (f p.val).ops, p.looks + (f p.val).looks⟩

variable {α β : Type}

@[simp] lemma pure_val (a : α) : (pure a : Paid α).val = a := rfl
@[simp] lemma pure_ops (a : α) : (pure a : Paid α).ops = 0 := rfl
@[simp] lemma pure_looks (a : α) : (pure a : Paid α).looks = 0 := rfl
@[simp] lemma bind_val (p : Paid α) (f : α → Paid β) : (p >>= f).val = (f p.val).val := rfl
@[simp] lemma bind_ops (p : Paid α) (f : α → Paid β) : (p >>= f).ops = p.ops + (f p.val).ops := rfl
@[simp] lemma bind_looks (p : Paid α) (f : α → Paid β) : (p >>= f).looks = p.looks + (f p.val).looks := rfl

end Paid

/-! ## The operations -/

/-- One operation with the result `a`. Used only in the definitions that follow. -/
def one {α : Type} (a : α) : Paid α := ⟨a, 1, 0⟩

@[simp] lemma one_val {α : Type} (a : α) : (one a).val = a := rfl
@[simp] lemma one_ops {α : Type} (a : α) : (one a).ops = 1 := rfl
@[simp] lemma one_looks {α : Type} (a : α) : (one a).looks = 0 := rfl

noncomputable def plus (a b : ℝ) : Paid ℝ := one (a + b)
noncomputable def minus (a b : ℝ) : Paid ℝ := one (a - b)
noncomputable def times (a b : ℝ) : Paid ℝ := one (a * b)
noncomputable def divide (a b : ℝ) : Paid ℝ := one (a / b)
noncomputable def expOf (a : ℝ) : Paid ℝ := one (exp a)
noncomputable def logOf (a : ℝ) : Paid ℝ := one (log a)
noncomputable def rootOf (a : ℝ) : Paid ℝ := one (√a)
/-- the comparison `a ≤ b` -/
noncomputable def atMost (a b : ℝ) : Paid Bool := one (decide (a ≤ b))
/-- one of two numbers, by a yes or no (such as whether a row is a failure) -/
def choose (q : Bool) (a b : ℝ) : Paid ℝ := one (if q then a else b)
/-- the next whole number from `a` on -/
noncomputable def roundUp (a : ℝ) : Paid ℕ := one ⌈a⌉₊
/-- whole numbers: the middle of two, rounded down, and whether there is one between -/
def middle (a b : ℕ) : Paid ℕ := one ((a + b) / 2)
def apart (a b : ℕ) : Paid Bool := one (decide (a + 1 < b))

/-- The larger of two numbers: a comparison and a choice. -/
noncomputable def larger (a b : ℝ) : Paid ℝ := do choose (← atMost a b) b a

/-- One pass over the rows, if it is counted as a look. -/
def asLook {α : Type} (p : Paid α) : Paid α := ⟨p.val, p.ops, p.looks + 1⟩

@[simp] lemma asLook_val {α : Type} (p : Paid α) : (asLook p).val = p.val := rfl
@[simp] lemma asLook_ops {α : Type} (p : Paid α) : (asLook p).ops = p.ops := rfl
@[simp] lemma asLook_looks {α : Type} (p : Paid α) : (asLook p).looks = p.looks + 1 := rfl

@[simp] lemma larger_val (a b : ℝ) : (larger a b).val = max a b := by
  by_cases h : a ≤ b
  · simp [larger, atMost, choose, h]
  · simp [larger, atMost, choose, h, le_of_not_ge h]

/-! ## Passes over the rows -/

/-- The sum of a number of each row. -/
noncomputable def addUp : (m : ℕ) → (Fin m → Paid ℝ) → Paid ℝ
  | 0, _ => pure 0
  | m + 1, f => do plus (← addUp m fun i => f i.castSucc) (← f (Fin.last m))

/-- The largest of 0 and a number of each row. -/
noncomputable def largest : (m : ℕ) → (Fin m → ℝ) → Paid ℝ
  | 0, _ => pure 0
  | m + 1, f => do larger (← largest m fun i => f i.castSucc) (f (Fin.last m))

/-- A number for each row (or a few), worked out and kept. -/
def keep {α : Type} {m : ℕ} (f : Fin m → Paid α) : Paid (Fin m → α) := ⟨fun i => (f i).val, ∑ i, (f i).ops, ∑ i, (f i).looks⟩

lemma addUp_val : ∀ (m : ℕ) (f : Fin m → Paid ℝ), (addUp m f).val = ∑ i, (f i).val
  | 0, f => by simp [addUp]
  | m + 1, f => by rw [Fin.sum_univ_castSucc, ← addUp_val m]; rfl

lemma addUp_ops : ∀ (m : ℕ) (f : Fin m → Paid ℝ), (addUp m f).ops = ∑ i, (f i).ops + m
  | 0, f => by simp [addUp]
  | m + 1, f => by
    rw [Fin.sum_univ_castSucc]
    have : (addUp (m + 1) f).ops = (addUp m fun i => f i.castSucc).ops + ((f (Fin.last m)).ops + 1) := rfl
    rw [this, addUp_ops m]; ring

lemma addUp_looks : ∀ (m : ℕ) (f : Fin m → Paid ℝ), (addUp m f).looks = ∑ i, (f i).looks
  | 0, f => by simp [addUp]
  | m + 1, f => by
    rw [Fin.sum_univ_castSucc, ← addUp_looks m]; rfl

lemma largest_ops : ∀ (m : ℕ) (f : Fin m → ℝ), (largest m f).ops = 2 * m
  | 0, _ => rfl
  | m + 1, f => by
    have : (largest (m + 1) f).ops = (largest m fun i => f i.castSucc).ops + 2 := rfl
    rw [this, largest_ops m]; ring

lemma largest_looks : ∀ (m : ℕ) (f : Fin m → ℝ), (largest m f).looks = 0
  | 0, _ => rfl
  | m + 1, f => by
    have : (largest (m + 1) f).looks = (largest m fun i => f i.castSucc).looks := rfl
    rw [this, largest_looks m]

lemma largest_step (m : ℕ) (f : Fin (m + 1) → ℝ) : (largest (m + 1) f).val = max (largest m fun i => f i.castSucc).val (f (Fin.last m)) := by
  rw [← larger_val]; rfl

/-- What `largest` gives is at least 0 and each number, and is one of these. -/
lemma largest_val : ∀ (m : ℕ) (f : Fin m → ℝ), 0 ≤ (largest m f).val ∧ (∀ i, f i ≤ (largest m f).val) ∧ ((largest m f).val = 0 ∨ ∃ i, f i = (largest m f).val)
  | 0, _ => ⟨le_rfl, fun i => i.elim0, Or.inl rfl⟩
  | m + 1, f => by
    obtain ⟨h0, h1, h2⟩ := largest_val m fun i => f i.castSucc
    rw [largest_step]
    refine ⟨h0.trans (le_max_left _ _), fun i => ?_, ?_⟩
    · induction i using Fin.lastCases with
      | last => exact le_max_right _ _
      | cast i => exact (h1 i).trans (le_max_left _ _)
    · rcases le_total (largest m fun i => f i.castSucc).val (f (Fin.last m)) with h | h
      · exact Or.inr ⟨Fin.last m, (max_eq_right h).symm⟩
      · rw [max_eq_left h]
        exact h2.imp id fun ⟨i, hi⟩ => ⟨i.castSucc, hi⟩

@[simp] lemma keep_val {α : Type} {m : ℕ} (f : Fin m → Paid α) : (keep f).val = fun i => (f i).val := rfl
@[simp] lemma keep_ops {α : Type} {m : ℕ} (f : Fin m → Paid α) : (keep f).ops = ∑ i, (f i).ops := rfl
@[simp] lemma keep_looks {α : Type} {m : ℕ} (f : Fin m → Paid α) : (keep f).looks = ∑ i, (f i).looks := rfl

/-! ## Halving -/

/-- Two whole numbers, the middle one tried, and one of the two replaced by it, until they are neighbours. The lower one is given back. `below` says whether the place of a number is not above the root. -/
def halve (below : ℕ → Paid Bool) (lo hi : ℕ) : Paid ℕ :=
  if _h : lo + 1 < hi then
    let mid := middle lo hi
    let q := below mid.val
    let rest := if q.val then halve below mid.val hi else halve below lo mid.val
    ⟨rest.val, (apart lo hi).ops + mid.ops + q.ops + rest.ops, q.looks + rest.looks⟩
  else ⟨lo, (apart lo hi).ops, 0⟩
termination_by hi - lo
decreasing_by all_goals simp only [middle, one_val]; omega

/-- Halving ends at two neighbours, of which the lower is `below` if the first one was, and the upper is `above` if the last one was. It takes at most `k` tries if they are at most `2 ^ k` apart. -/
lemma halve_spec {below : ℕ → Paid Bool} {above : ℕ → Prop} (hP : ∀ j, (below j).val ≠ true → above j) {c : ℕ} (hops : ∀ j, (below j).ops = c)
    (hlooks : ∀ j, (below j).looks = 1) : ∀ (k lo hi : ℕ), hi - lo ≤ 2 ^ k → lo < hi → ((below lo).val = true) → above hi →
      lo ≤ (halve below lo hi).val ∧ (halve below lo hi).val < hi ∧ (below (halve below lo hi).val).val = true ∧ above ((halve below lo hi).val + 1) ∧
        (halve below lo hi).looks ≤ k ∧ (halve below lo hi).ops = (c + 2) * (halve below lo hi).looks + 1 := by
  intro k
  induction k with
  | zero =>
    intro lo hi h1 h2 h3 h4
    have h : lo + 1 = hi := by simp at h1; omega
    rw [halve, dite_eq_right (by omega)]
    exact ⟨le_rfl, h2, h3, by rw [h]; exact h4, le_rfl, by simp [apart]⟩
  | succ k ih =>
    intro lo hi h1 h2 h3 h4
    by_cases h : lo + 1 < hi
    · rw [pow_succ] at h1
      rw [halve, dite_eq_left h]
      simp only [middle, one_val, apart, one_ops]
      by_cases hq : (below ((lo + hi) / 2)).val = true
      · obtain ⟨a1, a2, a3, a4, a5, a6⟩ := ih ((lo + hi) / 2) hi (by omega) (by omega) hq h4
        simp only [hq, ite_true, hops, hlooks, a6]
        exact ⟨by omega, a2, a3, a4, by omega, by ring⟩
      · obtain ⟨a1, a2, a3, a4, a5, a6⟩ := ih lo ((lo + hi) / 2) (by omega) (by omega) h3 (hP _ hq)
        simp only [hq, ite_false, hops, hlooks, a6, Bool.false_eq_true]
        exact ⟨a1, by omega, a3, a4, by omega, by ring⟩
    · rw [halve, dite_eq_right h]
      exact ⟨le_rfl, h2, h3, by rw [show lo + 1 = hi by omega]; exact h4, Nat.zero_le _, by simp [apart]⟩

end Surpyval.DirectCost
