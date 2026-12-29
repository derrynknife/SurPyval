import Mathlib

/-!
# Spacings in one window

`docs/proofs/direct_moments_and_spacings.rst`, Theorem 6: with one window for all units the log of the product of spacings is the log-likelihood of the
made-up rows, each seen only if it failed in the window. For any distribution function at all; the ages, and the ends of the window, are extended
numbers, so that a window can have no start or no end.
-/

open Real Set

namespace Surpyval.DirectSpacingsWindow

/-- The data: the different ages of the failures in order, the number that failed at each, and the censored units, `true` for one still
running and `false` for one found failed, with the number of each. -/
structure Data where
  k : ℕ
  x : Fin (k + 1) → ℝ
  n : Fin (k + 1) → ℕ
  C : Type
  [fin : Fintype C]
  age : C → ℝ
  runs : C → Bool
  m : C → ℕ
  some_failed : ∀ j, 1 ≤ n j

attribute [instance] Data.fin

/-- What is known of a unit. -/
inductive Known where
  | failedAt (x : ℝ)
  | failedBy (x : ℝ)
  | running (x : ℝ)
  | failedBetween (p q : ℝ)

/-- The likelihood of what is known of a unit that failed in the window from `l` to `r`, for the distribution function `F` and the density `f`: the chance of what is
known and of the window both, over that of the window. -/
noncomputable def Known.lik (F : EReal → ℝ) (f : ℝ → ℝ) (l r : EReal) : Known → ℝ
  | .failedAt x => f x / (F r - F l)
  | .failedBy x => (F x - F l) / (F r - F l)
  | .running x => (F r - F x) / (F r - F l)
  | .failedBetween p q => (F q - F p) / (F r - F l)

variable (d : Data) (F : EReal → ℝ) (f : ℝ → ℝ) (l r : EReal)

/-- The distribution function in the window: every chance is taken over the window's. -/
noncomputable def within (x : ℝ) : ℝ := (F x - F l) / (F r - F l)

/-- The product of spacings in the window: the spacing before the first age, those between neighbours and that after the last; a density for each
further failure at an age; and the chance of each censored unit; all by the law in the window. -/
noncomputable def product : ℝ :=
  within F l r (d.x 0) * (∏ j : Fin d.k, (within F l r (d.x j.succ) - within F l r (d.x j.castSucc))) *
    (1 - within F l r (d.x (Fin.last d.k))) * (∏ j, (f (d.x j) / (F r - F l)) ^ (d.n j - 1)) *
    ∏ c, (if d.runs c then 1 - within F l r (d.age c) else within F l r (d.age c)) ^ d.m c

/-- The made-up rows, with how many there are of each. -/
def rows : Fin (d.k + 1) ⊕ Fin d.k ⊕ Bool ⊕ d.C → Known × ℕ
  | .inl j => (.failedAt (d.x j), d.n j - 1)
  | .inr (.inl j) => (.failedBetween (d.x j.castSucc) (d.x j.succ), 1)
  | .inr (.inr (.inl false)) => (.failedBy (d.x 0), 1)
  | .inr (.inr (.inl true)) => (.running (d.x (Fin.last d.k)), 1)
  | .inr (.inr (.inr c)) => (if d.runs c then .running (d.age c) else .failedBy (d.age c), d.m c)

/-- The product is the likelihood of the rows. -/
theorem spacings_product_window (hw : F l ≠ F r) :
    product d F f l r = ∏ i, ((rows d i).1.lik F f l r) ^ (rows d i).2 := by
  have h : F r - F l ≠ 0 := sub_ne_zero.2 (Ne.symm hw)
  have e1 : ∀ p q, within F l r q - within F l r p = (F q - F p) / (F r - F l) := fun p q => by
    unfold within; field_simp; ring
  have e2 : ∀ p, 1 - within F l r p = (F r - F p) / (F r - F l) := fun p => by
    unfold within; field_simp; ring
  have e3 : ∀ c, (if d.runs c then 1 - within F l r (d.age c) else within F l r (d.age c)) =
      (if d.runs c then Known.running (d.age c) else .failedBy (d.age c)).lik F f l r := fun c => by
    split_ifs
    · exact e2 _
    · rfl
  have e4 : within F l r (d.x 0) = Known.lik F f l r (.failedBy (d.x 0)) := rfl
  rw [product]
  simp only [e3]
  simp only [e1, e2, e4, Fintype.prod_sum_type, rows, Fintype.prod_bool, pow_one]
  simp only [Known.lik]
  ring

/-- **Theorem 6** of direct_moments_and_spacings.rst. The log of the product of spacings in one window is the log-likelihood of the made-up rows, each of them seen only if it
failed in the window; for any distribution function that gives each of the rows, and the window, a chance (or a density) above 0. -/
theorem spacings_window (hw : F l ≠ F r) (h : ∀ i, 0 < (rows d i).2 → 0 < (rows d i).1.lik F f l r) :
    log (product d F f l r) = ∑ i, ((rows d i).2 : ℝ) * log ((rows d i).1.lik F f l r) := by
  rw [spacings_product_window d F f l r hw, log_prod]
  · exact Finset.sum_congr rfl fun i _ => log_pow _ _
  · intro i _
    rcases Nat.eq_zero_or_pos (rows d i).2 with h0 | h0
    · rw [h0, pow_zero]; exact one_ne_zero
    · exact (pow_pos (h i h0) _).ne'

end Surpyval.DirectSpacingsWindow

#print axioms Surpyval.DirectSpacingsWindow.spacings_product_window
#print axioms Surpyval.DirectSpacingsWindow.spacings_window
