import Mathlib

/-!
# Pfaffian chains in the plane (`docs/proofs/repair.rst`, Theorem 19: what is quoted of Khovanskii, and the calculus of degrees)

A *Pfaffian chain* is a list of functions, each of whose slopes is a polynomial in the two coordinates, the function itself and those behind it in
the list. `Khovanskii` is the theorem that the page quotes (A. G. Khovanskii, *Fewnomials*, 1991), for two equations in two unknowns and without its
number: **it is not proven here**. It is a proposition, and what rests on it says so in its hypotheses.
-/

open Finset MvPolynomial

namespace Surpyval.RepairPfaff

/-- The values that a polynomial takes for its variables: the coordinates, and the functions of the list. -/
def val (L : List (ℝ × ℝ → ℝ)) (x : ℝ × ℝ) : Fin 2 ⊕ Fin L.length → ℝ := Sum.elim ![x.1, x.2] fun i => L.get i x

/-- `h` is a polynomial of degree at most `D` in the coordinates and the functions of `L`. -/
def PolyIn (L : List (ℝ × ℝ → ℝ)) (D : ℕ) (h : ℝ × ℝ → ℝ) : Prop :=
  ∃ P : MvPolynomial (Fin 2 ⊕ Fin L.length) ℝ, P.totalDegree ≤ D ∧ ∀ x, h x = eval (val L x) P

/-- The two slopes of `h`. -/
def Slopes (h a b : ℝ × ℝ → ℝ) : Prop :=
  ∀ x, HasFDerivAt h (a x • ContinuousLinearMap.fst ℝ ℝ ℝ + b x • ContinuousLinearMap.snd ℝ ℝ ℝ) x

/-- A Pfaffian chain of degree `α`, the last function first. -/
def Chain (α : ℕ) : List (ℝ × ℝ → ℝ) → Prop
  | [] => True
  | f :: L => (∃ a b, Slopes f a b ∧ PolyIn (f :: L) α a ∧ PolyIn (f :: L) α b) ∧ Chain α L

/-- **Khovanskii's theorem**, as the page quotes and uses it, in the plane: two polynomials of degree at most `β` in a Pfaffian chain of length `ℓ` and degree `α` have
at most `K` common zeros at which their slopes are independent, with a `K` that depends on `ℓ`, `α` and `β` alone. Quoted, not proven. -/
def Khovanskii : Prop :=
  ∀ ℓ α β : ℕ, ∃ K : ℕ, ∀ L : List (ℝ × ℝ → ℝ), L.length = ℓ → Chain α L → ∀ g₁ g₂, PolyIn L β g₁ → PolyIn L β g₂ → ∀ Z : Finset (ℝ × ℝ),
    (∀ z ∈ Z, g₁ z = 0 ∧ g₂ z = 0 ∧ ∃ a₁ b₁ a₂ b₂ : ℝ, HasFDerivAt g₁ (a₁ • ContinuousLinearMap.fst ℝ ℝ ℝ + b₁ • ContinuousLinearMap.snd ℝ ℝ ℝ) z ∧
      HasFDerivAt g₂ (a₂ • ContinuousLinearMap.fst ℝ ℝ ℝ + b₂ • ContinuousLinearMap.snd ℝ ℝ ℝ) z ∧ a₁ * b₂ - a₂ * b₁ ≠ 0) → #Z ≤ K

variable {L : List (ℝ × ℝ → ℝ)} {D E : ℕ} {h k : ℝ × ℝ → ℝ}

lemma PolyIn.mono (hh : PolyIn L D h) (hDE : D ≤ E) : PolyIn L E h := by
  obtain ⟨P, h1, h2⟩ := hh; exact ⟨P, h1.trans hDE, h2⟩

lemma polyIn_const (c : ℝ) : PolyIn L 0 fun _ => c := ⟨C c, by simp, fun x => by simp⟩

lemma PolyIn.add (hh : PolyIn L D h) (hk : PolyIn L D k) : PolyIn L D fun x => h x + k x := by
  obtain ⟨P, h1, h2⟩ := hh; obtain ⟨Q, h3, h4⟩ := hk
  exact ⟨P + Q, (totalDegree_add _ _).trans (max_le h1 h3), fun x => by simp only [h2, h4, map_add]⟩

lemma PolyIn.mul (hh : PolyIn L D h) (hk : PolyIn L E k) : PolyIn L (D + E) fun x => h x * k x := by
  obtain ⟨P, h1, h2⟩ := hh; obtain ⟨Q, h3, h4⟩ := hk
  exact ⟨P * Q, (totalDegree_mul _ _).trans (add_le_add h1 h3), fun x => by simp only [h2, h4, map_mul]⟩

lemma PolyIn.const_mul (c : ℝ) (hh : PolyIn L D h) : PolyIn L D fun x => c * h x := by
  have := (polyIn_const (L := L) c).mul hh; rwa [zero_add] at this

lemma PolyIn.neg (hh : PolyIn L D h) : PolyIn L D fun x => -h x := by simpa using hh.const_mul (-1)

lemma PolyIn.sub (hh : PolyIn L D h) (hk : PolyIn L D k) : PolyIn L D fun x => h x - k x := by simpa [sub_eq_add_neg] using hh.add hk.neg

lemma PolyIn.sum {ι : Type*} (s : Finset ι) {f : ι → ℝ × ℝ → ℝ} (hf : ∀ i ∈ s, PolyIn L D (f i)) : PolyIn L D fun x => ∑ i ∈ s, f i x := by
  classical
  induction s using Finset.induction_on with
  | empty => simpa using (polyIn_const (L := L) 0).mono (Nat.zero_le D)
  | insert i s hi ih =>
    simp only [sum_insert hi]
    exact (hf i (mem_insert_self i s)).add (ih fun j hj => hf j (mem_insert_of_mem hj))

lemma PolyIn.pow (hh : PolyIn L D h) (n : ℕ) : PolyIn L (n * D) fun x => h x ^ n := by
  induction n with
  | zero => simpa using polyIn_const (L := L) 1
  | succ n ih => simp only [pow_succ]; exact (ih.mul hh).mono (by rw [Nat.succ_mul])

lemma polyIn_mem {f : ℝ × ℝ → ℝ} (hf : f ∈ L) : PolyIn L 1 f := by
  obtain ⟨i, hi⟩ := List.mem_iff_get.1 hf
  exact ⟨X (Sum.inr i), (totalDegree_X _).le, fun x => by rw [eval_X, val, Sum.elim_inr, hi]⟩

/-- A longer list does as well. -/
lemma PolyIn.cons (hh : PolyIn L D h) (f : ℝ × ℝ → ℝ) : PolyIn (f :: L) D h := by
  obtain ⟨P, h1, h2⟩ := hh
  refine ⟨rename (Sum.map id Fin.succ) P, (totalDegree_rename_le _ _).trans h1, fun x => ?_⟩
  rw [h2, eval_rename]
  have e : val L x = val (f :: L) x ∘ Sum.map id Fin.succ := by
    funext i
    rcases i with i | i <;> simp [val]
  rw [e]

/-- A polynomial in one number, of a function that is a polynomial. -/
lemma PolyIn.comp_polynomial (hh : PolyIn L 1 h) (p : Polynomial ℝ) : PolyIn L p.natDegree fun x => p.eval (h x) := by
  simp only [Polynomial.eval_eq_sum_range]
  exact PolyIn.sum _ fun i hi => ((hh.pow i).const_mul _).mono (by have := mem_range.1 hi; omega)

end Surpyval.RepairPfaff
