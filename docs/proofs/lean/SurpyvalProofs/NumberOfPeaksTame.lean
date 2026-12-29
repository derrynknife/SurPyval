import SurpyvalProofs.Ridge

/-!
# Structures on the real numbers, and the theorems that are quoted

What `docs/proofs/number_of_peaks.rst` says under "The theorems that are used". The theorems (K1) to (K5) are known ones, quoted there and not proven, and Mathlib does not have them. Here they are *statements* (`K1`, …, `K5`), and a theorem that rests on one has it for a hypothesis.

A structure is a first-order language `L` with its meaning on `ℝ` (Mathlib's `Language` and `L.Structure ℝ`), and the definable sets are Mathlib's `Set.Definable`, with real numbers for parameters: the sets that a formula describes. They are closed under union, complement, product and projection.
The page's structures are such a language with a symbol for each definable set.
-/

open Set Filter Topology FirstOrder

namespace Surpyval.NumberOfPeaksTame

/-- A definable subset of `ℝ^α`. -/
abbrev Def (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ] {α : Type} (s : Set (α → ℝ)) : Prop := (univ : Set ℝ).Definable L s

/-- A definable function: its graph is definable. -/
abbrev DefF (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ] {α : Type} (f : (α → ℝ) → ℝ) : Prop := (univ : Set ℝ).DefinableFun L f

open Classical in
/-- A function on a part of `ℝ^α` is definable: with 0 elsewhere it is. -/
abbrev DefOn (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ] {α : Type} (s : Set (α → ℝ)) (f : (α → ℝ) → ℝ) : Prop := Def L s ∧ DefF L fun v => if v ∈ s then f v else 0

/-- **O-minimal**: the order, sums and products are definable, and the definable subsets of the line are the finite unions of points and open intervals (whose ends can be infinite). -/
structure OMinimal (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ] : Prop where
  lt : Def L {v : Fin 2 → ℝ | v 0 < v 1}
  add : DefF L fun v : Fin 2 → ℝ => v 0 + v 1
  mul : DefF L fun v : Fin 2 → ℝ => v 0 * v 1
  line : ∀ s : Set ℝ, Def L {v : Fin 1 → ℝ | v 0 ∈ s} → ∃ (F : Finset ℝ) (I : Finset (EReal × EReal)), s = ↑F ∪ ⋃ q ∈ I, {x : ℝ | q.1 < x ∧ (x : EReal) < q.2}

/-- An open box. -/
def openBox {k : ℕ} (a b : Fin k → ℝ) : Set (Fin k → ℝ) := {x | ∀ i, a i < x i ∧ x i < b i}

/-- A cell: a point, or the image of an open box of a dimension of at least 1 under a continuous one-to-one map. -/
def IsCell {n : ℕ} (c : Set (Fin n → ℝ)) : Prop :=
  (∃ x, c = {x}) ∨ ∃ (k : ℕ) (a b : Fin k → ℝ) (f : (Fin k → ℝ) → Fin n → ℝ), 1 ≤ k ∧ (∀ i, a i < b i) ∧ ContinuousOn f (openBox a b) ∧ InjOn f (openBox a b) ∧ c = f '' openBox a b

/-- The connected pieces of a set. -/
def pieces {X : Type*} [TopologicalSpace X] (s : Set X) : Set (Set X) := {c | ∃ x ∈ s, c = connectedComponentIn s x}

/-- **(K1)**, finiteness: in an o-minimal structure a definable set is a union of finitely many cells, and one number bounds the connected pieces of all sets `A_D` of a definable family. -/
def K1 : Prop := ∀ (L : FirstOrder.Language.{0, 0}) [L.Structure ℝ], OMinimal L →
  (∀ (n : ℕ) (A : Set (Fin n → ℝ)), Def L A → ∃ C : Set (Set (Fin n → ℝ)), C.Finite ∧ (∀ c ∈ C, IsCell c) ∧ A = ⋃₀ C) ∧
  ∀ (m n : ℕ) (A : Set (Fin m ⊕ Fin n → ℝ)), Def L A → ∃ P : ℕ, ∀ D : Fin m → ℝ, (pieces {θ : Fin n → ℝ | Sum.elim D θ ∈ A}).encard ≤ P

/-! ## Formulas -/

variable {L : FirstOrder.Language.{0, 0}} [L.Structure ℝ] {α β : Type}

/-- `f < g` is a definable condition. -/
lemma def_lt (hL : OMinimal L) {f g : (α → ℝ) → ℝ} (hf : DefF L f) (hg : DefF L g) : Def L {v | f v < g v} := by
  have h : (univ : Set ℝ).DefinableMap L fun v : α → ℝ => ![f v, g v] := by
    intro i; fin_cases i
    · exact hf
    · exact hg
  exact hL.lt.preimage_map h

lemma def_le (hL : OMinimal L) {f g : (α → ℝ) → ℝ} (hf : DefF L f) (hg : DefF L g) : Def L {v | f v ≤ g v} := by
  have h := (def_lt hL hg hf).compl
  have e : {v | g v < f v}ᶜ = {v | f v ≤ g v} := by ext v; simp
  rwa [e] at h

lemma def_eq {f g : (α → ℝ) → ℝ} (hf : DefF L f) (hg : DefF L g) : Def L {v | f v = g v} := hf.ofPred_eq hg

lemma def_and {p q : (α → ℝ) → Prop} (hp : Def L {v | p v}) (hq : Def L {v | q v}) : Def L {v | p v ∧ q v} := hp.inter hq
lemma def_or {p q : (α → ℝ) → Prop} (hp : Def L {v | p v}) (hq : Def L {v | q v}) : Def L {v | p v ∨ q v} := hp.union hq
lemma def_not {p : (α → ℝ) → Prop} (hp : Def L {v | p v}) : Def L {v | ¬ p v} := hp.compl
lemma def_imp {p q : (α → ℝ) → Prop} (hp : Def L {v | p v}) (hq : Def L {v | q v}) : Def L {v | p v → q v} := by
  have h := def_or (def_not hp) hq
  simpa only [imp_iff_not_or] using h
lemma def_const (p : Prop) : Def L {_v : α → ℝ | p} := by
  by_cases h : p
  · simpa [h] using definable_univ (A := (univ : Set ℝ)) (L := L) (α := α)
  · simpa [h] using definable_empty (A := (univ : Set ℝ)) (L := L) (α := α)
lemma def_all_fin {ι : Type} [Finite ι] {p : ι → (α → ℝ) → Prop} (hp : ∀ i, Def L {v | p i v}) : Def L {v | ∀ i, p i v} := by
  rw [ofPred_forall]; exact definable_iInter_of_finite hp
lemma def_ex_fin {ι : Type} [Finite ι] {p : ι → (α → ℝ) → Prop} (hp : ∀ i, Def L {v | p i v}) : Def L {v | ∃ i, p i v} := by
  rw [ofPred_exists]; exact definable_iUnion_of_finite hp

/-- "For some real numbers", and "for all real numbers". -/
lemma def_ex [Finite β] {p : (α → ℝ) → (β → ℝ) → Prop} (hp : Def L {w : α ⊕ β → ℝ | p (w ∘ Sum.inl) (w ∘ Sum.inr)}) : Def L {v | ∃ u, p v u} := by
  have h := hp.exists_of_finite
  simpa using h
lemma def_all [Finite β] {p : (α → ℝ) → (β → ℝ) → Prop} (hp : Def L {w : α ⊕ β → ℝ | p (w ∘ Sum.inl) (w ∘ Sum.inr)}) : Def L {v | ∀ u, p v u} := by
  have h := hp.forall_of_finite
  simpa using h

/-- Substitution of definable functions. -/
lemma def_sub [Finite β] {s : Set (β → ℝ)} (hs : Def L s) {F : β → (α → ℝ) → ℝ} (hF : ∀ i, DefF L (F i)) : Def L {v | (fun i => F i v) ∈ s} := hs.preimage_map hF

lemma defF_comp [Finite β] {f : (β → ℝ) → ℝ} (hf : DefF L f) {F : β → (α → ℝ) → ℝ} (hF : ∀ i, DefF L (F i)) : DefF L fun v => f fun i => F i v := DefinableFun.comp (g := fun v i => F i v) hF hf

lemma defF_var (i : α) : DefF L fun v : α → ℝ => v i := DefinableFun.proj L
lemma defF_const (c : ℝ) : DefF L fun _ : α → ℝ => c := L.definableFun_const _ (mem_univ c)
lemma defF_add (hL : OMinimal L) {f g : (α → ℝ) → ℝ} (hf : DefF L f) (hg : DefF L g) : DefF L fun v => f v + g v :=
  defF_comp hL.add (F := ![f, g]) (by intro i; fin_cases i; exacts [hf, hg])
lemma defF_mul (hL : OMinimal L) {f g : (α → ℝ) → ℝ} (hf : DefF L f) (hg : DefF L g) : DefF L fun v => f v * g v :=
  defF_comp hL.mul (F := ![f, g]) (by intro i; fin_cases i; exacts [hf, hg])

/-- A function is definable if its graph is described by a formula. -/
lemma defF_of_graph {f : (α → ℝ) → ℝ} (h : Def L {w : Option α → ℝ | f (w ∘ some) = w none}) : DefF L f := h

end Surpyval.NumberOfPeaksTame
