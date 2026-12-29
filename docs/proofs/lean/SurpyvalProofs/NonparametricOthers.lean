import SurpyvalProofs.NonparametricLeaveOut

/-!
# When there are other best answers, from the data alone

Theorem 32 of `docs/proofs/nonparametric.rst`. The steps are those of Theorem 12 (`NonparametricLeaveOut.lean`), but a piece that no
window of a row left holds is kept, and each piece that is left has a class: the pieces that were left out for it while the rows left
held the two alike.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricOthers

open Surpyval.NP NonparametricSlopes NonparametricLeaveOut

set_option linter.unusedSectionVars false

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [DecidableEq κ] {S W : ι → Set κ} {n : ι → ℝ}

/-- What is left: rows, pieces, and the class of each piece. -/
structure Left (ι κ : Type*) where
  rows : Finset ι
  pieces : Finset κ
  cls : κ → Finset κ

/-- The rows `I` hold the pieces `a` and `b` alike: both in a support or neither, both in a window or neither. -/
def Alike (S W : ι → Set κ) (I : Finset ι) (a b : κ) : Prop := ∀ i ∈ I, (a ∈ S i ↔ b ∈ S i) ∧ (a ∈ W i ↔ b ∈ W i)

/-- The page's steps, with the classes. -/
inductive ClassStep (S W : ι → Set κ) : Left ι κ → Left ι κ → Prop
  /-- (a) A row `r` whose support is its window is left out; and pieces that are inside no support that is left, and that some window
  that is left holds. -/
  | row {x y : Left ι κ} (r : ι) (hr : r ∈ x.rows) (hI : ∀ i, i ∈ y.rows ↔ i ∈ x.rows ∧ i ≠ r) (h : ∀ k ∈ x.pieces, k ∈ S r ↔ k ∈ W r)
      (hQ : y.pieces ⊆ x.pieces) (out : ∀ k ∈ x.pieces, k ∉ y.pieces → (∀ i ∈ y.rows, k ∉ S i) ∧ ∃ i ∈ y.rows, k ∈ W i) (hC : y.cls = x.cls) : ClassStep S W x y
  /-- (b) A piece `a` is left out for another, `b`, that the rows left hold alike: its class joins that of `b`. -/
  | alike {x y : Left ι κ} (a b : κ) (ha : a ∈ x.pieces) (hb : b ∈ x.pieces) (hab : b ≠ a) (hI : y.rows = x.rows) (hQ : y.pieces = x.pieces.erase a)
      (same : Alike S W x.rows a b) (hC : y.cls = Function.update x.cls b (x.cls b ∪ x.cls a)) : ClassStep S W x y
  /-- (b) A piece `a` is left out for another, `b`, that is worth more. -/
  | less {x y : Left ι κ} (a b : κ) (ha : a ∈ x.pieces) (hb : b ∈ x.pieces) (hab : b ≠ a) (hI : y.rows = x.rows) (hQ : y.pieces = x.pieces.erase a)
      (hS : ∀ i ∈ x.rows, a ∈ S i → b ∈ S i) (hW : ∀ i ∈ x.rows, b ∈ W i → a ∈ W i) (more : ¬ Alike S W x.rows a b) (hC : y.cls = x.cls) : ClassStep S W x y

/-- All rows, all pieces, each in its own class. -/
def everything (ι κ : Type*) [Fintype ι] [Fintype κ] : Left ι κ := ⟨Finset.univ, Finset.univ, fun k => {k}⟩

/-- What the steps keep. -/
structure Kept (S W : ι → Set κ) (x : Left ι κ) : Prop where
  steps : Steps S W (Finset.univ, Finset.univ) (x.rows, x.pieces)
  self : ∀ b ∈ x.pieces, b ∈ x.cls b
  apart : ∀ b ∈ x.pieces, ∀ c ∈ x.pieces, b ≠ c → Disjoint (x.cls b) (x.cls c)
  /-- a row that is left holds all of a class or nothing -/
  whole : ∀ i ∈ x.rows, ∀ b ∈ x.pieces, ∀ k ∈ x.cls b, (k ∈ S i ↔ b ∈ S i) ∧ (k ∈ W i ↔ b ∈ W i)
  /-- of the classes, a row that is left out has nothing in its window that is not in its support -/
  sure : ∀ i ∉ x.rows, ∀ b ∈ x.pieces, ∀ k ∈ x.cls b, k ∈ W i → k ∈ S i

lemma kept {x : Left ι κ} (h : Relation.ReflTransGen (ClassStep S W) (everything ι κ) x) : Kept S W x := by
  induction h with
  | refl =>
    exact ⟨Relation.ReflTransGen.refl, fun b _ => Finset.mem_singleton_self b, fun b _ c _ hbc => Finset.disjoint_singleton.2 hbc,
      fun i _ b _ k hk => by rw [Finset.mem_singleton.1 hk]; exact ⟨Iff.rfl, Iff.rfl⟩, fun i hi => absurd (Finset.mem_univ i) hi⟩
  | @tail x y _ hstep ih =>
    cases hstep with
    | row r hr hI h hQ out hC =>
      refine ⟨ih.steps.tail (Step.row r hr hI h hQ fun k hk hk' => (out k hk hk').1), fun b hb => by rw [hC]; exact ih.self b (hQ hb),
        fun b hb c hc hbc => by rw [hC]; exact ih.apart b (hQ hb) c (hQ hc) hbc, fun i hi b hb k hk => ih.whole i ((hI i).1 hi).1 b (hQ hb) k (by rwa [hC] at hk), ?_⟩
      intro i hi b hb k hk hkW
      rw [hC] at hk
      by_cases hix : i ∈ x.rows
      · have hir : i = r := by by_contra hne; exact hi ((hI i).2 ⟨hix, hne⟩)
        subst hir
        obtain ⟨h1, h2⟩ := ih.whole i hix b (hQ hb) k hk
        exact h1.2 ((h b (hQ hb)).2 (h2.1 hkW))
      · exact ih.sure i hix b (hQ hb) k hk hkW
    | alike a b ha hb hab hI hQ same hC =>
      have st : Step S W (x.rows, x.pieces) (y.rows, y.pieces) := by
        rw [hI]; exact Step.piece a b hb hab (fun k => by rw [hQ, Finset.mem_erase, and_comm]) (fun i hi h => (same i hi).1.1 h) fun i hi h => (same i hi).2.2 h
      -- a class of the new ones: an old one, or the two together
      have cl : ∀ c ∈ y.pieces, c ∈ x.pieces ∧ c ≠ a ∧ ((c ≠ b ∧ y.cls c = x.cls c) ∨ (c = b ∧ y.cls c = x.cls b ∪ x.cls a)) := fun c hc => by
        rw [hQ, Finset.mem_erase] at hc
        refine ⟨hc.2, hc.1, ?_⟩
        by_cases hcb : c = b
        · subst hcb; exact .inr ⟨rfl, by rw [hC, Function.update_self]⟩
        · exact .inl ⟨hcb, by rw [hC, Function.update_of_ne hcb]⟩
      refine ⟨ih.steps.tail st, fun c hc => ?_, fun c hc d hd hcd => ?_, fun i hi c hc k hk => ?_, fun i hi c hc k hk => ?_⟩
      · obtain ⟨h1, -, ⟨-, e⟩ | ⟨rfl, e⟩⟩ := cl c hc
        · rw [e]; exact ih.self c h1
        · rw [e]; exact Finset.mem_union_left _ (ih.self c h1)
      · obtain ⟨c1, c2, ⟨c3, ec⟩ | ⟨c3, ec⟩⟩ := cl c hc <;> obtain ⟨d1, d2, ⟨d3, ed⟩ | ⟨d3, ed⟩⟩ := cl d hd
        · rw [ec, ed]; exact ih.apart c c1 d d1 hcd
        · rw [ec, ed]; exact Finset.disjoint_union_right.2 ⟨ih.apart c c1 b hb c3, ih.apart c c1 a ha c2⟩
        · rw [ec, ed]; exact Finset.disjoint_union_left.2 ⟨ih.apart b hb d d1 (Ne.symm d3), ih.apart a ha d d1 (Ne.symm d2)⟩
        · exact absurd (c3.trans d3.symm) hcd
      · rw [hI] at hi
        obtain ⟨c1, c2, ⟨c3, ec⟩ | ⟨rfl, ec⟩⟩ := cl c hc <;> rw [ec] at hk
        · exact ih.whole i hi c c1 k hk
        · rcases Finset.mem_union.1 hk with hk | hk
          · exact ih.whole i hi c c1 k hk
          · obtain ⟨h1, h2⟩ := ih.whole i hi a ha k hk; exact ⟨h1.trans (same i hi).1, h2.trans (same i hi).2⟩
      · rw [hI] at hi
        obtain ⟨c1, c2, ⟨c3, ec⟩ | ⟨rfl, ec⟩⟩ := cl c hc <;> rw [ec] at hk
        · exact ih.sure i hi c c1 k hk
        · rcases Finset.mem_union.1 hk with hk | hk
          · exact ih.sure i hi c c1 k hk
          · exact ih.sure i hi a ha k hk
    | less a b ha hb hab hI hQ hS hW more hC =>
      have st : Step S W (x.rows, x.pieces) (y.rows, y.pieces) := by
        rw [hI]; exact Step.piece a b hb hab (fun k => by rw [hQ, Finset.mem_erase, and_comm]) hS hW
      have sub : ∀ c ∈ y.pieces, c ∈ x.pieces := fun c hc => by rw [hQ] at hc; exact Finset.mem_of_mem_erase hc
      exact ⟨ih.steps.tail st, fun c hc => by rw [hC]; exact ih.self c (sub c hc), fun c hc d hd hcd => by rw [hC]; exact ih.apart c (sub c hc) d (sub d hd) hcd,
        fun i hi c hc k hk => ih.whole i (by rwa [hI] at hi) c (sub c hc) k (by rwa [hC] at hk), fun i hi c hc k hk => ih.sure i (by rwa [hI] at hi) c (sub c hc) k (by rwa [hC] at hk)⟩

/-- A piece that is left, and that no window of a row left holds. -/
def Free (W : ι → Set κ) (x : Left ι κ) (f : κ) : Prop := f ∈ x.pieces ∧ ∀ i ∈ x.rows, f ∉ W i

/-- The page's condition: each old row's support holds a piece of the class of a free piece, or, for some row that is left, a piece of the
class of each piece in the support of that row. -/
def Reaches (S W : ι → Set κ) (x : Left ι κ) : Prop :=
  ∀ i, (∃ f, Free W x f ∧ ∃ k ∈ x.cls f, k ∈ S i) ∨ ∃ j ∈ x.rows, ∀ k ∈ x.pieces, k ∈ S j → ∃ l ∈ x.cls k, l ∈ S i

/-! ## New masses shared among the classes -/

/-- The masses `q` of the pieces that are left, each shared among its class in the shares `w`. -/
noncomputable def shared (x : Left ι κ) (w q : κ → ℝ) (k : κ) : ℝ := ∑ b ∈ x.pieces, if k ∈ x.cls b then q b * w k else 0

/-- Shares: above 0, with the sum 1 in each class. -/
structure Shares (x : Left ι κ) (w : κ → ℝ) : Prop where
  pos : ∀ k, 0 < w k
  sum : ∀ b ∈ x.pieces, ∑ k ∈ x.cls b, w k = 1

variable {x : Left ι κ} {w w' q : κ → ℝ}

lemma shared_nonneg (hw : Shares x w) (hq : ∀ k, 0 ≤ q k) (k : κ) : 0 ≤ shared x w q k :=
  Finset.sum_nonneg fun b _ => by split_ifs; exacts [mul_nonneg (hq b) (hw.pos k).le, le_rfl]

/-- In its class, a piece has its share. -/
lemma shared_at (h : Kept S W x) {b k : κ} (hb : b ∈ x.pieces) (hk : k ∈ x.cls b) : shared x w q k = q b * w k := by
  rw [shared, Finset.sum_eq_single_of_mem b hb fun c hc hcb => ite_eq_right fun hk' => Finset.disjoint_left.1 (h.apart c hc b hb hcb) hk' hk, ite_eq_left hk]

lemma mass_shared (A : Set κ) : massOf (shared x w q) A = ∑ b ∈ x.pieces, q b * ∑ k ∈ x.cls b, (open Classical in if k ∈ A then w k else 0) := by
  classical
  have : ∀ k, (if k ∈ A then shared x w q k else 0) = ∑ b ∈ x.pieces, if k ∈ x.cls b then q b * (if k ∈ A then w k else 0) else 0 := fun k => by
    by_cases hk : k ∈ A
    · simp only [hk, ite_true, shared]
    · simp [hk]
  rw [massOf, Finset.sum_congr rfl fun k _ => this k, Finset.sum_comm]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_filter]
  exact Finset.sum_congr (by ext k; simp) fun _ _ => rfl

/-- A set that holds all of each class or nothing has the mass that it had. -/
lemma mass_whole (hw : Shares x w) (q0 : ∀ k ∉ x.pieces, q k = 0) {A : Set κ} (hA : ∀ b ∈ x.pieces, ∀ k ∈ x.cls b, (k ∈ A ↔ b ∈ A)) :
    massOf (shared x w q) A = massOf q A := by
  classical
  rw [mass_shared, massOf, ← Finset.sum_subset (Finset.subset_univ x.pieces) fun k _ hk => by rw [q0 k hk]; simp]
  refine Finset.sum_congr rfl fun b hb => ?_
  by_cases hbA : b ∈ A
  · rw [ite_eq_left hbA, Finset.sum_congr rfl fun k hk => ite_eq_left ((hA b hb k hk).2 hbA), hw.sum b hb, mul_one]
  · rw [ite_eq_right hbA, Finset.sum_eq_zero fun k hk => ite_eq_right fun h => hbA ((hA b hb k hk).1 h), mul_zero]

/-- **The heart of Theorem 32**: best masses of the rows left, with some on each free piece, shared among the classes in any shares, are a
best answer of the old rows. -/
lemma shared_best (h0 : Rows S W n Finset.univ Finset.univ) (h : Kept S W x) (hR : Reaches S W x) (hw : Shares x w) (hq : BestOn S W n x.rows x.pieces q)
    (hf : ∀ f, Free W x f → 0 < q f) : PieceBest S W n (shared x w q) := by
  classical
  have hr := Steps.rows h0 h.steps
  have qS := support_of_pos hr.weight hq.1.1 (hq.pos hr)
  have p0 := shared_nonneg hw hq.1.1
  have eS : ∀ i ∈ x.rows, massOf (shared x w q) (S i) = massOf q (S i) := fun i hi => mass_whole hw hq.1.2.1 fun b hb k hk => (h.whole i hi b hb k hk).1
  have eW : ∀ i ∈ x.rows, massOf (shared x w q) (W i) = massOf q (W i) := fun i hi => mass_whole hw hq.1.2.1 fun b hb k hk => (h.whole i hi b hb k hk).2
  -- every old support has mass
  have pS : ∀ i, 0 < massOf (shared x w q) (S i) := fun i => by
    rcases hR i with ⟨f, hfree, k, hk, hkS⟩ | ⟨j, hj, hall⟩
    · refine (massOf_pos p0).2 ⟨k, hkS, ?_⟩
      rw [shared_at h hfree.1 hk]; exact mul_pos (hf f hfree) (hw.pos k)
    · obtain ⟨k, hkS, hk0⟩ := (massOf_pos hq.1.1).1 (qS j hj)
      have hkQ : k ∈ x.pieces := by by_contra hno; exact hk0.ne' (hq.1.2.1 k hno)
      obtain ⟨l, hl, hlS⟩ := hall k hkQ hkS
      refine (massOf_pos p0).2 ⟨l, hlS, ?_⟩
      rw [shared_at h hkQ hl]; exact mul_pos hk0 (hw.pos l)
  have pW : ∀ i, 0 < massOf (shared x w q) (W i) := fun i => (pS i).trans_le (massOf_mono p0 (h0.sub i))
  -- a row that is left out has the ratio 1
  have one : ∀ i ∉ x.rows, massOf (shared x w q) (S i) = massOf (shared x w q) (W i) := fun i hi => by
    refine massOf_congr fun k hk => ⟨fun hS => h0.sub i hS, fun hW => ?_⟩
    obtain ⟨b, hb, hkb⟩ : ∃ b ∈ x.pieces, k ∈ x.cls b := by
      by_contra hno
      push Not at hno
      exact hk (Finset.sum_eq_zero fun b hb => ite_eq_right (hno b hb))
    exact h.sure i hi b hb k hkb hW
  have e : pieceLik S W n (shared x w q) = likOf S W n x.rows q := by
    have e1 : pieceLik S W n (shared x w q) = likOf S W n x.rows (shared x w q) :=
      (Finset.prod_subset (Finset.subset_univ _) fun i _ hi => by rw [one i hi, div_self (pW i).ne', one_rpow]).symm
    rw [e1]; exact Finset.prod_congr rfl fun i hi => by rw [eS i hi, eW i hi]
  refine ⟨p0, pW, fun r hr hrW => ?_⟩
  rw [e]
  exact (leave_out_bound h0 h.steps _).2 hq.2 r ⟨hr, fun k hk => absurd (Finset.mem_univ k) hk, fun i _ => hrW i⟩

/-- Best masses of the rows left can have some mass on every free piece: no row left sees it. -/
lemma exists_free_mass (hno : ∃ q, BestOn S W n x.rows x.pieces q) (hsub : ∀ i, S i ⊆ W i) : ∃ q, BestOn S W n x.rows x.pieces q ∧ ∀ f, Free W x f → 0 < q f := by
  classical
  obtain ⟨q, hq⟩ := hno
  let r : κ → ℝ := fun k => if Free W x k then 1 else q k
  have hr : ∀ i ∈ x.rows, ∀ A ⊆ W i, massOf r A = massOf q A := fun i hi A hA => Finset.sum_congr rfl fun k _ => by
    split_ifs with hk
    · exact ite_eq_right fun hf => hf.2 i hi (hA hk)
    · rfl
  have e : likOf S W n x.rows r = likOf S W n x.rows q := Finset.prod_congr rfl fun i hi => by rw [hr i hi _ (hsub i), hr i hi _ subset_rfl]
  refine ⟨r, ⟨⟨fun k => ?_, fun k hk => ?_, fun i hi => by rw [hr i hi _ subset_rfl]; exact hq.1.2.2 i hi⟩, fun s hs => by rw [e]; exact hq.2 s hs⟩, fun f hf => by simp only [r]; rw [ite_eq_left hf]; exact one_pos⟩
  · simp only [r]; split_ifs; exacts [zero_le_one, hq.1.1 k]
  · simp only [r]; rw [ite_eq_right fun hf => hk hf.1]; exact hq.1.2.1 k hk

/-- Equal shares. -/
lemma equal_shares (h : Kept S W x) : ∃ w, Shares x w := by
  let c : κ → ℝ := fun k => ∑ b ∈ x.pieces, if k ∈ x.cls b then ((x.cls b).card : ℝ) else 0
  have ce : ∀ b ∈ x.pieces, ∀ k ∈ x.cls b, c k = (x.cls b).card := fun b hb k hk => by
    simp only [c]
    rw [Finset.sum_eq_single_of_mem b hb fun d hd hdb => ite_eq_right fun hk' => Finset.disjoint_left.1 (h.apart d hd b hb hdb) hk' hk, ite_eq_left hk]
  have c0 : ∀ k, 0 ≤ c k := fun k => Finset.sum_nonneg fun b _ => by split_ifs; exacts [Nat.cast_nonneg _, le_rfl]
  refine ⟨fun k => if c k = 0 then 1 else (c k)⁻¹, fun k => ?_, fun b hb => ?_⟩
  · split_ifs with h0
    · exact one_pos
    · exact inv_pos.2 (lt_of_le_of_ne (c0 k) (Ne.symm h0))
  · have pos : (0 : ℝ) < (x.cls b).card := Nat.cast_pos.2 (Finset.card_pos.2 ⟨b, h.self b hb⟩)
    rw [Finset.sum_congr rfl fun k hk => by rw [ce b hb k hk, ite_eq_right pos.ne'], Finset.sum_const, nsmul_eq_mul, mul_inv_cancel₀ pos.ne']

/-- Two best answers, as masses with the sum 1. -/
def MoreThanOne (S W : ι → Set κ) (n : ι → ℝ) : Prop := ∃ p p' : κ → ℝ, IsMasses p ∧ IsMasses p' ∧ PieceBest S W n p ∧ PieceBest S W n p' ∧ p ≠ p'

/-- Best masses, brought to the sum 1. -/
lemma best_scaled [Nonempty ι] {p : κ → ℝ} (hp : PieceBest S W n p) : IsMasses ((∑ k, p k)⁻¹ • p) ∧ PieceBest S W n ((∑ k, p k)⁻¹ • p) := by
  obtain ⟨hm, he⟩ := mem_masses_scale (S := S) (n := n) hp.1 hp.2.1
  exact ⟨hm.1, hm.1.1, hm.2, fun q hq hqW => by rw [he]; exact hp.2.2 q hq hqW⟩

/-- Two best answers of which the masses are not in proportion. -/
lemma two_of [Nonempty ι] {p p' : κ → ℝ} (hp : PieceBest S W n p) (hp' : PieceBest S W n p') (hne : ∀ c : ℝ, p' ≠ c • p) : MoreThanOne S W n := by
  obtain ⟨m, b⟩ := best_scaled hp
  obtain ⟨m', b'⟩ := best_scaled hp'
  refine ⟨_, _, m, m', b, b', fun he => hne ((∑ k, p' k) * (∑ k, p k)⁻¹) ?_⟩
  have s : (∑ k, p' k) ≠ 0 := by
    obtain ⟨i⟩ := ‹Nonempty ι›
    rw [← massOf_univ]; exact ((hp'.2.1 i).trans_le (massOf_mono hp'.1 (subset_univ _))).ne'
  rw [mul_smul, he, smul_smul, mul_inv_cancel₀ s, one_smul]

/-- **Theorem 32 (i)** of nonparametric.rst. Let the data have a best answer, and leave out rows and pieces by the page's steps, so that `x` is
left. Under the page's condition there is more than one best answer if the pieces left come in two groups (`G` and the others), no window
of a row left holding pieces of both. -/
theorem others_of_groups [Nonempty ι] (h0 : Rows S W n Finset.univ Finset.univ) (hbest : ∃ p, PieceBest S W n p)
    (hx : Relation.ReflTransGen (ClassStep S W) (everything ι κ) x) (hR : Reaches S W x) (G : Set κ) (hG : ∃ k ∈ x.pieces, k ∈ G) (hG' : ∃ k ∈ x.pieces, k ∉ G)
    (hW : ∀ i ∈ x.rows, (∀ k ∈ x.pieces, k ∈ W i → k ∈ G) ∨ ∀ k ∈ x.pieces, k ∈ W i → k ∉ G) : MoreThanOne S W n := by
  classical
  have h := kept hx
  have hr := Steps.rows h0 h.steps
  obtain ⟨w, hw⟩ := equal_shares h
  have old : ∃ p, BestOn S W n Finset.univ Finset.univ p := by
    obtain ⟨p, hp⟩ := hbest
    exact ⟨p, ⟨hp.1, fun k hk => absurd (Finset.mem_univ k) hk, fun i _ => hp.2.1 i⟩, fun q hq => hp.2.2 q hq.1 fun i => hq.2.2 i (Finset.mem_univ i)⟩
  obtain ⟨q, hq, hf⟩ := exists_free_mass (not_not.1 fun hno => leave_out_none h0 h.steps hno old) h0.sub
  have qS := support_of_pos hr.weight hq.1.1 (hq.pos hr)
  -- each group has mass
  have mass : ∀ H : Set κ, (∃ k ∈ x.pieces, k ∈ H) → (∀ i ∈ x.rows, (∃ k ∈ x.pieces, k ∈ W i ∧ k ∈ H) → ∀ k ∈ x.pieces, k ∈ W i → k ∈ H) → ∃ k ∈ x.pieces, k ∈ H ∧ 0 < q k := by
    rintro H ⟨k, hk, hkH⟩ hwin
    by_cases hfree : Free W x k
    · exact ⟨k, hk, hkH, hf k hfree⟩
    · obtain ⟨i, hi, hkW⟩ : ∃ i ∈ x.rows, k ∈ W i := by by_contra hno; push Not at hno; exact hfree ⟨hk, hno⟩
      obtain ⟨l, hlS, hl0⟩ := (massOf_pos hq.1.1).1 (qS i hi)
      have hl : l ∈ x.pieces := by by_contra hno; exact hl0.ne' (hq.1.2.1 l hno)
      exact ⟨l, hl, hwin i hi ⟨k, hk, hkW, hkH⟩ l hl (h0.sub i hlS), hl0⟩
  obtain ⟨g, hg, hgG, hg0⟩ := mass G hG fun i hi ⟨k, hk, hkW, hkG⟩ => (hW i hi).resolve_right fun hall => hall k hk hkW hkG
  obtain ⟨g', hg', hgG', hg0'⟩ := mass Gᶜ hG' fun i hi ⟨k, hk, hkW, hkG⟩ => (hW i hi).resolve_left fun hall => hkG (hall k hk hkW)
  -- the masses of one group doubled
  let r : κ → ℝ := fun k => if k ∈ G then 2 * q k else q k
  have factor : ∀ i ∈ x.rows, ∃ c > 0, ∀ A ⊆ W i, massOf r A = c * massOf q A := fun i hi => by
    rcases hW i hi with hall | hall
    · refine ⟨2, two_pos, fun A hA => massOf_scale fun k hk => ?_⟩
      by_cases hkQ : k ∈ x.pieces
      · simp only [r]; rw [ite_eq_left (hall k hkQ (hA hk))]
      · simp [r, hq.1.2.1 k hkQ]
    · refine ⟨1, one_pos, fun A hA => massOf_scale fun k hk => ?_⟩
      by_cases hkQ : k ∈ x.pieces
      · simp only [r]; rw [ite_eq_right (hall k hkQ (hA hk)), one_mul]
      · simp [r, hq.1.2.1 k hkQ]
  have e : likOf S W n x.rows r = likOf S W n x.rows q := Finset.prod_congr rfl fun i hi => by
    obtain ⟨c, hc, hA⟩ := factor i hi
    rw [hA _ (h0.sub i), hA _ subset_rfl, mul_div_mul_left _ _ hc.ne']
  have hr' : BestOn S W n x.rows x.pieces r := by
    refine ⟨⟨fun k => ?_, fun k hk => ?_, fun i hi => ?_⟩, fun s hs => by rw [e]; exact hq.2 s hs⟩
    · simp only [r]; split_ifs; exacts [mul_nonneg two_pos.le (hq.1.1 k), hq.1.1 k]
    · simp [r, hq.1.2.1 k hk]
    · obtain ⟨c, hc, hA⟩ := factor i hi; rw [hA _ subset_rfl]; exact mul_pos hc (hq.1.2.2 i hi)
  have hf' : ∀ f, Free W x f → 0 < r f := fun f hfr => by have := hf f hfr; simp only [r]; split_ifs <;> linarith
  refine two_of (shared_best h0 h hR hw hq hf) (shared_best h0 h hR hw hr' hf') fun c hc => ?_
  have h1 := congrFun hc g
  have h2 := congrFun hc g'
  rw [Pi.smul_apply, smul_eq_mul, shared_at h hg (h.self g hg), shared_at h hg (h.self g hg)] at h1
  rw [Pi.smul_apply, smul_eq_mul, shared_at h hg' (h.self g' hg'), shared_at h hg' (h.self g' hg')] at h2
  simp only [r] at h1 h2
  rw [ite_eq_left hgG] at h1
  rw [ite_eq_right hgG'] at h2
  have c2 : c = 2 := by have := mul_pos hg0 (hw.pos g); nlinarith
  have := mul_pos hg0' (hw.pos g')
  rw [c2] at h2; linarith

/-- **Theorem 32 (ii)** of nonparametric.rst: and there is more than one if some free piece has another in its class. -/
theorem others_of_class [Nonempty ι] (h0 : Rows S W n Finset.univ Finset.univ) (hbest : ∃ p, PieceBest S W n p)
    (hx : Relation.ReflTransGen (ClassStep S W) (everything ι κ) x) (hR : Reaches S W x) {f k : κ} (hfree : Free W x f) (hk : k ∈ x.cls f) (hkf : k ≠ f) :
    MoreThanOne S W n := by
  classical
  have h := kept hx
  obtain ⟨w, hw⟩ := equal_shares h
  have old : ∃ p, BestOn S W n Finset.univ Finset.univ p := by
    obtain ⟨p, hp⟩ := hbest
    exact ⟨p, ⟨hp.1, fun k hk => absurd (Finset.mem_univ k) hk, fun i _ => hp.2.1 i⟩, fun q hq => hp.2.2 q hq.1 fun i => hq.2.2 i (Finset.mem_univ i)⟩
  obtain ⟨q, hq, hf⟩ := exists_free_mass (not_not.1 fun hno => leave_out_none h0 h.steps hno old) h0.sub
  have hff := h.self f hfree.1
  -- half of the share of `k` goes to `f`
  let w' : κ → ℝ := fun l => if l = k then w k / 2 else if l = f then w f + w k / 2 else w l
  have hw' : Shares x w' := by
    refine ⟨fun l => ?_, fun b hb => ?_⟩
    · have := hw.pos k; have := hw.pos f; have := hw.pos l; simp only [w']; split_ifs <;> linarith
    · by_cases hbf : b = f
      · subst hbf
        have s1 := hw.sum b hb
        have hk' : k ∈ (x.cls b).erase b := Finset.mem_erase.2 ⟨hkf, hk⟩
        rw [← Finset.add_sum_erase _ _ hff, ← Finset.add_sum_erase _ _ hk'] at s1 ⊢
        have rest : ∑ l ∈ ((x.cls b).erase b).erase k, w' l = ∑ l ∈ ((x.cls b).erase b).erase k, w l := Finset.sum_congr rfl fun l hl => by
          obtain ⟨h1, h2⟩ := Finset.mem_erase.1 hl
          simp only [w']; rw [ite_eq_right h1, ite_eq_right (Finset.mem_erase.1 h2).1]
        have wb : w' b = w b + w k / 2 := by simp [w', Ne.symm hkf]
        have wk : w' k = w k / 2 := by simp [w']
        rw [rest, wb, wk]; linarith
      · rw [← hw.sum b hb]
        have dis := Finset.disjoint_left.1 (h.apart b hb f hfree.1 hbf)
        exact Finset.sum_congr rfl fun l hl => by
          have h1 : l ≠ k := by rintro rfl; exact dis hl hk
          have h2 : l ≠ f := by rintro rfl; exact dis hl hff
          simp [w', h1, h2]
  refine two_of (shared_best h0 h hR hw hq hf) (shared_best h0 h hR hw' hq hf) fun c hc => ?_
  have h1 := congrFun hc f
  have h2 := congrFun hc k
  rw [Pi.smul_apply, smul_eq_mul, shared_at h hfree.1 hff, shared_at h hfree.1 hff] at h1
  rw [Pi.smul_apply, smul_eq_mul, shared_at h hfree.1 hk, shared_at h hfree.1 hk] at h2
  have wf : w' f = w f + w k / 2 := by simp [w', Ne.symm hkf]
  have wk : w' k = w k / 2 := by simp [w']
  rw [wf] at h1; rw [wk] at h2
  have q0 := hf f hfree
  have a1 := mul_pos q0 (hw.pos k); have a2 := mul_pos q0 (hw.pos f)
  have c2 : c = 1 / 2 := by nlinarith
  rw [c2] at h1; nlinarith

#print axioms others_of_groups
#print axioms others_of_class

end Surpyval.NonparametricOthers
