import Mathlib

/-!
# The corners are enough: the geometry

The part of Lemma 21 of `docs/proofs/truncated_regressions.rst` that is the same for each kind of way. A way is a point `u` of a space of finite dimension; each of finitely many rows (or ends) `j` has a linear number `a j u`, that is
compared with `t j`. The row is an *equality* for `u` if `a j u = t j`. A *corner* is a way such that no other has all its equalities and one more (`IsCorner`).

* `corners_enough`: if a bound on the limits of a way that is `Nearer` (each number is equal, or on the same side) is one on those of the way itself, then a bound on the limits of the corners is one on the limits of all ways.
* `corner_vectors`: a corner is the only point with its equalities, and they have as many independent vectors as the space has dimensions. `corner_vectors_cone`: where the ways are a cone without its vertex, all but one, and the corner is given
  by them but for its length and sign.
-/

open Set Module

namespace Surpyval

section
variable {J V : Type*} [AddCommGroup V] [Module ℝ V]

/-- Each number of `u1` is equal to its bound, or on the side on which that of `u` is. -/
def Nearer (a : J → Dual ℝ V) (t : J → ℝ) (u u1 : V) : Prop := ∀ j, a j u1 = t j ∨ 0 < (a j u - t j) * (a j u1 - t j)

/-- `v` has all equalities of `u` and one more. -/
def HasMore (a : J → Dual ℝ V) (t : J → ℝ) (u v : V) : Prop := (∀ j, a j u = t j → a j v = t j) ∧ ∃ j, a j u ≠ t j ∧ a j v = t j

/-- A *corner* of the ways `W`. -/
def IsCorner (a : J → Dual ℝ V) (t : J → ℝ) (W : Set V) (u : V) : Prop := u ∈ W ∧ ¬∃ v ∈ W, HasMore a t u v

variable [Finite J] {a : J → Dual ℝ V} {t : J → ℝ} {W : Set V} {N : V → Prop}

/-- Numbers that move, each at its own steady speed: the first time that one of them that was not 0 is 0. -/
lemma first_hit {x y : J → ℝ} (h0 : ∀ j, x j = 0 → y j = 0) {j0 : J} (h1 : x j0 ≠ 0) (h2 : x j0 + y j0 = 0) :
    ∃ s : ℝ, 0 < s ∧ s ≤ 1 ∧ (∀ j, x j + s * y j = 0 ∨ 0 < x j * (x j + s * y j)) ∧ ∃ j, x j ≠ 0 ∧ x j + s * y j = 0 := by
  set S : Set ℝ := {s | 0 < s ∧ s ≤ 1 ∧ ∃ j, x j ≠ 0 ∧ x j + s * y j = 0} with hS
  have hfin : S.Finite := by
    refine (finite_range fun j => -x j / y j).subset ?_
    rintro s ⟨-, -, j, hj, e⟩
    have hy : y j ≠ 0 := fun h => hj (by rw [h] at e; simpa using e)
    exact ⟨j, by simp only; rw [div_eq_iff hy]; linarith⟩
  obtain ⟨s, hs, hmin⟩ := hfin.exists_minimal ⟨1, one_pos, le_rfl, j0, h1, by rw [one_mul]; exact h2⟩
  obtain ⟨p1, p2, j1, q1, q2⟩ := hs
  refine ⟨s, p1, p2, fun j => ?_, j1, q1, q2⟩
  by_cases hx : x j = 0
  · left; rw [hx, h0 j hx]; ring
  by_contra hn
  push Not at hn
  obtain ⟨n1, n2⟩ := hn
  have n3 : x j * (x j + s * y j) < 0 := lt_of_le_of_ne n2 (mul_ne_zero hx n1)
  -- the number has changed its sign, so it was 0 before
  have xx : 0 < x j * x j := mul_self_pos.2 hx
  have hxy : x j * y j < 0 := by nlinarith
  have hy : y j ≠ 0 := fun h => by rw [h, mul_zero] at hxy; exact lt_irrefl _ hxy
  set s' := -x j / y j with hs'
  have e : x j + s' * y j = 0 := by rw [hs', div_mul_cancel₀ _ hy]; ring
  have k1 : x j * x j + s' * (x j * y j) = 0 := by linear_combination x j * e
  have s0 : 0 < s' := by by_contra h; have := mul_nonneg_of_nonpos_of_nonpos (not_lt.1 h) hxy.le; linarith
  have lt : s' < s := by by_contra h; have := mul_le_mul_of_nonpos_right (not_lt.1 h) hxy.le; linarith
  exact absurd (hmin ⟨s0, lt.le.trans p2, j, hx, e⟩ lt.le) (not_le.2 lt)

/-- From `u` straight on until one more number is equal. -/
lemma straight_on {u d : V} (h0 : ∀ j, a j u = t j → a j d = 0) {j0 : J} (h1 : a j0 u ≠ t j0) (h2 : a j0 (u + d) = t j0) :
    ∃ s : ℝ, 0 < s ∧ s ≤ 1 ∧ Nearer a t u (u + s • d) ∧ HasMore a t u (u + s • d) := by
  obtain ⟨s, p1, p2, p3, j, p4, p5⟩ := first_hit (x := fun j => a j u - t j) (y := fun j => a j d) (fun j h => h0 j (sub_eq_zero.1 h)) (sub_ne_zero.2 h1) (by rw [map_add] at h2; linarith)
  have e : ∀ j, a j (u + s • d) - t j = a j u - t j + s * a j d := fun j => by rw [map_add, map_smul, smul_eq_mul]; ring
  refine ⟨s, p1, p2, fun j => ?_, fun j h => ?_, j, sub_ne_zero.1 p4, sub_eq_zero.1 (by rw [e]; exact p5)⟩
  · rcases p3 j with h | h
    · exact Or.inl (sub_eq_zero.1 (by rw [e]; exact h))
    · exact Or.inr (by rw [e]; exact h)
  · rw [map_add, map_smul, h0 j h, smul_zero, add_zero]; exact h

/-- **Lemma 21** of truncated_regressions.rst, the geometry. The ways `W` contain with a way each `Nearer` point that has the property `N`, and the points between two ways, the second of which has more equalities, have it. A bound on the limits
`L` of a way that is nearer is one on those of the way itself. Then a bound on the limits of all corners is one on the limits of all ways. -/
theorem corners_enough (hW : ∀ u ∈ W, ∀ u1, Nearer a t u u1 → N u1 → u1 ∈ W) (hN : ∀ u ∈ W, ∀ v ∈ W, HasMore a t u v → ∀ s : ℝ, 0 < s → s ≤ 1 → N (u + s • (v - u))) {K : Type*} (L : V → K → ℝ)
    (hL : ∀ u ∈ W, ∀ u1 ∈ W, Nearer a t u u1 → ∀ c, (∀ k, L u1 k ≤ c) → ∀ k, L u k ≤ c) {c : ℝ} (hc : ∀ w, IsCorner a t W w → ∀ k, L w k ≤ c) {u : V} (hu : u ∈ W) : ∀ k, L u k ≤ c := by
  classical
  have := Fintype.ofFinite J
  induction hm : (Finset.univ.filter fun j => a j u ≠ t j).card using Nat.strong_induction_on generalizing u with
  | _ m ih =>
    by_cases hcor : IsCorner a t W u
    · exact hc u hcor
    · have : ∃ v ∈ W, HasMore a t u v := by by_contra h; exact hcor ⟨hu, h⟩
      obtain ⟨v, hv, m1, j0, m2, m3⟩ := this
      obtain ⟨s, s0, s1, near, more⟩ := straight_on (u := u) (d := v - u) (fun j h => by rw [map_sub, m1 j h, h, sub_self]) m2 (by rw [add_sub_cancel]; exact m3)
      have h1 := hW u hu _ near (hN u hu v hv ⟨m1, j0, m2, m3⟩ s s0 s1)
      refine hL u hu _ h1 near c (ih _ ?_ h1 rfl)
      rw [← hm]
      refine Finset.card_lt_card (Finset.ssubset_iff_of_subset (fun j hj => ?_) |>.2 ?_)
      · simp only [Finset.mem_filter, Finset.mem_univ, true_and] at hj ⊢
        exact fun h => hj (more.1 j h)
      · obtain ⟨j, h2, h3⟩ := more.2
        exact ⟨j, by simpa using h2, by simpa using h3⟩

/-- A direction that no equality of a corner sees, but some row does, leads out of the points with the property `N`. -/
lemma corner_stuck (hW : ∀ u ∈ W, ∀ u1, Nearer a t u u1 → N u1 → u1 ∈ W) {u : V} (hu : IsCorner a t W u) {d : V} (hd : ∀ j, a j u = t j → a j d = 0) {j0 : J} (h0 : a j0 d ≠ 0) : ∃ s : ℝ, s ≠ 0 ∧ ¬N (u + s • d) := by
  have h1 : a j0 u ≠ t j0 := fun h => h0 (hd j0 h)
  set r := -(a j0 u - t j0) / a j0 d with hr
  have r0 : r ≠ 0 := div_ne_zero (neg_ne_zero.2 (sub_ne_zero.2 h1)) h0
  obtain ⟨s, s0, -, near, more⟩ := straight_on (u := u) (d := r • d) (fun j h => by rw [map_smul, hd j h, smul_zero]) h1 (by rw [map_add, map_smul, smul_eq_mul, hr, div_mul_cancel₀ _ h0]; ring)
  refine ⟨s * r, mul_ne_zero s0.ne' r0, fun h => hu.2 ⟨_, hW u hu.1 _ near ?_, more⟩⟩
  rw [smul_smul]; exact h

variable [FiniteDimensional ℝ V]

/-- **Lemma 21** of truncated_regressions.rst, how many equalities (steep and flat ways): where the vectors of all rows have full rank a corner is the only point with its equalities, and they have as many independent vectors as the space has
dimensions. -/
theorem corner_vectors (hW : ∀ u ∈ W, ∀ u1, Nearer a t u u1 → u1 ∈ W) (hk : ∀ d, (∀ j, a j d = 0) → d = 0) {u : V} (hu : IsCorner a t W u) :
    (∀ v, (∀ j, a j u = t j → a j v = t j) → v = u) ∧ finrank ℝ (Submodule.span ℝ (a '' {j | a j u = t j})) = finrank ℝ V := by
  have key : ∀ d, (∀ j, a j u = t j → a j d = 0) → d = 0 := fun d hd => by
    refine hk d fun j => ?_
    by_contra h0
    obtain ⟨s, -, hs⟩ := corner_stuck (N := fun _ => True) (fun u hu u1 h _ => hW u hu u1 h) hu hd h0
    exact hs trivial
  refine ⟨fun v hv => sub_eq_zero.1 (key _ fun j h => by rw [map_sub, hv j h, h, sub_self]), ?_⟩
  have h := Subspace.finrank_add_finrank_dualCoannihilator_eq (Submodule.span ℝ (a '' {j | a j u = t j}))
  have e : (Submodule.span ℝ (a '' {j | a j u = t j})).dualCoannihilator = ⊥ := by
    refine (Submodule.eq_bot_iff _).2 fun d hd => key d fun j hj => ?_
    exact (Submodule.mem_dualCoannihilator d).1 hd _ (Submodule.subset_span ⟨j, hj, rfl⟩)
  rw [e, finrank_bot, add_zero] at h
  exact h

/-- **Lemma 21** of truncated_regressions.rst, how many equalities (rare and tail ways): the ways are a cone without its vertex. A corner is given by its equalities but for its length and sign, and they have one independent vector less than
the space has dimensions. -/
theorem corner_vectors_cone (hW : ∀ u ∈ W, ∀ u1, Nearer a 0 u u1 → (∃ j, a j u1 ≠ 0) → u1 ∈ W) (hW0 : ∀ u ∈ W, ∃ j, a j u ≠ 0) (hk : ∀ d, (∀ j, a j d = 0) → d = 0) {u : V} (hu : IsCorner a 0 W u) :
    (∀ v, (∀ j, a j u = 0 → a j v = 0) → ∃ c : ℝ, v = c • u) ∧ finrank ℝ (Submodule.span ℝ (a '' {j | a j u = 0})) + 1 = finrank ℝ V := by
  have key : ∀ d, (∀ j, a j u = 0 → a j d = 0) → ∃ c : ℝ, d = c • u := fun d hd => by
    by_cases h : ∀ j, a j d = 0
    · exact ⟨0, by rw [hk d h, zero_smul]⟩
    · push Not at h
      obtain ⟨j0, h0⟩ := h
      obtain ⟨s, s0, hs⟩ := corner_stuck (N := fun u1 => ∃ j, a j u1 ≠ 0) hW hu hd h0
      push Not at hs
      have e := hk _ hs
      refine ⟨-s⁻¹, ?_⟩
      have : s • d = -u := by rw [eq_neg_iff_add_eq_zero, add_comm]; exact e
      rw [neg_smul, ← smul_neg, ← this, smul_smul, inv_mul_cancel₀ s0, one_smul]
  refine ⟨key, ?_⟩
  have h := Subspace.finrank_add_finrank_dualCoannihilator_eq (Submodule.span ℝ (a '' {j | a j u = 0}))
  have u0 : u ≠ 0 := fun h => by obtain ⟨j, hj⟩ := hW0 u hu.1; exact hj (by rw [h, map_zero])
  have e : (Submodule.span ℝ (a '' {j | a j u = 0})).dualCoannihilator = Submodule.span ℝ {u} := by
    refine le_antisymm (fun d hd => ?_) ((Submodule.span_singleton_le_iff_mem _ _).2 ?_)
    · obtain ⟨c, hc⟩ := key d fun j hj => (Submodule.mem_dualCoannihilator d).1 hd _ (Submodule.subset_span ⟨j, hj, rfl⟩)
      rw [hc]; exact Submodule.smul_mem _ _ (Submodule.mem_span_singleton_self u)
    · refine (Submodule.mem_dualCoannihilator u).2 fun f hf => ?_
      refine Submodule.span_induction (p := fun f _ => f u = 0) ?_ rfl (fun x y _ _ hx hy => by rw [LinearMap.add_apply, hx, hy, add_zero]) (fun c x _ hx => by rw [LinearMap.smul_apply, hx, smul_zero]) hf
      rintro _ ⟨j, hj, rfl⟩; exact hj
  rw [e, finrank_span_singleton u0] at h
  exact h

omit [Finite J] [FiniteDimensional ℝ V] in
/-- In a cone without its vertex the points between a way and one with more equalities are not the vertex. -/
lemma cone_between {u v : V} (hv : ∃ j, a j v ≠ 0) (hm : HasMore a 0 u v) {s : ℝ} (s1 : s ≤ 1) : ∃ j, a j (u + s • (v - u)) ≠ 0 := by
  by_contra hn
  push Not at hn
  have e : ∀ j, (1 - s) * a j u + s * a j v = 0 := fun j => by have := hn j; rw [map_add, map_smul, map_sub, smul_eq_mul] at this; linarith
  rcases eq_or_lt_of_le s1 with h | h
  · obtain ⟨j, hj⟩ := hv
    have := e j; rw [h] at this; exact hj (by linarith)
  · obtain ⟨-, j, h1, h2⟩ := hm
    have := e j
    simp only [Pi.zero_apply] at h1 h2
    rw [h2, mul_zero, add_zero] at this
    rcases mul_eq_zero.1 this with h' | h'
    · linarith
    · exact h1 h'

end

#print axioms corners_enough
#print axioms corner_vectors
#print axioms corner_vectors_cone

end Surpyval
