import SurpyvalProofs.Windows

/-!
# Exact failures in any windows

Theorem 11 of `docs/proofs/nonparametric.rst`: the failure `i` was at the point `x i`, and would have been seen in the window `W i` only. There is a best answer exactly
when, in every block, every closed set that is not empty meets every window of the block; and it is the only one exactly when there is one block.
-/

open MeasureTheory Set

namespace Surpyval.NP

variable {ι : Type*} [Fintype ι]

section Pieces

variable {κ : Type*} [Fintype κ] {x : ι → κ} {W : ι → Set κ} {n : ι → ℝ} {p q : κ → ℝ}

omit [Fintype ι] in
lemma massOf_single (p : κ → ℝ) (y : κ) : massOf p {y} = p y := by
  classical
  exact (Finset.sum_eq_single y (fun z _ h => ite_eq_right (show z ∉ ({y} : Set κ) from h)) fun h => absurd (Finset.mem_univ y) h).trans (ite_eq_left rfl)

omit [Fintype ι] [Fintype κ] in
/-- On the way from a failure in `A` to one outside, some window holds both kinds. -/
lemma exists_crossing {A : Set κ} {i j : ι} (h : Joined x W i j) (hi : x i ∈ A) (hj : x j ∉ A) : ∃ k u v, x u ∈ W k ∧ x v ∈ W k ∧ x u ∈ A ∧ x v ∉ A := by
  induction h with
  | refl => exact absurd hi hj
  | @tail b c _ hbc ih =>
    by_cases hb : x b ∈ A
    · obtain ⟨k, h1, h2⟩ := hbc; exact ⟨k, b, c, h1, h2, hb, hj⟩
    · exact ih hb

/-- More mass on a closed set makes the rows more likely, if some failure in it has a window with mass outside. -/
lemma better_of_closed (hx : ∀ i, x i ∈ W i) (hn : ∀ i, 0 < n i) (hp : ∀ y, 0 ≤ p y) (hs : ∀ i, 0 < p (x i)) {A : Set κ}
    (hA : ClosedSet (fun i => {x i}) W A) {r : ι} (hr : x r ∈ A) {z : κ} (hz : z ∈ W r) (hzA : z ∉ A) (hz0 : 0 < p z) :
    ∃ q : κ → ℝ, (∀ y, 0 ≤ q y) ∧ (∀ i, 0 < massOf q (W i)) ∧ pieceLik (fun i => {x i}) W n p < pieceLik (fun i => {x i}) W n q := by
  classical
  let q : κ → ℝ := fun y => p y + if y ∈ A then p y else 0
  have hq : ∀ y, 0 ≤ q y := fun y => add_nonneg (hp y) (by split_ifs; exacts [hp y, le_rfl])
  have hqx : ∀ i, 0 < q (x i) := fun i => lt_of_lt_of_le (hs i) (le_add_of_nonneg_right (by split_ifs; exacts [hp _, le_rfl]))
  have hW : ∀ {p : κ → ℝ}, (∀ y, 0 ≤ p y) → (∀ i, 0 < p (x i)) → ∀ i, 0 < massOf p (W i) := fun h h' i => (massOf_pos h).2 ⟨_, hx i, h' i⟩
  have hqW : ∀ i, massOf q (W i) = massOf p (W i) + massOf p (W i ∩ A) := fun i => by
    rw [massOf, massOf, massOf, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun y _ => ?_
    by_cases h1 : y ∈ W i <;> by_cases h2 : y ∈ A <;> simp [q, h1, h2]
  have key : ∀ i, p (x i) / massOf p (W i) ≤ q (x i) / massOf q (W i) := fun i => by
    rw [div_le_div_iff₀ (hW hp hs i) (hW hq hqx i), hqW]
    by_cases h : x i ∈ A
    · have := massOf_mono hp (inter_subset_left : W i ∩ A ⊆ W i)
      have e : q (x i) = p (x i) + p (x i) := by simp [q, h]
      rw [e]; nlinarith [hs i]
    · have e : q (x i) = p (x i) := by simp [q, h]
      have : W i ∩ A = ∅ := not_nonempty_iff_eq_empty.1 fun h' => h (by obtain ⟨y, rfl, hy⟩ := hA i h'; exact hy)
      rw [e, this]; simp [massOf]
  refine ⟨q, hq, hW hq hqx, Finset.prod_lt_prod₀ (fun i _ => ?_) (fun i _ => ?_) ⟨r, Finset.mem_univ r, ?_⟩⟩
  · rw [massOf_single]; exact Real.rpow_pos_of_pos (div_pos (hs i) (hW hp hs i)) _
  · rw [massOf_single, massOf_single]; exact Real.rpow_le_rpow (div_pos (hs i) (hW hp hs i)).le (key i) (hn i).le
  · rw [massOf_single, massOf_single]
    refine Real.rpow_lt_rpow (div_pos (hs r) (hW hp hs r)).le ?_ (hn r)
    rw [div_lt_div_iff₀ (hW hp hs r) (hW hq hqx r), hqW]
    have e : q (x r) = p (x r) + p (x r) := by simp [q, hr]
    have h1 : massOf p (W r) = massOf p (W r ∩ A) + massOf p (W r \ A) := by
      rw [massOf, massOf, massOf, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun y _ => ?_
      by_cases h1 : y ∈ W r <;> by_cases h2 : y ∈ A <;> simp [h1, h2]
    have h2 : 0 < massOf p (W r \ A) := (massOf_pos hp).2 ⟨z, ⟨hz, hzA⟩, hz0⟩
    rw [e]; nlinarith [hs r]

omit [Fintype ι] in
/-- The masses `√(p q)`: in each window they have at most the root of the two masses, and as much only if `p` and `q` are in proportion there. -/
lemma geometric_mean (hp : ∀ y, 0 ≤ p y) (hq : ∀ y, 0 ≤ q y) (A : Set κ) :
    massOf (fun y => √(p y) * √(q y)) A ^ 2 ≤ massOf p A * massOf q A ∧
      (massOf p A * massOf q A ≤ massOf (fun y => √(p y) * √(q y)) A ^ 2 → ∀ y ∈ A, p y * massOf q A = q y * massOf p A) := by
  classical
  set P := massOf p A
  set Q := massOf q A
  set R := massOf (fun y => √(p y) * √(q y)) A
  have hP : 0 ≤ P := massOf_nonneg hp A
  have hQ : 0 ≤ Q := massOf_nonneg hq A
  have hR : 0 ≤ R := massOf_nonneg (fun y => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)) A
  have e : ∑ y, (if y ∈ A then (√(p y) * √Q - √(q y) * √P) ^ 2 else 0) = 2 * (P * Q) - 2 * (√P * √Q) * R := by
    have : ∀ y, (if y ∈ A then (√(p y) * √Q - √(q y) * √P) ^ 2 else 0) =
        (if y ∈ A then p y else 0) * Q + (if y ∈ A then q y else 0) * P - 2 * (√P * √Q) * (if y ∈ A then √(p y) * √(q y) else 0) := fun y => by
      split_ifs
      · have h1 := Real.sq_sqrt (hp y); have h2 := Real.sq_sqrt (hq y); have h3 := Real.sq_sqrt hP; have h4 := Real.sq_sqrt hQ
        calc _ = √(p y) ^ 2 * √Q ^ 2 + √(q y) ^ 2 * √P ^ 2 - 2 * (√P * √Q) * (√(p y) * √(q y)) := by ring
          _ = _ := by rw [h1, h2, h3, h4]
      · ring
    rw [Finset.sum_congr rfl fun y _ => this y, Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, ← Finset.sum_mul, ← Finset.mul_sum]
    show P * Q + Q * P - 2 * (√P * √Q) * R = _
    ring
  have t0 : ∀ y ∈ Finset.univ, 0 ≤ (if y ∈ A then (√(p y) * √Q - √(q y) * √P) ^ 2 else 0) := fun y _ => by split_ifs; exacts [sq_nonneg _, le_rfl]
  have hs : (√P * √Q) ^ 2 = P * Q := by rw [mul_pow, Real.sq_sqrt hP, Real.sq_sqrt hQ]
  have hs0 : 0 ≤ √P * √Q := mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have h0 := e ▸ Finset.sum_nonneg t0
  have hle : R ≤ √P * √Q := by
    rcases hs0.eq_or_lt with h | h
    · -- one of the two has no mass here
      have hPQ : P * Q = 0 := by rw [← hs, ← h]; ring
      have : R = 0 := by
        refine Finset.sum_eq_zero fun y _ => ?_
        split_ifs with hy
        · rcases mul_eq_zero.1 hPQ with h' | h'
          · have : p y = 0 := le_antisymm (h' ▸ le_massOf hp hy) (hp y)
            simp [this]
          · have : q y = 0 := le_antisymm (h' ▸ le_massOf hq hy) (hq y)
            simp [this]
        · rfl
      rw [this]; exact hs0
    · nlinarith
  refine ⟨by rw [← hs]; exact pow_le_pow_left₀ hR hle 2, fun h y hy => ?_⟩
  have hge : √P * √Q ≤ R := by rw [← hs] at h; exact (pow_le_pow_iff_left₀ hs0 hR two_ne_zero).1 h
  have hz : ∑ y, (if y ∈ A then (√(p y) * √Q - √(q y) * √P) ^ 2 else 0) = 0 := by
    rw [e, le_antisymm hle hge]; nlinarith
  have := (Finset.sum_eq_zero_iff_of_nonneg t0).1 hz y (Finset.mem_univ y)
  rw [ite_eq_left hy] at this
  have := sub_eq_zero.1 (pow_eq_zero_iff two_ne_zero |>.1 this)
  have := congrArg (· ^ 2) this
  simpa only [mul_pow, Real.sq_sqrt (hp y), Real.sq_sqrt (hq y), Real.sq_sqrt hP, Real.sq_sqrt hQ] using this

/-- Two best answers are in proportion in every window. -/
lemma best_proportional (hx : ∀ i, x i ∈ W i) (hn : ∀ i, 0 < n i) (hp : PieceBest (fun i => {x i}) W n p) (hq : PieceBest (fun i => {x i}) W n q)
    (hs : ∀ i, 0 < p (x i)) (hs' : ∀ i, 0 < q (x i)) (r : ι) : ∀ y ∈ W r, p y * massOf q (W r) = q y * massOf p (W r) := by
  classical
  by_contra hc
  let g : κ → ℝ := fun y => √(p y) * √(q y)
  have g0 : ∀ y, 0 ≤ g y := fun y => mul_nonneg (Real.sqrt_nonneg _) (Real.sqrt_nonneg _)
  have gx : ∀ i, 0 < g (x i) := fun i => mul_pos (Real.sqrt_pos.2 (hs i)) (Real.sqrt_pos.2 (hs' i))
  have gW : ∀ i, 0 < massOf g (W i) := fun i => (massOf_pos g0).2 ⟨_, hx i, gx i⟩
  have gs : ∀ i, g (x i) ^ 2 = p (x i) * q (x i) := fun i => by rw [mul_pow, Real.sq_sqrt (hp.1 _), Real.sq_sqrt (hq.1 _)]
  have h1 := hp.2.2 g g0 gW
  have h2 := hq.2.2 g g0 gW
  have l0 : 0 ≤ pieceLik (fun i => {x i}) W n g := Finset.prod_nonneg fun i _ => Real.rpow_nonneg (div_nonneg (massOf_nonneg g0 _) (massOf_nonneg g0 _)) _
  have e1 : pieceLik (fun i => {x i}) W n p * pieceLik (fun i => {x i}) W n q = ∏ i, (p (x i) * q (x i) / (massOf p (W i) * massOf q (W i))) ^ n i := by
    rw [pieceLik, pieceLik, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [massOf_single, massOf_single, ← Real.mul_rpow (div_pos (hs i) (hp.2.1 i)).le (div_pos (hs' i) (hq.2.1 i)).le, div_mul_div_comm]
  have e2 : pieceLik (fun i => {x i}) W n g * pieceLik (fun i => {x i}) W n g = ∏ i, (p (x i) * q (x i) / massOf g (W i) ^ 2) ^ n i := by
    rw [pieceLik, ← Finset.prod_mul_distrib]
    refine Finset.prod_congr rfl fun i _ => ?_
    rw [massOf_single, ← Real.mul_rpow (div_pos (gx i) (gW i)).le (div_pos (gx i) (gW i)).le, div_mul_div_comm, ← sq, ← sq, gs]
  have h3 := mul_le_mul h1 h2 l0 (l0.trans h1)
  rw [e1, e2] at h3
  refine absurd h3 (not_le.2 (Finset.prod_lt_prod₀ (fun i _ => ?_) (fun i _ => ?_) ⟨r, Finset.mem_univ r, ?_⟩))
  · exact Real.rpow_pos_of_pos (div_pos (mul_pos (hs i) (hs' i)) (mul_pos (hp.2.1 i) (hq.2.1 i))) _
  · exact Real.rpow_le_rpow (div_pos (mul_pos (hs i) (hs' i)) (mul_pos (hp.2.1 i) (hq.2.1 i))).le
      (div_le_div_of_nonneg_left (mul_pos (hs i) (hs' i)).le (pow_pos (gW i) 2) (geometric_mean hp.1 hq.1 _).1) (hn i).le
  · refine Real.rpow_lt_rpow (div_pos (mul_pos (hs r) (hs' r)) (mul_pos (hp.2.1 r) (hq.2.1 r))).le ?_ (hn r)
    refine div_lt_div_of_pos_left (mul_pos (hs r) (hs' r)) (pow_pos (gW r) 2) (not_le.1 fun h => hc ?_)
    exact (geometric_mean hp.1 hq.1 _).2 h

/-- So they are in proportion in a block. -/
lemma best_proportional_block (hx : ∀ i, x i ∈ W i) (hn : ∀ i, 0 < n i) (hp : PieceBest (fun i => {x i}) W n p) (hq : PieceBest (fun i => {x i}) W n q)
    (hs : ∀ i, 0 < p (x i)) (hs' : ∀ i, 0 < q (x i)) {i j : ι} (h : Joined x W i j) : p (x i) / q (x i) = p (x j) / q (x j) := by
  induction h with
  | refl => rfl
  | @tail b c _ hbc ih =>
    obtain ⟨k, h1, h2⟩ := hbc
    have a := best_proportional hx hn hp hq hs hs' k _ h1
    have b' := best_proportional hx hn hp hq hs hs' k _ h2
    have hQ := hq.2.1 k
    have r : ∀ {u}, 0 < q u → p u * massOf q (W k) = q u * massOf p (W k) → p u / q u = massOf p (W k) / massOf q (W k) := fun {u} hu h => by
      rw [div_eq_div_iff hu.ne' hQ.ne', h, mul_comm]
    rw [ih, r (hs' b) a, r (hs' c) b']

end Pieces

/-! ## Any distribution -/

section Measures

variable {X : Type*} [MeasurableSpace X] {x : ι → X} {W : ι → Set X} {n : ι → ℝ} {P Q : Measure X}

/-- The page's condition: in every block, every closed set of failures that is not empty meets every window of the block. (The block is that of the failure `i`.) -/
def BlockCondition (x : ι → X) (W : ι → Set X) : Prop :=
  ∀ (i : ι) (A : Set X), A.Nonempty → (∀ a ∈ A, ∃ j, x j = a ∧ Joined x W i j) → ClosedSet (fun i => {x i}) W A →
    ∀ k, Joined x W i k → (W k ∩ A).Nonempty

omit [Fintype ι] [MeasurableSpace X] in
lemma Joined.symm {i j : ι} (h : Joined x W i j) : Joined x W j i := by
  induction h with
  | refl => exact .refl
  | tail _ hbc ih => obtain ⟨k, h1, h2⟩ := hbc; exact .head ⟨k, h2, h1⟩ ih

variable {T : Finset X}

omit [Fintype ι] [MeasurableSpace X] in
lemma point_mem (hT : IsPieces (fun i => {x i}) W T) (i : ι) : x i ∈ T := by
  obtain ⟨z, hz, e⟩ := hT.covers (x i) ⟨i, rfl⟩
  have : z = x i := (piece_iff e i).1.1 rfl
  exact this ▸ hz

omit [Fintype ι] [MeasurableSpace X] in
lemma joined_on (hT : IsPieces (fun i => {x i}) W T) {i j : ι} (h : Joined x W i j) :
    Joined (fun i => (⟨x i, point_mem hT i⟩ : T)) (on T W) i j := by
  induction h with
  | refl => exact .refl
  | tail _ hbc ih => obtain ⟨k, h1, h2⟩ := hbc; exact ih.tail ⟨k, h1, h2⟩

omit [Fintype ι] [MeasurableSpace X] in
lemma on_single (hT : IsPieces (fun i => {x i}) W T) : on T (fun i => {x i}) = fun i => {(⟨x i, point_mem hT i⟩ : T)} := by
  ext i y; simp [Subtype.ext_iff]

lemma pieceMass_point [IsFiniteMeasure P] (h : IsWindows (fun i => {x i}) W n) (hT : IsPieces (fun i => {x i}) W T) (i : ι) :
    pieceMass (fun i => {x i}) W T P ⟨x i, point_mem hT i⟩ = P.real {x i} := by
  rw [← pieceMass_S h hT i, on_single hT, massOf_single]

/-- **Theorem 11**, when there is a best answer. -/
theorem exact_windowBest_iff [Nonempty ι] (h : IsWindows (fun i => {x i}) W n) : (∃ P, WindowBest (fun i => {x i}) W n P) ↔ BlockCondition x W := by
  classical
  obtain ⟨T, hT⟩ := exists_pieces (fun i => {x i}) W
  have hx : ∀ i, x i ∈ W i := fun i => h.sub i rfl
  let x' : ι → T := fun i => ⟨x i, point_mem hT i⟩
  constructor
  · rintro ⟨P, hP⟩ i A ⟨a, ha⟩ hA hcl k hk
    by_contra hne
    have := hP.1
    have hpos := windowLik_support h (hP.lik_pos h)
    have hp := hP.pieces h hT
    rw [on_single hT] at hp
    have hs : ∀ i, 0 < pieceMass (fun i => {x i}) W T P (x' i) := fun i => (pieceMass_point (P := P) h hT i).symm ▸ hpos i
    obtain ⟨j, rfl, hj⟩ := hA a ha
    have hkA : x k ∉ A := fun h' => hne ⟨x k, hx k, h'⟩
    have hcl' : ClosedSet (fun i => {x' i}) (on T W) {y | (y : X) ∈ A} := by
      rintro l ⟨y, hy, hyA⟩
      obtain ⟨z, rfl, hz⟩ := hcl l ⟨y, hy, hyA⟩
      exact ⟨x' l, rfl, hz⟩
    obtain ⟨r, u, v, h1, h2, h3, h4⟩ := exists_crossing (x := x') (W := on T W) (A := {y | (y : X) ∈ A}) (joined_on hT (hj.symm.trans hk)) ha hkA
    have hr : x' r ∈ {y : T | (y : X) ∈ A} := by obtain ⟨z, rfl, hz⟩ := hcl' r ⟨_, h1, h3⟩; exact hz
    obtain ⟨q, q0, qW, hlt⟩ := better_of_closed (n := n) (x := x') (W := on T W) hx h.n_pos hp.1 hs hcl' hr h2 h4 (hs v)
    exact absurd (hp.2.2 q q0 qW) (not_le.2 hlt)
  · intro hB
    let b : T → Set ι := fun y => {j | ∃ i, x i = y ∧ Joined x W i j}
    let c : ι → Set ι := fun i => {j | Joined x W i j}
    obtain ⟨p, hp, -⟩ := exists_pieceBest (S := on T fun i => {x i}) (W := on T W) (n := n) (b := b) (c := c) (fun i y hy => h.sub i hy)
      (on_nonempty h hT) h.n_pos (by
        intro i y hy
        ext j
        constructor
        · rintro ⟨k, hk, hkj⟩
          exact .head ⟨i, hx i, by rw [hk]; exact hy⟩ hkj
        · intro hij
          obtain ⟨k, hk⟩ := hT.inside y y.2
          exact ⟨k, hk.symm, .head ⟨i, by rw [← show (y : X) = x k from hk]; exact hy, hx i⟩ hij⟩) (fun y => hT.inside y y.2) (by
        rintro i A ⟨y, hy⟩ hAb hcl
        obtain ⟨z, hz, w, hw, rfl⟩ := hB i {a | ∃ y : T, y ∈ A ∧ (y : X) = a} ⟨y, y, hy, rfl⟩ (by
            rintro _ ⟨y, hy, rfl⟩
            obtain ⟨j, hj⟩ := hT.inside y y.2
            have : j ∈ b y := ⟨j, hj.symm, .refl⟩
            rw [hAb y hy] at this
            exact ⟨j, hj.symm, this⟩) (by
            rintro k ⟨_, hk, y, hy, rfl⟩
            obtain ⟨z, hz, hzA⟩ := hcl k ⟨y, hk, hy⟩
            exact ⟨z, hz, z, hzA, rfl⟩) i .refl
        exact ⟨w, hz, hw⟩)
    obtain ⟨P, hP, -⟩ := hp.measure h hT
    exact ⟨P, hP⟩

/-- **Theorem 11**, one block: any two best answers are in proportion at the failures. -/
theorem exact_proportional [Nonempty ι] (h : IsWindows (fun i => {x i}) W n) (hP : WindowBest (fun i => {x i}) W n P)
    (hQ : WindowBest (fun i => {x i}) W n Q) {i j : ι} (hij : Joined x W i j) : P.real {x i} * Q.real {x j} = P.real {x j} * Q.real {x i} := by
  obtain ⟨T, hT⟩ := exists_pieces (fun i => {x i}) W
  have := hP.1; have := hQ.1
  have hs := windowLik_support h (hP.lik_pos h)
  have hs' := windowLik_support h (hQ.lik_pos h)
  have hp := hP.pieces h hT
  have hq := hQ.pieces h hT
  rw [on_single hT] at hp hq
  have := best_proportional_block (x := fun i => (⟨x i, point_mem hT i⟩ : T)) (fun i => h.sub i rfl) h.n_pos hp hq
    (fun i => (pieceMass_point (P := P) h hT i).symm ▸ hs i) (fun i => (pieceMass_point (P := Q) h hT i).symm ▸ hs' i) (joined_on hT hij)
  rwa [pieceMass_point h hT, pieceMass_point h hT, pieceMass_point h hT, pieceMass_point h hT, div_eq_div_iff (hs' i).ne' (hs' j).ne'] at this

lemma real_range [IsFiniteMeasure P] (h : IsWindows (fun i => {x i}) W n) : P.real (range x) = ∑ y ∈ (Set.toFinite (range x)).toFinset, P.real {y} := by
  classical
  have e : range x = ⋃ y ∈ (Set.toFinite (range x)).toFinset, {y} := by ext y; simp
  conv_lhs => rw [e]
  refine measureReal_biUnion_finset (fun y _ z _ hyz => Set.disjoint_singleton.2 hyz) fun y hy => ?_
  obtain ⟨i, rfl⟩ : y ∈ range x := by simpa using hy
  exact h.measS i

/-- **Theorem 11**: of the best answers with all their mass at the failures there is only one exactly when there is one block. -/
theorem exact_unique_iff [Nonempty ι] (h : IsWindows (fun i => {x i}) W n) (hB : ∃ P, WindowBest (fun i => {x i}) W n P) :
    (∀ P Q, WindowBest (fun i => {x i}) W n P → WindowBest (fun i => {x i}) W n Q → P.real (range x) = 1 → Q.real (range x) = 1 →
      ∀ i, P.real {x i} = Q.real {x i}) ↔ ∀ i j, Joined x W i j := by
  classical
  constructor
  · intro hU i j
    by_contra hij
    obtain ⟨T, hT⟩ := exists_pieces (fun i => {x i}) W
    obtain ⟨P, hP⟩ := hB
    have := hP.1
    have hpos := windowLik_support h (hP.lik_pos h)
    have hx : ∀ i, x i ∈ W i := fun i => h.sub i rfl
    let x' : ι → T := fun i => ⟨x i, point_mem hT i⟩
    set p := pieceMass (fun i => {x i}) W T P
    have hp : PieceBest (on T fun i => {x i}) (on T W) n p := hP.pieces h hT
    have hs : ∀ i, 0 < p (x' i) := fun i => (hpos i).trans_eq (pieceMass_point (P := P) h hT i).symm
    -- twice the mass on the block of `i`
    let B : Set T := {y | ∃ k, x k = y ∧ Joined x W i k}
    have inB : ∀ k, ∀ y ∈ on T W k, (y ∈ B ↔ Joined x W i k) := fun k y hy => by
      constructor
      · rintro ⟨l, hl, hil⟩; exact hil.tail ⟨k, by rw [hl]; exact hy, hx k⟩
      · intro hik
        obtain ⟨l, hl⟩ := hT.inside y y.2
        exact ⟨l, hl.symm, hik.tail ⟨k, hx k, by rw [← show (y : X) = x l from hl]; exact hy⟩⟩
    let q : T → ℝ := fun y => (if y ∈ B then 2 else 1) * p y
    have q0 : ∀ y, 0 ≤ q y := fun y => mul_nonneg (by split_ifs <;> norm_num) (hp.1 y)
    have hsc : ∀ k, ∀ y ∈ on T W k, q y = (if Joined x W i k then 2 else 1) * p y := fun k y hy => by simp only [q, inB k y hy]
    have hq : PieceBest (on T fun i => {x i}) (on T W) n q := by
      refine ⟨q0, fun k => ?_, fun r hr hrW => ?_⟩
      · rw [massOf_scale (hsc k)]; exact mul_pos (by split_ifs <;> norm_num) (hp.2.1 k)
      · rw [pieceLik_scale (p := p) (fun k y hy => h.sub k hy) (fun k => by split_ifs <;> norm_num) hsc]
        exact hp.2.2 r hr hrW
    obtain ⟨P1, h1, m1⟩ := hp.measure h hT
    obtain ⟨Q1, h2, m2⟩ := hq.measure h hT
    have hr : MeasurableSet (range x) := by rw [← iUnion_singleton_eq_range]; exact MeasurableSet.iUnion h.measS
    have full : ∀ r : T → ℝ, massOf r {y : T | (y : X) ∈ range x} = ∑ y, r y := fun r => Finset.sum_congr rfl fun y _ => by
      obtain ⟨l, hl⟩ := hT.inside y y.2
      exact ite_eq_left ⟨l, hl.symm⟩
    have at_i : ∀ r : T → ℝ, massOf r {y : T | (y : X) ∈ ({x i} : Set X)} = r (x' i) := fun r => by
      rw [← massOf_single r (x' i)]; congr 1; ext y; simp [x', Subtype.ext_iff]
    have sp : 0 < ∑ y, p y := Finset.sum_pos' (fun y _ => hp.1 y) ⟨x' i, Finset.mem_univ _, hs i⟩
    have sq : 0 < ∑ y, q y := Finset.sum_pos' (fun y _ => q0 y) ⟨x' i, Finset.mem_univ _, mul_pos (by split_ifs <;> norm_num) (hs i)⟩
    have := hU P1 Q1 h1 h2 (by rw [m1 _ hr, full, inv_mul_cancel₀ sp.ne']) (by rw [m2 _ hr, full, inv_mul_cancel₀ sq.ne']) i
    rw [m1 _ (h.measS i), m2 _ (h.measS i), at_i, at_i] at this
    have hqi : q (x' i) = 2 * p (x' i) := by simp only [q]; rw [ite_eq_left ⟨i, rfl, .refl⟩]
    have hlt : ∑ y, q y < 2 * ∑ y, p y := by
      rw [Finset.mul_sum]
      refine Finset.sum_lt_sum (fun y _ => mul_le_mul_of_nonneg_right (by split_ifs <;> norm_num) (hp.1 y)) ⟨x' j, Finset.mem_univ _, ?_⟩
      have : x' j ∉ B := fun h' => hij ((inB j _ (hx j)).1 h')
      simp only [q]; rw [ite_eq_right this]; linarith [hs j]
    rw [hqi, inv_mul_eq_div, inv_mul_eq_div, div_eq_div_iff sp.ne' sq.ne'] at this
    nlinarith [hs i, mul_lt_mul_of_pos_left hlt (hs i)]
  · intro hJ P Q hP hQ hP1 hQ1 i
    have := hP.1; have := hQ.1
    have key : P.real {x i} * Q.real (range x) = P.real (range x) * Q.real {x i} := by
      rw [real_range h, real_range h, Finset.mul_sum, Finset.sum_mul]
      refine Finset.sum_congr rfl fun y hy => ?_
      obtain ⟨j, rfl⟩ : y ∈ range x := by simpa using hy
      exact exact_proportional h hP hQ (hJ i j)
    rwa [hP1, hQ1, mul_one, one_mul] at key

end Measures

end Surpyval.NP

#print axioms Surpyval.NP.exact_windowBest_iff
#print axioms Surpyval.NP.exact_proportional
#print axioms Surpyval.NP.exact_unique_iff
