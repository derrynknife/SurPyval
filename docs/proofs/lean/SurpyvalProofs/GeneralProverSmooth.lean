import SurpyvalProofs.GeneralProverRanges

/-!
# Where the ranges of the slopes have two ends the formula is smooth

Lemma 5 (a) of `docs/proofs/general_prover.rst`. `W` is a set of parameters, and no two points of `X`, the box, differ in another. If the ranges of the slopes in these parameters have two ends each, then next to every point of the box, going any way in these parameters (out of the box too), the formula is either the same infinity throughout (`Same`), or a
number, continuous, with slopes in every direction that the ranges hold (`Fine`). And if the ranges of the second derivatives have two ends as well, these slopes have slopes themselves, along every line in the box (`Fine₂`): `smooth_there`.
-/

open Set Filter Topology

namespace Surpyval.GeneralProver

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-- The points that differ from `x` in the parameters of `W` alone. -/
def slice (W : Set ι) (x : ι → ℝ) : Set (ι → ℝ) := {y | ∀ i ∉ W, y i = x i}

/-- A direction in the parameters of `W`. -/
def Along (W : Set ι) (v : ι → ℝ) : Prop := ∀ i ∉ W, v i = 0

/-- The same infinity next to every point of the box. -/
def Same (W : Set ι) (X : Set (ι → ℝ)) (f : (ι → ℝ) → EReal) : Prop := ∃ c, (c = ⊤ ∨ c = ⊥) ∧ ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y = c

/-- A number next to every point of the box, continuous, with the slopes `G` there, which the ranges hold. -/
structure Fine (W : Set ι) (X : Set (ι → ℝ)) (f : (ι → ℝ) → EReal) (D : ι → Option Span) (G : (ι → ℝ) → ι → ℝ) : Prop where
  near : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y ≠ ⊤ ∧ f y ≠ ⊥
  cont : ∀ x ∈ X, ContinuousWithinAt (fun y => (f y).toReal) (slice W x) x
  mem : ∀ x ∈ X, ∀ i ∈ W, (ends (D i)).has (G x i)
  der : ∀ x ∈ X, ∀ v, Along W v → HasDerivAt (fun t : ℝ => (f (x + t • v)).toReal) (∑ i, G x i * v i) 0

/-- These slopes have the slopes `K` along every line in the box, which the ranges hold. -/
structure Fine₂ (W : Set ι) (X : Set (ι → ℝ)) (H : ι → ι → Option Span) (G : (ι → ℝ) → ι → ℝ) (K : (ι → ℝ) → ι → ι → ℝ) : Prop where
  mem : ∀ x ∈ X, ∀ i ∈ W, ∀ j ∈ W, (ends (H i j)).has (K x i j)
  der : ∀ x ∈ X, ∀ v, Along W v → ∀ i ∈ W, HasDerivWithinAt (fun t : ℝ => G (x + t • v) i) (∑ j, K x i j * v j) {t | x + t • v ∈ X} 0
  contG : ∀ i ∈ W, ContinuousOn (fun x => G x i) X

/-- They are continuous. -/
def Steady (W : Set ι) (X : Set (ι → ℝ)) (K : (ι → ℝ) → ι → ι → ℝ) : Prop := ∀ i ∈ W, ∀ j ∈ W, ContinuousOn (fun x => K x i j) X

/-- From every point of `X` every parameter of `W` can be moved some way in `X`: so it is in a box, in the parameters in which it has a width (`room_box`). -/
def Room (W : Set ι) (X : Set (ι → ℝ)) : Prop := ∀ x ∈ X, ∀ j ∈ W, UniqueDiffWithinAt ℝ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X} 0

/-- Next to every point of `X` there is one from which every parameter of `W` can be moved some way in `X`. So it is in the turned parameters. -/
def Roomy (W : Set ι) (X : Set (ι → ℝ)) : Prop := X ⊆ closure {x | x ∈ X ∧ ∀ j ∈ W, UniqueDiffWithinAt ℝ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X} 0}

/-- What is shown of every part. -/
def Tame (turn : Prop) (W : Set ι) (X : Set (ι → ℝ)) (f : (ι → ℝ) → EReal) (D : ι → Option Span) (H : ι → ι → Option Span) : Prop :=
  Same W X f ∨ ∃ G, Fine W X f D G ∧ ((Room W X ∨ turn ∧ Roomy W X) → (∀ i ∈ W, ∀ j ∈ W, Ends (H i j)) → ∃ K, Fine₂ W X H G K ∧ (turn → Steady W X K))

variable {W : Set ι} {X : Set (ι → ℝ)} {f g : (ι → ℝ) → EReal} {V U : Span} {D E D' : ι → Option Span} {H K H' : ι → ι → Option Span} {strict turn : Prop}

omit [Fintype ι] [DecidableEq ι] in
lemma self_slice (x : ι → ℝ) : x ∈ slice W x := fun _ _ => rfl

omit [Fintype ι] [DecidableEq ι] in
lemma to_slice (x : ι → ℝ) {v : ι → ℝ} (hv : Along W v) : Tendsto (fun t : ℝ => x + t • v) (𝓝 0) (𝓝[slice W x] x) := by
  refine tendsto_nhdsWithin_iff.mpr ⟨?_, Eventually.of_forall fun t i hi => by simp [hv i hi]⟩
  have : Continuous fun t : ℝ => x + t • v := by fun_prop
  simpa using this.tendsto 0

omit [DecidableEq ι] in
lemma Fine.on {W : Set ι} {X : Set (ι → ℝ)} {f : (ι → ℝ) → EReal} {D : ι → Option Span} {G : (ι → ℝ) → ι → ℝ} (F : Fine W X f D G) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) : ContinuousOn (fun y => (f y).toReal) X := fun x hx => (F.cont x hx).mono fun y hy => one x hx y hy

omit [Fintype ι] [DecidableEq ι] in
lemma at_start (x v : ι → ℝ) : x + (0:ℝ) • v = x := by simp

lemma none_has_zero : (ends none).has ((0:ℝ) : EReal) := ⟨le_rfl, le_rfl⟩

lemma ends_none : Ends none := ⟨EReal.bot_lt_zero, EReal.zero_lt_top⟩

/-- A part does not hang on a parameter in which it has no slope. -/
theorem works_free (h : Works X strict turn f V D H) {i : ι} (hi : D i = none) (x : ι → ℝ) (s : ℝ) : f (Function.update x i s) = f x := by
  induction h with
  | param c m V D hV hD =>
    have z : m i = 0 := by have := (hD i).1; rw [hi] at this; exact EReal.coe_eq_zero.mp (le_antisymm this.2 this.1)
    have e : ∑ j, m j * Function.update x i s j = ∑ j, m j * x j := Finset.sum_congr rfl fun j _ => by
      by_cases h : j = i
      · subst h; rw [z, zero_mul, zero_mul]
      · rw [Function.update_of_ne h]
    simp only [e]
  | const c V hV => rfl
  | sum V' D' H' hf hg hV hD hH i1 i2 => obtain ⟨a, b⟩ := (hD i).1.mp hi; simp only [i1 a, i2 b]
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => obtain ⟨a, b⟩ := (hD i).1.mp hi; simp only [i1 a, i2 b]
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => simp only [i1 ((hD i).1.mp hi)]
  | both hf hg D' H' hD hH two i1 i2 => exact i1 ((hD i).1.mp hi).1

/-- Nor on all of `W`, if it has a slope in none of them. -/
lemma free_slice (h : ∀ i ∈ W, ∀ (x : ι → ℝ) (s : ℝ), f (Function.update x i s) = f x) {x y : ι → ℝ} (hy : y ∈ slice W x) : f y = f x := by
  have key : ∀ s : Finset ι, f (fun i => if i ∈ s then y i else x i) = f x := fun s => by
    induction s using Finset.induction_on with
    | empty => simp
    | insert a s ha ih =>
      have e : (fun i => if i ∈ insert a s then y i else x i) = Function.update (fun i => if i ∈ s then y i else x i) a (y a) := by
        funext i
        by_cases hi : i = a
        · subst hi; simp
        · simp [hi]
      rw [e]
      by_cases hW : a ∈ W
      · rw [h a hW]; exact ih
      · have : y a = (fun i => if i ∈ s then y i else x i) a := by simp [ha, hy a hW]
        rw [this, Function.update_eq_self]; exact ih
  simpa using key Finset.univ

/-- A part with one value on each slice, where 0 is in the ranges. -/
lemma tame_level (lev : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y = f x) (eq : ∀ x ∈ X, ∀ y ∈ X, f y = f x) (z : ∀ i ∈ W, (ends (D i)).has 0) (z₂ : (∀ x ∈ X, f x ≠ ⊤ ∧ f x ≠ ⊥) → ∀ i ∈ W, ∀ j ∈ W, (ends (H i j)).has 0) :
    Tame turn W X f D H := by
  rcases X.eq_empty_or_nonempty with rfl | ⟨x₀, h₀⟩
  · exact Or.inr ⟨fun _ _ => 0, ⟨by simp, by simp, by simp, by simp⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨by simp, by simp, by simp⟩, fun _ => by simp [Steady]⟩⟩
  by_cases inf : f x₀ = ⊤ ∨ f x₀ = ⊥
  · exact Or.inl ⟨f x₀, inf, fun x hx => (lev x hx).mono fun y hy => by rw [hy, eq x₀ h₀ x hx]⟩
  push Not at inf
  refine Or.inr ⟨fun _ _ => 0, ⟨fun x hx => ?_, fun x hx => ?_, fun x _ i hi => z i hi, fun x hx v hv => ?_⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨fun x _ i hi j hj => ?_, fun x _ v _ i _ => ?_, fun _ _ => continuousOn_const⟩, fun _ _ _ _ _ => continuousOn_const⟩⟩
  · exact (lev x hx).mono fun y hy => by rw [hy, eq x₀ h₀ x hx]; exact inf
  · refine (continuousWithinAt_const (b := (f x).toReal)).congr_of_eventuallyEq ((lev x hx).mono fun y hy => by simp only [hy]) rfl
  · simp only [zero_mul, Finset.sum_const_zero]
    refine (hasDerivAt_const (0:ℝ) (f x).toReal).congr_of_eventuallyEq (((to_slice x hv).eventually (lev x hx)).mono fun t ht => by simp only [ht])
  · exact z₂ (fun x hx => by rw [eq x₀ h₀ x hx]; exact inf) i hi j hj
  · simpa using hasDerivWithinAt_const (0:ℝ) _ (0:ℝ)

/-- A part that hangs on none of `W`. -/
lemma tame_free (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) (h : ∀ i ∈ W, ∀ (x : ι → ℝ) (s : ℝ), f (Function.update x i s) = f x) (hD : ∀ i ∈ W, D i = none) (hH : ∀ i ∈ W, ∀ j ∈ W, H i j = none) : Tame turn W X f D H :=
  tame_level (fun x _ => eventually_mem_nhdsWithin.mono fun y hy => free_slice h hy) (fun x hx y hy => free_slice h (one x hx y hy)) (fun i hi => by rw [hD i hi]; exact none_has_zero) fun _ i hi j hj => by rw [hH i hi j hj]; exact none_has_zero

omit [Fintype ι] [DecidableEq ι] in
lemma toReal_plus {a b : EReal} (ha : a ≠ ⊤ ∧ a ≠ ⊥) (hb : b ≠ ⊤ ∧ b ≠ ⊥) : (plus a b).toReal = a.toReal + b.toReal ∧ plus a b ≠ ⊤ ∧ plus a b ≠ ⊥ := by
  lift a to ℝ using ha
  lift b to ℝ using hb
  rw [plus_real]; exact ⟨rfl, EReal.coe_ne_top _, EReal.coe_ne_bot _⟩

omit [Fintype ι] [DecidableEq ι] in
lemma toReal_times {a b : EReal} (ha : a ≠ ⊤ ∧ a ≠ ⊥) (hb : b ≠ ⊤ ∧ b ≠ ⊥) : (a * b).toReal = a.toReal * b.toReal ∧ a * b ≠ ⊤ ∧ a * b ≠ ⊥ := by
  lift a to ℝ using ha
  lift b to ℝ using hb
  rw [← EReal.coe_mul]; exact ⟨rfl, EReal.coe_ne_top _, EReal.coe_ne_bot _⟩

/-- The ends of a sum are those of its parts. -/
lemma sum_ends {s t q : Option Span} (h : SumSpan (ends s) (ends t) (ends q)) (hq : Ends q) : Ends s ∧ Ends t := by
  obtain ⟨q1, q2⟩ := hq
  have a := q1.trans_le h.1
  have b := h.2.trans_lt q2
  refine ⟨⟨bot_lt_iff_ne_bot.mpr fun e => ?_, lt_top_iff_ne_top.mpr fun e => ?_⟩, bot_lt_iff_ne_bot.mpr fun e => ?_, lt_top_iff_ne_top.mpr fun e => ?_⟩
  · rw [e, EReal.bot_add] at a; exact lt_irrefl _ a
  · rw [e, top_plus] at b; exact lt_irrefl _ b
  · rw [e, EReal.add_bot] at a; exact lt_irrefl _ a
  · rw [e, plus_top] at b; exact lt_irrefl _ b

/-- **A sum.** -/
lemma tame_sum (hf : Tame turn W X f D H) (hg : Tame turn W X g E K) (hD : ∀ i, SumOf (D i) (E i) (D' i)) (hH : ∀ i j, SumOf (H i j) (K i j) (H' i j)) : Tame turn W X (fun x => plus (f x) (g x)) D' H' := by
  rcases hf with ⟨c, hc, ff⟩ | ⟨G, F, F2⟩ <;> rcases hg with ⟨c', hc', gg⟩ | ⟨G', F', F2'⟩
  · refine Or.inl ⟨plus c c', ?_, fun x hx => ((ff x hx).and (gg x hx)).mono fun y hy => by simp only [hy.1, hy.2]⟩
    rcases hc with rfl | rfl <;> rcases hc' with rfl | rfl <;> simp [plus_top, top_plus, plus_bot]
  · refine Or.inl ⟨c, hc, fun x hx => ((ff x hx).and (F'.near x hx)).mono fun y hy => ?_⟩
    simp only [hy.1]
    rcases hc with rfl | rfl
    · exact top_plus _
    · rw [plus_comm]; exact plus_bot hy.2.1
  · refine Or.inl ⟨c', hc', fun x hx => ((gg x hx).and (F.near x hx)).mono fun y hy => ?_⟩
    simp only [hy.1]
    rcases hc' with rfl | rfl
    · exact plus_top _
    · exact plus_bot hy.2.1
  · have nr := fun x hx => (F.near x hx).and (F'.near x hx)
    refine Or.inr ⟨fun x i => G x i + G' x i, ⟨fun x hx => (nr x hx).mono fun y hy => (toReal_plus hy.1 hy.2).2, fun x hx => ?_, fun x hx i hi => ?_, fun x hx v hv => ?_⟩, fun rm h2 => ?_⟩
    · exact ((F.cont x hx).add (F'.cont x hx)).congr_of_eventuallyEq ((nr x hx).mono fun y hy => (toReal_plus hy.1 hy.2).1) (toReal_plus ((nr x hx).self_of_nhdsWithin (self_slice x)).1 ((nr x hx).self_of_nhdsWithin (self_slice x)).2).1
    · have := sum_holds (hD i).2.1 (F.mem x hx i hi) (F'.mem x hx i hi)
      rwa [plus_real] at this
    · refine (((F.der x hx v hv).add (F'.der x hx v hv)).congr_deriv ?_).congr_of_eventuallyEq (((to_slice x hv).eventually (nr x hx)).mono fun t ht => (toReal_plus ht.1 ht.2).1)
      simp only [add_mul, Finset.sum_add_distrib]
    · obtain ⟨M, m, sm⟩ := F2 rm fun i hi j hj => (sum_ends (hH i j).2.1 (h2 i hi j hj)).1
      obtain ⟨M', m', sm'⟩ := F2' rm fun i hi j hj => (sum_ends (hH i j).2.1 (h2 i hi j hj)).2
      refine ⟨fun x i j => M x i j + M' x i j, ⟨fun x hx i hi j hj => ?_, fun x hx v hv i hi => ?_, fun i hi => (m.contG i hi).add (m'.contG i hi)⟩, fun t i hi j hj => (sm t i hi j hj).add (sm' t i hi j hj)⟩
      · have := sum_holds (hH i j).2.1 (m.mem x hx i hi j hj) (m'.mem x hx i hi j hj)
        rwa [plus_real] at this
      · refine ((m.der x hx v hv i hi).add (m'.der x hx v hv i hi)).congr_deriv ?_
        simp only [add_mul, Finset.sum_add_distrib]

omit [DecidableEq ι] in
/-- With no slope in a parameter there is no second derivative in it. -/
lemma none_bends (h : Works X strict turn f V D H) {i : ι} (hi : D i = none) (j : ι) : H i j = none ∧ H j i = none := by
  induction h with
  | param c m V D hV hD => exact ⟨rfl, rfl⟩
  | const c V hV => exact ⟨rfl, rfl⟩
  | sum V' D' H' hf hg hV hD hH i1 i2 =>
    obtain ⟨a, b⟩ := (hD i).1.mp hi
    exact ⟨(hH i j).1.mpr ⟨(i1 a).1, (i2 b).1⟩, (hH j i).1.mpr ⟨(i1 a).2, (i2 b).2⟩⟩
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 =>
    obtain ⟨a, b⟩ := (hD i).1.mp hi
    exact ⟨(hH i j).1.mpr ⟨(i1 a).1, (i2 b).1, Or.inl a, Or.inr b⟩, (hH j i).1.mpr ⟨(i1 a).2, (i2 b).2, Or.inr b, Or.inl a⟩⟩
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 =>
    have a := (hD i).1.mp hi
    exact ⟨(hH i j).1.mpr ⟨(i1 a).1, Or.inl a⟩, (hH j i).1.mpr ⟨(i1 a).2, Or.inr a⟩⟩
  | both hf hg D' H' hD hH two i1 i2 =>
    obtain ⟨a, b⟩ := (hD i).1.mp hi
    exact ⟨(hH i j).1.mpr ⟨(i1 a).1, (i2 b).1⟩, (hH j i).1.mpr ⟨(i1 a).2, (i2 b).2⟩⟩

omit [DecidableEq ι] in
lemma none_or_alive (h : Works X strict turn f V D H) (i j : ι) : Alive (H i j) := by
  induction h with
  | param c m V D hV hD => intro T hT; exact absurd hT (by simp)
  | const c V hV => intro T hT; exact absurd hT (by simp)
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact (hH i j).2.2
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => exact (hH i j).2.2
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact (hH i j).2.2
  | both hf hg D' H' hD hH two i1 i2 => exact (hH i j).2.2

omit [Fintype ι] [DecidableEq ι] in
/-- An infinite number times one that is not 0. -/
lemma far_times {a u : EReal} (ha : a = ⊤ ∨ a = ⊥) (hu : u ≠ 0) : a * u = ⊤ ∨ a * u = ⊥ := by
  rcases ha with rfl | rfl <;> rcases lt_or_gt_of_ne hu with h | h
  · exact Or.inr (EReal.top_mul_of_neg h)
  · exact Or.inl (EReal.top_mul_of_pos h)
  · exact Or.inl (EReal.bot_mul_of_neg h)
  · exact Or.inr (EReal.bot_mul_of_pos h)

omit [Fintype ι] [DecidableEq ι] in
/-- A range has two ends if no infinite number of it is possible. -/
lemma two_ends {S : Span} {a : EReal} (ha : S.has a) (h : ∀ s, S.has s → ¬(s = ⊤ ∨ s = ⊥)) : S.Bounded :=
  ⟨bot_lt_iff_ne_bot.mpr fun e => h _ (Span.has_lo ha) (Or.inr e), lt_top_iff_ne_top.mpr fun e => h _ (Span.has_hi ha) (Or.inl e)⟩

omit [Fintype ι] [DecidableEq ι] in
lemma not_far {Q : Span} (hQ : Q.Bounded) {a b : EReal} (h1 : Q.lo ≤ a + b) (h2 : plus a b ≤ Q.hi) : ¬(a = ⊤ ∨ a = ⊥) ∧ ¬(b = ⊤ ∨ b = ⊥) := by
  have k1 := hQ.1.trans_le h1
  have k2 := h2.trans_lt hQ.2
  refine ⟨?_, ?_⟩ <;> rintro (rfl | rfl)
  · rw [top_plus] at k2; exact lt_irrefl _ k2
  · rw [EReal.bot_add] at k1; exact lt_irrefl _ k1
  · rw [plus_top] at k2; exact lt_irrefl _ k2
  · rw [EReal.add_bot] at k1; exact lt_irrefl _ k1

omit [Fintype ι] [DecidableEq ι] in
lemma mul_ends {S T Q : Span} (h : MulSpan V U S T Q) (hQ : Q.Bounded) {s u v t : EReal} (hs : S.has s) (hu : U.has u) (u0 : u ≠ 0) (hv : V.has v) (ht : T.has t) : S.Bounded :=
  two_ends hs fun s' hs' far => (not_far hQ (h s' u v t hs' hu hv ht).1 (h s' u v t hs' hu hv ht).2).1 (far_times far u0)

omit [Fintype ι] [DecidableEq ι] in
lemma is_real {a : EReal} (h : a ≠ ⊤ ∧ a ≠ ⊥) : ((a.toReal : ℝ) : EReal) = a := EReal.coe_toReal h.1 h.2

omit [DecidableEq ι] in
/-- Infinite times a number of one sign. -/
lemma same_times {G : (ι → ℝ) → ι → ℝ} {c : EReal} (vf : ∀ x ∈ X, V.has (f x)) (vg : ∀ x ∈ X, U.has (g x)) (j : ¬Jump V U) (hc : c = ⊤ ∨ c = ⊥) (ff : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, f y = c) (F : Fine W X g E G) {x₀ : ι → ℝ} (h₀ : x₀ ∈ X) :
    Same W X fun x => f x * g x := by
  have fc : ∀ x ∈ X, f x = c := fun x hx => (ff x hx).self_of_nhdsWithin (self_slice x)
  have u0 : ¬U.has 0 := fun h => j (Or.inr ⟨h, by have := vf x₀ h₀; rw [fc x₀ h₀] at this; rcases hc with rfl | rfl <;> tauto⟩)
  have sg : ∀ x ∈ X, (0 < g x ∧ 0 < g x₀) ∨ (g x < 0 ∧ g x₀ < 0) := fun x hx => one_sign u0 (vg x hx) (vg x₀ h₀)
  refine ⟨c * g x₀, far_times hc fun e => u0 (e ▸ vg x₀ h₀), fun x hx => ?_⟩
  have gx : g x ≠ ⊤ ∧ g x ≠ ⊥ := (F.near x hx).self_of_nhdsWithin (self_slice x)
  rcases sg x hx with ⟨a, b⟩ | ⟨a, b⟩
  · have p : 0 < (g x).toReal := by rw [← is_real gx] at a; exact_mod_cast a
    filter_upwards [ff x hx, F.near x hx, (F.cont x hx).eventually (lt_mem_nhds p)] with y h1 h2 h3
    have : 0 < g y := by rw [← is_real h2]; exact_mod_cast h3
    rw [h1]; rcases hc with rfl | rfl
    · rw [EReal.top_mul_of_pos this, EReal.top_mul_of_pos b]
    · rw [EReal.bot_mul_of_pos this, EReal.bot_mul_of_pos b]
  · have p : (g x).toReal < 0 := by rw [← is_real gx] at a; exact_mod_cast a
    filter_upwards [ff x hx, F.near x hx, (F.cont x hx).eventually (gt_mem_nhds p)] with y h1 h2 h3
    have : g y < 0 := by rw [← is_real h2]; exact_mod_cast h3
    rw [h1]; rcases hc with rfl | rfl
    · rw [EReal.top_mul_of_neg this, EReal.top_mul_of_neg b]
    · rw [EReal.bot_mul_of_neg this, EReal.bot_mul_of_neg b]

/-- The slopes of a product. -/
noncomputable def mulSlope (f g : (ι → ℝ) → EReal) (G G' : (ι → ℝ) → ι → ℝ) (x : ι → ℝ) (i : ι) : ℝ := G x i * (g x).toReal + (f x).toReal * G' x i

omit [DecidableEq ι] in
lemma fine_mul {G G' : (ι → ℝ) → ι → ℝ} (vf : ∀ x ∈ X, V.has (f x)) (vg : ∀ x ∈ X, U.has (g x)) (F : Fine W X f D G) (F' : Fine W X g E G') (hD : ∀ i, MulSpan V U (ends (D i)) (ends (E i)) (ends (D' i))) : Fine W X (fun x => f x * g x) D' (mulSlope f g G G') := by
  have nr := fun x hx => (F.near x hx).and (F'.near x hx)
  have at_x := fun x hx => (nr x hx).self_of_nhdsWithin (self_slice x)
  refine ⟨fun x hx => (nr x hx).mono fun y hy => (toReal_times hy.1 hy.2).2, fun x hx => ?_, fun x hx i hi => ?_, fun x hx v hv => ?_⟩
  · exact ((F.cont x hx).mul (F'.cont x hx)).congr_of_eventuallyEq ((nr x hx).mono fun y hy => (toReal_times hy.1 hy.2).1) (toReal_times (at_x x hx).1 (at_x x hx).2).1
  · have := hD i _ _ _ _ (F.mem x hx i hi) (vg x hx) (vf x hx) (F'.mem x hx i hi)
    rw [← is_real (at_x x hx).1, ← is_real (at_x x hx).2, ← EReal.coe_mul, ← EReal.coe_mul, plus_real, ← EReal.coe_add] at this
    exact this
  · have e : (fun t : ℝ => (f (x + t • v) * g (x + t • v)).toReal) =ᶠ[𝓝 0] fun t => (f (x + t • v)).toReal * (g (x + t • v)).toReal := ((to_slice x hv).eventually (nr x hx)).mono fun t ht => (toReal_times ht.1 ht.2).1
    have d := (F.der x hx v hv).mul (F'.der x hx v hv)
    rw [at_start] at d
    refine (d.congr_deriv ?_).congr_of_eventuallyEq e
    simp only [mulSlope, add_mul, Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
    congr 1 <;> exact Finset.sum_congr rfl fun i _ => by ring

omit [DecidableEq ι] in
lemma fine₂_mul (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) {G G' : (ι → ℝ) → ι → ℝ} {M M' : (ι → ℝ) → ι → ι → ℝ} (vf : ∀ x ∈ X, V.has (f x)) (vg : ∀ x ∈ X, U.has (g x)) (F : Fine W X f D G) (F' : Fine W X g E G') (m : Fine₂ W X H G M) (m' : Fine₂ W X K G' M')
    (hH : ∀ i j, Mul2Span V U (H i j) (K i j) (D i) (E j) (D j) (E i) (H' i j)) :
    Fine₂ W X H' (mulSlope f g G G') fun x i j => M x i j * (g x).toReal + (G x i * G' x j + G x j * G' x i) + (f x).toReal * M' x i j := by
  refine ⟨fun x hx i hi j hj => ?_, fun x hx v hv i hi => ?_, fun i hi => ((m.contG i hi).mul (F'.on one)).add ((F.on one).mul (m'.contG i hi))⟩
  · have a1 := (F.near x hx).self_of_nhdsWithin (self_slice x)
    have a2 := (F'.near x hx).self_of_nhdsWithin (self_slice x)
    have := hH i j _ _ _ _ _ _ _ _ (m.mem x hx i hi j hj) (vg x hx) (F.mem x hx i hi) (F'.mem x hx j hj) (F.mem x hx j hj) (F'.mem x hx i hi) (vf x hx) (m'.mem x hx i hi j hj)
    rw [← is_real a1, ← is_real a2] at this
    simp only [← EReal.coe_mul, plus_real, ← EReal.coe_add] at this
    exact this
  · have d1 := (m.der x hx v hv i hi).mul (F'.der x hx v hv).hasDerivWithinAt
    have d2 := ((F.der x hx v hv).hasDerivWithinAt).mul (m'.der x hx v hv i hi)
    rw [at_start] at d1 d2
    refine (d1.add d2).congr_deriv ?_
    have e1 : ∀ a b c d a' b' c' d' : ℝ, a = a' → b = b' → c = c' → d = d' → a + b + (c + d) = a' + (b' + c') + d' := fun a b c d a' b' c' d' h1 h2 h3 h4 => by rw [h1, h2, h3, h4]; ring
    simp only [add_mul, Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
    exact e1 _ _ _ _ _ _ _ _ (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring) (Finset.sum_congr rfl fun j _ => by ring)

/-- **A product.** -/
lemma tame_mul {V' : Span} (wf : Works X strict turn f V D H) (wg : Works X strict turn g U E K) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) (hf : (∀ i ∈ W, Ends (D i)) → Tame turn W X f D H) (hg : (∀ i ∈ W, Ends (E i)) → Tame turn W X g E K)
    (zf : (∀ a, V.has a → a = 0) → ∀ i, D i = none) (zg : (∀ a, U.has a → a = 0) → ∀ i, E i = none)
    (hD : ∀ i, (D' i = none ↔ D i = none ∧ E i = none) ∧ MulSpan V U (ends (D i)) (ends (E i)) (ends (D' i)) ∧ Alive (D' i)) (jD : Jump V U → (∀ a, V.has a → a = 0) ∨ (∀ a, U.has a → a = 0) ∨ ∀ i, D' i = none ∨ D' i = some Span.all)
    (hH : ∀ i j, (H' i j = none ↔ H i j = none ∧ K i j = none ∧ (D i = none ∨ E j = none) ∧ (D j = none ∨ E i = none)) ∧ Mul2Span V U (H i j) (K i j) (D i) (E j) (D j) (E i) (H' i j) ∧ Alive (H' i j))
    (hE : ∀ i ∈ W, Ends (D' i)) (w' : Works X strict turn (fun x => f x * g x) V' D' H') : Tame turn W X (fun x => f x * g x) D' H' := by
  rcases X.eq_empty_or_nonempty with rfl | ⟨x₀, h₀⟩
  · exact Or.inr ⟨fun _ _ => 0, ⟨by simp, by simp, by simp, by simp⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨by simp, by simp, by simp⟩, fun _ => by simp [Steady]⟩⟩
  have vf := ranges_hold_value wf
  have vg := ranges_hold_value wg
  obtain ⟨dn, hdn⟩ : ∃ dn : ι → EReal, ∀ i, (ends (D i)).has (dn i) := ⟨fun i => (ends_some (works_alive wf i)).choose, fun i => (ends_some (works_alive wf i)).choose_spec⟩
  obtain ⟨en, hen⟩ : ∃ en : ι → EReal, ∀ i, (ends (E i)).has (en i) := ⟨fun i => (ends_some (works_alive wg i)).choose, fun i => (ends_some (works_alive wg i)).choose_spec⟩
  have hz : (ends none).has 0 := ⟨le_rfl, le_rfl⟩
  -- a factor that is 0
  by_cases z1 : ∀ a, V.has a → a = 0
  · have no := zf z1
    have f0 : ∀ x ∈ X, f x = 0 := fun x hx => z1 _ (vf x hx)
    refine tame_level (fun x hx => eventually_mem_nhdsWithin.mono fun y hy => ?_) (fun x hx y hy => by rw [f0 x hx, f0 y hy, zero_mul, zero_mul]) (fun i hi => ?_) fun _ i hi j hj => ?_
    · rw [free_slice (fun i _ => works_free wf (no i)) hy, f0 x hx, zero_mul, zero_mul]
    · have := (hD i).2.1 0 (g x₀) (f x₀) (en i) (by rw [no i]; exact hz) (vg x₀ h₀) (vf x₀ h₀) (hen i)
      rw [f0 x₀ h₀, zero_mul, zero_mul, add_zero] at this
      exact ⟨this.1, by have k := this.2; rwa [← EReal.coe_zero, plus_real, add_zero] at k⟩
    · obtain ⟨b, hb⟩ := ends_some (none_or_alive wg i j)
      have := (hH i j).2.1 0 (g x₀) 0 (en j) 0 (en i) (f x₀) b (by rw [(none_bends wf (no i) j).1]; exact hz) (vg x₀ h₀) (by rw [no i]; exact hz) (hen j) (by rw [no j]; exact hz) (hen i) (vf x₀ h₀) hb
      simp only [f0 x₀ h₀, zero_mul, add_zero] at this
      have z : plus 0 0 = 0 := by rw [← EReal.coe_zero, plus_real, add_zero]
      rw [z, z, z] at this
      exact this
  by_cases z2 : ∀ a, U.has a → a = 0
  · have no := zg z2
    have g0 : ∀ x ∈ X, g x = 0 := fun x hx => z2 _ (vg x hx)
    refine tame_level (fun x hx => eventually_mem_nhdsWithin.mono fun y hy => ?_) (fun x hx y hy => by rw [g0 x hx, g0 y hy, mul_zero, mul_zero]) (fun i hi => ?_) fun _ i hi j hj => ?_
    · rw [free_slice (fun i _ => works_free wg (no i)) hy, g0 x hx, mul_zero, mul_zero]
    · have := (hD i).2.1 (dn i) (g x₀) (f x₀) 0 (hdn i) (vg x₀ h₀) (vf x₀ h₀) (by rw [no i]; exact hz)
      rw [g0 x₀ h₀, mul_zero, mul_zero, add_zero] at this
      exact ⟨this.1, by have k := this.2; rwa [← EReal.coe_zero, plus_real, add_zero] at k⟩
    · obtain ⟨b, hb⟩ := ends_some (none_or_alive wf i j)
      have := (hH i j).2.1 b (g x₀) (dn i) 0 (dn j) 0 (f x₀) 0 hb (vg x₀ h₀) (hdn i) (by rw [no j]; exact hz) (hdn j) (by rw [no i]; exact hz) (vf x₀ h₀) (by rw [(none_bends wg (no i) j).1]; exact hz)
      simp only [g0 x₀ h₀, mul_zero, add_zero] at this
      have z : plus 0 0 = 0 := by rw [← EReal.coe_zero, plus_real, add_zero]
      rw [z, z, z] at this
      exact this
  push Not at z1 z2
  obtain ⟨v, hv, v0⟩ := z1
  obtain ⟨u, hu, u0⟩ := z2
  -- where it can jump it hangs on nothing in `W`
  by_cases j : Jump V U
  · have none' : ∀ i ∈ W, D' i = none := fun i hi => (((jD j).resolve_left (by push Not; exact ⟨v, hv, v0⟩)).resolve_left (by push Not; exact ⟨u, hu, u0⟩) i).resolve_right fun e => by have := (hE i hi).1; rw [e] at this; exact lt_irrefl _ this
    exact tame_free one (fun i hi x s => works_free w' (none' i hi) x s) none' fun i hi j _ => (none_bends w' (none' i hi) j).1
  have tf := hf fun i hi => mul_ends (hD i).2.1 (hE i hi) (hdn i) hu u0 hv (hen i)
  have tg := hg fun i hi => mul_ends (hD i).2.1.comm (hE i hi) (hen i) hv v0 hu (hdn i)
  rcases tf with ⟨c, hc, ff⟩ | ⟨G, F, F2⟩ <;> rcases tg with ⟨c', hc', gg⟩ | ⟨G', F', F2'⟩
  · refine Or.inl ⟨c * c', far_times hc (by rcases hc' with rfl | rfl <;> simp), fun x hx => ((ff x hx).and (gg x hx)).mono fun y hy => by simp only [hy.1, hy.2]⟩
  · exact Or.inl (same_times vf vg j hc ff F' h₀)
  · have := same_times vg vf (fun h => j h.symm) hc' gg F h₀
    left; simpa only [mul_comm] using this
  · refine Or.inr ⟨mulSlope f g G G', fine_mul vf vg F F' fun i => (hD i).2.1, fun rm h2 => ?_⟩
    have bend : ∀ i ∈ W, ∀ j ∈ W, Ends (H i j) ∧ Ends (K i j) := fun i hi j hj => by
      obtain ⟨a, ha⟩ := ends_some (none_or_alive wf i j)
      obtain ⟨b, hb⟩ := ends_some (none_or_alive wg i j)
      have q := h2 i hi j hj
      have all := fun a b ha hb => (hH i j).2.1 a u (dn i) (en j) (dn j) (en i) v b ha hu (hdn i) (hen j) (hdn j) (hen i) hv hb
      constructor
      · refine two_ends ha fun a' ha' far => ?_
        obtain ⟨k1, k2⟩ := all a' b ha' hb
        rw [add_assoc] at k1
        have k := far_times far u0
        have l1 := q.1.trans_le k1
        have l2 := k2.trans_lt q.2
        rcases k with k | k <;> rw [k] at l1 l2
        · rw [top_plus, top_plus] at l2; exact lt_irrefl _ l2
        · rw [EReal.bot_add] at l1; exact lt_irrefl _ l1
      · refine two_ends hb fun b' hb' far => ?_
        obtain ⟨k1, k2⟩ := all a b' ha hb'
        have k := far_times far v0
        rw [mul_comm] at k
        rcases k with k | k <;> rw [k] at k1 k2
        · rw [plus_top] at k2; exact lt_irrefl _ (k2.trans_lt q.2)
        · rw [EReal.add_bot] at k1; exact lt_irrefl _ (q.1.trans_le k1)
    obtain ⟨M, m, sm⟩ := F2 rm fun i hi j hj => (bend i hi j hj).1
    obtain ⟨M', m', sm'⟩ := F2' rm fun i hi j hj => (bend i hi j hj).2
    exact ⟨_, fine₂_mul one vf vg F F' m m' fun i j => (hH i j).2.1, fun t i hi j hj =>
      (((sm t i hi j hj).mul (F'.on one)).add (((m.contG i hi).mul (m'.contG j hj)).add ((m.contG j hj).mul (m'.contG i hi)))).add ((F.on one).mul (sm' t i hi j hj))⟩

omit [Fintype ι] [DecidableEq ι] in
lemma times_ends {P S Q : Span} (h : ∀ p s, P.has p → S.has s → Q.has (p * s)) (hQ : Q.Bounded) {p s : EReal} (hp : P.has p) (p0 : p ≠ 0) (hs : S.has s) : S.Bounded :=
  two_ends hs fun s' hs' far => by
    have k := h p s' hp hs'
    rcases far_times far p0 with e | e <;> rw [mul_comm] at e <;> rw [e] at k
    · exact lt_irrefl _ (k.2.trans_lt hQ.2)
    · exact lt_irrefl _ (hQ.1.trans_le k.1)

omit [DecidableEq ι] in
/-- A function of a number. -/
lemma fine_through {G : (ι → ℝ) → ι → ℝ} {φ : EReal → EReal} {P : Span} {h d : ℝ → ℝ} (vf : ∀ x ∈ X, V.has (f x)) (F : Fine W X f D G) (hs : ∀ t : ℝ, V.has t → (∀ᶠ s : ℝ in 𝓝 t, φ s = h s) ∧ HasDerivAt h (d t) t ∧ P.has (d t))
    (hD : ∀ i, ∀ p s, P.has p → (ends (D i)).has s → (ends (D' i)).has (p * s)) : Fine W X (fun x => φ (f x)) D' fun x i => d (f x).toReal * G x i := by
  have here := fun x hx => (F.near x hx).self_of_nhdsWithin (self_slice x)
  have inV := fun x hx => (show V.has ((f x).toReal : EReal) by rw [is_real (here x hx)]; exact vf x hx)
  -- next to a point it is `h` of the number
  have nr : ∀ x ∈ X, ∀ᶠ y in 𝓝[slice W x] x, φ (f y) = (h (f y).toReal : EReal) := fun x hx => by
    filter_upwards [F.near x hx, (F.cont x hx).eventually (hs _ (inV x hx)).1] with y h1 h2
    rw [is_real h1] at h2; exact h2
  refine ⟨fun x hx => (nr x hx).mono fun y hy => by simp only [hy]; exact ⟨EReal.coe_ne_top _, EReal.coe_ne_bot _⟩, fun x hx => ?_, fun x hx i hi => ?_, fun x hx v hv => ?_⟩
  · have c : ContinuousWithinAt (fun y => h (f y).toReal) (slice W x) x := ContinuousAt.comp_continuousWithinAt (f := fun y => (f y).toReal) (g := h) (hs _ (inV x hx)).2.1.continuousAt (F.cont x hx)
    exact c.congr_of_eventuallyEq ((nr x hx).mono fun y hy => by simp only [hy, EReal.toReal_coe]) (by simp only [(nr x hx).self_of_nhdsWithin (self_slice x), EReal.toReal_coe])
  · rw [EReal.coe_mul]; exact hD i _ _ (hs _ (inV x hx)).2.2 (F.mem x hx i hi)
  · have e : (fun t : ℝ => (φ (f (x + t • v))).toReal) =ᶠ[𝓝 0] fun t => h (f (x + t • v)).toReal := ((to_slice x hv).eventually (nr x hx)).mono fun t ht => by simp only [ht, EReal.toReal_coe]
    have k : HasDerivAt h (d (f x).toReal) ((fun t : ℝ => (f (x + t • v)).toReal) 0) := by simp only [at_start]; exact (hs _ (inV x hx)).2.1
    refine ((k.comp (0:ℝ) (F.der x hx v hv)).congr_deriv ?_).congr_of_eventuallyEq e
    rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring

omit [DecidableEq ι] in
lemma fine₂_through (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) {G : (ι → ℝ) → ι → ℝ} {M : (ι → ℝ) → ι → ι → ℝ} {P P₂ : Span} {d e : ℝ → ℝ} (vf : ∀ x ∈ X, V.has (f x)) (F : Fine W X f D G) (m : Fine₂ W X H G M) (hP : ∀ t : ℝ, V.has t → P.has (d t))
    (he : ∀ t : ℝ, V.has t → HasDerivWithinAt d (e t) {s | V.has s} t ∧ P₂.has (e t)) (hH : ∀ i j, Fun2Span P P₂ (H i j) (D i) (D j) (H' i j)) :
    Fine₂ W X H' (fun x i => d (f x).toReal * G x i) fun x i j => d (f x).toReal * M x i j + e (f x).toReal * (G x i * G x j) := by
  have here := fun x hx => (F.near x hx).self_of_nhdsWithin (self_slice x)
  have inV := fun x hx => (show V.has ((f x).toReal : EReal) by rw [is_real (here x hx)]; exact vf x hx)
  have into : MapsTo (fun x => (f x).toReal) X {s | V.has s} := fun x hx => inV x hx
  have cd : ContinuousOn d {s | V.has s} := fun t ht => (he t ht).1.continuousWithinAt
  refine ⟨fun x hx i hi j hj => ?_, fun x hx v hv i hi => ?_, fun i hi => (cd.comp (F.on one) into).mul (m.contG i hi)⟩
  · have := hH i j _ _ _ _ _ (hP _ (inV x hx)) (m.mem x hx i hi j hj) (he _ (inV x hx)).2 (F.mem x hx i hi) (F.mem x hx j hj)
    simp only [← EReal.coe_mul, plus_real, ← EReal.coe_add] at this
    exact this
  · obtain ⟨Φ, hΦ⟩ : ∃ Φ : ℝ → ℝ, Φ = fun t : ℝ => (f (x + t • v)).toReal := ⟨_, rfl⟩
    have Φ0 : Φ 0 = (f x).toReal := by rw [hΦ]; simp only [at_start]
    have dΦ := (F.der x hx v hv).hasDerivWithinAt (s := {t | x + t • v ∈ X})
    rw [← hΦ] at dΦ
    have k : HasDerivWithinAt d (e (f x).toReal) {s | V.has s} (Φ 0) := by rw [Φ0]; exact (he _ (inV x hx)).1
    have c : HasDerivWithinAt (fun t => d (Φ t)) (e (f x).toReal * ∑ i, G x i * v i) {t | x + t • v ∈ X} 0 := k.comp (0:ℝ) dΦ fun t ht => by rw [hΦ]; exact inV _ ht
    have p := c.mul (m.der x hx v hv i hi)
    rw [Φ0, at_start] at p
    have r : (fun t : ℝ => d (f (x + t • v)).toReal * G (x + t • v) i) = fun t => d (Φ t) * G (x + t • v) i := by rw [hΦ]
    rw [r]
    refine p.congr_deriv ?_
    simp only [add_mul, Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
    rw [add_comm]
    congr 1 <;> exact Finset.sum_congr rfl fun j _ => by ring

/-- **A function of a part.** -/
lemma tame_through {φ : EReal → EReal} {P P₂ V' : Span} (wf : Works X strict turn f V D H) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) (hf : (∀ i ∈ W, Ends (D i)) → Tame turn W X f D H) (hφ : Known turn φ V P P₂)
    (hD : ∀ i, (D' i = none ↔ D i = none) ∧ (∀ p s, P.has p → (ends (D i)).has s → (ends (D' i)).has (p * s)) ∧ Alive (D' i))
    (hH : ∀ i j, (H' i j = none ↔ H i j = none ∧ (D i = none ∨ D j = none)) ∧ Fun2Span P P₂ (H i j) (D i) (D j) (H' i j) ∧ Alive (H' i j)) (hE : ∀ i ∈ W, Ends (D' i))
    (w' : Works X strict turn (fun x => φ (f x)) V' D' H') : Tame turn W X (fun x => φ (f x)) D' H' := by
  rcases X.eq_empty_or_nonempty with rfl | ⟨x₀, h₀⟩
  · exact Or.inr ⟨fun _ _ => 0, ⟨by simp, by simp, by simp, by simp⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨by simp, by simp, by simp⟩, fun _ => by simp [Steady]⟩⟩
  have vf := ranges_hold_value wf
  by_cases no : ∀ i ∈ W, D i = none
  · have none' : ∀ i ∈ W, D' i = none := fun i hi => (hD i).1.mpr (no i hi)
    exact tame_free one (fun i hi x s => works_free w' (none' i hi) x s) none' fun i hi j _ => (none_bends w' (none' i hi) j).1
  push Not at no
  obtain ⟨i₀, hi₀, no⟩ := no
  obtain ⟨S, hS⟩ := Option.ne_none_iff_exists'.mp no
  obtain ⟨a, ha, a0⟩ := works_alive wf i₀ S hS
  have ha : (ends (D i₀)).has a := by rw [hS]; exact ha
  obtain ⟨p, hp, p0⟩ := hφ.alive
  obtain ⟨q, hq, q0⟩ := hφ.alive₂
  have Pb : P.Bounded := times_ends (fun s p hs hp => by rw [mul_comm]; exact (hD i₀).2.1 p s hp hs) (hE i₀ hi₀) ha a0 hp
  have thr : Through φ V P := hφ.slopes.resolve_left fun e => by rw [e] at Pb; exact lt_irrefl _ Pb.1
  have tf := hf fun i hi => by
    obtain ⟨b, hb⟩ := ends_some (works_alive wf i)
    exact times_ends (hD i).2.1 (hE i hi) hp p0 hb
  rcases tf with ⟨c, hc, ff⟩ | ⟨G, F, F2⟩
  · have fc : ∀ x ∈ X, f x = c := fun x hx => (ff x hx).self_of_nhdsWithin (self_slice x)
    have hcV : V.has c := by rw [← fc x₀ h₀]; exact vf x₀ h₀
    by_cases inf : φ c = ⊤ ∨ φ c = ⊥
    · exact Or.inl ⟨φ c, inf, fun x hx => (ff x hx).mono fun y hy => by simp only [hy]⟩
    push Not at inf
    have z := thr.flat c hcV hc inf.1 inf.2
    have z2 := hφ.flat₂ Pb c hcV hc inf.1 inf.2
    refine tame_level (fun x hx => (ff x hx).mono fun y hy => by simp only [hy, fc x hx]) (fun x hx y hy => by simp only [fc x hx, fc y hy]) (fun i _ => ?_) fun _ i _ j _ => ?_
    · obtain ⟨b, hb⟩ := ends_some (works_alive wf i)
      simpa using (hD i).2.1 0 b z hb
    · obtain ⟨b, hb⟩ := ends_some (none_or_alive wf i j)
      obtain ⟨s, hs⟩ := ends_some (works_alive wf i)
      obtain ⟨t, ht⟩ := ends_some (works_alive wf j)
      have := (hH i j).2.1 0 b 0 s t z hb z2 hs ht
      have zz : plus 0 0 = 0 := by rw [← EReal.coe_zero, plus_real, add_zero]
      simp only [zero_mul, add_zero, zz] at this
      exact this
  · obtain ⟨h, d, hs, h2⟩ := hφ.smooth Pb
    refine Or.inr ⟨_, fine_through vf F hs fun i => (hD i).2.1, fun rm e2 => ?_⟩
    have P2b : P₂.Bounded := two_ends hq fun q' hq' far => by
      obtain ⟨b, hb⟩ := ends_some (none_or_alive wf i₀ i₀)
      have := (hH i₀ i₀).2.1 p b q' a a hp hb hq' ha ha
      exact (not_far (e2 i₀ hi₀ i₀ hi₀) this.1 this.2).2 (far_times far (mul_ne_zero a0 a0))
    obtain ⟨M, m, sm⟩ := F2 rm fun i hi j hj => by
      obtain ⟨b, hb⟩ := ends_some (none_or_alive wf i j)
      obtain ⟨s, hs⟩ := ends_some (works_alive wf i)
      obtain ⟨t, ht⟩ := ends_some (works_alive wf j)
      refine two_ends hb fun b' hb' far => ?_
      have := (hH i j).2.1 p b' q s t hp hb' hq hs ht
      have k := far_times far p0
      rw [mul_comm] at k
      exact (not_far (e2 i hi j hj) this.1 this.2).1 k
    obtain ⟨e, ce, he⟩ := h2 P2b
    have into : MapsTo (fun x => (f x).toReal) X {s | V.has s} := fun x hx => by
      change V.has ((f x).toReal : EReal); rw [is_real ((F.near x hx).self_of_nhdsWithin (self_slice x))]; exact vf x hx
    have cd : ContinuousOn d {s | V.has s} := fun t ht => (he t ht).1.continuousWithinAt
    exact ⟨_, fine₂_through one vf F m (fun t ht => (hs t ht).2.2) he fun i j => (hH i j).2.1, fun t i hi j hj =>
      ((cd.comp (F.on one) into).mul (sm t i hi j hj)).add (((ce t).comp (F.on one) into).mul ((m.contG i hi).mul (m.contG j hj)))⟩

omit [Fintype ι] in
lemma along_one {i : ι} (hi : i ∈ W) : Along W (Pi.single i (1:ℝ)) := fun k hk => Pi.single_eq_of_ne (fun e => hk (by rw [e]; exact hi)) _

lemma overlap_has {s t q : Option Span} {a : EReal} (h : Overlap s t q) (h1 : (ends s).has a) (h2 : (ends t).has a) : (ends q).has a := by rw [h.2.1]; exact ⟨max_le h1.1 h2.1, le_min h1.2 h2.2⟩

omit [Fintype ι] in
/-- Along a parameter in which a box has a width there is room in it. -/
lemma room {lo hi x : ι → ℝ} (hx : x ∈ Icc lo hi) {j : ι} (hj : lo j < hi j) : UniqueDiffWithinAt ℝ {t : ℝ | x + t • Pi.single j (1:ℝ) ∈ Icc lo hi} 0 := by
  have e : {t : ℝ | x + t • Pi.single j (1:ℝ) ∈ Icc lo hi} = Icc (lo j - x j) (hi j - x j) := by
    ext t
    simp only [mem_ofPred_eq, mem_Icc, Pi.le_def, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
    constructor
    · rintro ⟨h1, h2⟩
      have a := h1 j; have b := h2 j
      simp only [Pi.single_eq_same, mul_one] at a b
      constructor <;> linarith
    · rintro ⟨h1, h2⟩
      constructor <;> intro k <;> by_cases e : k = j
      · subst e; simp only [Pi.single_eq_same, mul_one]; linarith
      · simp only [Pi.single_eq_of_ne e, mul_zero, add_zero]; exact hx.1 k
      · subst e; simp only [Pi.single_eq_same, mul_one]; linarith
      · simp only [Pi.single_eq_of_ne e, mul_zero, add_zero]; exact hx.2 k
  rw [e]
  exact uniqueDiffOn_Icc (by linarith) 0 ⟨by linarith [hx.1 j], by linarith [hx.2 j]⟩

omit [Fintype ι] in
lemma room_box {lo hi : ι → ℝ} (h : ∀ i ∈ W, lo i < hi i) : Room W (Icc lo hi) := fun _ hx j hj => room hx (h j hj)

/-- Two ways to the second derivatives: they are the same, so both ranges hold them. -/
lemma fine₂_both (rm : Room W X ∨ turn ∧ Roomy W X) {G G' : (ι → ℝ) → ι → ℝ} {M M' : (ι → ℝ) → ι → ι → ℝ} (eG : ∀ x ∈ X, ∀ i ∈ W, G x i = G' x i) (m : Fine₂ W X H G M) (m' : Fine₂ W X K G' M') (sm : turn → Steady W X M) (sm' : turn → Steady W X M') (hH : ∀ i j, Overlap (H i j) (K i j) (H' i j)) :
    Fine₂ W X H' G M := by
  have at_room : ∀ i ∈ W, ∀ j ∈ W, ∀ x ∈ X, UniqueDiffWithinAt ℝ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X} 0 → M x i j = M' x i j := fun i hi j hj x hx r => by
    have d := m.der x hx _ (along_one hj) i hi
    have d' := m'.der x hx _ (along_one hj) i hi
    have e : ∀ t ∈ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X}, G (x + t • (Pi.single j 1 : ι → ℝ)) i = G' (x + t • (Pi.single j 1 : ι → ℝ)) i := fun t ht => eG _ ht i hi
    have k := r.eq_deriv _ d (d'.congr e (by simpa using eG x hx i hi))
    simpa [Pi.single_apply] using k
  have same : ∀ i ∈ W, ∀ j ∈ W, ∀ x ∈ X, M x i j = M' x i j := fun i hi j hj => by
    rcases rm with rm | ⟨t, rm⟩
    · exact fun x hx => at_room i hi j hj x hx (rm x hx j hj)
    · have := EqOn.of_subset_closure (f := fun x => M x i j) (g := fun x => M' x i j) (s := {x | x ∈ X ∧ ∀ j ∈ W, UniqueDiffWithinAt ℝ {t : ℝ | x + t • (Pi.single j 1 : ι → ℝ) ∈ X} 0}) (fun x hx => at_room i hi j hj x hx.1 (hx.2 j hj)) (sm t i hi j hj) (sm' t i hi j hj) (fun x hx => hx.1) rm
      exact fun x hx => this hx
  exact ⟨fun x hx i hi j hj => overlap_has (hH i j) (m.mem x hx i hi j hj) (by rw [same i hi j hj x hx]; exact m'.mem x hx i hi j hj), m.der, m.contG⟩

/-- **Lemma 5 (a)**: where the ranges of the slopes in the parameters `W` have two ends, and the box has a width in no other, the formula is next to every point of the box, going any way in these parameters, the same infinity throughout or a number, continuous, with slopes that the ranges hold; and with two ends for the ranges of the second derivatives
these slopes have slopes along every line in the box, which those ranges hold. (An overlap of two ranges counts as one with two ends only where both have two: `strict`.) -/
theorem smooth_there (h : Works X True turn f V D H) (one : ∀ x ∈ X, ∀ y ∈ X, y ∈ slice W x) (hE : ∀ i ∈ W, Ends (D i)) : Tame turn W X f D H := by
  induction h with
  | param c m V D hV hD =>
    refine Or.inr ⟨fun _ i => m i, ⟨fun x _ => Eventually.of_forall fun y => ⟨EReal.coe_ne_top _, EReal.coe_ne_bot _⟩, fun x _ => ?_, fun x _ i _ => (hD i).1, fun x _ v _ => ?_⟩, fun _ _ => ⟨fun _ _ _ => 0, ⟨fun x _ i _ j _ => none_has_zero, fun x _ v _ i _ => ?_, fun _ _ => continuousOn_const⟩, fun _ _ _ _ _ => continuousOn_const⟩⟩
    · simp only [EReal.toReal_coe]; exact (continuous_const.add (continuous_finsetSum _ fun j _ => continuous_const.mul (continuous_apply j))).continuousWithinAt
    · simp only [EReal.toReal_coe, Pi.add_apply, Pi.smul_apply, smul_eq_mul]
      refine (HasDerivAt.fun_sum (u := Finset.univ) (A := fun j t => m j * (x j + t * v j)) (A' := fun j => m j * v j) fun j _ => ?_).const_add c
      simpa using (((hasDerivAt_id (0:ℝ)).mul_const (v j)).const_add (x j)).const_mul (m j)
    · simpa using hasDerivWithinAt_const (0:ℝ) _ (m i)
  | const c V hV => exact tame_level (fun x _ => Eventually.of_forall fun y => rfl) (fun x _ y _ => rfl) (fun i _ => none_has_zero) fun _ i _ j _ => none_has_zero
  | sum V' D' H' hf hg hV hD hH i1 i2 => exact tame_sum (i1 fun i hi => (sum_ends (hD i).2.1 (hE i hi)).1) (i2 fun i hi => (sum_ends (hD i).2.1 (hE i hi)).2) hD hH
  | mul V' D' H' hf hg hV zf zg hD jD hH i1 i2 => exact tame_mul hf hg one i1 i2 zf zg hD jD hH hE (.mul V' D' H' hf hg hV zf zg hD jD hH)
  | through φ P P₂ V' D' H' hf hφ hV hD hH i1 => exact tame_through hf one i1 hφ hD hH hE (.through φ P P₂ V' D' H' hf hφ hV hD hH)
  | @both f V U D E H K hf hg D' H' hD hH two i1 i2 =>
    obtain ⟨t1, t2⟩ := two trivial
    -- the slopes are one and the same, so both ranges hold them
    rcases i1 fun i hi => (t1 i (hE i hi)).1 with s1 | ⟨G, F, F2⟩
    · exact Or.inl s1
    rcases i2 fun i hi => (t1 i (hE i hi)).2 with ⟨c, hc, ff⟩ | ⟨G', F', F2'⟩
    · exact Or.inl ⟨c, hc, ff⟩
    have eG : ∀ x ∈ X, ∀ i ∈ W, G x i = G' x i := fun x hx i hi => by
      have hv : Along W (Pi.single i (1:ℝ)) := along_one hi
      simpa [Pi.single_apply] using (F.der x hx _ hv).unique (F'.der x hx _ hv)
    refine Or.inr ⟨G, ⟨F.near, F.cont, fun x hx i hi => overlap_has (hD i) (F.mem x hx i hi) (by rw [eG x hx i hi]; exact F'.mem x hx i hi), F.der⟩, fun rm h2 => ?_⟩
    obtain ⟨M, m, sm⟩ := F2 rm fun i hi j hj => (t2 i j (h2 i hi j hj)).1
    obtain ⟨M', m', sm'⟩ := F2' rm fun i hi j hj => (t2 i j (h2 i hi j hj)).2
    exact ⟨M, fine₂_both rm eG m m' sm sm' hH, sm⟩

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.smooth_there
