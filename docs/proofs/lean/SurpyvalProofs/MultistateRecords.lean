import SurpyvalProofs.MultistateNoReturn

/-!
# Whole records: visits that saw one of several states, known times, and rates that change

What the paragraphs after Theorem 7 of `docs/proofs/multistate.rst` and its Theorem 8 are about. The rates change at given times: `q p` are those of the
period `p`. A gap spends given times in some periods, one after the other (`pieces`). At its end the unit is seen in one of the states with `w b ≠ 0` (one, if
the visit saw one state); or its move into the state is timed, and it was in the state before until then (`moved`), or in any (`entered`).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.MultistateVisits

variable {S P ρ : Type*} [Fintype S] [DecidableEq S] [Fintype P] [Fintype ρ]

/-- How the end of a gap was seen. The period is that of a known time. -/
inductive Kind (P : Type*)
  | visit
  | moved (p : P)
  | entered (p : P)

/-- A gap: the times that it spends in the periods, in order, how its end was seen, and the states that the unit was seen to be in one of. (`w b` can
be a chance too, of what was recorded in the state `b`.) -/
structure Step (S P : Type*) where
  pieces : List (ℝ × P)
  kind : Kind P
  w : S → ℝ

/-- A unit: the states of its first visit, its gaps, and its weight. -/
structure Unit' (S P : Type*) where
  first : S → ℝ
  steps : List (Step S P)
  n : ℝ

/-- The chances over a gap. -/
noncomputable def gapM (q : P → S → S → ℝ) : List (ℝ × P) → S → S → ℝ
  | [], a, b => if a = b then 1 else 0
  | (t, p) :: l, a, b => ∑ c, chance (q p) t a c * gapM q l c b

/-- The chance to stay in a state all of a gap. -/
noncomputable def stayM (q : P → S → S → ℝ) : List (ℝ × P) → S → ℝ
  | [], _ => 1
  | (t, p) :: l, a => exp (-(leave (q p) a * t)) * stayM q l a

/-- The rate of a move at a known time. -/
noncomputable def offM (q : P → S → S → ℝ) (p : P) (c b : S) : ℝ := if c = b then 0 else q p c b

/-- The chance, or density, of a gap from `a` to `b`. -/
noncomputable def stepM (q : P → S → S → ℝ) (s : Step S P) (a b : S) : ℝ := match s.kind with
  | .visit => gapM q s.pieces a b
  | .moved p => stayM q s.pieces a * ((if a = b then 1 else 0) + offM q p a b)
  | .entered p => ∑ c, gapM q s.pieces a c * offM q p c b

/-- The chance of all that was seen of a unit after it was in `a`. -/
noncomputable def back (q : P → S → S → ℝ) : List (Step S P) → S → ℝ
  | [], _ => 1
  | s :: l, a => ∑ b, stepM q s a b * (s.w b * back q l b)

noncomputable def unitLik (q : P → S → S → ℝ) (u : Unit' S P) : ℝ := ∑ a, u.first a * back q u.steps a

/-- The likelihood of all units. -/
noncomputable def recordLik (u : ρ → Unit' S P) (q : P → S → S → ℝ) : ℝ := ∏ i, unitLik q (u i) ^ (u i).n

/-! ## What can happen -/

/-- The gap can lead from `a` to `b`. -/
def Step.Can (may : S → S → Prop) (s : Step S P) (a b : S) : Prop := match s.kind with
  | .visit => Reach may a b
  | .moved _ => a = b ∨ may a b
  | .entered _ => ∃ c, Reach may a c ∧ may c b

/-- The unit can have been in `r` over a gap from `a` to `b`. -/
def Step.Through (may : S → S → Prop) (s : Step S P) (a r b : S) : Prop := match s.kind with
  | .visit => Reach may a r ∧ Reach may r b
  | .moved _ => r = a ∧ (a = b ∨ may a b)
  | .entered _ => ∃ c, Reach may a r ∧ Reach may r c ∧ may c b

/-- All that was seen after the unit was in `a` can happen. -/
def Follows (may : S → S → Prop) : List (Step S P) → S → Prop
  | [], _ => True
  | s :: l, a => ∃ b, s.Can may a b ∧ s.w b ≠ 0 ∧ Follows may l b

/-- After it was in `a`, the unit can have been in `r`. -/
def Passes (may : S → S → Prop) : List (Step S P) → S → S → Prop
  | [], _, _ => False
  | s :: l, a, r => ∃ b, s.w b ≠ 0 ∧ Follows may l b ∧ (s.Through may a r b ∨ (s.Can may a b ∧ Passes may l b r))

/-- Some unit can have been in `r`. -/
def MayHaveBeen (may : S → S → Prop) (u : ρ → Unit' S P) (r : S) : Prop := ∃ i a, (u i).first a ≠ 0 ∧ Passes may (u i).steps a r

/-- Some time goes by in every gap, and no weight is below 0 or above 1. -/
def Step.Legal (s : Step S P) : Prop := (∀ x ∈ s.pieces, 0 ≤ x.1) ∧ (∃ x ∈ s.pieces, 0 < x.1) ∧ ∀ b, 0 ≤ s.w b ∧ s.w b ≤ 1

/-- The gaps are gaps, and what was seen of the unit can happen. -/
def Unit'.Legal (u : Unit' S P) (may : S → S → Prop) : Prop :=
  0 < u.n ∧ (∀ a, 0 ≤ u.first a) ∧ (∀ s ∈ u.steps, s.Legal) ∧ ∃ a, u.first a ≠ 0 ∧ Follows may u.steps a

/-- Rates of the moves that are allowed, in every period. -/
def AllowedIn (may : S → S → Prop) (q : P → S → S → ℝ) : Prop := ∀ p, Allowed may (q p)

/-! ## One gap -/

section
variable {may : S → S → Prop} {q q' : P → S → S → ℝ}

lemma chance_not_reach {q : S → S → ℝ} (hq : Allowed may q) {a b : S} (h : ¬ Reach may a b) (t : ℝ) : chance q t a b = 0 := by
  have h1 := hasSum_chance q t a b
  simp only [pow_zero_of_not_reach hq t _ a b h, mul_zero] at h1
  exact h1.unique hasSum_zero

lemma gapM_nonneg (hq : AllowedIn may q) : ∀ {l : List (ℝ × P)}, (∀ x ∈ l, 0 ≤ x.1) → ∀ a b, 0 ≤ gapM q l a b
  | [], _, a, b => by unfold gapM; split_ifs <;> norm_num
  | (t, p) :: l, hl, a, b => Finset.sum_nonneg fun c _ => mul_nonneg (chance_nonneg (hq p).1 (hl (t, p) (by simp)) a c)
      (gapM_nonneg hq (fun x hx => hl x (by simp [hx])) c b)

lemma gapM_sum (q : P → S → S → ℝ) : ∀ (l : List (ℝ × P)) a, ∑ b, gapM q l a b = 1
  | [], a => by simp [gapM]
  | (t, p) :: l, a => by
    simp only [gapM]
    rw [Finset.sum_comm]
    simp only [← Finset.mul_sum, gapM_sum q l, mul_one, chance_sum]

lemma gapM_not_reach (hq : AllowedIn may q) : ∀ (l : List (ℝ × P)) {a b : S}, ¬ Reach may a b → gapM q l a b = 0
  | [], a, b, h => by unfold gapM; exact ite_eq_right fun e => h (by rw [e])
  | (t, p) :: l, a, b, h => Finset.sum_eq_zero fun c _ => by
      by_cases hc : Reach may a c
      · rw [gapM_not_reach hq l fun h' => h (hc.trans h'), mul_zero]
      · rw [chance_not_reach (hq p) hc, zero_mul]

lemma gapM_congr (hq : AllowedIn may q) (hq' : AllowedIn may q') : ∀ (l : List (ℝ × P)) {a b : S},
    (∀ r, Reach may a r → Reach may r b → ∀ p, q p r = q' p r) → gapM q l a b = gapM q' l a b
  | [], _, _, _ => rfl
  | (t, p) :: l, a, b, h => Finset.sum_congr rfl fun c _ => by
      by_cases h1 : Reach may a c
      · by_cases h2 : Reach may c b
        · rw [chance_congr (hq p) (hq' p) (fun r hr hr' => h r hr (hr'.trans h2) p),
            gapM_congr hq hq' l fun r hr hr' => h r (h1.trans hr) hr']
        · rw [gapM_not_reach hq l h2, gapM_not_reach hq' l h2, mul_zero, mul_zero]
      · rw [chance_not_reach (hq p) h1, chance_not_reach (hq' p) h1, zero_mul, zero_mul]

lemma stayM_nonneg (q : P → S → S → ℝ) : ∀ (l : List (ℝ × P)) (a : S), 0 < stayM q l a
  | [], _ => one_pos
  | (_, _) :: l, a => mul_pos (exp_pos _) (stayM_nonneg q l a)

lemma stayM_le (hq : AllowedIn may q) : ∀ {l : List (ℝ × P)}, (∀ x ∈ l, 0 ≤ x.1) → ∀ a,
    stayM q l a ≤ 1 ∧ ∀ t p, (t, p) ∈ l → stayM q l a ≤ exp (-(leave (q p) a * t))
  | [], _, a => ⟨le_rfl, fun t p h => by simp at h⟩
  | (t, p) :: l, hl, a => by
    obtain ⟨h1, h2⟩ := stayM_le hq (fun x hx => hl x (by simp [hx])) a (l := l)
    have h3 : exp (-(leave (q p) a * t)) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg (leave_nonneg (hq p).1 a) (hl (t, p) (by simp))))
    refine ⟨(mul_le_of_le_one_left (stayM_nonneg q l a).le h3).trans h1, fun t' p' h => ?_⟩
    rcases List.mem_cons.mp h with h | h
    · obtain ⟨rfl, rfl⟩ := Prod.mk.inj h
      exact mul_le_of_le_one_right (exp_pos _).le h1
    · exact (mul_le_of_le_one_left (stayM_nonneg q l a).le h3).trans (h2 t' p' h)

lemma stayM_congr : ∀ (l : List (ℝ × P)) {a : S}, (∀ p, q p a = q' p a) → stayM q l a = stayM q' l a
  | [], _, _ => rfl
  | (t, p) :: l, a, h => by unfold stayM; rw [stayM_congr l h]; unfold leave; rw [h p]

/-- With no way back, a unit that is still in a state has stayed there. -/
lemma chance_self {q : S → S → ℝ} (hno : NoReturn may) (hq : Allowed may q) (a : S) (t : ℝ) : chance q t a a = exp (-(leave q a * t)) := by
  have h : ∀ t, HasDerivAt (fun t => exp (leave q a * t) * chance q t a a) 0 t := fun t => by
    refine (lifted q a a t).congr_deriv ?_
    rw [Finset.sum_eq_zero, mul_zero]
    intro c _
    split_ifs with hc
    · rfl
    · by_cases h1 : Reach may a c
      · by_cases h2 : may c a
        · exact absurd (Relation.TransGen.tail' h1 h2) (hno a)
        · rw [hq.2 c a h2, mul_zero]
      · rw [chance_not_reach hq h1, zero_mul]
  have h2 := is_const_of_deriv_eq_zero (fun t => (h t).differentiableAt) (fun t => (h t).deriv) t 0
  simp only [mul_zero, exp_zero, one_mul, chance_zero, ite_true] at h2
  have hinv : exp (-(leave q a * t)) * exp (leave q a * t) = 1 := by rw [← exp_add]; simp
  calc chance q t a a = exp (-(leave q a * t)) * (exp (leave q a * t) * chance q t a a) := by rw [← mul_assoc, hinv, one_mul]
    _ = _ := by rw [h2, mul_one]

lemma gapM_self (hno : NoReturn may) (hq : AllowedIn may q) : ∀ (l : List (ℝ × P)) (a : S), gapM q l a a = stayM q l a
  | [], a => by simp [gapM, stayM]
  | (t, p) :: l, a => by
    unfold gapM stayM
    rw [Finset.sum_eq_single a, chance_self hno (hq p), gapM_self hno hq l]
    · intro c _ hc
      by_cases h1 : Reach may a c
      · by_cases h2 : Reach may c a
        · rcases Relation.reflTransGen_iff_eq_or_transGen.mp h1 with h | h
          · exact absurd h hc
          · exact absurd (h.trans_left h2) (hno a)
        · rw [gapM_not_reach hq l h2, mul_zero]
      · rw [chance_not_reach (hq p) h1, zero_mul]
    · simp

lemma offM_nonneg (hq : AllowedIn may q) (p : P) (c b : S) : 0 ≤ offM q p c b := by
  unfold offM; split_ifs; exacts [le_rfl, (hq p).1 c b]

lemma offM_sum (q : P → S → S → ℝ) (p : P) (c : S) : ∑ b, offM q p c b = leave (q p) c :=
  Finset.sum_congr rfl fun b _ => by unfold offM; simp only [eq_comm]

/-! ## One step -/

lemma stepM_nonneg (hq : AllowedIn may q) {s : Step S P} (hs : s.Legal) (a b : S) : 0 ≤ stepM q s a b := by
  unfold stepM
  split
  · exact gapM_nonneg hq hs.1 a b
  · exact mul_nonneg (stayM_nonneg q _ a).le (add_nonneg (by split_ifs <;> norm_num) (offM_nonneg hq _ a b))
  · exact Finset.sum_nonneg fun c _ => mul_nonneg (gapM_nonneg hq hs.1 a c) (offM_nonneg hq _ c b)

/-- All that a gap can give adds to 1 at most, and with a known time to 1 more than the largest total rate. -/
lemma stepM_sum (hq : AllowedIn may q) {s : Step S P} (hs : s.Legal) {T : ℝ} (hT : ∀ p c, leave (q p) c ≤ T) (a : S) :
    ∑ b, stepM q s a b ≤ 1 + T ∧ (s.kind = .visit → ∑ b, stepM q s a b ≤ 1) := by
  unfold stepM
  split <;> rename_i e
  · rw [gapM_sum]
    obtain ⟨⟨_, p⟩, _⟩ := hs.2.1
    exact ⟨by linarith [(leave_nonneg (hq p).1 a).trans (hT p a)], fun _ => le_rfl⟩
  · rename_i p
    refine ⟨?_, fun h => by simp [e] at h⟩
    rw [← Finset.mul_sum, Finset.sum_add_distrib, offM_sum]
    have h1 := leave_nonneg (hq p).1 a
    have h2 : ∑ b, (if a = b then (1 : ℝ) else 0) = 1 := by simp
    rw [h2]
    exact (mul_le_of_le_one_left (by linarith) (stayM_le hq hs.1 a).1).trans (by linarith [hT p a])
  · rename_i p
    refine ⟨?_, fun h => by simp [e] at h⟩
    rw [Finset.sum_comm]
    simp only [← Finset.mul_sum, offM_sum]
    calc ∑ c, gapM q s.pieces a c * leave (q p) c ≤ ∑ c, gapM q s.pieces a c * T :=
          Finset.sum_le_sum fun c _ => mul_le_mul_of_nonneg_left (hT p c) (gapM_nonneg hq hs.1 a c)
      _ = T := by rw [← Finset.sum_mul, gapM_sum, one_mul]
      _ ≤ 1 + T := by linarith

lemma stepM_not_can (hq : AllowedIn may q) {s : Step S P} {a b : S} (h : ¬ s.Can may a b) : stepM q s a b = 0 := by
  unfold stepM
  unfold Step.Can at h
  split <;> rename_i e <;> rw [e] at h
  · exact gapM_not_reach hq _ h
  · rename_i p
    push Not at h
    rw [ite_eq_right h.1, zero_add, offM, ite_eq_right h.1, (hq p).2 a b h.2, mul_zero]
  · rename_i p
    refine Finset.sum_eq_zero fun c _ => ?_
    by_cases h1 : Reach may a c
    · have : ¬ may c b := fun h2 => h ⟨c, h1, h2⟩
      unfold offM; rw [(hq p).2 c b this]; simp
    · rw [gapM_not_reach hq _ h1, zero_mul]

lemma stepM_congr (hq : AllowedIn may q) (hq' : AllowedIn may q') {s : Step S P} {a b : S}
    (h : ∀ r, s.Through may a r b → ∀ p, q p r = q' p r) : stepM q s a b = stepM q' s a b := by
  by_cases hc : s.Can may a b
  swap
  · rw [stepM_not_can hq hc, stepM_not_can hq' hc]
  unfold stepM
  unfold Step.Through at h
  unfold Step.Can at hc
  split <;> rename_i e <;> rw [e] at h hc
  · exact gapM_congr hq hq' _ fun r h1 h2 => h r ⟨h1, h2⟩
  · rw [stayM_congr _ (h a ⟨rfl, hc⟩)]; unfold offM; rw [h a ⟨rfl, hc⟩]
  · rename_i p
    refine Finset.sum_congr rfl fun c _ => ?_
    by_cases h1 : Reach may a c
    · by_cases h2 : may c b
      · rw [gapM_congr hq hq' _ fun r h3 h4 => h r ⟨c, h3, h4, h2⟩]
        unfold offM; rw [h c ⟨c, h1, Relation.ReflTransGen.refl, h2⟩]
      · unfold offM; rw [(hq p).2 c b h2, (hq' p).2 c b h2]; simp
    · rw [gapM_not_reach hq _ h1, gapM_not_reach hq' _ h1, zero_mul, zero_mul]

lemma gapM_pos (hq : AllowedIn may q) (hpos : ∀ p a b, may a b → 0 < q p a b) : ∀ {l : List (ℝ × P)}, (∀ x ∈ l, 0 ≤ x.1) →
    ∀ a, 0 < gapM q l a a ∧ ((∃ x ∈ l, 0 < x.1) → ∀ b, Reach may a b → 0 < gapM q l a b)
  | [], _, a => ⟨by simp [gapM], fun ⟨x, hx, _⟩ => by simp at hx⟩
  | (t, p) :: l, hl, a => by
    have hl' : ∀ x ∈ l, 0 ≤ x.1 := fun x hx => hl x (by simp [hx])
    have ht : 0 ≤ t := hl (t, p) (by simp)
    have ih := gapM_pos hq hpos hl'
    have term : ∀ c b, 0 ≤ chance (q p) t a c * gapM q l c b := fun c b => mul_nonneg (chance_nonneg (hq p).1 ht a c) (gapM_nonneg hq hl' c b)
    refine ⟨Finset.sum_pos' (fun c _ => term c a) ⟨a, Finset.mem_univ a, mul_pos (chance_self_pos (hq p).1 ht a) (ih a).1⟩, fun ⟨x, hx, hx0⟩ b hb => ?_⟩
    rcases List.mem_cons.mp hx with rfl | hx
    · exact Finset.sum_pos' (fun c _ => term c b) ⟨b, Finset.mem_univ b, mul_pos (chance_pos (hq p).1 (hpos p) hx0 hb) (ih b).1⟩
    · exact Finset.sum_pos' (fun c _ => term c b) ⟨a, Finset.mem_univ a, mul_pos (chance_self_pos (hq p).1 ht a) ((ih a).2 ⟨x, hx, hx0⟩ b hb)⟩

lemma stepM_pos (hno : NoReturn may) (hq : AllowedIn may q) (hpos : ∀ p a b, may a b → 0 < q p a b) {s : Step S P} (hs : s.Legal) {a b : S}
    (h : s.Can may a b) : 0 < stepM q s a b := by
  have hne : ∀ {a b}, may a b → a ≠ b := fun {a b} h1 h2 => by subst h2; exact hno _ (Relation.TransGen.single h1)
  unfold stepM
  unfold Step.Can at h
  split <;> rename_i e <;> rw [e] at h
  · exact (gapM_pos hq hpos hs.1 a).2 hs.2.1 b h
  · rename_i p
    refine mul_pos (stayM_nonneg q _ a) ?_
    rcases h with rfl | h
    · simp only [ite_true]; linarith [offM_nonneg hq p a a]
    · unfold offM; rw [ite_eq_right (hne h), ite_eq_right (hne h), zero_add]; exact hpos p a b h
  · rename_i p
    obtain ⟨c, h1, h2⟩ := h
    refine Finset.sum_pos' (fun c _ => mul_nonneg (gapM_nonneg hq hs.1 a c) (offM_nonneg hq p c b)) ⟨c, Finset.mem_univ c, ?_⟩
    refine mul_pos ((gapM_pos hq hpos hs.1 a).2 hs.2.1 c h1) ?_
    unfold offM; rw [ite_eq_right (hne h2)]; exact hpos p c b h2

/-! ## A whole record -/

lemma back_nonneg (hq : AllowedIn may q) : ∀ {l : List (Step S P)}, (∀ s ∈ l, s.Legal) → ∀ a, 0 ≤ back q l a
  | [], _, _ => zero_le_one
  | s :: l, hl, a => Finset.sum_nonneg fun b _ => mul_nonneg (stepM_nonneg hq (hl s (by simp)) a b)
      (mul_nonneg ((hl s (by simp)).2.2 b).1 (back_nonneg hq (fun x hx => hl x (by simp [hx])) b))

lemma back_pos (hno : NoReturn may) (hq : AllowedIn may q) (hpos : ∀ p a b, may a b → 0 < q p a b) : ∀ {l : List (Step S P)}, (∀ s ∈ l, s.Legal) →
    ∀ a, Follows may l a → 0 < back q l a
  | [], _, _, _ => one_pos
  | s :: l, hl, a, ⟨b, h1, h2, h3⟩ => by
    have hs := hl s (by simp)
    have hl' : ∀ x ∈ l, x.Legal := fun x hx => hl x (by simp [hx])
    exact Finset.sum_pos' (fun b _ => mul_nonneg (stepM_nonneg hq hs a b) (mul_nonneg (hs.2.2 b).1 (back_nonneg hq hl' b)))
      ⟨b, Finset.mem_univ b, mul_pos (stepM_pos hno hq hpos hs h1) (mul_pos (lt_of_le_of_ne (hs.2.2 b).1 (Ne.symm h2)) (back_pos hno hq hpos hl' b h3))⟩

lemma back_not_follows (hq : AllowedIn may q) : ∀ {l : List (Step S P)} {a : S}, ¬ Follows may l a → back q l a = 0
  | [], _, h => absurd trivial h
  | s :: l, a, h => Finset.sum_eq_zero fun b _ => by
      by_cases h1 : s.Can may a b
      · by_cases h2 : s.w b = 0
        · rw [h2, zero_mul, mul_zero]
        · rw [back_not_follows hq fun h3 => h ⟨b, h1, h2, h3⟩, mul_zero, mul_zero]
      · rw [stepM_not_can hq h1, zero_mul]

/-- Rates out of states that the unit cannot have been in say nothing. -/
lemma back_congr (hq : AllowedIn may q) (hq' : AllowedIn may q') : ∀ {l : List (Step S P)} {a : S},
    (∀ r, Passes may l a r → ∀ p, q p r = q' p r) → back q l a = back q' l a
  | [], _, _ => rfl
  | s :: l, a, h => Finset.sum_congr rfl fun b _ => by
      by_cases h2 : s.w b = 0
      · rw [h2]; ring
      by_cases h3 : Follows may l b
      swap
      · rw [back_not_follows hq h3, back_not_follows hq' h3]; ring
      by_cases h1 : s.Can may a b
      swap
      · rw [stepM_not_can hq h1, stepM_not_can hq' h1, zero_mul, zero_mul]
      rw [stepM_congr hq hq' fun r hr => h r ⟨b, h2, h3, Or.inl hr⟩, back_congr hq hq' fun r hr => h r ⟨b, h2, h3, Or.inr ⟨h1, hr⟩⟩]

lemma back_le (hq : AllowedIn may q) {c : ℝ} (hc : 1 ≤ c) : ∀ {l : List (Step S P)}, (∀ s ∈ l, s.Legal) →
    (∀ s ∈ l, ∀ a, ∑ b, stepM q s a b ≤ c) → ∀ a, back q l a ≤ c ^ l.length
  | [], _, _, _ => le_rfl
  | s :: l, hl, hs, a => by
    have h1 := back_le (l := l) hq hc (fun x hx => hl x (by simp [hx])) (fun x hx => hs x (by simp [hx]))
    have h0 := back_nonneg hq (fun x hx => hl x (by simp [hx])) (l := l)
    have hc0 : 0 ≤ c ^ l.length := by positivity
    calc back q (s :: l) a ≤ ∑ b, stepM q s a b * c ^ l.length := Finset.sum_le_sum fun b _ =>
          mul_le_mul_of_nonneg_left ((mul_le_of_le_one_left (h0 b) ((hl s (by simp)).2.2 b).2).trans (h1 b)) (stepM_nonneg hq (hl s (by simp)) a b)
      _ ≤ c * c ^ l.length := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right (hs s (by simp) a) hc0
      _ = _ := by rw [List.length_cons, pow_succ']

/-- What the last look before a gap saw. -/
def lastW (v : S → ℝ) : List (Step S P) → S → ℝ
  | [] => v
  | s :: l => lastW s.w l

/-- If one gap of a record has little chance from every state that it can have started in, so has the record. -/
lemma back_le_at (hq : AllowedIn may q) {c β : ℝ} (hc : 1 ≤ c) (hβ : 0 ≤ β) {s : Step S P} {l₂ : List (Step S P)} (hs : s.Legal)
    (hl₂ : ∀ s ∈ l₂, s.Legal) (hc₂ : ∀ s ∈ l₂, ∀ a, ∑ b, stepM q s a b ≤ c) : ∀ {l₁ : List (Step S P)} {v : S → ℝ}, (∀ s ∈ l₁, s.Legal) →
    (∀ s ∈ l₁, ∀ a, ∑ b, stepM q s a b ≤ c) → (∀ a, lastW v l₁ a ≠ 0 → ∑ b, stepM q s a b * s.w b ≤ β) →
    ∀ a, v a ≠ 0 → back q (l₁ ++ s :: l₂) a ≤ c ^ (l₁.length + l₂.length) * β
  | [], v, _, _, h, a, ha => by
    have h1 := back_le hq hc hl₂ hc₂
    have hc0 : 0 ≤ c ^ l₂.length := by positivity
    calc back q ([] ++ s :: l₂) a ≤ ∑ b, stepM q s a b * s.w b * c ^ l₂.length := Finset.sum_le_sum fun b _ => by
          rw [mul_assoc]
          exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (h1 b) (hs.2.2 b).1) (stepM_nonneg hq hs a b)
      _ ≤ β * c ^ l₂.length := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right (h a ha) hc0
      _ = _ := by simp [mul_comm]
  | s₁ :: l₁, v, hl, hc₁, h, a, ha => by
    have hs₁ := hl s₁ (by simp)
    have ih := back_le_at hq hc hβ hs hl₂ hc₂ (l₁ := l₁) (v := s₁.w) (fun x hx => hl x (by simp [hx])) (fun x hx => hc₁ x (by simp [hx])) h
    have hc0 : 0 ≤ c ^ (l₁.length + l₂.length) * β := by positivity
    have hle : ∀ b, s₁.w b * back q (l₁ ++ s :: l₂) b ≤ c ^ (l₁.length + l₂.length) * β := fun b => by
      by_cases hb : s₁.w b = 0
      · rw [hb, zero_mul]; exact hc0
      · have h0 := back_nonneg hq (l := l₁ ++ s :: l₂) (fun x hx => by
          rcases List.mem_append.mp hx with h | h
          · exact hl x (by simp [h])
          · rcases List.mem_cons.mp h with rfl | h
            exacts [hs, hl₂ x h]) b
        exact (mul_le_of_le_one_left h0 (hs₁.2.2 b).2).trans (ih b hb)
    calc back q (s₁ :: l₁ ++ s :: l₂) a ≤ ∑ b, stepM q s₁ a b * (c ^ (l₁.length + l₂.length) * β) := Finset.sum_le_sum fun b _ =>
          mul_le_mul_of_nonneg_left (hle b) (stepM_nonneg hq hs₁ a b)
      _ ≤ c * (c ^ (l₁.length + l₂.length) * β) := by rw [← Finset.sum_mul]; exact mul_le_mul_of_nonneg_right (hc₁ s₁ (by simp) a) hc0
      _ = _ := by rw [List.length_cons, ← mul_assoc, ← pow_succ']; congr 2; omega

end

/-! ## The likelihood is continuous in the rates -/

lemma gapM_continuous : ∀ (l : List (ℝ × P)) (a b : S), Continuous fun q : P → S → S → ℝ => gapM q l a b
  | [], _, _ => continuous_const
  | (t, p) :: l, a, b => continuous_finsetSum _ fun c _ => ((chance_continuous t a c).comp (continuous_apply p)).mul (gapM_continuous l c b)

lemma leave_continuous (p : P) (a : S) : Continuous fun q : P → S → S → ℝ => leave (q p) a :=
  continuous_finsetSum _ fun c _ => by split_ifs <;> fun_prop

lemma stayM_continuous : ∀ (l : List (ℝ × P)) (a : S), Continuous fun q : P → S → S → ℝ => stayM q l a
  | [], _ => continuous_const
  | (_, p) :: l, a => (continuous_exp.comp ((leave_continuous p a).mul continuous_const).neg).mul (stayM_continuous l a)

lemma offM_continuous (p : P) (a b : S) : Continuous fun q : P → S → S → ℝ => offM q p a b := by
  unfold offM; split_ifs <;> fun_prop

lemma stepM_continuous (s : Step S P) (a b : S) : Continuous fun q : P → S → S → ℝ => stepM q s a b := by
  unfold stepM
  split
  · exact gapM_continuous _ a b
  · exact (stayM_continuous _ a).mul (continuous_const.add (offM_continuous _ a b))
  · exact continuous_finsetSum _ fun c _ => (gapM_continuous _ a c).mul (offM_continuous _ c b)

lemma back_continuous : ∀ (l : List (Step S P)) (a : S), Continuous fun q : P → S → S → ℝ => back q l a
  | [], _ => continuous_const
  | s :: l, a => continuous_finsetSum _ fun b _ => (stepM_continuous s a b).mul (continuous_const.mul (back_continuous l b))

lemma recordLik_continuous {u : ρ → Unit' S P} (hu : ∀ i, 0 < (u i).n) : Continuous (recordLik u) :=
  continuous_finsetProd _ fun i _ => (continuous_rpow_const (hu i).le).comp
    (continuous_finsetSum _ fun a _ => continuous_const.mul (back_continuous _ a))

end Surpyval.MultistateVisits
