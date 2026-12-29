import SurpyvalProofs.AalenJohansen

/-!
# Several states: the Aalen-Johansen estimate is always a best answer

Theorem 8 of `docs/proofs/nonparametric.rst`. A row is a spell in a state, from the time at which it was entered (or first watched)
until a move to another state, or until the unit was last seen in it. A rival is any process of which the next move depends on the state
and the time alone (`Process`).
-/

open MeasureTheory Set

namespace Surpyval.NonparametricStates

open Surpyval.NP

set_option linter.unusedSectionVars false

/-! ## The rows, the rivals and the likelihood -/

/-- A spell in the state `state`: in it at `entry`, and watched from there; at `age` it moved to a state, or was last seen where it was. -/
structure Spell (Γ : Type*) where
  state : Γ
  entry : ℝ
  age : ℝ
  /-- the state moved to; `none`: still there -/
  goal : Option Γ
  n : ℝ

structure Spell.Legal {Γ : Type*} (s : Spell Γ) : Prop where
  n_pos : 0 < s.n
  entry_le : s.entry ≤ s.age
  entry_lt : s.goal ≠ none → s.entry < s.age

variable {Γ : Type*} [Fintype Γ] [DecidableEq Γ] [MeasurableSpace Γ] [MeasurableSingletonClass Γ]

/-- For each state and time the distribution of the next move, its time and the state that it leads to, given that the process is in the
state at the time. There need be no next move. -/
structure Moves (Γ : Type*) [MeasurableSpace Γ] where
  next : Γ → ℝ → Measure (ℝ × Γ)

/-- The chance to stay in `g` from `s` until `t`. -/
noncomputable def Moves.stay (R : Moves Γ) (g : Γ) (s t : ℝ) : ℝ := 1 - (R.next g s).real (Iic t ×ˢ univ)

/-- A process of the page (Markov): from a state at a time it goes on in the same way whatever was before. So from `s`, a move after `t` has
the chance to stay until `t` times its chance from `t`. -/
structure Process (R : Moves Γ) : Prop where
  mass : ∀ g s, R.next g s univ ≤ 1
  later : ∀ g s, R.next g s (Iic s ×ˢ univ) = 0
  markov : ∀ g s t, s ≤ t → ∀ A, MeasurableSet A → A ⊆ Ioi t ×ˢ univ → (R.next g s).real A = R.stay g s t * (R.next g t).real A

/-- The chance of a spell, given its state at its start. -/
noncomputable def Spell.chance (R : Moves Γ) (s : Spell Γ) : ℝ :=
  match s.goal with
  | none => R.stay s.state s.entry s.age
  | some h => (R.next s.state s.entry).real {(s.age, h)}

variable {ι : Type*} [Fintype ι] {S : ι → Spell Γ}

/-- The likelihood of the spells. -/
noncomputable def statesLik (S : ι → Spell Γ) (R : Moves Γ) : ℝ := ∏ i, (S i).chance R ^ (S i).n

/-- `R` is a best answer: no process makes the spells more likely. -/
def StatesBest (S : ι → Spell Γ) (R : Moves Γ) : Prop := Process R ∧ ∀ R', Process R' → statesLik S R' ≤ statesLik S R

/-! ## The spells in one state are the rows of Theorem 7 -/

/-- The spells in the state `g`, as rows with an entry, an age, and a failure where they moved. -/
def inState (S : ι → Spell Γ) (g : Γ) : {i // (S i).state = g} → Watched := fun j => ⟨((S j).entry : ℝ), (S j).age, (S j).goal.isSome, (S j).n⟩

/-- Where they moved to: the cause. (Of a spell without a move it says nothing.) -/
def whereTo (S : ι → Spell Γ) (g : Γ) : {i // (S i).state = g} → Γ := fun j => (S j).goal.getD g

lemma inState_legal (hS : ∀ i, (S i).Legal) (g : Γ) (j) : (inState S g j).Legal :=
  ⟨(hS j).n_pos, WithBot.coe_le_coe.2 (hS j).entry_le, fun h => WithBot.coe_lt_coe.2 ((hS j).entry_lt (Option.isSome_iff_ne_none.1 h))⟩

/-- The Aalen-Johansen chance to stay: the product of `1 - d / r` over the times of moves out of the state. -/
noncomputable def stayAJ (S : ι → Spell Γ) (g : Γ) (s t : ℝ) : ℝ := open Classical in
  ∏ u ∈ (failTimes (inState S g)).filter (fun u => s < u ∧ u ≤ t), (1 - kmShare (inState S g) u)

open Classical in
/-- The Aalen-Johansen chance of the next move from `g` after `s` to be to `h` at `t`: to stay until just before `t`, times `d_gh / r_g`. -/
noncomputable def moveAJ (S : ι → Spell Γ) (g : Γ) (s t : ℝ) (h : Γ) : ℝ :=
  (∏ u ∈ (failTimes (inState S g)).filter (fun u => s < u ∧ u < t), (1 - kmShare (inState S g) u)) * (deathsBy (inState S g) (whereTo S g) t h / atRisk (inState S g) t)

/-- `R` has the Aalen-Johansen transition probabilities as far as the spells go: from the start of each until its end. (Where nobody is at risk
in a state its chances are free.) -/
def IsAJ (S : ι → Spell Γ) (R : Moves Γ) : Prop :=
  ∀ i, R.stay (S i).state (S i).entry (S i).age = stayAJ S (S i).state (S i).entry (S i).age ∧
    ∀ h, (S i).goal = some h → (R.next (S i).state (S i).entry).real {((S i).age, h)} = moveAJ S (S i).state (S i).entry (S i).age h

/-! ## What any process gives, by times -/

section OneState

variable {R : Moves Γ} {g : Γ}

lemma finite_next (hR : Process R) (g : Γ) (s : ℝ) : IsFiniteMeasure (R.next g s) := ⟨(hR.mass g s).trans_lt ENNReal.one_lt_top⟩

lemma real_le_one (hR : Process R) (g : Γ) (s : ℝ) (A : Set (ℝ × Γ)) : (R.next g s).real A ≤ 1 := by
  have := finite_next hR g s
  refine (measureReal_mono (subset_univ A)).trans ?_
  rw [measureReal_def]; exact ENNReal.toReal_le_of_le_ofReal zero_le_one (by simpa using hR.mass g s)

lemma stay_mem (hR : Process R) (g : Γ) (s t : ℝ) : 0 ≤ R.stay g s t ∧ R.stay g s t ≤ 1 :=
  ⟨sub_nonneg.2 (real_le_one hR g s _), sub_le_self _ measureReal_nonneg⟩

lemma stay_self (hR : Process R) (g : Γ) (s : ℝ) : R.stay g s s = 1 := by
  rw [Moves.stay, measureReal_def, hR.later]; simp

lemma stay_mul (hR : Process R) (g : Γ) {s t u : ℝ} (h1 : s ≤ t) (h2 : t ≤ u) : R.stay g s u = R.stay g s t * R.stay g t u := by
  have f1 := finite_next hR g s; have f2 := finite_next hR g t
  have split : ∀ r : ℝ, IsFiniteMeasure (R.next g r) → (R.next g r).real (Iic u ×ˢ univ) = (R.next g r).real (Iic t ×ˢ univ) + (R.next g r).real (Ioc t u ×ˢ univ) := fun r _ => by
    have dis : Disjoint (Iic t ×ˢ (univ : Set Γ)) (Ioc t u ×ˢ univ) := disjoint_left.2 fun q (h : q ∈ Iic t ×ˢ univ) (h' : q ∈ Ioc t u ×ˢ univ) => absurd h.1 (not_le.2 h'.1.1)
    rw [← measureReal_union dis (measurableSet_Ioc.prod MeasurableSet.univ), ← union_prod, Iic_union_Ioc_eq_Iic h2]
  have m := hR.markov g s t h1 (Ioc t u ×ˢ univ) (measurableSet_Ioc.prod MeasurableSet.univ) (prod_mono_left fun _ h => h.1)
  have z : (R.next g t).real (Iic t ×ˢ univ) = 0 := by rw [measureReal_def, hR.later]; rfl
  have e1 := split s f1; have e2 := split t f2
  simp only [Moves.stay] at m ⊢
  rw [e1, e2, m, z]; ring

open Classical in
/-- The times at which spells in `g` begin or end. -/
noncomputable def grid (S : ι → Spell Γ) (g : Γ) : Finset ℝ := Finset.univ.image (fun j : {i // (S i).state = g} => (S j).entry) ∪ Finset.univ.image fun j : {i // (S i).state = g} => (S j).age

open Classical in
/-- The last time of `T` before `t`. -/
noncomputable def lastOf (T : Finset ℝ) (t : ℝ) : ℝ := if h : (T.filter (· < t)).Nonempty then (T.filter (· < t)).max' h else t - 1

/-- The last of them before `t`. -/
noncomputable def lastBefore (S : ι → Spell Γ) (g : Γ) (t : ℝ) : ℝ := lastOf (grid S g) t

lemma lastBefore_lt (t : ℝ) : lastBefore S g t < t := by
  unfold lastBefore lastOf; split_ifs with h
  · exact (Finset.mem_filter.1 (Finset.max'_mem _ h)).2
  · linarith

lemma lastBefore_mem {s t : ℝ} (hs : s ∈ grid S g) (hst : s < t) : lastBefore S g t ∈ grid S g ∧ s ≤ lastBefore S g t := by
  have h : ((grid S g).filter (· < t)).Nonempty := ⟨s, Finset.mem_filter.2 ⟨hs, hst⟩⟩
  unfold lastBefore lastOf; rw [dite_eq_left h]
  exact ⟨(Finset.mem_filter.1 (Finset.max'_mem _ h)).1, Finset.le_max' _ _ (Finset.mem_filter.2 ⟨hs, hst⟩)⟩

lemma le_lastBefore {s t : ℝ} (hs : s ∈ grid S g) (hst : s < t) : s ≤ lastBefore S g t := (lastBefore_mem hs hst).2

lemma failTimes_grid {t : ℝ} (ht : t ∈ failTimes (inState S g)) : t ∈ grid S g := by
  classical
  obtain ⟨j, -, rfl⟩ := Finset.mem_image.1 ht
  exact Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ j))

/-- The chance to move at `t` to `h`, from the last time before. -/
noncomputable def moveAt (S : ι → Spell Γ) (R : Moves Γ) (g : Γ) (t : ℝ) (h : Γ) : ℝ := (R.next g (lastBefore S g t)).real {(t, h)}

/-- The chance to move at `t` at all. -/
noncomputable def leaveAt (S : ι → Spell Γ) (R : Moves Γ) (g : Γ) (t : ℝ) : ℝ := ∑ h, moveAt S R g t h

lemma leaveAt_eq (hR : Process R) (t : ℝ) : leaveAt S R g t = (R.next g (lastBefore S g t)).real ({t} ×ˢ univ) := by
  have := finite_next hR g (lastBefore S g t)
  rw [← fst_real _ (measurableSet_singleton t), ← sum_causes _ (measurableSet_singleton t)]
  exact Finset.sum_congr rfl fun h _ => by rw [moveAt, singleton_prod_singleton]

lemma leaveAt_mem (hR : Process R) (t : ℝ) : 0 ≤ leaveAt S R g t ∧ leaveAt S R g t ≤ 1 := by
  rw [leaveAt_eq hR]; exact ⟨measureReal_nonneg, real_le_one hR _ _ _⟩

/-- From the last time before `t` until `t`: at most what does not move at `t`. -/
lemma stay_step (hR : Process R) (t : ℝ) : R.stay g (lastBefore S g t) t ≤ 1 - leaveAt S R g t := by
  have := finite_next hR g (lastBefore S g t)
  rw [leaveAt_eq hR]
  exact sub_le_sub_left (measureReal_mono (prod_mono_left (singleton_subset_iff.2 (mem_Iic.2 le_rfl)))) 1

open Classical in
/-- To stay costs the factor `1 - leaveAt` at each time of a move. -/
lemma stay_le (hR : Process R) : ∀ (m : ℕ) {s t : ℝ}, s ∈ grid S g → t ∈ grid S g → s ≤ t → ((grid S g).filter fun u => s < u ∧ u ≤ t).card = m →
    R.stay g s t ≤ ∏ u ∈ (failTimes (inState S g)).filter (fun u => s < u ∧ u ≤ t), (1 - leaveAt S R g u) := by
  intro m
  induction m using Nat.strong_induction_on with
  | _ m ih =>
    intro s t hs ht hst hm
    rcases hst.eq_or_lt with h | h
    · subst h
      rw [stay_self hR, Finset.filter_false_of_mem fun u _ h => absurd (h.1.trans_le h.2) (lt_irrefl _), Finset.prod_empty]
    · obtain ⟨p1, p2⟩ := lastBefore_mem hs h
      have p3 := lastBefore_lt (S := S) (g := g) t
      set p := lastBefore S g t with hp
      have sub : ((grid S g).filter fun u => s < u ∧ u ≤ p).card < m := by
        rw [← hm]
        refine Finset.card_lt_card ⟨fun u hu => ?_, fun hall => ?_⟩
        · obtain ⟨h1, h2, h3⟩ := Finset.mem_filter.1 hu; exact Finset.mem_filter.2 ⟨h1, h2, h3.trans p3.le⟩
        · have := hall (Finset.mem_filter.2 ⟨ht, h, le_rfl⟩); exact absurd (Finset.mem_filter.1 this).2.2 (not_le.2 p3)
      have h1 := ih _ sub hs p1 p2 rfl
      have none : ∀ u ∈ failTimes (inState S g), u < t → u ≤ p := fun u hu hut => le_lastBefore (failTimes_grid hu) hut
      rw [stay_mul hR g p2 p3.le]
      have nn : ∀ u, 0 ≤ 1 - leaveAt S R g u := fun u => sub_nonneg.2 (leaveAt_mem hR u).2
      by_cases htT : t ∈ failTimes (inState S g)
      · have e : (failTimes (inState S g)).filter (fun u => s < u ∧ u ≤ t) = insert t ((failTimes (inState S g)).filter fun u => s < u ∧ u ≤ p) := by
          ext u
          simp only [Finset.mem_filter, Finset.mem_insert]
          constructor
          · rintro ⟨h2, h3, h4⟩
            rcases h4.eq_or_lt with h5 | h5
            exacts [.inl h5, .inr ⟨h2, h3, none u h2 h5⟩]
          · rintro (rfl | ⟨h2, h3, h4⟩)
            exacts [⟨htT, h, le_rfl⟩, ⟨h2, h3, h4.trans p3.le⟩]
        rw [e, Finset.prod_insert fun h2 => absurd (Finset.mem_filter.1 h2).2.2 (not_le.2 p3), mul_comm]
        exact mul_le_mul (stay_step hR t) h1 (stay_mem hR g s p).1 (nn t)
      · have e : (failTimes (inState S g)).filter (fun u => s < u ∧ u ≤ t) = (failTimes (inState S g)).filter fun u => s < u ∧ u ≤ p := by
          ext u
          simp only [Finset.mem_filter]
          constructor
          · rintro ⟨h2, h3, h4⟩
            rcases h4.eq_or_lt with h5 | h5
            exacts [absurd (h5 ▸ h2) htT, ⟨h2, h3, none u h2 h5⟩]
          · rintro ⟨h2, h3, h4⟩; exact ⟨h2, h3, h4.trans p3.le⟩
        rw [e]
        exact (mul_le_of_le_one_right (stay_mem hR g s p).1 (stay_mem hR g p t).2).trans h1

open Classical in
/-- The product of the factors of `KaplanMeier.lean` for one spell. -/
lemma prod_factor_eq (h : ℝ → ℝ) (j : {i // (S i).state = g}) : ∏ t ∈ failTimes (inState S g), factor h (inState S g j) t =
    if (S j).goal = none then ∏ u ∈ (failTimes (inState S g)).filter (fun u => (S j).entry < u ∧ u ≤ (S j).age), (1 - h u)
    else h (S j).age * ∏ u ∈ (failTimes (inState S g)).filter (fun u => (S j).entry < u ∧ u < (S j).age), (1 - h u) := by
  by_cases hn : (S j).goal = none
  · rw [ite_eq_left hn, Finset.prod_filter]
    refine Finset.prod_congr rfl fun t _ => ?_
    unfold factor inState
    simp only [hn, Option.isSome_none, Bool.false_eq_true, false_and, ite_false, WithBot.coe_lt_coe]
  · rw [ite_eq_right hn]
    have some : (inState S g j).failed = true := Option.isSome_iff_ne_none.2 hn
    have hmem : (S j).age ∈ failTimes (inState S g) := age_mem (D := inState S g) (i := j) some
    rw [← Finset.mul_prod_erase _ _ hmem]
    congr 1
    · unfold factor; rw [ite_eq_left ⟨some, rfl⟩]
    · rw [Finset.prod_filter, ← Finset.mul_prod_erase _ _ hmem, ite_eq_right fun h' => lt_irrefl _ h'.2, one_mul]
      refine Finset.prod_congr rfl fun t ht => ?_
      have hne : (S j).age ≠ t := fun h' => (Finset.mem_erase.1 ht).1 h'.symm
      unfold factor
      rw [ite_eq_right fun h' => hne h'.2]
      have : ((inState S g j).entry < (t : WithBot ℝ) ∧ t ≤ (inState S g j).age) ↔ ((S j).entry < t ∧ t < (S j).age) :=
        ⟨fun h' => ⟨WithBot.coe_lt_coe.1 h'.1, lt_of_le_of_ne h'.2 (Ne.symm hne)⟩, fun h' => ⟨WithBot.coe_lt_coe.2 h'.1, h'.2.le⟩⟩
      by_cases h' : (S j).entry < t ∧ t < (S j).age
      · rw [ite_eq_left (this.2 h'), ite_eq_left h']
      · rw [ite_eq_right fun h'' => h' (this.1 h''), ite_eq_right h']

/-- One spell under any process. -/
lemma chance_le (hS : ∀ i, (S i).Legal) (hR : Process R) (j : {i // (S i).state = g}) :
    (S j).chance R ≤ (∏ t ∈ failTimes (inState S g), factor (leaveAt S R g) (inState S g j) t) *
      if (inState S g j).failed then moveAt S R g (inState S g j).age (whereTo S g j) / leaveAt S R g (inState S g j).age else 1 := by
  classical
  have hj := hS j
  have m1 : (S j).entry ∈ grid S g := Finset.mem_union_left _ (Finset.mem_image_of_mem _ (Finset.mem_univ j))
  have m2 : (S j).age ∈ grid S g := Finset.mem_union_right _ (Finset.mem_image_of_mem _ (Finset.mem_univ j))
  rw [prod_factor_eq _ j]
  have st := j.2
  cases hto : (S j).goal with
  | none =>
    have : (inState S g j).failed = false := by simp [inState, hto]
    rw [this, ite_eq_left rfl]
    simp only [Bool.false_eq_true, ite_false, mul_one]
    unfold Spell.chance; rw [hto]; simp only [st]
    exact stay_le hR _ m1 m2 hj.entry_le rfl
  | some h =>
    have f1 : (inState S g j).failed = true := by simp [inState, hto]
    have w1 : whereTo S g j = h := by simp [whereTo, hto]
    have a1 : (inState S g j).age = (S j).age := rfl
    rw [f1, ite_eq_right (by simp), w1, a1]
    simp only [ite_true]
    have lt := hj.entry_lt (by simp [hto])
    obtain ⟨p1, p2⟩ := lastBefore_mem m1 lt
    have p3 := lastBefore_lt (S := S) (g := g) (S j).age
    have e1 : (S j).chance R = R.stay g (S j).entry (lastBefore S g (S j).age) * moveAt S R g (S j).age h := by
      unfold Spell.chance; rw [hto]; simp only [st]
      exact hR.markov g _ _ p2 _ (measurableSet_singleton _) (singleton_subset_iff.2 ⟨p3, mem_univ _⟩)
    have h2 := stay_le (S := S) hR _ m1 p1 p2 rfl
    have e2 : (failTimes (inState S g)).filter (fun u => (S j).entry < u ∧ u ≤ lastBefore S g (S j).age) = (failTimes (inState S g)).filter fun u => (S j).entry < u ∧ u < (S j).age := by
      ext u
      simp only [Finset.mem_filter]
      exact ⟨fun ⟨a, b, c⟩ => ⟨a, b, c.trans_lt p3⟩, fun ⟨a, b, c⟩ => ⟨a, b, le_lastBefore (failTimes_grid a) c⟩⟩
    rw [e2] at h2
    have mv : 0 ≤ moveAt S R g (S j).age h := measureReal_nonneg
    rw [e1]
    rcases (leaveAt_mem (S := S) (g := g) hR (S j).age).1.eq_or_lt with h0 | h0
    · have : moveAt S R g (S j).age h = 0 := le_antisymm (by rw [h0]; exact Finset.single_le_sum (f := moveAt S R g (S j).age) (fun _ _ => measureReal_nonneg) (Finset.mem_univ h)) mv
      rw [this, ← h0]; simp
    · refine (mul_le_mul_of_nonneg_right h2 mv).trans (le_of_eq ?_)
      field_simp

/-- What is best for the spells in the state `g`. -/
noncomputable def bestIn (S : ι → Spell Γ) (g : Γ) : ℝ := sharesLik (inState S g) (kmShare (inState S g)) * whichBest (inState S g) (whereTo S g)

lemma chance_nonneg'' (hR : Process R) (s : Spell Γ) : 0 ≤ s.chance R := by
  unfold Spell.chance; split; exacts [(stay_mem hR _ _ _).1, measureReal_nonneg]

/-- **The bound**: under any process the spells in `g` have at most the product of Theorem 7. -/
lemma in_state_le (hS : ∀ i, (S i).Legal) (hR : Process R) (g : Γ) : ∏ j : {i // (S i).state = g}, (S j).chance R ^ (S j).n ≤ bestIn S g := by
  classical
  have hD := inState_legal hS g
  have l0 : ∀ t, 0 ≤ leaveAt S R g t := fun t => (leaveAt_mem hR t).1
  have l1 : ∀ t, leaveAt S R g t ≤ 1 := fun t => (leaveAt_mem hR t).2
  have q0 : ∀ t k, 0 ≤ moveAt S R g t k / leaveAt S R g t := fun t k => div_nonneg measureReal_nonneg (l0 t)
  have pf : ∀ j, 0 ≤ ∏ t ∈ failTimes (inState S g), factor (leaveAt S R g) (inState S g j) t := fun j => Finset.prod_nonneg fun t _ => factor_nonneg l0 l1 _ t
  calc ∏ j : {i // (S i).state = g}, (S j).chance R ^ (S j).n
      ≤ ∏ j, ((∏ t ∈ failTimes (inState S g), factor (leaveAt S R g) (inState S g j) t) ^ (inState S g j).n *
        (if (inState S g j).failed then moveAt S R g (inState S g j).age (whereTo S g j) / leaveAt S R g (inState S g j).age else 1) ^ (inState S g j).n) := by
        refine Finset.prod_le_prod₀ (fun j _ => Real.rpow_nonneg (chance_nonneg'' hR _) _) fun j _ => ?_
        rw [← Real.mul_rpow (pf j) (by split_ifs; exacts [q0 _ _, zero_le_one])]
        exact Real.rpow_le_rpow (chance_nonneg'' hR _) (chance_le hS hR j) (hS j).n_pos.le
    _ = sharesLik (inState S g) (leaveAt S R g) * ∏ t ∈ failTimes (inState S g), ∏ k, (moveAt S R g t k / leaveAt S R g t) ^ deathsBy (inState S g) (whereTo S g) t k := by
        rw [Finset.prod_mul_distrib, prod_factor hD l0 l1, which_collected hD q0]
    _ ≤ bestIn S g := by
        refine mul_le_mul (sharesLik_le hD l0 l1) (Finset.prod_le_prod₀ (fun t _ => Finset.prod_nonneg fun k _ => Real.rpow_nonneg (q0 t k) _) fun t ht => ?_)
          (Finset.prod_nonneg fun t _ => Finset.prod_nonneg fun k _ => Real.rpow_nonneg (q0 t k) _) (sharesLik_km_pos hD).le
        have := (shares_best (d := deathsBy (inState S g) (whereTo S g) t) (fun k => deathsBy_nonneg hD t k) (by rw [sum_deathsBy]; exact deaths_pos hD ht) (q0 t)
          (by rw [← Finset.sum_div]; exact div_self_le_one _)).1
        rwa [sum_deathsBy] at this

/-- A process with the Aalen-Johansen chances reaches the bound. -/
lemma in_state_eq (hS : ∀ i, (S i).Legal) (hA : IsAJ S R) (g : Γ) : ∏ j : {i // (S i).state = g}, (S j).chance R ^ (S j).n = bestIn S g := by
  classical
  have hD := inState_legal hS g
  have k0 := kmShare_nonneg hD
  have k1 := kmShare_le_one hD
  have q0 : ∀ t k, 0 ≤ deathsBy (inState S g) (whereTo S g) t k / deaths (inState S g) t := fun t k =>
    div_nonneg (deathsBy_nonneg hD t k) (by rw [← sum_deathsBy (inState S g) (whereTo S g) t]; exact Finset.sum_nonneg fun k _ => deathsBy_nonneg hD t k)
  rw [bestIn, whichBest, ← prod_factor hD k0 k1, ← which_collected hD q0, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  obtain ⟨i, rfl⟩ := j
  set j : {i' // (S i').state = (S i).state} := ⟨i, rfl⟩ with hj
  rw [← Real.mul_rpow (Finset.prod_nonneg fun t _ => factor_nonneg k0 k1 _ t) (by split_ifs; exacts [q0 _ _, zero_le_one])]
  show (S j).chance R ^ (S j).n = _ ^ (S j).n
  congr 1
  rw [prod_factor_eq _ j]
  obtain ⟨a1, a2⟩ := hA i
  cases hto : (S j).goal with
  | none =>
    have : (inState S (S i).state j).failed = false := by simp [inState, hto]
    rw [this, ite_eq_left rfl]
    simp only [Bool.false_eq_true, ite_false, mul_one]
    unfold Spell.chance; rw [hto]; simp only
    exact a1
  | some h =>
    have f1 : (inState S (S i).state j).failed = true := by simp [inState, hto]
    have hto : (S i).goal = some h := hto
    have w1 : whereTo S (S i).state j = h := by show (S i).goal.getD _ = h; rw [hto]; rfl
    have ag : (inState S (S i).state j).age = (S j).age := rfl
    rw [f1, ite_eq_right (by simp), w1, ag]
    simp only [ite_true]
    have dp := deaths_pos hD (age_mem (D := inState S (S i).state) (i := j) f1)
    rw [ag] at dp
    unfold Spell.chance; rw [hto]; simp only
    refine (a2 h hto).trans ?_
    rw [moveAJ, kmShare]; show _ * (_ / atRisk (inState S (S i).state) (S i).age) = _
    field_simp
    rfl

end OneState

/-- The likelihood is a product over the states, "each with its own free chances". -/
lemma statesLik_eq (S : ι → Spell Γ) (R : Moves Γ) : statesLik S R = ∏ g, ∏ j : {i // (S i).state = g}, (S j).chance R ^ (S j).n := by
  classical
  exact (Fintype.prod_fiberwise (fun i => (S i).state) fun i => (S i).chance R ^ (S i).n).symm

/-- **Theorem 8** of nonparametric.rst: every process with the Aalen-Johansen transition probabilities is a best answer. There is no condition: a
share of 1 is not excluded. -/
theorem aalen_johansen_states_best (hS : ∀ i, (S i).Legal) {R : Moves Γ} (hR : Process R) (hA : IsAJ S R) : StatesBest S R := by
  refine ⟨hR, fun R' hR' => ?_⟩
  rw [statesLik_eq, statesLik_eq]
  refine Finset.prod_le_prod₀ (fun g _ => Finset.prod_nonneg fun j _ => Real.rpow_nonneg (chance_nonneg'' hR' _) _) fun g _ => ?_
  rw [in_state_eq hS hA g]; exact in_state_le hS hR' g

/-! ## There is such a process -/

section Exists

variable (S : ι → Spell Γ)

/-- The process that moves at the times seen alone, with the Aalen-Johansen chances. -/
noncomputable def movesAJ : Moves Γ where
  next g s := ∑ t ∈ (failTimes (inState S g)).filter (s < ·), ∑ h, ENNReal.ofReal (moveAJ S g s t h) • Measure.dirac (t, h)

variable {S}

lemma moveAJ_nonneg (hS : ∀ i, (S i).Legal) (g : Γ) (s t : ℝ) (h : Γ) : 0 ≤ moveAJ S g s t h := by
  have hD := inState_legal hS g
  refine mul_nonneg (Finset.prod_nonneg fun u _ => sub_nonneg.2 (kmShare_le_one hD u)) (div_nonneg (deathsBy_nonneg hD t h) ?_)
  have : 0 ≤ deaths (inState S g) t := by rw [← sum_deathsBy (inState S g) (whereTo S g) t]; exact Finset.sum_nonneg fun k _ => deathsBy_nonneg hD t k
  exact this.trans (deaths_le_atRisk hD t)

open Classical in
lemma movesAJ_real (hS : ∀ i, (S i).Legal) (g : Γ) (s : ℝ) {A : Set (ℝ × Γ)} (hA : MeasurableSet A) :
    ((movesAJ S).next g s).real A = ∑ t ∈ (failTimes (inState S g)).filter (s < ·), ∑ h, if (t, h) ∈ A then moveAJ S g s t h else 0 := by
  have nn := moveAJ_nonneg hS g s
  have e : (movesAJ S).next g s A = ENNReal.ofReal (∑ t ∈ (failTimes (inState S g)).filter (s < ·), ∑ h, if (t, h) ∈ A then moveAJ S g s t h else 0) := by
    rw [movesAJ, sum_apply, ENNReal.ofReal_sum_of_nonneg fun t _ => Finset.sum_nonneg fun h _ => by split_ifs; exacts [nn t h, le_rfl]]
    refine Finset.sum_congr rfl fun t _ => ?_
    rw [sum_apply, ENNReal.ofReal_sum_of_nonneg fun h _ => by split_ifs; exacts [nn t h, le_rfl]]
    refine Finset.sum_congr rfl fun h _ => ?_
    rw [smul_apply, Measure.dirac_apply' _ hA, smul_eq_mul]
    by_cases hm : (t, h) ∈ A <;> simp [hm]
  rw [measureReal_def, e, ENNReal.toReal_ofReal]
  exact Finset.sum_nonneg fun t _ => Finset.sum_nonneg fun h _ => by split_ifs; exacts [nn t h, le_rfl]

/-- At one time the moves to all states together have `d / r`. -/
lemma sum_moveAJ (g : Γ) (s t : ℝ) : ∑ h, moveAJ S g s t h = (∏ u ∈ (failTimes (inState S g)).filter (fun u => s < u ∧ u < t), (1 - kmShare (inState S g) u)) * kmShare (inState S g) t := by
  simp only [moveAJ]
  rw [← Finset.mul_sum, ← Finset.sum_div, sum_deathsBy, kmShare]

lemma movesAJ_stay (hS : ∀ i, (S i).Legal) (g : Γ) (s t : ℝ) : (movesAJ S).stay g s t = stayAJ S g s t := by
  classical
  rw [Moves.stay, movesAJ_real hS g s (measurableSet_Iic.prod MeasurableSet.univ), stayAJ, Finset.prod_one_sub_ordered]
  congr 1
  refine (Finset.sum_congr rfl fun u _ => (?_ : _ =
      if u ≤ t then kmShare (inState S g) u * ∏ v ∈ (failTimes (inState S g)).filter (fun v => s < v ∧ v < u), (1 - kmShare (inState S g) v) else 0)).trans ?_
  · by_cases hu : u ≤ t
    · rw [ite_eq_left hu, mul_comm, ← sum_moveAJ]; exact Finset.sum_congr rfl fun h _ => ite_eq_left ⟨hu, mem_univ h⟩
    · rw [ite_eq_right hu]; exact Finset.sum_eq_zero fun h _ => ite_eq_right fun h' => hu h'.1
  rw [← Finset.sum_filter, Finset.filter_filter]
  refine Finset.sum_congr rfl fun u hu => ?_
  congr 1
  refine Finset.prod_congr ?_ fun _ _ => rfl
  ext v
  simp only [Finset.mem_filter]
  have := (Finset.mem_filter.1 hu).2
  exact ⟨fun ⟨a, b, c⟩ => ⟨⟨a, b, c.le.trans this.2⟩, c⟩, fun ⟨⟨a, b, _⟩, c⟩ => ⟨a, b, c⟩⟩

/-- It is a process. -/
lemma movesAJ_process (hS : ∀ i, (S i).Legal) : Process (movesAJ S) := by
  classical
  have fin : ∀ g s, IsFiniteMeasure ((movesAJ S).next g s) := fun g s => ⟨by
    rw [movesAJ, sum_apply]
    refine ENNReal.sum_lt_top.2 fun t _ => ?_
    rw [sum_apply]
    exact ENNReal.sum_lt_top.2 fun h _ => ENNReal.mul_lt_top ENNReal.ofReal_lt_top (measure_lt_top _ _)⟩
  have km1 := fun g => kmShare_le_one (inState_legal hS g)
  have stay0 : ∀ g s t, 0 ≤ stayAJ S g s t := fun g s t => Finset.prod_nonneg fun u _ => sub_nonneg.2 (km1 g u)
  refine ⟨fun g s => ?_, fun g s => ?_, fun g s t hst A hA hAt => ?_⟩
  · -- what is before some late time is all of it
    have := fin g s
    obtain ⟨t, ht⟩ : ∃ t, ∀ u ∈ failTimes (inState S g), u ≤ t := (failTimes (inState S g)).exists_le
    have h1 := movesAJ_stay hS g s t
    have h2 := stay0 g s t
    rw [← h1, Moves.stay] at h2
    have h3 : ((movesAJ S).next g s).real univ = ((movesAJ S).next g s).real (Iic t ×ˢ univ) := by
      rw [movesAJ_real hS g s MeasurableSet.univ, movesAJ_real hS g s (measurableSet_Iic.prod MeasurableSet.univ)]
      refine Finset.sum_congr rfl fun u hu => Finset.sum_congr rfl fun h _ => ?_
      rw [ite_eq_left (mem_univ _), ite_eq_left ⟨ht u (Finset.mem_filter.1 hu).1, mem_univ h⟩]
    have h4 : ((movesAJ S).next g s).real univ ≤ 1 := by rw [h3]; linarith
    rw [← ofReal_measureReal (measure_ne_top _ _)]
    exact (ENNReal.ofReal_le_ofReal h4).trans (by simp)
  · have := fin g s
    have h1 := movesAJ_real hS g s (A := Iic s ×ˢ univ) (measurableSet_Iic.prod MeasurableSet.univ)
    have h2 : ((movesAJ S).next g s).real (Iic s ×ˢ univ) = 0 := by
      rw [h1]
      exact Finset.sum_eq_zero fun u hu => Finset.sum_eq_zero fun h _ => ite_eq_right fun h' => absurd h'.1 (not_le.2 (Finset.mem_filter.1 hu).2)
    rwa [measureReal_eq_zero_iff] at h2
  · rw [movesAJ_stay hS, movesAJ_real hS g s hA, movesAJ_real hS g t hA, Finset.mul_sum]
    have sub : (failTimes (inState S g)).filter (t < ·) ⊆ (failTimes (inState S g)).filter (s < ·) := fun u hu =>
      Finset.mem_filter.2 ⟨(Finset.mem_filter.1 hu).1, hst.trans_lt (Finset.mem_filter.1 hu).2⟩
    rw [← Finset.sum_subset sub fun u hu hu' => Finset.sum_eq_zero fun h _ => ite_eq_right fun h' => ?_]
    · refine Finset.sum_congr rfl fun u hu => ?_
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun h _ => ?_
      by_cases hm : (u, h) ∈ A
      · rw [ite_eq_left hm, ite_eq_left hm, moveAJ, moveAJ, stayAJ, ← mul_assoc]
        congr 1
        have tu := (Finset.mem_filter.1 hu).2
        rw [← Finset.prod_union (Finset.disjoint_left.2 fun v hv hv' => absurd (Finset.mem_filter.1 hv).2.2 (not_le.2 (Finset.mem_filter.1 hv').2.1))]
        refine Finset.prod_congr ?_ fun _ _ => rfl
        ext v
        simp only [Finset.mem_filter, Finset.mem_union]
        constructor
        · rintro ⟨a, b, c⟩
          rcases le_or_gt v t with h' | h'
          exacts [.inl ⟨a, b, h'⟩, .inr ⟨a, h', c⟩]
        · rintro (⟨a, b, c⟩ | ⟨a, b, c⟩)
          exacts [⟨a, b, c.trans_lt tu⟩, ⟨a, hst.trans_lt b, c⟩]
      · rw [ite_eq_right hm, ite_eq_right hm, mul_zero]
    · exact hu' (Finset.mem_filter.2 ⟨(Finset.mem_filter.1 hu).1, (hAt h').1⟩)

/-- **Theorem 8** of nonparametric.rst: there always is a process with the Aalen-Johansen transition probabilities, and so a best answer. -/
theorem exists_aalen_johansen_states (hS : ∀ i, (S i).Legal) : ∃ R : Moves Γ, IsAJ S R ∧ StatesBest S R := by
  classical
  have hA : IsAJ S (movesAJ S) := fun i => by
    refine ⟨movesAJ_stay hS _ _ _, fun h hto => ?_⟩
    have lt := (hS i).entry_lt (by simp [hto])
    have hmem : (S i).age ∈ failTimes (inState S (S i).state) :=
      age_mem (D := inState S (S i).state) (i := ⟨i, rfl⟩) (show (S i).goal.isSome = true by rw [hto]; rfl)
    rw [movesAJ_real hS _ _ (measurableSet_singleton _), Finset.sum_eq_single_of_mem (S i).age (Finset.mem_filter.2 ⟨hmem, lt⟩), Finset.sum_eq_single_of_mem h (Finset.mem_univ h)]
    · exact ite_eq_left rfl
    · intro k _ hk; exact ite_eq_right fun h' => hk (Prod.ext_iff.1 h').2
    · intro t _ ht; exact Finset.sum_eq_zero fun k _ => ite_eq_right fun h' => ht (Prod.ext_iff.1 h').1
  exact ⟨_, hA, aalen_johansen_states_best hS (movesAJ_process hS) hA⟩

end Exists

#print axioms aalen_johansen_states_best
#print axioms exists_aalen_johansen_states

end Surpyval.NonparametricStates
