import SurpyvalProofs.MultistateFirstVisits

/-!
# Healthy, ill and dead without recovery: when there are best rates

The paragraph after Theorem 8 of `docs/proofs/multistate.rst`, for rates that are the same for every unit at every time, and no known times. The states are 0
(healthy), 1 (ill) and 2 (dead).
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.MultistateVisits

variable {ρ : Type*} [Fintype ρ]

/-- The moves: to illness, to death from there, and to death from health. -/
def illMay (a b : Fin 3) : Prop := (a = 0 ∧ b = 1) ∨ (a = 1 ∧ b = 2) ∨ (a = 0 ∧ b = 2)

lemma illMay_lt {a b : Fin 3} (h : illMay a b) : a < b := by
  rcases h with ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ | ⟨rfl, rfl⟩ <;> decide

lemma illMay_noReturn : NoReturn illMay := fun a h => by
  have : ∀ b, Relation.TransGen illMay a b → a < b := fun b h => by
    induction h with
    | single h => exact illMay_lt h
    | tail _ h ih => exact ih.trans (illMay_lt h)
  exact lt_irrefl a (this a h)

/-- **After Theorem 8** of multistate.rst, the first case: healthy units found healthy, and ill units found ill, at later visits: there are best rates. -/
theorem illness_seen_best_exists {v : ρ → Visit (Fin 3)} (hv : ∀ i, (v i).Legal illMay) (h0 : ∃ i, (v i).a = 0 ∧ (v i).b = 0) (h1 : ∃ i, (v i).a = 1 ∧ (v i).b = 1) :
    ∃ q, Allowed illMay q ∧ ∀ q', Allowed illMay q' → visitLik v q' ≤ visitLik v q := by
  refine visits_no_return_best_exists illMay_noReturn hv fun r hr _ => ?_
  obtain ⟨c, hc⟩ := hr
  rcases hc with ⟨rfl, -⟩ | ⟨rfl, -⟩ | ⟨rfl, -⟩
  exacts [h0.imp fun i h => h.2, h1.imp fun i h => h.2, h0.imp fun i h => h.2]

/-- **After Theorem 8** of multistate.rst, the second case: nobody was found ill at a later visit, but some unit that had been seen ill was found dead: there are none. -/
theorem illness_first_visits_none {u : ρ → Unit' (Fin 3) Unit} (hu : ∀ i, (u i).Legal illMay)
    (hvis : ∀ i, ∀ s ∈ (u i).steps, s.kind = .visit ∧ (∃ t, s.pieces = [(t, ())]) ∧ s.w 1 = 0)
    (hill : ∃ i l₁ s l₂, (u i).steps = l₁ ++ s :: l₂ ∧ Only 1 (lastW (u i).first l₁) ∧ Only 2 s.w) :
    ¬∃ q, AllowedIn illMay q ∧ 0 < recordLik u q ∧ ∀ q', AllowedIn illMay q' → recordLik u q' ≤ recordLik u q := by
  have time : ∀ i, ∀ s ∈ (u i).steps, ∃ t, s.pieces = [(t, ())] ∧ 0 < t := fun i s hs => by
    obtain ⟨-, ⟨t, ht⟩, -⟩ := hvis i s hs
    obtain ⟨x, hx, hx0⟩ := ((hu i).2.2.1 s hs).2.1
    rw [ht, List.mem_singleton] at hx
    exact ⟨t, ht, by rw [hx] at hx0; exact hx0⟩
  refine records_none_first_visits (r := 1) (p := ()) ⟨⟨2, Or.inr (Or.inl ⟨rfl, rfl⟩)⟩, ?_, hu, fun i => ?_, ?_⟩
  · intro k hk c hc
    have h1 := illMay_lt hk
    have h2 := illMay_lt hc
    omega
  · have : ∀ (l : List (Step (Fin 3) Unit)) (v : Fin 3 → ℝ), (∀ s ∈ l, s ∈ (u i).steps) → AllFit illMay 1 id () v l := fun l => by
      induction l with
      | nil => intro v _; trivial
      | cons s l ih =>
        intro v hs
        have hs1 := hs s (by simp)
        obtain ⟨hk, -, hw⟩ := hvis i s hs1
        obtain ⟨t, ht, ht0⟩ := time i s hs1
        refine ⟨⟨by rw [ht]; exact List.pairwise_singleton _ _, by rw [ht]; simpa using ht0, by rw [ht]; simp⟩,
          ⟨fun h => absurd hw h, fun k _ _ => ⟨fun p' h => by simp [hk] at h, fun p' h => by simp [hk] at h⟩, fun _ _ _ _ _ _ p' _ => le_rfl⟩,
          ih s.w fun x hx => hs x (by simp [hx])⟩
    exact this _ _ fun s hs => hs
  · obtain ⟨i, l₁, s, l₂, e, h1, h2⟩ := hill
    have hs : s ∈ (u i).steps := by rw [e]; simp
    obtain ⟨t, ht, -⟩ := time i s hs
    refine ⟨i, l₁, s, l₂, 1, 2, e, h1, h2, (hvis i s hs).1, ⟨[], t, (), by simpa using ht, rfl⟩, Relation.ReflTransGen.single (Or.inr (Or.inl ⟨rfl, rfl⟩)), fun h => ?_⟩
    rcases Relation.ReflTransGen.cases_head h with h | ⟨c, h, -⟩
    · exact absurd h (by decide)
    · exact h.2.1 rfl

/-- The rates with all deaths straight from health. -/
def straight (q : Fin 3 → Fin 3 → ℝ) (a b : Fin 3) : ℝ := if a = 0 then (if b = 2 then q 0 1 + q 0 2 else 0) else q a b

/-- **After Theorem 8** of multistate.rst, the third case: nobody was ever found ill. To die by way of the illness only takes longer: any rates are no better than those with the
same total rate out of health and no illness. So the best share of it is 0, and what is left are moves into a final state (Theorem 5). -/
theorem illness_never_seen {v : ρ → Visit (Fin 3)} (hv : ∀ i, (v i).Legal illMay) (hno : ∀ i, (v i).a ≠ 1 ∧ (v i).b ≠ 1) {q : Fin 3 → Fin 3 → ℝ} (hq : Allowed illMay q) :
    Allowed illMay (straight q) ∧ straight q 0 1 = 0 ∧ visitLik v q ≤ visitLik v (straight q) := by
  have hself : ∀ a, ¬illMay a a := fun a h => lt_irrefl a (illMay_lt h)
  have hq' : Allowed illMay (straight q) := by
    refine ⟨fun a b => ?_, fun a b h => ?_⟩
    · unfold straight; split_ifs; exacts [add_nonneg (hq.1 0 1) (hq.1 0 2), le_rfl, hq.1 a b]
    · unfold straight; split_ifs with h1 h2
      · exact absurd (Or.inr (Or.inr ⟨h1, h2⟩)) h
      · rfl
      · exact hq.2 a b h
  have h01 : straight q 0 1 = 0 := by simp [straight]
  refine ⟨hq', h01, ?_⟩
  have hL : leave (straight q) 0 = leave q 0 := by
    unfold leave; simp [Fin.sum_univ_three, straight]
  refine Finset.prod_le_prod₀ (fun i _ => rpow_nonneg (chance_nonneg hq.1 (hv i).1.le _ _) _) fun i _ =>
    rpow_le_rpow (chance_nonneg hq.1 (hv i).1.le _ _) ?_ (hv i).2.1.le
  obtain ⟨ht, -, hreach⟩ := hv i
  obtain ⟨ha, hb⟩ := hno i
  set t := (v i).t
  have stay : ∀ {q}, Allowed illMay q → ∀ a, chance q t a a = exp (-(leave q a * t)) := fun hq a => chance_self illMay_noReturn hq a t
  have fin2 : ∀ {q}, Allowed illMay q → leave q 2 = 0 := fun {q} hq => leave_final hq fun b h => by have := illMay_lt h; omega
  have back0 : ∀ {q}, Allowed illMay q → chance q t 2 0 = 0 := fun hq => by
    rw [chance_final hq (fun b h => by have := illMay_lt h; omega)]; simp
  -- after `t` the unit is healthy, ill or dead
  have dead : ∀ {q}, Allowed illMay q → chance q t 0 2 = 1 - exp (-(leave q 0 * t)) - chance q t 0 1 := fun {q} hq => by
    have := chance_sum q t 0
    rw [Fin.sum_univ_three, stay hq] at this; linarith
  generalize (v i).a = a at ha ⊢
  generalize (v i).b = b at hb ⊢
  fin_cases a <;> fin_cases b <;> simp only [Fin.zero_eta, Fin.mk_one, Fin.reduceFinMk] at ha hb ⊢ <;>
    try (first | exact absurd rfl ha | exact absurd rfl hb)
  · rw [stay hq, stay hq', hL]
  · rw [dead hq, dead hq', hL]
    have h1 : chance (straight q) t 0 1 = 0 := by
      refine chance_not_reach (may := fun a b => illMay a b ∧ ¬(a = 0 ∧ b = 1)) ⟨hq'.1, fun a b h => ?_⟩ (fun h => ?_) t
      · by_cases h2 : illMay a b
        · obtain ⟨rfl, rfl⟩ := not_not.mp fun h3 => h ⟨h2, h3⟩; exact h01
        · exact hq'.2 a b h2
      · rcases Relation.ReflTransGen.cases_tail h with h | ⟨c, -, h2, h3⟩
        · exact absurd h (by decide)
        · rcases h2 with ⟨rfl, -⟩ | ⟨-, h4⟩ | ⟨-, h4⟩
          · exact h3 ⟨rfl, rfl⟩
          · exact absurd h4 (by decide)
          · exact absurd h4 (by decide)
    have h2 := chance_nonneg hq.1 ht.le 0 1
    linarith
  · rw [back0 hq, back0 hq']
  · rw [stay hq, stay hq', fin2 hq, fin2 hq']

end Surpyval.MultistateVisits

#print axioms Surpyval.MultistateVisits.illness_seen_best_exists
#print axioms Surpyval.MultistateVisits.illness_first_visits_none
#print axioms Surpyval.MultistateVisits.illness_never_seen
