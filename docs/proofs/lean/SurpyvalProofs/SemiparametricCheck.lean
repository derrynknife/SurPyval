import SurpyvalProofs.NonparametricData
import SurpyvalProofs.SemiparametricLateEntry
import SurpyvalProofs.SemiparametricMixedBest

/-!
# What the check of the Turnbull estimate secures for the regressions

**Theorem 5a** of `docs/proofs/semiparametric.rst`. The steps are `0, …, m - 1`, and `m` stands for all ages after the last. The closed sets, the groups of windows (`NP.RowJoined`) and the gaps are those of `docs/proofs/nonparametric.rst` (`NonparametricData.lean`).

* `check_gives_cond1`: if the check answers "exists", condition 1 of Theorem 5 holds;
* `check_late_iff`: with late entry and failures at known ages it answers "does not exist" exactly on the data of Theorem 2 (a).
-/

open Finset

namespace Surpyval.SemiparametricCheck

open NP

variable {p m C : ℕ} {ι : Type*}

/-- What `npmle_existence` asks before it answers "exists": one group of windows, and every closed set of points of the supports that is not empty meets every window. -/
def SaysExists {X : Type*} (S W : ι → Set X) : Prop :=
  (∀ i j, RowJoined S W i j) ∧ ∀ A : Set X, A ⊆ {x | ∃ i, x ∈ S i} → A.Nonempty → ClosedSet S W A → ∀ i, (W i ∩ A).Nonempty

/-- When it answers "does not exist" for windows without a last age: some support that holds a gap ends before another begins. (The rule of Theorem 10 of nonparametric.rst, `NP.late_no_best_iff`.) -/
def SaysNone {X : Type*} [LinearOrder X] (S W : ι → Set X) : Prop := ∃ k j l, Gap S W k ∧ k ∈ S j ∧ ∀ s ∈ S j, ∀ t ∈ S l, s < t

/-! ## With everything mixed -/

section Mixed

open SemiparametricMixed

/-- The window: the steps from the entry to the truncation. -/
def window (r : MixRow p m C) : Set (Fin (m + 1)) := {k | r.start ≤ k ∧ ∀ t, r.tau = some t → (k : ℕ) < t}

/-- The support: the steps that the unit may have failed in, or after its last age all of them. -/
def support (r : MixRow p m C) : Set (Fin (m + 1)) :=
  match r.what with
  | .running stop => {k | stop ≤ (k : ℕ)}
  | .failed A => {k | ∃ q ∈ A, (q.1 : ℕ) = k}

/-- **Theorem 5a** of semiparametric.rst, first sentence: if the check answers "exists", condition 1 of Theorem 5 holds. -/
theorem check_gives_cond1 {D : ι → MixRow p m C} (h : SaysExists (fun i => support (D i)) fun i => window (D i)) : Cond1 D := by
  intro j ⟨i, A, hw, q, hq, hj⟩ hno i0
  by_contra hlt
  push Not at hlt
  have hjS : j.castSucc ∈ support (D i) := by unfold support; rw [hw]; exact ⟨q, hq, by rw [hj]; rfl⟩
  have hc : ClosedSet (fun i => support (D i)) (fun i => window (D i)) {k | (∃ i, k ∈ support (D i)) ∧ (k : ℕ) ≤ j} := by
    rintro a ⟨k, hka, -, hkj⟩
    -- the unit had entered by `j` and did not run through it: it may have failed by `j`
    have hs : (D a).start ≤ j := hka.1.trans hkj
    have ha : ∃ s ∈ support (D a), (s : ℕ) ≤ j := by
      have hn := hno a
      unfold MixRow.Ran at hn
      unfold support
      rcases hx : (D a).what with stop | B
      · rw [hx] at hn
        have : stop ≤ j := not_lt.1 fun h2 => hn ⟨hs, h2⟩
        exact ⟨j.castSucc, this, le_rfl⟩
      · rw [hx] at hn
        have : ∃ q ∈ B, q.1 ≤ j := by by_contra hc; push Not at hc; exact hn ⟨hs, hc⟩
        obtain ⟨q, hq, hqj⟩ := this
        exact ⟨q.1.castSucc, ⟨q, hq, rfl⟩, hqj⟩
    obtain ⟨s, hs1, hs2⟩ := ha
    exact ⟨s, hs1, ⟨a, hs1⟩, hs2⟩
  obtain ⟨k, hk, -, hkj⟩ := h.2 {k | (∃ i, k ∈ support (D i)) ∧ (k : ℕ) ≤ j} (fun k hk => hk.1) ⟨j.castSucc, ⟨i, hjS⟩, le_rfl⟩ hc i0
  exact absurd (hk.1.trans hkj) (not_le.2 hlt)

end Mixed

/-! ## Failures at known ages, with late entry -/

section Late

open SemiparametricLateEntry

/-- The window: all steps from the entry on. -/
def lateWindow (m : ℕ) (r : LateRow p) : Set (Fin (m + 1)) := {k | r.start ≤ k}

/-- The support: the age of the failure, or all steps from the last age on. -/
def lateSupport (m : ℕ) (r : LateRow p) : Set (Fin (m + 1)) := {k | if r.failed then (k : ℕ) = r.stop else r.stop ≤ k}

/-- **Theorem 5a** of semiparametric.rst, second sentence: with late entry and failures at known ages the check answers "does not exist" exactly on the data of Theorem 2 (a) (`late_none`): no unit ran through some failure age, and a unit entered after it. -/
theorem check_late_iff {D : ι → LateRow p} (hD : ∀ i, (D i).Legal m) (hs : ∀ i, (D i).stop ≤ m) :
    SaysNone (fun i => lateSupport m (D i)) (fun i => lateWindow m (D i)) ↔ ∃ j : Fin m, Fails D j ∧ ¬Through D j ∧ ∃ i, (D i).After j := by
  have ge : ∀ i, ∀ k ∈ lateSupport m (D i), (D i).stop ≤ k := fun i k hk => by
    simp only [lateSupport, Set.mem_ofPred_eq] at hk; split_ifs at hk
    · exact hk.ge
    · exact hk
  have me : ∀ i (k : Fin (m + 1)), (k : ℕ) = (D i).stop → k ∈ lateSupport m (D i) := fun i k hk => by
    simp only [lateSupport, Set.mem_ofPred_eq]; split_ifs
    · exact hk
    · exact hk.ge
  constructor
  · rintro ⟨k, j, l, ⟨⟨i, hi⟩, hgap⟩, hkj, hjl⟩
    have hf : (D j).failed = true := by
      by_contra hf
      have h1 : Fin.last m ∈ lateSupport m (D j) := by simp only [lateSupport, Set.mem_ofPred_eq, hf]; exact hs j
      have h2 := hjl _ h1 ⟨(D l).stop, Nat.lt_succ_of_le (hs l)⟩ (me l _ rfl)
      exact absurd h2 (not_lt.2 (Fin.le_last _))
    have hk : (k : ℕ) = (D j).stop := by simpa [lateSupport, hf] using hkj
    have hkm : (k : ℕ) < m := hk ▸ (hD j).2.2 hf
    refine ⟨⟨k, hkm⟩, ⟨j, hf, hk.symm⟩, ?_, i, not_le.1 hi⟩
    rintro ⟨a, h1, h2⟩
    obtain ⟨s, hs1, hs2⟩ := hgap a h1
    have h3 := ge a s hs1
    have h4 : (s : ℕ) ≤ k := hs2
    exact absurd (h3.trans h4) (not_le.2 h2)
  · rintro ⟨j, ⟨a, hf, hj⟩, hno, i, hi⟩
    refine ⟨j.castSucc, a, i, ⟨⟨i, not_le.2 hi⟩, fun b hb => ?_⟩, me a _ hj.symm, fun s hs1 t ht => ?_⟩
    · have h1 : (D b).stop ≤ j := not_lt.1 fun h2 => hno ⟨b, hb, h2⟩
      exact ⟨⟨(D b).stop, Nat.lt_succ_of_le (hs b)⟩, me b _ rfl, h1⟩
    · have h1 : (s : ℕ) = j := by simpa [lateSupport, hf, hj] using hs1
      have h2 := ge i t ht
      have h3 := (hD i).2.1
      have h4 : (j : ℕ) < (D i).start := hi
      exact Fin.lt_def.2 (by omega)

end Late

end Surpyval.SemiparametricCheck

#print axioms Surpyval.SemiparametricCheck.check_gives_cond1
#print axioms Surpyval.SemiparametricCheck.check_late_iff
