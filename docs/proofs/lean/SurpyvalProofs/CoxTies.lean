import SurpyvalProofs.CoxRows

/-!
# How ties change the answer

`docs/proofs/cox.rst`, Theorem 3, and the three rows whose covariate varies and tells nothing.
-/

open Real Set Filter Topology Matrix
open Surpyval.CoxHill Surpyval.CoxLogSum Surpyval.CoxEvents Surpyval.CoxExact Surpyval.CoxRows

namespace Surpyval.CoxTies

variable {ι κ σ : Type*} [DecidableEq ι] {p : ℕ}

/-! ## The conditions -/

section conditions
variable {e : κ → Event ι} {z : ι → Fin p → ℝ} {d : Fin p → ℝ}

/-- "`L_B ⊂ L_E`" -/
lemma level_exact (h : Level .breslow e z d) : Level .exact e z d := fun k => Or.inr (h k)

/-- "`N_B ⊂ N_E`" -/
lemma never_exact (h : NeverFalls .breslow e z d) : NeverFalls .exact e z d := fun k => (h k).2

/-- "`d` is in `L_B`" -/
lemma level_breslow (hN : NeverFalls .breslow e z d) (hL : Level .exact e z d) : Level .breslow e z d := by
  intro k
  rcases hL k with h | h
  · have hR : (e k).R = (e k).D := by rw [Event.R, h, Finset.union_empty]
    show ∀ i ∈ (e k).R, ∀ j ∈ (e k).R, _
    rw [hR]; exact (hN k).1
  · exact h

end conditions

variable [Fintype ι] {r : Rows ι σ p} {w w' : ι → ℝ}

/-- **Theorem 3 (a)** of cox.rst: Efron's condition is Breslow's, for existence and for one best answer, whatever the weights
of either. -/
theorem ties_efron_breslow (hw : ∀ i, 0 < w i) (hw' : ∀ i, 0 < w' i) :
    ((∃ b, Best (r.logLik .efron w) b) ↔ ∃ b, Best (r.logLik .breslow w') b) ∧
    ((∃! b, Best (r.logLik .efron w) b) ↔ ∃! b, Best (r.logLik .breslow w') b) := by
  have h1 := Rows.cox_best_answers (r := r) .efron hw
  have h2 := Rows.cox_best_answers (r := r) .breslow hw'
  have h3 : (∃ b, Best (r.logLik .efron w) b) ↔ ∃ b, Best (r.logLik .breslow w') b := h1.some_iff.trans h2.some_iff.symm
  refine ⟨h3, fun h => ?_, fun h => ?_⟩
  · exact (h2.one (h3.mp h.exists)).mpr ((h1.one h.exists).mp h)
  · exact (h1.one (h3.mpr h.exists)).mpr ((h2.one h.exists).mp h)

/-- **Theorem 3 (b)** of cox.rst: the condition of the exact ties is Kalbfleisch and Prentice's. (Neither has weights.) -/
theorem ties_exact_kalbfleisch :
    ((∃ b, Best (r.logLik .exact fun _ => 1) b) ↔ ∃ b, Best (r.logLik .kalbfleischPrentice fun _ => 1) b) ∧
    ((∃! b, Best (r.logLik .exact fun _ => 1) b) ↔ ∃! b, Best (r.logLik .kalbfleischPrentice fun _ => 1) b) := by
  have h1 := Rows.cox_best_answers (r := r) .exact (w := fun _ => 1) fun _ => one_pos
  have h2 := Rows.cox_best_answers (r := r) .kalbfleischPrentice (w := fun _ => 1) fun _ => one_pos
  have h3 := h1.some_iff.trans h2.some_iff.symm
  refine ⟨h3, fun h => ?_, fun h => ?_⟩
  · exact (h2.one (h3.mp h.exists)).mpr ((h1.one h.exists).mp h)
  · exact (h1.one (h3.mpr h.exists)).mpr ((h2.one h.exists).mp h)

/-- **Theorem 3 (c)** of cox.rst: if there is a best answer with the exact ties there is one with Breslow's, and if it is the
only one there, so is Breslow's. -/
theorem ties_exact_gives_breslow (hw : ∀ i, 0 < w i) :
    ((∃ b, Best (r.logLik .exact fun _ => 1) b) → ∃ b, Best (r.logLik .breslow w) b) ∧
    ((∃! b, Best (r.logLik .exact fun _ => 1) b) → ∃! b, Best (r.logLik .breslow w) b) := by
  have h1 := Rows.cox_best_answers (r := r) .exact (w := fun _ => 1) fun _ => one_pos
  have h2 := Rows.cox_best_answers (r := r) .breslow hw
  have h3 : (∃ b, Best (r.logLik .exact fun _ => 1) b) → ∃ b, Best (r.logLik .breslow w) b := fun h =>
    h2.some_iff.mpr fun d hd => level_breslow hd (h1.some_iff.mp h d (never_exact hd))
  exact ⟨h3, fun h => (h2.one (h3 h.exists)).mpr fun d hd => (h1.one h.exists).mp h d (level_exact hd)⟩

/-- **Theorem 3 (e)** of cox.rst: with no two failures of a stratum at one age all four are the same: the conditions, and
without weights the likelihoods too. -/
theorem ties_none (h : ∀ i j, r.failed i → r.failed j → r.stratum i = r.stratum j → r.age i = r.age j → i = j) (ties : Ties) :
    (∀ d, Level ties r.event r.z d ↔ Level .breslow r.event r.z d) ∧
    (∀ d, NeverFalls ties r.event r.z d ↔ NeverFalls .breslow r.event r.z d) ∧
    r.logLik ties (fun _ => 1) = r.logLik .breslow fun _ => 1 := by
  have hone : ∀ g, ∃ i, (r.event g).D = {i} := fun g => by
    obtain ⟨i, hi⟩ := (r.event g).some
    refine ⟨i, Finset.eq_singleton_iff_unique_mem.mpr ⟨hi, fun j hj => ?_⟩⟩
    have h1 := Rows.mem_D.mp hi
    have h2 := Rows.mem_D.mp hj
    exact h j i h2.2.1 h1.2.1 (h2.1.trans h1.1.symm) (h2.2.2.trans h1.2.2.symm)
  have hR : ∀ g i, (r.event g).D = {i} → (r.event g).S = ∅ → (r.event g).R = {i} := fun g i hi hS => by
    rw [Event.R, hS, hi, Finset.union_empty]
  have hlev : ∀ d, Level .exact r.event r.z d → Level .breslow r.event r.z d := fun d hd g => by
    rcases hd g with h1 | h1
    · obtain ⟨i, hi⟩ := hone g
      show ∀ a ∈ (r.event g).R, ∀ b ∈ (r.event g).R, _
      rw [hR g i hi h1]
      intro a ha b hb
      rw [Finset.mem_singleton.mp ha, Finset.mem_singleton.mp hb]
    · exact h1
  have hnev : ∀ d, NeverFalls .exact r.event r.z d → NeverFalls .breslow r.event r.z d := fun d hd g => by
    refine ⟨fun a ha b hb => ?_, hd g⟩
    obtain ⟨i, hi⟩ := hone g
    rw [hi, Finset.mem_singleton] at ha hb
    rw [ha, hb]
  refine ⟨fun d => ?_, fun d => ?_, ?_⟩
  · cases ties
    · rfl
    · rfl
    · exact ⟨hlev d, level_exact⟩
    · exact ⟨hlev d, level_exact⟩
  · cases ties
    · rfl
    · rfl
    · exact ⟨hnev d, never_exact⟩
    · exact ⟨hnev d, never_exact⟩
  · funext b
    refine Finset.sum_congr rfl fun g _ => ?_
    obtain ⟨i, hi⟩ := hone g
    have h1 := one_death_same (φ := fun i => lp (r.z i)) hi b
    cases ties
    · rfl
    · exact h1.1.symm
    · exact h1.2.symm
    · exact one_death_exact hi b

/-! ## (d) Neither holds the other way round -/

/-- Units with the covariate 3, 2, 1 and 0: the first two fail at 2, the others are still running at 5 and 6. -/
def fourUnits : Rows (Fin 4) Unit 1 where
  z i := ![![3], ![2], ![1], ![0]] i
  stratum _ := ()
  start _ := 0
  age := ![2, 2, 5, 6]
  failed i := i = 0 ∨ i = 1
  legal i := by fin_cases i <;> norm_num

/-- Two units with the covariates 1 and 0 that fail together. -/
def twoUnits : Rows (Fin 2) Unit 1 where
  z i := ![![1], ![0]] i
  stratum _ := ()
  start _ := 0
  age _ := 1
  failed _ := True
  legal _ := one_pos

lemma four_event (g : fourUnits.events) : g.1.2 = 2 := by
  obtain ⟨g, hg⟩ := g
  obtain ⟨i, hi, rfl⟩ := (Rows.mem_events _).mp hg
  rcases hi with rfl | rfl <;> simp [fourUnits]

lemma two_event (g : twoUnits.events) : g.1.2 = 1 := by
  obtain ⟨g, hg⟩ := g
  obtain ⟨i, hi, rfl⟩ := (Rows.mem_events _).mp hg
  rfl

/-- **Theorem 3 (d)** of cox.rst, existence: for `fourUnits` there is a best answer with Breslow's and with Efron's ties, and
none with the exact ones or Kalbfleisch and Prentice's. -/
theorem ties_four_units : (∃ b, Best (fourUnits.logLik .breslow fun _ => 1) b) ∧
    (∃ b, Best (fourUnits.logLik .efron fun _ => 1) b) ∧ (¬∃ b, Best (fourUnits.logLik .exact fun _ => 1) b) ∧
    ¬∃ b, Best (fourUnits.logLik .kalbfleischPrentice fun _ => 1) b := by
  have h1 : ∃ b, Best (fourUnits.logLik .breslow fun _ => 1) b := by
    refine (Rows.cox_best_answers (r := fourUnits) .breslow fun _ => one_pos).some_iff.mpr fun d hd g => ?_
    have h0 : (0 : Fin 4) ∈ (fourUnits.event g).D := Rows.mem_D.mpr ⟨rfl, Or.inl rfl, by rw [four_event]; simp [fourUnits]⟩
    have h1 : (1 : Fin 4) ∈ (fourUnits.event g).D := Rows.mem_D.mpr ⟨rfl, Or.inr rfl, by rw [four_event]; simp [fourUnits]⟩
    have h2 := (hd g).1 0 h0 1 h1
    simp only [fourUnits, dotProduct, Fin.sum_univ_one, cons_val_zero, cons_val_one] at h2
    have h3 : d 0 = 0 := by linarith
    intro i _ j _
    simp [dotProduct, h3]
  have h2 : ¬∃ b, Best (fourUnits.logLik .exact fun _ => 1) b := by
    rw [(Rows.cox_best_answers (r := fourUnits) .exact fun _ => one_pos).some_iff]
    intro h
    have hg : ((), (2 : ℝ)) ∈ fourUnits.events := (Rows.mem_events _).mpr ⟨0, Or.inl rfl, by simp [fourUnits]⟩
    have h3 := h ![1] (fun g i hi j hj => by
      have h4 := (Rows.mem_D.mp hi).2.1
      have h5 : ¬(j = 0 ∨ j = 1) := fun h6 => (Rows.mem_S.mp hj).2 (Rows.mem_D.mpr ⟨rfl, h6, by
        rw [four_event]; rcases h6 with rfl | rfl <;> simp [fourUnits]⟩)
      rcases h4 with rfl | rfl <;> fin_cases j <;> simp [fourUnits, dotProduct] at h5 ⊢) ⟨_, hg⟩
    have h0 : (0 : Fin 4) ∈ (fourUnits.event ⟨_, hg⟩).R := Rows.mem_R.mpr ⟨rfl, by simp [fourUnits], by simp [fourUnits]⟩
    have h3' : (3 : Fin 4) ∈ (fourUnits.event ⟨_, hg⟩).R :=
      Rows.mem_R.mpr ⟨rfl, by simp [fourUnits], by simp [fourUnits]; norm_num⟩
    have h3S : (3 : Fin 4) ∈ (fourUnits.event ⟨_, hg⟩).S := Rows.mem_S.mpr ⟨h3', fun h => by
      have := (Rows.mem_D.mp h).2.1
      simp [fourUnits] at this⟩
    rcases h3 with h3 | h3
    · rw [h3] at h3S; simp at h3S
    · have := h3 0 h0 3 h3'
      simp [fourUnits, dotProduct] at this
  exact ⟨h1, (ties_efron_breslow (fun _ => one_pos) fun _ => one_pos).1.mpr h1, h2,
    fun h => h2 (ties_exact_kalbfleisch.1.mpr h)⟩

/-- **Theorem 3 (d)** of cox.rst, one best answer: for `twoUnits` Breslow's term is `β - 2 log (1 + e^β)`, highest at 0 alone, and
with the exact ties the log of the likelihood is 0 at every `β`. -/
theorem ties_two_units : (∀ b, twoUnits.logLik .breslow (fun _ => 1) b = b 0 - 2 * log (1 + exp (b 0))) ∧
    (∀ b, Best (twoUnits.logLik .breslow fun _ => 1) b ↔ b = 0) ∧ ∀ b, twoUnits.logLik .exact (fun _ => 1) b = 0 := by
  have hg : ((), (1 : ℝ)) ∈ twoUnits.events := (Rows.mem_events _).mpr ⟨0, trivial, rfl⟩
  have hsub : ∀ g : twoUnits.events, g = ⟨_, hg⟩ := fun g => Subtype.ext (Prod.ext rfl (two_event g))
  have hD : ∀ g, (twoUnits.event g).D = Finset.univ := fun g => by
    ext i; simp only [Finset.mem_univ, iff_true]; exact Rows.mem_D.mpr ⟨rfl, trivial, (two_event g).symm⟩
  have hR : ∀ g, (twoUnits.event g).R = Finset.univ := fun g =>
    Finset.eq_univ_of_forall fun i => (twoUnits.event g).D_sub (hD g ▸ Finset.mem_univ i)
  have hS : ∀ g, (twoUnits.event g).S = ∅ := fun g => by
    ext i; simp [Rows.mem_S, hD]
  have hsum : ∀ ties b, twoUnits.logLik ties (fun _ => 1) b =
      tieTerm ties twoUnits.z (fun _ => 1) (twoUnits.event ⟨_, hg⟩) b := fun ties b =>
    Fintype.sum_eq_single _ fun g hne => absurd (hsub g) hne
  have h1 : ∀ b, twoUnits.logLik .breslow (fun _ => 1) b = b 0 - 2 * log (1 + exp (b 0)) := fun b => by
    rw [hsum]
    simp only [tieTerm, breslow, hD, hR, lp_apply, Fin.sum_univ_two]
    simp [twoUnits, dotProduct]
    ring_nf
  refine ⟨h1, fun b => ?_, fun b => ?_⟩
  · have h0 : Best (twoUnits.logLik .breslow fun _ => 1) 0 := fun y => by
      rw [h1, h1]
      simp only [Pi.zero_apply, exp_zero]
      have h2 : log (4 * exp (y 0)) ≤ log ((1 + exp (y 0)) ^ 2) := by
        refine log_le_log (by positivity) ?_
        nlinarith [sq_nonneg (exp (y 0) - 1)]
      rw [log_mul (by norm_num) (exp_pos _).ne', log_exp, log_pow, show (4 : ℝ) = (1 + 1) ^ 2 by norm_num, log_pow] at h2
      push_cast at h2; linarith
    rw [(Rows.cox_best_answers (r := twoUnits) .breslow fun _ => one_pos).all 0 h0, sub_zero]
    constructor
    · intro h
      have h2 := h ⟨_, hg⟩ 0 (by rw [hR]; simp) 1 (by rw [hR]; simp)
      simp only [twoUnits, dotProduct, Fin.sum_univ_one, cons_val_zero, cons_val_one] at h2
      ext j; fin_cases j; simpa using h2
    · rintro rfl g i _ j _; simp
  · rw [hsum]; simp only [tieTerm, exactTies]; rw [ite_eq_left (hS _)]

/-! ## Full rank is not enough -/

/-- The page's `CoxPH.fit([1, 2, 3], [[1], [0], [0]], c=[1, 0, 0])`: the unit with the covariate 1 leaves at 1, and those with
the covariate 0 fail at 2 and at 3. -/
def threeUnits : Rows (Fin 3) Unit 1 where
  z i := ![![1], ![0], ![0]] i
  stratum _ := ()
  start _ := 0
  age := ![1, 2, 3]
  failed i := i ≠ 0
  legal i := by fin_cases i <;> norm_num

/-- "It is not enough that the covariates have full rank" of cox.rst: the likelihood of `threeUnits` is the same at every `β`,
for every way of ties. -/
theorem ties_full_rank_is_not_enough (ties : Ties) (b b' : Fin 1 → ℝ) :
    threeUnits.logLik ties (fun _ => 1) b = threeUnits.logLik ties (fun _ => 1) b' := by
  have hz : ∀ g, ∀ i ∈ (threeUnits.event g).R, threeUnits.z i = ![0] := by
    intro g i hi
    obtain ⟨g, hg⟩ := g
    obtain ⟨j, hj, rfl⟩ := (Rows.mem_events _).mp hg
    have h1 := (Rows.mem_R.mp hi).2.2
    fin_cases i
    · fin_cases j <;> simp [threeUnits] at h1 hj
    · rfl
    · rfl
  have h2 : ∀ d, Level .breslow threeUnits.event threeUnits.z d := fun d g i hi j hj => by
    simp only [hz g i hi, hz g j hj]
  have h3 : ∀ d, Level ties threeUnits.event threeUnits.z d := fun d => by
    cases ties
    · exact h2 d
    · exact h2 d
    · exact level_exact (h2 d)
    · exact level_exact (h2 d)
  have h4 := (Rows.is_term (r := threeUnits) ties (w := fun _ => 1) fun _ => one_pos).stays (b - b') (level_iff.mpr (h3 _)) b'
  rwa [add_sub_cancel] at h4

end Surpyval.CoxTies

#print axioms Surpyval.CoxTies.ties_efron_breslow
#print axioms Surpyval.CoxTies.ties_exact_kalbfleisch
#print axioms Surpyval.CoxTies.ties_exact_gives_breslow
#print axioms Surpyval.CoxTies.ties_none
#print axioms Surpyval.CoxTies.ties_four_units
#print axioms Surpyval.CoxTies.ties_two_units
#print axioms Surpyval.CoxTies.ties_full_rank_is_not_enough
