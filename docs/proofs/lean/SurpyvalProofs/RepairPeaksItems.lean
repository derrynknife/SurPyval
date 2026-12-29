import SurpyvalProofs.RepairTwoPeaks

/-!
# Imperfect repair: two peaks, of items, and data that have them (`docs/proofs/repair.rst`, Theorem 6)
-/

open Finset Real Filter Topology

namespace Surpyval.RepairPeaksItems

open RepairAges RepairRows Rows RepairBest RepairKijima RepairOnce RepairPeaks RepairTwoPeaks

/-- A minimal repair leaves an item as old as it is, under each of the three. -/
lemma age_minimal (R : Repair) (h : List ℝ) : R.age 1 h = h.sum := by
  cases R with
  | kijimaI => simp [Repair.age, kijimaI]
  | kijimaII =>
    show kijimaII 1 h = h.sum
    induction h with
    | nil => simp [kijimaII]
    | cons x h ih => rw [kijimaII, ih, List.sum_cons]; ring
  | ara m => simp [Repair.age, ara]

lemma old_ofItems {κ : Type*} {R : Repair} {I : κ → Item 0} (hI : ∀ i, (I i).Legal) : Old (ofItems R I) := by
  intro r hr
  have hj : 0 < (r.2 : ℕ) := Nat.pos_of_ne_zero fun e => by simp only [ofItems, e, R.power_zero, lt_irrefl] at hr
  show (I r.1).gaps[0] ≤ R.age 1 ((I r.1).before r.2)
  rw [age_minimal, Item.before, List.sum_reverse]
  have hl : 0 < (I r.1).gaps.length := hj.trans r.2.2
  have : (I r.1).gaps[0] ∈ (I r.1).gaps.take r.2 := by
    rw [List.mem_take_iff_getElem]
    exact ⟨0, lt_min hj hl, rfl⟩
  exact List.single_le_sum (fun x hx => (hI r.1).nonneg x (List.mem_of_mem_take hx)) _ this

variable {κ : Type*} [Fintype κ]

/-- **Theorem 6** of repair.rst: of items under ARA with any memory, without covariates: two peaks, on the two sides of a repair `w` at which
every likelihood is below both. -/
theorem repair_two_peaks_ara {m : Option ℕ} (hm : m ≠ some 0) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (ht : ¬(ofItems (.ara m) I).Tied)
    (h1 : ∀ q ∈ Set.Icc (0 : ℝ) 1, ¬(ofItems (.ara m) I).OneAge q)
    (hS : slopeOne (ofItems (.ara m) I) 0 * slopeOne (ofItems (.ara m) I) 1 < 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ (ofItems (.ara m) I).Dom (Set.Icc 0 1) (Set.Ioi 0),
      ∃ P' ∈ (ofItems (.ara m) I).Dom (Set.Icc 0 1) (Set.Ioi 0), P.1 < w ∧ w < P'.1 ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems (.ara m) I).logLik P.1 P.2.1 P.2.2)
        ((ofItems (.ara m) I).Dom (Set.Icc 0 1) (Set.Ioi 0)) P ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems (.ara m) I).logLik P.1 P.2.1 P.2.2)
        ((ofItems (.ara m) I).Dom (Set.Icc 0 1) (Set.Ioi 0)) P' ∧
      ∀ b, 0 < b → ∀ θ, (ofItems (.ara m) I).logLik w b θ < (ofItems (.ara m) I).logLik P.1 P.2.1 P.2.2 ∧
        (ofItems (.ara m) I).logLik w b θ < (ofItems (.ara m) I).logLik P'.1 P'.2.1 P'.2.2 :=
  two_peaks_ara (ofItems_legal (R := .ara m) hm hI hf (rank_plain hf)) ht h1 hS

/-- **Theorem 6** of repair.rst: of items under Kijima I or II, without covariates, some of which failed twice: a peak below `q = 1`, and beyond
the wall another, or the least upper bound there is `B`. -/
theorem repair_two_peaks_kijima {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (ht : ¬(ofItems R I).Tied) (h2 : Twice (ofItems R I))
    (h1 : ∀ q ∈ Set.Icc (0 : ℝ) 1, ¬(ofItems R I).OneAge q) (hS : slopeOne (ofItems R I) 0 * slopeOne (ofItems R I) 1 < 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ (ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0), P.1 < w ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems R I).logLik P.1 P.2.1 P.2.2) ((ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0)) P ∧
      (∀ b, 0 < b → ∀ θ, (ofItems R I).logLik w b θ < (ofItems R I).logLik P.1 P.2.1 P.2.2) ∧
      ((∃ P' ∈ (ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0), w < P'.1 ∧
        IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems R I).logLik P.1 P.2.1 P.2.2) ((ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0)) P' ∧
        ∀ b, 0 < b → ∀ θ, (ofItems R I).logLik w b θ < (ofItems R I).logLik P'.1 P'.2.1 P'.2.2) ∨
      ∃ θ c, (∀ θ' c', edge (ofItems R I) θ' c' ≤ edge (ofItems R I) θ c) ∧ IsLUB (Beyond (ofItems R I) w) (edge (ofItems R I) θ c)) :=
  two_peaks_kijima (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf (rank_plain hf)) ht (old_ofItems hI) h2 h1 hS

/-- **Theorem 6** of repair.rst: of items under Kijima I or II, without covariates, none of which failed twice: a peak below `q = 1`, and beyond the
wall the least upper bound is `B'`. -/
theorem repair_two_peaks_once {R : Repair} (hR : R = .kijimaI ∨ R = .kijimaII) {I : κ → Item 0} (hI : ∀ i, (I i).Legal)
    (hf : ∃ i, (I i).running = false ∨ 1 < (I i).gaps.length) (h2 : ¬Twice (ofItems R I)) (h1 : ¬(ofItems R I).OneAge 0)
    (hS : slopeOne (ofItems R I) 0 * slopeOne (ofItems R I) 1 < 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ (ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0), P.1 < w ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems R I).logLik P.1 P.2.1 P.2.2) ((ofItems R I).Dom (Set.Ici 0) (Set.Ioi 0)) P ∧
      (∀ b, 0 < b → ∀ θ, (ofItems R I).logLik w b θ < (ofItems R I).logLik P.1 P.2.1 P.2.2) ∧
      ∃ B', IsLUB {L | ∃ b θ, 0 < b ∧ b ≤ 1 ∧ L = firsts (ofItems R I) b θ} B' ∧ IsLUB (Beyond (ofItems R I) w) B' :=
  two_peaks_once (ofItems_legal (by rcases hR with rfl | rfl <;> trivial) hI hf (rank_plain hf)) h2 h1 hS

/-! ## Data that have them -/

/-- One item with the gaps 1, 1, 5, 5, and running for 4 more. -/
def pair : Unit → Item 0 := fun _ => ⟨[1, 1, 5, 5, 4], true, ![]⟩

lemma pair_legal (i : Unit) : (pair i).Legal := by
  refine ⟨by simp [pair], fun x hx => ?_, by simp [pair], fun _ => by simp [pair]⟩
  simp only [pair, List.mem_cons, List.not_mem_nil, or_false] at hx
  rcases hx with rfl | rfl | rfl | rfl | rfl <;> norm_num

lemma pair_fails : ∃ i, (pair i).running = false ∨ 1 < (pair i).gaps.length := ⟨(), Or.inr (by simp [pair])⟩

variable {R : Repair}

/-- The `j`-th row. -/
def row (j : Fin 5) : Σ i, Fin (pair i).gaps.length := ⟨(), j⟩

lemma sum_rows (f : (Σ i, Fin (pair i).gaps.length) → ℝ) : ∑ r, f r = ∑ j : Fin 5, f (row j) := by
  rw [Fintype.sum_sigma, univ_unique, sum_singleton]; rfl

lemma pair_x (j : Fin 5) : (ofItems R pair).x (row j) = ![1, 1, 5, 5, 4] j := by fin_cases j <;> rfl

lemma pair_fail (j : Fin 5) : (ofItems R pair).fail (row j) = ![true, true, true, true, false] j := by fin_cases j <;> rfl

lemma pair_v_one (j : Fin 5) : (ofItems R pair).v (row j) 1 = ![0, 1, 2, 7, 12] j := by
  show R.age 1 ((pair ()).before j) = _
  rw [age_minimal]
  fin_cases j <;> simp [Item.before, pair] <;> norm_num

lemma pair_rows_legal (hR : R.Legal) : (ofItems R pair).Legal := ofItems_legal hR pair_legal pair_fails (rank_plain pair_fails)

lemma pair_n : (fails (ofItems R pair) : ℝ) = 4 := by
  rw [fails, card_filter, Nat.cast_sum, sum_rows]
  simp only [Fin.sum_univ_five, pair_fail]
  simp; norm_num

lemma pair_untied : ¬(ofItems R pair).Tied := by
  rintro ⟨⟨⟨⟩, j⟩, -, hx⟩
  change Fin 5 at j
  have : (ofItems R pair).x (row j) = 0 := hx
  rw [pair_x] at this
  revert this
  fin_cases j <;> simp

/-- No repair puts the four failures at one age: the first two, at 1 and `1 + q`, are at one only for `q = 0`, and there the third is at 5. -/
lemma pair_no_oneAge (hR : R.Legal) {q : ℝ} (hq : 0 ≤ q) : ¬(ofItems R pair).OneAge q := by
  have L := pair_rows_legal hR
  rintro ⟨θ, h1, -⟩
  have hu : ∀ r, 0 < (ofItems R pair).u r q := fun r => L.u_pos (L.x_pos pair_untied r) hq
  have e : ∀ j k : Fin 5, (ofItems R pair).fail (row j) = true → (ofItems R pair).fail (row k) = true →
      (ofItems R pair).u (row j) q = (ofItems R pair).u (row k) q := fun j k hj hk => by
    have h3 := (h1 _ hj).trans ((eta_none θ _).trans ((eta_none θ _).symm.trans (h1 _ hk).symm))
    exact log_injOn_pos (hu _) (hu _) h3
  have v0 : (ofItems R pair).v (row 0) q = 0 := (L.start (row 0) R.power_zero).2 q
  have v1 : (ofItems R pair).v (row 1) q = q := by
    show R.age q [1] = q
    cases R with
    | kijimaI => simp [Repair.age, kijimaI]
    | kijimaII => simp [Repair.age, kijimaII]
    | ara m =>
      have : reach m 1 = 1 := by
        cases m with
        | none => rfl
        | some k => exact min_eq_right (Nat.one_le_iff_ne_zero.2 fun e => hR (by rw [e]))
      simp [Repair.age, ara, this]
  have h01 := e 0 1 (by rw [pair_fail]; rfl) (by rw [pair_fail]; rfl)
  have h02 := e 0 2 (by rw [pair_fail]; rfl) (by rw [pair_fail]; rfl)
  rw [Rows.u, Rows.u, pair_x, pair_x, v0] at h01 h02
  rw [v1] at h01
  simp at h01
  rw [h01, L.v_zero] at h02
  norm_num at h02

lemma log_two_ge : 0.69 < log 2 := by have := log_two_gt_d9; linarith

/-- At perfect repair `S(0)` is above 0 (1.81), ... -/
lemma pair_zero (hR : R.Legal) : 0 < slopeOne (ofItems R pair) 0 := by
  have L := pair_rows_legal hR
  have : slopeOne (ofItems R pair) 0 = 4 - log 5 / 2 - log 4 := by
    simp only [slopeOne, sum_filter, sum_rows, pair_n, Rows.u, L.v_zero, pair_x, pair_fail, Fin.sum_univ_five]
    simp
    ring
  rw [this]
  have h5 := log_lt_sub_one_of_pos (show (0 : ℝ) < 5 by norm_num) (by norm_num)
  have h4 : log 4 = 2 * log 2 := by rw [show (4 : ℝ) = 2 ^ 2 by norm_num, log_pow]; norm_num
  have h2 := log_lt_sub_one_of_pos (show (0 : ℝ) < 2 by norm_num) (by norm_num)
  linarith

/-- ... and at minimal repair `S(1)` is below 0 (-1.97). -/
lemma pair_one : slopeOne (ofItems R pair) 1 < 0 := by
  have : slopeOne (ofItems R pair) 1 = log 2 + log 7 + log 12 - 4 * log 16 + 4 := by
    simp only [slopeOne, sum_filter, sum_rows, pair_n, Rows.u, pair_v_one, pair_x, pair_fail, Fin.sum_univ_five]
    simp
    norm_num
    ring
  rw [this]
  have h16 : log 16 = 4 * log 2 := by rw [show (16 : ℝ) = 2 ^ 4 by norm_num, log_pow]; norm_num
  have h7 : log 7 < 3 * log 2 := by
    rw [show 3 * log 2 = log (2 ^ 3) by rw [log_pow]; norm_num]; exact log_lt_log (by norm_num) (by norm_num)
  have h12 : log 12 < 4 * log 2 := by
    rw [show 4 * log 2 = log (2 ^ 4) by rw [log_pow]; norm_num]; exact log_lt_log (by norm_num) (by norm_num)
  linarith [log_two_ge]

/-- **Theorem 6** of repair.rst, "Data that have them": one item with the gaps 1, 1, 5, 5, and running for 4 more, under ARA with any memory:
two peaks, on the two sides of a repair at which every likelihood is lower. -/
theorem repair_two_peaks_data {m : Option ℕ} (hm : m ≠ some 0) :
    ∃ w ∈ Set.Ioo (0 : ℝ) 1, ∃ P ∈ (ofItems (.ara m) pair).Dom (Set.Icc 0 1) (Set.Ioi 0),
      ∃ P' ∈ (ofItems (.ara m) pair).Dom (Set.Icc 0 1) (Set.Ioi 0), P.1 < w ∧ w < P'.1 ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems (.ara m) pair).logLik P.1 P.2.1 P.2.2)
        ((ofItems (.ara m) pair).Dom (Set.Icc 0 1) (Set.Ioi 0)) P ∧
      IsLocalMaxOn (fun P : ℝ × ℝ × (ℝ × (Fin 0 → ℝ)) => (ofItems (.ara m) pair).logLik P.1 P.2.1 P.2.2)
        ((ofItems (.ara m) pair).Dom (Set.Icc 0 1) (Set.Ioi 0)) P' ∧
      ∀ b, 0 < b → ∀ θ, (ofItems (.ara m) pair).logLik w b θ < (ofItems (.ara m) pair).logLik P.1 P.2.1 P.2.2 ∧
        (ofItems (.ara m) pair).logLik w b θ < (ofItems (.ara m) pair).logLik P'.1 P'.2.1 P'.2.2 :=
  repair_two_peaks_ara hm pair_legal pair_fails pair_untied (fun q hq => pair_no_oneAge (R := .ara m) hm hq.1)
    (mul_neg_of_pos_of_neg (pair_zero (R := .ara m) hm) pair_one)

#print axioms repair_two_peaks_ara
#print axioms repair_two_peaks_kijima
#print axioms repair_two_peaks_once
#print axioms repair_two_peaks_data

end Surpyval.RepairPeaksItems
