import SurpyvalProofs.NonparametricLateOnlyData

/-!
# Late entry: when there is only one best answer

**Theorem 26** of `docs/proofs/nonparametric.rst`, with the definitions of `NonparametricLateOnlyData.lean`.

* `late_only_iff`: (i), the only best answer exactly when the arrows lead from every end to every other.
* `late_slope_neg_of_window`, `late_slope_neg_of_better`: (ii), pieces whose slope is seen to be below 0 from the data alone.
* `late_counts_decide_one`, `late_counts_decide_many`: (iii), the counts can decide.
-/

set_option linter.unusedSectionVars false

open Set Filter Topology

namespace Surpyval.NonparametricLateOnly

open NP

variable {ι : Type*} [Fintype ι]

/-! ## Any supports and windows: the slopes at a best answer -/

section General

variable {κ : Type*} [Fintype κ] {S W : ι → Set κ} {n : ι → ℝ} {p q : κ → ℝ}

lemma best_support (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (h : PieceBest S W n p) (i : ι) : 0 < massOf p (S i) := by
  have h1 : 0 < pieceLik S W n fun _ : κ => 1 := pieceLik_one_pos hSW hS
  refine support_pos hn h.1 (h1.trans_le (h.2.2 _ (fun _ => zero_le_one) fun i => ?_)) i
  obtain ⟨y, hy⟩ := hS i
  exact (massOf_pos fun _ => zero_le_one).2 ⟨y, hSW i hy, one_pos⟩

lemma late_log_lik (hs : ∀ i, 0 < massOf p (S i)) (hw : ∀ i, 0 < massOf p (W i)) : Real.log (pieceLik S W n p) = ∑ i, n i * (Real.log (massOf p (S i)) - Real.log (massOf p (W i))) := by
  have hr : ∀ i, 0 < massOf p (S i) / massOf p (W i) := fun i => div_pos (hs i) (hw i)
  rw [pieceLik, Real.log_prod fun i _ => (Real.rpow_pos_of_pos (hr i) _).ne']
  exact Finset.sum_congr rfl fun i _ => by rw [Real.log_rpow (hr i), Real.log_div (hs i).ne' (hw i).ne']

open Classical in
lemma massOf_add_single (p : κ → ℝ) (k : κ) (ε : ℝ) (A : Set κ) : massOf (fun y => p y + if y = k then ε else 0) A = massOf p A + if k ∈ A then ε else 0 := by
  have e : ∀ y, (if y ∈ A then p y + (if y = k then ε else 0) else 0) = (if y ∈ A then p y else 0) + if y = k then (if k ∈ A then ε else 0) else 0 := fun y => by
    by_cases h : y = k
    · subst h; split_ifs <;> simp
    · simp [h]
  rw [massOf, massOf, Finset.sum_congr rfl fun y _ => e y, Finset.sum_add_distrib, Finset.sum_ite_eq' Finset.univ k]
  simp

/-- At a best answer no slope is above 0. -/
lemma slope_nonpos (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (h : PieceBest S W n p) (k : κ) : slope S W n p k ≤ 0 := by
  classical
  have hs := best_support hSW hS hn h
  have hw : ∀ i, 0 < massOf p (W i) := h.2.1
  by_contra hc
  have hc := not_le.1 hc
  set C := ∑ i, n i / massOf p (S i) ^ 2 with hC
  have C0 : 0 ≤ C := Finset.sum_nonneg fun i _ => div_nonneg (hn i).le (sq_nonneg _)
  -- a little mass more at `k`
  have key : ∀ ε, 0 < ε → ε * slope S W n p k ≤ ε ^ 2 * C := fun ε hε => by
    let q : κ → ℝ := fun y => p y + if y = k then ε else 0
    have q0 : ∀ y, 0 ≤ q y := fun y => add_nonneg (h.1 y) (by split_ifs; exacts [hε.le, le_rfl])
    have grow : ∀ A, massOf p A ≤ massOf q A := fun A => by rw [massOf_add_single]; have : 0 ≤ (if k ∈ A then ε else 0) := by split_ifs; exacts [hε.le, le_rfl]
                                                            linarith
    have qs : ∀ i, 0 < massOf q (S i) := fun i => (hs i).trans_le (grow _)
    have qw : ∀ i, 0 < massOf q (W i) := fun i => (hw i).trans_le (grow _)
    have h1 := Real.log_le_log (pieceLik_pos hSW q0 qs) (h.2.2 q q0 qw)
    rw [late_log_lik qs qw, late_log_lik hs hw] at h1
    have row : ∀ i, ε * ((if k ∈ S i then n i / massOf p (S i) else 0) - if k ∈ W i then n i / massOf p (W i) else 0) - ε ^ 2 * (n i / massOf p (S i) ^ 2) ≤
        n i * (Real.log (massOf q (S i)) - Real.log (massOf q (W i))) - n i * (Real.log (massOf p (S i)) - Real.log (massOf p (W i))) := fun i => by
      have up : Real.log (massOf q (W i)) - Real.log (massOf p (W i)) ≤ if k ∈ W i then ε / massOf p (W i) else 0 := by
        rw [massOf_add_single]
        split_ifs with hk
        · have := Real.log_le_sub_one_of_pos (div_pos (add_pos (hw i) hε) (hw i))
          rw [Real.log_div (add_pos (hw i) hε).ne' (hw i).ne', add_div, div_self (hw i).ne'] at this
          linarith
        · simp
      have down : (if k ∈ S i then ε / massOf p (S i) else 0) - ε ^ 2 / massOf p (S i) ^ 2 ≤ Real.log (massOf q (S i)) - Real.log (massOf p (S i)) := by
        rw [massOf_add_single]
        split_ifs with hk
        · have a0 := hs i
          have h2 := Real.one_sub_inv_le_log_of_pos (div_pos (add_pos a0 hε) a0)
          rw [Real.log_div (add_pos a0 hε).ne' a0.ne'] at h2
          refine le_trans ?_ h2
          rw [inv_div, ← sub_nonneg]
          have : 1 - massOf p (S i) / (massOf p (S i) + ε) - (ε / massOf p (S i) - ε ^ 2 / massOf p (S i) ^ 2) = ε ^ 3 / (massOf p (S i) ^ 2 * (massOf p (S i) + ε)) := by
            have := (add_pos a0 hε).ne'
            field_simp
            ring
          rw [this]; positivity
        · have : 0 ≤ ε ^ 2 / massOf p (S i) ^ 2 := by positivity
          simp; linarith
      have h3 := mul_le_mul_of_nonneg_left (sub_le_sub down up) (hn i).le
      have e : n i * ((if k ∈ S i then ε / massOf p (S i) else 0) - ε ^ 2 / massOf p (S i) ^ 2 - if k ∈ W i then ε / massOf p (W i) else 0) =
          ε * ((if k ∈ S i then n i / massOf p (S i) else 0) - if k ∈ W i then n i / massOf p (W i) else 0) - ε ^ 2 * (n i / massOf p (S i) ^ 2) := by split_ifs <;> ring
      rw [e] at h3; linarith
    have h4 := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => row i
    rw [Finset.sum_sub_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum, ← Finset.mul_sum, Finset.sum_sub_distrib] at h4
    have h5 : ε * slope S W n p k - ε ^ 2 * C ≤ 0 := by rw [slope, hC]; linarith
    linarith
  have h2 := key (slope S W n p k / (2 * (C + 1))) (by positivity)
  have h3 : slope S W n p k / (2 * (C + 1)) * slope S W n p k ≤ slope S W n p k / (2 * (C + 1)) * (slope S W n p k / (2 * (C + 1)) * C) := by
    calc _ ≤ _ := h2
      _ = _ := by ring
  have h4 := le_of_mul_le_mul_left h3 (by positivity)
  rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)] at h4
  nlinarith

open Classical in
/-- The slopes times the changes of the masses, row by row. -/
lemma late_sum_slope (p v : κ → ℝ) : ∑ k, slope S W n p k * v k = ∑ i, n i * (massOf v (S i) / massOf p (S i) - massOf v (W i) / massOf p (W i)) := by
  have e : ∀ (A : ι → Set κ), ∑ k, (∑ i, if k ∈ A i then n i / massOf p (A i) else 0) * v k = ∑ i, n i * (massOf v (A i) / massOf p (A i)) := fun A => by
    simp only [Finset.sum_mul]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl fun i _ => ?_
    generalize massOf p (A i) = a
    rw [massOf, Finset.sum_div, Finset.mul_sum]
    exact Finset.sum_congr rfl fun k _ => by split_ifs <;> ring
  simp only [slope, sub_mul, Finset.sum_sub_distrib, mul_sub]
  rw [e, e]

/-- At a best answer a piece with mass has the slope 0. -/
lemma slope_mul_eq_zero (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (h : PieceBest S W n p) (k : κ) : slope S W n p k * p k = 0 := by
  have h1 : ∑ k, slope S W n p k * p k = 0 := by
    rw [late_sum_slope]
    exact Finset.sum_eq_zero fun i _ => by rw [div_self (best_support hSW hS hn h i).ne', div_self (h.2.1 i).ne', sub_self, mul_zero]
  exact (Finset.sum_eq_zero_iff_of_nonpos fun k _ => mul_nonpos_of_nonpos_of_nonneg (slope_nonpos hSW hS hn h k) (h.1 k)).1 h1 k (Finset.mem_univ k)

/-! ## (ii) -/

/-- What a row whose support is its window adds to a slope is 0. -/
lemma slope_eq_rest (S W : ι → Set κ) (n : ι → ℝ) (p : κ → ℝ) (k : κ) [DecidablePred fun i => S i = W i] [∀ i, Decidable (k ∈ S i)] [∀ i, Decidable (k ∈ W i)] :
    slope S W n p k = ∑ i, if S i = W i then 0 else (if k ∈ S i then n i / massOf p (S i) else 0) - if k ∈ W i then n i / massOf p (W i) else 0 := by
  classical
  rw [slope, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  by_cases h : S i = W i
  · rw [ite_eq_left h, h, sub_self]
  · rw [ite_eq_right h]; congr

/-- **Theorem 26 (ii), first part**, of nonparametric.rst, for any windows. At a best answer a piece that lies in the window of a row whose support is less than its window, and in no support of such a row, has a
slope below 0. -/
theorem late_slope_neg_of_window (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (h : PieceBest S W n p) {k : κ} (hin : ∃ i, S i ≠ W i ∧ k ∈ W i)
    (hout : ∀ i, S i ≠ W i → k ∉ S i) : slope S W n p k < 0 := by
  classical
  rw [slope_eq_rest]
  obtain ⟨i, hi, hk⟩ := hin
  refine Finset.sum_neg' (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
  · split_ifs with h1 h2 h3 h3
    · exact le_rfl
    · exact absurd h2 (hout j h1)
    · exact absurd h2 (hout j h1)
    · rw [zero_sub]; exact neg_nonpos.2 (div_pos (hn j) (h.2.1 j)).le
    · simp
  · rw [ite_eq_right hi, ite_eq_right (hout i hi), ite_eq_left hk, zero_sub]
    exact neg_neg_of_pos (div_pos (hn i) (h.2.1 i))

/-- **Theorem 26 (ii), second part**, for any windows. So has a piece `k` for which there is another, `j`, in every support that holds `k` and in one more, such that every window that holds `j` holds `k`. (Of the
rows whose support is less than their window.) -/
theorem late_slope_neg_of_better (hSW : ∀ i, S i ⊆ W i) (hS : ∀ i, (S i).Nonempty) (hn : ∀ i, 0 < n i) (h : PieceBest S W n p) {k j : κ} (hsup : ∀ i, S i ≠ W i → k ∈ S i → j ∈ S i)
    (hmore : ∃ i, S i ≠ W i ∧ j ∈ S i ∧ k ∉ S i) (hwin : ∀ i, S i ≠ W i → j ∈ W i → k ∈ W i) : slope S W n p k < 0 := by
  classical
  refine lt_of_lt_of_le ?_ (slope_nonpos hSW hS hn h j)
  rw [slope_eq_rest, slope_eq_rest]
  obtain ⟨i, hi, hj, hk⟩ := hmore
  have s0 : ∀ i, 0 < n i / massOf p (S i) := fun i => div_pos (hn i) (best_support hSW hS hn h i)
  have w0 : ∀ i, 0 < n i / massOf p (W i) := fun i => div_pos (hn i) (h.2.1 i)
  refine Finset.sum_lt_sum (fun l _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩
  · by_cases hl : S l = W l
    · rw [ite_eq_left hl, ite_eq_left hl]
    · rw [ite_eq_right hl, ite_eq_right hl]
      refine sub_le_sub ?_ ?_
      · by_cases h1 : k ∈ S l
        · rw [ite_eq_left h1, ite_eq_left (hsup l hl h1)]
        · rw [ite_eq_right h1]; split_ifs; exacts [(s0 l).le, le_rfl]
      · by_cases h1 : j ∈ W l
        · rw [ite_eq_left h1, ite_eq_left (hwin l hl h1)]
        · rw [ite_eq_right h1]; split_ifs; exacts [(w0 l).le, le_rfl]
  · rw [ite_eq_right hi, ite_eq_right hi, ite_eq_right hk, ite_eq_left hj, ite_eq_left (hSW i hj), ite_eq_left (hwin i hi (hSW i hj))]
    linarith [s0 i]

end General

/-! ## (i): masses as what is left at the ends -/

section Ends

variable {K last : ℕ} {a b w : ι → ℕ} {n : ι → ℝ} {p q : Fin K → ℝ}

open Classical in
/-- The mass from the end `m` on. -/
noncomputable def tail (p : Fin K → ℝ) (m : ℕ) : ℝ := ∑ k : Fin K, if m ≤ k then p k else 0

lemma massOf_after (p : Fin K → ℝ) (m : ℕ) : massOf p (after K m) = tail p m := by
  classical
  exact Finset.sum_congr rfl fun k _ => by by_cases hk : m ≤ (k : ℕ) <;> simp [after, hk]

lemma tail_eq (p : Fin K → ℝ) (k : Fin K) : tail p k = p k + tail p (k + 1) := by
  classical
  have e : ∀ l : Fin K, (if (k : ℕ) ≤ l then p l else 0) = (if l = k then p k else 0) + if (k : ℕ) + 1 ≤ l then p l else 0 := fun l => by
    rcases lt_trichotomy (l : ℕ) k with h | h | h
    · rw [ite_eq_right (not_le.2 h), ite_eq_right (fun e => by rw [e] at h; exact lt_irrefl _ h), ite_eq_right (by omega), add_zero]
    · have : l = k := Fin.ext h
      subst this; simp
    · rw [ite_eq_left h.le, ite_eq_right (fun e => by rw [e] at h; exact lt_irrefl _ h), ite_eq_left (by omega), zero_add]
  rw [tail, tail, Finset.sum_congr rfl fun l _ => e l, Finset.sum_add_distrib]
  simp

lemma tail_nonneg (hp : ∀ k, 0 ≤ p k) (m : ℕ) : 0 ≤ tail p m := by
  classical
  exact Finset.sum_nonneg fun k _ => by split_ifs; exacts [hp k, le_rfl]

lemma tail_anti (hp : ∀ k, 0 ≤ p k) {l m : ℕ} (h : l ≤ m) : tail p m ≤ tail p l := by
  classical
  refine Finset.sum_le_sum fun k _ => ?_
  by_cases hk : m ≤ (k : ℕ)
  · rw [ite_eq_left hk, ite_eq_left (h.trans hk)]
  · rw [ite_eq_right hk]; split_ifs; exacts [hp k, le_rfl]

lemma tail_zero (p : Fin K → ℝ) : tail p 0 = ∑ k, p k := by simp [tail]

/-- What the changes of a function of the ends add up to over a run. -/
lemma massOf_run (T : ℕ → ℝ) {l m : ℕ} (hlm : l ≤ m) (hm : m < K) : massOf (fun k : Fin K => T k - T (k + 1)) (run K l m) = T l - T (m + 1) := by
  classical
  have e : massOf (fun k : Fin K => T k - T (k + 1)) (run K l m) = ∑ k ∈ Finset.range K, if l ≤ k ∧ k ≤ m then T k - T (k + 1) else 0 := by
    rw [massOf, ← Fin.sum_univ_eq_sum_range fun k => if l ≤ k ∧ k ≤ m then T k - T (k + 1) else 0]
    exact Finset.sum_congr rfl fun k _ => by by_cases hk : l ≤ (k : ℕ) ∧ (k : ℕ) ≤ m <;> simp [run, hk]
  rw [e, ← Finset.sum_filter]
  have e2 : (Finset.range K).filter (fun k => l ≤ k ∧ k ≤ m) = Finset.Ico l (m + 1) := by
    ext k; simp only [Finset.mem_filter, Finset.mem_range, Finset.mem_Ico]; omega
  have h := Finset.sum_Ico_sub T (show l ≤ m + 1 by omega)
  rw [e2, ← neg_sub, ← h, ← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun _ _ => (neg_sub _ _).symm

lemma massOf_run_after (T : ℕ → ℝ) (hT : T K = 0) {l : ℕ} (hl : l < K) : massOf (fun k : Fin K => T k - T (k + 1)) (after K l) = T l := by
  have h := massOf_run T (show l ≤ K - 1 by omega) (show K - 1 < K by omega)
  have e : run K l (K - 1) = after K l := by ext k; simp only [run, after, mem_ofPred_eq]; have := k.2; omega
  rw [← e, h, show K - 1 + 1 = K by omega, hT, sub_zero]

lemma tail_top (p : Fin K → ℝ) {m : ℕ} (h : K ≤ m) : tail p m = 0 := by
  classical
  exact Finset.sum_eq_zero fun k _ => ite_eq_right (by have := k.2; omega)

lemma eq_steps (p : Fin K → ℝ) : p = fun k : Fin K => tail p k - tail p (k + 1) := by
  funext k; have := tail_eq p k; linarith

lemma massOf_run_tail (p : Fin K → ℝ) {l m : ℕ} (hlm : l ≤ m) (hm : m < K) : massOf p (run K l m) = tail p l - tail p (m + 1) := by
  conv_lhs => rw [eq_steps p]
  exact massOf_run _ hlm hm

abbrev sup (K : ℕ) (a b : ι → ℕ) (i : ι) : Set (Fin K) := run K (a i) (b i)
abbrev win (K : ℕ) (w : ι → ℕ) (i : ι) : Set (Fin K) := after K (w i)

variable (h : IsLateRows K a b w n last)
include h

lemma sup_sub (i : ι) : sup K a b i ⊆ win K w i := fun _ hk => (h.entry i).trans hk.1

lemma sup_some (i : ι) : (sup K a b i).Nonempty := ⟨⟨a i, (h.order i).trans_lt (h.inside i)⟩, le_rfl, h.order i⟩

lemma last_lt : last < K := by obtain ⟨i, hi⟩ := h.at_last; rw [← hi]; exact (h.order i).trans_lt (h.inside i)

/-- A best answer has no mass after the last start of a support, and some there. -/
lemma tail_last (hp : PieceBest (sup K a b) (win K w) n p) : tail p (last + 1) = 0 ∧ ∀ k ≤ last, 0 < tail p k := by
  classical
  have hsub := sup_sub h
  have hsome := sup_some h
  have none : ∀ k : Fin K, last < k → p k = 0 := fun k hk => by
    set l : Fin K := ⟨last, last_lt h⟩ with hl
    have hne : l ≠ k := fun e => by rw [← e] at hk; exact lt_irrefl _ hk
    have hwin : ∀ i, l ∈ win K w i ∧ k ∈ win K w i := fun i => ⟨(h.entry i).trans (h.le_last i), ((h.entry i).trans (h.le_last i)).trans hk.le⟩
    have hss : ∀ i, k ∈ sup K a b i → l ∈ sup K a b i := fun i hi => ⟨h.le_last i, hk.le.trans hi.2⟩
    obtain ⟨i, hi⟩ := h.apart l k hne
    have hi' : l ∈ sup K a b i ∧ k ∉ sup K a b i := by
      have h1 := hwin i
      have h2 := hss i
      by_contra hc
      exact hi ⟨⟨fun hl => by by_contra hk; exact hc ⟨hl, hk⟩, h2⟩, ⟨fun _ => h1.2, fun _ => h1.1⟩⟩
    have hslope : slope (sup K a b) (win K w) n p k < 0 := by
      refine lt_of_lt_of_le ?_ (slope_nonpos hsub hsome h.pos hp l)
      have s0 : ∀ i, 0 < n i / massOf p (sup K a b i) := fun i => div_pos (h.pos i) (best_support hsub hsome h.pos hp i)
      rw [slope, slope]
      have e : (∑ i, if k ∈ win K w i then n i / massOf p (win K w i) else 0) = ∑ i, if l ∈ win K w i then n i / massOf p (win K w i) else 0 :=
        Finset.sum_congr rfl fun j _ => by rw [ite_eq_left (hwin j).1, ite_eq_left (hwin j).2]
      rw [e]
      refine sub_lt_sub_right (Finset.sum_lt_sum (fun j _ => ?_) ⟨i, Finset.mem_univ i, ?_⟩) _
      · by_cases h1 : k ∈ sup K a b j
        · rw [ite_eq_left h1, ite_eq_left (hss j h1)]
        · rw [ite_eq_right h1]; split_ifs; exacts [(s0 j).le, le_rfl]
      · rw [ite_eq_right hi'.2, ite_eq_left hi'.1]; exact s0 i
    exact (mul_eq_zero.1 (slope_mul_eq_zero hsub hsome h.pos hp k)).resolve_left hslope.ne
  have h0 : tail p (last + 1) = 0 := Finset.sum_eq_zero fun k _ => by split_ifs with hk; exacts [none k hk, rfl]
  refine ⟨h0, fun k hk => ?_⟩
  obtain ⟨i, hi⟩ := h.at_last
  have h1 := best_support hsub hsome h.pos hp i
  rw [massOf_run_tail p (h.order i) (h.inside i), tail_anti hp.1 (show last + 1 ≤ b i + 1 by have := h.order i; omega) |>.antisymm (by rw [h0]; exact tail_nonneg hp.1 _), h0, sub_zero, hi] at h1
  exact h1.trans_le (tail_anti hp.1 hk)

/-- What a row says of the tails. -/
lemma tail_after_last (hp : PieceBest (sup K a b) (win K w) n p) {m : ℕ} (hm : last < m) : tail p m = 0 :=
  le_antisymm ((tail_anti hp.1 (Nat.succ_le_of_lt hm)).trans (tail_last h hp).1.le) (tail_nonneg hp.1 _)

omit h in
/-- The concavity of a row: `x` and `y` are what is left at the two ends of its support, `e` how much more the hazard gains between them. -/
lemma log_row {x y e : ℝ} (hy : 0 < y) (hxy : y < x) (hq : 0 < x - y * Real.exp (-e)) : Real.log (x - y * Real.exp (-e)) ≤ Real.log (x - y) + e * (y / (x - y)) ∧
    (Real.log (x - y * Real.exp (-e)) = Real.log (x - y) + e * (y / (x - y)) → e = 0) := by
  have hd := sub_pos.2 hxy
  have h1 := Real.log_le_sub_one_of_pos (div_pos hq hd)
  rw [Real.log_div hq.ne' hd.ne'] at h1
  have e1 : (x - y * Real.exp (-e)) / (x - y) - 1 = (1 - Real.exp (-e)) * (y / (x - y)) := by field_simp; ring
  rw [e1] at h1
  have hr : 0 < y / (x - y) := div_pos hy hd
  have h2 : 1 - Real.exp (-e) ≤ e := by linarith [Real.add_one_le_exp (-e)]
  refine ⟨by linarith [mul_le_mul_of_nonneg_right h2 hr.le], fun h => ?_⟩
  by_contra he
  have h3 : 1 - Real.exp (-e) < e := by linarith [Real.add_one_lt_exp (neg_ne_zero.2 he)]
  linarith [mul_lt_mul_of_pos_right h3 hr]

/-- **The comparison of a best answer with any other masses** that have the tails `tail p k * exp (-d k)` up to `last` and none after it. Two sums, of which none is above 0, say how much less likely they are. -/
lemma compare (hp : PieceBest (sup K a b) (win K w) n p) {d : ℕ → ℝ} (hd : ∀ k, last < k → d k = 0) (hq0 : ∀ k, 0 ≤ q k) (hq : ∀ k, tail q k = tail p k * Real.exp (-d k))
    (hqs : ∀ i, 0 < massOf q (sup K a b i)) :
    (∀ i, Real.log (massOf q (sup K a b i)) - Real.log (massOf q (win K w i)) - (Real.log (massOf p (sup K a b i)) - Real.log (massOf p (win K w i))) ≤
      massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) / massOf p (sup K a b i) -
        massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) / massOf p (win K w i)) ∧
    (∀ i, b i < last → Real.log (massOf q (sup K a b i)) - Real.log (massOf q (win K w i)) - (Real.log (massOf p (sup K a b i)) - Real.log (massOf p (win K w i))) =
      massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) / massOf p (sup K a b i) -
        massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) / massOf p (win K w i) → d (b i + 1) = d (a i)) ∧
    (∀ i, (b i < last → d (b i + 1) = d (a i)) → Real.log (massOf q (sup K a b i)) - Real.log (massOf q (win K w i)) - (Real.log (massOf p (sup K a b i)) - Real.log (massOf p (win K w i))) =
      massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) / massOf p (sup K a b i) -
        massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) / massOf p (win K w i)) := by
  have hps := best_support (sup_sub h) (sup_some h) h.pos hp
  let g : ℕ → ℝ := fun k => -(d k * tail p k)
  have eg : (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) = fun k : Fin K => g k - g (k + 1) := by funext k; simp only [g]; ring
  have hK : g K = 0 := by simp [g, tail_top p le_rfl]
  -- all that a row says, in the tails `x`, `y`, `z` at `a i`, `b i + 1`, `w i`
  have base : ∀ i, massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) = d (b i + 1) * tail p (b i + 1) - d (a i) * tail p (a i) ∧
      massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) = -(d (w i) * tail p (w i)) := fun i => by
    rw [eg, massOf_run g (h.order i) (h.inside i), massOf_run_after g hK ((h.entry i).trans_lt ((h.order i).trans_lt (h.inside i)))]
    exact ⟨by simp only [g]; ring, rfl⟩
  have hTw : ∀ i, 0 < tail p (w i) := fun i => (tail_last h hp).2 _ ((h.entry i).trans (h.le_last i))
  have hTa : ∀ i, 0 < tail p (a i) := fun i => (tail_last h hp).2 _ (h.le_last i)
  have winlog : ∀ i, Real.log (massOf q (win K w i)) = Real.log (massOf p (win K w i)) - d (w i) := fun i => by
    rw [massOf_after, massOf_after, hq, Real.log_mul (hTw i).ne' (Real.exp_pos _).ne', Real.log_exp]; ring
  have winr : ∀ i, -(d (w i) * tail p (w i)) / massOf p (win K w i) = -d (w i) := fun i => by rw [massOf_after]; have := (hTw i).ne'; field_simp
  -- a row whose support goes past `last`
  have far : ∀ i, last ≤ b i → Real.log (massOf q (sup K a b i)) = Real.log (massOf p (sup K a b i)) - d (a i) ∧
      (d (b i + 1) * tail p (b i + 1) - d (a i) * tail p (a i)) / massOf p (sup K a b i) = -d (a i) := fun i hi => by
    have h0 : tail p (b i + 1) = 0 := tail_after_last h hp (by omega)
    rw [massOf_run_tail q (h.order i) (h.inside i), massOf_run_tail p (h.order i) (h.inside i), hq, hq, h0, zero_mul, sub_zero, sub_zero, mul_zero, zero_sub,
      Real.log_mul (hTa i).ne' (Real.exp_pos _).ne', Real.log_exp]
    have := (hTa i).ne'
    exact ⟨by ring, by field_simp⟩
  -- a row whose support ends before it
  have near : ∀ i, b i < last → 0 < tail p (b i + 1) ∧ tail p (b i + 1) < tail p (a i) ∧ 0 < tail p (a i) - tail p (b i + 1) * Real.exp (-(d (b i + 1) - d (a i))) ∧
      Real.log (massOf q (sup K a b i)) = Real.log (tail p (a i) - tail p (b i + 1) * Real.exp (-(d (b i + 1) - d (a i)))) - d (a i) ∧
      (d (b i + 1) * tail p (b i + 1) - d (a i) * tail p (a i)) / massOf p (sup K a b i) = -d (a i) + (d (b i + 1) - d (a i)) * (tail p (b i + 1) / (tail p (a i) - tail p (b i + 1))) := fun i hi => by
    have h1 := hps i
    have h2 := hqs i
    have h3 := (tail_last h hp).2 (b i + 1) (by omega)
    rw [massOf_run_tail p (h.order i) (h.inside i)] at h1 ⊢
    rw [massOf_run_tail q (h.order i) (h.inside i), hq, hq] at h2 ⊢
    have e : tail p (a i) * Real.exp (-d (a i)) - tail p (b i + 1) * Real.exp (-d (b i + 1)) = (tail p (a i) - tail p (b i + 1) * Real.exp (-(d (b i + 1) - d (a i)))) * Real.exp (-d (a i)) := by
      rw [sub_mul, mul_assoc, ← Real.exp_add]; ring_nf
    rw [e] at h2 ⊢
    have h4 := pos_of_mul_pos_left h2 (Real.exp_pos _).le
    refine ⟨h3, sub_pos.1 h1, h4, ?_, ?_⟩
    · rw [Real.log_mul h4.ne' (Real.exp_pos _).ne', Real.log_exp]; ring
    · have := h1.ne'; field_simp; ring
  refine ⟨fun i => ?_, fun i hi he => ?_, fun i he => ?_⟩
  · rw [(base i).1, (base i).2, winr, winlog]
    rcases lt_or_ge (b i) last with hi | hi
    · obtain ⟨h1, h2, h3, h4, h5⟩ := near i hi
      have := (log_row h1 h2 h3).1
      rw [h4, h5, massOf_run_tail p (h.order i) (h.inside i)]; linarith
    · obtain ⟨h1, h2⟩ := far i hi
      rw [h1, h2]; linarith
  · obtain ⟨h1, h2, h3, h4, h5⟩ := near i hi
    rw [(base i).1, (base i).2, winr, winlog, h4, h5, massOf_run_tail p (h.order i) (h.inside i)] at he
    have := (log_row h1 h2 h3).2 (by linarith)
    linarith
  · rw [(base i).1, (base i).2, winr, winlog]
    rcases lt_or_ge (b i) last with hi | hi
    · obtain ⟨h1, h2, h3, h4, h5⟩ := near i hi
      rw [h4, h5, massOf_run_tail p (h.order i) (h.inside i), he hi, sub_self, neg_zero, Real.exp_zero, mul_one, zero_mul, add_zero]; ring
    · obtain ⟨h1, h2⟩ := far i hi
      rw [h1, h2]; ring

/-- The slopes times the changes: only the pieces without mass are left. -/
lemma slope_steps (hp : PieceBest (sup K a b) (win K w) n p) (d : ℕ → ℝ) :
    ∑ i, n i * (massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) / massOf p (sup K a b i) -
        massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) / massOf p (win K w i)) =
      ∑ k : Fin K, slope (sup K a b) (win K w) n p k * (tail p (k + 1) * (d (k + 1) - d k)) := by
  rw [← late_sum_slope]
  refine Finset.sum_congr rfl fun k _ => ?_
  have h1 := slope_mul_eq_zero (sup_sub h) (sup_some h) h.pos hp k
  rw [tail_eq p k]
  linear_combination (-d k) * h1

/-- **Theorem 26 (i)** of nonparametric.rst. Every window runs to the last piece, `p` is a best answer with the sum 1, and no two pieces lie in the same supports and windows. It is the only one exactly when the
arrows lead from every end to every other. (That each piece lies in some support, as the page has it, is not needed.) -/
theorem late_only_iff (hp : Best (sup K a b) (win K w) n p) : (∀ q, Best (sup K a b) (win K w) n q → q = p) ↔
    ∀ e ≤ last, ∀ f ≤ last, Relation.ReflTransGen (Arrow K a b last p (slope (sup K a b) (win K w) n p)) e f := by
  classical
  have hsub := sup_sub h
  have hsome := sup_some h
  have hps := best_support hsub hsome h.pos hp.1
  have hD := slope_nonpos hsub hsome h.pos hp.1
  obtain ⟨hTl, hTpos⟩ := tail_last h hp.1
  constructor
  · -- if the arrows do not lead from `e` to `f`, there is another
    intro honly
    by_contra hc
    push Not at hc
    obtain ⟨e, he, f, hf, hef⟩ := hc
    set A := Arrow K a b last p (slope (sup K a b) (win K w) n p) with hA
    let r : ℕ → ℝ := fun k => if Relation.ReflTransGen A e k then 1 else 0
    have r01 : ∀ k, r k = 0 ∨ r k = 1 := fun k => by by_cases hk : Relation.ReflTransGen A e k <;> simp [r, hk]
    have up : ∀ {k l}, A k l → r k ≤ r l := fun {k l} hkl => by
      by_cases hk : Relation.ReflTransGen A e k
      · simp [r, hk, hk.tail hkl]
      · simp only [r, hk, if_false]; split_ifs; exacts [zero_le_one, le_rfl]
    -- a step small enough for the pieces with mass
    obtain ⟨ε, hε, hsmall⟩ : ∃ ε > 0, ∀ k : Fin K, 0 < p k → (k : ℕ) < last → tail p (k + 1) * Real.exp ε ≤ tail p k := by
      have hev : ∀ᶠ ε in 𝓝[>] (0 : ℝ), ∀ k : Fin K, 0 < p k → (k : ℕ) < last → tail p (k + 1) * Real.exp ε ≤ tail p k := by
        refine Filter.eventually_all.2 fun k => ?_
        by_cases hk : 0 < p k
        · have hlt : tail p (k + 1) * Real.exp 0 < tail p k := by rw [Real.exp_zero, mul_one, tail_eq p k]; linarith
          have hcont : Continuous fun ε : ℝ => tail p (k + 1) * Real.exp ε := by fun_prop
          have := (hcont.tendsto 0).eventually (gt_mem_nhds hlt)
          exact (this.filter_mono nhdsWithin_le_nhds).mono fun ε h1 _ _ => h1.le
        · exact .of_forall fun _ h1 => absurd h1 hk
      obtain ⟨ε, h1, h2⟩ := (hev.and self_mem_nhdsWithin).exists
      exact ⟨ε, h2, h1⟩
    let d : ℕ → ℝ := fun k => if k ≤ last then ε * (r k - r 0) else 0
    let q : Fin K → ℝ := fun k => tail p k * Real.exp (-d k) - tail p (k + 1) * Real.exp (-d (k + 1))
    have hd : ∀ k, last < k → d k = 0 := fun k hk => ite_eq_right (not_le.2 hk)
    have hq0 : ∀ k, 0 ≤ q k := fun k => by
      rcases lt_or_ge (k : ℕ) last with hk | hk
      · have e1 : d k = ε * (r k - r 0) := ite_eq_left hk.le
        have e2 : d (k + 1) = ε * (r (k + 1) - r 0) := ite_eq_left hk
        have T0 := (hTpos (k + 1) hk).le
        rcases (hp.1.1 k).eq_or_lt with hpk | hpk
        · -- a piece without mass
          have hT : tail p k = tail p (k + 1) := by rw [tail_eq p k, ← hpk, zero_add]
          have hr : r k ≤ r (k + 1) := by
            rcases (hD k).eq_or_lt with h0 | h0
            · exact up (.level k hk hpk.symm h0)
            · exact up (.fall_up k hk h0)
          have : Real.exp (-d (k + 1)) ≤ Real.exp (-d k) := Real.exp_le_exp.2 (by rw [e1, e2]; nlinarith)
          simp only [q, hT]
          have := mul_le_mul_of_nonneg_left this T0
          linarith
        · have h1 := hsmall k hpk hk
          have h2 : Real.exp (-d (k + 1)) ≤ Real.exp ε * Real.exp (-d k) := by
            rw [← Real.exp_add]; refine Real.exp_le_exp.2 ?_
            rw [e1, e2]; rcases r01 k with h3 | h3 <;> rcases r01 (k + 1) with h4 | h4 <;> rw [h3, h4] <;> nlinarith
          have h3 := mul_le_mul_of_nonneg_left h2 T0
          have h4 := mul_le_mul_of_nonneg_right h1 (Real.exp_pos (-d k)).le
          simp only [q]
          linarith
      · have h0 : tail p (k + 1) = 0 := tail_after_last h hp.1 (by omega)
        simp only [q, h0, zero_mul, sub_zero]
        exact mul_nonneg (tail_nonneg hp.1.1 _) (Real.exp_pos _).le
    have hqT : ∀ k, tail q k = tail p k * Real.exp (-d k) := fun k => by
      rcases lt_or_ge k K with hk | hk
      · rw [← massOf_after]
        exact massOf_run_after (fun k => tail p k * Real.exp (-d k)) (by simp only [tail_top p le_rfl, zero_mul]) hk
      · rw [tail_top q hk, tail_top p hk, zero_mul]
    have hrow : ∀ i, b i < last → d (b i + 1) = d (a i) := fun i hi => by
      have h1 : r (a i) = r (b i + 1) := le_antisymm (up (.row_up i hi)) (up (.row_down i hi))
      simp only [d]
      rw [ite_eq_left (show b i + 1 ≤ last from hi), ite_eq_left (h.le_last i), h1]
    have hqs : ∀ i, 0 < massOf q (sup K a b i) := fun i => by
      have h1 := hps i
      rw [massOf_run_tail p (h.order i) (h.inside i)] at h1
      rw [massOf_run_tail q (h.order i) (h.inside i), hqT, hqT]
      rcases lt_or_ge (b i) last with hi | hi
      · rw [hrow i hi, ← sub_mul]; exact mul_pos h1 (Real.exp_pos _)
      · rw [tail_after_last h hp.1 (show last < b i + 1 by omega)] at h1 ⊢
        rw [zero_mul, sub_zero]; exact mul_pos (by linarith) (Real.exp_pos _)
    have hqw : ∀ i, 0 < massOf q (win K w i) := fun i => (hqs i).trans_le (massOf_mono hq0 (hsub i))
    obtain ⟨-, -, hsame⟩ := compare h hp.1 hd hq0 hqT hqs
    have hlik : pieceLik (sup K a b) (win K w) n q = pieceLik (sup K a b) (win K w) n p := by
      refine Real.log_injOn_pos (mem_Ioi.2 (pieceLik_pos hsub hq0 hqs)) (mem_Ioi.2 (pieceLik_pos hsub hp.1.1 hps)) ?_
      rw [late_log_lik hqs hqw, late_log_lik hps hp.1.2.1, ← sub_eq_zero, ← Finset.sum_sub_distrib]
      have h1 := slope_steps h hp.1 d
      have h2 : ∑ k : Fin K, slope (sup K a b) (win K w) n p k * (tail p (k + 1) * (d (k + 1) - d k)) = 0 := by
        refine Finset.sum_eq_zero fun k _ => ?_
        rcases (hD k).eq_or_lt with h0 | h0
        · rw [h0, zero_mul]
        · rcases lt_or_ge (k : ℕ) last with hk | hk
          · have h3 : r k = r (k + 1) := le_antisymm (up (.fall_up k hk h0)) (up (.fall_down k hk h0))
            have e1 : d k = ε * (r k - r 0) := ite_eq_left hk.le
            have e2 : d (k + 1) = ε * (r (k + 1) - r 0) := ite_eq_left hk
            rw [e1, e2, h3, sub_self, mul_zero, mul_zero]
          · rw [tail_after_last h hp.1 (show last < k + 1 by omega), zero_mul, mul_zero]
      rw [h2] at h1
      rw [← h1]
      exact Finset.sum_congr rfl fun i _ => by rw [← hsame i (hrow i)]; ring
    have hqb : Best (sup K a b) (win K w) n q := by
      refine ⟨⟨hq0, hqw, fun q' h1 h2 => hlik ▸ hp.1.2.2 q' h1 h2⟩, ?_⟩
      rw [← tail_zero, hqT, tail_zero, hp.2]
      have : d 0 = 0 := by simp [d]
      rw [this, neg_zero, Real.exp_zero, mul_one]
    have heq := honly q hqb
    have hsameT : ∀ k ≤ last, r k = r 0 := fun k hk => by
      have h1 := hqT k
      rw [heq] at h1
      have h2 := hTpos k hk
      have h3 : Real.exp (-d k) = 1 := by
        have : tail p k * Real.exp (-d k) = tail p k * 1 := by rw [← h1, mul_one]
        exact mul_left_cancel₀ h2.ne' this
      rw [Real.exp_eq_one_iff, neg_eq_zero] at h3
      have e1 : d k = ε * (r k - r 0) := ite_eq_left hk
      rw [e1] at h3
      linarith [(mul_eq_zero.1 h3).resolve_left hε.ne']
    have h1 : r e = 1 := by simp [r, Relation.ReflTransGen.refl]
    have h2 : r f = 0 := by simp [r, hef]
    linarith [hsameT e he, hsameT f hf]
  · -- if they lead everywhere, any other best answer has the same tails
    intro hall q hq
    have hqs := best_support hsub hsome h.pos hq.1
    obtain ⟨hTl', hTpos'⟩ := tail_last h hq.1
    let d : ℕ → ℝ := fun k => if k ≤ last then Real.log (tail p k / tail q k) else 0
    have hd : ∀ k, last < k → d k = 0 := fun k hk => ite_eq_right (not_le.2 hk)
    have hqT : ∀ k, tail q k = tail p k * Real.exp (-d k) := fun k => by
      rcases le_or_gt k last with hk | hk
      · have h1 := hTpos k hk
        have h2 := hTpos' k hk
        have e : d k = Real.log (tail p k / tail q k) := ite_eq_left hk
        rw [e, Real.exp_neg, Real.exp_log (div_pos h1 h2)]; field_simp
      · rw [tail_after_last h hq.1 hk, tail_after_last h hp.1 hk, zero_mul]
    obtain ⟨hle, heq, -⟩ := compare h hp.1 hd hq.1.1 hqT hqs
    have hstep : ∀ k : Fin K, slope (sup K a b) (win K w) n p k * (tail p (k + 1) * (d (k + 1) - d k)) ≤ 0 ∧ (p k = 0 → (k : ℕ) < last → d k ≤ d (k + 1)) := fun k => by
      have mono : p k = 0 → (k : ℕ) < last → d k ≤ d (k + 1) := fun h0 hk => by
        have hT : tail p k = tail p (k + 1) := by rw [tail_eq p k, h0, zero_add]
        have h1 := tail_anti hq.1.1 (Nat.le_succ (k : ℕ))
        rw [Nat.succ_eq_add_one, hqT, hqT, hT] at h1
        have := Real.exp_le_exp.1 (le_of_mul_le_mul_left h1 (hTpos (k + 1) hk))
        linarith
      refine ⟨?_, mono⟩
      rcases (hD k).eq_or_lt with h0 | h0
      · rw [h0, zero_mul]
      · have hpk : p k = 0 := (mul_eq_zero.1 (slope_mul_eq_zero hsub hsome h.pos hp.1 k)).resolve_left h0.ne
        rcases lt_or_ge (k : ℕ) last with hk | hk
        · exact mul_nonpos_of_nonpos_of_nonneg h0.le (mul_nonneg (hTpos _ hk).le (sub_nonneg.2 (mono hpk hk)))
        · rw [tail_after_last h hp.1 (show last < k + 1 by omega), zero_mul, mul_zero]
    have hlog : Real.log (pieceLik (sup K a b) (win K w) n q) = Real.log (pieceLik (sup K a b) (win K w) n p) :=
      congrArg _ (le_antisymm (hp.1.2.2 q hq.1.1 hq.1.2.1) (hq.1.2.2 p hp.1.1 hp.1.2.1))
    rw [late_log_lik hqs hq.1.2.1, late_log_lik hps hp.1.2.1, ← sub_eq_zero, ← Finset.sum_sub_distrib] at hlog
    have h1 := slope_steps h hp.1 d
    have hrows : ∀ i ∈ Finset.univ, n i * (Real.log (massOf q (sup K a b i)) - Real.log (massOf q (win K w i))) - n i * (Real.log (massOf p (sup K a b i)) - Real.log (massOf p (win K w i))) ≤
        n i * (massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) / massOf p (sup K a b i) -
          massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) / massOf p (win K w i)) := fun i _ => by
      have := mul_le_mul_of_nonneg_left (hle i) (h.pos i).le
      linarith
    have h2 := Finset.sum_le_sum hrows
    have h3 : ∑ k : Fin K, slope (sup K a b) (win K w) n p k * (tail p (k + 1) * (d (k + 1) - d k)) = 0 := le_antisymm (Finset.sum_nonpos fun k _ => (hstep k).1) (by rw [← h1, ← hlog]; exact h2)
    have h4 := (Finset.sum_eq_zero_iff_of_nonpos fun k _ => (hstep k).1).1 h3
    have h5 : ∀ i, n i * (Real.log (massOf q (sup K a b i)) - Real.log (massOf q (win K w i))) - n i * (Real.log (massOf p (sup K a b i)) - Real.log (massOf p (win K w i))) =
        n i * (massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (sup K a b i) / massOf p (sup K a b i) -
          massOf (fun k : Fin K => d (k + 1) * tail p (k + 1) - d k * tail p k) (win K w i) / massOf p (win K w i)) := fun i =>
      (Finset.sum_eq_sum_iff_of_le hrows).1 (by rw [hlog, h1, h3]) i (Finset.mem_univ i)
    have hrow : ∀ i, b i < last → d (b i + 1) = d (a i) := fun i hi => heq i hi (mul_left_cancel₀ (h.pos i).ne' (by linarith [h5 i]))
    -- the numbers do not fall along an arrow
    have along : ∀ {e f}, Arrow K a b last p (slope (sup K a b) (win K w) n p) e f → d e ≤ d f := fun {e f} hef => by
      have fall : ∀ k : Fin K, (k : ℕ) < last → slope (sup K a b) (win K w) n p k < 0 → d (k + 1) = d k := fun k hk h0 => by
        have h6 := (mul_eq_zero.1 (h4 k (Finset.mem_univ k))).resolve_left h0.ne
        have h7 := (mul_eq_zero.1 h6).resolve_left (hTpos _ hk).ne'
        linarith
      cases hef with
      | row_up i hi => exact (hrow i hi).ge
      | row_down i hi => exact (hrow i hi).le
      | fall_up k hk h0 => exact (fall k hk h0).ge
      | fall_down k hk h0 => exact (fall k hk h0).le
      | level k hk h0 _ => exact (hstep k).2 h0 hk
    have path : ∀ {e f}, Relation.ReflTransGen (Arrow K a b last p (slope (sup K a b) (win K w) n p)) e f → d e ≤ d f := fun {e f} hef => by
      induction hef with
      | refl => exact le_rfl
      | tail _ h1 ih => exact ih.trans (along h1)
    have d0 : d 0 = 0 := by
      have h6 := hqT 0
      rw [tail_zero, tail_zero, hq.2, hp.2, one_mul] at h6
      have := (Real.exp_eq_one_iff _).1 h6.symm
      linarith
    have dall : ∀ k, d k = 0 := fun k => by
      rcases le_or_gt k last with hk | hk
      · exact le_antisymm ((path (hall k hk 0 (Nat.zero_le _))).trans d0.le) (d0.ge.trans (path (hall 0 (Nat.zero_le _) k hk)))
      · exact hd k hk
    have hT : ∀ k, tail q k = tail p k := fun k => by rw [hqT, dall, neg_zero, Real.exp_zero, mul_one]
    rw [eq_steps q, eq_steps p]
    funext k
    simp only [hT]

end Ends

/-! ## (iii): the counts can decide -/

section Counts

/-- The page's three kinds of rows, on the pieces 0, 1, 2: the support 0 to 1 once and 1 to 2 `v` times in the window from 0, and the support 2 once in the window from 1. -/
def exA : Fin 3 → ℕ := ![0, 1, 2]
def exB : Fin 3 → ℕ := ![1, 2, 2]
def exW : Fin 3 → ℕ := ![0, 0, 1]
def exN (v : ℝ) : Fin 3 → ℝ := ![1, v, 1]

/-- They are rows with late entry, and each piece lies in a support. -/
lemma ex_rows {v : ℝ} (hv : 0 < v) : IsLateRows 3 exA exB exW (exN v) 2 where
  entry := by decide
  order := by decide
  inside := by decide
  pos := by intro i; fin_cases i <;> simp [exN, hv]
  le_last := by decide
  at_last := by decide
  apart := by
    intro k l hkl
    have h1 : ∀ m : Fin 3, m ∈ run 3 (exA 1) (exB 1) ↔ m ≠ 0 := by
      show ∀ m : Fin 3, (exA 1 ≤ (m : ℕ) ∧ (m : ℕ) ≤ exB 1) ↔ m ≠ 0
      decide
    have h0 : ∀ m : Fin 3, m ∈ run 3 (exA 0) (exB 0) ↔ m ≠ 2 := by
      show ∀ m : Fin 3, (exA 0 ≤ (m : ℕ) ∧ (m : ℕ) ≤ exB 0) ↔ m ≠ 2
      decide
    by_cases hz : k = 0 ∨ l = 0
    · refine ⟨1, fun h => ?_⟩
      have := h.1
      rw [h1, h1] at this
      rcases hz with e | e <;> subst e <;> simp_all
    · refine ⟨0, fun h => ?_⟩
      have := h.1
      rw [h0, h0] at this
      push Not at hz
      omega

lemma ex_lik (v : ℝ) (p : Fin 3 → ℝ) : pieceLik (sup 3 exA exB) (win 3 exW) (exN v) p =
    ((p 0 + p 1) / (p 0 + p 1 + p 2)) * ((p 1 + p 2) / (p 0 + p 1 + p 2)) ^ v * (p 2 / (p 1 + p 2)) := by
  simp [pieceLik, massOf, Fin.prod_univ_three, Fin.sum_univ_three, run, after, exA, exB, exW, exN]

lemma ex_window {p : Fin 3 → ℝ} (hw : ∀ i, 0 < massOf p (win 3 exW i)) : 0 < p 1 + p 2 ∧ 0 < p 0 + p 1 + p 2 := by
  have h0 := hw 0
  have h2 := hw 2
  simp [massOf, Fin.sum_univ_three, after, exW] at h0 h2
  exact ⟨h2, h0⟩

lemma ex_window' {p : Fin 3 → ℝ} (h1 : 0 < p 1 + p 2) (h2 : 0 < p 0 + p 1 + p 2) : ∀ i, 0 < massOf p (win 3 exW i) := by
  intro i; fin_cases i <;> simp [massOf, Fin.sum_univ_three, after, exW] <;> linarith

/-- **Theorem 26 (iii)** of nonparametric.rst: no condition on the supports and windows alone is exact. With these supports and windows and `v = 1` there are many best answers: any split of a half between the first two pieces. -/
theorem late_counts_decide_many {t : ℝ} (h0 : 0 ≤ t) (h1 : t ≤ 1 / 2) : Best (sup 3 exA exB) (win 3 exW) (exN 1) ![t, 1 / 2 - t, 1 / 2] := by
  refine ⟨⟨fun k => ?_, ex_window' (by show 0 < 1 / 2 - t + 1 / 2; linarith) (by show 0 < t + (1 / 2 - t) + 1 / 2; linarith), fun q hq hw => ?_⟩, by simp [Fin.sum_univ_three]; norm_num⟩
  · fin_cases k <;> simp <;> linarith
  · obtain ⟨w1, w2⟩ := ex_window hw
    rw [ex_lik, ex_lik, Real.rpow_one, Real.rpow_one]
    have e1 : (q 0 + q 1) / (q 0 + q 1 + q 2) * ((q 1 + q 2) / (q 0 + q 1 + q 2)) * (q 2 / (q 1 + q 2)) = (q 0 + q 1) * q 2 / (q 0 + q 1 + q 2) ^ 2 := by field_simp
    have hne : (1 / 2 - t + 1 / 2 : ℝ) ≠ 0 := by linarith
    have e2 : ((![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 0 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 1) / ((![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 0 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 1 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 2) *
        (((![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 1 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 2) / ((![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 0 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 1 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 2)) *
        ((![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 2 / ((![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 1 + (![t, 1 / 2 - t, 1 / 2] : Fin 3 → ℝ) 2)) = 1 / 4 := by
      show (t + (1 / 2 - t)) / (t + (1 / 2 - t) + 1 / 2) * ((1 / 2 - t + 1 / 2) / (t + (1 / 2 - t) + 1 / 2)) * (1 / 2 / (1 / 2 - t + 1 / 2)) = 1 / 4
      have a : t + (1 / 2 - t) = 1 / 2 := by ring
      rw [a]
      generalize 1 / 2 - t + 1 / 2 = c at hne ⊢
      field_simp; norm_num
    rw [e1, e2, div_le_iff₀ (by positivity)]
    nlinarith [sq_nonneg (q 0 + q 1 - q 2)]

/-- **Theorem 26 (iii)**: with the same supports and windows and `v = 2` there is only one best answer, a half in each of the last two pieces. -/
theorem late_counts_decide_one (p : Fin 3 → ℝ) : Best (sup 3 exA exB) (win 3 exW) (exN 2) p ↔ p = ![0, 1 / 2, 1 / 2] := by
  have top : ∀ q : Fin 3 → ℝ, (∀ k, 0 ≤ q k) → (∀ i, 0 < massOf q (win 3 exW i)) → pieceLik (sup 3 exA exB) (win 3 exW) (exN 2) q = (q 0 + q 1) * (q 1 + q 2) * q 2 / (q 0 + q 1 + q 2) ^ 3 := fun q _ hw => by
    obtain ⟨w1, w2⟩ := ex_window hw
    rw [ex_lik, Real.rpow_two]; field_simp
  have hb0 : ∀ k, 0 ≤ (![0, 1 / 2, 1 / 2] : Fin 3 → ℝ) k := fun k => by fin_cases k <;> simp
  have hbw : ∀ i, 0 < massOf (![0, 1 / 2, 1 / 2] : Fin 3 → ℝ) (win 3 exW i) := ex_window' (by show (0 : ℝ) < 1 / 2 + 1 / 2; norm_num) (by show (0 : ℝ) < 0 + 1 / 2 + 1 / 2; norm_num)
  have hbest : pieceLik (sup 3 exA exB) (win 3 exW) (exN 2) ![0, 1 / 2, 1 / 2] = 1 / 4 := by
    rw [top _ hb0 hbw]
    show ((0 : ℝ) + 1 / 2) * (1 / 2 + 1 / 2) * (1 / 2) / (0 + 1 / 2 + 1 / 2) ^ 3 = 1 / 4
    norm_num
  constructor
  · rintro ⟨⟨h0, hw, hmax⟩, h1⟩
    have h2 := hmax _ hb0 hbw
    rw [hbest, top p h0 hw] at h2
    rw [Fin.sum_univ_three] at h1
    rw [h1, one_pow, div_one] at h2
    have a0 := h0 0
    have a1 := h0 1
    have a2 := h0 2
    have e : p 0 + p 1 = 1 - p 2 := by linarith
    have e' : p 1 + p 2 = 1 - p 0 := by linarith
    rw [e, e'] at h2
    have h3 : 0 ≤ (1 - p 2) * p 2 := mul_nonneg (by linarith) a2
    have h4 : p 2 = 1 / 2 := by nlinarith [sq_nonneg (p 2 - 1 / 2), mul_nonneg h3 a0]
    have h5 : p 0 = 0 := by rw [h4] at h2; linarith
    have h6 : p 1 = 1 / 2 := by linarith
    funext k; fin_cases k
    exacts [h5, h6, h4]
  · rintro rfl
    refine ⟨⟨hb0, hbw, fun q hq hw => ?_⟩, by simp [Fin.sum_univ_three]; norm_num⟩
    obtain ⟨w1, w2⟩ := ex_window hw
    rw [hbest, top q hq hw, div_le_iff₀ (by positivity)]
    have a0 := hq 0
    have a1 := hq 1
    have a2 := hq 2
    have h3 : 0 ≤ (q 0 + q 1) * q 2 := by positivity
    have h4 : (q 0 + q 1) * q 2 * (q 1 + q 2) ≤ (q 0 + q 1) * q 2 * (q 0 + q 1 + q 2) := mul_le_mul_of_nonneg_left (by linarith) h3
    have h5 : (q 0 + q 1) * q 2 ≤ 1 / 4 * (q 0 + q 1 + q 2) ^ 2 := by nlinarith [sq_nonneg (q 0 + q 1 - q 2)]
    have h6 := mul_le_mul_of_nonneg_right h5 w2.le
    nlinarith

end Counts

end Surpyval.NonparametricLateOnly

#print axioms Surpyval.NonparametricLateOnly.late_only_iff
#print axioms Surpyval.NonparametricLateOnly.late_slope_neg_of_window
#print axioms Surpyval.NonparametricLateOnly.late_slope_neg_of_better
#print axioms Surpyval.NonparametricLateOnly.late_counts_decide_many
#print axioms Surpyval.NonparametricLateOnly.late_counts_decide_one
