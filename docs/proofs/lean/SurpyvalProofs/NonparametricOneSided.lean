import SurpyvalProofs.NonparametricSlopes

/-!
# Windows open on one side: every peak is a best answer, and a ceiling

Theorem 14 of `docs/proofs/nonparametric.rst`. The pieces are any finite set with an order. Every window runs to the last piece
(late entry); every support is a run of pieces. For windows that all start at the first piece take the order the other way round
(`κᵒᵈ`): the theorems are for any order.
-/

open Set Filter Topology Real

namespace Surpyval.NonparametricOneSided

open Surpyval.NP NonparametricSlopes

variable {ι κ : Type*} [Fintype ι] [Fintype κ] [LinearOrder κ] {S W : ι → Set κ} {n y : ι → ℝ} {p q : κ → ℝ}

/-- The rows of Theorem 14: supports that are runs of pieces, not empty, each in its window, and windows that run to the last
piece. Weights are above 0. -/
structure LateRows (S W : ι → Set κ) (n : ι → ℝ) : Prop where
  sub : ∀ i, S i ⊆ W i
  some : ∀ i, (S i).Nonempty
  run : ∀ i, (S i).OrdConnected
  open_end : ∀ i, IsUpperSet (W i)
  weight : ∀ i, 0 < n i

/-- The pieces of the window of `i` before its support: the row is known to have outlived them. -/
def before (S W : ι → Set κ) (i : ι) : Set κ := {k | k ∈ W i ∧ ∀ s ∈ S i, k < s}

open Classical in
/-- The page's `c_k`: the count of the rows that are known to have outlived `k`, under watch at it. -/
noncomputable def outlived (S W : ι → Set κ) (n : ι → ℝ) (k : κ) : ℝ := ∑ i, if k ∈ before S W i then n i else 0

open Classical in
/-- The page's condition on the numbers `y`, at the pieces of `J`. -/
def MeetsAt (S W : ι → Set κ) (n y : ι → ℝ) (J : Set κ) : Prop :=
  (∀ i, 0 ≤ y i) ∧ ∀ k ∈ J, ∑ i, (if k ∈ S i then n i * y i else 0) ≤ outlived S W n k

open Classical in
/-- The page's condition on the numbers `y`. -/
def Meets (S W : ι → Set κ) (n y : ι → ℝ) : Prop := (∀ i, 0 ≤ y i) ∧ ∀ k, ∑ i, (if k ∈ S i then n i * y i else 0) ≤ outlived S W n k

/-- `g(y) = y log y - (1 + y) log (1 + y)`, and 0 at 0. -/
noncomputable def ceil (y : ℝ) : ℝ := y * log y - (1 + y) * log (1 + y)

/-- The pieces after the support of `i`. -/
def after (S : ι → Set κ) (i : ι) : Set κ := {k | ∀ s ∈ S i, s < k}

/-- The page's `y_i` of (iii): the mass after the support over the mass in it. -/
noncomputable def odds (S : ι → Set κ) (p : κ → ℝ) (i : ι) : ℝ := massOf p (after S i) / massOf p (S i)

lemma ceil_zero : ceil 0 = 0 := by simp [ceil]

/-- `log (1 - r) + y log r` is at most `g(y)`, and that at `r = y / (1 + y)`. -/
lemma log_le_ceil {r y : ℝ} (hr : 0 < r) (hr1 : r < 1) (hy : 0 ≤ y) : log (1 - r) + y * log r ≤ ceil y := by
  rcases hy.eq_or_lt with h | hy
  · rw [← h, ceil_zero, zero_mul, add_zero]; exact log_nonpos (by linarith) (by linarith)
  have h1 : 0 < 1 + y := by linarith
  have a1 := log_le_sub_one_of_pos (show 0 < (1 - r) * (1 + y) by nlinarith)
  have a2 := log_le_sub_one_of_pos (show 0 < r * (1 + y) / y by positivity)
  rw [log_mul (by linarith) h1.ne'] at a1
  rw [log_div (by positivity) hy.ne', log_mul hr.ne' h1.ne'] at a2
  have a3 := mul_le_mul_of_nonneg_left a2 hy.le
  have e : y * (r * (1 + y) / y - 1) = r * (1 + y) - y := by field_simp
  rw [e] at a3
  unfold ceil; nlinarith

section Shares

/-- The step of the cumulative hazard in `k`: finite, and put 0 at the last piece with mass and after it. -/
noncomputable def hazardStep (p : κ → ℝ) (k : κ) : ℝ := -log (1 - toShares p k)

lemma toShares_mem (hp : ∀ k, 0 ≤ p k) (k : κ) : 0 ≤ toShares p k ∧ toShares p k ≤ 1 :=
  ⟨div_nonneg (hp k) (massOf_nonneg hp _), div_le_one_of_le₀ (le_massOf hp (show k ∈ {j | k ≤ j} from le_rfl)) (massOf_nonneg hp _)⟩

lemma hazardStep_nonneg (hp : ∀ k, 0 ≤ p k) (k : κ) : 0 ≤ hazardStep p k := by
  have := toShares_mem hp k
  exact neg_nonneg.2 (log_nonpos (by linarith) (by linarith))

/-- One row, in terms of the steps: at most `g(y)` and `y` times the hazard of its support, less the hazard that it outlived. -/
lemma row_le (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i)) (hy : MeetsAt S W n y {k | 0 < p k}) (i : ι) :
    log (massOf p (S i) / massOf p (W i)) ≤ ceil (y i) + y i * massOf (hazardStep p) (S i) -
      massOf (hazardStep p) (before S W i) := by
  classical
  have hWp : 0 < massOf p (W i) := (hpos i).trans_le (massOf_mono hp (h.sub i))
  have e := ratio_eq h.sub h.some h.run h.open_end (h := toShares p) (c := ∑ k, p k) (fun U hU => massOf_toShares hp hU) i hWp.ne'
  have hr : 0 < shareTerm S W (toShares p) i := by rw [← e]; exact div_pos (hpos i) hWp
  have nn : ∀ k, 0 ≤ 1 - toShares p k := fun k => by linarith [(toShares_mem hp k).2]
  rw [e, shareTerm]
  rw [shareTerm] at hr
  have a0 : 0 ≤ ∏ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, (1 - toShares p k) := Finset.prod_nonneg fun k _ => nn k
  have a1 := pos_of_mul_pos_right hr a0
  have a2 : 0 < ∏ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, (1 - toShares p k) := lt_of_le_of_ne a0 fun h0 => by rw [← h0, zero_mul] at hr; exact lt_irrefl 0 hr
  rw [log_mul a2.ne' a1.ne', log_prod (fun k hk => (Finset.prod_ne_zero_iff.1 a2.ne') k hk)]
  have e1 : ∑ k with k ∈ W i ∧ ∀ s ∈ S i, k < s, log (1 - toShares p k) = -massOf (hazardStep p) (before S W i) := by
    rw [massOf, Finset.sum_filter, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun k _ => ?_
    by_cases hk : k ∈ W i ∧ ∀ s ∈ S i, k < s
    · rw [ite_eq_left hk, ite_eq_left (show k ∈ before S W i from hk)]; simp [hazardStep]
    · rw [ite_eq_right hk, ite_eq_right (show k ∉ before S W i from hk), neg_zero]
  rw [e1]
  suffices log (1 - ∏ k with k ∈ S i, (1 - toShares p k)) ≤ ceil (y i) + y i * massOf (hazardStep p) (S i) by linarith
  have r0 : 0 ≤ ∏ k with k ∈ S i, (1 - toShares p k) := Finset.prod_nonneg fun k _ => nn k
  rcases r0.eq_or_lt with h0 | h0
  · -- the support holds the last piece with mass
    rw [← h0, sub_zero, log_one]
    obtain ⟨m, hm, hm0⟩ := Finset.prod_eq_zero_iff.1 h0.symm
    have hmS : m ∈ S i := (Finset.mem_filter.1 hm).2
    have pm : 0 < p m := lt_of_le_of_ne (hp m) fun h' => by simp [toShares, ← h'] at hm0
    have last : ∀ k, m < k → p k = 0 := fun k hk => by
      have h1 : p m = massOf p {j | m ≤ j} := by
        have : toShares p m = 1 := by linarith
        exact (div_eq_one_iff_eq (pm.trans_le (le_massOf hp (show m ∈ {j | m ≤ j} from le_rfl))).ne').1 this
      have h2 := massOf_split p (A := {j | m ≤ j}) (B := {m}) (C := {j | m < j}) (fun j => by
        simp only [mem_ofPred_eq, mem_singleton_iff]; exact ⟨fun h => h.eq_or_lt.imp Eq.symm id, fun h => h.elim (fun h => h.ge) le_of_lt⟩)
        (by rintro j rfl; simp)
      have h3 := massOf_singleton p m
      have h4 : massOf p {j | m < j} = 0 := by linarith
      exact le_antisymm (h4 ▸ le_massOf hp (show k ∈ {j | m < j} from hk)) (hp k)
    have c0 : outlived S W n m = 0 := by
      refine Finset.sum_eq_zero fun j _ => ite_eq_right fun ⟨_, hj⟩ => ?_
      obtain ⟨s, hs, hs0⟩ := (massOf_pos hp).1 (hpos j)
      exact hs0.ne' (last s (hj s hs))
    have hle := hy.2 m pm
    rw [c0] at hle
    have hz := (Finset.sum_eq_zero_iff_of_nonneg fun j _ => by
      split_ifs; exacts [mul_nonneg (h.weight j).le (hy.1 j), le_rfl]).1 (le_antisymm hle (Finset.sum_nonneg fun j _ => by
      split_ifs; exacts [mul_nonneg (h.weight j).le (hy.1 j), le_rfl])) i (Finset.mem_univ i)
    rw [ite_eq_left hmS] at hz
    have y0 : y i = 0 := (mul_eq_zero.1 hz).resolve_left (h.weight i).ne'
    rw [y0, ceil_zero, zero_mul, add_zero]
  · have e2 : massOf (hazardStep p) (S i) = -log (∏ k with k ∈ S i, (1 - toShares p k)) := by
      rw [log_prod (fun k hk => (Finset.prod_ne_zero_iff.1 h0.ne') k hk), massOf, Finset.sum_filter, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun k _ => by split_ifs <;> simp [hazardStep]
    have := log_le_ceil h0 (by linarith) (hy.1 i)
    rw [e2]; linarith

omit [LinearOrder κ] in
open Classical in
/-- Sums over the rows of sums over their pieces, the other way round. -/
lemma swap (u : κ → ℝ) (a : ι → ℝ) (B : ι → Set κ) : ∑ i, a i * massOf u (B i) = ∑ k, u k * ∑ i, if k ∈ B i then a i else 0 := by
  simp only [massOf, Finset.mul_sum]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ => Finset.sum_congr rfl fun i _ => by split_ifs <;> ring

end Shares

/-- The sum over the rows, for masses with a likelihood above 0: what is left to 0 on the right is a sum of terms that are not
above 0. -/
lemma lik_le (h : LateRows S W n) (hy : MeetsAt S W n y {k | 0 < p k}) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i)) :
    ∑ i, n i * (ceil (y i) + y i * massOf (hazardStep p) (S i) - massOf (hazardStep p) (before S W i)) ≤ ∑ i, n i * ceil (y i) := by
  classical
  have h2 : ∑ i, n i * (ceil (y i) + y i * massOf (hazardStep p) (S i) - massOf (hazardStep p) (before S W i)) =
      ∑ i, n i * ceil (y i) + (∑ i, n i * y i * massOf (hazardStep p) (S i) - ∑ i, n i * massOf (hazardStep p) (before S W i)) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  rw [swap, swap] at h2
  have h3 : ∑ k, hazardStep p k * ∑ i, (if k ∈ S i then n i * y i else 0) ≤ ∑ k, hazardStep p k * ∑ i, (if k ∈ before S W i then n i else 0) := by
    refine Finset.sum_le_sum fun k _ => ?_
    rcases (hp k).eq_or_lt with h0 | h0
    · rw [show hazardStep p k = 0 by simp [hazardStep, toShares, ← h0], zero_mul, zero_mul]
    · exact mul_le_mul_of_nonneg_left (hy.2 k h0) (hazardStep_nonneg hp k)
  linarith

/-- The ceiling where the condition is met at the pieces with mass. -/
lemma ceiling_at (h : LateRows S W n) (hy : MeetsAt S W n y {k | 0 < p k}) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i)) :
    pieceLik S W n p ≤ exp (∑ i, n i * ceil (y i)) := by
  rw [pieceLik_eq_exp hpos fun i => (hpos i).trans_le (massOf_mono hp (h.sub i)), exp_le_exp]
  exact (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (row_le h hp hpos hy i) (h.weight i).le).trans (lik_le h hy hp hpos)

/-- **Theorem 14 (ii)** of nonparametric.rst. For any numbers `y_i ≥ 0` that at each piece `k` add to at most the count of the rows
known to have outlived `k`, no masses whatever are more likely than `exp (sum n_i g(y_i))`. -/
theorem one_sided_ceiling (h : LateRows S W n) (hy : Meets S W n y) (hp : ∀ k, 0 ≤ p k) :
    pieceLik S W n p ≤ exp (∑ i, n i * ceil (y i)) := by
  have nn : 0 ≤ pieceLik S W n p := Finset.prod_nonneg fun i _ => rpow_nonneg (ratio_mem h.sub hp i).1 _
  rcases nn.eq_or_lt with h0 | h0
  · rw [← h0]; exact (exp_pos _).le
  · exact ceiling_at h ⟨hy.1, fun k _ => hy.2 k⟩ hp (support_pos h.weight hp h0)

omit [Fintype κ] in
/-- **What the code does with the ceiling**, after Theorem 14: any numbers `y_i ≥ 0`, each times a factor that is at most the
share `c_k / sum n_i y_i` at every piece `k` of its support, and at most 1, meet the condition. -/
theorem one_sided_scaled (h : LateRows S W n) (hy : ∀ i, 0 ≤ y i) {f : ι → ℝ} (hf : ∀ i, 0 ≤ f i ∧ f i ≤ 1)
    (hfk : ∀ i, ∀ k ∈ S i, f i * ∑ j, (open Classical in if k ∈ S j then n j * y j else 0) ≤ outlived S W n k) : Meets S W n fun i => f i * y i := by
  classical
  refine ⟨fun i => mul_nonneg (hf i).1 (hy i), fun k => ?_⟩
  have c0 : 0 ≤ outlived S W n k := Finset.sum_nonneg fun i _ => by split_ifs; exacts [(h.weight i).le, le_rfl]
  have term : ∀ j, 0 ≤ if k ∈ S j then n j * y j else 0 := fun j => by split_ifs; exacts [mul_nonneg (h.weight j).le (hy j), le_rfl]
  set A := ∑ j, if k ∈ S j then n j * y j else 0 with hA
  have A0 : 0 ≤ A := Finset.sum_nonneg fun j _ => term j
  rcases A0.eq_or_lt with h0 | h0
  · refine le_trans (Finset.sum_le_sum (g := fun j => if k ∈ S j then n j * y j else 0) fun j _ => ?_) (by rw [← hA, ← h0]; exact c0)
    split_ifs
    · have := mul_nonneg (h.weight j).le (hy j); nlinarith [(hf j).2]
    · exact le_rfl
  · have : ∑ i, (if k ∈ S i then n i * (f i * y i) else 0) ≤ ∑ i, (if k ∈ S i then n i * y i else 0) * (outlived S W n k / A) := by
      refine Finset.sum_le_sum fun i _ => ?_
      split_ifs with hk
      · have h1 : f i ≤ outlived S W n k / A := (le_div_iff₀ h0).2 (by simpa [hA] using hfk i k hk)
        have := mul_le_mul_of_nonneg_left h1 (mul_nonneg (h.weight i).le (hy i)); linarith
      · simp
    rw [← Finset.sum_mul, ← hA, mul_div_cancel₀ _ h0.ne'] at this
    exact this

/-- The heart of (iii): what the odds add to at `k`, against the count of those who outlived it. -/
lemma odds_balance (h : LateRows S W n) (hpos : ∀ i, 0 < massOf p (S i)) (hW : ∀ i, 0 < massOf p (W i))
    (h0 : ∀ k, p k * pieceSlope S W n p k = 0) (k : κ) :
    ∑ i, (open Classical in if k ∈ S i then n i * odds S p i else 0) - outlived S W n k = pieceSlope S W n p k * massOf p {j | k < j} := by
  classical
  have h1 := sum_slope (S := S) (W := W) (n := n) (p := p) {j | k < j}
  have h2 : massOf (fun j => p j * pieceSlope S W n p j) {j | k < j} = 0 :=
    Finset.sum_eq_zero fun j _ => by simp only [h0]; split_ifs <;> rfl
  rw [h2] at h1
  have h3 : ∑ i, (if k ∈ S i then n i * odds S p i else 0) - outlived S W n k - pieceSlope S W n p k * massOf p {j | k < j} =
      -∑ i, n i * (massOf p (S i ∩ {j | k < j}) / massOf p (S i) - massOf p (W i ∩ {j | k < j}) / massOf p (W i)) := by
    rw [pieceSlope, outlived, sub_mul, Finset.sum_mul, Finset.sum_mul, ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib,
      ← Finset.sum_sub_distrib, ← Finset.sum_neg_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have sp := (hpos i).ne'
    have wp := (hW i).ne'
    set A : Set κ := {j | k < j}
    -- the window
    have w : (if k ∈ W i then n i / massOf p (W i) else 0) * massOf p A = n i * (massOf p (W i ∩ A) / massOf p (W i)) - if k ∈ W i then 0 else n i := by
      split_ifs with hk
      · rw [inter_eq_right.2 (show A ⊆ W i from fun j hj => h.open_end i (le_of_lt hj) hk)]; ring
      · rw [inter_eq_left.2 fun j hj => not_le.1 fun hjk => hk (h.open_end i hjk hj), div_self wp]; ring
    -- the support
    have t : (if k ∈ S i then n i / massOf p (S i) else 0) * massOf p A = n i * (massOf p (S i ∩ A) / massOf p (S i)) +
        (if k ∈ S i then n i * odds S p i else 0) - if ∀ s ∈ S i, k < s then n i else 0 := by
      by_cases hk : k ∈ S i
      · have hno : ¬ ∀ s ∈ S i, k < s := fun h' => lt_irrefl k (h' k hk)
        have hsp : massOf p A = massOf p (S i ∩ A) + massOf p (after S i) := massOf_split p (fun j => by
          constructor
          · intro hj
            by_cases hjS : j ∈ S i
            · exact .inl ⟨hjS, hj⟩
            · refine .inr fun s hs => not_le.1 fun hjs => hjS ((h.run i).out hk hs ⟨le_of_lt hj, hjs⟩)
          · rintro (hj | hj)
            exacts [hj.2, hj k hk]) fun j hj hj' => lt_irrefl j (hj' j hj.1)
        rw [ite_eq_left hk, ite_eq_left hk, ite_eq_right hno, hsp, odds]; ring
      · rw [ite_eq_right hk, ite_eq_right hk]
        by_cases hb : ∀ s ∈ S i, k < s
        · rw [ite_eq_left hb, inter_eq_left.2 fun j hj => hb j hj, div_self sp]; ring
        · push Not at hb
          obtain ⟨s, hs, hsk⟩ := hb
          have : S i ∩ A = ∅ := eq_empty_of_forall_notMem fun j ⟨hj, hj'⟩ => hk ((h.run i).out hs hj ⟨hsk, le_of_lt hj'⟩)
          rw [ite_eq_right fun h' => absurd (h' s hs) (not_lt.2 hsk), this]; simp [massOf]
    have c : (if k ∈ before S W i then n i else 0) = (if ∀ s ∈ S i, k < s then n i else 0) - if k ∈ W i then 0 else n i := by
      by_cases hk : k ∈ W i
      · simp [before, hk]
      · have : ∀ s ∈ S i, k < s := fun s hs => not_le.1 fun hsk => hk (h.open_end i hsk (h.sub i hs))
        rw [ite_eq_right (show k ∉ before S W i from fun h' => hk h'.1), ite_eq_left this, ite_eq_right hk, sub_self]
    linarith
  rw [← h1, neg_zero] at h3
  linarith

/-- From an upper set to a smaller one: the mass falls by the shares of the pieces between. -/
lemma tail_prod (hp : ∀ k, 0 ≤ p k) {U V B : Set κ} (hU : IsUpperSet U) (hV : IsUpperSet V) (hB : ∀ k, k ∉ V ↔ k ∉ U ∨ k ∈ B)
    (hd : ∀ k ∈ B, k ∈ U) : massOf p V = massOf p U * (open Classical in ∏ k with k ∈ B, (1 - toShares p k)) := by
  classical
  rw [massOf_toShares hp hU, massOf_toShares hp hV, mul_assoc]; congr 1
  have e : Finset.univ.filter (· ∉ V) = Finset.univ.filter (· ∉ U) ∪ Finset.univ.filter (· ∈ B) := by ext k; simp [hB]
  have d : Disjoint (Finset.univ.filter (· ∉ U)) (Finset.univ.filter (· ∈ B)) :=
    Finset.disjoint_left.2 fun k hk hk' => (Finset.mem_filter.1 hk).2 (hd k (Finset.mem_filter.1 hk').2)
  rw [past, past, ← Finset.prod_union d]
  exact Finset.prod_congr (by rw [← e]) fun _ _ => rfl

/-- The same in logs: the hazard of the pieces between. -/
lemma log_tail (hp : ∀ k, 0 ≤ p k) {U V B : Set κ} (hU : IsUpperSet U) (hV : IsUpperSet V) (hB : ∀ k, k ∉ V ↔ k ∉ U ∨ k ∈ B)
    (hd : ∀ k ∈ B, k ∈ U) (hpos : 0 < massOf p V) : log (massOf p U) - log (massOf p V) = massOf (hazardStep p) B := by
  classical
  have e := tail_prod hp hU hV hB hd
  have hne := left_ne_zero_of_mul (e ▸ hpos.ne')
  have hne' := right_ne_zero_of_mul (e ▸ hpos.ne')
  rw [e, log_mul hne hne', log_prod (fun k hk => (Finset.prod_ne_zero_iff.1 hne') k hk), massOf, Finset.sum_filter, sub_add_cancel_left,
    ← Finset.sum_neg_distrib]
  exact Finset.sum_congr rfl fun k _ => by split_ifs <;> simp [hazardStep]

omit [Fintype ι] in
/-- The hazard of a support with mass after it. -/
lemma log_support (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (_hpos : ∀ i, 0 < massOf p (S i)) (i : ι) (h0 : 0 < massOf p (after S i)) :
    massOf (hazardStep p) (S i) = log (massOf p (S i) + massOf p (after S i)) - log (massOf p (after S i)) := by
  let F : Set κ := {k | ∃ s ∈ S i, s ≤ k}
  have hF : IsUpperSet F := fun a b hab ⟨s, hs, hsa⟩ => ⟨s, hs, hsa.trans hab⟩
  have hA : IsUpperSet (after S i) := fun a b hab ha s hs => (ha s hs).trans_le hab
  have hFS : ∀ j, j ∈ F ↔ j ∈ S i ∨ j ∈ after S i := fun j => by
    constructor
    · rintro ⟨s, hs, hsj⟩
      by_cases hj : j ∈ S i
      · exact .inl hj
      · exact .inr fun t ht => not_le.1 fun hjt => hj ((h.run i).out hs ht ⟨hsj, hjt⟩)
    · rintro (hj | hj)
      · exact ⟨j, hj, le_rfl⟩
      · obtain ⟨s, hs⟩ := h.some i; exact ⟨s, hs, (hj s hs).le⟩
  have hdis : ∀ j ∈ S i, j ∉ after S i := fun j hj hj' => lt_irrefl j (hj' j hj)
  rw [← massOf_split p hFS hdis]
  exact (log_tail hp hF hA (fun k => by have := hFS k; have := hdis k; tauto) (fun k hk => (hFS k).2 (.inl hk)) h0).symm

omit [Fintype ι] in
/-- One row at its own odds. -/
lemma row_eq (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i)) (i : ι) :
    log (massOf p (S i) / massOf p (W i)) = ceil (odds S p i) + (odds S p i * massOf (hazardStep p) (S i) - massOf (hazardStep p) (before S W i)) := by
  have hW : 0 < massOf p (W i) := (hpos i).trans_le (massOf_mono hp (h.sub i))
  -- the pieces from the start of the support on
  let F : Set κ := {k | ∃ s ∈ S i, s ≤ k}
  have hF : IsUpperSet F := fun a b hab ⟨s, hs, hsa⟩ => ⟨s, hs, hsa.trans hab⟩
  have hA : IsUpperSet (after S i) := fun a b hab ha s hs => (ha s hs).trans_le hab
  have hFS : ∀ j, j ∈ F ↔ j ∈ S i ∨ j ∈ after S i := fun j => by
    constructor
    · rintro ⟨s, hs, hsj⟩
      by_cases hj : j ∈ S i
      · exact .inl hj
      · exact .inr fun t ht => not_le.1 fun hjt => hj ((h.run i).out hs ht ⟨hsj, hjt⟩)
    · rintro (hj | hj)
      · exact ⟨j, hj, le_rfl⟩
      · obtain ⟨s, hs⟩ := h.some i; exact ⟨s, hs, (hj s hs).le⟩
  have hdis : ∀ j ∈ S i, j ∉ after S i := fun j hj hj' => lt_irrefl j (hj' j hj)
  have e1 : massOf p F = massOf p (S i) + massOf p (after S i) := massOf_split p hFS hdis
  have a0 := massOf_nonneg hp (after S i)
  have F0 : 0 < massOf p F := by linarith [hpos i]
  have l1 : log (massOf p (W i)) - log (massOf p F) = massOf (hazardStep p) (before S W i) := by
    refine log_tail hp (h.open_end i) hF (fun k => ?_) (fun k hk => hk.1) F0
    have : k ∉ F ↔ ∀ s ∈ S i, k < s := by simp [F]
    rw [this]
    constructor
    · intro hk; by_cases hkW : k ∈ W i
      exacts [.inr ⟨hkW, hk⟩, .inl hkW]
    · rintro (hk | hk) s hs
      · exact not_le.1 fun h' => hk (h.open_end i h' (h.sub i hs))
      · exact hk.2 s hs
  have sp := hpos i
  rw [log_div sp.ne' hW.ne']
  rcases a0.eq_or_lt with h0 | h0
  · rw [odds, ← h0, zero_div, ceil_zero, zero_mul, ← l1, e1, ← h0, add_zero]; ring
  · have l2 : log (massOf p F) - log (massOf p (after S i)) = massOf (hazardStep p) (S i) :=
      log_tail hp hF hA (fun k => by have := hFS k; have := hdis k; tauto) (fun k hk => (hFS k).2 (.inl hk)) h0
    have e2 : 1 + odds S p i = massOf p F / massOf p (S i) := by rw [odds, e1]; field_simp
    rw [ceil, e2, ← l1, ← l2, log_div F0.ne' sp.ne', ← e2, odds, log_div h0.ne' sp.ne']; ring

/-- **Theorem 14 (iii)**, first part. At masses with no slope above 0 the odds `y_i`, the mass after the support over that in it,
meet the condition. -/
theorem one_sided_odds_meet (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i))
    (hD : ∀ k, pieceSlope S W n p k ≤ 0) : Meets S W n (odds S p) := by
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hpos i).trans_le (massOf_mono hp (h.sub i))
  refine ⟨fun i => div_nonneg (massOf_nonneg hp _) (massOf_nonneg hp _), fun k => ?_⟩
  have := odds_balance h hpos hW (mul_slope_eq_zero hp hpos hW hD) k
  have := mul_nonpos_of_nonpos_of_nonneg (hD k) (massOf_nonneg hp {j | k < j})
  linarith

/-- At masses with the slope 0 where there is mass, whatever the slope is elsewhere, the likelihood is the ceiling of their odds. -/
lemma lik_eq_of_level (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i))
    (h0 : ∀ k, p k * pieceSlope S W n p k = 0) : pieceLik S W n p = exp (∑ i, n i * ceil (odds S p i)) := by
  classical
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hpos i).trans_le (massOf_mono hp (h.sub i))
  rw [pieceLik_eq_exp hpos hW]; congr 1
  have row : ∀ i, log (massOf p (S i) / massOf p (W i)) = ceil (odds S p i) + (odds S p i * massOf (hazardStep p) (S i) - massOf (hazardStep p) (before S W i)) :=
    fun i => row_eq h hp hpos i
  have e : ∑ i, n i * log (massOf p (S i) / massOf p (W i)) = ∑ i, n i * ceil (odds S p i) +
      (∑ i, n i * odds S p i * massOf (hazardStep p) (S i) - ∑ i, n i * massOf (hazardStep p) (before S W i)) := by
    rw [← Finset.sum_sub_distrib, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [row]; ring
  rw [e, swap, swap, ← Finset.sum_sub_distrib, add_eq_left]
  refine Finset.sum_eq_zero fun k _ => ?_
  have hb := odds_balance h hpos hW h0 k
  rw [outlived] at hb
  rw [← mul_sub, hb]
  rcases mul_eq_zero.1 (h0 k) with hk | hk
  · rw [show hazardStep p k = 0 by simp [hazardStep, toShares, hk], zero_mul]
  · rw [hk, zero_mul, mul_zero]

/-- **Theorem 14 (iii)**, second part. There the two sides are equal: the ceiling is the likelihood of these masses. -/
theorem one_sided_ceiling_eq (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i))
    (hD : ∀ k, pieceSlope S W n p k ≤ 0) : pieceLik S W n p = exp (∑ i, n i * ceil (odds S p i)) :=
  lik_eq_of_level h hp hpos (mul_slope_eq_zero hp hpos (fun i => (hpos i).trans_le (massOf_mono hp (h.sub i))) hD)

/-- **Theorem 14 (i)** of nonparametric.rst. With windows open on one side and any censoring, masses with no slope above 0 (the
slope is then 0 where there is mass) are a best answer. -/
theorem one_sided_flat_best (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i))
    (hD : ∀ k, pieceSlope S W n p k ≤ 0) : PieceBest S W n p :=
  ⟨hp, fun i => (hpos i).trans_le (massOf_mono hp (h.sub i)), fun _ hq _ => by
    rw [one_sided_ceiling_eq h hp hpos hD]; exact one_sided_ceiling h (one_sided_odds_meet h hp hpos hD) hq⟩

/-- **Theorem 14 (i)**, "So every peak is one". A top is a point near which nothing is higher, among masses with the sum 1 that
give every window some. Every peak is one. -/
theorem one_sided_top_best [Nonempty ι] (h : LateRows S W n) (ht : IsTopOf (pieceLik S W n) (Masses W) p) : PieceBest S W n p :=
  have k := slope_nonpos_of_top h.sub h.some h.weight ht
  one_sided_flat_best h ht.1.1.1 k.1 k.2

/-! ## Masses on the same pieces: the odds are the same -/

/-- Equality in `log_le_ceil` only at `r = y / (1 + y)`. -/
lemma odds_of_eq {r y : ℝ} (hr : 0 < r) (hr1 : r < 1) (hy : 0 ≤ y) (he : ceil y ≤ log (1 - r) + y * log r) : r = y * (1 - r) := by
  by_contra hne
  rcases hy.eq_or_lt with h | hy
  · rw [← h, ceil_zero, zero_mul, add_zero] at he
    exact absurd he (not_le.2 (log_neg (by linarith) (by linarith)))
  have h1 : 0 < 1 + y := by linarith
  have ne : (1 - r) * (1 + y) ≠ 1 := fun h' => hne (by linarith)
  have a1 := log_lt_sub_one_of_pos (show 0 < (1 - r) * (1 + y) by nlinarith) ne
  have a2 := log_le_sub_one_of_pos (show 0 < r * (1 + y) / y by positivity)
  rw [log_mul (by linarith) h1.ne'] at a1
  rw [log_div (by positivity) hy.ne', log_mul hr.ne' h1.ne'] at a2
  have a3 := mul_le_mul_of_nonneg_left a2 hy.le
  have e : y * (r * (1 + y) / y - 1) = r * (1 + y) - y := by field_simp
  rw [e] at a3
  unfold ceil at he; nlinarith

/-- Two answers with the slope 0 where they have mass, as likely as each other, with mass on the same pieces: the odds of every
row are the same. (Strict concavity in the steps of the hazard, without lines between the two.) -/
theorem one_sided_same_odds (h : LateRows S W n) (hp : ∀ k, 0 ≤ p k) (hpos : ∀ i, 0 < massOf p (S i))
    (h0 : ∀ k, p k * pieceSlope S W n p k = 0) (hq : ∀ k, 0 ≤ q k) (hqpos : ∀ i, 0 < massOf q (S i)) (hJ : ∀ k, 0 < q k → 0 < p k)
    (he : pieceLik S W n q = pieceLik S W n p) (i : ι) : odds S q i = odds S p i := by
  classical
  have hW : ∀ i, 0 < massOf p (W i) := fun i => (hpos i).trans_le (massOf_mono hp (h.sub i))
  have hqW : ∀ i, 0 < massOf q (W i) := fun i => (hqpos i).trans_le (massOf_mono hq (h.sub i))
  have hy0 : ∀ i, 0 ≤ odds S p i := fun i => div_nonneg (massOf_nonneg hp _) (massOf_nonneg hp _)
  have meets : MeetsAt S W n (odds S p) {k | 0 < q k} := ⟨hy0, fun k hk => by
    have := odds_balance h hpos hW h0 k
    rw [(mul_eq_zero.1 (h0 k)).resolve_left (hJ k hk).ne', zero_mul] at this; linarith⟩
  rw [lik_eq_of_level h hp hpos h0, pieceLik_eq_exp hqpos hqW] at he
  have he := exp_injective he
  -- every row is at its ceiling
  have rows := fun i => mul_le_mul_of_nonneg_left (row_le h hq hqpos meets i) (h.weight i).le
  have total := lik_le h meets hq hqpos
  have each : n i * log (massOf q (S i) / massOf q (W i)) = n i * (ceil (odds S p i) + odds S p i * massOf (hazardStep q) (S i) - massOf (hazardStep q) (before S W i)) := by
    have hs := (Finset.sum_eq_sum_iff_of_le fun i (_ : i ∈ Finset.univ) => rows i).1 (le_antisymm (Finset.sum_le_sum fun i _ => rows i) (by rw [he]; exact total))
    exact hs i (Finset.mem_univ i)
  have each := mul_left_cancel₀ (h.weight i).ne' each
  rw [row_eq h hq hqpos i] at each
  -- the mass of `q` from the start of the support on, and the share of it that is after
  have sq := hqpos i
  have aq := massOf_nonneg hq (after S i)
  rcases aq.eq_or_lt with ha | ha
  · -- nothing after the support: the last piece with mass is in it
    rw [odds, ← ha, zero_div]
    have hz : odds S q i = 0 := by rw [odds, ← ha, zero_div]
    rw [hz, ceil_zero, zero_mul] at each
    obtain ⟨m, hmS, hm0⟩ := (massOf_pos hq).1 sq
    -- the greatest piece with mass
    obtain ⟨l, hl, hmax⟩ := (Finset.univ.filter fun k => 0 < q k).exists_max_image id ⟨m, Finset.mem_filter.2 ⟨Finset.mem_univ m, hm0⟩⟩
    have hl0 : 0 < q l := (Finset.mem_filter.1 hl).2
    have hml : m ≤ l := hmax m (Finset.mem_filter.2 ⟨Finset.mem_univ m, hm0⟩)
    have hlS : l ∈ S i := by
      by_contra hno
      have : l ∈ after S i := fun s hs => not_le.1 fun hls => hno ((h.run i).out hmS hs ⟨hml, hls⟩)
      exact absurd (le_massOf hq this) (not_le.2 (by rw [← ha]; exact hl0))
    have c0 : outlived S W n l = 0 := by
      refine Finset.sum_eq_zero fun j _ => ite_eq_right fun hj => ?_
      obtain ⟨s, hs, hs0⟩ := (massOf_pos hq).1 (hqpos j)
      exact absurd (hmax s (Finset.mem_filter.2 ⟨Finset.mem_univ s, hs0⟩)) (not_le.2 (hj.2 s hs))
    have hle := meets.2 l hl0
    rw [c0] at hle
    have nn : ∀ j ∈ Finset.univ, 0 ≤ if l ∈ S j then n j * odds S p j else 0 := fun j _ => by
      split_ifs; exacts [mul_nonneg (h.weight j).le (hy0 j), le_rfl]
    have hz := (Finset.sum_eq_zero_iff_of_nonneg nn).1 (le_antisymm hle (Finset.sum_nonneg nn)) i (Finset.mem_univ i)
    rw [ite_eq_left hlS] at hz
    exact ((mul_eq_zero.1 hz).resolve_left (h.weight i).ne').symm
  · -- `1 - r` and `r` are the shares in and after the support
    have sF : 0 < massOf q (S i) + massOf q (after S i) := by linarith
    set r := massOf q (after S i) / (massOf q (S i) + massOf q (after S i)) with hr
    have r0 : 0 < r := div_pos ha sF
    have r1 : r < 1 := by rw [hr, div_lt_one sF]; linarith
    have e1 : 1 - r = massOf q (S i) / (massOf q (S i) + massOf q (after S i)) := by rw [hr]; field_simp; ring
    have hH := log_support h hq hqpos i ha
    have e2 : ceil (odds S q i) + odds S q i * massOf (hazardStep q) (S i) = log (1 - r) := by
      rw [e1, hH, ceil, odds, log_div sq.ne' sF.ne', show 1 + massOf q (after S i) / massOf q (S i) = (massOf q (S i) + massOf q (after S i)) / massOf q (S i) by field_simp,
        log_div ha.ne' sq.ne', log_div sF.ne' sq.ne']
      field_simp; ring
    have e3 : massOf (hazardStep q) (S i) = -log r := by rw [hH, hr, log_div ha.ne' sF.ne']; ring
    have key := odds_of_eq r0 r1 (hy0 i) (by rw [e3] at each e2; linarith)
    have : odds S q i = r / (1 - r) := by rw [e1, hr, odds]; field_simp
    rw [this, div_eq_iff (by linarith)]; exact key

#print axioms one_sided_ceiling
#print axioms one_sided_scaled
#print axioms one_sided_odds_meet
#print axioms one_sided_ceiling_eq
#print axioms one_sided_flat_best
#print axioms one_sided_top_best
#print axioms one_sided_same_odds

end Surpyval.NonparametricOneSided
