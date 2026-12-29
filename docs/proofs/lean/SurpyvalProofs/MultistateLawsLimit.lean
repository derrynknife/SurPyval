import SurpyvalProofs.MultistateLawsShares

/-!
# Causes with a law each, and windows: near a limit

The paragraph "Near a limit" after Theorem 26 of `docs/proofs/multistate.rst`: where every unit was found failed, in windows that end and that do not meet, the likelihood is
below a number that the data give, whatever the laws.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MultistateLaws

variable {K W : Type*} [Fintype K] [DecidableEq K] [Fintype W] [DecidableEq W] {m : ℕ}

/-- The density of the first failure. -/
lemma free_diff {st : K → EReal} {F : K → ℝ → ℝ} (h : ∀ k, Life (st k) (F k)) {l r : EReal} (hlr : l ≤ r) :
    free F l - free F r = ∫ y in win l r, ∑ k, F k y * others F k y := by
  rw [integral_finsetSum _ fun k _ => (first_integrable h k).integrableOn, free_split h hlr, add_sub_cancel_right]
  rfl

/-- The chances to fail in windows that do not meet, and that end, add to less than 1. -/
lemma windows_sum_lt [Nonempty K] {st : K → EReal} {F : K → ℝ → ℝ} (h : ∀ k, Life (st k) (F k)) {l r : W → EReal} (hlr : ∀ w, l w < r w) (hr : ∀ w, r w < ⊤)
    (hd : ∀ w w', w ≠ w' → Disjoint (win (l w) (r w)) (win (l w') (r w'))) : ∑ w, (free F (l w) - free F (r w)) < 1 := by
  classical
  rcases isEmpty_or_nonempty W with hW | hW
  · simp
  -- a last end
  obtain ⟨w₀, -, hw₀⟩ := Finset.exists_max_image (Finset.univ : Finset W) r ⟨Classical.arbitrary W, Finset.mem_univ _⟩
  set f : ℝ → ℝ := fun y => ∑ k, F k y * others F k y
  have hf : Integrable f := integrable_finsetSum _ fun k _ => first_integrable h k
  have hf0 : ∀ y, 0 ≤ f y := fun y => Finset.sum_nonneg fun k _ => first_nonneg h k y
  have e : ∑ w, (free F (l w) - free F (r w)) = ∫ y in ⋃ w, win (l w) (r w), f y := by
    rw [integral_iUnion_fintype (fun w => measurable_win _ _) (fun w w' hww => hd w w' hww) fun w => hf.integrableOn]
    exact Finset.sum_congr rfl fun w _ => free_diff h (hlr w).le
  have hsub : ⋃ w, win (l w) (r w) ⊆ win ⊥ (r w₀) := iUnion_subset fun w => win_subset bot_le (hw₀ w (Finset.mem_univ w))
  have h1 : ∫ y in ⋃ w, win (l w) (r w), f y ≤ ∫ y in win ⊥ (r w₀), f y :=
    setIntegral_mono_set hf.integrableOn (ae_of_all _ hf0) (ae_of_all _ hsub)
  have h2 := free_diff h (bot_le : (⊥ : EReal) ≤ r w₀)
  rw [free_bot h] at h2
  have h3 := free_pos h (hr w₀)
  rw [e]
  linarith

open Classical in
/-- The weight of the units found failed in the window `w`, of those of them known to have failed from `k`, and of those whose cause is known. -/
noncomputable def inWin (rows : Fin m → Row K) (w : Fin m → W) (x : W) : ℝ := ∑ i, if w i = x then (rows i).n else 0
open Classical in
noncomputable def inWinFrom (rows : Fin m → Row K) (w : Fin m → W) (x : W) (k : K) : ℝ := ∑ i, if w i = x ∧ From k (rows i) then (rows i).n else 0
noncomputable def inWinKnown (rows : Fin m → Row K) (w : Fin m → W) (x : W) : ℝ := ∑ k, inWinFrom rows w x k

/-- What a row can come near to: the share of all units in its window, and for a known cause that share of the known ones there. -/
noncomputable def limitOf (rows : Fin m → Row K) (w : Fin m → W) (i : Fin m) : ℝ :=
  inWin rows w (w i) / allN rows * match (rows i).seen with
    | .within _ _ k => inWinFrom rows w (w i) k / inWinKnown rows w (w i)
    | _ => 1

/-- **"Near a limit"** after Theorem 26 of multistate.rst. Every unit was found failed, in windows that end and of which any two are the same or do not meet, and none entered after the
start. Under every laws the likelihood is below the product of the shares seen: `ℓ < ∑_w {N_w log (N_w / n) + ∑_k n_wk log (n_wk / K_w)}`. So a search that comes to that number has not
found a best answer. -/
theorem causes_near_limit [Nonempty K] {st : K → EReal} {F : K → ℝ → ℝ} (h : ∀ k, Life (st k) (F k)) {rows : Fin m → Row K} (hm : 0 < m) (hn : ∀ i, 0 < (rows i).n)
    (hent : ∀ i, (rows i).entry = ⊥) {l r : W → EReal} (hlr : ∀ x, l x < r x) (hr : ∀ x, r x < ⊤)
    (hd : ∀ x x', x ≠ x' → Disjoint (win (l x) (r x)) (win (l x') (r x'))) {w : Fin m → W}
    (hrow : ∀ i, (∃ k, (rows i).seen = .within (l (w i)) (r (w i)) k) ∨ (rows i).seen = .unknown (l (w i)) (r (w i))) :
    lik rows F < ∏ i, limitOf rows w i ^ (rows i).n := by
  classical
  have hN : ∀ i, 0 < inWin rows w (w i) := fun i =>
    Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp [hn i]⟩
  have hF0 : ∀ x k, 0 ≤ inWinFrom rows w x k := fun x k => Finset.sum_nonneg fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]
  have hF : ∀ i k, From k (rows i) → 0 < inWinFrom rows w (w i) k := fun i k hk =>
    Finset.sum_pos' (fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]) ⟨i, Finset.mem_univ i, by simp [hk, hn i]⟩
  have hKn : ∀ i k, From k (rows i) → 0 < inWinKnown rows w (w i) := fun i k hk =>
    lt_of_lt_of_le (hF i k hk) (Finset.single_le_sum (fun j _ => hF0 (w i) j) (Finset.mem_univ k))
  have hA : 0 < allN rows := Finset.sum_pos (fun i _ => hn i) ⟨⟨0, hm⟩, Finset.mem_univ _⟩
  have hT : ∀ i, 0 < limitOf rows w i := fun i => by
    unfold limitOf
    refine mul_pos (div_pos (hN i) hA) ?_
    rcases hrow i with ⟨k, e⟩ | e <;> rw [e]
    · have hk : From k (rows i) := ⟨_, _, e⟩
      exact div_pos (hF i k hk) (hKn i k hk)
    · exact one_pos
  -- the chances
  let P : W → ℝ := fun x => free F (l x) - free F (r x)
  let q : W → K → ℝ := fun x k => chance F (.within (l x) (r x) k)
  have hP : ∀ x, ∑ k, q x k = P x := fun x => by simp only [q, P]; rw [free_split h (hlr x).le]; ring
  have hq0 : ∀ x k, 0 ≤ q x k := fun x k => within_nonneg h k _ _
  have hP0 : ∀ x, 0 ≤ P x := fun x => hP x ▸ Finset.sum_nonneg fun k _ => hq0 x k
  have hv : ∀ i, value F (rows i) = chance F (rows i).seen := fun i => by rw [value, hent i, free_bot h, div_one]
  have hv0 : ∀ i, 0 ≤ value F (rows i) := fun i => by
    rw [hv i]; rcases hrow i with ⟨k, e⟩ | e <;> rw [e]
    exacts [hq0 _ _, hP0 _]
  by_cases hz : ∃ i, value F (rows i) = 0
  · obtain ⟨i, hi⟩ := hz
    have : lik rows F = 0 := Finset.prod_eq_zero (Finset.mem_univ i) (by rw [hi, zero_rpow (hn i).ne'])
    rw [this]; exact Finset.prod_pos fun i _ => rpow_pos_of_pos (hT i) _
  push Not at hz
  have hvp : ∀ i, 0 < value F (rows i) := fun i => lt_of_le_of_ne (hv0 i) (hz i).symm
  -- the sum of the ratios
  have hsum : ∑ i, (rows i).n * (value F (rows i) / limitOf rows w i) < allN rows := by
    have hterm : ∀ i, (rows i).n * (value F (rows i) / limitOf rows w i)
        = ∑ x, ((∑ k, (if w i = x ∧ From k (rows i) then (rows i).n else 0) * (q x k / (inWin rows w x / allN rows * (inWinFrom rows w x k / inWinKnown rows w x))))
          + ((if w i = x then (rows i).n else 0) - ∑ k, if w i = x ∧ From k (rows i) then (rows i).n else 0) * (P x / (inWin rows w x / allN rows))) := fun i => by
      rw [Finset.sum_eq_single (w i)]
      · rcases hrow i with ⟨k, e⟩ | e
        · have h1 : ∀ j, From j (rows i) ↔ j = k := fun j => ⟨fun ⟨a, b, h'⟩ => by rw [e] at h'; simp only [Seen.within.injEq] at h'; exact h'.2.2.symm, fun h' => h' ▸ ⟨_, _, e⟩⟩
          rw [hv i, limitOf, e]
          simp [h1, q]
        · have h1 : ∀ j, ¬From j (rows i) := fun j ⟨a, b, h'⟩ => by rw [e] at h'; simp at h'
          rw [hv i, limitOf, e]
          simp [h1, chance, P]
      · intro x _ hx
        simp [hx.symm]
      · simp
    simp only [hterm]
    rw [Finset.sum_comm]
    have hwin : ∀ x, ∑ i, ((∑ k, (if w i = x ∧ From k (rows i) then (rows i).n else 0) * (q x k / (inWin rows w x / allN rows * (inWinFrom rows w x k / inWinKnown rows w x))))
          + ((if w i = x then (rows i).n else 0) - ∑ k, if w i = x ∧ From k (rows i) then (rows i).n else 0) * (P x / (inWin rows w x / allN rows)))
        ≤ allN rows * P x := fun x => by
      rw [Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_sub_distrib, Finset.sum_comm]
      simp only [← Finset.sum_mul]
      rw [Finset.sum_comm (f := fun i k => if w i = x ∧ From k (rows i) then (rows i).n else 0)]
      have e1 : ∀ k, (∑ i, if w i = x ∧ From k (rows i) then (rows i).n else 0) = inWinFrom rows w x k := fun k => by unfold inWinFrom; congr!
      have e2 : (∑ i, if w i = x then (rows i).n else 0) = inWin rows w x := by unfold inWin; congr!
      simp only [e1, e2]
      change (∑ k, inWinFrom rows w x k * (q x k / (inWin rows w x / allN rows * (inWinFrom rows w x k / inWinKnown rows w x))))
        + (inWin rows w x - inWinKnown rows w x) * (P x / (inWin rows w x / allN rows)) ≤ allN rows * P x
      have hN0 : 0 ≤ inWin rows w x := Finset.sum_nonneg fun j _ => by split_ifs; exacts [(hn j).le, le_rfl]
      have hK0 : 0 ≤ inWinKnown rows w x := Finset.sum_nonneg fun k _ => hF0 x k
      rcases hN0.eq_or_lt with h0 | hN1
      · -- no unit is in the window
        have h1 : ∀ k, inWinFrom rows w x k = 0 := fun k => by
          refine le_antisymm ?_ (hF0 x k)
          rw [h0]
          exact Finset.sum_le_sum fun i _ => by by_cases h1 : w i = x <;> by_cases h2 : From k (rows i) <;> simp [h1, h2, (hn i).le]
        have h2 : inWinKnown rows w x = 0 := Finset.sum_eq_zero fun k _ => h1 k
        rw [← h0, h2]; simp only [h1]; simp
        exact mul_nonneg hA.le (hP0 x)
      · have h1 : ∀ k, inWinFrom rows w x k * (q x k / (inWin rows w x / allN rows * (inWinFrom rows w x k / inWinKnown rows w x)))
            ≤ q x k * (allN rows / inWin rows w x * inWinKnown rows w x) := fun k => by
          rcases (hF0 x k).eq_or_lt with h2 | h2
          · rw [← h2, zero_mul]
            exact mul_nonneg (hq0 x k) (mul_nonneg (div_nonneg hA.le hN0) hK0)
          · have h3 : 0 < inWinKnown rows w x := lt_of_lt_of_le h2 (Finset.single_le_sum (fun j _ => hF0 x j) (Finset.mem_univ k))
            refine le_of_eq ?_
            field_simp
        refine (add_le_add (Finset.sum_le_sum fun k _ => h1 k) le_rfl).trans (le_of_eq ?_)
        rw [← Finset.sum_mul, hP x]
        field_simp; ring
    refine (Finset.sum_le_sum fun x _ => hwin x).trans_lt ?_
    rw [← Finset.mul_sum]
    exact mul_lt_of_lt_one_right hA (windows_sum_lt h hlr hr hd)
  have hlog : ∑ i, (rows i).n * log (value F (rows i) / limitOf rows w i) < 0 := by
    calc ∑ i, (rows i).n * log (value F (rows i) / limitOf rows w i) ≤ ∑ i, (rows i).n * (value F (rows i) / limitOf rows w i - 1) :=
          Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos (hvp i) (hT i))) (hn i).le
      _ < 0 := by simp only [mul_sub, mul_one, Finset.sum_sub_distrib]; exact sub_neg.mpr hsum
  have hexp : ∀ f : Fin m → ℝ, (∀ i, 0 < f i) → ∏ i, f i ^ (rows i).n = exp (∑ i, (rows i).n * log (f i)) := fun f hf => by
    rw [exp_sum]; exact Finset.prod_congr rfl fun i _ => by rw [rpow_def_of_pos (hf i), mul_comm]
  unfold lik
  rw [hexp _ hvp, hexp _ hT, exp_lt_exp, ← sub_neg, ← Finset.sum_sub_distrib]
  refine lt_of_eq_of_lt (Finset.sum_congr rfl fun i _ => ?_) hlog
  rw [log_div (hvp i).ne' (hT i).ne']; ring

end Surpyval.MultistateLaws

#print axioms Surpyval.MultistateLaws.causes_near_limit
