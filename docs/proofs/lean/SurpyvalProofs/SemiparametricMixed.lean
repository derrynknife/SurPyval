import Mathlib

/-!
# Regression with a free baseline: enough for a best answer, with everything mixed

**Theorem 5** of `docs/proofs/semiparametric.rst`: proportional hazards with intervals, late entry, right truncation and any number of causes, over the baselines that rise in given steps.

In step `j` the total baseline hazard is `-log (q j)`, `q j = 0` for an infinite one, and cause `c` has the share `w j c` of it. A unit with the covariates `z` has the hazard ratio `exp (β c ⬝ z)` for cause `c`, so it lives past the step with the chance `q j ^ E`, `E = ∑ w j c * exp (β c ⬝ z)`,
and fails in it of cause `c` with the chance `w j c * exp (β c ⬝ z) / E * (1 - q j ^ E)`.

* `mixed_exists`: **Theorem 5**; `mixed_exists_one_covariate`: with one covariate.
-/

open Real Finset
open scoped Matrix

namespace Surpyval.SemiparametricMixed

variable {p m C : ℕ} {ι : Type*} [Fintype ι]

/-! ## The data and the likelihood -/

/-- What is known of a unit: it was still running before step `stop`, or it failed in one of the steps, and of one of the causes, in `A`. (A failure of cause `c` in an interval has the pairs `(j, c)` with `j` in the interval, one of an unknown cause has them for every cause that it may be.) -/
inductive What (m C : ℕ) where
  | running (stop : ℕ)
  | failed (A : Finset (Fin m × Fin C))

/-- `n` units with the covariates `z`: they entered before step `start`, and, with right truncation, are in the data only because they failed before step `tau`. -/
structure MixRow (p m C : ℕ) where
  start : ℕ
  what : What m C
  tau : Option ℕ
  z : Fin p → ℝ
  n : ℝ

/-- The rows that make sense. (A unit running at an age, in the data because it failed by `tau`, is a failure in the steps between, of any cause.) -/
def MixRow.Legal (r : MixRow p m C) : Prop :=
  0 < r.n ∧ match r.what with
    | .running stop => r.start ≤ stop ∧ r.tau = none
    | .failed A => A.Nonempty ∧ ∀ q ∈ A, r.start ≤ q.1 ∧ ∀ t, r.tau = some t → (q.1 : ℕ) < t

/-- The unit ran through step `j`, after its entry. -/
def MixRow.Ran (r : MixRow p m C) (j : Fin m) : Prop :=
  r.start ≤ j ∧ match r.what with
    | .running stop => (j : ℕ) < stop
    | .failed A => ∀ q ∈ A, j < q.1

/-- The parameters: the coefficients of each cause, and for each step the chance to live past it at the hazard ratio 1 and the causes' shares. -/
abbrev Par (p m C : ℕ) := (Fin C → Fin p → ℝ) × (Fin m → ℝ) × (Fin m → Fin C → ℝ)

/-- `E`: the hazard ratio of all causes together. -/
noncomputable def ratio (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) : ℝ := ∑ c, x.2.2 j c * exp (x.1 c ⬝ᵥ z)

/-- The chance to live past step `j`. -/
noncomputable def past (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) : ℝ := x.2.1 j ^ ratio x z j

/-- The chance to fail in step `j` of cause `c`, once it is reached. -/
noncomputable def fail (x : Par p m C) (z : Fin p → ℝ) (j : Fin m) (c : Fin C) : ℝ := x.2.2 j c * exp (x.1 c ⬝ᵥ z) / ratio x z j * (1 - past x z j)

/-- The chance to live past all steps from the entry to before step `k`. -/
noncomputable def MixRow.upTo (r : MixRow p m C) (x : Par p m C) (k : ℕ) : ℝ := ∏ j ∈ univ.filter fun j : Fin m => r.start ≤ (j : ℕ) ∧ (j : ℕ) < k, past x r.z j

/-- The chance of what is known, from the entry on. -/
noncomputable def MixRow.seen (r : MixRow p m C) (x : Par p m C) : ℝ :=
  match r.what with
  | .running stop => r.upTo x stop
  | .failed A => ∑ q ∈ A, r.upTo x q.1 * fail x r.z q.1 q.2

/-- The chance of the window: to fail before step `tau`, or 1 without right truncation. -/
noncomputable def MixRow.window (r : MixRow p m C) (x : Par p m C) : ℝ :=
  match r.tau with
  | none => 1
  | some t => 1 - r.upTo x t

/-- The log-likelihood. -/
noncomputable def mixLik (D : ι → MixRow p m C) (x : Par p m C) : ℝ := ∑ i, (D i).n * log ((D i).seen x / (D i).window x)

/-- The baselines: chances; shares that add up to 1, of the causes that may strike in the step (`may`); and an infinite hazard only where no unit enters later. -/
def Base (D : ι → MixRow p m C) (may : Fin m → Fin C → Prop) (x : Par p m C) : Prop :=
  (∀ j, 0 ≤ x.2.1 j ∧ x.2.1 j ≤ 1) ∧ (∀ j c, 0 ≤ x.2.2 j c) ∧ (∀ j, ∑ c, x.2.2 j c = 1) ∧ (∀ j c, ¬may j c → x.2.2 j c = 0) ∧ ∀ j, x.2.1 j = 0 → ∀ i, (D i).start ≤ j

/-- Parameters at which no row, and no window, has the chance 0. -/
def Fine (D : ι → MixRow p m C) (may : Fin m → Fin C → Prop) (x : Par p m C) : Prop := Base D may x ∧ ∀ i, 0 < (D i).seen x ∧ 0 < (D i).window x

/-- A best answer. -/
def BestMix (D : ι → MixRow p m C) (may : Fin m → Fin C → Prop) (x : Par p m C) : Prop := Fine D may x ∧ ∀ y, Fine D may y → mixLik D y ≤ mixLik D x

/-! ## Chances -/

section Chances

variable {D : ι → MixRow p m C} {may : Fin m → Fin C → Prop} {x : Par p m C}

omit [Fintype ι] in
lemma ratio_pos (h : Base D may x) (z : Fin p → ℝ) (j : Fin m) : 0 < ratio x z j := by
  obtain ⟨c, hc⟩ : ∃ c, x.2.2 j c ≠ 0 := by
    by_contra hno
    push Not at hno
    have := h.2.2.1 j
    rw [sum_eq_zero fun c _ => hno c] at this; exact zero_ne_one this
  exact sum_pos' (fun c _ => mul_nonneg (h.2.1 j c) (exp_pos _).le) ⟨c, mem_univ c, mul_pos (lt_of_le_of_ne (h.2.1 j c) (Ne.symm hc)) (exp_pos _)⟩

omit [Fintype ι] in
lemma past_mem (h : Base D may x) (z : Fin p → ℝ) (j : Fin m) : 0 ≤ past x z j ∧ past x z j ≤ 1 :=
  ⟨rpow_nonneg (h.1 j).1 _, rpow_le_one (h.1 j).1 (h.1 j).2 (ratio_pos h z j).le⟩

omit [Fintype ι] in
lemma fail_nonneg (h : Base D may x) (z : Fin p → ℝ) (j : Fin m) (c : Fin C) : 0 ≤ fail x z j c :=
  mul_nonneg (div_nonneg (mul_nonneg (h.2.1 j c) (exp_pos _).le) (ratio_pos h z j).le) (by linarith [(past_mem h z j).2])

omit [Fintype ι] in
lemma fail_sum (h : Base D may x) (z : Fin p → ℝ) (j : Fin m) : ∑ c, fail x z j c = 1 - past x z j := by
  have h0 := (ratio_pos h z j).ne'
  simp only [fail]
  rw [← sum_mul, ← sum_div]
  have : (∑ c, x.2.2 j c * exp (x.1 c ⬝ᵥ z)) = ratio x z j := rfl
  rw [this, div_self h0, one_mul]

omit [Fintype ι] in
lemma upTo_mem (h : Base D may x) (r : MixRow p m C) (k : ℕ) : 0 ≤ r.upTo x k ∧ r.upTo x k ≤ 1 :=
  ⟨prod_nonneg fun j _ => (past_mem h r.z j).1, prod_le_one₀ (fun j _ => (past_mem h r.z j).1) fun j _ => (past_mem h r.z j).2⟩

omit [Fintype ι] in
/-- To live past many steps is to live past one of them. -/
lemma upTo_le (h : Base D may x) (r : MixRow p m C) {k : ℕ} {j : Fin m} (h1 : r.start ≤ j) (h2 : (j : ℕ) < k) : r.upTo x k ≤ past x r.z j := by
  classical
  have hj : j ∈ univ.filter fun j : Fin m => r.start ≤ j ∧ (j : ℕ) < k := mem_filter.2 ⟨mem_univ _, h1, h2⟩
  rw [MixRow.upTo, ← mul_prod_erase _ _ hj]
  exact mul_le_of_le_one_right (past_mem h r.z j).1 (prod_le_one₀ (fun j _ => (past_mem h r.z j).1) fun j _ => (past_mem h r.z j).2)

omit [Fintype ι] in
lemma upTo_succ (x : Par p m C) (r : MixRow p m C) (j : Fin m) (h : r.start ≤ j) : r.upTo x (j + 1) = r.upTo x j * past x r.z j := by
  classical
  have e : (univ.filter fun i : Fin m => r.start ≤ i ∧ (i : ℕ) < j + 1) = insert j (univ.filter fun i : Fin m => r.start ≤ i ∧ (i : ℕ) < j) := by
    ext i; simp only [mem_filter, mem_univ, true_and, mem_insert, Fin.ext_iff]; omega
  rw [MixRow.upTo, e, prod_insert (by simp), mul_comm]; rfl

omit [Fintype ι] in
/-- The chances to fail in the steps before `k`, of any cause, add up to at most the chance not to live past them. -/
lemma fails_before (h : Base D may x) (r : MixRow p m C) (k : ℕ) : ∑ q : Fin m × Fin C with r.start ≤ q.1 ∧ (q.1 : ℕ) < k, r.upTo x q.1 * fail x r.z q.1 q.2 = 1 - r.upTo x k := by
  classical
  induction k with
  | zero => simp [MixRow.upTo]
  | succ k ih =>
    by_cases hk : k < m ∧ r.start ≤ k
    · set j : Fin m := ⟨k, hk.1⟩
      have e : (univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < k + 1) = (univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < k) ∪ univ.image fun c => (j, c) := by
        ext ⟨i, c⟩; simp only [mem_filter, mem_univ, true_and, mem_union, mem_image, Prod.mk.injEq]
        constructor
        · intro h; by_cases h2 : (i : ℕ) < k
          · exact .inl ⟨h.1, h2⟩
          · exact .inr ⟨c, Fin.ext (by change k = i; omega), rfl⟩
        · rintro (h | ⟨c', h, -⟩)
          · exact ⟨h.1, by omega⟩
          · have := hk.2; subst h; exact ⟨this, Nat.lt_succ_self k⟩
      have dis : Disjoint (univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < k) (univ.image fun c => (j, c)) := by
        rw [disjoint_left]; rintro ⟨i, c⟩ h1 h2
        simp only [mem_filter, mem_univ, true_and, mem_image, Prod.mk.injEq] at h1 h2
        obtain ⟨c', h2, -⟩ := h2; subst h2; exact lt_irrefl k h1.2
      rw [e, sum_union dis, ih, sum_image (by intro a _ b _ h; exact (Prod.mk.inj h).2)]
      have h2 := upTo_succ x r j hk.2
      have h3 : (j : ℕ) = k := rfl
      rw [h3] at h2
      simp only [h3]
      rw [← mul_sum, fail_sum h, h2]; ring
    · have e1 : (univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < k + 1) = univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < k := by
        ext ⟨i, c⟩; simp only [mem_filter, mem_univ, true_and]; have := i.2; constructor <;> intro h <;> exact ⟨h.1, by by_contra h2; exact hk ⟨by omega, by omega⟩⟩
      have e2 : r.upTo x (k + 1) = r.upTo x k := by
        unfold MixRow.upTo; congr 1
        ext i; simp only [mem_filter, mem_univ, true_and]; have := i.2; constructor <;> intro h <;> exact ⟨h.1, by by_contra h2; exact hk ⟨by omega, by omega⟩⟩
      rw [e1, e2]; exact ih

omit [Fintype ι] in
lemma seen_mem (h : Base D may x) {r : MixRow p m C} (hr : r.Legal) : 0 ≤ r.seen x ∧ r.seen x ≤ r.window x := by
  classical
  unfold MixRow.seen MixRow.window
  obtain ⟨-, hr⟩ := hr
  rcases hw : r.what with stop | A
  · rw [hw] at hr
    simp only [hr.2]; exact upTo_mem h r stop
  · rw [hw] at hr
    have nn : ∀ q : Fin m × Fin C, 0 ≤ r.upTo x q.1 * fail x r.z q.1 q.2 := fun q => mul_nonneg (upTo_mem h r _).1 (fail_nonneg h _ _ _)
    refine ⟨sum_nonneg fun q _ => nn q, ?_⟩
    rcases ht : r.tau with _ | t
    · have h1 : ∑ q ∈ A, r.upTo x q.1 * fail x r.z q.1 q.2 ≤ ∑ q : Fin m × Fin C with r.start ≤ q.1 ∧ (q.1 : ℕ) < m, r.upTo x q.1 * fail x r.z q.1 q.2 :=
        sum_le_sum_of_subset_of_nonneg (fun q hq => mem_filter.2 ⟨mem_univ _, (hr.2 q hq).1, q.1.2⟩) fun q _ _ => nn q
      rw [fails_before h] at h1
      exact h1.trans (by linarith [(upTo_mem h r m).1])
    · have h1 : ∑ q ∈ A, r.upTo x q.1 * fail x r.z q.1 q.2 ≤ ∑ q : Fin m × Fin C with r.start ≤ q.1 ∧ (q.1 : ℕ) < t, r.upTo x q.1 * fail x r.z q.1 q.2 :=
        sum_le_sum_of_subset_of_nonneg (fun q hq => mem_filter.2 ⟨mem_univ _, (hr.2 q hq).1, (hr.2 q hq).2 t ht⟩) fun q _ _ => nn q
      rw [fails_before h] at h1; exact h1

/-- A row's part of the likelihood is above some number, if the log-likelihood is. -/
lemma part_ge {t : ℝ} (hD : ∀ i, (D i).Legal) (h : Fine D may x) (ht : t ≤ mixLik D x) (i : ι) : exp (t / (D i).n) * (D i).window x ≤ (D i).seen x := by
  classical
  have hn := (hD i).1
  have neg : ∀ k, (D k).n * log ((D k).seen x / (D k).window x) ≤ 0 := fun k =>
    mul_nonpos_of_nonneg_of_nonpos (hD k).1.le (log_nonpos (div_pos (h.2 k).1 (h.2 k).2).le ((div_le_one (h.2 k).2).2 (seen_mem h.1 (hD k)).2))
  have h1 : t ≤ (D i).n * log ((D i).seen x / (D i).window x) := by
    have := add_sum_erase univ (fun k => (D k).n * log ((D k).seen x / (D k).window x)) (mem_univ i)
    have h2 : ∑ k ∈ univ.erase i, (D k).n * log ((D k).seen x / (D k).window x) ≤ 0 := sum_nonpos fun k _ => neg k
    have h3 : t ≤ ∑ k, (D k).n * log ((D k).seen x / (D k).window x) := ht
    linarith
  rw [← div_le_iff₀' hn, le_log_iff_exp_le (div_pos (h.2 i).1 (h.2 i).2), le_div_iff₀ (h.2 i).2] at h1
  exact h1

omit [Fintype ι] in
/-- What is known of a unit is at most the chance to live past each step that it ran through. -/
lemma seen_le_past (h : Base D may x) {r : MixRow p m C} (hr : r.Legal) {j : Fin m} (hj : r.Ran j) : r.seen x ≤ past x r.z j := by
  classical
  obtain ⟨h1, h2⟩ := hj
  obtain ⟨-, hr⟩ := hr
  unfold MixRow.seen
  rcases hw : r.what with stop | A
  · rw [hw] at h2; exact upTo_le h r h1 h2
  · rw [hw] at h2 hr
    simp only
    -- to fail in later steps is to live past `j` first
    have h3 : ∑ q ∈ A, r.upTo x q.1 * fail x r.z q.1 q.2 ≤ ∑ q : Fin m × Fin C with (r.start ≤ q.1 ∧ (q.1 : ℕ) < m) ∧ j < q.1, r.upTo x q.1 * fail x r.z q.1 q.2 :=
      sum_le_sum_of_subset_of_nonneg (fun q hq => mem_filter.2 ⟨mem_univ _, ⟨(hr.2 q hq).1, q.1.2⟩, h2 q hq⟩) fun q _ _ => mul_nonneg (upTo_mem h r _).1 (fail_nonneg h _ _ _)
    have h4 := fails_before h r m
    have h5 := fails_before h r (j + 1)
    have h6 : (univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < m) = (univ.filter fun q : Fin m × Fin C => (r.start ≤ q.1 ∧ (q.1 : ℕ) < m) ∧ j < q.1) ∪ univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < j + 1 := by
      ext ⟨i, c⟩; simp only [mem_filter, mem_univ, true_and, mem_union, Fin.lt_def]; have := i.2; omega
    have h7 : Disjoint (univ.filter fun q : Fin m × Fin C => (r.start ≤ q.1 ∧ (q.1 : ℕ) < m) ∧ j < q.1) (univ.filter fun q : Fin m × Fin C => r.start ≤ q.1 ∧ (q.1 : ℕ) < j + 1) := by
      rw [disjoint_left]; rintro ⟨i, c⟩ a b; simp only [mem_filter, mem_univ, true_and, Fin.lt_def] at a b; omega
    rw [h6, sum_union h7, h5] at h4
    have h8 := upTo_le h r h1 (Nat.lt_succ_self j)
    linarith [(upTo_mem h r m).1]

end Chances

end Surpyval.SemiparametricMixed
