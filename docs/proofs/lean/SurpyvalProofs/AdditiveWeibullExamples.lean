import SurpyvalProofs.AdditiveWeibullNearZero

/-!
# Two peaks, and data without a highest point

**Theorem 7** of `docs/proofs/additive_weibull.rst`, and the examples after Theorems 15 and 16.

The five rows of Theorem 7 are the page's. The page has a point at the shape 0.6 and one at 2.35 with everything lower at 1.2; here they are at 1/2 and 2, and everything is lower at
1, where the numbers are fractions.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullExamples

open Surpyval.AdditiveDefinitions Surpyval.AdditiveWeibullData Surpyval.AdditiveWeibullFar Surpyval.AdditiveWeibullShapes Surpyval.AdditiveWeibullHighest
  Surpyval.AdditiveWeibullCeiling Surpyval.AdditiveWeibullNearZero

set_option linter.unusedSectionVars false

/-! ### Theorem 7 -/

/-- Five failures: at the ages 0.1, 1, 9, 10 and 10, with the covariate 1, 0, 0, 0, 1 and the weights 4, 1, 2, 2, 1. -/
noncomputable def five : AddData (Fin 5) 1 where
  x := ![1 / 10, 1, 9, 10, 10]
  n := ![4, 1, 2, 2, 1]
  z := ![![1], ![0], ![0], ![0], ![1]]
  failed := Finset.univ

lemma five_legal : five.Legal := by
  refine ⟨fun i => ?_, fun i => ?_, Finset.univ_nonempty⟩ <;> fin_cases i <;> simp [five]

lemma five_independent : five.Independent := fun β h => by
  have := h 0
  funext j; fin_cases j
  simpa [five, dotProduct] using this

lemma five_balanced : Balanced (WatchData.ofAdd five) := by
  refine ⟨⟨3, 1, Finset.mem_univ _, fun g _ => ?_, ⟨{3}, fun _ => 1, ⟨fun _ _ => one_pos, ?_⟩, Finset.mem_singleton_self _⟩, {1}, fun _ => 1, ⟨fun _ _ => one_pos, ?_⟩,
    Finset.mem_singleton_self _, fun i hi => ?_⟩⟩
  · fin_cases g <;> simp [WatchData.ofAdd, five] <;> norm_num
  · simp [WatchData.ofAdd, five]
  · simp [WatchData.ofAdd, five]
  · rw [Finset.mem_singleton.1 hi]; simp [WatchData.ofAdd, five]

/-- The log-likelihood of the five rows. -/
lemma five_lik (B : Base) (b : ℝ) : five.logLik B ![b] = 4 * log (B.haz (1 / 10) + b) + log (B.haz 1) + 2 * log (B.haz 9) + 2 * log (B.haz 10) + log (B.haz 10 + b) -
    (4 * (B.cum (1 / 10) + 1 / 10 * b) + B.cum 1 + 2 * B.cum 9 + 2 * B.cum 10 + (B.cum 10 + 10 * b)) := by
  simp [AddData.logLik, AddData.haz, AddData.cum, five, Fin.sum_univ_five, dotProduct]

lemma five_finite (B : Base) {b : ℝ} (hb : 0 ≤ b) (h : ∀ x, 0 < x → 0 < B.haz x) (hc : ∀ x, 0 < x → 0 ≤ B.cum x) : five.Finite B ![b] := by
  have h0 := h (1 / 10) (by norm_num)
  have h1 := h 1 one_pos
  have h2 := h 9 (by norm_num)
  have h3 := h 10 (by norm_num)
  have c0 := hc (1 / 10) (by norm_num)
  have c1 := hc 1 one_pos
  have c2 := hc 9 (by norm_num)
  have c3 := hc 10 (by norm_num)
  refine ⟨fun i => ?_, fun i _ => ?_⟩ <;> fin_cases i <;> simp [AddData.haz, AddData.cum, five, dotProduct] <;> (try constructor) <;> first | positivity | linarith

/-- A log-likelihood above a level from the product of the hazards. -/
lemma above_of {P c S : ℝ} (hP : 0 < P) (h : exp (c + S) < P) : c < log P - S := by
  have := (lt_log_iff_exp_lt hP).2 h; linarith

lemma five_prod {a b c d e : ℝ} (ha : 0 < a) (hb : 0 < b) (hc : 0 < c) (hd : 0 < d) (he : 0 < e) :
    4 * log a + log b + 2 * log c + 2 * log d + log e = log (a ^ 4 * b * c ^ 2 * d ^ 2 * e) := by
  rw [log_mul (by positivity) he.ne', log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_mul (by positivity) hb.ne', log_pow, log_pow, log_pow]
  push_cast; ring

/-- At the shape 1/2 some member is above -23.6, -/
lemma five_low_shape : five.Finite (weib 10 (1 / 2) (8 / 5)) ![9 / 100] ∧ -23.6 < five.logLik (weib 10 (1 / 2) (8 / 5)) ![9 / 100] := by
  have g := weib_good (xb := 10) (s := 1 / 2) (t := 8 / 5) (by norm_num) (by norm_num) (by norm_num)
  refine ⟨five_finite _ (by norm_num) g.haz_pos fun x hx => (g.cum_pos hx).le, ?_⟩
  -- with `r` the root of 1/10
  set r : ℝ := (1 / 10 : ℝ) ^ (1 / 2 : ℝ) with hr
  have r0 : 0 < r := rpow_pos_of_pos (by norm_num) _
  have r2 : r ^ 2 = 1 / 10 := by rw [hr, ← rpow_natCast, ← rpow_mul (by norm_num)]; norm_num
  have p0 : (1 / 10 / 10 : ℝ) ^ (1 / 2 : ℝ) = 1 / 10 := by
    rw [show (1 / 10 / 10 : ℝ) = (1 / 10) ^ (2 : ℝ) by norm_num, ← rpow_mul (by norm_num)]; norm_num
  have p9 : (9 / 10 : ℝ) ^ (1 / 2 : ℝ) = 3 * r := by
    rw [show (9 / 10 : ℝ) = 3 ^ (2 : ℝ) * (1 / 10) by norm_num, mul_rpow (by norm_num) (by norm_num), ← rpow_mul (by norm_num), hr]; norm_num
  have p1 : (10 / 10 : ℝ) ^ (1 / 2 : ℝ) = 1 := by rw [div_self (by norm_num), one_rpow]
  have lo : 0.3162 < r := by nlinarith
  have hi : r < 0.3163 := by nlinarith
  rw [five_lik]
  simp only [weib, p0, p9, p1, ← hr]
  rw [five_prod (by norm_num) (by positivity) (by positivity) (by norm_num) (by norm_num)]
  refine above_of (by positivity) ?_
  have e1 : (8 / 5 * (1 / 2 * (1 / 10) / (1 / 10)) + 9 / 100) ^ 4 * (8 / 5 * (1 / 2 * r / 1)) * (8 / 5 * (1 / 2 * (3 * r) / 9)) ^ 2 * (8 / 5 * (1 / 2 * 1 / 10)) ^ 2 * (8 / 5 * (1 / 2 * 1 / 10) + 9 / 100) =
      (89 / 100) ^ 4 * (4 / 5) * (4 / 15) ^ 2 * (2 / 25) ^ 2 * (17 / 100) * (r * r ^ 2) := by ring
  rw [e1, r2]
  have e2 : (-23.6 : ℝ) + (4 * (8 / 5 * (1 / 10) + 1 / 10 * (9 / 100)) + 8 / 5 * r + 2 * (8 / 5 * (3 * r)) + 2 * (8 / 5 * 1) + (8 / 5 * 1 + 10 * (9 / 100))) ≤ -13.68 := by linarith
  have e3 : exp (-13.68 : ℝ) < 0.00000116 := by
    have e : exp (-13.68 : ℝ) = (exp 1)⁻¹ ^ 13 * (exp 0.68)⁻¹ := by rw [← exp_neg, ← exp_neg, ← exp_nat_mul, ← exp_add]; norm_num
    have a1 := exp_one_gt_d9
    have a2 : (1.96 : ℝ) < exp 0.68 := by
      have := Real.sum_le_exp_of_nonneg (x := 0.68) (by norm_num) 5
      refine lt_of_lt_of_le ?_ this
      norm_num [Finset.sum_range_succ, Nat.factorial]
    have b1 : (exp 1)⁻¹ < 0.36788 := by rw [inv_lt_comm₀ (exp_pos 1) (by norm_num)]; exact lt_trans (by norm_num) a1
    have b2 : (exp 0.68)⁻¹ < 0.5103 := by rw [inv_lt_comm₀ (exp_pos _) (by norm_num)]; exact lt_trans (by norm_num) a2
    have b0 : 0 < (exp 1)⁻¹ := inv_pos.2 (exp_pos 1)
    rw [e]
    calc (exp 1)⁻¹ ^ 13 * (exp 0.68)⁻¹ < 0.36788 ^ 13 * 0.5103 := by
          refine mul_lt_mul'' (pow_lt_pow_left₀ b1 b0.le (by norm_num)) b2 (by positivity) (inv_pos.2 (exp_pos _)).le
      _ < _ := by norm_num
  refine lt_of_le_of_lt (exp_le_exp.2 e2) (lt_trans e3 ?_)
  nlinarith

/-- at the shape 2 another one is, -/
lemma five_high_shape : five.Finite (weib 10 2 (23 / 20)) ![9 / 20] ∧ -23.6 < five.logLik (weib 10 2 (23 / 20)) ![9 / 20] := by
  have g := weib_good (xb := 10) (s := 2) (t := 23 / 20) (by norm_num) (by norm_num) (by norm_num)
  refine ⟨five_finite _ (by norm_num) g.haz_pos fun x hx => (g.cum_pos hx).le, ?_⟩
  rw [five_lik]
  simp only [weib, rpow_two]
  rw [five_prod (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num)]
  refine above_of (by norm_num) ?_
  have e2 : (-23.6 : ℝ) + (4 * (23 / 20 * (1 / 10 / 10) ^ 2 + 1 / 10 * (9 / 20)) + 23 / 20 * (1 / 10) ^ 2 + 2 * (23 / 20 * (9 / 10) ^ 2) + 2 * (23 / 20 * (10 / 10) ^ 2) +
      (23 / 20 * (10 / 10) ^ 2 + 10 * (9 / 20))) ≤ -13.59 := by norm_num
  have e3 : exp (-13.59 : ℝ) < 0.0000012538 := by
    have e : exp (-13.59 : ℝ) = (exp 1)⁻¹ ^ 13 * (exp 0.59)⁻¹ := by rw [← exp_neg, ← exp_neg, ← exp_nat_mul, ← exp_add]; norm_num
    have a1 := exp_one_gt_d9
    have a2 : (1.8039 : ℝ) < exp 0.59 := by
      have := Real.sum_le_exp_of_nonneg (x := 0.59) (by norm_num) 7
      refine lt_of_lt_of_le ?_ this
      norm_num [Finset.sum_range_succ, Nat.factorial]
    have b1 : (exp 1)⁻¹ < 0.3678795 := by rw [inv_lt_comm₀ (exp_pos 1) (by norm_num)]; exact lt_trans (by norm_num) a1
    have b2 : (exp 0.59)⁻¹ < 0.55436 := by rw [inv_lt_comm₀ (exp_pos _) (by norm_num)]; exact lt_trans (by norm_num) a2
    have b0 : 0 < (exp 1)⁻¹ := inv_pos.2 (exp_pos 1)
    rw [e]
    calc (exp 1)⁻¹ ^ 13 * (exp 0.59)⁻¹ < 0.3678795 ^ 13 * 0.55436 := by
          refine mul_lt_mul'' (pow_lt_pow_left₀ b1 b0.le (by norm_num)) b2 (by positivity) (inv_pos.2 (exp_pos _)).le
      _ < _ := by norm_num
  exact lt_of_le_of_lt (exp_le_exp.2 e2) (lt_trans e3 (by norm_num))

/-- and at the shape 1 none is above -23.9, by Theorem 1. -/
lemma five_wall {t : ℝ} (ht : 0 < t) {β : Fin 1 → ℝ} (h : five.Finite (weib 10 1 t) β) : five.logLik (weib 10 1 t) β < -23.9 := by
  have key := weibull_multipliers five five_legal (xb := 10) (s := 1) one_pos ht (q := ![8.32, 7.8, 15.6, 15.6, 2.08]) (r := fun _ => 0)
    (fun i => by fin_cases i <;> simp <;> norm_num) (fun i _ => by fin_cases i <;> simp <;> norm_num) (fun _ => le_rfl)
    (by simp [five, Fin.sum_univ_five]; norm_num) (by funext j; fin_cases j; simp [five, Fin.sum_univ_five]; norm_num) h
  refine lt_of_le_of_lt key ?_
  have l : (2.78 : ℝ) < log 2.08 + log 7.8 := by
    rw [← log_mul (by norm_num) (by norm_num), lt_log_iff_exp_lt (by norm_num)]
    have e : exp (2.78 : ℝ) = exp 1 ^ 3 * (exp 0.22)⁻¹ := by rw [← exp_neg, ← exp_nat_mul, ← exp_add]; norm_num
    have a2 : (1.246 : ℝ) < exp 0.22 := by
      have := Real.sum_le_exp_of_nonneg (x := 0.22) (by norm_num) 5
      refine lt_of_lt_of_le ?_ this
      norm_num [Finset.sum_range_succ, Nat.factorial]
    have b2 : (exp 0.22)⁻¹ < 0.80257 := by rw [inv_lt_comm₀ (exp_pos _) (by norm_num)]; exact lt_trans (by norm_num) a2
    rw [e]
    calc exp 1 ^ 3 * (exp 0.22)⁻¹ < 2.7182818286 ^ 3 * 0.80257 := by
          refine mul_lt_mul'' (pow_lt_pow_left₀ exp_one_lt_d9 (exp_pos 1).le (by norm_num)) b2 (by positivity) (inv_pos.2 (exp_pos _)).le
      _ < _ := by norm_num
  have e : ∑ i ∈ five.failed, five.n i * (1 + log ((![8.32, 7.8, 15.6, 15.6, 2.08] : Fin 5 → ℝ) i / five.n i)) = 10 + 5 * (log 2.08 + log 7.8) := by
    simp only [five, Fin.sum_univ_five]
    norm_num
    ring
  rw [e]; linarith

/-- **Theorem 7** of additive_weibull.rst: the log-likelihood can have more than one peak. On these five rows some member with a shape below 1 is the highest of all with a shape up to 1, some member
with a shape above 1 is the highest of all with a shape from 1 on, and all with the shape 1 are lower than both. So nothing near either is higher, and they are not the same. -/
theorem additive_two_peaks : ∃ s₁ t₁ β₁ s₂ t₂ β₂, 0 < s₁ ∧ s₁ < 1 ∧ 1 < s₂ ∧ 0 < t₁ ∧ 0 < t₂ ∧ five.Finite (weib 10 s₁ t₁) β₁ ∧ five.Finite (weib 10 s₂ t₂) β₂ ∧
    (∀ s t β, 0 < s → s ≤ 1 → 0 < t → five.Finite (weib 10 s t) β → five.logLik (weib 10 s t) β ≤ five.logLik (weib 10 s₁ t₁) β₁) ∧
    (∀ s t β, 1 ≤ s → 0 < t → five.Finite (weib 10 s t) β → five.logLik (weib 10 s t) β ≤ five.logLik (weib 10 s₂ t₂) β₂) ∧
    (∀ t β, 0 < t → five.Finite (weib 10 1 t) β → five.logLik (weib 10 1 t) β < min (five.logLik (weib 10 s₁ t₁) β₁) (five.logLik (weib 10 s₂ t₂) β₂)) ∧
    (∀ᶠ y : ℝ × ℝ × (Fin 1 → ℝ) in 𝓝 (s₁, t₁, β₁), five.Finite (weib 10 y.1 y.2.1) y.2.2 → five.logLik (weib 10 y.1 y.2.1) y.2.2 ≤ five.logLik (weib 10 s₁ t₁) β₁) ∧
    ∀ᶠ y : ℝ × ℝ × (Fin 1 → ℝ) in 𝓝 (s₂, t₂, β₂), five.Finite (weib 10 y.1 y.2.1) y.2.2 → five.logLik (weib 10 y.1 y.2.1) y.2.2 ≤ five.logLik (weib 10 s₂ t₂) β₂ := by
  have x0 : (0 : ℝ) < 10 := by norm_num
  have hD := WatchData.ofAdd_legal five_legal
  have hI : (WatchData.ofAdd five).Independent := five_independent
  obtain ⟨B, w, k, J, Bf, v, hl⟩ := five_balanced.late
  obtain ⟨f, hf⟩ := hl.some
  have same := fun s t (hs : 0 < s) (ht : 0 < t) β => WatchData.ofAdd_same five (B := weib 10 s t) (weib_good x0 hs ht).cum_zero β
  obtain ⟨F1, L1⟩ := five_low_shape
  obtain ⟨F2, L2⟩ := five_high_shape
  obtain ⟨ε, ε0, hε⟩ := weibull_near_zero_low hD (hl.sub hf) (hl.balf f hf) (hl.memf f hf) (i₀ := 0) rfl x0 (-23.6)
  obtain ⟨S, S1, hS⟩ := weibull_up_low hl hD x0 (-23.6)
  -- the shapes up to 1
  have a1 : min ε (1 / 2) ≤ 1 / 2 := min_le_right _ _
  have a0 : 0 < min ε (1 / 2) := lt_min ε0 (by norm_num)
  obtain ⟨s₁, hs₁, t₁, ht₁, β₁, hβ₁, best₁⟩ := best_on_range (weib_range (lo := min ε (1 / 2)) (hi := 1) x0 a0) hD hI (hl.sub hf) (hl.balf f hf) (hl.memf f hf) ⟨1, by linarith, le_rfl⟩
  have b1 := best₁ (1 / 2) ⟨a1, by norm_num⟩ (8 / 5) (by norm_num) _ ((same _ _ (by norm_num) (by norm_num) _).2.2 F1)
  rw [(same (1 / 2) (8 / 5) (by norm_num) (by norm_num) _).1] at b1
  have s10 : 0 < s₁ := a0.trans_le hs₁.1
  -- the shapes from 1 on
  have S2 : 2 ≤ max S 2 := le_max_right _ _
  obtain ⟨s₂, hs₂, t₂, ht₂, β₂, hβ₂, best₂⟩ := best_on_range (weib_range (lo := 1) (hi := max S 2) x0 one_pos) hD hI (hl.sub hf) (hl.balf f hf) (hl.memf f hf) ⟨1, le_rfl, by linarith⟩
  have b2 := best₂ 2 ⟨by norm_num, S2⟩ (23 / 20) (by norm_num) _ ((same _ _ (by norm_num) (by norm_num) _).2.2 F2)
  rw [(same 2 (23 / 20) (by norm_num) (by norm_num) _).1] at b2
  have s20 : 0 < s₂ := one_pos.trans_le hs₂.1
  rw [(same s₁ t₁ s10 ht₁ β₁).1] at b1
  rw [(same s₂ t₂ s20 ht₂ β₂).1] at b2
  have G1 := (same s₁ t₁ s10 ht₁ β₁).2.1 hβ₁
  have G2 := (same s₂ t₂ s20 ht₂ β₂).2.1 hβ₂
  have n1 : s₁ < 1 := hs₁.2.lt_of_ne fun h => by subst h; linarith [five_wall ht₁ G1]
  have n2 : 1 < s₂ := hs₂.1.lt_of_ne fun h => by subst h; linarith [five_wall ht₂ G2]
  have H1 : ∀ s t β, 0 < s → s ≤ 1 → 0 < t → five.Finite (weib 10 s t) β → five.logLik (weib 10 s t) β ≤ five.logLik (weib 10 s₁ t₁) β₁ := fun s t β hs hs1 ht h => by
    rw [← (same s t hs ht β).1]
    have h' := (same s t hs ht β).2.2 h
    rcases le_total s (min ε (1 / 2)) with c | c
    · linarith [hε s hs (c.trans (min_le_left _ _)) t ht β h']
    · rw [← (same s₁ t₁ s10 ht₁ β₁).1]; exact best₁ s ⟨c, hs1⟩ t ht β h'
  have H2 : ∀ s t β, 1 ≤ s → 0 < t → five.Finite (weib 10 s t) β → five.logLik (weib 10 s t) β ≤ five.logLik (weib 10 s₂ t₂) β₂ := fun s t β hs1 ht h => by
    have hs : 0 < s := by linarith
    rw [← (same s t hs ht β).1]
    have h' := (same s t hs ht β).2.2 h
    rcases le_total (max S 2) s with c | c
    · linarith [hS s ((le_max_left _ _).trans c) t ht β h']
    · rw [← (same s₂ t₂ s20 ht₂ β₂).1]; exact best₂ s ⟨hs1, c⟩ t ht β h'
  have c1 : Continuous fun y : ℝ × ℝ × (Fin 1 → ℝ) => y.1 := continuous_fst
  have c2 : Continuous fun y : ℝ × ℝ × (Fin 1 → ℝ) => y.2.1 := continuous_fst.comp continuous_snd
  refine ⟨s₁, t₁, β₁, s₂, t₂, β₂, s10, n1, n2, ht₁, ht₂, G1, G2, H1, H2, fun t β ht h => lt_min ?_ ?_, ?_, ?_⟩
  · linarith [five_wall ht h]
  · linarith [five_wall ht h]
  · filter_upwards [c1.continuousAt.eventually_const_lt s10, c1.continuousAt.eventually_lt_const n1, c2.continuousAt.eventually_const_lt ht₁] with y h1 h2 h3 h4
    exact H1 _ _ _ h1 h2.le h3 h4
  · filter_upwards [c1.continuousAt.eventually_const_lt n2, c2.continuousAt.eventually_const_lt ht₂] with y h1 h3 h4
    exact H2 _ _ _ h1.le h3 h4

/-! ### The example after Theorem 15 -/

/-- Two failures at the age 1 that entered at `e`, with the covariate 0, and two units with the covariates 1 and -1, watched from the ages `a` and 1 to 10 without a failure. -/
noncomputable def four (e a : ℝ) : WatchData (Fin 4) 1 where
  x := ![1, 1, 10, 10]
  e := ![e, e, a, 1]
  n := fun _ => 1
  z := ![![0], ![0], ![1], ![-1]]
  failed := {0, 1}

lemma four_legal {e a : ℝ} (h0 : 0 ≤ e) (h1 : e < 1) (h2 : 0 ≤ a) (h3 : a < 10) : (four e a).Legal := by
  refine ⟨fun i => ?_, fun i => ?_, fun _ => one_pos, ⟨0, by simp [four]⟩⟩ <;> fin_cases i <;> simp [four] <;> linarith

lemma four_independent (e a : ℝ) : (four e a).Independent := fun β h => by
  have := h 2
  funext j; fin_cases j
  simpa [four, dotProduct] using this

lemma four_late (e a : ℝ) : Late (four e a) {2, 3} (fun _ => 1) 2 {0} (fun _ => {0}) (fun _ _ => 1) where
  bal := ⟨fun _ _ => one_pos, by simp [four]⟩
  mem := by simp
  last f hf := by fin_cases f <;> simp [four] <;> norm_num
  sub := by simp [four]
  some := Finset.singleton_nonempty 0
  balf _ _ := ⟨fun _ _ => one_pos, by simp [four]⟩
  memf f hf := by simpa using hf
  early f _ i hi := by rw [Finset.mem_singleton.1 hi]; simp [four]

/-- `D(s)`: what the four units lose over `v`. -/
noncomputable def loseD (e s : ℝ) : ℝ := 2 * ((1 - e ^ s) / s) + 2 * ((10 ^ s - 1) / s)

/-- The coefficient cancels: `ℓ = 2 log v - v D(s)`. -/
lemma four_next {e : ℝ} (h0 : 0 < e) {s : ℝ} (hs : s ≠ 0) (v : ℝ) (β : Fin 1 → ℝ) : next (four e 1) s v β = 2 * log v - v * loseD e s := by
  have g1 : grow s (log 1) = 0 := by rw [log_one]; simp [grow]
  have g2 : grow s (log e) = (e ^ s - 1) / s := grow_log hs h0
  have g3 : grow s (log 10) = (10 ^ s - 1) / s := grow_log hs (by norm_num)
  rw [next_eq]
  have f : (four e 1).failed = {0, 1} := rfl
  rw [f, Finset.sum_pair (by decide)]
  simp [hN, gN, AdditiveWeibullNearZero.hazN, losN, four, Fin.sum_univ_four, dotProduct, g1, g2, g3, loseD, WatchData.time]
  ring

lemma four_ok {e s v : ℝ} (hv : 0 < v) : Ok (four e 1) s v 0 := by
  have : ∀ i, 0 < hN (four e 1) s v 0 i := fun i => by
    rw [hN, zero_dotProduct, add_zero]
    refine mul_pos hv (rpow_pos_of_pos ?_ _)
    fin_cases i <;> simp [four]
  exact ⟨hv.le, fun i => (this i).le, fun i _ => this i⟩

/-- With the entry at 1/2 `D` is lower at half the shape. -/
lemma loseD_half {s : ℝ} (hs : 0 < s) : loseD (1 / 2) (s / 2) < loseD (1 / 2) s := by
  set u : ℝ := (1 / 2 : ℝ) ^ (s / 2) with hu
  set w : ℝ := (10 : ℝ) ^ (s / 2) with hw
  have u0 : 0 < u := rpow_pos_of_pos (by norm_num) _
  have u2 : (1 / 2 : ℝ) ^ s = u ^ 2 := by rw [hu, ← rpow_natCast, ← rpow_mul (by norm_num)]; congr 1; push_cast; ring
  have w2 : (10 : ℝ) ^ s = w ^ 2 := by rw [hw, ← rpow_natCast, ← rpow_mul (by norm_num)]; congr 1; push_cast; ring
  have u1 : u < 1 := rpow_lt_one (by norm_num) (by norm_num) (by positivity)
  -- `w u = 5 ^ (s / 2) > 1`
  have wu : 1 < w * u := by
    rw [hu, hw, ← mul_rpow (by norm_num) (by norm_num)]; exact one_lt_rpow (by norm_num) (by positivity)
  have key : 1 - u < w - 1 := by
    have : 1 / u < w := by rw [div_lt_iff₀ u0]; exact wu
    have : 2 - u ≤ 1 / u := by rw [le_div_iff₀ u0]; nlinarith [sq_nonneg (u - 1)]
    linarith
  rw [loseD, loseD, u2, w2, ← hu, ← hw]
  have e1 : 2 * ((1 - u) / (s / 2)) + 2 * ((w - 1) / (s / 2)) = (4 * (1 - u) + 4 * (w - 1)) / s := by field_simp; ring
  have e2 : 2 * ((1 - u ^ 2) / s) + 2 * ((w ^ 2 - 1) / s) = (2 * (1 - u ^ 2) + 2 * (w ^ 2 - 1)) / s := by ring
  rw [e1, e2, div_lt_div_iff_of_pos_right hs]
  nlinarith [mul_pos (sub_pos.2 key) (show 0 < (w - 1) + (1 - u) by linarith)]

/-- **The example after Theorem 15** of additive_weibull.rst: with both failures entered at 1/2 and both other units at 1 a Weibull has no highest point, though the last unit is balanced and the
failures are balances by themselves. If one of the two late units had been watched from 0 there would be one. -/
theorem additive_no_highest {xb : ℝ} (hxb : 0 < xb) : ¬ WeibullBest (four (1 / 2) 1) xb ∧ WeibullBest (four (1 / 2) 0) xb := by
  have hD : (four (1 / 2) 1).Legal := four_legal (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have he : ∀ i, 0 < (four (1 / 2) 1).e i := fun i => by fin_cases i <;> simp [four]
  refine ⟨fun ⟨s, hs, t, ht, β, hβ, best⟩ => ?_, weibull_highest (four_late _ _) (four_legal (by norm_num) (by norm_num) le_rfl (by norm_num)) (four_independent _ _) (i₀ := 2) (by simp [four]) hxb⟩
  have s0 : 0 < s := hs
  -- a smaller shape is higher, whatever the first is
  have step : ∀ s, 0 < s → s ≤ 1 → ∀ t, 0 < t → ∀ β, (four (1 / 2) 1).Finite (weib xb s t) β → ∃ s' t' β', 0 < s' ∧ 0 < t' ∧ (four (1 / 2) 1).Finite (weib xb s' t') β' ∧
      (four (1 / 2) 1).logLik (weib xb s t) β < (four (1 / 2) 1).logLik (weib xb s' t') β' := fun s hs hs1 t ht β _ => by
    obtain ⟨a, -⟩ := weib_next hD he hxb hs hs1 ht β
    have xs := rpow_pos_of_pos hxb s
    have xs' := rpow_pos_of_pos hxb (s / 2)
    set v := t * s / xb ^ s with hv
    have v0 : 0 < v := by positivity
    have t0' : 0 < v * xb ^ (s / 2) / (s / 2) := by positivity
    obtain ⟨c, d⟩ := weib_next hD he hxb (s := s / 2) (by positivity) (by linarith) t0' 0
    rw [member_of hxb (by positivity)] at c d
    refine ⟨s / 2, _, 0, by positivity, t0', d.2 (four_ok v0), ?_⟩
    rw [a, c, four_next (by norm_num) hs.ne', four_next (by norm_num) (by positivity)]
    nlinarith [mul_lt_mul_of_pos_left (loseD_half hs) v0]
  rcases le_total s 1 with h1 | h1
  · obtain ⟨s', t', β', a, b, c, d⟩ := step s s0 h1 t ht β hβ
    exact absurd (best s' a t' b β' c) (not_le.2 d)
  · -- for a shape above 1 the log-likelihood is `2 log v - v D(s)` as well
    have hD' := hD
    set v := t * s / xb ^ s with hv
    have xs := rpow_pos_of_pos hxb s
    have v0 : 0 < v := by positivity
    have hl : (four (1 / 2) 1).logLik (weib xb s t) β = 2 * log v - v * loseD (1 / 2) s := by
      have hz : ∀ i, (weib xb s t).haz ((four (1 / 2) 1).x i) = v * AdditiveWeibullNearZero.hazN (four (1 / 2) 1) s i := fun i => by
        have := hD.x_pos i
        rw [AdditiveWeibullNearZero.hazN, rpow_sub_one this.ne']; simp only [weib, hv]; rw [div_rpow this.le hxb.le]; field_simp
      have hc : ∀ y, 0 < y → (weib xb s t).cum y = v * y ^ s / s := fun y hy => by
        simp only [weib, hv]; rw [div_rpow hy.le hxb.le]; field_simp
      have hl : ∀ i, (weib xb s t).cum ((four (1 / 2) 1).x i) - (weib xb s t).cum ((four (1 / 2) 1).e i) = v * losN (four (1 / 2) 1) s i := fun i => by
        rw [hc _ (hD.x_pos i), hc _ (he i), losN, grow_log s0.ne' (hD.x_pos i), grow_log s0.ne' (he i)]; field_simp; ring
      rw [lin_eq hz hl β]; exact four_next (by norm_num) s0.ne' v β
    -- halve the shape until it is at most 1; `D` falls each time
    have down : ∀ n : ℕ, loseD (1 / 2) (s / 2 ^ n) ≤ loseD (1 / 2) s := fun n => by
      induction n with
      | zero => simp
      | succ n ih =>
        refine le_trans (le_of_lt ?_) ih
        have := loseD_half (s := s / 2 ^ n) (by positivity)
        rwa [div_div, ← pow_succ] at this
    obtain ⟨n, hn⟩ := pow_unbounded_of_one_lt s (show (1 : ℝ) < 2 by norm_num)
    have p0 : (0 : ℝ) < 2 ^ n := by positivity
    have sn : s / 2 ^ n ≤ 1 := (div_le_one p0).2 hn.le
    have sn0 : 0 < s / 2 ^ n := by positivity
    have xn := rpow_pos_of_pos hxb (s / 2 ^ n)
    have tn : 0 < v * xb ^ (s / 2 ^ n) / (s / 2 ^ n) := by positivity
    obtain ⟨c, d⟩ := weib_next hD he hxb sn0 sn tn 0
    rw [member_of hxb sn0] at c d
    have fn := d.2 (four_ok v0)
    obtain ⟨s', t', β', a, b, e, g⟩ := step _ sn0 sn _ tn 0 fn
    have := best s' a t' b β' e
    rw [c, four_next (by norm_num) sn0.ne'] at g
    rw [hl] at this
    nlinarith [mul_le_mul_of_nonneg_left (down n) v0.le]

/-- **The example after Theorem 16**: with the entry of the failures at 0.01 in the place of 1/2 some member is above `ℓ*`, and there is a highest point, though every unit entered late. -/
theorem additive_entry_matters {xb : ℝ} (hxb : 0 < xb) : WeibullBest (four (1 / 100) 1) xb := by
  have hD : (four (1 / 100) 1).Legal := four_legal (by norm_num) (by norm_num) (by norm_num) (by norm_num)
  have he : ∀ i, 0 < (four (1 / 100) 1).e i := fun i => by fin_cases i <;> simp [four]
  obtain ⟨v₀, β₀, hb, iff⟩ := weibull_highest_late hD (four_independent _ _) he (four_late _ _) hxb
  refine iff.2 ?_
  -- `ℓ₀ = 2 log v - 2 v log 1000`, and at the shape 1/2 `D` is at most 12.26
  have lim : limitLik (four (1 / 100) 1) v₀ β₀ = 2 * log v₀ - v₀ * (2 * log 1000) := by
    rw [← next_zero hD he, next_eq]
    have f : (four (1 / 100) 1).failed = {0, 1} := rfl
    have l1 : log (1000 : ℝ) = log 10 + log 100 := by rw [← log_mul (by norm_num) (by norm_num)]; norm_num
    have l2 : log ((1 : ℝ) / 100) = -log 100 := by rw [one_div, log_inv]
    rw [f, Finset.sum_pair (by decide), l1]
    simp [hN, gN, AdditiveWeibullNearZero.hazN, losN, four, Fin.sum_univ_four, dotProduct, grow, WatchData.time]
    ring
  have v00 : 0 < v₀ := by
    have h := hb.1.2.2 0 (by simp [four])
    simpa [hN, AdditiveWeibullNearZero.hazN, four, dotProduct] using h
  have D2 : loseD (1 / 100) (1 / 2) ≤ 12.26 := by
    have r1 : (1 / 100 : ℝ) ^ (1 / 2 : ℝ) = 1 / 10 := by
      rw [show (1 / 100 : ℝ) = (1 / 10) ^ (2 : ℝ) by norm_num, ← rpow_mul (by norm_num)]; norm_num
    have r2 : (10 : ℝ) ^ (1 / 2 : ℝ) ≤ 3.163 := by
      rw [show (3.163 : ℝ) = (3.163 ^ (2 : ℝ)) ^ (1 / 2 : ℝ) by rw [← rpow_mul (by norm_num)]; norm_num]
      exact rpow_le_rpow (by norm_num) (by norm_num) (by norm_num)
    rw [loseD, r1]; linarith
  have D0 : (12.26 : ℝ) ≤ 2 * log 1000 := by
    have : (6.13 : ℝ) ≤ log 1000 := by
      rw [le_log_iff_exp_le (by norm_num)]
      have e : exp (6.13 : ℝ) = exp 1 ^ 6 * exp 0.13 := by rw [← exp_nat_mul, ← exp_add]; norm_num
      have a : exp (0.13 : ℝ) ≤ 1.15 := by
        have := Real.exp_bound_div_one_sub_of_interval (x := 0.13) (by norm_num) (by norm_num)
        exact this.trans (by norm_num)
      rw [e]
      calc exp 1 ^ 6 * exp 0.13 ≤ 2.7182818286 ^ 6 * 1.15 := mul_le_mul (pow_le_pow_left₀ (exp_pos 1).le exp_one_lt_d9.le 6) a (exp_pos _).le (by positivity)
        _ ≤ 1000 := by norm_num
    linarith
  have xs := rpow_pos_of_pos hxb (1 / 2)
  have t0 : 0 < v₀ * xb ^ (1 / 2 : ℝ) / (1 / 2) := by positivity
  obtain ⟨c, d⟩ := weib_next hD he hxb (s := 1 / 2) (by norm_num) (by norm_num) t0 0
  rw [member_of hxb (by norm_num)] at c d
  refine ⟨1 / 2, _, 0, by norm_num, t0, d.2 (four_ok v00), ?_⟩
  rw [lim, c, four_next (by norm_num) (by norm_num)]
  nlinarith

end Surpyval.AdditiveWeibullExamples

#print axioms Surpyval.AdditiveWeibullExamples.additive_two_peaks
#print axioms Surpyval.AdditiveWeibullExamples.additive_no_highest
#print axioms Surpyval.AdditiveWeibullExamples.additive_entry_matters
