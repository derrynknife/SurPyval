import SurpyvalProofs.RareFailures

/-!
# Regressions on groups, in any windows

`WeibullPH` on rows of any kind with late entry, right truncation or both, where the covariates say to which of some groups a unit belongs
(`NamesGroups`). Theorem 17 and Corollaries 6 and 8 of `docs/proofs/truncated_regressions.rst`.

* `groups_best_iff`: when there is a best answer. The highest log-likelihood that each shape can have, over all scales and coefficients, has a highest
  value (`shapeBest_highest`). There is a best answer exactly if at some shape where it is highest the `middles` add up to more than 0 in each group in which no unit
  failed in a window without an end.
* `groups_best_iff_no_rule`: if each group has a unit that failed in a window without an end, and some unit from the start failed at a known age, there is a best answer
  exactly if no rule explains every row.
* `best_at_shape_iff`: at a held shape.
* `none_if_rule_windows`: if a rule explains every row and a failure has a known age there is no best answer, whatever the covariates and windows.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ}

/-! ## Groups -/

/-- The covariates say only to which group a unit belongs: any number for each value of the covariates is a constant and a mix of them. -/
def NamesGroups (rows : List (PHRow p)) : Prop :=
  ∀ w : (Fin p → ℝ) → ℝ, ∃ (c : ℝ) (kappa : Fin p → ℝ), ∀ r ∈ rows, c + kappa ⬝ᵥ r.z = w r.z

/-- It is so for the usual coding: a first group with 0 in every covariate, and for each other group a covariate that is 1 for its units
and 0 for all others. -/
lemma namesGroups_of_dummies {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.z = 0 ∨ ∃ i, r.z = Pi.single i 1) : NamesGroups rows := by
  intro w
  refine ⟨w 0, fun i => w (Pi.single i 1) - w 0, fun r hr => ?_⟩
  rcases h r hr with h | ⟨i, h⟩
  · rw [h, dotProduct_zero, add_zero]
  · rw [h, dotProduct_single_one]; ring

/-- The rows of one group. -/
noncomputable def groupRows (rows : List (PHRow p)) (z : Fin p → ℝ) : List Row := by
  classical exact (rows.filter fun r => r.z = z).map PHRow.row

lemma mem_groupRows {rows : List (PHRow p)} {z : Fin p → ℝ} {row : Row} :
    row ∈ groupRows rows z ↔ ∃ r ∈ rows, r.z = z ∧ r.row = row := by
  classical
  unfold groupRows
  simp only [List.mem_map, List.mem_filter, decide_eq_true_eq]
  constructor
  · rintro ⟨r, ⟨h1, h2⟩, h3⟩; exact ⟨r, h1, h2, h3⟩
  · rintro ⟨r, h1, h2, h3⟩; exact ⟨r, ⟨h1, h2⟩, h3⟩

/-- The log-likelihood with a rate for each group. -/
noncomputable def rowsLik (rows : List (PHRow p)) (b : ℝ) (theta : (Fin p → ℝ) → ℝ) : ℝ :=
  (rows.map fun r => r.row.logLik (scaleAt b (theta r.z)) b).sum

/-- It is the sum over the groups. -/
lemma rowsLik_groups (rows : List (PHRow p)) : ∃ Z : Finset (Fin p → ℝ), (∀ z, z ∈ Z ↔ ∃ r ∈ rows, r.z = z) ∧
    ∀ b theta, rowsLik rows b theta = ∑ z ∈ Z, rateLik (groupRows rows z) b (theta z) := by
  classical
  refine ⟨(rows.map PHRow.z).toFinset, fun z => by simp, fun b theta => ?_⟩
  have key : ∀ (l : List (PHRow p)) (Z : Finset (Fin p → ℝ)), (∀ r ∈ l, r.z ∈ Z) →
      rowsLik l b theta = ∑ z ∈ Z, rateLik (groupRows l z) b (theta z) := by
    intro l Z
    induction l with
    | nil => intro _; simp [rowsLik, groupRows, rateLik, logLik]
    | cons r l ih =>
      intro h
      have h1 := ih fun r' hr' => h r' (List.mem_cons_of_mem _ hr')
      have h2 : ∀ z, rateLik (groupRows (r :: l) z) b (theta z) =
          (if r.z = z then r.row.logLik (scaleAt b (theta z)) b else 0) + rateLik (groupRows l z) b (theta z) := by
        intro z
        unfold groupRows
        by_cases hz : r.z = z
        · simp [hz, rateLik, logLik]
        · simp [hz, rateLik, logLik]
      simp only [h2, Finset.sum_add_distrib, Finset.sum_ite_eq, h r List.mem_cons_self, ite_true, ← h1]
      simp [rowsLik]
  exact key rows _ fun r hr => by simp only [List.mem_toFinset, List.mem_map]; exact ⟨r, hr, rfl⟩

lemma rowsLik_of (rows : List (PHRow p)) {a b : ℝ} (g : Fin p → ℝ) (ha : 0 < a) (hb : 0 < b) :
    phLogLik rows a b g = rowsLik rows b fun z => exp (log (a ^ (-b)) + g ⬝ᵥ z) := by
  unfold phLogLik rowsLik
  refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
  have h1 := phScale_rate (b := b) (log (a ^ (-b))) g r.z
  rw [exp_log (rpow_pos_of_pos ha _), scaleAt_rate ha hb] at h1
  rw [h1]

/-- Any rates of the groups are those of a scale and coefficients. -/
lemma exists_of_rates {rows : List (PHRow p)} (hN : NamesGroups rows) {b : ℝ} {theta : (Fin p → ℝ) → ℝ} (ht : ∀ z, 0 < theta z) :
    ∃ a g, 0 < a ∧ phLogLik rows a b g = rowsLik rows b theta := by
  obtain ⟨c, kappa, hk⟩ := hN fun z => log (theta z)
  refine ⟨scaleAt b (exp c), kappa, scaleAt_pos (exp_pos _), ?_⟩
  unfold phLogLik rowsLik
  refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
  rw [phScale_rate, hk r hr, exp_log (ht _)]

/-! ## If a rule explains every row -/

/-- A row that the age `t` explains keeps some chance as the shape grows, with the scale `t`; and a failure at a known age gets a density without limit. -/
lemma Row.explained_low {row : Row} (h : row.Legal) {t : ℝ} (ht : 0 < t) (he : row.ExplainedBy t) :
    ∃ C, ∀ b, 1 ≤ b → -C ≤ row.logLik t b ∧ (row.exact = 1 → row.n * log b - C ≤ row.logLik t b) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have hn : 0 < n := hn
  have hl : 0 ≤ l := hl
  -- it is enough to bound the chance of the window
  have use : ∀ (f g : ℝ → ℝ) (C : ℝ), 0 < C → (∀ b, 1 ≤ b → 0 < f b ∧ 0 < g b ∧ g b ≤ C * f b) →
      ∀ b, 1 ≤ b → -(n * |log C|) ≤ n * (log (f b) - log (g b)) := by
    intro f g C hC hfg b hb
    obtain ⟨h1, h2, h3⟩ := hfg b hb
    have h4 := log_le_log h2 h3
    rw [log_mul hC.ne' h1.ne'] at h4
    have h5 := mul_le_mul_of_nonneg_left (show -|log C| ≤ log (f b) - log (g b) by linarith [le_abs_self (log C)]) hn.le
    linarith
  have sv : ∀ b x, surv t b x = exp (-cumAt t b x) := fun b x => rfl
  have low : ∀ b x, 1 ≤ b → 0 ≤ x → x ≤ t → cumAt t b x ≤ 1 := fun b x hb hx hxt =>
    rpow_le_one (div_nonneg hx ht.le) ((div_le_one ht).mpr hxt) (by linarith)
  have high : ∀ b x, 1 ≤ b → t ≤ x → 1 ≤ cumAt t b x := fun b x hb hx =>
    one_le_rpow ((one_le_div ht).mpr hx) (by linarith)
  -- before the range
  have before : ∀ s q, l ≤ s → s < q → (l < s → s ≤ t) → ∃ C, 0 ≤ C ∧ ∀ b, 1 ≤ b →
      surv t b l - surv t b s ≤ C * (surv t b s - surv t b q) := by
    intro s q h1 h2 h3
    rcases h1.eq_or_lt with rfl | h1
    · exact ⟨0, le_rfl, fun b _ => by rw [sub_self, zero_mul]⟩
    · have hs : 0 < s := lt_of_le_of_lt hl h1
      have hd : 0 < q / s - 1 := by rw [sub_pos, one_lt_div hs]; exact h2
      set m := min 1 (q / s - 1) with hm
      have hm0 : 0 < m := lt_min one_pos hd
      refine ⟨exp 1 * (8 / 5) / m, by positivity, fun b hb => ?_⟩
      have hb0 : 0 < b := by linarith
      have u0 := cumAt_pos (b := b) ht hs
      have u1 := low b s hb hs.le (h3 h1)
      have e1 : cumAt t b q = cumAt t b s * (q / s) ^ b := cumAt_ratio ht (hs.trans h2).le hs
      have e2 : q / s ≤ (q / s) ^ b := by
        simpa using rpow_le_rpow_of_exponent_le (show 1 ≤ q / s by linarith) hb
      have d1 : m * cumAt t b s ≤ cumAt t b q - cumAt t b s := by
        rw [e1]
        have := min_le_right 1 (q / s - 1)
        nlinarith
      have l1 : surv t b l - surv t b s ≤ cumAt t b s := by
        have k1 : surv t b l ≤ 1 := by rw [sv, exp_le_one_iff]; linarith [cumAt_nonneg (b := b) ht hl]
        have k2 := add_one_le_exp (-cumAt t b s)
        rw [sv b s]; linarith
      have hmu : 0 < m * cumAt t b s := mul_pos hm0 u0
      have l2 : 5 / 8 * (m * cumAt t b s) ≤ 1 - exp (-(cumAt t b q - cumAt t b s)) := by
        have k1 := share_min hmu
        rw [min_eq_right (by nlinarith [min_le_left 1 (q / s - 1)])] at k1
        linarith [exp_le_exp.mpr (neg_le_neg d1)]
      have l3 : surv t b s - surv t b q = exp (-cumAt t b s) * (1 - exp (-(cumAt t b q - cumAt t b s))) := by
        rw [sv, sv, mul_sub, mul_one, ← exp_add]; ring_nf
      have l4 : 1 ≤ exp 1 * exp (-cumAt t b s) := by rw [← exp_add, one_le_exp_iff]; linarith
      rw [l3, div_mul_eq_mul_div, le_div_iff₀ hm0]
      have l5 := mul_le_mul_of_nonneg_left l2 (show (0:ℝ) ≤ 8 / 5 by norm_num)
      have l6 : 0 ≤ 1 - exp (-(cumAt t b q - cumAt t b s)) := le_trans (by positivity) l2
      calc (surv t b l - surv t b s) * m ≤ cumAt t b s * m := mul_le_mul_of_nonneg_right l1 hm0.le
        _ ≤ 8 / 5 * (1 - exp (-(cumAt t b q - cumAt t b s))) := by linarith
        _ ≤ exp 1 * exp (-cumAt t b s) * (8 / 5 * (1 - exp (-(cumAt t b q - cumAt t b s)))) :=
            le_mul_of_one_le_left (by positivity) l4
        _ = _ := by ring
  -- after it
  have after : ∀ s q, 0 ≤ s → s < q → t ≤ q → ∃ C, 0 ≤ C ∧ ∀ b, 1 ≤ b → surv t b q ≤ C * (surv t b s - surv t b q) := by
    intro s q h0 h1 h2
    have hq : 0 < q := lt_of_le_of_lt h0 h1
    have hd : 0 < 1 - s / q := by rw [sub_pos, div_lt_one hq]; exact h1
    refine ⟨1 / (1 - s / q), by positivity, fun b hb => ?_⟩
    have hb0 : 0 < b := by linarith
    have u1 := high b q hb h2
    have e1 : cumAt t b s = cumAt t b q * (s / q) ^ b := cumAt_ratio ht h0 hq
    have e2 : (s / q) ^ b ≤ s / q := by
      rcases h0.eq_or_lt with rfl | h0
      · rw [zero_div, zero_rpow hb0.ne']
      · simpa using rpow_le_rpow_of_exponent_ge (div_pos h0 hq) (by linarith : s / q ≤ 1) hb
    have d1 : 1 - s / q ≤ cumAt t b q - cumAt t b s := by rw [e1]; nlinarith
    have l3 : surv t b s - surv t b q = surv t b q * (exp (cumAt t b q - cumAt t b s) - 1) := by
      rw [sv, sv, mul_sub, mul_one, ← exp_add]; ring_nf
    have l4 := add_one_le_exp (cumAt t b q - cumAt t b s)
    have l5 : 0 < surv t b q := exp_pos _
    rw [l3, one_div, inv_mul_eq_div, le_div_iff₀ hd]
    exact mul_le_mul_of_nonneg_left (by linarith) l5.le
  -- a range with an end
  have range : ∀ s q, l ≤ s → s < q → (q : WithTop ℝ) ≤ r → (l < s → s ≤ t) → ((q : WithTop ℝ) < r → t ≤ q) →
      ∃ C, ∀ b, 1 ≤ b → -C ≤ n * (log (between t b s q) - log (between t b l r)) := by
    intro s q h1 h2 h3 h4 h5
    obtain ⟨C1, hC1, k1⟩ := before s q h1 h2 h4
    have hs := hl.trans h1
    obtain ⟨C2, hC2, k2⟩ : ∃ C, 0 ≤ C ∧ ∀ b, 1 ≤ b → between t b l r ≤ surv t b l - surv t b q + C * (surv t b s - surv t b q) := by
      rcases h3.eq_or_lt with rfl | h3
      · exact ⟨0, le_rfl, fun b _ => by rw [zero_mul, add_zero]; exact le_rfl⟩
      · obtain ⟨C, hC, k⟩ := after s q hs h2 (h5 h3)
        refine ⟨C, hC, fun b hb => ?_⟩
        have k3 := k b hb
        have k4 : between t b l r ≤ surv t b l := by
          induction r with
          | top => exact le_rfl
          | coe r => show surv t b l - surv t b r ≤ _; linarith [show 0 < surv t b r from exp_pos _]
        linarith
    refine ⟨n * |log (C1 + 1 + C2)|, use (fun b => between t b s q) (fun b => between t b l r) (C1 + 1 + C2) (by positivity) fun b hb => ?_⟩
    have hb0 : 0 < b := by linarith
    refine ⟨between_pos ht hb0 hs (WithTop.coe_lt_coe.mpr h2),
      between_pos ht hb0 hl (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr (lt_of_le_of_lt h1 h2)) h3), ?_⟩
    have k3 := k1 b hb
    have k4 := k2 b hb
    show _ ≤ (C1 + 1 + C2) * (surv t b s - surv t b q)
    linarith
  cases seen with
  | failedAt x =>
    have hlx : l < x := h.1
    have hx : 0 < x := lt_of_le_of_lt hl hlx
    have hxt : x ≤ t := he.1
    -- the chance of the window is at most twice the hazard at `x`
    have key : ∀ b, 1 ≤ b → n * log b - n * (|log x| + |log 2| + 1) ≤ n * (log (dens t b x) - log (between t b l r)) := by
      intro b hb
      have hb0 : 0 < b := by linarith
      have u0 := cumAt_pos (b := b) ht hx
      have u1 := low b x hb hx.le hxt
      have w0 : 0 < between t b l r := between_pos ht hb0 hl (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hlx) h.2)
      have k1 : surv t b l ≤ 1 := by rw [sv, exp_le_one_iff]; linarith [cumAt_nonneg (b := b) ht hl]
      have k2 := add_one_le_exp (-cumAt t b x)
      have w1 : between t b l r ≤ 2 * cumAt t b x := by
        have hxr : (x : WithTop ℝ) ≤ r := h.2
        rcases hxr.eq_or_lt with hr | hr
        · rw [← hr]
          show surv t b l - surv t b x ≤ _
          rw [sv b x]; linarith
        · have hxt' : x = t := le_antisymm hxt (he.2 hr)
          have e1 : cumAt t b x = 1 := by rw [hxt', cumAt, div_self ht.ne', one_rpow]
          have : between t b l r ≤ surv t b l := by
            induction r with
            | top => exact le_rfl
            | coe r => show surv t b l - surv t b r ≤ _; linarith [show 0 < surv t b r from exp_pos _]
          rw [e1]; linarith
      have e1 : dens t b x = b * cumAt t b x / x * exp (-cumAt t b x) := by
        have hq : 0 < x / t := div_pos hx ht
        unfold dens cumAt
        rw [rpow_sub_one hq.ne']; field_simp
      have w2 := log_le_log w0 w1
      rw [log_mul two_ne_zero u0.ne'] at w2
      rw [e1, log_mul (by positivity) (exp_ne_zero _), log_exp, log_div (by positivity) hx.ne', log_mul hb0.ne' u0.ne', ← mul_sub]
      refine mul_le_mul_of_nonneg_left ?_ hn.le
      linarith [le_abs_self (log x), le_abs_self (log 2)]
    refine ⟨n * (|log x| + |log 2| + 1), fun b hb => ⟨?_, fun _ => key b hb⟩⟩
    have := key b hb
    have h2 := mul_nonneg hn.le (log_nonneg hb)
    exact le_trans (by linarith) this
  | running x =>
    have no : ∀ {P : Prop}, Row.exact ⟨.running x, l, r, n⟩ = 1 → P := fun hx => absurd hx zero_ne_one
    induction r with
    | top =>
      rcases (show l ≤ x from h.1).eq_or_lt with rfl | hlx
      · exact ⟨0, fun b _ => ⟨by show -0 ≤ n * (log (surv t b l) - log (surv t b l)); simp, no⟩⟩
      · refine ⟨n, fun b hb => ⟨?_, no⟩⟩
        show -n ≤ n * (log (surv t b x) - log (surv t b l))
        rw [sv, sv, log_exp, log_exp]
        have := low b x hb (hl.trans hlx.le) (he hlx)
        have := cumAt_nonneg (b := b) ht hl
        nlinarith
    | coe r =>
      obtain ⟨C, hC⟩ := range x r h.1 (WithTop.coe_lt_coe.mp h.2) le_rfl he fun h => absurd h (lt_irrefl _)
      exact ⟨C, fun b hb => ⟨hC b hb, no⟩⟩
  | failedBy x =>
    obtain ⟨C, hC⟩ := range l x le_rfl h.1 h.2 (fun h => absurd h (lt_irrefl _)) he
    exact ⟨C, fun b hb => ⟨hC b hb, fun hx => absurd hx zero_ne_one⟩⟩
  | failedBetween a c =>
    obtain ⟨C, hC⟩ := range a c h.1 h.2.1 h.2.2 he.1 he.2
    exact ⟨C, fun b hb => ⟨hC b hb, fun hx => absurd hx zero_ne_one⟩⟩

/-- **If a rule explains every row** and some failure has a known age, the likelihood has no limit, whatever the covariates and the windows: the first half
of Theorem 6 (a) of the page, with windows that end. -/
theorem none_if_rule_windows {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hx : ∃ r ∈ rows, r.row.exact = 1)
    (hr : RuleExplains rows) : ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a0, b0, g0, hbest⟩
  obtain ⟨c, kappa, hk⟩ := hr
  -- the sum of the bounds
  have key : ∃ C N, 0 ≤ N ∧ ((∃ r ∈ rows, r.row.exact = 1) → 0 < N) ∧ ∀ b, 1 ≤ b →
      N * log b - C ≤ (rows.map fun r => r.row.logLik (exp (c + kappa ⬝ᵥ r.z)) b).sum := by
    clear hbest hx
    induction rows with
    | nil => exact ⟨0, 0, le_rfl, by simp, fun b _ => by simp⟩
    | cons r rs ih =>
      obtain ⟨C, N, hN, hN', h1⟩ := ih (fun r hr => h r (List.mem_cons_of_mem _ hr)) fun r hr => hk r (List.mem_cons_of_mem _ hr)
      obtain ⟨C', h2⟩ := Row.explained_low (h r List.mem_cons_self) (exp_pos _) (hk r List.mem_cons_self)
      have hn := (h r List.mem_cons_self).1
      by_cases he : r.row.exact = 1
      · refine ⟨C + C', N + r.row.n, by positivity, fun _ => by positivity, fun b hb => ?_⟩
        have := (h2 b hb).2 he
        have := h1 b hb
        simp only [List.map_cons, List.sum_cons]; linarith
      · refine ⟨C + C', N, hN, ?_, fun b hb => ?_⟩
        · rintro ⟨r', hr', hx⟩
          rcases List.mem_cons.mp hr' with rfl | hr'
          · exact absurd hx he
          · exact hN' ⟨r', hr', hx⟩
        · have := (h2 b hb).1
          have := h1 b hb
          simp only [List.map_cons, List.sum_cons]; linarith
  obtain ⟨C, N, -, hN, hlow⟩ := key
  have hN := hN hx
  set V := phLogLik rows a0 b0 g0
  set b := exp (|(V + C + 1) / N|) with hbdef
  have hb1 : 1 ≤ b := one_le_exp (abs_nonneg _)
  have hb0 : 0 < b := by linarith
  have h1 := hlow b hb1
  have e : phLogLik rows (exp c) b (-(b • kappa)) = (rows.map fun r => r.row.logLik (exp (c + kappa ⬝ᵥ r.z)) b).sum := by
    unfold phLogLik
    refine congrArg List.sum (List.map_congr_left fun r _ => ?_)
    have : phScale (exp c) b (-(b • kappa)) r.z = exp (c + kappa ⬝ᵥ r.z) := by
      rw [phScale, neg_dotProduct, smul_dotProduct, smul_eq_mul, neg_neg, mul_div_cancel_left₀ _ hb0.ne', exp_add]
    rw [this]
  have h2 := hbest.2.2 (exp c) b (-(b • kappa)) (exp_pos _) hb0
  rw [e] at h2
  have h3 : N * log b = N * |(V + C + 1) / N| := by rw [hbdef, log_exp]
  have h4 := mul_le_mul_of_nonneg_left (le_abs_self ((V + C + 1) / N)) hN.le
  rw [mul_div_cancel₀ _ hN.ne'] at h4
  linarith

/-! ## Bounds at small and at great shapes -/

/-- For shapes up to 1 the bound of a row is one number. -/
lemma Row.most_small {row : Row} (h : row.Legal) {b : ℝ} (hb : 0 < b) (hb1 : b ≤ 1) : row.most b b ≤ row.most 1 1 := by
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  unfold Row.most
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rcases hkind with ⟨h1, -, h2⟩ | ⟨h1, -⟩
  · rw [h1, one_mul, one_mul, log_one]
    have hx : 0 < row.aliveAt := lt_of_le_of_lt hl h2
    have h3 := shareAfter_pos hl h2 one_pos
    have h4 := shareAfter_pos hl h2 hb
    -- the share grows no faster than the shape
    have h5 : b * shareAfter row.l 1 row.aliveAt ≤ shareAfter row.l b row.aliveAt := by
      show b * (1 - (row.l / row.aliveAt) ^ (1:ℝ)) ≤ 1 - (row.l / row.aliveAt) ^ b
      have k := rpow_one_add_le_one_add_mul_self (s := row.l / row.aliveAt - 1)
        (by linarith [div_nonneg hl hx.le]) hb.le hb1
      rw [rpow_one, show 1 + (row.l / row.aliveAt - 1) = row.l / row.aliveAt by ring] at *
      linarith
    have h6 := log_le_log (mul_pos hb h3) h5
    rw [log_mul hb.ne' h3.ne'] at h6
    linarith
  · rw [h1]; simp

/-- For shapes from `b0` to `b1` too. -/
lemma Row.most_mono {row : Row} (h : row.Legal) {b0 b b1 : ℝ} (hb0 : 0 < b0) (h0 : b0 ≤ b) (h1 : b ≤ b1) : row.most b0 b ≤ row.most b0 b1 := by
  have hn := h.1
  have he : 0 ≤ row.exact := by unfold Row.exact; split <;> norm_num
  have := log_le_log (hb0.trans_le h0) h1
  unfold Row.most
  refine mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (by linarith) he) hn.le

lemma Row.most_diag {row : Row} (h : row.Legal) {b0 b b1 : ℝ} (hb0 : 0 < b0) (h0 : b0 ≤ b) (h1 : b ≤ b1) : row.most b b ≤ row.most b0 b1 := by
  refine le_trans ?_ (Row.most_mono h hb0 h0 h1)
  obtain ⟨hn, hl, hls, hstop, hlr, hkind⟩ := Row.parts h
  unfold Row.most
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  rcases hkind with ⟨h2, -, h3⟩ | ⟨h2, -⟩
  · obtain ⟨s1, s2, -⟩ := shareAfter_spec (r := (row.aliveAt : WithTop ℝ)) hl (WithTop.coe_lt_coe.mpr h3) hb0 h0
    have := log_le_log s1 s2
    rw [h2]; linarith
  · rw [h2]; simp

/-- The unit was watched from the start, and failed at a known age or in a range that starts later. -/
def Row.FromStart (row : Row) : Prop := row.l = 0 ∧ ((∃ x, row.seen = .failedAt x) ∨ ∃ a c, row.seen = .failedBetween a c ∧ 0 < a)

/-- Such a unit is unlikely at a small shape, at whatever rate. -/
lemma Row.start_small {row : Row} (h : row.Legal) (hs : row.FromStart) : ∃ C, ∀ b lam, 0 < b → b ≤ 1 → 0 < lam →
    row.logLik (scaleAt b lam) b ≤ row.n * log b + C := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hl, hs⟩ := hs
  have hl : l = 0 := hl
  subst hl
  have hn : 0 < n := h.1
  rcases hs with ⟨x, hx⟩ | ⟨a, c, hx, ha⟩
  · have hx : seen = .failedAt x := hx
    subst hx
    refine ⟨n * -log x, fun b lam hb hb1 hlam => ?_⟩
    have h1 := Row.le_most h (scaleAt_pos (beta := b) hlam) hb le_rfl
    have h2 : shareAfter 0 b (x : WithTop ℝ) = 1 := by
      show 1 - (0 / x) ^ b = 1
      rw [zero_div, zero_rpow hb.ne', sub_zero]
    have h3 : Row.most ⟨.failedAt x, 0, r, n⟩ b b = n * log b + n * -log x := by
      show n * (1 * (log b - log (shareAfter 0 b x) - log x)) = _
      rw [h2, log_one]; ring
    rwa [h3] at h1
  · have hx : seen = .failedBetween a c := hx
    subst hx
    have hac : a < c := h.2.2.2.1
    have hcr : (c : WithTop ℝ) ≤ r := h.2.2.2.2
    have hc : 0 < c := ha.trans hac
    have hd : 0 < log c - log a := sub_pos.mpr (log_lt_log ha hac)
    refine ⟨n * log ((log c - log a) * (1 + c / a)), fun b lam hb hb1 hlam => ?_⟩
    have hA := scaleAt_pos (beta := b) hlam
    set al := scaleAt b lam
    have p1 : 0 < between al b a c := between_pos hA hb ha.le (WithTop.coe_lt_coe.mpr hac)
    have p2 : 0 < between al b 0 r := between_pos hA hb le_rfl (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hc) hcr)
    have u := cumAt_pos (b := b) hA hc
    set E := cumAt al b c with hE
    set rho := (a / c) ^ b with hrho
    have e1 : cumAt al b a = E * rho := cumAt_ratio hA ha.le hc
    have rho1 : a / c ≤ rho := by
      simpa using rpow_le_rpow_of_exponent_ge (div_pos ha hc) ((div_le_one hc).mpr hac.le) hb1
    have rho2 : 1 - rho ≤ b * (log c - log a) := by
      have k := add_one_le_exp (b * (log a - log c))
      have : rho = exp (b * (log a - log c)) := by
        rw [hrho, rpow_def_of_pos (div_pos ha hc), log_div ha.ne' hc.ne', mul_comm]
      rw [this]; linarith
    have hr0 : 0 < a / c := div_pos ha hc
    have rho3 : rho ≤ 1 := rpow_le_one hr0.le ((div_le_one hc).mpr hac.le) hb.le
    -- the window is as likely as a failure by `c`, at least
    have w : 1 - exp (-E) ≤ between al b 0 r := by
      have z : surv al b 0 = 1 := surv_zero hb
      have hc' : surv al b c = exp (-E) := rfl
      induction r with
      | top => show _ ≤ surv al b 0; rw [z]; linarith [exp_pos (-E)]
      | coe r =>
        have : surv al b r ≤ surv al b c := exp_le_exp.mpr (neg_le_neg (cumAt_le hA hb hc.le (WithTop.coe_le_coe.mp hcr)))
        show _ ≤ surv al b 0 - surv al b r
        rw [z]; linarith
    have wE : E ≤ (1 + E) * (1 - exp (-E)) := by
      have k := add_one_le_exp E
      have : exp E * exp (-E) = 1 := by rw [← exp_add]; simp
      nlinarith [exp_pos (-E)]
    -- the range
    have m1 : between al b a c ≤ E * (1 - rho) * exp (-(E * rho)) := by
      show surv al b a - surv al b c ≤ _
      rw [surv_cumAt, surv_cumAt, e1, ← hE]
      have k := add_one_le_exp (-(E * (1 - rho)))
      have e2 : exp (-E) = exp (-(E * rho)) * exp (-(E * (1 - rho))) := by rw [← exp_add]; ring_nf
      rw [e2]
      nlinarith [exp_pos (-(E * rho))]
    have m2 : (1 + E) * exp (-(E * rho)) ≤ 1 + c / a := by
      have k := add_one_le_exp (E * rho)
      have e2 : exp (E * rho) * exp (-(E * rho)) = 1 := by rw [← exp_add]; simp
      have e3 := exp_pos (-(E * rho))
      have k2 : E * (a / c) ≤ E * rho := mul_le_mul_of_nonneg_left rho1 u.le
      have k3 : E * exp (-(E * rho)) ≤ c / a := by
        rw [le_div_iff₀ ha]
        have : E * a = E * (a / c) * c := by field_simp
        have k4 : E * (a / c) * exp (-(E * rho)) ≤ 1 := by nlinarith
        nlinarith
      have k5 : exp (-(E * rho)) ≤ 1 := by rw [exp_le_one_iff]; nlinarith [rpow_pos_of_pos hr0 b]
      linarith
    have m3 : between al b a c ≤ b * ((log c - log a) * (1 + c / a)) * between al b 0 r := by
      have f1 := fail_pos u
      calc between al b a c ≤ E * (1 - rho) * exp (-(E * rho)) := m1
        _ ≤ (1 + E) * (1 - exp (-E)) * (1 - rho) * exp (-(E * rho)) := by
            have : 0 ≤ 1 - rho := by linarith
            gcongr
        _ = (1 + E) * exp (-(E * rho)) * ((1 - rho) * (1 - exp (-E))) := by ring
        _ ≤ (1 + c / a) * (b * (log c - log a) * between al b 0 r) := by
            have : 0 ≤ 1 - rho := by linarith
            gcongr
        _ = _ := by ring
    have hK : 0 < (log c - log a) * (1 + c / a) := by positivity
    have m4 := log_le_log p1 m3
    rw [log_mul (by positivity) p2.ne', log_mul hb.ne' hK.ne'] at m4
    show n * (log (between al b a c) - log (between al b 0 r)) ≤ _
    rw [← mul_add]
    exact mul_le_mul_of_nonneg_left (by linarith) hn.le

/-- A unit alive at `s` and one failed by `e`, in one group, with `e < s`: together they are unlikely at a great shape, at whatever rate. -/
lemma pair_great {r1 r2 : Row} (h1 : r1.Legal) (h2 : r2.Legal) (hs : r1.StartsInside) (he : r2.EndsInside) {e : ℝ} (hstop : r2.stop = e)
    (hlt : e < r1.aliveAt) : ∃ B δ C, 1 ≤ B ∧ 0 < δ ∧ ∀ b lam, B ≤ b → 0 < lam →
      (r1.logLik (scaleAt b lam) b ≤ r1.most 1 b + (C - δ * b)) ∨ (r2.logLik (scaleAt b lam) b ≤ r2.most 1 b + (C - δ * b)) := by
  obtain ⟨hn1, hl1, hls1, -⟩ := Row.parts h1
  obtain ⟨hn2, hl2, hls2, hstop2, -⟩ := Row.parts h2
  have hle : r1.l < r1.aliveAt := by
    obtain ⟨seen, l, r, n⟩ := r1
    cases seen with
    | failedAt x => exact hs
    | running x => exact hs
    | failedBy x => exact absurd hs id
    | failedBetween a c => exact hs
  have hstart : r1.start = r1.aliveAt := by obtain ⟨seen, l, r, n⟩ := r1; cases seen <;> rfl
  have her : (e : WithTop ℝ) < r2.r ∧ 0 < e := by
    obtain ⟨seen, l, r, n⟩ := r2
    cases seen with
    | failedAt x =>
      have hx : x = e := WithTop.coe_eq_coe.mp hstop
      exact ⟨hx ▸ he, hx ▸ lt_of_le_of_lt hl2 h2.2.2.1⟩
    | running x => exact absurd he id
    | failedBy x =>
      have hx : x = e := WithTop.coe_eq_coe.mp hstop
      exact ⟨hx ▸ he, hx ▸ lt_of_le_of_lt hl2 h2.2.2.1⟩
    | failedBetween a c =>
      have hx : c = e := WithTop.coe_eq_coe.mp hstop
      exact ⟨hx ▸ he, hx ▸ lt_of_le_of_lt (hl2.trans h2.2.2.1) h2.2.2.2.1⟩
  obtain ⟨her, he0⟩ := her
  set s := r1.aliveAt with hsdef
  have hs0 : 0 < s := he0.trans hlt
  set G := (log s - log e) / 2 with hG
  have hG0 : 0 < G := by rw [hG]; linarith [log_lt_log he0 hlt]
  obtain ⟨g, hg0, hgG, hgr⟩ : ∃ g, 0 < g ∧ g ≤ G / 2 ∧ ∀ r : ℝ, r2.r = r → g ≤ log r - log e := by
    generalize r2.r = r at *
    induction r with
    | top => exact ⟨G / 2, by linarith, le_rfl, fun r hr => absurd hr.symm (WithTop.coe_ne_top)⟩
    | coe r =>
      have hr : e < r := WithTop.coe_lt_coe.mp her
      refine ⟨min (G / 2) (log r - log e), lt_min (by linarith) (sub_pos.mpr (log_lt_log he0 hr)), min_le_left _ _, fun r' hr' => ?_⟩
      rw [← WithTop.coe_eq_coe.mp hr']; exact min_le_right _ _
  set κ := shareAfter r1.l 1 s with hκ
  have hκ0 : 0 < κ := shareAfter_pos hl1 hle one_pos
  set A2 := r2.n * (log (8 / 5) - log (shareAfter r2.l 1 r2.r)) with hA2
  have hδ : 0 < min (r2.n * g) (r1.n * κ * (3 / 4) * G) := lt_min (by positivity) (by positivity)
  refine ⟨max 1 (2 / (κ * (3 / 2) * G)), min (r2.n * g) (r1.n * κ * (3 / 4) * G), max A2 (r1.n / 2), le_max_left _ _, hδ,
    fun b lam hBb hlam => ?_⟩
  have hb1 : 1 ≤ b := (le_max_left _ _).trans hBb
  have hb : 0 < b := by linarith
  have ha := scaleAt_pos (beta := b) hlam
  set al := scaleAt b lam
  rcases le_total (cumAt al b e) (exp (-(b * G / 2))) with hsmall | hlarge
  · right
    have h3 := Row.early_most h2 ha one_pos hb1 he0 hstop her hgr (hsmall.trans (exp_le_exp.mpr (by nlinarith)))
    refine h3.trans ?_
    have k1 := mul_le_mul_of_nonneg_right (min_le_left (r2.n * g) (r1.n * κ * (3 / 4) * G)) hb.le
    have k2 := le_max_left A2 (r1.n / 2)
    have k3 : r2.n * (log (8 / 5) - b * g - log (shareAfter r2.l 1 r2.r)) = A2 - r2.n * g * b := by rw [hA2]; ring
    linarith
  · left
    set zeta := κ * exp (3 / 2 * b * G) with hz
    have hz1 : κ * (3 / 2) * G * b ≤ zeta := by
      have := add_one_le_exp (3 / 2 * b * G)
      have := mul_le_mul_of_nonneg_left (show 3 / 2 * b * G ≤ exp (3 / 2 * b * G) by linarith) hκ0.le
      rw [hz]; linarith
    have hz2 : 2 ≤ zeta := by
      have k := (le_max_right 1 (2 / (κ * (3 / 2) * G))).trans hBb
      rw [div_le_iff₀ (by positivity)] at k
      linarith
    have hP : exp (3 / 2 * b * G) ≤ cumAt al b s := by
      have e1 : cumAt al b e = cumAt al b s * exp (-(2 * b * G)) := by
        rw [cumAt_ratio ha he0.le hs0, rpow_def_of_pos (div_pos he0 hs0), log_div he0.ne' hs0.ne', hG]; ring_nf
      have k := mul_le_mul_of_nonneg_right hlarge (exp_pos (2 * b * G)).le
      have e2 : exp (-(2 * b * G)) * exp (2 * b * G) = 1 := by rw [← exp_add]; simp
      have e3 : exp (-(b * G / 2)) * exp (2 * b * G) = exp (3 / 2 * b * G) := by rw [← exp_add]; ring_nf
      rwa [e1, mul_assoc (cumAt al b s), e2, e3, mul_one] at k
    have h3 := Row.late_most h1 ha one_pos hb1 hstart hle hz2 (by
      rw [cumAt_after ha hl1 hs0]
      obtain ⟨s1, s2, -⟩ := shareAfter_spec (r := (s : WithTop ℝ)) hl1 (WithTop.coe_lt_coe.mpr hle) one_pos hb1
      exact mul_le_mul s2 hP (exp_pos _).le (s1.trans_le s2).le)
    refine h3.trans ?_
    have h4 := half_exp (log zeta)
    rw [exp_log (by linarith)] at h4
    have k1 := mul_le_mul_of_nonneg_right (min_le_right (r2.n * g) (r1.n * κ * (3 / 4) * G)) hb.le
    have k2 := le_max_right A2 (r1.n / 2)
    have k3 := mul_le_mul_of_nonneg_left (show κ * (3 / 4) * G * b - 1 / 2 ≤ zeta - log zeta - 46 / 100 by linarith) hn1.le
    linarith

/-- No rule explains every row: then in some group a unit was alive at an age at which another had failed. -/
lemma pair_of_no_rule {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows)
    (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) (hr : ¬RuleExplains rows) :
    ∃ r1 ∈ rows, ∃ r2 ∈ rows, r1.z = r2.z ∧ r1.row.StartsInside ∧ r2.row.EndsInside ∧ ∃ e : ℝ, r2.row.stop = e ∧ e < r1.row.aliveAt := by
  classical
  by_contra hcon
  push Not at hcon
  apply hr
  -- the latest age at which a unit of the group was alive
  have pick : ∀ l : List (PHRow p), (∀ r ∈ l, r ∈ rows) → ∀ z, (∃ r ∈ l, r.z = z ∧ r.row.StartsInside) →
      ∃ r1 ∈ l, r1.z = z ∧ r1.row.StartsInside ∧ ∀ r ∈ l, r.z = z → r.row.StartsInside → r.row.aliveAt ≤ r1.row.aliveAt := by
    intro l hl z hex
    induction l with
    | nil => obtain ⟨r, hr, -⟩ := hex; exact absurd hr List.not_mem_nil
    | cons r l ih =>
      by_cases hex' : ∃ r ∈ l, r.z = z ∧ r.row.StartsInside
      · obtain ⟨r1, m1, m2, m3, m4⟩ := ih (fun r hr => hl r (List.mem_cons_of_mem _ hr)) hex'
        by_cases hc : r.z = z ∧ r.row.StartsInside ∧ r1.row.aliveAt < r.row.aliveAt
        · refine ⟨r, List.mem_cons_self, hc.1, hc.2.1, fun r' hr' e1 e2 => ?_⟩
          rcases List.mem_cons.mp hr' with rfl | hr'
          · exact le_rfl
          · exact (m4 r' hr' e1 e2).trans hc.2.2.le
        · refine ⟨r1, List.mem_cons_of_mem _ m1, m2, m3, fun r' hr' e1 e2 => ?_⟩
          rcases List.mem_cons.mp hr' with rfl | hr'
          · by_contra hlt
            exact hc ⟨e1, e2, not_le.mp hlt⟩
          · exact m4 r' hr' e1 e2
      · obtain ⟨r1, m1, m2, m3⟩ := hex
        rcases List.mem_cons.mp m1 with rfl | m1
        · refine ⟨r1, List.mem_cons_self, m2, m3, fun r' hr' e1 e2 => ?_⟩
          rcases List.mem_cons.mp hr' with rfl | hr'
          · exact le_rfl
          · exact absurd ⟨r', hr', e1, e2⟩ hex'
        · exact absurd ⟨r1, m1, m2, m3⟩ hex'
  have best : ∀ z, ∃ t : ℝ, 0 < t ∧ ((∃ r ∈ rows, r.z = z) → ∃ r1 ∈ rows, r1.z = z ∧ r1.row.StartsInside ∧ t = r1.row.aliveAt ∧
      ∀ r ∈ rows, r.z = z → r.row.StartsInside → r.row.aliveAt ≤ t) := by
    intro z
    by_cases hz : ∃ r ∈ rows, r.z = z
    · obtain ⟨r, hr, hz'⟩ := hz
      obtain ⟨r', hr', e1, e2⟩ := hA r hr
      obtain ⟨r1, m1, m2, m3, m4⟩ := pick rows (fun _ h => h) z ⟨r', hr', e1.trans hz', e2⟩
      have hpos : 0 < r1.row.aliveAt := by
        obtain ⟨⟨seen, l, r, n⟩, z⟩ := r1
        have hl := (h _ m1).2.1
        cases seen with
        | failedAt x => exact lt_of_le_of_lt hl m3
        | running x => exact lt_of_le_of_lt hl m3
        | failedBy x => exact absurd m3 id
        | failedBetween a c => exact lt_of_le_of_lt hl m3
      exact ⟨_, hpos, fun _ => ⟨r1, m1, m2, m3, rfl, m4⟩⟩
    · exact ⟨1, one_pos, fun h => absurd h hz⟩
  choose t ht0 ht using best
  obtain ⟨c, kappa, hk⟩ := hN fun z => log (t z)
  refine ⟨c, kappa, fun r hr => ?_⟩
  rw [hk r hr, exp_log (ht0 _)]
  obtain ⟨r1, m1, m2, m3, e, m4⟩ := ht r.z ⟨r, hr, rfl⟩
  have h1 : r.row.StartsInside → r.row.aliveAt ≤ t r.z := fun hs => m4 r hr rfl hs
  have h2 : ∀ q : ℝ, r.row.EndsInside → r.row.stop = q → t r.z ≤ q := fun q he hq => by
    rw [e]; exact hcon r1 m1 r hr m2 m3 he q hq
  generalize t r.z = T at *
  obtain ⟨⟨seen, l, r', n⟩, z⟩ := r
  cases seen with
  | failedAt x => exact ⟨h1 (h _ hr).2.2.1, fun hx => h2 x hx rfl⟩
  | running x => exact h1
  | failedBy x => exact fun hx => h2 x hx rfl
  | failedBetween a c => exact ⟨h1, fun hx => h2 c hx rfl⟩

/-! ## The highest log-likelihood of a shape has a highest value -/

lemma list_one {α : Type*} {l : List α} {F G : α → ℝ} (h : ∀ x ∈ l, F x ≤ G x) {a : α} (ha : a ∈ l) {A : ℝ} (hA : F a ≤ G a + A) :
    (l.map F).sum ≤ (l.map G).sum + A := by
  induction l with
  | nil => exact absurd ha List.not_mem_nil
  | cons x l ih =>
    simp only [List.map_cons, List.sum_cons]
    rcases List.mem_cons.mp ha with rfl | ha
    · linarith [List.sum_le_sum fun y hy => h y (List.mem_cons_of_mem _ hy)]
    · linarith [ih (fun y hy => h y (List.mem_cons_of_mem _ hy)) ha, h x List.mem_cons_self]

/-- What holds for each row from some number on holds for all from some number on. -/
lemma list_common {α : Type*} {l : List α} {P : α → ℝ → Prop} (h : ∀ x ∈ l, ∃ R, ∀ R', R ≤ R' → P x R') :
    ∃ R, ∀ x ∈ l, ∀ R', R ≤ R' → P x R' := by
  induction l with
  | nil => exact ⟨0, fun x hx => absurd hx List.not_mem_nil⟩
  | cons x l ih =>
    obtain ⟨R1, h1⟩ := h x List.mem_cons_self
    obtain ⟨R2, h2⟩ := ih fun y hy => h y (List.mem_cons_of_mem _ hy)
    refine ⟨max R1 R2, fun y hy R' hR => ?_⟩
    rcases List.mem_cons.mp hy with rfl | hy
    · exact h1 R' ((le_max_left _ _).trans hR)
    · exact h2 y hy R' ((le_max_right _ _).trans hR)

section Highest

variable {rows : List (PHRow p)}

lemma most_line (h : ∀ r ∈ rows, r.row.Legal) :
    ∃ N C, 0 ≤ N ∧ ∀ b, (rows.map fun r => r.row.most 1 b).sum = N * log b + C := by
  induction rows with
  | nil => exact ⟨0, 0, le_rfl, fun b => by simp⟩
  | cons r l ih =>
    obtain ⟨N, C, hN, h1⟩ := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    have hn := (h r List.mem_cons_self).1
    have he : 0 ≤ r.row.exact := by unfold Row.exact; split <;> norm_num
    refine ⟨N + r.row.n * r.row.exact, C + r.row.most 1 1, by positivity, fun b => ?_⟩
    simp only [List.map_cons, List.sum_cons, h1 b]
    unfold Row.most
    rw [log_one]; ring

/-- The shapes at which the log-likelihood can be as high as `K` are neither small nor great. -/
lemma shapes_held (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows)
    (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) (hs : ∃ r ∈ rows, r.row.FromStart) (hr : ¬RuleExplains rows) (K : ℝ) :
    ∃ b0 b1, 0 < b0 ∧ b0 ≤ 1 ∧ 1 ≤ b1 ∧ ∀ b theta, 0 < b → (∀ z, 0 < theta z) → K ≤ rowsLik rows b theta → b0 ≤ b ∧ b ≤ b1 := by
  obtain ⟨r0, hr0, hs⟩ := hs
  obtain ⟨C, hC⟩ := Row.start_small (h r0 hr0) hs
  have hn := (h r0 hr0).1
  obtain ⟨r1, m1, r2, m2, hz, a1, a2, e, a3, a4⟩ := pair_of_no_rule h hN hA hr
  obtain ⟨B, δ, C2, hB, hδ, hpair⟩ := pair_great (h r1 m1) (h r2 m2) a1 a2 a3 a4
  obtain ⟨N, C0, hN0, hline⟩ := most_line h
  obtain ⟨C3, -, hlog⟩ := log_le_line hN0 (half_pos hδ)
  set M := (rows.map fun r => r.row.most 1 1).sum
  refine ⟨min 1 (exp ((K - M - C + r0.row.most 1 1) / r0.row.n)), max B (2 * (C0 + C2 + C3 - K) / δ), lt_min one_pos (exp_pos _),
    min_le_left _ _, hB.trans (le_max_left _ _), fun b theta hb ht hK => ⟨?_, ?_⟩⟩
  · by_contra hcon
    rw [not_le, lt_min_iff] at hcon
    obtain ⟨hb1, hb2⟩ := hcon
    have h1 := list_one (l := rows) (F := fun r => r.row.logLik (scaleAt b (theta r.z)) b) (G := fun r => r.row.most 1 1)
      (fun r hr => (Row.le_most (h r hr) (scaleAt_pos (ht _)) hb le_rfl).trans (Row.most_small (h r hr) hb hb1.le)) hr0
      (A := r0.row.n * log b + C - r0.row.most 1 1) (by linarith [hC b _ hb hb1.le (ht r0.z)])
    have h2 := log_lt_log hb hb2
    rw [log_exp, lt_div_iff₀ hn] at h2
    change rowsLik rows b theta ≤ _ at h1
    linarith
  · by_contra hcon
    rw [not_le, max_lt_iff] at hcon
    obtain ⟨hb1, hb2⟩ := hcon
    have hb3 : 1 ≤ b := hB.trans hb1.le
    have base : ∀ r ∈ rows, r.row.logLik (scaleAt b (theta r.z)) b ≤ r.row.most 1 b := fun r hr =>
      Row.le_most (h r hr) (scaleAt_pos (ht _)) one_pos hb3
    have h1 : rowsLik rows b theta ≤ (rows.map fun r => r.row.most 1 b).sum + (C2 - δ * b) := by
      rcases hpair b (theta r1.z) hb1.le (ht _) with h3 | h3
      · exact list_one base m1 h3
      · rw [hz] at h3; exact list_one base m2 h3
    rw [hline b] at h1
    rw [div_lt_iff₀ hδ] at hb2
    have := hlog b (by linarith)
    linarith

lemma Row.smooth_bounded {row : Row} (h : row.Legal) {b0 b1 R : ℝ} (hb0 : 0 < b0) (hb1 : b0 ≤ b1) (hR : 0 ≤ R) :
    ∃ S, ∀ b lam, b0 ≤ b → b ≤ b1 → 0 ≤ lam → lam ≤ R → row.smooth b lam ≤ S := by
  have hsub : Icc b0 b1 ×ˢ Icc 0 R ⊆ Ioi (0:ℝ) ×ˢ Ici (0:ℝ) := fun q hq => ⟨hb0.trans_le hq.1.1, hq.2.1⟩
  have hne : (Icc b0 b1 ×ˢ Icc 0 R).Nonempty := ⟨(b0, 0), ⟨⟨le_rfl, hb1⟩, ⟨le_rfl, hR⟩⟩⟩
  obtain ⟨q, -, hmax⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn hne ((Row.continuousOn_smooth h).mono hsub)
  exact ⟨row.smooth q.1 q.2, fun b lam h1 h2 h3 h4 => isMaxOn_iff.mp hmax (b, lam) ⟨⟨h1, h2⟩, ⟨h3, h4⟩⟩⟩

/-- A bound of the second parts of all rows. -/
lemma smooth_bounded (h : ∀ r ∈ rows, r.row.Legal) {b0 b1 R : ℝ} (hb0 : 0 < b0) (hb1 : b0 ≤ b1) (hR : 0 ≤ R) :
    ∃ S : PHRow p → ℝ, ∀ r ∈ rows, ∀ b lam, b0 ≤ b → b ≤ b1 → 0 ≤ lam → lam ≤ R → r.row.smooth b lam ≤ S r := by
  have each : ∀ r : PHRow p, ∃ S, r ∈ rows → ∀ b lam, b0 ≤ b → b ≤ b1 → 0 ≤ lam → lam ≤ R → r.row.smooth b lam ≤ S := by
    intro r
    by_cases hr : r ∈ rows
    · obtain ⟨S, hS⟩ := Row.smooth_bounded (h r hr) hb0 hb1 hR
      exact ⟨S, fun _ => hS⟩
    · exact ⟨0, fun h => absurd h hr⟩
  choose S hS using each
  exact ⟨S, hS⟩

/-- And the rates of the groups are not great, nor small where a unit failed in a window without an end. -/
lemma rates_held (h : ∀ r ∈ rows, r.row.Legal) (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) {b0 b1 : ℝ} (hb0 : 0 < b0)
    (hb1 : b0 ≤ b1) (K : ℝ) : ∃ eps R, 0 < eps ∧ eps ≤ 1 ∧ 1 ≤ R ∧ ∀ b theta, b0 ≤ b → b ≤ b1 → (∀ z, 0 < theta z) → K ≤ rowsLik rows b theta →
      ∀ r ∈ rows, theta r.z ≤ R ∧ ((∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen) → eps ≤ theta r.z) := by
  set M := (rows.map fun r => r.row.most b0 b1).sum with hM
  have base : ∀ (b : ℝ) (theta : (Fin p → ℝ) → ℝ), b0 ≤ b → b ≤ b1 → (∀ z, 0 < theta z) → ∀ r ∈ rows,
      r.row.logLik (scaleAt b (theta r.z)) b ≤ r.row.most b0 b1 := fun b theta h1 h2 ht r hr =>
    (Row.le_most (h r hr) (scaleAt_pos (ht _)) hb0 h1).trans (Row.most_mono (h r hr) hb0 h1 h2)
  -- from above
  obtain ⟨R1, hR1⟩ := list_common (l := rows) (P := fun r R => ∀ (b : ℝ) (theta : (Fin p → ℝ) → ℝ), b0 ≤ b → b ≤ b1 → (∀ z, 0 < theta z) → K ≤ rowsLik rows b theta →
      theta r.z ≤ R) (by
    intro r hr
    obtain ⟨r', hr', hz, hal⟩ := hA r hr
    have hL := h r' hr'
    have hn := hL.1
    have hs0 : 0 ≤ r'.row.aliveAt := (Row.parts hL).2.1.trans (Row.parts hL).2.2.1
    have hc : ContinuousOn (fun b : ℝ => r'.row.aliveAt ^ b - r'.row.l ^ b) (Icc b0 b1) := fun b hb =>
      ((hasDeriv_power hs0 (hb0.trans_le hb.1)).sub (hasDeriv_power (Row.parts hL).2.1 (hb0.trans_le hb.1))).continuousAt.continuousWithinAt
    obtain ⟨bm, hbm, hmin⟩ := isCompact_Icc.exists_isMinOn (nonempty_Icc.mpr hb1) hc
    have hg := alive_gap hL hal (hb0.trans_le hbm.1)
    set c := r'.row.aliveAt ^ bm - r'.row.l ^ bm
    refine ⟨(2 + 2 * (|M - K| + 1) / r'.row.n) / c, fun R hR b theta h1 h2 ht hK => ?_⟩
    refine le_trans ?_ hR
    by_contra hcon
    rw [not_le, div_lt_iff₀ hg] at hcon
    have hb := hb0.trans_le h1
    have hle : c ≤ r'.row.aliveAt ^ b - r'.row.l ^ b := hmin ⟨h1, h2⟩
    rw [← hz] at hcon
    have k0 : 0 ≤ 2 * (|M - K| + 1) / r'.row.n := by positivity
    have k1 := mul_le_mul_of_nonneg_right hle (ht r'.z).le
    have k2 : 2 + 2 * (|M - K| + 1) / r'.row.n ≤ (r'.row.aliveAt ^ b - r'.row.l ^ b) * theta r'.z := by linarith
    have k3 := alive_bound hL hal hb (ht r'.z) (by linarith)
    have k4 := Row.most_diag hL hb0 h1 h2
    have k5 := list_one (l := rows) (F := fun r => r.row.logLik (scaleAt b (theta r.z)) b) (G := fun r => r.row.most b0 b1)
      (base b theta h1 h2 ht) hr' (A := -(r'.row.n * ((r'.row.aliveAt ^ b - r'.row.l ^ b) * theta r'.z / 2 - 1 / 2))) (by linarith)
    have k6 := mul_le_mul_of_nonneg_left k2 hn.le
    have k7 : r'.row.n * (2 * (|M - K| + 1) / r'.row.n) = 2 * (|M - K| + 1) := by field_simp
    have k8 := le_abs_self (M - K)
    change rowsLik rows b theta ≤ _ at k5
    linarith)
  set R := max R1 1 with hR
  have hR0 : 0 < R := lt_of_lt_of_le one_pos (le_max_right _ _)
  have hlogR : 0 ≤ log R := log_nonneg (le_max_right _ _)
  obtain ⟨S, hS⟩ := smooth_bounded h hb0 hb1 hR0.le
  set M2 := (rows.map fun r => r.row.freeWeight * log R + S r).sum with hM2
  obtain ⟨Q, hQ⟩ := list_common (l := rows) (P := fun r Q => ∀ (b : ℝ) (theta : (Fin p → ℝ) → ℝ), b0 ≤ b → b ≤ b1 → (∀ z, 0 < theta z) → K ≤ rowsLik rows b theta →
      (∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen) → -Q ≤ log (theta r.z)) (by
    intro r hr
    by_cases ho : ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen
    · obtain ⟨r', hr', hz, ho⟩ := ho
      have hn := (h r' hr').1
      have hw := (Row.freeWeight_pos (h r' hr')).1 ho
      refine ⟨|M2 - K| / r'.row.n, fun Q hQ b theta h1 h2 ht hK _ => ?_⟩
      have hb := hb0.trans_le h1
      have le : ∀ r ∈ rows, theta r.z ≤ R := fun r hr => (hR1 r hr R1 le_rfl b theta h1 h2 ht hK).trans (le_max_left _ _)
      have k1 := list_one (l := rows) (F := fun r => r.row.logLik (scaleAt b (theta r.z)) b)
        (G := fun r => r.row.freeWeight * log R + S r) (fun r hr => by
          rw [Row.split (h r hr) hb (ht _)]
          have := mul_le_mul_of_nonneg_left (log_le_log (ht r.z) (le r hr)) (Row.freeWeight_nonneg (h r hr))
          have := hS r hr b (theta r.z) h1 h2 (ht _).le (le r hr)
          linarith) hr' (A := r'.row.n * (log (theta r'.z) - log R)) (by
          rw [Row.split (h r' hr') hb (ht _), hw]
          have := hS r' hr' b (theta r'.z) h1 h2 (ht _).le (le r' hr')
          linarith)
      change rowsLik rows b theta ≤ _ at k1
      rw [hz] at k1
      have k2 := le_abs_self (M2 - K)
      have k3 := mul_le_mul_of_nonneg_left hQ hn.le
      rw [mul_div_cancel₀ _ hn.ne'] at k3
      have k4 : 0 ≤ r'.row.n * log R := mul_nonneg hn.le hlogR
      by_contra hcon
      have k5 := mul_lt_mul_of_pos_left (not_le.mp hcon) hn
      linarith
    · exact ⟨0, fun _ _ _ _ _ _ _ _ h => absurd h ho⟩)
  refine ⟨min 1 (exp (-Q)), R, lt_min one_pos (exp_pos _), min_le_left _ _, le_max_right _ _, fun b theta h1 h2 ht hK r hr =>
    ⟨(hR1 r hr R1 le_rfl b theta h1 h2 ht hK).trans (le_max_left _ _), fun ho => ?_⟩⟩
  have k := hQ r hr Q le_rfl b theta h1 h2 ht hK ho
  refine (min_le_right _ _).trans ?_
  rw [← exp_log (ht r.z)]; exact exp_le_exp.mpr k

/-- Some shape and a number `P`: nothing is above `P`, and at that shape the log-likelihood comes as close to `P` as one likes. -/
lemma highest_shape (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows)
    (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) (hs : ∃ r ∈ rows, r.row.FromStart) (hr : ¬RuleExplains rows) :
    ∃ b P, 0 < b ∧ (∀ b' theta, 0 < b' → (∀ z, 0 < theta z) → rowsLik rows b' theta ≤ P) ∧
      ∀ eta, 0 < eta → ∃ theta, (∀ z, 0 < theta z) ∧ P - eta < rowsLik rows b theta := by
  classical
  set K := rowsLik rows 1 fun _ => 1 with hK
  obtain ⟨b0, b1, hb0, hb01, hb11, shapes⟩ := shapes_held h hN hA hs hr K
  obtain ⟨eps, R, he, he1, hR1, rates⟩ := rates_held h hA hb0 (hb01.trans hb11) K
  set Open : (Fin p → ℝ) → Prop := fun z => ∃ r' ∈ rows, r'.z = z ∧ r'.row.EndsOpen with hOpen
  set low : (Fin p → ℝ) → ℝ := fun z => if Open z then eps else 0 with hlow
  have low0 : ∀ z, 0 ≤ low z := fun z => by simp only [hlow]; split_ifs; exacts [he.le, le_rfl]
  have low1 : ∀ z, low z ≤ 1 := fun z => by simp only [hlow]; split_ifs; exacts [he1, zero_le_one]
  set I : Set (ℝ × ((Fin p → ℝ) → ℝ)) := Icc b0 b1 ×ˢ Set.pi univ fun z => Icc (low z) R with hI
  have cI : IsCompact I := isCompact_Icc.prod (isCompact_univ_pi fun _ => isCompact_Icc)
  set E : ℝ × ((Fin p → ℝ) → ℝ) → ℝ := fun q => (rows.map fun r => r.row.freeWeight * log (q.2 r.z) + r.row.smooth q.1 (q.2 r.z)).sum with hE
  have eE : ∀ b theta, 0 < b → (∀ z, 0 < theta z) → rowsLik rows b theta = E (b, theta) := fun b theta hb ht =>
    congrArg List.sum (List.map_congr_left fun r hr => Row.split (h r hr) hb (ht _))
  have free0 : ∀ r ∈ rows, ¬Open r.z → r.row.freeWeight = 0 := fun r hr ho =>
    (Row.freeWeight_pos (h r hr)).2 fun hro => ho ⟨r, hr, rfl, hro⟩
  have coord : ∀ z : Fin p → ℝ, Continuous fun q : ℝ × ((Fin p → ℝ) → ℝ) => q.2 z := fun z =>
    (continuous_apply z).comp continuous_snd
  have cE : ContinuousOn E I := by
    have each : ∀ r ∈ rows, ContinuousOn (fun q : ℝ × ((Fin p → ℝ) → ℝ) =>
        r.row.freeWeight * log (q.2 r.z) + r.row.smooth q.1 (q.2 r.z)) I := by
      intro r hr
      refine ContinuousOn.add (f := fun q : ℝ × ((Fin p → ℝ) → ℝ) => r.row.freeWeight * log (q.2 r.z))
        (g := fun q : ℝ × ((Fin p → ℝ) → ℝ) => r.row.smooth q.1 (q.2 r.z)) ?_ ?_
      · by_cases ho : Open r.z
        · refine continuousOn_const.mul ((coord r.z).continuousOn.log fun q hq => ?_)
          have k := (hq.2 r.z (mem_univ _)).1
          simp only [hlow, ite_eq_left ho] at k
          exact (he.trans_le k).ne'
        · rw [free0 r hr ho]; simp only [zero_mul]; exact continuousOn_const
      · refine ContinuousOn.comp (g := fun q : ℝ × ℝ => r.row.smooth q.1 q.2) (f := fun q : ℝ × ((Fin p → ℝ) → ℝ) => (q.1, q.2 r.z))
          (Row.continuousOn_smooth (h r hr)) (continuous_fst.prodMk (coord r.z)).continuousOn fun q hq => ?_
        exact ⟨hb0.trans_le hq.1.1, (low0 _).trans (hq.2 r.z (mem_univ _)).1⟩
    clear_value I
    have gen : ∀ l : List (PHRow p), (∀ r ∈ l, r ∈ rows) → ContinuousOn (fun q : ℝ × ((Fin p → ℝ) → ℝ) =>
        (l.map fun r => r.row.freeWeight * log (q.2 r.z) + r.row.smooth q.1 (q.2 r.z)).sum) I := by
      intro l hl
      induction l with
      | nil => simpa using continuousOn_const
      | cons r l ih =>
        simp only [List.map_cons, List.sum_cons]
        exact (each r (hl r List.mem_cons_self)).add (ih fun r hr => hl r (List.mem_cons_of_mem _ hr))
    exact gen rows fun _ h => h
  have base : ((1:ℝ), fun _ : Fin p → ℝ => (1:ℝ)) ∈ I := ⟨⟨hb01, hb11⟩, fun z _ => ⟨low1 z, hR1⟩⟩
  obtain ⟨⟨b, th⟩, hq, hmax⟩ := cI.exists_isMaxOn ⟨_, base⟩ cE
  have hb : 0 < b := hb0.trans_le hq.1.1
  have hKP : K ≤ E (b, th) := by
    rw [hK, eE 1 _ one_pos fun _ => one_pos]; exact hmax base
  refine ⟨b, E (b, th), hb, fun b' theta hb' ht => ?_, fun eta heta => ?_⟩
  · by_cases hlt : K ≤ rowsLik rows b' theta
    · obtain ⟨k1, k2⟩ := shapes b' theta hb' ht hlt
      have k3 := rates b' theta k1 k2 ht hlt
      -- the rates that no row has do not matter
      set th' : (Fin p → ℝ) → ℝ := fun z => if ∃ r ∈ rows, r.z = z then theta z else 1 with hth'
      have k4 : E (b', theta) = E (b', th') := by
        simp only [hE]
        refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
        have : th' r.z = theta r.z := by simp only [hth']; exact ite_eq_left ⟨r, hr, rfl⟩
        rw [this]
      rw [eE b' theta hb' ht, k4]
      refine hmax ⟨⟨k1, k2⟩, fun z _ => ?_⟩
      show low z ≤ th' z ∧ th' z ≤ R
      by_cases hz : ∃ r ∈ rows, r.z = z
      · have e1 : th' z = theta z := by simp only [hth']; exact ite_eq_left hz
        obtain ⟨r, hr, rfl⟩ := hz
        rw [e1]
        refine ⟨?_, (k3 r hr).1⟩
        simp only [hlow]; split_ifs with ho
        · exact (k3 r hr).2 ho
        · exact (ht _).le
      · have e1 : th' z = 1 := by simp only [hth']; exact ite_eq_right hz
        rw [e1]; exact ⟨low1 z, hR1⟩
    · exact (not_le.mp hlt).le.trans hKP
  · -- at the best point some rates can be 0: a little above it the log-likelihood is close
    have thpos : ∀ z, Open z → 0 < th z := fun z ho => by
      have k := (hq.2 z (mem_univ _)).1
      simp only [hlow, ite_eq_left ho] at k
      exact he.trans_le k
    have th0 : ∀ z, 0 ≤ th z := fun z => (low0 z).trans (hq.2 z (mem_univ _)).1
    set up : ℝ → (Fin p → ℝ) → ℝ := fun d z => if 0 < th z then th z else d with hup
    have cts : ContinuousOn (fun d => E (b, up d)) (Ici 0) := by
      have each : ∀ r ∈ rows, ContinuousOn (fun d => r.row.freeWeight * log (up d r.z) + r.row.smooth b (up d r.z)) (Ici 0) := by
        intro r hr
        by_cases hz : 0 < th r.z
        · have : ∀ d, up d r.z = th r.z := fun d => by simp only [hup]; exact ite_eq_left hz
          simp only [this]; exact continuousOn_const
        · have e1 : ∀ d, up d r.z = d := fun d => by simp only [hup]; exact ite_eq_right hz
          have e2 := free0 r hr fun ho => hz (thpos _ ho)
          simp only [e1, e2, zero_mul, zero_add]
          exact ContinuousOn.comp (g := fun q : ℝ × ℝ => r.row.smooth q.1 q.2) (f := fun d : ℝ => (b, d))
            (Row.continuousOn_smooth (h r hr)) (continuousOn_const.prodMk continuousOn_id) fun d hd => ⟨hb, hd⟩
      have gen : ∀ l : List (PHRow p), (∀ r ∈ l, r ∈ rows) → ContinuousOn (fun d =>
          (l.map fun r => r.row.freeWeight * log (up d r.z) + r.row.smooth b (up d r.z)).sum) (Ici 0) := by
        intro l hl
        induction l with
        | nil => simpa using continuousOn_const
        | cons r l ih =>
          simp only [List.map_cons, List.sum_cons]
          exact (each r (hl r List.mem_cons_self)).add (ih fun r hr => hl r (List.mem_cons_of_mem _ hr))
      exact gen rows fun _ h => h
    have e0 : up 0 = th := by
      funext z
      simp only [hup]
      split_ifs with hz
      · rfl
      · exact le_antisymm (th0 z) (not_lt.mp hz)
    have k1 : Tendsto (fun d => E (b, up d)) (𝓝[>] 0) (𝓝 (E (b, th))) := by
      have := (cts 0 (mem_Ici.mpr le_rfl)).mono Ioi_subset_Ici_self
      rw [ContinuousWithinAt, e0] at this
      exact this
    obtain ⟨d, hd, hd0⟩ := ((k1.eventually (lt_mem_nhds (show E (b, th) - eta < E (b, th) by linarith))).and self_mem_nhdsWithin).exists
    have hd0 : 0 < d := hd0
    have hpos : ∀ z, 0 < up d z := fun z => by
      simp only [hup]; split_ifs with hz
      · exact hz
      · exact hd0
    exact ⟨up d, hpos, by rw [eE b _ hb hpos]; exact hd⟩

end Highest

/-! ## The theorems -/

/-- The highest log-likelihood (the least upper bound) of the shape `b`, over all scales and coefficients: `p(b)` of the page. (On the page it is
the sum over the groups of the highest value at a rate from 0 on, with the limit at 0. That is the same number: `shapeBest_groups`.) -/
noncomputable def shapeBest (rows : List (PHRow p)) (b : ℝ) : ℝ := ⨆ q : {a : ℝ // 0 < a} × (Fin p → ℝ), phLogLik rows q.1 b q.2

lemma le_shapeBest {rows : List (PHRow p)} {b : ℝ}
    (bdd : BddAbove (range fun q : {a : ℝ // 0 < a} × (Fin p → ℝ) => phLogLik rows q.1 b q.2)) {a : ℝ} (ha : 0 < a) (g : Fin p → ℝ) :
    phLogLik rows a b g ≤ shapeBest rows b :=
  le_ciSup (f := fun q : {a : ℝ // 0 < a} × (Fin p → ℝ) => phLogLik rows q.1 b q.2) bdd (⟨a, ha⟩, g)

lemma shapeBest_le {rows : List (PHRow p)} {b P : ℝ} (h : ∀ a g, 0 < a → phLogLik rows a b g ≤ P) : shapeBest rows b ≤ P := by
  have : Nonempty ({a : ℝ // 0 < a} × (Fin p → ℝ)) := ⟨(⟨1, one_pos⟩, 0)⟩
  exact ciSup_le fun q => h q.1 q.2 q.1.2

/-- The log-likelihood of a group at the shape `b` has an upper bound. -/
lemma group_bounded {l : List Row} (h : ∀ row ∈ l, row.Legal) {b : ℝ} (hb : 0 < b) :
    BddAbove (range fun lam : {lam : ℝ // 0 < lam} => rateLik l b lam) :=
  ⟨sumRows l fun row => row.most b b, by
    rintro _ ⟨lam, rfl⟩
    exact sumRows_le fun row hr => Row.le_most (h row hr) (scaleAt_pos lam.2) hb le_rfl⟩

/-- **`shapeBest` is the `p(b)` of the page**, a sum over the groups `Z`: for each the highest log-likelihood that its rows can have at a rate of its own. The least
upper bound over the rates above 0 is the highest value from the rate 0 on, with the limit at 0. -/
theorem shapeBest_groups {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows) :
    ∃ Z : Finset (Fin p → ℝ), (∀ z, z ∈ Z ↔ ∃ r ∈ rows, r.z = z) ∧ ∀ b, 0 < b →
      shapeBest rows b = ∑ z ∈ Z, ⨆ lam : {lam : ℝ // 0 < lam}, rateLik (groupRows rows z) b lam := by
  obtain ⟨Z, hZ, hsum⟩ := rowsLik_groups rows
  refine ⟨Z, hZ, fun b hb => ?_⟩
  have : Nonempty {lam : ℝ // 0 < lam} := ⟨⟨1, one_pos⟩⟩
  set F : (Fin p → ℝ) → {lam : ℝ // 0 < lam} → ℝ := fun z lam => rateLik (groupRows rows z) b lam with hF
  have bdd : ∀ z, BddAbove (range (F z)) := fun z => group_bounded (fun row hrow => by
    obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.mp hrow
    exact h r hr) hb
  have le : ∀ a g, 0 < a → phLogLik rows a b g ≤ ∑ z ∈ Z, ⨆ lam, F z lam := by
    intro a g ha
    rw [rowsLik_of rows g ha hb, hsum]
    exact Finset.sum_le_sum fun z _ => le_ciSup (bdd z) ⟨_, exp_pos _⟩
  refine le_antisymm (shapeBest_le le) (le_of_forall_pos_lt_add fun eta heta => ?_)
  have hc : 0 < eta / (Z.card + 1) := by positivity
  have near : ∀ z, ∃ lam : {lam : ℝ // 0 < lam}, (⨆ lam, F z lam) - eta / (Z.card + 1) < F z lam := fun z =>
    exists_lt_of_lt_ciSup (by linarith)
  choose th hth using near
  obtain ⟨a, g, ha, e⟩ := exists_of_rates hN (b := b) (theta := fun z => (th z : ℝ)) fun z => (th z).2
  have k1 := le_shapeBest ⟨_, by rintro _ ⟨q, rfl⟩; exact le q.1 q.2 q.1.2⟩ ha g
  rw [e, hsum] at k1
  have k2 : ∑ z ∈ Z, ((⨆ lam, F z lam) - eta / (Z.card + 1)) ≤ ∑ z ∈ Z, F z (th z) := Finset.sum_le_sum fun z _ => (hth z).le
  rw [Finset.sum_sub_distrib, Finset.sum_const, nsmul_eq_mul] at k2
  have k3 : (Z.card : ℝ) * (eta / (Z.card + 1)) < eta := by
    rw [← mul_div_assoc, div_lt_iff₀ (by positivity)]; linarith
  change ∑ z ∈ Z, F z (th z) ≤ _ at k1
  linarith

/-- Some scale and coefficients are the best at the shape `b`. -/
def BestAtShape (rows : List (PHRow p)) (b : ℝ) : Prop :=
  ∃ a g, 0 < a ∧ ∀ a' g', 0 < a' → phLogLik rows a' b g' ≤ phLogLik rows a b g

section Theorems

variable {rows : List (PHRow p)}

/-- **At a held shape** (Corollary 8). The covariates name groups, and each group has a unit that was alive at some age. Some scale and coefficients are the best
if and only if the `middles` add up to more than 0 in each group in which no unit failed in a window without an end. -/
theorem best_at_shape_iff (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows)
    (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) {b : ℝ} (hb : 0 < b) :
    BestAtShape rows b ↔ ∀ r ∈ rows, (∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen) ∨ 0 < middles (groupRows rows r.z) b := by
  classical
  obtain ⟨Z, hZ, hsum⟩ := rowsLik_groups rows
  have legal : ∀ z, ∀ row ∈ groupRows rows z, row.Legal := by
    intro z row hrow
    obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.mp hrow
    exact h r hr
  have alive : ∀ r ∈ rows, ∃ row ∈ groupRows rows r.z, row.StartsInside := by
    intro r hr
    obtain ⟨r', hr', hz, hs⟩ := hA r hr
    exact ⟨r'.row, mem_groupRows.mpr ⟨r', hr', hz, rfl⟩, hs⟩
  have opens : ∀ z, (∃ row ∈ groupRows rows z, row.EndsOpen) ↔ ∃ r' ∈ rows, r'.z = z ∧ r'.row.EndsOpen := by
    intro z
    constructor
    · rintro ⟨row, hrow, ho⟩
      obtain ⟨r, hr, hz, rfl⟩ := mem_groupRows.mp hrow
      exact ⟨r, hr, hz, ho⟩
    · rintro ⟨r, hr, hz, ho⟩
      exact ⟨r.row, mem_groupRows.mpr ⟨r, hr, hz, rfl⟩, ho⟩
  constructor
  · rintro ⟨a, g, ha, hbest⟩ r hr
    by_contra hcon
    rw [← opens] at hcon
    have anti := (rate_attained (legal r.z) (alive r hr) hb).2 hcon
    -- a lower rate for this group is better
    set th : (Fin p → ℝ) → ℝ := fun z => exp (log (a ^ (-b)) + g ⬝ᵥ z)
    have hth : ∀ z, 0 < th z := fun z => exp_pos _
    set th' := Function.update th r.z (th r.z / 2) with hth'
    have hpos : ∀ z, 0 < th' z := by
      intro z
      by_cases hz : z = r.z
      · rw [hth', hz, Function.update_self]; exact half_pos (hth _)
      · rw [hth', Function.update_of_ne hz]; exact hth z
    obtain ⟨a', g', ha', e'⟩ := exists_of_rates hN (b := b) hpos
    have k := hbest a' g' ha'
    rw [e', rowsLik_of rows g ha hb, hsum, hsum] at k
    refine absurd k (not_le.mpr (Finset.sum_lt_sum (fun z _ => ?_) ⟨r.z, (hZ _).mpr ⟨r, hr, rfl⟩, ?_⟩))
    · by_cases hz : z = r.z
      · subst hz
        rw [hth', Function.update_self]
        exact (anti (mem_Ioi.mpr (half_pos (hth _))) (mem_Ioi.mpr (hth _)) (half_lt_self (hth _))).le
      · rw [hth', Function.update_of_ne hz]
    · rw [hth', Function.update_self]
      exact anti (mem_Ioi.mpr (half_pos (hth _))) (mem_Ioi.mpr (hth _)) (half_lt_self (hth _))
  · intro hc
    have each : ∀ z, ∃ m, 0 < m ∧ (z ∈ Z → ∀ lam, 0 < lam → rateLik (groupRows rows z) b lam ≤ rateLik (groupRows rows z) b m) := by
      intro z
      by_cases hz : z ∈ Z
      · obtain ⟨r, hr, rfl⟩ := (hZ z).mp hz
        have hc := hc r hr
        rw [← opens] at hc
        obtain ⟨m, hm, hmax⟩ := (rate_attained (legal r.z) (alive r hr) hb).1 hc
        exact ⟨m, hm, fun _ => hmax⟩
      · exact ⟨1, one_pos, fun h => absurd h hz⟩
    choose th hth hmax using each
    obtain ⟨a, g, ha, e⟩ := exists_of_rates hN (b := b) hth
    refine ⟨a, g, ha, fun a' g' ha' => ?_⟩
    rw [e, rowsLik_of rows g' ha' hb, hsum, hsum]
    exact Finset.sum_le_sum fun z hz => hmax z hz _ (exp_pos _)

variable (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows) (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside)
  (hs : ∃ r ∈ rows, r.row.FromStart) (hr : ¬RuleExplains rows)

include h hN hA hs hr

/-- The highest log-likelihood of a shape is a number at every shape, and has a highest value. -/
theorem shapeBest_highest : (∀ b, 0 < b → BddAbove (range fun q : {a : ℝ // 0 < a} × (Fin p → ℝ) => phLogLik rows q.1 b q.2)) ∧
    ∃ b, 0 < b ∧ ∀ b', 0 < b' → shapeBest rows b' ≤ shapeBest rows b := by
  obtain ⟨b, P, hb, hP, hclose⟩ := highest_shape h hN hA hs hr
  have below : ∀ b', 0 < b' → ∀ q : {a : ℝ // 0 < a} × (Fin p → ℝ), phLogLik rows q.1 b' q.2 ≤ P := fun b' hb' q => by
    rw [rowsLik_of rows q.2 q.1.2 hb']; exact hP b' _ hb' fun _ => exp_pos _
  have bdd : ∀ b, 0 < b → BddAbove (range fun q : {a : ℝ // 0 < a} × (Fin p → ℝ) => phLogLik rows q.1 b q.2) := fun b hb =>
    ⟨P, by rintro _ ⟨q, rfl⟩; exact below b hb q⟩
  refine ⟨bdd, b, hb, fun b' hb' => (shapeBest_le fun a g ha => below b' hb' (⟨a, ha⟩, g)).trans ?_⟩
  refine le_of_forall_pos_lt_add fun eta heta => ?_
  obtain ⟨th, hth, hlt⟩ := hclose eta heta
  obtain ⟨a, g, ha, e⟩ := exists_of_rates hN (b := b) hth
  have k := le_shapeBest (bdd b hb) ha g
  rw [e] at k
  linarith

/-- **Theorem 17.** The covariates name groups; each group has a unit that was alive at some age; some unit was watched from the start, and failed at a known
age or in a range that starts later; no rule explains every row. The windows are any. There is a best answer if and only if at some shape at which `shapeBest` is highest
the `middles` add up to more than 0 in each group in which no unit failed in a window without an end. -/
theorem groups_best_iff : (∃ a b g, IsPHBest rows a b g) ↔ ∃ b, 0 < b ∧ (∀ b', 0 < b' → shapeBest rows b' ≤ shapeBest rows b) ∧
    ∀ r ∈ rows, (∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen) ∨ 0 < middles (groupRows rows r.z) b := by
  obtain ⟨bdd, -⟩ := shapeBest_highest h hN hA hs hr
  constructor
  · rintro ⟨a, b, g, ha, hb, hbest⟩
    refine ⟨b, hb, fun b' hb' => ?_, (best_at_shape_iff h hN hA hb).mp ⟨a, g, ha, fun a' g' ha' => hbest a' b g' ha' hb⟩⟩
    exact (shapeBest_le fun a' g' ha' => hbest a' b' g' ha' hb').trans (le_shapeBest (bdd b hb) ha g)
  · rintro ⟨b, hb, hmax, hc⟩
    obtain ⟨a, g, ha, hbest⟩ := (best_at_shape_iff h hN hA hb).mpr hc
    refine ⟨a, b, g, ha, hb, fun a' b' g' ha' hb' => ?_⟩
    have k1 := le_shapeBest (bdd b' hb') ha' g'
    have k2 : shapeBest rows b ≤ phLogLik rows a b g := shapeBest_le hbest
    exact (k1.trans (hmax b' hb')).trans k2

end Theorems

/-- **Corollary 6.** The covariates name groups; each group has a unit that was alive at some age, and one that failed and whose window has no end; and some unit
that was watched from the start failed at a known age. However the others were cut off, there is a best answer if and only if no rule explains every row. -/
theorem groups_best_iff_no_rule {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hN : NamesGroups rows)
    (hA : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.StartsInside) (hO : ∀ r ∈ rows, ∃ r' ∈ rows, r'.z = r.z ∧ r'.row.EndsOpen)
    (hs : ∃ r ∈ rows, r.row.l = 0 ∧ ∃ x, r.row.seen = .failedAt x) : (∃ a b g, IsPHBest rows a b g) ↔ ¬RuleExplains rows := by
  obtain ⟨r0, hr0, hl, x, hx⟩ := hs
  constructor
  · intro hbest hr
    exact none_if_rule_windows h ⟨r0, hr0, by unfold Row.exact; rw [hx]⟩ hr hbest
  · intro hr
    have hs : ∃ r ∈ rows, r.row.FromStart := ⟨r0, hr0, hl, Or.inl ⟨x, hx⟩⟩
    obtain ⟨-, b, hb, hmax⟩ := shapeBest_highest h hN hA hs hr
    exact (groups_best_iff h hN hA hs hr).mpr ⟨b, hb, hmax, fun r hr => Or.inl (hO r hr)⟩

end Surpyval

#print axioms Surpyval.none_if_rule_windows
#print axioms Surpyval.namesGroups_of_dummies
#print axioms Surpyval.best_at_shape_iff
#print axioms Surpyval.shapeBest_highest
#print axioms Surpyval.groups_best_iff
#print axioms Surpyval.groups_best_iff_no_rule
#print axioms Surpyval.shapeBest_groups
