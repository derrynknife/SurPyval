import SurpyvalProofs.TruncatedRegressionsRule

/-!
# With late entry a rule can explain every row, and there is a best answer

Corollary 11 (c) of `docs/proofs/truncated_regressions.rst`: its two samples.

* `rule_yet_best`: 10 units watched from the start were found failed by 2, 10 that came at 1 were still running at 2, one that was watched from the start failed between 2 and 3.
* `rule_yet_best_covariate`: seven units with the covariate 0 came at 8 and were running at 32, one with the covariate 1 was found failed by 16, four with the covariate 2 came at 2 and failed between 8 and 32.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-! ## One sample -/

noncomputable def ruleRows : List (PHRow 0) := [⟨⟨.failedBy 2, 0, ⊤, 10⟩, 0⟩, ⟨⟨.running 2, 1, ⊤, 10⟩, 0⟩, ⟨⟨.failedBetween 2 3, 0, ⊤, 1⟩, 0⟩]

lemma ruleRows_legal : (∀ r ∈ ruleRows, r.row.Legal) ∧ ∀ r ∈ ruleRows, ∀ x, r.row.seen ≠ .failedAt x := by
  constructor <;> intro r hr <;> simp only [ruleRows, List.mem_cons, List.not_mem_nil, or_false] at hr <;> rcases hr with rfl | rfl | rfl
  · exact ⟨by norm_num, le_rfl, by norm_num, le_top⟩
  · exact ⟨by norm_num, zero_le_one, by norm_num, WithTop.coe_lt_top _⟩
  · exact ⟨by norm_num, le_rfl, by norm_num, by norm_num, le_top⟩
  · simp
  · simp
  · simp

lemma at_none (r : PHRow 0) (k : ℝ × (Fin 0 → ℝ)) : atRow r k = k.1 := by simp [atRow]

/-- The only rule is the age 2, and its limit. -/
lemma ruleRows_steep {gamma : ℝ × (Fin 0 → ℝ)} (hg : IsSteepWay ruleRows gamma) (k : ℝ × (Fin 0 → ℝ)) : steepLimit ruleRows gamma k = 10 * log (1 - exp (-exp k.1)) - 11 * exp k.1 := by
  have h1 := ((explained_log (ruleRows_legal.1 _ (by simp [ruleRows])) _).1 (hg ⟨⟨.failedBy 2, 0, ⊤, 10⟩, 0⟩ (by simp [ruleRows]))).2 (WithTop.coe_lt_top _)
  have h2 := ((explained_log (ruleRows_legal.1 _ (by simp [ruleRows])) _).1 (hg ⟨⟨.failedBetween 2 3, 0, ⊤, 1⟩, 0⟩ (by simp [ruleRows]))).1 (show (0 : ℝ) < 2 by norm_num)
  rw [at_none] at h1 h2
  have e : gamma.1 = log 2 := le_antisymm h1 h2
  have l3 : log 3 ≠ log 2 := (log_lt_log (by norm_num) (by norm_num)).ne'
  rw [steepLimit_eq]
  simp only [ruleRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, at_none, e]
  have t1 : Row.ruleTerm ⟨.failedBy 2, 0, ⊤, 10⟩ (log 2) k.1 = 10 * log (1 - exp (-exp k.1)) := by
    unfold Row.ruleTerm; rw [ite_eq_right (c := Row.StartsInside ⟨.failedBy 2, 0, ⊤, 10⟩ ∧ _) fun h => h.1, ite_eq_left ⟨WithTop.coe_lt_top _, rfl⟩, zero_add]
  have t2 : Row.ruleTerm ⟨.running 2, 1, ⊤, 10⟩ (log 2) k.1 = -(10 * exp k.1) := by
    unfold Row.ruleTerm; rw [ite_eq_right (c := Row.EndsInside ⟨.running 2, 1, ⊤, 10⟩ ∧ _) fun h => h.1, ite_eq_left ⟨show (1 : ℝ) < 2 by norm_num, rfl⟩, add_zero]
  have t3 : Row.ruleTerm ⟨.failedBetween 2 3, 0, ⊤, 1⟩ (log 2) k.1 = -(1 * exp k.1) := by
    unfold Row.ruleTerm; rw [ite_eq_right (c := Row.EndsInside ⟨.failedBetween 2 3, 0, ⊤, 1⟩ ∧ log (Row.endAge ⟨.failedBetween 2 3, 0, ⊤, 1⟩) = log 2) fun h => l3 h.2, ite_eq_left ⟨show (0 : ℝ) < 2 by norm_num, rfl⟩, add_zero]
  rw [t1, t2, t3]; ring

/-- **Corollary 11 (c)** of truncated_regressions.rst, one sample: the age 2 explains every row, no failure is at a known age, and there is a best answer. -/
theorem rule_yet_best : RuleExplains ruleRows ∧ (∀ r ∈ ruleRows, ∀ x, r.row.seen ≠ .failedAt x) ∧ ∃ a b g, IsPHBest ruleRows a b g := by
  obtain ⟨hl, hx⟩ := ruleRows_legal
  refine ⟨⟨log 2, 0, fun r hr => ?_⟩, hx, ?_⟩
  · simp only [ruleRows, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl <;> simp only [zero_dotProduct, add_zero, exp_log (show (0 : ℝ) < 2 by norm_num)]
    · exact fun _ => le_rfl
    · exact fun _ => le_rfl
    · exact ⟨fun _ => le_rfl, fun _ => by norm_num⟩
  have hrank : FullRank ruleRows := fun c kappa hc => by
    have := hc ⟨⟨.failedBetween 2 3, 0, ⊤, 1⟩, 0⟩ (by simp [ruleRows]) (Or.inl (by norm_num))
    simp only [dotProduct_zero, add_zero] at this
    exact ⟨this, Subsingleton.elim _ _⟩
  rw [ph_best_iff_reaches_every_limit hl hrank]
  refine ⟨fun _ => hx, scaleOf (0.06, log (2.5 * 0.06) - 0.06 * log 2), 0.06, 0, scaleOf_pos (p := (0.06, log (2.5 * 0.06) - 0.06 * log 2)) (by norm_num), by norm_num, ?_⟩
  have member : -8 ≤ phLogLik ruleRows (scaleOf (0.06, log (2.5 * 0.06) - 0.06 * log 2)) 0.06 0 := by
    rw [phLogLik_eq_adds hl (e := (0.06, log (2.5 * 0.06) - 0.06 * log 2, 0)) (by norm_num)]
    have haz : ∀ x y : ℝ, 0 < x → 0 < y → exp (log (2.5 * 0.06) - 0.06 * log 2) * cum x y 0.06 = 2.5 * (exp (0.06 * (log y - log 2)) - exp (0.06 * (log x - log 2))) := fun x y hx hy => by
      unfold cum
      rw [ite_eq_right (by norm_num), exp_sub, exp_log (by norm_num), power_eq hx, power_eq hy]
      simp only [mul_sub, exp_sub]; field_simp
    have haz0 : ∀ y : ℝ, 0 < y → exp (log (2.5 * 0.06) - 0.06 * log 2) * cum 0 y 0.06 = 2.5 * exp (0.06 * (log y - log 2)) := fun y hy => by
      rw [hazard_to (by norm_num) hy, log_mul (by norm_num) (by norm_num)]
      rw [show log 2.5 + log 0.06 - 0.06 * log 2 + 0.06 * log y - log 0.06 = log 2.5 + 0.06 * (log y - log 2) by ring, exp_add, exp_log (by norm_num)]
    simp only [allAdds, ruleRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, at_none, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum_self]
    rw [haz0 2 (by norm_num), haz 1 2 (by norm_num) (by norm_num), haz 2 3 (by norm_num) (by norm_num), log_one]
    simp only [sub_self, mul_zero, exp_zero, zero_mul, zero_sub, zero_add, sub_zero, add_zero]
    dyadic_interval [prec := 80]
  refine fun v hv => le_trans ?_ member
  rcases hv with ⟨kappa, k, b', hb', ⟨w1, w2, r1, m1, w3⟩, -⟩ | ⟨theta, k, hw, -⟩ | ⟨gamma, k, hw, rfl⟩
  · exfalso
    have m0 : (⟨⟨.failedBetween 2 3, 0, ⊤, 1⟩, 0⟩ : PHRow 0) ∈ ruleRows := by simp [ruleRows]
    have k1 := w1 _ m0 (show (0 : ℝ) < 2 by norm_num)
    have k2 := w2 _ m0 ⟨WithTop.coe_lt_top _, rfl⟩
    rw [at_none] at k1 k2 w3
    exact w3 (le_antisymm k1 k2)
  · exfalso
    have m0 : (⟨⟨.failedBetween 2 3, 0, ⊤, 1⟩, 0⟩ : PHRow 0) ∈ ruleRows := by simp [ruleRows]
    obtain ⟨h1, -, -, h4⟩ := hw _ m0
    have k1 := (h1 (show (0 : ℝ) < 2 by norm_num) rfl).2
    have k2 := h4 ⟨WithTop.coe_lt_top _, rfl⟩ (Or.inr (show (0 : ℝ) < 2 by norm_num))
    linarith
  · rw [ruleRows_steep hw]
    set h := exp k.1 with hh
    have h0 : 0 < h := exp_pos _
    have e1 : exp (-h) < 1 := exp_lt_one_iff.2 (by linarith)
    have k2 := log_le_sub_one_of_pos (show 0 < (1 - exp (-h)) * (21 / 10) by linarith)
    rw [log_mul (by linarith) (by norm_num)] at k2
    have k3 := log_le_sub_one_of_pos (show 0 < exp (-h) * (21 / 11) by positivity)
    rw [log_mul (exp_pos _).ne' (by norm_num), log_exp] at k3
    have n : (14 : ℝ) ≤ 10 * log (21 / 10) + 11 * log (21 / 11) := by dyadic_interval [prec := 60]
    linarith

/-! ## A covariate -/

noncomputable def ruleLine : List (PHRow 1) :=
  [⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩, ⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩, ⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩]

lemma ruleLine_legal : (∀ r ∈ ruleLine, r.row.Legal) ∧ ∀ r ∈ ruleLine, ∀ x, r.row.seen ≠ .failedAt x := by
  constructor <;> intro r hr <;> simp only [ruleLine, List.mem_cons, List.not_mem_nil, or_false] at hr <;> rcases hr with rfl | rfl | rfl
  · exact ⟨by norm_num, by norm_num, by norm_num, WithTop.coe_lt_top _⟩
  · exact ⟨by norm_num, le_rfl, by norm_num, le_top⟩
  · exact ⟨by norm_num, by norm_num, by norm_num, by norm_num, le_top⟩
  · simp
  · simp
  · simp

lemma ruleLine_mem : (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) ∈ ruleLine ∧ (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) ∈ ruleLine ∧
    (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) ∈ ruleLine := by simp [ruleLine]

lemma at_line (row : Row) (z : ℝ) (k : ℝ × (Fin 1 → ℝ)) : atRow ⟨row, fun _ => z⟩ k = k.1 + k.2 0 * z := by rw [atRow_line]; rfl

lemma logs_of_two : log 32 = 5 * log 2 ∧ log 16 = 4 * log 2 ∧ log 8 = 3 * log 2 := by
  refine ⟨?_, ?_, ?_⟩
  · rw [show (32 : ℝ) = 2 ^ 5 by norm_num, log_pow]; norm_num
  · rw [show (16 : ℝ) = 2 ^ 4 by norm_num, log_pow]; norm_num
  · rw [show (8 : ℝ) = 2 ^ 3 by norm_num, log_pow]; norm_num

/-- The only rule is `5 - z`, in the log to the base 2, and its limit. -/
lemma ruleLine_steep {gamma : ℝ × (Fin 1 → ℝ)} (hg : IsSteepWay ruleLine gamma) (k : ℝ × (Fin 1 → ℝ)) :
    steepLimit ruleLine gamma k = -7 * exp k.1 + log (1 - exp (-exp (k.1 + k.2 0))) - 4 * exp (k.1 + k.2 0 * 2) := by
  obtain ⟨m0, m1, m2⟩ := ruleLine_mem
  obtain ⟨l32, l16, l8⟩ := logs_of_two
  have h0 := ((explained_log (ruleLine_legal.1 _ m0) _).1 (hg _ m0)).1 (show (8 : ℝ) < 32 by norm_num)
  have h1 := ((explained_log (ruleLine_legal.1 _ m1) _).1 (hg _ m1)).2 (WithTop.coe_lt_top _)
  have h2 := ((explained_log (ruleLine_legal.1 _ m2) _).1 (hg _ m2)).1 (show (2 : ℝ) < 8 by norm_num)
  rw [at_line] at h0 h1 h2
  have h0 : log 32 ≤ gamma.1 + gamma.2 0 * 0 := h0
  have h1 : gamma.1 + gamma.2 0 * 1 ≤ log 16 := h1
  have h2 : log 8 ≤ gamma.1 + gamma.2 0 * 2 := h2
  rw [l32] at h0; rw [l16] at h1; rw [l8] at h2
  have g0 : gamma.1 + gamma.2 0 * 0 = log 32 := by rw [l32]; linarith
  have g1 : gamma.1 + gamma.2 0 * 1 = log 16 := by rw [l16]; linarith
  have g2 : gamma.1 + gamma.2 0 * 2 = log 8 := by rw [l8]; linarith
  have ne : log 32 ≠ log 8 := (log_lt_log (by norm_num) (by norm_num)).ne'
  rw [steepLimit_eq]
  simp only [ruleLine, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, at_line, g0, g1, g2]
  have t1 : Row.ruleTerm ⟨.running 32, 8, ⊤, 7⟩ (log 32) (k.1 + k.2 0 * 0) = -(7 * exp (k.1 + k.2 0 * 0)) := by
    unfold Row.ruleTerm; rw [ite_eq_right (c := Row.EndsInside ⟨.running 32, 8, ⊤, 7⟩ ∧ _) fun h => h.1, ite_eq_left ⟨show (8 : ℝ) < 32 by norm_num, rfl⟩, add_zero]
  have t2 : Row.ruleTerm ⟨.failedBy 16, 0, ⊤, 1⟩ (log 16) (k.1 + k.2 0 * 1) = 1 * log (1 - exp (-exp (k.1 + k.2 0 * 1))) := by
    unfold Row.ruleTerm; rw [ite_eq_right (c := Row.StartsInside ⟨.failedBy 16, 0, ⊤, 1⟩ ∧ _) fun h => h.1, ite_eq_left ⟨WithTop.coe_lt_top _, rfl⟩, zero_add]
  have t3 : Row.ruleTerm ⟨.failedBetween 8 32, 2, ⊤, 4⟩ (log 8) (k.1 + k.2 0 * 2) = -(4 * exp (k.1 + k.2 0 * 2)) := by
    unfold Row.ruleTerm; rw [ite_eq_right (c := Row.EndsInside ⟨.failedBetween 8 32, 2, ⊤, 4⟩ ∧ log (Row.endAge ⟨.failedBetween 8 32, 2, ⊤, 4⟩) = log 8) fun h => ne h.2, ite_eq_left ⟨show (2 : ℝ) < 8 by norm_num, rfl⟩, add_zero]
  rw [t1, t2, t3, mul_zero, add_zero, mul_one]; ring

lemma ruleLine_flat {theta : ℝ × (Fin 1 → ℝ)} (hw : IsFlatWay ruleLine theta) (k : ℝ × (Fin 1 → ℝ)) : flatLimit ruleLine theta k ≤ -5 := by
  obtain ⟨m0, m1, m2⟩ := ruleLine_mem
  obtain ⟨-, u2, -, u4⟩ := hw _ m2
  have k1 := u2 (show (2 : ℝ) < 8 by norm_num) (show (0 : ℝ) < 2 by norm_num)
  have k2 := u4 ⟨WithTop.coe_lt_top _, rfl⟩ (Or.inl (show (0 : ℝ) < 2 by norm_num))
  have z2 := le_antisymm k2 k1
  -- the units still running add at most 0
  have a0 : (if (8 : ℝ) = 0 then (if atRow (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) theta = 1 then Row.atStart ⟨.running 32, 8, ⊤, 7⟩ (exp (atRow (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) k)) else 0) else
      if atRow (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) theta = 0 then Row.adds ⟨.running 32, 8, ⊤, 7⟩ 0 (exp (atRow (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) k)) else
        if 0 < atRow (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) theta then Row.rare ⟨.running 32, 8, ⊤, 7⟩ 0 else 0) ≤ 0 := by
    rw [ite_eq_right (by norm_num)]
    have l : log 8 < log 32 := log_lt_log (by norm_num) (by norm_num)
    split_ifs
    · simp only [Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum, ite_true]
      have := mul_pos (exp_pos (atRow (⟨⟨.running 32, 8, ⊤, 7⟩, fun _ => 0⟩ : PHRow 1) k)) (sub_pos.2 l)
      linarith
    · simp [Row.rare, Row.exact, Row.goneBy, onEnd]
    · exact le_rfl
  have a1 : (if (0 : ℝ) = 0 then (if atRow (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) theta = 1 then Row.atStart ⟨.failedBy 16, 0, ⊤, 1⟩ (exp (atRow (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) k)) else 0) else
      if atRow (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) theta = 0 then Row.adds ⟨.failedBy 16, 0, ⊤, 1⟩ 0 (exp (atRow (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) k)) else
        if 0 < atRow (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) theta then Row.rare ⟨.failedBy 16, 0, ⊤, 1⟩ 0 else 0) ≤ 0 := by
    rw [ite_eq_left rfl]
    split_ifs
    · unfold Row.atStart
      rw [ite_eq_right (c := Row.StartsInside ⟨.failedBy 16, 0, ⊤, 1⟩) id, ite_eq_left ⟨WithTop.coe_lt_top _, rfl⟩]
      have := log_fail_neg (exp_pos (atRow (⟨⟨.failedBy 16, 0, ⊤, 1⟩, fun _ => 1⟩ : PHRow 1) k))
      simp only; linarith
    · exact le_rfl
  have a2 : (if (2 : ℝ) = 0 then (if atRow (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) theta = 1 then Row.atStart ⟨.failedBetween 8 32, 2, ⊤, 4⟩ (exp (atRow (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) k)) else 0) else
      if atRow (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) theta = 0 then Row.adds ⟨.failedBetween 8 32, 2, ⊤, 4⟩ 0 (exp (atRow (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) k)) else
        if 0 < atRow (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) theta then Row.rare ⟨.failedBetween 8 32, 2, ⊤, 4⟩ 0 else 0) ≤ -5 := by
    rw [ite_eq_right (by norm_num), ite_eq_left z2]
    obtain ⟨l32, -, l8⟩ := logs_of_two
    simp only [Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum, ite_true, zero_mul]
    set H := exp (atRow (⟨⟨.failedBetween 8 32, 2, ⊤, 4⟩, fun _ => 2⟩ : PHRow 1) k) * (2 * log 2) with hH
    have l2 : 0 < log 2 := log_pos (by norm_num)
    have H0 : 0 < H := by positivity
    rw [show log 8 - log 2 = 2 * log 2 by rw [l8]; ring, show log 32 - log 8 = 2 * log 2 by rw [l32, l8]; ring, ← hH]
    have e1 : exp (-H) < 1 := exp_lt_one_iff.2 (by linarith)
    have k1 : log (1 - exp (-H)) - H = log ((1 - exp (-H)) * exp (-H)) := by rw [log_mul (by linarith) (exp_pos _).ne', log_exp]; ring
    have k2 : log ((1 - exp (-H)) * exp (-H)) ≤ log (1 / 4) := log_le_log (mul_pos (by linarith) (exp_pos _)) (by nlinarith [sq_nonneg (exp (-H) - 1 / 2)])
    have n : log (1 / 4) ≤ -1.3 := by dyadic_interval [prec := 60]
    linarith
  refine le_trans ?_ (show (0 : ℝ) + (0 + (-5 + 0)) ≤ -5 by norm_num)
  unfold flatLimit
  show _ + (_ + (_ + (0 : ℝ))) ≤ _
  refine add_le_add ?_ (add_le_add ?_ (add_le_add ?_ le_rfl))
  · exact a0
  · exact a1
  · exact a2

/-- **Corollary 11 (c)** of truncated_regressions.rst, with a covariate: a rule explains every row, no failure is at a known age, and there is a best answer. -/
theorem rule_yet_best_covariate : RuleExplains ruleLine ∧ (∀ r ∈ ruleLine, ∀ x, r.row.seen ≠ .failedAt x) ∧ ∃ a b g, IsPHBest ruleLine a b g := by
  obtain ⟨hl, hx⟩ := ruleLine_legal
  obtain ⟨m0, m1, m2⟩ := ruleLine_mem
  obtain ⟨l32, l16, l8⟩ := logs_of_two
  have l2 : 0 < log 2 := log_pos (by norm_num)
  refine ⟨⟨log 32, fun _ => -log 2, fun r hr => ?_⟩, hx, ?_⟩
  · refine (explained_log (hl r hr) (atRow r (log 32, fun _ => -log 2))).2 ?_
    simp only [ruleLine, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl | rfl <;> rw [at_line]
    · exact ⟨fun _ => by show log 32 ≤ _; simp, fun h => h.elim⟩
    · exact ⟨fun h => h.elim, fun _ => by show _ ≤ log 16; simp only; rw [l32, l16]; linarith⟩
    · exact ⟨fun _ => by show log 8 ≤ _; simp only; rw [l32, l8]; linarith, fun _ => by show _ ≤ log 32; simp only; linarith⟩
  have hrank : FullRank ruleLine := fun c kappa hc => by
    have k0 := hc _ m0 (show (8 : ℝ) < 32 by norm_num)
    have k1 := hc _ m1 (WithTop.coe_lt_top _)
    simp only [dotProduct, Fin.sum_univ_one, mul_zero, add_zero, mul_one] at k0 k1
    refine ⟨k0, funext fun j => ?_⟩
    rw [Subsingleton.elim j 0, Pi.zero_apply]; linarith
  rw [ph_best_iff_reaches_every_limit hl hrank]
  set k0 : ℝ × (Fin 1 → ℝ) := (log 3 - 3 * log 78, fun _ => 2.35) with hk0
  refine ⟨fun _ => hx, scaleOf (3, k0.1), 3, k0.2, scaleOf_pos (p := (3, k0.1)) (by norm_num), by norm_num, ?_⟩
  have member : -3.395 ≤ phLogLik ruleLine (scaleOf (3, k0.1)) 3 k0.2 := by
    rw [phLogLik_eq_adds hl (e := (3, k0)) (by norm_num)]
    have haz : ∀ z x y : ℝ, exp (k0.1 + k0.2 0 * z) * cum x y 3 = exp (2.35 * z) * ((y ^ 3 - x ^ 3) / 78 ^ 3) := fun z x y => by
      unfold cum
      have p : ∀ x : ℝ, x ^ (3 : ℝ) = x ^ 3 := fun x => by rw [← rpow_natCast]; norm_num
      rw [ite_eq_right (by norm_num), p, p, hk0]
      simp only
      rw [exp_add, exp_sub, exp_log (by norm_num), show 3 * log 78 = log (78 ^ 3) by rw [log_pow]; norm_num, exp_log (by norm_num)]
      ring
    simp only [allAdds, ruleLine, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, at_line, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, haz]
    norm_num
    dyadic_interval [prec := 80]
  refine fun v hv => le_trans ?_ member
  rcases hv with ⟨kappa, k, b', hb', ⟨w1, w2, r1, mr, w3⟩, -⟩ | ⟨theta, k, hw, rfl⟩ | ⟨gamma, k, hw, rfl⟩
  · exfalso
    have a0 := w1 _ m0 (show (8 : ℝ) < 32 by norm_num)
    have a1 := w2 _ m1 ⟨WithTop.coe_lt_top _, rfl⟩
    have a2 := w1 _ m2 (show (2 : ℝ) < 8 by norm_num)
    have a3 := w2 _ m2 ⟨WithTop.coe_lt_top _, rfl⟩
    rw [at_line] at a0 a1 a2 a3
    have e1 : kappa.1 = 0 := by linarith
    have e2 : kappa.2 0 = 0 := by linarith
    exact w3 (by rw [atRow_line, e1, e2]; ring)
  · exact (ruleLine_flat hw k).trans (by norm_num)
  · rw [ruleLine_steep hw]
    set h1 := exp (k.1 + k.2 0) with hh1
    have p1 : 0 < h1 := exp_pos _
    have p0 := exp_pos k.1
    have p2 := exp_pos (k.1 + k.2 0 * 2)
    have pr : exp k.1 * exp (k.1 + k.2 0 * 2) = h1 ^ 2 := by rw [hh1, ← exp_add, ← exp_natCast_mul]; congr 1; push_cast; ring
    have low : 10.58 * h1 ≤ 7 * exp k.1 + 4 * exp (k.1 + k.2 0 * 2) := by
      refine abs_le_of_sq_le_sq' ?_ (by positivity) |>.2
      nlinarith [sq_nonneg (7 * exp k.1 - 4 * exp (k.1 + k.2 0 * 2))]
    have e1 : exp (-h1) < 1 := exp_lt_one_iff.2 (by linarith)
    have j2 := log_le_sub_one_of_pos (show 0 < (1 - exp (-h1)) * 11.58 by linarith)
    rw [log_mul (by linarith) (by norm_num)] at j2
    have j3 := log_le_sub_one_of_pos (show 0 < exp (-h1) * (11.58 / 10.58) by positivity)
    rw [log_mul (exp_pos _).ne' (by norm_num), log_exp] at j3
    have n : (3.4 : ℝ) ≤ log 11.58 + 10.58 * log (11.58 / 10.58) := by dyadic_interval [prec := 60]
    linarith

#print axioms rule_yet_best
#print axioms rule_yet_best_covariate

end Surpyval
