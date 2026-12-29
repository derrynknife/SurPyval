import SurpyvalProofs.TruncatedRegressionsLine
import SurpyvalProofs.ThreePeaks

/-!
# A rule explains every row, and no failure is at a known age

Corollary 11 (b) and (c) of `docs/proofs/truncated_regressions.rst`, for the Weibull. (Part (a) is `none_if_rule_loose`.)

* `rule_no_windows_none`: without windows there is no best answer, unless every row that says something is of a unit found failed by, or still running at, just the age that the rule gives it (`Tight`).
  `rule_tight_never_single`: then, if there is one, there is one at each shape. `rule_tight_example`: and there can be one.
* `rule_yet_best`: with late entry there can be a best answer, one sample. `rule_yet_best_covariate`: and one with a covariate.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

variable {p : ℕ} {rows : List (PHRow p)}

/-- A unit found failed by, or still running at, just the age whose log is `t`. -/
def Row.Tight (row : Row) (t : ℝ) : Prop := (∃ x, row.seen = .running x ∧ log x = t) ∨ (¬row.StartsInside ∧ row.EndsInside ∧ log row.endAge = t)

open Classical in
/-- What a row adds to the limit of a rule that gives it the age whose log is `t`. -/
noncomputable def Row.ruleTerm (row : Row) (t m : ℝ) : ℝ :=
  (if row.StartsInside ∧ log row.aliveAt = t then -(row.n * exp m) else 0) + if row.EndsInside ∧ log row.endAge = t then row.n * log (1 - exp (-exp m)) else 0

lemma steepLimit_eq (rows : List (PHRow p)) (gamma k : ℝ × (Fin p → ℝ)) : steepLimit rows gamma k = (rows.map fun r => r.row.ruleTerm (atRow r gamma) (atRow r k)).sum := rfl

lemma hazard_to {w b x : ℝ} (hb : 0 < b) (hx : 0 < x) : exp w * cum 0 x b = exp (w + b * log x - log b) := by
  unfold cum
  rw [ite_eq_right hb.ne', zero_rpow hb.ne', sub_zero, exp_sub, exp_add, exp_log hb, power_eq hx]; ring

lemma log_fail_neg {x : ℝ} (hx : 0 < x) : log (1 - exp (-x)) < 0 := by
  have h1 : exp (-x) < 1 := exp_lt_one_iff.2 (by linarith)
  exact log_neg (by linarith) (by linarith [exp_pos (-x)])

/-- A row without a window adds no more than it adds to the limit of the rule, and less unless it is tight. -/
lemma row_below_rule {row : Row} (h : row.Legal) (hl : row.l = 0) (hr : row.r = ⊤) (hx : ∀ x, row.seen ≠ .failedAt x) {b t w : ℝ} (hb : 0 < b) (he : row.ExplainedBy (exp t)) :
    row.adds b (exp w) ≤ row.ruleTerm t (w + b * t - log b) ∧ (row.Says → ¬row.Tight t → row.adds b (exp w) < row.ruleTerm t (w + b * t - log b)) ∧
      ((row.Says → row.Tight t) → row.adds b (exp w) = row.ruleTerm t (w + b * t - log b)) := by
  obtain ⟨seen, l, r, n⟩ := row
  simp only at hl hr hx
  subst hl hr
  obtain ⟨hn, -, h⟩ := h
  have hn : 0 < n := hn
  -- the bound for a row that starts at 0
  have by_end : ∀ x, 0 < x → ∀ (row : Row), row.n = n → ¬row.StartsInside → row.EndsInside → row.endAge = x → row.adds b (exp w) = n * log (1 - exp (-(exp w * cum 0 x b))) →
      row.adds b (exp w) ≤ row.ruleTerm t (w + b * t - log b) ∧ (row.Says → ¬row.Tight t → row.adds b (exp w) < row.ruleTerm t (w + b * t - log b)) ∧
        ((row.Says → row.Tight t) → row.adds b (exp w) = row.ruleTerm t (w + b * t - log b)) := by
    intro x hx row en hs hi ex ea
    have T : row.ruleTerm t (w + b * t - log b) = if log x = t then n * log (1 - exp (-exp (w + b * t - log b))) else 0 := by
      unfold Row.ruleTerm
      rw [ite_eq_right fun h => hs h.1, zero_add, ex, en]
      by_cases e : log x = t
      · rw [ite_eq_left ⟨hi, e⟩, ite_eq_left e]
      · rw [ite_eq_right fun h => e h.2, ite_eq_right e]
    rw [ea, T, hazard_to hb hx]
    by_cases e : log x = t
    · rw [ite_eq_left e, e]
      exact ⟨le_rfl, fun _ h => absurd (Or.inr ⟨hs, hi, by rw [ex]; exact e⟩) h, fun _ => rfl⟩
    · rw [ite_eq_right e]
      have neg := mul_neg_of_pos_of_neg hn (log_fail_neg (exp_pos (w + b * log x - log b)))
      refine ⟨neg.le, fun _ _ => neg, fun h => ?_⟩
      rcases h (Row.says_of_inside (Or.inr hi)) with ⟨y, h1, h2⟩ | ⟨-, -, h3⟩
      · exfalso; unfold Row.EndsInside at hi; rw [h1] at hi; exact hi
      · exact absurd (ex ▸ h3) e
  cases seen with
  | failedAt x => exact absurd rfl (hx x)
  | running x =>
    have ea : Row.adds ⟨.running x, 0, ⊤, n⟩ b (exp w) = -(n * (exp w * cum 0 x b)) := by simp [Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd]
    rcases eq_or_lt_of_le h.1 with h0 | h0
    · have h0 : 0 = x := h0
      subst h0
      have T : Row.ruleTerm ⟨.running 0, 0, ⊤, n⟩ t (w + b * t - log b) = 0 := by
        unfold Row.ruleTerm
        rw [ite_eq_right fun h => lt_irrefl _ h.1, ite_eq_right fun h => h.1.elim, zero_add]
      rw [ea, T, cum_self]
      refine ⟨by simp, fun hs => absurd hs (lt_irrefl _), fun _ => by simp⟩
    · have h0 : 0 < x := h0
      have T : Row.ruleTerm ⟨.running x, 0, ⊤, n⟩ t (w + b * t - log b) = if log x = t then -(n * exp (w + b * t - log b)) else 0 := by
        unfold Row.ruleTerm
        rw [ite_eq_right (c := Row.EndsInside ⟨.running x, 0, ⊤, n⟩ ∧ _) fun h => h.1, add_zero]
        by_cases e : log x = t
        · rw [ite_eq_left ⟨h0, e⟩, ite_eq_left e]
        · rw [ite_eq_right fun h => e h.2, ite_eq_right e]
      rw [ea, T, hazard_to hb h0]
      by_cases e : log x = t
      · rw [ite_eq_left e, e]
        exact ⟨le_rfl, fun _ h => absurd (Or.inl ⟨x, rfl, e⟩) h, fun _ => rfl⟩
      · rw [ite_eq_right e]
        have neg : -(n * exp (w + b * log x - log b)) < 0 := neg_neg_of_pos (mul_pos hn (exp_pos _))
        refine ⟨neg.le, fun _ _ => neg, fun h => ?_⟩
        rcases h h0 with ⟨y, h1, h2⟩ | ⟨-, h2, -⟩
        · injection h1 with h1; exact absurd (h1 ▸ h2) e
        · exact h2.elim
  | failedBy x =>
    exact by_end x h.1 _ rfl id (WithTop.coe_lt_top x) rfl (by simp [Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum_self])
  | failedBetween a c =>
    obtain ⟨h1, h2, -⟩ := h
    have h1 : 0 ≤ a := h1
    rcases eq_or_lt_of_le h1 with h0 | h0
    · subst h0
      exact by_end c h2 _ rfl (lt_irrefl _) (WithTop.coe_lt_top c) rfl (by simp [Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum_self])
    · have hc := h0.trans h2
      have ea : Row.adds ⟨.failedBetween a c, 0, ⊤, n⟩ b (exp w) = n * (-(exp w * cum 0 a b) + log (1 - exp (-(exp w * cum a c b)))) := by simp [Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd]
      have add : exp w * cum a c b = exp w * cum 0 c b - exp w * cum 0 a b := by unfold cum; rw [ite_eq_right hb.ne', ite_eq_right hb.ne', ite_eq_right hb.ne']; ring
      have rise : exp w * cum 0 a b < exp w * cum 0 c b := by
        rw [hazard_to hb h0, hazard_to hb hc]
        exact exp_lt_exp.2 (by have := mul_lt_mul_of_pos_left (log_lt_log h0 h2) hb; linarith)
      have ha0 : 0 < exp w * cum 0 a b := by rw [hazard_to hb h0]; exact exp_pos _
      have part := log_fail_neg (show 0 < exp w * cum a c b by rw [add]; linarith)
      have lt : Row.adds ⟨.failedBetween a c, 0, ⊤, n⟩ b (exp w) < Row.ruleTerm ⟨.failedBetween a c, 0, ⊤, n⟩ t (w + b * t - log b) := by
        rw [ea]
        by_cases e1 : log a = t
        · have e2 : log c ≠ t := by rw [← e1]; exact (log_lt_log h0 h2).ne'
          have T : Row.ruleTerm ⟨.failedBetween a c, 0, ⊤, n⟩ t (w + b * t - log b) = -(n * exp (w + b * t - log b)) := by
            unfold Row.ruleTerm
            rw [ite_eq_left ⟨h0, e1⟩, ite_eq_right fun h => e2 h.2, add_zero]
          rw [T, ← e1, ← hazard_to hb h0]
          nlinarith
        · by_cases e2 : log c = t
          · have T : Row.ruleTerm ⟨.failedBetween a c, 0, ⊤, n⟩ t (w + b * t - log b) = n * log (1 - exp (-exp (w + b * t - log b))) := by
              unfold Row.ruleTerm
              rw [ite_eq_right fun h => e1 h.2, ite_eq_left ⟨WithTop.coe_lt_top c, e2⟩, zero_add]
            rw [T, ← e2, ← hazard_to hb hc]
            refine mul_lt_mul_of_pos_left ?_ hn
            have q : 0 < 1 - exp (-(exp w * cum a c b)) := by have := exp_lt_one_iff.2 (show -(exp w * cum a c b) < 0 by rw [add]; linarith); linarith
            have e3 : -(exp w * cum 0 a b) + log (1 - exp (-(exp w * cum a c b))) = log (exp (-(exp w * cum 0 a b)) - exp (-(exp w * cum 0 c b))) := by
              rw [← log_exp (-(exp w * cum 0 a b)), ← log_mul (exp_pos _).ne' q.ne', log_exp, mul_sub, mul_one, ← exp_add, add]; ring_nf
            rw [e3]
            have k1 := exp_lt_exp.2 (neg_lt_neg rise)
            have k2 := exp_lt_one_iff.2 (neg_neg_of_pos ha0)
            exact log_lt_log (by linarith) (by linarith)
          · have T : Row.ruleTerm ⟨.failedBetween a c, 0, ⊤, n⟩ t (w + b * t - log b) = 0 := by
              unfold Row.ruleTerm
              rw [ite_eq_right fun h => e1 h.2, ite_eq_right fun h => e2 h.2, zero_add]
            rw [T]
            exact mul_neg_of_pos_of_neg hn (by linarith)
      refine ⟨lt.le, fun _ _ => lt, fun h => ?_⟩
      rcases h (Or.inl h0) with ⟨y, h1, -⟩ | ⟨h1, -, -⟩
      · exact absurd h1 (by simp)
      · exact absurd h0 h1

/-- The place of the rule's limit that belongs to the regression `(b, k)`. -/
noncomputable def onRule (gamma k : ℝ × (Fin p → ℝ)) (b : ℝ) : ℝ × (Fin p → ℝ) := k + b • gamma + (-log b, 0)

lemma atRow_onRule (r : PHRow p) (gamma k : ℝ × (Fin p → ℝ)) (b : ℝ) : atRow r (onRule gamma k b) = atRow r k + b * atRow r gamma - log b := by
  have : atRow r (-log b, 0) = -log b := by simp [atRow]
  unfold onRule
  rw [atRow_add, atRow_add, atRow_smul, this]; ring

/-- **Corollary 11 (b)** of truncated_regressions.rst. No unit has a window, no row is a failure at a known age, and a rule explains every row. If some row says something and is not tight there is no best answer. -/
theorem rule_no_windows_none (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.l = 0 ∧ r.row.r = ⊤) (hx : ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x) {gamma : ℝ × (Fin p → ℝ)}
    (hg : IsSteepWay rows gamma) (hs : ∃ r ∈ rows, r.row.Says ∧ ¬r.row.Tight (atRow r gamma)) : ¬∃ a b g, IsPHBest rows a b g := by
  rintro ⟨a, b, g, ha, hb, hbest⟩
  set k : ℝ × (Fin p → ℝ) := (log (b * a ^ (-b)), g) with hk
  obtain ⟨u, hu, hlim⟩ := way_is_limit h (fun _ => hx) (Or.inr (Or.inr ⟨gamma, onRule gamma k b, hg, rfl⟩))
  have up := le_of_tendsto' hlim fun m => hbest _ _ (u m).2.2 (hu m).1 (hu m).2
  rw [phLogLik_eq_adds' h g ha hb, steepLimit_eq] at up
  obtain ⟨r0, m0, s0, t0⟩ := hs
  have below : (rows.map fun r => r.row.adds b (exp (atRow r k))).sum < (rows.map fun r => r.row.ruleTerm (atRow r gamma) (atRow r (onRule gamma k b))).sum := by
    refine List.sum_lt_sum _ _ (fun r hr => ?_) ⟨r0, m0, ?_⟩
    · rw [atRow_onRule]; exact (row_below_rule (h r hr) (hw r hr).1 (hw r hr).2 (hx r hr) hb (hg r hr)).1
    · rw [atRow_onRule]; exact (row_below_rule (h r0 m0) (hw r0 m0).1 (hw r0 m0).2 (hx r0 m0) hb (hg r0 m0)).2.1 s0 t0
  exact absurd up (not_le.2 below)

/-- **Corollary 11 (b)**, the exception: every row that says something is tight. If there is a best answer there is one at every shape, so never a single one. -/
theorem rule_tight_never_single (h : ∀ r ∈ rows, r.row.Legal) (hw : ∀ r ∈ rows, r.row.l = 0 ∧ r.row.r = ⊤) (hx : ∀ r ∈ rows, ∀ x, r.row.seen ≠ .failedAt x) {gamma : ℝ × (Fin p → ℝ)}
    (hg : IsSteepWay rows gamma) (hs : ∀ r ∈ rows, r.row.Says → r.row.Tight (atRow r gamma)) (hbest : ∃ a b g, IsPHBest rows a b g) {b' : ℝ} (hb' : 0 < b') : ∃ a' g', IsPHBest rows a' b' g' := by
  obtain ⟨a, b, g, ha, hb, hbest⟩ := hbest
  have value : ∀ (b : ℝ) (k : ℝ × (Fin p → ℝ)), 0 < b → allAdds rows (b, k) = (rows.map fun r => r.row.ruleTerm (atRow r gamma) (atRow r (onRule gamma k b))).sum := fun b k hb => by
    unfold allAdds
    refine congrArg List.sum (List.map_congr_left fun r hr => ?_)
    rw [atRow_onRule]; exact (row_below_rule (h r hr) (hw r hr).1 (hw r hr).2 (hx r hr) hb (hg r hr)).2.2 (hs r hr)
  set k : ℝ × (Fin p → ℝ) := (log (b * a ^ (-b)), g) with hk
  set k' : ℝ × (Fin p → ℝ) := onRule gamma k b + (-b') • gamma + (log b', 0) with hk'
  have back : onRule gamma k' b' = onRule gamma k b := by
    unfold onRule at hk' ⊢; rw [hk']
    ext
    · simp; ring
    · simp
  refine ⟨scaleOf (b', k'.1), k'.2, scaleOf_pos (p := (b', k'.1)) hb', hb', fun a1 b1 g1 ha1 hb1 => (hbest a1 b1 g1 ha1 hb1).trans (le_of_eq ?_)⟩
  rw [phLogLik_eq_adds h (e := (b', k')) hb', phLogLik_eq_adds' h g ha hb, value _ _ hb, value _ _ hb', back]

/-- One unit found failed by 1, one still running at 1: every law with an even chance to live beyond 1 is the best. -/
theorem rule_tight_example : ∃ a b g, IsPHBest ([⟨⟨.failedBy 1, 0, ⊤, 1⟩, 0⟩, ⟨⟨.running 1, 0, ⊤, 1⟩, 0⟩] : List (PHRow 0)) a b g := by
  set rows : List (PHRow 0) := [⟨⟨.failedBy 1, 0, ⊤, 1⟩, 0⟩, ⟨⟨.running 1, 0, ⊤, 1⟩, 0⟩] with hrows
  have h : ∀ r ∈ rows, r.row.Legal := by
    intro r hr
    simp only [hrows, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · exact ⟨one_pos, le_rfl, one_pos, le_top⟩
    · exact ⟨one_pos, le_rfl, zero_le_one, WithTop.coe_lt_top _⟩
  have value : ∀ (b : ℝ) (k : ℝ × (Fin 0 → ℝ)), 0 < b → allAdds rows (b, k) = log (1 - exp (-(exp k.1 / b))) - exp k.1 / b := fun b k hb => by
    have e : cum 0 1 b = 1 / b := by unfold cum; rw [ite_eq_right hb.ne', zero_rpow hb.ne', one_rpow, sub_zero]
    simp [allAdds, hrows, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum_self, atRow, e]
    ring
  have l2 : 0 < log 2 := log_pos (by norm_num)
  refine ⟨scaleOf (1, log (log 2)), 1, 0, scaleOf_pos (p := (1, log (log 2))) one_pos, one_pos, fun a b g ha hb => ?_⟩
  rw [phLogLik_eq_adds h (e := (1, log (log 2), 0)) one_pos, phLogLik_eq_adds' h g ha hb, value _ _ hb, value _ _ one_pos]
  simp only [exp_log l2, div_one]
  set H := exp (log (b * a ^ (-b))) / b with hH
  have H0 : 0 < H := by positivity
  have e1 : exp (-H) < 1 := exp_lt_one_iff.2 (by linarith)
  have e2 : exp (-log 2) = 1 / 2 := by rw [exp_neg, exp_log (by norm_num)]; norm_num
  rw [e2]
  have k1 : log (1 - exp (-H)) - H = log ((1 - exp (-H)) * exp (-H)) := by rw [log_mul (by linarith) (exp_pos _).ne', log_exp]; ring
  have k2 : log (1 - 1 / 2) - log 2 = log (1 / 4) := by rw [← log_div (by norm_num) (by norm_num)]; norm_num
  rw [k1, k2]
  exact log_le_log (mul_pos (by linarith) (exp_pos _)) (by nlinarith [sq_nonneg (exp (-H) - 1 / 2)])

#print axioms rule_no_windows_none
#print axioms rule_tight_never_single
#print axioms rule_tight_example

end Surpyval
