import SurpyvalProofs.EveryLimit
import SurpyvalProofs.ThreePeaks

/-!
# A best answer, though the likelihood falls from the best law of the edge

Theorem 15 (c) of `docs/proofs/truncated_regressions.rst`. One sample, of units that all came late, with the logs of the ages 0, 2, 3, 4 and 5: 10 found failed by 5 that came at 0, 10 still running at 4 that came at 2, and one that failed
at 3 and came at 0. The slope with which the log-likelihood leaves the best law whose hazard is constant in the log of the age is below 0, and there is a best answer.
-/

open Real Set Filter Topology Matrix

namespace Surpyval

/-- The rows. The ages are `exp 0 = 1`, `exp 2`, `exp 3`, `exp 4` and `exp 5`. -/
noncomputable def edgeRows : List (PHRow 0) :=
  [⟨⟨.failedBy (exp 5), 1, ⊤, 10⟩, 0⟩, ⟨⟨.running (exp 4), exp 2, ⊤, 10⟩, 0⟩, ⟨⟨.failedAt (exp 3), 1, ⊤, 1⟩, 0⟩]

lemma edgeRows_legal : ∀ r ∈ edgeRows, r.row.Legal := by
  have e1 : ∀ x : ℝ, 0 < x → 1 < exp x := fun x hx => one_lt_exp_iff.2 hx
  intro r hr
  simp only [edgeRows, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl | rfl
  · exact ⟨by norm_num, zero_le_one, e1 5 (by norm_num), le_top⟩
  · exact ⟨by norm_num, (exp_pos _).le, exp_le_exp.2 (by norm_num), WithTop.coe_lt_top _⟩
  · exact ⟨by norm_num, zero_le_one, e1 3 (by norm_num), le_top⟩

lemma edgeRows_open : ∀ r ∈ edgeRows, r.row.r = ⊤ := by
  intro r hr
  simp only [edgeRows, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl | rfl <;> rfl

lemma edgeRows_late : ∀ r ∈ edgeRows, r.row.Says → 0 < r.row.l := by
  intro r hr _
  simp only [edgeRows, List.mem_cons, List.not_mem_nil, or_false] at hr
  rcases hr with rfl | rfl | rfl
  exacts [one_pos, exp_pos _, one_pos]

/-- No age explains every row: one failed at the log 3, and others were running at 4. -/
lemma edgeRows_no_rule : ¬RuleExplains edgeRows := by
  rintro ⟨c, kappa, h⟩
  have h1 := h _ (show (⟨⟨.failedAt (exp 3), 1, ⊤, 1⟩, 0⟩ : PHRow 0) ∈ edgeRows by simp [edgeRows])
  have h2 := h _ (show (⟨⟨.running (exp 4), exp 2, ⊤, 10⟩, 0⟩ : PHRow 0) ∈ edgeRows by simp [edgeRows])
  have h1 := h1.2 (WithTop.coe_lt_top _)
  have h2 := h2 (exp_lt_exp.2 (by norm_num))
  simp only at h1 h2
  have : exp 3 < exp 4 := exp_lt_exp.2 (by norm_num)
  linarith

lemma edgeRows_notSeparated : NotSeparated edgeRows := by
  intro c kappa h
  obtain ⟨h1, h2⟩ := h _ (show (⟨⟨.failedAt (exp 3), 1, ⊤, 1⟩, 0⟩ : PHRow 0) ∈ edgeRows by simp [edgeRows])
  have h1 := h1 (one_lt_exp_iff.2 (by norm_num))
  have h2 := h2 (WithTop.coe_lt_top _)
  simp only [dotProduct_zero, add_zero] at h1 h2
  exact ⟨le_antisymm h1 h2, Subsingleton.elim _ _⟩

/-- The page's `l` at the edge, for the hazard `h = exp c`, less the log of the age of the known failure. -/
lemma edgeRows_edge (c : ℝ) (kappa : Fin 0 → ℝ) : edgeAny edgeRows c kappa = 10 * log (1 - exp (-(5 * exp c))) - 20 * exp c + (c - 3) - 3 * exp c := by
  simp only [edgeAny, edgeRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.failed, Row.found, Row.last, Row.lived, dotProduct_zero, add_zero, log_exp, log_one, sub_zero, zero_mul, one_mul, mul_zero, zero_sub, sub_self, neg_zero, zero_add]
  rw [mul_comm (exp c) 5]; ring

/-- The page's `S`. -/
lemma edgeRows_slope (c : ℝ) (kappa : Fin 0 → ℝ) : slopeAny edgeRows c kappa = 3 + 25 * (5 * exp c / (exp (5 * exp c) - 1)) - 64.5 * exp c := by
  simp only [slopeAny, edgeRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, Row.failed, Row.found, Row.last, Row.lived, dotProduct_zero, add_zero, log_exp, log_one, sub_zero, zero_mul, one_mul, mul_zero, zero_sub, sub_self, zero_add]
  rw [mul_comm (exp c) 5]; ring

/-- There is a best law of the edge. -/
lemma edgeRows_has_edge : ∃ c, ∀ c' (kappa' : Fin 0 → ℝ), edgeAny edgeRows c' kappa' ≤ edgeAny edgeRows c 0 := by
  have fail : ∀ c : ℝ, log (1 - exp (-(5 * exp c))) ≤ 0 := fun c => by
    have h1 : exp (-(5 * exp c)) < 1 := exp_lt_one_iff.2 (by have := exp_pos c; linarith)
    exact log_nonpos (by linarith) (by linarith [exp_pos (-(5 * exp c))])
  have cont : ContinuousOn (fun c => edgeAny edgeRows c 0) (Icc (-20) 0) := by
    simp only [edgeRows_edge]
    have k0 : Continuous fun c : ℝ => 1 - exp (-(5 * exp c)) := continuous_const.sub (continuous_exp.comp (continuous_const.mul continuous_exp).neg)
    have k1 : Continuous fun c : ℝ => log (1 - exp (-(5 * exp c))) := k0.log fun c => by
      have h1 : exp (-(5 * exp c)) < 1 := exp_lt_one_iff.2 (by have := exp_pos c; linarith)
      linarith
    exact ((((continuous_const.mul k1).sub (continuous_const.mul continuous_exp)).add (continuous_id.sub continuous_const)).sub (continuous_const.mul continuous_exp)).continuousOn
  obtain ⟨c, hc, hmax⟩ := isCompact_Icc.exists_isMaxOn ⟨-1, by norm_num, by norm_num⟩ cont
  refine ⟨c, fun c' kappa' => ?_⟩
  by_cases hin : c' ∈ Icc (-20 : ℝ) 0
  · rw [Subsingleton.elim kappa' 0]; exact hmax hin
  · have h1 : (-20 : ℝ) ≤ edgeAny edgeRows (-1) 0 := by
      rw [edgeRows_edge]; dyadic_interval [prec := 60]
    have h2 : edgeAny edgeRows (-1) 0 ≤ edgeAny edgeRows c 0 := hmax ⟨by norm_num, by norm_num⟩
    refine le_trans ?_ (h1.trans h2)
    rw [edgeRows_edge]
    have f := fail c'
    have p := exp_pos c'
    rcases lt_or_ge c' (-20) with h | h
    · linarith
    · have : 0 < c' := by by_contra h0; exact hin ⟨h, not_lt.1 h0⟩
      have := add_one_le_exp c'
      linarith

/-- **Theorem 15 (c)** of truncated_regressions.rst: there is a best law of the edge, at each such law the slope is below 0, and there is a best answer. -/
theorem edge_falls_yet_best : (∃ c, ∀ c' (kappa' : Fin 0 → ℝ), edgeAny edgeRows c' kappa' ≤ edgeAny edgeRows c 0) ∧
    (∀ c (kappa : Fin 0 → ℝ), (∀ c' kappa', edgeAny edgeRows c' kappa' ≤ edgeAny edgeRows c kappa) → slopeAny edgeRows c kappa < 0) ∧ ∃ a b g, IsPHBest edgeRows a b g := by
  refine ⟨edgeRows_has_edge, fun c kappa hbest => ?_, ?_⟩
  · -- the slope in `c` is 0 there
    set h := exp c with hh
    have h0 : 0 < h := exp_pos c
    have e1 : exp (-(5 * h)) < 1 := exp_lt_one_iff.2 (by linarith)
    have E : exp (-(5 * h)) * exp (5 * h) = 1 := by rw [← exp_add]; simp
    have d : HasDerivAt (fun c => 10 * log (1 - exp (-(5 * exp c))) - 20 * exp c + (c - 3) - 3 * exp c) (10 * (5 * h / (exp (5 * h) - 1)) - 23 * h + 1) c := by
      have k1 := (((((hasDerivAt_exp c).const_mul 5).neg.exp).const_sub 1).log (by show (1 : ℝ) - exp (-(5 * exp c)) ≠ 0; rw [← hh]; linarith)).const_mul 10
      have k2 := ((k1.sub ((hasDerivAt_exp c).const_mul 20)).add ((hasDerivAt_id c).sub_const 3)).sub ((hasDerivAt_exp c).const_mul 3)
      refine k2.congr_deriv ?_
      have e2 : exp (5 * h) - 1 ≠ 0 := by have := one_lt_exp_iff.2 (show 0 < 5 * h by linarith); linarith
      have e3 : 1 - exp (-(5 * h)) ≠ 0 := by linarith
      simp only [Pi.neg_apply, ← hh]
      field_simp
      linear_combination (50 * h) * E
    have z : 10 * (5 * h / (exp (5 * h) - 1)) - 23 * h + 1 = 0 := by
      refine IsLocalMax.hasDerivAt_eq_zero (Eventually.of_forall fun c' => ?_) d
      have := hbest c' kappa
      rwa [edgeRows_edge, edgeRows_edge] at this
    rw [edgeRows_slope, ← hh]
    -- so the slope is `1/2 - 7 h`, and `h` is not small
    have big : 1 / 14 < h := by
      by_contra hn
      have hn := not_lt.1 hn
      have q : 1 - 5 * h ≤ 5 * h / (exp (5 * h) - 1) := by
        rw [le_div_iff₀ (by have := one_lt_exp_iff.2 (show 0 < 5 * h by linarith); linarith)]
        have := add_one_le_exp (-(5 * h))
        have p := exp_pos (5 * h)
        nlinarith
      linarith
    linarith
  · refine (ph_best_iff_reaches_edge edgeRows_legal edgeRows_open edgeRows_late edgeRows_no_rule edgeRows_notSeparated).2 ⟨scaleOf (3, log 9 - 15), 3, 0, scaleOf_pos (p := (3, log 9 - 15)) (by norm_num), by norm_num, fun c kappa => ?_⟩
    -- the edge
    have up : edgeAny edgeRows c kappa ≤ -13 := by
      rw [edgeRows_edge]
      set h := exp c with hh
      have h0 : 0 < h := exp_pos c
      have hc : c = log h := by rw [hh, log_exp]
      have k1 := log_le_sub_one_of_pos (show 0 < 3 * h by linarith)
      rw [log_mul (by norm_num) h0.ne'] at k1
      have e1 : exp (-(5 * h)) < 1 := exp_lt_one_iff.2 (by linarith)
      have k2 := log_le_sub_one_of_pos (show 0 < (1 - exp (-(5 * h))) * (7 / 5) by linarith)
      rw [log_mul (by linarith) (by norm_num)] at k2
      have k3 := log_le_sub_one_of_pos (show 0 < exp (-(5 * h)) * (7 / 2) by positivity)
      rw [log_mul (exp_pos _).ne' (by norm_num), log_exp] at k3
      have n : (13.3 : ℝ) ≤ 10 * log (7 / 5) + 4 * log (7 / 2) + log 3 + 4 := by dyadic_interval [prec := 60]
      rw [hc]; linarith
    refine up.trans ?_
    rw [phLogLik_eq_adds edgeRows_legal (e := (3, log 9 - 15, 0)) (by norm_num)]
    have p3 : ∀ x : ℝ, exp x ^ (3 : ℝ) = exp (3 * x) := fun x => by rw [← exp_mul, mul_comm]
    have k : ∀ r : PHRow 0, atRow r (log 9 - 15, 0) = log 9 - 15 := fun r => by simp [atRow]
    simp only [allAdds, edgeRows, List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, k, Row.adds, Row.exact, Row.aliveAt, Row.goneBy, onEnd, cum, exp_sub, exp_log (show (0 : ℝ) < 9 by norm_num), log_exp, p3, one_rpow, ite_eq_right (show (3 : ℝ) ≠ 0 by norm_num)]
    dyadic_interval [prec := 80]

#print axioms edge_falls_yet_best

end Surpyval
