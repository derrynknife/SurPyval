import SurpyvalProofs.LateEnds

/-!
# No two ends from the numbers of units alone

Theorem 4 of `docs/proofs/direct_method_its_cost.rst`: with late entry `b* M` is not bounded by any function of the number of units, not even for two units.
-/

open Real Set

namespace Surpyval.DirectCost

/-- One unit, watched from the start, fails at the log age 0; another is watched from the log age `M - d` to `M` and is running then. -/
noncomputable def twoUnits (M d : ℝ) : List Row := [⟨.failedAt 1, 0, ⊤, 1⟩, ⟨.running (exp M), exp (M - d), ⊤, 1⟩]

/-- `psiOf` rises between two places from 0 on by at most the distance times the slope at the higher one. -/
lemma psiOf_rise {v w : ℝ} (hv : 0 ≤ v) (hvw : v ≤ w) : psiOf w - psiOf v ≤ (w - v) * (w * exp w) := by
  rcases hvw.eq_or_lt with e | hlt
  · subst e; simp
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope psiOf (fun v => v * exp v) hlt (fun x _ => (hasDeriv_psiOf x).continuousAt.continuousWithinAt) (fun x _ => hasDeriv_psiOf x)
  have hw : 0 < w - v := by linarith
  rw [eq_div_iff hw.ne'] at e
  rw [← e, mul_comm]
  refine mul_le_mul_of_nonneg_left ?_ hw.le
  exact mul_le_mul hc.2.le (exp_le_exp.mpr hc.2.le) (exp_pos _).le (by linarith)

variable {M d : ℝ}

lemma twoUnits_facts (hM : 0 < M) (hd : 0 < d) : (∀ row ∈ twoUnits M d, row.Legal) ∧ (∀ row ∈ twoUnits M d, row.Followed) ∧
    (∃ row ∈ twoUnits M d, ∃ x, row.seen = .failedAt x) ∧ SomeFromStart (twoUnits M d) ∧ meanLogAge (twoUnits M d) = 0 ∧ ¬OneAgeExplains (twoUnits M d) := by
  refine ⟨?_, ?_, ⟨_, List.mem_cons_self, 1, rfl⟩, ⟨_, List.mem_cons_self, trivial, rfl⟩, ?_, ?_⟩
  · intro row hr
    simp only [twoUnits, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · exact ⟨one_pos, le_rfl, one_pos, le_top⟩
    · exact ⟨one_pos, (exp_pos _).le, exp_le_exp.mpr (by linarith), WithTop.coe_lt_top _⟩
  · intro row hr
    simp only [twoUnits, List.mem_cons, List.not_mem_nil, or_false] at hr
    rcases hr with rfl | rfl
    · exact ⟨rfl, 1, Or.inl rfl⟩
    · exact ⟨rfl, _, Or.inr rfl⟩
  · simp [twoUnits, meanLogAge, Row.failed, Row.last]
  · rintro ⟨t, -, ht⟩
    have h1 := ht _ List.mem_cons_self
    have h2 := ht ⟨.running (exp M), exp (M - d), ⊤, 1⟩ (List.mem_cons_of_mem _ List.mem_cons_self)
    have k1 : t ≤ 1 := h1.2 (WithTop.coe_lt_top _)
    have k2 : exp M ≤ t := h2 (exp_lt_exp.mpr (by linarith))
    linarith [one_lt_exp_iff.mpr hM]

/-- **Theorem 4**, the example: these data have a best shape `b`, and `V = b M` is above 0 with `V + 2 log V ≥ log (M / d)`. -/
theorem two_units_far (hM : 0 < M) (hd : 0 < d) (hdM : d ≤ M) : ∃ a b, IsBest (twoUnits M d) a b ∧ 0 < b * M ∧ log (M / d) ≤ b * M + 2 * log (b * M) := by
  obtain ⟨h, hf, hD, hs, hm, hn⟩ := twoUnits_facts hM hd
  obtain ⟨a, b, hbest⟩ := (best_iff_from_start h hf hD hs).mpr hn
  obtain ⟨hb, hroot⟩ := (late_shape_iff h hf hD b).mp ⟨a, hbest⟩
  refine ⟨a, b, hbest, mul_pos hb hM, ?_⟩
  have e := lateF_sum h hf hD hb
  rw [hroot, zero_mul, hm] at e
  have p : exp (b * 0) / b ^ 2 ≠ 0 := by positivity
  have z := (mul_eq_zero.mp e.symm).resolve_left p
  have z' : psiOf (b * M) - psiOf (b * (M - d)) = 1 := by
    simp [twoUnits, ageAdds, Row.last, (exp_pos _).ne', psiOf] at z
    unfold psiOf; linarith
  have up := psiOf_rise (v := b * (M - d)) (w := b * M) (mul_nonneg hb.le (by linarith)) (mul_le_mul_of_nonneg_left (by linarith) hb.le)
  rw [z'] at up
  set V := b * M with hV
  have hV0 : 0 < V := mul_pos hb hM
  have k : M / d ≤ V ^ 2 * exp V := by
    rw [div_le_iff₀ hd]
    have : (V - b * (M - d)) = V * d / M := by rw [hV]; field_simp; ring
    rw [this, div_mul_eq_mul_div, le_div_iff₀ hM] at up
    linarith
  have := log_le_log (div_pos hM hd) k
  rw [log_mul (by positivity) (exp_pos _).ne', log_exp, log_pow] at this
  push_cast at this; linarith

/-- **Theorem 4.** For every number `K` there are data of two units, one of them watched from the start, with a best shape `b` and `b M > K`, `M` the largest log age less the mean one of the failures. So no
number that is worked out from the numbers of units alone is at least `b* M` for all data. -/
theorem no_end_from_counts (K : ℝ) : ∃ M d a b, 0 < M ∧ 0 < d ∧ d ≤ M ∧ IsBest (twoUnits M d) a b ∧ K < b * M := by
  set K' := max K 1 with hK'
  have h1 : 1 ≤ K' := le_max_right _ _
  have l0 : 0 ≤ log K' := log_nonneg h1
  obtain ⟨a, b, hbest, hV, hle⟩ := two_units_far (M := 1) (d := exp (-(K' + 2 * log K' + 1))) one_pos (exp_pos _) (exp_le_one_iff.mpr (by linarith))
  refine ⟨1, _, a, b, one_pos, exp_pos _, exp_le_one_iff.mpr (by linarith), hbest, (le_max_left K 1).trans_lt ?_⟩
  by_contra hcon
  have hcon := not_lt.mp hcon
  have := log_le_log hV hcon
  rw [one_div, ← exp_neg, neg_neg, log_exp] at hle
  linarith

end Surpyval.DirectCost

#print axioms Surpyval.DirectCost.two_units_far
#print axioms Surpyval.DirectCost.no_end_from_counts
