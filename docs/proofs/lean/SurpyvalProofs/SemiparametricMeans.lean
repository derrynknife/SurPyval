import SurpyvalProofs.SemiparametricIntervals

/-!
# Hazards between two others: the inequalities behind the general concave case

For **Theorem 3** of `docs/proofs/semiparametric.rst` (`SemiparametricCauses.lean`). A function of hazards is concave in their logs if, at the point between two others, it is at least the weighted mean; there the hazards are the weighted geometric means `gm t a b = a ^ (1 - t) * b ^ t`. Hazards of 0 are allowed, for which the log is `-∞`.

* `alive_between`: the chance to run through steps;
* `range_between`: the chance of an interval in one run, kind (i);
* `share_between`: the share of a cause, kind (iii);
* `first_between`: the chance to fail of a cause in a step in which all causes start a run, kind (ii).
-/

open Real Finset

namespace Surpyval.SemiparametricMeans

open GeneralLogConcave

/-- The weighted geometric mean. -/
noncomputable def gm (t a b : ℝ) : ℝ := a ^ (1 - t) * b ^ t

variable {t a b c d : ℝ}

lemma gm_nonneg (ha : 0 ≤ a) (hb : 0 ≤ b) : 0 ≤ gm t a b := mul_nonneg (rpow_nonneg ha _) (rpow_nonneg hb _)

lemma gm_pos (ha : 0 < a) (hb : 0 < b) : 0 < gm t a b := mul_pos (rpow_pos_of_pos ha _) (rpow_pos_of_pos hb _)

lemma gm_zero_left (h1 : t < 1) : gm t 0 b = 0 := by rw [gm, zero_rpow (by linarith), zero_mul]

lemma gm_zero_right (h0 : 0 < t) : gm t a 0 = 0 := by rw [gm, zero_rpow (by linarith), mul_zero]

lemma gm_mul (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) : gm t (a * c) (b * d) = gm t a b * gm t c d := by
  unfold gm; rw [mul_rpow ha hc, mul_rpow hb hd]; ring

lemma gm_self (ha : 0 < a) : gm t a a = a := by unfold gm; rw [← rpow_add ha]; simp

lemma gm_mono (h0 : 0 ≤ t) (h1 : t ≤ 1) (ha : 0 ≤ a) (hb : 0 ≤ b) (h : a ≤ c) (h' : b ≤ d) : gm t a b ≤ gm t c d :=
  mul_le_mul (rpow_le_rpow ha h (by linarith)) (rpow_le_rpow hb h' h0) (rpow_nonneg hb _) (rpow_nonneg (ha.trans h) _)

/-- The geometric mean is at most the arithmetic one. -/
lemma gm_le (h0 : 0 ≤ t) (h1 : t ≤ 1) (ha : 0 ≤ a) (hb : 0 ≤ b) : gm t a b ≤ (1 - t) * a + t * b :=
  geom_mean_le_arith_mean2_weighted (by linarith) h0 ha hb (by ring)

lemma gm_exp (x y : ℝ) : gm t (exp x) (exp y) = exp ((1 - t) * x + t * y) := by
  unfold gm; rw [← exp_mul, ← exp_mul, ← exp_add]; congr 1; ring

lemma log_gm (ha : 0 < a) (hb : 0 < b) : log (gm t a b) = (1 - t) * log a + t * log b := by
  unfold gm; rw [log_mul (rpow_pos_of_pos ha _).ne' (rpow_pos_of_pos hb _).ne', log_rpow ha, log_rpow hb]

lemma gm_div (ha : 0 ≤ a) (hb : 0 ≤ b) (hc : 0 ≤ c) (hd : 0 ≤ d) : gm t (a / c) (b / d) = gm t a b / gm t c d := by
  unfold gm; rw [div_rpow ha hc, div_rpow hb hd]; ring

/-- The sum of the geometric means is at most the mean of the sums. -/
lemma sum_gm {κ : Type*} (s : Finset κ) (f g : κ → ℝ) (h0 : 0 < t) (h1 : t < 1) (hf : ∀ k ∈ s, 0 ≤ f k) (hg : ∀ k ∈ s, 0 ≤ g k) :
    ∑ k ∈ s, gm t (f k) (g k) ≤ gm t (∑ k ∈ s, f k) (∑ k ∈ s, g k) := by
  set F := ∑ k ∈ s, f k
  set G := ∑ k ∈ s, g k
  have F0 : 0 ≤ F := sum_nonneg hf
  have G0 : 0 ≤ G := sum_nonneg hg
  rcases F0.eq_or_lt with hF | hF
  · have : ∀ k ∈ s, f k = 0 := (sum_eq_zero_iff_of_nonneg hf).1 hF.symm
    rw [sum_eq_zero fun k hk => by rw [this k hk, gm_zero_left h1]]; exact gm_nonneg F0 G0
  rcases G0.eq_or_lt with hG | hG
  · have : ∀ k ∈ s, g k = 0 := (sum_eq_zero_iff_of_nonneg hg).1 hG.symm
    rw [sum_eq_zero fun k hk => by rw [this k hk, gm_zero_right h0]]; exact gm_nonneg F0 G0
  have key : ∑ k ∈ s, gm t (f k) (g k) / gm t F G ≤ 1 := by
    calc ∑ k ∈ s, gm t (f k) (g k) / gm t F G ≤ ∑ k ∈ s, ((1 - t) * (f k / F) + t * (g k / G)) := sum_le_sum fun k hk => by
          rw [← gm_div (hf k hk) (hg k hk) F0 G0]
          exact gm_le h0.le h1.le (div_nonneg (hf k hk) F0) (div_nonneg (hg k hk) G0)
      _ = 1 := by
          rw [sum_add_distrib, ← mul_sum, ← mul_sum, ← sum_div, ← sum_div]
          change (1 - t) * (F / F) + t * (G / G) = 1
          rw [div_self hF.ne', div_self hG.ne']; ring
  rwa [← sum_div, div_le_one (gm_pos hF hG)] at key

/-- To run through steps: the chances are the exponentials of minus the hazards. -/
lemma alive_between {A B R : ℝ} (h : R ≤ (1 - t) * A + t * B) : gm t (exp (-A)) (exp (-B)) ≤ exp (-R) := by
  rw [gm_exp]; exact exp_le_exp.2 (by linarith)

/-- An interval in one run: from the hazard `P` gathered before it to the hazard `Q` after it. -/
lemma range_between (h0 : 0 < t) (h1 : t < 1) {P Q P' Q' : ℝ} (hP : 0 ≤ P) (hPQ : P ≤ Q) (hP' : 0 ≤ P') (hPQ' : P' ≤ Q') :
    gm t (exp (-P) - exp (-Q)) (exp (-P') - exp (-Q')) ≤ exp (-gm t P P') - exp (-gm t Q Q') := by
  have m1 : gm t P P' ≤ gm t Q Q' := gm_mono h0.le h1.le hP hP' hPQ hPQ'
  have nn : 0 ≤ exp (-gm t P P') - exp (-gm t Q Q') := sub_nonneg.2 (exp_le_exp.2 (neg_le_neg m1))
  rcases hPQ.eq_or_lt with h | h
  · rw [h, sub_self, gm_zero_left h1]; rw [h] at nn; exact nn
  rcases hPQ'.eq_or_lt with h' | h'
  · rw [h', sub_self, gm_zero_right h0]; rw [h'] at nn; exact nn
  have Q0 : 0 < Q := hP.trans_lt h
  have Q0' : 0 < Q' := hP'.trans_lt h'
  have d1 : 0 < exp (-P) - exp (-Q) := sub_pos.2 (exp_lt_exp.2 (neg_lt_neg h))
  have d2 : 0 < exp (-P') - exp (-Q') := sub_pos.2 (exp_lt_exp.2 (neg_lt_neg h'))
  have eQ : exp ((1 - t) * log Q + t * log Q') = gm t Q Q' := by rw [← gm_exp, exp_log Q0, exp_log Q0']
  by_cases hp : 0 < P ∧ 0 < P'
  · have eP : exp ((1 - t) * log P + t * log P') = gm t P P' := by rw [← gm_exp, exp_log hp.1, exp_log hp.2]
    have := (sev_law.log_range_strictConcave sev_slope_falls).concaveOn.2 (x := (log P, log Q)) (log_lt_log hp.1 h) (y := (log P', log Q')) (log_lt_log hp.2 h')
      (sub_nonneg.2 h1.le) h0.le (by ring)
    have m2 : (1 - t) * log P + t * log P' < (1 - t) * log Q + t * log Q' := by
      have a1 := mul_lt_mul_of_pos_left (log_lt_log hp.1 h) (sub_pos.2 h1)
      have a2 := mul_lt_mul_of_pos_left (log_lt_log hp.2 h') h0
      linarith
    have m3 : gm t P P' < gm t Q Q' := by rw [← eP, ← eQ]; exact exp_lt_exp.2 m2
    simp only [smul_eq_mul, Prod.smul_mk, Prod.mk_add_mk, exp_log hp.1, exp_log hp.2, exp_log Q0, exp_log Q0', eP, eQ, sub_sub_sub_cancel_left] at this
    rw [← log_le_log_iff (gm_pos d1 d2) (sub_pos.2 (exp_lt_exp.2 (neg_lt_neg m3))), log_gm d1 d2]
    exact this
  · -- nothing was gathered before the interval, at one of the two
    have e0 : gm t P P' = 0 := by
      rcases not_and_or.1 hp with hz | hz
      · rw [le_antisymm (not_lt.1 hz) hP, gm_zero_left h1]
      · rw [le_antisymm (not_lt.1 hz) hP', gm_zero_right h0]
    have this := sev_law.log_below_concave.2 (Set.mem_univ (log Q)) (Set.mem_univ (log Q')) (sub_nonneg.2 h1.le) h0.le (by ring)
    simp only [smul_eq_mul, exp_log Q0, exp_log Q0', eQ] at this
    have f1 : ∀ {q : ℝ}, 0 < q → 0 < 1 - exp (-q) := fun hq => sub_pos.2 (by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 hq))
    have up : gm t (exp (-P) - exp (-Q)) (exp (-P') - exp (-Q')) ≤ gm t (1 - exp (-Q)) (1 - exp (-Q')) :=
      gm_mono h0.le h1.le d1.le d2.le (by linarith [exp_le_one_iff.2 (neg_nonpos.2 hP)]) (by linarith [exp_le_one_iff.2 (neg_nonpos.2 hP')])
    rw [e0, neg_zero, exp_zero]
    refine up.trans ?_
    rw [← log_le_log_iff (gm_pos (f1 Q0) (f1 Q0')) (f1 (gm_pos Q0 Q0')), log_gm (f1 Q0) (f1 Q0')]
    exact this

/-- The share `u / L` of a cause, `L` the sum of all causes' hazards. -/
lemma share_between (h0 : 0 < t) (h1 : t < 1) {u L u' L' M : ℝ} (hu : 0 ≤ u) (hL : u ≤ L) (hu' : 0 ≤ u') (hL' : u' ≤ L') (hM0 : gm t u u' ≤ M) (hM : M ≤ gm t L L') :
    gm t (u / L) (u' / L') ≤ gm t u u' / M := by
  have L0 := hu.trans hL
  have L0' := hu'.trans hL'
  have g0 := gm_nonneg (t := t) hu hu'
  rw [gm_div hu hu' L0 L0']
  rcases hu.eq_or_lt with h | h
  · rw [← h, gm_zero_left h1]; simp
  rcases hu'.eq_or_lt with h' | h'
  · rw [← h', gm_zero_right h0]; simp
  exact div_le_div_of_nonneg_left g0 ((gm_pos h h').trans_le hM0) hM

/-- `(1 - exp (-l)) / l` falls. -/
lemma mean_falls {l l' : ℝ} (hl : 0 < l) (h : l ≤ l') : (1 - exp (-l')) / l' ≤ (1 - exp (-l)) / l := by
  have hl' := hl.trans_le h
  have := convexOn_exp.2 (Set.mem_univ (-l')) (Set.mem_univ 0) (div_nonneg hl.le hl'.le) (sub_nonneg.2 ((div_le_one hl').2 h)) (by ring)
  simp only [smul_eq_mul, mul_zero, add_zero, exp_zero, mul_one] at this
  rw [show l / l' * -l' = -l by field_simp] at this
  rw [div_le_div_iff₀ hl' hl]
  have h2 := mul_le_mul_of_nonneg_right this hl'.le
  have h3 : (l / l' * exp (-l') + (1 - l / l')) * l' = l * exp (-l') + (l' - l) := by field_simp
  rw [h3] at h2; linarith

/-- The chance to fail of a cause in a step in which every cause that may strike starts a run. -/
lemma first_between (h0 : 0 < t) (h1 : t < 1) {u L u' L' M : ℝ} (hu : 0 ≤ u) (hL : u ≤ L) (hu' : 0 ≤ u') (hL' : u' ≤ L') (hM0 : gm t u u' ≤ M) (hM : M ≤ gm t L L') :
    gm t (u / L * (1 - exp (-L))) (u' / L' * (1 - exp (-L'))) ≤ gm t u u' / M * (1 - exp (-M)) := by
  have M0 : 0 ≤ M := (gm_nonneg hu hu').trans hM0
  have nn : 0 ≤ gm t u u' / M * (1 - exp (-M)) := mul_nonneg (div_nonneg (gm_nonneg hu hu') M0) (sub_nonneg.2 (exp_le_one_iff.2 (neg_nonpos.2 M0)))
  rcases hu.eq_or_lt with h | h
  · rw [← h, zero_div, zero_mul, gm_zero_left h1, gm_zero_left h1]; simp
  rcases hu'.eq_or_lt with h' | h'
  · rw [← h', zero_div, zero_mul, gm_zero_right h0, gm_zero_right h0]; simp
  have L0 := h.trans_le hL
  have L0' := h'.trans_le hL'
  have Mp := (gm_pos (t := t) h h').trans_le hM0
  have f1 : ∀ {q : ℝ}, 0 < q → 0 < 1 - exp (-q) := fun hq => sub_pos.2 (by rw [← exp_zero]; exact exp_lt_exp.2 (neg_lt_zero.2 hq))
  have G0 := gm_pos (t := t) L0 L0'
  -- the chance to fail at all, at the geometric mean of the sums
  have k1 : gm t (1 - exp (-L)) (1 - exp (-L')) ≤ 1 - exp (-gm t L L') := by
    have := range_between h0 h1 le_rfl L0.le le_rfl L0'.le
    rwa [gm_zero_left h1, neg_zero, exp_zero] at this
  have k2 := mean_falls Mp hM
  have e1 : gm t (u / L * (1 - exp (-L))) (u' / L' * (1 - exp (-L'))) = gm t u u' * (gm t (1 - exp (-L)) (1 - exp (-L')) / gm t L L') := by
    rw [gm_mul (div_nonneg hu L0.le) (div_nonneg hu' L0'.le) (f1 L0).le (f1 L0').le, gm_div hu hu' L0.le L0'.le]; ring
  rw [e1, show gm t u u' / M * (1 - exp (-M)) = gm t u u' * ((1 - exp (-M)) / M) by ring]
  exact mul_le_mul_of_nonneg_left ((div_le_div_of_nonneg_right k1 G0.le).trans k2) (gm_nonneg hu hu')

end Surpyval.SemiparametricMeans
