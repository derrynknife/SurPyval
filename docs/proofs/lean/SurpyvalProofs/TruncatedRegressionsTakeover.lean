import SurpyvalProofs.TruncatedRegressionsEveryLogistic
import SurpyvalProofs.TruncatedRegressionsEdgeBest

/-!
# Failures in every group, and no best answer

Corollary 12 of `docs/proofs/truncated_regressions.rst`. In one group ten units were taken over at the age 10; nine failed at 11 and one at 1000. In the other ten were taken over at 20; nine failed at
22 and one at 2000. Neither a LogNormal nor a LogLogistic accelerated failure time regression has a best answer, though no rule explains every row.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

/-- The rows, in the logs of the ages: taken over at `l`, failed at `s`, `n` units. -/
noncomputable def takeover : Fin 4 → LineRow
  | 0 => ⟨.at (log 11), (log 10 : ℝ), ⊤, 9⟩
  | 1 => ⟨.at (log 1000), (log 10 : ℝ), ⊤, 1⟩
  | 2 => ⟨.at (log 22), (log 20 : ℝ), ⊤, 9⟩
  | 3 => ⟨.at (log 2000), (log 20 : ℝ), ⊤, 1⟩

/-- The covariates: 1, and whether the unit is of the second group. -/
def takeoverX : Fin 4 → Fin 2 → ℝ
  | 0 => ![1, 0]
  | 1 => ![1, 0]
  | 2 => ![1, 1]
  | 3 => ![1, 1]

/-- The logs of the ages over the age at the takeover: `q` for nine units of each group, `m` for one, and their sum. -/
noncomputable def tq : ℝ := log 11 - log 10
noncomputable def tm : ℝ := log 100
noncomputable def tT : ℝ := 9 * tq + tm

lemma takeover_logs : log 22 = log 20 + tq ∧ log 11 = log 10 + tq ∧ log 1000 = log 10 + tm ∧ log 2000 = log 20 + tm := by
  refine ⟨?_, by unfold tq; ring, ?_, ?_⟩
  · rw [show (22 : ℝ) = 2 * 11 by norm_num, show (20 : ℝ) = 2 * 10 by norm_num, log_mul (by norm_num) (by norm_num), log_mul (by norm_num) (by norm_num)]; unfold tq; ring
  · rw [show (1000 : ℝ) = 10 * 100 by norm_num, log_mul (by norm_num) (by norm_num)]; rfl
  · rw [show (2000 : ℝ) = 20 * 100 by norm_num, log_mul (by norm_num) (by norm_num)]; rfl

/-- What is needed of the numbers. -/
lemma takeover_numbers : 0 < tq ∧ tq ≤ 1 / 10 ∧ 4.15 < tm ∧ tm < 4.86 := by
  have l2 := log_two_gt_d9
  have l2' := log_two_lt_d9
  have e : tq = log (11 / 10) := by unfold tq; rw [log_div (by norm_num) (by norm_num)]
  refine ⟨by rw [e]; exact log_pos (by norm_num), by rw [e]; have := log_le_sub_one_of_pos (show (0 : ℝ) < 11 / 10 by norm_num); linarith, ?_, ?_⟩
  · have : log (2 ^ 6) < tm := log_lt_log (by norm_num) (by norm_num)
    rw [log_pow] at this; push_cast at this; linarith
  · have : tm < log (2 ^ 7) := log_lt_log (by norm_num) (by norm_num)
    rw [log_pow] at this; push_cast at this; linarith

lemma takeover_legal : ∀ i, (takeover i).Legal := by
  obtain ⟨-, e1, e2, e3⟩ := takeover_logs
  obtain ⟨q0, -, m0, -⟩ := takeover_numbers
  intro i
  fin_cases i
  · exact ⟨by norm_num [takeover], EReal.coe_lt_coe_iff.2 (log_lt_log (by norm_num) (by norm_num)), le_top⟩
  · exact ⟨by norm_num [takeover], EReal.coe_lt_coe_iff.2 (log_lt_log (by norm_num) (by norm_num)), le_top⟩
  · exact ⟨by norm_num [takeover], EReal.coe_lt_coe_iff.2 (log_lt_log (by norm_num) (by norm_num)), le_top⟩
  · exact ⟨by norm_num [takeover], EReal.coe_lt_coe_iff.2 (log_lt_log (by norm_num) (by norm_num)), le_top⟩

lemma takeover_exact : ∀ i, Exact (takeover i) := by
  intro i; fin_cases i
  exacts [⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩, ⟨_, rfl⟩]

lemma takeover_at (y : Fin 2 → ℝ) : takeoverX 0 ⬝ᵥ y = y 0 ∧ takeoverX 1 ⬝ᵥ y = y 0 ∧ takeoverX 2 ⬝ᵥ y = y 0 + y 1 ∧ takeoverX 3 ⬝ᵥ y = y 0 + y 1 := by
  simp [takeoverX, dotProduct, Fin.sum_univ_two]

lemma takeover_rank : LawFullRank takeoverX := fun κ h => by
  obtain ⟨e0, -, e2, -⟩ := takeover_at κ
  have h0 := h 0; have h2 := h 2
  rw [e0] at h0; rw [e2] at h2
  funext j; fin_cases j
  · exact h0
  · show κ 1 = 0; linarith

/-- No rule explains every row: two units of one group failed at two ages. -/
lemma takeover_no_rule : ¬∃ γ, RuleExplains takeover takeoverX γ := by
  rintro ⟨γ, h⟩
  obtain ⟨e0, e1, -, -⟩ := takeover_at γ
  have h0 := (h 0).2 (EReal.coe_lt_top _)
  have h1 := (h 1).1
  rw [e0] at h0; rw [e1] at h1
  have : log 11 < log 1000 := log_lt_log (by norm_num) (by norm_num)
  change _ ≤ log 11 at h0; change log 1000 ≤ _ at h1
  linarith

/-! ## The normal law -/

/-- The exponential law from `a ≥ 0` on: its integral and the means of `v` and `v²/2`. -/
lemma exp_from {a H : ℝ} (ha : 0 ≤ a) (hH : 0 < H) : ((H, 0) : ℝ × ℝ) ∈ There (a : EReal) ⊤ ∧ meanV a ⊤ (H, 0) = a + 1 / H ∧ meanSq a ⊤ (H, 0) = (a ^ 2 + 2 * a / H + 2 / H ^ 2) / 2 := by
  have e : ages (a : EReal) ⊤ = Ioi a := by ext v; simp [ages]
  have ex : ∀ v, expo (H, 0) v = -(H * v) := fun v => by simp [expo]
  have th : ((H, 0) : ℝ × ℝ) ∈ There (a : EReal) ⊤ := by
    show IntegrableOn (fun v => exp (expo (H, 0) v)) _ volume
    rw [e]; simp only [ex]
    exact (integrableOn_exp_mul_Ioi (show -H < 0 by linarith) a).congr (Eventually.of_forall fun v => by simp only; ring_nf)
  -- powers fall against the exponential
  have t0 : Tendsto (fun v : ℝ => exp (-(H * v))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop hH)
  have tn : ∀ n : ℕ, Tendsto (fun v : ℝ => v ^ n * exp (-(H * v))) atTop (𝓝 0) := fun n => by
    have := (tendsto_pow_mul_exp_neg_atTop_nhds_zero n).comp (tendsto_id.const_mul_atTop hH)
    have k := this.const_mul ((1 / H) ^ n)
    rw [mul_zero] at k
    refine k.congr fun v => ?_
    simp only [Function.comp, id]
    rw [mul_pow, ← mul_assoc, ← mul_assoc, ← mul_pow]
    rw [one_div, inv_mul_cancel₀ hH.ne', one_pow, one_mul]
  have dE : ∀ v : ℝ, HasDerivAt (fun v => exp (-(H * v))) (-H * exp (-(H * v))) v := fun v => by
    have := ((hasDerivAt_id v).const_mul H).neg.exp
    exact this.congr_deriv (by simp only [id, Pi.neg_apply]; ring)
  have I0 : ∫ v in Ioi a, exp (-(H * v)) = exp (-(H * a)) / H := by
    have d : ∀ v ∈ Ici a, HasDerivAt (fun v => -(1 / H) * exp (-(H * v))) (exp (-(H * v))) v := fun v _ => ((dE v).const_mul _).congr_deriv (by field_simp)
    rw [integral_Ioi_of_hasDerivAt_of_nonneg' d (fun v _ => (exp_pos _).le) (by simpa using t0.const_mul (-(1 / H)))]; ring
  have I1 : ∫ v in Ioi a, v * exp (-(H * v)) = (a / H + 1 / H ^ 2) * exp (-(H * a)) := by
    have d : ∀ v ∈ Ici a, HasDerivAt (fun v => -(v / H + 1 / H ^ 2) * exp (-(H * v))) (v * exp (-(H * v))) v := fun v _ => by
      have := ((((hasDerivAt_id v).div_const H).add_const (1 / H ^ 2)).neg).mul (dE v)
      refine this.congr_deriv ?_
      simp only [id, Pi.neg_apply]; field_simp; ring
    have l : Tendsto (fun v => -(v / H + 1 / H ^ 2) * exp (-(H * v))) atTop (𝓝 0) := by
      have := ((tn 1).const_mul (-(1 / H))).add (t0.const_mul (-(1 / H ^ 2)))
      simp only [mul_zero, add_zero] at this
      exact this.congr fun v => by ring
    rw [integral_Ioi_of_hasDerivAt_of_nonneg' d (fun v hv => mul_nonneg (ha.trans (mem_Ioi.1 hv).le) (exp_pos _).le) l]; ring
  have I2 : ∫ v in Ioi a, v ^ 2 / 2 * exp (-(H * v)) = (a ^ 2 / (2 * H) + a / H ^ 2 + 1 / H ^ 3) * exp (-(H * a)) := by
    have d : ∀ v ∈ Ici a, HasDerivAt (fun v => -(v ^ 2 / (2 * H) + v / H ^ 2 + 1 / H ^ 3) * exp (-(H * v))) (v ^ 2 / 2 * exp (-(H * v))) v := fun v _ => by
      have := ((((hasDerivAt_pow 2 v).div_const (2 * H)).add ((hasDerivAt_id v).div_const (H ^ 2))).add_const (1 / H ^ 3)).neg.mul (dE v)
      refine this.congr_deriv ?_
      simp only [id, Pi.neg_apply, Pi.add_apply]; push_cast; field_simp; ring
    have l : Tendsto (fun v => -(v ^ 2 / (2 * H) + v / H ^ 2 + 1 / H ^ 3) * exp (-(H * v))) atTop (𝓝 0) := by
      have := (((tn 2).const_mul (-(1 / (2 * H)))).add ((tn 1).const_mul (-(1 / H ^ 2)))).add (t0.const_mul (-(1 / H ^ 3)))
      simp only [mul_zero, add_zero] at this
      exact this.congr fun v => by ring
    rw [integral_Ioi_of_hasDerivAt_of_nonneg' d (fun v _ => mul_nonneg (by positivity) (exp_pos _).le) l]; ring
  have W : whole a ⊤ (H, 0) = exp (-(H * a)) / H := by unfold whole; rw [e]; simp only [ex]; exact I0
  have p := exp_pos (-(H * a))
  refine ⟨th, ?_, ?_⟩
  · rw [meanV, W, e]; simp only [ex]; rw [I1]; field_simp
  · rw [meanSq, W, e]; simp only [ex]; rw [I2]; field_simp

/-- **Corollary 12** of truncated_regressions.rst, the LogNormal: no best answer. -/
theorem takeover_lognormal_none : ¬∃ θ, IsBest normF normDens takeover takeoverX θ := by
  intro hb
  obtain ⟨-, -, h3⟩ := (normal_edge_best_iff takeover_legal takeover_exact takeover_rank).1 hb
  obtain ⟨e22, e11, e1000, e2000⟩ := takeover_logs
  obtain ⟨q0, q1, m0, m1⟩ := takeover_numbers
  have a10 : (0 : ℝ) ≤ log 10 := log_nonneg (by norm_num)
  have a20 : (0 : ℝ) ≤ log 20 := log_nonneg (by norm_num)
  -- a law at the edge: a rate for each group
  have edge : ∀ y : Fin 2 → ℝ, 0 < y 0 → 0 < y 0 + y 1 → EdgeLaw takeover takeoverX y := fun y h0 h1 => by
    obtain ⟨x0, x1, x2, x3⟩ := takeover_at y
    refine ⟨le_rfl, fun i => ?_⟩
    fin_cases i
    · show (takeoverX 0 ⬝ᵥ y, (0 : ℝ)) ∈ _; rw [x0]; exact (exp_from a10 h0).1
    · show (takeoverX 1 ⬝ᵥ y, (0 : ℝ)) ∈ _; rw [x1]; exact (exp_from a10 h0).1
    · show (takeoverX 2 ⬝ᵥ y, (0 : ℝ)) ∈ _; rw [x2]; exact (exp_from a20 h1).1
    · show (takeoverX 3 ⬝ᵥ y, (0 : ℝ)) ∈ _; rw [x3]; exact (exp_from a20 h1).1
  rcases h3 with h3 | ⟨y, hy, rise⟩
  · exact h3 ⟨![1, 0], edge _ (by simp) (by simp)⟩
  · obtain ⟨x0, x1, x2, x3⟩ := takeover_at y
    -- the rates are above 0
    have rate : ∀ {a H : ℝ}, ((H, 0) : ℝ × ℝ) ∈ There (a : EReal) ⊤ → 0 < H := fun {a H} h => by
      by_contra hn
      have hn := not_lt.1 hn
      have e : ages (a : EReal) ⊤ = Ioi a := by ext v; simp [ages]
      have h' : IntegrableOn (fun v => exp (expo (H, 0) v)) (Ioi a) := by rw [← e]; exact h
      have c : IntegrableOn (fun _ : ℝ => (1 : ℝ)) (Ioi (max a 0)) := by
        refine Integrable.mono' (h'.mono_set (Ioi_subset_Ioi (le_max_left a 0))) aestronglyMeasurable_const ((ae_restrict_mem measurableSet_Ioi).mono fun v hv => ?_)
        rw [norm_one]
        have : 0 ≤ v := (le_max_right a 0).trans (mem_Ioi.1 hv).le
        exact one_le_exp (by simp only [expo]; nlinarith)
      rw [integrableOn_const_iff (by simp)] at c
      simp at c
    have H1 : 0 < y 0 := by have := hy.1.2 0; simp only [atRow] at this; rw [x0] at this; exact rate this
    have H2 : 0 < y 0 + y 1 := by have := hy.1.2 2; simp only [atRow] at this; rw [x2] at this; exact rate this
    obtain ⟨-, v1, s1⟩ := exp_from a10 H1
    obtain ⟨-, v2, s2⟩ := exp_from a20 H2
    -- at the best law the means of each group are those of its units
    have flat : ∀ u : Fin 2 → ℝ, 9 * (u 0 * (1 / y 0 - tq)) + 1 * (u 0 * (1 / y 0 - tm)) + 9 * ((u 0 + u 1) * (1 / (y 0 + y 1) - tq)) + 1 * ((u 0 + u 1) * (1 / (y 0 + y 1) - tm)) = 0 := fun u => by
      have := edge_flat_at_best takeover_legal takeover_exact hy u
      obtain ⟨u0, u1, u2, u3⟩ := takeover_at u
      simp only [inwards, Fin.sum_univ_four, atRow, x0, x1, x2, x3, u0, u1, u2, u3, takeover, ageOf, expo, zero_mul, zero_div, zero_add, add_zero] at this
      rw [v1, v2, e11, e1000, e22, e2000] at this
      linear_combination this
    have f1 := flat ![1, -1]
    have f2 := flat ![0, 1]
    simp only [Matrix.cons_val_zero, Matrix.cons_val_one] at f1 f2
    set r1 := 1 / y 0 with hr1
    set r2 := 1 / (y 0 + y 1) with hr2
    have g1 : 10 * r1 = tT := by unfold tT; linarith
    have g2 : 10 * r2 = tT := by unfold tT; linarith
    -- the slope inwards
    simp only [edgeRise, Fin.sum_univ_four, x0, x1, x2, x3, takeover, ageOf] at rise
    rw [s1, s2, e11, e1000, e22, e2000] at rise
    have k1 : 2 * log 10 / y 0 = 2 * log 10 * r1 := by rw [hr1]; ring
    have k2 : 2 / y 0 ^ 2 = 2 * r1 ^ 2 := by rw [hr1]; field_simp
    have k3 : 2 * log 20 / (y 0 + y 1) = 2 * log 20 * r2 := by rw [hr2]; ring
    have k4 : 2 / (y 0 + y 1) ^ 2 = 2 * r2 ^ 2 := by rw [hr2]; field_simp
    rw [k1, k2, k3, k4] at rise
    have r1' : r1 = tT / 10 := by linarith
    have r2' : r2 = tT / 10 := by linarith
    rw [r1', r2'] at rise
    unfold tT at rise
    have sq : 0 < tm := by linarith
    -- `(9 q + m)² / 5 < 9 q² + m²`
    have : (9 * tq + tm) ^ 2 / 5 - (9 * tq ^ 2 + tm ^ 2) < 0 := by nlinarith
    nlinarith

/-! ## The logistic law -/

/-- What one group adds: `w = e^(-z)` at the takeover. -/
lemma group_below {b w : ℝ} (hb : 0 < b) (hw : 0 < w) :
    10 * log b - b * tT + 10 * log (1 + w) - 18 * log (1 + w * exp (-(b * tq))) - 2 * log (1 + w * exp (-(b * tm))) < 10 * log (10 / tT) - 10 := by
  obtain ⟨q0, q1, m0, m1⟩ := takeover_numbers
  have T0 : 0 < tT := by unfold tT; linarith
  have T1 : tT < 5.77 := by unfold tT; linarith
  set y := w * exp (-(b * tq)) with hy
  have y0 : 0 < y := mul_pos hw (exp_pos _)
  have last : 0 < log (1 + w * exp (-(b * tm))) := log_pos (by have := mul_pos hw (exp_pos (-(b * tm))); linarith)
  -- `10 log b - b T` is highest at `10 / T`
  have peak : 10 * log b - b * tT ≤ 10 * log (10 / tT) - 10 := by
    have := log_le_sub_one_of_pos (show 0 < b * tT / 10 by positivity)
    have e : log (b * tT / 10) = log b - log (10 / tT) := by rw [← log_div hb.ne' (by positivity)]; congr 1; field_simp
    rw [e] at this; linarith
  by_cases hcase : 1 ≤ 1.8 * exp (-(b * tq))
  · -- the others are together below 0
    have a1 : 1 + w ≤ 1 + 1.8 * y := by rw [hy]; nlinarith
    have a2 : 1 + 1.8 * y < (1 + y) ^ (1.8 : ℝ) := one_add_mul_self_lt_rpow_one_add (by linarith) y0.ne' (by norm_num)
    have a3 := log_lt_log (by linarith) (a1.trans_lt a2)
    rw [log_rpow (by linarith)] at a3
    linarith
  · have hcase := not_le.1 hcase
    -- `b` is large: `1.8 < e^(b q) ≤ e^(b / 10)`
    have b6 : 5.8 < b := by
      by_contra hn
      have hn := not_lt.1 hn
      have h1 : exp (-(5.8 / 10 : ℝ)) ≤ exp (-(b * tq)) := exp_le_exp.2 (by nlinarith)
      have h2 : (1 : ℝ) - 0.58 + 0.58 ^ 2 / 2 - 0.58 ^ 3 / 6 ≤ exp (-(5.8 / 10 : ℝ)) := by
        have := Real.exp_bound' (x := 0.58) (by norm_num) (by norm_num) (n := 5) (by norm_num)
        have h3 : exp 0.58 ≤ 1.787 := by
          refine this.trans ?_
          norm_num [Finset.sum_range_succ, Nat.factorial]
        have h4 : exp (-(5.8 / 10 : ℝ)) = (exp 0.58)⁻¹ := by rw [← exp_neg]; norm_num
        rw [h4]
        have := inv_anti₀ (exp_pos _) h3
        refine le_trans ?_ this
        norm_num
      have : (1 : ℝ) ≤ 1.8 * exp (-(b * tq)) := by nlinarith
      linarith
    have a1 : 1 + w ≤ exp (b * tq) * (1 + y) := by
      have e1 : exp (b * tq) * y = w := by rw [hy, mul_left_comm, ← exp_add]; simp
      have := one_le_exp (show 0 ≤ b * tq by positivity)
      rw [mul_add, e1]; linarith
    have a2 := log_le_log (by linarith) a1
    rw [log_mul (exp_pos _).ne' (by linarith), log_exp] at a2
    have a3 : 0 < log (1 + y) := log_pos (by linarith)
    -- so at most `10 log b - b (m - q)`
    have up : 10 * log b - b * tT + 10 * log (1 + w) - 18 * log (1 + y) - 2 * log (1 + w * exp (-(b * tm))) < 10 * log b - b * (tm - tq) := by unfold tT; nlinarith
    refine up.trans ?_
    have c1 : 4.05 < tm - tq := by linarith
    have l3 : log 6 ≤ 1.8023 := by
      have h1 : 5 * log 3 ≤ 8 * log 2 := by
        have := log_le_log (by norm_num) (show (3 : ℝ) ^ 5 ≤ 2 ^ 8 by norm_num)
        rw [log_pow, log_pow] at this; push_cast at this; exact this
      have h2 : log 6 = log 2 + log 3 := by rw [← log_mul (by norm_num) (by norm_num)]; norm_num
      have := log_two_lt_d9
      rw [h2]; linarith
    have b2 : log b ≤ log 6 + (b - 6) / 6 := by
      have := log_le_sub_one_of_pos (show 0 < b / 6 by positivity)
      rw [log_div hb.ne' (by norm_num)] at this; linarith
    have low : -5 < 10 * log (10 / tT) - 10 := by
      have h1 : 1.73 < 10 / tT := by rw [lt_div_iff₀ T0]; linarith
      have h2 : 3 / 4 * log 2 ≤ log 1.73 := by
        have := log_le_log (by norm_num) (show (2 : ℝ) ^ 3 ≤ 1.73 ^ 4 by norm_num)
        rw [log_pow, log_pow] at this; push_cast at this; linarith
      have := log_lt_log (by norm_num) h1
      have := log_two_gt_d9
      linarith
    nlinarith

/-- What a row of the data adds under the logistic law. -/
lemma logis_late_row {a d n μ b : ℝ} (hb : 0 < b) : rowTerm logisF logisDens ⟨.at (a + d), (a : EReal), ⊤, n⟩ μ b =
    log b - b * d + log (1 + exp (-(μ + b * a))) - 2 * log (1 + exp (-(μ + b * a)) * exp (-(b * d))) := by
  have e : rowTerm logisF logisDens ⟨.at (a + d), (a : EReal), ⊤, n⟩ μ b = log (b * logisDens (μ + b * (a + d))) - log (chanceIn logisF μ b a ⊤) := rfl
  rw [e, log_density hb, log_to_end]
  have z : ∀ u, zeta u = u + log (1 + exp (-u)) := fun u => by
    have : 1 + exp u = exp u * (1 + exp (-u)) := by rw [mul_add, ← exp_add]; simp [add_comm]
    rw [zeta, this, log_mul (exp_pos _).ne' (by positivity), log_exp]
  rw [z, z, show exp (-(μ + b * a)) * exp (-(b * d)) = exp (-(μ + b * (a + d))) by rw [← exp_add]; ring_nf]; ring

/-- **Corollary 12** of truncated_regressions.rst, the LogLogistic: no best answer. Every member is below the limit of a tail way. -/
theorem takeover_loglogistic_none : ¬∃ θ, IsBest logisF logisDens takeover takeoverX θ := by
  intro hb
  have hsay : ∀ i, (takeover i).Says := fun i => by obtain ⟨s, hs⟩ := takeover_exact i; simp [LineRow.Says, hs]
  obtain ⟨-, θ, h0, hup⟩ := (logistic_best_iff_reaches takeover_legal hsay takeover_rank).1 hb
  obtain ⟨e22, e11, e1000, e2000⟩ := takeover_logs
  obtain ⟨q0, q1, m0, m1⟩ := takeover_numbers
  have T0 : 0 < tT := by unfold tT; linarith
  -- the tail way with both groups above 0, at the shape `10 / T`
  have way : IsTailWay takeover takeoverX ![1, 0] := by
    obtain ⟨x0, x1, x2, x3⟩ := takeover_at ![1, 0]
    have pos : ∀ i, takeoverX i ⬝ᵥ ![1, 0] = 1 := fun i => by fin_cases i <;> [exact x0.trans (by simp); exact x1.trans (by simp); exact x2.trans (by simp); exact x3.trans (by simp)]
    refine ⟨fun i => ⟨fun h => ?_, fun _ _ => by rw [pos]; norm_num⟩, 0, by rw [pos]; norm_num⟩
    exfalso; fin_cases i <;> exact EReal.coe_ne_bot _ h
  have b0 : 0 < 10 / tT := by positivity
  have lim := hup _ (Or.inl ⟨![1, 0], 0, 10 / tT, b0, way, rfl⟩)
  have share : ∀ (a d n m : ℝ), tailTerm ⟨.at (a + d), (a : EReal), ⊤, n⟩ m (10 / tT) 1 = log (10 / tT) - 10 / tT * d := fun a d n m => by
    unfold tailTerm
    rw [ite_eq_right one_ne_zero, ite_eq_right (by norm_num), ite_eq_right (EReal.coe_ne_bot a)]
    have h1 : expSeen (10 / tT) (turned ⟨.at (a + d), (a : EReal), ⊤, n⟩) = 10 / tT * exp (10 / tT * -(a + d)) := rfl
    have h2 : expUpTo (10 / tT) (turned ⟨.at (a + d), (a : EReal), ⊤, n⟩).r = exp (10 / tT * -a) := by
      show expUpTo (10 / tT) (-(a : EReal)) = _; rw [← EReal.coe_neg]; rfl
    have h3 : expUpTo (10 / tT) (turned ⟨.at (a + d), (a : EReal), ⊤, n⟩).l = 0 := by
      show expUpTo (10 / tT) (-⊤) = _; rw [EReal.neg_top]; rfl
    rw [expShare, h1, h2, h3, sub_zero, log_mul b0.ne' (exp_pos _).ne', log_exp, log_exp]; ring
  obtain ⟨x0, x1, x2, x3⟩ := takeover_at ![1, 0]
  simp only [tailLimit, Fin.sum_univ_four, x0, x1, x2, x3, Matrix.cons_val_zero, Matrix.cons_val_one, add_zero, takeover, e11, e1000, e22, e2000, share] at lim
  -- the member
  obtain ⟨y0, y1, y2, y3⟩ := takeover_at θ.1
  have g1 := group_below h0 (exp_pos (-(θ.1 0 + θ.2 * log 10)))
  have g2 := group_below h0 (exp_pos (-(θ.1 0 + θ.1 1 + θ.2 * log 20)))
  have val : logisLik takeover takeoverX θ = 9 * rowTerm logisF logisDens ⟨.at (log 10 + tq), ((log 10 : ℝ) : EReal), ⊤, 9⟩ (θ.1 0) θ.2 +
      1 * rowTerm logisF logisDens ⟨.at (log 10 + tm), ((log 10 : ℝ) : EReal), ⊤, 1⟩ (θ.1 0) θ.2 + 9 * rowTerm logisF logisDens ⟨.at (log 20 + tq), ((log 20 : ℝ) : EReal), ⊤, 9⟩ (θ.1 0 + θ.1 1) θ.2 +
      1 * rowTerm logisF logisDens ⟨.at (log 20 + tm), ((log 20 : ℝ) : EReal), ⊤, 1⟩ (θ.1 0 + θ.1 1) θ.2 := by
    rw [logisLik_eq, Fin.sum_univ_four, y0, y1, y2, y3]
    simp only [takeover, e11, e1000, e22, e2000]
  rw [val, logis_late_row h0, logis_late_row h0, logis_late_row h0, logis_late_row h0] at lim
  have eT : 10 / tT * (9 * tq + tm) = 10 := by show 10 / tT * tT = 10; field_simp
  unfold tT at g1 g2
  have eT' : 9 * (10 / tT * tq) + 10 / tT * tm = 10 := by linarith
  have hT : tT = 9 * tq + tm := rfl
  rw [← hT] at g1 g2
  nlinarith

/-- **Corollary 12**: the data are what the page says of them, failures at known ages in each group, all in windows without an end, and no rule explains every row. -/
theorem takeover_data : (∀ i, (takeover i).Legal ∧ Exact (takeover i) ∧ (takeover i).r = ⊤) ∧ LawFullRank takeoverX ∧ ¬∃ γ, RuleExplains takeover takeoverX γ :=
  ⟨fun i => ⟨takeover_legal i, takeover_exact i, by fin_cases i <;> rfl⟩, takeover_rank, takeover_no_rule⟩

#print axioms takeover_lognormal_none
#print axioms takeover_loglogistic_none
#print axioms takeover_data

end Surpyval.TruncatedRegressions
