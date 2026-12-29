import SurpyvalProofs.QuickShapesEnds

/-!
Theorem 3 of quick_shapes.rst, and Theorem 5's last sentence, for the GeneralizedGamma (with the power laws, and with the Pareto laws on the reversed ages)
and the ExpoWeibull.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesTypes Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesOneSided
open Surpyval.LargerFamiliesPlace Surpyval.LargerFamiliesGamma Surpyval.LargerFamiliesExpoShape Surpyval.LargerFamiliesGammaLimits
open Surpyval.LargerFamiliesExpoLimits Surpyval.LargerFamiliesGammaCeiling Surpyval.QuickShapesBounds Surpyval.QuickShapesEnds

namespace Surpyval.QuickShapesFamilies

variable {M : Set (ℝ → ℝ)} {rows : List Row} {h t : ℝ}

/-- GeneralizedGammas of the shapes `k = 1 / (n + 1)` come near every power law. -/
theorem gg_power_near : PowerNear GG := by
  let ks : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hk : ∀ n, 0 < ks n := fun n => by positivity
  have hk0 : Tendsto ks atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hs0 : Tendsto (fun n => √(ks n)) atTop (𝓝 0) := by simpa using hk0.sqrt
  refine ⟨fun n => gfamily.dens (ks n), fun n => ?_, fun m r hr => ⟨fun n => r * m + √(ks n), fun y => ?_⟩⟩
  · have h1 : 1 / √(ks n) ≠ 0 := by have := sqrt_pos.2 (hk n); positivity
    refine ⟨0, √(ks n), 1 / √(ks n), sqrt_pos.2 (hk n), ?_⟩
    have e := ggamma_eq_placed (hk n) one_pos 0
    ext y
    rw [ggLaw, ite_eq_right h1]
    have := congrFun e y
    simp only [placed, one_mul, sub_zero, div_one] at this
    exact this.symm
  · have hu : Tendsto (fun n => r * y - (r * m + √(ks n))) atTop (𝓝 (r * y - r * m)) := by
      simpa using (hs0.const_add (r * m)).const_sub (r * y)
    rw [powerLaw_placed m hr]
    refine Tendsto.const_mul r ?_
    rcases eq_or_ne (r * y - r * m) 0 with h0 | h0
    · -- the corner, come to from below
      rw [h0]
      have e : ∀ n, r * y - (r * m + √(ks n)) = -√(ks n) := fun n => by linarith
      simp only [e]
      have hkw : Tendsto ks atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hk0, .of_forall hk⟩
      have h1 : Tendsto (fun n => ks n * exp (-√(ks n) / ks n)) atTop (𝓝 0) := by
        refine squeeze_zero (fun n => mul_nonneg (hk n).le (exp_pos _).le) (fun n => ?_) hk0
        refine mul_le_of_le_one_right (hk n).le (exp_le_one_iff.2 ?_)
        exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.2 (sqrt_nonneg _)) (hk n).le
      have h2 : Tendsto (fun n => gc (ks n) + (-√(ks n) - (ks n * exp (-√(ks n) / ks n) - ks n))) atTop (𝓝 (0 + (-0 - (0 - 0)))) :=
        (gc_tendsto.comp hkw).add (hs0.neg.sub (h1.sub hk0))
      have h3 := (continuous_exp.tendsto _).comp h2
      have e4 : powerD 0 = exp (0 + (-0 - (0 - 0))) := by rw [powerD, ite_eq_left le_rfl]; norm_num
      rw [e4]
      refine h3.congr fun n => ?_
      show _ = exp (gc (ks n) + gpsi (ks n, -√(ks n)))
      simp only [Function.comp, gpsi]; congr 1; ring
    · exact gamma_to_power hk hk0 hu h0

/-- ExpoWeibulls of the shapes `μ = 1 / (n + 1)` too. -/
theorem ew_power_near_shape : PowerNear EW := by
  let ks : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hk : ∀ n, 0 < ks n := fun n => by positivity
  have hk0 : Tendsto ks atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hs0 : Tendsto (fun n => √(ks n)) atTop (𝓝 0) := by simpa using hk0.sqrt
  refine ⟨fun n => placed (efamily.dens (ks n)) 1 (ks n * log (ks n)), fun n => mem_ew (hk n) one_pos _,
    fun m r hr => ⟨fun n => r * m + √(ks n), fun y => ?_⟩⟩
  have hu : Tendsto (fun n => r * y - (r * m + √(ks n))) atTop (𝓝 (r * y - r * m)) := by
    simpa using (hs0.const_add (r * m)).const_sub (r * y)
  rw [powerLaw_placed m hr]
  refine Tendsto.const_mul r ?_
  rcases eq_or_ne (r * y - r * m) 0 with h0 | h0
  · rw [h0, powerD, ite_eq_left le_rfl]
    rw [h0] at hu
    refine small_tendsto hk hk0 hu ?_
    have hsw : Tendsto (fun n => √(ks n)) atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hs0, .of_forall fun n => sqrt_pos.2 (hk n)⟩
    refine (tendsto_neg_atTop_atBot.comp (tendsto_inv_nhdsGT_zero.comp hsw)).congr fun n => ?_
    have h1 := sqrt_pos.2 (hk n)
    have h2 := mul_self_sqrt (hk n).le
    simp only [Function.comp]
    rw [show r * y - (r * m + √(ks n)) = -√(ks n) by linarith]
    nth_rewrite 3 [← h2]
    field_simp
  · exact ew_to_power hk hk0 hu h0

/-! ## Theorem 3, on the logs -/

/-- **Theorem 3** of quick_shapes.rst for any family whose members come near the power laws. Let the power law `P` (rate `r`, end `c`) be at least as likely as the
level, and another one (`r'`, `c'`) above it. Then members that the level allows have a log of the chance to have failed by `t` as near to that of `P` as one
likes; and, where `P` leaves a chance to be alive at `t`, a log of that chance as near to `P`'s. -/
theorem families_end_at_power (hM : Laws M) (hN : PowerNear M) (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r')
    (pp : PossibleD rows (powerLaw c r)) (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r))
    (h2 : h < logLik rows (powerLaw c' r')) {e : ℝ} (he : 0 < e) :
    (∃ g ∈ Region M rows h, |log (failed g t) - log (failed (powerLaw c r) t)| < e) ∧
      (0 < alive (powerLaw c r) t → ∃ g ∈ Region M rows h, |log (alive g t) - log (alive (powerLaw c r) t)| < e) := by
  rw [← powerAt_eq c hr] at pp h1 ⊢
  rw [← powerAt_eq c' hr'] at pq h2
  have near : ∀ U ∈ 𝓝 (failed (powerAt (r, r * c)) t), ∃ g ∈ Region M rows h, failed g t ∈ U := fun U hU =>
    families_end_near hM hN hl hr hr' pp pq h1 h2 hU
  constructor
  · have f0 : 0 < failed (powerAt (r, r * c)) t := by rw [failed_powerAt hr]; exact exp_pos _
    exact near _ (Metric.continuousAt_iff'.1 (continuousAt_log f0.ne') e he)
  · intro a0
    have e1 : alive (powerAt (r, r * c)) t = 1 - failed (powerAt (r, r * c)) t := by rw [alive_powerAt hr, failed_powerAt hr]
    rw [e1] at a0 ⊢
    have cont : ContinuousAt (fun x : ℝ => log (1 - x)) (failed (powerAt (r, r * c)) t) :=
      (continuousAt_const.sub continuousAt_id).log a0.ne'
    obtain ⟨g, hg, hU⟩ := near _ (Metric.continuousAt_iff'.1 cont e he)
    refine ⟨g, hg, ?_⟩
    rw [alive_eq hM hg.1]; exact hU

/-- **Theorem 3** for the `GeneralizedGamma`, `Q > 0`. -/
theorem ggamma_end_at_power (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r')
    (pp : PossibleD rows (powerLaw c r)) (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r))
    (h2 : h < logLik rows (powerLaw c' r')) {e : ℝ} (he : 0 < e) :
    (∃ g ∈ Region GG rows h, |log (failed g t) - log (failed (powerLaw c r) t)| < e) ∧
      (0 < alive (powerLaw c r) t → ∃ g ∈ Region GG rows h, |log (alive g t) - log (alive (powerLaw c r) t)| < e) :=
  families_end_at_power gg_laws gg_power_near hl hr hr' pp pq h1 h2 he

/-- **Theorem 3** for the `ExpoWeibull`. -/
theorem expow_end_at_power (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r')
    (pp : PossibleD rows (powerLaw c r)) (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r))
    (h2 : h < logLik rows (powerLaw c' r')) {e : ℝ} (he : 0 < e) :
    (∃ g ∈ Region EW rows h, |log (failed g t) - log (failed (powerLaw c r) t)| < e) ∧
      (0 < alive (powerLaw c r) t → ∃ g ∈ Region EW rows h, |log (alive g t) - log (alive (powerLaw c r) t)| < e) :=
  families_end_at_power ew_laws ew_power_near_shape hl hr hr' pp pq h1 h2 he

/-! ## The reversed ages: the Pareto laws -/

lemma alive_flip (g : ℝ → ℝ) (t : ℝ) : alive (fun y => g (-y)) (-t) = failed g t := by
  have := flip_lik g (.failedBy t); exact this

lemma failed_flip (g : ℝ → ℝ) (t : ℝ) : failed (fun y => g (-y)) (-t) = alive g t := by
  have := flip_lik g (.running t); exact this

lemma gg_reversed {g : ℝ → ℝ} (hg : g ∈ GG) : (fun y => g (-y)) ∈ GG := by
  obtain ⟨mu, sigma, Q, hs, rfl⟩ := hg
  refine ⟨-mu, sigma, -Q, hs, ?_⟩
  ext y
  rcases eq_or_ne Q 0 with rfl | hQ
  · simp only [ggLaw, neg_zero, ite_true]; congr 3; ring
  · rw [ggLaw, ggLaw, ite_eq_right (neg_ne_zero.2 hQ), ite_eq_right hQ, ggamma_reversed, neg_neg]

lemma pareto_flip (c r : ℝ) : (fun y => paretoLaw c r (-y)) = powerLaw (-c) r := by ext y; rw [paretoLaw_reversed, neg_neg]

lemma flip_possible {g : ℝ → ℝ} (hp : PossibleD rows g) : PossibleD (rows.map flipRow) fun y => g (-y) := fun row hr => by
  obtain ⟨row', hr', rfl⟩ := List.mem_map.1 hr
  show 0 < (flip row'.known).lik _
  rw [flip_lik]; exact hp row' hr'

lemma region_flip {g : ℝ → ℝ} (hg : g ∈ Region GG (rows.map flipRow) h) : (fun y => g (-y)) ∈ Region GG rows h := by
  refine ⟨gg_reversed hg.1, ?_⟩
  have := flip_logLik (rows := rows) fun y => g (-y)
  simp only [neg_neg] at this
  rw [← this]; exact hg.2

/-- **Theorem 3** for the `GeneralizedGamma`, `Q < 0`: the same with the Pareto laws that begin at an age. -/
theorem ggamma_end_at_pareto (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r')
    (pp : PossibleD rows (paretoLaw c r)) (pq : PossibleD rows (paretoLaw c' r')) (h1 : h ≤ logLik rows (paretoLaw c r))
    (h2 : h < logLik rows (paretoLaw c' r')) {e : ℝ} (he : 0 < e) :
    (∃ g ∈ Region GG rows h, |log (alive g t) - log (alive (paretoLaw c r) t)| < e) ∧
      (0 < failed (paretoLaw c r) t → ∃ g ∈ Region GG rows h, |log (failed g t) - log (failed (paretoLaw c r) t)| < e) := by
  have pp' := flip_possible pp
  have pq' := flip_possible pq
  rw [← flip_logLik] at h1 h2
  rw [pareto_flip] at pp' pq' h1 h2
  have := ggamma_end_at_power (t := -t) (flip_legal hl) hr hr' pp' pq' h1 h2 he
  rw [← pareto_flip, failed_flip, alive_flip] at this
  obtain ⟨⟨g, hg, h3⟩, h4⟩ := this
  refine ⟨⟨_, region_flip hg, ?_⟩, fun hf => ?_⟩
  · have := alive_flip g (-t); rw [neg_neg] at this; rw [this]; exact h3
  · obtain ⟨g, hg, h3⟩ := h4 hf
    refine ⟨_, region_flip hg, ?_⟩
    have := failed_flip g (-t); rw [neg_neg] at this; rw [this]; exact h3

/-! ## Theorem 5, its last sentence -/

/-- **Theorem 5** of quick_shapes.rst, its last sentence, for the `GeneralizedGamma`: every value strictly between the chance to have failed by `t` that `P` gives and
that of the power law above the level is that of a member that the level allows. -/
theorem ggamma_end_no_gap (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r') (pp : PossibleD rows (powerLaw c r))
    (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r)) (h2 : h < logLik rows (powerLaw c' r')) {x : ℝ}
    (hx : (failed (powerLaw c r) t < x ∧ x < failed (powerLaw c' r') t) ∨ (failed (powerLaw c' r') t < x ∧ x < failed (powerLaw c r) t)) :
    ∃ g ∈ Region GG rows h, failed g t = x := by
  rw [← powerAt_eq c hr, ← powerAt_eq c' hr'] at *
  exact families_end_no_gap gg_logConcave gg_laws gg_power_near hl hr hr' pp pq h1 h2 hx

/-- The same for the `ExpoWeibull`. -/
theorem expow_end_no_gap (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r') (pp : PossibleD rows (powerLaw c r))
    (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r)) (h2 : h < logLik rows (powerLaw c' r')) {x : ℝ}
    (hx : (failed (powerLaw c r) t < x ∧ x < failed (powerLaw c' r') t) ∨ (failed (powerLaw c' r') t < x ∧ x < failed (powerLaw c r) t)) :
    ∃ g ∈ Region EW rows h, failed g t = x := by
  rw [← powerAt_eq c hr, ← powerAt_eq c' hr'] at *
  exact families_end_no_gap ew_logConcave ew_laws ew_power_near_shape hl hr hr' pp pq h1 h2 hx

/-- And for the Pareto laws, in the chance to be alive. -/
theorem ggamma_end_no_gap_pareto (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r') (pp : PossibleD rows (paretoLaw c r))
    (pq : PossibleD rows (paretoLaw c' r')) (h1 : h ≤ logLik rows (paretoLaw c r)) (h2 : h < logLik rows (paretoLaw c' r')) {x : ℝ}
    (hx : (alive (paretoLaw c r) t < x ∧ x < alive (paretoLaw c' r') t) ∨ (alive (paretoLaw c' r') t < x ∧ x < alive (paretoLaw c r) t)) :
    ∃ g ∈ Region GG rows h, alive g t = x := by
  have pp' := flip_possible pp
  have pq' := flip_possible pq
  rw [← flip_logLik] at h1 h2
  rw [← failed_flip, ← failed_flip] at hx
  rw [pareto_flip] at pp' pq' h1 h2
  rw [pareto_flip, pareto_flip] at hx
  obtain ⟨g, hg, e⟩ := ggamma_end_no_gap (flip_legal hl) hr hr' pp' pq' h1 h2 hx
  refine ⟨_, region_flip hg, ?_⟩
  have := alive_flip g (-t); rw [neg_neg] at this; rw [this]; exact e

/-- The same for the quantiles: every age strictly between those by which the two laws have lost the share `u`. -/
theorem ggamma_end_no_gap_quantile (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r') (pp : PossibleD rows (powerLaw c r))
    (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r)) (h2 : h < logLik rows (powerLaw c' r')) {x₁ x₂ x u : ℝ} (hu : u < 1)
    (e1 : failed (powerLaw c r) x₁ = u) (e2 : failed (powerLaw c' r') x₂ = u) (hx : (x₁ < x ∧ x < x₂) ∨ (x₂ < x ∧ x < x₁)) :
    ∃ g ∈ Region GG rows h, failed g x = u := by
  rw [← powerAt_eq c hr] at pp h1 e1
  rw [← powerAt_eq c' hr'] at pq h2 e2
  exact families_end_no_gap_quantile gg_logConcave gg_laws gg_power_near hl hr hr' pp pq h1 h2 hu e1 e2 hx

theorem expow_end_no_gap_quantile (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r') (pp : PossibleD rows (powerLaw c r))
    (pq : PossibleD rows (powerLaw c' r')) (h1 : h ≤ logLik rows (powerLaw c r)) (h2 : h < logLik rows (powerLaw c' r')) {x₁ x₂ x u : ℝ} (hu : u < 1)
    (e1 : failed (powerLaw c r) x₁ = u) (e2 : failed (powerLaw c' r') x₂ = u) (hx : (x₁ < x ∧ x < x₂) ∨ (x₂ < x ∧ x < x₁)) :
    ∃ g ∈ Region EW rows h, failed g x = u := by
  rw [← powerAt_eq c hr] at pp h1 e1
  rw [← powerAt_eq c' hr'] at pq h2 e2
  exact families_end_no_gap_quantile ew_logConcave ew_laws ew_power_near_shape hl hr hr' pp pq h1 h2 hu e1 e2 hx

/-- And for the Pareto laws (a share still alive, on the reversed ages). -/
theorem ggamma_end_no_gap_quantile_pareto (hl : ∀ row ∈ rows, row.Legal) {c r c' r' : ℝ} (hr : 0 < r) (hr' : 0 < r') (pp : PossibleD rows (paretoLaw c r))
    (pq : PossibleD rows (paretoLaw c' r')) (h1 : h ≤ logLik rows (paretoLaw c r)) (h2 : h < logLik rows (paretoLaw c' r')) {x₁ x₂ x u : ℝ} (hu : u < 1)
    (e1 : alive (paretoLaw c r) x₁ = u) (e2 : alive (paretoLaw c' r') x₂ = u) (hx : (x₁ < x ∧ x < x₂) ∨ (x₂ < x ∧ x < x₁)) :
    ∃ g ∈ Region GG rows h, alive g x = u := by
  have pp' := flip_possible pp
  have pq' := flip_possible pq
  rw [← flip_logLik] at h1 h2
  rw [← failed_flip, pareto_flip] at e1 e2
  rw [pareto_flip] at pp' pq' h1 h2
  obtain ⟨g, hg, e⟩ := ggamma_end_no_gap_quantile (x := -x) (flip_legal hl) hr hr' pp' pq' h1 h2 hu e1 e2
    (hx.symm.imp (fun ⟨a, b⟩ => ⟨by linarith, by linarith⟩) fun ⟨a, b⟩ => ⟨by linarith, by linarith⟩)
  refine ⟨_, region_flip hg, ?_⟩
  have := alive_flip g (-x); rw [neg_neg] at this; rw [this]; exact e

end Surpyval.QuickShapesFamilies

#print axioms Surpyval.QuickShapesFamilies.families_end_at_power
#print axioms Surpyval.QuickShapesFamilies.ggamma_end_at_power
#print axioms Surpyval.QuickShapesFamilies.expow_end_at_power
#print axioms Surpyval.QuickShapesFamilies.ggamma_end_at_pareto
#print axioms Surpyval.QuickShapesFamilies.ggamma_end_no_gap
#print axioms Surpyval.QuickShapesFamilies.expow_end_no_gap
#print axioms Surpyval.QuickShapesFamilies.ggamma_end_no_gap_pareto
#print axioms Surpyval.QuickShapesFamilies.ggamma_end_no_gap_quantile
#print axioms Surpyval.QuickShapesFamilies.expow_end_no_gap_quantile
#print axioms Surpyval.QuickShapesFamilies.ggamma_end_no_gap_quantile_pareto
