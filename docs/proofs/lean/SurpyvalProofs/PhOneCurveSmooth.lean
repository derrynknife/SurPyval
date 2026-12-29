import SurpyvalProofs.PhOneCurveRows
import SurpyvalProofs.PhOneCurveSlopes

/-!
# One curve for a Weibull regression: it is analytic

What `docs/proofs/ph_one_curve.rst` says after Theorem 1: the log-likelihood of a Weibull regression is analytic in the shape, the log rate and the coefficients together (`linLik_analytic`), and where it is shown to be strictly concave its second slopes in `k` are negative definite (`linLik_smooth`). So the slopes of the curve are those of Theorem 1 (c), and on a stretch on which the curve is not level every top is a peak (`ph_curve_slopes`, `ph_curve_analytic`).
-/

open Real Set Filter Topology Matrix

namespace Surpyval.PhOneCurveSmooth

open Surpyval.PhOneCurveRows Surpyval.PhOneCurveSlopes

variable {p : ℕ}

lemma analytic_log {X : Type*} [NormedAddCommGroup X] [NormedSpace ℝ X] {f : X → ℝ} {e : X} (hf : AnalyticAt ℝ f e) (h : 0 < f e) : AnalyticAt ℝ (fun e => log (f e)) e := (AnalyticAt.log analyticAt_id h : AnalyticAt ℝ (fun x : ℝ => log x) (f e)).comp hf

/-- `x ^ b` in the shape `b > 0`, an age 0 among them. -/
lemma power_analytic {x b : ℝ} (hx : 0 ≤ x) (hb : 0 < b) : AnalyticAt ℝ (fun b : ℝ => x ^ b) b := by
  rcases hx.eq_or_lt with rfl | hx
  · refine (analyticAt_const (v := (0 : ℝ))).congr ?_
    filter_upwards [lt_mem_nhds hb] with b' hb' using (zero_rpow hb'.ne').symm
  · have e : (fun b : ℝ => x ^ b) = fun b => exp (log x * b) := funext fun b => rpow_def_of_pos hx b
    rw [e]
    exact analyticAt_rexp.comp_of_eq (analyticAt_const.mul analyticAt_id) rfl

/-- The log of the chance to fail in a stretch, in the shape and the log of the rate. -/
lemma between_analytic {x : ℝ} {q : WithTop ℝ} (hx : 0 ≤ x) (hxq : (x : WithTop ℝ) < q) {e : ℝ × ℝ} (hb : 0 < e.1) : AnalyticAt ℝ (fun e : ℝ × ℝ => log (between (scaleAt e.1 (exp e.2)) e.1 x q)) e := by
  have E : AnalyticAt ℝ (fun e : ℝ × ℝ => exp e.2) e := analyticAt_rexp.comp_of_eq analyticAt_snd rfl
  have P : ∀ y : ℝ, 0 ≤ y → AnalyticAt ℝ (fun e : ℝ × ℝ => y ^ e.1) e := fun y hy => (power_analytic hy hb).comp_of_eq analyticAt_fst rfl
  have near : ∀ᶠ e' : ℝ × ℝ in 𝓝 e, 0 < e'.1 := continuousAt_fst.eventually (lt_mem_nhds hb)
  cases q with
  | top =>
    refine (((P x hx).mul E).neg).congr ?_
    filter_upwards [near] with e' he
    rw [log_between_scaleAt he (exp_pos _) hx hxq]; simp [gap, logMass]
  | coe q =>
    have hq := WithTop.coe_lt_coe.1 hxq
    have D : AnalyticAt ℝ (fun e : ℝ × ℝ => 1 - exp (-((q ^ e.1 - x ^ e.1) * exp e.2))) e :=
      analyticAt_const.sub (analyticAt_rexp.comp_of_eq ((((P q (hx.trans hq.le)).sub (P x hx)).mul E).neg) rfl)
    have pos : 0 < 1 - exp (-((q ^ e.1 - x ^ e.1) * exp e.2)) := by
      have := mul_pos (sub_pos.2 (rpow_lt_rpow hx hq hb)) (exp_pos e.2)
      have : exp (-((q ^ e.1 - x ^ e.1) * exp e.2)) < 1 := exp_lt_one_iff.2 (by linarith)
      linarith
    refine ((((P x hx).mul E).neg).add (analytic_log D pos)).congr ?_
    filter_upwards [near] with e' he
    rw [log_between_scaleAt he (exp_pos _) hx hxq]; rfl

/-- What a row adds is analytic in the shape and the log of its rate. -/
lemma row_analytic {row : Row} (h : row.Legal) {e : ℝ × ℝ} (hb : 0 < e.1) : AnalyticAt ℝ (fun e : ℝ × ℝ => row.inLogRate e.1 e.2) e := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, hl, h⟩ := h
  have near : ∀ᶠ e' : ℝ × ℝ in 𝓝 e, 0 < e'.1 := continuousAt_fst.eventually (lt_mem_nhds hb)
  cases seen with
  | failedAt x =>
    have hx : 0 < x := lt_of_le_of_lt hl h.1
    have W := between_analytic (q := r) hl ((WithTop.coe_lt_coe.2 h.1).trans_le h.2) hb
    have P : AnalyticAt ℝ (fun e : ℝ × ℝ => x ^ e.1) e := (power_analytic hx.le hb).comp_of_eq analyticAt_fst rfl
    have E : AnalyticAt ℝ (fun e : ℝ × ℝ => exp e.2) e := analyticAt_rexp.comp_of_eq analyticAt_snd rfl
    have K : AnalyticAt ℝ (fun e : ℝ × ℝ => log (e.1 * x ^ e.1 / x)) e := by
      have a : AnalyticAt ℝ (fun e : ℝ × ℝ => e.1 * x ^ e.1 / x) e := (analyticAt_fst.mul P).div analyticAt_const hx.ne'
      exact analytic_log a (by have := rpow_pos_of_pos hx e.1; positivity)
    refine (analyticAt_const (v := n)).mul ((((analyticAt_snd.add K).sub (P.mul E))).sub W) |>.congr ?_
    filter_upwards [near] with e' he
    simp only [Row.inLogRate, Row.logLik, Row.seenChance, Row.windowChance]
    rw [log_dens_scaleAt he (exp_pos _) hx, log_exp]; rfl
  | running x => exact (analyticAt_const (v := n)).mul ((between_analytic (hl.trans h.1) h.2 hb).sub (between_analytic hl ((WithTop.coe_le_coe.2 h.1).trans_lt h.2) hb))
  | failedBy x => exact (analyticAt_const (v := n)).mul ((between_analytic hl (WithTop.coe_lt_coe.2 h.1) hb).sub (between_analytic hl ((WithTop.coe_lt_coe.2 h.1).trans_le h.2) hb))
  | failedBetween a x =>
    have hax : (a : WithTop ℝ) < x := WithTop.coe_lt_coe.2 h.2.1
    exact (analyticAt_const (v := n)).mul ((between_analytic (hl.trans h.1) hax hb).sub (between_analytic hl ((WithTop.coe_le_coe.2 h.1).trans_lt (hax.trans_le h.2.2)) hb))

/-- **The log-likelihood is analytic** in the shape, the log rate and the coefficients together, for any rows. -/
theorem linLik_analytic {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) : AnalyticOnNhd ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (Ioi 0 ×ˢ univ) := by
  rintro q ⟨hb, -⟩
  have line : ∀ z : Fin p → ℝ, AnalyticAt ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => (q.1, q.2.1 + q.2.2 ⬝ᵥ z)) q := fun z => by
    have a1 : AnalyticAt ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => q.2.1) q := analyticAt_fst.comp_of_eq analyticAt_snd rfl
    have a2 : AnalyticAt ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => q.2.2 ⬝ᵥ z) q := by
      have c : ∀ i, AnalyticAt ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => q.2.2 i) q := fun i =>
        (((ContinuousLinearMap.proj (R := ℝ) (φ := fun _ : Fin p => ℝ) i).comp (ContinuousLinearMap.snd ℝ ℝ (Fin p → ℝ))).comp (ContinuousLinearMap.snd ℝ ℝ (ℝ × (Fin p → ℝ)))).analyticAt q
      exact Finset.analyticAt_fun_sum _ fun i _ => (c i).mul analyticAt_const
    exact analyticAt_fst.prod (a1.add a2)
  have key : ∀ l : List (PHRow p), (∀ r ∈ l, r.row.Legal) → AnalyticAt ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik l q.1 q.2) q := by
    intro l hl
    induction l with
    | nil => simp only [linLik, List.map_nil, List.sum_nil]; exact analyticAt_const
    | cons r l ih =>
      have a := (row_analytic (hl r List.mem_cons_self) (e := (q.1, q.2.1 + q.2.2 ⬝ᵥ r.z)) hb).comp_of_eq (line r.z) rfl
      have b := ih fun r hr => hl r (List.mem_cons_of_mem _ hr)
      simp only [linLik, List.map_cons, List.sum_cons]; exact a.add b
  exact key rows h

/-- The second slope along a line in `k` is `ℓ_kk`. -/
lemma bend_along {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {ℓ : ℝ → E → ℝ} {b : ℝ} {k κ : E} (hL : ∀ k, ContDiffAt ℝ 2 (fun q : ℝ × E => ℓ q.1 q.2) (b, k)) {g1 : ℝ → ℝ} {g2 : ℝ}
    (d1 : ∀ t, HasDerivAt (fun t : ℝ => ℓ b (k + t • κ)) (g1 t) t) (d2 : HasDerivAt g1 g2 0) : bendKK ℓ (b, k) κ κ = g2 := by
  have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => (b, k + t • κ)) ((0 : ℝ), κ) t := fun t => (hasDerivAt_const t b).prodMk (by simpa using ((hasDerivAt_id t).smul_const κ).const_add k)
  have e1 : ∀ t, g1 t = slopeK ℓ (b, k + t • κ) κ := fun t => by
    have := ((hL (k + t • κ)).differentiableAt two_ne_zero).hasFDerivAt.comp_hasDerivAt t (line t)
    exact (d1 t).unique this
  have cK : ContDiffAt ℝ 1 (slopeK ℓ) (b, k) := ((hL k).fderiv_right (m := 1) (by norm_num)).clm_comp contDiffAt_const
  have dK := (cK.differentiableAt one_ne_zero).hasFDerivAt
  have := HasFDerivAt.comp_hasDerivAt_of_eq (0 : ℝ) dK (line 0) (by simp)
  have a : HasDerivAt (fun t : ℝ => slopeK ℓ (b, k + t • κ) κ) (fderiv ℝ (slopeK ℓ) (b, k) (0, κ) κ) 0 := by
    have := this.clm_apply (hasDerivAt_const (0 : ℝ) κ)
    simp only [map_zero, add_zero] at this; exact this
  rw [show g1 = fun t => _ from funext e1] at d2
  exact a.unique d2

/-- **Where the rows have (3), `ℓ_kk` is negative definite.** Rows in windows without an end always have it, and rows with the middle rule. So Theorem 1 (c) and (d) are of these regressions. -/
theorem linLik_smooth {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hf : FullRank rows) {I : Set ℝ} (hI : IsOpen I) (h0 : I ⊆ Ioi 0) (hm : ∀ b ∈ I, SameCovariatesRule rows b) : Smooth (linLik rows) I univ := by
  have an := linLik_analytic h
  refine ⟨hI, isOpen_univ, fun q hq => ((an q ⟨h0 hq.1, trivial⟩).contDiffAt).contDiffWithinAt, fun b hb => same_covariates_strictConcave h hf (h0 hb) (hm b hb), fun q hq κ hκ => ?_⟩
  obtain ⟨b, k⟩ := q
  have hb : 0 < b := h0 hq.1
  obtain ⟨Z, hZ, e⟩ := linLik_values rows
  choose! G1 G2 D1 D2 le lt using fun z (hz : ∃ r ∈ rows, r.z = z) => one_value_slopes h hb (hm b hq.1 z hz)
  have line : ∀ z t, HasDerivAt (fun t : ℝ => (k + t • κ).1 + (k + t • κ).2 ⬝ᵥ z) (κ.1 + κ.2 ⬝ᵥ z) t := fun z t => by
    have e : (fun t : ℝ => (k + t • κ).1 + (k + t • κ).2 ⬝ᵥ z) = fun t => (k.1 + k.2 ⬝ᵥ z) + t * (κ.1 + κ.2 ⬝ᵥ z) := funext fun t => by
      simp only [Prod.fst_add, Prod.snd_add, Prod.smul_fst, Prod.smul_snd, add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
    rw [e]; simpa using ((hasDerivAt_id t).mul_const (κ.1 + κ.2 ⬝ᵥ z)).const_add (k.1 + k.2 ⬝ᵥ z)
  have d1 : ∀ t, HasDerivAt (fun t : ℝ => linLik rows b (k + t • κ)) (∑ z ∈ Z, G1 z ((k + t • κ).1 + (k + t • κ).2 ⬝ᵥ z) * (κ.1 + κ.2 ⬝ᵥ z)) t := fun t => by
    simp only [e]
    exact HasDerivAt.fun_sum fun z hz => (D1 z ((hZ z).1 hz) _).comp t (line z t)
  have d2 : HasDerivAt (fun t : ℝ => ∑ z ∈ Z, G1 z ((k + t • κ).1 + (k + t • κ).2 ⬝ᵥ z) * (κ.1 + κ.2 ⬝ᵥ z)) (∑ z ∈ Z, G2 z ((k + (0 : ℝ) • κ).1 + (k + (0 : ℝ) • κ).2 ⬝ᵥ z) * (κ.1 + κ.2 ⬝ᵥ z) * (κ.1 + κ.2 ⬝ᵥ z)) 0 :=
    HasDerivAt.fun_sum fun z hz => ((D2 z ((hZ z).1 hz) _).comp (0 : ℝ) (line z 0)).mul_const _
  rw [bend_along (fun k => (an (b, k) ⟨hb, trivial⟩).contDiffAt) d1 d2]
  obtain ⟨r, hr, hsay, hv⟩ : ∃ r ∈ rows, r.row.Says ∧ κ.1 + κ.2 ⬝ᵥ r.z ≠ 0 := by
    by_contra hcon
    push Not at hcon
    obtain ⟨a1, a2⟩ := hf κ.1 κ.2 hcon
    exact hκ (Prod.ext a1 a2)
  have : ∑ z ∈ Z, G2 z ((k + (0 : ℝ) • κ).1 + (k + (0 : ℝ) • κ).2 ⬝ᵥ z) * (κ.1 + κ.2 ⬝ᵥ z) * (κ.1 + κ.2 ⬝ᵥ z) < ∑ z ∈ Z, (0 : ℝ) := by
    refine Finset.sum_lt_sum (fun z hz => ?_) ⟨r.z, (hZ _).2 ⟨r, hr, rfl⟩, ?_⟩
    · rw [mul_assoc]; exact mul_nonpos_of_nonpos_of_nonneg (le z ((hZ z).1 hz) _) (mul_self_nonneg _)
    · rw [mul_assoc]; exact mul_neg_of_neg_of_pos (lt _ ⟨r, hr, rfl⟩ ⟨r.row, mem_groupRows.2 ⟨r, hr, rfl, rfl⟩, hsay⟩ _) (mul_self_pos.2 hv)
  simpa using this

/-- Rows whose windows have no end have (3) at every shape, and so have rows with the middle rule at that shape. -/
lemma rule_of_middle {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) {b : ℝ} (hb : 0 < b) (hm : ∀ r ∈ rows, r.row.MiddleRule b) : SameCovariatesRule rows b := fun z _ => by
  have : ∀ row ∈ groupRows rows z, row.middles b ≤ 0 := fun row hrow => by
    obtain ⟨r, hr, -, rfl⟩ := mem_groupRows.1 hrow
    have hl := h r hr
    unfold Row.middles
    split
    · rename_i R E hR hE
      have := hm r hr E R hE hR
      exact mul_nonpos_of_nonneg_of_nonpos hl.1.le (by linarith)
    · refine neg_nonpos.2 (mul_nonneg hl.1.le (sub_nonneg.2 (rpow_le_rpow hl.2.1 ?_ hb.le)))
      generalize r.row = row at hl ⊢
      obtain ⟨seen, l, r, n⟩ := row
      cases seen with
      | failedAt x => exact hl.2.2.1.le
      | running x => exact hl.2.2.1
      | failedBy x => exact le_rfl
      | failedBetween a x => exact hl.2.2.1
  have := List.sum_le_sum (l := groupRows rows z) (f := fun row => row.middles b) (g := fun _ => (0 : ℝ)) this
  rw [List.map_const', List.sum_replicate, smul_zero] at this; exact this

/-- **Theorem 1 (c) for a Weibull regression** in windows without an end: where the covariates do not separate the rows, the curve `bestPHLik` has a slope and a second slope at every shape, those of the page; and its zeros are the points at which every slope of the log-likelihood is 0. -/
theorem ph_curve_slopes {rows : List (PHRow p)} (h : ∀ r ∈ rows, r.row.Legal) (hr : ∀ r ∈ rows, r.row.r = ⊤) (hs : NotSeparated rows) :
    (∀ b, 0 < b → ∃ (k w : ℝ × (Fin p → ℝ)), Highest (linLik rows b) univ k ∧ bendKK (linLik rows) (b, k) w = -bendKB (linLik rows) (b, k) ∧ HasDerivAt (bestPHLik rows) (slopeB (linLik rows) (b, k)) b ∧
      HasDerivAt (deriv (bestPHLik rows)) (bendBB (linLik rows) (b, k) + bendBK (linLik rows) (b, k) w) b) ∧
    BijOn Prod.fst {q : ℝ × (ℝ × (Fin p → ℝ)) | 0 < q.1 ∧ fderiv ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) q = 0} {b | 0 < b ∧ deriv (bestPHLik rows) b = 0} ∧
    ((¬∃ c, ∀ b, 0 < b → bestPHLik rows b = c) → ∀ alpha beta gamma, IsPeakOf (bestPHLik rows) (Ioi 0) beta ∨ ¬IsTopOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (Ioi 0 ×ˢ univ) (beta, (alpha, gamma))) := by
  have hf := hs.fullRank
  have S := linLik_smooth h hf isOpen_Ioi Subset.rfl fun b hb => rule_of_middle h hb fun r hrr => middleRule_of_top (hr r hrr) b
  have R : curveSet (linLik rows) (Ioi 0) univ = Ioi 0 := by rw [curveSet_linLik, best_at_every_shape h hr hs]
  have E : EqOn (highCurve (linLik rows) univ) (bestPHLik rows) (Ioi 0) := by have := highCurve_linLik rows; rwa [best_at_every_shape h hr hs] at this
  have ev : ∀ b ∈ Ioi (0 : ℝ), bestPHLik rows =ᶠ[𝓝 b] highCurve (linLik rows) univ := fun b hb => by filter_upwards [isOpen_Ioi.mem_nhds hb] with b' hb' using (E hb').symm
  refine ⟨fun b hb => ?_, ?_, fun hlevel alpha beta gamma => ?_⟩
  · have hbR : b ∈ curveSet (linLik rows) (Ioi 0) univ := by rw [R]; exact hb
    obtain ⟨w, w1, -, d1, d2⟩ := curve_slopes S hbR
    refine ⟨_, w, highestAt_spec hbR.2, w1, d1.congr_of_eventuallyEq (ev b hb), d2.congr_of_eventuallyEq ?_⟩
    exact (ev b hb).deriv
  · have B := flat_points S
    have e1 : {q : ℝ × (ℝ × (Fin p → ℝ)) | q ∈ Ioi (0 : ℝ) ×ˢ (univ : Set (ℝ × (Fin p → ℝ))) ∧ fderiv ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) q = 0} = {q | 0 < q.1 ∧ fderiv ℝ (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) q = 0} := by ext q; simp
    have e2 : {b | b ∈ curveSet (linLik rows) (Ioi 0) univ ∧ deriv (highCurve (linLik rows) univ) b = 0} = {b | 0 < b ∧ deriv (bestPHLik rows) b = 0} := by
      ext b
      rw [R]
      constructor
      · rintro ⟨hb, h0⟩; exact ⟨hb, by rw [(ev b hb).deriv_eq]; exact h0⟩
      · rintro ⟨hb, h0⟩; exact ⟨hb, by rw [(ev b hb).deriv_eq] at h0; exact h0⟩
    rwa [e1, e2] at B
  · by_cases ht : IsTopOf (fun q : ℝ × (ℝ × (Fin p → ℝ)) => linLik rows q.1 q.2) (Ioi 0 ×ˢ univ) (beta, (alpha, gamma))
    · left
      have A := (curve_analytic S (linLik_analytic h)).2.2 (Ioi 0) (by rw [R]) isPreconnected_Ioi isOpen_Ioi fun ⟨c, hc⟩ => hlevel ⟨c, fun b hb => by rw [← E hb]; exact hc b hb⟩
      have pk := A.2 beta ht.1.1 (alpha, gamma) ht
      have := ((isPeak_iff_highCurve S.openI S.openJ S.two.continuousOn S.concave).1 pk).2.2
      rw [R] at this
      exact isPeakOf_congr E this
    · exact Or.inr ht

end Surpyval.PhOneCurveSmooth

#print axioms Surpyval.PhOneCurveSmooth.linLik_analytic
#print axioms Surpyval.PhOneCurveSmooth.linLik_smooth
#print axioms Surpyval.PhOneCurveSmooth.ph_curve_slopes
