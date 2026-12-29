import SurpyvalProofs.SolvedManyPeaksBend
import SurpyvalProofs.CeilingRows

/-!
# The rows, down to a rate of 0

For Lemma 1 of `docs/proofs/solved_many_peaks.rst`. In the shape `b` and the factor `k` of the hazard `k e^(b y)` on the log age
`y`, the log-likelihood is a number of units times `log k` plus a function that has all derivatives for every `b > 0` and every
`k`, 0 and below included (`split_value`, `smooth_rows`). The number is that of the units known to have failed in a window
without an end, `openFound`, the page's `N_O`.
-/

open Real Set Filter Topology

namespace Surpyval.SolvedManyPeaksRows

/-! ## The chance to fail over the hazard -/

/-- `(1 - e^(-z)) / z`, and 1 at `z = 0`. -/
noncomputable def share (z : ℝ) : ℝ := dslope (fun z => -exp (-z)) 0 z

lemma share_eq {z : ℝ} (hz : z ≠ 0) : share z = (1 - exp (-z)) / z := by
  rw [share, dslope_of_ne _ hz, slope_def_field]
  simp only [neg_zero, exp_zero, sub_zero]
  ring

lemma share_zero : share 0 = 1 := by
  rw [share, dslope_same]
  have : HasDerivAt (fun z : ℝ => -exp (-z)) (-(exp (-0) * -1)) 0 := ((hasDerivAt_neg 0).exp).neg
  rw [this.deriv]; simp

lemma share_pos (z : ℝ) : 0 < share z := by
  rcases lt_trichotomy z 0 with hz | rfl | hz
  · rw [share_eq hz.ne]
    refine div_pos_of_neg_of_neg ?_ hz
    have : 1 < exp (-z) := one_lt_exp_iff.mpr (by linarith)
    linarith
  · rw [share_zero]; exact one_pos
  · rw [share_eq hz.ne']
    refine div_pos ?_ hz
    have : exp (-z) < 1 := exp_lt_one_iff.mpr (by linarith)
    linarith

lemma share_smooth : ContDiff ℝ 2 share := by
  have an : ∀ z, AnalyticAt ℝ (fun z : ℝ => -exp (-z)) z := fun z => by fun_prop
  refine contDiff_iff_contDiffAt.mpr fun z => ?_
  by_cases hz : z = 0
  · subst hz
    obtain ⟨p, hp⟩ := an 0
    exact (hp.dslope_fslope).analyticAt.contDiffAt
  · have : share =ᶠ[𝓝 z] fun z => (1 - exp (-z)) / z := by
      filter_upwards [isOpen_ne.mem_nhds hz] with w hw using share_eq hw
    refine ContDiffAt.congr_of_eventuallyEq ?_ this
    exact (contDiffAt_const.sub (contDiff_exp.contDiffAt.comp z contDiffAt_id.neg)).div contDiffAt_id hz

/-- Its log. -/
noncomputable def logShare (z : ℝ) : ℝ := log (share z)

lemma logShare_smooth : ContDiff ℝ 2 logShare := share_smooth.log fun z => (share_pos z).ne'

lemma logShare_zero : logShare 0 = 0 := by rw [logShare, share_zero, log_one]

lemma logShare_eq {z : ℝ} (hz : 0 < z) : log (1 - exp (-z)) = log z + logShare z := by
  have h : 0 < 1 - exp (-z) := by
    have : exp (-z) < 1 := exp_lt_one_iff.mpr (by linarith)
    linarith
  rw [logShare, share_eq hz.ne', log_div h.ne' hz.ne']; ring

/-! ## A row -/

/-- The weight of the row, if its unit is known to have failed in a window without an end; else 0. -/
noncomputable def Row.openFound (row : Row) : ℝ :=
  row.n * (row.exact + onEnd (fun _ => 1) row.goneBy - onEnd (fun _ => 1) row.r)

/-- What the row adds, but for `openFound * log k`. -/
noncomputable def Row.smoothPart (row : Row) (z : ℝ × ℝ) : ℝ :=
  row.n * (row.exact * (z.1 * log row.aliveAt - log row.aliveAt) - z.2 * hazSize row.l row.aliveAt z.1 +
    onEnd (fun q => log (hazSize row.aliveAt q z.1) + logShare (z.2 * hazSize row.aliveAt q z.1)) row.goneBy -
    onEnd (fun r => log (hazSize row.l r z.1) + logShare (z.2 * hazSize row.l r z.1)) row.r)

lemma onEnd_add (F G : ℝ → ℝ) (q : WithTop ℝ) : onEnd (fun x => F x + G x) q = onEnd F q + onEnd G q := by
  induction q with
  | top => simp [onEnd]
  | coe q => rfl

lemma onEnd_scaled (c : ℝ) (q : WithTop ℝ) : onEnd (fun _ => c) q = c * onEnd (fun _ => 1) q := by
  induction q with
  | top => simp [onEnd]
  | coe q => simp [onEnd]

lemma onEnd_same {F G : ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → F x = G x) : onEnd F q = onEnd G q := by
  induction q with
  | top => rfl
  | coe q => exact h q rfl

lemma split_value {row : Row} (h : row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    row.valueAt b k = Row.openFound row * log k + Row.smoothPart row (b, k) := by
  obtain ⟨-, hl, hla, hag, hlr, -⟩ := row.parts h
  have e : ∀ {p : ℝ} {q : WithTop ℝ}, 0 ≤ p → (p : WithTop ℝ) < q →
      onEnd (fun q => log (1 - exp (-(k * hazSize p q b)))) q =
        log k * onEnd (fun _ => 1) q + onEnd (fun q => log (hazSize p q b) + logShare (k * hazSize p q b)) q := by
    intro p q hp hpq
    rw [← onEnd_scaled, ← onEnd_add]
    refine onEnd_same fun x hx => ?_
    subst hx
    have hz := hazSize_pos hp (WithTop.coe_lt_coe.mp hpq) hb
    rw [logShare_eq (mul_pos hk hz), log_mul hk.ne' hz.ne']; ring
  rw [Row.valueAt, e (hl.trans hla) hag, e hl hlr, Row.openFound, Row.smoothPart]
  ring

/-- The shapes, and every number for the rate. -/
def anyRate : Set (ℝ × ℝ) := Ioi 0 ×ˢ univ

lemma isOpen_anyRate : IsOpen anyRate := isOpen_Ioi.prod isOpen_univ

lemma power_smooth {x : ℝ} (hx : 0 ≤ x) : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => x ^ z.1) anyRate := by
  rcases hx.eq_or_lt with rfl | hx
  · refine contDiffOn_const (c := (0:ℝ)) |>.congr fun z hz => ?_
    exact zero_rpow (ne_of_gt hz.1)
  · have : (fun z : ℝ × ℝ => x ^ z.1) = fun z => exp (log x * z.1) := by
      funext z; rw [rpow_def_of_pos hx]
    rw [this]
    exact (contDiff_exp.comp (contDiff_const.mul contDiff_fst)).contDiffOn

lemma hazSize_smooth {p q : ℝ} (hp : 0 ≤ p) (hq : 0 ≤ q) : ContDiffOn ℝ 2 (fun z : ℝ × ℝ => hazSize p q z.1) anyRate :=
  ((power_smooth hq).sub (power_smooth hp)).div contDiff_fst.contDiffOn fun _ hz => ne_of_gt hz.1

lemma onEnd_smooth {F : ℝ → ℝ × ℝ → ℝ} {q : WithTop ℝ} (h : ∀ x : ℝ, q = x → ContDiffOn ℝ 2 (F x) anyRate) :
    ContDiffOn ℝ 2 (fun z => onEnd (fun x => F x z) q) anyRate := by
  induction q with
  | top => exact contDiffOn_const
  | coe q => exact h q rfl

lemma part_smooth {p q : ℝ} (hp : 0 ≤ p) (hpq : p < q) :
    ContDiffOn ℝ 2 (fun z : ℝ × ℝ => log (hazSize p q z.1) + logShare (z.2 * hazSize p q z.1)) anyRate := by
  have hz := hazSize_smooth hp (hp.trans hpq.le)
  exact (hz.log fun z hz => (hazSize_pos hp hpq hz.1).ne').add
    (logShare_smooth.comp_contDiffOn (contDiff_snd.contDiffOn.mul hz))

lemma smooth_row {row : Row} (h : row.Legal) : ContDiffOn ℝ 2 (Row.smoothPart row) anyRate := by
  obtain ⟨-, hl, hla, hag, hlr, -⟩ := row.parts h
  have ha := hl.trans hla
  refine contDiffOn_const.mul (((?_ : ContDiffOn ℝ 2 _ anyRate).add ?_).sub ?_)
  · refine ContDiffOn.sub ?_ (contDiff_snd.contDiffOn.mul (hazSize_smooth hl ha))
    exact (contDiff_const.mul ((contDiff_fst.mul contDiff_const).sub contDiff_const)).contDiffOn
  · exact onEnd_smooth fun x hx => part_smooth ha (WithTop.coe_lt_coe.mp (hx ▸ hag))
  · exact onEnd_smooth fun x hx => part_smooth hl (WithTop.coe_lt_coe.mp (hx ▸ hlr))

/-! ## The sample -/

/-- The page's `N_O`: the weight of the units known to have failed in a window without an end. -/
noncomputable def openFound (rows : List Row) : ℝ := sumRows rows Row.openFound

/-- The log-likelihood but for `openFound rows * log k`. -/
noncomputable def smoothPart (rows : List Row) (z : ℝ × ℝ) : ℝ := sumRows rows fun row => Row.smoothPart row z

lemma openFound_nonneg {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : 0 ≤ openFound rows := by
  refine List.sum_nonneg fun x hx => ?_
  obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hx
  exact mul_nonneg (row.parts (h row hr)).1.le (Row.alone_nonneg (h row hr))

/-- The log-likelihood in the shape and the rate, in two parts. -/
theorem split_rows {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {b k : ℝ} (hb : 0 < b) (hk : 0 < k) :
    logLik rows (scaleAt b (k / b)) b = openFound rows * log k + smoothPart rows (b, k) := by
  have e : logLik rows (scaleAt b (k / b)) b = sumRows rows fun row => row.valueAt b k :=
    congrArg List.sum (List.map_congr_left fun row hr => Row.valueAt_eq (h row hr) hb hk)
  rw [e, openFound, smoothPart]
  clear e
  induction rows with
  | nil => simp [sumRows]
  | cons row rows ih =>
    have := ih fun r hr => h r (List.mem_cons_of_mem _ hr)
    simp only [sumRows, List.map_cons, List.sum_cons] at this ⊢
    rw [this, split_value (h row List.mem_cons_self) hb hk]; ring

/-- The second part has two derivatives, at every shape above 0 and every rate, 0 included. -/
theorem smooth_rows {rows : List Row} (h : ∀ row ∈ rows, row.Legal) : ContDiffOn ℝ 2 (smoothPart rows) anyRate := by
  induction rows with
  | nil => exact contDiffOn_const (c := (0:ℝ))
  | cons row rows ih =>
    have : smoothPart (row :: rows) = fun z => Row.smoothPart row z + smoothPart rows z := by
      funext z; simp [smoothPart, sumRows]
    rw [this]
    exact (smooth_row (h row List.mem_cons_self)).add (ih fun r hr => h r (List.mem_cons_of_mem _ hr))

end Surpyval.SolvedManyPeaksRows

#print axioms Surpyval.SolvedManyPeaksRows.split_rows
#print axioms Surpyval.SolvedManyPeaksRows.smooth_rows
