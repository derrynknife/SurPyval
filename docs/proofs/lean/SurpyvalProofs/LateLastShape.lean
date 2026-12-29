import SurpyvalProofs.LateSearch
import SurpyvalProofs.LateLastSteps

/-!
# The last steps to a Weibull shape with late entry, and the likelihood that is lost

`docs/proofs/weibull_direct_late.rst`, "Good proposals": failures at known ages and units still running, each under watch from an age of its own.

* `late_last_steps_start`, `late_last_steps_late`: from a look with `q ≤ 1/4` each further place is Newton's or Halley's, as `fitters/direct_shape.py` takes them. In any order they go to the best shape, `q ≤ 0.94 ^ n / 4` after `n` of them, and
  each look says how far off it is. With units watched from the start Halley's step is that for `log (1 + b F)` in the log of `b`, and is taken only where `|b F| ≤ 1/2`.
* `late_lost_start`, `late_lost_late`: the log-likelihood of any Weibull is at most `r |F(b)| (-log (1 - q)) / k` above the best one of the shape `b`, `r` the number of failures: the gap that a fit reports.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateLast

/-- Newton's place, `now - at.mean / at.second`. -/
noncomputable def newtonAt (rows : List Row) (b : ℝ) : ℝ := b - lateF rows b / tiltVar (watchMeasure rows) (fun x => x) b

/-- Halley's place in the log of the shape, `now * _factor(now, at)`. -/
noncomputable def factorAt (rows : List Row) (b : ℝ) : ℝ :=
  b * exp (LateHalley.halleyLog (b * lateF rows b) (b ^ 2 * tiltVar (watchMeasure rows) (fun x => x) b) (b ^ 3 * tiltThird (watchMeasure rows) (fun x => x) b))

/-- Halley's place in the shape itself, `now - _step(at)`. -/
noncomputable def stepAt (rows : List Row) (b : ℝ) : ℝ := halleyPlace (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (tiltThird (watchMeasure rows) fun x => x) b

/-- `q` with units watched from the start, for log ages between `al` and `M`. -/
noncomputable def qStart (rows : List Row) (al M b : ℝ) : ℝ := lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b) b

/-- `q` if all units entered late. -/
noncomputable def qLate (rows : List Row) (al M b : ℝ) : ℝ := lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) b

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include h hf hd

lemma lateF_deriv {b : ℝ} (hb : 0 < b) : HasDerivAt (lateF rows) (tiltVar (watchMeasure rows) (fun x => x) b) b := by
  obtain ⟨f1, -, f3⟩ := watch_facts h hf hd hb
  exact (hasDeriv_tiltMean f1 f3).sub_const _

lemma lateF_mono : StrictMonoOn (lateF rows) (Set.Ioi 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun b hb => (lateF_deriv h hf hd hb).continuousAt.continuousWithinAt) fun b hb => ?_
  rw [interior_Ioi] at hb
  rw [(lateF_deriv h hf hd hb).deriv]
  obtain ⟨f1, -, f3⟩ := watch_facts h hf hd hb
  exact tiltVar_pos f1 f3 (watch_not_const h hf hd)

/-- The slope of the likelihood along the best scales is `-r F(b)`. -/
lemma ridge_deriv {b : ℝ} (hb : 0 < b) : HasDerivAt (ridge rows) (-(failedWeight rows * lateF rows b)) b := by
  have facts := fun b hb => watch_facts h hf hd (b := b) hb
  have ev : (fun b => failedWeight rows * (log (failedWeight rows) - (log (tiltInt (watchMeasure rows) (fun x => x) 0 b) - b * meanLogAge rows) - meanLogAge rows - 1)) =ᶠ[𝓝 b] ridge rows := by
    filter_upwards [eventually_gt_nhds hb] with c hc
    unfold ridge; rw [log_scaled h hf hd hc, (facts c hc).2.1]
  have d := hasDeriv_tiltInt (facts b hb).1 0
  refine HasDerivAt.congr_of_eventuallyEq ?_ ev.symm
  refine ((((((d.log (facts b hb).2.2.ne').sub ((hasDerivAt_id b).mul_const (meanLogAge rows))).const_sub (log (failedWeight rows))).sub_const (meanLogAge rows)).sub_const 1).const_mul
    (failedWeight rows)).congr_deriv ?_
  unfold lateF tiltMean; simp only [zero_add]; ring

/-- It is concave: below each of its tangents. -/
lemma ridge_tangent {b c : ℝ} (hb : 0 < b) (hc : 0 < c) : ridge rows c ≤ ridge rows b - failedWeight rows * lateF rows b * (c - b) := by
  have hD := failedWeight_pos h hf hd
  have mono := (lateF_mono h hf hd).monotoneOn
  set φ : ℝ → ℝ := fun x => ridge rows x + failedWeight rows * lateF rows b * (x - b) with hφ
  have dφ : ∀ x, 0 < x → HasDerivAt φ (failedWeight rows * (lateF rows b - lateF rows x)) x := fun x hx => by
    refine ((ridge_deriv h hf hd hx).add (((hasDerivAt_id x).sub_const b).const_mul (failedWeight rows * lateF rows b))).congr_deriv ?_
    ring
  have key : φ c ≤ φ b := by
    rcases le_total c b with hle | hle
    · refine monotoneOn_of_deriv_nonneg (convex_Icc c b) (fun x hx => (dφ x (hc.trans_le hx.1)).continuousAt.continuousWithinAt)
        (fun x hx => (dφ x (hc.trans_le (interior_subset hx).1)).differentiableAt.differentiableWithinAt) (fun x hx => ?_) ⟨le_rfl, hle⟩ ⟨hle, le_rfl⟩ hle
      have hx := interior_subset hx
      rw [(dφ x (hc.trans_le hx.1)).deriv]
      exact mul_nonneg hD.le (sub_nonneg.mpr (mono (hc.trans_le hx.1) hb hx.2))
    · refine antitoneOn_of_deriv_nonpos (convex_Icc b c) (fun x hx => (dφ x (hb.trans_le hx.1)).continuousAt.continuousWithinAt)
        (fun x hx => (dφ x (hb.trans_le (interior_subset hx).1)).differentiableAt.differentiableWithinAt) (fun x hx => ?_) ⟨le_rfl, hle⟩ ⟨hle, le_rfl⟩ hle
      have hx := interior_subset hx
      rw [(dφ x (hb.trans_le hx.1)).deriv]
      exact mul_nonpos_of_nonneg_of_nonpos hD.le (sub_nonpos.mpr (mono hb (hb.trans_le hx.1) hx.1))
  simp only [hφ, sub_self, mul_zero, add_zero] at key
  linarith

/-- What any Weibull can be above the best one of the shape `b`, if `F` is not above 0 before `r` nor below 0 after it. -/
theorem lost_by {b r : ℝ} (hb : 0 < b) (hr : 0 < r → lateF rows r = 0) (hr' : r ≤ 0 → 0 ≤ lateF rows b) {a' b' : ℝ} (ha' : 0 < a') (hb' : 0 < b') :
    logLik rows a' b' ≤ logLik rows (scaleOf (b, log (failedWeight rows / total rows b))) b + failedWeight rows * |lateF rows b| * |r - b| := by
  have hD := failedWeight_pos h hf hd
  have mono := (lateF_mono h hf hd).monotoneOn
  rw [eq_ridge h hf hd hb, ← scaleOf_chart a' b' ha' hb']
  refine (le_ridge h hf hd hb' _).trans ?_
  -- the likelihood is highest at the root
  have pos : ∀ t, 0 ≤ failedWeight rows * |lateF rows b| * |t| := fun t => by positivity
  have way : ∀ c, 0 < c → |c - b| ≤ |r - b| → ridge rows c ≤ ridge rows b + failedWeight rows * |lateF rows b| * |r - b| := fun c hc hcr => by
    refine (ridge_tangent h hf hd hb hc).trans ?_
    have k1 : -(lateF rows b * (c - b)) ≤ |lateF rows b| * |c - b| := by rw [← abs_mul]; exact neg_le_abs _
    have k2 := mul_le_mul_of_nonneg_left hcr (abs_nonneg (lateF rows b))
    have := mul_le_mul_of_nonneg_left (k1.trans k2) hD.le
    linarith
  rcases le_or_gt r 0 with r0 | r0
  · have hF := hr' r0
    rcases le_total b' b with hle | hle
    · refine way b' hb' ?_
      rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
    · have := ridge_tangent h hf hd hb hb'
      have : 0 ≤ failedWeight rows * lateF rows b * (b' - b) := mul_nonneg (mul_nonneg hD.le hF) (by linarith)
      linarith [pos (r - b)]
  · have := ridge_tangent h hf hd r0 hb'
    rw [hr r0, mul_zero, zero_mul, sub_zero] at this
    exact this.trans (way r r0 le_rfl)

variable {al M : ℝ} (hw : Within rows al M)

include hw

/-- **Units watched from the start: the likelihood that is lost.** One look at `b` with `q ≤ 1/2`: no Weibull has a log-likelihood above that of the shape `b` with its best scale by more than `r |F(b)| (-log (1 - q)) / k`. -/
theorem late_lost_start (haM : al ≤ M) (hs : SomeFromStart rows) {b : ℝ} (hb : 0 < b) (hq : qStart rows al M b ≤ 1 / 2) {a' b' : ℝ} (ha' : 0 < a') (hb' : 0 < b') :
    logLik rows a' b' ≤ logLik rows (scaleOf (b, log (failedWeight rows / total rows b))) b +
      failedWeight rows * |lateF rows b| * (-log (1 - qStart rows al M b) / (M - al + 6 / b)) := by
  obtain ⟨a, r, hbest, hd2⟩ := late_look_start h hf hw hd haM hs hb hq
  obtain ⟨hr0, hr⟩ := (late_shape_iff h hf hd r).mp ⟨a, hbest⟩
  have := lost_by h hf hd hb (fun _ => hr) (fun h0 => absurd hr0 (not_lt.mpr h0)) ha' hb'
  have := mul_le_mul_of_nonneg_left hd2 (mul_nonneg (failedWeight_pos h hf hd).le (abs_nonneg (lateF rows b)))
  unfold qStart; linarith

/-- **All units late: the likelihood that is lost.** It holds as well where there is no best Weibull. -/
theorem late_lost_late (hlate : AllLate rows) {b : ℝ} (hb : 0 < b) (hq : qLate rows al M b ≤ 1 / 2) {a' b' : ℝ} (ha' : 0 < a') (hb' : 0 < b') :
    logLik rows a' b' ≤ logLik rows (scaleOf (b, log (failedWeight rows / total rows b))) b +
      failedWeight rows * |lateF rows b| * (-log (1 - qLate rows al M b) / (M - al)) := by
  have sb := late_slowBend_late h hf hw hd hlate
  obtain ⟨r, -, hr, hd2⟩ := sb.look (mem_univ b) hq
  have mono : StrictMono (lateF rows) := strictMono_of_deriv_pos fun c => by rw [(sb.d0 c (mem_univ c)).deriv]; exact sb.pos c (mem_univ c)
  have := lost_by h hf hd hb (fun _ => hr) (fun h0 => by rw [← hr]; exact mono.monotone (h0.trans hb.le)) ha' hb'
  have := mul_le_mul_of_nonneg_left hd2 (mul_nonneg (failedWeight_pos h hf hd).le (abs_nonneg (lateF rows b)))
  unfold qLate; linarith

/-- **Theorem 2 in round numbers.** With units watched from the start the best shape is at most `1.39 q / k` from `b`, and at most `0.24 q b`. -/
theorem late_look_share (haM : al ≤ M) (hs : SomeFromStart rows) {b : ℝ} (hb : 0 < b) (hq : qStart rows al M b ≤ 1 / 2) :
    ∃ a r, IsBest rows a r ∧ |r - b| ≤ 1.39 * qStart rows al M b / (M - al + 6 / b) ∧ |r - b| ≤ 0.24 * qStart rows al M b * b := by
  obtain ⟨r, hr0, h0, hd2⟩ := (late_slowBend_start h hf hw haM hs).look' hb hq
  obtain ⟨a, ha⟩ := (late_shape_iff h hf hd r).mpr ⟨hr0, h0⟩
  refine ⟨a, r, ha, hd2, hd2.trans ?_⟩
  have sb := late_slowBend_start h hf hw haM hs
  have q0 : 0 ≤ qStart rows al M b := div_nonneg (mul_nonneg (sb.kpos b hb).le (abs_nonneg _)) (sb.pos b hb).le
  have k6 : 6 / b ≤ M - al + 6 / b := by linarith
  have p6 : 0 < 6 / b := by positivity
  change 1.39 * qStart rows al M b / (M - al + 6 / b) ≤ _
  refine (div_le_div_of_nonneg_left (by positivity) p6 k6).trans ?_
  have : 1.39 * qStart rows al M b / (6 / b) = 1.39 / 6 * (qStart rows al M b * b) := by field_simp
  rw [this]
  have : 0 ≤ qStart rows al M b * b := mul_nonneg q0 hb.le
  linarith

/-- **The last steps with units watched from the start.** From a look with `q ≤ 1/4`, let each next place be Newton's, or Halley's in the log of the shape if `|b F| ≤ 1/2`. Then there is a best Weibull, the places go to its shape,
`q ≤ 0.94 ^ n / 4` after `n` of them and `q ≤ 0.6 ^ n / 8` after `12 + n`, and each look says how far off its place is. -/
theorem late_last_steps_start (haM : al ≤ M) (hs : SomeFromStart rows) {T : ℕ → ℝ} (h0 : 0 < T 0) (hq : qStart rows al M (T 0) ≤ 1 / 4)
    (hT : ∀ i, T (i + 1) = newtonAt rows (T i) ∨ |T i * lateF rows (T i)| ≤ 1 / 2 ∧ T (i + 1) = factorAt rows (T i)) :
    ∃ a r, IsBest rows a r ∧ Tendsto T atTop (𝓝 r) ∧ ∀ n, 0 < T n ∧ qStart rows al M (T n) ≤ 0.94 ^ n / 4 ∧ qStart rows al M (T (12 + n)) ≤ 0.6 ^ n / 8 ∧
      |r - T n| ≤ -log (1 - qStart rows al M (T n)) / (M - al + 6 / T n) := by
  have sb := late_slowBend_start h hf hw haM hs
  -- there is more than one age
  have hR : 0 < M - al := by
    refine lt_of_le_of_ne (sub_nonneg.mpr haM) fun h0' => ?_
    obtain ⟨a, r, hbest, -⟩ := late_look_start h hf hw hd haM hs h0 (hq.trans (by norm_num))
    refine (best_iff_from_start h hf hd hs).mp ⟨a, r, hbest⟩ ⟨exp M, exp_pos M, fun row hr => ?_⟩
    obtain ⟨-, hl, -, -⟩ := Row.ages (h row hr) (hf row hr)
    have at_M : row.l < row.last → row.last = exp M := fun hlt => by
      obtain ⟨k1, k2, -⟩ := hw row hr hlt
      rw [← exp_log (hl.trans_lt hlt)]; congr 1; linarith
    obtain ⟨-, x, hx | hx⟩ := hf row hr
    · have hlx : row.l < x := by have := (h row hr).2.2; rw [hx] at this; exact this.1
      have e : x = exp M := by have := at_M (by simp only [Row.last, hx]; exact hlx); simpa only [Row.last, hx] using this
      simp only [Row.ExplainedBy, hx]; exact ⟨e.le, fun _ => e.ge⟩
    · simp only [Row.ExplainedBy, hx]
      intro hlx
      have := at_M (by simp only [Row.last, hx]; exact hlx)
      simp only [Row.last, hx] at this; exact this.le
  have good : ∀ i, Good (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b) (Set.Ioi 0) T i := fun i hi hqi => by
    have hi : 0 < T i := hi
    rcases hT i with e | ⟨hx, e⟩
    · rw [e]; exact newton_last_step sb hi hqi
    · rw [e]
      have third := third_tail (fromStart_ne_zero h hf hs) fromStart_ne_top haM (watch_below hw) (watch_above hw) (watch_finite_on _ _) hi
      have a1 : |tiltThird (watchMeasure rows) (fun x => x) (T i)| ≤ (M - al + 6 / T i - 3 / T i) * tiltVar (watchMeasure rows) (fun x => x) (T i) := by
        rwa [show M - al + 6 / T i - 3 / T i = M - al + 3 / T i by ring]
      have a2 : 6 ≤ T i * (M - al + 6 / T i) := by
        have : T i * (M - al + 6 / T i) = T i * (M - al) + 6 := by field_simp
        rw [this]; nlinarith
      obtain ⟨k1, k2⟩ := halley_log_step sb hi hi a1 a2 hqi hx
      exact ⟨k1, k2, fun near => halley_log_step_near sb hi hi a1 a2 near hx⟩
  have low : ∃ K, 0 < K ∧ ∀ x ∈ Set.Ioi (0:ℝ), K ≤ M - al + 6 / x := ⟨M - al, hR, fun x hx => by
    have : 0 < 6 / x := div_pos (by norm_num) hx
    linarith⟩
  have one : ∀ r ∈ Set.Ioi (0:ℝ), ∀ r' ∈ Set.Ioi (0:ℝ), lateF rows r = 0 → lateF rows r' = 0 → r = r' := fun r hr r' hr' e e' => (lateF_mono h hf hd).injOn hr hr' (e.trans e'.symm)
  obtain ⟨r, hr0, hr, all, lim⟩ := last_steps sb h0 hq good low one
  obtain ⟨a, ha⟩ := (late_shape_iff h hf hd r).mpr ⟨hr0, hr⟩
  exact ⟨a, r, ha, lim, fun n => ⟨(all n).1, (all n).2.1, last_steps_fast sb h0 hq good low one n, (all n).2.2⟩⟩

/-- **The last steps if all entered late**: Newton's, or Halley's in the shape itself. They go to the root `r`, whose sign says whether there is a best Weibull. -/
theorem late_last_steps_late (hlate : AllLate rows) {T : ℕ → ℝ} (hq : qLate rows al M (T 0) ≤ 1 / 4)
    (hT : ∀ i, T (i + 1) = newtonAt rows (T i) ∨ T (i + 1) = stepAt rows (T i)) :
    ∃ r, Tendsto T atTop (𝓝 r) ∧ (∀ s, (∃ a, IsBest rows a s) ↔ s = r ∧ 0 < r) ∧ ∀ n, qLate rows al M (T n) ≤ 0.94 ^ n / 4 ∧ qLate rows al M (T (12 + n)) ≤ 0.6 ^ n / 8 ∧
      |r - T n| ≤ -log (1 - qLate rows al M (T n)) / (M - al) := by
  have sb := late_slowBend_late h hf hw hd hlate
  have mono : StrictMono (lateF rows) := strictMono_of_deriv_pos fun c => by rw [(sb.d0 c (mem_univ c)).deriv]; exact sb.pos c (mem_univ c)
  have good : ∀ i, Good (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) Set.univ T i := fun i hi hqi => by
    rcases hT i with e | e
    · rw [e]; exact newton_last_step sb hi hqi
    · rw [e]
      obtain ⟨-, k1, k2⟩ := halley_step sb hi (fun _ _ => rfl) hqi
      have n0 : 0 ≤ lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) (T i) :=
        div_nonneg (mul_nonneg (sb.kpos _ hi).le (abs_nonneg _)) (sb.pos _ hi).le
      exact ⟨k1, k2.trans (by nlinarith), fun _ => k2.trans (by nlinarith)⟩
  have low : ∃ K, 0 < K ∧ ∀ x ∈ (Set.univ : Set ℝ), K ≤ M - al := ⟨M - al, sb.kpos 0 (mem_univ 0), fun x _ => le_rfl⟩
  have one : ∀ r ∈ (Set.univ : Set ℝ), ∀ r' ∈ (Set.univ : Set ℝ), lateF rows r = 0 → lateF rows r' = 0 → r = r' := fun r _ r' _ e e' => mono.injective (e.trans e'.symm)
  obtain ⟨r, -, hr, all, lim⟩ := last_steps sb (mem_univ _) hq good low one
  refine ⟨r, lim, fun s => ?_, fun n => ⟨(all n).2.1, last_steps_fast sb (mem_univ _) hq good low one n, (all n).2.2⟩⟩
  rw [late_shape_iff h hf hd]
  constructor
  · rintro ⟨hs, hs0⟩
    have := mono.injective (hs0.trans hr.symm)
    exact ⟨this, this ▸ hs⟩
  · rintro ⟨rfl, hs⟩; exact ⟨hs, hr⟩

end Surpyval.LateLast

#print axioms Surpyval.LateLast.late_lost_start
#print axioms Surpyval.LateLast.late_lost_late
#print axioms Surpyval.LateLast.late_look_share
#print axioms Surpyval.LateLast.late_last_steps_start
#print axioms Surpyval.LateLast.late_last_steps_late
