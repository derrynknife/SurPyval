import SurpyvalProofs.LateEntry
import SurpyvalProofs.TiltedMean

/-!
# The Weibull shape with late entry, and how far off one look says it is

Theorem 1 (a) and (b), Lemma 1 and Theorems 2 and 3 of `docs/proofs/weibull_direct_late.rst`: failures at known ages and units still running, each under watch from an age of its own. `watchMeasure rows` is the time under watch on the
log of the age, with the numbers of units as its density: `n(t) dt` of the page. `lateF rows b` is its mean under the weights `exp (b t)`, less the mean log age of the failures: `F(b)`.

* `late_shape_iff`: a shape above 0 is the best one exactly if `lateF` is 0 there. (When there is a best one: `best_iff_from_start` and `best_iff_late` in `LateEntry.lean`.)
* `late_look_start`, `late_look_late`: one look at any shape says how far off the best one is, if `q` is at most one half.
* `late_steps_start`, `late_steps_late`: from `q ≤ 1/4` Newton's steps go to the root, and `q` falls to its square and less each time.

`al` and `M` are any numbers with all the finite log ages of entry and end between them (`Within`), and `R = M - al`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-! ## The time under watch -/

/-- The log ages at which the unit was under watch. -/
noncomputable def Row.stretch (row : Row) : Set ℝ :=
  if row.l < row.last then if row.l = 0 then Set.Iio (log row.last) else Set.Ioo (log row.l) (log row.last) else ∅

/-- The time under watch, on the log of the age, each moment with the number of units under watch. -/
noncomputable def watchMeasure (rows : List Row) : Measure ℝ := (rows.map fun row => ENNReal.ofReal row.n • volume.restrict row.stretch).sum

/-- `F(b)` of the page. -/
noncomputable def lateF (rows : List Row) (b : ℝ) : ℝ := tiltMean (watchMeasure rows) (fun x => x) b - meanLogAge rows

/-- All log ages of entry (but for an entry at 0) and of the end are between `al` and `M`. -/
def Within (rows : List Row) (al M : ℝ) : Prop :=
  ∀ row ∈ rows, row.l < row.last → log row.last ≤ M ∧ al ≤ log row.last ∧ (row.l ≠ 0 → al ≤ log row.l)

/-- The number of units watched from the start. -/
noncomputable def fromStart (rows : List Row) : ENNReal := (rows.map fun row => if row.l < row.last ∧ row.l = 0 then ENNReal.ofReal row.n else 0).sum

lemma within_exists (rows : List Row) : ∃ al M, al ≤ M ∧ Within rows al M := by
  induction rows with
  | nil => exact ⟨0, 0, le_rfl, fun _ h => absurd h List.not_mem_nil⟩
  | cons row rows ih =>
    obtain ⟨al, M, h1, h2⟩ := ih
    refine ⟨min al (min (log row.last) (log row.l)), max M (log row.last), (min_le_left _ _).trans (h1.trans (le_max_left _ _)), fun r hr hs => ?_⟩
    rcases List.mem_cons.mp hr with rfl | hr
    · exact ⟨le_max_right _ _, (min_le_right _ _).trans (min_le_left _ _), fun _ => (min_le_right _ _).trans (min_le_right _ _)⟩
    · obtain ⟨k1, k2, k3⟩ := h2 r hr hs
      exact ⟨k1.trans (le_max_left _ _), (min_le_left _ _).trans k2, fun h => (min_le_left _ _).trans (k3 h)⟩

lemma stretch_measurable (row : Row) : MeasurableSet row.stretch := by
  unfold Row.stretch; split_ifs
  exacts [measurableSet_Iio, measurableSet_Ioo, MeasurableSet.empty]

lemma watch_cons (row : Row) (rows : List Row) : watchMeasure (row :: rows) = ENNReal.ofReal row.n • volume.restrict row.stretch + watchMeasure rows := by
  unfold watchMeasure; rw [List.map_cons, List.sum_cons]

lemma row_le_watch {rows : List Row} {row : Row} (h : row ∈ rows) : ENNReal.ofReal row.n • volume.restrict row.stretch ≤ watchMeasure rows := by
  induction rows with
  | nil => exact absurd h List.not_mem_nil
  | cons r rows ih =>
    rw [watch_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact Measure.le_add_right le_rfl
    · exact (ih h).trans (Measure.le_add_left le_rfl)

section Rows

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) {al M : ℝ} (hw : Within rows al M)

include h hf in
/-- One row: the integral of `exp (b t)` over its stretch. -/
lemma row_integral {row : Row} (hr : row ∈ rows) {b : ℝ} (hb : 0 < b) :
    IntegrableOn (fun t => exp (b * t)) row.stretch ∧ ∫ t in row.stretch, exp (b * t) = row.watch b := by
  obtain ⟨hn, hl, hlx, -⟩ := Row.ages (h row hr) (hf row hr)
  unfold Row.stretch Row.watch
  split_ifs with h1 h2
  · have hx : 0 < row.last := hl.trans_lt h1
    refine ⟨(integrableOn_exp_mul_Iic hb _).mono_set Set.Iio_subset_Iic_self, ?_⟩
    rw [← integral_Iic_eq_integral_Iio, integral_exp_mul_Iic hb, h2, zero_rpow hb.ne', sub_zero, rpow_def_of_pos hx, mul_comm]
  · have hl0 : 0 < row.l := lt_of_le_of_ne hl (Ne.symm h2)
    have hx : 0 < row.last := hl0.trans h1
    have hle : log row.l ≤ log row.last := log_le_log hl0 h1.le
    refine ⟨(integrableOn_exp_mul_Iic hb (log row.last)).mono_set fun x hx => hx.2.le, ?_⟩
    rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hle,
      ← intervalIntegral.integral_Iic_sub_Iic (integrableOn_exp_mul_Iic hb _) (integrableOn_exp_mul_Iic hb _), integral_exp_mul_Iic hb, integral_exp_mul_Iic hb,
      rpow_def_of_pos hx, rpow_def_of_pos hl0, mul_comm (log row.last), mul_comm (log row.l)]
    ring
  · have : row.l = row.last := le_antisymm hlx (not_lt.mp h1)
    simp [this]

include h hf

/-- `total` is the integral of `exp (b t)` over the time under watch: `I(b)` of the page. -/
lemma total_is_integral {b : ℝ} (hb : 0 < b) : Integrable (fun t : ℝ => exp (b * t)) (watchMeasure rows) ∧ ∫ t, exp (b * t) ∂watchMeasure rows = total rows b := by
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → Integrable (fun t : ℝ => exp (b * t)) (watchMeasure l) ∧ ∫ t, exp (b * t) ∂watchMeasure l = total l b := by
    intro l
    induction l with
    | nil => intro _; simp [watchMeasure, total]
    | cons row l ih =>
      intro hl
      obtain ⟨i1, i2⟩ := ih fun r hr => hl r (List.mem_cons_of_mem _ hr)
      have hr := hl row List.mem_cons_self
      obtain ⟨j1, j2⟩ := row_integral h hf hr hb
      have j1' : Integrable (fun t : ℝ => exp (b * t)) (ENNReal.ofReal row.n • volume.restrict row.stretch) := Integrable.smul_measure j1 ENNReal.ofReal_ne_top
      rw [watch_cons]
      refine ⟨j1'.add_measure i1, ?_⟩
      rw [integral_add_measure j1' i1, i2, integral_smul_measure, j2, ENNReal.toReal_ofReal (h row hr).1.le]
      unfold total; rw [List.map_cons, List.sum_cons, smul_eq_mul]
  exact key rows fun _ h => h

omit h hf

include hw

lemma watch_above : watchMeasure rows (Set.Ioi M) = 0 := by
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → watchMeasure l (Set.Ioi M) = 0 := by
    intro l
    induction l with
    | nil => intro _; simp [watchMeasure]
    | cons row l ih =>
      intro hl
      rw [watch_cons, add_apply, ih fun r hr => hl r (List.mem_cons_of_mem _ hr), add_zero, smul_apply, Measure.restrict_apply measurableSet_Ioi]
      have : Set.Ioi M ∩ row.stretch = ∅ := by
        refine Set.eq_empty_of_forall_notMem fun x hx => ?_
        obtain ⟨hx1, hx2⟩ := hx
        have hx1 : M < x := hx1
        unfold Row.stretch at hx2
        split_ifs at hx2 with h1 h2
        · have := (hw row (hl row List.mem_cons_self) h1).1
          have hx2 : x < log row.last := hx2
          linarith
        · have := (hw row (hl row List.mem_cons_self) h1).1
          linarith [hx2.2]
        · exact hx2
      rw [this]; simp
  exact key rows fun _ h => h

lemma watch_below : (watchMeasure rows).restrict (Set.Iio al) = fromStart rows • volume.restrict (Set.Iio al) := by
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → (watchMeasure l).restrict (Set.Iio al) = fromStart l • volume.restrict (Set.Iio al) := by
    intro l
    induction l with
    | nil => intro _; simp [watchMeasure, fromStart]
    | cons row l ih =>
      intro hl
      have ef : fromStart (row :: l) = (if row.l < row.last ∧ row.l = 0 then ENNReal.ofReal row.n else 0) + fromStart l := by
        unfold fromStart; rw [List.map_cons, List.sum_cons]
      rw [watch_cons, Measure.restrict_add, ih fun r hr => hl r (List.mem_cons_of_mem _ hr), ef, add_smul]
      congr 1
      rw [Measure.restrict_smul, Measure.restrict_restrict measurableSet_Iio]
      unfold Row.stretch
      by_cases h1 : row.l < row.last
      · obtain ⟨-, k2, k3⟩ := hw row (hl row List.mem_cons_self) h1
        by_cases h2 : row.l = 0
        · rw [ite_eq_left h1, ite_eq_left h2, ite_eq_left ⟨h1, h2⟩, Set.inter_eq_left.mpr (Set.Iio_subset_Iio k2)]
        · rw [ite_eq_left h1, ite_eq_right h2, ite_eq_right (fun h => h2 h.2)]
          have : Set.Iio al ∩ Set.Ioo (log row.l) (log row.last) = ∅ := by
            refine Set.eq_empty_of_forall_notMem fun x hx => ?_
            have hx1 : x < al := hx.1
            linarith [hx.2.1, k3 h2]
          rw [this]; simp
      · rw [ite_eq_right h1, ite_eq_right (fun h => h1 h.1)]; simp
  exact key rows fun _ h => h

omit hw in
lemma watch_finite_on (a c : ℝ) : watchMeasure rows (Set.Icc a c) ≠ ⊤ := by
  induction rows with
  | nil => simp [watchMeasure]
  | cons row l ih =>
    rw [watch_cons, add_apply, smul_apply, smul_eq_mul]
    refine ENNReal.add_ne_top.mpr ⟨ENNReal.mul_ne_top ENNReal.ofReal_ne_top ?_, ih⟩
    exact ((Measure.restrict_apply_le _ _).trans_lt (by rw [Real.volume_Icc]; exact ENNReal.ofReal_lt_top)).ne

omit hw in
lemma fromStart_ne_top : fromStart rows ≠ ⊤ := by
  induction rows with
  | nil => simp [fromStart]
  | cons row l ih =>
    unfold fromStart; rw [List.map_cons, List.sum_cons]
    refine ENNReal.add_ne_top.mpr ⟨?_, ih⟩
    split_ifs
    exacts [ENNReal.ofReal_ne_top, ENNReal.zero_ne_top]

omit hw in
include h hf in
lemma fromStart_ne_zero (hs : SomeFromStart rows) : fromStart rows ≠ 0 := by
  obtain ⟨row, hr, hs, hl⟩ := hs
  obtain ⟨hn, -, -, hs', -⟩ := Row.ages (h row hr) (hf row hr)
  have k : ENNReal.ofReal row.n ≤ fromStart rows := by
    have : (if row.l < row.last ∧ row.l = 0 then ENNReal.ofReal row.n else 0) ≤ fromStart rows :=
      List.single_le_sum (by simp) _ (List.mem_map_of_mem hr)
    rwa [ite_eq_left ⟨hs'.mp hs, hl⟩] at this
  intro h0
  rw [h0, nonpos_iff_eq_zero, ENNReal.ofReal_eq_zero] at k
  linarith

variable (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include h hf hd

omit hw in
/-- The time under watch is not all at one moment. -/
lemma watch_not_const (c : ℝ) : ¬(fun x : ℝ => x) =ᵐ[watchMeasure rows] fun _ => c := by
  obtain ⟨row, hr, -, hs⟩ := one_says h hf hd
  obtain ⟨hn, hl, -, hs', -⟩ := Row.ages (h row hr) (hf row hr)
  have hlx := hs'.mp hs
  intro he
  have k1 : watchMeasure rows {x : ℝ | ¬x = c} = 0 := ae_iff.mp he
  have k2 := le_antisymm ((row_le_watch hr) {x : ℝ | ¬x = c} |>.trans k1.le) (by simp)
  rw [smul_apply, smul_eq_mul, mul_eq_zero, ENNReal.ofReal_eq_zero] at k2
  have k3 : volume.restrict row.stretch {x : ℝ | ¬x = c} = 0 := k2.resolve_left (by linarith)
  have k4 : volume.restrict row.stretch {x : ℝ | x = c} = 0 :=
    le_antisymm ((Measure.restrict_apply_le _ _).trans (by simp)) (by simp)
  have k5 : volume.restrict row.stretch Set.univ = 0 :=
    le_antisymm ((measure_mono (show Set.univ ⊆ {x : ℝ | ¬x = c} ∪ {x : ℝ | x = c} from fun x _ => (em (x = c)).symm)).trans
      ((measure_union_le _ _).trans (by rw [k3, k4, add_zero]))) (by simp)
  rw [Measure.restrict_apply_univ] at k5
  unfold Row.stretch at k5
  rw [ite_eq_left hlx] at k5
  split_ifs at k5 with h0
  · rw [Real.volume_Iio] at k5; exact absurd k5 (by simp)
  · rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at k5
    have := log_lt_log (lt_of_le_of_ne hl (Ne.symm h0)) hlx
    linarith

omit hw in
/-- All that is needed of the measure at a shape above 0. -/
lemma watch_facts {b : ℝ} (hb : 0 < b) : b ∈ interior (ProbabilityTheory.integrableExpSet (fun x : ℝ => x) (watchMeasure rows)) ∧
    tiltInt (watchMeasure rows) (fun x => x) 0 b = total rows b ∧ 0 < tiltInt (watchMeasure rows) (fun x => x) 0 b := by
  obtain ⟨al, M, -, hw⟩ := within_exists rows
  have e : tiltInt (watchMeasure rows) (fun x => x) 0 b = total rows b := by
    unfold tiltInt; simp only [pow_zero, one_mul]; exact (total_is_integral h hf hb).2
  exact ⟨tail_all fromStart_ne_top (watch_below hw) (watch_above hw) (watch_finite_on _ _) hb, e, by rw [e]; exact total_pos h hf hd hb⟩

omit hw in
/-- **Theorem 1 (a) and (b).** A shape is the best one, with some scale, exactly if it is above 0 and the mean of the log age under watch, weighted by `exp (b t)`, is the mean log age of the failures. -/
theorem late_shape_iff (b : ℝ) : (∃ a, IsBest rows a b) ↔ 0 < b ∧ lateF rows b = 0 := by
  have hD := failedWeight_pos h hf hd
  set μ := watchMeasure rows
  have facts := fun b hb => watch_facts h hf hd (b := b) hb
  have dF : ∀ b, 0 < b → HasDerivAt (lateF rows) (tiltVar μ (fun x => x) b) b := fun b hb => (hasDeriv_tiltMean (facts b hb).1 (facts b hb).2.2).sub_const _
  have mono : StrictMonoOn (lateF rows) (Set.Ioi 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun b hb => (dF b hb).continuousAt.continuousWithinAt) fun b hb => ?_
    rw [interior_Ioi] at hb
    rw [(dF b hb).deriv]
    exact tiltVar_pos (facts b hb).1 (facts b hb).2.2 (watch_not_const h hf hd)
  -- the slope of the ridge
  have dR : ∀ b, 0 < b → HasDerivAt (ridge rows) (-(failedWeight rows * lateF rows b)) b := fun b hb => by
    have hT := total_pos h hf hd hb
    have ev : (fun b => failedWeight rows * (log (failedWeight rows) - (log (tiltInt μ (fun x => x) 0 b) - b * meanLogAge rows) - meanLogAge rows - 1)) =ᶠ[𝓝 b] ridge rows := by
      filter_upwards [eventually_gt_nhds hb] with c hc
      unfold ridge; rw [log_scaled h hf hd hc, (facts c hc).2.1]
    have d := hasDeriv_tiltInt (facts b hb).1 0
    refine HasDerivAt.congr_of_eventuallyEq ?_ ev.symm
    refine ((((((d.log (facts b hb).2.2.ne').sub ((hasDerivAt_id b).mul_const (meanLogAge rows))).const_sub (log (failedWeight rows))).sub_const (meanLogAge rows)).sub_const 1).const_mul
      (failedWeight rows)).congr_deriv ?_
    unfold lateF tiltMean; simp only [zero_add]; ring
  constructor
  · rintro ⟨a, ha, hb, hbest⟩
    refine ⟨hb, ?_⟩
    have top : ∀ b', 0 < b' → ridge rows b' ≤ ridge rows b := fun b' hb' => by
      rw [← eq_ridge h hf hd hb']
      refine (hbest _ _ (scaleOf_pos (p := (b', _)) hb') hb').trans ?_
      have := le_ridge h hf hd hb (log (b * a ^ (-b)))
      rwa [scaleOf_chart a b ha hb] at this
    have loc : IsLocalMax (ridge rows) b := (eventually_gt_nhds hb).mono fun c hc => top c hc
    have := loc.hasDerivAt_eq_zero (dR b hb)
    rcases mul_eq_zero.mp (neg_eq_zero.mp this) with h0 | h0
    · exact absurd h0 hD.ne'
    · exact h0
  · rintro ⟨hb, hF⟩
    refine ⟨_, scaleOf_pos (p := (b, log (failedWeight rows / total rows b))) hb, hb, fun a' b' ha' hb' => ?_⟩
    rw [eq_ridge h hf hd hb, ← scaleOf_chart a' b' ha' hb']
    refine (le_ridge h hf hd hb' _).trans ?_
    rcases le_total b' b with hle | hle
    · have : MonotoneOn (ridge rows) (Set.Ioc 0 b) := by
        refine monotoneOn_of_deriv_nonneg (convex_Ioc 0 b) (fun c hc => (dR c hc.1).continuousAt.continuousWithinAt)
          (fun c hc => (dR c (interior_subset hc).1).differentiableAt.differentiableWithinAt) fun c hc => ?_
        have hc := interior_subset hc
        rw [(dR c hc.1).deriv]
        have := mono.monotoneOn hc.1 hb hc.2
        rw [hF] at this
        have := mul_nonpos_of_nonneg_of_nonpos hD.le this
        linarith
      exact this ⟨hb', hle⟩ ⟨hb, le_rfl⟩ hle
    · have : AntitoneOn (ridge rows) (Set.Ici b) := by
        refine antitoneOn_of_deriv_nonpos (convex_Ici b) (fun c hc => (dR c (hb.trans_le hc)).continuousAt.continuousWithinAt)
          (fun c hc => (dR c (hb.trans_le (interior_subset hc))).differentiableAt.differentiableWithinAt) fun c hc => ?_
        have hc : b ≤ c := interior_subset hc
        have hc0 := hb.trans_le hc
        rw [(dR c hc0).deriv]
        have := mono.monotoneOn hb hc0 hc
        rw [hF] at this
        have := mul_nonneg hD.le this
        linarith
      exact this (mem_Ici.mpr le_rfl) (mem_Ici.mpr hle) hle

omit hd in
/-- the conditions of `OneLook.lean`, with units watched from the start: `k = R + 6 / b`, at every shape above 0 -/
theorem late_slowBend_start (haM : al ≤ M) (hs : SomeFromStart rows) :
    SlowBend (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (tiltThird (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b) (Set.Ioi 0) :=
  slowBend_tail (fromStart_ne_zero h hf hs) fromStart_ne_top haM (watch_below hw) (watch_above hw) (watch_finite_on _ _) (meanLogAge rows)

omit hd in
/-- With all units late the time under watch is finite, and between the ends. -/
lemma late_finite (hlate : AllLate rows) : IsFiniteMeasure (watchMeasure rows) ∧ (∀ᵐ x ∂watchMeasure rows, al ≤ x) ∧ ∀ᵐ x ∂watchMeasure rows, x ≤ M := by
  have z : fromStart rows = 0 := by
    unfold fromStart
    refine List.sum_eq_zero fun y hy => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    refine ite_eq_right fun hc => ?_
    have := hlate row hr ((Row.ages (h row hr) (hf row hr)).2.2.2.1.mpr hc.1)
    linarith [hc.2]
  have below : watchMeasure rows (Set.Iio al) = 0 := by
    have := congrArg (fun ν => ν Set.univ) (watch_below hw)
    simpa [z] using this
  have fin : IsFiniteMeasure (watchMeasure rows) := by
    refine ⟨(measure_mono (show Set.univ ⊆ Set.Iio al ∪ (Set.Icc al M ∪ Set.Ioi M) from fun x _ => ?_)).trans_lt
      ((measure_union_le _ _).trans_lt (by
        rw [below, zero_add]
        refine (measure_union_le _ _).trans_lt ?_
        rw [watch_above hw, add_zero]; exact lt_top_iff_ne_top.mpr (watch_finite_on _ _)))⟩
    rcases lt_or_ge x al with h1 | h1
    · exact Or.inl h1
    · rcases le_or_gt x M with h2 | h2
      exacts [Or.inr (Or.inl ⟨h1, h2⟩), Or.inr (Or.inr h2)]
  exact ⟨fin, ae_iff.mpr (by simp only [not_le]; exact below), ae_iff.mpr (by simp only [not_le]; exact watch_above hw)⟩

/-- and with none: `k = R`, at every number -/
theorem late_slowBend_late (hlate : AllLate rows) :
    SlowBend (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (tiltThird (watchMeasure rows) fun x => x) (fun _ => M - al) Set.univ := by
  obtain ⟨fin, below, above⟩ := late_finite h hf hw hlate
  exact slowBend_bounded aemeasurable_id' below above (watch_not_const h hf hd) (meanLogAge rows)

/-- **Theorem 2, units watched from the start.** One look at `b`, with `q ≤ 1/2`: there is a best Weibull, and its shape is at most `-log (1 - q) / k` from `b`. -/
theorem late_look_start (haM : al ≤ M) (hs : SomeFromStart rows) {b : ℝ} (hb : 0 < b)
    (hq : lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b) b ≤ 1 / 2) :
    ∃ a r, IsBest rows a r ∧ |r - b| ≤ -log (1 - lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b) b) / (M - al + 6 / b) := by
  obtain ⟨r, h1, h2, h3⟩ := (late_slowBend_start h hf hw haM hs).look hb hq
  obtain ⟨a, ha⟩ := (late_shape_iff h hf hd r).mpr ⟨h1, h2⟩
  exact ⟨a, r, ha, h3⟩

/-- **Theorem 2, all units late.** The root can be 0 or below; then there is no best Weibull. -/
theorem late_look_late (hlate : AllLate rows) {b : ℝ} (hq : lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) b ≤ 1 / 2) :
    ∃ r, |r - b| ≤ -log (1 - lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) b) / (M - al) ∧
      ∀ s, (∃ a, IsBest rows a s) ↔ s = r ∧ 0 < r := by
  have sb := late_slowBend_late h hf hw hd hlate
  obtain ⟨r, h1, h2, h3⟩ := sb.look (mem_univ b) hq
  have mono : StrictMono (lateF rows) := strictMono_of_deriv_pos fun c => by rw [(sb.d0 c (mem_univ c)).deriv]; exact sb.pos c (mem_univ c)
  refine ⟨r, h3, fun s => ?_⟩
  rw [late_shape_iff h hf hd]
  constructor
  · rintro ⟨hs, hs0⟩
    have := mono.injective (hs0.trans h2.symm)
    exact ⟨this, this ▸ hs⟩
  · rintro ⟨rfl, hs⟩; exact ⟨hs, h2⟩

/-- **Theorem 3, units watched from the start.** From `q ≤ 1/4` Newton's steps go to the best shape. How fast is in `SlowBend.steps`. -/
theorem late_steps_start (haM : al ≤ M) (hs : SomeFromStart rows) {b : ℝ} (hb : 0 < b)
    (hq : lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun b => M - al + 6 / b) b ≤ 1 / 4) :
    ∃ a r, IsBest rows a r ∧ Tendsto (fun i => (fun b => b - lateF rows b / tiltVar (watchMeasure rows) (fun x => x) b)^[i] b) atTop (𝓝 r) := by
  have sb := late_slowBend_start h hf hw haM hs
  have mono : StrictMonoOn (lateF rows) (Set.Ioi 0) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun c hc => (sb.d0 c hc).continuousAt.continuousWithinAt) fun c hc => ?_
    rw [interior_Ioi] at hc
    rw [(sb.d0 c hc).deriv]; exact sb.pos c hc
  have hR : 0 < M - al := by
    refine lt_of_le_of_ne (sub_nonneg.mpr haM) fun h0 => ?_
    -- else all ends are at one age, which explains every row
    obtain ⟨a, r, hbest, -⟩ := late_look_start h hf hw hd haM hs hb (hq.trans (by norm_num))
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
  obtain ⟨r, h1, h2, h3, -⟩ := sb.steps hb hq ⟨M - al, hR, fun x hx => by
    have : 0 < 6 / x := div_pos (by norm_num) hx
    linarith⟩ fun r hr r' hr' e e' => mono.injOn hr hr' (e.trans e'.symm)
  obtain ⟨a, ha⟩ := (late_shape_iff h hf hd r).mpr ⟨h1, h2⟩
  exact ⟨a, r, ha, h3⟩

/-- **Theorem 3, all units late.** -/
theorem late_steps_late (hlate : AllLate rows) {b : ℝ} (hq : lookSize (lateF rows) (tiltVar (watchMeasure rows) fun x => x) (fun _ => M - al) b ≤ 1 / 4) :
    ∃ r, Tendsto (fun i => (fun b => b - lateF rows b / tiltVar (watchMeasure rows) (fun x => x) b)^[i] b) atTop (𝓝 r) ∧ ∀ s, (∃ a, IsBest rows a s) ↔ s = r ∧ 0 < r := by
  have sb := late_slowBend_late h hf hw hd hlate
  have mono : StrictMono (lateF rows) := strictMono_of_deriv_pos fun c => by rw [(sb.d0 c (mem_univ c)).deriv]; exact sb.pos c (mem_univ c)
  obtain ⟨r, h1, h2, h3, -⟩ := sb.steps (mem_univ b) hq ⟨M - al, sb.kpos 0 (mem_univ 0), fun x _ => le_rfl⟩ fun r _ r' _ e e' => mono.injective (e.trans e'.symm)
  refine ⟨r, h3, fun s => ?_⟩
  rw [late_shape_iff h hf hd]
  constructor
  · rintro ⟨hs, hs0⟩
    have := mono.injective (hs0.trans h2.symm)
    exact ⟨this, this ▸ hs⟩
  · rintro ⟨rfl, hs⟩; exact ⟨hs, h2⟩

end Rows

end Surpyval

#print axioms Surpyval.late_shape_iff
#print axioms Surpyval.late_look_start
#print axioms Surpyval.late_look_late
#print axioms Surpyval.late_steps_start
#print axioms Surpyval.late_steps_late
