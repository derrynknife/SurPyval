import SurpyvalProofs.LateLook

/-!
# The Gompertz

SurPyval's `Gompertz` has the hazard `rate * exp (shape * x)`, with any number as the shape: 0 is the Exponential, and below 0 some units never fail. The rows are failures at known ages and units still running, each under watch
from an age of its own (0 for from the start).

* `gompertz_best_iff`: `(shape, rate)` is the best answer exactly if the mean age under watch, each moment weighted by the number of units under watch and `exp (shape * age)`, is the mean age of the failures, and the rate is the number of
  failures over the weighted time.
* `gompertz_one_best`: there is one at most. `gompertz_best_exists_iff`: there is one exactly if some failure came before the greatest age that anybody reached.
* `gompertz_rising_iff`: the best shape is above 0 exactly if the plain mean age under watch is below the mean age of the failures.
* `gompertz_look`, `gompertz_steps`: one look says how far off the best shape is, and Newton's steps go to it.

This is Theorem 6 of `docs/proofs/weibull_direct_late.rst` for the Gompertz.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-! ## The law and the likelihood -/

/-- The cumulative hazard at the age `x` (`Gompertz.Hf`). -/
noncomputable def gompHaz (shape rate x : ℝ) : ℝ := if shape = 0 then rate * x else rate / shape * (exp (shape * x) - 1)

/-- The chance to live longer than `x` (`Gompertz.sf`). -/
noncomputable def gompSurv (shape rate x : ℝ) : ℝ := exp (-gompHaz shape rate x)

/-- The density (`Gompertz.df`). -/
noncomputable def gompDens (shape rate x : ℝ) : ℝ := rate * exp (shape * x) * exp (-gompHaz shape rate x)

/-- What a failure at a known age, or a unit still running, adds to the log-likelihood, given that it lived to its age of entry. -/
noncomputable def gompRow (shape rate : ℝ) (row : Row) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * (log (gompDens shape rate x) - log (gompSurv shape rate row.l))
  | .running x => row.n * (log (gompSurv shape rate x) - log (gompSurv shape rate row.l))
  | _ => 0

noncomputable def gompLik (rows : List Row) (shape rate : ℝ) : ℝ := (rows.map (gompRow shape rate)).sum

def IsGompBest (rows : List Row) (shape rate : ℝ) : Prop := 0 < rate ∧ ∀ shape' rate', 0 < rate' → gompLik rows shape' rate' ≤ gompLik rows shape rate

/-- The mean age of the failures. -/
noncomputable def meanAge (rows : List Row) : ℝ := (rows.map fun row => row.failed * row.last).sum / failedWeight rows

/-- The time under watch, on the age, each moment with the number of units under watch. -/
noncomputable def ageMeasure (rows : List Row) : Measure ℝ := (rows.map fun row => ENNReal.ofReal row.n • volume.restrict (Set.Ioo row.l row.last)).sum

/-- The hazard's integral. -/
lemma gompHaz_integral (shape rate : ℝ) {l x : ℝ} (hlx : l ≤ x) : gompHaz shape rate x - gompHaz shape rate l = rate * ∫ t in Set.Ioo l x, exp (shape * t) := by
  rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hlx]
  unfold gompHaz
  split_ifs with h0
  · rw [h0]; simp; ring
  · have d : ∀ t ∈ Set.uIcc l x, HasDerivAt (fun t => exp (shape * t) / shape) (exp (shape * t)) t := fun t _ =>
      ((((hasDerivAt_id t).const_mul shape).exp).div_const shape).congr_deriv (by simp only [id]; field_simp)
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]
    field_simp; ring

lemma age_cons (row : Row) (rows : List Row) : ageMeasure (row :: rows) = ENNReal.ofReal row.n • volume.restrict (Set.Ioo row.l row.last) + ageMeasure rows := by
  unfold ageMeasure; rw [List.map_cons, List.sum_cons]

lemma row_le_age {rows : List Row} {row : Row} (h : row ∈ rows) : ENNReal.ofReal row.n • volume.restrict (Set.Ioo row.l row.last) ≤ ageMeasure rows := by
  induction rows with
  | nil => exact absurd h List.not_mem_nil
  | cons r rows ih =>
    rw [age_cons]
    rcases List.mem_cons.mp h with rfl | h
    · exact Measure.le_add_right le_rfl
    · exact (ih h).trans (Measure.le_add_left le_rfl)

/-- All ages of entry and of the end of the units that were under watch at all are between `al` and `M`. -/
def AgesWithin (rows : List Row) (al M : ℝ) : Prop := ∀ row ∈ rows, row.l < row.last → al ≤ row.l ∧ row.last ≤ M

section Rows

variable {rows : List Row}

lemma age_outside {s : Set ℝ} (hs : MeasurableSet s) (h : ∀ row ∈ rows, row.l < row.last → s ∩ Set.Ioo row.l row.last = ∅) : ageMeasure rows s = 0 := by
  induction rows with
  | nil => simp [ageMeasure]
  | cons row l ih =>
    rw [age_cons, add_apply, ih fun r hr => h r (List.mem_cons_of_mem _ hr), add_zero, smul_apply, Measure.restrict_apply hs]
    have : s ∩ Set.Ioo row.l row.last = ∅ := by
      by_cases hlt : row.l < row.last
      · exact h row List.mem_cons_self hlt
      · rw [Set.Ioo_eq_empty hlt, Set.inter_empty]
    rw [this]; simp

instance age_finite : IsFiniteMeasure (ageMeasure rows) := by
  refine ⟨?_⟩
  induction rows with
  | nil => simp [ageMeasure]
  | cons row l ih =>
    rw [age_cons, add_apply, smul_apply, smul_eq_mul]
    refine ENNReal.add_lt_top.mpr ⟨ENNReal.mul_lt_top ENNReal.ofReal_lt_top ?_, ih⟩
    rw [Measure.restrict_apply_univ, Real.volume_Ioo]; exact ENNReal.ofReal_lt_top

lemma age_between {al M : ℝ} (hw : AgesWithin rows al M) : (∀ᵐ x ∂ageMeasure rows, al ≤ x) ∧ ∀ᵐ x ∂ageMeasure rows, x ≤ M := by
  constructor
  · rw [ae_iff]; simp only [not_le]
    refine age_outside measurableSet_Iio fun row hr hlt => Set.eq_empty_of_forall_notMem fun x hx => ?_
    have h1 : x < al := hx.1
    linarith [hx.2.1, (hw row hr hlt).1]
  · rw [ae_iff]; simp only [not_le]
    refine age_outside measurableSet_Ioi fun row hr hlt => Set.eq_empty_of_forall_notMem fun x hx => ?_
    have h1 : M < x := hx.1
    linarith [hx.2.2, (hw row hr hlt).2]

variable (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)

include h

/-- What holds for almost all of the time under watch holds for almost all of a unit's. -/
lemma age_ae {P : ℝ → Prop} (hP : ∀ᵐ x ∂ageMeasure rows, P x) {row : Row} (hr : row ∈ rows) : volume (Set.Ioo row.l row.last ∩ {x | ¬P x}) = 0 := by
  have k1 := ae_iff.mp hP
  have k2 := le_antisymm ((row_le_age hr) {x | ¬P x} |>.trans k1.le) (by simp)
  rw [smul_apply, smul_eq_mul, mul_eq_zero, ENNReal.ofReal_eq_zero] at k2
  have k3 := k2.resolve_left (by linarith [(h row hr).1])
  rw [Set.inter_comm]
  exact le_antisymm ((Measure.le_restrict_apply _ _).trans k3.le) (by simp)

include hf

lemma gompRow_eq {row : Row} (hr : row ∈ rows) (shape : ℝ) {rate : ℝ} (hrate : 0 < rate) :
    gompRow shape rate row = row.failed * (log rate + shape * row.last) - row.n * (rate * ∫ t in Set.Ioo row.l row.last, exp (shape * t)) := by
  obtain ⟨-, -, hlx, -⟩ := Row.ages (h row hr) (hf row hr)
  rw [← gompHaz_integral shape rate hlx]
  obtain ⟨-, x, hx | hx⟩ := hf row hr
  · simp only [gompRow, Row.failed, Row.last, hx, gompDens, gompSurv]
    rw [log_mul (mul_pos hrate (exp_pos _)).ne' (exp_ne_zero _), log_mul hrate.ne' (exp_ne_zero _), log_exp, log_exp, log_exp]; ring
  · simp only [gompRow, Row.failed, Row.last, hx, gompSurv]
    rw [log_exp, log_exp]; ring

variable (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include hd

/-- **The log-likelihood**: the number of failures times the log of the rate, the shape times the sum of the ages at failure, less the rate times the weighted time under watch. -/
lemma gompLik_eq (shape : ℝ) {rate : ℝ} (hrate : 0 < rate) : gompLik rows shape rate =
    failedWeight rows * log rate + failedWeight rows * (shape * meanAge rows) - rate * tiltInt (ageMeasure rows) (fun x => x) 0 shape := by
  have hD := failedWeight_pos h hf hd
  have e1 : failedWeight rows * meanAge rows = (rows.map fun row => row.failed * row.last).sum := by unfold meanAge; field_simp
  have key : ∀ l : List Row, (∀ row ∈ l, row ∈ rows) → Integrable (fun t : ℝ => exp (shape * t)) (ageMeasure l) ∧
      (l.map (gompRow shape rate)).sum = failedWeight l * log rate + shape * (l.map fun row => row.failed * row.last).sum - rate * ∫ t, exp (shape * t) ∂ageMeasure l := by
    intro l
    induction l with
    | nil => intro _; simp [ageMeasure, failedWeight]
    | cons row l ih =>
      intro hl
      obtain ⟨i1, i2⟩ := ih fun r hr => hl r (List.mem_cons_of_mem _ hr)
      have hr := hl row List.mem_cons_self
      have j1 : IntegrableOn (fun t : ℝ => exp (shape * t)) (Set.Ioo row.l row.last) :=
        ((by fun_prop : Continuous fun t : ℝ => exp (shape * t)).integrableOn_Icc (a := row.l) (b := row.last)).mono_set Set.Ioo_subset_Icc_self
      have j1' : Integrable (fun t : ℝ => exp (shape * t)) (ENNReal.ofReal row.n • volume.restrict (Set.Ioo row.l row.last)) := Integrable.smul_measure j1 ENNReal.ofReal_ne_top
      rw [age_cons]
      refine ⟨j1'.add_measure i1, ?_⟩
      rw [integral_add_measure j1' i1, integral_smul_measure, ENNReal.toReal_ofReal (h row hr).1.le, List.map_cons, List.sum_cons, i2, gompRow_eq h hf hr shape hrate]
      unfold failedWeight
      simp only [List.map_cons, List.sum_cons, smul_eq_mul]; ring
  have k := (key rows fun _ h => h).2
  unfold gompLik
  rw [k, ← e1]
  unfold tiltInt; simp only [pow_zero, one_mul]; ring

/-- The time under watch is not all at one age. -/
lemma age_not_const (c : ℝ) : ¬(fun x : ℝ => x) =ᵐ[ageMeasure rows] fun _ => c := by
  obtain ⟨row, hr, -, hs⟩ := one_says h hf hd
  have hlx := (Row.ages (h row hr) (hf row hr)).2.2.2.1.mp hs
  intro he
  have k := age_ae h he hr
  have k2 : volume (Set.Ioo row.l row.last) ≤ 0 := by
    refine (measure_mono (show Set.Ioo row.l row.last ⊆ (Set.Ioo row.l row.last ∩ {x | ¬x = c}) ∪ {c} from fun x hx => ?_)).trans ((measure_union_le _ _).trans (by rw [k]; simp))
    by_cases hc : x = c
    exacts [Or.inr hc, Or.inl ⟨hx, hc⟩]
  rw [Real.volume_Ioo, nonpos_iff_eq_zero, ENNReal.ofReal_eq_zero] at k2
  linarith

/-- The least age of entry and the greatest at the end, of the units that were under watch at all. -/
lemma ages_tight : ∃ al M, AgesWithin rows al M ∧ (∃ row ∈ rows, row.l < row.last ∧ row.l = al) ∧ ∃ row ∈ rows, row.l < row.last ∧ row.last = M := by
  classical
  obtain ⟨row, hr, -, hs⟩ := one_says h hf hd
  have hlx := (Row.ages (h row hr) (hf row hr)).2.2.2.1.mp hs
  have fin : {r | r ∈ rows ∧ r.l < r.last}.Finite := (List.finite_toSet rows).subset fun r hr => hr.1
  have ne : {r | r ∈ rows ∧ r.l < r.last}.Nonempty := ⟨row, hr, hlx⟩
  obtain ⟨r1, h1, k1⟩ := Set.exists_min_image _ (fun r : Row => r.l) fin ne
  obtain ⟨r2, h2, k2⟩ := Set.exists_max_image _ (fun r : Row => r.last) fin ne
  exact ⟨r1.l, r2.last, fun r hr hlt => ⟨k1 r ⟨hr, hlt⟩, k2 r ⟨hr, hlt⟩⟩, ⟨r1, h1.1, h1.2, rfl⟩, r2, h2.1, h2.2, rfl⟩

/-- **The best Gompertz.** -/
theorem gompertz_best_iff (shape rate : ℝ) : IsGompBest rows shape rate ↔
    tiltMean (ageMeasure rows) (fun x => x) shape = meanAge rows ∧ rate = failedWeight rows / tiltInt (ageMeasure rows) (fun x => x) 0 shape := by
  obtain ⟨al, M, hw, -⟩ := ages_tight h hf hd
  obtain ⟨b1, b2⟩ := age_between hw
  rw [← tilted_best_iff aemeasurable_id' b1 b2 (age_not_const h hf hd) (failedWeight_pos h hf hd) shape rate]
  unfold IsGompBest
  refine and_congr_right fun hr => forall_congr' fun s' => forall_congr' fun r' => imp_congr_right fun hr' => ?_
  rw [gompLik_eq h hf hd s' hr', gompLik_eq h hf hd shape hr]

/-- **One best answer at most.** -/
theorem gompertz_one_best {s s' r r' : ℝ} (h1 : IsGompBest rows s r) (h2 : IsGompBest rows s' r') : s = s' ∧ r = r' := by
  obtain ⟨al, M, hw, -⟩ := ages_tight h hf hd
  obtain ⟨b1, b2⟩ := age_between hw
  obtain ⟨e1, e2⟩ := (gompertz_best_iff h hf hd s r).mp h1
  obtain ⟨e3, e4⟩ := (gompertz_best_iff h hf hd s' r').mp h2
  have : s = s' := (tiltMean_strictMono aemeasurable_id' b1 b2 (age_not_const h hf hd)).injective (e1.trans e3.symm)
  exact ⟨this, by rw [e2, e4, this]⟩

/-- **When there is one**: exactly if some failure came before an age that some unit reached under watch. -/
theorem gompertz_best_exists_iff : (∃ shape rate, IsGompBest rows shape rate) ↔ ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∧ ∃ row' ∈ rows, row'.Says ∧ row.last < row'.last := by
  obtain ⟨al, M, hw, ⟨r1, m1, l1, e1⟩, r2, m2, l2, e2⟩ := ages_tight h hf hd
  obtain ⟨b1, b2⟩ := age_between hw
  have hD := failedWeight_pos h hf hd
  have root := bounded_root_iff aemeasurable_id' b1 b2 (age_not_const h hf hd)
    (fun a ha hae => by
      have k := age_ae h hae m1
      have sub : Set.Ioo r1.l (min a r1.last) ⊆ Set.Ioo r1.l r1.last ∩ {x | ¬a ≤ x} := fun x hx => ⟨⟨hx.1, hx.2.trans_le (min_le_right _ _)⟩, not_le.mpr (hx.2.trans_le (min_le_left _ _))⟩
      have := measure_mono_null sub k
      rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at this
      have := lt_min (e1 ▸ ha) l1
      linarith)
    (fun a ha hae => by
      have k := age_ae h hae m2
      have sub : Set.Ioo (max a r2.l) r2.last ⊆ Set.Ioo r2.l r2.last ∩ {x | ¬x ≤ a} := fun x hx => ⟨⟨(le_max_right _ _).trans_lt hx.1, hx.2⟩, not_le.mpr ((le_max_left _ _).trans_lt hx.1)⟩
      have := measure_mono_null sub k
      rw [Real.volume_Ioo, ENNReal.ofReal_eq_zero] at this
      have := max_lt (e2 ▸ ha) l2
      linarith) (meanAge rows)
  have ex : (∃ shape rate, IsGompBest rows shape rate) ↔ ∃ r, tiltMean (ageMeasure rows) (fun x => x) r = meanAge rows := by
    constructor
    · rintro ⟨s, r, hb⟩; exact ⟨s, ((gompertz_best_iff h hf hd s r).mp hb).1⟩
    · rintro ⟨s, hs⟩; exact ⟨s, _, (gompertz_best_iff h hf hd s _).mpr ⟨hs, rfl⟩⟩
  rw [ex, root]
  -- the failures came after the least age under watch, and not after the greatest
  have term : ∀ row ∈ rows, row.failed * al ≤ row.failed * row.last ∧ (0 < row.failed → row.failed * al < row.failed * row.last) ∧ row.failed * row.last ≤ row.failed * M := fun row hr => by
    obtain ⟨-, -, -, hs, f0, f1⟩ := Row.ages (h row hr) (hf row hr)
    rcases f0.eq_or_lt with e | f0
    · rw [← e]; simp
    · obtain ⟨k1, k2⟩ := hw row hr (hs.mp (f1 f0))
      have lt := mul_lt_mul_of_pos_left (k1.trans_lt (hs.mp (f1 f0))) f0
      exact ⟨lt.le, fun _ => lt, mul_le_mul_of_nonneg_left k2 f0.le⟩
  have low : al < meanAge rows := by
    obtain ⟨row, hr, hn, -⟩ := one_says h hf hd
    unfold meanAge; rw [lt_div_iff₀ hD]
    have := List.sum_lt_sum _ _ (fun row hr => (term row hr).1) ⟨row, hr, (term row hr).2.1 hn⟩
    rw [List.sum_map_mul_right] at this; unfold failedWeight; linarith
  constructor
  · rintro ⟨-, hM⟩
    by_contra hcon
    push Not at hcon
    have : ∀ row ∈ rows, row.failed * row.last = row.failed * M := fun row hr => by
      refine le_antisymm (term row hr).2.2 ?_
      obtain ⟨-, x, hx | hx⟩ := hf row hr
      · have := hcon row hr ⟨x, hx⟩ r2 m2 ((Row.ages (h r2 m2) (hf r2 m2)).2.2.2.1.mpr l2)
        rw [e2] at this
        exact mul_le_mul_of_nonneg_left this (Row.ages (h row hr) (hf row hr)).2.2.2.2.1
      · simp [Row.failed, hx]
    unfold meanAge at hM
    rw [List.map_congr_left this, List.sum_map_mul_right] at hM
    change failedWeight rows * M / failedWeight rows < M at hM
    rw [mul_div_cancel_left₀ _ hD.ne'] at hM
    exact lt_irrefl _ hM
  · rintro ⟨row, hr, ⟨x, hx⟩, row', hr', hs', hlt⟩
    refine ⟨low, ?_⟩
    have hlM : row'.last ≤ M := (hw row' hr' ((Row.ages (h row' hr') (hf row' hr')).2.2.2.1.mp hs')).2
    have hn : 0 < row.failed := by simp only [Row.failed, hx]; exact (h row hr).1
    unfold meanAge; rw [div_lt_iff₀ hD]
    have := List.sum_lt_sum _ _ (fun row hr => (term row hr).2.2) ⟨row, hr, mul_lt_mul_of_pos_left (hlt.trans_le hlM) hn⟩
    rw [List.sum_map_mul_right] at this; unfold failedWeight; linarith

/-- **A rising hazard**: the best shape is above 0 exactly if the plain mean age under watch is below the mean age of the failures; and 0, the Exponential, if they are equal. -/
theorem gompertz_rising_iff {shape rate : ℝ} (hbest : IsGompBest rows shape rate) :
    (0 < shape ↔ tiltMean (ageMeasure rows) (fun x => x) 0 < meanAge rows) ∧ (shape = 0 ↔ tiltMean (ageMeasure rows) (fun x => x) 0 = meanAge rows) := by
  obtain ⟨al, M, hw, -⟩ := ages_tight h hf hd
  obtain ⟨b1, b2⟩ := age_between hw
  have k := bounded_root_place aemeasurable_id' b1 b2 (age_not_const h hf hd) ((gompertz_best_iff h hf hd shape rate).mp hbest).1
  exact ⟨k.1, k.2.1⟩

variable {al M : ℝ} (hw : AgesWithin rows al M)

include hw

/-- **How far off**, by one look at any number `b` as the shape, with `q ≤ 1/2`; `R = M - al`. -/
theorem gompertz_look {b : ℝ} (hq : lookSize (fun b => tiltMean (ageMeasure rows) (fun x => x) b - meanAge rows) (tiltVar (ageMeasure rows) fun x => x) (fun _ => M - al) b ≤ 1 / 2) :
    ∃ shape rate, IsGompBest rows shape rate ∧ |shape - b| ≤
      -log (1 - lookSize (fun b => tiltMean (ageMeasure rows) (fun x => x) b - meanAge rows) (tiltVar (ageMeasure rows) fun x => x) (fun _ => M - al) b) / (M - al) := by
  obtain ⟨b1, b2⟩ := age_between hw
  obtain ⟨r, -, h2, h3⟩ := (slowBend_bounded aemeasurable_id' b1 b2 (age_not_const h hf hd) (meanAge rows)).look (mem_univ b) hq
  exact ⟨r, _, (gompertz_best_iff h hf hd r _).mpr ⟨by linarith, rfl⟩, h3⟩

/-- **Newton's steps** from `q ≤ 1/4` go to the best shape. -/
theorem gompertz_steps {b : ℝ} (hq : lookSize (fun b => tiltMean (ageMeasure rows) (fun x => x) b - meanAge rows) (tiltVar (ageMeasure rows) fun x => x) (fun _ => M - al) b ≤ 1 / 4) :
    ∃ shape rate, IsGompBest rows shape rate ∧
      Tendsto (fun i => (fun b => b - (tiltMean (ageMeasure rows) (fun x => x) b - meanAge rows) / tiltVar (ageMeasure rows) (fun x => x) b)^[i] b) atTop (𝓝 shape) := by
  obtain ⟨b1, b2⟩ := age_between hw
  have sb := slowBend_bounded aemeasurable_id' b1 b2 (age_not_const h hf hd) (meanAge rows)
  have inj := (tiltMean_strictMono aemeasurable_id' b1 b2 (age_not_const h hf hd)).injective
  obtain ⟨r, -, h2, h3, -⟩ := sb.steps (mem_univ b) hq ⟨M - al, sb.kpos 0 (mem_univ 0), fun _ _ => le_rfl⟩ fun r _ r' _ e e' => inj (by linarith)
  exact ⟨r, _, (gompertz_best_iff h hf hd r _).mpr ⟨by linarith, rfl⟩, h3⟩

end Rows

end Surpyval

#print axioms Surpyval.gompertz_best_iff
#print axioms Surpyval.gompertz_one_best
#print axioms Surpyval.gompertz_best_exists_iff
#print axioms Surpyval.gompertz_rising_iff
#print axioms Surpyval.gompertz_look
#print axioms Surpyval.gompertz_steps
