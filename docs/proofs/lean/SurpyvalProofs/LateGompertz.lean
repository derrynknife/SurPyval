import SurpyvalProofs.GompertzRows
import SurpyvalProofs.LateUnitsEnds

/-!
# The solved Gompertz: one peak, how it is found, and the likelihood that is lost

For the rows of `GompertzRows.lean`: failures at known ages and units still running, each under watch from an age of its own, `docs/proofs/weibull_direct_late.rst` after Theorem 6. The shape can be any number.

* `gompertz_top_is_best`: a peak is the best answer, and every other Gompertz is lower. So there is one peak at most.
* `gompertz_none_rising`: if only a rising hazard is allowed there can be no best one.
* `gompertz_lost`: one look at a shape says what any Gompertz can have more than that of this shape with its best rate.
* `gompertz_last_steps`, `gompertz_search`: Newton's and Halley's last steps, and the search between two ends.
* `gompertz_first_rising`, `gompertz_first_falling`: two ends to begin with. If the plain mean age under watch is before the mean age of the failures, the best shape is at least `4 |F 0| / R ^ 2`, and at most any `c` that meets Lemma 2's condition; if it is after it, the same holds of the shape with the other sign, for the ages turned round.
* `gompertz_doubling`: doubling the first of the two passes the best shape too.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.LateGompertz

open LateMeasure LateUnits

/-- The row as a unit on the line of ages. -/
def asUnit (row : Row) : Watchee := ⟨row.last, false, some row.l, row.n⟩

/-- The same with the ages turned round. -/
def turned (row : Row) : Watchee := ⟨-row.l, false, some (-row.last), row.n⟩

variable {rows : List Row}

lemma units_measure (rows : List Row) : watch (rows.map asUnit) = ageMeasure rows := by
  unfold watch ageMeasure; rw [List.map_map]; rfl

variable (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

include h hf hd

/-- The time under watch of the ages between `al` and `M`. -/
theorem gompertz_inside {al M : ℝ} (hw : AgesWithin rows al M) : Inside (ageMeasure rows) al M where
  fin := inferInstance
  low := (age_between hw).1
  high := (age_between hw).2
  var := age_not_const h hf hd

lemma gompertz_watched : Watched (ageMeasure rows) Set.univ := by
  obtain ⟨al, M, hw, -⟩ := ages_tight h hf hd
  exact (gompertz_inside h hf hd hw).watched

/-- The log-likelihood in the terms of `LateMeasure.lean`. -/
theorem gompertz_is_score (shape : ℝ) {rate : ℝ} (hr : 0 < rate) : gompLik rows shape rate = score (ageMeasure rows) (failedWeight rows) (meanAge rows) shape rate := by
  rw [gompLik_eq h hf hd shape hr]; unfold score whole; ring

/-- A top: no Gompertz near it is higher. -/
def IsGompTop (rows : List Row) (shape rate : ℝ) : Prop := 0 < rate ∧ ∀ᶠ p : ℝ × ℝ in 𝓝 (shape, rate), gompLik rows p.1 p.2 ≤ gompLik rows shape rate

/-- **One peak**: a top is the best answer, and every other Gompertz is lower. -/
theorem gompertz_top_is_best {shape rate : ℝ} (top : IsGompTop rows shape rate) {shape' rate' : ℝ} (hr' : 0 < rate') (hne : (shape', rate') ≠ (shape, rate)) :
    gompLik rows shape' rate' < gompLik rows shape rate := by
  obtain ⟨r0, top⟩ := top
  have H := gompertz_watched h hf hd
  have hD := failedWeight_pos h hf hd
  obtain ⟨-, k1, k2⟩ := (score_top_iff H hD (meanAge rows) shape rate).mp ⟨mem_univ _, r0, by
    filter_upwards [top, continuousAt_snd.eventually (lt_mem_nhds r0)] with p h1 h2
    rwa [gompertz_is_score h hf hd _ h2, gompertz_is_score h hf hd _ r0] at h1⟩
  rw [gompertz_is_score h hf hd _ hr', gompertz_is_score h hf hd _ r0, k2]
  exact score_best_strict H hD _ (mem_univ _) k1 (mem_univ _) hr' fun e => hne (by rw [e.1, e.2, ← k2])

/-- **If only a rising hazard is allowed** there is no best Gompertz where the plain mean age under watch is not before the failures' mean age. -/
theorem gompertz_none_rising (hfall : 0 ≤ off (ageMeasure rows) (meanAge rows) 0) :
    ¬∃ shape rate, 0 < shape ∧ 0 < rate ∧ ∀ shape' rate', 0 < shape' → 0 < rate' → gompLik rows shape' rate' ≤ gompLik rows shape rate := by
  rintro ⟨shape, rate, hs, hr, hbest⟩
  obtain ⟨al, M, hw, -⟩ := ages_tight h hf hd
  have I := gompertz_inside h hf hd hw
  obtain ⟨-, h0, -⟩ := (score_best_iff I.watched_pos (failedWeight_pos h hf hd) (meanAge rows) shape rate).mp ⟨hs, hr, fun s' hs' r' hr' => by
    have := hbest s' r' hs' hr'
    rwa [gompertz_is_score h hf hd _ hr', gompertz_is_score h hf hd _ hr] at this⟩
  have k : off (ageMeasure rows) (meanAge rows) 0 < off (ageMeasure rows) (meanAge rows) shape := I.mono (meanAge rows) hs
  linarith

variable {al M : ℝ} (hw : AgesWithin rows al M)

include hw

/-- **The likelihood that is lost**, by one look at the shape `b` with `q ≤ 1/2`. -/
theorem gompertz_lost {b : ℝ} (hq : qInside (ageMeasure rows) al M (meanAge rows) b ≤ 1 / 2) {shape' rate' : ℝ} (hr' : 0 < rate') :
    gompLik rows shape' rate' ≤ gompLik rows b (failedWeight rows / whole (ageMeasure rows) b) +
      failedWeight rows * |off (ageMeasure rows) (meanAge rows) b| * (-log (1 - qInside (ageMeasure rows) al M (meanAge rows) b) / (M - al)) := by
  have hD := failedWeight_pos h hf hd
  have I := gompertz_inside h hf hd hw
  obtain ⟨c, -, -, k⟩ := look_within I (meanAge rows) hD hq
  rw [gompertz_is_score h hf hd _ hr', gompertz_is_score h hf hd _ (div_pos hD (whole_pos I.watched (mem_univ b)))]
  exact k _ _ hr'

/-- **The last steps**, Newton's or Halley's in the shape itself, go to the best shape. -/
theorem gompertz_last_steps {T : ℕ → ℝ} (hq : qInside (ageMeasure rows) al M (meanAge rows) (T 0) ≤ 1 / 4)
    (hT : ∀ i, T (i + 1) = newtonAt (ageMeasure rows) (meanAge rows) (T i) ∨ T (i + 1) = stepAt (ageMeasure rows) (meanAge rows) (T i)) :
    ∃ shape rate, IsGompBest rows shape rate ∧ Tendsto T atTop (𝓝 shape) ∧ ∀ n, qInside (ageMeasure rows) al M (meanAge rows) (T (12 + n)) ≤ 0.6 ^ n / 8 ∧
      |shape - T n| ≤ -log (1 - qInside (ageMeasure rows) al M (meanAge rows) (T n)) / (M - al) := by
  obtain ⟨r, h0, lim, k⟩ := steps_within (gompertz_inside h hf hd hw) (meanAge rows) hq hT
  exact ⟨r, _, (gompertz_best_iff h hf hd r _).mpr ⟨sub_eq_zero.mp h0, rfl⟩, lim, fun n => ⟨(k n).2.1, (k n).2.2⟩⟩

/-- **The search**: with the best shape between `l` and `c` the look after `2 m + 1 + J` others has `q ≤ 1/4`, whatever places were proposed. -/
theorem gompertz_search {shape rate : ℝ} (hbest : IsGompBest rows shape rate) {l c x0 : ℝ} (hl : l ≤ shape) (hc : shape ≤ c) (hx0 : x0 ∈ Set.Icc l c) (s : ℝ → ℝ) (J : ℕ)
    (P : ℕ → ℝ) (m : ℕ) (hm : 4.5 * (M - al) * (c - l) ≤ 2 ^ m) :
    qInside (ageMeasure rows) al M (meanAge rows) (hunt (off (ageMeasure rows) (meanAge rows)) s J P l c x0 (2 * m + 1 + J)).x ≤ 1 / 4 :=
  search_within (gompertz_inside h hf hd hw) (meanAge rows) (sub_eq_zero.mpr ((gompertz_best_iff h hf hd shape rate).mp hbest).1) hl hc hx0 s J P m hm

omit hw hd in
lemma units_legal : (∀ u ∈ rows.map asUnit, u.Legal) ∧ ∀ u ∈ rows.map turned, u.Legal := by
  constructor <;> intro u hu <;> obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hu <;> obtain ⟨hn, -, hlx, -⟩ := Row.ages (h row hr) (hf row hr) <;> refine ⟨hn, fun a ha => ?_⟩
  · rw [← Option.some.inj ha]; exact hlx
  · rw [← Option.some.inj ha]; exact neg_le_neg hlx

omit hw hd in
/-- The ages turned round. -/
lemma turned_off (g b : ℝ) : off (watch (rows.map turned)) (-g) b = -off (ageMeasure rows) g (-b) := by
  have key : ∀ (k : ℕ) (l : List Row), (∀ row ∈ l, row ∈ rows) → Integrable (fun x : ℝ => x ^ k * exp (b * x)) (watch (l.map turned)) ∧
      Integrable (fun x : ℝ => (-x) ^ k * exp (-b * x)) (ageMeasure l) ∧ ∫ x, x ^ k * exp (b * x) ∂watch (l.map turned) = ∫ x, (-x) ^ k * exp (-b * x) ∂ageMeasure l := by
    intro k l
    induction l with
    | nil => intro _; simp [watch, ageMeasure]
    | cons row l ih =>
      intro hl
      obtain ⟨i1, i2, i3⟩ := ih fun r hr => hl r (List.mem_cons_of_mem _ hr)
      have hr := hl row List.mem_cons_self
      obtain ⟨hn, -, hlx, -⟩ := Row.ages (h row hr) (hf row hr)
      have j1 : IntegrableOn (fun x : ℝ => x ^ k * exp (b * x)) (Set.Ioo (-row.last) (-row.l)) :=
        ((by fun_prop : Continuous fun x : ℝ => x ^ k * exp (b * x)).integrableOn_Icc).mono_set Set.Ioo_subset_Icc_self
      have j2 : IntegrableOn (fun x : ℝ => (-x) ^ k * exp (-b * x)) (Set.Ioo row.l row.last) :=
        ((by fun_prop : Continuous fun x : ℝ => (-x) ^ k * exp (-b * x)).integrableOn_Icc).mono_set Set.Ioo_subset_Icc_self
      have j3 : ∫ x in Set.Ioo (-row.last) (-row.l), x ^ k * exp (b * x) = ∫ x in Set.Ioo row.l row.last, (-x) ^ k * exp (-b * x) := by
        rw [← integral_Ioc_eq_integral_Ioo, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le (neg_le_neg hlx), ← intervalIntegral.integral_of_le hlx,
          ← intervalIntegral.integral_comp_neg]
        refine intervalIntegral.integral_congr fun x _ => ?_
        simp only [mul_neg, neg_mul]
      have j1' : Integrable (fun x : ℝ => x ^ k * exp (b * x)) (ENNReal.ofReal row.n • volume.restrict (Set.Ioo (-row.last) (-row.l))) := Integrable.smul_measure j1 ENNReal.ofReal_ne_top
      have j2' : Integrable (fun x : ℝ => (-x) ^ k * exp (-b * x)) (ENNReal.ofReal row.n • volume.restrict (Set.Ioo row.l row.last)) := Integrable.smul_measure j2 ENNReal.ofReal_ne_top
      rw [List.map_cons, LateUnits.watch_cons, age_cons, show (turned row).stretch = Set.Ioo (-row.last) (-row.l) from rfl, show (turned row).n = row.n from rfl]
      refine ⟨j1'.add_measure i1, j2'.add_measure i2, ?_⟩
      rw [integral_add_measure j1' i1, integral_add_measure j2' i2, i3]
      congr 1
      rw [integral_smul_measure, integral_smul_measure, j3]
  have k0 := (key 0 rows fun _ h => h).2.2
  have k1 := (key 1 rows fun _ h => h).2.2
  have k1' : ∫ x, (-x) ^ 1 * exp (-b * x) ∂ageMeasure rows = -∫ x, x ^ 1 * exp (-b * x) ∂ageMeasure rows := by
    rw [← integral_neg]; refine integral_congr_ae (Eventually.of_forall fun x => ?_); simp only [pow_one]; ring
  have k0' : ∫ x, (-x) ^ 0 * exp (-b * x) ∂ageMeasure rows = ∫ x, x ^ 0 * exp (-b * x) ∂ageMeasure rows := by simp only [pow_zero]
  unfold off tiltMean tiltInt
  rw [k0, k1, k1', k0', neg_div]; ring

/-- **Two ends, a rising hazard.** If the plain mean age under watch is before the failures' mean age, the best shape is at least `4 |F 0| / R ^ 2`, and at most any `c` with
`N / n ≤ (c M' - 1) e ^ (c M') - (c a - 1) e ^ (c a)`: `n` of the `N` units were watched up to the age `L`, `M' = L - g`, and none of these entered later than `g + a`. -/
theorem gompertz_first_rising {shape rate : ℝ} (hbest : IsGompBest rows shape rate) (hrise : off (ageMeasure rows) (meanAge rows) 0 < 0) :
    4 * |off (ageMeasure rows) (meanAge rows) 0| / (M - al) ^ 2 ≤ shape ∧ ∀ L a c, 0 ≤ a → (∀ row ∈ rows, row.last = L → row.l < row.last → row.l - meanAge rows ≤ a) → 0 < c →
      seenAll (rows.map asUnit) ≤ seenAt (rows.map asUnit) L * (psiOf (c * (L - meanAge rows)) - psiOf (c * a)) → shape ≤ c := by
  have I := gompertz_inside h hf hd hw
  have h0 : off (ageMeasure rows) (meanAge rows) shape = 0 := sub_eq_zero.mpr ((gompertz_best_iff h hf hd shape rate).mp hbest).1
  obtain ⟨k1, k2⟩ := root_within_pos I _ h0
  refine ⟨by rwa [abs_of_pos (k1.mpr hrise)] at k2, fun L a c ha haL hc h4 => ?_⟩
  have W : Watched (watch (rows.map asUnit)) (Set.Ioi 0) := by rw [units_measure rows]; exact I.watched_pos
  have haL' : ∀ u ∈ rows.map asUnit, u.t = L → ∀ e, u.a = some e → e < u.t → e - meanAge rows ≤ a := by
    intro u hu
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hu
    intro e1 e e2 e3
    have e2 : row.l = e := Option.some.inj e2
    subst e2; exact haL row hr e1 e3
  have up := upper_end (units_legal h hf).1 W (meanAge rows) ha haL' hc h4
  rw [units_measure rows] at up
  refine (I.mono (meanAge rows)).le_iff_le.mp ?_
  rw [h0]; exact up

/-- **Two ends, a falling hazard**: the same for the shape with the other sign, the ages turned round. `n` units were watched from the age `L` on, `M' = g - L`, and the watch of none of these ended before `g - a`. -/
theorem gompertz_first_falling {shape rate : ℝ} (hbest : IsGompBest rows shape rate) (hfall : 0 < off (ageMeasure rows) (meanAge rows) 0) :
    4 * |off (ageMeasure rows) (meanAge rows) 0| / (M - al) ^ 2 ≤ -shape ∧ ∀ L a c, 0 ≤ a → (∀ row ∈ rows, row.l = L → row.l < row.last → meanAge rows - row.last ≤ a) → 0 < c →
      seenAll (rows.map turned) ≤ seenAt (rows.map turned) (-L) * (psiOf (c * (meanAge rows - L)) - psiOf (c * a)) → -c ≤ shape := by
  have I := gompertz_inside h hf hd hw
  have h0 : off (ageMeasure rows) (meanAge rows) shape = 0 := sub_eq_zero.mpr ((gompertz_best_iff h hf hd shape rate).mp hbest).1
  obtain ⟨-, k2⟩ := root_within_pos I _ h0
  have mono := I.mono (meanAge rows)
  have neg : shape < 0 := mono.lt_iff_lt.mp (h0.trans_lt hfall)
  refine ⟨by rwa [abs_of_neg neg] at k2, fun L a c ha haL hc h4 => ?_⟩
  have seen : ∃ u ∈ rows.map turned, u.Seen := by
    obtain ⟨row, hr, -, hs⟩ := one_says h hf hd
    have hlx := (Row.ages (h row hr) (hf row hr)).2.2.2.1.mp hs
    exact ⟨turned row, List.mem_map_of_mem hr, fun a ha => by rw [← Option.some.inj ha]; exact neg_lt_neg hlx⟩
  have W : Watched (watch (rows.map turned)) (Set.Ioi 0) := by
    obtain ⟨al', M', -, hw'⟩ := between_exists (rows.map turned)
    exact (units_inside hw' (units_legal h hf).2 (fun u hu => by obtain ⟨row, -, rfl⟩ := List.mem_map.mp hu; simp [turned]) seen).watched_pos
  have haL' : ∀ u ∈ rows.map turned, u.t = -L → ∀ e, u.a = some e → e < u.t → e - -meanAge rows ≤ a := by
    intro u hu
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hu
    intro e1 e e2 e3
    have e2 : -row.last = e := Option.some.inj e2
    have e1 : -row.l = -L := e1
    subst e2
    have e3 : -row.last < -row.l := e3
    have := haL row hr (neg_inj.mp e1) (neg_lt_neg_iff.mp e3)
    linarith
  rw [show meanAge rows - L = -L - -meanAge rows by ring] at h4
  have := upper_end (units_legal h hf).2 W (-meanAge rows) ha haL' hc h4
  rw [turned_off h hf] at this
  refine mono.le_iff_le.mp ?_
  rw [h0]; linarith

/-- **Doubling** the first end, on the side of the best shape, passes it: that is seen by the sign of `F`. -/
theorem gompertz_doubling {shape rate : ℝ} (hbest : IsGompBest rows shape rate) (hrise : off (ageMeasure rows) (meanAge rows) 0 < 0) :
    ∃ j : ℕ, 0 ≤ off (ageMeasure rows) (meanAge rows) (2 ^ j * (4 * |off (ageMeasure rows) (meanAge rows) 0| / (M - al) ^ 2)) := by
  have I := gompertz_inside h hf hd hw
  have h0 : off (ageMeasure rows) (meanAge rows) shape = 0 := sub_eq_zero.mpr ((gompertz_best_iff h hf hd shape rate).mp hbest).1
  have hR : 0 < M - al := (I.bend (meanAge rows)).kpos 0 (mem_univ 0)
  set e := 4 * |off (ageMeasure rows) (meanAge rows) 0| / (M - al) ^ 2
  have e0 : 0 < e := by have := abs_pos_of_neg hrise; positivity
  obtain ⟨j, hj⟩ := pow_unbounded_of_one_lt (shape / e) (show (1:ℝ) < 2 by norm_num)
  refine ⟨j, ?_⟩
  rw [← h0]
  exact (I.mono (meanAge rows)).monotone (by rw [div_lt_iff₀ e0] at hj; exact hj.le)

end Surpyval.LateGompertz

#print axioms Surpyval.LateGompertz.gompertz_top_is_best
#print axioms Surpyval.LateGompertz.gompertz_none_rising
#print axioms Surpyval.LateGompertz.gompertz_lost
#print axioms Surpyval.LateGompertz.gompertz_last_steps
#print axioms Surpyval.LateGompertz.gompertz_search
#print axioms Surpyval.LateGompertz.gompertz_first_rising
#print axioms Surpyval.LateGompertz.gompertz_first_falling
#print axioms Surpyval.LateGompertz.gompertz_doubling
