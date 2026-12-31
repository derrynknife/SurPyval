import SurpyvalProofs.OffsetCharts
import SurpyvalProofs.OffsetBest
import SurpyvalProofs.OffsetAnyShape
import SurpyvalProofs.OffsetChartRows
import SurpyvalProofs.OffsetCellBound
import SurpyvalProofs.FirstPageCeiling

/-!
# Offsets: late entry, and how high the two limits are

Smaller parts of the count of the peaks of a Weibull with an offset (`docs/proofs/offsets_mixtures.rst`), for data in windows without an end. `x1` is the first failure.

**Late entry: the cells on which no peak has a shape of 1 or more** (the second half of Theorem 8a, the text below it, and Theorem 11b (a)). The data are failures at known ages
and units still running, some of which may have entered late. `G`, `offsetGap` of `OffsetLateEntry.lean`, is the mean log age of the failures less the mean of the log over all
the time watched, ages from the offset. Where it is below 0 no peak has a shape of 1 or more.

* It is worked out as a sum over the ages. In the near chart that number is `G` (`offsetGap_near`), in the far one `G` is `s` times it (`offsetGap_far`).
* Over a cell each `Psi` moves one way, so that its values at the two ends bound it, but for two exceptions: `w (log w - 1)` is least at `w = 1` (`nearArea_cell`), and in the far
  chart an age that the offset passes on the cell has its highest `Psi`, the square of its time, at the passing (`farArea_cell`).
* So, from the numbers at the ends: `G` is below 0 all over the cell (`far_low`, `near_low`) or above 0 (`far_high`, `near_high`), and where it is below no peak has a shape of 1
  or more (`far_cell_no_peak`, `near_cell_no_peak`).

**The count with such cells among the others.** `runs_counted_some` counts the local maxima of a function that have some property, where on some cells it is known that none has
it, and of these nothing else is asked. `late_peaks_counted` is the count: the peaks with a shape of 1 or more are as many as the cells on which the profile rises and then falls
and whose peak has `G` above 0. On which side it is `peak_has` tells from a part of the cell.

**The Gumbels, where `G` is below 0 at `s = 0`** (the last sentence of Theorem 11a). If all units entered late no Gumbel is above the best Exponential with an offset
(`gumbels_below_exponentials`), and so the guarantee of Theorem 11a needs the peaks and that Exponential only (`offset_guarantee_late`).

**How high the Exponentials can be, where units were found failed by an age or between two.** The units were watched from the start. The log-likelihood is below its planes in the
rate and the rate times the offset (`exponential_planes`), so it is concave in them (`exponentials_concave`, Theorem 2 (c)). From a fitted one, no other is higher than it by more
than a small number: where its offset is the age of a unit, the start of a range or the first failure, by Theorem 2a (`exponential_kink`); where it is before, by the general
bound for a concave function (`exponential_inside`); and where the ranges start at the first failure or later, by the same bound in the rate alone (`exponential_from_first`, with
`exponential_first_offset`, a part of Theorem 2 (b)).

**How high the Gumbels can be** (`gumbels_below`): as high as any top of the likelihood at `s = 0` of the far chart, with late entry too (`gumbel_top`); so by `f ^ 2 / (2 m)` at most
above the point that a search found there (`gumbel_height`).
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval

/-! ## `Psi`, and how it moves over a cell -/

/-- `Psi` of the far chart: `y` summed up over the time from the first known failure to the age, or to the offset where that is later. -/
noncomputable def farArea (s d : ℝ) : ℝ :=
  if 0 < 1 + s * d then (if s = 0 then d ^ 2 / 2 else ((1 + s * d) * log (1 + s * d) - s * d) / s ^ 2) else 1 / s ^ 2

/-- The time from the first known failure to the age, or to the offset where that is later. -/
noncomputable def farTime (s d : ℝ) : ℝ := if 0 < 1 + s * d then d else -(1 / s)

/-- `Psi` of the near chart, for the time `w` from the offset: `0` at the offset itself. -/
noncomputable def nearArea (w : ℝ) : ℝ := w * (log w - 1)

/-- Where the offset has passed one age at the end `t` of a stretch, it is before it at the start. -/
lemma ahead_before {s t d : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) (h : 0 < 1 + t * d) : 0 < 1 + s * d := by
  rcases le_or_gt 0 d with c | c
  · have := mul_nonneg hs c; linarith
  · nlinarith

/-- `y` of the far chart falls as the offset comes in. -/
lemma farAge_falls {s t d : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) (h : 0 < 1 + t * d) : farAge t d ≤ farAge s d := by
  rcases hst.eq_or_lt with rfl | hst
  · exact le_rfl
  have ht : 0 < t := hs.trans_lt hst
  have h0 := ahead_before hs hst.le h
  unfold farAge
  rw [ite_eq_right ht.ne']
  split_ifs with h1
  · rw [div_le_iff₀ ht]
    have := log_le_sub_one_of_pos h
    linarith
  · have hs : 0 < s := lt_of_le_of_ne hs (Ne.symm h1)
    have hq : s / t ≤ 1 := (div_le_one ht).mpr hst.le
    have k := strictConcaveOn_log_Ioi.concaveOn.2 (mem_Ioi.mpr one_pos) (mem_Ioi.mpr h) (sub_nonneg.mpr hq) (by positivity : 0 ≤ s / t) (by ring)
    simp only [smul_eq_mul, log_one, mul_zero, zero_add] at k
    rw [show (1 - s / t) * 1 + s / t * (1 + t * d) = 1 + s * d by field_simp; ring] at k
    rw [div_le_div_iff₀ ht hs]
    have := mul_le_mul_of_nonneg_left k ht.le
    rw [show t * (s / t * log (1 + t * d)) = log (1 + t * d) * s by field_simp] at this
    linarith

/-- The formula for `Psi` also where the offset is just at the age. -/
noncomputable def farAreaAt (s d : ℝ) : ℝ := if s = 0 then d ^ 2 / 2 else ((1 + s * d) * log (1 + s * d) - s * d) / s ^ 2

lemma farAreaAt_cont (s : ℝ) : Continuous (farAreaAt s) := by
  unfold farAreaAt
  split_ifs with h
  · fun_prop
  · exact ((Real.continuous_mul_log.comp (by fun_prop : Continuous fun d : ℝ => 1 + s * d)).sub (by fun_prop)).div_const _

lemma farAreaAt_deriv {s d : ℝ} (h : 0 < 1 + s * d) : HasDerivAt (farAreaAt s) (farAge s d) d := by
  unfold farAreaAt farAge
  split_ifs with h0
  · refine (((hasDerivAt_id d).pow 2).div_const 2).congr_deriv ?_
    simp
  · have d1 : HasDerivAt (fun d : ℝ => 1 + s * d) s d := by simpa using ((hasDerivAt_id d).const_mul s).const_add 1
    have d2 := (d1.mul (d1.log h.ne')).sub (((hasDerivAt_id d).const_mul s))
    refine (d2.div_const (s ^ 2)).congr_deriv ?_
    field_simp
    simp

lemma farArea_ahead {s d : ℝ} (h : 0 ≤ 1 + s * d) : farArea s d = farAreaAt s d := by
  unfold farArea farAreaAt
  rcases h.eq_or_lt with h | h
  · have h0 : s ≠ 0 := by rintro rfl; norm_num at h
    rw [ite_eq_right h.not_lt, ite_eq_right h0, ← h, zero_mul, show s * d = -1 by linarith]
    ring
  · rw [ite_eq_left h]

/-- `Psi` of an age after the first known failure falls as the offset comes in. -/
lemma farArea_falls {s t d : ℝ} (hd : 0 ≤ d) (hs : 0 ≤ s) (hst : s ≤ t) : farArea t d ≤ farArea s d := by
  have ht : 0 ≤ t := hs.trans hst
  rw [farArea_ahead (by positivity), farArea_ahead (by positivity)]
  have mono : MonotoneOn (farAreaAt s - farAreaAt t) (Icc 0 d) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc 0 d) ((farAreaAt_cont s).sub (farAreaAt_cont t)).continuousOn ?_ ?_ <;>
      rw [interior_Icc] <;> intro x hx <;> have hx0 : 0 < x := hx.1
    · exact ((farAreaAt_deriv (by positivity)).sub (farAreaAt_deriv (by positivity))).differentiableAt.differentiableWithinAt
    · rw [((farAreaAt_deriv (s := s) (d := x) (by positivity)).sub (farAreaAt_deriv (s := t) (d := x) (by positivity))).deriv]
      linarith [farAge_falls (d := x) hs hst (by positivity)]
  have := mono ⟨le_rfl, hd⟩ ⟨hd, le_rfl⟩ hd
  have z : ∀ s, farAreaAt s 0 = 0 := fun s => by unfold farAreaAt; split_ifs <;> simp
  simp only [Pi.sub_apply, z] at this
  linarith

/-- That of an age before it rises until the offset is at the age. -/
lemma farArea_rises {s t d : ℝ} (hd : d ≤ 0) (hs : 0 ≤ s) (hst : s ≤ t) (h : 0 ≤ 1 + t * d) : farArea s d ≤ farArea t d := by
  have h0 : 0 ≤ 1 + s * d := by nlinarith
  rw [farArea_ahead h, farArea_ahead h0]
  have pos : ∀ x ∈ Ioo d 0, 0 < 1 + t * x := fun x hx => by
    rcases hs.trans hst |>.eq_or_lt with e | e
    · rw [← e]; norm_num
    · nlinarith [hx.1]
  have mono : MonotoneOn (farAreaAt s - farAreaAt t) (Icc d 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Icc d 0) ((farAreaAt_cont s).sub (farAreaAt_cont t)).continuousOn ?_ ?_ <;>
      rw [interior_Icc] <;> intro x hx <;> have h1 := pos x hx <;> have h2 := ahead_before hs hst h1
    · exact ((farAreaAt_deriv h2).sub (farAreaAt_deriv h1)).differentiableAt.differentiableWithinAt
    · rw [((farAreaAt_deriv h2).sub (farAreaAt_deriv h1)).deriv]
      linarith [farAge_falls hs hst h1]
  have := mono ⟨le_rfl, hd⟩ ⟨hd, le_rfl⟩ hd
  have z : ∀ s, farAreaAt s 0 = 0 := fun s => by unfold farAreaAt; split_ifs <;> simp
  simp only [Pi.sub_apply, z] at this
  linarith

/-- Once the offset is past the age it falls again. -/
lemma farArea_passed {s t d : ℝ} (hs : 0 < s) (hst : s ≤ t) (h : 1 + s * d ≤ 0) : farArea t d ≤ farArea s d := by
  have h1 : 1 + t * d ≤ 0 := by nlinarith
  unfold farArea
  rw [ite_eq_right h.not_gt, ite_eq_right h1.not_gt]
  gcongr

/-- So the highest that it is at all is the square of the time from the age to the first known failure, where the offset is at the age. -/
lemma farArea_top {s d : ℝ} (hd : d < 0) (hs : 0 ≤ s) : farArea s d ≤ d ^ 2 := by
  have e : 1 + -(1 / d) * d = 0 := by have := hd.ne; field_simp; ring
  have ht : 0 < -(1 / d) := by have := one_div_neg.mpr hd; linarith
  have v : farArea (-(1 / d)) d = d ^ 2 := by
    unfold farArea; rw [ite_eq_right (by rw [e]; exact lt_irrefl _)]; field_simp
  rcases le_total s (-(1 / d)) with c | c
  · exact (farArea_rises hd.le hs c e.ge).trans v.le
  · exact (farArea_passed ht c e.le).trans v.le

/-- The least that `Psi` of an age is on the cell from `u` to `v`: the lower of its values at the two ends. -/
noncomputable def farAreaLow (u v d : ℝ) : ℝ := min (farArea u d) (farArea v d)

/-- The most that it is: the higher of the two, or the square of the age's time where the offset passes it on the cell. -/
noncomputable def farAreaHigh (u v d : ℝ) : ℝ := if 0 < 1 + u * d ∧ 1 + v * d ≤ 0 then d ^ 2 else max (farArea u d) (farArea v d)

/-- **How `Psi` of the far chart moves over a cell.** -/
lemma farArea_cell {u v s d : ℝ} (hu : 0 ≤ u) (hs : s ∈ Icc u v) : farArea s d ∈ Icc (farAreaLow u v d) (farAreaHigh u v d) := by
  have hs0 : 0 ≤ s := hu.trans hs.1
  unfold farAreaLow farAreaHigh
  rcases le_or_gt 0 d with hd | hd
  · have h1 := farArea_falls hd hu hs.1
    have h2 := farArea_falls hd hs0 hs.2
    have hv : 0 < 1 + v * d := by have := hs0.trans hs.2; positivity
    rw [ite_eq_right fun h => absurd h.2 hv.not_ge]
    exact ⟨(min_le_right _ _).trans h2, h1.trans (le_max_left _ _)⟩
  · refine ⟨?_, ?_⟩
    · rcases le_or_gt 0 (1 + s * d) with c | c
      · exact (min_le_left _ _).trans (farArea_rises hd.le hu hs.1 c)
      · have hsp : 0 < s := lt_of_le_of_ne hs0 (by rintro rfl; norm_num at c)
        exact (min_le_right _ _).trans (farArea_passed hsp hs.2 c.le)
    · split_ifs with h
      · exact farArea_top hd hs0
      · rcases not_and_or.mp h with h | h
        · have h := not_lt.mp h
          have hup : 0 < u := lt_of_le_of_ne hu (by rintro rfl; norm_num at h)
          exact (farArea_passed hup hs.1 h).trans (le_max_left _ _)
        · have h := not_le.mp h
          exact (farArea_rises hd.le hs0 hs.2 h.le).trans (le_max_right _ _)

/-- The time to the age rises, once the offset is past it. -/
lemma farTime_rises {s t d : ℝ} (hs : 0 ≤ s) (hst : s ≤ t) : farTime s d ≤ farTime t d := by
  unfold farTime
  split_ifs with h1 h2 h2
  · exact le_rfl
  · have ht : 0 < t := lt_of_le_of_ne (hs.trans hst) (by rintro rfl; norm_num at h2)
    have : d ≤ -1 / t := by rw [le_div_iff₀ ht]; linarith
    rw [← neg_div]; exact this
  · exact absurd (ahead_before hs hst h2) h1
  · have hs : 0 < s := lt_of_le_of_ne hs (by rintro rfl; norm_num at h1)
    exact neg_le_neg (one_div_le_one_div_of_le hs hst)

/-- `Psi` of the near chart falls up to `w = 1` and rises from there, and is `-1` there. -/
lemma nearArea_moves : AntitoneOn nearArea (Icc 0 1) ∧ MonotoneOn nearArea (Ici 1) ∧ nearArea 1 = -1 := by
  have c : Continuous nearArea := by
    have : nearArea = fun w : ℝ => w * log w - w := funext fun w => by unfold nearArea; ring
    rw [this]; exact Real.continuous_mul_log.sub continuous_id
  have d : ∀ w : ℝ, w ≠ 0 → HasDerivAt nearArea (log w) w := fun w hw => by
    refine ((hasDerivAt_id w).mul ((hasDerivAt_log hw).sub_const 1)).congr_deriv ?_
    simp only [id]; field_simp; ring
  refine ⟨?_, ?_, by simp [nearArea]⟩
  · refine antitoneOn_of_deriv_nonpos (convex_Icc 0 1) c.continuousOn ?_ ?_ <;> rw [interior_Icc] <;> intro x hx
    · exact (d x hx.1.ne').differentiableAt.differentiableWithinAt
    · rw [(d x hx.1.ne').deriv]; exact log_nonpos hx.1.le hx.2.le
  · refine monotoneOn_of_deriv_nonneg (convex_Ici 1) c.continuousOn ?_ ?_ <;> rw [interior_Ici] <;> intro x hx <;> have hx : 1 < x := hx
    · exact (d x (by positivity)).differentiableAt.differentiableWithinAt
    · rw [(d x (by positivity)).deriv]; exact log_nonneg hx.le

/-- The least that `Psi` is for times from `a` to `b`: the lower of the two ends, or `-1` where the time `1` is between them. -/
noncomputable def nearAreaLow (a b : ℝ) : ℝ := if a ≤ 1 ∧ 1 ≤ b then -1 else min (nearArea a) (nearArea b)

/-- And the most: the higher of the two ends. -/
noncomputable def nearAreaHigh (a b : ℝ) : ℝ := max (nearArea a) (nearArea b)

/-- **How `Psi` of the near chart moves over a cell.** -/
lemma nearArea_cell {a b w : ℝ} (ha : 0 ≤ a) (hw : w ∈ Icc a b) : nearArea w ∈ Icc (nearAreaLow a b) (nearAreaHigh a b) := by
  obtain ⟨down, up, one⟩ := nearArea_moves
  have hw0 : 0 ≤ w := ha.trans hw.1
  unfold nearAreaLow nearAreaHigh
  rcases le_total w 1 with c | c
  · have h1 := down ⟨ha, hw.1.trans c⟩ ⟨hw0, c⟩ hw.1
    refine ⟨?_, h1.trans (le_max_left _ _)⟩
    split_ifs with h
    · rw [← one]; exact down ⟨hw0, c⟩ ⟨zero_le_one, le_rfl⟩ c
    · have hb : b < 1 := by by_contra hc; exact h ⟨hw.1.trans c, not_lt.mp hc⟩
      exact (min_le_right _ _).trans (down ⟨hw0, c⟩ ⟨hw0.trans hw.2, hb.le⟩ hw.2)
  · have h1 := up c (c.trans hw.2) hw.2
    refine ⟨?_, h1.trans (le_max_right _ _)⟩
    split_ifs with h
    · rw [← one]; exact up (mem_Ici.mpr le_rfl) c c
    · have hb : 1 < a := by by_contra hc; exact h ⟨not_lt.mp hc, c.trans hw.2⟩
      exact (min_le_left _ _).trans (up hb.le c hw.1)

/-! ## The number that is worked out, and `G` -/

/-- The last age that is known of the row's units. -/
def OffsetRow.seenTo (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => x
  | .running x => x
  | .failedBy x => x
  | .failedBetween _ b => b

/-- What `A` is at the age of entry, and `A0` for a unit that was there from the start. -/
def entryAt (A : ℝ → ℝ) (A0 : ℝ) : WithBot ℝ → ℝ
  | ⊥ => A0
  | (p : ℝ) => A p

/-- A sum over the ages: `A` at the last age of each unit less `B` at its entry, and less `B0` where it was there from the start. -/
noncomputable def ageSum (rows : List OffsetRow) (A B : ℝ → ℝ) (B0 : ℝ) : ℝ :=
  (rows.map fun row => row.n * (A row.seenTo - entryAt B B0 row.l)).sum

/-- The mean of `y` over the failures. -/
noncomputable def failedMean (rows : List OffsetRow) (y : ℝ → ℝ) : ℝ :=
  (rows.map fun row => row.failed * y row.seenTo).sum / (rows.map OffsetRow.failed).sum

/-- The number that is worked out in the far chart: the mean of `y` over the failures less its mean over the time watched, as a sum over the ages. -/
noncomputable def farNumber (rows : List OffsetRow) (x1 s : ℝ) : ℝ :=
  failedMean rows (fun t => farAge s (t - x1)) -
    ageSum rows (fun t => farArea s (t - x1)) (fun t => farArea s (t - x1)) (1 / s ^ 2) /
      ageSum rows (fun t => farTime s (t - x1)) (fun t => farTime s (t - x1)) (-(1 / s))

/-- The time from the offset `gamma` to the age, `0` where the offset is past it. -/
def timeFrom (gamma t : ℝ) : ℝ := max (t - gamma) 0

/-- The same in the near chart, for the offset `gamma`. -/
noncomputable def nearNumber (rows : List OffsetRow) (gamma : ℝ) : ℝ :=
  failedMean rows (fun t => log (t - gamma)) -
    ageSum rows (fun t => nearArea (timeFrom gamma t)) (fun t => nearArea (timeFrom gamma t)) 0 /
      ageSum rows (timeFrom gamma) (timeFrom gamma) 0

section Gap

variable {rows : List OffsetRow}

/-- **In the near chart the number is `G` itself.** -/
theorem offsetGap_near (hf : ∀ row ∈ rows, row.Followed) {gamma : ℝ} (hg : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → gamma < x) :
    offsetGap rows gamma = nearNumber rows gamma := by
  have fw : failedWeight (rows.map (OffsetRow.less gamma)) = (rows.map OffsetRow.failed).sum := by
    unfold failedWeight
    rw [List.map_map]; congr 1
    refine List.map_congr_left fun row _ => ?_
    obtain ⟨seen, l, r, n⟩ := row
    cases seen <;> rfl
  have hlast : ∀ row ∈ rows, (row.less gamma).last = timeFrom gamma row.seenTo := fun row hrow => by
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e <;> rfl
  have hl : ∀ row : OffsetRow, (row.less gamma).l = entryAt (timeFrom gamma) 0 row.l := fun row => by
    obtain ⟨seen, l, r, n⟩ := row
    induction l <;> rfl
  unfold offsetGap ageGap nearNumber failedMean ageSum meanLogAge meanLogWatched
  rw [fw]
  simp only [List.map_map]
  congr 1
  · congr 2
    refine List.map_congr_left fun row hrow => ?_
    simp only [Function.comp]
    rw [hlast row hrow]
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e
    · have := hg _ hrow x rfl
      simp only [OffsetRow.seenTo, timeFrom, Row.failed, OffsetRow.less, OffsetRow.failed]
      rw [max_eq_left (by linarith)]
    · simp [Row.failed, OffsetRow.less, OffsetRow.failed]
  · congr 2
    · refine List.map_congr_left fun row hrow => ?_
      simp only [Function.comp]
      rw [integral_log, hlast row hrow, hl row]
      have e0 : nearArea 0 = 0 := by simp [nearArea]
      have : entryAt (fun t => nearArea (timeFrom gamma t)) 0 row.l = nearArea (entryAt (timeFrom gamma) 0 row.l) := by
        generalize row.l = l
        induction l with
        | bot => exact e0.symm
        | coe l => rfl
      rw [this]
      show row.n * _ = _
      unfold nearArea
      ring
    · refine List.map_congr_left fun row hrow => ?_
      simp only [Function.comp]
      rw [hlast row hrow, hl row]
      rfl

/-- **In the far chart it is `G` over `s`**, `s` above 0: so of the same sign. -/
theorem offsetGap_far (hf : ∀ row ∈ rows, row.Followed) {x1 s : ℝ} (hs : 0 < s) (hg : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x)
    (hR : 0 < (rows.map OffsetRow.failed).sum)
    (hT : 0 < ageSum rows (fun t => farTime s (t - x1)) (fun t => farTime s (t - x1)) (-(1 / s))) :
    offsetGap rows (x1 - 1 / s) = s * farNumber rows x1 s := by
  have hs1 : 0 < 1 / s := one_div_pos.mpr hs
  rw [offsetGap_near hf fun row hrow x e => by linarith [hg row hrow x e]]
  -- the time and `Psi`, from the one chart to the other
  have time : ∀ t, timeFrom (x1 - 1 / s) t = farTime s (t - x1) + 1 / s := fun t => by
    unfold timeFrom farTime
    have e : t - (x1 - 1 / s) = (1 + s * (t - x1)) / s := by field_simp; ring
    split_ifs with h
    · rw [max_eq_left (by rw [e]; positivity)]; ring
    · rw [max_eq_right (by rw [e]; exact div_nonpos_of_nonpos_of_nonneg (not_lt.mp h) hs.le)]; ring
  have area : ∀ t, nearArea (timeFrom (x1 - 1 / s) t) = s * farArea s (t - x1) - 1 / s - (farTime s (t - x1) + 1 / s) * log s := fun t => by
    rw [time t]
    unfold farArea farTime nearArea
    split_ifs with h h1
    · exact absurd h1 hs.ne'
    · have e : t - x1 + 1 / s = (1 + s * (t - x1)) / s := by field_simp; ring
      rw [e, log_div h.ne' hs.ne']; field_simp; ring
    · simp only [neg_add_cancel, zero_mul, sub_zero]; field_simp; ring
  have entry : ∀ l : WithBot ℝ, entryAt (fun t => nearArea (timeFrom (x1 - 1 / s) t)) 0 l =
      s * entryAt (fun t => farArea s (t - x1)) (1 / s ^ 2) l - 1 / s - (entryAt (fun t => farTime s (t - x1)) (-(1 / s)) l + 1 / s) * log s := fun l => by
    induction l with
    | bot => simp only [entryAt]; field_simp; ring
    | coe l => exact area l
  have entry' : ∀ l : WithBot ℝ, entryAt (timeFrom (x1 - 1 / s)) 0 l = entryAt (fun t => farTime s (t - x1)) (-(1 / s)) l + 1 / s := fun l => by
    induction l with
    | bot => simp only [entryAt]; ring
    | coe l => exact time l
  have sT : ageSum rows (timeFrom (x1 - 1 / s)) (timeFrom (x1 - 1 / s)) 0 =
      ageSum rows (fun t => farTime s (t - x1)) (fun t => farTime s (t - x1)) (-(1 / s)) := by
    unfold ageSum
    congr 1
    refine List.map_congr_left fun row _ => ?_
    rw [entry', time]; ring
  have sA : ageSum rows (fun t => nearArea (timeFrom (x1 - 1 / s) t)) (fun t => nearArea (timeFrom (x1 - 1 / s) t)) 0 =
      s * ageSum rows (fun t => farArea s (t - x1)) (fun t => farArea s (t - x1)) (1 / s ^ 2) -
        log s * ageSum rows (fun t => farTime s (t - x1)) (fun t => farTime s (t - x1)) (-(1 / s)) := by
    unfold ageSum
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← sum_minus]
    congr 1
    refine List.map_congr_left fun row _ => ?_
    simp only []
    rw [entry, area]; ring
  have sY : (rows.map fun row => row.failed * log (row.seenTo - (x1 - 1 / s))).sum =
      s * (rows.map fun row => row.failed * farAge s (row.seenTo - x1)).sum - log s * (rows.map OffsetRow.failed).sum := by
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← sum_minus]
    congr 1
    refine List.map_congr_left fun row hrow => ?_
    obtain ⟨-, x, e | e⟩ := hf row hrow
    · have hx := hg row hrow x e
      have h : 0 < 1 + s * (x - x1) := by have := mul_nonneg hs.le (sub_nonneg.mpr hx); linarith
      have e1 : x - (x1 - 1 / s) = (1 + s * (x - x1)) / s := by field_simp; ring
      simp only [OffsetRow.seenTo, e, farAge, ite_eq_right hs.ne']
      rw [e1, log_div h.ne' hs.ne']; field_simp
    · simp [OffsetRow.failed, e]
  unfold nearNumber farNumber failedMean
  rw [sT, sA, sY]
  field_simp
  ring

end Gap

section Cells

variable {rows : List OffsetRow} {x1 : ℝ}

lemma ageSum_le (hn : ∀ row ∈ rows, 0 ≤ row.n) {A A' B B' : ℝ → ℝ} {B0 B0' : ℝ} (h1 : ∀ row ∈ rows, A row.seenTo ≤ A' row.seenTo)
    (h2 : ∀ row ∈ rows, ∀ p : ℝ, row.l = p → B' p ≤ B p) (h3 : ∀ row ∈ rows, row.l = ⊥ → B0' ≤ B0) : ageSum rows A B B0 ≤ ageSum rows A' B' B0' := by
  unfold ageSum
  refine List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left ?_ (hn row hrow)
  have : entryAt B' B0' row.l ≤ entryAt B B0 row.l := by
    have h2 := h2 row hrow
    have h3 := h3 row hrow
    revert h2 h3
    generalize row.l = l
    intro h2 h3
    induction l with
    | bot => exact h3 rfl
    | coe l => exact h2 l rfl
  linarith [h1 row hrow]

lemma failedMean_le (hn : ∀ row ∈ rows, 0 ≤ row.n) (hR : 0 < (rows.map OffsetRow.failed).sum) {y y' : ℝ → ℝ}
    (h : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → y x ≤ y' x) : failedMean rows y ≤ failedMean rows y' := by
  unfold failedMean
  refine div_le_div_of_nonneg_right (List.sum_le_sum fun row hrow => ?_) hR.le
  have h := h row hrow
  have hn := hn row hrow
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact mul_le_mul_of_nonneg_left (h x rfl) hn
  | _ => simp [OffsetRow.failed]

lemma failed_pos (h : ∀ row ∈ rows, row.Legal) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) : 0 < (rows.map OffsetRow.failed).sum := by
  obtain ⟨r1, hr1, x, e1⟩ := hd
  have k := List.single_le_sum (l := rows.map OffsetRow.failed) (by
    intro y hy
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    unfold OffsetRow.failed; split
    · exact (h row hrow).1.le
    · exact le_rfl) r1.failed (List.mem_map_of_mem hr1)
  have e : r1.failed = r1.n := by unfold OffsetRow.failed; rw [e1]
  linarith [(h r1 hr1).1]

/-- A mean less a quotient, from the ends of the ranges of the three numbers: the upper end of an enclosure. -/
lemma number_below {Y S T F A T0 T1 : ℝ} (hY : Y ≤ F) (hS : A ≤ S) (h0 : 0 < T0) (hT0 : T0 ≤ T) (hT1 : T ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) :
    Y - S / T < 0 := by
  have hT : 0 < T := h0.trans_le hT0
  have k : F < A / T := by
    rcases le_total 0 A with c | c
    · exact c1.trans_le (div_le_div_of_nonneg_left c hT hT1)
    · refine c0.trans_le ?_
      rw [div_le_div_iff₀ h0 hT]
      exact mul_le_mul_of_nonpos_left hT0 c
  have := div_le_div_of_nonneg_right hS hT.le
  linarith

lemma number_above {Y S T F A T0 T1 : ℝ} (hY : F ≤ Y) (hS : S ≤ A) (h0 : 0 < T0) (hT0 : T0 ≤ T) (hT1 : T ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) :
    0 < Y - S / T := by
  have := number_below (Y := -Y) (S := -S) (F := -F) (A := -A) (neg_le_neg hY) (neg_le_neg hS) h0 hT0 hT1
    (by rw [neg_div]; exact neg_lt_neg c0) (by rw [neg_div]; exact neg_lt_neg c1)
  rw [neg_div] at this; linarith

/-- The time watched on a cell of the far chart, at least and at most. -/
noncomputable def farTimeLow (rows : List OffsetRow) (x1 u v : ℝ) : ℝ := ageSum rows (fun t => farTime u (t - x1)) (fun t => farTime v (t - x1)) (-(1 / v))
noncomputable def farTimeHigh (rows : List OffsetRow) (x1 u v : ℝ) : ℝ := ageSum rows (fun t => farTime v (t - x1)) (fun t => farTime u (t - x1)) (-(1 / u))
/-- The sum of `Psi`, at least and at most. -/
noncomputable def farSumLow (rows : List OffsetRow) (x1 u v : ℝ) : ℝ :=
  ageSum rows (fun t => farAreaLow u v (t - x1)) (fun t => farAreaHigh u v (t - x1)) (1 / u ^ 2)
noncomputable def farSumHigh (rows : List OffsetRow) (x1 u v : ℝ) : ℝ :=
  ageSum rows (fun t => farAreaHigh u v (t - x1)) (fun t => farAreaLow u v (t - x1)) (1 / v ^ 2)

variable (h : ∀ row ∈ rows, row.Legal) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x)
  (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
include h

lemma far_ranges {u v s : ℝ} (hu : 0 ≤ u) (hs : s ∈ Icc u v) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < u) :
    ageSum rows (fun t => farTime s (t - x1)) (fun t => farTime s (t - x1)) (-(1 / s)) ∈ Icc (farTimeLow rows x1 u v) (farTimeHigh rows x1 u v) ∧
      ageSum rows (fun t => farArea s (t - x1)) (fun t => farArea s (t - x1)) (1 / s ^ 2) ∈ Icc (farSumLow rows x1 u v) (farSumHigh rows x1 u v) := by
  have hn : ∀ row ∈ rows, 0 ≤ row.n := fun row hrow => (h row hrow).1.le
  have hs0 := hu.trans hs.1
  have a := fun d => farArea_cell (d := d) hu hs
  refine ⟨⟨?_, ?_⟩, ?_, ?_⟩
  · refine ageSum_le hn (fun _ _ => farTime_rises hu hs.1) (fun _ _ _ _ => farTime_rises hs0 hs.2) fun row hrow e => ?_
    exact neg_le_neg (one_div_le_one_div_of_le ((start row hrow e).trans_le hs.1) hs.2)
  · refine ageSum_le hn (fun _ _ => farTime_rises hs0 hs.2) (fun _ _ _ _ => farTime_rises hu hs.1) fun row hrow e => ?_
    exact neg_le_neg (one_div_le_one_div_of_le (start row hrow e) hs.1)
  · refine ageSum_le hn (fun _ _ => (a _).1) (fun _ _ _ _ => (a _).2) fun row hrow e => ?_
    have := start row hrow e
    have := hs.1
    gcongr
  · refine ageSum_le hn (fun _ _ => (a _).2) (fun _ _ _ _ => (a _).1) fun row hrow e => ?_
    have := (start row hrow e).trans_le hs.1
    have := hs.2
    gcongr

include h1 hd

/-- **The number of a cell of the far chart below 0.** -/
theorem far_cell_below {u v : ℝ} (hu : 0 ≤ u) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < u) {F A T0 T1 : ℝ}
    (hF : failedMean rows (fun t => farAge u (t - x1)) ≤ F) (hA : A ≤ farSumLow rows x1 u v)
    (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 u v) (hT1 : farTimeHigh rows x1 u v ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) :
    ∀ s ∈ Icc u v, farNumber rows x1 s < 0 := fun s hs => by
  obtain ⟨⟨a1, a2⟩, a3, -⟩ := far_ranges (x1 := x1) h hu hs start
  refine number_below (le_trans ?_ hF) (hA.trans a3) h0 (hT0.trans a1) (a2.trans hT1) c0 c1
  refine failedMean_le (fun row hrow => (h row hrow).1.le) (failed_pos h hd) fun row hrow x e => farAge_falls hu hs.1 ?_
  have := mul_nonneg (hu.trans hs.1) (sub_nonneg.mpr (h1 row hrow x e)); linarith

/-- And above 0. -/
theorem far_cell_above {u v : ℝ} (hu : 0 ≤ u) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < u) {F A T0 T1 : ℝ}
    (hF : F ≤ failedMean rows (fun t => farAge v (t - x1))) (hA : farSumHigh rows x1 u v ≤ A)
    (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 u v) (hT1 : farTimeHigh rows x1 u v ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) :
    ∀ s ∈ Icc u v, 0 < farNumber rows x1 s := fun s hs => by
  obtain ⟨⟨a1, a2⟩, -, a3⟩ := far_ranges (x1 := x1) h hu hs start
  refine number_above (hF.trans ?_) (a3.trans hA) h0 (hT0.trans a1) (a2.trans hT1) c0 c1
  refine failedMean_le (fun row hrow => (h row hrow).1.le) (failed_pos h hd) fun row hrow x e => farAge_falls (hu.trans hs.1) hs.2 ?_
  have := mul_nonneg ((hu.trans hs.1).trans hs.2) (sub_nonneg.mpr (h1 row hrow x e)); linarith

end Cells

section Cells

variable {rows : List OffsetRow} {x1 : ℝ}

/-- On a cell of the near chart, on which the offset is from `v1` down to `v0` before the first known failure: the time watched, and the sum of `Psi`, at least and at most. -/
noncomputable def nearTimeLow (rows : List OffsetRow) (x1 v0 v1 : ℝ) : ℝ := ageSum rows (timeFrom (x1 - v0)) (timeFrom (x1 - v1)) 0
noncomputable def nearTimeHigh (rows : List OffsetRow) (x1 v0 v1 : ℝ) : ℝ := ageSum rows (timeFrom (x1 - v1)) (timeFrom (x1 - v0)) 0
noncomputable def nearSumLow (rows : List OffsetRow) (x1 v0 v1 : ℝ) : ℝ :=
  ageSum rows (fun t => nearAreaLow (timeFrom (x1 - v0) t) (timeFrom (x1 - v1) t)) (fun t => nearAreaHigh (timeFrom (x1 - v0) t) (timeFrom (x1 - v1) t)) 0
noncomputable def nearSumHigh (rows : List OffsetRow) (x1 v0 v1 : ℝ) : ℝ :=
  ageSum rows (fun t => nearAreaHigh (timeFrom (x1 - v0) t) (timeFrom (x1 - v1) t)) (fun t => nearAreaLow (timeFrom (x1 - v0) t) (timeFrom (x1 - v1) t)) 0

lemma timeFrom_between {v0 v1 v : ℝ} (hv : v ∈ Icc v0 v1) (t : ℝ) : timeFrom (x1 - v) t ∈ Icc (timeFrom (x1 - v0) t) (timeFrom (x1 - v1) t) :=
  ⟨max_le_max (by linarith [hv.1]) le_rfl, max_le_max (by linarith [hv.2]) le_rfl⟩

variable (h : ∀ row ∈ rows, row.Legal) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x)
  (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
include h

lemma near_ranges {v0 v1 v : ℝ} (hv : v ∈ Icc v0 v1) :
    ageSum rows (timeFrom (x1 - v)) (timeFrom (x1 - v)) 0 ∈ Icc (nearTimeLow rows x1 v0 v1) (nearTimeHigh rows x1 v0 v1) ∧
      ageSum rows (fun t => nearArea (timeFrom (x1 - v) t)) (fun t => nearArea (timeFrom (x1 - v) t)) 0 ∈ Icc (nearSumLow rows x1 v0 v1) (nearSumHigh rows x1 v0 v1) := by
  have hn : ∀ row ∈ rows, 0 ≤ row.n := fun row hrow => (h row hrow).1.le
  have b := timeFrom_between (x1 := x1) hv
  have a := fun t => nearArea_cell (le_max_right (t - (x1 - v0)) 0) (b t)
  exact ⟨⟨ageSum_le hn (fun _ _ => (b _).1) (fun _ _ _ _ => (b _).2) fun _ _ _ => le_rfl, ageSum_le hn (fun _ _ => (b _).2) (fun _ _ _ _ => (b _).1) fun _ _ _ => le_rfl⟩,
    ageSum_le hn (fun _ _ => (a _).1) (fun _ _ _ _ => (a _).2) fun _ _ _ => le_rfl, ageSum_le hn (fun _ _ => (a _).2) (fun _ _ _ _ => (a _).1) fun _ _ _ => le_rfl⟩

include h1 hd

/-- **The number of a cell of the near chart below 0.** With `v0 = 0` it is the last cell, that goes all the way to the first failure. -/
theorem near_cell_below {v0 v1 : ℝ} {F A T0 T1 : ℝ}
    (hF : failedMean rows (fun t => log (t - (x1 - v1))) ≤ F) (hA : A ≤ nearSumLow rows x1 v0 v1)
    (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 v0 v1) (hT1 : nearTimeHigh rows x1 v0 v1 ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) :
    ∀ v ∈ Icc v0 v1, 0 < v → nearNumber rows (x1 - v) < 0 := fun v hv hvp => by
  obtain ⟨⟨a1, a2⟩, a3, -⟩ := near_ranges (x1 := x1) h hv
  refine number_below (le_trans ?_ hF) (hA.trans a3) h0 (hT0.trans a1) (a2.trans hT1) c0 c1
  refine failedMean_le (fun row hrow => (h row hrow).1.le) (failed_pos h hd) fun row hrow x e => ?_
  have := h1 row hrow x e
  exact log_le_log (by linarith) (by linarith [hv.2])

/-- And above 0. -/
theorem near_cell_above {v0 v1 : ℝ} (hv0 : 0 < v0) {F A T0 T1 : ℝ}
    (hF : F ≤ failedMean rows (fun t => log (t - (x1 - v0)))) (hA : nearSumHigh rows x1 v0 v1 ≤ A)
    (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 v0 v1) (hT1 : nearTimeHigh rows x1 v0 v1 ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) :
    ∀ v ∈ Icc v0 v1, 0 < nearNumber rows (x1 - v) := fun v hv => by
  obtain ⟨⟨a1, a2⟩, -, a3⟩ := near_ranges (x1 := x1) h hv
  refine number_above (hF.trans ?_) (a3.trans hA) h0 (hT0.trans a1) (a2.trans hT1) c0 c1
  refine failedMean_le (fun row hrow => (h row hrow).1.le) (failed_pos h hd) fun row hrow x e => ?_
  have := h1 row hrow x e
  exact log_le_log (by linarith) (by linarith [hv.1])

/-! ## What that says of the peaks -/

variable (hf : ∀ row ∈ rows, row.Followed)
include hf

omit h1 hf in
/-- The time that the units were watched after the offset is above 0. -/
lemma far_time_pos {s : ℝ} (hs : 0 < s) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x) (hf : ∀ row ∈ rows, row.Followed) :
    0 < ageSum rows (fun t => farTime s (t - x1)) (fun t => farTime s (t - x1)) (-(1 / s)) := by
  have up : ∀ a b : ℝ, a ≤ b → farTime s (a - x1) ≤ farTime s (b - x1) := fun a b hab => by
    unfold farTime
    have := mul_le_mul_of_nonneg_left (sub_le_sub_right hab x1) hs.le
    split_ifs with h1 h2 h2
    · linarith
    · linarith
    · rw [← neg_div, div_le_iff₀ hs]; linarith
    · exact le_rfl
  have low : ∀ t, -(1 / s) ≤ farTime s (t - x1) := fun t => by
    unfold farTime
    split_ifs with h1
    · rw [← neg_div, div_le_iff₀ hs]; linarith
    · exact le_rfl
  have each : ∀ row ∈ rows, 0 ≤ row.n * (farTime s (row.seenTo - x1) - entryAt (fun t => farTime s (t - x1)) (-(1 / s)) row.l) := fun row hrow => by
    refine mul_nonneg (h row hrow).1.le (sub_nonneg.mpr ?_)
    have hl := (h row hrow).2
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e <;> induction l with
    | bot => exact low _
    | coe l => exact up _ _ (by first | exact (WithBot.coe_lt_coe.mp hl.1).le | exact WithBot.coe_le_coe.mp hl.1)
  obtain ⟨r1, hr1, x, e1⟩ := hd
  have k := List.single_le_sum (l := rows.map fun row => row.n * (farTime s (row.seenTo - x1) - entryAt (fun t => farTime s (t - x1)) (-(1 / s)) row.l)) (by
    intro y hy
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    exact each row hrow) _ (List.mem_map_of_mem hr1)
  refine lt_of_lt_of_le ?_ k
  refine mul_pos (h r1 hr1).1 (sub_pos.mpr ?_)
  have hl := (h r1 hr1).2
  have hx := h1 r1 hr1 x e1
  rw [e1] at hl
  have a1 : 0 < 1 + s * (x - x1) := by have := mul_nonneg hs.le (sub_nonneg.mpr hx); linarith
  have e2 : r1.seenTo = x := by unfold OffsetRow.seenTo; rw [e1]
  have e3 : farTime s (x - x1) = x - x1 := by unfold farTime; rw [ite_eq_left a1]
  rw [e2, e3]
  have h4 : -(1 / s) < x - x1 := by rw [← neg_div, div_lt_iff₀ hs]; linarith
  have hl := hl.1
  revert hl
  generalize r1.l = l
  intro hl
  induction l with
  | bot => exact h4
  | coe l =>
    have := WithBot.coe_lt_coe.mp hl
    simp only [entryAt, farTime]
    split_ifs
    · linarith
    · exact h4

/-- The number of the far chart has the sign of `G`. -/
lemma far_sign {s : ℝ} (hs : 0 < s) : (offsetGap rows (x1 - 1 / s) < 0 ↔ farNumber rows x1 s < 0) ∧ (0 < offsetGap rows (x1 - 1 / s) ↔ 0 < farNumber rows x1 s) := by
  rw [offsetGap_far hf hs h1 (failed_pos h hd) (far_time_pos h hd hs h1 hf)]
  exact ⟨by rw [← not_le, ← not_le, mul_nonneg_iff_of_pos_left hs], mul_pos_iff_of_pos_left hs⟩

omit h hd in
/-- And that of the near chart. -/
lemma near_same_number {v : ℝ} (hv : 0 < v) : offsetGap rows (x1 - v) = nearNumber rows (x1 - v) :=
  offsetGap_near hf fun row hrow x e => by linarith [h1 row hrow x e]

/-- No peak has a shape of 1 or more at an offset at which `G` is below 0 (`offset_peak_side`). -/
lemma no_peak_where_below {gamma alpha beta : ℝ} (hg : gamma < x1) (hG : offsetGap rows gamma < 0) (hp : IsOffsetPeak rows gamma alpha beta) : beta < 1 :=
  (offset_peak_side h hf hd (fun row hrow x e => hg.trans_le (h1 row hrow x e)) hp).1.2.mpr hG

/-- **`G` below 0 over a cell of the far chart** (`far_cell_below`), at the offsets `x1 - 1 / s`. This is how a cell is found to have no peak with a shape of 1 or more. -/
theorem far_low {u v : ℝ} (hu : 0 ≤ u) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < u) {F A T0 T1 : ℝ}
    (hF : failedMean rows (fun t => farAge u (t - x1)) ≤ F) (hA : A ≤ farSumLow rows x1 u v)
    (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 u v) (hT1 : farTimeHigh rows x1 u v ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) :
    ∀ s ∈ Icc u v, 0 < s → offsetGap rows (x1 - 1 / s) < 0 := fun _ on hs =>
  (far_sign h h1 hd hf hs).1.mpr (far_cell_below h h1 hd hu start hF hA h0 hT0 hT1 c0 c1 _ on)

/-- And above 0: a peak on the cell has a shape above 1. -/
theorem far_high {u v : ℝ} (hu : 0 ≤ u) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < u) {F A T0 T1 : ℝ}
    (hF : F ≤ failedMean rows (fun t => farAge v (t - x1))) (hA : farSumHigh rows x1 u v ≤ A)
    (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 u v) (hT1 : farTimeHigh rows x1 u v ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) :
    ∀ s ∈ Icc u v, 0 < s → 0 < offsetGap rows (x1 - 1 / s) := fun _ on hs =>
  (far_sign h h1 hd hf hs).2.mpr (far_cell_above h h1 hd hu start hF hA h0 hT0 hT1 c0 c1 _ on)

/-- **`G` below 0 over a cell of the near chart** (`near_cell_below`), from `v1` down to `v0` before the first failure. With `v0 = 0` it is the last stretch, `s` from `1 / v1` on. -/
theorem near_low {v0 v1 : ℝ} {F A T0 T1 : ℝ} (hF : failedMean rows (fun t => log (t - (x1 - v1))) ≤ F) (hA : A ≤ nearSumLow rows x1 v0 v1)
    (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 v0 v1) (hT1 : nearTimeHigh rows x1 v0 v1 ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) :
    ∀ s, 0 < s → 1 / s ∈ Icc v0 v1 → offsetGap rows (x1 - 1 / s) < 0 := fun s hs on => by
  rw [near_same_number h1 hf (one_div_pos.mpr hs)]
  exact near_cell_below h h1 hd hF hA h0 hT0 hT1 c0 c1 _ on (one_div_pos.mpr hs)

/-- And above 0. -/
theorem near_high {v0 v1 : ℝ} (hv0 : 0 < v0) {F A T0 T1 : ℝ} (hF : F ≤ failedMean rows (fun t => log (t - (x1 - v0)))) (hA : nearSumHigh rows x1 v0 v1 ≤ A)
    (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 v0 v1) (hT1 : nearTimeHigh rows x1 v0 v1 ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) :
    ∀ s, 0 < s → 1 / s ∈ Icc v0 v1 → 0 < offsetGap rows (x1 - 1 / s) := fun s hs on => by
  rw [near_same_number h1 hf (one_div_pos.mpr hs)]
  exact near_cell_above h h1 hd hv0 hF hA h0 hT0 hT1 c0 c1 _ on

/-- **No peak with a shape of 1 or more on a cell of the far chart whose number is below 0.** The data are failures at known ages, a failure among them, and units still running,
some of which may have entered late; no window has an end. The first failure is at `x1` or later than that. The cell is of the offsets `gamma` with `1 / (x1 - gamma)` from `u` to
`v`; where some unit was there from the start `u` is above 0. The numbers: `F` is at least the mean of `y` over the failures at `u`; `A` at most the least sum of `Psi`; `T0`,
above 0, at most and `T1` at least the time watched. `F` is below `A / T0` and `A / T1`. -/
theorem far_cell_no_peak {u v : ℝ} (hu : 0 ≤ u) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < u) {F A T0 T1 : ℝ}
    (hF : failedMean rows (fun t => farAge u (t - x1)) ≤ F) (hA : A ≤ farSumLow rows x1 u v)
    (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 u v) (hT1 : farTimeHigh rows x1 u v ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1)
    {gamma alpha beta : ℝ} (hg : gamma < x1) (on : 1 / (x1 - gamma) ∈ Icc u v) (hp : IsOffsetPeak rows gamma alpha beta) : beta < 1 := by
  have k := far_low h h1 hd hf hu start hF hA h0 hT0 hT1 c0 c1 _ on (one_div_pos.mpr (by linarith))
  rw [one_div_one_div, sub_sub_cancel] at k
  exact no_peak_where_below h h1 hd hf hg k hp

/-- **And on such a cell of the near chart**, of the offsets from `v1` down to `v0` before `x1`. With `v0 = 0` the cell goes all the way to the first failure. The numbers are the
same, with the ages from the offset and their logs. -/
theorem near_cell_no_peak {v0 v1 : ℝ} {F A T0 T1 : ℝ}
    (hF : failedMean rows (fun t => log (t - (x1 - v1))) ≤ F) (hA : A ≤ nearSumLow rows x1 v0 v1)
    (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 v0 v1) (hT1 : nearTimeHigh rows x1 v0 v1 ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1)
    {gamma alpha beta : ℝ} (hg : gamma < x1) (on : x1 - gamma ∈ Icc v0 v1) (hp : IsOffsetPeak rows gamma alpha beta) : beta < 1 := by
  have k := near_low h h1 hd hf hF hA h0 hT0 hT1 c0 c1 (1 / (x1 - gamma)) (one_div_pos.mpr (by linarith)) (by rwa [one_div_one_div])
  rw [one_div_one_div, sub_sub_cancel] at k
  exact no_peak_where_below h h1 hd hf hg k hp

end Cells

/-! ## Counting where some cells are known to have no peak that counts -/

/-- What a function of `q = log s` does on a cell of the near chart the function of `s` does on the same cell, from `e ^ u` to `e ^ v`. So the cells of both charts can stand in
one list. -/
lemma Run.near_holds {P : ℝ → ℝ} {k : Run} {u v : ℝ} (h : k.Holds (fun q => P (exp q)) u v) : k.Holds P (exp u) (exp v) := by
  have back : ∀ {a b s : ℝ}, s ∈ Icc (exp a) (exp b) → log s ∈ Icc a b ∧ exp (log s) = s := fun {a b s} hs => by
    have h0 : 0 < s := (exp_pos a).trans_le hs.1
    exact ⟨⟨(le_log_iff_exp_le h0).mpr hs.1, (log_le_iff_le_exp h0).mpr hs.2⟩, exp_log h0⟩
  have up : ∀ {a b : ℝ}, StrictMonoOn (fun q => P (exp q)) (Icc a b) → StrictMonoOn P (Icc (exp a) (exp b)) := fun h s hs t ht hst => by
    obtain ⟨h1, e1⟩ := back hs
    obtain ⟨h2, e2⟩ := back ht
    have := h h1 h2 (log_lt_log ((exp_pos _).trans_le hs.1) hst)
    simpa only [e1, e2] using this
  have down : ∀ {a b : ℝ}, StrictAntiOn (fun q => P (exp q)) (Icc a b) → StrictAntiOn P (Icc (exp a) (exp b)) := fun h s hs t ht hst => by
    obtain ⟨h1, e1⟩ := back hs
    obtain ⟨h2, e2⟩ := back ht
    have := h h1 h2 (log_lt_log ((exp_pos _).trans_le hs.1) hst)
    simpa only [e1, e2] using this
  cases k with
  | rises => exact up h
  | falls => exact down h
  | hill =>
    obtain ⟨m, hm, h1, h2⟩ := h
    exact ⟨exp m, ⟨exp_lt_exp.mpr hm.1, exp_lt_exp.mpr hm.2⟩, up h1, down h2⟩
  | valley =>
    obtain ⟨m, hm, h1, h2⟩ := h
    exact ⟨exp m, ⟨exp_lt_exp.mpr hm.1, exp_lt_exp.mpr hm.2⟩, down h1, up h2⟩

/-- **The count with cells on which no peak counts.** As `runs_counted`, but only the local maxima at which `Q` holds are counted, and a cell can also be one on which `Q` holds
nowhere, its ends among them (`k i = none`): of what the function does there nothing is asked. The last stretch can be such a one too. `keep i` says whether `Q` holds at the peak
of cell `i`, one on which the function rises and then falls. Then the local maxima that count are as many as such cells with `keep i`, and the borders, between two cells of which
it is known what the function does, before which it rises and after which it falls, and at which `Q` holds. -/
theorem runs_counted_some {P : ℝ → ℝ} {Q : ℝ → Prop} (e : ℕ → ℝ) (k : ℕ → Option Run) {n : ℕ} (order : ∀ i < n, e i < e (i + 1))
    (cells : ∀ i < n, ∀ r, k i = some r → r.Holds P (e i) (e (i + 1))) (low : ∀ i < n, k i = none → ∀ s ∈ Icc (e i) (e (i + 1)), e 0 < s → ¬Q s)
    (last : (k n = none ∧ ∀ s, e n ≤ s → e 0 < s → ¬Q s) ∨ (k n = some .rises ∧ StrictMonoOn P (Ici (e n))) ∨ (k n = some .falls ∧ StrictAntiOn P (Ici (e n))))
    (keep : ℕ → Prop) (side : ∀ i < n, k i = some .hill → ∀ s ∈ Ioo (e i) (e (i + 1)), IsLocalMax P s → (Q s ↔ keep i)) :
    {s | e 0 < s ∧ IsLocalMax P s ∧ Q s}.encard = {i | i < n ∧ k i = some .hill ∧ keep i}.encard +
      {i | i < n ∧ (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ Q (e (i + 1))}.encard := by
  classical
  have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
  have tail : ∀ r, k n = some r → ∀ s, e n < s → r.Holds P (e n) s ∧ r ≠ .hill := fun r hr s hs => by
    rcases last with ⟨h1, -⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1] at hr
    · cases hr
    · obtain rfl := (Option.some.inj hr).symm
      exact ⟨h2.mono Icc_subset_Ici_self, by decide⟩
    · obtain rfl := (Option.some.inj hr).symm
      exact ⟨h2.mono Icc_subset_Ici_self, by decide⟩
  have next : ∀ i < n, ∀ r, k (i + 1) = some r → ∃ w, e (i + 1) < w ∧ r.Holds P (e (i + 1)) w := fun i hi r hr => by
    rcases Nat.lt_or_ge (i + 1) n with c | c
    · exact ⟨_, order _ c, cells _ c r hr⟩
    · obtain rfl : i + 1 = n := by omega
      exact ⟨e (i + 1) + 1, by linarith, (tail r hr _ (by linarith)).1⟩
  have border : ∀ i < n, ∀ r r', k i = some r → k (i + 1) = some r' → (IsLocalMax P (e (i + 1)) ↔ r.endsUp ∧ ¬r'.startsUp) := fun i hi r r' hr hr' => by
    obtain ⟨w, hw, hh⟩ := next i hi r' hr'
    exact Run.border (cells i hi r hr) hh (order i hi) hw
  have ex : ∀ i, ∃ m, i < n ∧ k i = some .hill →
      m ∈ Ioo (e i) (e (i + 1)) ∧ IsLocalMax P m ∧ ∀ s ∈ Ioo (e i) (e (i + 1)), IsLocalMax P s → s = m := fun i => by
    by_cases hi : i < n ∧ k i = some .hill
    · obtain ⟨m, h1, h2, h3⟩ := (Run.inside (cells i hi.1 _ hi.2)).1 rfl
      exact ⟨m, fun _ => ⟨h1, h2, h3⟩⟩
    · exact ⟨0, fun h => absurd h hi⟩
  choose m hm using ex
  set A := {i | i < n ∧ k i = some .hill ∧ keep i} with hA
  set B := {i | i < n ∧ (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ Q (e (i + 1))} with hB
  have all : {s | e 0 < s ∧ IsLocalMax P s ∧ Q s} = m '' A ∪ (fun i => e (i + 1)) '' B := by
    ext s
    constructor
    · rintro ⟨h0, hs, hq⟩
      have hn : s ≤ e n := by
        by_contra c
        have c := not_le.mp c
        cases hk : k n with
        | none =>
          rcases last with ⟨h1, h2⟩ | ⟨h1, h2⟩ | ⟨h1, h2⟩
          · exact h2 s c.le h0 hq
          · rw [h1] at hk; cases hk
          · rw [h1] at hk; cases hk
        | some r =>
          obtain ⟨t1, t2⟩ := tail r hk (s + 1) (by linarith)
          exact (Run.inside t1).2 t2 s ⟨c, by linarith⟩ hs
      have find : ∀ j ≤ n, s ≤ e j → ∃ i < j, s ∈ Ioc (e i) (e (i + 1)) := fun j => by
        induction j with
        | zero => exact fun _ hj => absurd h0 (not_lt.mpr hj)
        | succ j ih =>
          intro hj hs'
          rcases le_or_gt s (e j) with c | c
          · obtain ⟨i, hi, k⟩ := ih (by omega) c
            exact ⟨i, by omega, k⟩
          · exact ⟨j, by omega, c, hs'⟩
      obtain ⟨i, hi, h1, h2⟩ := find n le_rfl hn
      obtain ⟨r, hr⟩ : ∃ r, k i = some r := Option.ne_none_iff_exists'.mp fun hk => low i hi hk s ⟨h1.le, h2⟩ h0 hq
      rcases h2.lt_or_eq with h2 | rfl
      · left
        have hk : r = .hill := by by_contra c; exact (Run.inside (cells i hi r hr)).2 c s ⟨h1, h2⟩ hs
        subst hk
        exact ⟨i, ⟨hi, hr, (side i hi hr s ⟨h1, h2⟩ hs).mp hq⟩, ((hm i ⟨hi, hr⟩).2.2 s ⟨h1, h2⟩ hs).symm⟩
      · right
        obtain ⟨r', hr'⟩ : ∃ r, k (i + 1) = some r := Option.ne_none_iff_exists'.mp fun hk => by
          rcases Nat.lt_or_ge (i + 1) n with c | c
          · exact low _ c hk _ ⟨le_rfl, (order _ c).le⟩ h0 hq
          · obtain rfl : i + 1 = n := by omega
            rcases last with ⟨-, h2⟩ | ⟨h1, -⟩ | ⟨h1, -⟩
            · exact h2 _ le_rfl h0 hq
            · rw [h1] at hk; cases hk
            · rw [h1] at hk; cases hk
        exact ⟨i, ⟨hi, ⟨r, r', hr, hr', (border i hi r r' hr hr').mp hs⟩, hq⟩, rfl⟩
    · rintro (⟨i, hi, rfl⟩ | ⟨i, ⟨hi, ⟨r, r', hr, hr', h3⟩, hq⟩, rfl⟩)
      · have h1 := hm i ⟨hi.1, hi.2.1⟩
        exact ⟨(up 0 i (by omega) hi.1.le).trans_lt h1.1.1, h1.2.1, (side i hi.1 hi.2.1 _ h1.1 h1.2.1).mpr hi.2.2⟩
      · exact ⟨(up 0 i (by omega) hi.le).trans_lt (order i hi), (border i hi r r' hr hr').mpr h3, hq⟩
  have injA : InjOn m A := by
    have apart : ∀ i j, i < j → i ∈ A → j ∈ A → m i ≠ m j := fun i j hij hi hj e' => by
      have h1 := (hm i ⟨hi.1, hi.2.1⟩).1.2
      have h2 := (hm j ⟨hj.1, hj.2.1⟩).1.1
      have h3 := up (i + 1) j hij hj.1.le
      rw [e'] at h1; linarith
    intro i hi j hj e'
    rcases lt_trichotomy i j with c | c | c
    · exact absurd e' (apart i j c hi hj)
    · exact c
    · exact absurd e'.symm (apart j i c hj hi)
  have injB : InjOn (fun i => e (i + 1)) B := by
    have apart : ∀ i j, i < j → j ∈ B → e (i + 1) ≠ e (j + 1) := fun i j hij hj e' => by
      have h1 := order j hj.1
      have h2 := up (i + 1) j hij hj.1.le
      linarith
    intro i hi j hj e'
    rcases lt_trichotomy i j with c | c | c
    · exact absurd e' (apart i j c hj)
    · exact c
    · exact absurd e'.symm (apart j i c hi)
  have dis : Disjoint (m '' A) ((fun i => e (i + 1)) '' B) := by
    rw [Set.disjoint_left]
    rintro _ ⟨i, hi, rfl⟩ ⟨j, hj, e'⟩
    have e' : e (j + 1) = m i := e'
    have h1 := (hm i ⟨hi.1, hi.2.1⟩).1
    rcases Nat.lt_or_ge j i with c | c
    · have := up (j + 1) i c hi.1.le; linarith [h1.1]
    · have h2 := up (i + 1) (j + 1) (by omega) hj.1; linarith [h1.2]
  rw [all, Set.encard_union_eq dis, injA.encard_image, injB.encard_image]

/-- Where a function has a slope above 0 it is higher just after. -/
lemma higher_after {f : ℝ → ℝ} {g r w : ℝ} (hg : 0 < g) (h : HasDerivAt f g r) (hw : r < w) : ∃ x ∈ Ioo r w, f r < f x := by
  have h1 := (hasDerivAt_iff_tendsto_slope.mp h).eventually (lt_mem_nhds hg)
  have h2 : ∀ᶠ x in 𝓝[>] r, 0 < slope f r x := h1.filter_mono (nhdsWithin_mono _ fun x hx => (ne_of_gt hx : x ≠ r))
  obtain ⟨x, h3, h4⟩ := (h2.and (Ioo_mem_nhdsGT hw)).exists
  refine ⟨x, h4, ?_⟩
  rw [slope_def_field, lt_div_iff₀ (by linarith [h4.1])] at h3
  linarith

/-- And where it is below 0, just before. -/
lemma higher_before {f : ℝ → ℝ} {g r w : ℝ} (hg : g < 0) (h : HasDerivAt f g r) (hw : w < r) : ∃ x ∈ Ioo w r, f r < f x := by
  have h1 := (hasDerivAt_iff_tendsto_slope.mp h).eventually (gt_mem_nhds hg)
  have h2 : ∀ᶠ x in 𝓝[<] r, slope f r x < 0 := h1.filter_mono (nhdsWithin_mono _ fun x hx => (ne_of_lt hx : x ≠ r))
  obtain ⟨x, h3, h4⟩ := (h2.and (Ioo_mem_nhdsLT hw)).exists
  refine ⟨x, h4, ?_⟩
  rw [slope_def_field, div_lt_iff_of_neg (by linarith [h4.2])] at h3
  linarith

/-- **Closer to the peak of a cell.** On a cell the function rises and then falls. It is higher at some point after `a` than at `a`, or `a` is the start of the cell; and higher
at some point before `b` than at `b`, or `b` is its end. Then the peak is between `a` and `b`. -/
lemma peak_between {P : ℝ → ℝ} {u v a b m : ℝ} (h : Run.Holds P u v .hill) (ha : a = u ∨ (u ≤ a ∧ ∃ x ∈ Icc u v, a < x ∧ P a < P x))
    (hb : b = v ∨ (b ≤ v ∧ ∃ x ∈ Icc u v, x < b ∧ P b < P x)) (hm : m ∈ Ioo u v) (top : IsLocalMax P m) : m ∈ Icc a b := by
  obtain ⟨m', hm', -, only⟩ := (Run.inside h).1 rfl
  obtain ⟨w, hw, h1, h2⟩ := h
  obtain rfl : m = w := by
    have h3 := only m hm top
    have h4 := only w hw (max_of_turn h1 h2 hw.1 hw.2)
    rw [h3, h4]
  constructor
  · rcases ha with rfl | ⟨h3, x, hx, h4, h5⟩
    · exact hm.1.le
    · by_contra c
      have c := not_le.mp c
      exact absurd (h2 ⟨c.le, h4.le.trans hx.2⟩ ⟨(c.trans h4).le, hx.2⟩ h4) (not_lt.mpr h5.le)
  · rcases hb with rfl | ⟨h3, x, hx, h4, h5⟩
    · exact hm.2.le
    · by_contra c
      have c := not_le.mp c
      exact absurd (h1 ⟨hx.1, (h4.trans c).le⟩ ⟨hx.1.trans h4.le, c.le⟩ h4) (not_lt.mpr h5.le)

/-- **On which side of 1 the peak of a cell is.** On a cell the function rises and then falls. Its slope is above 0 at `a`, or `a` is the start of the cell; and below 0 at `b`,
or `b` is its end. What holds of all points inside the cell from `a` to `b`, such as a sign of `G`, holds at its peak. -/
lemma peak_has {P : ℝ → ℝ} {Q : ℝ → Prop} {u v a b : ℝ} (h : Run.Holds P u v .hill) (ha : a = u ∨ (a ∈ Ico u v ∧ ∃ g, 0 < g ∧ HasDerivAt P g a))
    (hb : b = v ∨ (b ∈ Ioc u v ∧ ∃ g, g < 0 ∧ HasDerivAt P g b)) (all : ∀ s ∈ Icc a b, s ∈ Ioo u v → Q s) : ∀ s ∈ Ioo u v, IsLocalMax P s → Q s := fun s hs hm => by
  refine all s (peak_between h (ha.imp_right ?_) (hb.imp_right ?_) hs hm) hs
  · rintro ⟨h1, g, hg, d⟩
    obtain ⟨x, hx, k⟩ := higher_after hg d h1.2
    exact ⟨h1.1, x, ⟨h1.1.trans hx.1.le, hx.2.le⟩, hx.1, k⟩
  · rintro ⟨h1, g, hg, d⟩
    obtain ⟨x, hx, k⟩ := higher_before hg d h1.1
    exact ⟨h1.2, x, ⟨hx.1.le, hx.2.le.trans h1.2⟩, hx.2, k⟩

section Data

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1)
include H

/-- **The peaks and the profile, over a part of the offsets.** The data are of one of the two kinds of `OneBest`. On an open set `U` of `s` above 0 there is a best scale and
shape at each offset `x1 - 1 / s`; nothing is asked of the others. Then a peak whose offset is there has the best scale and shape of its offset, and the profile has a local
maximum there; and where the profile has one there is a peak. -/
theorem peaks_over_part (K : OneBest rows x1) {U : Set ℝ} (hU : IsOpen U) (pos : ∀ s ∈ U, 0 < s) (best : ∀ s ∈ U, ∃ alpha beta, IsBestAt rows (x1 - 1 / s) alpha beta) :
    (∀ s ∈ U, ∀ alpha beta, IsOffsetPeak rows (x1 - 1 / s) alpha beta → IsLocalMax (offsetProfile rows x1) s) ∧
      ∀ s ∈ U, IsLocalMax (offsetProfile rows x1) s → ∃ alpha beta, IsOffsetPeak rows (x1 - 1 / s) alpha beta := by
  obtain ⟨A, C, hA, hC, conc⟩ := strict_chart H K
  have before : ∀ s : ℝ, 0 < s → x1 - 1 / s < x1 := fun s hs => by have := one_div_pos.mpr hs; linarith
  have ex : ∀ s : ℝ, ∃ t : ℝ × ℝ, s ∈ U → IsBestAt rows (x1 - 1 / s) t.1 t.2 := fun s => by
    by_cases hs : s ∈ U
    · obtain ⟨a, b, h⟩ := best _ hs; exact ⟨(a, b), fun _ => h⟩
    · exact ⟨(0, 0), fun h => absurd h hs⟩
  choose t ht using ex
  set D : Set (ℝ × ℝ) := {q | 0 < q.1 ∧ 0 < q.2} with hD
  have oD : IsOpen D := show IsOpen ({q : ℝ × ℝ | 0 < q.1} ∩ {q | 0 < q.2}) from
    (isOpen_lt continuous_const continuous_fst).inter (isOpen_lt continuous_const continuous_snd)
  set L : ℝ × ℝ → ℝ → ℝ := fun q s => offsetLogLik rows (x1 - 1 / s) q.1 q.2 with hL
  have top : ∀ s, 0 < s → ∀ q ∈ D, IsLocalMax (fun q => L q s) q → ∀ q' ∈ D, q' ≠ q → L q' s < L q s := by
    rintro s hs ⟨a, b⟩ ⟨ha, hb⟩ hm ⟨a', b'⟩ ⟨ha', hb'⟩ hne
    have e := H.after (before s hs)
    have tp : IsTop (rows.map (OffsetRow.less (x1 - 1 / s))) a b := by
      refine ⟨ha, hb, ?_⟩
      filter_upwards [hm, oD.mem_nhds (show (a, b) ∈ D from ⟨ha, hb⟩)] with q h1 h2
      rw [← offsetLogLik_less h2.2 e, ← offsetLogLik_less hb e]; exact h1
    have := top_is_best_of_chart (conc _ (before s hs)) (fun p hp => (hA p hp).2) hC tp a' b' ha' hb' hne
    rw [← offsetLogLik_less hb' e, ← offsetLogLik_less hb e] at this
    exact this
  have tD : ∀ s ∈ U, t s ∈ D := fun s hs => ⟨(ht s hs).1, (ht s hs).2.1⟩
  have high : ∀ s ∈ U, ∀ q ∈ D, L q s ≤ L (t s) s := fun s hs q hq => (ht s hs).2.2 _ _ hq.1 hq.2
  have tmax : ∀ s ∈ U, IsLocalMax (fun q => L q s) (t s) := fun s hs => by
    filter_upwards [oD.mem_nhds (tD s hs)] with q hq using high s hs q hq
  have only : ∀ s ∈ U, ∀ q ∈ D, IsLocalMax (fun q => L q s) q → q = t s := fun s hs q hq hm => by
    by_contra hne
    exact absurd (top s (pos s hs) q hq hm (t s) (tD s hs) (Ne.symm hne)) (not_lt.mpr (high s hs q hq))
  -- the best moves continuously: in the chart first
  have contL : ∀ q ∈ D, ∀ s ∈ U, ContinuousAt (fun p : (ℝ × ℝ) × ℝ => L p.1 p.2) (q, s) := fun q hq s hs => by
    have c1 : ContinuousAt (fun p : (ℝ × ℝ) × ℝ => (x1 - 1 / p.2, p.1.1, p.1.2)) (q, s) := by
      have : ContinuousAt (fun p : (ℝ × ℝ) × ℝ => x1 - 1 / p.2) (q, s) :=
        continuousAt_const.sub (continuousAt_const.div continuousAt_snd (ne_of_gt (pos s hs)))
      exact this.prodMk ((continuous_fst.comp continuous_fst).continuousAt.prodMk (continuous_snd.comp continuous_fst).continuousAt)
    exact ContinuousAt.comp (g := fun p : ℝ × ℝ × ℝ => offsetLogLik rows p.1 p.2.1 p.2.2)
      (f := fun p : (ℝ × ℝ) × ℝ => (x1 - 1 / p.2, p.1.1, p.1.2)) (offset_continuous H ⟨before s (pos s hs), hq.1, hq.2⟩) c1
  set w : ℝ → ℝ × ℝ := fun s => ((t s).2, C (t s).1 (t s).2) with hw
  have back : ∀ s ∈ U, (A (w s), (w s).1) = t s := fun s hs => Prod.ext (hC _ _ (tD s hs).1 (tD s hs).2) rfl
  have eq : ∀ s ∈ U, ∀ p : ℝ × ℝ, 0 < p.1 → logLik (rows.map (OffsetRow.less (x1 - 1 / s))) (A p) p.1 = L (A p, p.1) s := fun s hs p hp =>
    (offsetLogLik_less hp (H.after (before s (pos s hs)))).symm
  have cw : ContinuousOn w U := by
    refine best_moves (C := {p : ℝ × ℝ | 0 < p.1}) (isOpen_lt continuous_const continuous_fst) hU (fun p s => L (A p, p.1) s) ?_ ?_ w
      (fun s hs => (tD s hs).2) ?_
    · intro s hs
      exact (conc _ (before s (pos s hs))).concaveOn.congr fun p hp => eq s hs p hp
    · intro p hp s hs
      have c : ContinuousAt (fun z : (ℝ × ℝ) × ℝ => ((A z.1, z.1.1), z.2)) (p, s) :=
        ((ContinuousAt.comp (g := A) (f := fun z : (ℝ × ℝ) × ℝ => z.1) (hA p hp).2 continuousAt_fst).prodMk
          (continuous_fst.comp continuous_fst).continuousAt).prodMk continuousAt_snd
      exact ContinuousAt.comp (g := fun p : (ℝ × ℝ) × ℝ => L p.1 p.2) (f := fun z : (ℝ × ℝ) × ℝ => ((A z.1, z.1.1), z.2))
        (contL (A p, p.1) ⟨(hA p hp).1, hp⟩ s hs) c
    · intro s hs p hp hne
      show L (A p, p.1) s < L (A (w s), (w s).1) s
      rw [back s hs]
      have hp : 0 < p.1 := hp
      by_cases e : (A p, p.1) = t s
      · -- the same Weibull by another point of the chart: not possible, by strict concavity
        exfalso
        have cc := conc _ (before s (pos s hs))
        have m1 : IsMaxOn (fun p => logLik (rows.map (OffsetRow.less (x1 - 1 / s))) (A p) p.1) {p : ℝ × ℝ | 0 < p.1} p := fun q hq => by
          show logLik _ (A q) q.1 ≤ logLik _ (A p) p.1
          rw [eq s hs q hq, eq s hs p hp, e]; exact high s hs _ ⟨(hA q hq).1, hq⟩
        have m2 : IsMaxOn (fun p => logLik (rows.map (OffsetRow.less (x1 - 1 / s))) (A p) p.1) {p : ℝ × ℝ | 0 < p.1} (w s) := fun q hq => by
          show logLik _ (A q) q.1 ≤ logLik _ (A (w s)) (w s).1
          rw [eq s hs q hq, eq s hs (w s) (tD s hs).2, back s hs]; exact high s hs _ ⟨(hA q hq).1, hq⟩
        exact hne (cc.eq_of_isMaxOn m1 m2 hp (tD s hs).2)
      · exact top s (pos s hs) (t s) (tD s hs) (tmax s hs) _ ⟨(hA p hp).1, hp⟩ e
  have ct : ∀ s ∈ U, ContinuousAt t s := fun s hs => by
    have c1 : ContinuousAt w s := cw.continuousAt (hU.mem_nhds hs)
    have c2 : ContinuousAt (fun s => (A (w s), (w s).1)) s :=
      (ContinuousAt.comp (g := A) (f := w) (hA (w s) (tD s hs).2).2 c1).prodMk (continuousAt_fst.comp c1)
    refine c2.congr ?_
    filter_upwards [hU.mem_nhds hs] with s' hs' using back s' hs'
  -- the profile
  have prof : ∀ s ∈ U, offsetProfile rows x1 s = L (t s) s := fun s hs => by
    unfold offsetProfile
    rw [ite_eq_left (pos s hs)]
    refine le_antisymm (csSup_le ⟨_, (t s).1, (t s).2, (tD s hs).1, (tD s hs).2, rfl⟩ ?_) (le_csSup ⟨L (t s) s, ?_⟩ ⟨(t s).1, (t s).2, (tD s hs).1, (tD s hs).2, rfl⟩)
    · rintro y ⟨a, b, ha, hb, rfl⟩; exact high s hs (a, b) ⟨ha, hb⟩
    · rintro y ⟨a, b, ha, hb, rfl⟩; exact high s hs (a, b) ⟨ha, hb⟩
  refine ⟨fun s hs a b hp => ?_, fun s hs hm => ⟨(t s).1, (t s).2, (tD s hs).1, (tD s hs).2, ?_⟩⟩
  · obtain ⟨ha, hb, hp⟩ := hp
    have c1 : ContinuousAt (fun q : ℝ × ℝ => (x1 - 1 / s, q.1, q.2)) (a, b) := by fun_prop
    have e1 : (a, b) = t s := only s hs (a, b) ⟨ha, hb⟩ (c1.eventually hp)
    have c2 : ContinuousAt (fun s' : ℝ => (x1 - 1 / s', (t s').1, (t s').2)) s :=
      (continuousAt_const.sub (continuousAt_const.div continuousAt_id (pos s hs).ne')).prodMk
        ((continuousAt_fst.comp (ct s hs)).prodMk (continuousAt_snd.comp (ct s hs)))
    rw [ContinuousAt, ← e1] at c2
    filter_upwards [c2.eventually hp, hU.mem_nhds hs] with s' h1 h2
    rw [prof s' h2, prof s hs, ← e1]; exact h1
  · have near : ∀ᶠ p : ℝ × ℝ × ℝ in 𝓝 (x1 - 1 / s, (t s).1, (t s).2), p.1 < x1 ∧ 0 < p.2.1 ∧ 0 < p.2.2 :=
      (isOpen_Weibulls x1).mem_nhds ⟨before s (pos s hs), (tD s hs).1, (tD s hs).2⟩
    have c : ContinuousAt (fun p : ℝ × ℝ × ℝ => 1 / (x1 - p.1)) (x1 - 1 / s, (t s).1, (t s).2) :=
      continuousAt_const.div (continuousAt_const.sub continuousAt_fst) (sub_pos.mpr (before s (pos s hs))).ne'
    have e0 : 1 / (x1 - (x1 - 1 / s)) = s := by rw [sub_sub_cancel, one_div_one_div]
    rw [ContinuousAt, e0] at c
    filter_upwards [near, c.eventually (hm.and (hU.mem_nhds hs))] with p h1 ⟨h2, h3⟩
    have h4 := high _ h3 (p.2.1, p.2.2) h1.2
    simp only [hL, one_div_one_div, sub_sub_cancel] at h4
    have h5 := prof _ h3
    simp only [hL, one_div_one_div, sub_sub_cancel] at h5
    rw [h5, prof s hs] at h2
    exact h4.trans h2

/-- **The count with late entry (Theorem 11b (a)).** The data are failures at known ages and units still running, some of which may have entered late (`hf`), with a failure among
them (`hd`), and no window has an end; `x1` is the first failure. The offsets before `x1` are `x1 - 1 / s` for `s` above 0, and this range is cut into cells from `e i` to `e (i +
1)`, `i < n`, with `e 0 = 0`, and a last stretch from `e n` on. A cell is one of two kinds:

* `k i = none`: the number `offsetGap` is below 0 all over it, its ends among them (`far_low` and `near_low` show it). Nothing else is asked, not even that there is a best scale
  and shape;
* `k i = some r`: there is a best scale and shape at each offset of it, and the profile rises, falls, rises and then falls, or falls and then rises (`r`), as Theorem 8 shows it.

The last stretch is of the first kind, as it is in the package, or the profile rises or falls all over it. On a cell on which the profile rises and then falls it is known on
which side of 0 `offsetGap` is at the peak: `keep i` says that it is above 0. The same at a border before which the profile rises and after which it falls (`keep'`); where the
signs agree wherever two cells of the second kind meet there is no such border.

Then the peaks with an offset before `x1` and a shape of 1 or more are exactly as many as the cells on which the profile rises and then falls that have `keep`, and the borders
that have `keep'`. And each of these peaks has a shape above 1, and its offset is on such a cell, or at such a border. -/
theorem late_peaks_counted (hf : ∀ row ∈ rows, row.Followed) (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)
    (e : ℕ → ℝ) (e0 : e 0 = 0) (k : ℕ → Option Run) {n : ℕ} (order : ∀ i < n, e i < e (i + 1))
    (low : ∀ i < n, k i = none → ∀ s ∈ Icc (e i) (e (i + 1)), 0 < s → offsetGap rows (x1 - 1 / s) < 0)
    (best : ∀ i < n, k i ≠ none → ∀ s ∈ Icc (e i) (e (i + 1)), 0 < s → ∃ alpha beta, IsBestAt rows (x1 - 1 / s) alpha beta)
    (cells : ∀ i < n, ∀ r, k i = some r → r.Holds (offsetProfile rows x1) (e i) (e (i + 1)))
    (last : (k n = none ∧ ∀ s, e n ≤ s → 0 < s → offsetGap rows (x1 - 1 / s) < 0) ∨
      ((∀ s, e n ≤ s → 0 < s → ∃ alpha beta, IsBestAt rows (x1 - 1 / s) alpha beta) ∧
        ((k n = some .rises ∧ StrictMonoOn (offsetProfile rows x1) (Ici (e n))) ∨ (k n = some .falls ∧ StrictAntiOn (offsetProfile rows x1) (Ici (e n))))))
    (keep keep' : ℕ → Prop)
    (side : ∀ i < n, k i = some .hill → ∀ s ∈ Ioo (e i) (e (i + 1)), IsLocalMax (offsetProfile rows x1) s →
      (keep i ∧ 0 < offsetGap rows (x1 - 1 / s)) ∨ (¬keep i ∧ offsetGap rows (x1 - 1 / s) < 0))
    (side' : ∀ i < n, ∀ r r', k i = some r → k (i + 1) = some r' → r.endsUp → ¬r'.startsUp →
      (keep' i ∧ 0 < offsetGap rows (x1 - 1 / e (i + 1))) ∨ (¬keep' i ∧ offsetGap rows (x1 - 1 / e (i + 1)) < 0)) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ 1 ≤ p.2.2}.encard = {i | i < n ∧ k i = some .hill ∧ keep i}.encard +
      {i | i < n ∧ (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ keep' i}.encard ∧
    ∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta → 1 ≤ beta → 1 < beta ∧
      ((∃ i < n, k i = some .hill ∧ keep i ∧ 1 / (x1 - gamma) ∈ Ioo (e i) (e (i + 1))) ∨
        ∃ i < n, (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ keep' i ∧ 1 / (x1 - gamma) = e (i + 1)) := by
  classical
  set G : ℝ → ℝ := fun s => offsetGap rows (x1 - 1 / s) with hG
  have h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x := fun row hrow x e => by
    have := H.first row hrow
    unfold OffsetRow.knownBy at this; rw [e] at this
    exact WithTop.coe_le_coe.mp this
  have before : ∀ s : ℝ, 0 < s → x1 - 1 / s < x1 := fun s hs => by have := one_div_pos.mpr hs; linarith
  have below : ∀ s : ℝ, 0 < s → ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 - 1 / s < x := fun s hs row hrow x e => (before s hs).trans_le (h1 row hrow x e)
  -- the cells on which no peak counts are closed
  set Z : Set ℝ := (⋃ i ∈ (Finset.range n).filter (fun i => k i = none), Icc (e i) (e (i + 1))) ∪ {s | k n = none ∧ e n ≤ s} with hZ
  have cZ : IsClosed Z := by
    refine (isClosed_biUnion_finset fun i _ => isClosed_Icc).union ?_
    by_cases c : k n = none
    · simp only [c, true_and]; exact isClosed_Ici
    · simp [c]
  have inZ : ∀ s ∈ Z, 0 < s → G s < 0 := fun s hs h0 => by
    rcases hs with hs | ⟨h2, h3⟩
    · simp only [Finset.mem_filter, Finset.mem_range, mem_iUnion] at hs
      obtain ⟨i, ⟨hi, hk⟩, hs⟩ := hs
      exact low i hi hk s hs h0
    · rcases last with ⟨-, h4⟩ | ⟨-, ⟨h4, -⟩ | ⟨h4, -⟩⟩
      · exact h4 s h3 h0
      · rw [h4] at h2; cases h2
      · rw [h4] at h2; cases h2
  have find : ∀ s, 0 < s → ∀ j, s ≤ e j → ∃ i < j, s ∈ Icc (e i) (e (i + 1)) := fun s h0 j => by
    induction j with
    | zero => intro hj; rw [e0] at hj; exact absurd h0 (not_lt.mpr hj)
    | succ j ih =>
      intro hj
      rcases le_or_gt s (e j) with c | c
      · obtain ⟨i, hi, k⟩ := ih c
        exact ⟨i, by omega, k⟩
      · exact ⟨j, by omega, c.le, hj⟩
  set U : Set ℝ := Ioi 0 ∩ Zᶜ with hU
  have oU : IsOpen U := isOpen_Ioi.inter cZ.isOpen_compl
  have bU : ∀ s ∈ U, ∃ alpha beta, IsBestAt rows (x1 - 1 / s) alpha beta := fun s hs => by
    obtain ⟨h0, hz⟩ := hs
    have h0 : 0 < s := h0
    have hz : s ∉ Z := hz
    rcases le_or_gt s (e n) with c | c
    · obtain ⟨i, hi, hs⟩ := find s h0 n c
      refine best i hi (fun hk => hz (Or.inl ?_)) s hs h0
      simp only [Finset.mem_filter, Finset.mem_range, mem_iUnion]
      exact ⟨i, ⟨hi, hk⟩, hs⟩
    · rcases last with ⟨h2, -⟩ | ⟨h2, -⟩
      · exact absurd (Or.inr ⟨h2, c.le⟩) hz
      · exact h2 s c.le h0
  obtain ⟨there, back⟩ := peaks_over_part H (Or.inr ⟨hf, hd⟩) oU (fun s hs => hs.1) bU
  have one : ∀ s, 0 < s → ∀ a b, IsOffsetPeak rows (x1 - 1 / s) a b → ((1 < b ↔ 0 < G s) ∧ (b < 1 ↔ G s < 0)) ∧
      ∀ a' b', 0 < a' → 0 < b' → (a', b') ≠ (a, b) → offsetLogLik rows (x1 - 1 / s) a' b' < offsetLogLik rows (x1 - 1 / s) a b := fun s hs a b hp =>
    offset_peak_side H.legal hf hd (below s hs) hp
  -- the count of the profile
  have count := runs_counted_some (P := offsetProfile rows x1) (Q := fun s => 0 < G s) e k order cells
    (fun i hi hk s hs h0 => (low i hi hk s hs (e0 ▸ h0)).not_gt)
    (by
      rcases last with ⟨h2, h3⟩ | ⟨-, h2⟩
      · exact Or.inl ⟨h2, fun s hs h0 => (h3 s hs (e0 ▸ h0)).not_gt⟩
      · exact Or.inr h2) keep
    (fun i hi hk s hs hm => by
      rcases side i hi hk s hs hm with ⟨h2, h3⟩ | ⟨h2, h3⟩
      · exact ⟨fun _ => h2, fun _ => h3⟩
      · exact ⟨fun h4 => absurd h4 h3.not_gt, fun h4 => absurd h4 h2⟩)
  have eB : {i | i < n ∧ (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ 0 < G (e (i + 1))} =
      {i | i < n ∧ (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ keep' i} := by
    ext i
    refine and_congr_right fun hi => and_congr_right fun ⟨r, r', h2, h3, h4, h5⟩ => ?_
    rcases side' i hi r r' h2 h3 h4 h5 with ⟨h6, h7⟩ | ⟨h6, h7⟩
    · exact ⟨fun _ => h6, fun _ => h7⟩
    · exact ⟨fun h8 => absurd h8 h7.not_gt, fun h8 => absurd h8 h6⟩
  simp only [e0, eB] at count
  rw [← count]
  -- a local maximum of the profile that is not on a cell of the first kind has a side
  have sided : ∀ s, 0 < s → s ∉ Z → IsLocalMax (offsetProfile rows x1) s → G s < 0 ∨ (0 < G s ∧
      ((∃ i < n, k i = some .hill ∧ keep i ∧ s ∈ Ioo (e i) (e (i + 1))) ∨
        ∃ i < n, (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ keep' i ∧ s = e (i + 1))) := fun s h0 hz hm => by
    have some_of : ∀ i < n, s ∈ Icc (e i) (e (i + 1)) → ∃ r, k i = some r := fun i hi hs => Option.ne_none_iff_exists'.mp fun hk => hz (Or.inl (by
      simp only [Finset.mem_filter, Finset.mem_range, mem_iUnion]; exact ⟨i, ⟨hi, hk⟩, hs⟩))
    have tail : ∀ r, k n = some r → ∀ s, e n < s → r.Holds (offsetProfile rows x1) (e n) s ∧ r ≠ .hill := fun r hr s hs => by
      rcases last with ⟨h1, -⟩ | ⟨-, ⟨h1, h2⟩ | ⟨h1, h2⟩⟩ <;> rw [h1] at hr
      · cases hr
      · obtain rfl := (Option.some.inj hr).symm
        exact ⟨h2.mono Icc_subset_Ici_self, by decide⟩
      · obtain rfl := (Option.some.inj hr).symm
        exact ⟨h2.mono Icc_subset_Ici_self, by decide⟩
    have some_last : e n ≤ s → ∃ r, k n = some r := fun hs => Option.ne_none_iff_exists'.mp fun hk => hz (Or.inr ⟨hk, hs⟩)
    rcases le_or_gt s (e n) with c | c
    · obtain ⟨i, hi, hs⟩ := find s h0 n c
      have hi1 : e i < s ∨ s = e i := hs.1.lt_or_eq.imp id Eq.symm
      -- so it is inside a cell or at its end
      obtain ⟨i, hi, hs1, hs2⟩ : ∃ i < n, e i < s ∧ s ≤ e (i + 1) := by
        rcases hi1 with h2 | h2
        · exact ⟨i, hi, h2, hs.2⟩
        · cases i with
          | zero => rw [e0] at h2; exact absurd h0 (by rw [h2]; exact lt_irrefl _)
          | succ i => exact ⟨i, by omega, by rw [h2]; exact order i (by omega), h2.le⟩
      obtain ⟨r, hr⟩ := some_of i hi ⟨hs1.le, hs2⟩
      rcases hs2.lt_or_eq with h2 | rfl
      · have hk : r = .hill := by by_contra c; exact (Run.inside (cells i hi r hr)).2 c s ⟨hs1, h2⟩ hm
        subst hk
        rcases side i hi hr s ⟨hs1, h2⟩ hm with ⟨h4, h3⟩ | ⟨-, h3⟩
        · exact Or.inr ⟨h3, Or.inl ⟨i, hi, hr, h4, hs1, h2⟩⟩
        · exact Or.inl h3
      · obtain ⟨r', w, hr', hw, hh⟩ : ∃ r' w, k (i + 1) = some r' ∧ e (i + 1) < w ∧ r'.Holds (offsetProfile rows x1) (e (i + 1)) w := by
          rcases Nat.lt_or_ge (i + 1) n with c | c
          · obtain ⟨r', hr'⟩ := some_of _ c ⟨le_rfl, (order _ c).le⟩
            exact ⟨r', _, hr', order _ c, cells _ c r' hr'⟩
          · obtain rfl : i + 1 = n := by omega
            obtain ⟨r', hr'⟩ := some_last le_rfl
            exact ⟨r', e (i + 1) + 1, hr', by linarith, (tail r' hr' _ (by linarith)).1⟩
        obtain ⟨h3, h4⟩ := (Run.border (cells i hi r hr) hh (order i hi) hw).mp hm
        rcases side' i hi r r' hr hr' h3 h4 with ⟨h6, h5⟩ | ⟨-, h5⟩
        · exact Or.inr ⟨h5, Or.inr ⟨i, hi, ⟨r, r', hr, hr', h3, h4⟩, h6, rfl⟩⟩
        · exact Or.inl h5
    · obtain ⟨r, hr⟩ := some_last c.le
      obtain ⟨t1, t2⟩ := tail r hr (s + 1) (by linarith)
      exact absurd hm ((Run.inside t1).2 t2 s ⟨c, by linarith⟩)
  -- what a peak with a shape of 1 or more is
  have found : ∀ g a b, g < x1 → IsOffsetPeak rows g a b → 1 ≤ b → 1 / (x1 - g) ∉ Z ∧ IsLocalMax (offsetProfile rows x1) (1 / (x1 - g)) ∧ 0 < G (1 / (x1 - g)) ∧ 1 < b ∧
      ((∃ i < n, k i = some .hill ∧ keep i ∧ 1 / (x1 - g) ∈ Ioo (e i) (e (i + 1))) ∨
        ∃ i < n, (∃ r r', k i = some r ∧ k (i + 1) = some r' ∧ r.endsUp ∧ ¬r'.startsUp) ∧ keep' i ∧ 1 / (x1 - g) = e (i + 1)) := fun g a b hg hp hb => by
    have h0 : 0 < 1 / (x1 - g) := one_div_pos.mpr (by linarith)
    have eg : g = x1 - 1 / (1 / (x1 - g)) := by rw [one_div_one_div, sub_sub_cancel]
    set s := 1 / (x1 - g) with hs
    rw [eg] at hp
    obtain ⟨⟨o1, o2⟩, -⟩ := one s h0 a b hp
    have hz : s ∉ Z := fun hz => absurd (o2.mpr (inZ s hz h0)) (not_lt.mpr hb)
    have hm := there s ⟨h0, hz⟩ a b hp
    rcases sided s h0 hz hm with h | ⟨h2, h3⟩
    · exact absurd (o2.mpr h) (not_lt.mpr hb)
    · exact ⟨hz, hm, h2, o1.mpr h2, h3⟩
  refine ⟨?_, fun g a b hg hp hb => (found g a b hg hp hb).2.2.2⟩
  -- from the peaks to `s`, and back
  have key : (fun p : ℝ × ℝ × ℝ => 1 / (x1 - p.1)) '' {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ 1 ≤ p.2.2} =
      {s | 0 < s ∧ IsLocalMax (offsetProfile rows x1) s ∧ 0 < G s} := by
    ext s
    constructor
    · rintro ⟨⟨g, a, b⟩, ⟨hg, hp, hb⟩, rfl⟩
      obtain ⟨-, h2, h3, -⟩ := found g a b hg hp hb
      exact ⟨one_div_pos.mpr (sub_pos.mpr hg), h2, h3⟩
    · rintro ⟨h0, hm, hq⟩
      have hz : s ∉ Z := fun hz => absurd hq (inZ s hz h0).not_gt
      obtain ⟨a, b, hp⟩ := back s ⟨h0, hz⟩ hm
      refine ⟨(x1 - 1 / s, a, b), ⟨before s h0, hp, ((one s h0 a b hp).1.1.mpr hq).le⟩, ?_⟩
      simp only [sub_sub_cancel, one_div_one_div]
  have inj : InjOn (fun p : ℝ × ℝ × ℝ => 1 / (x1 - p.1)) {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ 1 ≤ p.2.2} := by
    rintro ⟨g, a, b⟩ ⟨hg, hp, -⟩ ⟨g', a', b'⟩ ⟨hg', hp', -⟩ h
    simp only [one_div, inv_inj, sub_right_inj] at h hg hp hg' hp'
    subst h
    have eg : g = x1 - 1 / (1 / (x1 - g)) := by rw [one_div_one_div, sub_sub_cancel]
    have h0 : 0 < 1 / (x1 - g) := one_div_pos.mpr (by linarith)
    rw [eg] at hp hp'
    by_contra hne
    have hne' : (a', b') ≠ (a, b) := fun h => hne (by rw [(Prod.mk.inj h).1, (Prod.mk.inj h).2])
    have k1 := (one _ h0 a b hp).2 a' b' hp'.1 hp'.2.1 hne'
    have k2 := (one _ h0 a' b' hp').2 a b hp.1 hp.2.1 hne'.symm
    exact absurd k1 k2.not_gt
  rw [← key, inj.encard_image]

end Data

/-! ## The Gumbels and the Exponentials, where all units entered late -/

/-- The hazard summed up over the time watched is at least that of the tangent of `e ^ (b d)` at any `m`. -/
lemma exp_above_tangent {b m d1 d2 : ℝ} (hb : 0 < b) (hd : d1 ≤ d2) :
    b * exp (b * m) * ((d2 - d1) + b * ((d2 ^ 2 / 2 - d1 ^ 2 / 2) - m * (d2 - d1))) ≤ exp (b * d2) - exp (b * d1) := by
  set f : ℝ → ℝ := fun d => exp (b * d) - b * exp (b * m) * (d + b * (d ^ 2 / 2 - m * d)) with hf
  have der : ∀ d, HasDerivAt f (b * exp (b * d) - b * exp (b * m) * (1 + b * (d - m))) d := fun d => by
    have k1 : HasDerivAt (fun d : ℝ => exp (b * d)) (b * exp (b * d)) d := by
      have := ((hasDerivAt_id d).const_mul b).exp
      refine this.congr_deriv ?_; simp only [id]; ring
    have k2 : HasDerivAt (fun d : ℝ => d + b * (d ^ 2 / 2 - m * d)) (1 + b * (d - m)) d := by
      refine ((hasDerivAt_id d).add ((((hasDerivAt_id d).pow 2).div_const 2).sub ((hasDerivAt_id d).const_mul m) |>.const_mul b)).congr_deriv ?_
      simp only [id]; ring
    exact k1.sub (k2.const_mul _)
  have mono : Monotone f := monotone_of_deriv_nonneg (fun d => (der d).differentiableAt) fun d => by
    rw [(der d).deriv]
    have k := add_one_le_exp (b * (d - m))
    have e : exp (b * d) = exp (b * m) * exp (b * (d - m)) := by rw [← exp_add]; congr 1; ring
    rw [e]
    have := mul_le_mul_of_nonneg_left k (mul_pos hb (exp_pos (b * m))).le
    linarith
  have := mono hd
  simp only [hf] at this
  linarith

section Gumbels

variable {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
include h hf

lemma entry_le {row : OffsetRow} (hrow : row ∈ rows) : row.l ≤ row.seenTo := by
  have hl := (h row hrow).2
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e
  · exact hl.1.le
  · exact hl.1

omit hf in
/-- The time watched after the first failure is above 0. -/
lemma watched_after_pos (hf : ∀ row ∈ rows, row.Followed) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) : 0 < (rows.map (OffsetRow.watchedAfter x1)).sum := by
  have form : ∀ row ∈ rows, row.watchedAfter x1 = row.n * since (fun t => max (t - x1) 0) row.l row.seenTo := fun row hrow => by
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e <;> rfl
  have w0 : ∀ row ∈ rows, 0 ≤ row.watchedAfter x1 := fun row hrow => by
    rw [form row hrow]
    refine mul_nonneg (h row hrow).1.le ?_
    have := entry_le h hf hrow
    unfold since
    generalize row.l = l at this
    induction l with
    | bot => simp [entryHaz]
    | coe l => exact sub_nonneg.mpr (max_le_max (by linarith [WithBot.coe_le_coe.mp this]) le_rfl)
  obtain ⟨r2, hr2, t, ht, hl, e⟩ := hw
  have h2 := List.single_le_sum (l := rows.map (OffsetRow.watchedAfter x1)) (by
    intro y hy
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    exact w0 row hrow) _ (List.mem_map_of_mem hr2)
  refine lt_of_lt_of_le ?_ h2
  rw [form r2 hr2]
  have e2 : r2.seenTo = t := by
    obtain ⟨-, x, e' | e'⟩ := hf r2 hr2 <;> rcases e with e | e | ⟨b, e⟩ <;> rw [e'] at e <;> cases e <;> simp only [OffsetRow.seenTo, e']
  rw [e2]
  refine mul_pos (h r2 hr2).1 ?_
  unfold since
  generalize r2.l = l at hl
  induction l with
  | bot => simp only [entryHaz, sub_zero]; exact lt_max_of_lt_left (by linarith)
  | coe l =>
    have := WithBot.coe_lt_coe.mp hl
    exact sub_pos.mpr (lt_max_of_lt_left (max_lt (by linarith) (by linarith)))

/-- **Where `G` is below 0 at `s = 0` the Gumbels are no higher than the Exponentials** (the last sentence of Theorem 11a). The data are failures at known ages and units still
running that all entered late (`late`), and no window has an end. The first failure is at `x1`, and some unit was watched after it. `farNumber rows x1 0` is `G` at the end of the
far chart: the mean age of the failures less the mean age over all the time that the units were watched. If it is below 0, or 0, no Gumbel has a log-likelihood above that of the
best Exponential with an offset of `x1` or earlier. (With a unit that was there from the start this mean has no limit from below, and nothing is claimed.) -/
theorem gumbels_below_exponentials (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t)
    (late : ∀ row ∈ rows, row.l ≠ ⊥) (hG : farNumber rows x1 0 ≤ 0) {mu sigma : ℝ} (hs : 0 < sigma) : lawLogLik rows (gumbel mu sigma) ≤ bestExponential rows x1 := by
  have hR := failed_pos h hd
  have hS := watched_after_pos h hf hw
  -- each entry is an age
  have entry : ∀ row ∈ rows, ∃ p : ℝ, row.l = p ∧ p ≤ row.seenTo := fun row hrow => by
    obtain ⟨p, hp⟩ := WithBot.ne_bot_iff_exists.mp (late row hrow)
    refine ⟨p, hp.symm, ?_⟩
    have := entry_le h hf hrow
    rw [← hp] at this; exact WithBot.coe_le_coe.mp this
  set R := (rows.map OffsetRow.failed).sum with hRd
  set S := (rows.map (OffsetRow.watchedAfter x1)).sum with hSd
  set T := ageSum rows (fun t => farTime 0 (t - x1)) (fun t => farTime 0 (t - x1)) (-(1 / 0)) with hTd
  set A := ageSum rows (fun t => farArea 0 (t - x1)) (fun t => farArea 0 (t - x1)) (1 / 0 ^ 2) with hAd
  set Y := (rows.map fun row => row.failed * farAge 0 (row.seenTo - x1)).sum with hYd
  have t0 : ∀ d, farTime 0 d = d := fun d => by simp [farTime]
  have a0 : ∀ d, farArea 0 d = d ^ 2 / 2 := fun d => by simp [farArea]
  have y0 : ∀ d, farAge 0 d = d := fun d => by simp [farAge]
  have hST : S ≤ T := by
    rw [hSd, hTd]
    unfold ageSum
    refine List.sum_le_sum fun row hrow => ?_
    obtain ⟨p, hp, hpx⟩ := entry row hrow
    have hn := (h row hrow).1
    have form : row.watchedAfter x1 = row.n * since (fun t => max (t - x1) 0) row.l row.seenTo := by
      obtain ⟨seen, l, r, n⟩ := row
      obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e <;> rfl
    rw [form, hp]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    simp only [since, entryHaz, entryAt, t0]
    rcases max_cases (row.seenTo - x1) 0 with ⟨h1, _⟩ | ⟨h1, _⟩ <;> rcases max_cases (p - x1) 0 with ⟨h2, _⟩ | ⟨h2, _⟩ <;> rw [h1, h2] <;> linarith
  have hT : 0 < T := hS.trans_le hST
  set m := A / T with hm
  have hYm : Y ≤ R * m := by
    have k : Y / R - A / T ≤ 0 := hG
    have k : Y / R ≤ m := by linarith
    rw [div_le_iff₀ hR] at k; linarith
  set b := 1 / sigma with hbd
  have hb : 0 < b := by positivity
  set C := exp (b * (x1 - mu)) with hC
  have hC0 : 0 < C := exp_pos _
  -- the hazard over the time watched
  have total : (C * b * exp (b * m)) * T ≤ (rows.map fun row => row.n * since (fun t => exp ((t - mu) / sigma)) row.l row.seenTo).sum := by
    have e1 : (C * b * exp (b * m)) * T = (rows.map fun row => row.n * (C * (b * exp (b * m) * ((farTime 0 (row.seenTo - x1) - entryAt (fun t => farTime 0 (t - x1)) (-(1 / 0)) row.l) +
        b * ((farArea 0 (row.seenTo - x1) - entryAt (fun t => farArea 0 (t - x1)) (1 / 0 ^ 2) row.l) - m * (farTime 0 (row.seenTo - x1) - entryAt (fun t => farTime 0 (t - x1))
            (-(1 / 0)) row.l)))))).sum := by
      have split : ∀ row : OffsetRow, row.n * (C * (b * exp (b * m) * ((farTime 0 (row.seenTo - x1) - entryAt (fun t => farTime 0 (t - x1)) (-(1 / 0)) row.l) +
        b * ((farArea 0 (row.seenTo - x1) - entryAt (fun t => farArea 0 (t - x1)) (1 / 0 ^ 2) row.l) - m * (farTime 0 (row.seenTo - x1) - entryAt (fun t => farTime 0 (t - x1))
            (-(1 / 0)) row.l))))) =
          (C * b * exp (b * m) * (1 - b * m)) * (row.n * (farTime 0 (row.seenTo - x1) - entryAt (fun t => farTime 0 (t - x1)) (-(1 / 0)) row.l)) +
            (C * b * exp (b * m) * b) * (row.n * (farArea 0 (row.seenTo - x1) - entryAt (fun t => farArea 0 (t - x1)) (1 / 0 ^ 2) row.l)) := fun row => by ring
      simp only [split]
      rw [List.sum_map_add, List.sum_map_mul_left, List.sum_map_mul_left]
      have e2 : m * T = A := div_mul_cancel₀ _ hT.ne'
      show _ = C * b * exp (b * m) * (1 - b * m) * T + C * b * exp (b * m) * b * A
      rw [← e2]; ring
    rw [e1]
    refine List.sum_le_sum fun row hrow => mul_le_mul_of_nonneg_left ?_ (h row hrow).1.le
    obtain ⟨p, hp, hpx⟩ := entry row hrow
    rw [hp]
    simp only [since, entryHaz, entryAt, t0, a0]
    have k := exp_above_tangent (m := m) hb (sub_le_sub_right hpx x1)
    have e3 : ∀ t, exp ((t - mu) / sigma) = C * exp (b * (t - x1)) := fun t => by
      rw [hC, ← exp_add, hbd]; congr 1; field_simp; ring
    rw [e3, e3, ← mul_sub]
    exact mul_le_mul_of_nonneg_left k hC0.le
  -- the log-likelihood
  have value : lawLogLik rows (gumbel mu sigma) = R * (log C + log b) + b * Y - (rows.map fun row => row.n * since (fun t => exp ((t - mu) / sigma)) row.l row.seenTo).sum := by
    rw [hYd, hRd, ← List.sum_map_mul_right, ← List.sum_map_mul_left, ← List.sum_map_add, ← sum_minus]
    unfold lawLogLik
    congr 1
    refine List.map_congr_left fun row hrow => ?_
    rw [gumbel_value (h row hrow) (hf row hrow).1 hs]
    obtain ⟨seen, l, r, n⟩ := row
    have e4 : log b = -log sigma := by rw [hbd, one_div, log_inv]
    obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e <;> simp only [OffsetRow.value, OffsetRow.failed, OffsetRow.seenTo, y0]
    · rw [hC, log_exp, e4, hbd]; field_simp; ring
    · ring
  set w := C * b * exp (b * m) with hwd
  have hw0 : 0 < w := by positivity
  have lw : log w = log C + log b + b * m := by rw [hwd, log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_exp (b * m)]
  rw [value]
  have k1 : R * (log C + log b) + b * Y ≤ R * log w := by rw [lw]; nlinarith
  have k2 : R * log w - w * T ≤ R * (log (R / T) - 1) := by
    have k := log_le_sub_one_of_pos (x := w * T / R) (by positivity)
    rw [log_div (by positivity) hR.ne', log_mul hw0.ne' hT.ne'] at k
    have k3 := mul_le_mul_of_nonneg_left k hR.le
    have e1 : R * (w * T / R - 1) = w * T - R := by field_simp
    rw [e1] at k3
    rw [log_div hR.ne' hT.ne']; linarith
  have k3 : R * (log (R / T) - 1) ≤ R * (log (R / S) - 1) := by
    refine mul_le_mul_of_nonneg_left (sub_le_sub_right (log_le_log (by positivity) ?_) 1) hR.le
    exact div_le_div_of_nonneg_left hR.le hS hST
  unfold bestExponential
  rw [← hRd, ← hSd]
  linarith

/-- **Theorem 11a with late entry where `G` is below 0 at `s = 0`: the Gumbels need not be looked at.** The data are as in `gumbels_below_exponentials`, with a failure at `x1`
itself. A number `c` that no peak with a shape above 1 is above, and that is at least the height of the best Exponential, is one that no Weibull with an offset before `x1` and a
shape of 1 or more is above. -/
theorem offset_guarantee_late (hx : ∃ row ∈ rows, row.seen = .failedAt x1) (h1 : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x) (hw : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t)
    (late : ∀ row ∈ rows, row.l ≠ ⊥) (hG : farNumber rows x1 0 ≤ 0) {c : ℝ}
    (hpeak : ∀ gamma alpha beta, gamma < x1 → 1 < beta → IsOffsetPeak rows gamma alpha beta → offsetLogLik rows gamma alpha beta ≤ c) (hexp : bestExponential rows x1 ≤ c) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ c :=
  offset_guarantee_followed h (fun row hrow => (hf row hrow).1) (fun row hrow => by obtain ⟨-, x, e⟩ := hf row hrow; exact ⟨x, e⟩) h1 hx hw hpeak hexp
    fun _ _ hs => (gumbels_below_exponentials h hf (by obtain ⟨row, hrow, e⟩ := hx; exact ⟨row, hrow, x1, e⟩) hw late hG hs).trans hexp

end Gumbels

/-! ## The best Exponential where there are units found failed by an age or between two -/

/-- What a unit watched from the start adds for the Exponential with the offset `k` and the rate `b`, by its hazard. -/
noncomputable def OffsetRow.expValue (k b : ℝ) (row : OffsetRow) : ℝ := row.value (fun _ => log b) (since (fun t => b * max (t - k) 0) ⊥)

/-- Its slope in the rate `b` with the offset held at `k`. -/
noncomputable def OffsetRow.expAlong (k b : ℝ) (row : OffsetRow) : ℝ :=
  row.n * match row.seen with
    | .failedAt x => 1 / b - (x - k)
    | .running x => -max (x - k) 0
    | .failedBy q => (q - k) / (exp (b * (q - k)) - 1)
    | .failedBetween p q => -max (p - k) 0 + (q - k - max (p - k) 0) / (exp (b * (q - k - max (p - k) 0)) - 1)

open Classical in
/-- Its slope in `m = b k` with the rate held, where `after x` says that the age `x` is after the offset. Towards an earlier offset the age `k` itself is, towards a later one it
is not. -/
noncomputable def OffsetRow.expSide (after : ℝ → Prop) (k b : ℝ) (row : OffsetRow) : ℝ :=
  row.n * match row.seen with
    | .failedAt _ => 1
    | .running x => if after x then 1 else 0
    | .failedBy q => -(1 / (exp (b * (q - k)) - 1))
    | .failedBetween p q => if after p then 1 else -(1 / (exp (b * (q - k)) - 1))

/-- The three summed up over the rows: `E`, and `M` on the side of the earlier offsets and on that of the later ones. -/
noncomputable def expE (rows : List OffsetRow) (k b : ℝ) : ℝ := (rows.map (OffsetRow.expAlong k b)).sum
noncomputable def expEarlier (rows : List OffsetRow) (k b : ℝ) : ℝ := (rows.map (OffsetRow.expSide (fun x => k ≤ x) k b)).sum
noncomputable def expLater (rows : List OffsetRow) (k b : ℝ) : ℝ := (rows.map (OffsetRow.expSide (fun x => k < x) k b)).sum

/-- The offset can be the age of a failure, but has to be before the end of a range. -/
def OffsetRow.UpTo (k : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .failedAt x => k ≤ x
  | .running _ => True
  | .failedBy q => k < q
  | .failedBetween _ q => k < q

lemma OffsetRow.After.upTo {row : OffsetRow} {k : ℝ} (h : row.After k) : row.UpTo k := by
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | failedAt x => exact (WithTop.coe_lt_coe.mp h).le
  | running x => trivial
  | failedBy x => exact WithTop.coe_lt_coe.mp h
  | failedBetween a b => exact WithTop.coe_lt_coe.mp h

lemma up_to_before {row : OffsetRow} {k k' : ℝ} (h : row.UpTo k) (hk : k' ≤ k) : row.UpTo k' := by
  unfold OffsetRow.UpTo at h ⊢
  revert h
  cases row.seen <;> intro h
  · exact hk.trans h
  · trivial
  · exact lt_of_le_of_lt hk h
  · exact lt_of_le_of_lt hk h

lemma exp_value_is {row : OffsetRow} {k b : ℝ} (h : row.Legal) (hl : row.l = ⊥) (hr : row.r = ⊤) (hk : row.UpTo k) (hb : 0 < b) :
    row.logLik (offsetExponential k b) = row.expValue k b := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  obtain ⟨-, h⟩ := h
  refine logLik_hazard hr (fun t => ?_) ?_ ?_ ?_
  · simp only [offsetExponential]
    split_ifs with ht
    · rw [max_eq_right (by linarith)]; simp
    · rw [max_eq_left (by linarith)]
  · intro x hx
    obtain rfl : seen = .failedAt x := hx
    have hk : k ≤ x := hk
    simp only [offsetExponential, not_lt.mpr hk, ite_false]
    rw [max_eq_left (by linarith), exp_log hb]
  · intro x hx
    obtain rfl : seen = .failedBy x := hx
    have hk : k < x := hk
    simp only [since, entryHaz, sub_zero]
    rw [max_eq_left (by linarith)]
    exact mul_pos hb (by linarith)
  · intro p q hx
    obtain rfl : seen = .failedBetween p q := hx
    have hk : k < q := hk
    exact mul_lt_mul_of_pos_left (lt_max_of_lt_left (max_lt (by linarith [h.2.1]) (by linarith))) hb

lemma expm1_above {v : ℝ} (hv : 0 < v) : 0 < exp v - 1 := by linarith [add_one_lt_exp hv.ne']

/-- The log of the chance to fail within a hazard `v` lies below its tangents. -/
lemma log_chance_tangent {v w : ℝ} (hv : 0 < v) (hw : 0 < w) : log (1 - exp (-w)) ≤ log (1 - exp (-v)) + (w - v) / (exp v - 1) := by
  have h1 : 0 < exp v - 1 := by linarith [add_one_lt_exp hv.ne']
  have h2 : ∀ {v : ℝ}, 0 < v → 0 < 1 - exp (-v) := fun hv => by have := exp_lt_one_iff.mpr (neg_lt_zero.mpr hv); linarith
  have k := log_le_sub_one_of_pos (div_pos (h2 hw) (h2 hv))
  rw [log_div (h2 hw).ne' (h2 hv).ne'] at k
  have e : (1 - exp (-w)) / (1 - exp (-v)) - 1 = (1 - exp (-(w - v))) / (exp v - 1) := by
    have h3 := (h2 hv).ne'
    have e1 : exp (-w) = exp (-(w - v)) * exp (-v) := by rw [← exp_add]; congr 1; ring
    have e2 : exp v - 1 = (1 - exp (-v)) / exp (-v) := by rw [eq_div_iff (exp_pos _).ne', sub_mul, ← exp_add]; simp
    rw [e2, e1]
    have := (exp_pos (-v)).ne'
    field_simp; ring
  have k2 : (1 - exp (-(w - v))) / (exp v - 1) ≤ (w - v) / (exp v - 1) :=
    div_le_div_of_nonneg_right (by linarith [add_one_le_exp (-(w - v))]) h1.le
  linarith

/-- The log of a chance of a range. -/
lemma log_range {a c : ℝ} (h : a < c) : log (exp (-a) - exp (-c)) = -a + log (1 - exp (-(c - a))) := by
  have : 0 < 1 - exp (-(c - a)) := by have := exp_lt_one_iff.mpr (neg_lt_zero.mpr (sub_pos.mpr h)); linarith
  rw [← log_exp (-a), ← log_mul (exp_pos _).ne' this.ne', log_exp, mul_sub, mul_one, ← exp_add]
  congr 3; ring

/-- **A row lies below its planes.** The offset `k` and the rate `b` are any, but that `k` is not after the unit's failure. In the coordinates `b` and `u = b' (k' - k)` what the
row adds lies at every offset `k'` and rate `b'` below the plane through its value at `(k, b)` with the slopes `expAlong` and `expSide`, taken with the age `k` itself on either
side. -/
lemma exp_plane {row : OffsetRow} {k b k' b' : ℝ} (h : row.Legal) (hk : row.UpTo k) (hb : 0 < b) (hk' : row.UpTo k') (hb' : 0 < b')
    {after : ℝ → Prop} (a1 : ∀ x, after x → k ≤ x) (a2 : ∀ x, ¬after x → x ≤ k) :
    row.expValue k' b' ≤ row.expValue k b + row.expAlong k b * (b' - b) + row.expSide after k b * (b' * (k' - k)) := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  simp only [OffsetRow.expValue, OffsetRow.expAlong, OffsetRow.expSide, OffsetRow.value, since, entryHaz, sub_zero]
  rw [mul_assoc, mul_assoc, ← mul_add, ← mul_add]
  refine mul_le_mul_of_nonneg_left ?_ hn.le
  -- a unit found failed by `q`, by the hazard from the offset
  have by_q : ∀ q, k < q → k' < q → log (1 - exp (-(b' * (q - k')))) ≤ log (1 - exp (-(b * (q - k)))) + (q - k) / (exp (b * (q - k)) - 1) * (b' - b) +
      -(1 / (exp (b * (q - k)) - 1)) * (b' * (k' - k)) := fun q h1 h2 => by
    have t := log_chance_tangent (v := b * (q - k)) (w := b' * (q - k')) (mul_pos hb (by linarith)) (mul_pos hb' (by linarith))
    have h3 : 0 < exp (b * (q - k)) - 1 := expm1_above (mul_pos hb (sub_pos.mpr h1))
    refine t.trans (le_of_eq ?_)
    field_simp; ring
  cases seen with
  | failedAt x =>
    have hk : k ≤ x := hk
    have hk' : k' ≤ x := hk'
    simp only
    rw [max_eq_left (by linarith), max_eq_left (by linarith)]
    have t := log_le_sub_one_of_pos (div_pos hb' hb)
    rw [log_div hb'.ne' hb.ne'] at t
    have e : (1 / b - (x - k)) * (b' - b) = b' / b - 1 - (x - k) * (b' - b) := by field_simp
    rw [e]; linarith
  | running x =>
    simp only
    split_ifs with c
    · rw [max_eq_left (show 0 ≤ x - k by linarith [a1 x c])]
      have := mul_le_mul_of_nonneg_left (le_max_left (x - k') 0) hb'.le
      linarith
    · rw [max_eq_right (show x - k ≤ 0 by linarith [a2 x c])]
      have := mul_nonneg hb'.le (le_max_right (x - k') 0)
      linarith
  | failedBy q =>
    have hk : k < q := hk
    have hk' : k' < q := hk'
    simp only
    rw [max_eq_left (by linarith), max_eq_left (by linarith)]
    exact by_q q hk hk'
  | failedBetween p q =>
    have hk : k < q := hk
    have hk' : k' < q := hk'
    have hpq : p < q := h.2.1
    simp only
    rw [max_eq_left (show 0 ≤ q - k by linarith), max_eq_left (show 0 ≤ q - k' by linarith)]
    have m0 : max (p - k') 0 < q - k' := max_lt (by linarith) (by linarith)
    have low : ∀ {x y : ℝ}, x < y → 0 < 1 - exp (-(y - x)) := fun hv => by have := exp_lt_one_iff.mpr (neg_lt_zero.mpr (sub_pos.mpr hv)); linarith
    have pos : 0 < exp (-(b' * max (p - k') 0)) - exp (-(b' * (q - k'))) := sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left m0 hb')))
    split_ifs with c
    · -- the range starts after the offset: by its start and its length
      have hp := a1 p c
      rw [max_eq_left (show 0 ≤ p - k by linarith), log_range (mul_lt_mul_of_pos_left (by linarith) hb)]
      have h1 : log (exp (-(b' * max (p - k') 0)) - exp (-(b' * (q - k')))) ≤ -(b' * (p - k')) + log (1 - exp (-(b' * (q - k') - b' * (p - k')))) := by
        rw [← log_range (mul_lt_mul_of_pos_left (by linarith) hb')]
        refine log_le_log pos (sub_le_sub_right (exp_le_exp.mpr (neg_le_neg ?_)) _)
        exact mul_le_mul_of_nonneg_left (le_max_left _ _) hb'.le
      have t := log_chance_tangent (v := b * (q - k) - b * (p - k)) (w := b' * (q - k') - b' * (p - k')) (by nlinarith) (by nlinarith)
      have h3 : 0 < exp (b * (q - k - (p - k))) - 1 := expm1_above (mul_pos hb (by linarith))
      rw [show b * (q - k) - b * (p - k) = b * (q - k - (p - k)) by ring, show b' * (q - k') - b' * (p - k') = b' * (q - k - (p - k)) by ring] at t
      rw [show b * (q - k) - b * (p - k) = b * (q - k - (p - k)) by ring]
      rw [show b' * (q - k') - b' * (p - k') = b' * (q - k - (p - k)) by ring] at h1
      have e : (b' * (q - k - (p - k)) - b * (q - k - (p - k))) / (exp (b * (q - k - (p - k))) - 1) =
          (q - k - (p - k)) / (exp (b * (q - k - (p - k))) - 1) * (b' - b) := by field_simp
      rw [e] at t
      linarith
    · have hp := a2 p c
      rw [max_eq_right (show p - k ≤ 0 by linarith)]
      simp only [mul_zero, neg_zero, exp_zero, zero_add, sub_zero]
      refine le_trans (log_le_log pos (sub_le_sub_right ?_ _)) (by_q q hk hk')
      exact exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg hb'.le (le_max_right _ _)))

section Exponentials

variable {rows : List OffsetRow} (h : ∀ row ∈ rows, row.Legal) (hl : ∀ row ∈ rows, row.l = ⊥) (hr : ∀ row ∈ rows, row.r = ⊤)
include h hl hr

/-- The log-likelihood of the Exponentials with an offset lies below its planes, on both sides. -/
lemma exponential_planes {k b k' b' : ℝ} (hk : ∀ row ∈ rows, row.UpTo k) (hb : 0 < b) (hk' : ∀ row ∈ rows, row.UpTo k') (hb' : 0 < b') :
    lawLogLik rows (offsetExponential k' b') ≤ lawLogLik rows (offsetExponential k b) + expE rows k b * (b' - b) + expEarlier rows k b * (b' * (k' - k)) ∧
      lawLogLik rows (offsetExponential k' b') ≤ lawLogLik rows (offsetExponential k b) + expE rows k b * (b' - b) + expLater rows k b * (b' * (k' - k)) := by
  have each : ∀ after : ℝ → Prop, (∀ x, after x → k ≤ x) → (∀ x, ¬after x → x ≤ k) → lawLogLik rows (offsetExponential k' b') ≤
      lawLogLik rows (offsetExponential k b) + expE rows k b * (b' - b) + (rows.map (OffsetRow.expSide after k b)).sum * (b' * (k' - k)) := fun after a1 a2 => by
    unfold lawLogLik expE
    rw [← List.sum_map_mul_right, ← List.sum_map_mul_right, ← List.sum_map_add, ← List.sum_map_add]
    refine List.sum_le_sum fun row hrow => ?_
    rw [exp_value_is (h row hrow) (hl row hrow) (hr row hrow) (hk' row hrow) hb', exp_value_is (h row hrow) (hl row hrow) (hr row hrow) (hk row hrow) hb]
    exact exp_plane (h row hrow) (hk row hrow) hb (hk' row hrow) hb' a1 a2
  exact ⟨each _ (fun _ h => h) fun _ h => (not_le.mp h).le, each _ (fun _ h => h.le) fun _ h => not_lt.mp h⟩

/-- **Theorem 2a, for the Exponential.** The data are of any kind without windows: failures at known ages, units still running, units found failed by an age and between two. Hold
the offset at `k`, no later than the first failure at a known age and before the ages by which others were found failed, and take a rate `b1` at or below the rate `b` in hand and
`b2` at or above it. The slope in the rate is above 0 at `b1` and below 0 at `b2`; towards an earlier offset the slope in `m` is above 0 at both; and either it is below 0 at both
towards a later one, or `k` is the last offset asked about. Then no Exponential with an offset has a log-likelihood of more than `3/2 (E1 - E2)` times the way to the farther of
the two rates above that of `k` and `b`. -/
theorem exponential_kink {k b1 b b2 last : ℝ} (hk : ∀ row ∈ rows, row.UpTo k) (hlast : ∀ row ∈ rows, row.UpTo last) (h1 : 0 < b1) (h1b : b1 ≤ b) (hb2 : b ≤ b2)
    (e1 : 0 < expE rows k b1) (e2 : expE rows k b2 < 0)
    (m1 : 0 ≤ expEarlier rows k b1) (m2 : 0 ≤ expEarlier rows k b2) (later : k = last ∨ (expLater rows k b1 ≤ 0 ∧ expLater rows k b2 ≤ 0)) :
    ∀ k' b', k' ≤ last → 0 < b' → lawLogLik rows (offsetExponential k' b') ≤
      lawLogLik rows (offsetExponential k b) + 3 / 2 * (expE rows k b1 - expE rows k b2) * max (b - b1) (b2 - b) := by
  intro k' b' hk' hb'
  have hkk : ∀ row ∈ rows, row.UpTo k' := fun row hrow => up_to_before (hlast row hrow) hk'
  have hb : 0 < b := h1.trans_le h1b
  have hb2' : 0 < b2 := hb.trans_le hb2
  set E1 := expE rows k b1
  set E2 := expE rows k b2
  set e := expE rows k b
  set f := fun k b => lawLogLik rows (offsetExponential k b) with hf
  -- what the two planes give
  obtain ⟨u, p1, p2⟩ : ∃ u, (f k' b' ≤ f k b1 + E1 * (b' - b1) + u * 1 ∧ u ≤ 0) ∧ ∃ v, f k' b' ≤ f k b2 + E2 * (b' - b2) + v ∧ v ≤ 0 := by
    obtain ⟨a1, a2⟩ := exponential_planes h hl hr hk h1 hkk hb'
    obtain ⟨a3, a4⟩ := exponential_planes h hl hr hk hb2' hkk hb'
    rcases le_total k' k with c | c
    · have : b' * (k' - k) ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hb'.le (by linarith)
      exact ⟨_, ⟨by rw [mul_one]; exact a1, mul_nonpos_of_nonneg_of_nonpos m1 this⟩, _, a3, mul_nonpos_of_nonneg_of_nonpos m2 this⟩
    · have : 0 ≤ b' * (k' - k) := mul_nonneg hb'.le (by linarith)
      rcases later with rfl | ⟨l1, l2⟩
      · obtain rfl := le_antisymm c hk'
        exact ⟨_, ⟨by rw [mul_one]; exact a1, by simp⟩, _, a3, by simp⟩
      · exact ⟨_, ⟨by rw [mul_one]; exact a2, mul_nonpos_of_nonpos_of_nonneg l1 this⟩, _, a4, mul_nonpos_of_nonpos_of_nonneg l2 this⟩
  obtain ⟨p1, u0⟩ := p1
  obtain ⟨v, p2, v0⟩ := p2
  -- and those along the rate, at the rate in hand
  have q : ∀ {c c' : ℝ}, 0 < c → 0 < c' → f k c' ≤ f k c + expE rows k c * (c' - c) := fun hc hc' => by
    have := (exponential_planes h hl hr hk hc hk hc').1
    simpa using this
  have q1 := q hb h1
  have q2 := q hb hb2'
  have q3 := q h1 hb
  have q4 := q hb2' hb
  set D := max (b - b1) (b2 - b) with hD
  have d1 : b - b1 ≤ D := le_max_left _ _
  have d2 : b2 - b ≤ D := le_max_right _ _
  have d0 : 0 ≤ D := le_trans (by linarith) d1
  have t1 : f k' b' ≤ f k b + E1 * (b' - b) + (E1 - e) * (b - b1) := by linarith
  have t2 : f k' b' ≤ f k b + E2 * (b' - b) + (e - E2) * (b2 - b) := by linarith
  -- the slope in hand is between the two
  have g1 : e ≤ E1 := by
    rcases h1b.lt_or_eq with c | c
    · by_contra c'
      have := mul_neg_of_neg_of_pos (sub_neg.mpr (not_le.mp c')) (sub_pos.mpr c); linarith
    · exact le_of_eq (by simp only [e, E1, c])
  have g2 : E2 ≤ e := by
    rcases hb2.lt_or_eq with c | c
    · by_contra c'
      have := mul_neg_of_neg_of_pos (sub_neg.mpr (not_le.mp c')) (sub_pos.mpr c); linarith
    · exact le_of_eq (by simp only [e, E2, c])
  have z1 : (E1 - e) * (b - b1) ≤ (E1 - e) * D := mul_le_mul_of_nonneg_left d1 (by linarith)
  have z2 : (e - E2) * (b2 - b) ≤ (e - E2) * D := mul_le_mul_of_nonneg_left d2 (by linarith)
  -- the mix
  have hE : 0 < E1 - E2 := by linarith
  have mix : (E1 - E2) * (f k' b' - f k b) ≤ -E2 * ((E1 - e) * (b - b1)) + E1 * ((e - E2) * (b2 - b)) := by nlinarith
  have goal : -E2 * ((E1 - e) * (b - b1)) + E1 * ((e - E2) * (b2 - b)) ≤ (E1 - E2) * (3 / 2 * (E1 - E2) * D) := by
    have y1 := mul_le_mul_of_nonneg_left z1 (neg_nonneg.mpr e2.le)
    have y2 := mul_le_mul_of_nonneg_left z2 e1.le
    have y3 : -E2 * (E1 - e) + E1 * (e - E2) ≤ (E1 - E2) * (3 / 2 * (E1 - E2)) := by nlinarith
    have := mul_le_mul_of_nonneg_right y3 d0
    linarith
  have := le_of_mul_le_mul_left (mix.trans goal) hE
  linarith

/-- **Ranges that start at `x1` or later** (Theorem 2 (b), without windows). The data are failures at known ages, units still running and units that failed between two ages, the
first of them `x1` or later, all watched from the start. At any rate no offset before `x1` is better than `x1`. So what bounds the Exponentials with the offset `x1` over their
rates bounds all with an earlier one. -/
theorem exponential_first_offset {x1 : ℝ} (hk : ∀ row ∈ rows, row.UpTo x1) (ranges : ∀ row ∈ rows, (∀ q, row.seen ≠ .failedBy q) ∧ ∀ p q, row.seen = .failedBetween p q → x1 ≤ p) :
    ∀ k' b', k' ≤ x1 → 0 < b' → lawLogLik rows (offsetExponential k' b') ≤ lawLogLik rows (offsetExponential x1 b') := by
  intro k' b' hk' hb'
  have hkk : ∀ row ∈ rows, row.UpTo k' := fun row hrow => up_to_before (hk row hrow) hk'
  have k := (exponential_planes h hl hr hk hb' hkk hb').1
  have m : 0 ≤ expEarlier rows x1 b' := by
    refine List.sum_nonneg fun y hy => ?_
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hy
    have h1 := ranges row hrow
    refine mul_nonneg (h row hrow).1.le ?_
    revert h1
    cases row.seen <;> intro h1 <;> simp only
    · exact zero_le_one
    · split_ifs <;> norm_num
    · exact absurd rfl (h1.1 _)
    · rw [ite_eq_left (h1.2 _ _ rfl)]; exact zero_le_one
  have := mul_nonpos_of_nonneg_of_nonpos m (mul_nonpos_of_nonneg_of_nonpos hb'.le (sub_nonpos.mpr hk'))
  rw [sub_self, mul_zero, add_zero] at k
  linarith

end Exponentials

/-- A function with a plane through each of its points that it lies below is concave. -/
lemma concave_of_planes {E : Type*} [AddCommGroup E] [Module ℝ E] {D : Set E} (hD : Convex ℝ D) {f : E → ℝ} (h : ∀ z ∈ D, ∃ G : E →ₗ[ℝ] ℝ, ∀ p ∈ D, f p ≤ f z +
    G (p - z)) : ConcaveOn ℝ D f := by
  refine ⟨hD, fun p hp q hq a b ha hb hab => ?_⟩
  obtain ⟨G, hG⟩ := h _ (hD hp hq ha hb hab)
  have h1 := mul_le_mul_of_nonneg_left (hG p hp) ha
  have h2 := mul_le_mul_of_nonneg_left (hG q hq) hb
  have e : a * G (p - (a • p + b • q)) + b * G (q - (a • p + b • q)) = 0 := by
    rw [← smul_eq_mul, ← smul_eq_mul, ← map_smul, ← map_smul, ← map_add]
    have : a • (p - (a • p + b • q)) + b • (q - (a • p + b • q)) = (1 - (a + b)) • (a • p + b • q) := by module
    rw [this, hab, sub_self, zero_smul, map_zero]
  simp only [smul_eq_mul]
  have e2 : a * f (a • p + b • q) + b * f (a • p + b • q) = f (a • p + b • q) := by rw [← add_mul, hab, one_mul]
  linarith

section Exponentials

variable {rows : List OffsetRow} (h : ∀ row ∈ rows, row.Legal) (hl : ∀ row ∈ rows, row.l = ⊥) (hr : ∀ row ∈ rows, row.r = ⊤)
include h hl hr

/-- **Theorem 2 (c): the log-likelihood of the Exponentials with an offset is concave** in `θ 0`, the rate times the offset, and the rate `θ 1`, over the offsets before `x1`, the
first age at which or by which a unit is known to have failed. The data are of any kind, watched from the start, in windows without an end. -/
theorem exponentials_concave {x1 : ℝ} (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) :
    ConcaveOn ℝ {θ : FirstPageCeiling.Params 2 | 0 < θ 1 ∧ θ 0 < x1 * θ 1} fun θ => lawLogLik rows (offsetExponential (θ 0 / θ 1) (θ 1)) := by
  have upto : ∀ {k}, k < x1 → ∀ row ∈ rows, row.UpTo k := fun hk row hrow => OffsetRow.After.upTo (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hk) (h1 row hrow))
  refine concave_of_planes (fun p hp q hq a b ha hb hab => ?_) fun z hz => ?_
  · obtain ⟨p1, p2⟩ := hp
    obtain ⟨q1, q2⟩ := hq
    have e : ∀ i, (a • p + b • q) i = a * p i + b * q i := fun i => rfl
    show 0 < (a • p + b • q) 1 ∧ (a • p + b • q) 0 < x1 * (a • p + b • q) 1
    rw [e, e]
    rcases ha.eq_or_lt with c | c
    · rw [← c, zero_add] at hab; rw [← c, hab]; simpa using ⟨q1, q2⟩
    · have m1 := mul_pos c p1
      have m2 := mul_lt_mul_of_pos_left p2 c
      have m3 := mul_nonneg hb q1.le
      have m4 := mul_le_mul_of_nonneg_left q2.le hb
      exact ⟨by linarith, by linarith⟩
  · obtain ⟨z1, z2⟩ := hz
    refine ⟨{ toFun := fun v => expE rows (z 0 / z 1) (z 1) * v 1 + expEarlier rows (z 0 / z 1) (z 1) * (v 0 - z 0 / z 1 * v 1)
              map_add' := fun v w => by simp only [PiLp.add_apply]; ring
              map_smul' := fun c v => by simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply]; ring }, fun p hp => ?_⟩
    obtain ⟨p1, p2⟩ := hp
    have k := (exponential_planes h hl hr (upto ((div_lt_iff₀ z1).mpr z2)) z1 (upto ((div_lt_iff₀ p1).mpr p2)) p1).1
    refine k.trans (le_of_eq ?_)
    simp only [LinearMap.coe_mk, AddHom.coe_mk, PiLp.sub_apply]
    have e1 : p 1 * (p 0 / p 1 - z 0 / z 1) = p 0 - z 0 - z 0 / z 1 * (p 1 - z 1) := by field_simp; ring
    rw [e1]; ring

/-- And with the offset held, in the rate. -/
theorem exponentials_concave_rate {k : ℝ} (hk : ∀ row ∈ rows, row.UpTo k) :
    ConcaveOn ℝ {θ : FirstPageCeiling.Params 1 | 0 < θ 0} fun θ => lawLogLik rows (offsetExponential k (θ 0)) := by
  refine concave_of_planes (fun p hp q hq a b ha hb hab => ?_) fun z hz => ?_
  · have hp : 0 < p 0 := hp
    have hq : 0 < q 0 := hq
    show 0 < a * p 0 + b * q 0
    rcases ha.eq_or_lt with c | c
    · rw [← c, zero_add] at hab; rw [← c, hab]; simpa using hq
    · linarith [mul_pos c hp, mul_nonneg hb hq.le]
  · refine ⟨{ toFun := fun v => expE rows k (z 0) * v 0
              map_add' := fun v w => by simp only [PiLp.add_apply]; ring
              map_smul' := fun c v => by simp only [PiLp.smul_apply, smul_eq_mul, RingHom.id_apply]; ring }, fun p hp => ?_⟩
    have := (exponential_planes h hl hr hk hz hk hp).1
    simpa using this

open FirstPageCeiling in
/-- **How high the Exponentials can be where the best offset found is before the first failure.** The data are of any kind, watched from the start, in windows without an end, and
`x1` is the first age at which or by which a unit is known to have failed. `x0` is the fit: `x0 0` its rate times its offset and `x0 1` its rate. From the slopes at the fit and
at three points around it, all of offsets before `x1`, comes the number `gap` as for any concave function (`FirstPageCeiling.fit_gap_units`): `S` puts the points in units of the
standard errors, `G0` and `G` are the slopes that were worked out, `g0` and `g` the true ones, no more than `ρ` from them, and `check` is what is asked of them. Then no
Exponential with an offset before `x1` is more than `gap` above the fit. -/
theorem exponential_inside {x1 : ℝ} (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) {x0 : Params 2} {S : Params 2 ≃L[ℝ] Params 2} {e : Fin 3 → Params 2} {η ρ : ℝ} {G0 g0 : Params 2}
    {G g : Fin 3 → Params 2} {D : Set (Params 2)} (hD : D = {θ | 0 < θ 1 ∧ θ 0 < x1 * θ 1}) {f : Params 2 → ℝ} (hf : f = fun θ => lawLogLik rows (offsetExponential (θ 0 / θ 1) (θ 1)))
    (simplex : RegularSimplex e) (fit : x0 ∈ D) (mem : ∀ j, x0 + S (G0 + η • e j) ∈ D)
    (slope0 : HasGradientAt (fun p => f (x0 + S p)) g0 0) (slope : ∀ j, HasGradientAt (fun p => f (x0 + S p)) (g j) (G0 + η • e j))
    (near0 : ‖G0 - g0‖ ≤ ρ) (near : ∀ j, ‖G j - g j‖ ≤ ρ) (small : ρ < η / (2 * (2 : ℕ))) (check : ∀ j, ‖G j + η • e j‖ < η / (2 * (2 : ℕ))) :
    ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ lawLogLik rows (offsetExponential (x0 0 / x0 1) (x0 1)) + FirstPageCeiling.gap e η ρ G0 G := by
  intro gamma rate hg hrate
  have conc := exponentials_concave h hl hr h1
  rw [← hD, ← hf] at conc
  have hand : InHand {p | x0 + S p ∈ D} (fun p => f (x0 + S p)) e η ρ G0 g0 G g :=
    ⟨two_pos, (slopes_in_units conc x0 S).1, simplex, by simpa using fit, mem, slope0, slope, near0, near, small, check⟩
  have k := fit_gap_units hand (θ := !₂[rate * gamma, rate]) (by rw [hD]; exact ⟨hrate, by simpa [mul_comm] using mul_lt_mul_of_pos_left hg hrate⟩)
  have e1 : rate * gamma / rate = gamma := by field_simp
  rw [hf] at k
  simpa [e1] using k

open FirstPageCeiling in
/-- **How high they can be where the ranges start at the first failure or later.** The data are failures at known ages, units still running and units that failed between two
ages, the first of them `x1` or later. The best offset is then `x1`, at any rate (`exponential_first_offset`), and the rate alone is searched: `x0 0` is the rate of the fit, and
the bound is that of two points around it. No Exponential with an offset of `x1` or earlier is more than `gap` above the fit. -/
theorem exponential_from_first {x1 : ℝ} (hk : ∀ row ∈ rows, row.UpTo x1) (ranges : ∀ row ∈ rows, (∀ q, row.seen ≠ .failedBy q) ∧ ∀ p q, row.seen = .failedBetween p q → x1 ≤ p)
    {x0 : Params 1} {S : Params 1 ≃L[ℝ] Params 1} {e : Fin 2 → Params 1} {η ρ : ℝ} {G0 g0 : Params 1} {G g : Fin 2 → Params 1}
    {f : Params 1 → ℝ} (hf : f = fun θ => lawLogLik rows (offsetExponential x1 (θ 0)))
    (simplex : RegularSimplex e) (fit : 0 < x0 0) (mem : ∀ j, 0 < (x0 + S (G0 + η • e j)) 0)
    (slope0 : HasGradientAt (fun p => f (x0 + S p)) g0 0) (slope : ∀ j, HasGradientAt (fun p => f (x0 + S p)) (g j) (G0 + η • e j))
    (near0 : ‖G0 - g0‖ ≤ ρ) (near : ∀ j, ‖G j - g j‖ ≤ ρ) (small : ρ < η / (2 * (1 : ℕ))) (check : ∀ j, ‖G j + η • e j‖ < η / (2 * (1 : ℕ))) :
    ∀ gamma rate, gamma ≤ x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ lawLogLik rows (offsetExponential x1 (x0 0)) + FirstPageCeiling.gap e η ρ G0 G := by
  intro gamma rate hg hrate
  refine (exponential_first_offset h hl hr hk ranges gamma rate hg hrate).trans ?_
  have conc := exponentials_concave_rate h hl hr hk
  rw [← hf] at conc
  have hand : InHand {p | x0 + S p ∈ {θ : Params 1 | 0 < θ 0}} (fun p => f (x0 + S p)) e η ρ G0 g0 G g :=
    ⟨one_pos, (slopes_in_units conc x0 S).1, simplex, by simpa using fit, mem, slope0, slope, near0, near, small, check⟩
  have k := fit_gap_units hand (θ := !₂[rate]) (by simpa using hrate)
  rw [hf] at k
  simpa using k

end Exponentials

/-! ## The best Gumbel -/

/-- The hazard over the time from `d1` to `d2`, for the log hazard `g + b d`, is strictly convex in `(g, b)`. -/
lemma span_convex {d1 d2 : ℝ} (hd : d1 < d2) : StrictConvexOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => (exp (p.1 + p.2 * d2) - exp (p.1 + p.2 * d1)) / p.2 := by
  have form : ∀ p : ℝ × ℝ, 0 < p.2 → (exp (p.1 + p.2 * d2) - exp (p.1 + p.2 * d1)) / p.2 = ∫ d in d1..d2, exp (p.1 + p.2 * d) := fun p hp => by
    have der : ∀ d ∈ uIcc d1 d2, HasDerivAt (fun d => exp (p.1 + p.2 * d) / p.2) (exp (p.1 + p.2 * d)) d := fun d _ => by
      have k1 : HasDerivAt (fun d : ℝ => p.1 + p.2 * d) p.2 d := by simpa using ((hasDerivAt_id d).const_mul p.2).const_add p.1
      refine (k1.exp.div_const p.2).congr_deriv ?_
      field_simp
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt der (Continuous.intervalIntegrable (by fun_prop) _ _)]; ring
  refine ⟨up_convex, fun p hp q hq hne a b ha hb hab => ?_⟩
  have hs : (a • p + b • q) ∈ {p : ℝ × ℝ | 0 < p.2} := up_convex hp hq ha.le hb.le hab
  simp only
  rw [form _ hs, form _ hp, form _ hq, smul_eq_mul, smul_eq_mul, ← intervalIntegral.integral_const_mul, ← intervalIntegral.integral_const_mul,
    ← intervalIntegral.integral_add (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)]
  have e : ∀ d, (a • p + b • q).1 + (a • p + b • q).2 * d = a * (p.1 + p.2 * d) + b * (q.1 + q.2 * d) := fun d => by
    simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
  refine intervalIntegral.integral_lt_integral_of_continuousOn_of_le_of_exists_lt hd (by fun_prop) (by fun_prop) (fun d _ => ?_) ?_
  · rw [e]; simpa using convexOn_exp.2 (mem_univ (p.1 + p.2 * d)) (mem_univ (q.1 + q.2 * d)) ha.le hb.le hab
  · -- the two lines meet at one age at most
    have : ∃ d ∈ Icc d1 d2, p.1 + p.2 * d ≠ q.1 + q.2 * d := by
      by_contra c
      push Not at c
      have c1 := c d1 ⟨le_rfl, hd.le⟩
      have c2 := c d2 ⟨hd.le, le_rfl⟩
      have c3 : (p.2 - q.2) * (d2 - d1) = 0 := by linarith
      have c4 : p.2 = q.2 := by
        rcases mul_eq_zero.mp c3 with c | c <;> linarith
      exact hne (Prod.ext (by rw [c4] at c1; linarith) c4)
    obtain ⟨d, hd', h⟩ := this
    refine ⟨d, hd', ?_⟩
    rw [e]; simpa using strictConvexOn_exp.2 (mem_univ (p.1 + p.2 * d)) (mem_univ (q.1 + q.2 * d)) h ha hb hab

/-- And that over all the time up to `d2`. -/
lemma whole_convex (d2 : ℝ) : StrictConvexOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => exp (p.1 + p.2 * d2) / p.2 := by
  refine ⟨up_convex, fun p hp q hq hne a b ha hb hab => ?_⟩
  have hp : 0 < p.2 := hp
  have hq : 0 < q.2 := hq
  have hs : 0 < (a • p + b • q).2 := up_convex hp hq ha.le hb.le hab
  have form : ∀ p : ℝ × ℝ, 0 < p.2 → exp (p.1 + p.2 * d2) / p.2 = exp (p.1 + p.2 * d2 - log p.2) := fun p hp => by rw [exp_sub, exp_log hp]
  simp only
  rw [form _ hs, form _ hp, form _ hq]
  have e : (a • p + b • q).1 + (a • p + b • q).2 * d2 = a * (p.1 + p.2 * d2) + b * (q.1 + q.2 * d2) := by
    simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring
  have e2 : (a • p + b • q).2 = a * p.2 + b * q.2 := by simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
  rw [e, e2]
  have k := convexOn_exp.2 (mem_univ (p.1 + p.2 * d2 - log p.2)) (mem_univ (q.1 + q.2 * d2 - log q.2)) ha.le hb.le hab
  simp only [smul_eq_mul] at k ⊢
  by_cases c : p.2 = q.2
  · have c1 : p.1 + p.2 * d2 - log p.2 ≠ q.1 + q.2 * d2 - log q.2 := fun c1 => hne (Prod.ext (by rw [c] at c1; linarith) c)
    have k := strictConvexOn_exp.2 (mem_univ (p.1 + p.2 * d2 - log p.2)) (mem_univ (q.1 + q.2 * d2 - log q.2)) c1 ha hb hab
    simp only [smul_eq_mul] at k
    refine lt_of_le_of_lt (le_of_eq ?_) k
    have : a * p.2 + b * q.2 = q.2 := by rw [c, ← add_mul, hab, one_mul]
    rw [this, c]; congr 1; linear_combination (log q.2) * hab
  · refine lt_of_lt_of_le (exp_lt_exp.mpr ?_) k
    have := strictConcaveOn_log_Ioi.2 hp hq c ha hb hab
    simp only [smul_eq_mul] at this
    linarith

section Gumbels

variable {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hf : ∀ row ∈ rows, row.Followed)
include h hf

/-- With late entry the log-likelihood of the Gumbels is not concave in `(a, b)`, but it is, strictly, in `(a + log b, b)`: the log hazard at the first failure and its slope. -/
lemma gumbels_concave (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) :
    StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => farLogLik rows x1 0 (p.1 - log p.2) p.2 := by
  -- what a row adds
  have value : ∀ row ∈ rows, ∀ p : ℝ × ℝ, 0 < p.2 → row.value (farHaz x1 0 (p.1 - log p.2) p.2) (since (farCum x1 0 (p.1 - log p.2) p.2) row.l) =
      row.failed * (p.1 + p.2 * (row.seenTo - x1)) + row.n * -(exp (p.1 + p.2 * (row.seenTo - x1)) / p.2 - entryAt (fun t => exp (p.1 +
          p.2 * (t - x1)) / p.2) 0 row.l) := fun row hrow p hp => by
    have cum : ∀ t, farCum x1 0 (p.1 - log p.2) p.2 t = exp (p.1 + p.2 * (t - x1)) / p.2 := fun t => by
      simp only [farCum, farAge, zero_mul, add_zero, zero_lt_one, ite_true]
      rw [show p.1 - log p.2 + p.2 * (t - x1) = p.1 + p.2 * (t - x1) - log p.2 by ring, exp_sub, exp_log hp]
    have ent : entryHaz (farCum x1 0 (p.1 - log p.2) p.2) row.l = entryAt (fun t => exp (p.1 + p.2 * (t - x1)) / p.2) 0 row.l := by
      induction row.l with
      | bot => rfl
      | coe l => exact cum l
    have haz : ∀ t, farHaz x1 0 (p.1 - log p.2) p.2 t = p.1 + p.2 * (t - x1) := fun t => by simp [farHaz, farAge]
    obtain ⟨seen, l, r, n⟩ := row
    obtain ⟨-, x, e | e⟩ := hf _ hrow <;> obtain rfl := e <;> simp only [OffsetRow.value, since, OffsetRow.failed, OffsetRow.seenTo] <;> rw [ent, cum]
    · rw [haz]; ring
    · ring
  have linear : ∀ c d : ℝ, ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => c * (p.1 + p.2 * d) := fun c d => ⟨up_convex, fun p _ q _ a b _ _ _ => le_of_eq (by
    simp only [Prod.fst_add, Prod.smul_fst, Prod.snd_add, Prod.smul_snd, smul_eq_mul]; ring)⟩
  -- each is concave, and those of the units watched for some time are so strictly
  have strict : ∀ row ∈ rows, row.l < row.seenTo →
      StrictConvexOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => exp (p.1 + p.2 * (row.seenTo - x1)) / p.2 - entryAt (fun t => exp (p.1 + p.2 * (t - x1)) / p.2) 0 row.l := fun row _ hl => by
    revert hl
    generalize row.l = l
    intro hl
    induction l with
    | bot => simpa only [entryAt, sub_zero] using whole_convex (row.seenTo - x1)
    | coe l =>
      have hl := WithBot.coe_lt_coe.mp hl
      refine (span_convex (d1 := l - x1) (d2 := row.seenTo - x1) (by linarith)).congr fun p _ => ?_
      simp only [entryAt]; ring
  have scaled : ∀ {n : ℝ}, 0 < n → ∀ {f : ℝ × ℝ → ℝ}, StrictConvexOn ℝ {p : ℝ × ℝ | 0 < p.2} f → StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => n * -f p := fun hn f hf =>
    ⟨up_convex, fun p hp q hq hne a b ha hb hab => by
      have := mul_lt_mul_of_pos_left (hf.2 hp hq hne ha hb hab) hn
      simp only [smul_eq_mul] at this ⊢; linarith⟩
  have each : ∀ row ∈ rows, ConcaveOn ℝ {p : ℝ × ℝ | 0 < p.2} fun p => row.failed * (p.1 + p.2 * (row.seenTo - x1)) +
      row.n * -(exp (p.1 + p.2 * (row.seenTo - x1)) / p.2 - entryAt (fun t => exp (p.1 + p.2 * (t - x1)) / p.2) 0 row.l) := fun row hrow => by
    refine (linear _ _).add ?_
    rcases (entry_le h hf hrow).lt_or_eq with c | c
    · exact (scaled (h row hrow).1 (strict row hrow c)).concaveOn
    · refine (concaveOn_const (0:ℝ) up_convex).congr fun p _ => ?_
      rw [c]; simp only [entryAt]; ring
  obtain ⟨r1, hr1, x, e1⟩ := hd
  have s1 : r1.l < r1.seenTo := by
    have := (h r1 hr1).2
    rw [e1] at this
    have e : r1.seenTo = x := by unfold OffsetRow.seenTo; rw [e1]
    rw [e]; exact this.1
  have one := (linear r1.failed (r1.seenTo - x1)).add_strictConcaveOn (scaled (h r1 hr1).1 (strict r1 hr1 s1))
  refine StrictConcaveOn.congr (f := fun p => (rows.map fun row => row.failed * (p.1 + p.2 * (row.seenTo - x1)) +
      row.n * -(exp (p.1 + p.2 * (row.seenTo - x1)) / p.2 - entryAt (fun t => exp (p.1 + p.2 * (t - x1)) / p.2) 0 row.l)).sum) ?_ fun p hp => ?_
  · refine ⟨up_convex, fun p hp q hq hne a b ha hb hab => ?_⟩
    simp only [smul_eq_mul]
    rw [← List.sum_map_mul_left, ← List.sum_map_mul_left, ← List.sum_map_add]
    refine List.sum_lt_sum _ _ (fun row hrow => ?_) ⟨r1, hr1, ?_⟩
    · exact (each row hrow).2 hp hq ha.le hb.le hab
    · exact one.2 hp hq hne ha hb hab
  · unfold farLogLik
    exact congrArg List.sum (List.map_congr_left fun row hrow => (value row hrow p hp).symm)

/-- **So with late entry a top over the Gumbels is the best of them, and the only one**, as it is without. This is what the bound on a cell asks for at `s = 0`. -/
theorem gumbel_top (hd : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x) {a b : ℝ} (hb : 0 < b) (top : IsLocalMax (fun t : ℝ × ℝ => farLogLik rows x1 0 t.1 t.2) (a, b)) :
    ∀ a' b', 0 < b' → (a', b') ≠ (a, b) → farLogLik rows x1 0 a' b' < farLogLik rows x1 0 a b := by
  have conc := gumbels_concave (x1 := x1) h hf hd
  set F : ℝ × ℝ → ℝ := fun p => farLogLik rows x1 0 (p.1 - log p.2) p.2 with hF
  have c : ContinuousAt (fun p : ℝ × ℝ => (p.1 - log p.2, p.2)) (a + log b, b) :=
    (continuousAt_fst.sub (continuousAt_snd.log hb.ne')).prodMk continuousAt_snd
  have m : IsLocalMax F (a + log b, b) := by
    have e : ((a + log b, b).1 - log (a + log b, b).2, (a + log b, b).2) = (a, b) := by simp
    rw [ContinuousAt, e] at c
    have := c.eventually top
    simp only [IsLocalMax, IsMaxFilter, hF]
    filter_upwards [this] with p hp
    simpa using hp
  intro a' b' hb' hne
  have hb0 : (a + log b, b) ∈ {p : ℝ × ℝ | 0 < p.2} := hb
  have hb1 : (a' + log b', b') ∈ {p : ℝ × ℝ | 0 < p.2} := hb'
  have best : IsMaxOn F {p : ℝ × ℝ | 0 < p.2} (a + log b, b) := IsMaxOn.of_isLocalMaxOn_of_concaveOn hb0 (m.isLocalMaxOn _) conc.concaveOn
  have le : F (a' + log b', b') ≤ F (a + log b, b) := best hb1
  have ne : F (a' + log b', b') ≠ F (a + log b, b) := fun e => by
    have m2 : IsMaxOn F {p : ℝ × ℝ | 0 < p.2} (a' + log b', b') := fun q hq => by
      show F q ≤ _; rw [e]; exact best hq
    have := conc.eq_of_isMaxOn m2 best hb1 hb0
    have e2 : b' = b := congrArg Prod.snd this
    have e1 : a' + log b' = a + log b := congrArg Prod.fst this
    rw [e2] at e1
    exact hne (Prod.ext (by simpa using e1) e2)
  have := lt_of_le_of_ne le ne
  simpa [hF] using this

end Gumbels

/-- **How high the Gumbels can be**, from a bound on a cell. Windows have no end. Either all units were watched from the start, with ranges or without, or the data are failures
at known ages and units still running, with late entry or without, and a failure among them. If the likelihood at `s = 0` of the far chart has a top at some `(a, b)` that is no
higher than `c`, no Gumbel is higher than `c`. The theorem on a cell gives such a top for a cell of no width: with a slope of at most `f` across it at the place where the search
stopped, and a second derivative of at least `m` in size as far as `r` around it, `f / m < r`, there is one within `f / m`, and it is at most `f ^ 2 / (2 m)` higher than that
place. -/
theorem gumbels_below {rows : List OffsetRow} {x1 c : ℝ} (H : OffsetData rows x1)
    (K : (∀ row ∈ rows, row.l = ⊥) ∨ ((∀ row ∈ rows, row.Followed) ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x))
    {a b : ℝ} (hb : 0 < b) (top : IsLocalMax (fun t : ℝ × ℝ => farLogLik rows x1 0 t.1 t.2) (a, b)) (hc : farLogLik rows x1 0 a b ≤ c) :
    ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c := fun mu sigma hs => by
  rw [gumbel_is_far H hs]
  have hb' : 0 < 1 / sigma := one_div_pos.mpr hs
  generalize (x1 - mu) / sigma = a' at *
  generalize 1 / sigma = b' at *
  refine le_trans ?_ hc
  rcases K with start | ⟨hf, hd⟩
  · have conc := far_concave H start (le_refl (0:ℝ))
    obtain ⟨F, hF⟩ : ∃ F : ℝ × ℝ → ℝ, F = fun p => farLogLik rows x1 0 p.1 p.2 := ⟨_, rfl⟩
    have e : ∀ a b, farLogLik rows x1 0 a b = F (a, b) := fun a b => by rw [hF]
    rw [← hF] at conc top
    have hb0 : (a, b) ∈ {p : ℝ × ℝ | 0 < p.2} := hb
    have hb1 : (a', b') ∈ {p : ℝ × ℝ | 0 < p.2} := hb'
    have best : IsMaxOn F {p : ℝ × ℝ | 0 < p.2} (a, b) := IsMaxOn.of_isLocalMaxOn_of_concaveOn hb0 (top.isLocalMaxOn _) conc
    rw [e, e]
    exact best hb1
  · by_cases e : (a', b') = (a, b)
    · rw [(Prod.mk.inj e).1, (Prod.mk.inj e).2]
    · exact (gumbel_top H.legal hf hd hb top a' b' hb' e).le

/-- What the theorems on a cell (`OffsetCellBound.lean`) ask of the likelihood at an offset, at `s = 0` of the far chart: a top there is the best and the only one, and the
profile is its height. For the same data as in `gumbels_below`. -/
theorem gumbel_one_top {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1)
    (K : (∀ row ∈ rows, row.l = ⊥) ∨ ((∀ row ∈ rows, row.Followed) ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)) : OneTop (farLogLik rows x1) (offsetProfile rows x1) 0 := by
  have value : ∀ a b, 0 < b → (∀ a' b', 0 < b' → farLogLik rows x1 0 a' b' ≤ farLogLik rows x1 0 a b) → offsetProfile rows x1 0 = farLogLik rows x1 0 a b :=
    fun a b hb best => profile_at_best H le_rfl hb best
  rcases K with start | ⟨hf, hd⟩
  · exact OneTop.of_concave (far_concave H start le_rfl) value
  · have top := fun {a b : ℝ} (hb : 0 < b) => gumbel_top (x1 := x1) (a := a) H.legal hf hd hb
    refine OneTop.of_one (fun a b hb hm a' b' hb' => ?_) (fun a b a' b' hb hb' hm hm' => ?_) value
    · by_cases e : (a', b') = (a, b)
      · rw [(Prod.mk.inj e).1, (Prod.mk.inj e).2]
      · exact (top hb hm a' b' hb' e).le
    · by_contra e
      exact absurd (top hb hm a' b' hb' e) (top hb' hm' a b hb (Ne.symm e)).not_gt

/-- **How high the Gumbels can be, from the point that the search found.** The data are as in `gumbels_below`. The cell is the one offset `s = 0`, without a width; `(a0, b0)` is
the point, `f` bounds the slopes across there and `m` the second derivative within `r` of it, as `Checked` says. No Gumbel is more than `f ^ 2 / (2 m)` above it. -/
theorem gumbel_height {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1)
    (K : (∀ row ∈ rows, row.l = ⊥) ∨ ((∀ row ∈ rows, row.Followed) ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x))
    {w : Frame} {d : Partials} {h r m k B1 B2 f : ℝ} (c : Checked w d 0 0 h r m k B1 B2 f 0) (hd : d.Of (farLogLik rows x1) (w.region 0 0 r)) :
    ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ farLogLik rows x1 0 w.a0 w.b0 + f ^ 2 / (2 * m) := by
  have z : w.s0 = 0 := le_antisymm c.middle.2 c.middle.1
  have tops : ∀ s ∈ Icc (0:ℝ) 0, OneTop (farLogLik rows x1) (offsetProfile rows x1) s := fun s hs => by
    obtain rfl : s = 0 := le_antisymm hs.2 hs.1
    exact gumbel_one_top H K
  obtain ⟨x, y, -, best, val⟩ := cell_best c hd tops 0 ⟨le_rfl, le_rfl⟩
  have height := middle_height c hd tops
  rw [z] at height
  refine gumbels_below H K best.1 ?_ (val ▸ height)
  have up : IsOpen {p : ℝ × ℝ | 0 < p.2} := isOpen_lt continuous_const continuous_snd
  filter_upwards [up.mem_nhds (show (w.A 0 x y, w.B 0 x y) ∈ {p : ℝ × ℝ | 0 < p.2} from best.1)] with t ht
  by_cases e : t = (w.A 0 x y, w.B 0 x y)
  · rw [e]
  · exact (best.2 t.1 t.2 ht e).le

end Surpyval

#print axioms Surpyval.offsetGap_near
#print axioms Surpyval.offsetGap_far
#print axioms Surpyval.farArea_cell
#print axioms Surpyval.nearArea_cell
#print axioms Surpyval.far_low
#print axioms Surpyval.near_low
#print axioms Surpyval.far_high
#print axioms Surpyval.near_high
#print axioms Surpyval.far_cell_no_peak
#print axioms Surpyval.near_cell_no_peak
#print axioms Surpyval.runs_counted_some
#print axioms Surpyval.peak_has
#print axioms Surpyval.peaks_over_part
#print axioms Surpyval.late_peaks_counted
#print axioms Surpyval.gumbels_below_exponentials
#print axioms Surpyval.offset_guarantee_late
#print axioms Surpyval.exponential_planes
#print axioms Surpyval.exponential_kink
#print axioms Surpyval.exponential_first_offset
#print axioms Surpyval.exponentials_concave
#print axioms Surpyval.exponential_inside
#print axioms Surpyval.exponential_from_first
#print axioms Surpyval.gumbel_top
#print axioms Surpyval.gumbels_below
#print axioms Surpyval.gumbel_one_top
#print axioms Surpyval.gumbel_height
