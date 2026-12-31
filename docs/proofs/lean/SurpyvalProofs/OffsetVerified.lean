import SurpyvalProofs.OffsetCellBound
import SurpyvalProofs.OffsetRowBounds
import SurpyvalProofs.OffsetEnds
import SurpyvalProofs.OffsetCorner
import SurpyvalProofs.OffsetLimits
import SurpyvalProofs.OffsetAnyShape
import SurpyvalProofs.OffsetBest
import SurpyvalProofs.OffsetPassing
import SurpyvalProofs.OffsetKinks
import SurpyvalProofs.OffsetKinkCells

/-!
# What a fit with an offset may say of the best fit, from the numbers that are checked for it

This joins the theorems of `docs/proofs/offsets_mixtures.rst` for a Weibull with an offset into the two sentences that a user relies on: *these are all the peaks of the likelihood*, and *no fit is
more than so much better than this one*. The data are the rows of `OffsetRows.lean`.

**What is assumed.** Only inequalities between numbers that the package works out for the data at hand and checks, as they are written in `CellNumbers.Checks`, `SettledCell`, `TopBelow`, `LastStretch`,
`GumbelsBelow`, `ExponentialsBelow` and, for an age that is passed, `KinkNumbers` of `OffsetKinkCells.lean`. Whether the numbers of given data satisfy them is for the package to work out: here they are
real numbers, and the package has them as intervals that hold them. One group is not held so there: the slopes around the best Exponential (`SlopesChecked`) are ordinary computed numbers, and the package
takes it for granted that each is within `ρ` of the true one (`near0`, `near`).

**A cell** (`CellNumbers`) is a stretch of offsets in one of the two charts (`OffsetChart`), with the line that it is looked at along and the numbers `m`, `k`, `B1`, `B2`, `f`, `r` of Theorem 8. It is
settled (`SettledCell`) in one of three ways: the slope of the profile keeps its sign; the slope only rises or only falls, and its sign is known at the two ends; or the offset passes ages on the cell
and the sign is the same for all that. A cell in the list (`ListCell`) is a settled one, or one of the two kinds of Theorem 9b, with a peak at an age that the offset passes or before one.

**The list of cells** (`Covered`) goes from the furthest offset (`s = 0`) to the last stretch before the first failure (`LastStretch`: Theorem 10, 10a or 10b).

**The theorems.** `U` is the unit of age in which the cells are worked out; every conclusion is in the data's own unit.

* `offset_peaks_found`: units watched from the start, of all four kinds of rows. The likelihood has exactly as many peaks as the list has cells with a peak; each peak has its offset on such a cell, and
  is no higher than that cell's number.
* `offset_fit_guaranteed`: the first failure is at a known age `x1`. No Weibull with an offset before `x1` and a shape of 1 or more has a log-likelihood above `top`, a number that is at least the numbers
  of the cells with a peak, one for the Exponentials and one for the Gumbels. `offset_fit_within_gap`: so a fit with a log-likelihood of `top - gap` or more is within `gap` of the best.
* `any_shape_fit_guaranteed`, `any_shape_fit_within`: the same over every shape, where the first known failure is known by an age alone. The Exponentials are not needed there.
* `late_peaks_found`, `late_fit_guaranteed`, `late_fit_within`: failures at known ages and units still running, some of which entered late. There the peaks with a shape of 1 or more are counted.

An exact first failure has no best Weibull of a shape below 1: the likelihood has no limit there (`OffsetNoLimit.lean`). So the shape is asked to be 1 or more in the second theorem and the last.
-/

open Set Filter Topology Real

namespace Surpyval

section

/-! ## The two charts under one name -/

/-- The chart that a cell is in: far from the first failure the offset is `x1 - 1 / s`, near to it `x1 - e^(-q)`. -/
inductive OffsetChart
  | far
  | near

namespace OffsetChart

noncomputable def ages : OffsetChart → ChartAges
  | far => farAges
  | near => nearAges

/-- The log-likelihood by the chart's own coordinate, `a` and `b`. -/
noncomputable def logLik : OffsetChart → List OffsetRow → ℝ → ℝ → ℝ → ℝ → ℝ
  | far => farLogLik
  | near => nearLogLik

/-- The hazard summed up to an age. -/
noncomputable def cum : OffsetChart → ℝ → ℝ → ℝ → ℝ → ℝ → ℝ
  | far => farCum
  | near => nearCum

/-- The offset that the far chart calls `s` by the chart's own coordinate: `s` itself, and `e^q`. -/
noncomputable def toFar : OffsetChart → ℝ → ℝ
  | far => fun s => s
  | near => exp

/-- The offset is before the age that is `d` after `x1`. -/
def Before : OffsetChart → ℝ → ℝ → Prop
  | far => fun s d => 0 < 1 + s * d
  | near => fun q d => 0 < d + exp (-q)

/-- The offset is at that age. -/
def AtAge : OffsetChart → ℝ → ℝ → Prop
  | far => fun s d => 1 + s * d = 0
  | near => fun q d => d + exp (-q) = 0

/-- The far chart starts at `s = 0`, where the offset has run off. -/
def Has : OffsetChart → ℝ → Prop
  | far => fun s => 0 ≤ s
  | near => fun _ => True

/-- The ranges of a row's numbers over a cell. -/
noncomputable def ranges : OffsetChart → ℝ → ℝ → RowPart → PartRange
  | far => farRange
  | near => nearRange

/-- The profile by the chart's own coordinate. -/
noncomputable def profile (c : OffsetChart) (rows : List OffsetRow) (x1 q : ℝ) : ℝ := offsetProfile rows x1 (c.toFar q)

variable {c : OffsetChart} {rows : List OffsetRow} {x1 q u v a b d : ℝ}

lemma Has.later (h : c.Has u) (huv : u ≤ v) : c.Has v := by
  cases c with
  | far => exact le_trans h huv
  | near => trivial

lemma before_earlier (h : c.Has u) (huv : u ≤ v) (hd : c.Before v d) : c.Before u d := by
  cases c with
  | far =>
    have h : 0 ≤ u := h
    have hd : 0 < 1 + v * d := hd
    show 0 < 1 + u * d
    rcases le_or_gt 0 d with h0 | h0
    · have := mul_nonneg h h0; linarith
    · have := mul_le_mul_of_nonpos_right huv h0.le; linarith
  | near =>
    have hd : 0 < d + exp (-v) := hd
    show 0 < d + exp (-u)
    have : exp (-v) ≤ exp (-u) := exp_le_exp.mpr (by linarith)
    linarith

lemma before_known (h : c.Has q) (hd : 0 ≤ d) : c.Before q d := by
  cases c with
  | far => have := mul_nonneg (show 0 ≤ q from h) hd; show 0 < 1 + q * d; linarith
  | near => have := exp_pos (-q); show 0 < d + exp (-q); linarith

lemma ahead_of (h : c.Has q) (hd : c.Before q d) : c.ages.ahead q d := by
  cases c with
  | far => exact ⟨h, hd⟩
  | near => exact hd

lemma toFar_mono : StrictMono c.toFar := by
  cases c with
  | far => exact strictMono_id
  | near => exact exp_strictMono

lemma toFar_nonneg (h : c.Has q) : 0 ≤ c.toFar q := by
  cases c with
  | far => exact h
  | near => exact (exp_pos q).le

lemma run_toFar {P : ℝ → ℝ} {k : Run} (h : k.Holds (fun q => P (c.toFar q)) u v) : k.Holds P (c.toFar u) (c.toFar v) := by
  cases c with
  | far => exact h
  | near => exact Run.near_holds h

open Classical in
/-- **At an offset the log-likelihood is the sum over the parts**, with the ages that the offset is before. -/
lemma is_parts (H : OffsetData rows x1) (h : c.Has q) (hb : 0 < b) {on : ℝ → Prop} (hon : ∀ row ∈ rows, ∀ t, row.HasAge t → (on (t - x1) ↔ c.Before q (t - x1))) :
    c.logLik rows x1 q a b = partsLogLik c.ages (allParts rows x1 on) (q, a, b) := by
  cases c with
  | far => exact far_is_parts H h hb hon
  | near => exact near_is_parts H hb hon

/-- What the ages that are left out add. -/
noncomputable def leftOut (c : OffsetChart) (rows : List OffsetRow) (x1 : ℝ) (on : ℝ → Prop) (q a b : ℝ) : ℝ :=
  open Classical in (rows.map (OffsetRow.leftOut (c.cum x1 q a b) x1 on)).sum

open Classical in
lemma is_split (H : OffsetData rows x1) (h : c.Has q) (hb : 0 < b) {on : ℝ → Prop} (hon : ∀ d, on d → c.Before q d) :
    c.logLik rows x1 q a b = partsLogLik c.ages (allParts rows x1 on) (q, a, b) + c.leftOut rows x1 on q a b := by
  cases c with
  | far => exact far_split H h hb hon
  | near => exact near_split H hb hon

/-- At each offset there is one top only, and the profile is its height. -/
lemma one_top (H : OffsetData rows x1) (K : OneBest rows x1) (h : c.Has q) : OneTop (c.logLik rows x1) (c.profile rows x1) q := by
  cases c with
  | far =>
    rcases K with ⟨start, -⟩ | ⟨hf, hd⟩
    · exact far_one_top H start h
    · rcases (show 0 ≤ q from h).eq_or_lt with rfl | hq
      · exact gumbel_one_top H (.inr ⟨hf, hd⟩)
      · exact far_one_top_late H hf hd hq
  | near =>
    rcases K with ⟨start, -⟩ | ⟨hf, hd⟩
    · exact near_one_top H start q
    · exact near_one_top_late H hf hd q

end OffsetChart

/-! ## The numbers of a cell -/

/-- **The numbers that the package works out for a cell.** `chart` and the ends `u` and `v`; `w`, the line that it is looked at along (a middle `s0`, the point `(a0, b0)` found there, the way
the best point moves with `s`, and two ways across); `h`, the most that any part of the cell is from the middle; `r`, how far from the line; `g`, how much `b` can change for a step
across; `bl` and `bh`, the ends for `b`, and `J`, the ends for each row's `z`; `m`, the least that the log-likelihood curves down across the line; `k`, the most that its mixed second derivative is;
`B1` and `B2`, the ends for the second derivative along it; `f`, the most that the slope across is at the middle; and `on`, the ages that the offset is before all over the cell.
`eps` is for the ages that it passes, and 0 where there are none. -/
structure CellNumbers where
  chart : OffsetChart
  (u v : ℝ)
  w : Frame
  (h r g bl bh m k B1 B2 f eps : ℝ)
  J : RowPart × ℝ → HazardRange
  on : ℝ → Prop

namespace CellNumbers

variable (N : CellNumbers) (rows : List OffsetRow) (x1 : ℝ)

open Classical in
/-- What the rows add at the ages that are kept. -/
noncomputable def parts : List (RowPart × ℝ) := allParts rows x1 N.on

/-- The slope at the middle in a direction, of the sum over these. -/
noncomputable def slopeIn (ξ : ℝ × ℝ × ℝ) : ℝ := partsFirst N.chart.ages (N.parts rows x1) (N.w.s0, N.w.a0, N.w.b0) ξ

/-- The slope along the line at the middle. The slope of the profile is next to it. -/
noncomputable def slope : ℝ := N.slopeIn rows x1 N.w.line

/-- How far the slope of the profile can be from that, anywhere on the cell: `k f / m + h max(|B1|, |B2 + k² / m|)`. -/
noncomputable def reach : ℝ := N.k * N.f / N.m + N.h * max |N.B1| |N.B2 + N.k ^ 2 / N.m|

/-- The same where ages are passed, without what these rows add. -/
noncomputable def passingReach : ℝ := N.k * ((N.f + N.k * N.h + N.eps) / N.m) + N.h * (max |N.B1| |N.B2 + N.k ^ 2 / N.m| + N.k ^ 2 / N.m)

/-- The log-likelihood at the point found at the middle. -/
noncomputable def found : ℝ := N.chart.logLik rows x1 N.w.s0 N.w.a0 N.w.b0

/-- **What the package checks of the numbers of a cell**: the inequalities of Theorem 8. -/
structure Checks : Prop where
  inChart : N.chart.Has N.u
  middle : N.w.s0 ∈ Icc N.u N.v
  h_low : N.w.s0 - N.u ≤ N.h
  h_high : N.v - N.w.s0 ≤ N.h
  kept : ∀ d, N.on d → N.chart.Before N.v d
  g_nonneg : 0 ≤ N.g
  g_high : N.w.b1 ^ 2 + N.w.b2 ^ 2 ≤ N.g ^ 2
  b_low : N.bl ≤ N.w.b0 - (|N.w.tb| * N.h + N.r * N.g)
  b_high : N.w.b0 + (|N.w.tb| * N.h + N.r * N.g) ≤ N.bh
  ends : ∀ k ∈ N.parts rows x1, k.1.Ends N.chart.ages N.w N.h N.r N.bl N.bh (N.chart.ranges N.u N.v k.1) (N.J k)
  worked : WorkedOut N.w (N.parts rows x1) (fun k => N.chart.ranges N.u N.v k.1) N.J N.bl N.bh N.m N.k N.B1 N.B2
  across : N.slopeIn rows x1 N.w.out1 ^ 2 + N.slopeIn rows x1 N.w.out2 ^ 2 ≤ N.f ^ 2
  m_pos : 0 < N.m
  k_nonneg : 0 ≤ N.k
  f_nonneg : 0 ≤ N.f
  eps_nonneg : 0 ≤ N.eps
  need : (N.f + N.k * N.h + N.eps) / N.m < N.r

/-- The offset passes no age on the cell: each age of a row is one that it is before all over the cell, or is not before at its start. -/
def PassesNone : Prop := N.eps = 0 ∧ ∀ row ∈ rows, ∀ t, row.HasAge t → N.chart.Before N.u (t - x1) → N.on (t - x1)

variable {N rows x1}

namespace Checks

variable (c : N.Checks rows x1)
include c

lemma has {s : ℝ} (hs : s ∈ Icc N.u N.v) : N.chart.Has s := c.inChart.later hs.1

lemma half : ∀ s ∈ Icc N.u N.v, |s - N.w.s0| ≤ N.h := fun s hs => by
  rw [abs_le]; constructor <;> linarith [hs.1, hs.2, c.h_low, c.h_high]

lemma h_pos : 0 ≤ N.h := by linarith [c.middle.1, c.h_low]

lemma r_pos : 0 < N.r :=
  lt_of_le_of_lt (div_nonneg (add_nonneg (add_nonneg c.f_nonneg (mul_nonneg c.k_nonneg c.h_pos)) c.eps_nonneg) c.m_pos.le) c.need

/-- The partial derivatives of the sum over the ages that are kept, and their bounds. -/
lemma bounds (H : OffsetData rows x1) :
    (partsPartials N.chart.ages (N.parts rows x1)).Of (fun s a b => partsLogLik N.chart.ages (N.parts rows x1) (s, a, b)) (N.w.region N.u N.v N.r) ∧
      CellBounds N.w (partsPartials N.chart.ages (N.parts rows x1)) N.u N.v N.r N.m N.k N.B1 N.B2 := by
  classical
  have h1 := c.half
  have h2 := c.r_pos.le
  obtain ⟨start, middle, -, -, kept, g0, gh, bl, bh, ends, worked, -, -, -, -, -, -⟩ := c
  obtain ⟨chart, u, v, w, h, r, g, bl', bh', m, k, B1, B2, f, eps, J, on⟩ := N
  cases chart with
  | far => exact far_cell H kept start h2 middle h1 g0 gh bl bh ends worked
  | near => exact near_cell H kept h2 middle h1 g0 gh bl bh ends worked

lemma checked (H : OffsetData rows x1) : Checked N.w (partsPartials N.chart.ages (N.parts rows x1)) N.u N.v N.h N.r N.m N.k N.B1 N.B2 N.f N.eps where
  middle := c.middle
  half := c.half
  bounds := (c.bounds H).2
  start := by
    obtain ⟨e1, e2, -⟩ := slopes_are N.chart.ages (N.parts rows x1) N.w N.w.s0 N.w.a0 N.w.b0
    rw [e1, e2]; exact c.across
  m_pos := c.m_pos
  k_nonneg := c.k_nonneg
  f_nonneg := c.f_nonneg
  eps_nonneg := c.eps_nonneg
  need := c.need

omit c in
lemma along_is : N.w.along (partsPartials N.chart.ages (N.parts rows x1)) N.w.s0 N.w.a0 N.w.b0 = N.slope rows x1 :=
  (slopes_are N.chart.ages (N.parts rows x1) N.w N.w.s0 N.w.a0 N.w.b0).2.2

lemma tops (H : OffsetData rows x1) (K : OneBest rows x1) : ∀ s ∈ Icc N.u N.v, OneTop (N.chart.logLik rows x1) (N.chart.profile rows x1) s :=
  fun _ hs => OffsetChart.one_top H K (c.has hs)

/-- Where no age is passed the ages that are kept are those that the offset is before, at each offset of the cell. -/
lemma kept_iff (p : N.PassesNone rows x1) {s : ℝ} (hs : s ∈ Icc N.u N.v) : ∀ row ∈ rows, ∀ t, row.HasAge t → (N.on (t - x1) ↔ N.chart.Before s (t - x1)) :=
  fun row hrow t ht => ⟨fun h => OffsetChart.before_earlier (c.has hs) hs.2 (c.kept _ h), fun h => p.2 row hrow t ht (OffsetChart.before_earlier c.inChart hs.1 h)⟩

/-- Then these are the partial derivatives of the log-likelihood itself. -/
lemma whole (H : OffsetData rows x1) (p : N.PassesNone rows x1) :
    (partsPartials N.chart.ages (N.parts rows x1)).Of (N.chart.logLik rows x1) (N.w.region N.u N.v N.r) := by
  refine (c.bounds H).1.congr ?_
  rintro q ⟨s, hs, x, y, hxy, rfl⟩
  exact OffsetChart.is_parts H (c.has hs) ((c.bounds H).2.up s hs x y hxy) (c.kept_iff p hs)

lemma checked0 (H : OffsetData rows x1) (p : N.PassesNone rows x1) : Checked N.w (partsPartials N.chart.ages (N.parts rows x1)) N.u N.v N.h N.r N.m N.k N.B1 N.B2 N.f 0 :=
  p.1 ▸ c.checked H

end Checks

end CellNumbers

end

section

/-! ## Signs -/

/-- 1 for up and -1 for down. -/
def upward (up : Bool) : ℝ := if up then 1 else -1

/-- What a function does on a cell by whether it rises at its start and at its end. -/
def Run.between : Bool → Bool → Run
  | true, true => .rises
  | true, false => .hill
  | false, true => .valley
  | false, false => .falls

variable {rows : List OffsetRow} {x1 : ℝ}

open Classical in
/-- The slope of the log-likelihood in the chart's own coordinate at the point `(q, a, b)`: of the parts whose ages the offset is before. -/
noncomputable def OffsetChart.slopeAt (c : OffsetChart) (rows : List OffsetRow) (x1 q a b : ℝ) : ℝ :=
  partsFirst c.ages (allParts rows x1 (c.Before q)) (q, a, b) (1, 0, 0)

/-- At the offset `q` of the chart, with the best scale and shape there, the likelihood rises with `q`, or falls. -/
def SlopeSign (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (q : ℝ) (up : Bool) : Prop :=
  ∀ a b, BestAt (c.logLik rows x1) q a b → 0 < upward up * c.slopeAt rows x1 q a b

namespace CellNumbers.Checks

variable {N : CellNumbers} (c : N.Checks rows x1) (H : OffsetData rows x1) (K : OneBest rows x1) (p : N.PassesNone rows x1)
include c H K p

omit H K in
open Classical in
/-- On a cell that passes no age the parts are at each offset of it those whose ages the offset is before. -/
lemma parts_at {q : ℝ} (hq : q ∈ Icc N.u N.v) : N.parts rows x1 = allParts rows x1 (N.chart.Before q) := by
  unfold CellNumbers.parts allParts
  exact List.flatMap_congr fun row hrow => OffsetRow.parts_congr (c.kept_iff p hq row hrow)

omit H K in
/-- So the slope is that of the cell's own parts. -/
lemma slope_same {q : ℝ} (hq : q ∈ Icc N.u N.v) (a b : ℝ) : N.chart.slopeAt rows x1 q a b = (partsPartials N.chart.ages (N.parts rows x1)).s q a b := by
  rw [c.parts_at p hq]; rfl

lemma best {q : ℝ} (hq : q ∈ Icc N.u N.v) : ∃ a b, BestAt (N.chart.logLik rows x1) q a b := by
  obtain ⟨x, y, -, h, -⟩ := cell_best (c.checked0 H p) (c.whole H p) (c.tops H K) q hq
  exact ⟨_, _, h⟩

/-- **A cell on which the slope of the profile has one sign.** -/
theorem one_sign {up : Bool} (big : N.reach < upward up * N.slope rows x1) :
    (Run.between up up).Holds (N.chart.profile rows x1) N.u N.v ∧ ∀ q ∈ Icc N.u N.v, SlopeSign rows x1 N.chart q up := by
  have e := along_is (N := N) (rows := rows) (x1 := x1)
  unfold CellNumbers.reach at big
  cases up with
  | true =>
    simp only [upward, ite_true, one_mul] at big
    obtain ⟨h1, h2⟩ := cell_rises (c.checked0 H p) (c.whole H p) (c.tops H K) (by rw [e]; linarith)
    refine ⟨h1, fun q hq a b hb => ?_⟩
    rw [c.slope_same p hq]; simpa [upward] using h2 q hq a b hb
  | false =>
    simp only [upward, Bool.false_eq_true, ite_false, neg_mul, one_mul] at big
    obtain ⟨h1, h2⟩ := cell_falls (c.checked0 H p) (c.whole H p) (c.tops H K) (by rw [e]; linarith)
    refine ⟨h1, fun q hq a b hb => ?_⟩
    rw [c.slope_same p hq]; simpa [upward] using h2 q hq a b hb

/-- **A cell on which the slope only rises or only falls**, with a sign at each end. -/
theorem one_bend (wide : N.u < N.v) (bend : 0 < N.B1 ∨ N.B2 + N.k ^ 2 / N.m < 0) {start stop : Bool} (h1 : SlopeSign rows x1 N.chart N.u start) (h2 : SlopeSign rows x1 N.chart N.v stop) :
    (Run.between start stop).Holds (N.chart.profile rows x1) N.u N.v := by
  obtain ⟨a, b, hb⟩ := c.best H K p (q := N.u) ⟨le_rfl, wide.le⟩
  obtain ⟨a', b', hb'⟩ := c.best H K p (q := N.v) ⟨wide.le, le_rfl⟩
  have hs := h1 a b hb
  have hs' := h2 a' b' hb'
  rw [c.slope_same p ⟨le_rfl, wide.le⟩] at hs
  rw [c.slope_same p ⟨wide.le, le_rfl⟩] at hs'
  have ne : ∀ {up : Bool} {x : ℝ}, 0 < upward up * x → x ≠ 0 := fun h e => by rw [e, mul_zero] at h; exact lt_irrefl _ h
  have key := cell_turns (c.checked0 H p) (c.whole H p) (c.tops H K) wide bend hb hb' (ne hs) (ne hs')
  convert key using 1
  cases start <;> cases stop <;> simp only [upward, ite_true, Bool.false_eq_true, ite_false, neg_mul, one_mul, Left.neg_pos_iff] at hs hs' <;>
    simp [Run.between, Run.ofSlopes, hs, hs', hs.not_gt, hs'.not_gt]

end CellNumbers.Checks

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## The slope at an offset, where the ages near it are passed -/

lemma ages_finite (rows : List OffsetRow) : {t | ∃ row ∈ rows, row.HasAge t}.Finite := by
  have e : {t | ∃ row ∈ rows, row.HasAge t} = ⋃ row ∈ {row | row ∈ rows}, {t | row.HasAge t} := by ext t; simp
  rw [e]
  refine Set.Finite.biUnion (List.finite_toSet rows) fun row _ => ?_
  obtain ⟨seen, l, r, n⟩ := row
  have h1 : {t : ℝ | l = t}.Finite := by
    refine Set.Subsingleton.finite fun s hs t ht => ?_
    have : ((s : ℝ) : WithBot ℝ) = t := (show l = s from hs).symm.trans ht
    exact WithBot.coe_injective this
  cases seen with
  | failedAt x => exact (h1.union (Set.finite_singleton x)).subset fun t ht => ht
  | running x => exact (h1.union (Set.finite_singleton x)).subset fun t ht => ht
  | failedBy x => exact (h1.union (Set.finite_singleton x)).subset fun t ht => ht
  | failedBetween u v => exact (h1.union (Set.toFinite {u, v})).subset fun t ht => ht

namespace OffsetChart

variable {c : OffsetChart} {q : ℝ}

lemma before_near {d : ℝ} (h : c.Before q d) : ∀ᶠ s in 𝓝 q, c.Before s d := by
  cases c with
  | far =>
    have : ContinuousAt (fun s : ℝ => 1 + s * d) q := by fun_prop
    exact this.eventually_const_lt (show 0 < 1 + q * d from h)
  | near =>
    have : ContinuousAt (fun s : ℝ => d + exp (-s)) q := by fun_prop
    exact this.eventually_const_lt (show 0 < d + exp (-q) from h)

lemma past_near {d : ℝ} (h : ¬c.Before q d) (h' : ¬c.AtAge q d) : ∀ᶠ s in 𝓝 q, ¬c.Before s d := by
  cases c with
  | far =>
    have k : ContinuousAt (fun s : ℝ => 1 + s * d) q := by fun_prop
    have h : ¬0 < 1 + q * d := h
    have h' : ¬1 + q * d = 0 := h'
    filter_upwards [k.eventually_lt_const (lt_of_le_of_ne (not_lt.mp h) h')] with s hs hb
    exact lt_asymm hs (show 0 < 1 + s * d from hb)
  | near =>
    have k : ContinuousAt (fun s : ℝ => d + exp (-s)) q := by fun_prop
    have h : ¬0 < d + exp (-q) := h
    have h' : ¬d + exp (-q) = 0 := h'
    filter_upwards [k.eventually_lt_const (lt_of_le_of_ne (not_lt.mp h) h')] with s hs hb
    exact lt_asymm hs (show 0 < d + exp (-s) from hb)

open Classical in
/-- The slopes of the log-likelihood at an offset, from a side on which the ages stay as they are at the offset. -/
lemma slopes_near (H : OffsetData rows x1) (h : c.Has q) {a b : ℝ} (hb : 0 < b) {K : Set (ℝ × ℝ × ℝ)} (hK : ∀ p ∈ K, c.Has p.1)
    (same : ∀ᶠ s in 𝓝 q, ∀ t ∈ {t | ∃ row ∈ rows, row.HasAge t}, (∃ p ∈ K, p.1 = s) → ¬c.Before q (t - x1) → ¬c.Before s (t - x1)) :
    HasFDerivWithinAt (fun p : ℝ × ℝ × ℝ => c.logLik rows x1 p.1 p.2.1 p.2.2) (slopeMap (c.slopeAt rows x1 q a b)
      (partsFirst c.ages (allParts rows x1 (c.Before q)) (q, a, b) (0, 1, 0)) (partsFirst c.ages (allParts rows x1 (c.Before q)) (q, a, b) (0, 0, 1))) K (q, a, b) := by
  have ah : ∀ k ∈ allParts rows x1 (c.Before q), k.1.Ahead c.ages q :=
    allParts_ahead (C := c.ages) H (fun d hd => ahead_of h (before_known h hd)) fun d hd => ahead_of h hd
  have k := (parts_first (C := c.ages) (q := (q, a, b)) hb ah).within (K := K) (F := fun s a b => partsLogLik c.ages (allParts rows x1 (c.Before q)) (s, a, b))
    (Fs := c.slopeAt rows x1) (Fa := fun _ _ _ => partsFirst c.ages (allParts rows x1 (c.Before q)) (q, a, b) (0, 1, 0))
    (Fb := fun _ _ _ => partsFirst c.ages (allParts rows x1 (c.Before q)) (q, a, b) (0, 0, 1)) rfl rfl rfl
  refine k.congr_of_eventuallyEq ?_ (is_parts H h hb fun _ _ _ _ => Iff.rfl)
  have keep : ∀ᶠ s in 𝓝 q, ∀ t ∈ {t | ∃ row ∈ rows, row.HasAge t}, c.Before q (t - x1) → c.Before s (t - x1) :=
    (Filter.eventually_all_finite (ages_finite rows)).mpr fun t _ => by
      by_cases hc : c.Before q (t - x1)
      · filter_upwards [before_near hc] with s hs _ using hs
      · exact Filter.Eventually.of_forall fun s hs => absurd hs hc
  have at1 : Tendsto (fun p : ℝ × ℝ × ℝ => p.1) (𝓝[K] (q, a, b)) (𝓝 q) := (continuous_fst.tendsto (q, a, b)).mono_left nhdsWithin_le_nhds
  have pos : ∀ᶠ p : ℝ × ℝ × ℝ in 𝓝[K] (q, a, b), 0 < p.2.2 :=
    ((continuous_snd.comp continuous_snd).tendsto (q, a, b)).mono_left nhdsWithin_le_nhds |>.eventually (lt_mem_nhds hb)
  filter_upwards [at1.eventually keep, at1.eventually same, pos, self_mem_nhdsWithin] with p h1 h2 h3 h4
  exact is_parts H (hK p h4) h3 fun row hrow t ht => ⟨h1 t ⟨row, hrow, ht⟩, fun hs => not_not.mp fun hn => h2 t ⟨row, hrow, ht⟩ ⟨p, h4, rfl⟩ hn hs⟩

end OffsetChart

namespace CellNumbers

/-- What the ages that are left out on the cell add. -/
noncomputable def leftOut (N : CellNumbers) (rows : List OffsetRow) (x1 : ℝ) : ℝ → ℝ → ℝ → ℝ := N.chart.leftOut rows x1 N.on

/-- **What the package checks where the offset passes ages on the cell**, beside `Checks`: how much the rows with these ages change across the line (`eps`) and, for a cell on which the
profile rises, how much they can take off with the offset (`more`), or add on one on which it falls. -/
structure Passes (N : CellNumbers) (rows : List OffsetRow) (x1 : ℝ) (up : Bool) (more : ℝ) : Prop where
  small : SmallAcross N.w (N.leftOut rows x1) N.u N.v N.r N.eps
  along : if up then FallsAtMost N.w (N.leftOut rows x1) N.u N.v N.r more else RisesAtMost N.w (N.leftOut rows x1) N.u N.v N.r more

namespace Checks

variable {N : CellNumbers} (c : N.Checks rows x1) (H : OffsetData rows x1) (K : OneBest rows x1)
include c H K

/-- **A cell on which the offset passes ages**, and on which the profile rises, or falls, all the same. At its ends, and at any other offset of it that is not one of the ages, the
slope has that sign. -/
theorem one_sign_passing {up : Bool} {more : ℝ} (P : N.Passes rows x1 up more) (big : N.passingReach + more < upward up * N.slope rows x1) :
    (Run.between up up).Holds (N.chart.profile rows x1) N.u N.v ∧
      (N.u < N.v → ∀ q ∈ Icc N.u N.v, (∀ row ∈ rows, ∀ t, row.HasAge t → ¬N.chart.AtAge q (t - x1)) → SlopeSign rows x1 N.chart q up) := by
  classical
  have e := along_is (N := N) (rows := rows) (x1 := x1)
  have num : N.h * max |N.B1| |N.B2| ≤ N.h * (max |N.B1| |N.B2 + N.k ^ 2 / N.m| + N.k ^ 2 / N.m) := mul_le_mul_of_nonneg_left (passing_numbers c.m_pos) c.h_pos
  have split : ∀ s ∈ Icc N.u N.v, ∀ a b, 0 < b → N.chart.logLik rows x1 s a b = partsLogLik N.chart.ages (N.parts rows x1) (s, a, b) + N.leftOut rows x1 s a b :=
    fun s hs a b hb => OffsetChart.is_split H (c.has hs) hb fun d hd => OffsetChart.before_earlier (c.has hs) hs.2 (c.kept d hd)
  have hd := (c.bounds H).1
  have ch := c.checked H
  have tops := c.tops H K
  unfold CellNumbers.passingReach at big
  have slope : ∀ q ∈ Icc N.u N.v, (∀ row ∈ rows, ∀ t, row.HasAge t → ¬N.chart.AtAge q (t - x1)) → ∀ a b, 0 < b →
      HasFDerivWithinAt (fun p : ℝ × ℝ × ℝ => N.chart.logLik rows x1 p.1 p.2.1 p.2.2) (slopeMap (N.chart.slopeAt rows x1 q a b)
        (partsFirst N.chart.ages (allParts rows x1 (N.chart.Before q)) (q, a, b) (0, 1, 0)) (partsFirst N.chart.ages (allParts rows x1 (N.chart.Before q)) (q, a, b) (0, 0, 1)))
        (Icc N.u N.v ×ˢ univ) (q, a, b) := fun q hq off a b hb => by
    refine OffsetChart.slopes_near H (c.has hq) hb (fun p hp => c.has hp.1) ?_
    refine (Filter.eventually_all_finite (ages_finite rows)).mpr fun t ht => ?_
    obtain ⟨row, hrow, ht⟩ := ht
    by_cases hc : N.chart.Before q (t - x1)
    · exact Filter.Eventually.of_forall fun s _ hs => absurd hc hs
    · filter_upwards [OffsetChart.past_near hc (off row hrow t ht)] with s hs _ _ using hs
  cases up with
  | true =>
    have along := P.along
    simp only [ite_true] at along
    simp only [upward, ite_true, one_mul] at big
    refine ⟨passing_rises ch hd P.small split tops along (by rw [e]; linarith), fun wide q hq off a b hb => ?_⟩
    have := (passing_slope ch hd P.small split tops wide hq hb (slope q hq off a b hb.1)).1 more along
    rw [e] at this
    simp only [upward, ite_true, one_mul]; linarith
  | false =>
    have along := P.along
    simp only [Bool.false_eq_true, ite_false] at along
    simp only [upward, Bool.false_eq_true, ite_false, neg_mul, one_mul] at big
    refine ⟨passing_falls ch hd P.small split tops along (by rw [e]; linarith), fun wide q hq off a b hb => ?_⟩
    have := (passing_slope ch hd P.small split tops wide hq hb (slope q hq off a b hb.1)).2 more along
    rw [e] at this
    simp only [upward, Bool.false_eq_true, ite_false, neg_mul, one_mul]; linarith

end Checks

end CellNumbers

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## The best scale and shape in a chart and in the data's own terms -/

namespace OffsetChart

variable {c : OffsetChart} {q : ℝ}

lemma offset_is (hs : 0 < c.toFar q) : x1 - 1 / c.toFar q < x1 := by have := one_div_pos.mpr hs; linarith

/-- A point of the chart as an offset with a scale and a shape, and back. -/
lemma same_law (H : OffsetData rows x1) (hs : 0 < c.toFar q) : ∃ (A : ℝ → ℝ → ℝ) (C : ℝ → ℝ → ℝ × ℝ) (g : ℝ), 0 < g ∧
    (∀ a b, 0 < b → 0 < A a b ∧ C (A a b) (b * g) = (a, b) ∧ c.logLik rows x1 q a b = offsetLogLik rows (x1 - 1 / c.toFar q) (A a b) (b * g)) ∧
    ∀ alpha beta, 0 < alpha → 0 < beta → 0 < (C alpha beta).2 ∧ offsetLogLik rows (x1 - 1 / c.toFar q) alpha beta = c.logLik rows x1 q (C alpha beta).1 (C alpha beta).2 := by
  cases c with
  | far =>
    have hs : 0 < q := hs
    refine ⟨farScale q, fun alpha beta => (-(beta * log (q * alpha)), beta * q), 1 / q, one_div_pos.mpr hs, fun a b hb => ⟨farScale_pos hs a b, ?_, ?_⟩,
      fun alpha beta ha hb => ⟨mul_pos hb hs, offset_is_far H hs ha hb⟩⟩
    · refine Prod.ext ?_ (by field_simp)
      show -(b * (1 / q) * log (q * farScale q a b)) = a
      rw [show q * farScale q a b = exp (-(q * a / b)) by unfold farScale; field_simp, log_exp]; field_simp
    · rw [show b * (1 / q) = b / q by ring]; exact far_is_offset H hs hb
  | near =>
    have e : 1 / exp q = exp (-q) := by rw [exp_neg, one_div]
    refine ⟨fun a b => exp (-(a / b)), fun alpha beta => (-(beta * log alpha), beta), 1, one_pos, fun a b hb => ⟨exp_pos _, ?_, ?_⟩, fun alpha beta ha hb => ⟨hb, ?_⟩⟩
    · refine Prod.ext ?_ (by simp)
      show -(b * 1 * log (exp (-(a / b)))) = a
      rw [log_exp]; field_simp
    · rw [mul_one]; show nearLogLik _ _ _ _ _ = offsetLogLik rows (x1 - 1 / exp q) _ _; rw [e]; exact near_is_offset H hb
    · show offsetLogLik rows (x1 - 1 / exp q) _ _ = _; rw [e]; exact offset_is_near H ha hb

/-- The best point of a chart is the best scale and shape. -/
lemma best_is (H : OffsetData rows x1) (hs : 0 < c.toFar q) {a b : ℝ} (h : BestAt (c.logLik rows x1) q a b) : ∃ alpha beta, IsBestAt rows (x1 - 1 / c.toFar q) alpha beta := by
  obtain ⟨A, C, g, hg, h1, h2⟩ := same_law (rows := rows) H hs
  obtain ⟨hA, -, e⟩ := h1 a b h.1
  refine ⟨A a b, b * g, hA, mul_pos h.1 hg, fun a' b' ha' hb' => ?_⟩
  obtain ⟨p, e'⟩ := h2 a' b' ha' hb'
  rw [e', ← e]
  by_cases c0 : ((C a' b').1, (C a' b').2) = (a, b)
  · rw [(Prod.mk.inj c0).1, (Prod.mk.inj c0).2]
  · exact (h.2 _ _ p c0).le

/-- And the best scale and shape are the best point, better than all others. -/
lemma best_at (H : OffsetData rows x1) (K : OneBest rows x1) (hs : 0 < c.toFar q) (h : ∃ alpha beta, IsBestAt rows (x1 - 1 / c.toFar q) alpha beta) :
    ∃ a b, BestAt (c.logLik rows x1) q a b := by
  obtain ⟨alpha, beta, ha, hb, hm⟩ := h
  obtain ⟨A, C, g, hg, h1, h2⟩ := same_law (rows := rows) H hs
  obtain ⟨p, e⟩ := h2 alpha beta ha hb
  obtain ⟨A', C', hA, hC, conc⟩ := strict_chart H K
  have af := H.after (offset_is (c := c) (x1 := x1) hs)
  have oD : IsOpen {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} := show IsOpen ({p : ℝ × ℝ | 0 < p.1} ∩ {p | 0 < p.2}) from
    (isOpen_lt continuous_const continuous_fst).inter (isOpen_lt continuous_const continuous_snd)
  have tp : IsTop (rows.map (OffsetRow.less (x1 - 1 / c.toFar q))) alpha beta := by
    refine ⟨ha, hb, ?_⟩
    filter_upwards [oD.mem_nhds (show (alpha, beta) ∈ {p : ℝ × ℝ | 0 < p.1 ∧ 0 < p.2} from ⟨ha, hb⟩)] with q hq
    rw [← offsetLogLik_less hq.2 af, ← offsetLogLik_less hb af]; exact hm _ _ hq.1 hq.2
  have strict := top_is_best_of_chart (conc _ (offset_is hs)) (fun p hp => (hA p hp).2) hC tp
  refine ⟨(C alpha beta).1, (C alpha beta).2, p, fun a' b' hb' hne => ?_⟩
  obtain ⟨hA', back, e'⟩ := h1 a' b' hb'
  rw [← e, e']
  have ne : (A a' b', b' * g) ≠ (alpha, beta) := fun k => hne (by
    obtain ⟨k1, k2⟩ := Prod.mk.inj k
    rw [← back, k1, k2])
  have := strict _ _ hA' (mul_pos hb' hg) ne
  rwa [← offsetLogLik_less (mul_pos hb' hg) af, ← offsetLogLik_less hb af] at this

/-- No point of a chart is above the profile. -/
lemma le_profile_at (H : OffsetData rows x1) (hs : 0 < c.toFar q) (h : ∃ alpha beta, IsBestAt rows (x1 - 1 / c.toFar q) alpha beta) {a b : ℝ} (hb : 0 < b) :
    c.logLik rows x1 q a b ≤ c.profile rows x1 q := by
  obtain ⟨alpha, beta, h⟩ := h
  obtain ⟨A, C, g, hg, h1, h2⟩ := same_law (rows := rows) H hs
  obtain ⟨hA, -, e⟩ := h1 a b hb
  rw [e, show c.profile rows x1 q = _ from profile_is_best hs h]
  exact h.2.2 _ _ hA (mul_pos hb hg)

end OffsetChart

end

section

/-! ## Counting -/

/-- What is known of a function on a cell: it rises at the start, if `start` says so; it falls at the end, if `stop` does not say that it rises; and inside there is one peak, or none. -/
structure CellShape (P : ℝ → ℝ) (u v : ℝ) (start stop peak : Bool) : Prop where
  first : start = true → ∃ w, u < w ∧ StrictMonoOn P (Icc u w)
  final : stop = false → ∃ w, w < v ∧ StrictAntiOn P (Icc w v)
  one : peak = true → ∃ m ∈ Ioo u v, IsLocalMax P m ∧ ∀ s ∈ Ioo u v, IsLocalMax P s → s = m
  zero : peak = false → ∀ s ∈ Ioo u v, ¬IsLocalMax P s

lemma CellShape.of_run {P : ℝ → ℝ} {u v : ℝ} (huv : u < v) {start stop : Bool} (h : (Run.between start stop).Holds P u v) : CellShape P u v start stop (start && !stop) where
  first e := (Run.start h huv).1 (by subst e; cases stop <;> trivial)
  final e := (Run.stop h huv).2 (by subst e; cases start <;> exact fun h => h)
  one e := (Run.inside h).1 (by cases start <;> cases stop <;> simp_all [Run.between])
  zero e := (Run.inside h).2 (by cases start <;> cases stop <;> simp_all [Run.between])

/-- **As many peaks as cells with one.** The cells cover the range from `e 0` on, up to a last stretch on which there is none; and no cell on which the function rises to its end is
followed by one on which it falls from the start. Then every peak is inside a cell with one, and they are as many as these. -/
theorem peaks_by_cell {P : ℝ → ℝ} (e : ℕ → ℝ) {start stop peak : ℕ → Bool} {n : ℕ} (order : ∀ i < n, e i < e (i + 1))
    (cells : ∀ i < n, CellShape P (e i) (e (i + 1)) (start i) (stop i) (peak i)) (agree : ∀ i, i + 1 < n → stop i = true → start (i + 1) = true)
    (last : ∀ s, e n ≤ s → ¬(e 0 < s ∧ IsLocalMax P s)) :
    (∀ s, e 0 < s → IsLocalMax P s → ∃ i < n, peak i = true ∧ s ∈ Ioo (e i) (e (i + 1))) ∧
      {s | e 0 < s ∧ IsLocalMax P s}.encard = {i | i < n ∧ peak i = true}.encard := by
  classical
  have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j hj ih => exact fun h => (ih (by omega)).trans (order j (by omega)).le
  have place : ∀ s, e 0 < s → IsLocalMax P s → ∃ i < n, peak i = true ∧ s ∈ Ioo (e i) (e (i + 1)) := fun s h0 hs => by
    have hn : s < e n := not_le.mp fun h => last s h ⟨h0, hs⟩
    have ex : ∃ j, s ≤ e j := ⟨n, hn.le⟩
    obtain ⟨j, hj, hmin⟩ : ∃ j, s ≤ e j ∧ ∀ i < j, ¬s ≤ e i := ⟨Nat.find ex, Nat.find_spec ex, fun i hi => Nat.find_min ex hi⟩
    obtain rfl | ⟨i, rfl⟩ : j = 0 ∨ ∃ i, j = i + 1 := by rcases j with - | i; exacts [Or.inl rfl, Or.inr ⟨i, rfl⟩]
    · exact absurd hj (not_le.mpr h0)
    have low : e i < s := not_le.mp (hmin i (Nat.lt_succ_self i))
    have hi : i < n := by
      by_contra c
      exact hmin n (by omega) hn.le
    have C := cells i hi
    rcases hj.lt_or_eq with high | rfl
    · refine ⟨i, hi, ?_, low, high⟩
      by_contra c
      exact C.zero (by simpa using c) s ⟨low, high⟩ hs
    · exfalso
      cases hst : stop i with
      | false =>
        obtain ⟨w, hw, h⟩ := C.final hst
        exact no_max_of_fall h ⟨hw, le_rfl⟩ hs
      | true =>
        have hi' : i + 1 < n := by
          rcases Nat.lt_or_ge (i + 1) n with h | h
          · exact h
          · obtain rfl : n = i + 1 := by omega
            exact absurd hn (lt_irrefl _)
        obtain ⟨w, hw, h⟩ := (cells _ hi').first (agree i hi' hst)
        exact no_max_of_rise h ⟨le_rfl, hw⟩ hs
  refine ⟨place, ?_⟩
  have ex : ∀ i : ℕ, ∃ m : ℝ, i < n → peak i = true → m ∈ Ioo (e i) (e (i + 1)) ∧ IsLocalMax P m ∧ ∀ s ∈ Ioo (e i) (e (i + 1)), IsLocalMax P s → s = m := fun i => by
    by_cases h : i < n ∧ peak i = true
    · obtain ⟨m, h1, h2, h3⟩ := (cells i h.1).one h.2; exact ⟨m, fun _ _ => ⟨h1, h2, h3⟩⟩
    · exact ⟨0, fun h1 h2 => absurd ⟨h1, h2⟩ h⟩
  choose m hm using ex
  have im : {s | e 0 < s ∧ IsLocalMax P s} = m '' {i | i < n ∧ peak i = true} := by
    ext s; constructor
    · rintro ⟨h0, hs⟩
      obtain ⟨i, hi, hp, hin⟩ := place s h0 hs
      exact ⟨i, ⟨hi, hp⟩, ((hm i hi hp).2.2 s hin hs).symm⟩
    · rintro ⟨i, ⟨hi, hp⟩, rfl⟩
      exact ⟨(up 0 i (Nat.zero_le _) hi.le).trans_lt (hm i hi hp).1.1, (hm i hi hp).2.1⟩
  rw [im]
  refine InjOn.encard_image ?_
  rintro i ⟨hi, hp⟩ j ⟨hj, hp'⟩ hij
  have h1 := (hm i hi hp).1
  have h2 := (hm j hj hp').1
  rw [← hij] at h2
  rcases lt_trichotomy i j with h | h | h
  · exact absurd (h1.2.trans_le (up (i + 1) j h hj.le)) (not_lt.mpr h2.1.le)
  · exact h
  · exact absurd (h2.2.trans_le (up (j + 1) i h hi.le)) (not_lt.mpr h1.1.le)

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## What a settled cell is -/

/-- **How the sign of the slope at an offset is known**: from the numbers of a cell that the offset is on, which is a cell next to it, or one without a width at the offset.

* `cell`: the offset passes no age on that cell;
* `passing`: it passes some there, but the offset asked about is at none of them;
* `beyond`: the same for the rows as they are once the offset is past the age `p` (`rowsBeyond`), where it is past `p`. This is how the sign is known after a cell with a peak at an age or before it. -/
inductive SignKnown (x1 : ℝ) (c : OffsetChart) (q : ℝ) (up : Bool) : List OffsetRow → Prop
  | cell {rows : List OffsetRow} (N : CellNumbers) (chart : N.chart = c) (on : q ∈ Icc N.u N.v) (checks : N.Checks rows x1) (none : N.PassesNone rows x1)
      (big : N.reach < upward up * N.slope rows x1) : SignKnown x1 c q up rows
  | passing {rows : List OffsetRow} (N : CellNumbers) (more : ℝ) (chart : N.chart = c) (wide : N.u < N.v) (on : q ∈ Icc N.u N.v) (checks : N.Checks rows x1) (passes : N.Passes rows x1 up more)
      (big : N.passingReach + more < upward up * N.slope rows x1) (off : ∀ row ∈ rows, ∀ t, row.HasAge t → ¬c.AtAge q (t - x1)) : SignKnown x1 c q up rows
  | beyond {rows : List OffsetRow} (p : ℝ) (start : ∀ row ∈ rows, row.l = ⊥) (early : p < x1) (has : c.Has q) (behind : ¬c.Before q (p - x1)) (h : SignKnown x1 c q up (rowsBeyond p rows)) :
      SignKnown x1 c q up rows

/-- Past the age `p` the parts of the rows are those of the rows beyond it. -/
lemma parts_beyond {p : ℝ} {on : ℝ → Prop} [DecidablePred on] (start : ∀ row ∈ rows, row.l = ⊥) (off : ¬on (p - x1)) : allParts (rowsBeyond p rows) x1 on = allParts rows x1 on := by
  unfold allParts rowsBeyond
  induction rows with
  | nil => rfl
  | cons row rows ih =>
    have ih := ih fun r hr => start r (List.mem_cons_of_mem _ hr)
    have h0 := start row List.mem_cons_self
    obtain ⟨seen, l, r, n⟩ := row
    obtain rfl : l = ⊥ := h0
    cases seen with
    | running t =>
      by_cases e : t = p
      · subst e
        rw [List.filterMap_cons_none (by simp [OffsetRow.beyondAge]), ih, List.flatMap_cons]
        simp [OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, off]
      · rw [List.filterMap_cons_some (b := ⟨.running t, ⊥, r, n⟩) (by simp [OffsetRow.beyondAge, e]), List.flatMap_cons, List.flatMap_cons, ih]
    | failedBetween t q =>
      by_cases e : t = p
      · subst e
        rw [List.filterMap_cons_some (b := ⟨.failedBy q, ⊥, r, n⟩) (by simp [OffsetRow.beyondAge]), List.flatMap_cons, List.flatMap_cons, ih]
        simp [OffsetRow.parts, OffsetRow.seenPart, OffsetRow.entryPart, off]
      · rw [List.filterMap_cons_some (b := ⟨.failedBetween t q, ⊥, r, n⟩) (by simp [OffsetRow.beyondAge, e]), List.flatMap_cons, List.flatMap_cons, ih]
    | failedAt t => rw [List.filterMap_cons_some (b := ⟨.failedAt t, ⊥, r, n⟩) (by simp [OffsetRow.beyondAge]), List.flatMap_cons, List.flatMap_cons, ih]
    | failedBy t => rw [List.filterMap_cons_some (b := ⟨.failedBy t, ⊥, r, n⟩) (by simp [OffsetRow.beyondAge]), List.flatMap_cons, List.flatMap_cons, ih]

/-- The rows beyond an age before `x1` still have a failure at a known age or in a range from `x1` on. -/
lemma beyond_failure {p : ℝ} (start : ∀ row ∈ rows, row.l = ⊥) (early : p < x1) (K : OneBest rows x1) : OneBest (rowsBeyond p rows) x1 := by
  refine .inl ⟨beyond_start start, ?_⟩
  have key : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b := by
    rcases K with ⟨-, h⟩ | ⟨-, row, hrow, h⟩
    · exact h
    · exact ⟨row, hrow, .inl h⟩
  obtain ⟨row, hrow, h⟩ := key
  refine ⟨row, List.mem_filterMap.mpr ⟨row, hrow, ?_⟩, h⟩
  unfold OffsetRow.beyondAge
  rcases h with ⟨x, e⟩ | ⟨a, b, ha, e⟩
  · simp only [e]
  · have : a ≠ p := by linarith [ha, early] |> fun (h : p < a) => h.ne'
    simp only [e, ite_eq_right this]

/-- Past the age the log-likelihood and its slope are those of the rows beyond it. -/
lemma sign_past {p : ℝ} (H : OffsetData rows x1) (start : ∀ row ∈ rows, row.l = ⊥) {c : OffsetChart} {q : ℝ} {up : Bool} (h : c.Has q) (behind : ¬c.Before q (p - x1))
    (k : SlopeSign (rowsBeyond p rows) x1 c q up) : SlopeSign rows x1 c q up := by
  classical
  have e := parts_beyond (rows := rows) (x1 := x1) (p := p) (on := c.Before q) start behind
  have same : ∀ a b, 0 < b → c.logLik (rowsBeyond p rows) x1 q a b = c.logLik rows x1 q a b := fun a b hb => by
    rw [OffsetChart.is_parts H h hb fun _ _ _ _ => Iff.rfl, OffsetChart.is_parts (beyond_data H) h hb fun _ _ _ _ => Iff.rfl, e]
  intro a b hb
  have := k a b ⟨hb.1, fun a' b' hb' hne => by rw [same _ _ hb', same _ _ hb.1]; exact hb.2 a' b' hb' hne⟩
  unfold OffsetChart.slopeAt at this ⊢
  rwa [e] at this

/-- **A settled cell**, from `u` to `v` of a chart. `start` and `stop` say whether the profile rises at its two ends. There are three ways:

* the slope at the middle is more than the slope of the profile can be from it anywhere on the cell (`oneSign`): the profile rises all over it, or falls;
* the slope of the profile only rises or only falls (`oneBend`), and its sign at the two ends is known;
* the offset passes ages on the cell, and the slope at the middle is more than all that this can change (`passing`).

The hypotheses are the inequalities between numbers that the package checks. -/
inductive SettledCell (rows : List OffsetRow) (x1 : ℝ) : OffsetChart → ℝ → ℝ → Bool → Bool → Prop
  | oneSign (N : CellNumbers) (up : Bool) (checks : N.Checks rows x1) (none : N.PassesNone rows x1) (big : N.reach < upward up * N.slope rows x1) :
      SettledCell rows x1 N.chart N.u N.v up up
  | oneBend (N : CellNumbers) (start stop : Bool) (checks : N.Checks rows x1) (none : N.PassesNone rows x1) (bend : 0 < N.B1 ∨ N.B2 + N.k ^ 2 / N.m < 0)
      (first : SignKnown x1 N.chart N.u start rows) (final : SignKnown x1 N.chart N.v stop rows) : SettledCell rows x1 N.chart N.u N.v start stop
  | passing (N : CellNumbers) (up : Bool) (more : ℝ) (checks : N.Checks rows x1) (passes : N.Passes rows x1 up more)
      (big : N.passingReach + more < upward up * N.slope rows x1) : SettledCell rows x1 N.chart N.u N.v up up

lemma SignKnown.sign {c : OffsetChart} {q : ℝ} {up : Bool} (h : SignKnown x1 c q up rows) (H : OffsetData rows x1) (K : OneBest rows x1) : SlopeSign rows x1 c q up := by
  induction h with
  | cell N chart on checks none big => subst chart; exact (checks.one_sign H K none big).2 q on
  | passing N more chart wide on checks passes big off => subst chart; exact (checks.one_sign_passing H K passes big).2 wide q on off
  | beyond p start early has behind h ih => exact sign_past H start has behind (ih (beyond_data H) (beyond_failure start early K))

/-- What the profile does on a settled cell. -/
theorem SettledCell.run (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v : ℝ} {start stop : Bool} (h : SettledCell rows x1 c u v start stop) (wide : u < v) :
    (Run.between start stop).Holds (c.profile rows x1) u v := by
  cases h with
  | oneSign N up checks none big => exact (checks.one_sign H K none big).1
  | oneBend N _ _ checks none bend first final => exact checks.one_bend H K none wide bend (first.sign H K) (final.sign H K)
  | passing N up more checks passes big => exact (checks.one_sign_passing H K passes big).1

/-- And the sign of its slope at its end, if the end is at no age. -/
lemma SettledCell.final_sign (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v : ℝ} {start stop : Bool} (h : SettledCell rows x1 c u v start stop) (wide : u < v)
    (off : ∀ row ∈ rows, ∀ t, row.HasAge t → ¬c.AtAge v (t - x1)) : SlopeSign rows x1 c v stop := by
  cases h with
  | oneSign N up checks none big => exact (checks.one_sign H K none big).2 _ ⟨wide.le, le_rfl⟩
  | oneBend N _ _ checks none bend first final => exact final.sign H K
  | passing N up more checks passes big => exact (checks.one_sign_passing H K passes big).2 wide _ ⟨wide.le, le_rfl⟩ off

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

namespace OffsetChart

variable {c : OffsetChart} {q : ℝ}

lemma has_of (hs : 0 < c.toFar q) : c.Has q := by
  cases c with
  | far => exact le_of_lt hs
  | near => trivial

lemma toFar_continuous : Continuous c.toFar := by
  cases c with
  | far => exact continuous_id
  | near => exact continuous_exp

/-- Where all units were watched from the start, the best point of a chart moves continuously with the offset. -/
lemma best_path (H : OffsetData rows x1) (K : OneBest rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) :
    ∃ t : ℝ → ℝ × ℝ, (∀ s, 0 < c.toFar s → BestAt (c.logLik rows x1) s (t s).1 (t s).2) ∧ ∀ s, 0 < c.toFar s → ContinuousAt t s := by
  have ex : ∀ s, ∃ t : ℝ × ℝ, 0 < c.toFar s → BestAt (c.logLik rows x1) s t.1 t.2 := fun s => by
    by_cases hs : 0 < c.toFar s
    · obtain ⟨a, b, h⟩ := best_at H K hs (best _ (offset_is hs)); exact ⟨(a, b), fun _ => h⟩
    · exact ⟨(0, 0), fun h => absurd h hs⟩
  choose t ht using ex
  have oI : IsOpen {s | 0 < c.toFar s} := isOpen_lt continuous_const toFar_continuous
  refine ⟨t, ht, fun s hs => ?_⟩
  have k := best_moves (C := {p : ℝ × ℝ | 0 < p.2}) (isOpen_lt continuous_const continuous_snd) oI (fun p s => c.logLik rows x1 s p.1 p.2) (fun s hs => ?_) (fun p hp s hs => ?_) t
    (fun s hs => (ht s hs).1) fun s hs p hp hne => (ht s hs).2 p.1 p.2 hp hne
  · exact k.continuousAt (oI.mem_nhds hs)
  · cases c with
    | far => exact far_concave H hl (le_of_lt hs)
    | near => exact near_concave H hl s
  · have m : ContinuousAt (fun z : (ℝ × ℝ) × ℝ => (z.2, z.1.1, z.1.2)) (p, s) := by fun_prop
    have L : ContinuousAt (fun p : ℝ × ℝ × ℝ => c.logLik rows x1 p.1 p.2.1 p.2.2) (s, p.1, p.2) := by
      cases c with
      | far => exact far_continuous H (p := (s, p.1, p.2)) (le_of_lt hs) hp
      | near => exact near_continuous H (p := (s, p.1, p.2)) hp
    exact ContinuousAt.comp (g := fun p : ℝ × ℝ × ℝ => c.logLik rows x1 p.1 p.2.1 p.2.2) (f := fun z : (ℝ × ℝ) × ℝ => (z.2, z.1.1, z.1.2)) L m

end OffsetChart

/-- The highest value over a second variable, by its slope: where the best `t` moves continuously to one side, the slope to that side is that of the function with `t` held. -/
lemma envelope {F : ℝ × ℝ × ℝ → ℝ} {P : ℝ → ℝ} {t : ℝ → ℝ × ℝ} {q g ga gb : ℝ} (strict : HasStrictFDerivAt F (slopeMap g ga gb) (q, t q)) (ct : ContinuousWithinAt t (Ici q) q)
    (all : ∀ᶠ s in 𝓝[≥] q, F (s, t q) ≤ P s ∧ F (q, t s) ≤ P q ∧ P s = F (s, t s)) : HasDerivWithinAt P g (Ici q) q := by
  have two : ∀ w : ℝ → ℝ × ℝ, Tendsto w (𝓝[≥] q) (𝓝 (t q)) → (fun s => F (s, w s) - F (q, w s) - (s - q) * g) =o[𝓝[≥] q] fun s => s - q := fun w hw => by
    have t1 : Tendsto (fun s : ℝ => ((s, w s), (q, w s))) (𝓝[≥] q) (𝓝 ((q, t q), (q, t q))) :=
      ((tendsto_id.mono_left nhdsWithin_le_nhds).prodMk_nhds hw).prodMk_nhds (tendsto_const_nhds.prodMk_nhds hw)
    have k := strict.isLittleO.comp_tendsto t1
    have k2 : (fun s => F (s, w s) - F (q, w s) - (s - q) * g) =o[𝓝[≥] q] fun s => ((s - q, 0) : ℝ × ℝ × ℝ) := by
      refine k.congr (fun s => ?_) fun s => ?_
      · simp only [Function.comp_apply, Prod.mk_sub_mk, sub_self, slopeMap_apply, Prod.fst_zero, Prod.snd_zero, mul_zero, add_zero]; ring
      · simp only [Function.comp_apply, Prod.mk_sub_mk, sub_self]
    refine k2.trans_isBigO (Asymptotics.isBigO_of_le _ fun s => ?_)
    rw [Prod.norm_def]; simp
  have now := all.self_of_nhdsWithin self_mem_Ici
  have l := two (fun _ => t q) tendsto_const_nhds
  have r := two t ct
  rw [hasDerivWithinAt_iff_isLittleO]
  simp only [smul_eq_mul]
  refine (Asymptotics.isLittleO_iff.mpr fun e he => ?_)
  filter_upwards [all, Asymptotics.isLittleO_iff.mp l he, Asymptotics.isLittleO_iff.mp r he] with s h1 h2 h3
  rw [Real.norm_eq_abs] at h2 h3 ⊢
  have h2 := abs_le.mp h2
  have h3 := abs_le.mp h3
  have e0 := now.2.2
  rw [abs_le]
  constructor <;> linarith [h2.1, h3.2, h1.1, h1.2.1, h1.2.2]

namespace OffsetChart

variable {c : OffsetChart} {q : ℝ}

lemma ahead_near {d : ℝ} (hs : 0 < c.toFar q) (hd : c.ages.ahead q d) : ∀ᶠ s in 𝓝 q, c.ages.ahead s d := by
  cases c with
  | far => filter_upwards [before_near (c := .far) (show OffsetChart.far.Before q d from hd.2), lt_mem_nhds (show 0 < q from hs)] with s h1 h2 using ⟨h2.le, h1⟩
  | near => exact before_near (c := .near) hd

/-- The sum over the parts is smooth where the offset is before all their ages. -/
lemma parts_strict {parts : List (RowPart × ℝ)} {a b : ℝ} (hb : 0 < b) (hs : 0 < c.toFar q) (h : ∀ k ∈ parts, k.1.Ahead c.ages q) :
    HasStrictFDerivAt (partsLogLik c.ages parts) (slopeMap (partsFirst c.ages parts (q, a, b) (1, 0, 0)) (partsFirst c.ages parts (q, a, b) (0, 1, 0))
      (partsFirst c.ages parts (q, a, b) (0, 0, 1))) (q, a, b) := by
  have ah : ∀ᶠ s in 𝓝 q, ∀ k ∈ {k | k ∈ parts}, k.1.Ahead c.ages s := by
    refine (Filter.eventually_all_finite (List.finite_toSet parts)).mpr fun k hk => ?_
    have a0 := h k hk
    obtain ⟨k, n⟩ := k
    cases k with
    | failedAt d => exact ahead_near hs a0
    | running d => exact ahead_near hs a0
    | failedBy d => exact ahead_near hs a0
    | failedBetween d e => filter_upwards [ahead_near hs a0.1] with s hs using ⟨hs, a0.2⟩
  have at1 : Tendsto (fun p : ℝ × ℝ × ℝ => p.1) (𝓝 (q, a, b)) (𝓝 q) := continuous_fst.tendsto (q, a, b)
  have pos : ∀ᶠ p : ℝ × ℝ × ℝ in 𝓝 (q, a, b), 0 < p.2.2 := ((continuous_snd.comp continuous_snd).tendsto (q, a, b)).eventually (lt_mem_nhds hb)
  refine hasStrictFDerivAt_of_hasFDerivAt_of_continuousAt
    (f' := fun p => slopeMap (partsFirst c.ages parts p (1, 0, 0)) (partsFirst c.ages parts p (0, 1, 0)) (partsFirst c.ages parts p (0, 0, 1))) ?_ ?_
  · filter_upwards [at1.eventually ah, pos] with p h1 h2
    have := (parts_first (C := c.ages) (q := p) h2 h1).within (K := univ) (F := fun s a b => partsLogLik c.ages parts (s, a, b)) (Fs := fun s a b => partsFirst c.ages parts (s, a, b) (1, 0, 0))
      (Fa := fun s a b => partsFirst c.ages parts (s, a, b) (0, 1, 0)) (Fb := fun s a b => partsFirst c.ages parts (s, a, b) (0, 0, 1)) rfl rfl rfl
    exact hasFDerivWithinAt_univ.mp this
  · have cont : ∀ ξ, ContinuousAt (fun p => partsFirst c.ages parts p ξ) (q, a, b) := fun ξ => by
      obtain ⟨D, -, d⟩ := parts_second (C := c.ages) (q := (q, a, b)) hb h ξ
      exact d.continuousAt
    unfold slopeMap
    exact ((((cont _).smul continuousAt_const).add ((cont _).smul continuousAt_const)).add ((cont _).smul continuousAt_const))

open Classical in
/-- Just after `q` the log-likelihood is the sum over the parts whose ages the offset is before at `q`. -/
lemma same_beyond (H : OffsetData rows x1) (h : c.Has q) : ∀ᶠ s in 𝓝[≥] q, ∀ a b, 0 < b → c.logLik rows x1 s a b = partsLogLik c.ages (allParts rows x1 (c.Before q)) (s, a, b) := by
  have keep : ∀ᶠ s in 𝓝[≥] q, ∀ t ∈ {t | ∃ row ∈ rows, row.HasAge t}, c.Before q (t - x1) → c.Before s (t - x1) :=
    nhdsWithin_le_nhds ((Filter.eventually_all_finite (ages_finite rows)).mpr fun t _ => by
      by_cases hc : c.Before q (t - x1)
      · filter_upwards [before_near hc] with s hs _ using hs
      · exact Filter.Eventually.of_forall fun s hs => absurd hs hc)
  filter_upwards [keep, self_mem_nhdsWithin] with s h1 h2 a' b' hb'
  exact is_parts H (h.later h2) hb' fun row hrow t ht => ⟨h1 t ⟨row, hrow, ht⟩, fun hs' => before_earlier h h2 hs'⟩

/-- **The slope of the profile, as the offset comes in, is that of the likelihood at the best point**, also at an offset at which an age is passed. All units were watched from the start. -/
theorem slope_beyond (H : OffsetData rows x1) (K : OneBest rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
    (hs : 0 < c.toFar q) {a b : ℝ} (hb : BestAt (c.logLik rows x1) q a b) : HasDerivWithinAt (c.profile rows x1) (c.slopeAt rows x1 q a b) (Ici q) q := by
  classical
  have h := has_of hs
  obtain ⟨t, ht, ct⟩ := best_path (c := c) H K hl best
  have tq : t q = (a, b) := by
    by_contra hne
    exact lt_asymm (hb.2 _ _ (ht q hs).1 hne) ((ht q hs).2 a b hb.1 (Ne.symm hne))
  have val : ∀ s, 0 < c.toFar s → c.profile rows x1 s = c.logLik rows x1 s (t s).1 (t s).2 := fun s hs =>
    (one_top H K (has_of hs)).value _ _ (ht s hs).1 fun a' b' hb' => by
      by_cases c0 : (a', b') = ((t s).1, (t s).2)
      · rw [(Prod.mk.inj c0).1, (Prod.mk.inj c0).2]
      · exact ((ht s hs).2 a' b' hb' c0).le
  have top : ∀ s, 0 < c.toFar s → ∀ a' b', 0 < b' → c.logLik rows x1 s a' b' ≤ c.profile rows x1 s := fun s hs a' b' hb' => le_profile_at H hs (best _ (offset_is hs)) hb'
  have strict := parts_strict (c := c) (a := a) hb.1 hs (allParts_ahead (C := c.ages) (s := q) (on := c.Before q) H (fun d hd => ahead_of h (before_known h hd)) (fun d hd => ahead_of h hd))
  rw [← tq] at strict
  have e := envelope (P := c.profile rows x1) (t := t) strict (ct q hs).continuousWithinAt ?_
  · rw [tq] at e; exact e
  have same := same_beyond (c := c) (q := q) (rows := rows) (x1 := x1) H h
  have now := same.self_of_nhdsWithin self_mem_Ici
  filter_upwards [same, self_mem_nhdsWithin] with s h1 h2
  have hs' : 0 < c.toFar s := hs.trans_le (toFar_mono.monotone h2)
  refine ⟨?_, ?_, ?_⟩
  · have := h1 (t q).1 (t q).2 (ht q hs).1
    exact this ▸ top s hs' _ _ (ht q hs).1
  · have := now (t s).1 (t s).2 (ht s hs').1
    exact this ▸ top q hs _ _ (ht s hs').1
  · rw [val s hs', h1 _ _ (ht s hs').1]

end OffsetChart

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-- A slope to one side of a function that rises there is not below 0, and of one that falls not above. -/
lemma side_slope {P : ℝ → ℝ} {q w g : ℝ} (hw : q < w) (d : HasDerivWithinAt P g (Ici q) q) :
    (StrictMonoOn P (Icc q w) → 0 ≤ g) ∧ (StrictAntiOn P (Icc q w) → g ≤ 0) := by
  have e1 : Ici q \ {q} = Ioi q := by ext s; simp only [Set.mem_sdiff, mem_Ici, mem_singleton_iff, mem_Ioi]; exact ⟨fun h => lt_of_le_of_ne h.1 (Ne.symm h.2), fun h => ⟨h.le, ne_of_gt h⟩⟩
  have t := hasDerivWithinAt_iff_tendsto_slope.mp d
  rw [e1] at t
  have near : ∀ᶠ s in 𝓝[>] q, s ∈ Ioo q w := Ioo_mem_nhdsGT hw
  constructor <;> intro h
  · refine ge_of_tendsto t ?_
    filter_upwards [near] with s hs
    rw [slope_def_field]
    exact div_nonneg (sub_nonneg.mpr (h ⟨le_rfl, hw.le⟩ ⟨hs.1.le, hs.2.le⟩ hs.1).le) (sub_nonneg.mpr hs.1.le)
  · refine le_of_tendsto t ?_
    filter_upwards [near] with s hs
    rw [slope_def_field]
    exact div_nonpos_of_nonpos_of_nonneg (sub_nonpos.mpr (h ⟨le_rfl, hw.le⟩ ⟨hs.1.le, hs.2.le⟩ hs.1).le) (sub_nonneg.mpr hs.1.le)

section Watched

variable (H : OffsetData rows x1) (K : OneBest rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
include H K hl best

/-- Where the slope is above 0 at an offset the profile does not fall just after it, and where it is below 0 it does not rise, though an age may be passed there. -/
lemma sign_beyond {c : OffsetChart} {q w : ℝ} {up : Bool} (hs : 0 < c.toFar q) (sign : SlopeSign rows x1 c q up) (hw : c.toFar q < w) :
    (up = true → ¬StrictAntiOn (offsetProfile rows x1) (Icc (c.toFar q) w)) ∧ (up = false → ¬StrictMonoOn (offsetProfile rows x1) (Icc (c.toFar q) w)) := by
  obtain ⟨a, b, hb⟩ := OffsetChart.best_at H K hs (best _ (OffsetChart.offset_is hs))
  have pos := sign a b hb
  have d := OffsetChart.slope_beyond H K hl best hs hb
  obtain ⟨v, hv, hvw⟩ : ∃ v, q < v ∧ c.toFar v < w := by
    have := (c.toFar_continuous.continuousAt (x := q)).eventually_lt_const hw
    obtain ⟨v, h1, h2⟩ := ((this.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin (s := Ioi q))).exists
    exact ⟨v, h2, h1⟩
  have mem : ∀ {s}, s ∈ Icc q v → c.toFar s ∈ Icc (c.toFar q) w := fun hs => ⟨c.toFar_mono.monotone hs.1, (c.toFar_mono.monotone hs.2).trans hvw.le⟩
  obtain ⟨k1, k2⟩ := side_slope hv d
  constructor <;> rintro rfl h
  · have := k2 fun s hs s' hs' hss => h (mem hs) (mem hs') (c.toFar_mono hss)
    simp only [upward, ite_true, one_mul] at pos; linarith
  · have := k1 fun s hs s' hs' hss => h (mem hs) (mem hs') (c.toFar_mono hss)
    simp only [upward, Bool.false_eq_true, ite_false, neg_mul, one_mul] at pos; linarith

end Watched

/-! ## How high a peak can be -/

/-- The most that the slope of the profile is, either way, at the offset of a cell without a width. -/
noncomputable def CellNumbers.pointSlope (M : CellNumbers) (rows : List OffsetRow) (x1 : ℝ) : ℝ := |M.slope rows x1| + M.k * M.f / M.m

/-- **How high the peak on a cell from `u` to `v` can be**, by numbers (Theorem 11). `M` is a cell without a width at an offset on it, with the point that the search found there: `M.found` is
the log-likelihood `L` at that point, `g` the most that the slope of the profile is there, and `f² / (2 m)` the most that the point is below the best there. `N` is a cell with the numbers for the whole.

* `curved`: the slope of the profile falls by `D` or more for each step of 1 (`B2 + k² / m ≤ -D`): the peak is at most `L + g² / (2 D) + f² / (2 m)`;
* `flat`: it is only known to fall: `L + g (v - u) + f² / (2 m)`. -/
inductive TopBelow (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (u v y : ℝ) : Prop
  | curved (N M : CellNumbers) (D : ℝ) (chart : N.chart = c) (chart' : M.chart = c) (from_u : N.u = u) (to_v : N.v = v) (point : M.u = M.w.s0) (point' : M.v = M.w.s0) (on : M.w.s0 ∈ Icc u v)
      (checks : N.Checks rows x1) (none : N.PassesNone rows x1) (checks' : M.Checks rows x1) (none' : M.PassesNone rows x1) (hD : 0 < D) (bend : N.B2 + N.k ^ 2 / N.m ≤ -D)
      (high : M.found rows x1 + M.pointSlope rows x1 ^ 2 / (2 * D) + M.f ^ 2 / (2 * M.m) ≤ y)
  | flat (N M : CellNumbers) (chart : N.chart = c) (chart' : M.chart = c) (from_u : N.u = u) (to_v : N.v = v) (point : M.u = M.w.s0) (point' : M.v = M.w.s0) (on : M.w.s0 ∈ Icc u v)
      (checks : N.Checks rows x1) (none : N.PassesNone rows x1) (checks' : M.Checks rows x1) (none' : M.PassesNone rows x1) (bend : N.B2 + N.k ^ 2 / N.m ≤ 0)
      (high : M.found rows x1 + M.pointSlope rows x1 * (v - u) + M.f ^ 2 / (2 * M.m) ≤ y)

theorem TopBelow.high (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v y : ℝ} (h : TopBelow rows x1 c u v y) : ∀ s ∈ Icc u v, c.profile rows x1 s ≤ y := by
  have same : ∀ {N M : CellNumbers}, N.Checks rows x1 → N.PassesNone rows x1 → M.Checks rows x1 → M.PassesNone rows x1 → M.chart = N.chart → M.w.s0 ∈ Icc N.u N.v →
      M.parts rows x1 = N.parts rows x1 := by
    intro N M cN pN cM pM e on
    rw [cN.parts_at pN on, cM.parts_at pM cM.middle, e]
  have key : ∀ {N M : CellNumbers}, N.Checks rows x1 → N.PassesNone rows x1 → M.Checks rows x1 → M.PassesNone rows x1 → M.chart = N.chart → M.w.s0 ∈ Icc N.u N.v → M.u = M.w.s0 → M.v = M.w.s0 →
      Checked M.w (partsPartials N.chart.ages (N.parts rows x1)) M.w.s0 M.w.s0 M.h M.r M.m M.k M.B1 M.B2 M.f 0 ∧
        (partsPartials N.chart.ages (N.parts rows x1)).Of (N.chart.logLik rows x1) (M.w.region M.w.s0 M.w.s0 M.r) ∧
        |M.w.along (partsPartials N.chart.ages (N.parts rows x1)) M.w.s0 M.w.a0 M.w.b0| + M.k * M.f / M.m ≤ M.pointSlope rows x1 := by
    intro N M cN pN cM pM e on p p'
    have k1 := cM.checked0 H pM
    have k2 := cM.whole H pM
    have k3 := CellNumbers.Checks.along_is (N := M) (rows := rows) (x1 := x1)
    rw [same cN pN cM pM e on, e] at k1 k2 k3
    rw [p, p'] at k1 k2
    exact ⟨k1, k2, by rw [k3]; exact le_rfl⟩
  cases h with
  | curved N M D chart chart' from_u to_v point point' on checks none checks' none' hD bend high =>
    subst chart from_u to_v
    obtain ⟨k1, k2, k3⟩ := key checks none checks' none' chart' on point point'
    intro s hs
    have := peak_height (checks.checked0 H none) (checks.whole H none) (checks.tops H K) hD bend k1 k2 on k3 s hs
    unfold CellNumbers.found at high; rw [chart'] at high
    exact this.trans high
  | flat N M chart chart' from_u to_v point point' on checks none checks' none' bend high =>
    subst chart from_u to_v
    obtain ⟨k1, k2, k3⟩ := key checks none checks' none' chart' on point point'
    intro s hs
    have := peak_height_flat (checks.checked0 H none) (checks.whole H none) (checks.tops H K) bend k1 k2 on k3 s hs
    unfold CellNumbers.found at high; rw [chart'] at high
    exact this.trans high

/-! ## A cell in the list -/

/-- **What a cell of the list has to say of the profile**, from `u` to `v` of a chart: whether it rises at the start (`start`) and at the end (`stop`), whether there is a peak on it (`peak`), and a
number `y` that this is no higher than. If the profile rises to the end, its slope is above 0 there, where the offset is at no age. A cell of a new kind needs a proof of this, and nothing else. -/
structure ProfileOn (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (u v : ℝ) (start stop peak : Bool) (y : ℝ) : Prop where
  shape : CellShape (offsetProfile rows x1) (c.toFar u) (c.toFar v) start stop peak
  high : peak = true → ∀ s ∈ Ioo (c.toFar u) (c.toFar v), IsLocalMax (offsetProfile rows x1) s → offsetProfile rows x1 s ≤ y
  leaves : stop = true → (∀ row ∈ rows, ∀ t, row.HasAge t → ¬c.AtAge v (t - x1)) → SlopeSign rows x1 c v true

lemma OffsetChart.onto {c : OffsetChart} {u v s : ℝ} (hs : s ∈ Icc (c.toFar u) (c.toFar v)) : ∃ q ∈ Icc u v, c.toFar q = s := by
  have huv : u ≤ v := c.toFar_mono.le_iff_le.mp (hs.1.trans hs.2)
  exact intermediate_value_Icc huv c.toFar_continuous.continuousOn hs

/-- **A settled cell is one**, with a bound for its peak if it has one. -/
theorem SettledCell.profileOn (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v y : ℝ} {start stop : Bool} (h : SettledCell rows x1 c u v start stop) (wide : c.toFar u < c.toFar v)
    (top : start = true → stop = false → TopBelow rows x1 c u v y) : ProfileOn rows x1 c u v start stop (start && !stop) y := by
  have wide' : u < v := c.toFar_mono.lt_iff_lt.mp wide
  refine ⟨CellShape.of_run wide (OffsetChart.run_toFar (h.run H K wide')), fun e s hs _ => ?_, fun e off => by subst e; exact h.final_sign H K wide' off⟩
  have e : start = true ∧ stop = false := by simpa using e
  obtain ⟨q, hq, rfl⟩ := OffsetChart.onto (Ioo_subset_Icc_self hs)
  exact (top e.1 e.2).high H K q hq

section Ages

variable (H : OffsetData rows x1) (K : OneBest rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
  {c : OffsetChart} {u v y : ℝ} (hu : 0 < c.toFar u)
include H K hl best hu

/-- **A cell with a peak at an age that the offset passes** (Theorem 9b (a)), at `m`: what `far_peak_at_age` and `near_peak_at_age` show is asked, a number that the profile at `m` is no higher than
(`far_height_at_age`), and the sign of the slope at the start of the cell, if the profile rises there. -/
theorem ProfileOn.at_age {start : Bool} {m : ℝ} (inside : m ∈ Ioo (c.toFar u) (c.toFar v)) (sign : start = true → SignKnown x1 c u true rows)
    (first : Run.rises.Holds (offsetProfile rows x1) (c.toFar u) m ∨ Run.valley.Holds (offsetProfile rows x1) (c.toFar u) m)
    (after : Run.falls.Holds (offsetProfile rows x1) m (c.toFar v)) (high : offsetProfile rows x1 m ≤ y) : ProfileOn rows x1 c u v start false true y := by
  obtain ⟨um, mv⟩ := inside
  have top : ∀ s ∈ Ioo (c.toFar u) (c.toFar v), IsLocalMax (offsetProfile rows x1) s ↔ s = m := fun s hs => peak_at um mv first after hs
  refine ⟨⟨fun e => ?_, fun _ => ⟨m, mv, after⟩, fun _ => ⟨m, ⟨um, mv⟩, (top m ⟨um, mv⟩).mpr rfl, fun s hs => (top s hs).mp⟩, fun e => nomatch e⟩,
    fun _ s hs hm => by rw [(top s hs).mp hm]; exact high, fun e => nomatch e⟩
  rcases first with r | ⟨w, hw, h1, -⟩
  · exact ⟨m, um, r⟩
  · exact absurd h1 ((sign_beyond H K hl best hu ((sign e).sign H K) hw.1).1 rfl)

/-- **A cell with a peak before such an age, or none** (Theorem 9b (b)): what `far_peak_before_age` and `near_peak_before_age` show is asked, the sign of the slope at the start of the cell, by which there
is a peak or none, and a number that the profile is nowhere on the cell higher than, if there is. -/
theorem ProfileOn.before_age {start : Bool} (wide : c.toFar u < c.toFar v) (sign : SignKnown x1 c u start rows)
    (run : Run.falls.Holds (offsetProfile rows x1) (c.toFar u) (c.toFar v) ∨ Run.hill.Holds (offsetProfile rows x1) (c.toFar u) (c.toFar v))
    (high : start = true → ∀ s ∈ Icc (c.toFar u) (c.toFar v), offsetProfile rows x1 s ≤ y) : ProfileOn rows x1 c u v start false start y := by
  have k := sign.sign H K
  have r : (Run.between start false).Holds (offsetProfile rows x1) (c.toFar u) (c.toFar v) := by
    cases start with
    | true =>
      rcases run with r | r
      · exact absurd r ((sign_beyond H K hl best hu k wide).1 rfl)
      · exact r
    | false =>
      rcases run with r | ⟨w, hw, h1, -⟩
      · exact r
      · exact absurd h1 ((sign_beyond H K hl best hu k hw.1).2 rfl)
  exact ⟨by simpa using CellShape.of_run wide r, fun e s hs _ => high e s (Ioo_subset_Icc_self hs), fun e => nomatch e⟩

end Ages

/-! ## The last stretch -/

/-- **The last stretch**, from the offset `x1 - e^(-Q)` to `x1`, where the package shows one of three things:

* no unit is known by a range of ages alone, and the numbers of one cell of the corner show that the profile rises to an exact first failure (`corner`, Theorem 10);
* the best shape is below a number `B`, and the profile rises to an exact first failure (`toFailure`, Theorem 10a);
* the first known failure is known by an age alone, and the profile falls to it (`toFirstFound`, Theorem 10b). -/
inductive LastStretch (rows : List OffsetRow) (x1 : ℝ) : ℝ → Prop
  | corner {w : Frame} {J : RowPart × ℝ → HazardRange} {e1 h r g bl bh m k B1 B2 f A : ℝ} (noRange : ∀ row ∈ rows, ∀ u v, row.seen ≠ .failedBetween u v) (he1 : 0 < e1) (h4 : e1 ≤ 1 / 4)
      (far : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t ≠ x1 → 3 * exp (-(1 / e1)) ≤ |t - x1|) (hs0 : 0 < w.s0) (hs1 : w.s0 ≤ e1) (hh : ∀ e, 0 < e → e ≤ e1 → |e - w.s0| ≤ h)
      (hr : 0 ≤ r) (hg : 0 ≤ g) (hS : w.b1 ^ 2 + w.b2 ^ 2 ≤ g ^ 2) (h1 : bl ≤ w.b0 - (|w.tb| * h + r * g)) (h2 : w.b0 + (|w.tb| * h + r * g) ≤ bh)
      (ends : ∀ k ∈ allParts rows x1 fun d => 0 ≤ d, k.1.Ends cornerAges w h r bl bh (cornerRange e1 k.1) (J k))
      (hw : WorkedOut w (allParts rows x1 fun d => 0 ≤ d) (fun k => cornerRange e1 k.1) J bl bh m k B1 B2)
      (start : partsFirst cornerAges (allParts rows x1 fun d => 0 ≤ d) (w.s0, w.a0, w.b0) w.out1 ^ 2 + partsFirst cornerAges (allParts rows x1 fun d => 0 ≤ d) (w.s0, w.a0, w.b0) w.out2 ^ 2 ≤ f ^ 2)
      (hm : 0 < m) (hk : 0 ≤ k) (hf : 0 ≤ f) (need : (f + k * h) / m < r) (hA : 0 ≤ A)
      (slope : partsFirst cornerAges (allParts rows x1 fun d => 0 ≤ d) (w.s0, w.a0, w.b0) w.line + (k * f / m + h * max |B1| |B2 + k ^ 2 / m|) ≤ A)
      (enough : e1 * (rows.map OffsetRow.failed).sum - (rows.map (OffsetRow.exactFirst x1)).sum + e1 ^ 2 * A < 0) : LastStretch rows x1 (1 / e1)
  | toFailure {Q B a1 a2 : ℝ} (hB : 0 < B) (hB1 : B < 1) (shapes : ShapesBelow rows x1 Q B a1 a2)
      (enough : 0 < (rows.map (OffsetRow.exactFirst x1)).sum * (1 - B) - (rows.map (OffsetRow.foundFirst x1)).sum * B - exp (-Q) * ((rows.map (OffsetRow.foundLater x1)).sum * B)) :
      LastStretch rows x1 Q
  | toFirstFound {Q B a1 a2 Y h least last t : ℝ} (noExact : ∀ row ∈ rows, row.seen ≠ .failedAt x1)
      (later : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b)
      (hQ : 1 ≤ Q) (past : ∀ row ∈ rows, ∀ t, row.KnowsAge t → t < x1 → t < x1 - exp (-Q)) (hB : 0 < B) (shapes : ShapesBelow rows x1 Q B a1 a2)
      (hlast : ∀ row ∈ rows, row.endAge - x1 ≤ last) (hY : ∀ row ∈ rows, x1 < row.endAge → logMost Q (row.endAge - x1) ≤ Y)
      (least0 : 0 < least) (hleast : ∀ row ∈ rows, x1 < row.endAge → (∀ u v, row.seen = .failedBetween u v → x1 ≤ u) → least ≤ row.endAge - x1)
      (room : ∀ row ∈ rows, ∀ v, row.seen = .failedBetween x1 v → logMost Q (v - x1) < Q)
      (ht : x1 < t) (some : 0 < (rows.map (OffsetRow.runningAt t)).sum)
      (hh : (rows.map OffsetRow.known).sum / (rows.map (OffsetRow.runningAt t)).sum * max 1 (last / (t - x1)) ^ B ≤ h)
      (enough : 0 < fallK rows x1 Q B h - B * fallLambda rows x1 Q Y - Q * exp (-Q) * fallJ rows x1 B h least) : LastStretch rows x1 Q

lemma LastStretch.turns (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) {Q : ℝ} (h : LastStretch rows x1 Q) :
    StrictMonoOn (offsetProfile rows x1) (Ici (exp Q)) ∨
      StrictAntiOn (offsetProfile rows x1) (Ici (exp Q)) ∧ ∀ row ∈ rows, ∀ t, row.HasAge t → ¬OffsetChart.near.AtAge Q (t - x1) := by
  cases h with
  | corner noRange he1 h4 far hs0 hs1 hh hr hg hS h1 h2 ends hw start hm hk hf need hA slope enough =>
    exact .inl (rises_in_checked_corner H hl best noRange he1 h4 far hs0 hs1 hh hr hg hS h1 h2 ends hw start hm hk hf need hA slope enough)
  | toFailure hB hB1 shapes enough => exact .inl (rises_to_first_failure H hl best hB hB1 shapes enough)
  | toFirstFound noExact later hQ past hB shapes hlast hY least0 hleast room ht some hh enough =>
    refine .inr ⟨falls_to_first_found H hl best noExact later hQ (fun row hrow t h1 h2 => (past row hrow t h1 h2).le) hB shapes hlast hY least0 hleast room ht some hh enough, ?_⟩
    intro row hrow t ht at_
    have at_ : t - x1 + exp (-Q) = 0 := at_
    have kn : row.KnowsAge t := by
      rcases ht with e | e
      · rw [hl row hrow] at e; exact absurd e.symm (WithBot.coe_ne_bot)
      · obtain ⟨seen, l, r, n⟩ := row; cases seen <;> exact e
    have := past row hrow t kn (by linarith [exp_pos (-Q)])
    linarith

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## Heights at an age that is passed, and before it -/

namespace CellNumbers.Checks

variable {M : CellNumbers} (checks : M.Checks rows x1) (none : M.PassesNone rows x1) (H : OffsetData rows x1) (K : OneBest rows x1)
include checks none H K

/-- At the middle of a cell the profile is no higher than the log-likelihood at the point that the search found there, and `f² / (2 m)`. -/
lemma point_high : M.chart.profile rows x1 M.w.s0 ≤ M.found rows x1 + M.f ^ 2 / (2 * M.m) :=
  middle_height (checks.checked0 H none) (checks.whole H none) (checks.tops H K)

/-- And its slope there, towards `x1`, is the slope of the line, within `k f / m`. -/
lemma point_slope (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) (hs : 0 < M.chart.toFar M.w.s0) :
    ∃ g, HasDerivWithinAt (M.chart.profile rows x1) g (Ici M.w.s0) M.w.s0 ∧ |g - M.slope rows x1| ≤ M.k * M.f / M.m := by
  obtain ⟨a, b, hb, -, near⟩ := middle_slope (checks.checked0 H none) (checks.whole H none) (checks.tops H K)
  refine ⟨_, OffsetChart.slope_beyond H K hl best hs hb, ?_⟩
  rw [checks.slope_same none checks.middle, ← CellNumbers.Checks.along_is]; exact near

/-- Over a cell the profile is no higher than at one point of it, and the most that its slope is times the width. `P` is a cell without a width, at that point. -/
lemma high_from {P : CellNumbers} (checks' : P.Checks rows x1) (none' : P.PassesNone rows x1) (chart : P.chart = M.chart) (on : P.w.s0 ∈ Icc M.u M.v) :
    ∀ s ∈ Icc M.u M.v, M.chart.profile rows x1 s ≤ P.found rows x1 + P.f ^ 2 / (2 * P.m) + (|M.slope rows x1| + M.reach) * (M.v - M.u) := by
  intro s hs
  obtain ⟨p, d, -, -, -, near⟩ := cell_slope (checks.checked0 H none) (checks.whole H none) (checks.tops H K)
  rw [along_is] at near
  have bound : ∀ s ∈ Icc M.u M.v, |p s| ≤ |M.slope rows x1| + M.reach := fun s hs => by
    have h1 : |p s| ≤ |p s - M.slope rows x1| + |M.slope rows x1| := by simpa using abs_add_le (p s - M.slope rows x1) (M.slope rows x1)
    have h2 := near s hs
    unfold CellNumbers.reach; linarith
  have h1 := Passing.slope_bound d bound on hs
  have h2 := point_high checks' none' H K
  rw [chart] at h2
  exact h1.trans (by linarith)

end CellNumbers.Checks

/-- Where in the chart the offset is at the age `p`. -/
noncomputable def OffsetChart.passing (x1 p : ℝ) : OffsetChart → ℝ
  | .far => 1 / (x1 - p)
  | .near => -log (x1 - p)

/-- What is checked of the numbers of a cell with a peak at an age that the offset passes, in either chart. -/
def KinkNumbers.AtAgeIn (N : KinkNumbers) (rows : List OffsetRow) (x1 : ℝ) : OffsetChart → Prop
  | .far => N.FarAtAge rows x1
  | .near => N.NearAtAge rows x1

/-- And of one with a peak before such an age, or none. -/
def KinkNumbers.BeforeAgeIn (N : KinkNumbers) (rows : List OffsetRow) (x1 : ℝ) : OffsetChart → Prop
  | .far => N.FarBeforeAge rows x1
  | .near => N.NearBeforeAge rows x1

/-- **How high a peak at the age `p` can be**, by numbers. It is known from the rows beyond the age: `M` is a cell of theirs that the passing `q` is on, and `P` one without a width, with the point that
the search found there. The peak is at most the log-likelihood at that point, `f² / (2 m)`, and the most that the slope of their profile is on `M` times its width. -/
structure TopAtAge (rows : List OffsetRow) (x1 p : ℝ) (c : OffsetChart) (q y : ℝ) : Prop where
  numbers : ∃ M P : CellNumbers, M.chart = c ∧ P.chart = c ∧ q ∈ Icc M.u M.v ∧ P.w.s0 ∈ Icc M.u M.v ∧ M.Checks (rowsBeyond p rows) x1 ∧ M.PassesNone (rowsBeyond p rows) x1 ∧
    P.Checks (rowsBeyond p rows) x1 ∧ P.PassesNone (rowsBeyond p rows) x1 ∧
    P.found (rowsBeyond p rows) x1 + P.f ^ 2 / (2 * P.m) + (|M.slope (rowsBeyond p rows) x1| + M.reach) * (M.v - M.u) ≤ y

/-- **How high a peak before an age can be**, by numbers. `M` is a cell without a width, at an offset at which the slope of the profile is above 0; the passing `q` is at `z` or before. The peak is at most
the log-likelihood at the point found there, `f² / (2 m)`, and the most that the slope is there times the way to `z`. -/
structure TopBeforeAge (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (u v q y : ℝ) : Prop where
  numbers : ∃ (M : CellNumbers) (z : ℝ), M.chart = c ∧ M.w.s0 ∈ Ico u v ∧ M.Checks rows x1 ∧ M.PassesNone rows x1 ∧ M.k * M.f / M.m < M.slope rows x1 ∧ q ≤ z ∧
    M.found rows x1 + M.f ^ 2 / (2 * M.m) + (M.slope rows x1 + M.k * M.f / M.m) * (z - M.w.s0) ≤ y

section Ages

variable (H : OffsetData rows x1) (K : OneBest rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
include H K hl best

/-- **The cell with a peak at an age, by numbers**: as `ProfileOn.at_age`, with the age `p` passed at `q`. -/
theorem ProfileOn.at_age_numbers {c : OffsetChart} {u v q p y : ℝ} {start : Bool} (hu : 0 < c.toFar u) (inside : q ∈ Ioo u v) (early : p < x1) (behind : ¬c.Before q (p - x1))
    (sign : start = true → SignKnown x1 c u true rows)
    (first : Run.rises.Holds (offsetProfile rows x1) (c.toFar u) (c.toFar q) ∨ Run.valley.Holds (offsetProfile rows x1) (c.toFar u) (c.toFar q))
    (after : Run.falls.Holds (offsetProfile rows x1) (c.toFar q) (c.toFar v)) (top : TopAtAge rows x1 p c q y) : ProfileOn rows x1 c u v start false true y := by
  classical
  obtain ⟨M, P, chart, chart', on, on', checks, none, checks', none', high⟩ := top.numbers
  have mono := c.toFar_mono
  refine ProfileOn.at_age H K hl best hu ⟨mono inside.1, mono inside.2⟩ sign first after ?_
  have H' := beyond_data (p := p) H
  have K' := beyond_failure hl early K
  have hq : 0 < c.toFar q := hu.trans (mono inside.1)
  have has := OffsetChart.has_of hq
  subst chart
  have k := checks.high_from none H' K' checks' none' chart' on' q on
  have same : M.chart.profile (rowsBeyond p rows) x1 q = M.chart.profile rows x1 q := by
    obtain ⟨a, b, hb⟩ := OffsetChart.best_at H K hq (best _ (OffsetChart.offset_is hq))
    have e : ∀ a b, 0 < b → M.chart.logLik (rowsBeyond p rows) x1 q a b = M.chart.logLik rows x1 q a b := fun a b hb => by
      rw [OffsetChart.is_parts H has hb fun _ _ _ _ => Iff.rfl, OffsetChart.is_parts H' has hb fun _ _ _ _ => Iff.rfl, parts_beyond hl behind]
    have le : ∀ a' b', 0 < b' → M.chart.logLik rows x1 q a' b' ≤ M.chart.logLik rows x1 q a b := fun a' b' hb' => by
      by_cases c0 : (a', b') = (a, b)
      · rw [(Prod.mk.inj c0).1, (Prod.mk.inj c0).2]
      · exact (hb.2 a' b' hb' c0).le
    rw [(OffsetChart.one_top H K has).value a b hb.1 le, (OffsetChart.one_top H' K' has).value a b hb.1 fun a' b' hb' => by rw [e _ _ hb', e _ _ hb.1]; exact le a' b' hb', e _ _ hb.1]
  rw [same] at k
  exact k.trans high

/-- **The cell with a peak before an age, by numbers**: as `ProfileOn.before_age`, with the age passed at `q`. `bound` is what `far_kink_before_age` and `near_kink_before_age` say of the height. -/
theorem ProfileOn.before_age_numbers {c : OffsetChart} {u v q y : ℝ} {start : Bool} (hu : 0 < c.toFar u) (wide : u < v) (sign : SignKnown x1 c u start rows)
    (run : Run.falls.Holds (offsetProfile rows x1) (c.toFar u) (c.toFar v) ∨ Run.hill.Holds (offsetProfile rows x1) (c.toFar u) (c.toFar v))
    (bound : ∀ s' ∈ Ico u v, ∀ g G y z, HasDerivWithinAt (c.profile rows x1) g (Ici s') s' → 0 < g → g ≤ G → c.profile rows x1 s' ≤ y → q ≤ z →
      ∀ s ∈ Icc (c.toFar u) (c.toFar v), offsetProfile rows x1 s ≤ y + G * (z - s'))
    (top : start = true → TopBeforeAge rows x1 c u v q y) : ProfileOn rows x1 c u v start false start y := by
  refine ProfileOn.before_age H K hl best hu (c.toFar_mono wide) sign run fun hst s hs => ?_
  obtain ⟨M, z, rfl, on, checks, none, pos, past, high⟩ := (top hst).numbers
  have s0 : 0 < M.chart.toFar M.w.s0 := hu.trans_le (M.chart.toFar_mono.monotone on.1)
  obtain ⟨g, d, near⟩ := checks.point_slope none H K hl best s0
  have near := abs_le.mp near
  exact (bound _ on g _ _ z d (by linarith [near.1]) (by linarith [near.2]) (checks.point_high none H K) past s hs).trans high

omit H K hl best in
/-- The offset is at the age `p` there. -/
lemma OffsetChart.passes_at {c : OffsetChart} {p : ℝ} (hp : p < x1) : c.toFar (c.passing x1 p) = 1 / (x1 - p) ∧ ¬c.Before (c.passing x1 p) (p - x1) := by
  have h : 0 < x1 - p := sub_pos.mpr hp
  cases c with
  | far =>
    refine ⟨rfl, ?_⟩
    show ¬0 < 1 + 1 / (x1 - p) * (p - x1)
    have e : 1 / (x1 - p) * (p - x1) = -1 := by field_simp; ring
    rw [e]; norm_num
  | near =>
    have e : exp (-log (x1 - p)) = 1 / (x1 - p) := by rw [exp_neg, exp_log h, one_div]
    refine ⟨e, ?_⟩
    show ¬0 < p - x1 + exp (- -log (x1 - p))
    rw [neg_neg, exp_log h]; simp

/-- **The profile on a cell with a peak at an age, from the package's numbers** (Theorem 9b (a)). -/
theorem KinkNumbers.AtAgeIn.profileOn {N : KinkNumbers} {c : OffsetChart} {y : ℝ} {start : Bool} (t : N.AtAgeIn rows x1 c) (sign : start = true → SignKnown x1 c N.u true rows)
    (top : TopAtAge rows x1 N.p c (c.passing x1 N.p) y) : ProfileOn rows x1 c N.u N.v start false true y := by
  have key : 0 < c.toFar N.u ∧ N.p < x1 ∧ 1 / (x1 - N.p) ∈ Ioo (c.toFar N.u) (c.toFar N.v) ∧
      (Run.rises.Holds (offsetProfile rows x1) (c.toFar N.u) (1 / (x1 - N.p)) ∨ Run.valley.Holds (offsetProfile rows x1) (c.toFar N.u) (1 / (x1 - N.p))) ∧
      Run.falls.Holds (offsetProfile rows x1) (1 / (x1 - N.p)) (c.toFar N.v) := by
    cases c with
    | far => have t : N.FarAtAge rows x1 := t; have k := KinkNumbers.far_kink_at_age H hl t; exact ⟨t.s0_pos, t.age, k.1, k.2.1, k.2.2.1⟩
    | near => have t : N.NearAtAge rows x1 := t; have k := KinkNumbers.near_kink_at_age H hl t; exact ⟨exp_pos _, t.age, k.1, k.2.1, k.2.2.1⟩
  obtain ⟨pos, early, inside, first, after⟩ := key
  obtain ⟨e, behind⟩ := OffsetChart.passes_at (c := c) early
  rw [← e] at inside first after
  exact ProfileOn.at_age_numbers H K hl best pos ⟨c.toFar_mono.lt_iff_lt.mp inside.1, c.toFar_mono.lt_iff_lt.mp inside.2⟩ early behind sign first after top

/-- **The profile on a cell with a peak before an age, or none, from the package's numbers** (Theorem 9b (b)). -/
theorem KinkNumbers.BeforeAgeIn.profileOn {N : KinkNumbers} {c : OffsetChart} {y : ℝ} {start : Bool} (t : N.BeforeAgeIn rows x1 c) (sign : SignKnown x1 c N.u start rows)
    (top : start = true → TopBeforeAge rows x1 c N.u N.v (c.passing x1 N.p) y) : ProfileOn rows x1 c N.u N.v start false start y := by
  cases c with
  | far =>
    have t : N.FarBeforeAge rows x1 := t
    have k := KinkNumbers.far_kink_before_age H hl t
    exact ProfileOn.before_age_numbers H K hl best (c := .far) t.s0_pos (k.1.1.trans k.1.2) sign k.2.1 k.2.2.2.2.2 top
  | near =>
    have t : N.NearBeforeAge rows x1 := t
    have k := KinkNumbers.near_kink_before_age H hl t
    exact ProfileOn.before_age_numbers H K hl best (c := .near) (exp_pos _) (exp_lt_exp.mp (k.1.1.trans k.1.2)) sign k.2.1 k.2.2.2.2.2 top

end Ages

end

section

/-! ## The list of cells -/

/-- **A cell of the list**, from `u` to `v` of a chart, with whether the profile rises at its two ends, whether there is a peak on it, and a number that this is no higher than. It is one of three:

* `settled`: by its numbers (`SettledCell`), with a bound for the peak if there is one (`TopBelow`);
* `atAge`: the offset passes an age, and there is a peak at it (Theorem 9b (a), `KinkNumbers.AtAgeIn`);
* `beforeAge`: it passes an age, and there is one peak before it if the profile rises at the start, and else none (Theorem 9b (b), `KinkNumbers.BeforeAgeIn`).

All that is asked is inequalities between numbers that the package checks. -/
inductive ListCell (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (u v : ℝ) : Bool → Bool → Bool → ℝ → Prop
  | settled {start stop : Bool} {y : ℝ} (h : SettledCell rows x1 c u v start stop) (top : start = true → stop = false → TopBelow rows x1 c u v y) :
      ListCell rows x1 c u v start stop (start && !stop) y
  | atAge {start : Bool} {y : ℝ} (N : KinkNumbers) (from_u : N.u = u) (to_v : N.v = v) (numbers : N.AtAgeIn rows x1 c) (sign : start = true → SignKnown x1 c u true rows)
      (top : TopAtAge rows x1 N.p c (c.passing x1 N.p) y) : ListCell rows x1 c u v start false true y
  | beforeAge {start : Bool} {y : ℝ} (N : KinkNumbers) (from_u : N.u = u) (to_v : N.v = v) (numbers : N.BeforeAgeIn rows x1 c) (sign : SignKnown x1 c u start rows)
      (top : start = true → TopBeforeAge rows x1 c u v (c.passing x1 N.p) y) : ListCell rows x1 c u v start false start y

/-- **What the package has in hand when it says how many peaks there are.** `n` cells, the one with the number `i` from `e i` to `e (i + 1)` in the coordinate `s = 1 / (x1 - offset)`, each in a chart of
its own, cover the offsets from the furthest (`s = 0`) to `x1 - e^(-Q)`; from there to `x1` it is the last stretch. `start i` and `stop i` say whether the profile rises at the two ends of the
cell, `peak i` whether there is a peak on it, and `y i` is a number that this is no higher than. Where two cells meet the signs agree: the profile does not rise to the end of one and fall from the
start of the next. -/
structure Covered (rows : List OffsetRow) (x1 : ℝ) (n : ℕ) (Q : ℝ) (e : ℕ → ℝ) (start stop peak : ℕ → Bool) (y : ℕ → ℝ) : Prop where
  first : e 0 = 0
  order : ∀ i < n, e i < e (i + 1)
  cells : ∀ i < n, ∃ (c : OffsetChart) (u v : ℝ), c.toFar u = e i ∧ c.toFar v = e (i + 1) ∧ ListCell rows x1 c u v (start i) (stop i) (peak i) (y i)
  agree : ∀ i, i + 1 < n → stop i = true → start (i + 1) = true
  reach : e n = exp Q
  last : LastStretch rows x1 Q

variable {rows : List OffsetRow} {x1 : ℝ}

lemma OffsetChart.at_age_near {c : OffsetChart} {v Q d : ℝ} (h : c.toFar v = exp Q) (at_ : c.AtAge v d) : OffsetChart.near.AtAge Q d := by
  cases c with
  | far =>
    have h : v = exp Q := h
    have at_ : 1 + v * d = 0 := at_
    show d + exp (-Q) = 0
    rw [h] at at_
    have e : exp (-Q) * exp Q = 1 := by rw [← exp_add]; simp
    have : exp Q * (d + exp (-Q)) = 0 := by linear_combination at_ + e
    exact (mul_eq_zero.mp this).resolve_left (exp_pos Q).ne'
  | near => rw [← exp_injective h]; exact at_

/-- The data on which peaks are counted: watched from the start, with a failure at a known age or in a range that starts at `x1` or later, and no one age that explains every row. Then there is a best scale
and shape at each offset. -/
lemma best_everywhere (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b)
    (two : ∀ t, ∃ row ∈ rows, ¬row.OneAge t) : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta := fun gamma hg =>
  (offset_best_each H hl hd hg).mpr fun ⟨t, _, h⟩ => by obtain ⟨row, hrow, k⟩ := two t; exact k (h row hrow)

/-- The count, in the unit in which the cells are worked out. -/
theorem covered_peaks (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥) (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b)
    (two : ∀ t, ∃ row ∈ rows, ¬row.OneAge t) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {start stop peak : ℕ → Bool} {y : ℕ → ℝ} (C : Covered rows x1 n Q e start stop peak y) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2}.encard = {i | i < n ∧ peak i = true}.encard ∧
      (∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta →
        ∃ i < n, peak i = true ∧ 1 / (x1 - gamma) ∈ Ioo (e i) (e (i + 1)) ∧ offsetLogLik rows gamma alpha beta ≤ y i) ∧
      ∀ i < n, peak i = true → ∃ gamma alpha beta, gamma < x1 ∧ IsOffsetPeak rows gamma alpha beta ∧ 1 / (x1 - gamma) ∈ Ioo (e i) (e (i + 1)) := by
  have K : OneBest rows x1 := .inl ⟨hl, hd⟩
  have best := best_everywhere H hl hd two
  have cells : ∀ i < n, ∃ (c : OffsetChart) (u v : ℝ), c.toFar u = e i ∧ c.toFar v = e (i + 1) ∧ ProfileOn rows x1 c u v (start i) (stop i) (peak i) (y i) := fun i hi => by
    obtain ⟨c, u, v, h1, h2, h⟩ := C.cells i hi
    refine ⟨c, u, v, h1, h2, ?_⟩
    have wide : c.toFar u < c.toFar v := by rw [h1, h2]; exact C.order i hi
    generalize start i = a at h ⊢
    generalize stop i = b at h ⊢
    generalize peak i = p at h ⊢
    generalize y i = z at h ⊢
    cases h with
    | settled h top => exact h.profileOn H K wide top
    | atAge N from_u to_v numbers sign top => subst from_u to_v; exact numbers.profileOn H K hl best sign top
    | beforeAge N from_u to_v numbers sign top => subst from_u to_v; exact numbers.profileOn H K hl best sign top
  have shapes : ∀ i < n, CellShape (offsetProfile rows x1) (e i) (e (i + 1)) (start i) (stop i) (peak i) := fun i hi => by
    obtain ⟨c, u, v, h1, h2, h⟩ := cells i hi
    rw [← h1, ← h2]; exact h.shape
  have up : ∀ i ≤ n, 0 ≤ e i := fun i => by
    induction i with
    | zero => exact fun _ => C.first.ge
    | succ i ih => exact fun h => (ih (by omega)).trans (C.order i (by omega)).le
  -- no peak on the last stretch, its start included
  have last : ∀ s, e n ≤ s → ¬(e 0 < s ∧ IsLocalMax (offsetProfile rows x1) s) := by
    rintro s hs ⟨-, hm⟩
    rw [C.reach] at hs
    rcases C.last.turns H hl best with r | ⟨r, off⟩
    · exact no_max_of_rise (r.mono fun t ht => (hs.trans ht.1 : exp Q ≤ t)) ⟨le_rfl, lt_add_one s⟩ hm
    rcases hs.eq_or_lt with rfl | hs
    · obtain ⟨i, rfl⟩ : ∃ i, n = i + 1 := by
        rcases n with - | i
        · have := C.reach; rw [C.first] at this; exact absurd this (exp_pos Q).ne
        · exact ⟨i, rfl⟩
      obtain ⟨c, u, v, h1, h2, h⟩ := cells i (Nat.lt_succ_self i)
      have h3 : c.toFar v = exp Q := h2.trans C.reach
      cases hst : stop i with
      | false =>
        obtain ⟨w, hw, h⟩ := h.shape.final hst
        rw [h3] at hw h
        exact no_max_of_fall h ⟨hw, le_rfl⟩ hm
      | true =>
        have sign := h.leaves hst fun row hrow t ht at_ => off row hrow t ht (OffsetChart.at_age_near h3 at_)
        refine (sign_beyond H K hl best (by rw [h3]; exact exp_pos Q) sign (lt_add_one _)).1 rfl ?_
        rw [h3]; exact r.mono Icc_subset_Ici_self
    · exact no_max_of_fall (r.mono Icc_subset_Ici_self) ⟨hs, le_rfl⟩ hm
  obtain ⟨place, count⟩ := peaks_by_cell e C.order shapes C.agree last
  rw [C.first] at place count
  obtain ⟨fwd, back⟩ := peaks_over_part H K (U := Ioi 0) isOpen_Ioi (fun _ h => h) fun s hs => best _ (by have := one_div_pos.mpr (show 0 < s from hs); linarith)
  refine ⟨(offset_profile_peaks H K best).trans count, fun gamma alpha beta hg hp => ?_, fun i hi hpk => ?_⟩
  · have p : 0 < 1 / (x1 - gamma) := one_div_pos.mpr (by linarith)
    have e1 : x1 - 1 / (1 / (x1 - gamma)) = gamma := by rw [one_div_one_div]; ring
    have hp' : IsOffsetPeak rows (x1 - 1 / (1 / (x1 - gamma))) alpha beta := by rw [e1]; exact hp
    have hm := fwd _ p alpha beta hp'
    obtain ⟨i, hi, hpk, hin⟩ := place _ p hm
    refine ⟨i, hi, hpk, hin, ?_⟩
    obtain ⟨c, u, v, h1, h2, h⟩ := cells i hi
    have := h.high hpk _ (by rw [h1, h2]; exact hin) hm
    have le := le_profile (rows := rows) (x1 := x1) best p hp.1 hp.2.1
    rw [e1] at le
    exact le.trans this
  · obtain ⟨m, hm, top, -⟩ := (shapes i hi).one hpk
    have m0 : 0 < m := (up i hi.le).trans_lt hm.1
    obtain ⟨alpha, beta, hp⟩ := back m m0 top
    refine ⟨x1 - 1 / m, alpha, beta, by have := one_div_pos.mpr m0; linarith, hp, ?_⟩
    rw [sub_sub_cancel, one_div_one_div]; exact hm

/-! ## The data's own unit of age -/

section Unit

variable {U : ℝ} (H : OffsetData rows x1) (hU : 0 < U)
include H hU

/-- The rows with their ages from `x1` in units of `U`, as the package works with them. -/
noncomputable def inUnitRows (rows : List OffsetRow) (x1 U : ℝ) : List OffsetRow := rows.map (OffsetRow.inUnit x1 U)

omit H in
lemma unit_age {t t' : ℝ} : (x1 + (t - x1) / U ≤ t' ↔ t ≤ x1 + (t' - x1) * U) ∧ (t' ≤ x1 + (t - x1) / U ↔ x1 + (t' - x1) * U ≤ t) := by
  constructor
  · rw [← le_sub_iff_add_le', div_le_iff₀ hU]; constructor <;> intro h <;> linarith
  · rw [← sub_le_iff_le_add', le_div_iff₀ hU]; constructor <;> intro h <;> linarith

omit H in
lemma unit_kind : ((∀ row ∈ rows, row.l = ⊥) → ∀ row ∈ inUnitRows rows x1 U, row.l = ⊥) ∧
    ((∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b) →
      ∃ row ∈ inUnitRows rows x1 U, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b) ∧
    ((∀ t, ∃ row ∈ rows, ¬row.OneAge t) → ∀ t, ∃ row ∈ inUnitRows rows x1 U, ¬row.OneAge t) := by
  refine ⟨fun h r hr => ?_, ?_, fun h t => ?_⟩
  · obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
    show entryInUnit x1 U row.l = ⊥
    rw [h row hrow]; rfl
  · rintro ⟨row, hrow, h⟩
    refine ⟨_, List.mem_map_of_mem hrow, ?_⟩
    rcases h with ⟨x, e⟩ | ⟨a, b, ha, e⟩
    · exact .inl ⟨x1 + (x - x1) / U, by simp only [OffsetRow.inUnit, e]⟩
    · exact .inr ⟨x1 + (a - x1) / U, x1 + (b - x1) / U, by have := div_nonneg (sub_nonneg.mpr ha) hU.le; linarith, by simp only [OffsetRow.inUnit, e]⟩
  · obtain ⟨row, hrow, k⟩ := h (x1 + (t - x1) * U)
    refine ⟨_, List.mem_map_of_mem hrow, fun c => k ?_⟩
    obtain ⟨seen, l, r, n⟩ := row
    have key := fun s => unit_age (x1 := x1) hU (t := s) (t' := t)
    cases seen with
    | failedAt x => exact le_antisymm ((key x).1.mp (le_of_eq c)) ((key x).2.mp (le_of_eq (Eq.symm c)))
    | running x => exact (key x).1.mp c
    | failedBy x => exact (key x).2.mp c
    | failedBetween a b => exact ⟨(key a).1.mp c.1, (key b).2.mp c.2⟩

/-- A peak in one unit is one in the other. -/
lemma unit_peak {v alpha beta : ℝ} (hv : 0 < v) :
    IsOffsetPeak (inUnitRows rows x1 U) (x1 - v / U) (alpha / U) beta ↔ IsOffsetPeak rows (x1 - v) alpha beta := by
  have same : ∀ q ∈ Weibulls x1, offsetLogLik (inUnitRows rows x1 U) (x1 - (x1 - q.1) / U) (q.2.1 / U) q.2.2 =
      offsetLogLik rows q.1 q.2.1 q.2.2 + (rows.map OffsetRow.failed).sum * log U := fun q hq => by
    have := unit_logLik H hU (sub_pos.mpr hq.1) hq.2.1 hq.2.2
    rwa [sub_sub_cancel] at this
  have hin : 0 < alpha → 0 < beta → ((x1 - v, alpha, beta) : ℝ × ℝ × ℝ) ∈ Weibulls x1 := fun ha hb => ⟨by show x1 - v < x1; linarith, ha, hb⟩
  have base : 0 < alpha → 0 < beta → offsetLogLik (inUnitRows rows x1 U) (x1 - v / U) (alpha / U) beta = offsetLogLik rows (x1 - v) alpha beta + (rows.map OffsetRow.failed).sum * log U :=
    fun ha hb => unit_logLik H hU hv ha hb
  constructor
  · rintro ⟨ha, hb, h⟩
    have ha : 0 < alpha := by simpa [div_pos_iff_of_pos_right hU] using ha
    refine ⟨ha, hb, ?_⟩
    have cF : Continuous fun p : ℝ × ℝ × ℝ => (x1 - (x1 - p.1) / U, p.2.1 / U, p.2.2) := by fun_prop
    have t := cF.tendsto (x1 - v, alpha, beta)
    simp only [sub_sub_cancel] at t
    filter_upwards [t.eventually h, (isOpen_Weibulls x1).mem_nhds (hin ha hb)] with q h1 h2
    have := same q h2
    have := base ha hb
    linarith
  · rintro ⟨ha, hb, h⟩
    refine ⟨by positivity, hb, ?_⟩
    have cG : Continuous fun p : ℝ × ℝ × ℝ => (x1 - (x1 - p.1) * U, p.2.1 * U, p.2.2) := by fun_prop
    have t := cG.tendsto (x1 - v / U, alpha / U, beta)
    have e : ((x1 - (x1 - (x1 - v / U)) * U, alpha / U * U, beta) : ℝ × ℝ × ℝ) = (x1 - v, alpha, beta) := by
      rw [sub_sub_cancel, div_mul_cancel₀ _ hU.ne', div_mul_cancel₀ _ hU.ne']
    simp only [e] at t
    filter_upwards [t.eventually h, t.eventually ((isOpen_Weibulls x1).mem_nhds (hin ha hb))] with q h1 h2
    have e2 := same (x1 - (x1 - q.1) * U, q.2.1 * U, q.2.2) h2
    have := base ha hb
    simp only [sub_sub_cancel, mul_div_cancel_right₀ _ hU.ne'] at e2 h1 this
    linarith

end Unit

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## The data -/

/-- **Data on which the peaks of every shape are counted.** The units were watched from the start, and no window has an end. No unit is known to have failed before `x1`. A unit failed at a known
age, or in a range that starts at `x1` or later; and no one age explains every row. (A row is explained by the age `t` if it failed at `t`, was running until `t` or earlier, was found failed at `t`
or later, or in a range that `t` is in.) -/
structure PeakData (rows : List OffsetRow) (x1 : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  noEnd : ∀ row ∈ rows, row.r = ⊤
  start : ∀ row ∈ rows, row.l = ⊥
  first : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy
  failure : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b
  two : ∀ t, ∃ row ∈ rows, ¬row.OneAge t

/-- **Data with a first failure at a known age**: units watched from the start, no window with an end; the first unit known to have failed did so at the known age `x1`; and some unit was seen
alive later than that (it failed later, was still running later, or its range starts later). The other rows are of any of the four kinds. -/
structure ExactFirst (rows : List OffsetRow) (x1 : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  noEnd : ∀ row ∈ rows, row.r = ⊤
  start : ∀ row ∈ rows, row.l = ⊥
  first : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy
  exact : ∃ row ∈ rows, row.seen = .failedAt x1
  later : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t

/-- **Data with a first failure known by an age alone**: units watched from the start, no window with an end; `x1` is the first age by which a unit is known to have failed, and none is known to
have failed at `x1` itself; and some unit failed at a known age, or in a range that starts after `x1`. -/
structure FoundFirst (rows : List OffsetRow) (x1 : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  noEnd : ∀ row ∈ rows, row.r = ⊤
  start : ∀ row ∈ rows, row.l = ⊥
  first : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy
  noExact : ∀ row ∈ rows, row.seen ≠ .failedAt x1
  found : ∃ row ∈ rows, row.knownBy = x1
  later : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b

lemma PeakData.data (D : PeakData rows x1) : OffsetData rows x1 := ⟨D.legal, D.noEnd, D.first⟩

lemma ExactFirst.peakData (D : ExactFirst rows x1) : PeakData rows x1 := by
  obtain ⟨r1, h1, e1⟩ := D.exact
  refine ⟨D.legal, D.noEnd, D.start, D.first, ⟨r1, h1, .inl ⟨x1, e1⟩⟩, fun t => ?_⟩
  by_cases ht : x1 = t
  · obtain ⟨r2, h2, t', ht', -, h⟩ := D.later
    refine ⟨r2, h2, fun k => ?_⟩
    unfold OffsetRow.OneAge at k
    rcases h with e | e | ⟨b, e⟩ <;> rw [e] at k <;> simp only at k
    · linarith
    · linarith
    · linarith [k.1]
  · refine ⟨r1, h1, fun k => ?_⟩
    unfold OffsetRow.OneAge at k
    rw [e1] at k; exact ht k

lemma FoundFirst.peakData (D : FoundFirst rows x1) : PeakData rows x1 := by
  obtain ⟨r2, h2, h⟩ := D.later
  refine ⟨D.legal, D.noEnd, D.start, D.first, ⟨r2, h2, h.imp id fun ⟨a, b, ha, e⟩ => ⟨a, b, ha.le, e⟩⟩, fun t => ?_⟩
  rcases lt_or_ge x1 t with ht | ht
  · obtain ⟨r1, h1, e1⟩ := D.found
    refine ⟨r1, h1, fun k => ?_⟩
    have legal := (D.legal r1 h1).2
    have noExact := D.noExact r1 h1
    have noEnd := D.noEnd r1 h1
    unfold OffsetRow.knownBy at e1
    unfold OffsetRow.OneAge at k
    obtain ⟨seen, l, r, n⟩ := r1
    obtain rfl : r = ⊤ := noEnd
    cases seen with
    | failedAt x => obtain rfl := WithTop.coe_injective e1; exact noExact rfl
    | running x => exact nomatch e1
    | failedBy x => obtain rfl := WithTop.coe_injective e1; exact absurd k (not_le.mpr ht)
    | failedBetween a b => obtain rfl := WithTop.coe_injective e1; exact absurd k.2 (not_le.mpr ht)
  · refine ⟨r2, h2, fun k => ?_⟩
    have first := D.first r2 h2
    have noExact := D.noExact r2 h2
    unfold OffsetRow.knownBy at first
    unfold OffsetRow.OneAge at k
    rcases h with ⟨x, e⟩ | ⟨a, b, ha, e⟩ <;> rw [e] at first k <;> simp only at k first
    · have := WithTop.coe_le_coe.mp first
      exact noExact (by rw [e, le_antisymm (k.le.trans ht) this])
    · linarith [k.1]

/-! ## The peaks -/

/-- The log of the unit of age, once for each failure at a known age: how much lower a log-likelihood is in the data's own unit than in the unit `U`. -/
noncomputable def unitPart (rows : List OffsetRow) (U : ℝ) : ℝ := (rows.map OffsetRow.failed).sum * log U

lemma in_unit (H : OffsetData rows x1) {U : ℝ} (hU : 0 < U) : OffsetData (inUnitRows rows x1 U) x1 := unit_data H hU

/-- As many peaks in the one unit as in the other. -/
lemma unit_count (H : OffsetData rows x1) {U : ℝ} (hU : 0 < U) (S : ℝ → Prop) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak (inUnitRows rows x1 U) p.1 p.2.1 p.2.2 ∧ S p.2.2}.encard = {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ S p.2.2}.encard := by
  set F : ℝ × ℝ × ℝ → ℝ × ℝ × ℝ := fun p => (x1 - (x1 - p.1) / U, p.2.1 / U, p.2.2) with hF
  have inj : Function.Injective F := fun p q h => by
    obtain ⟨h1, h2⟩ := Prod.mk.inj h
    obtain ⟨h2, h3⟩ := Prod.mk.inj h2
    have h1 : (x1 - p.1) / U = (x1 - q.1) / U := by linarith
    have h1 := (div_left_inj₀ hU.ne').mp h1
    exact Prod.ext (by linarith) (Prod.ext ((div_left_inj₀ hU.ne').mp h2) h3)
  have im : {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak (inUnitRows rows x1 U) p.1 p.2.1 p.2.2 ∧ S p.2.2} = F '' {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ S p.2.2} := by
    ext ⟨g, a, b⟩; constructor
    · rintro ⟨h1, h2, h3⟩
      have hv : 0 < (x1 - g) * U := mul_pos (sub_pos.mpr h1) hU
      refine ⟨(x1 - (x1 - g) * U, a * U, b), ⟨by show x1 - (x1 - g) * U < x1; linarith, (unit_peak H hU hv).mp ?_, h3⟩, ?_⟩
      · rw [mul_div_cancel_right₀ _ hU.ne', mul_div_cancel_right₀ _ hU.ne', sub_sub_cancel]; exact h2
      · simp only [hF, sub_sub_cancel, mul_div_cancel_right₀ _ hU.ne']
    · rintro ⟨⟨g', a', b'⟩, ⟨h1, h2, h3⟩, e⟩
      simp only [hF, Prod.mk.injEq] at e
      obtain ⟨rfl, rfl, rfl⟩ := e
      have h1 : 0 < x1 - g' := sub_pos.mpr h1
      refine ⟨by have := div_pos h1 hU; show x1 - (x1 - g') / U < x1; linarith, (unit_peak H hU h1).mpr ?_, h3⟩
      rw [sub_sub_cancel]; exact h2
  rw [im, inj.encard_image]

/-- **The peaks of the likelihood, every one (Theorem 11 with Theorems 8 to 10b).** The data are failures at known ages, units still running, units found failed by an age and units that failed between
two, all watched from the start (`PeakData`); `U` is the unit of age that the cells are worked out in, and `rows` are in the data's own.

The package has cells that cover the offsets, with their signs and a last stretch (`Covered`). Then

* the likelihood of the Weibulls with an offset before `x1` has exactly as many peaks as there are cells with a peak (`peak i`), over the offset, the scale and the shape at once and of every shape;
* each peak has its offset on such a cell: `U / (x1 - gamma)` is between `e i` and `e (i + 1)`. Its log-likelihood is at most the number `y i` of that cell, less the log of the unit for each failure
  at a known age;
* and there is a peak on each such cell. -/
theorem offset_peaks_found (D : PeakData rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {start stop peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : Covered (inUnitRows rows x1 U) x1 n Q e start stop peak y) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2}.encard = {i | i < n ∧ peak i = true}.encard ∧
      (∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta →
        ∃ i < n, peak i = true ∧ U / (x1 - gamma) ∈ Ioo (e i) (e (i + 1)) ∧ offsetLogLik rows gamma alpha beta ≤ y i - unitPart rows U) ∧
      ∀ i < n, peak i = true → ∃ gamma alpha beta, gamma < x1 ∧ IsOffsetPeak rows gamma alpha beta ∧ U / (x1 - gamma) ∈ Ioo (e i) (e (i + 1)) := by
  have H := D.data
  obtain ⟨k1, k2, k3⟩ := unit_kind (rows := rows) (x1 := x1) hU
  obtain ⟨count, place, each⟩ := covered_peaks (in_unit H hU) (k1 D.start) (k2 D.failure) (k3 D.two) C
  refine ⟨?_, fun gamma alpha beta hg hp => ?_, fun i hi hpk => ?_⟩
  · have := unit_count H hU fun _ => True
    simp only [and_true] at this
    rw [← this, ← count]
  · have hv : 0 < x1 - gamma := sub_pos.mpr hg
    have hp' := (unit_peak H hU hv (alpha := alpha) (beta := beta)).mpr (by rw [sub_sub_cancel]; exact hp)
    obtain ⟨i, hi, hpk, hin, high⟩ := place _ _ _ (by have := div_pos hv hU; linarith) hp'
    rw [sub_sub_cancel, one_div_div] at hin
    refine ⟨i, hi, hpk, hin, ?_⟩
    have := unit_logLik H hU hv hp.1 hp.2.1
    rw [sub_sub_cancel] at this
    unfold unitPart
    rw [show offsetLogLik (inUnitRows rows x1 U) _ _ _ = _ from this] at high
    linarith
  · obtain ⟨gamma, alpha, beta, hg, hp, hin⟩ := each i hi hpk
    have hv : 0 < (x1 - gamma) * U := mul_pos (sub_pos.mpr hg) hU
    refine ⟨x1 - (x1 - gamma) * U, alpha * U, beta, by linarith, (unit_peak H hU hv).mp ?_, ?_⟩
    · rw [mul_div_cancel_right₀ _ hU.ne', mul_div_cancel_right₀ _ hU.ne', sub_sub_cancel]; exact hp
    · rw [sub_sub_cancel, show U / ((x1 - gamma) * U) = 1 / (x1 - gamma) by field_simp]; exact hin

/-! ## The sentence for the user -/

section Slopes

open FirstPageCeiling (Params RegularSimplex zero_is_mix)

/-- **What is worked out and checked of the slopes around a fit**, of a function of `d` numbers whose `slopes` are given, `D` being the set that the numbers can be in. `x0` is the fit; `S` puts steps in
units of the standard errors; `G0` is the slope found at the fit in these units, and `G j` that at the point `G0 + η e j`, for the corners `e j` of a simplex around the end of the next step. `check` is the
test that is made of them, and `ρ` is what is allowed for the error in a slope: that each is no more than this from a true one (`near0`, `near`) is taken for granted, and not tested. -/
structure SlopesChecked {d : ℕ} (D : Set (Params d)) (slopes : Params d → Params d → Prop) (x0 : Params d) (S : Params d ≃L[ℝ] Params d) (e : Fin (d + 1) → Params d) (η ρ : ℝ)
    (G0 : Params d) (G : Fin (d + 1) → Params d) : Prop where
  simplex : RegularSimplex e
  fit : x0 ∈ D
  mem : ∀ j, x0 + S (G0 + η • e j) ∈ D
  near0 : ∃ g, slopes x0 g ∧ ‖G0 - ContinuousLinearMap.adjoint (S : Params d →L[ℝ] Params d) g‖ ≤ ρ
  near : ∀ j, ∃ g, slopes (x0 + S (G0 + η • e j)) g ∧ ‖G j - ContinuousLinearMap.adjoint (S : Params d →L[ℝ] Params d) g‖ ≤ ρ
  small : ρ < η / (2 * d)
  check : ∀ j, ‖G j + η • e j‖ < η / (2 * d)

open scoped RealInnerProductSpace in
/-- **Theorem 6 for a function that lies below a plane at each point**, which is all that is needed of it: it need not have a gradient at the points. (An Exponential with an offset has none where the
offset is an age at which a unit was last seen running.) It is nowhere further above its value at the fit than the number `gap`. -/
theorem SlopesChecked.high {d : ℕ} (hd : 0 < d) {D : Set (Params d)} {slopes : Params d → Params d → Prop} {f : Params d → ℝ} {x0 : Params d} {S : Params d ≃L[ℝ] Params d}
    {e : Fin (d + 1) → Params d} {η ρ : ℝ} {G0 : Params d} {G : Fin (d + 1) → Params d} (c : SlopesChecked D slopes x0 S e η ρ G0 G)
    (planes : ∀ z ∈ D, ∀ g, slopes z g → ∀ θ ∈ D, f θ ≤ f z + ⟪g, θ - z⟫) : ∀ θ ∈ D, f θ ≤ f x0 + FirstPageCeiling.gap e η ρ G0 G := by
  obtain ⟨simplex, fit, mem, ⟨γ0, s0, near0⟩, near, small, check⟩ := c
  choose γ s near using near
  set A := ContinuousLinearMap.adjoint (S : Params d →L[ℝ] Params d) with hA
  have hd' : (0 : ℝ) < d := by exact_mod_cast hd
  have hη : 0 < η := (div_pos_iff_of_pos_right (by positivity)).mp ((norm_nonneg _).trans_lt (check 0))
  have half : η / d = η / (2 * d) + η / (2 * d) := by field_simp; ring
  -- whichever way the numbers move, one of the slopes falls
  obtain ⟨w, hw, hw1, h0⟩ := zero_is_mix (g := fun j => A (γ j)) fun u hu => by
    obtain ⟨j, hj⟩ := simplex.reaches hd hu
    refine ⟨j, ?_⟩
    have h1 := mul_le_mul_of_nonneg_left hj hη.le
    rw [show η * (-1 / d) = -(η / d) by ring] at h1
    have h2 := (abs_le.mp (abs_real_inner_le_norm u (G j + η • e j))).1
    have h3 := (abs_le.mp (abs_real_inner_le_norm u (A (γ j) - G j))).1
    rw [hu, one_mul] at h2 h3
    rw [norm_sub_rev] at h3
    have h4 : ⟪u, A (γ j)⟫ = ⟪u, G j + η • e j⟫ + ⟪u, A (γ j) - G j⟫ - η * ⟪u, e j⟫ := by rw [inner_add_right, inner_sub_right, inner_smul_right]; ring
    rw [h4]; linarith [near j, check j]
  have move : ∀ g p, ⟪A g, p⟫ = ⟪g, S p⟫ := fun g p => by rw [hA, ContinuousLinearMap.adjoint_inner_left]; rfl
  intro θ hθ
  set p := S.symm (θ - x0) with hp
  have hSp : S p = θ - x0 := by rw [hp, ContinuousLinearEquiv.apply_symm_apply]
  have each : ∀ j, f θ ≤ f x0 + FirstPageCeiling.gap e η ρ G0 G + ⟪A (γ j), p⟫ := fun j => by
    have h1 := planes _ (mem j) _ (s j) θ hθ
    have h2 := planes _ fit _ s0 _ (mem j)
    rw [add_sub_cancel_left, ← move] at h2
    rw [show θ - (x0 + S (G0 + η • e j)) = S (p - (G0 + η • e j)) by rw [map_sub, hSp]; abel, ← move, inner_sub_right] at h1
    have h3 : ⟪A γ0 - A (γ j), G0 + η • e j⟫ ≤ FirstPageCeiling.gap e η ρ G0 G := by
      have k1 : ‖A γ0 - A (γ j)‖ ≤ ‖G0 - G j‖ + 2 * ρ := by
        rw [show A γ0 - A (γ j) = (G0 - G j) + ((G j - A (γ j)) - (G0 - A γ0)) by abel]
        refine (norm_add_le _ _).trans (add_le_add le_rfl ((norm_sub_le _ _).trans ?_))
        linarith [near j]
      exact (real_inner_le_norm _ _).trans ((mul_le_mul_of_nonneg_right k1 (norm_nonneg _)).trans
        (Finset.le_sup' (fun j => (‖G0 - G j‖ + 2 * ρ) * ‖G0 + η • e j‖) (Finset.mem_univ j)))
    rw [inner_sub_left] at h3
    linarith
  have sum : ∑ j, w j * f θ ≤ ∑ j, w j * (f x0 + FirstPageCeiling.gap e η ρ G0 G + ⟪A (γ j), p⟫) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (each j) (hw j)
  have flat : ∑ j, w j * ⟪A (γ j), p⟫ = 0 := by
    have : ⟪∑ j, w j • A (γ j), p⟫ = 0 := by rw [h0, inner_zero_left]
    rw [sum_inner] at this
    simpa only [inner_smul_left, conj_trivial] using this
  simp only [mul_add, Finset.sum_add_distrib] at sum
  rw [← Finset.sum_mul, ← Finset.sum_mul, ← Finset.sum_mul, hw1, flat, one_mul, one_mul, one_mul, add_zero] at sum
  exact sum

/-- The numbers `(m, b)` that an Exponential with an offset before `x1` can have: the rate `b`, and `m`, the rate times the offset. -/
def ratesBefore (x1 : ℝ) : Set (Params 2) := {θ | 0 < θ 1 ∧ θ 0 < x1 * θ 1}

/-- **The slopes of the log-likelihood of an Exponential with an offset**, in `m` and in the rate `b`, by the formulas `expE`, `expEarlier` and `expLater` at the offset `k = m / b`. The slope in `m` is
that towards an earlier offset, or that towards a later one, or any number between: these are one and the same but where `k` is an age at which a unit was last seen running or a range starts. -/
def exponentialSlopes (rows : List OffsetRow) (θ g : Params 2) : Prop :=
  ∃ M ∈ Icc (expLater rows (θ 0 / θ 1) (θ 1)) (expEarlier rows (θ 0 / θ 1) (θ 1)), g = !₂[M, expE rows (θ 0 / θ 1) (θ 1) - θ 0 / θ 1 * M]

/-- The slope in the rate alone, with the offset held at `x1`. -/
def rateSlope (rows : List OffsetRow) (x1 : ℝ) (θ g : Params 1) : Prop := g = !₂[expE rows x1 (θ 0)]

/-- **A number that no Exponential with an offset before `x1` is above.** Where the rows are failures at known ages and units still running it is the formula `bestExponential` (Theorem 11a). Where some
are found failed by an age or between two it is the log-likelihood of the fit, by the search, and its gap, from the numbers that the package checks. There are three ways, by where the best offset is:

* `fromFirst`: every range starts at `x1` or later, and nobody was found failed by an age alone. The best offset is `x1` (Theorem 2 (b)), and `b` is the best rate, with the slopes at two rates next to it;
* `inside`: the best offset found, `m / b`, is before `x1`, with the slopes at three points around it (Theorem 6);
* `kink`: the best offset `k` is an age of the data (Theorem 2a). `b1` and `b2` are rates to the two sides of the fit's rate `b`: the slope in the rate is above 0 at the first and below 0 at the
  second, the one towards an earlier offset is not below 0, and that towards a later one is not above 0, or there is no later one, as a unit failed at the age `k`. -/
inductive ExponentialsBelow (rows : List OffsetRow) (x1 top : ℝ) : Prop
  | formula (kinds : ∀ row ∈ rows, ∃ x, row.seen = .failedAt x ∨ row.seen = .running x) (high : bestExponential rows x1 ≤ top)
  | fromFirst {x0 : Params 1} {S : Params 1 ≃L[ℝ] Params 1} {e : Fin 2 → Params 1} {η ρ : ℝ} {G0 : Params 1} {G : Fin 2 → Params 1}
      (ranges : ∀ row ∈ rows, (∀ q, row.seen ≠ .failedBy q) ∧ ∀ p q, row.seen = .failedBetween p q → x1 ≤ p) (checked : SlopesChecked {θ | 0 < θ 0} (rateSlope rows x1) x0 S e η ρ G0 G)
      (high : lawLogLik rows (offsetExponential x1 (x0 0)) + FirstPageCeiling.gap e η ρ G0 G ≤ top)
  | inside {x0 : Params 2} {S : Params 2 ≃L[ℝ] Params 2} {e : Fin 3 → Params 2} {η ρ : ℝ} {G0 : Params 2} {G : Fin 3 → Params 2}
      (checked : SlopesChecked (ratesBefore x1) (exponentialSlopes rows) x0 S e η ρ G0 G)
      (high : lawLogLik rows (offsetExponential (x0 0 / x0 1) (x0 1)) + FirstPageCeiling.gap e η ρ G0 G ≤ top)
  | kink {k b1 b b2 : ℝ} (upTo : ∀ row ∈ rows, row.UpTo k) (h1 : 0 < b1) (h1b : b1 ≤ b) (hb2 : b ≤ b2) (rise : 0 < expE rows k b1) (fall : expE rows k b2 < 0)
      (earlier1 : 0 ≤ expEarlier rows k b1) (earlier2 : 0 ≤ expEarlier rows k b2) (later : (∃ row ∈ rows, row.seen = .failedAt k) ∨ (expLater rows k b1 ≤ 0 ∧ expLater rows k b2 ≤ 0))
      (high : lawLogLik rows (offsetExponential k b) + 3 / 2 * (expE rows k b1 - expE rows k b2) * max (b - b1) (b2 - b) ≤ top)

section Exponentials

variable (H : OffsetData rows x1) (hl : ∀ row ∈ rows, row.l = ⊥)
include H hl

omit hl in
lemma up_to_all {k : ℝ} (hk : k < x1) : ∀ row ∈ rows, row.UpTo k := fun row hrow => OffsetRow.After.upTo (lt_of_lt_of_le (WithTop.coe_lt_coe.mpr hk) (H.first row hrow))

/-- The log-likelihood lies below the plane with these slopes, at each offset and rate. -/
lemma exponential_below_plane : ∀ z ∈ ratesBefore x1, ∀ g, exponentialSlopes rows z g → ∀ θ ∈ ratesBefore x1,
    lawLogLik rows (offsetExponential (θ 0 / θ 1) (θ 1)) ≤ lawLogLik rows (offsetExponential (z 0 / z 1) (z 1)) + inner ℝ g (θ - z) := by
  rintro z ⟨z1, z2⟩ g ⟨M, ⟨M1, M2⟩, rfl⟩ θ ⟨t1, t2⟩
  obtain ⟨p1, p2⟩ := exponential_planes H.legal hl H.noEnd (up_to_all H ((div_lt_iff₀ z1).mpr z2)) z1 (up_to_all H ((div_lt_iff₀ t1).mpr t2)) t1
  have e : θ 1 * (θ 0 / θ 1 - z 0 / z 1) = θ 0 - z 0 - z 0 / z 1 * (θ 1 - z 1) := by field_simp; ring
  have i : inner ℝ (!₂[M, expE rows (z 0 / z 1) (z 1) - z 0 / z 1 * M] : Params 2) (θ - z) =
      expE rows (z 0 / z 1) (z 1) * (θ 1 - z 1) + M * (θ 1 * (θ 0 / θ 1 - z 0 / z 1)) := by
    rw [e]; simp [PiLp.inner_apply, Fin.sum_univ_two]; ring
  rw [i]
  rcases le_total 0 (θ 1 * (θ 0 / θ 1 - z 0 / z 1)) with c | c
  · have := mul_le_mul_of_nonneg_right M1 c; linarith
  · have := mul_le_mul_of_nonpos_right M2 c; linarith

/-- **No Exponential with an offset before `x1` is above the number.** The data have a failure at the known age `x1`, and no unit is known to have failed before; `later` is asked for the formula. -/
theorem ExponentialsBelow.exponentials {top : ℝ} (E : ExponentialsBelow rows x1 top) (exact : ∃ row ∈ rows, row.seen = .failedAt x1) (later : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t) :
    ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ top := by
  have failed_from : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x := fun row hrow x e => by
    have := H.first row hrow
    unfold OffsetRow.knownBy at this; rw [e] at this; exact WithTop.coe_le_coe.mp this
  intro gamma rate hg hrate
  cases E with
  | formula kinds high => exact ((offset_exponentials H.legal H.noEnd kinds failed_from exact later).1 gamma rate hg.le hrate).trans high
  | @fromFirst x0 S e η ρ G0 G ranges checked high =>
    have hk : ∀ row ∈ rows, row.UpTo x1 := fun row hrow => by
      have h1 := failed_from row hrow
      have h2 := ranges row hrow
      have h3 := (H.legal row hrow).2
      unfold OffsetRow.UpTo
      revert h1 h2 h3
      cases row.seen <;> intro h1 h2 h3 <;> simp only
      · exact h1 _ rfl
      · exact (h2.1 _ rfl).elim
      · exact (h2.2 _ _ rfl).trans_lt h3.2.1
    refine (exponential_first_offset H.legal hl H.noEnd hk ranges gamma rate hg.le hrate).trans (le_trans ?_ high)
    have planes : ∀ z ∈ {θ : Params 1 | 0 < θ 0}, ∀ g, rateSlope rows x1 z g → ∀ θ ∈ {θ : Params 1 | 0 < θ 0},
        lawLogLik rows (offsetExponential x1 (θ 0)) ≤ lawLogLik rows (offsetExponential x1 (z 0)) + inner ℝ g (θ - z) := by
      rintro z hz g rfl θ hθ
      have p := (exponential_planes H.legal hl H.noEnd hk hz hk hθ).1
      simpa [PiLp.inner_apply, mul_comm] using p
    have k := checked.high (f := fun θ => lawLogLik rows (offsetExponential x1 (θ 0))) one_pos planes (!₂[rate] : Params 1) (by simpa using hrate)
    simpa using k
  | @inside x0 S e η ρ G0 G checked high =>
    have k := checked.high (f := fun θ => lawLogLik rows (offsetExponential (θ 0 / θ 1) (θ 1))) two_pos (exponential_below_plane H hl) !₂[rate * gamma, rate]
      ⟨hrate, by simpa [mul_comm] using mul_lt_mul_of_pos_left hg hrate⟩
    have e1 : rate * gamma / rate = gamma := by field_simp
    refine le_trans ?_ high
    simpa [e1] using k
  | @kink k b1 b b2 upTo h1 h1b hb2 rise fall earlier1 earlier2 after high =>
    refine le_trans ?_ high
    rcases after with ⟨row, hrow, e⟩ | after
    · have hk : gamma ≤ k := hg.le.trans (failed_from row hrow k e)
      exact exponential_kink H.legal hl H.noEnd upTo upTo h1 h1b hb2 rise fall earlier1 earlier2 (.inl rfl) gamma rate hk hrate
    · refine exponential_kink H.legal hl H.noEnd (last := max gamma k) upTo (fun row hrow => ?_) h1 h1b hb2 rise fall earlier1 earlier2 (.inr after) gamma rate (le_max_left _ _) hrate
      rcases max_choice gamma k with m | m <;> rw [m]
      · exact up_to_all H hg row hrow
      · exact upTo row hrow

end Exponentials

end Slopes

/-- **A number that no Gumbel is above**: the numbers of the first offset of the far chart (`s = 0`), as a cell without a width, with the point that the search found there. A Gumbel is no
higher than the log-likelihood at that point and `f² / (2 m)`. -/
structure GumbelsBelow (rows : List OffsetRow) (x1 top : ℝ) (N : CellNumbers) : Prop where
  chart : N.chart = .far
  from_0 : N.u = 0
  to_0 : N.v = 0
  checks : N.Checks rows x1
  none : N.PassesNone rows x1
  high : N.found rows x1 + N.f ^ 2 / (2 * N.m) ≤ top

lemma GumbelsBelow.gumbels {top : ℝ} {N : CellNumbers} (G : GumbelsBelow rows x1 top N) (H : OffsetData rows x1)
    (K : (∀ row ∈ rows, row.l = ⊥) ∨ ((∀ row ∈ rows, row.Followed) ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)) : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ top := by
  obtain ⟨chart, from_0, to_0, checks, none, high⟩ := G
  have c := checks.checked0 H none
  have w := checks.whole H none
  have mid := checks.middle
  rw [from_0, to_0] at c w mid
  have z : N.w.s0 = 0 := le_antisymm mid.2 mid.1
  have low := gumbel_height H K c (by rw [chart] at w; rw [chart]; exact w)
  unfold CellNumbers.found at high
  rw [chart, z] at high
  exact fun mu sigma hs => (low mu sigma hs).trans high

/-- The Weibulls in the unit `U` and in the data's own, at once. -/
lemma from_unit (H : OffsetData rows x1) {U : ℝ} (hU : 0 < U) {top b0 : ℝ} (all : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → b0 ≤ beta →
    offsetLogLik (inUnitRows rows x1 U) gamma alpha beta ≤ top + unitPart rows U) : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → b0 ≤ beta → offsetLogLik rows gamma alpha beta ≤ top := by
  intro gamma alpha beta hg ha hb h1
  have hv : 0 < x1 - gamma := sub_pos.mpr hg
  have e := unit_logLik H hU hv ha hb
  rw [sub_sub_cancel] at e
  have := all (x1 - (x1 - gamma) / U) (alpha / U) beta (by have := div_pos hv hU; linarith) (div_pos ha hU) hb h1
  rw [show offsetLogLik (inUnitRows rows x1 U) _ _ _ = _ from e] at this
  unfold unitPart at this; linarith

/-- And the Exponentials. -/
lemma to_unit (H : OffsetData rows x1) {U : ℝ} (hU : 0 < U) {top : ℝ} (all : ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik rows (offsetExponential gamma rate) ≤ top) :
    ∀ gamma rate, gamma < x1 → 0 < rate → lawLogLik (inUnitRows rows x1 U) (offsetExponential gamma rate) ≤ top + unitPart rows U := by
  intro gamma rate hg hr
  have hv : 0 < (x1 - gamma) * U := mul_pos (sub_pos.mpr hg) hU
  have a0 : 0 < 1 / rate * U := mul_pos (one_div_pos.mpr hr) hU
  have e := unit_logLik H hU hv a0 one_pos
  rw [mul_div_cancel_right₀ _ hU.ne', mul_div_cancel_right₀ _ hU.ne', sub_sub_cancel] at e
  rw [exponential_as_weibull (in_unit H hU) hg hr, show offsetLogLik (inUnitRows rows x1 U) _ _ _ = _ from e]
  have g1 : x1 - (x1 - gamma) * U < x1 := by linarith
  have := all _ (rate / U) g1 (div_pos hr hU)
  rw [exponential_as_weibull H g1 (div_pos hr hU), show 1 / (rate / U) = 1 / rate * U by field_simp] at this
  unfold unitPart; linarith

/-- What the unit does to the data. -/
lemma ExactFirst.inUnit (D : ExactFirst rows x1) {U : ℝ} (hU : 0 < U) : ExactFirst (inUnitRows rows x1 U) x1 := by
  have H := in_unit D.peakData.data hU
  refine ⟨H.legal, H.noEnd, (unit_kind (x1 := x1) hU).1 D.start, H.first, ?_, ?_⟩
  · obtain ⟨row, hrow, e⟩ := D.exact
    exact ⟨_, List.mem_map_of_mem hrow, by simp only [OffsetRow.inUnit, e, sub_self, zero_div, add_zero]⟩
  · obtain ⟨row, hrow, t, ht, hl, e⟩ := D.later
    refine ⟨_, List.mem_map_of_mem hrow, x1 + (t - x1) / U, by have := div_pos (sub_pos.mpr ht) hU; linarith, ?_, ?_⟩
    · have : (OffsetRow.inUnit x1 U row).l = ⊥ := (unit_kind (x1 := x1) hU).1 D.start _ (List.mem_map_of_mem hrow)
      rw [this]; exact WithBot.bot_lt_coe _
    · rcases e with e | e | ⟨b, e⟩
      · exact .inl (by simp only [OffsetRow.inUnit, e])
      · exact .inr (.inl (by simp only [OffsetRow.inUnit, e]))
      · exact .inr (.inr ⟨x1 + (b - x1) / U, by simp only [OffsetRow.inUnit, e]⟩)

/-- **The guarantee for the user (Theorem 11a with Theorems 8 to 11).** The data have a first failure at the known age `x1` (`ExactFirst`), with any of the other kinds of rows beside it, all units
watched from the start. The package has

* cells that cover the offsets, worked out in the unit of age `U`, with a number `y i` for each cell with a peak (`Covered`);
* a number for the Exponentials (`ExponentialsBelow`), and one for the Gumbels (`GumbelsBelow`);
* and `top`, which is at least each of these numbers, all put in the data's own unit (`unitPart`).

Then **no Weibull with an offset before `x1` and a shape of 1 or more has a log-likelihood above `top`**, whatever its offset, scale and shape are. -/
theorem offset_fit_guaranteed (D : ExactFirst rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {start stop peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : Covered (inUnitRows rows x1 U) x1 n Q e start stop peak y) {top : ℝ} (peaks : ∀ i < n, peak i = true → y i ≤ top + unitPart rows U)
    (exponentials : ExponentialsBelow rows x1 top) {N : CellNumbers} (gumbels : GumbelsBelow (inUnitRows rows x1 U) x1 (top + unitPart rows U) N) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ top := by
  have H := D.peakData.data
  have D' := D.inUnit hU
  have P := covered_peaks D'.peakData.data D'.start D'.peakData.failure D'.peakData.two C
  have all := offset_guarantee D'.legal D'.noEnd D'.first D'.exact D'.later (c := top + unitPart rows U)
    (fun gamma alpha beta hg _ hp => by obtain ⟨i, hi, hpk, -, high⟩ := P.2.1 gamma alpha beta hg hp; exact high.trans (peaks i hi hpk))
    (to_unit H hU (exponentials.exponentials H D.start D.exact D.later)) (gumbels.gumbels D'.peakData.data (.inl D'.start))
  exact fun gamma alpha beta hg ha hb => from_unit H hU (b0 := 1) (fun g a b hg ha _ hb => all g a b hg ha hb) gamma alpha beta hg ha (by linarith) hb

/-- **So a fit is as close to the best as `top` is to it.** If the log-likelihood of the fit is `top - gap` or more, no Weibull with an offset before `x1` and a shape of 1 or more is more than `gap`
better than the fit. -/
theorem offset_fit_within_gap (D : ExactFirst rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {start stop peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : Covered (inUnitRows rows x1 U) x1 n Q e start stop peak y) {top : ℝ} (peaks : ∀ i < n, peak i = true → y i ≤ top + unitPart rows U)
    (exponentials : ExponentialsBelow rows x1 top) {N : CellNumbers} (gumbels : GumbelsBelow (inUnitRows rows x1 U) x1 (top + unitPart rows U) N)
    {fit gap : ℝ} (close : top - gap ≤ fit) : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ fit + gap :=
  fun gamma alpha beta hg ha hb => (offset_fit_guaranteed D hU C peaks exponentials gumbels gamma alpha beta hg ha hb).trans (by linarith)

/-- **The guarantee over every shape (Theorem 11b (b) with Theorems 8 to 11).** The data have a first failure that is known by an age alone (`FoundFirst`). The package has the same as in
`offset_fit_guaranteed`, but no number for the Exponentials, which are Weibulls of shape 1 and need none. Then **no Weibull with an offset before `x1` has a log-likelihood above `top`, of any
shape**. -/
theorem any_shape_fit_guaranteed (D : FoundFirst rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {start stop peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : Covered (inUnitRows rows x1 U) x1 n Q e start stop peak y) {top : ℝ} (peaks : ∀ i < n, peak i = true → y i ≤ top + unitPart rows U)
    {N : CellNumbers} (gumbels : GumbelsBelow (inUnitRows rows x1 U) x1 (top + unitPart rows U) N) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤ top := by
  have H := D.peakData.data
  have P := D.peakData
  obtain ⟨k1, k2, k3⟩ := unit_kind (rows := rows) (x1 := x1) hU
  have H' := in_unit H hU
  have found := covered_peaks H' (k1 P.start) (k2 P.failure) (k3 P.two) C
  have noExact : ∀ row ∈ inUnitRows rows x1 U, row.seen ≠ .failedAt x1 := fun r hr k => by
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
    have := D.noExact row hrow
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x =>
      have k : x1 + (x - x1) / U = x1 := Seen.failedAt.inj k
      have k : (x - x1) / U = 0 := by linarith
      rcases div_eq_zero_iff.mp k with k | k
      · exact this (congrArg Seen.failedAt (sub_eq_zero.mp k))
      · exact hU.ne' k
    | _ => simp only [OffsetRow.inUnit, reduceCtorEq] at k
  have first : ∃ row ∈ inUnitRows rows x1 U, row.knownBy = x1 := by
    obtain ⟨row, hrow, e⟩ := D.found
    refine ⟨_, List.mem_map_of_mem hrow, ?_⟩
    have noEnd := D.noEnd row hrow
    obtain ⟨seen, l, r, n⟩ := row
    obtain rfl : r = ⊤ := noEnd
    unfold OffsetRow.knownBy at e ⊢
    cases seen with
    | running x => exact nomatch e
    | failedAt x => obtain rfl := WithTop.coe_injective e; simp [OffsetRow.inUnit]
    | failedBy x => obtain rfl := WithTop.coe_injective e; simp [OffsetRow.inUnit]
    | failedBetween a b => obtain rfl := WithTop.coe_injective e; simp [OffsetRow.inUnit]
  have later : ∃ row ∈ inUnitRows rows x1 U, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b := by
    obtain ⟨row, hrow, h⟩ := D.later
    refine ⟨_, List.mem_map_of_mem hrow, ?_⟩
    rcases h with ⟨x, e⟩ | ⟨a, b, ha, e⟩
    · exact .inl ⟨x1 + (x - x1) / U, by simp only [OffsetRow.inUnit, e]⟩
    · exact .inr ⟨x1 + (a - x1) / U, x1 + (b - x1) / U, by have := div_pos (sub_pos.mpr ha) hU; linarith, by simp only [OffsetRow.inUnit, e]⟩
  have all := any_shape_guarantee H'.legal H'.noEnd (k1 P.start) H'.first noExact first later (c := top + unitPart rows U)
    (fun gamma alpha beta hg hp => by obtain ⟨i, hi, hpk, -, high⟩ := found.2.1 gamma alpha beta hg hp; exact high.trans (peaks i hi hpk)) (gumbels.gumbels H' (.inl (k1 P.start)))
  exact fun gamma alpha beta hg ha hb => from_unit H hU (b0 := 0) (fun g a b hg ha hb _ => all g a b hg ha hb) gamma alpha beta hg ha hb hb.le

/-- **And the fit, over every shape**: if its log-likelihood is `top - gap` or more, no Weibull with an offset before `x1` is more than `gap` better, of any shape. -/
theorem any_shape_fit_within (D : FoundFirst rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {start stop peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : Covered (inUnitRows rows x1 U) x1 n Q e start stop peak y) {top : ℝ} (peaks : ∀ i < n, peak i = true → y i ≤ top + unitPart rows U)
    {N : CellNumbers} (gumbels : GumbelsBelow (inUnitRows rows x1 U) x1 (top + unitPart rows U) N) {fit gap : ℝ} (close : top - gap ≤ fit) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤ fit + gap :=
  fun gamma alpha beta hg ha hb => (any_shape_fit_guaranteed D hU C peaks gumbels gamma alpha beta hg ha hb).trans (by linarith)

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## Late entry -/

/-- **Data with late entry**: failures at known ages and units still running, each watched from the start or from an age of its own, and no window with an end. The first failure is at `x1`, and some
unit was seen alive at a later age, after it entered. -/
structure LateData (rows : List OffsetRow) (x1 : ℝ) : Prop where
  legal : ∀ row ∈ rows, row.Legal
  kinds : ∀ row ∈ rows, row.Followed
  first : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → x1 ≤ x
  exact : ∃ row ∈ rows, row.seen = .failedAt x1
  later : ∃ row ∈ rows, ∃ t, x1 < t ∧ row.WatchedTo t

lemma LateData.data (D : LateData rows x1) : OffsetData rows x1 := by
  refine ⟨D.legal, fun row hrow => (D.kinds row hrow).1, fun row hrow => ?_⟩
  obtain ⟨r, x, e | e⟩ := D.kinds row hrow <;> unfold OffsetRow.knownBy <;> rw [e]
  · exact WithTop.coe_le_coe.mpr (D.first row hrow x e)
  · simp only [r]; exact le_top

lemma LateData.failure (D : LateData rows x1) : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x := by
  obtain ⟨row, hrow, e⟩ := D.exact; exact ⟨row, hrow, x1, e⟩

lemma LateData.oneBest (D : LateData rows x1) : OneBest rows x1 := .inr ⟨D.kinds, D.failure⟩

lemma entry_in_unit {U : ℝ} (hU : 0 < U) {l : WithBot ℝ} {t : ℝ} (h : l < t) : entryInUnit x1 U l < ((x1 + (t - x1) / U : ℝ) : WithBot ℝ) := by
  induction l with
  | bot => exact WithBot.bot_lt_coe _
  | coe l =>
    have := WithBot.coe_lt_coe.mp h
    exact WithBot.coe_lt_coe.mpr (by gcongr)

lemma LateData.inUnit (D : LateData rows x1) {U : ℝ} (hU : 0 < U) : LateData (inUnitRows rows x1 U) x1 := by
  have H := in_unit D.data hU
  refine ⟨H.legal, fun r hr => ?_, fun r hr x e => ?_, ?_, ?_⟩
  · obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
    obtain ⟨-, x, e⟩ := D.kinds row hrow
    refine ⟨H.noEnd _ hr, x1 + (x - x1) / U, ?_⟩
    rcases e with e | e
    · exact .inl (by simp only [OffsetRow.inUnit, e])
    · exact .inr (by simp only [OffsetRow.inUnit, e])
  · have := H.first r hr
    unfold OffsetRow.knownBy at this; rw [e] at this; exact WithTop.coe_le_coe.mp this
  · obtain ⟨row, hrow, e⟩ := D.exact
    exact ⟨_, List.mem_map_of_mem hrow, by simp only [OffsetRow.inUnit, e, sub_self, zero_div, add_zero]⟩
  · obtain ⟨row, hrow, t, ht, hl, e⟩ := D.later
    refine ⟨_, List.mem_map_of_mem hrow, x1 + (t - x1) / U, by have := div_pos (sub_pos.mpr ht) hU; linarith, entry_in_unit hU hl, ?_⟩
    rcases e with e | e | ⟨b, e⟩
    · exact .inl (by simp only [OffsetRow.inUnit, e])
    · exact .inr (.inl (by simp only [OffsetRow.inUnit, e]))
    · exact .inr (.inr ⟨x1 + (b - x1) / U, by simp only [OffsetRow.inUnit, e]⟩)

/-- **The side of 1 that the best shape is on**, over the offsets from `a` to `b` of a chart, by numbers (Theorem 11b (a)). `F` is a bound for the mean of `y` over the failures, `A` for the sum of
`Psi`, and the time that the units were watched is from `T0` to `T1`. With `up = false` every shape of a peak there is below 1, with `up = true` above. -/
inductive ShapeSide (rows : List OffsetRow) (x1 a b : ℝ) : OffsetChart → Bool → Prop
  | far_below {F A T0 T1 : ℝ} (ha : 0 ≤ a) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < a) (hF : failedMean rows (fun t => farAge a (t - x1)) ≤ F) (hA : A ≤ farSumLow rows x1 a b)
      (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 a b) (hT1 : farTimeHigh rows x1 a b ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) : ShapeSide rows x1 a b .far false
  | far_above {F A T0 T1 : ℝ} (ha : 0 ≤ a) (start : ∀ row ∈ rows, row.l = ⊥ → 0 < a) (hF : F ≤ failedMean rows (fun t => farAge b (t - x1))) (hA : farSumHigh rows x1 a b ≤ A)
      (h0 : 0 < T0) (hT0 : T0 ≤ farTimeLow rows x1 a b) (hT1 : farTimeHigh rows x1 a b ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) : ShapeSide rows x1 a b .far true
  | near_below {F A T0 T1 : ℝ} (hF : failedMean rows (fun t => log (t - (x1 - exp (-a)))) ≤ F) (hA : A ≤ nearSumLow rows x1 (exp (-b)) (exp (-a)))
      (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 (exp (-b)) (exp (-a))) (hT1 : nearTimeHigh rows x1 (exp (-b)) (exp (-a)) ≤ T1) (c0 : F < A / T0) (c1 : F < A / T1) :
      ShapeSide rows x1 a b .near false
  | near_above {F A T0 T1 : ℝ} (hF : F ≤ failedMean rows (fun t => log (t - (x1 - exp (-b))))) (hA : nearSumHigh rows x1 (exp (-b)) (exp (-a)) ≤ A)
      (h0 : 0 < T0) (hT0 : T0 ≤ nearTimeLow rows x1 (exp (-b)) (exp (-a))) (hT1 : nearTimeHigh rows x1 (exp (-b)) (exp (-a)) ≤ T1) (c0 : A / T0 < F) (c1 : A / T1 < F) :
      ShapeSide rows x1 a b .near true

lemma near_place {a b s : ℝ} (hs : s ∈ Icc (exp a) (exp b)) : 0 < s ∧ 1 / s ∈ Icc (exp (-b)) (exp (-a)) := by
  have s0 : 0 < s := (exp_pos a).trans_le hs.1
  rw [exp_neg, exp_neg, ← one_div, ← one_div]
  exact ⟨s0, one_div_le_one_div_of_le s0 hs.2, one_div_le_one_div_of_le (exp_pos a) hs.1⟩

lemma ShapeSide.gap (D : LateData rows x1) {c : OffsetChart} {a b : ℝ} {up : Bool} (h : ShapeSide rows x1 a b c up) :
    ∀ s ∈ Icc (c.toFar a) (c.toFar b), 0 < s → 0 < upward up * offsetGap rows (x1 - 1 / s) := by
  intro s hs s0
  cases h with
  | far_below ha start hF hA h0 hT0 hT1 c0 c1 =>
    have := far_low D.legal D.first D.failure D.kinds ha start hF hA h0 hT0 hT1 c0 c1 s hs s0
    simp only [upward, Bool.false_eq_true, ite_false]; linarith
  | far_above ha start hF hA h0 hT0 hT1 c0 c1 =>
    have := far_high D.legal D.first D.failure D.kinds ha start hF hA h0 hT0 hT1 c0 c1 s hs s0
    simp only [upward, ite_true]; linarith
  | near_below hF hA h0 hT0 hT1 c0 c1 =>
    have := near_low D.legal D.first D.failure D.kinds hF hA h0 hT0 hT1 c0 c1 s s0 (near_place hs).2
    simp only [upward, Bool.false_eq_true, ite_false]; linarith
  | near_above hF hA h0 hT0 hT1 c0 c1 =>
    have := near_high D.legal D.first D.failure D.kinds (exp_pos _) hF hA h0 hT0 hT1 c0 c1 s s0 (near_place hs).2
    simp only [upward, ite_true]; linarith

/-- On a settled cell there is a best scale and shape at each offset, also where ages are passed. -/
lemma SettledCell.best (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v : ℝ} {start stop : Bool} (h : SettledCell rows x1 c u v start stop) :
    ∀ q ∈ Icc u v, 0 < c.toFar q → ∃ alpha beta, IsBestAt rows (x1 - 1 / c.toFar q) alpha beta := by
  intro q hq hs
  cases h with
  | oneSign N up checks none big => obtain ⟨a, b, h⟩ := checks.best H K none hq; exact OffsetChart.best_is H hs h
  | oneBend N _ _ checks none bend first final => obtain ⟨a, b, h⟩ := checks.best H K none hq; exact OffsetChart.best_is H hs h
  | passing N up more checks passes big =>
    have split : ∀ s ∈ Icc N.u N.v, ∀ a b, 0 < b → N.chart.logLik rows x1 s a b = partsLogLik N.chart.ages (N.parts rows x1) (s, a, b) + N.leftOut rows x1 s a b :=
      fun s hs a b hb => OffsetChart.is_split H (checks.has hs) hb fun d hd => OffsetChart.before_earlier (checks.has hs) hs.2 (checks.kept d hd)
    obtain ⟨x, y, -, hb, best, -⟩ := passing_best (checks.checked H) (checks.bounds H).1 passes.small split (checks.tops H K) q hq
    obtain ⟨A, C, g, hg, h1, h2⟩ := OffsetChart.same_law (rows := rows) H hs
    obtain ⟨hA, -, e⟩ := h1 (N.w.A q x y) _ hb
    refine ⟨_, _, hA, mul_pos hb hg, fun a' b' ha' hb' => ?_⟩
    obtain ⟨p, e'⟩ := h2 a' b' ha' hb'
    rw [e', ← e]; exact best _ _ p

/-- **Closer to the peak**: on the cell from `u` to `v`, the offsets from `a` to `b` that the peak is between. Each of the two is an end of the cell, or the sign of the slope is known there: the
profile rises at `a`, or falls at `b`. -/
structure Closer (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (u v a b : ℝ) : Prop where
  low : a = u ∨ (a ∈ Ico u v ∧ SignKnown x1 c a true rows)
  high : b = v ∨ (b ∈ Ioc u v ∧ SignKnown x1 c b false rows)

/-- **A cell of the list, for data with late entry**, from `u` to `v` of a chart, with the signs at its ends:

* `low`: every shape of a peak there would be below 1. Nothing else is known of the cell, and no signs (`none`);
* `turns`: a settled cell without a peak;
* `kept`: a settled cell with a peak, which has a shape above 1, with a bound for it. That is known from the offsets from `a` to `b` that it is between;
* `left`: a settled cell with a peak, which has a shape below 1, and is not counted. -/
inductive LateCell (rows : List OffsetRow) (x1 : ℝ) (c : OffsetChart) (u v : ℝ) : Option (Bool × Bool) → Bool → ℝ → Prop
  | low {y : ℝ} (h : ShapeSide rows x1 u v c false) : LateCell rows x1 c u v none false y
  | turns {start stop : Bool} {y : ℝ} (h : SettledCell rows x1 c u v start stop) (flat : start = false ∨ stop = true) : LateCell rows x1 c u v (some (start, stop)) false y
  | kept {y a b : ℝ} (h : SettledCell rows x1 c u v true false) (closer : Closer rows x1 c u v a b) (side : ShapeSide rows x1 a b c true) (top : TopBelow rows x1 c u v y) :
      LateCell rows x1 c u v (some (true, false)) true y
  | left {y a b : ℝ} (h : SettledCell rows x1 c u v true false) (closer : Closer rows x1 c u v a b) (side : ShapeSide rows x1 a b c false) : LateCell rows x1 c u v (some (true, false)) false y

/-- **What the package has in hand for data with late entry**: as `Covered`, with the cells of `LateCell`, and with a last stretch, from `x1 - e^(-Q)` to `x1`, on which every shape of a peak would be
below 1 (the numbers of `ShapeSide` in the near chart, up to the first failure itself). `sign i` is `none` where the signs of the cell are not known, and `peak i` says whether there is a peak with a
shape above 1 on it. Where two cells with signs meet these agree. -/
structure LateCovered (rows : List OffsetRow) (x1 : ℝ) (n : ℕ) (Q : ℝ) (e : ℕ → ℝ) (sign : ℕ → Option (Bool × Bool)) (peak : ℕ → Bool) (y : ℕ → ℝ) : Prop where
  first : e 0 = 0
  order : ∀ i < n, e i < e (i + 1)
  cells : ∀ i < n, ∃ (c : OffsetChart) (u v : ℝ), c.toFar u = e i ∧ c.toFar v = e (i + 1) ∧ LateCell rows x1 c u v (sign i) (peak i) (y i)
  agree : ∀ i, i + 1 < n → ∀ a b a' b', sign i = some (a, b) → sign (i + 1) = some (a', b') → b = true → a' = true
  reach : e n = exp Q
  last : ∃ F A T0 T1 : ℝ, failedMean rows (fun t => log (t - (x1 - exp (-Q)))) ≤ F ∧ A ≤ nearSumLow rows x1 0 (exp (-Q)) ∧ 0 < T0 ∧ T0 ≤ nearTimeLow rows x1 0 (exp (-Q)) ∧
    nearTimeHigh rows x1 0 (exp (-Q)) ≤ T1 ∧ F < A / T0 ∧ F < A / T1

/-- On a settled cell with a peak: where the slope is above 0 the profile is higher just after the offset, and where it is below 0 just before it. -/
lemma SettledCell.higher (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v : ℝ} (h : SettledCell rows x1 c u v true false) {q : ℝ} {up : Bool} (hq : q ∈ Icc u v)
    (sign : SlopeSign rows x1 c q up) :
    (up = true → q < v → ∃ s ∈ Ioo q v, c.profile rows x1 q < c.profile rows x1 s) ∧ (up = false → u < q → ∃ s ∈ Ioo u q, c.profile rows x1 q < c.profile rows x1 s) := by
  cases h with
  | oneBend N _ _ checks none bend first final =>
    obtain ⟨p, d, eq, -⟩ := cell_slope (checks.checked0 H none) (checks.whole H none) (checks.tops H K)
    obtain ⟨a, b, hb⟩ := checks.best H K none hq
    have pos := sign a b hb
    have t := hasDerivWithinAt_iff_tendsto_slope.mp (d q hq)
    rw [checks.slope_same none hq, ← eq q hq a b hb] at pos
    constructor
    · rintro rfl hqv
      simp only [upward, ite_true, one_mul] at pos
      have near := (t.mono_left (nhdsWithin_mono q (s := Ioo q N.v) fun s hs => ⟨⟨hq.1.trans hs.1.le, hs.2.le⟩, ne_of_gt hs.1⟩)).eventually (lt_mem_nhds pos)
      have := left_nhdsWithin_Ioo_neBot hqv
      obtain ⟨s, h1, h2⟩ := (near.and self_mem_nhdsWithin).exists
      refine ⟨s, h2, ?_⟩
      rw [slope_def_field, div_pos_iff_of_pos_right (sub_pos.mpr h2.1)] at h1
      exact sub_pos.mp h1
    · rintro rfl huq
      simp only [upward, Bool.false_eq_true, ite_false, neg_mul, one_mul, Left.neg_pos_iff] at pos
      have near := (t.mono_left (nhdsWithin_mono q (s := Ioo N.u q) fun s hs => ⟨⟨hs.1.le, hs.2.le.trans hq.2⟩, ne_of_lt hs.2⟩)).eventually (gt_mem_nhds pos)
      have := right_nhdsWithin_Ioo_neBot huq
      obtain ⟨s, h1, h2⟩ := (near.and self_mem_nhdsWithin).exists
      refine ⟨s, h2, ?_⟩
      rw [slope_def_field] at h1
      rcases div_neg_iff.mp h1 with ⟨h3, -⟩ | ⟨-, h3⟩
      · exact sub_pos.mp h3
      · exact absurd h2.2 (not_lt.mpr (sub_pos.mp h3).le)

/-- So the peak is between the two offsets. -/
lemma SettledCell.closer (H : OffsetData rows x1) (K : OneBest rows x1) {c : OffsetChart} {u v a b : ℝ} (h : SettledCell rows x1 c u v true false) (wide : u < v) (k : Closer rows x1 c u v a b) :
    ∀ s ∈ Ioo (c.toFar u) (c.toFar v), IsLocalMax (offsetProfile rows x1) s → s ∈ Icc (c.toFar a) (c.toFar b) := by
  have mono := c.toFar_mono
  have mem : ∀ {s}, s ∈ Icc u v → c.toFar s ∈ Icc (c.toFar u) (c.toFar v) := fun hs => ⟨mono.monotone hs.1, mono.monotone hs.2⟩
  intro s hs hm
  refine peak_between (OffsetChart.run_toFar (h.run H K wide)) ?_ ?_ hs hm
  · rcases k.low with rfl | ⟨ha, sign⟩
    · exact .inl rfl
    · obtain ⟨s, hs, high⟩ := (h.higher H K ⟨ha.1, ha.2.le⟩ (sign.sign H K)).1 rfl ha.2
      exact .inr ⟨mono.monotone ha.1, _, mem ⟨ha.1.trans hs.1.le, hs.2.le⟩, mono hs.1, high⟩
  · rcases k.high with rfl | ⟨hb, sign⟩
    · exact .inl rfl
    · obtain ⟨s, hs, high⟩ := (h.higher H K ⟨hb.1.le, hb.2⟩ (sign.sign H K)).2 rfl hb.1
      exact .inr ⟨mono.monotone hb.2, _, mem ⟨hs.1.le, hs.2.le.trans hb.2⟩, mono hs.2, high⟩

/-- The count with late entry, in the unit in which the cells are worked out. -/
theorem late_covered_peaks (D : LateData rows x1) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {sign : ℕ → Option (Bool × Bool)} {peak : ℕ → Bool} {y : ℕ → ℝ} (C : LateCovered rows x1 n Q e sign peak y) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ 1 ≤ p.2.2}.encard = {i | i < n ∧ peak i = true}.encard ∧
      ∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta → 1 ≤ beta →
        1 < beta ∧ ∃ i < n, peak i = true ∧ 1 / (x1 - gamma) ∈ Ioo (e i) (e (i + 1)) ∧ offsetLogLik rows gamma alpha beta ≤ y i := by
  classical
  have H := D.data
  have K := D.oneBest
  have cells : ∀ i < n, ∃ (c : OffsetChart) (u v : ℝ), c.toFar u = e i ∧ c.toFar v = e (i + 1) ∧ u < v ∧ LateCell rows x1 c u v (sign i) (peak i) (y i) := fun i hi => by
    obtain ⟨c, u, v, h1, h2, h⟩ := C.cells i hi
    exact ⟨c, u, v, h1, h2, c.toFar_mono.lt_iff_lt.mp (by rw [h1, h2]; exact C.order i hi), h⟩
  -- a cell with signs is settled
  have settled : ∀ i < n, ∀ a b, sign i = some (a, b) → ∃ (c : OffsetChart) (u v : ℝ), c.toFar u = e i ∧ c.toFar v = e (i + 1) ∧ u < v ∧ SettledCell rows x1 c u v a b ∧
      (a = true → b = false → ∃ a' b', Closer rows x1 c u v a' b' ∧
        ((peak i = true ∧ ShapeSide rows x1 a' b' c true ∧ TopBelow rows x1 c u v (y i)) ∨ (peak i = false ∧ ShapeSide rows x1 a' b' c false))) :=
    fun i hi a b hs => by
      obtain ⟨c, u, v, h1, h2, wide, h⟩ := cells i hi
      refine ⟨c, u, v, h1, h2, wide, ?_⟩
      rw [hs] at h
      generalize peak i = p at h ⊢
      generalize y i = z at h ⊢
      cases h with
      | turns h flat => exact ⟨h, fun h1 h2 => by rcases flat with f | f <;> simp_all⟩
      | kept h closer side top => exact ⟨h, fun _ _ => ⟨_, _, closer, .inl ⟨rfl, side, top⟩⟩⟩
      | left h closer side => exact ⟨h, fun _ _ => ⟨_, _, closer, .inr ⟨rfl, side⟩⟩⟩
  set k : ℕ → Option Run := fun i => if i < n then (sign i).map fun p => Run.between p.1 p.2 else none with hk
  have kn : k n = none := by simp [hk]
  have ks : ∀ {i r}, k i = some r → i < n ∧ ∃ a b, sign i = some (a, b) ∧ Run.between a b = r := fun {i r} h => by
    simp only [hk] at h
    split_ifs at h with hi
    obtain ⟨⟨a, b⟩, h1, h2⟩ := Option.map_eq_some_iff.mp h
    exact ⟨hi, a, b, h1, h2⟩
  have hill : ∀ {a b}, Run.between a b = .hill → a = true ∧ b = false := fun {a b} h => by cases a <;> cases b <;> simp_all [Run.between]
  have hillOf : ∀ i < n, peak i = true → sign i = some (true, false) := fun i hi hp => by
    obtain ⟨c, u, v, -, -, -, h⟩ := cells i hi
    rw [hp] at h
    generalize sign i = t at h ⊢
    cases h; rfl
  obtain ⟨F, A, T0, T1, hF, hA, h0, hT0, hT1, c0, c1⟩ := C.last
  have main := late_peaks_counted H D.kinds D.failure e C.first k C.order
    (fun i hi hn s hs s0 => by
      obtain ⟨c, u, v, h1, h2, wide, h⟩ := cells i hi
      have none : sign i = none := by simpa [hk, hi] using hn
      rw [none] at h
      generalize peak i = p at h
      generalize y i = z at h
      cases h with
      | low h =>
        have := h.gap D s (by rw [h1, h2]; exact hs) s0
        simp only [upward, Bool.false_eq_true, ite_false] at this; linarith)
    (fun i hi hn s hs s0 => by
      obtain ⟨r, hr⟩ := Option.ne_none_iff_exists'.mp hn
      obtain ⟨-, a, b, h1, -⟩ := ks hr
      obtain ⟨c, u, v, h2, h3, wide, h, -⟩ := settled i hi a b h1
      rw [← h2, ← h3] at hs
      obtain ⟨q, hq, rfl⟩ := OffsetChart.onto hs
      exact h.best H K q hq s0)
    (fun i hi r hr => by
      obtain ⟨-, a, b, h1, rfl⟩ := ks hr
      obtain ⟨c, u, v, h2, h3, wide, h, -⟩ := settled i hi a b h1
      rw [← h2, ← h3]; exact OffsetChart.run_toFar (h.run H K wide))
    (.inl ⟨kn, fun s hs s0 => near_low D.legal D.first D.failure D.kinds hF hA h0 hT0 hT1 c0 c1 s s0
      ⟨(one_div_pos.mpr s0).le, by rw [C.reach] at hs; rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (exp_pos Q) hs⟩⟩)
    (fun i => peak i = true) (fun _ => False)
    (fun i hi hr s hs hm => by
      obtain ⟨-, a, b, h1, hr⟩ := ks hr
      obtain ⟨rfl, rfl⟩ := hill hr
      obtain ⟨c, u, v, h2, h3, wide, h, more⟩ := settled i hi _ _ h1
      obtain ⟨a', b', closer, side⟩ := more rfl rfl
      rw [← h2, ← h3] at hs
      have on := h.closer H K wide closer s hs hm
      have s0 : 0 < s := lt_of_le_of_lt (by
        have : e 0 ≤ e i := by
          clear * - C hi
          induction i with
          | zero => exact le_rfl
          | succ i ih => exact (ih (by omega)).trans (C.order i (by omega)).le
        rwa [C.first, ← h2] at this) hs.1
      rcases side with ⟨hp, side, -⟩ | ⟨hp, side⟩
      · have := side.gap D s on s0
        simp only [upward, ite_true, one_mul] at this
        exact .inl ⟨hp, this⟩
      · have := side.gap D s on s0
        simp only [upward, Bool.false_eq_true, ite_false] at this
        exact .inr ⟨by simp [hp], by linarith⟩)
    (fun i hi r r' hr hr' up down => by
      obtain ⟨-, a, b, h1, rfl⟩ := ks hr
      obtain ⟨hi', a', b', h2, rfl⟩ := ks hr'
      have := C.agree i hi' a b a' b' h1 h2
      cases b with
      | true => rw [this rfl] at down; exact absurd (by cases b' <;> trivial) down
      | false => cases a <;> exact absurd up (by simp [Run.between, Run.endsUp]))
  obtain ⟨count, place⟩ := main
  have e1 : {i | i < n ∧ k i = some .hill ∧ peak i = true} = {i | i < n ∧ peak i = true} := by
    ext i
    refine and_congr_right fun hi => ⟨fun h => h.2, fun hp => ⟨?_, hp⟩⟩
    simp only [hk, hi, ite_true, hillOf i hi hp, Option.map_some]; rfl
  refine ⟨?_, fun gamma alpha beta hg hp hb => ?_⟩
  · rw [count, e1]; simp
  · obtain ⟨b1, h⟩ := place gamma alpha beta hg hp hb
    refine ⟨b1, ?_⟩
    rcases h with ⟨i, hi, -, hpk, hin⟩ | ⟨-, -, -, f, -⟩
    · refine ⟨i, hi, hpk, hin, ?_⟩
      obtain ⟨c, u, v, h2, h3, wide, h, more⟩ := settled i hi _ _ (hillOf i hi hpk)
      obtain ⟨-, -, -, ⟨-, -, top⟩ | ⟨no, -⟩⟩ := more rfl rfl
      · have hin' := hin
        rw [← h2, ← h3] at hin'
        obtain ⟨q, hq, hs⟩ := OffsetChart.onto (Ioo_subset_Icc_self hin')
        have p0 : 0 < 1 / (x1 - gamma) := one_div_pos.mpr (sub_pos.mpr hg)
        obtain ⟨al, be, hbest⟩ := h.best H K q hq (by rw [hs]; exact p0)
        have eg : x1 - 1 / (1 / (x1 - gamma)) = gamma := by rw [one_div_one_div]; ring
        have val := profile_is_best p0 (by rw [hs] at hbest; exact hbest)
        have le := top.high H K q hq
        rw [show c.profile rows x1 q = offsetProfile rows x1 (c.toFar q) from rfl, hs, val] at le
        rw [hs, eg] at hbest
        rw [eg] at le
        exact (hbest.2.2 _ _ hp.1 hp.2.1).trans le
      · rw [hpk] at no; exact absurd no (by simp)
    · exact f.elim

/-- **The peaks that count, with late entry (Theorem 11 with Theorem 11b (a)).** The data are failures at known ages and units still running, some of which may have entered late (`LateData`); `U` is
the unit of age that the cells are worked out in. The package has cells that cover the offsets, some of them with every shape of a peak below 1, and a last stretch of that kind (`LateCovered`). Then

* the likelihood of the Weibulls with an offset before `x1` has exactly as many peaks with a shape of 1 or more as there are cells with `peak i`;
* each of them has a shape above 1, has its offset on such a cell, and has a log-likelihood of at most `y i`, less the log of the unit for each failure. -/
theorem late_peaks_found (D : LateData rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {sign : ℕ → Option (Bool × Bool)} {peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : LateCovered (inUnitRows rows x1 U) x1 n Q e sign peak y) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2 ∧ 1 ≤ p.2.2}.encard = {i | i < n ∧ peak i = true}.encard ∧
      ∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta → 1 ≤ beta →
        1 < beta ∧ ∃ i < n, peak i = true ∧ U / (x1 - gamma) ∈ Ioo (e i) (e (i + 1)) ∧ offsetLogLik rows gamma alpha beta ≤ y i - unitPart rows U := by
  have H := D.data
  obtain ⟨count, place⟩ := late_covered_peaks (D.inUnit hU) C
  refine ⟨by rw [← count]; exact (unit_count H hU fun b => 1 ≤ b).symm, fun gamma alpha beta hg hp hb => ?_⟩
  have hv : 0 < x1 - gamma := sub_pos.mpr hg
  have hp' := (unit_peak H hU hv (alpha := alpha) (beta := beta)).mpr (by rw [sub_sub_cancel]; exact hp)
  obtain ⟨b1, i, hi, hpk, hin, high⟩ := place _ _ _ (by have := div_pos hv hU; linarith) hp' hb
  rw [sub_sub_cancel, one_div_div] at hin
  refine ⟨b1, i, hi, hpk, hin, ?_⟩
  have := unit_logLik H hU hv hp.1 hp.2.1
  rw [sub_sub_cancel] at this
  unfold unitPart
  rw [show offsetLogLik (inUnitRows rows x1 U) _ _ _ = _ from this] at high
  linarith

/-- The formula for the best Exponential in the unit `U`. -/
lemma unit_best_exponential (D : LateData rows x1) {U : ℝ} (hU : 0 < U) : bestExponential (inUnitRows rows x1 U) x1 = bestExponential rows x1 + unitPart rows U := by
  have hR := failed_pos D.legal D.failure
  have hS := watched_after_pos D.legal D.kinds D.later
  have age : ∀ t : ℝ, max (x1 + (t - x1) / U - x1) 0 = max (t - x1) 0 / U := fun t => by
    rw [add_sub_cancel_left]
    rcases le_total 0 (t - x1) with h | h
    · rw [max_eq_left h, max_eq_left (div_nonneg h hU.le)]
    · rw [max_eq_right h, max_eq_right (div_nonpos_of_nonpos_of_nonneg h hU.le), zero_div]
  have time : ∀ (l : WithBot ℝ) (t : ℝ), since (fun t => max (t - x1) 0) (entryInUnit x1 U l) (x1 + (t - x1) / U) = since (fun t => max (t - x1) 0) l t / U := fun l t => by
    unfold since
    induction l with
    | bot => simp only [entryInUnit, entryHaz, sub_zero]; exact age t
    | coe l =>
      simp only [entryInUnit, entryHaz]
      have h1 := age t
      have h2 := age l
      rw [h1, h2, sub_div]
  have e1 : ((inUnitRows rows x1 U).map OffsetRow.failed).sum = (rows.map OffsetRow.failed).sum := by
    unfold inUnitRows
    rw [List.map_map]
    refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
    obtain ⟨seen, l, r, n⟩ := row
    cases seen <;> rfl
  have e2 : ((inUnitRows rows x1 U).map (OffsetRow.watchedAfter x1)).sum = (rows.map (OffsetRow.watchedAfter x1)).sum / U := by
    unfold inUnitRows
    rw [List.map_map, div_eq_mul_inv, ← List.sum_map_mul_right]
    refine congrArg List.sum (List.map_congr_left fun row _ => ?_)
    obtain ⟨seen, l, r, n⟩ := row
    cases seen with
    | failedAt x => show n * since _ (entryInUnit x1 U l) _ = n * since _ l _ * U⁻¹; rw [time, div_eq_mul_inv, mul_assoc]
    | running x => show n * since _ (entryInUnit x1 U l) _ = n * since _ l _ * U⁻¹; rw [time, div_eq_mul_inv, mul_assoc]
    | failedBy x => exact (zero_mul _).symm
    | failedBetween a b => exact (zero_mul _).symm
  unfold bestExponential unitPart
  rw [e1, e2, div_div_eq_mul_div, mul_div_right_comm, log_mul (div_pos hR hS).ne' hU.ne']
  ring

/-- **A number that no Gumbel is above, with late entry**: from the numbers of the far end (`GumbelsBelow`); or the numbers of `ShapeSide` there, by which every unit entered late and the Gumbels are no
higher than the best Exponential. -/
inductive LateGumbels (rows : List OffsetRow) (x1 top : ℝ) : Prop
  | numbers {N : CellNumbers} (h : GumbelsBelow rows x1 top N) : LateGumbels rows x1 top
  | below (h : ShapeSide rows x1 0 0 .far false) : LateGumbels rows x1 top

/-- **The guarantee for the user, with late entry (Theorem 11a with Theorem 11b (a)).** The data are failures at known ages and units still running, some of which may have entered late (`LateData`). The
package has the cells of `LateCovered`, with a number `y i` for each peak with a shape above 1; the best Exponential, which is a formula; a number for the Gumbels, or that they are no higher than
the Exponentials (`LateGumbels`); and `top`, which is at least each of these numbers, all put in the data's own unit. Then **no Weibull with an offset before `x1` and a shape of 1 or more has a
log-likelihood above `top`**. -/
theorem late_fit_guaranteed (D : LateData rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {sign : ℕ → Option (Bool × Bool)} {peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : LateCovered (inUnitRows rows x1 U) x1 n Q e sign peak y) {top : ℝ} (peaks : ∀ i < n, peak i = true → y i ≤ top + unitPart rows U)
    (exponential : bestExponential rows x1 ≤ top) (gumbels : LateGumbels (inUnitRows rows x1 U) x1 (top + unitPart rows U)) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ top := by
  have D' := D.inUnit hU
  have exp' : bestExponential (inUnitRows rows x1 U) x1 ≤ top + unitPart rows U := by rw [unit_best_exponential D hU]; linarith
  have found := (late_covered_peaks D' C).2
  have hpeak : ∀ gamma alpha beta, gamma < x1 → 1 < beta → IsOffsetPeak (inUnitRows rows x1 U) gamma alpha beta → offsetLogLik (inUnitRows rows x1 U) gamma alpha beta ≤ top + unitPart rows U :=
    fun gamma alpha beta hg hb hp => by obtain ⟨-, i, hi, hpk, -, high⟩ := found gamma alpha beta hg hp hb.le; exact high.trans (peaks i hi hpk)
  have all : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik (inUnitRows rows x1 U) gamma alpha beta ≤ top + unitPart rows U := by
    cases gumbels with
    | numbers h =>
      exact offset_guarantee_followed D'.legal (fun row hrow => (D'.kinds row hrow).1) (fun row hrow => (D'.kinds row hrow).2) D'.first D'.exact D'.later hpeak exp'
        (h.gumbels D'.data (.inr ⟨D'.kinds, D'.failure⟩))
    | below h =>
      cases h with
      | far_below ha start hF hA h0 hT0 hT1 c0 c1 =>
        exact offset_guarantee_late D'.legal D'.kinds D'.exact D'.first D'.later (fun row hrow e => lt_irrefl _ (start row hrow e))
          (far_cell_below D'.legal D'.first D'.failure ha start hF hA h0 hT0 hT1 c0 c1 0 ⟨le_rfl, le_rfl⟩).le hpeak exp'
  exact fun gamma alpha beta hg ha hb => from_unit D.data hU (b0 := 1) (fun g a b hg ha _ hb => all g a b hg ha hb) gamma alpha beta hg ha (by linarith) hb

/-- **And the fit, with late entry**: if its log-likelihood is `top - gap` or more, no Weibull with an offset before `x1` and a shape of 1 or more is more than `gap` better. -/
theorem late_fit_within (D : LateData rows x1) {U : ℝ} (hU : 0 < U) {n : ℕ} {Q : ℝ} {e : ℕ → ℝ} {sign : ℕ → Option (Bool × Bool)} {peak : ℕ → Bool} {y : ℕ → ℝ}
    (C : LateCovered (inUnitRows rows x1 U) x1 n Q e sign peak y) {top : ℝ} (peaks : ∀ i < n, peak i = true → y i ≤ top + unitPart rows U)
    (exponential : bestExponential rows x1 ≤ top) (gumbels : LateGumbels (inUnitRows rows x1 U) x1 (top + unitPart rows U)) {fit gap : ℝ} (close : top - gap ≤ fit) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 1 ≤ beta → offsetLogLik rows gamma alpha beta ≤ fit + gap :=
  fun gamma alpha beta hg ha hb => (late_fit_guaranteed D hU C peaks exponential gumbels gamma alpha beta hg ha hb).trans (by linarith)

end

section

variable {rows : List OffsetRow} {x1 : ℝ}

/-! ## The numbers of the ages that are passed -/

namespace CellNumbers

variable {N : CellNumbers}

open Classical Passing in
/-- **`Passes` in the far chart, by numbers** (Theorems 9 and 9a): from what `far_left_changes` asks of a cell from `u > 0` to `v`. `A` is the most that `a` is on the cell, `b0` and `b1` the ends for `b`;
`V`, `Yq` and `Y1` are, for the later age of each interval whose start is passed, the least that the hazard up to it is, and the sizes of its coordinate and the slope of that. `T` are the numbers
that follow. The last part is for a cell on which the profile rises, or falls; each asks for a shape of 1 or more (`b0 / v`) where ages of a kind that needs it are passed. -/
theorem Checks.passes_far (checks : N.Checks rows x1) (H : OffsetData rows x1) (chart : N.chart = .far) (hu : 0 < N.u) (hon : ∀ d, 0 ≤ d → N.on d) {A b0 b1 : ℝ} {V Yq Y1 : ℝ → ℝ} (hb0 : 0 < b0)
    (hb : b0 ≤ b1) (tube : ∀ s a b, (s, a, b) ∈ N.w.region N.u N.v N.r → a ≤ A ∧ b ∈ Icc b0 b1)
    (later : ∀ row ∈ rows, ∀ p q, row.Pair p q → ¬N.on (p - x1) → 0 < 1 + N.u * (p - x1) → passTop A (b0 * (1 / N.v)) (1 + N.u * (p - x1)) < V q ∧
      ∀ s a b, (s, a, b) ∈ N.w.region N.u N.v N.r → V q ≤ farCum x1 s a b q ∧ |farAge s (q - x1)| ≤ Yq q ∧ |deriv (fun s => farAge s (q - x1)) s| ≤ Y1 q)
    {T : LeftNumbers} (hT : T = farLeft x1 A b0 b1 N.u N.v V Yq Y1) {al be : ℝ} (hal : al = T.al (farPass x1) N.u N.on rows) (hbe : be = T.be (farPass x1) N.u N.on rows)
    (size : (|N.w.a1| * al + |N.w.b1| * be) ^ 2 + (|N.w.a2| * al + |N.w.b2| * be) ^ 2 ≤ N.eps ^ 2) :
    ((1 ≤ b0 * (1 / N.v) ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → N.on (p - x1) ∨ 1 + N.u * (p - x1) ≤ 0) →
      N.Passes rows x1 true (al * |N.w.ta| + be * |N.w.tb| + (T.more (farPass x1) N.u N.on rows + T.fall (farPass x1) N.u N.on rows))) ∧
    ((1 ≤ b0 * (1 / N.v) ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → N.on (p - x1) ∨ 1 + N.u * (p - x1) ≤ 0) →
      N.Passes rows x1 false (al * |N.w.ta| + be * |N.w.tb| + (T.more (farPass x1) N.u N.on rows + T.rise (farPass x1) N.u N.on rows))) := by
  subst hT hal hbe
  obtain ⟨k1, k2, k3⟩ := far_left_changes (v := N.v) H hu (checks.middle.1.trans checks.middle.2) hon hb0 hb tube later checks.eps_nonneg size
  have e : N.leftOut rows x1 = fun s a b => (rows.map (OffsetRow.leftOut (farCum x1 s a b) x1 N.on)).sum := by
    unfold CellNumbers.leftOut; rw [chart]; rfl
  exact ⟨fun h => ⟨by rw [e]; exact k1, by rw [e]; exact k2 h⟩, fun h => ⟨by rw [e]; exact k1, by rw [e]; exact k3 h⟩⟩

open Classical Passing in
/-- **The same in the near chart**, on a cell from `u ≥ 0` to `v`. The shape there is `b` itself. -/
theorem Checks.passes_near (checks : N.Checks rows x1) (H : OffsetData rows x1) (chart : N.chart = .near) (hu : 0 ≤ N.u) (hon : ∀ d, 0 ≤ d → N.on d) {A b0 b1 : ℝ} {V Yq Y1 : ℝ → ℝ} (hb0 : 0 < b0)
    (hb : b0 ≤ b1) (tube : ∀ s a b, (s, a, b) ∈ N.w.region N.u N.v N.r → a ≤ A ∧ b ∈ Icc b0 b1)
    (later : ∀ row ∈ rows, ∀ p q, row.Pair p q → ¬N.on (p - x1) → 0 < p - x1 + exp (-N.u) → passTop A (b0 * 1) (p - x1 + exp (-N.u)) < V q ∧
      ∀ s a b, (s, a, b) ∈ N.w.region N.u N.v N.r → V q ≤ nearCum x1 s a b q ∧ |nearAge s (q - x1)| ≤ Yq q ∧ |deriv (fun s => nearAge s (q - x1)) s| ≤ Y1 q)
    {T : LeftNumbers} (hT : T = nearLeft x1 A b0 b1 N.u V Yq Y1) {al be : ℝ} (hal : al = T.al (nearPass x1) N.u N.on rows) (hbe : be = T.be (nearPass x1) N.u N.on rows)
    (size : (|N.w.a1| * al + |N.w.b1| * be) ^ 2 + (|N.w.a2| * al + |N.w.b2| * be) ^ 2 ≤ N.eps ^ 2) :
    ((1 ≤ b0 * 1 ∨ ∀ row ∈ rows, ∀ p : ℝ, row.l = p → N.on (p - x1) ∨ p - x1 + exp (-N.u) ≤ 0) →
      N.Passes rows x1 true (al * |N.w.ta| + be * |N.w.tb| + (T.more (nearPass x1) N.u N.on rows + T.fall (nearPass x1) N.u N.on rows))) ∧
    ((1 ≤ b0 * 1 ∨ ∀ row ∈ rows, ∀ p : ℝ, (row.seen = .running p ∨ ∃ q, row.Pair p q) → N.on (p - x1) ∨ p - x1 + exp (-N.u) ≤ 0) →
      N.Passes rows x1 false (al * |N.w.ta| + be * |N.w.tb| + (T.more (nearPass x1) N.u N.on rows + T.rise (nearPass x1) N.u N.on rows))) := by
  subst hT hal hbe
  obtain ⟨k1, k2, k3⟩ := near_left_changes H hu hon hb0 hb tube later checks.eps_nonneg size
  have e : N.leftOut rows x1 = fun s a b => (rows.map (OffsetRow.leftOut (nearCum x1 s a b) x1 N.on)).sum := by
    unfold CellNumbers.leftOut; rw [chart]; rfl
  exact ⟨fun h => ⟨by rw [e]; exact k1, by rw [e]; exact k2 h⟩, fun h => ⟨by rw [e]; exact k1, by rw [e]; exact k3 h⟩⟩

end CellNumbers

end

end Surpyval

#print axioms Surpyval.offset_peaks_found
#print axioms Surpyval.offset_fit_guaranteed
#print axioms Surpyval.SlopesChecked.high
#print axioms Surpyval.ExponentialsBelow.exponentials
#print axioms Surpyval.offset_fit_within_gap
#print axioms Surpyval.any_shape_fit_guaranteed
#print axioms Surpyval.any_shape_fit_within
#print axioms Surpyval.late_peaks_found
#print axioms Surpyval.late_fit_guaranteed
#print axioms Surpyval.late_fit_within
#print axioms Surpyval.SettledCell.run
#print axioms Surpyval.TopBelow.high
#print axioms Surpyval.LastStretch.turns
#print axioms Surpyval.OffsetChart.slope_beyond
#print axioms Surpyval.KinkNumbers.AtAgeIn.profileOn
#print axioms Surpyval.KinkNumbers.BeforeAgeIn.profileOn
#print axioms Surpyval.CellNumbers.Checks.passes_far
#print axioms Surpyval.CellNumbers.Checks.passes_near
