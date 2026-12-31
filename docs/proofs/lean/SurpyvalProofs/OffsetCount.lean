import SurpyvalProofs.OffsetCells
import SurpyvalProofs.OffsetHazards
import SurpyvalProofs.OffsetLateEntry
import SurpyvalProofs.Existence

/-!
# The peaks of a Weibull with an offset are those of its profile, counted by cells

**Theorem 8 with Theorem 11**, and the count of Theorem 11b (a), of `docs/proofs/offsets_mixtures.rst`, for a Weibull. `offsetProfile rows x1 s` is the highest
log-likelihood at the offset `x1 - 1 / s`, and at `s = 0` that of the Gumbels: `P` in the coordinate of the page's far chart. The data are one of two kinds (`OneBest`), and no window has an end:

* failures at known ages, units still running, units found failed by an age and units that failed between two, all watched from the start, with a failure at a known age or a range from `x1` or later among them;
* failures at known ages and units still running, some of which may have entered late, with a failure among them.

And at each offset before the first known failure `x1` there is a best scale and shape. For data of the first kind this is so exactly where no one age explains
every row (`offset_best_each`). Then

* the peaks of the log-likelihood in the offset, the scale and the shape at once, with offsets before `x1`, are as many as those of the profile (`offset_profile_peaks`);
* if the range is cut into cells as Theorem 11 asks, they are exactly as many as the cells on which the slope of the profile goes from above 0 to below 0 (`offset_peaks_counted`);
* with a peak where the offset passes an age as in Theorem 9b, which is at a border of two cells here, one more for each such border (`offset_peaks_counted_borders`).

That the cells of given data are of these kinds is a computation, and not shown here.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## The best point moves continuously -/

/-- Where a function of `t` and `s` is continuous, concave in `t` on an open set, and has one best `t` at each `s`, this `t` moves continuously with `s`. -/
theorem best_moves {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [ProperSpace E] {C : Set E} (hC : IsOpen C) {I : Set ℝ} (hI : IsOpen I)
    (f : E → ℝ → ℝ) (conc : ∀ s ∈ I, ConcaveOn ℝ C fun t => f t s) (cont : ∀ t ∈ C, ∀ s ∈ I, ContinuousAt (fun p : E × ℝ => f p.1 p.2) (t, s))
    (best : ℝ → E) (inside : ∀ s ∈ I, best s ∈ C) (only : ∀ s ∈ I, ∀ t ∈ C, t ≠ best s → f t s < f (best s) s) : ContinuousOn best I := by
  intro s0 hs0
  refine ContinuousAt.continuousWithinAt ?_
  rw [ContinuousAt, Metric.tendsto_nhds]
  intro d hd
  obtain ⟨d1, hd1, ball⟩ := Metric.isOpen_iff.mp hC _ (inside s0 hs0)
  set t0 := best s0 with ht0
  set r := min d (d1 / 2) with hr
  have hr0 : 0 < r := lt_min hd (by linarith)
  have sub : Metric.sphere t0 r ⊆ C := fun t ht => ball (by
    rw [Metric.mem_ball, Metric.mem_sphere.mp ht]; exact (min_le_right _ _).trans_lt (by linarith))
  have low : ∀ᶠ s in 𝓝 s0, ∀ t ∈ Metric.sphere t0 r, f t s < f t0 s := by
    refine (isCompact_sphere t0 r).eventually_forall_of_forall_eventually fun t ht => ?_
    have hne : t ≠ t0 := fun e => by rw [e, Metric.mem_sphere, dist_self] at ht; exact hr0.ne ht
    have c1 : ContinuousAt (fun z : ℝ × E => f z.2 z.1) (s0, t) :=
      ContinuousAt.comp (g := fun p : E × ℝ => f p.1 p.2) (f := fun z : ℝ × E => (z.2, z.1)) (cont t (sub ht) s0 hs0) continuous_swap.continuousAt
    have c2 : ContinuousAt (fun z : ℝ × E => f t0 z.1) (s0, t) :=
      ContinuousAt.comp (g := fun p : E × ℝ => f p.1 p.2) (f := fun z : ℝ × E => (t0, z.1)) (cont t0 (inside s0 hs0) s0 hs0)
        (continuousAt_const.prodMk continuousAt_fst)
    exact c1.eventually_lt c2 (only s0 hs0 t (sub ht) hne)
  filter_upwards [low, hI.mem_nhds hs0] with s h1 h2
  by_contra far
  have far : d ≤ dist (best s) t0 := not_lt.mp far
  set D := dist (best s) t0 with hD
  have hD0 : 0 < D := hd.trans_le far
  have hrD : r ≤ D := (min_le_left _ _).trans far
  -- the point of the sphere on the way there
  set t := (1 - r / D) • t0 + (r / D) • best s with ht
  have hq : r / D ≤ 1 := (div_le_one hD0).mpr hrD
  have on : t ∈ Metric.sphere t0 r := by
    have e : t - t0 = (r / D) • (best s - t0) := by rw [ht, smul_sub, sub_smul, one_smul]; abel
    rw [Metric.mem_sphere, dist_eq_norm, e, norm_smul, Real.norm_of_nonneg (by positivity), ← dist_eq_norm, ← hD]
    field_simp
  have k := (conc s h2).2 (inside s0 hs0) (inside s h2) (sub_nonneg.mpr hq) (by positivity : 0 ≤ r / D) (by ring)
  simp only [smul_eq_mul] at k
  have k1 := h1 t on
  have k2 : f t0 s ≤ f (best s) s := by
    by_cases e : t0 = best s
    · rw [← e]
    · exact (only s h2 t0 (inside s0 hs0) e).le
  have k3 := mul_le_mul_of_nonneg_left k2 (by positivity : 0 ≤ r / D)
  linarith

/-! ## The data -/

/-- The two kinds of data. -/
def OneBest (rows : List OffsetRow) (x1 : ℝ) : Prop :=
  ((∀ row ∈ rows, row.l = ⊥) ∧ ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b) ∨
    ((∀ row ∈ rows, row.Followed) ∧ ∃ row ∈ rows, ∃ x, row.seen = .failedAt x)

/-- `(alpha, beta)` is the best scale and shape at the offset `gamma`. -/
def IsBestAt (rows : List OffsetRow) (gamma alpha beta : ℝ) : Prop :=
  0 < alpha ∧ 0 < beta ∧ ∀ a b, 0 < a → 0 < b → offsetLogLik rows gamma a b ≤ offsetLogLik rows gamma alpha beta

/-- At the offset `x1 - 1 / s` the highest log-likelihood over the scales and the shapes; at `s = 0`, the end of the far chart, that over the Gumbels. -/
noncomputable def offsetProfile (rows : List OffsetRow) (x1 s : ℝ) : ℝ :=
  if 0 < s then sSup {y | ∃ a b, 0 < a ∧ 0 < b ∧ y = offsetLogLik rows (x1 - 1 / s) a b}
  else sSup {y | ∃ mu sigma, 0 < sigma ∧ y = lawLogLik rows (gumbel mu sigma)}

/-- One age `t` explains a row that was watched from the start, in a window without an end: the unit can have failed at `t`, or was last seen running by then. -/
def OffsetRow.OneAge (t : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .failedAt x => x = t
  | .running x => x ≤ t
  | .failedBy x => t ≤ x
  | .failedBetween a b => a ≤ t ∧ t ≤ b

section Data

variable {rows : List OffsetRow} {x1 : ℝ} (H : OffsetData rows x1)
include H

/-- The moved rows at an offset before `x1`. -/
lemma moved_rows {gamma : ℝ} (hg : gamma < x1) : ∀ row ∈ rows.map (OffsetRow.less gamma), row.Legal := fun r hr => by
  obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
  exact OffsetRow.less_legal (H.legal row hrow) (H.after hg row hrow)

lemma moved_start (hl : ∀ row ∈ rows, row.l = ⊥) (gamma : ℝ) : ∀ row ∈ rows.map (OffsetRow.less gamma), row.NoWindow := fun r hr => by
  obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
  exact ⟨by simp only [OffsetRow.less, hl row hrow], by simp only [OffsetRow.less, H.noEnd row hrow]⟩

omit H in
lemma moved_ends (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b) {gamma : ℝ} (hg : gamma < x1) :
    ∃ row ∈ rows.map (OffsetRow.less gamma), row.TwoEnds := by
  obtain ⟨row, hrow, ⟨x, e⟩ | ⟨a, b, ha, e⟩⟩ := hd
  · exact ⟨_, List.mem_map_of_mem hrow, Or.inl ⟨max (x - gamma) 0, by simp only [OffsetRow.less, e]⟩⟩
  · exact ⟨_, List.mem_map_of_mem hrow, Or.inr ⟨max (a - gamma) 0, max (b - gamma) 0, by simp only [OffsetRow.less, e], lt_max_of_lt_left (by linarith)⟩⟩

lemma moved_ages (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b) {gamma : ℝ} (hg : gamma < x1) :
    TwoAges (rows.map (OffsetRow.less gamma)) := by
  obtain ⟨row, hrow, ⟨x, e⟩ | ⟨a, b, ha, e⟩⟩ := hd
  · exact Or.inl ⟨_, List.mem_map_of_mem hrow, max (x - gamma) 0, by simp only [OffsetRow.less, e]⟩
  · have hab : a < b := by have := (H.legal row hrow).2; rw [e] at this; exact this.2.1
    refine Or.inr ⟨a - gamma, b - gamma, by linarith [hab.ne], ⟨_, List.mem_map_of_mem hrow, by linarith, ?_⟩, _, List.mem_map_of_mem hrow, by linarith, ?_⟩
    · simp only [OffsetRow.less, e]; exact Or.inl (max_eq_left (by linarith)).symm
    · simp only [OffsetRow.less, e]; exact Or.inr (max_eq_left (by linarith)).symm

/-- **Where all units were watched from the start there is a best scale and shape at each offset exactly if no one age explains every row**: all the failures at one age,
the ranges around it, and no unit seen running later. Such an age before the offset is not counted, as no unit can fail there. -/
theorem offset_best_each (hl : ∀ row ∈ rows, row.l = ⊥) (hd : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 ≤ a ∧ row.seen = .failedBetween a b)
    {gamma : ℝ} (hg : gamma < x1) : (∃ alpha beta, IsBestAt rows gamma alpha beta) ↔ ¬∃ t, gamma < t ∧ ∀ row ∈ rows, row.OneAge t := by
  have e : (∃ alpha beta, IsBestAt rows gamma alpha beta) ↔ ∃ a b, IsBest (rows.map (OffsetRow.less gamma)) a b := by
    refine exists_congr fun a => exists_congr fun b => and_congr_right fun _ => and_congr_right fun hb => ?_
    refine forall_congr' fun a' => forall_congr' fun b' => forall_congr' fun _ => forall_congr' fun hb' => ?_
    rw [offsetLogLik_less hb (H.after hg), offsetLogLik_less hb' (H.after hg)]
  rw [e, best_iff_no_windows (moved_rows H hg) (moved_start H hl gamma) (moved_ends hd hg), not_iff_not]
  have each : ∀ t, 0 < t → ∀ row ∈ rows, (row.less gamma).ExplainedBy t ↔ row.OneAge (t + gamma) := fun t ht row hrow => by
    have hr := H.noEnd row hrow
    have hl := hl row hrow
    have h1 := H.after hg row hrow
    obtain ⟨seen, l, r, n⟩ := row
    obtain rfl : l = ⊥ := hl
    obtain rfl : r = ⊤ := hr
    unfold Row.ExplainedBy OffsetRow.OneAge OffsetRow.less
    cases seen with
    | failedAt x =>
      have hx : gamma < x := WithTop.coe_lt_coe.mp h1
      simp only [max_eq_left (by linarith : 0 ≤ x - gamma), WithTop.coe_lt_top, forall_const]
      constructor
      · rintro ⟨h1, h2⟩; linarith
      · intro h; constructor <;> linarith
    | running x =>
      simp only
      constructor
      · intro h
        by_contra c
        have := h (lt_max_of_lt_left (by linarith))
        linarith [le_max_left (x - gamma) 0]
      · exact fun h _ => max_le (by linarith) ht.le
    | failedBy x =>
      have hx : gamma < x := WithTop.coe_lt_coe.mp h1
      simp only [max_eq_left (by linarith : 0 ≤ x - gamma), WithTop.coe_lt_top, forall_const]
      constructor <;> intro h <;> linarith
    | failedBetween a b =>
      have hx : gamma < b := WithTop.coe_lt_coe.mp h1
      simp only [max_eq_left (by linarith : 0 ≤ b - gamma), WithTop.coe_lt_top, forall_const]
      constructor
      · rintro ⟨h2, h3⟩
        refine ⟨?_, by linarith⟩
        by_contra c
        have := h2 (lt_max_of_lt_left (by linarith))
        linarith [le_max_left (a - gamma) 0]
      · exact fun h => ⟨fun _ => max_le (by linarith [h.1]) ht.le, by linarith [h.2]⟩
  constructor
  · rintro ⟨t, ht, h⟩
    exact ⟨t + gamma, by linarith, fun row hrow => (each t ht row hrow).mp (h _ (List.mem_map_of_mem hrow))⟩
  · rintro ⟨t, ht, h⟩
    refine ⟨t - gamma, by linarith, fun r hr => ?_⟩
    obtain ⟨row, hrow, rfl⟩ := List.mem_map.mp hr
    exact (each (t - gamma) (by linarith) row hrow).mpr (by rw [sub_add_cancel]; exact h row hrow)

/-- For both kinds of data there is a chart in which the log-likelihood is strictly concave at each offset. -/
lemma strict_chart (K : OneBest rows x1) : ∃ (A : ℝ × ℝ → ℝ) (C : ℝ → ℝ → ℝ), (∀ p : ℝ × ℝ, 0 < p.1 → 0 < A p ∧ ContinuousAt A p) ∧
    (∀ a b, 0 < a → 0 < b → A (b, C a b) = a) ∧
    ∀ gamma < x1, StrictConcaveOn ℝ {p : ℝ × ℝ | 0 < p.1} (fun p => logLik (rows.map (OffsetRow.less gamma)) (A p) p.1) := by
  rcases K with ⟨hl, hd⟩ | ⟨hf, hd⟩
  · refine ⟨fun p => exp (-p.2 / p.1), fun a b => -(b * log a), fun p hp => ⟨exp_pos _, ?_⟩, fun a b ha hb => line_of_scale ha hb, fun gamma hg => ?_⟩
    · exact (continuousAt_snd.neg.div continuousAt_fst hp.ne').rexp
    · exact strict_no_windows (moved_rows H hg) (moved_start H hl gamma) (moved_ages H hd hg)
  · refine ⟨scaleOf, fun a b => log (b * a ^ (-b)), fun p hp => ⟨scaleOf_pos hp, scaleOf_continuous p hp⟩, scaleOf_chart, fun gamma hg => ?_⟩
    have after : ∀ row ∈ rows, ∀ x, row.seen = .failedAt x → gamma < x := fun row hrow x e => by
      have := H.after hg row hrow
      unfold OffsetRow.After OffsetRow.knownBy at this; rw [e] at this
      exact WithTop.coe_lt_coe.mp this
    exact strict_followed (moved_legal H.legal hf after).1 (moved_legal H.legal hf after).2 (moved_failure hd gamma)

/-! ## The peaks -/

/-- **The peaks of the likelihood are those of its profile.** On data of one of the two kinds (`OneBest`), in windows without an end, with the first known failure at `x1` (`H`), and with a best scale and shape at each offset before it (`best`):
the peaks in the offset, the scale and the shape at once whose offsets are before `x1` are as many as the local maxima of the profile. -/
theorem offset_profile_peaks (K : OneBest rows x1) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2}.encard = {s | 0 < s ∧ IsLocalMax (offsetProfile rows x1) s}.encard := by
  obtain ⟨A, C, hA, hC, conc⟩ := strict_chart H K
  have before : ∀ s : ℝ, 0 < s → x1 - 1 / s < x1 := fun s hs => by have := one_div_pos.mpr hs; linarith
  have ex : ∀ s : ℝ, ∃ t : ℝ × ℝ, 0 < s → IsBestAt rows (x1 - 1 / s) t.1 t.2 := fun s => by
    by_cases hs : 0 < s
    · obtain ⟨a, b, h⟩ := best _ (before s hs); exact ⟨(a, b), fun _ => h⟩
    · exact ⟨(0, 0), fun h => absurd h hs⟩
  choose t ht using ex
  set D : Set (ℝ × ℝ) := {q | 0 < q.1 ∧ 0 < q.2} with hD
  have oD : IsOpen D := show IsOpen ({q : ℝ × ℝ | 0 < q.1} ∩ {q | 0 < q.2}) from
    (isOpen_lt continuous_const continuous_fst).inter (isOpen_lt continuous_const continuous_snd)
  set L : ℝ × ℝ → ℝ → ℝ := fun q s => offsetLogLik rows (x1 - 1 / s) q.1 q.2 with hL
  -- a top at a held offset is the best there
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
  have tD : ∀ s, 0 < s → t s ∈ D := fun s hs => ⟨(ht s hs).1, (ht s hs).2.1⟩
  have high : ∀ s ∈ Ioi (0:ℝ), ∀ q ∈ D, L q s ≤ L (t s) s := fun s hs q hq => (ht s hs).2.2 _ _ hq.1 hq.2
  have tmax : ∀ s, 0 < s → IsLocalMax (fun q => L q s) (t s) := fun s hs => by
    filter_upwards [oD.mem_nhds (tD s hs)] with q hq using high s hs q hq
  have only : ∀ s ∈ Ioi (0:ℝ), ∀ q ∈ D, IsLocalMax (fun q => L q s) q → q = t s := fun s hs q hq hm => by
    by_contra hne
    exact absurd (top s hs q hq hm (t s) (tD s hs) (Ne.symm hne)) (not_lt.mpr (high s hs q hq))
  -- the best moves continuously: in the chart first
  have contL : ∀ q ∈ D, ∀ s ∈ Ioi (0:ℝ), ContinuousAt (fun p : (ℝ × ℝ) × ℝ => L p.1 p.2) (q, s) := fun q hq s hs => by
    have c1 : ContinuousAt (fun p : (ℝ × ℝ) × ℝ => (x1 - 1 / p.2, p.1.1, p.1.2)) (q, s) := by
      have : ContinuousAt (fun p : (ℝ × ℝ) × ℝ => x1 - 1 / p.2) (q, s) :=
        continuousAt_const.sub (continuousAt_const.div continuousAt_snd (ne_of_gt hs))
      exact this.prodMk ((continuous_fst.comp continuous_fst).continuousAt.prodMk (continuous_snd.comp continuous_fst).continuousAt)
    exact ContinuousAt.comp (g := fun p : ℝ × ℝ × ℝ => offsetLogLik rows p.1 p.2.1 p.2.2)
      (f := fun p : (ℝ × ℝ) × ℝ => (x1 - 1 / p.2, p.1.1, p.1.2)) (offset_continuous H ⟨before s hs, hq.1, hq.2⟩) c1
  set w : ℝ → ℝ × ℝ := fun s => ((t s).2, C (t s).1 (t s).2) with hw
  have back : ∀ s, 0 < s → (A (w s), (w s).1) = t s := fun s hs => Prod.ext (hC _ _ (tD s hs).1 (tD s hs).2) rfl
  have cw : ContinuousOn w (Ioi 0) := by
    refine best_moves (C := {p : ℝ × ℝ | 0 < p.1}) (isOpen_lt continuous_const continuous_fst) isOpen_Ioi (fun p s => L (A p, p.1) s) ?_ ?_ w
      (fun s hs => (tD s hs).2) ?_
    · intro s hs
      refine (conc _ (before s hs)).concaveOn.congr fun p hp => ?_
      exact (offsetLogLik_less hp (H.after (before s hs))).symm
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
        have hs0 : 0 < s := hs
        have cc := conc _ (before s hs)
        have eq : ∀ p : ℝ × ℝ, 0 < p.1 → logLik (rows.map (OffsetRow.less (x1 - 1 / s))) (A p) p.1 = L (A p, p.1) s := fun p hp =>
          (offsetLogLik_less hp (H.after (before s hs))).symm
        have m1 : IsMaxOn (fun p => logLik (rows.map (OffsetRow.less (x1 - 1 / s))) (A p) p.1) {p : ℝ × ℝ | 0 < p.1} p := fun q hq => by
          show logLik _ (A q) q.1 ≤ logLik _ (A p) p.1
          rw [eq q hq, eq p hp, e]; exact high s hs _ ⟨(hA q hq).1, hq⟩
        have m2 : IsMaxOn (fun p => logLik (rows.map (OffsetRow.less (x1 - 1 / s))) (A p) p.1) {p : ℝ × ℝ | 0 < p.1} (w s) := fun q hq => by
          show logLik _ (A q) q.1 ≤ logLik _ (A (w s)) (w s).1
          rw [eq q hq, eq (w s) (tD s hs0).2, back s hs0]; exact high s hs _ ⟨(hA q hq).1, hq⟩
        exact hne (cc.eq_of_isMaxOn m1 m2 hp (tD s hs0).2)
      · exact top s hs (t s) (tD s hs) (tmax s hs) _ ⟨(hA p hp).1, hp⟩ e
  have ct : ContinuousOn t (Ioi 0) := by
    intro s hs
    have c1 : ContinuousAt w s := cw.continuousAt (Ioi_mem_nhds hs)
    have c2 : ContinuousAt (fun s => (A (w s), (w s).1)) s :=
      (ContinuousAt.comp (g := A) (f := w) (hA (w s) (tD s hs).2).2 c1).prodMk (continuousAt_fst.comp c1)
    refine (c2.congr ?_).continuousWithinAt
    filter_upwards [isOpen_Ioi.mem_nhds hs] with s' hs' using back s' hs'
  -- the profile
  have prof : ∀ s, 0 < s → offsetProfile rows x1 s = L (t s) s := fun s hs => by
    unfold offsetProfile
    rw [ite_eq_left hs]
    refine le_antisymm (csSup_le ⟨_, (t s).1, (t s).2, (tD s hs).1, (tD s hs).2, rfl⟩ ?_) (le_csSup ⟨L (t s) s, ?_⟩ ⟨(t s).1, (t s).2, (tD s hs).1, (tD s hs).2, rfl⟩)
    · rintro y ⟨a, b, ha, hb, rfl⟩; exact high s hs (a, b) ⟨ha, hb⟩
    · rintro y ⟨a, b, ha, hb, rfl⟩; exact high s hs (a, b) ⟨ha, hb⟩
  have count := (peaks_of_profile (I := Ioi (0:ℝ)) oD isOpen_Ioi L t (fun s hs => tD s hs) high only ct).2
  have e1 : {s | s ∈ Ioi (0:ℝ) ∧ IsLocalMax (fun s => L (t s) s) s} = {s | 0 < s ∧ IsLocalMax (offsetProfile rows x1) s} := by
    ext s
    refine and_congr_right fun hs => ?_
    have ev : offsetProfile rows x1 =ᶠ[𝓝 s] fun s => L (t s) s := by filter_upwards [isOpen_Ioi.mem_nhds hs] with s' hs' using prof s' hs'
    exact ⟨fun h => h.congr ev.symm, fun h => h.congr ev⟩
  rw [e1] at count
  rw [← count]
  -- from the offset to `s` and back
  set F : (ℝ × ℝ) × ℝ → ℝ × ℝ × ℝ := fun p => (x1 - 1 / p.2, p.1.1, p.1.2) with hF
  set G : ℝ × ℝ × ℝ → (ℝ × ℝ) × ℝ := fun p => ((p.2.1, p.2.2), 1 / (x1 - p.1)) with hG
  have FG : ∀ p : ℝ × ℝ × ℝ, p.1 < x1 → F (G p) = p := fun p hp => by
    have : x1 - p.1 ≠ 0 := (sub_pos.mpr hp).ne'
    simp only [hF, hG, one_div_one_div, sub_sub_cancel]
  have cF : ∀ p : (ℝ × ℝ) × ℝ, 0 < p.2 → ContinuousAt F p := fun p hp =>
    (continuousAt_const.sub (continuousAt_const.div continuousAt_snd hp.ne')).prodMk
      ((continuous_fst.comp continuous_fst).continuousAt.prodMk (continuous_snd.comp continuous_fst).continuousAt)
  have cG : ∀ p : ℝ × ℝ × ℝ, p.1 < x1 → ContinuousAt G p := fun p hp =>
    ((continuous_fst.comp continuous_snd).continuousAt.prodMk (continuous_snd.comp continuous_snd).continuousAt).prodMk
      (continuousAt_const.div (continuousAt_const.sub continuousAt_fst) (sub_pos.mpr hp).ne')
  have im : {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2} =
      F '' {p : (ℝ × ℝ) × ℝ | p.1 ∈ D ∧ p.2 ∈ Ioi (0:ℝ) ∧ IsLocalMax (fun p : (ℝ × ℝ) × ℝ => L p.1 p.2) p} := by
    ext p
    constructor
    · rintro ⟨h1, ha, hb, hm⟩
      have hs : 0 < (G p).2 := one_div_pos.mpr (sub_pos.mpr h1)
      refine ⟨G p, ⟨⟨ha, hb⟩, hs, ?_⟩, FG p h1⟩
      have c := cF (G p) hs
      rw [ContinuousAt, FG p h1] at c
      have m := c.eventually hm
      refine m.mono fun q hq => ?_
      have e0 : L (G p).1 (G p).2 = offsetLogLik rows p.1 p.2.1 p.2.2 := by
        show offsetLogLik rows (F (G p)).1 (F (G p)).2.1 (F (G p)).2.2 = _
        rw [FG p h1]
      show L q.1 q.2 ≤ L (G p).1 (G p).2
      rw [e0]; exact hq
    · rintro ⟨q, ⟨h1, h2, hm⟩, rfl⟩
      have h2 : 0 < q.2 := h2
      have hq : (F q).1 < x1 := before _ h2
      have gf : G (F q) = q := by simp only [hF, hG, sub_sub_cancel, one_div_one_div]
      refine ⟨hq, h1.1, h1.2, ?_⟩
      have c := cG (F q) hq
      rw [ContinuousAt, gf] at c
      filter_upwards [c.eventually hm, (continuous_fst.tendsto (F q)).eventually (Iio_mem_nhds hq)] with p h3 h4
      have e0 : L (G p).1 (G p).2 = offsetLogLik rows p.1 p.2.1 p.2.2 := by
        show offsetLogLik rows (F (G p)).1 (F (G p)).2.1 (F (G p)).2.2 = _
        rw [FG p h4]
      rw [← e0]; exact h3
  have inj : InjOn F {p : (ℝ × ℝ) × ℝ | p.1 ∈ D ∧ p.2 ∈ Ioi (0:ℝ) ∧ IsLocalMax (fun p : (ℝ × ℝ) × ℝ => L p.1 p.2) p} := fun p _ q _ e => by
    have gf : ∀ q, G (F q) = q := fun q => by simp only [hF, hG, sub_sub_cancel, one_div_one_div]
    rw [← gf p, ← gf q, e]
  rw [im, inj.encard_image]

/-- **Theorem 8 with Theorem 11, for a Weibull.** The data are those of `offset_profile_peaks`. The offsets before `x1` are `x1 - 1 / s` for `s` above 0, and this range is cut into cells from `e i` to `e (i + 1)`, `i < n`, with `e 0 = 0`, and a last stretch from `e n` on.
On each cell the slope of the profile has one sign, or its second derivative has one and the slope a sign at both ends, each in a chart of the cell's own (`Cell`). Where two cells meet the signs agree. On the last stretch the profile rises
all the way or falls all the way, as Theorems 10, 10a and 10b show it, and the sign agrees with the last cell. Then the log-likelihood has exactly as many peaks
with offsets before `x1` as there are cells on which the slope of the profile goes from above 0 to below 0. -/
theorem offset_peaks_counted (K : OneBest rows x1) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
    (e : ℕ → ℝ) (e0 : e 0 = 0) {n : ℕ} (order : ∀ i < n, e i < e (i + 1)) (cell : ∀ i, i < n → Cell (offsetProfile rows x1) (e i) (e (i + 1)))
    (agree : ∀ i, ∀ (h : i < n) (h' : i + 1 < n), (0 < (cell i h).slope (cell i h).b ↔ 0 < (cell (i + 1) h').slope (cell (i + 1) h').a)) (up : Prop)
    (last : (up ∧ StrictMonoOn (offsetProfile rows x1) (Ici (e n))) ∨ (¬up ∧ StrictAntiOn (offsetProfile rows x1) (Ici (e n))))
    (agreeLast : ∀ i, ∀ h : i < n, i + 1 = n → (0 < (cell i h).slope (cell i h).b ↔ up)) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2}.encard = {i | ∃ h : i < n, (cell i h).GoesOver}.encard := by
  rw [offset_profile_peaks H K best, ← profile_counted e order cell agree up last agreeLast, e0]

/-- **The count where a peak can be at a border.** On the same data, with cells on each of which it is only known that the profile rises, falls, rises and then falls, or falls and then rises (`k i`). Then the log-likelihood has as many peaks with offsets before `x1` as there are
cells on which the profile rises and then falls, and borders before which it rises and after which it falls. The second kind is that of Theorem 9b: the offset passes an age there. -/
theorem offset_peaks_counted_borders (K : OneBest rows x1) (best : ∀ gamma < x1, ∃ alpha beta, IsBestAt rows gamma alpha beta)
    (e : ℕ → ℝ) (e0 : e 0 = 0) (k : ℕ → Run) {n : ℕ} (order : ∀ i < n, e i < e (i + 1)) (cells : ∀ i < n, (k i).Holds (offsetProfile rows x1) (e i) (e (i + 1)))
    (last : (k n = .rises ∧ StrictMonoOn (offsetProfile rows x1) (Ici (e n))) ∨ (k n = .falls ∧ StrictAntiOn (offsetProfile rows x1) (Ici (e n)))) :
    {p : ℝ × ℝ × ℝ | p.1 < x1 ∧ IsOffsetPeak rows p.1 p.2.1 p.2.2}.encard =
      {i | i < n ∧ k i = .hill}.encard + {i | i < n ∧ (k i).endsUp ∧ ¬(k (i + 1)).startsUp}.encard := by
  rw [offset_profile_peaks H K best, ← runs_counted e k order cells last, e0]

end Data

end Surpyval

#print axioms Surpyval.offset_best_each
#print axioms Surpyval.offset_profile_peaks
#print axioms Surpyval.offset_peaks_counted
#print axioms Surpyval.offset_peaks_counted_borders
