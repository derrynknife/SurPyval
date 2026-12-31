import Mathlib

/-!
# The peaks counted by the cells of a cover

The count of **Theorem 8 with Theorem 11**, and of Theorem 11b (a) and the peaks of Theorem 9b, of `docs/proofs/offsets_mixtures.rst`, for any function: no
law and no data are in this file. `OffsetCount.lean` puts the Weibull with an offset in.

A likelihood `L t s` has a best `t` at each `s`, and `P s` is its value there, the *profile*. The range of `s` is cut into cells. On each the slope of `P` has one
sign, or the second derivative has one and the slope a sign at both ends. On the last stretch, which has no end, `P` rises or falls all the way. Then the peaks of `L` are known:

* one on each cell of the second kind on which the slope goes from above 0 to below, and one at each border at which the slope is above 0 before and below 0 after;
* so if the signs agree wherever two cells meet, there are exactly as many peaks as there are such cells.

`runs_counted` is the count for `P`, of cells on each of which `P` rises, falls, rises and then falls, or falls and then rises. `Cell.run_holds` says that a cell of the page is of one of these four, by the
signs of its slopes, and `cell_holds_one` which cells hold a peak of `P`. `peaks_of_profile` says that the peaks of `L` are those of `P`.
-/

open Real Set Filter Topology

namespace Surpyval

/-! ## Cells on which a function rises, falls, or turns once -/

/-- What a function can do on a cell. -/
inductive Run
  | rises
  | falls
  /-- rises, then falls: one peak -/
  | hill
  /-- falls, then rises -/
  | valley
  deriving DecidableEq

/-- The function does so on the cell from `u` to `v`. -/
def Run.Holds (P : ℝ → ℝ) (u v : ℝ) : Run → Prop
  | .rises => StrictMonoOn P (Icc u v)
  | .falls => StrictAntiOn P (Icc u v)
  | .hill => ∃ m ∈ Ioo u v, StrictMonoOn P (Icc u m) ∧ StrictAntiOn P (Icc m v)
  | .valley => ∃ m ∈ Ioo u v, StrictAntiOn P (Icc u m) ∧ StrictMonoOn P (Icc m v)

/-- It rises where the cell starts. -/
def Run.startsUp : Run → Prop
  | .rises | .hill => True
  | .falls | .valley => False

/-- It rises where the cell ends. -/
def Run.endsUp : Run → Prop
  | .rises | .valley => True
  | .falls | .hill => False

section Runs

variable {P : ℝ → ℝ} {u v s : ℝ}

lemma no_max_of_rise (h : StrictMonoOn P (Icc u v)) (hs : s ∈ Ico u v) : ¬IsLocalMax P s := fun hm => by
  obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((hm.and (Iio_mem_nhds hs.2)).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin (s := Ioi s))).exists
  have h2 : x < v := h2
  have h3 : s < x := h3
  exact absurd h1 (not_le.mpr (h ⟨hs.1, hs.2.le⟩ ⟨hs.1.trans h3.le, h2.le⟩ h3))

lemma no_max_of_fall (h : StrictAntiOn P (Icc u v)) (hs : s ∈ Ioc u v) : ¬IsLocalMax P s := fun hm => by
  obtain ⟨x, ⟨h1, h2⟩, h3⟩ := ((hm.and (Ioi_mem_nhds hs.1)).filter_mono nhdsWithin_le_nhds |>.and
    (self_mem_nhdsWithin (s := Iio s))).exists
  have h2 : u < x := h2
  have h3 : x < s := h3
  exact absurd h1 (not_le.mpr (h ⟨h2.le, h3.le.trans hs.2⟩ ⟨hs.1.le, hs.2⟩ h3))

lemma max_of_turn (h1 : StrictMonoOn P (Icc u s)) (h2 : StrictAntiOn P (Icc s v)) (hu : u < s) (hv : s < v) : IsLocalMax P s := by
  filter_upwards [Ioo_mem_nhds hu hv] with x hx
  rcases le_total x s with h | h
  · exact h1.monotoneOn ⟨hx.1.le, h⟩ ⟨hu.le, le_rfl⟩ h
  · exact h2.antitoneOn ⟨le_rfl, hv.le⟩ ⟨h, hx.2.le⟩ h

/-- Inside a cell there is a peak exactly if it rises and then falls, and one only. -/
lemma Run.inside {k : Run} (h : k.Holds P u v) :
    (k = .hill → ∃ m ∈ Ioo u v, IsLocalMax P m ∧ ∀ s ∈ Ioo u v, IsLocalMax P s → s = m) ∧ (k ≠ .hill → ∀ s ∈ Ioo u v, ¬IsLocalMax P s) := by
  cases k with
  | rises => exact ⟨fun e => (nomatch e), fun _ s hs => no_max_of_rise h ⟨hs.1.le, hs.2⟩⟩
  | falls => exact ⟨fun e => (nomatch e), fun _ s hs => no_max_of_fall h ⟨hs.1, hs.2.le⟩⟩
  | hill =>
    obtain ⟨m, hm, h1, h2⟩ := h
    refine ⟨fun _ => ⟨m, hm, max_of_turn h1 h2 hm.1 hm.2, fun s hs hx => ?_⟩, fun e => absurd rfl e⟩
    rcases lt_trichotomy s m with c | c | c
    · exact absurd hx (no_max_of_rise h1 ⟨hs.1.le, c⟩)
    · exact c
    · exact absurd hx (no_max_of_fall h2 ⟨c, hs.2.le⟩)
  | valley =>
    obtain ⟨m, hm, h1, h2⟩ := h
    refine ⟨fun e => (nomatch e), fun _ s hs => ?_⟩
    rcases le_or_gt s m with c | c
    · exact no_max_of_fall h1 ⟨hs.1, c⟩
    · exact no_max_of_rise h2 ⟨c.le, hs.2⟩

lemma Run.start {k : Run} (h : k.Holds P u v) (huv : u < v) :
    (k.startsUp → ∃ w, u < w ∧ StrictMonoOn P (Icc u w)) ∧ (¬k.startsUp → ∃ w, u < w ∧ StrictAntiOn P (Icc u w)) := by
  cases k with
  | rises => exact ⟨fun _ => ⟨v, huv, h⟩, fun e => absurd trivial e⟩
  | falls => exact ⟨fun e => e.elim, fun _ => ⟨v, huv, h⟩⟩
  | hill => obtain ⟨m, hm, h1, -⟩ := h; exact ⟨fun _ => ⟨m, hm.1, h1⟩, fun e => absurd trivial e⟩
  | valley => obtain ⟨m, hm, h1, -⟩ := h; exact ⟨fun e => e.elim, fun _ => ⟨m, hm.1, h1⟩⟩

lemma Run.stop {k : Run} (h : k.Holds P u v) (huv : u < v) :
    (k.endsUp → ∃ w, w < v ∧ StrictMonoOn P (Icc w v)) ∧ (¬k.endsUp → ∃ w, w < v ∧ StrictAntiOn P (Icc w v)) := by
  cases k with
  | rises => exact ⟨fun _ => ⟨u, huv, h⟩, fun e => absurd trivial e⟩
  | falls => exact ⟨fun e => e.elim, fun _ => ⟨u, huv, h⟩⟩
  | hill => obtain ⟨m, hm, -, h2⟩ := h; exact ⟨fun e => e.elim, fun _ => ⟨m, hm.2, h2⟩⟩
  | valley => obtain ⟨m, hm, -, h2⟩ := h; exact ⟨fun _ => ⟨m, hm.2, h2⟩, fun e => absurd trivial e⟩

/-- Where two cells meet there is a peak exactly if the first ends going up and the second starts going down. -/
lemma Run.border {k k' : Run} {w : ℝ} (h : k.Holds P u v) (h' : k'.Holds P v w) (huv : u < v) (hvw : v < w) :
    IsLocalMax P v ↔ k.endsUp ∧ ¬k'.startsUp := by
  constructor
  · intro hm
    constructor
    · by_contra c
      obtain ⟨x, hx, hf⟩ := (Run.stop h huv).2 c
      exact no_max_of_fall hf ⟨hx, le_rfl⟩ hm
    · intro c
      obtain ⟨x, hx, hf⟩ := (Run.start h' hvw).1 c
      exact no_max_of_rise hf ⟨le_rfl, hx⟩ hm
  · rintro ⟨h1, h2⟩
    obtain ⟨x, hx, hf⟩ := (Run.stop h huv).1 h1
    obtain ⟨y, hy, hg⟩ := (Run.start h' hvw).2 h2
    exact max_of_turn hf hg hx hy

end Runs

/-- **The count for one function of one number.** The range from `e 0` on is cut into the cells from `e i` to `e (i + 1)`, `i < n`, and the last stretch from `e n` on. On
cell `i` the function does what `k i` says; on the last stretch it rises all the way or falls all the way (`k n`). Then its local maxima after `e 0` are exactly as many as
the cells on which it rises and then falls, and the borders before which it rises and after which it falls. -/
theorem runs_counted {P : ℝ → ℝ} (e : ℕ → ℝ) (k : ℕ → Run) {n : ℕ} (order : ∀ i < n, e i < e (i + 1))
    (cells : ∀ i < n, (k i).Holds P (e i) (e (i + 1)))
    (last : (k n = .rises ∧ StrictMonoOn P (Ici (e n))) ∨ (k n = .falls ∧ StrictAntiOn P (Ici (e n)))) :
    {s | e 0 < s ∧ IsLocalMax P s}.encard =
      {i | i < n ∧ k i = .hill}.encard + {i | i < n ∧ (k i).endsUp ∧ ¬(k (i + 1)).startsUp}.encard := by
  classical
  have up : ∀ i j, i ≤ j → j ≤ n → e i ≤ e j := fun i j hij => by
    induction j, hij using Nat.le_induction with
    | base => exact fun _ => le_rfl
    | succ j _ ih => exact fun hj => (ih (by omega)).trans (order j (by omega)).le
  -- the last stretch as a cell, up to any point
  have tail : ∀ s, e n < s → (k n).Holds P (e n) s ∧ k n ≠ .hill := fun s hs => by
    rcases last with ⟨h1, h2⟩ | ⟨h1, h2⟩ <;> rw [h1]
    · exact ⟨h2.mono Icc_subset_Ici_self, by decide⟩
    · exact ⟨h2.mono Icc_subset_Ici_self, by decide⟩
  have next : ∀ i < n, ∃ w, e (i + 1) < w ∧ (k (i + 1)).Holds P (e (i + 1)) w := fun i hi => by
    rcases Nat.lt_or_ge (i + 1) n with c | c
    · exact ⟨_, order _ c, cells _ c⟩
    · obtain rfl : i + 1 = n := by omega
      exact ⟨e (i + 1) + 1, by linarith, (tail _ (by linarith)).1⟩
  have border : ∀ i < n, IsLocalMax P (e (i + 1)) ↔ (k i).endsUp ∧ ¬(k (i + 1)).startsUp := fun i hi => by
    obtain ⟨w, hw, hh⟩ := next i hi
    exact Run.border (cells i hi) hh (order i hi) hw
  have ex : ∀ i, ∃ m, i ∈ {i | i < n ∧ k i = .hill} →
      m ∈ Ioo (e i) (e (i + 1)) ∧ IsLocalMax P m ∧ ∀ s ∈ Ioo (e i) (e (i + 1)), IsLocalMax P s → s = m := fun i => by
    by_cases hi : i ∈ {i | i < n ∧ k i = .hill}
    · obtain ⟨m, h1, h2, h3⟩ := (Run.inside (cells i hi.1)).1 hi.2
      exact ⟨m, fun _ => ⟨h1, h2, h3⟩⟩
    · exact ⟨0, fun h => absurd h hi⟩
  choose m hm using ex
  set A := {i | i < n ∧ k i = .hill} with hA
  set B := {i | i < n ∧ (k i).endsUp ∧ ¬(k (i + 1)).startsUp} with hB
  have all : {s | e 0 < s ∧ IsLocalMax P s} = m '' A ∪ (fun i => e (i + 1)) '' B := by
    ext s
    constructor
    · rintro ⟨h0, hs⟩
      have hn : s ≤ e n := by
        by_contra c
        have c := not_le.mp c
        obtain ⟨t1, t2⟩ := tail (s + 1) (by linarith)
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
      rcases h2.lt_or_eq with h2 | rfl
      · left
        have hk : k i = .hill := by by_contra c; exact (Run.inside (cells i hi)).2 c s ⟨h1, h2⟩ hs
        exact ⟨i, ⟨hi, hk⟩, ((hm i ⟨hi, hk⟩).2.2 s ⟨h1, h2⟩ hs).symm⟩
      · right
        exact ⟨i, ⟨hi, (border i hi).mp hs⟩, rfl⟩
    · rintro (⟨i, hi, rfl⟩ | ⟨i, hi, rfl⟩)
      · exact ⟨(up 0 i (by omega) hi.1.le).trans_lt (hm i hi).1.1, (hm i hi).2.1⟩
      · exact ⟨(up 0 i (by omega) hi.1.le).trans_lt (order i hi.1), (border i hi.1).mpr hi.2⟩
  have injA : InjOn m A := by
    have apart : ∀ i j, i < j → i ∈ A → j ∈ A → m i ≠ m j := fun i j hij hi hj e' => by
      have h1 := (hm i hi).1.2
      have h2 := (hm j hj).1.1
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
    have h1 := (hm i hi).1
    rcases Nat.lt_or_ge j i with c | c
    · have := up (j + 1) i c hi.1.le; linarith [h1.1]
    · have h2 := up (i + 1) (j + 1) (by omega) hj.1; linarith [h1.2]
  rw [all, Set.encard_union_eq dis, injA.encard_image, injB.encard_image]

/-! ## The cells of the page -/

/-- **A cell of Theorem 11**, from `u` to `v`: a chart over it, that is another coordinate `r` in `[a, b]` for the numbers of the cell, which rises with them; the slope of the function in `r`, at the ends from inside the cell; and
a sign of the slope all over, or a sign of the second derivative all over and signs of the slope at both ends. -/
structure Cell (P : ℝ → ℝ) (u v : ℝ) where
  chart : ℝ → ℝ
  a : ℝ
  b : ℝ
  slope : ℝ → ℝ
  wide : a < b
  first : chart a = u
  final : chart b = v
  mono : StrictMonoOn chart (Icc a b)
  cont : ContinuousOn chart (Icc a b)
  isSlope : ∀ r ∈ Icc a b, HasDerivWithinAt (fun r => P (chart r)) (slope r) (Icc a b) r
  kind : ((∀ r ∈ Icc a b, 0 < slope r) ∨ ∀ r ∈ Icc a b, slope r < 0) ∨
    ∃ bend : ℝ → ℝ, (∀ r ∈ Icc a b, HasDerivWithinAt slope (bend r) (Icc a b) r) ∧
      ((∀ r ∈ Icc a b, 0 < bend r) ∨ ∀ r ∈ Icc a b, bend r < 0) ∧ slope a ≠ 0 ∧ slope b ≠ 0

section OneCell

variable {P : ℝ → ℝ} {u v : ℝ}

/-- The slope goes from above 0 to below 0. -/
def Cell.GoesOver (c : Cell P u v) : Prop := 0 < c.slope c.a ∧ c.slope c.b < 0

open Classical in
/-- What the function does on the cell, by the signs of its slope at the two ends. -/
noncomputable def Cell.run (c : Cell P u v) : Run :=
  if 0 < c.slope c.a then (if 0 < c.slope c.b then .rises else .hill) else if 0 < c.slope c.b then .valley else .falls

lemma rises_of_slope {f g : ℝ → ℝ} {a b : ℝ} (cont : ContinuousOn f (Icc a b)) (h : ∀ r ∈ Ioo a b, HasDerivAt f (g r) r) (pos : ∀ r ∈ Ioo a b, 0 < g r) :
    StrictMonoOn f (Icc a b) :=
  strictMonoOn_of_deriv_pos (convex_Icc a b) cont fun r hr => by
    rw [interior_Icc] at hr; rw [(h r hr).deriv]; exact pos r hr

lemma falls_of_slope {f g : ℝ → ℝ} {a b : ℝ} (cont : ContinuousOn f (Icc a b)) (h : ∀ r ∈ Ioo a b, HasDerivAt f (g r) r) (neg : ∀ r ∈ Ioo a b, g r < 0) :
    StrictAntiOn f (Icc a b) :=
  strictAntiOn_of_deriv_neg (convex_Icc a b) cont fun r hr => by
    rw [interior_Icc] at hr; rw [(h r hr).deriv]; exact neg r hr

/-- What holds in the chart holds of the numbers themselves. -/
lemma Cell.back (c : Cell P u v) {p q : ℝ} (hp : p ∈ Icc c.a c.b) (hq : q ∈ Icc c.a c.b) (hpq : p ≤ q) :
    (StrictMonoOn (fun r => P (c.chart r)) (Icc p q) → StrictMonoOn P (Icc (c.chart p) (c.chart q))) ∧
      (StrictAntiOn (fun r => P (c.chart r)) (Icc p q) → StrictAntiOn P (Icc (c.chart p) (c.chart q))) := by
  have sub : Icc p q ⊆ Icc c.a c.b := Icc_subset_Icc hp.1 hq.2
  have onto : ∀ x ∈ Icc (c.chart p) (c.chart q), ∃ r ∈ Icc p q, c.chart r = x := fun x hx =>
    intermediate_value_Icc hpq (c.cont.mono sub) hx
  constructor <;> intro h x hx y hy hxy <;> obtain ⟨r, hr, rfl⟩ := onto x hx <;> obtain ⟨t, ht, rfl⟩ := onto y hy <;>
    exact h hr ht ((c.mono.lt_iff_lt (sub hr) (sub ht)).mp hxy)

/-- **A cell of the page is one of the four.** -/
theorem Cell.run_holds (c : Cell P u v) : c.run.Holds P u v := by
  have ma : c.a ∈ Icc c.a c.b := ⟨le_rfl, c.wide.le⟩
  have mb : c.b ∈ Icc c.a c.b := ⟨c.wide.le, le_rfl⟩
  have cont : ContinuousOn (fun r => P (c.chart r)) (Icc c.a c.b) := fun r hr => (c.isSlope r hr).continuousWithinAt
  have der : ∀ r ∈ Ioo c.a c.b, HasDerivAt (fun r => P (c.chart r)) (c.slope r) r := fun r hr =>
    (c.isSlope r ⟨hr.1.le, hr.2.le⟩).hasDerivAt (Icc_mem_nhds hr.1 hr.2)
  have rise : (∀ r ∈ Ioo c.a c.b, 0 < c.slope r) → StrictMonoOn P (Icc u v) := fun pos => by
    have := (c.back ma mb c.wide.le).1 (rises_of_slope cont der pos)
    rwa [c.first, c.final] at this
  have fall : (∀ r ∈ Ioo c.a c.b, c.slope r < 0) → StrictAntiOn P (Icc u v) := fun neg => by
    have := (c.back ma mb c.wide.le).2 (falls_of_slope cont der neg)
    rwa [c.first, c.final] at this
  -- a turn at `m`, where the slope is 0
  have part : ∀ m ∈ Ioo c.a c.b, ∀ p q, c.a ≤ p → q ≤ c.b → p ≤ q →
      ((∀ r ∈ Ioo p q, 0 < c.slope r) → StrictMonoOn P (Icc (c.chart p) (c.chart q))) ∧
        ((∀ r ∈ Ioo p q, c.slope r < 0) → StrictAntiOn P (Icc (c.chart p) (c.chart q))) := fun m _ p q hp hq hpq => by
    have cn := cont.mono (Icc_subset_Icc hp hq)
    have dn : ∀ r ∈ Ioo p q, HasDerivAt (fun r => P (c.chart r)) (c.slope r) r := fun r hr => der r ⟨hp.trans_lt hr.1, hr.2.trans_le hq⟩
    have back := c.back (p := p) (q := q) ⟨hp, hpq.trans hq⟩ ⟨hp.trans hpq, hq⟩ hpq
    exact ⟨fun h => back.1 (rises_of_slope cn dn h), fun h => back.2 (falls_of_slope cn dn h)⟩
  have inner : ∀ m ∈ Ioo c.a c.b, c.chart m ∈ Ioo u v := fun m hm => by
    have mm : m ∈ Icc c.a c.b := ⟨hm.1.le, hm.2.le⟩
    exact ⟨c.first.symm.trans_lt (c.mono ma mm hm.1), (c.mono mm mb hm.2).trans_eq c.final⟩
  unfold Cell.run
  rcases c.kind with (pos | neg) | ⟨bend, hbend, sign, na, nb⟩
  · rw [ite_eq_left (pos _ ma), ite_eq_left (pos _ mb)]
    exact rise fun r hr => pos r ⟨hr.1.le, hr.2.le⟩
  · rw [ite_eq_right (neg _ ma).not_gt, ite_eq_right (neg _ mb).not_gt]
    exact fall fun r hr => neg r ⟨hr.1.le, hr.2.le⟩
  · have contS : ContinuousOn c.slope (Icc c.a c.b) := fun r hr => (hbend r hr).continuousWithinAt
    have derS : ∀ r ∈ Ioo c.a c.b, HasDerivAt c.slope (bend r) r := fun r hr =>
      (hbend r ⟨hr.1.le, hr.2.le⟩).hasDerivAt (Icc_mem_nhds hr.1 hr.2)
    rcases sign with pos | neg
    · -- the slope rises
      have mono := rises_of_slope contS derS fun r hr => pos r ⟨hr.1.le, hr.2.le⟩
      by_cases h1 : 0 < c.slope c.a
      · have h2 := h1.trans (mono ma mb c.wide)
        rw [ite_eq_left h1, ite_eq_left h2]
        exact rise fun r hr => h1.trans (mono ma ⟨hr.1.le, hr.2.le⟩ hr.1)
      · have h1' : c.slope c.a < 0 := lt_of_le_of_ne (not_lt.mp h1) na
        by_cases h2 : 0 < c.slope c.b
        · rw [ite_eq_right h1, ite_eq_left h2]
          obtain ⟨m, hm, e0⟩ := intermediate_value_Ioo c.wide.le contS ⟨h1', h2⟩
          refine ⟨c.chart m, inner m hm, ?_, ?_⟩
          · have := (part m hm c.a m le_rfl hm.2.le hm.1.le).2 fun r hr => by
              rw [← e0]; exact mono ⟨hr.1.le, (hr.2.trans hm.2).le⟩ ⟨hm.1.le, hm.2.le⟩ hr.2
            rwa [c.first] at this
          · have := (part m hm m c.b hm.1.le le_rfl hm.2.le).1 fun r hr => by
              rw [← e0]; exact mono ⟨hm.1.le, hm.2.le⟩ ⟨(hm.1.trans hr.1).le, hr.2.le⟩ hr.1
            rwa [c.final] at this
        · rw [ite_eq_right h1, ite_eq_right h2]
          have h2' : c.slope c.b < 0 := lt_of_le_of_ne (not_lt.mp h2) nb
          exact fall fun r hr => (mono ⟨hr.1.le, hr.2.le⟩ mb hr.2).trans h2'
    · -- the slope falls
      have anti := falls_of_slope contS derS fun r hr => neg r ⟨hr.1.le, hr.2.le⟩
      by_cases h1 : 0 < c.slope c.a
      · by_cases h2 : 0 < c.slope c.b
        · rw [ite_eq_left h1, ite_eq_left h2]
          exact rise fun r hr => h2.trans (anti ⟨hr.1.le, hr.2.le⟩ mb hr.2)
        · have h2' : c.slope c.b < 0 := lt_of_le_of_ne (not_lt.mp h2) nb
          rw [ite_eq_left h1, ite_eq_right h2]
          obtain ⟨m, hm, e0⟩ := intermediate_value_Ioo' c.wide.le contS ⟨h2', h1⟩
          refine ⟨c.chart m, inner m hm, ?_, ?_⟩
          · have := (part m hm c.a m le_rfl hm.2.le hm.1.le).1 fun r hr => by
              rw [← e0]; exact anti ⟨hr.1.le, (hr.2.trans hm.2).le⟩ ⟨hm.1.le, hm.2.le⟩ hr.2
            rwa [c.first] at this
          · have := (part m hm m c.b hm.1.le le_rfl hm.2.le).2 fun r hr => by
              rw [← e0]; exact anti ⟨hm.1.le, hm.2.le⟩ ⟨(hm.1.trans hr.1).le, hr.2.le⟩ hr.1
            rwa [c.final] at this
      · have h1' : c.slope c.a < 0 := lt_of_le_of_ne (not_lt.mp h1) na
        have h2' := (anti ma mb c.wide).trans h1'
        rw [ite_eq_right h1, ite_eq_right h2'.not_gt]
        exact fall fun r hr => (anti ma ⟨hr.1.le, hr.2.le⟩ hr.1).trans h1'

lemma Cell.ends (c : Cell P u v) : (c.run = .hill ↔ c.GoesOver) ∧ (c.run.startsUp ↔ 0 < c.slope c.a) ∧ (c.run.endsUp ↔ 0 < c.slope c.b) := by
  have nb : c.slope c.b ≠ 0 := by
    have mb : c.b ∈ Icc c.a c.b := ⟨c.wide.le, le_rfl⟩
    rcases c.kind with (pos | neg) | ⟨bend, -, -, -, nb⟩
    · exact (pos _ mb).ne'
    · exact (neg _ mb).ne
    · exact nb
  unfold Cell.run Cell.GoesOver
  by_cases h1 : 0 < c.slope c.a <;> by_cases h2 : 0 < c.slope c.b
  · simp [h1, h2, Run.startsUp, Run.endsUp, h2.le]
  · simp [h1, h2, Run.startsUp, Run.endsUp, lt_of_le_of_ne (not_lt.mp h2) nb]
  · simp [h1, h2, Run.startsUp, Run.endsUp]
  · simp [h1, h2, Run.startsUp, Run.endsUp]

end OneCell

/-- **Theorem 11 for the profile.** The range from `e 0` on is cut into the cells of the page from `e i` to `e (i + 1)`, `i < n`, and a last stretch from `e n` on, on which `P` rises all the way (`up`) or falls all the way.
Where two cells meet the slopes from both sides have the same sign, and so has the last stretch with the last cell. Then `P` has exactly as many
local maxima after `e 0` as there are cells on which its slope goes from above 0 to below 0. -/
theorem profile_counted {P : ℝ → ℝ} (e : ℕ → ℝ) {n : ℕ} (order : ∀ i < n, e i < e (i + 1)) (cell : ∀ i, i < n → Cell P (e i) (e (i + 1)))
    (agree : ∀ i, ∀ (h : i < n) (h' : i + 1 < n), (0 < (cell i h).slope (cell i h).b ↔ 0 < (cell (i + 1) h').slope (cell (i + 1) h').a)) (up : Prop)
    (last : (up ∧ StrictMonoOn P (Ici (e n))) ∨ (¬up ∧ StrictAntiOn P (Ici (e n))))
    (agreeLast : ∀ i, ∀ h : i < n, i + 1 = n → (0 < (cell i h).slope (cell i h).b ↔ up)) :
    {s | e 0 < s ∧ IsLocalMax P s}.encard = {i | ∃ h : i < n, (cell i h).GoesOver}.encard := by
  classical
  set k : ℕ → Run := fun i => if h : i < n then (cell i h).run else if up then .rises else .falls with hk
  have k1 : ∀ i, ∀ hi : i < n, k i = (cell i hi).run := fun i hi => by simp only [hk, dite_eq_left hi]
  have k2 : k n = if up then .rises else .falls := by simp only [hk, lt_irrefl, dite_false]
  rw [runs_counted e k order (fun i hi => by rw [k1 i hi]; exact (cell i hi).run_holds) (by
    rcases last with ⟨h1, h2⟩ | ⟨h1, h2⟩
    · left; rw [k2, ite_eq_left h1]; exact ⟨rfl, h2⟩
    · right; rw [k2, ite_eq_right h1]; exact ⟨rfl, h2⟩)]
  have none : {i | i < n ∧ (k i).endsUp ∧ ¬(k (i + 1)).startsUp} = ∅ := by
    refine Set.eq_empty_iff_forall_notMem.mpr ?_
    rintro i ⟨hi, h1, h2⟩
    rw [k1 i hi, (cell i hi).ends.2.2] at h1
    rcases Nat.lt_or_ge (i + 1) n with c | c
    · rw [k1 _ c, (cell (i + 1) c).ends.2.1] at h2
      exact h2 ((agree i hi c).mp h1)
    · obtain rfl : i + 1 = n := by omega
      rw [k2, ite_eq_left ((agreeLast i hi rfl).mp h1)] at h2
      exact h2 trivial
  have same : {i | i < n ∧ k i = .hill} = {i | ∃ h : i < n, (cell i h).GoesOver} := by
    ext i
    constructor <;> rintro ⟨hi, h⟩ <;> refine ⟨hi, ?_⟩
    · rw [k1 i hi] at h; exact (cell i hi).ends.1.mp h
    · rw [k1 i hi]; exact (cell i hi).ends.1.mpr h
  rw [none, same, Set.encard_empty, add_zero]

/-! ## The peaks of a likelihood are those of its profile -/

/-- **The peaks of a likelihood are those of its profile.** `t` runs over an open set `D` and `s` over an open set `I` of numbers. At each `s` of `I` the point `best s` is in `D` and at least as good as every other `t` there; no other `t` is a local
maximum at that `s`; and `best s` moves continuously with `s`. Then `(t, s)` is a local maximum of `L` exactly if `t` is `best s` and `s` a local maximum of the profile `L (best s) s`. So they are equally many. -/
theorem peaks_of_profile {X : Type*} [TopologicalSpace X] {D : Set X} {I : Set ℝ} (hD : IsOpen D) (hI : IsOpen I) (L : X → ℝ → ℝ) (best : ℝ → X)
    (inside : ∀ s ∈ I, best s ∈ D) (high : ∀ s ∈ I, ∀ t ∈ D, L t s ≤ L (best s) s)
    (only : ∀ s ∈ I, ∀ t ∈ D, IsLocalMax (fun t => L t s) t → t = best s) (moves : ContinuousOn best I) :
    (∀ t ∈ D, ∀ s ∈ I, IsLocalMax (fun p : X × ℝ => L p.1 p.2) (t, s) ↔ t = best s ∧ IsLocalMax (fun s => L (best s) s) s) ∧
      {p : X × ℝ | p.1 ∈ D ∧ p.2 ∈ I ∧ IsLocalMax (fun p : X × ℝ => L p.1 p.2) p}.encard = {s | s ∈ I ∧ IsLocalMax (fun s => L (best s) s) s}.encard := by
  have iff : ∀ t ∈ D, ∀ s ∈ I, IsLocalMax (fun p : X × ℝ => L p.1 p.2) (t, s) ↔ t = best s ∧ IsLocalMax (fun s => L (best s) s) s := by
    intro t ht s hs
    constructor
    · intro hm
      have c1 : ContinuousAt (fun t' : X => (t', s)) t := continuousAt_id.prodMk continuousAt_const
      obtain rfl := only s hs t ht (c1.eventually hm)
      have c2 : ContinuousAt (fun s' : ℝ => (best s', s')) s := (moves.continuousAt (hI.mem_nhds hs)).prodMk continuousAt_id
      exact ⟨rfl, c2.eventually hm⟩
    · rintro ⟨rfl, hm⟩
      have e1 := (continuous_snd.tendsto (best s, s)).eventually (hm.and (hI.mem_nhds hs))
      have e2 := (continuous_fst.tendsto (best s, s)).eventually (hD.mem_nhds ht)
      filter_upwards [e1, e2] with p h1 h2
      exact (high p.2 h1.2 p.1 h2).trans h1.1
  refine ⟨iff, ?_⟩
  have im : {p : X × ℝ | p.1 ∈ D ∧ p.2 ∈ I ∧ IsLocalMax (fun p : X × ℝ => L p.1 p.2) p} = (fun s => (best s, s)) '' {s | s ∈ I ∧ IsLocalMax (fun s => L (best s) s) s} := by
    ext ⟨t, s⟩
    constructor
    · rintro ⟨h1, h2, h3⟩
      obtain ⟨e1, h4⟩ := (iff t h1 s h2).mp h3
      exact ⟨s, ⟨h2, h4⟩, by rw [e1]⟩
    · rintro ⟨s', ⟨h1, h2⟩, e1⟩
      obtain ⟨rfl, rfl⟩ := Prod.mk.inj e1
      exact ⟨inside _ h1, h1, (iff _ (inside _ h1) _ h1).mpr ⟨rfl, h2⟩⟩
  rw [im, InjOn.encard_image fun a _ b _ h => (Prod.mk.inj h).2]

/-- **The count of Theorem 8 with Theorem 11.** A likelihood `L t s` for `t` in an open set `D` and `s` after `e 0`, with one best `t` at each `s` as `peaks_of_profile` asks. The profile is cut
into cells as `profile_counted` asks: on each its slope has one sign, or its second derivative one and the slope a sign at both ends; the signs agree wherever two cells meet; and from `e n` on it rises all the way or falls all the way.
Then the likelihood has exactly as many peaks as there are cells on which the slope of the profile goes from above 0 to below 0. -/
theorem cells_counted {X : Type*} [TopologicalSpace X] {D : Set X} (hD : IsOpen D) (L : X → ℝ → ℝ) (best : ℝ → X) (P : ℝ → ℝ)
    (e : ℕ → ℝ) (isP : ∀ s, e 0 < s → P s = L (best s) s)
    (inside : ∀ s, e 0 < s → best s ∈ D) (high : ∀ s, e 0 < s → ∀ t ∈ D, L t s ≤ L (best s) s)
    (only : ∀ s, e 0 < s → ∀ t ∈ D, IsLocalMax (fun t => L t s) t → t = best s) (moves : ContinuousOn best (Ioi (e 0)))
    {n : ℕ} (order : ∀ i < n, e i < e (i + 1)) (cell : ∀ i, i < n → Cell P (e i) (e (i + 1)))
    (agree : ∀ i, ∀ (h : i < n) (h' : i + 1 < n), (0 < (cell i h).slope (cell i h).b ↔ 0 < (cell (i + 1) h').slope (cell (i + 1) h').a)) (up : Prop)
    (last : (up ∧ StrictMonoOn P (Ici (e n))) ∨ (¬up ∧ StrictAntiOn P (Ici (e n))))
    (agreeLast : ∀ i, ∀ h : i < n, i + 1 = n → (0 < (cell i h).slope (cell i h).b ↔ up)) :
    {p : X × ℝ | p.1 ∈ D ∧ e 0 < p.2 ∧ IsLocalMax (fun p : X × ℝ => L p.1 p.2) p}.encard = {i | ∃ h : i < n, (cell i h).GoesOver}.encard := by
  rw [← profile_counted e order cell agree up last agreeLast]
  refine ((peaks_of_profile hD isOpen_Ioi L best inside high only moves).2).trans ?_
  congr 1
  ext s
  refine and_congr_right fun hs => ?_
  have ev : P =ᶠ[𝓝 s] fun s => L (best s) s := by filter_upwards [Ioi_mem_nhds hs] with s' hs' using isP s' hs'
  exact ⟨fun h => h.congr ev.symm, fun h => h.congr ev⟩

/-! ## Which cell each peak is on, and cells without a slope at an end -/

/-- **One on each such cell, and no other** (Theorem 11): inside a cell on which the slope goes from above 0 to below 0 the profile has one local maximum, and inside any other it has none. -/
theorem cell_holds_one (c : Cell P u v) : (c.GoesOver → ∃ m ∈ Ioo u v, IsLocalMax P m ∧ ∀ s ∈ Ioo u v, IsLocalMax P s → s = m) ∧
    (¬c.GoesOver → ∀ s ∈ Ioo u v, ¬IsLocalMax P s) :=
  ⟨fun h => (Run.inside c.run_holds).1 (c.ends.1.mpr h), fun h => (Run.inside c.run_holds).2 fun e => h (c.ends.1.mp e)⟩

/-- A cell on which the profile is only known to be continuous and to rise all over is a `Cell`, with its own height as the chart. Next to an age that the offset passes the slope can be
infinite in the page's charts (a unit still running, with a shape below 1). So such cells are not shut out. -/
theorem Cell.of_rise {P : ℝ → ℝ} {u v : ℝ} (huv : u < v) (hm : StrictMonoOn P (Icc u v)) (hc : ContinuousOn P (Icc u v)) :
    ∃ c : Cell P u v, 0 < c.slope c.a ∧ 0 < c.slope c.b := by
  have hu : u ∈ Icc u v := ⟨le_rfl, huv.le⟩
  have hv : v ∈ Icc u v := ⟨huv.le, le_rfl⟩
  have im : P '' Icc u v = Icc (P u) (P v) := by
    apply Subset.antisymm
    · rintro y ⟨x, hx, rfl⟩; exact ⟨hm.monotoneOn hu hx hx.1, hm.monotoneOn hx hv hx.2⟩
    · exact intermediate_value_Icc huv.le hc
  set g := Function.invFunOn P (Icc u v) with hg
  have mem : ∀ y ∈ Icc (P u) (P v), g y ∈ Icc u v := fun y hy => Function.invFunOn_mem (by rw [← im] at hy; exact hy)
  have eq : ∀ y ∈ Icc (P u) (P v), P (g y) = y := fun y hy => Function.invFunOn_eq (by rw [← im] at hy; exact hy)
  have left : ∀ x ∈ Icc u v, g (P x) = x := fun x hx =>
    hm.injOn (mem _ (im ▸ mem_image_of_mem P hx)) hx (eq _ (im ▸ mem_image_of_mem P hx))
  have gm : StrictMonoOn g (Icc (P u) (P v)) := fun y hy z hz hyz => by
    rw [← eq y hy, ← eq z hz] at hyz
    exact (hm.lt_iff_lt (mem y hy) (mem z hz)).mp hyz
  have gi : g '' Icc (P u) (P v) = Icc u v := by
    apply Subset.antisymm
    · rintro x ⟨y, hy, rfl⟩; exact mem y hy
    · intro x hx; exact ⟨P x, im ▸ mem_image_of_mem P hx, left x hx⟩
  have cg : ContinuousOn g (Icc (P u) (P v)) := by
    have cpt : IsCompact (Icc u v) := isCompact_Icc
    refine continuousOn_iff_isClosed.mpr fun t ht => ⟨P '' (Icc u v ∩ t), ((cpt.inter_right ht).image_of_continuousOn (hc.mono inter_subset_left)).isClosed, ?_⟩
    ext y
    constructor
    · rintro ⟨h1, h2⟩; exact ⟨⟨g y, ⟨mem y h2, h1⟩, eq y h2⟩, h2⟩
    · rintro ⟨⟨x, ⟨h1, h2⟩, rfl⟩, h3⟩
      refine ⟨?_, h3⟩
      show g (P x) ∈ t
      rw [left x h1]; exact h2
  exact ⟨{ chart := g, a := P u, b := P v, slope := fun _ => 1, wide := hm hu hv huv, first := left u hu, final := left v hv, mono := gm, cont := cg
           isSlope := fun r hr => (hasDerivWithinAt_id r _).congr (fun y hy => eq y hy) (eq r hr), kind := Or.inl (Or.inl fun _ _ => one_pos) }, one_pos, one_pos⟩

/-- The cell of a profile turned upside down. -/
def Cell.neg (c : Cell (fun s => -P s) u v) : Cell P u v where
  chart := c.chart
  a := c.a
  b := c.b
  slope := fun r => -c.slope r
  wide := c.wide
  first := c.first
  final := c.final
  mono := c.mono
  cont := c.cont
  isSlope := fun r hr => (c.isSlope r hr).neg.congr (fun y _ => by simp) (by simp)
  kind := by
    rcases c.kind with (h | h) | ⟨bend, h1, h2, h3, h4⟩
    · exact Or.inl (Or.inr fun r hr => neg_lt_zero.mpr (h r hr))
    · exact Or.inl (Or.inl fun r hr => neg_pos.mpr (h r hr))
    · refine Or.inr ⟨fun r => -bend r, fun r hr => (h1 r hr).neg, ?_, neg_ne_zero.mpr h3, neg_ne_zero.mpr h4⟩
      rcases h2 with h2 | h2
      · exact Or.inr fun r hr => neg_lt_zero.mpr (h2 r hr)
      · exact Or.inl fun r hr => neg_pos.mpr (h2 r hr)

/-- The same where it falls all over. -/
theorem Cell.of_fall {P : ℝ → ℝ} {u v : ℝ} (huv : u < v) (hm : StrictAntiOn P (Icc u v)) (hc : ContinuousOn P (Icc u v)) :
    ∃ c : Cell P u v, c.slope c.a < 0 ∧ c.slope c.b < 0 := by
  obtain ⟨c, h1, h2⟩ := Cell.of_rise (P := fun s => -P s) huv (fun x hx y hy hxy => neg_lt_neg (hm hx hy hxy)) hc.neg
  exact ⟨c.neg, neg_lt_zero.mpr h1, neg_lt_zero.mpr h2⟩

end Surpyval

#print axioms Surpyval.runs_counted
#print axioms Surpyval.profile_counted
#print axioms Surpyval.peaks_of_profile
#print axioms Surpyval.cells_counted
#print axioms Surpyval.cell_holds_one
#print axioms Surpyval.Cell.of_rise
#print axioms Surpyval.Cell.of_fall
