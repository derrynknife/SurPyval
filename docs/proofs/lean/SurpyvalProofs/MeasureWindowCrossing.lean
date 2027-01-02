import Mathlib

/-!
# Two laws seen through windows with an order: where their chances cross

The step in the proof of Theorem 37 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`) that has to do with the order of the windows. It
is about any two rising functions `P` and `Q` on a line of points (the chances of failure by an age, of two laws), and uses no derivative.

`slope P Q u v` is the chance that `Q` gives to the stretch from `u` to `v` over the one that `P` gives to it. `Turns P Q m`: these slopes rise, from one stretch to the next,
before the point `m`, and fall after it. `above P Q a b u` is, for a point `u` inside the window from `a` to `b`, the height of `Q` over the straight line in `P` that it
meets at both ends of the window, and 0 outside the window. Up to a factor above 0 it is the chance to have failed by `u` given the window under `Q` less the same under `P`.

* `sum_above_after`: for finitely many windows, of any two of which one starts no later and ends no later than the other, and weights above 0: if the weighted sum of the
  heights is not below 0 at a point from `m` on, it is not below 0 at any later point, and it is above 0 at the later points inside a window.
* `sum_above_before`: if the sum is not above 0 at a point up to `m`, it is not above 0 at any earlier point, and below 0 at the earlier ones inside a window.
* `sum_above_crosses`: so the sum changes its sign at most once, from below 0 to above 0.
-/

open Set

namespace Surpyval.MeasureWindowCrossing

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {T : Type*} [LinearOrder T] {P Q : T → ℝ} {m : T}

/-- The slope of `Q` against `P` between two points. -/
noncomputable def slope (P Q : T → ℝ) (u v : T) : ℝ := (Q v - Q u) / (P v - P u)

/-- `P` rises, and the slopes of `Q` against `P` rise before `m` and fall after it. -/
structure Turns (P Q : T → ℝ) (m : T) : Prop where
  mono : StrictMono P
  after : ∀ u v w, m ≤ u → u < v → v < w → slope P Q v w < slope P Q u v
  before : ∀ u v w, w ≤ m → u < v → v < w → slope P Q u v < slope P Q v w

/-- The height of `Q` over its chord between the ends of the window, at a point inside it, and 0 outside. -/
noncomputable def above (P Q : T → ℝ) (a b u : T) : ℝ := if a < u ∧ u < b then Q u - Q a - slope P Q a b * (P u - P a) else 0

section Slopes

variable {u v w a b a' b' : T}

lemma slope_mul (hP : StrictMono P) (h : u < v) : slope P Q u v * (P v - P u) = Q v - Q u := div_mul_cancel₀ _ (sub_pos.mpr (hP h)).ne'

/-- The slope of a stretch is the mean of those of its two parts. -/
lemma slope_split (hP : StrictMono P) (h1 : u < v) (h2 : v < w) :
    (slope P Q u w - slope P Q u v) * (P w - P u) = (slope P Q v w - slope P Q u v) * (P w - P v) := by
  have e1 := slope_mul (Q := Q) hP h1
  have e2 := slope_mul (Q := Q) hP h2
  have e3 := slope_mul (Q := Q) hP (h1.trans h2)
  linear_combination e3 - e2 - e1

lemma slope_split' (hP : StrictMono P) (h1 : u < v) (h2 : v < w) :
    (slope P Q v w - slope P Q u w) * (P w - P u) = (slope P Q v w - slope P Q u v) * (P v - P u) := by
  have e1 := slope_mul (Q := Q) hP h1
  have e2 := slope_mul (Q := Q) hP h2
  have e3 := slope_mul (Q := Q) hP (h1.trans h2)
  linear_combination -e3 + e2 + e1

lemma whole_gt (hP : StrictMono P) (h1 : u < v) (h2 : v < w) (h : slope P Q u v < slope P Q v w) :
    slope P Q u v < slope P Q u w ∧ slope P Q u w < slope P Q v w := by
  have p1 := sub_pos.mpr (hP h1)
  have p2 := sub_pos.mpr (hP h2)
  have p3 := sub_pos.mpr (hP (h1.trans h2))
  have e1 := slope_split (Q := Q) hP h1 h2
  have e2 := slope_split' (Q := Q) hP h1 h2
  have h := sub_pos.mpr h
  exact ⟨sub_pos.mp (pos_of_mul_pos_left (by rw [e1]; exact mul_pos h p2) p3.le), sub_pos.mp (pos_of_mul_pos_left (by rw [e2]; exact mul_pos h p1) p3.le)⟩

lemma whole_lt (hP : StrictMono P) (h1 : u < v) (h2 : v < w) (h : slope P Q v w < slope P Q u v) :
    slope P Q u w < slope P Q u v ∧ slope P Q v w < slope P Q u w := by
  have p1 := sub_pos.mpr (hP h1)
  have p2 := sub_pos.mpr (hP h2)
  have p3 := sub_pos.mpr (hP (h1.trans h2))
  have e1 := slope_split (Q := Q) hP h1 h2
  have e2 := slope_split' (Q := Q) hP h1 h2
  constructor <;> nlinarith

/-- The height at a point, by the slopes on its two sides. -/
lemma above_eq (hP : StrictMono P) (h1 : a < u) (h2 : u < b) :
    above P Q a b u * (P b - P a) = (slope P Q a u - slope P Q u b) * ((P u - P a) * (P b - P u)) := by
  have e1 := slope_mul (Q := Q) hP h1
  have e2 := slope_mul (Q := Q) hP h2
  have e3 := slope_mul (Q := Q) hP (h1.trans h2)
  rw [above, ite_eq_left ⟨h1, h2⟩]
  linear_combination (-(P u - P a)) * e3 + (P b - P u) * (-e1) + (P u - P a) * e2

lemma above_pos_iff (hP : StrictMono P) (h1 : a < u) (h2 : u < b) : 0 < above P Q a b u ↔ slope P Q u b < slope P Q a u := by
  have p1 := sub_pos.mpr (hP h1)
  have p2 := sub_pos.mpr (hP h2)
  have p3 := sub_pos.mpr (hP (h1.trans h2))
  have e := above_eq (Q := Q) hP h1 h2
  rw [← sub_pos (a := slope P Q a u), ← mul_pos_iff_of_pos_right p3, e, mul_pos_iff_of_pos_right (mul_pos p1 p2)]

lemma above_neg_iff (hP : StrictMono P) (h1 : a < u) (h2 : u < b) : above P Q a b u < 0 ↔ slope P Q a u < slope P Q u b := by
  have p1 := sub_pos.mpr (hP h1)
  have p2 := sub_pos.mpr (hP h2)
  have p3 := sub_pos.mpr (hP (h1.trans h2))
  have e := above_eq (Q := Q) hP h1 h2
  have k := mul_pos p1 p2
  rw [← sub_neg (a := slope P Q a u)]
  exact ⟨fun h => neg_of_mul_neg_left (by rw [← e]; exact mul_neg_of_neg_of_pos h p3) k.le, fun h => neg_of_mul_neg_left (by rw [e]; exact mul_neg_of_neg_of_pos h k) p3.le⟩

lemma above_outside (h : ¬(a < u ∧ u < b)) : above P Q a b u = 0 := ite_eq_right h

lemma inside_of_neg (h : above P Q a b u < 0) : a < u ∧ u < b := by
  by_contra k; rw [above_outside k] at h; exact lt_irrefl _ h

/-- A window that starts at `m` or later has `Q` above its chord. -/
lemma above_pos (H : Turns P Q m) (hm : m ≤ a) (h1 : a < u) (h2 : u < b) : 0 < above P Q a b u :=
  (above_pos_iff H.mono h1 h2).mpr (H.after _ _ _ hm h1 h2)

lemma above_nonneg (H : Turns P Q m) (hm : m ≤ a) : 0 ≤ above P Q a b u := by
  by_cases h : a < u ∧ u < b
  · exact (above_pos H hm h.1 h.2).le
  · exact (above_outside h).ge

/-- The share of the chance under `P` from `u` to the end that is left at `v`. -/
noncomputable def left (P : T → ℝ) (u v b : T) : ℝ := if v < b then (P b - P v) / (P b - P u) else 0

lemma left_nonneg (hP : StrictMono P) (huv : u ≤ v) : 0 ≤ left P u v b := by
  rw [left]; split_ifs with h
  · exact div_nonneg (sub_pos.mpr (hP h)).le (sub_pos.mpr (hP (huv.trans_lt h))).le
  · exact le_rfl

lemma left_mono (hP : StrictMono P) (huv : u ≤ v) (hb : b ≤ b') : left P u v b ≤ left P u v b' := by
  by_cases h : v < b
  · have h' := h.trans_le hb
    have p1 := sub_pos.mpr (hP (huv.trans_lt h))
    have p2 := sub_pos.mpr (hP (huv.trans_lt h'))
    have p3 := sub_nonneg.mpr (hP.monotone hb)
    have p4 := sub_nonneg.mpr (hP.monotone huv)
    rw [left, left, ite_eq_left h, ite_eq_left h', div_le_div_iff₀ p1 p2]
    nlinarith [mul_nonneg p3 p4]
  · rw [left, ite_eq_right h]; exact left_nonneg hP huv

/-- After `m` the height falls by less than in proportion to what is left. -/
lemma above_step (H : Turns P Q m) (hm : m ≤ u) (huv : u < v) (h1 : a < u) (h2 : v < b) : left P u v b * above P Q a b u < above P Q a b v := by
  have p1 := sub_pos.mpr (H.mono huv)
  have p2 := sub_pos.mpr (H.mono h2)
  have p3 := sub_pos.mpr (H.mono (huv.trans h2))
  have e1 := slope_mul (Q := Q) H.mono huv
  have e2 := slope_mul (Q := Q) H.mono h2
  have e3 := slope_mul (Q := Q) H.mono ((h1.trans huv).trans h2)
  have k := H.after u v b hm huv h2
  have k' := mul_pos (mul_pos p1 p2) (sub_pos.mpr k)
  rw [left, ite_eq_left h2, above, above, ite_eq_left ⟨h1, huv.trans h2⟩, ite_eq_left ⟨h1.trans huv, h2⟩, div_mul_eq_mul_div, div_lt_iff₀ p3]
  have e4 : slope P Q a b * (P u - P a) = Q b - Q a - slope P Q a b * (P b - P u) := by linear_combination e3
  have e5 : slope P Q a b * (P v - P a) = Q b - Q a - slope P Q a b * (P b - P v) := by linear_combination e3
  rw [e4, e5]
  have d1 : Q b - Q v = slope P Q v b * (P b - P v) := e2.symm
  have d2 : Q v - Q u = slope P Q u v * (P v - P u) := e1.symm
  have : (Q v - Q a - (Q b - Q a - slope P Q a b * (P b - P v))) * (P b - P u) - (P b - P v) * (Q u - Q a - (Q b - Q a - slope P Q a b * (P b - P u))) =
      (P v - P u) * (P b - P v) * (slope P Q u v - slope P Q v b) := by linear_combination (P b - P v) * d2 - (P v - P u) * d1
  linarith

/-- After `m`: if `Q` is below the chord of a window, it is so for every window that starts and ends no later. -/
lemma above_order (H : Turns P Q m) (hm : m ≤ u) (ha : a ≤ a') (hb : b ≤ b') (hu : u < b) (h : above P Q a' b' u < 0) : above P Q a b u < 0 := by
  obtain ⟨h1, h2⟩ := inside_of_neg h
  have hP := H.mono
  rw [above_neg_iff hP h1 h2] at h
  rw [above_neg_iff hP (ha.trans_lt h1) hu]
  have k1 : slope P Q u b' ≤ slope P Q u b := by
    rcases hb.eq_or_lt with e | l
    · rw [e]
    · exact (whole_lt hP hu l (H.after _ _ _ hm hu l)).1.le
  have am : a' < m := by
    by_contra k
    exact lt_asymm h (H.after _ _ _ (not_lt.mp k) h1 h2)
  have k2 : slope P Q a u ≤ slope P Q a' u := by
    rcases ha.eq_or_lt with e | l
    · rw [e]
    · have k3 : slope P Q a' m ≤ slope P Q a' u := by
        rcases hm.eq_or_lt with e | l'
        · rw [e]
        · have k4 := H.after _ _ _ le_rfl l' h2
          refine (whole_gt hP am l' ?_).1.le
          by_contra k5
          rcases (not_lt.mp k5).eq_or_lt with e | l6
          · have := slope_split' (Q := Q) hP am l'
            rw [e, sub_self, zero_mul] at this
            have := (mul_eq_zero.mp this).resolve_right (sub_pos.mpr (hP h1)).ne'
            linarith
          · have := (whole_lt hP am l' l6).2
            linarith
      have k4 := H.before _ _ _ le_rfl l am
      exact (whole_gt hP l h1 (k4.trans_le k3)).2.le
  exact (k2.trans_lt h).trans_le k1

end Slopes

/-! ## The sum over the windows -/

variable {ι : Type*} [Fintype ι] {a b : ι → T} {w : ι → ℝ}

/-- The windows have an order in which starts and ends both rise, or stay: of any two, one starts no later and ends no later than the other. -/
def Ordered (a b : ι → T) : Prop := ∀ i j, (a i ≤ a j ∧ b i ≤ b j) ∨ (a j ≤ a i ∧ b j ≤ b i)

/-- From `m` on a sum that is not below 0 stays so, and is above 0 inside any window. -/
theorem sum_above_after (H : Turns P Q m) (ho : Ordered a b) (hw : ∀ i, 0 < w i) {u v : T} (hm : m ≤ u) (huv : u < v)
    (h : 0 ≤ ∑ i, w i * above P Q (a i) (b i) u) :
    0 ≤ ∑ i, w i * above P Q (a i) (b i) v ∧ ((∃ i, a i < v ∧ v < b i) → 0 < ∑ i, w i * above P Q (a i) (b i) v) := by
  classical
  have hP := H.mono
  obtain ⟨t, ht, key⟩ : ∃ t, 0 ≤ t ∧ ∀ i, t * above P Q (a i) (b i) u ≤ left P u v (b i) * above P Q (a i) (b i) u := by
    by_cases hJ : (Finset.univ.filter fun i => above P Q (a i) (b i) u < 0).Nonempty
    · obtain ⟨j, hj, hmax⟩ := Finset.exists_max_image _ b hJ
      have hj := (Finset.mem_filter.mp hj).2
      refine ⟨left P u v (b j), left_nonneg hP huv.le, fun i => ?_⟩
      rcases lt_trichotomy (above P Q (a i) (b i) u) 0 with k | k | k
      · exact mul_le_mul_of_nonpos_right (left_mono hP huv.le (hmax i (Finset.mem_filter.mpr ⟨Finset.mem_univ i, k⟩))) k.le
      · rw [k, mul_zero, mul_zero]
      · refine mul_le_mul_of_nonneg_right (left_mono hP huv.le ?_) k.le
        have hi : a i < u ∧ u < b i := by by_contra k'; rw [above_outside k'] at k; exact lt_irrefl _ k
        rcases ho i j with o | o
        · exact absurd (above_order H hm o.1 o.2 hi.2 hj) (not_lt.mpr k.le)
        · exact o.2
    · refine ⟨0, le_rfl, fun i => ?_⟩
      rw [zero_mul]
      refine mul_nonneg (left_nonneg hP huv.le) (not_lt.mp fun k => hJ ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ i, k⟩⟩)
  have step : ∀ i, left P u v (b i) * above P Q (a i) (b i) u ≤ above P Q (a i) (b i) v ∧
      (a i < v ∧ v < b i → left P u v (b i) * above P Q (a i) (b i) u < above P Q (a i) (b i) v) := fun i => by
    by_cases h1 : a i < u
    · by_cases h2 : v < b i
      · have := above_step H hm huv h1 h2
        exact ⟨this.le, fun _ => this⟩
      · have e : left P u v (b i) = 0 := ite_eq_right h2
        rw [e, zero_mul, above_outside fun k => h2 k.2]
        exact ⟨le_rfl, fun k => absurd k.2 h2⟩
    · rw [above_outside fun k => h1 k.1, mul_zero]
      exact ⟨above_nonneg H (hm.trans (not_lt.mp h1)), fun k => above_pos H (hm.trans (not_lt.mp h1)) k.1 k.2⟩
  have total : 0 ≤ ∑ i, w i * (t * above P Q (a i) (b i) u) := by
    have : ∑ i, w i * (t * above P Q (a i) (b i) u) = t * ∑ i, w i * above P Q (a i) (b i) u := by
      rw [Finset.mul_sum]; exact Finset.sum_congr rfl fun i _ => by ring
    rw [this]; exact mul_nonneg ht h
  refine ⟨total.trans (Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left ((key i).trans (step i).1) (hw i).le), fun ⟨i, hi⟩ => ?_⟩
  exact total.trans_lt (Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left ((key i).trans (step i).1) (hw i).le)
    ⟨i, Finset.mem_univ i, mul_lt_mul_of_pos_left ((key i).trans_lt ((step i).2 hi)) (hw i)⟩)

section Dual

open OrderDual

lemma dual_slope (u v : Tᵒᵈ) : slope (fun t : Tᵒᵈ => -P (ofDual t)) (fun t => -Q (ofDual t)) u v = slope P Q (ofDual v) (ofDual u) := by
  rw [slope, slope, show -Q (ofDual v) - -Q (ofDual u) = Q (ofDual u) - Q (ofDual v) by ring, show -P (ofDual v) - -P (ofDual u) = P (ofDual u) - P (ofDual v) by ring]

lemma dual_turns (H : Turns P Q m) : Turns (fun t : Tᵒᵈ => -P (ofDual t)) (fun t => -Q (ofDual t)) (toDual m) where
  mono := fun _ _ h => neg_lt_neg (H.mono h)
  after := fun u v w h1 h2 h3 => by rw [dual_slope, dual_slope]; exact H.before _ _ _ h1 h3 h2
  before := fun u v w h1 h2 h3 => by rw [dual_slope, dual_slope]; exact H.after _ _ _ h1 h3 h2

lemma dual_above (hP : StrictMono P) (a b u : T) :
    above (fun t : Tᵒᵈ => -P (ofDual t)) (fun t => -Q (ofDual t)) (toDual b) (toDual a) (toDual u) = -above P Q a b u := by
  by_cases h : a < u ∧ u < b
  · have e := slope_mul (Q := Q) hP (h.1.trans h.2)
    rw [above, above, ite_eq_left h, ite_eq_left ⟨toDual_lt_toDual.mpr h.2, toDual_lt_toDual.mpr h.1⟩, dual_slope]
    simp only [ofDual_toDual]
    linear_combination -e
  · rw [above_outside h, above_outside fun k => h ⟨toDual_lt_toDual.mp k.2, toDual_lt_toDual.mp k.1⟩, neg_zero]

/-- Up to `m` a sum that is not above 0 was so at every earlier point, and is below 0 inside any window. -/
theorem sum_above_before (H : Turns P Q m) (ho : Ordered a b) (hw : ∀ i, 0 < w i) {u v : T} (hm : v ≤ m) (huv : u < v)
    (h : ∑ i, w i * above P Q (a i) (b i) v ≤ 0) :
    ∑ i, w i * above P Q (a i) (b i) u ≤ 0 ∧ ((∃ i, a i < u ∧ u < b i) → ∑ i, w i * above P Q (a i) (b i) u < 0) := by
  have ho' : Ordered (fun i => toDual (b i)) (fun i => toDual (a i)) := fun i j => (ho i j).elim (fun h => Or.inr ⟨h.2, h.1⟩) (fun h => Or.inl ⟨h.2, h.1⟩)
  have e : ∀ u, ∑ i, w i * above (fun t : Tᵒᵈ => -P (ofDual t)) (fun t => -Q (ofDual t)) (toDual (b i)) (toDual (a i)) (toDual u) = -∑ i, w i * above P Q (a i) (b i) u :=
    fun u => by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by rw [dual_above H.mono, mul_neg]
  have k := sum_above_after (dual_turns H) ho' hw (u := toDual v) (v := toDual u) hm huv (by rw [e]; linarith)
  rw [e] at k
  exact ⟨by linarith [k.1], fun ⟨i, hi⟩ => by linarith [k.2 ⟨i, hi.2, hi.1⟩]⟩

end Dual

/-- **The sum crosses 0 at most once**: once above 0 it is never below 0 again. -/
theorem sum_above_crosses (H : Turns P Q m) (ho : Ordered a b) (hw : ∀ i, 0 < w i) {u v : T} (huv : u ≤ v)
    (h : 0 < ∑ i, w i * above P Q (a i) (b i) u) : 0 ≤ ∑ i, w i * above P Q (a i) (b i) v := by
  rcases huv.eq_or_lt with rfl | huv
  · exact h.le
  rcases le_total m u with hm | hm
  · exact (sum_above_after H ho hw hm huv h.le).1
  rcases le_total v m with hm' | hm'
  · by_contra k
    exact absurd (sum_above_before H ho hw hm' huv (not_le.mp k).le).1 (not_le.mpr h)
  have at_m : 0 < ∑ i, w i * above P Q (a i) (b i) m := by
    rcases hm.eq_or_lt with e | l
    · rw [← e]; exact h
    · by_contra k
      exact absurd (sum_above_before H ho hw le_rfl l (not_lt.mp k)).1 (not_le.mpr h)
  rcases hm'.eq_or_lt with e | l
  · rw [← e]; exact at_m.le
  · exact (sum_above_after H ho hw le_rfl l at_m.le).1

end Surpyval.MeasureWindowCrossing

#print axioms Surpyval.MeasureWindowCrossing.sum_above_after
#print axioms Surpyval.MeasureWindowCrossing.sum_above_before
#print axioms Surpyval.MeasureWindowCrossing.sum_above_crosses
