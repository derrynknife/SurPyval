import SurpyvalProofs.MeasureOffsetSquares

/-!
# A Weibull with an offset fitted by least squares: steep laws, and those far out

Theorem 41a of `docs/proofs/other_measures.rst` (section "A Weibull with an offset"). The points, the box and the chances are those of `MeasureOffsetSquares.lean`. What is
here bounds `S` where a cover by cells with finite sides does not come: for every `λ ≥ Λ`, and for every `b ≥ B` and `b ≤ -B` with `λ ≤ Λ`.

* **Part 1**, `steep_laws`: at a member with `λ ≥ Λ` `S` is at least `steepFloor`, the least of the numbers of the page over `m = 0, ..., n` and the two cases. The points are in
  the order of their ages, `u 1 ≥ u 2 ≥ ... ≥ u n`. (Two can be equal. The page asks for different ones; with equal ones the least is over some numbers more.)
  `log_hazard_rises`: the step it stands on. `SteepNumber` and `steep_number_holds`: the same for points in any order, and `steep_number_there`: there always is such a number.
* **Part 2**, `chance_far_above` and `chance_far_below`: the bounds of a chance; `squares_far_above` and `squares_far_below`: those of `S`.

Both hold on the sides `s = 0` and `s = 1` too. All of it is about exact numbers.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetSquares

/-! ## Theorem 41a, part 1: steep laws -/

section Steep

variable {v u u' b l s Λ : ℝ}

/-- **The step of part 1**: from a place `u` to a later age's `u' ≤ u` the log of the hazard `b - λ N` rises by `Λ (u - u')` or more, where `λ ≥ Λ`. -/
theorem log_hazard_rises (hv : s * v < 1) (hu' : 0 ≤ u') (h : u' ≤ u) (s0 : 0 ≤ s) (hu : s * u < 1) (hl : 0 ≤ l) (hΛ : Λ ≤ l) :
    b - l * N v u s + Λ * (u - u') ≤ b - l * N v u' s := by
  have hs' : s * u' < 1 := (mul_le_mul_of_nonneg_left h s0).trans_lt hu
  have int : ∀ {a c : ℝ}, s * a < 1 → s * c < 1 → IntervalIntegrable (fun t => 1 / (1 - s * t)) MeasureTheory.volume a c := fun ha hc =>
    ContinuousOn.intervalIntegrable (continuousOn_const.div (by fun_prop : Continuous fun t : ℝ => 1 - s * t).continuousOn fun t ht => (proper_inside ha hc ht).ne')
  have add : N v u s = N v u' s + N u' u s := (intervalIntegral.integral_add_adjacent_intervals (int hv hs') (int hs' hu)).symm
  have least : u - u' ≤ N u' u s := by
    rcases h.eq_or_lt with rfl | h
    · simp [N_same]
    · rcases s0.eq_or_lt with rfl | s0
      · rw [N_zero]
      · rw [← N_zero (v := u')]; exact (N_rises hu' h s0 hu).1.2.le
  rw [add]
  have k1 : Λ * (u - u') ≤ l * (u - u') := mul_le_mul_of_nonneg_right hΛ (sub_nonneg.mpr h)
  have k2 := mul_le_mul_of_nonneg_left least hl
  linarith

variable {n : ℕ}

/-- `u i`, counted from `i = 0`; 0 where there is no such point (none of these is used). -/
noncomputable def placeAt (u : Fin n → ℝ) (i : ℕ) : ℝ := if h : i < n then u ⟨i, h⟩ else 0

/-- **The number of part 1** for `m` points before, and `a`, `a'`: `Σ_{j ≤ m} w j (p j - G (-Λ (u j - u m) - a))⁺ ^ 2 + Σ_{i > m} w i (G (Λ (u (m+1) - u i) + a') - p i)⁺ ^ 2`.
(The page counts the points from 1 and Lean from 0, so the page's `u m` is `placeAt u (m - 1)`, and its `u (m + 1)` is `placeAt u m`.) -/
noncomputable def steepNumber (u w p : Fin n → ℝ) (Λ : ℝ) (m : ℕ) (a a' : ℝ) : ℝ :=
  ∑ j with j.val < m, w j * max 0 (p j - G (-Λ * (u j - placeAt u (m - 1)) - a)) ^ 2 +
    ∑ i with ¬i.val < m, w i * max 0 (G (Λ * (placeAt u m - u i) + a') - p i) ^ 2

/-- `d = ½ Λ (u m - u (m + 1))`, and 0 if `m` is 0 or `n`. -/
noncomputable def halfGap (u : Fin n → ℝ) (Λ : ℝ) (m : ℕ) : ℝ := if 0 < m ∧ m < n then 1 / 2 * Λ * (placeAt u (m - 1) - placeAt u m) else 0

/-- The least of these numbers over `m = 0, ..., n` and over `(a, a') = (d, 0)` and `(0, d)`. -/
noncomputable def steepFloor (u w p : Fin n → ℝ) (Λ : ℝ) : ℝ :=
  (Finset.range (n + 1)).inf' ⟨0, by simp⟩ fun m => min (steepNumber u w p Λ m (halfGap u Λ m) 0) (steepNumber u w p Λ m 0 (halfGap u Λ m))

/-- Where a property of points in a row holds, it holds from there on. So it is that of the points after the first `m`. -/
lemma after_the_first (P : Fin n → Prop) (h : ∀ i j, i ≤ j → P i → P j) : ∃ m ≤ n, ∀ i : Fin n, P i ↔ ¬i.val < m := by
  classical
  have ex : ∃ m, ∀ i : Fin n, ¬i.val < m → P i := ⟨n, fun i hi => absurd i.2 hi⟩
  refine ⟨Nat.find ex, Nat.find_min' ex fun i hi => absurd i.2 hi, fun i => ⟨fun hi lt => ?_, Nat.find_spec ex i⟩⟩
  exact absurd (Nat.find_min' ex fun j hj => h i j (not_lt.mp hj) hi) (not_le.mpr lt)

lemma square_over {F h p w : ℝ} (hw : 0 ≤ w) (H : F ≤ h) : w * max 0 (p - h) ^ 2 ≤ w * (F - p) ^ 2 := by
  refine mul_le_mul_of_nonneg_left ?_ hw
  rcases le_total (p - h) 0 with q | q
  · rw [max_eq_left q]; nlinarith [sq_nonneg (F - p)]
  · rw [max_eq_right q]; nlinarith

lemma square_under {F h p w : ℝ} (hw : 0 ≤ w) (H : h ≤ F) : w * max 0 (h - p) ^ 2 ≤ w * (F - p) ^ 2 := by
  refine mul_le_mul_of_nonneg_left ?_ hw
  rcases le_total (h - p) 0 with q | q
  · rw [max_eq_left q]; nlinarith [sq_nonneg (F - p)]
  · rw [max_eq_right q]; nlinarith

/-- **Theorem 41a, part 1.** The points are in the order of their ages, so that the `u i` fall. At a member with `λ ≥ Λ`, and at a law of a side, `S` is at least the least of
the numbers `steepNumber` over `m = 0, ..., n`, with `(a, a') = (d, 0)` or `(0, d)`. -/
theorem steep_laws {u w p : Fin n → ℝ} {k : Fin n} (h : Shares u w p k) (order : Antitone u) (hl : 0 ≤ l) (hΛ : Λ ≤ l) (s0 : 0 ≤ s) (s1 : s ≤ 1) :
    steepFloor u w p Λ ≤ squaresAt u w p k b l s := by
  have pv : s * u k < 1 := (mul_le_of_le_one_left (h.nonneg k) s1).trans_lt h.pivot
  set z : Fin n → ℝ := fun i => b - l * N (u k) (u i) s with hz
  have up : ∀ i j, i ≤ j → s * u i < 1 → s * u j < 1 ∧ z i + Λ * (u i - u j) ≤ z j := fun i j hij hi =>
    ⟨(mul_le_mul_of_nonneg_left (order hij) s0).trans_lt hi, log_hazard_rises pv (h.nonneg j) (order hij) s0 hi hl hΛ⟩
  -- the points at which the log of the hazard is above 0: all after the first `m`
  have up0 : ∀ i j, i ≤ j → s * u i < 1 → z i ≤ z j := fun i j hij hi => by
    have := log_hazard_rises (b := b) pv (h.nonneg j) (order hij) s0 hi hl hl
    have := mul_nonneg hl (sub_nonneg.mpr (order hij))
    simp only [hz]; linarith
  obtain ⟨m, hm, H⟩ := after_the_first (fun i => s * u i < 1 ∧ 0 < z i) fun i j hij hi => ⟨(up i j hij hi.1).1, hi.2.trans_le (up0 i j hij hi.1)⟩
  have F : ∀ i, s * u i < 1 → chance (u k) (u i) b l s = G (z i) := fun i hi => chance_in hi
  -- what gives one of the numbers
  have number : ∀ a a', (∀ (q : 0 < m) (i : Fin n), i.val = m - 1 → s * u i < 1 → z i ≤ -a) → (∀ i : Fin n, i.val = m → a' ≤ z i) →
      steepNumber u w p Λ m a a' ≤ squaresAt u w p k b l s := fun a a' A A' => by
    rw [squaresAt, ← Finset.sum_filter_add_sum_filter_not (s := Finset.univ) (p := fun j : Fin n => j.val < m)]
    refine add_le_add (Finset.sum_le_sum fun j hj => square_over (h.weight j).le ?_) (Finset.sum_le_sum fun i hi => square_under (h.weight i).le ?_)
    · have hj : j.val < m := (Finset.mem_filter.mp hj).2
      rcases lt_or_ge (s * u j) 1 with q | q
      · set t : Fin n := ⟨m - 1, by omega⟩ with ht
        have jt : j ≤ t := Fin.le_def.mpr (by simp only [ht]; omega)
        obtain ⟨t1, t2⟩ := up j t jt q
        have e : placeAt u (m - 1) = u t := by simp only [placeAt, ht]; rw [dite_eq_left (show m - 1 < n by omega)]
        rw [F j q, e]
        have := A (by omega) t rfl t1
        exact G_mono.monotone (by linarith)
      · rw [chance_out q]; exact (G_pos _).le
    · have hi : ¬i.val < m := (Finset.mem_filter.mp hi).2
      have i2 := i.2
      set t : Fin n := ⟨m, by omega⟩ with ht
      have ti : t ≤ i := Fin.le_def.mpr (by simp only [ht]; omega)
      have q := ((H t).mpr (by simp [ht])).1
      obtain ⟨t1, t2⟩ := up t i ti q
      have e : placeAt u m = u t := by simp only [placeAt, ht]; rw [dite_eq_left (show m < n by omega)]
      rw [F i t1, e]
      have := A' t rfl
      exact G_mono.monotone (by linarith)
  refine (Finset.inf'_le _ (Finset.mem_range.mpr (Nat.lt_succ_of_le hm))).trans ?_
  -- at the last of the first `m` points it is 0 or less, and at the next above 0
  have le0 : ∀ i : Fin n, i.val < m → s * u i < 1 → z i ≤ 0 := fun i hi q => by
    by_contra c; exact ((H i).mp ⟨q, not_le.mp c⟩) hi
  have gt0 : ∀ i : Fin n, i.val = m → 0 < z i := fun i hi => ((H i).mpr (by omega)).2
  by_cases D : 0 < m ∧ m < n
  · set i : Fin n := ⟨m - 1, by omega⟩ with hi
    set j : Fin n := ⟨m, D.2⟩ with hj
    have e : halfGap u Λ m = 1 / 2 * Λ * (u i - u j) := by
      rw [halfGap, ite_eq_left D]; simp only [placeAt]; rw [dite_eq_left (show m - 1 < n by omega), dite_eq_left D.2]
    by_cases c : s * u i < 1 → z i ≤ -halfGap u Λ m
    · refine (min_le_left _ _).trans (number _ _ (fun _ r hr => ?_) fun r hr => (gt0 r hr).le)
      have : r = i := Fin.ext (by rw [hr])
      rw [this]; exact c
    · push Not at c
      refine (min_le_right _ _).trans (number _ _ (fun _ r hr q => by rw [neg_zero]; exact le0 r (by omega) q) fun r hr => ?_)
      have : r = j := Fin.ext (by rw [hr])
      rw [this]
      have := (up i j (Fin.le_def.mpr (by simp only [hi, hj]; omega)) c.1).2
      have := c.2
      rw [e] at this ⊢; linarith
  · have e : halfGap u Λ m = 0 := ite_eq_right D
    rw [e, min_self]
    exact number _ _ (fun _ r hr q => by rw [neg_zero]; exact le0 r (by omega) q) fun r hr => (gt0 r hr).le

variable {ι : Type*} [Fintype ι]

/-- `t` is the number `steepFloor` of the points, put in the order of their ages. -/
def SteepNumber (u w p : ι → ℝ) (Λ t : ℝ) : Prop := ∃ (n : ℕ) (σ : Fin n ≃ ι), Antitone (u ∘ σ) ∧ t = steepFloor (u ∘ σ) (w ∘ σ) (p ∘ σ) Λ

theorem steep_number_there (u w p : ι → ℝ) (Λ : ℝ) : ∃ t, SteepNumber u w p Λ t := by
  have e := (Fintype.equivFin ι).symm
  have := Tuple.monotone_sort fun i => -u (e i)
  exact ⟨_, _, (Tuple.sort fun i => -u (e i)).trans e, fun i j hij => neg_le_neg_iff.mp (this hij), rfl⟩

/-- **Theorem 41a, part 1, for points in any order.** -/
theorem steep_number_holds {u w p : ι → ℝ} {k : ι} {t : ℝ} (h : Shares u w p k) (ht : SteepNumber u w p Λ t) (hl : 0 ≤ l) (hΛ : Λ ≤ l) (s0 : 0 ≤ s) (s1 : s ≤ 1) :
    t ≤ squaresAt u w p k b l s := by
  obtain ⟨n, σ, order, rfl⟩ := ht
  have h' : Shares (u ∘ σ) (w ∘ σ) (p ∘ σ) (σ.symm k) := ⟨fun i => h.nonneg _, by simpa using h.pivot, fun i => h.weight _, fun i => h.chance _⟩
  refine (steep_laws (b := b) h' order hl hΛ s0 s1).trans (le_of_eq ?_)
  rw [squaresAt, squaresAt]
  simp only [Function.comp, Equiv.apply_symm_apply]
  exact σ.sum_comp fun i => w i * (chance (u k) (u i) b l s - p i) ^ 2

end Steep

/-! ## Theorem 41a, part 2: laws far out in `b` -/

section Out

variable {v u b l s Λ B : ℝ}

/-- `G (B - Λ N(1)⁺)`, and 0 if `u ≥ 1`. -/
noncomputable def lowFar (v u Λ B : ℝ) : ℝ := if u < 1 then G (B - Λ * max 0 (N v u 1)) else 0

/-- `G (-B + Λ (-N(1))⁺)`. For `u ≥ 1` `N(1)` is infinite, so that `(-N(1))⁺` is 0. -/
noncomputable def highFar (v u Λ B : ℝ) : ℝ := G (-B + Λ * if u < 1 then max 0 (-N v u 1) else 0)

lemma length_most (hv : 0 ≤ v) (hv1 : v < 1) (hu : 0 ≤ u) (hu1 : u < 1) (s1 : s ≤ 1) : N v u s ≤ max 0 (N v u 1) ∧ -N v u s ≤ max 0 (-N v u 1) := by
  rcases s1.eq_or_lt with rfl | s1
  · exact ⟨le_max_right _ _, le_max_right _ _⟩
  rcases lt_trichotomy v u with q | rfl | q
  · obtain ⟨⟨a, c⟩, -⟩ := N_rises hv q s1 (by linarith)
    exact ⟨c.le.trans (le_max_right _ _), (by linarith : -N v u s ≤ 0).trans (le_max_left _ _)⟩
  · simp [N_same]
  · obtain ⟨⟨a, c⟩, -⟩ := N_falls hu q s1 (by linarith)
    exact ⟨a.le.trans (le_max_left _ _), (neg_le_neg c.le).trans (le_max_right _ _)⟩

/-- **Theorem 41a, part 2, for one chance**: where `λ ≤ Λ` and `b ≥ B`, `F ≥ G (B - Λ N(1)⁺)`, or 0 if `u ≥ 1`. -/
theorem chance_far_above (hv : 0 ≤ v) (hv1 : v < 1) (hu : 0 ≤ u) (hl : 0 ≤ l) (hΛ : l ≤ Λ) (s1 : s ≤ 1) (hB : B ≤ b) :
    lowFar v u Λ B ≤ chance v u b l s := by
  rw [lowFar]
  split_ifs with hu1
  · rw [chance_in ((mul_le_of_le_one_left hu s1).trans_lt hu1)]
    refine G_mono.monotone ?_
    have a := mul_le_mul_of_nonneg_left (length_most hv hv1 hu hu1 s1).1 hl
    have c := mul_le_mul_of_nonneg_right hΛ (le_max_left 0 (N v u 1))
    linarith
  · exact chance_from_zero

/-- **The same for small `b`**: where `λ ≤ Λ` and `b ≤ -B`, `F ≤ G (-B + Λ (-N(1))⁺)`. -/
theorem chance_far_below (hv : 0 ≤ v) (hv1 : v < 1) (hu : 0 ≤ u) (hl : 0 ≤ l) (hΛ : l ≤ Λ) (s0 : 0 ≤ s) (s1 : s ≤ 1) (hB : b ≤ -B) :
    chance v u b l s ≤ highFar v u Λ B := by
  rw [highFar]
  rcases lt_or_ge (s * u) 1 with q | q
  · rw [chance_in q]
    refine G_mono.monotone ?_
    split_ifs with hu1
    · have a := mul_le_mul_of_nonneg_left (length_most hv hv1 hu hu1 s1).2 hl
      have c := mul_le_mul_of_nonneg_right hΛ (le_max_left 0 (-N v u 1))
      linarith
    · have n : 0 ≤ N v u s := by
        have := log_hazard_rises (b := 0) (l := 1) (Λ := 0) ((mul_le_of_le_one_left hv s1).trans_lt hv1) hv (hv1.le.trans (not_lt.mp hu1)) s0 q zero_le_one zero_le_one
        rw [N_same] at this; linarith
      have := mul_nonneg hl n
      linarith
  · rw [chance_out q]; exact (G_pos _).le

variable {ι : Type*} [Fintype ι] {w p : ι → ℝ} {k : ι}

/-- **Theorem 41a, part 2, for large `b`**: at a member with `λ ≤ Λ` and `b ≥ B`, and at a law of a side, `S` is at least `Σ w i (G (B - Λ N i(1)⁺) - p i)⁺ ^ 2`. -/
theorem squares_far_above {u : ι → ℝ} (h : Shares u w p k) (hl : 0 ≤ l) (hΛ : l ≤ Λ) (s1 : s ≤ 1) (hB : B ≤ b) :
    ∑ i, w i * max 0 (lowFar (u k) (u i) Λ B - p i) ^ 2 ≤ squaresAt u w p k b l s :=
  Finset.sum_le_sum fun i _ => square_under (h.weight i).le (chance_far_above (h.nonneg k) h.pivot (h.nonneg i) hl hΛ s1 hB)

/-- **Theorem 41a, part 2, for small `b`**: at a member with `λ ≤ Λ` and `b ≤ -B`, and at a law of a side, `S` is at least `Σ w i (p i - G (-B + Λ (-N i(1))⁺))⁺ ^ 2`. -/
theorem squares_far_below {u : ι → ℝ} (h : Shares u w p k) (hl : 0 ≤ l) (hΛ : l ≤ Λ) (s0 : 0 ≤ s) (s1 : s ≤ 1) (hB : b ≤ -B) :
    ∑ i, w i * max 0 (p i - highFar (u k) (u i) Λ B) ^ 2 ≤ squaresAt u w p k b l s :=
  Finset.sum_le_sum fun i _ => square_over (h.weight i).le (chance_far_below (h.nonneg k) h.pivot (h.nonneg i) hl hΛ s0 s1 hB)

end Out

end Surpyval.MeasureOffsetSquares
