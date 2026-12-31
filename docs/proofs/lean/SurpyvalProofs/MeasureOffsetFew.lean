import SurpyvalProofs.MeasureOffsetPieces

/-!
# The product of spacings of a Weibull with an offset, where failures are known at one later age only

The cases that `docs/proofs/other_measures.rst` leaves open after Theorem 12: the failures at known ages are at one age `x` after `t0`, and perhaps one at `t0`, the first age by which some unit is
known to have failed. No gap between two failures is then after `t0`.

Hold the chance `F(t0)` to fail by `t0` and the chance `F(x)` to fail by `x`, and move the offset. As it falls the chance to fail by an age between the two falls, and by an age before `t0` or after
`x` it rises (`way_share_rises`); the density at `x` rises. So

* a row of one of the kinds in `Level` does not feel the offset. If all are of these kinds each offset is as good as any other (`level_same`, `offset_spacings_level`);
* a row of one of the kinds in `Farther` is better the farther off the offset is. If all are of these kinds or level, and one or more is of these, or two units or more failed at `x`, there is no
  best answer: a farther offset is always better (`offset_spacings_farther`);
* a row of one of the kinds in `Nearer` is better the nearer to `t0` the offset is, and one of the kinds in `Early` up to an age before `t0`. If all are of these kinds or level, one or more is of
  the kind `Nearer`, and one unit failed at `x`, there is no best answer either (`offset_spacings_nearer`).

For failures alone this settles what is left: with one failure at each of two ages each offset has a best answer, all equally good (`offset_spacings_two_failures`), and with one at the first and
two or more at the second there is none (a case of `offset_spacings_farther`).

Not settled: rows of the kinds `Farther` and `Nearer` (or `Early`) in one data set, and a unit that failed between an age before `t0` and one after `x`, which pull both ways; and data without any
failure at a known age after `t0`.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffset

/-! ## How the places move with the offset -/

/-- `(1 + u) log (1 + u) / u` rises. -/
lemma bow_rises {u v : ℝ} (hu : 0 < u) (huv : u < v) : (1 + u) * log (1 + u) / u < (1 + v) * log (1 + v) / v := by
  have k := strictConvexOn_mul_log.secant_strict_mono (a := 1) (x := 1 + u) (y := 1 + v) (by simp) (by simp only [mem_Ici]; linarith) (by simp only [mem_Ici]; linarith) (by linarith) (by linarith) (by linarith)
  simpa using k

section Shares

variable {d e s s' : ℝ}

lemma farAge_pos (hs : 0 ≤ s) (hd : 0 < d) : 0 < farAge s d := lt_of_lt_of_le (by positivity) (farAge_ge hs hd.le)

lemma farAge_log (hs : 0 < s) (d : ℝ) : farAge s d = log (1 + s * d) / s := by unfold farAge; rw [ite_eq_right hs.ne']

/-- The share of the way from `t0` to `t0 + e` that is behind at `t0 + d`, on the log scale, rises with `s`: the nearer the offset, the larger. -/
lemma way_share_rises (hd : 0 < d) (hde : d < e) : StrictMonoOn (fun s => farAge s d / farAge s e) (Ici 0) := by
  have he : 0 < e := hd.trans hde
  have ahead : ∀ {s x : ℝ}, 0 ≤ s → 0 < x → 0 < 1 + s * x := fun hs hx => by positivity
  have der : ∀ s, 0 ≤ s → HasDerivAt (fun s => farAge s d / farAge s e) ((farAge1 s d * farAge s e - farAge s d * farAge1 s e) / farAge s e ^ 2) s := fun s hs =>
    (farAge_deriv (ahead hs hd)).div (farAge_deriv (ahead hs he)) (farAge_pos hs he).ne'
  refine strictMonoOn_of_deriv_pos (convex_Ici 0) (fun s hs => (der s hs).continuousAt.continuousWithinAt) fun s hs => ?_
  rw [interior_Ici] at hs
  have hs : 0 < s := hs
  have h1 := ahead hs.le hd
  have h2 := ahead hs.le he
  -- the slope of `y` in `s`, from its own formula
  have slope : ∀ x, 0 < 1 + s * x → farAge1 s x = (x / (1 + s * x) - farAge s x) / s := fun x hx => by
    have d1 : HasDerivAt (fun s : ℝ => 1 + s * x) x s := by simpa using ((hasDerivAt_id s).mul_const x).const_add 1
    have d2 := (d1.log hx.ne').div (hasDerivAt_id s) hs.ne'
    have ev : (fun s => farAge s x) =ᶠ[𝓝 s] ((fun s => log (1 + s * x)) / id) := by
      filter_upwards [lt_mem_nhds hs] with r hr using farAge_log hr x
    have := (farAge_deriv hx).unique (d2.congr_of_eventuallyEq ev)
    rw [show farAge1 s x = -(x ^ 2 * rayMean 1 (s * x)) from rfl, this, farAge_log hs]
    simp only [id]; field_simp
  rw [(der s hs.le).deriv, slope d h1, slope e h2]
  refine div_pos ?_ (pow_pos (farAge_pos hs.le he) 2)
  have k := bow_rises (mul_pos hs hd) (mul_lt_mul_of_pos_left hde hs)
  rw [div_lt_div_iff₀ (mul_pos hs hd) (mul_pos hs he)] at k
  have e1 : (d / (1 + s * d) - farAge s d) / s * farAge s e - farAge s d * ((e / (1 + s * e) - farAge s e) / s) =
      ((1 + s * e) * log (1 + s * e) * (s * d) - (1 + s * d) * log (1 + s * d) * (s * e)) / (s ^ 3 * ((1 + s * d) * (1 + s * e))) := by
    rw [farAge_log hs, farAge_log hs]; field_simp; ring
  rw [e1]
  exact div_pos (by linarith) (by positivity)

end Shares

/-- The shape's part in the chart around `t0`, for the places `A` of `t0` and `B` of `x`. -/
noncomputable def shapeFor (t0 x s A B : ℝ) : ℝ := (B - A) / farAge s (x - t0)

variable {t0 x s s' A B t : ℝ}

section Hold

variable (hx : t0 < x) (hs : 0 ≤ s) (hs' : s < s') (hAB : A < B)
include hx hs hAB

lemma shapeFor_pos : 0 < shapeFor t0 x s A B := div_pos (sub_pos.mpr hAB) (farAge_pos hs (sub_pos.mpr hx))

omit hx hs hAB in
lemma cum_first (hs : 0 ≤ s) : farCum t0 s A (shapeFor t0 x s A B) t0 = exp A := by rw [farCum_later hs le_rfl, sub_self, farAge_zero, mul_zero, add_zero]

omit hAB in
lemma cum_second : farCum t0 s A (shapeFor t0 x s A B) x = exp B := by
  rw [farCum_later hs hx.le, shapeFor, div_mul_cancel₀ _ (farAge_pos hs (sub_pos.mpr hx)).ne']; congr 1; ring

include hs'

omit hx in
/-- Between `t0` and `x` a nearer offset has a higher chance to fail by the age. -/
lemma cum_between (h1 : t0 < t) (h2 : t < x) : farCum t0 s A (shapeFor t0 x s A B) t < farCum t0 s' A (shapeFor t0 x s' A B) t := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  rw [farCum_later hs h1.le, farCum_later h0' h1.le]
  refine exp_lt_exp.mpr (add_lt_add_right ?_ A)
  have k := way_share_rises (sub_pos.mpr h1) (sub_lt_sub_right h2 t0) (mem_Ici.mpr hs) (mem_Ici.mpr h0') hs'
  have e : ∀ s, shapeFor t0 x s A B * farAge s (t - t0) = (B - A) * (farAge s (t - t0) / farAge s (x - t0)) := fun s => by unfold shapeFor; ring
  rw [e, e]
  exact mul_lt_mul_of_pos_left k (sub_pos.mpr hAB)

/-- After `x` a lower one. -/
lemma cum_after (h2 : x < t) : farCum t0 s' A (shapeFor t0 x s' A B) t < farCum t0 s A (shapeFor t0 x s A B) t := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  have ht : t0 < t := hx.trans h2
  rw [farCum_later hs ht.le, farCum_later h0' ht.le]
  refine exp_lt_exp.mpr (add_lt_add_right ?_ A)
  have k := way_share_rises (sub_pos.mpr hx) (sub_lt_sub_right h2 t0) (mem_Ici.mpr hs) (mem_Ici.mpr h0') hs'
  have p1 := farAge_pos hs (sub_pos.mpr hx)
  have p2 := farAge_pos h0' (sub_pos.mpr hx)
  have p3 := farAge_pos hs (sub_pos.mpr ht)
  have p4 := farAge_pos h0' (sub_pos.mpr ht)
  simp only at k
  rw [div_lt_div_iff₀ p3 p4] at k
  unfold shapeFor
  rw [div_mul_eq_mul_div, div_mul_eq_mul_div, div_lt_div_iff₀ p2 p1, mul_assoc, mul_assoc]
  exact mul_lt_mul_of_pos_left (by linarith) (sub_pos.mpr hAB)

/-- Before `t0` a lower one, and none from where the offset has passed the age; but for ages that the farther offset has passed already. -/
lemma cum_before (h1 : t < t0) : farCum t0 s' A (shapeFor t0 x s' A B) t ≤ farCum t0 s A (shapeFor t0 x s A B) t ∧
    (0 < 1 + s * (t - t0) → farCum t0 s' A (shapeFor t0 x s' A B) t < farCum t0 s A (shapeFor t0 x s A B) t) := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  have strict : 0 < 1 + s * (t - t0) → farCum t0 s' A (shapeFor t0 x s' A B) t < farCum t0 s A (shapeFor t0 x s A B) t := fun k => by
    by_cases k' : 0 < 1 + s' * (t - t0)
    · unfold farCum
      rw [ite_eq_left k, ite_eq_left k']
      refine exp_lt_exp.mpr (add_lt_add_right ?_ A)
      -- the way back to the age grows, that on to `x` falls
      have g1 : farAge s' (t - t0) ≤ farAge s (t - t0) := (farAge_range k k' (right_mem_Icc.mpr hs'.le)).2
      have g2 : farAge s (t - t0) < 0 := by have := farAge_lt hs k (show t - t0 < 0 by linarith); rwa [farAge_zero] at this
      have g3 : farAge s' (x - t0) < farAge s (x - t0) := by
        have h3 : ∀ {r : ℝ}, 0 ≤ r → 0 < 1 + r * (x - t0) := fun hr => by have := mul_nonneg hr (sub_pos.mpr hx).le; linarith
        have mono : StrictAntiOn (fun r => farAge r (x - t0)) (Ici 0) := by
          refine strictAntiOn_of_deriv_neg (convex_Ici 0) (fun r hr => (farAge_deriv (h3 hr)).continuousAt.continuousWithinAt) fun r hr => ?_
          have hr' : 0 ≤ r := interior_subset hr
          rw [(farAge_deriv (h3 hr')).deriv]
          have := rayMean_pos (t := r * (x - t0)) (by linarith [h3 hr']) 1
          have := pow_pos (sub_pos.mpr hx) 2
          exact neg_neg_of_pos (by positivity)
        exact mono (mem_Ici.mpr hs) (mem_Ici.mpr h0') hs'
      have p1 := farAge_pos hs (sub_pos.mpr hx)
      have p2 := farAge_pos h0' (sub_pos.mpr hx)
      have g4 : shapeFor t0 x s A B < shapeFor t0 x s' A B := div_lt_div_of_pos_left (sub_pos.mpr hAB) p2 g3
      have g5 := shapeFor_pos (B := B) hx hs hAB
      nlinarith
    · have : farCum t0 s' A (shapeFor t0 x s' A B) t = 0 := by unfold farCum; rw [ite_eq_right k']
      rw [this]; unfold farCum; rw [ite_eq_left k]; exact exp_pos _
  refine ⟨?_, strict⟩
  by_cases k : 0 < 1 + s * (t - t0)
  · exact (strict k).le
  · have k' : ¬0 < 1 + s' * (t - t0) := fun h => k (earlier_ahead hs hs'.le h)
    unfold farCum
    rw [ite_eq_right k, ite_eq_right k']

/-- The slope of the place at `x` falls as the offset comes nearer. -/
lemma slope_second : shapeFor t0 x s' A B / (1 + s' * (x - t0)) < shapeFor t0 x s A B / (1 + s * (x - t0)) := by
  have h0' : 0 < s' := hs.trans_lt hs'
  have hd := sub_pos.mpr hx
  set d := x - t0 with hd'
  have q1 : 0 < 1 + s * d := by positivity
  have q2 : 0 < 1 + s' * d := by positivity
  have p1 := farAge_pos hs hd
  have p2 := farAge_pos h0'.le hd
  have key : (1 + s * d) * farAge s d < (1 + s' * d) * farAge s' d := by
    rcases hs.eq_or_lt with h | h
    · rw [← h]
      have k := one_sub_inv_le_log_of_pos q2
      have k2 : s' * d / (1 + s' * d) < log (1 + s' * d) := by
        have := log_lt_sub_one_of_pos (inv_pos.mpr q2) (by intro h; rw [inv_eq_one] at h; have : 0 < s' * d := by positivity
                                                           linarith)
        rw [log_inv] at this
        have e : s' * d / (1 + s' * d) = 1 - (1 + s' * d)⁻¹ := by field_simp; ring
        rw [e]; linarith
      rw [div_lt_iff₀ q2] at k2
      have e0 : farAge 0 d = d := by simp [farAge]
      rw [zero_mul, add_zero, one_mul, e0, farAge_log h0', mul_div_assoc', lt_div_iff₀ h0']
      linarith
    · have k := bow_rises (mul_pos h hd) (mul_lt_mul_of_pos_right hs' hd)
      rw [farAge_log h, farAge_log h0', mul_div_assoc', mul_div_assoc']
      have e : ∀ r, 0 < r → (1 + r * d) * log (1 + r * d) / r = d * ((1 + r * d) * log (1 + r * d) / (r * d)) := fun r hr => by field_simp
      rw [e s h, e s' h0']
      exact mul_lt_mul_of_pos_left k hd
  unfold shapeFor
  rw [div_div, div_div]
  refine div_lt_div_of_pos_left (sub_pos.mpr hAB) (by positivity) (by linarith)

end Hold

/-! ## The kinds of rows -/

/-- Rows that say something of the chances to fail by `t0` and by `x` only. -/
def Level (t0 x : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .failedAt _ => False
  | .running t => t = t0 ∨ t = x
  | .failedBy t => t = t0 ∨ t = x
  | .failedBetween p q => p = t0 ∧ q = x

/-- Rows that are better the farther off the offset is: a failure at `x` (beside the one that has the gap before it), a unit still running between `t0` and `x`, and one found failed after `x`, or
between `t0` and an age after `x`. -/
def Farther (t0 x : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .failedAt t => t = x
  | .running t => t0 < t ∧ t < x
  | .failedBy t => x < t
  | .failedBetween p q => p = t0 ∧ x < q

/-- Rows that are better the nearer the offset is: a unit still running after `x`, and one found failed by an age between `t0` and `x`, perhaps after one that is not after `t0`. -/
def Nearer (t0 x : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .failedAt _ => False
  | .running t => x < t
  | .failedBy t => t0 < t ∧ t < x
  | .failedBetween p q => p ≤ t0 ∧ t0 < q ∧ q < x

/-- Rows that are better the nearer the offset is up to an age before `t0`, and from there on the same: a unit still running at that age, and one that failed between it and `t0`, or it and `x`. -/
def Early (t0 x : ℝ) (row : OffsetRow) : Prop :=
  match row.seen with
  | .running t => t < t0
  | .failedBetween p q => p < t0 ∧ (q = t0 ∨ q = x)
  | _ => False

section Rows

variable (hx : t0 < x) (hs : 0 ≤ s) (hs' : s < s') (hAB : A < B)
include hx hs hs' hAB

omit hAB in
lemma adds_level {row : OffsetRow} (hl : row.l = ⊥) (k : Level t0 x row) : adds t0 s A (shapeFor t0 x s A B) row = adds t0 s' A (shapeFor t0 x s' A B) row := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  have a1 := (cum_first (t0 := t0) (x := x) (A := A) (B := B) hs).trans (cum_first (t0 := t0) (x := x) (A := A) (B := B) h0').symm
  have a2 := (cum_second (A := A) (B := B) hx hs).trans (cum_second (A := A) (B := B) hx h0').symm
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = ⊥ := hl
  unfold Level at k
  unfold adds OffsetRow.value
  cases seen with
  | failedAt t => exact k.elim
  | running t => rcases k with rfl | rfl <;> simp only [since, entryHaz, sub_zero, a1, a2]
  | failedBy t => rcases k with rfl | rfl <;> simp only [since, entryHaz, sub_zero, a1, a2]
  | failedBetween p q => obtain ⟨rfl, rfl⟩ := k; simp only [since, entryHaz, sub_zero, a1, a2]

omit hx hs hs' hAB in
/-- A chance between two places rises as the first cumulative hazard falls and the second rises. -/
lemma log_chance_lt {u v u' v' : ℝ} (h1 : u' ≤ u) (h2 : v ≤ v') (h : u' < u ∨ v < v') (huv : u < v) : log (exp (-u) - exp (-v)) < log (exp (-u') - exp (-v')) := by
  have k1 : exp (-v) < exp (-u) := exp_lt_exp.mpr (by linarith)
  have k2 : exp (-u) ≤ exp (-u') := exp_le_exp.mpr (by linarith)
  have k3 : exp (-v') ≤ exp (-v) := exp_le_exp.mpr (by linarith)
  refine log_lt_log (by linarith) ?_
  rcases h with h | h
  · have := exp_lt_exp.mpr (neg_lt_neg h); linarith
  · have := exp_lt_exp.mpr (neg_lt_neg h); linarith

lemma adds_farther {row : OffsetRow} (hr : row.Legal) (hl : row.l = ⊥) (k : Farther t0 x row) : adds t0 s' A (shapeFor t0 x s' A B) row < adds t0 s A (shapeFor t0 x s A B) row := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  have a1 := (cum_first (t0 := t0) (x := x) (A := A) (B := B) hs)
  have a1' := (cum_first (t0 := t0) (x := x) (A := A) (B := B) h0')
  have a2 := (cum_second (A := A) (B := B) hx hs)
  have a2' := (cum_second (A := A) (B := B) hx h0')
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = ⊥ := hl
  have hn : 0 < n := hr.1
  unfold Farther at k
  unfold adds OffsetRow.value
  cases seen with
  | failedAt t =>
    obtain rfl : t = x := k
    simp only [since, entryHaz, sub_zero, a2, a2']
    refine mul_lt_mul_of_pos_left ?_ hn
    have p := shapeFor_pos (B := B) hx hs hAB
    have p' := shapeFor_pos (B := B) hx h0' hAB
    have q : 0 < 1 + s * (t - t0) := by have := mul_nonneg hs (sub_pos.mpr hx).le; linarith
    have q' : 0 < 1 + s' * (t - t0) := by have := mul_nonneg h0' (sub_pos.mpr hx).le; linarith
    have e : ∀ r, 0 ≤ r → shapeFor t0 t r A B * farAge r (t - t0) = B - A := fun r hr => div_mul_cancel₀ _ (farAge_pos hr (sub_pos.mpr hx)).ne'
    have k := log_lt_log (div_pos p' q') (slope_second hx hs hs' hAB)
    rw [log_div p'.ne' q'.ne', log_div p.ne' q.ne'] at k
    simp only [farHaz, e s hs, e s' h0']
    linarith
  | running t =>
    simp only [since, entryHaz, sub_zero]
    exact mul_lt_mul_of_pos_left (neg_lt_neg (cum_between hs hs' hAB k.1 k.2)) hn
  | failedBy t =>
    simp only [since, entryHaz, sub_zero]
    have h1 := cum_after hx hs hs' hAB k
    have h2 := log_chance_lt (u := 0) (u' := 0) le_rfl h1.le (Or.inr h1) (by rw [farCum_later h0' (hx.trans k).le]; exact exp_pos _)
    rw [neg_zero, exp_zero] at h2
    exact mul_lt_mul_of_pos_left h2 hn
  | failedBetween p q =>
    obtain ⟨rfl, k⟩ := k
    simp only [since, entryHaz, sub_zero, a1, a1']
    have h1 := cum_after hx hs hs' hAB k
    have h3 := farCum_lt (t0 := p) (a := A) h0' (shapeFor_pos (B := B) hx h0' hAB) (hx.trans k) (hx.trans k).le
    rw [a1'] at h3
    exact mul_lt_mul_of_pos_left (log_chance_lt le_rfl h1.le (Or.inr h1) h3) hn

lemma adds_nearer {row : OffsetRow} (hr : row.Legal) (hl : row.l = ⊥) (k : Nearer t0 x row) : adds t0 s A (shapeFor t0 x s A B) row < adds t0 s' A (shapeFor t0 x s' A B) row := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  have a1 := (cum_first (t0 := t0) (x := x) (A := A) (B := B) hs)
  have a1' := (cum_first (t0 := t0) (x := x) (A := A) (B := B) h0')
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = ⊥ := hl
  have hn : 0 < n := hr.1
  unfold Nearer at k
  unfold adds OffsetRow.value
  cases seen with
  | failedAt t => exact k.elim
  | running t =>
    simp only [since, entryHaz, sub_zero]
    exact mul_lt_mul_of_pos_left (neg_lt_neg (cum_after hx hs hs' hAB k)) hn
  | failedBy t =>
    simp only [since, entryHaz, sub_zero]
    have h1 := cum_between hs hs' hAB k.1 k.2
    have h2 := log_chance_lt (u := 0) (u' := 0) le_rfl h1.le (Or.inr h1) (by rw [farCum_later hs k.1.le]; exact exp_pos _)
    rw [neg_zero, exp_zero] at h2
    exact mul_lt_mul_of_pos_left h2 hn
  | failedBetween p q =>
    obtain ⟨k1, k2, k3⟩ := k
    simp only [since, entryHaz, sub_zero]
    have h1 := cum_between hs hs' hAB k2 k3
    have h2 : farCum t0 s' A (shapeFor t0 x s' A B) p ≤ farCum t0 s A (shapeFor t0 x s A B) p := by
      rcases k1.eq_or_lt with rfl | k1
      · rw [a1, a1']
      · exact (cum_before hx hs hs' hAB k1).1
    exact mul_lt_mul_of_pos_left (log_chance_lt h2 h1.le (Or.inr h1) (farCum_lt hs (shapeFor_pos (B := B) hx hs hAB) (k1.trans_lt k2) k2.le)) hn

lemma adds_early {row : OffsetRow} (hr : row.Legal) (hl : row.l = ⊥) (k : Early t0 x row) : adds t0 s A (shapeFor t0 x s A B) row ≤ adds t0 s' A (shapeFor t0 x s' A B) row := by
  have h0' : 0 ≤ s' := hs.trans hs'.le
  have a1 := (cum_first (t0 := t0) (x := x) (A := A) (B := B) hs).trans (cum_first (t0 := t0) (x := x) (A := A) (B := B) h0').symm
  have a2 := (cum_second (A := A) (B := B) hx hs).trans (cum_second (A := A) (B := B) hx h0').symm
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = ⊥ := hl
  have hn : 0 < n := hr.1
  unfold Early at k
  unfold adds OffsetRow.value
  cases seen with
  | failedAt t => exact k.elim
  | failedBy t => exact k.elim
  | running t =>
    simp only [since, entryHaz, sub_zero]
    exact mul_le_mul_of_nonneg_left (neg_le_neg (cum_before hx hs hs' hAB k).1) hn.le
  | failedBetween p q =>
    obtain ⟨k1, k2⟩ := k
    simp only [since, entryHaz, sub_zero]
    have h1 := (cum_before hx hs hs' hAB k1).1
    have h2 : farCum t0 s A (shapeFor t0 x s A B) q = farCum t0 s' A (shapeFor t0 x s' A B) q := by rcases k2 with rfl | rfl; exacts [a1, a2]
    have h3 : t0 ≤ q := by rcases k2 with rfl | rfl; exacts [le_rfl, hx.le]
    have h4 := farCum_lt (t0 := t0) (a := A) hs (shapeFor_pos (B := B) hx hs hAB) (k1.trans_le h3) h3
    rcases h1.eq_or_lt with h | h
    · rw [h, h2]
    · exact (mul_lt_mul_of_pos_left (log_chance_lt h1 h2.le (Or.inl h) h4) hn).le

end Rows

/-! ## All the rows -/

section Sums

variable {rows : List OffsetRow} (H : OffsetData rows t0) (hl : ∀ row ∈ rows, row.l = ⊥) (hx : t0 < x) (hs : 0 ≤ s) (hs' : s < s') (hAB : A < B)
include hl hx hs hs' hAB

omit hAB in
/-- With rows that do not feel the offset, the log-likelihood is the same at every offset, with the two chances held. -/
theorem level_same (all : ∀ row ∈ rows, Level t0 x row) : farLogLik rows t0 s A (shapeFor t0 x s A B) = farLogLik rows t0 s' A (shapeFor t0 x s' A B) :=
  congrArg List.sum (List.map_congr_left fun row hr => adds_level hx hs hs' (hl row hr) (all row hr))

include H

/-- With rows of the kinds `Level` and `Farther`, and one or more of the latter, a farther offset is better. -/
theorem farther_better (all : ∀ row ∈ rows, Level t0 x row ∨ Farther t0 x row) (one : ∃ row ∈ rows, Farther t0 x row) :
    farLogLik rows t0 s' A (shapeFor t0 x s' A B) < farLogLik rows t0 s A (shapeFor t0 x s A B) := by
  obtain ⟨r1, h1, k1⟩ := one
  refine List.sum_lt_sum _ _ (fun row hr => ?_) ⟨r1, h1, adds_farther hx hs hs' hAB (H.legal r1 h1) (hl r1 h1) k1⟩
  rcases all row hr with k | k
  · exact (adds_level hx hs hs' (hl row hr) k).ge
  · exact (adds_farther hx hs hs' hAB (H.legal row hr) (hl row hr) k).le

/-- With rows of the kinds `Level`, `Early` and `Nearer`, and one or more of the last, a nearer offset is better. -/
theorem nearer_better (all : ∀ row ∈ rows, Level t0 x row ∨ Early t0 x row ∨ Nearer t0 x row) (one : ∃ row ∈ rows, Nearer t0 x row) :
    farLogLik rows t0 s A (shapeFor t0 x s A B) < farLogLik rows t0 s' A (shapeFor t0 x s' A B) := by
  obtain ⟨r1, h1, k1⟩ := one
  refine List.sum_lt_sum _ _ (fun row hr => ?_) ⟨r1, h1, adds_nearer hx hs hs' hAB (H.legal r1 h1) (hl r1 h1) k1⟩
  rcases all row hr with k | k | k
  · exact (adds_level hx hs hs' (hl row hr) k).le
  · exact adds_early hx hs hs' hAB (H.legal row hr) (hl row hr) k
  · exact (adds_nearer hx hs hs' hAB (H.legal row hr) (hl row hr) k).le

end Sums

/-- Each Weibull with an offset before `t0` is one `s > 0` with the places `A < B` of `t0` and `x`. -/
lemma by_places {rows : List OffsetRow} (H : OffsetData rows t0) (hx : t0 < x) {g α β : ℝ} (hg : g < t0) (ha : 0 < α) (hb : 0 < β) :
    ∃ s A B, 0 < s ∧ A < B ∧ offsetLogLik rows g α β = farLogLik rows t0 s A (shapeFor t0 x s A B) := by
  have hs : 0 < 1 / (t0 - g) := one_div_pos.mpr (sub_pos.mpr hg)
  have p := farAge_pos hs.le (sub_pos.mpr hx)
  have q : 0 < β * (1 / (t0 - g)) := mul_pos hb hs
  refine ⟨1 / (t0 - g), -(β * log (1 / (t0 - g) * α)), -(β * log (1 / (t0 - g) * α)) + β * (1 / (t0 - g)) * farAge (1 / (t0 - g)) (x - t0), hs, by linarith [mul_pos q p], ?_⟩
  have e : shapeFor t0 x (1 / (t0 - g)) (-(β * log (1 / (t0 - g) * α))) (-(β * log (1 / (t0 - g) * α)) + β * (1 / (t0 - g)) * farAge (1 / (t0 - g)) (x - t0)) = β * (1 / (t0 - g)) := by
    unfold shapeFor; rw [add_sub_cancel_left, mul_div_cancel_right₀ _ p.ne']
  rw [e, ← offset_is_far H hs ha hb, one_div_one_div, sub_sub_cancel]

/-- And back. -/
lemma places_are {rows : List OffsetRow} (H : OffsetData rows t0) (hx : t0 < x) (hs : 0 < s) (hAB : A < B) :
    ∃ g α β, g < t0 ∧ 0 < α ∧ 0 < β ∧ offsetLogLik rows g α β = farLogLik rows t0 s A (shapeFor t0 x s A B) := by
  have p := shapeFor_pos (B := B) hx hs.le hAB
  exact ⟨t0 - 1 / s, _, _, by have := one_div_pos.mpr hs; linarith, farScale_pos hs _ _, div_pos p hs, (far_is_offset H hs p).symm⟩

/-! ## The data -/

/-- Failures at known ages are at `x`, after `t0`, and perhaps one at `t0`. -/
structure OneLater (data : List OffsetRow) (t0 x : ℝ) : Prop where
  plain : PlainRows data
  first : FirstKnown data t0
  after : t0 < x
  mem : x ∈ failureAges data
  only : ∀ y ∈ failureAges data, y = t0 ∨ y = x
  noTie : ¬TiedFirst data t0

variable {data : List OffsetRow}

/-- Then the made-up rows are the other rows, the tied failures at `x` but one, and rows of the kind `Level`. -/
lemma madeRows_kinds (O : OneLater data t0 x) {row : OffsetRow} (hr : row ∈ madeRows data) :
    Level t0 x row ∨ (row.seen = .failedAt x ∧ 1 < failuresAt data x) ∨ row ∈ otherRows data := by
  rcases mem_madeRows.mp hr with ⟨y, hy, rfl | hr⟩ | hr | hr
  · left
    unfold gapUnit Level
    cases e : previous data y with
    | bot => exact O.only y hy
    | coe p =>
      have h1 := previous_lt (rows := data) (x := y)
      rw [e] at h1
      have h1 := WithBot.coe_lt_coe.mp h1
      have h2 := previous_mem e
      rcases O.only p h2 with rfl | rfl <;> rcases O.only y hy with rfl | rfl
      · exact absurd h1 (lt_irrefl _)
      · exact ⟨rfl, rfl⟩
      · exact absurd h1 (not_lt.mpr O.after.le)
      · exact absurd h1 (lt_irrefl _)
  · obtain ⟨k, rfl⟩ := mem_tiedUnits.mp hr
    rcases O.only y hy with rfl | rfl
    · exact absurd ⟨hy, k⟩ O.noTie
    · exact Or.inr (Or.inl ⟨rfl, k⟩)
  · obtain ⟨k, rfl⟩ := mem_lastUnit.mp hr
    exact Or.inl (O.only _ (Finset.max'_mem _ k))
  · exact Or.inr (Or.inr hr)

lemma madeRows_data (O : OneLater data t0 x) : OffsetData (madeRows data) t0 ∧ ∀ row ∈ madeRows data, row.l = ⊥ :=
  ⟨⟨fun row hr => (madeRows_legal O.plain row hr).1, fun row hr => (madeRows_legal O.plain row hr).2.2, (madeRows_first O.first).1⟩, fun row hr => (madeRows_legal O.plain row hr).2.1⟩

/-- **No best answer: a farther offset is always better.** One failure or more at one later age `x`, and every other row of the kinds `Level` and `Farther`; and two units or more failed at `x`, or
some row is of the kind `Farther`. -/
theorem offset_spacings_farther (O : OneLater data t0 x) (all : ∀ row ∈ otherRows data, Level t0 x row ∨ Farther t0 x row)
    (one : 1 < failuresAt data x ∨ ∃ row ∈ otherRows data, Farther t0 x row) : ¬∃ gamma alpha beta, IsBestOffsetSpacings data t0 gamma alpha beta := by
  obtain ⟨H, hl⟩ := madeRows_data O
  rintro ⟨g, α, β, ⟨hg, ha, hb⟩, best⟩
  obtain ⟨s, A, B, hs, hAB, e⟩ := by_places H O.after hg ha hb
  obtain ⟨g', α', β', hg', ha', hb', e'⟩ := places_are H O.after (half_pos hs) hAB
  have k := farther_better H hl O.after (half_pos hs).le (half_lt_self hs) hAB (fun row hr => by
    rcases madeRows_kinds O hr with k | ⟨k, -⟩ | k
    · exact Or.inl k
    · right; unfold Farther; rw [k]
    · exact all row k) (by
    rcases one with k | ⟨row, hr, k⟩
    · exact ⟨_, mem_madeRows.mpr (Or.inl ⟨x, O.mem, Or.inr (mem_tiedUnits.mpr ⟨k, rfl⟩)⟩), rfl⟩
    · exact ⟨row, mem_madeRows.mpr (Or.inr (Or.inr hr)), k⟩)
  have b := best g' α' β' hg' ha' hb'
  rw [offsetSpacings_is O.plain, offsetSpacings_is O.plain, e, e'] at b
  linarith

/-- **No best answer: a nearer offset is always better.** One failure at one later age `x`, and every other row of the kinds `Level`, `Early` and `Nearer`, with one or more of the last. -/
theorem offset_spacings_nearer (O : OneLater data t0 x) (single : failuresAt data x = 1) (all : ∀ row ∈ otherRows data, Level t0 x row ∨ Early t0 x row ∨ Nearer t0 x row)
    (one : ∃ row ∈ otherRows data, Nearer t0 x row) : ¬∃ gamma alpha beta, IsBestOffsetSpacings data t0 gamma alpha beta := by
  obtain ⟨H, hl⟩ := madeRows_data O
  rintro ⟨g, α, β, ⟨hg, ha, hb⟩, best⟩
  obtain ⟨s, A, B, hs, hAB, e⟩ := by_places H O.after hg ha hb
  obtain ⟨g', α', β', hg', ha', hb', e'⟩ := places_are H O.after (show 0 < s + 1 by linarith) hAB
  obtain ⟨row, hr, k1⟩ := one
  have k := nearer_better H hl O.after hs.le (lt_add_one s) hAB (fun row hr => by
    rcases madeRows_kinds O hr with k | ⟨-, k⟩ | k
    · exact Or.inl k
    · rw [single] at k; exact absurd k (lt_irrefl _)
    · exact all row k) ⟨row, mem_madeRows.mpr (Or.inr (Or.inr hr)), k1⟩
  have b := best g' α' β' hg' ha' hb'
  rw [offsetSpacings_is O.plain, offsetSpacings_is O.plain, e, e'] at b
  linarith

/-- **Each offset is as good as any other.** One failure at one later age `x`, and every other row of the kind `Level`: what a Weibull reaches with one offset before `t0` one reaches with any other. -/
theorem offset_spacings_level (O : OneLater data t0 x) (single : failuresAt data x = 1) (all : ∀ row ∈ otherRows data, Level t0 x row) {g α β g' : ℝ} (hg : g < t0) (ha : 0 < α) (hb : 0 < β)
    (hg' : g' < t0) : ∃ α' β', 0 < α' ∧ 0 < β' ∧ offsetSpacings data g' α' β' = offsetSpacings data g α β := by
  obtain ⟨H, hl⟩ := madeRows_data O
  have lev : ∀ row ∈ madeRows data, Level t0 x row := fun row hr => by
    rcases madeRows_kinds O hr with k | ⟨-, k⟩ | k
    · exact k
    · rw [single] at k; exact absurd k (lt_irrefl _)
    · exact all row k
  obtain ⟨s, A, B, hs, hAB, e⟩ := by_places H O.after hg ha hb
  have hr : 0 < 1 / (t0 - g') := one_div_pos.mpr (sub_pos.mpr hg')
  have p := shapeFor_pos (B := B) O.after hr.le hAB
  refine ⟨farScale (1 / (t0 - g')) A (shapeFor t0 x (1 / (t0 - g')) A B), shapeFor t0 x (1 / (t0 - g')) A B / (1 / (t0 - g')), farScale_pos hr _ _, div_pos p hr, ?_⟩
  have e2 := far_is_offset H (a := A) hr p
  rw [one_div_one_div, sub_sub_cancel] at e2
  rw [offsetSpacings_is O.plain, offsetSpacings_is O.plain, e, ← e2]
  rcases lt_trichotomy s (1 / (t0 - g')) with h | h | h
  · exact (level_same hl O.after hs.le h lev).symm
  · rw [← h]
  · exact level_same hl O.after hr.le h lev

/-! ## One failure at each of two ages -/

/-- The log of the product of spacings with one failure at `t0` and one at `x`. -/
lemma two_failures_are (O : OneLater data t0 x) (ht : t0 ∈ failureAges data) (single : failuresAt data x = 1) (L : Lifetime) :
    lawSpacings data L = log (1 - L.sf t0) + log (L.sf t0 - L.sf x) + log (L.sf x) + lawLogLik (otherRows data) L := by
  have two : failureAges data = {t0, x} := by
    ext y; simp only [Finset.mem_insert, Finset.mem_singleton]
    exact ⟨O.only y, fun h => by rcases h with rfl | rfl; exacts [ht, O.mem]⟩
  have one : failuresAt data t0 = 1 := le_antisymm (not_lt.mp fun k => O.noTie ⟨ht, k⟩) (failures_one O.plain ht)
  have p0 : previous data t0 = ⊥ := by
    cases e : previous data t0 with
    | bot => rfl
    | coe p =>
      have h1 := previous_lt (rows := data) (x := t0)
      rw [e] at h1
      exact absurd (WithBot.coe_lt_coe.mp h1) (not_lt.mpr (failures_after_first O.first (previous_mem e)))
  have p1 : previous data x = t0 := by
    have h2 := le_previous ht O.after
    cases e : previous data x with
    | bot => rw [e] at h2; exact absurd h2 (by simp)
    | coe p =>
      have h1 := previous_lt (rows := data) (x := x)
      rw [e] at h1
      rcases O.only p (previous_mem e) with rfl | rfl
      · rfl
      · exact absurd (WithBot.coe_lt_coe.mp h1) (lt_irrefl _)
  have hn : (failureAges data).Nonempty := ⟨x, O.mem⟩
  have last : (failureAges data).max' hn = x := by
    refine le_antisymm (Finset.max'_le _ _ _ fun y hy => ?_) (Finset.le_max' _ _ O.mem)
    rcases O.only y hy with rfl | rfl; exacts [O.after.le, le_rfl]
  unfold lawSpacings
  rw [dite_eq_left hn, last, two, Finset.sum_pair O.after.ne, p0, p1, one, single]
  simp only [chanceBy, sub_self, zero_mul, add_zero, sub_zero, sub_sub_cancel]
  rw [show 1 - L.sf x - (1 - L.sf t0) = L.sf t0 - L.sf x by ring]

/-- Three chances that make up 1 have the highest product where they are equal. -/
lemma three_chances {u v w : ℝ} (hu : 0 < u) (hv : 0 < v) (hw : 0 < w) (h : u + v + w = 1) : log u + log v + log w ≤ 3 * log (1 / 3) := by
  have k : ∀ {y : ℝ}, 0 < y → log y - log (1 / 3) ≤ 3 * y - 1 := fun {y} hy => by
    rw [← log_div hy.ne' (by norm_num)]
    have := log_le_sub_one_of_pos (show 0 < y / (1 / 3) by positivity)
    linarith
  linarith [k hu, k hv, k hw]

/-- **Every offset has a best answer.** One failure at each of two ages, `t0` and `x`, and besides them at most units still running. At each offset before `t0` that is not before the age of any of
these, some Weibull is a best one, with chances of a third in each gap. -/
theorem offset_spacings_two_failures (O : OneLater data t0 x) (ht : t0 ∈ failureAges data) (single : failuresAt data x = 1) {g : ℝ} (hg : g < t0)
    (others : ∀ row ∈ otherRows data, ∃ t ≤ g, row.seen = .running t) :
    ∃ α β, IsBestOffsetSpacings data t0 g α β ∧ offsetSpacings data g α β = 3 * log (1 / 3) := by
  have hx := O.after
  have d0 : 0 < t0 - g := sub_pos.mpr hg
  have d1 : 0 < x - g := by linarith
  -- what a unit still running adds
  have adds_run : ∀ g α β, 0 < α → 0 < β → ∀ row ∈ otherRows data, ∀ t, row.seen = .running t →
      row.logLik (offsetWeibull g α β) = row.n * log ((offsetWeibull g α β).sf t) := fun g α β ha hb row hr t e => by
    have m := (mem_otherRows.mp hr).1
    unfold OffsetRow.logLik OffsetRow.seenChance OffsetRow.windowChance
    rw [e, O.plain.start row m, O.plain.noEnd row m]
    simp [Lifetime.past, Lifetime.beyond]
  -- the chances to live past an age
  have sf_one : ∀ g α β t, 0 < α → 0 < β → 0 < (offsetWeibull g α β).sf t ∧ (offsetWeibull g α β).sf t ≤ 1 := fun g α β t ha hb => by
    rw [sf_less hb]; unfold surv
    exact ⟨exp_pos _, exp_le_one_iff.mpr (neg_nonpos.mpr (rpow_nonneg (div_nonneg (le_max_right _ _) ha.le) _))⟩
  -- no Weibull is higher
  have top : ∀ g α β, g < t0 → 0 < α → 0 < β → offsetSpacings data g α β ≤ 3 * log (1 / 3) := fun g α β hg ha hb => by
    unfold offsetSpacings
    rw [two_failures_are O ht single]
    have lt1 : (offsetWeibull g α β).sf t0 < 1 := by
      have := sf_falls ha hb (x1 := g) (s := g) (t := t0) hg hg
      rwa [sf_low le_rfl] at this
    have lt2 := sf_falls ha hb (x1 := g) (s := t0) (t := x) hx (hg.trans hx)
    have k := three_chances (sub_pos.mpr lt1) (sub_pos.mpr lt2) (sf_one g α β x ha hb).1 (by ring)
    have rest : lawLogLik (otherRows data) (offsetWeibull g α β) ≤ 0 := by
      have k : lawLogLik (otherRows data) (offsetWeibull g α β) ≤ ((otherRows data).map fun _ => (0:ℝ)).sum := List.sum_le_sum fun row hr => by
        obtain ⟨t, -, e⟩ := others row hr
        rw [adds_run g α β ha hb row hr t e]
        exact mul_nonpos_of_nonneg_of_nonpos (O.plain.legal row (mem_otherRows.mp hr).1).1.le (log_nonpos (sf_one g α β t ha hb).1.le (sf_one g α β t ha hb).2)
      simpa using k
    linarith
  -- and this one is as high
  set u := log (3 / 2) with hu
  set v := log 3 with hv
  have u0 : 0 < u := log_pos (by norm_num)
  have uv : u < v := log_lt_log (by norm_num) (by norm_num)
  set R := log ((x - g) / (t0 - g)) with hR
  have R0 : 0 < R := log_pos ((one_lt_div d0).mpr (by linarith))
  set β := log (v / u) / R with hβ
  have hb : 0 < β := div_pos (log_pos ((one_lt_div u0).mpr uv)) R0
  set α := (t0 - g) / u ^ (1 / β) with hα
  have ha : 0 < α := div_pos d0 (rpow_pos_of_pos u0 _)
  have c0 : ((t0 - g) / α) ^ β = u := by
    rw [hα, div_div_cancel₀ d0.ne', ← rpow_mul u0.le, one_div_mul_cancel hb.ne', rpow_one]
  have c1 : ((x - g) / α) ^ β = v := by
    have e : (x - g) / α = (x - g) / (t0 - g) * ((t0 - g) / α) := by field_simp
    rw [e, mul_rpow (by positivity) (by positivity), c0, rpow_def_of_pos (by positivity), ← hR, hβ, mul_div_cancel₀ _ R0.ne', exp_log (div_pos (u0.trans uv) u0)]
    field_simp
  have s0 : (offsetWeibull g α β).sf t0 = 2 / 3 := by
    rw [sf_less hb, max_eq_left d0.le]; unfold surv
    rw [c0, exp_neg, exp_log (by norm_num)]; norm_num
  have s1 : (offsetWeibull g α β).sf x = 1 / 3 := by
    rw [sf_less hb, max_eq_left d1.le]; unfold surv
    rw [c1, exp_neg, exp_log (by norm_num)]; norm_num
  have rest : lawLogLik (otherRows data) (offsetWeibull g α β) = 0 := by
    refine List.sum_eq_zero fun y hy => ?_
    obtain ⟨row, hr, rfl⟩ := List.mem_map.mp hy
    obtain ⟨t, h1, e⟩ := others row hr
    rw [adds_run g α β ha hb row hr t e, sf_low h1, log_one, mul_zero]
  have value : offsetSpacings data g α β = 3 * log (1 / 3) := by
    unfold offsetSpacings
    rw [two_failures_are O ht single, s0, s1, rest]
    norm_num; ring
  exact ⟨α, β, ⟨⟨hg, ha, hb⟩, fun g' a' b' h1 h2 h3 => by rw [value]; exact top g' a' b' h1 h2 h3⟩, value⟩

end Surpyval.MeasureOffset

#print axioms Surpyval.MeasureOffset.offset_spacings_farther
#print axioms Surpyval.MeasureOffset.offset_spacings_nearer
#print axioms Surpyval.MeasureOffset.offset_spacings_level
#print axioms Surpyval.MeasureOffset.offset_spacings_two_failures
