import SurpyvalProofs.OffsetBest

/-!
# The best Weibull with an offset, of any shape, where the first failure is known by an age alone

The end next to the first known failure in **Theorem 10b**, and **Theorem 11b (b)**, of `docs/proofs/offsets_mixtures.rst`, by another proof than
the page's. Failures at known ages, units still running, units found failed by an age and units that failed between two, all watched
from the start, and no window has an end. The first age by which a unit is known to have failed is `x1`, and nobody is known to have failed at
that age exactly: it is an age at which a unit was found failed. And some unit failed at a known age, which is later then, or in a range that starts after
`x1`. On inspection data the range of a failure found at the next inspection starts at `x1`; so one found later than that is needed. Then, over every shape,

* the log-likelihood goes to minus infinity as the offset comes to `x1`, whatever the scale and the shape do (`any_shape_falls`);
* no Weibull with an offset below `x1` has a log-likelihood above a number that is at least that of every peak and of every Gumbel
  (`any_shape_guarantee`);
* where a Weibull with an offset is above every Gumbel there is a best one, and it is a peak (`any_shape_best_exists`);
* the upper limit is the higher of the two (`any_shape_upper_limit`).

An offset at `x1` or later gives the unit found failed by `x1` the chance `0`, so there are no others.

The proof has one bound for all offsets, in place of the numbers of Theorem 10b that hold next to `x1`. With an age `m` after `x1` at which
a unit failed or its range starts, let `y` be the shape over the time from the offset to `m`, and `w` the log of the hazard summed up to `m`. The
points above any number are bounded in both, and `y` stays away from 0 (`any_bounded`): a small `y` leaves too small a chance to fail at
or after `m`, and a large one too small a chance to fail by `x1`.
-/

open Real Set Filter Topology

namespace Surpyval

/-- What the theorems here ask of the rows, beside `OffsetData`: every unit was watched from the start, none failed at `x1` exactly, some
unit is known to have failed by `x1`, and some unit failed at a known age or in a range that starts after `x1`. -/
structure AnyData (rows : List OffsetRow) (x1 : ℝ) : Prop extends OffsetData rows x1 where
  start : ∀ row ∈ rows, row.l = ⊥
  noExact : ∀ row ∈ rows, row.seen ≠ .failedAt x1
  known : ∃ row ∈ rows, row.knownBy = x1
  later : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b

/-! ## Rows from the start -/

/-- The log of the time from the first known failure to `m` over that to the failure's age, or `0`. -/
noncomputable def OffsetRow.ahead (m x1 : ℝ) (row : OffsetRow) : ℝ :=
  match row.seen with
  | .failedAt x => row.n * log (max 1 ((m - x1) / (x - x1)))
  | _ => 0

/-- The log hazard is that of the shape over the time, and the log of the hazard summed up. -/
lemma haz_split {gamma alpha beta x : ℝ} (hx : gamma < x) (ha : 0 < alpha) (hb : 0 < beta) :
    hazAt x gamma alpha beta = log (beta / (x - gamma)) + log (offsetCum gamma alpha beta x) := by
  have hw : 0 < x - gamma := by linarith
  have e := offsetCum_pivot hx ha hb x
  rw [max_eq_left hw.le, div_self hw.ne', one_rpow, mul_one] at e
  rw [e, log_mul (exp_ne_zero _) (by positivity), log_exp, log_div hb.ne' hw.ne', log_div hw.ne' hb.ne']; ring

lemma offsetCum_pos {gamma alpha beta x : ℝ} (hx : gamma < x) (ha : 0 < alpha) (hb : 0 < beta) : 0 < offsetCum gamma alpha beta x := by
  have := offsetCum_lt ha hb hx hx (beta := beta)
  rwa [offsetCum_before hb le_rfl] at this

/-- The hazard summed up to another age, by that to `m`. -/
lemma offsetCum_ratio {gamma alpha beta m t : ℝ} (hm : gamma < m) (ht : gamma < t) (ha : 0 < alpha) (hb : 0 < beta) :
    offsetCum gamma alpha beta t = offsetCum gamma alpha beta m * exp (beta * log ((t - gamma) / (m - gamma))) := by
  have hw : 0 < m - gamma := by linarith
  have hw' : 0 < t - gamma := by linarith
  rw [offsetCum_pivot hm ha hb t, offsetCum_pivot hm ha hb m, max_eq_left hw'.le, max_eq_left hw.le, div_self hw.ne', one_rpow, mul_one,
    rpow_def_of_pos (by positivity), mul_comm (log _)]

section Rows

variable {row : OffsetRow} (h : row.Legal) (hl : row.l = ⊥) {m x1 gamma alpha beta : ℝ} (hg : gamma < x1) (hm : x1 < m)
  (h1 : (x1 : WithTop ℝ) ≤ row.knownBy) (ha : 0 < alpha) (hb : 0 < beta)
include h hl hg h1 ha hb

include hm in
/-- A failure adds at most the log of `y`, and a constant; every other row at most `0`. -/
lemma start_le (h0 : row.seen ≠ .failedAt x1) :
    row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤
      row.failed * log (beta / (m - gamma)) + row.ahead m x1 := by
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  have hm0 : 0 < m - gamma := by linarith
  simp only [OffsetRow.value, OffsetRow.failed, OffsetRow.ahead, since, entryHaz, sub_zero]
  cases seen with
  | failedAt x =>
    have hx : x1 < x := lt_of_le_of_ne (WithTop.coe_le_coe.mp h1) fun e => h0 (by rw [e])
    have hx0 : 0 < x - gamma := by linarith
    simp only
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ hn.le
    have hc := offsetCum_pos (hg.trans hx) ha hb
    have k1 := log_le_sub_one_of_pos hc
    have k2 : beta / (x - gamma) ≤ beta / (m - gamma) * max 1 ((m - x1) / (x - x1)) := by
      have k3 : (m - gamma) / (x - gamma) ≤ max 1 ((m - x1) / (x - x1)) := by
        rcases le_or_gt m x with hmx | hmx
        · exact le_max_of_le_left ((div_le_one hx0).mpr (by linarith))
        · refine le_max_of_le_right ?_
          rw [div_le_div_iff₀ hx0 (by linarith)]
          nlinarith [mul_pos (sub_pos.mpr hg) (sub_pos.mpr hmx)]
      calc beta / (x - gamma) = beta / (m - gamma) * ((m - gamma) / (x - gamma)) := by field_simp
        _ ≤ _ := mul_le_mul_of_nonneg_left k3 (by positivity)
    have k4 := log_le_log (by positivity) k2
    rw [log_mul (by positivity) (by positivity)] at k4
    rw [haz_split (hg.trans hx) ha hb]
    linarith
  | running x =>
    simp only [zero_mul, add_zero]
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (neg_nonpos.mpr (offsetCum_nonneg ha x))
  | failedBy x =>
    simp only [zero_mul, add_zero]
    have hc := offsetCum_nonneg (gamma := gamma) (beta := beta) ha x
    have : exp (-offsetCum gamma alpha beta x) ≤ 1 := by rw [exp_le_one_iff]; linarith
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_nonpos (by linarith) (by linarith [exp_pos (-offsetCum gamma alpha beta x)]))
  | failedBetween a b =>
    simp only [zero_mul, add_zero]
    have hb1 : gamma < b := lt_of_lt_of_le hg (WithTop.coe_le_coe.mp h1)
    have h4 : exp (-offsetCum gamma alpha beta b) < exp (-offsetCum gamma alpha beta a) := exp_lt_exp.mpr (neg_lt_neg (offsetCum_lt ha hb h.2.1 hb1))
    have h5 : exp (-offsetCum gamma alpha beta a) ≤ 1 := by rw [exp_le_one_iff]; linarith [offsetCum_nonneg (gamma := gamma) (beta := beta) ha a]
    exact mul_nonpos_of_nonneg_of_nonpos hn.le (log_nonpos (by linarith) (by linarith [exp_pos (-offsetCum gamma alpha beta b)]))

include hm in
/-- A unit known to have failed by `x1` adds at most the log of the hazard summed up to `x1`. -/
lemma first_le (hr : row.r = ⊤) (h0 : row.seen ≠ .failedAt x1) (hk : row.knownBy = x1) :
    row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤
      row.n * (log (offsetCum gamma alpha beta m) + beta * log ((x1 - gamma) / (m - gamma))) := by
  have k0 : log (offsetCum gamma alpha beta m) + beta * log ((x1 - gamma) / (m - gamma)) = log (offsetCum gamma alpha beta x1) := by
    rw [offsetCum_ratio (hg.trans hm) hg ha hb, log_mul (offsetCum_pos (hg.trans hm) ha hb).ne' (exp_ne_zero _), log_exp]
  have hc := offsetCum_pos hg ha hb
  have k1 : 0 < 1 - exp (-offsetCum gamma alpha beta x1) := by
    have : exp (-offsetCum gamma alpha beta x1) < 1 := by rw [exp_lt_one_iff]; linarith
    linarith
  have k2 : log (1 - exp (-offsetCum gamma alpha beta x1)) ≤ log (offsetCum gamma alpha beta x1) :=
    log_le_log k1 (by linarith [add_one_le_exp (-offsetCum gamma alpha beta x1)])
  rw [k0]
  obtain ⟨seen, l, r, n⟩ := row
  obtain rfl : l = ⊥ := hl
  obtain rfl : r = ⊤ := hr
  obtain ⟨hn, h⟩ := h
  have hn : 0 < n := hn
  simp only [OffsetRow.value, since, entryHaz, sub_zero]
  cases seen with
  | failedAt x => exact absurd (by rw [WithTop.coe_injective hk]) h0
  | running x => exact absurd hk WithTop.top_ne_coe
  | failedBy x =>
    obtain rfl : x = x1 := WithTop.coe_injective hk
    exact mul_le_mul_of_nonneg_left k2 hn.le
  | failedBetween a b =>
    obtain rfl : b = x1 := WithTop.coe_injective hk
    refine mul_le_mul_of_nonneg_left (le_trans (log_le_log ?_ ?_) k2) hn.le
    · exact sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg (offsetCum_lt ha hb h.2.1 hg)))
    · have : exp (-offsetCum gamma alpha beta a) ≤ 1 := by rw [exp_le_one_iff]; linarith [offsetCum_nonneg (gamma := gamma) (beta := beta) ha a]
      linarith

end Rows

/-! ## The bound -/

/-- `log (v / w)` is at most minus the share by which `v` is shorter. -/
lemma share_le {x1 m gamma : ℝ} (hg : gamma < x1) (hm : x1 < m) : log ((x1 - gamma) / (m - gamma)) ≤ -((m - x1) / (m - gamma)) := by
  have hw : 0 < m - gamma := by linarith
  have := log_le_sub_one_of_pos (div_pos (sub_pos.mpr hg) hw)
  refine this.trans (le_of_eq ?_)
  field_simp; ring

lemma lineExp_le {E A : ℝ} (hE : 0 < E) (hA : 0 < A) (w : ℝ) : E * w - A * exp w ≤ E * log (E / A) - E := by
  have k := log_le_sub_one_of_pos (x := A * exp w / E) (by positivity)
  rw [log_div (by positivity) hE.ne', log_mul hA.ne' (exp_ne_zero _), log_exp] at k
  rw [log_div hE.ne' hA.ne']
  have k2 := mul_le_mul_of_nonneg_left k hE.le
  have e : E * (A * exp w / E - 1) = A * exp w - E := by field_simp
  rw [e] at k2; linarith

/-- Where some failure has a known age: the points at which the bound is above a number. -/
lemma any_coercive {R D E A : ℝ} (hR : 0 < R) (hD : 0 < D) (hE : 0 < E) (hA : 0 < A) (C : ℝ) :
    (∃ B, ∀ y w, 0 < y → R * log y + C - D * y + (E * w - A * exp w) ≤ B) ∧
      ∀ d0, ∃ y1 B, 0 < y1 ∧ ∀ y w, 0 < y → d0 ≤ R * log y + C - D * y + (E * w - A * exp w) → y ∈ Icc y1 B ∧ w ∈ Icc (-B) B := by
  have hA2 : 0 < A / 2 := by positivity
  have logl : ∀ y, 0 < y → R * log y ≤ D / 2 * y + (R * log (2 * R / D) - R) := fun y hy => by
    have k := log_le_sub_one_of_pos (x := D * y / (2 * R)) (by positivity)
    rw [log_div (by positivity) (by positivity), log_mul hD.ne' hy.ne'] at k
    rw [log_div (by positivity) hD.ne']
    have k2 := mul_le_mul_of_nonneg_left k hR.le
    have e : R * (D * y / (2 * R) - 1) = D / 2 * y - R := by field_simp
    rw [e] at k2; linarith
  set c1 := E * log (E / (A / 2)) - E with hc1
  set c2 := R * log (2 * R / D) - R with hc2
  have ex : ∀ w, E * w - A * exp w ≤ c1 - A / 2 * exp w := fun w => by
    have := lineExp_le hE hA2 w; linarith
  refine ⟨⟨c1 + c2 + C, fun y w hy => ?_⟩, fun d0 => ?_⟩
  · have := logl y hy; have := ex w; have := mul_pos hA2 (exp_pos w); have := mul_pos hD hy
    linarith
  set c3 := c1 + c2 + C - d0 with hc3
  refine ⟨exp ((d0 - C - c1) / R), |2 * c3 / D| + |c3 / (A / 2)| + |(-c3) / E| + |c1 / E|, exp_pos _, fun y w hy h => ?_⟩
  have h1 := logl y hy; have h2 := ex w; have h3 := mul_pos hA2 (exp_pos w); have h4 := mul_pos hD hy
  have hB1 := le_abs_self (2 * c3 / D); have hB2 := le_abs_self (c3 / (A / 2)); have hB3 := neg_abs_le ((-c3) / E)
  have a1 := abs_nonneg (2 * c3 / D); have a2 := abs_nonneg (c3 / (A / 2)); have a3 := abs_nonneg ((-c3) / E)
  have a4 := abs_nonneg (c1 / E); have a5 := neg_abs_le (c1 / E); have a6 := le_abs_self (c1 / E)
  have y2 : y ≤ 2 * c3 / D := by rw [le_div_iff₀ hD]; linarith
  have y1 : exp ((d0 - C - c1) / R) ≤ y := by
    rw [← le_log_iff_exp_le hy, div_le_iff₀ hR]; linarith
  have w2 : w ≤ c3 / (A / 2) := by
    refine (by linarith [add_one_le_exp w] : w ≤ exp w).trans ?_
    rw [le_div_iff₀ hA2]; linarith
  have w1 : (-c3) / E + c1 / E ≤ w := by
    rw [← add_div, div_le_iff₀ hE]; linarith [mul_pos hA (exp_pos w)]
  exact ⟨⟨y1, by linarith⟩, by linarith, by linarith⟩

/-- **The bound.** For an age `m` after `x1` the points above any number are bounded in `y = beta / (m - gamma)` and in the log of the
hazard summed up to `m`, and `y` stays away from 0. And there is an upper limit. -/
theorem any_bounded {rows : List OffsetRow} {x1 : ℝ} (H : AnyData rows x1) : ∃ m, x1 < m ∧
    (∃ B, ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤ B) ∧
      ∀ d0, ∃ y1 B, 0 < y1 ∧ ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → d0 ≤ offsetLogLik rows gamma alpha beta →
        beta / (m - gamma) ∈ Icc y1 B ∧ log (offsetCum gamma alpha beta m) ∈ Icc (-B) B := by
  obtain ⟨r0, hr0, k0⟩ := H.known
  have n0 := (H.legal r0 hr0).1
  by_cases hx : ∃ row ∈ rows, ∃ x, row.seen = .failedAt x
  · -- some failure has a known age
    obtain ⟨r2, hr2, m, e2⟩ := hx
    have n2 := (H.legal r2 hr2).1
    have hm : x1 < m := by
      have := H.first r2 hr2
      unfold OffsetRow.knownBy at this; rw [e2] at this
      exact lt_of_le_of_ne (WithTop.coe_le_coe.mp this) fun e => H.noExact r2 hr2 (by rw [e2, e])
    have hf : ∀ row ∈ rows, 0 ≤ row.failed := fun row hrow => by
      unfold OffsetRow.failed; split
      · exact (H.legal row hrow).1.le
      · exact le_rfl
    have hR : 0 < (rows.map OffsetRow.failed).sum := by
      have := List.single_le_sum (l := rows.map OffsetRow.failed) (by simpa using hf) r2.failed (List.mem_map_of_mem hr2)
      have : r2.failed = r2.n := by unfold OffsetRow.failed; rw [e2]
      linarith
    set C := (rows.map (OffsetRow.ahead m x1)).sum with hC
    have hd : 0 < m - x1 := by linarith
    obtain ⟨⟨B, hB⟩, co⟩ := any_coercive (R := (rows.map OffsetRow.failed).sum) (D := r0.n * (m - x1) / 2) (E := (r2.n + r0.n) / 2)
      (A := r2.n / 2) hR (by positivity) (by positivity) (by positivity) C
    have bound : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤
        (rows.map OffsetRow.failed).sum * log (beta / (m - gamma)) + C - r0.n * (m - x1) / 2 * (beta / (m - gamma)) +
          ((r2.n + r0.n) / 2 * log (offsetCum gamma alpha beta m) - r2.n / 2 * exp (log (offsetCum gamma alpha beta m))) := by
      intro gamma alpha beta hg ha hb
      have hgm : gamma < m := by linarith
      have hw : 0 < m - gamma := by linarith
      have hc := offsetCum_pos hgm ha hb
      have every : ∀ row ∈ rows, row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤
          row.failed * log (beta / (m - gamma)) + row.ahead m x1 := fun row hrow =>
        start_le (H.legal row hrow) (H.start row hrow) hg hm (H.first row hrow) ha hb (H.noExact row hrow)
      have s0 := sum_le_less every hr0 (e := r0.n * ((m - x1) * (beta / (m - gamma)) - log (offsetCum gamma alpha beta m))) (by
        have k1 := first_le (H.legal r0 hr0) (H.start r0 hr0) hg hm (H.first r0 hr0) ha hb (H.noEnd r0 hr0) (H.noExact r0 hr0) k0
        have k2 := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left (share_le hg hm) hb.le) n0.le
        have k3 : r0.failed = 0 ∧ r0.ahead m x1 = 0 := by
          have := H.noExact r0 hr0
          unfold OffsetRow.knownBy at k0
          unfold OffsetRow.failed OffsetRow.ahead
          split at k0
          · next x hx => exact absurd (by rw [hx, WithTop.coe_injective k0]) this
          all_goals next hx => rw [hx]; exact ⟨rfl, rfl⟩
        rw [k3.1, k3.2]
        have e : beta * -((m - x1) / (m - gamma)) = -((m - x1) * (beta / (m - gamma))) := by ring
        rw [e] at k2
        linarith)
      have s2 := sum_le_less every hr2 (e := r2.n * (offsetCum gamma alpha beta m - log (offsetCum gamma alpha beta m))) (by
        have k1 : r2.ahead m x1 = 0 := by unfold OffsetRow.ahead; rw [e2]; simp [div_self hd.ne']
        have k2 : r2.failed = r2.n := by unfold OffsetRow.failed; rw [e2]
        have k3 : r2.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) r2.l) =
            r2.n * (hazAt m gamma alpha beta - offsetCum gamma alpha beta m) := by
          unfold OffsetRow.value; rw [e2, H.start r2 hr2]; simp [since, entryHaz]
        rw [k1, k2, k3, haz_split hgm ha hb]
        exact le_of_eq (by ring))
      have e3 : (rows.map fun row => row.failed * log (beta / (m - gamma)) + row.ahead m x1).sum =
          (rows.map OffsetRow.failed).sum * log (beta / (m - gamma)) + C := by
        rw [List.sum_map_add, List.sum_map_mul_right]
      rw [← offset_sum H.toOffsetData hg ha hb, e3] at s0 s2
      rw [exp_log hc]
      linarith
    refine ⟨m, hm, ⟨B, fun gamma alpha beta hg ha hb => (bound gamma alpha beta hg ha hb).trans (hB _ _ ?_)⟩, fun d0 => ?_⟩
    · exact div_pos hb (by linarith)
    · obtain ⟨y1, B', hy1, h⟩ := co d0
      exact ⟨y1, B', hy1, fun gamma alpha beta hg ha hb h0 =>
        h _ _ (div_pos hb (by linarith)) (h0.trans (bound gamma alpha beta hg ha hb))⟩
  · -- only ranges: every row adds at most 0
    obtain ⟨r2, hr2, h2⟩ := H.later
    obtain ⟨m, b, hm, e2⟩ := h2.resolve_left fun ⟨x, h⟩ => hx ⟨r2, hr2, x, h⟩
    have hd : 0 < m - x1 := by linarith
    have n2 := (H.legal r2 hr2).1
    have hmb : m < b := by have := (H.legal r2 hr2).2; rw [e2] at this; exact this.2.1
    have none : ∀ row ∈ rows, row.failed = 0 ∧ row.ahead m x1 = 0 := fun row hrow => by
      unfold OffsetRow.failed OffsetRow.ahead
      split
      · next x h => exact absurd ⟨row, hrow, x, h⟩ hx
      · next h => exact ⟨rfl, by split; · next x h' => exact absurd h' (h x)
                                 · rfl⟩
    have each : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → ∀ row ∈ rows,
        row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) ≤ 0 := fun gamma alpha beta hg ha hb row hrow => by
      have := start_le (H.legal row hrow) (H.start row hrow) hg hm (H.first row hrow) ha hb (H.noExact row hrow)
      rwa [(none row hrow).1, (none row hrow).2, zero_mul, zero_add] at this
    have one : ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → ∀ row ∈ rows, offsetLogLik rows gamma alpha beta ≤
        row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l) := fun gamma alpha beta hg ha hb row hrow => by
      have := sum_le_less (g := fun _ => (0:ℝ)) (each gamma alpha beta hg ha hb) hrow
        (e := -row.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) row.l)) (by simp)
      rw [← offset_sum H.toOffsetData hg ha hb] at this
      simpa using this
    refine ⟨m, hm, ⟨0, fun gamma alpha beta hg ha hb => (one gamma alpha beta hg ha hb r2 hr2).trans (each gamma alpha beta hg ha hb r2 hr2)⟩,
      fun d0 => ?_⟩
    set W := -d0 / r2.n with hW
    set q := exp (d0 / r2.n - W) with hq
    have hq0 : 0 < q := exp_pos _
    refine ⟨log (1 + q) / (b - m), |(W - d0 / r0.n) / (m - x1)| + |W| + |d0 / r0.n|,
      div_pos (log_pos (by linarith)) (by linarith), fun gamma alpha beta hg ha hb h0 => ?_⟩
    have hgm : gamma < m := by linarith
    have hw : 0 < m - gamma := by linarith
    have hc := offsetCum_pos hgm ha hb
    set y := beta / (m - gamma) with hy
    have hy0 : 0 < y := by positivity
    set w := log (offsetCum gamma alpha beta m) with hwdef
    -- the unit known to have failed by `x1`
    have k1 : d0 / r0.n ≤ w - (m - x1) * y := by
      have k := (one gamma alpha beta hg ha hb r0 hr0).trans
        (first_le (H.legal r0 hr0) (H.start r0 hr0) hg hm (H.first r0 hr0) ha hb (H.noEnd r0 hr0) (H.noExact r0 hr0) k0)
      have k2 := mul_le_mul_of_nonneg_left (share_le hg hm) hb.le
      have e : beta * -((m - x1) / (m - gamma)) = -((m - x1) * y) := by rw [hy]; ring
      rw [e] at k2
      rw [div_le_iff₀ n0]
      have := mul_le_mul_of_nonneg_left k2 n0.le
      linarith
    -- the unit whose range starts at `m`
    have e3 : r2.value (fun t => hazAt t gamma alpha beta) (since (offsetCum gamma alpha beta) r2.l) =
        r2.n * log (exp (-offsetCum gamma alpha beta m) - exp (-offsetCum gamma alpha beta b)) := by
      unfold OffsetRow.value; rw [e2, H.start r2 hr2]; simp [since, entryHaz]
    have k3 := (h0.trans (one gamma alpha beta hg ha hb r2 hr2)).trans (le_of_eq e3)
    have hcb := offsetCum_lt ha hb hmb (hgm.trans hmb)
    have pos : 0 < exp (-offsetCum gamma alpha beta m) - exp (-offsetCum gamma alpha beta b) := sub_pos.mpr (exp_lt_exp.mpr (neg_lt_neg hcb))
    have k4 : offsetCum gamma alpha beta m ≤ W := by
      have k5 := log_le_log pos (sub_le_self _ (exp_pos _).le)
      rw [log_exp] at k5
      rw [hW, le_div_iff₀ n2]
      have := mul_le_mul_of_nonneg_left k5 n2.le
      linarith
    have k5 : w ≤ W := (log_le_sub_one_of_pos hc).trans (by linarith)
    have k6 : log (1 + q) / (b - m) ≤ y := by
      have c1 : offsetCum gamma alpha beta b ≤ offsetCum gamma alpha beta m * exp (y * (b - m)) := by
        rw [offsetCum_ratio hgm (hgm.trans hmb) ha hb]
        refine mul_le_mul_of_nonneg_left (exp_le_exp.mpr ?_) hc.le
        have := log_le_sub_one_of_pos (div_pos (by linarith : 0 < b - gamma) hw)
        calc beta * log ((b - gamma) / (m - gamma)) ≤ beta * ((b - gamma) / (m - gamma) - 1) := mul_le_mul_of_nonneg_left this hb.le
          _ = y * (b - m) := by rw [hy]; field_simp; ring
      have hq1 : 0 < exp (y * (b - m)) - 1 := by
        have := add_one_lt_exp (mul_pos hy0 (sub_pos.mpr hmb)).ne'
        linarith [mul_pos hy0 (sub_pos.mpr hmb)]
      have c2 : exp (-offsetCum gamma alpha beta m) - exp (-offsetCum gamma alpha beta b) ≤ offsetCum gamma alpha beta m * (exp (y * (b - m)) - 1) := by
        have c3 : exp (-offsetCum gamma alpha beta b) = exp (-offsetCum gamma alpha beta m) * exp (-(offsetCum gamma alpha beta b - offsetCum gamma alpha beta m)) := by
          rw [← exp_add]; ring_nf
        have c4 := add_one_le_exp (-(offsetCum gamma alpha beta b - offsetCum gamma alpha beta m))
        have c5 : exp (-offsetCum gamma alpha beta m) ≤ 1 := by rw [exp_le_one_iff]; linarith
        rw [c3]
        calc _ = exp (-offsetCum gamma alpha beta m) * (1 - exp (-(offsetCum gamma alpha beta b - offsetCum gamma alpha beta m))) := by ring
          _ ≤ 1 * (offsetCum gamma alpha beta b - offsetCum gamma alpha beta m) := by
            refine mul_le_mul c5 (by linarith) ?_ zero_le_one
            have : exp (-(offsetCum gamma alpha beta b - offsetCum gamma alpha beta m)) < 1 := by rw [exp_lt_one_iff]; linarith
            linarith
          _ ≤ _ := by linarith
      have c6 := log_le_log pos c2
      rw [log_mul hc.ne' hq1.ne'] at c6
      have c7 : d0 / r2.n ≤ w + log (exp (y * (b - m)) - 1) := by
        rw [div_le_iff₀ n2]
        have := mul_le_mul_of_nonneg_left c6 n2.le
        linarith
      have c8 : q ≤ exp (y * (b - m)) - 1 := by
        rw [hq, ← le_log_iff_exp_le hq1]; linarith
      rw [div_le_iff₀ (by linarith), ← log_exp (y * (b - m))]
      exact log_le_log (by linarith) (by linarith)
    have a1 := abs_nonneg ((W - d0 / r0.n) / (m - x1)); have a2 := abs_nonneg W; have a3 := abs_nonneg (d0 / r0.n)
    have a4 := le_abs_self ((W - d0 / r0.n) / (m - x1)); have a5 := le_abs_self W; have a6 := neg_abs_le (d0 / r0.n)
    have k7 : y ≤ (W - d0 / r0.n) / (m - x1) := by rw [le_div_iff₀ hd]; linarith
    have k8 := mul_pos hd hy0
    exact ⟨⟨k6, by linarith⟩, by linarith, by linarith⟩

/-! ## The theorem -/

section Limits

variable {rows : List OffsetRow} {x1 : ℝ} (H : AnyData rows x1) {F : Filter (ℝ × ℝ × ℝ)} [NeBot F] {m d0 y0 w0 : ℝ} (hm : x1 < m)
  (ev : ∀ᶠ p in F, p ∈ Weibulls x1) (above : ∀ᶠ p in F, d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2) (hy0 : 0 < y0)
  (hy : Tendsto (fun p => p.2.2 / (m - p.1)) F (𝓝 y0)) (hw : Tendsto (fun p => log (offsetCum p.1 p.2.1 p.2.2 m)) F (𝓝 w0))

include H hm ev above hy0 hy hw in
/-- With `y` and `w` bounded, the log-likelihood falls without a limit as the offset comes to `x1`: the chance to have failed by `x1` goes to 0. -/
lemma any_not_near (hg : Tendsto (fun p => p.1) F (𝓝 x1)) : False := by
  obtain ⟨r0, hr0, k0⟩ := H.known
  have n0 := (H.legal r0 hr0).1
  have hW : Tendsto (fun p => m - p.1) F (𝓝 (m - x1)) := tendsto_const_nhds.sub hg
  have hd : 0 < m - x1 := by linarith
  have hb : Tendsto (fun p => p.2.2) F (𝓝 (y0 * (m - x1))) := by
    refine (hy.mul hW).congr' ?_
    filter_upwards [hW.eventually_const_lt hd] with p hp
    field_simp
  have hv : Tendsto (fun p => (x1 - p.1) / (m - p.1)) F (𝓝[>] 0) := by
    refine tendsto_nhdsWithin_iff.mpr ⟨?_, ev.mono fun p hp => div_pos (sub_pos.mpr hp.1) (sub_pos.mpr (lt_trans hp.1 hm))⟩
    have := ((tendsto_const_nhds (x := x1)).sub hg).div hW hd.ne'
    rw [sub_self, zero_div] at this
    exact this
  have hl : Tendsto (fun p => p.2.2 * log ((x1 - p.1) / (m - p.1))) F atBot :=
    hb.pos_mul_atBot (by positivity) (tendsto_log_nhdsGT_zero.comp hv)
  have fall : Tendsto (fun p => r0.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) r0.l)) F atBot := by
    refine tendsto_atBot_mono' _ ?_ ((hw.add_atBot hl).const_mul_atBot n0)
    filter_upwards [ev] with p hp
    exact first_le (H.legal r0 hr0) (H.start r0 hr0) hp.1 hm (H.first r0 hr0) hp.2.1 hp.2.2 (H.noEnd r0 hr0) (H.noExact r0 hr0) k0
  have each : ∀ row ∈ rows, ∃ B, ∀ᶠ p in F,
      row.value (fun t => hazAt t p.1 p.2.1 p.2.2) (since (offsetCum p.1 p.2.1 p.2.2) row.l) ≤ B := fun row hrow => by
    refine ⟨row.failed * log y0 + 1 + row.ahead m x1, ?_⟩
    filter_upwards [ev, ((hy.log hy0.ne').const_mul row.failed).eventually_lt_const (lt_add_one _)] with p hp hr
    have := start_le (H.legal row hrow) (H.start row hrow) hp.1 hm (H.first row hrow) hp.2.1 hp.2.2 (H.noExact row hrow)
    linarith
  obtain ⟨p, h1, hp, h2⟩ := (((sum_falls each hr0 fall).eventually_lt_atBot d0).and (ev.and above)).exists
  rw [offset_sum H.toOffsetData hp.1 hp.2.1 hp.2.2] at h2
  exact absurd h1 (not_lt.mpr h2)

include H hm ev above hy0 hy hw in
/-- So points above every Gumbel that are bounded in `y` and `w` have a limit, which is one of them. -/
lemma any_limit {c : ℝ} (hc : c < d0) (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c)
    {U : Ultrafilter (ℝ × ℝ × ℝ)} (hF : F = U) :
    ∃ p : ℝ × ℝ × ℝ, (p ∈ Weibulls x1 ∧ d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2) ∧ F ≤ 𝓝 p := by
  have ev' : ∀ᶠ p in F, 0 < p.2.1 ∧ 0 < p.2.2 := ev.mono fun p hp => hp.2
  have hu : Tendsto (fun p => hazAt m p.1 p.2.1 p.2.2) F (𝓝 (log y0 + w0)) := by
    refine ((hy.log hy0.ne').add hw).congr' ?_
    filter_upwards [ev] with p hp
    exact (haz_split (hp.1.trans hm) hp.2.1 hp.2.2).symm
  by_cases hlow : ∃ b, ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), b ≤ p.1
  · obtain ⟨b, hb⟩ := hlow
    obtain ⟨g1, hg1, hg⟩ := ultra_limit U (f := fun p => p.1) (a := b) (b := x1)
      (hb.and ((hF ▸ ev).mono fun p hp => hp.1.le))
    rw [← hF] at hg
    rcases hg1.2.lt_or_eq with hlt | rfl
    · have hw1 : 0 < m - g1 := by linarith
      obtain ⟨a1, ha1, hU1⟩ := inside ev' hg (by linarith : g1 < m) hy hy0 hu
      have hp : (g1, a1, y0 * (m - g1)) ∈ Weibulls x1 := ⟨hlt, ha1, mul_pos hy0 hw1⟩
      exact ⟨_, ⟨hp, ge_of_tendsto ((offset_continuous H.toOffsetData hp).mono_left hU1) above⟩, hU1⟩
    · exact (any_not_near H hm ev above hy0 hy hw hg).elim
  · have hg := ultra_atBot U (f := fun p => p.1) hlow
    rw [← hF] at hg
    obtain ⟨p, h1, h2⟩ := (((gumbel_limit ev' hg hy hu hy0 H.toOffsetData).eventually_lt_const
      (lt_of_le_of_lt (hgum _ _ (by positivity)) hc)).and above).exists
    linarith

end Limits

/-- The Weibulls with an offset that are above a number, itself above every Gumbel, are a closed and bounded set. -/
lemma any_compact {rows : List OffsetRow} {x1 : ℝ} (H : AnyData rows x1) {c d0 : ℝ}
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) (hc : c < d0) :
    IsCompact {p : ℝ × ℝ × ℝ | p ∈ Weibulls x1 ∧ d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2} := by
  obtain ⟨m, hm, -, co⟩ := any_bounded H
  obtain ⟨y1, B, hy1, hB⟩ := co d0
  rw [isCompact_iff_ultrafilter_le_nhds]
  intro U hU
  have inK := le_principal_iff.mp hU
  have ev : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), p ∈ Weibulls x1 := Filter.mem_of_superset inK fun p hp => hp.1
  have above : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), d0 ≤ offsetLogLik rows p.1 p.2.1 p.2.2 := Filter.mem_of_superset inK fun p hp => hp.2
  have range : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), p.2.2 / (m - p.1) ∈ Icc y1 B ∧ log (offsetCum p.1 p.2.1 p.2.2 m) ∈ Icc (-B) B := by
    filter_upwards [ev, above] with p hp h2 using hB _ _ _ hp.1 hp.2.1 hp.2.2 h2
  obtain ⟨y0, hy0, hy⟩ := ultra_limit U (range.mono fun p hp => hp.1)
  obtain ⟨w0, -, hw⟩ := ultra_limit U (range.mono fun p hp => hp.2)
  exact any_limit H hm ev above (lt_of_lt_of_le hy1 hy0.1) hy hw hc hgum rfl

/-- **The best one exists where one is above every Gumbel**, and it is a peak: the case (b) of Theorem 11b. -/
theorem any_shape_best_exists {rows : List OffsetRow} {x1 : ℝ} (H : AnyData rows x1) {c : ℝ}
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c)
    {g0 a0 b0 : ℝ} (hg0 : g0 < x1) (ha0 : 0 < a0) (hb0 : 0 < b0) (hc : c < offsetLogLik rows g0 a0 b0) :
    ∃ gamma alpha beta, gamma < x1 ∧ IsOffsetPeak rows gamma alpha beta ∧
      ∀ g a b, g < x1 → 0 < a → 0 < b → offsetLogLik rows g a b ≤ offsetLogLik rows gamma alpha beta := by
  obtain ⟨⟨g1, a1, b1⟩, ⟨⟨hg1, ha1, hb1⟩, hp⟩, best⟩ := (any_compact H hgum hc).exists_isMaxOn
    (f := fun p => offsetLogLik rows p.1 p.2.1 p.2.2) ⟨(g0, a0, b0), ⟨hg0, ha0, hb0⟩, le_rfl⟩
    fun p hp => (offset_continuous H.toOffsetData hp.1).continuousWithinAt
  simp only at hg1 ha1 hb1 hp
  have all : ∀ g a b, g < x1 → 0 < a → 0 < b → offsetLogLik rows g a b ≤ offsetLogLik rows g1 a1 b1 := fun g a b h1 h2 h3 => by
    by_cases h : offsetLogLik rows g0 a0 b0 ≤ offsetLogLik rows g a b
    · exact best (a := (g, a, b)) ⟨⟨h1, h2, h3⟩, h⟩
    · exact (not_le.mp h).le.trans hp
  refine ⟨g1, a1, b1, hg1, ⟨ha1, hb1, ?_⟩, all⟩
  filter_upwards [(isOpen_Weibulls x1).mem_nhds (show (g1, a1, b1) ∈ Weibulls x1 from ⟨hg1, ha1, hb1⟩)] with q hq
  exact all _ _ _ hq.1 hq.2.1 hq.2.2

/-- **The guarantee over every shape (Theorems 10b and 11b (b)).** The data are failures at known ages, units still running, units found failed
by an age and units that failed between two, all watched from the start (`hl`), and no window has an end (`hr`). `x1` is the first age by which
a unit is known to have failed (`h1`, `hx`), and nobody is known to have failed at that age exactly (`hx0`). Some unit failed at a known age or
in a range that starts after `x1` (`hw`).

Let `c` be a number that is at least the log-likelihood of every peak with an offset below `x1`, and of every Gumbel. Then no Weibull with an offset
below `x1`, of any shape, has a higher log-likelihood than `c`. (With an offset at `x1` or later the unit found failed by `x1` has the chance `0`.) -/
theorem any_shape_guarantee {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (hl : ∀ row ∈ rows, row.l = ⊥) (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx0 : ∀ row ∈ rows, row.seen ≠ .failedAt x1)
    (hx : ∃ row ∈ rows, row.knownBy = x1)
    (hw : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b) {c : ℝ}
    (hpeak : ∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta → offsetLogLik rows gamma alpha beta ≤ c)
    (hgum : ∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) :
    ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤ c := by
  intro g a b hg ha hb
  by_contra hc
  obtain ⟨g1, a1, b1, hg1, hp, best⟩ := any_shape_best_exists ⟨⟨h, hr, h1⟩, hl, hx0, hx, hw⟩ hgum hg ha hb (not_le.mp hc)
  exact hc ((best g a b hg ha hb).trans (hpeak g1 a1 b1 hg1 hp))

/-- **The upper limit over every shape.** On the data of `any_shape_guarantee` the log-likelihood of the Weibulls with an offset below `x1` has an upper
limit. A number is at least every one of them exactly if it is at least every peak and every Gumbel: so the limit is the highest of these. -/
theorem any_shape_upper_limit {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (hl : ∀ row ∈ rows, row.l = ⊥) (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx0 : ∀ row ∈ rows, row.seen ≠ .failedAt x1)
    (hx : ∃ row ∈ rows, row.knownBy = x1)
    (hw : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b) :
    (∃ c, ∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤ c) ∧
      ∀ c, (∀ gamma alpha beta, gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta ≤ c) ↔
        (∀ gamma alpha beta, gamma < x1 → IsOffsetPeak rows gamma alpha beta → offsetLogLik rows gamma alpha beta ≤ c) ∧
        (∀ mu sigma, 0 < sigma → lawLogLik rows (gumbel mu sigma) ≤ c) := by
  have H : AnyData rows x1 := ⟨⟨h, hr, h1⟩, hl, hx0, hx, hw⟩
  obtain ⟨m, hm, lim, -⟩ := any_bounded H
  exact ⟨lim, fun c => ⟨fun hc => ⟨fun g a b hg hp => hc g a b hg hp.1 hp.2.1,
    fun mu sigma hs => gumbel_le_of_weibulls H.toOffsetData (b0 := 1) (fun g a b hg ha hb => hc g a b hg ha (by linarith)) hs⟩,
    fun ⟨h2, h3⟩ => any_shape_guarantee h hr hl h1 hx0 hx hw h2 h3⟩⟩

/-- **The end next to the first known failure (Theorem 10b).** On the data of `any_shape_guarantee` the log-likelihood goes to minus infinity as the offset
comes to `x1`, whatever the scale and the shape do: for any number there is an offset before `x1` after which every Weibull is below it. -/
theorem any_shape_falls {rows : List OffsetRow} {x1 : ℝ} (h : ∀ row ∈ rows, row.Legal) (hr : ∀ row ∈ rows, row.r = ⊤)
    (hl : ∀ row ∈ rows, row.l = ⊥) (h1 : ∀ row ∈ rows, (x1 : WithTop ℝ) ≤ row.knownBy) (hx0 : ∀ row ∈ rows, row.seen ≠ .failedAt x1)
    (hx : ∃ row ∈ rows, row.knownBy = x1)
    (hw : ∃ row ∈ rows, (∃ x, row.seen = .failedAt x) ∨ ∃ a b, x1 < a ∧ row.seen = .failedBetween a b) (d : ℝ) :
    ∃ g0 < x1, ∀ gamma alpha beta, g0 < gamma → gamma < x1 → 0 < alpha → 0 < beta → offsetLogLik rows gamma alpha beta < d := by
  have H : AnyData rows x1 := ⟨⟨h, hr, h1⟩, hl, hx0, hx, hw⟩
  obtain ⟨m, hm, -, co⟩ := any_bounded H
  obtain ⟨y1, B, hy1, hB⟩ := co d
  by_contra hc
  push Not at hc
  -- points at least as high as `d` whose offsets come to `x1`
  set G : Filter (ℝ × ℝ × ℝ) := comap (fun p => p.1) (𝓝 x1) ⊓ 𝓟 {p | p ∈ Weibulls x1 ∧ d ≤ offsetLogLik rows p.1 p.2.1 p.2.2} with hG
  have ne : NeBot G := by
    rw [hG, inf_principal_neBot_iff]
    intro s hs
    obtain ⟨t, ht, hts⟩ := mem_comap.mp hs
    obtain ⟨e, he, hball⟩ := Metric.mem_nhds_iff.mp ht
    obtain ⟨g, a, b, hg, hg1, ha, hb, hd⟩ := hc (x1 - e) (by linarith)
    refine ⟨(g, a, b), hts (hball ?_), ⟨hg1, ha, hb⟩, hd⟩
    rw [Metric.mem_ball, Real.dist_eq, abs_lt]; constructor <;> simp only <;> linarith
  set U := Ultrafilter.of G with hU
  have le : (U : Filter (ℝ × ℝ × ℝ)) ≤ G := Ultrafilter.of_le G
  have inK : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), p ∈ Weibulls x1 ∧ d ≤ offsetLogLik rows p.1 p.2.1 p.2.2 :=
    le_principal_iff.mp (le.trans inf_le_right)
  have hg : Tendsto (fun p => p.1) (U : Filter (ℝ × ℝ × ℝ)) (𝓝 x1) := tendsto_comap.mono_left (le.trans inf_le_left)
  have range : ∀ᶠ p in (U : Filter (ℝ × ℝ × ℝ)), p.2.2 / (m - p.1) ∈ Icc y1 B ∧ log (offsetCum p.1 p.2.1 p.2.2 m) ∈ Icc (-B) B := by
    filter_upwards [inK] with p hp using hB _ _ _ hp.1.1 hp.1.2.1 hp.1.2.2 hp.2
  obtain ⟨y0, hy0, hy⟩ := ultra_limit U (range.mono fun p hp => hp.1)
  obtain ⟨w0, -, hw0⟩ := ultra_limit U (range.mono fun p hp => hp.2)
  exact any_not_near H hm (inK.mono fun p hp => hp.1) (inK.mono fun p hp => hp.2) (lt_of_lt_of_le hy1 hy0.1) hy hw0 hg

end Surpyval

#print axioms Surpyval.any_shape_best_exists
#print axioms Surpyval.any_shape_guarantee
#print axioms Surpyval.any_shape_upper_limit
#print axioms Surpyval.any_shape_falls
