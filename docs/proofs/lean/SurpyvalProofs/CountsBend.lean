import SurpyvalProofs.CountsNegBinSeen
import SurpyvalProofs.CountsKernel

/-!
# The page's function `K`, and where it changes sign

For **Theorem 5a** of `docs/proofs/counts.rst`. `bend rows t` is the page's `K(t)`, with `B` and `A` written by `half a t = max (t - a) 0 ^ 2 / 2`.

* `rise_step_bend`: what the slope in `r` loses from `r` to `r + 1` is `- 2 ∫ K(t) / (r + t) ^ 3 dt`; so the slope itself is `- 2 ∫ K(t) cubes (r + t) dt` (`rise_eq_bend`).
* `bend_once`: under the hypotheses of the theorem `K`, once above 0, is never below it again.
-/

open Real Set Filter Topology MeasureTheory Interval

namespace Surpyval.CountsBend

open CountsDefinitions CountsOneNumber CountsPoissonGeometric CountsNegBinExists CountsSeen CountsNegBinSeen CountsKernel

variable {rows : List Row}

/-- The integral of `max (t - a) 0`. -/
noncomputable def half (a t : ℝ) : ℝ := max (t - a) 0 ^ 2 / 2

/-- The page's `K(t)`. -/
noncomputable def bend (rows : List Row) (t : ℝ) : ℝ :=
  tally rows (fun y => max (t - y) 0) / units rows - t + half 0 t - half 1 t - half (meanCount rows) t + half (meanCount rows + 1) t

/-! ## Integrals -/

lemma tally_congr {u v : ℕ → ℝ} (h : ∀ r ∈ rows, u r.s = v r.s) : tally rows u = tally rows v := by
  unfold tally; rw [List.map_congr_left fun r m => by rw [h r m] ]

lemma tally_continuous {U : ℝ → ℕ → ℝ} {s : Set ℝ} (h : ∀ y, ContinuousOn (fun t => U t y) s) : ContinuousOn (fun t => tally rows (U t)) s :=
  fun t ht => tally_tendsto fun y => h y t ht

lemma tally_integral {U : ℝ → ℕ → ℝ} {L : ℝ} (hL : 0 ≤ L) (h : ∀ y, ContinuousOn (fun t => U t y) (Icc 0 L)) :
    ∫ t in (0:ℝ)..L, tally rows (U t) = tally rows fun y => ∫ t in (0:ℝ)..L, U t y := by
  induction rows with
  | nil => simp [tally]
  | cons r k ih =>
    have e : ∀ t, tally (r :: k) (U t) = r.n * U t r.s + tally k (U t) := fun t => by simp [tally]
    simp only [e]
    have i1 : IntervalIntegrable (fun t => r.n * U t r.s) volume 0 L := (continuousOn_const.mul (h r.s)).intervalIntegrable_of_Icc hL
    have i2 : IntervalIntegrable (fun t => tally k (U t)) volume 0 L := (tally_continuous h).intervalIntegrable_of_Icc hL
    rw [intervalIntegral.integral_add i1 i2, ih, intervalIntegral.integral_const_mul]
    simp [tally]

variable {r L a : ℝ}

/-- An integral over `[0, L]` of what is 0 up to `a`, by a function with that slope from `a` on. -/
lemma from_a {g F : ℝ → ℝ} (h0 : 0 ≤ a) (haL : a ≤ L) (hg : ContinuousOn g (Icc 0 L)) (hz : ∀ t ∈ Icc 0 a, g t = 0) (hF : ∀ t ∈ Icc a L, HasDerivAt F (g t) t) :
    ∫ t in (0:ℝ)..L, g t = F L - F a := by
  have c1 : IntervalIntegrable g volume 0 a := (hg.mono (Icc_subset_Icc_right haL)).intervalIntegrable_of_Icc h0
  have c2 : IntervalIntegrable g volume a L := (hg.mono (Icc_subset_Icc_left h0)).intervalIntegrable_of_Icc haL
  rw [← intervalIntegral.integral_add_adjacent_intervals c1 c2]
  have e1 : ∫ t in (0:ℝ)..a, g t = 0 := by
    rw [intervalIntegral.integral_congr (g := fun _ => (0:ℝ)) fun t ht => hz t (by rwa [uIcc_of_le h0] at ht)]; simp
  rw [e1, zero_add]
  exact intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t ht => hF t (by rwa [uIcc_of_le haL] at ht)) c2

lemma over_cube {g : ℝ → ℝ} (hr : 0 < r) (hg : ContinuousOn g (Icc 0 L)) : ContinuousOn (fun t => g t / (r + t) ^ 3) (Icc 0 L) :=
  hg.div (by fun_prop) fun t ht => by have := ht.1; positivity

lemma ramp_integral (hr : 0 < r) (h0 : 0 ≤ a) (haL : a ≤ L) :
    ∫ t in (0:ℝ)..L, max (t - a) 0 / (r + t) ^ 3 = (1 / (r + a) - 1 / (r + L) - (L - a) / (r + L) ^ 2) / 2 := by
  rw [from_a (F := fun t => (-(1 / (r + t)) - (t - a) / (r + t) ^ 2) / 2) h0 haL (over_cube hr (by fun_prop)) (fun t ht => by rw [max_eq_right (by linarith [ht.2]), zero_div]) fun t ht => ?_]
  · simp; ring
  · have h1 : 0 < r + t := by linarith [ht.1]
    have d1 : HasDerivAt (fun t => r + t) 1 t := by simpa using (hasDerivAt_id t).const_add r
    have d2 := (((hasDerivAt_const t (1:ℝ)).div d1 h1.ne').neg.sub (((hasDerivAt_id t).sub_const a).div (d1.pow 2) (by simp only [Pi.pow_apply]; positivity))).div_const 2
    refine d2.congr_deriv ?_
    rw [max_eq_left (by linarith [ht.1])]
    simp only [id, Pi.pow_apply]; push_cast; field_simp; ring

lemma half_integral (hr : 0 < r) (h0 : 0 ≤ a) (haL : a ≤ L) :
    ∫ t in (0:ℝ)..L, half a t / (r + t) ^ 3 = (log (r + L) - log (r + a) + 2 * (r + a) / (r + L) - (r + a) ^ 2 / (2 * (r + L) ^ 2) - 3 / 2) / 2 := by
  rw [from_a (F := fun t => (log (r + t) + 2 * (r + a) / (r + t) - (r + a) ^ 2 / (2 * (r + t) ^ 2)) / 2) h0 haL (over_cube hr (by unfold half; fun_prop)) (fun t ht => by rw [half, max_eq_right (by linarith [ht.2])]; simp) fun t ht => ?_]
  · have h1 : 0 < r + a := by positivity
    have : 2 * (r + a) / (r + a) - (r + a) ^ 2 / (2 * (r + a) ^ 2) = 3 / 2 := by field_simp; ring
    linarith
  · have h1 : 0 < r + t := by linarith [ht.1]
    have d1 : HasDerivAt (fun t => r + t) 1 t := by simpa using (hasDerivAt_id t).const_add r
    have d2 := (((d1.log h1.ne').add ((hasDerivAt_const t (2 * (r + a))).div d1 h1.ne')).sub ((hasDerivAt_const t ((r + a) ^ 2)).div ((d1.pow 2).const_mul 2) (by simp only [Pi.pow_apply]; positivity))).div_const 2
    refine d2.congr_deriv ?_
    rw [half, max_eq_left (by linarith [ht.1])]
    simp only [Pi.pow_apply]; push_cast; field_simp; ring

/-- `L` is past every count, and past `m + 1`. -/
structure Past (rows : List Row) (L : ℝ) : Prop where
  counts : ∀ r ∈ rows, (r.s : ℝ) ≤ L
  mean : meanCount rows + 1 ≤ L

lemma exists_past (rows : List Row) : ∃ L, Past rows L := by
  have : ∀ k : List Row, ∃ B : ℝ, ∀ r ∈ k, (r.s : ℝ) ≤ B := by
    intro k
    induction k with
    | nil => exact ⟨0, by simp⟩
    | cons r k ih =>
      obtain ⟨B, hB⟩ := ih
      refine ⟨max B r.s, fun q hq => ?_⟩
      rcases List.mem_cons.1 hq with rfl | hq
      · exact le_max_right _ _
      · exact (hB q hq).trans (le_max_left _ _)
  obtain ⟨B, hB⟩ := this rows
  exact ⟨max B (meanCount rows + 1), fun r m => (hB r m).trans (le_max_left _ _), le_max_right _ _⟩

lemma half_continuous (a : ℝ) : Continuous (half a) := by unfold half; fun_prop

lemma ramps_continuous (s : Set ℝ) : ContinuousOn (fun t => tally rows (fun y => max (t - y) 0)) s := tally_continuous fun y => by fun_prop

lemma bend_continuous (s : Set ℝ) : ContinuousOn (bend rows) s := by
  unfold bend
  exact (((((ramps_continuous s).div_const _).sub continuousOn_id).add (half_continuous _).continuousOn).sub (half_continuous _).continuousOn |>.sub (half_continuous _).continuousOn).add (half_continuous _).continuousOn

lemma integral_six {a b c d e f : ℝ → ℝ} (hL : 0 ≤ L) (ha : ContinuousOn a (Icc 0 L)) (hb : ContinuousOn b (Icc 0 L)) (hc : ContinuousOn c (Icc 0 L)) (hd : ContinuousOn d (Icc 0 L)) (he : ContinuousOn e (Icc 0 L))
    (hf : ContinuousOn f (Icc 0 L)) : ∫ t in (0:ℝ)..L, (a t - b t + c t - d t - e t + f t) =
      (∫ t in (0:ℝ)..L, a t) - (∫ t in (0:ℝ)..L, b t) + (∫ t in (0:ℝ)..L, c t) - (∫ t in (0:ℝ)..L, d t) - (∫ t in (0:ℝ)..L, e t) + ∫ t in (0:ℝ)..L, f t := by
  have i := fun {g : ℝ → ℝ} (h : ContinuousOn g (Icc 0 L)) => h.intervalIntegrable_of_Icc (μ := volume) hL
  have h1 := i ha |>.sub (i hb)
  have h2 := h1.add (i hc)
  have h3 := h2.sub (i hd)
  have h4 := h3.sub (i he)
  exact (intervalIntegral.integral_add h4 (i hf)).trans (by
    congr 1
    refine (intervalIntegral.integral_sub h3 (i he)).trans ?_
    congr 1
    refine (intervalIntegral.integral_sub h2 (i hd)).trans ?_
    congr 1
    refine (intervalIntegral.integral_add h1 (i hc)).trans ?_
    congr 1
    exact intervalIntegral.integral_sub (i ha) (i hb))

/-- What `rise` loses from `r` to `r + 1`, by the page's `K`. -/
theorem rise_step_bend (hu : 0 < units rows) (hm : 0 < meanCount rows) (hL : Past rows L) (hr : 0 < r) :
    rise rows r - rise rows (r + 1) = -2 * ∫ t in (0:ℝ)..L, bend rows t / (r + t) ^ 3 := by
  have L1 := hL.mean
  have L0 : 0 ≤ L := by linarith
  set m := meanCount rows with hmd
  have c0 : ContinuousOn (fun t : ℝ => tally rows (fun y => max (t - y) 0 / (r + t) ^ 3)) (Icc 0 L) := tally_continuous (U := fun t y => max (t - (y:ℝ)) 0 / (r + t) ^ 3) fun y => over_cube hr (by fun_prop)
  have e : ∀ t, bend rows t / (r + t) ^ 3 = 1 / units rows * tally rows (fun y => max (t - y) 0 / (r + t) ^ 3) - t / (r + t) ^ 3 + half 0 t / (r + t) ^ 3 - half 1 t / (r + t) ^ 3 - half m t / (r + t) ^ 3 + half (m + 1) t / (r + t) ^ 3 := by
    intro t
    have : tally rows (fun y => max (t - y) 0 / (r + t) ^ 3) = 1 / (r + t) ^ 3 * tally rows (fun y => max (t - y) 0) := by
      rw [← tally_smul]; congr 1; ext y; ring
    rw [this, bend]; ring
  have i0 : ContinuousOn (fun t : ℝ => 1 / units rows * tally rows fun y => max (t - y) 0 / (r + t) ^ 3) (Icc 0 L) := continuousOn_const.mul c0
  have i1 := over_cube (L := L) (g := fun t => t) hr continuousOn_id
  have ih := fun a => over_cube (L := L) hr (half_continuous a).continuousOn
  simp only [e]
  rw [integral_six L0 i0 i1 (ih 0) (ih 1) (ih m) (ih (m + 1)), intervalIntegral.integral_const_mul, tally_integral (U := fun t y => max (t - (y:ℝ)) 0 / (r + t) ^ 3) L0 fun y => over_cube hr (by fun_prop)]
  have e1 : ∫ t in (0:ℝ)..L, t / (r + t) ^ 3 = (1 / (r + 0) - 1 / (r + L) - (L - 0) / (r + L) ^ 2) / 2 := by
    rw [← ramp_integral hr le_rfl L0]
    refine intervalIntegral.integral_congr fun t ht => ?_
    rw [uIcc_of_le L0] at ht
    simp only [sub_zero, max_eq_left ht.1]
  have e2 : tally rows (fun y => ∫ t in (0:ℝ)..L, max (t - y) 0 / (r + t) ^ 3) = 1 / 2 * tally rows (fun y => 1 / (r + y)) + (1 / 2 * (1 / (r + L) ^ 2) * survived rows + -((1 / (r + L) + L / (r + L) ^ 2) / 2) * units rows) := by
    rw [← tally_self, ← tally_one, ← tally_smul, ← tally_smul, ← tally_smul, ← tally_add, ← tally_add]
    refine tally_congr fun q m => ?_
    rw [ramp_integral hr (by positivity) (hL.counts q m)]; ring
  have e3 : tally rows (fun y => (y:ℝ) / (r + y)) = units rows + -r * tally rows (fun y => 1 / (r + y)) := by
    rw [← tally_one, ← tally_smul, ← tally_add]; congr 1; ext y
    have : 0 < r + y := by positivity
    field_simp; ring
  rw [e1, e2, half_integral hr le_rfl L0, half_integral hr zero_le_one (by linarith), half_integral hr hm.le (by linarith), half_integral hr (by linarith) L1, rise_step hm hr, e3, survived_eq hu, ← hmd]
  have hR : 0 < r + L := by positivity
  have l : log (1 + m / (r * (r + 1 + m))) = log (r + m) + log (r + 1) - log r - log (r + (m + 1)) := by
    have : 1 + m / (r * (r + 1 + m)) = (r + m) * (r + 1) / (r * (r + (m + 1))) := by field_simp; ring
    rw [this, log_div (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_mul (by positivity) (by positivity)]; ring
  rw [l, add_zero]
  field_simp; ring

/-- The slope in `r` by the page's `K`. -/
theorem rise_eq_bend (hu : 0 < units rows) (hm : 0 < meanCount rows) (hL : Past rows L) (hr : 0 < r) : rise rows r = -2 * ∫ t in (0:ℝ)..L, bend rows t * cubes (r + t) := by
  have L0 : 0 ≤ L := by linarith [hL.mean]
  have h1 := ((sum_of_steps L0 (bend_continuous (rows := rows) _) hr).mul_left (-2)).tendsto_sum_nat
  have h2 : ∀ n : ℕ, ∑ i ∈ Finset.range n, -2 * ∫ t in (0:ℝ)..L, bend rows t / (r + i + t) ^ 3 = rise rows r - rise rows (r + n) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [Finset.sum_range_succ, ih, ← rise_step_bend hu hm hL (show 0 < r + n by positivity)]
      push_cast; ring_nf
  simp only [h2] at h1
  have h3 := (rise_far (rows := rows) (r := r)).const_sub (rise rows r)
  rw [sub_zero] at h3
  exact tendsto_nhds_unique h3 h1

/-! ## The signs -/

/-- Once above 0, `K` is never below 0 again. -/
def Once (K : ℝ → ℝ) (p q : ℝ) : Prop := ∀ s t, p ≤ s → s < t → t ≤ q → 0 < K s → 0 ≤ K t

lemma Once.join {K : ℝ → ℝ} {p q c : ℝ} (h1 : Once K p c) (h2 : ∀ s t, c ≤ s → s ≤ t → t ≤ q → 0 ≤ K s → 0 ≤ K t) : Once K p q := by
  intro s t hs hst ht h0
  rcases le_or_gt t c with h3 | h3
  · exact h1 s t hs hst h3 h0
  rcases le_or_gt c s with h4 | h4
  · exact h2 s t h4 hst.le ht h0.le
  · exact h2 c t le_rfl h3.le ht (h1 s c hs h4 le_rfl h0)

/-- The share of the counts above 0. -/
noncomputable def shareLate (rows : List Row) : ℝ := tally rows (fun y => if y = 0 then 0 else 1) / units rows

/-- The mean of `max (y - t) 0`. -/
noncomputable def excess (rows : List Row) (t : ℝ) : ℝ := tally rows (fun y => max (y - t) 0) / units rows

variable {t : ℝ}

lemma ramps_eq (hu : 0 < units rows) (t : ℝ) : tally rows (fun y => max (t - y) 0) / units rows = t - meanCount rows + excess rows t := by
  have : tally rows (fun y => max (t - y) 0) = t * units rows + ((-1) * survived rows + tally rows (fun y => max (y - t) 0)) := by
    rw [← tally_one, ← tally_self, ← tally_smul, ← tally_smul, ← tally_add, ← tally_add]
    congr 1; ext y
    rcases le_total t y with h | h
    · rw [max_eq_right (by linarith), max_eq_left (by linarith)]; ring
    · rw [max_eq_left (by linarith), max_eq_right (by linarith)]; ring
  rw [this, survived_eq hu, excess]; field_simp; ring

lemma excess_nonneg (hr : PlainRows rows) (hu : 0 < units rows) (t : ℝ) : 0 ≤ excess rows t := by
  refine div_nonneg ?_ hu.le
  have := tally_mono hr (u := fun _ => 0 * 1) (v := fun y => max (y - t) 0) fun y => by simp
  rwa [tally_smul, zero_mul] at this

/-- `K` from `m` to `m + 1`, from 1 on. -/
lemma bend_mid (hu : 0 < units rows) (h1 : 1 ≤ t) (h2 : meanCount rows ≤ t) (h3 : t ≤ meanCount rows + 1) : bend rows t = excess rows t - (meanCount rows + 1 - t) ^ 2 / 2 := by
  rw [bend, ramps_eq hu, half, half, half, half, max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith), max_eq_right (by linarith)]; ring

lemma bend_last (hu : 0 < units rows) (hm : 0 ≤ meanCount rows) (h3 : meanCount rows + 1 ≤ t) : bend rows t = excess rows t := by
  rw [bend, ramps_eq hu, half, half, half, half, max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith), max_eq_left (by linarith)]; ring

lemma ramps_low (hu : 0 < units rows) (h0 : 0 ≤ t) (h1 : t ≤ 1) : tally rows (fun y => max (t - y) 0) / units rows = t * (1 - shareLate rows) := by
  have : tally rows (fun y => max (t - y) 0) = t * units rows + -t * tally rows (fun y => if y = 0 then 0 else 1) := by
    rw [← tally_one, ← tally_smul, ← tally_smul, ← tally_add]
    congr 1; ext y
    cases y with
    | zero => simp [h0]
    | succ y =>
      have : (0:ℝ) ≤ y := Nat.cast_nonneg y
      rw [max_eq_right (by push_cast; linarith)]; simp
  rw [this, shareLate]; field_simp; ring

lemma bend_first (hu : 0 < units rows) (h0 : 0 ≤ t) (h1 : t ≤ 1) (h2 : t ≤ meanCount rows) : bend rows t = t * (t / 2 - shareLate rows) := by
  rw [bend, ramps_low hu h0 h1, half, half, half, half, max_eq_left (by linarith), max_eq_right (by linarith), max_eq_right (by linarith), max_eq_right (by linarith)]; ring

lemma bend_low (hu : 0 < units rows) (h0 : 0 ≤ t) (h1 : t ≤ 1) (h2 : meanCount rows ≤ t) (h3 : t ≤ meanCount rows + 1) :
    bend rows t = t * (meanCount rows - shareLate rows) - meanCount rows ^ 2 / 2 := by
  rw [bend, ramps_low hu h0 h1, half, half, half, half, max_eq_left (by linarith), max_eq_right (by linarith), max_eq_left (by linarith), max_eq_right (by linarith)]; ring

lemma bend_second (h1 : 1 ≤ t) (h2 : t ≤ meanCount rows) : bend rows t = tally rows (fun y => max (t - y) 0) / units rows - 1 / 2 := by
  rw [bend, half, half, half, half, max_eq_left (by linarith), max_eq_left (by linarith), max_eq_right (by linarith), max_eq_right (by linarith)]; ring

lemma shareLate_le (hr : PlainRows rows) (hu : 0 < units rows) : shareLate rows ≤ meanCount rows := by
  refine div_le_div_of_nonneg_right ?_ hu.le
  rw [← tally_self]
  refine tally_mono hr fun y => ?_
  split_ifs with h
  · simp
  · exact_mod_cast Nat.pos_of_ne_zero h

/-- Between two whole numbers `K` is concave from `m` to `m + 1`; not below 0 at both ends, it is not below 0 between them. -/
lemma bend_piece (hu : 0 < units rows) {k : ℕ} {s t q : ℝ} (h1 : 1 ≤ s) (hs : meanCount rows ≤ s) (hq : q ≤ meanCount rows + 1) (hk : (k:ℝ) ≤ s) (hk' : q ≤ k + 1) (hst : s ≤ t) (htq : t ≤ q)
    (k1 : 0 ≤ bend rows s) (k2 : 0 ≤ bend rows q) : 0 ≤ bend rows t := by
  -- the mean of `max (y - t) 0` is linear there
  obtain ⟨A, B, hAB⟩ : ∃ A B : ℝ, ∀ t, (k:ℝ) ≤ t → t ≤ k + 1 → excess rows t = A + B * t := by
    refine ⟨tally rows (fun y => if k < y then (y:ℝ) else 0) / units rows, -(tally rows (fun y => if k < y then 1 else 0) / units rows), fun t h1 h2 => ?_⟩
    have : tally rows (fun y => max (y - t) 0) = tally rows (fun y => if k < y then (y:ℝ) else 0) + -t * tally rows (fun y => if k < y then 1 else 0) := by
      rw [← tally_smul, ← tally_add]; congr 1; ext y
      split_ifs with h
      · have : (k:ℝ) + 1 ≤ y := by exact_mod_cast h
        rw [max_eq_left (by linarith)]; ring
      · have : (y:ℝ) ≤ k := by exact_mod_cast not_lt.1 h
        rw [max_eq_right (by linarith)]; ring
    rw [excess, this]; ring
  rw [bend_mid hu h1 hs (by linarith), hAB s hk (by linarith)] at k1
  rw [bend_mid hu (by linarith) (by linarith) hq, hAB q (by linarith) hk'] at k2
  rw [bend_mid hu (by linarith) (by linarith) (by linarith), hAB t (by linarith) (by linarith)]
  rcases (hst.trans htq).eq_or_lt with h | h
  · have : t = s := le_antisymm (by linarith) hst
    rw [this]; exact k1
  · have a1 := mul_nonneg (sub_nonneg.2 htq) k1
    have a2 := mul_nonneg (sub_nonneg.2 hst) k2
    have a3 : 0 ≤ (q - s) * ((t - s) * (q - t)) := mul_nonneg (by linarith) (mul_nonneg (by linarith) (by linarith))
    have a4 : 0 ≤ (q - s) * (A + B * t - (meanCount rows + 1 - t) ^ 2 / 2) := by nlinarith
    exact nonneg_of_mul_nonneg_right a4 (by linarith)

/-- The hypothesis of Theorem 5a. -/
def Covered (rows : List Row) : Prop :=
  meanCount rows ≤ 1 ∨ (∃ k : ℕ, meanCount rows = k) ∨ (meanCount rows + 1 - ⌈meanCount rows⌉₊) ^ 2 / 2 ≤ excess rows ⌈meanCount rows⌉₊

lemma bend_past (hr : PlainRows rows) (hu : 0 < units rows) (hm : 0 ≤ meanCount rows) (h3 : meanCount rows + 1 ≤ t) : 0 ≤ bend rows t := by
  rw [bend_last hu hm h3]; exact excess_nonneg hr hu t

lemma once_start (hu : 0 < units rows) {c : ℝ} (hc : c ≤ 1) (hc' : c ≤ meanCount rows) : Once (bend rows) 0 c := by
  intro s t hs hst ht h0
  have hs' : 0 < s := by
    rcases hs.eq_or_lt with rfl | h
    · rw [bend_first hu le_rfl (by linarith) (by linarith)] at h0; simp at h0
    · exact h
  rw [bend_first hu hs (by linarith) (by linarith)] at h0
  rw [bend_first hu (by linarith) (by linarith) (by linarith)]
  have : 0 < s / 2 - shareLate rows := by
    by_contra h
    exact absurd h0 (not_lt.2 (mul_nonpos_of_nonneg_of_nonpos hs (not_lt.1 h)))
  exact mul_nonneg (by linarith) (by linarith)

/-- Under the hypothesis of Theorem 5a `K`, once above 0, is never below it again. -/
theorem bend_once (hr : PlainRows rows) (hu : 0 < units rows) (hm : 0 < meanCount rows) (hc : Covered rows) (q : ℝ) : Once (bend rows) 0 q := by
  set m := meanCount rows with hmd
  -- a last piece, from `p ≥ m` to `m + 1`
  have last : ∀ (k : ℕ) (p : ℝ), 1 ≤ p → m ≤ p → (k:ℝ) ≤ p → m + 1 ≤ k + 1 → ∀ s t, p ≤ s → s ≤ t → 0 ≤ bend rows s → 0 ≤ bend rows t := by
    intro k p h1 h2 h3 h4 s t hs hst h0
    rcases le_or_gt (m + 1) t with h5 | h5
    · exact bend_past hr hu hm.le h5
    · exact bend_piece hu (by linarith) (by linarith) le_rfl (by linarith) h4 hst h5.le h0 (bend_past hr hu hm.le le_rfl)
  rcases le_or_gt m 1 with h1 | h1
  · -- `m ≤ 1`
    have a1 := once_start hu h1 le_rfl
    have a2 : Once (bend rows) 0 1 := a1.join fun s t hs hst ht h0 => by
      rw [bend_low hu (by linarith) (by linarith) hs (by linarith)] at h0
      rw [bend_low hu (by linarith) ht (by linarith) (by linarith)]
      have := mul_le_mul_of_nonneg_right hst (sub_nonneg.2 (shareLate_le hr hu))
      linarith
    exact a2.join fun s t hs hst _ h0 => last 1 1 le_rfl h1 (by simp) (by push_cast; linarith) s t hs hst h0
  · have a1 := once_start hu le_rfl h1.le
    have a2 : Once (bend rows) 0 m := a1.join fun s t hs hst ht h0 => by
      rw [bend_second hs (by linarith)] at h0
      rw [bend_second (by linarith) ht]
      have := div_le_div_of_nonneg_right (tally_mono hr (u := fun y => max (s - y) 0) (v := fun y => max (t - y) 0) fun y => max_le_max (by linarith) le_rfl) hu.le
      linarith
    rcases hc with h | ⟨k, hk⟩ | h
    · exact absurd h (not_le.2 h1)
    · exact a2.join fun s t hs hst _ h0 => last k m h1.le le_rfl hk.ge (by rw [← hk]) s t hs hst h0
    · set M := ⌈m⌉₊ with hM
      have M1 : m ≤ M := Nat.le_ceil m
      have M2 : (M:ℝ) < m + 1 := Nat.ceil_lt_add_one hm.le
      have M0 : 1 ≤ M := by
        have : (0:ℝ) < M := hm.trans_le M1
        exact_mod_cast this
      have kM : 0 ≤ bend rows M := by
        rw [bend_mid hu (by linarith) M1 M2.le]; linarith
      refine a2.join fun s t hs hst _ h0 => ?_
      have fromM : ∀ t, (M:ℝ) ≤ t → 0 ≤ bend rows t := fun t ht => last M M (by linarith) M1 le_rfl (by linarith) M t le_rfl ht kM
      rcases le_or_gt t M with h5 | h5
      · refine bend_piece (k := M - 1) hu (by linarith) hs M2.le ?_ ?_ hst h5 h0 kM
        · push_cast [Nat.cast_sub M0]; linarith
        · push_cast [Nat.cast_sub M0]; linarith
      · exact fromM t h5.le

end Surpyval.CountsBend
