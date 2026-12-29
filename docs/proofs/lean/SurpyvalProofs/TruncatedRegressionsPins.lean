import SurpyvalProofs.TruncatedRegressionsHeld

/-!
# As many peaks as one likes, for each of the three laws: the one curve

The groundwork for Theorem 12 of `docs/proofs/truncated_regressions.rst` (`TruncatedRegressionsMorePeaks.lean`), after Theorem 8 of `docs/proofs/counting_peaks.rst`. For any law `F` with a density above 0:

* `lookTerm F m`: of four units looked at once, at 0, one was found failed and three are running, where `m` is the predictor. It is highest at the `m` where a quarter failed (`look_sep`).
* `windowTerm F m tau`: three units are in the data only because they failed in a window of the size `tau` on both sides of 0; one was found failed at 0 and two were not. `window_small`, `window_large`, `window_best`: at that `m` it tends to
  `log (1/8)` for a small window and to `log (9/64)` for a large one, and at some size it is `log (4/27)`, which is more than both.
* `scales`: so with windows of `K` sizes far apart the sum has `K` places where it is higher than at the ends of the stretch around them.
* `pinned`: with enough units of the first kind the predictor hardly matters.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedRegressions

open GeneralLogConcave

noncomputable def lookTerm (F : ℝ → ℝ) (m : ℝ) : ℝ := log (F m) + 3 * log (1 - F m)

noncomputable def windowTerm (F : ℝ → ℝ) (m tau : ℝ) : ℝ := log (F m - F (m - tau)) + 2 * log (F (m + tau) - F m) - 3 * log (F (m + tau) - F (m - tau))

variable {F g ψ : ℝ → ℝ} {m tau : ℝ}

lemma law_continuous (h : LogConcaveLaw F g ψ) : Continuous F := continuous_iff_continuousAt.2 fun z => (h.density z).continuousAt

lemma law_inside (h : LogConcaveLaw F g ψ) (z : ℝ) : 0 < F z ∧ F z < 1 := ⟨h.F_pos z, h.F_lt_one z⟩

lemma law_takes (h : LogConcaveLaw F g ψ) {q : ℝ} (h0 : 0 < q) (h1 : q < 1) : ∃ z, F z = q := by
  obtain ⟨a, ha⟩ := (h.low.eventually_lt_const h0).exists
  obtain ⟨b, hb⟩ := (h.high.eventually_const_lt h1).exists
  exact mem_range_of_exists_le_of_exists_ge (law_continuous h) ⟨a, ha.le⟩ ⟨b, hb.le⟩

/-! ## The units looked at once -/

lemma quarter_rise {p q : ℝ} (hp : 0 < p) (hpq : p < q) (hq : q ≤ 1 / 4) : log p + 3 * log (1 - p) < log q + 3 * log (1 - q) := by
  have q0 := hp.trans hpq
  have k1 := log_lt_sub_one_of_pos (div_pos hp q0) (by rw [Ne, div_eq_one_iff_eq q0.ne']; exact hpq.ne)
  have k2 := log_le_sub_one_of_pos (show 0 < (1 - p) / (1 - q) from div_pos (by linarith) (by linarith))
  rw [log_div hp.ne' q0.ne'] at k1
  rw [log_div (by linarith) (by linarith)] at k2
  have e1 : p / q - 1 = -(q - p) / q := by field_simp; ring
  have e2 : (1 - p) / (1 - q) - 1 = (q - p) / (1 - q) := by have : 1 - q ≠ 0 := by linarith
                                                            field_simp; ring
  have k3 : 3 * ((q - p) / (1 - q)) ≤ (q - p) / q := by
    rw [mul_div_assoc', div_le_div_iff₀ (by linarith) q0]; nlinarith
  have e3 : -(q - p) / q = -((q - p) / q) := neg_div _ _
  linarith

lemma quarter_fall {p q : ℝ} (hq : 1 / 4 ≤ q) (hpq : q < p) (hp : p < 1) : log p + 3 * log (1 - p) < log q + 3 * log (1 - q) := by
  have q0 : 0 < q := by linarith
  have k1 := log_lt_sub_one_of_pos (div_pos (q0.trans hpq) q0) (by rw [Ne, div_eq_one_iff_eq q0.ne']; exact hpq.ne')
  have k2 := log_le_sub_one_of_pos (show 0 < (1 - p) / (1 - q) from div_pos (by linarith) (by linarith))
  rw [log_div (q0.trans hpq).ne' q0.ne'] at k1
  rw [log_div (by linarith) (by linarith)] at k2
  have e1 : p / q - 1 = (p - q) / q := by field_simp
  have e2 : (1 - p) / (1 - q) - 1 = -((p - q) / (1 - q)) := by have : 1 - q ≠ 0 := by linarith
                                                               field_simp; ring
  have k3 : (p - q) / q ≤ 3 * ((p - q) / (1 - q)) := by
    rw [mul_div_assoc', div_le_div_iff₀ q0 (by linarith)]; nlinarith
  linarith

/-- Away from its highest place the term of the units looked at once is lower by a fixed number. -/
lemma look_sep (h : LogConcaveLaw F g ψ) {z : ℝ} (hz : F z = 1 / 4) {r : ℝ} (hr : 0 < r) : ∃ eps, 0 < eps ∧ ∀ m, r ≤ |m - z| → lookTerm F m ≤ lookTerm F z - eps := by
  have mono := h.strictMono
  have k1 : lookTerm F (z - r) < lookTerm F z := by
    unfold lookTerm; exact quarter_rise (law_inside h _).1 (mono (by linarith)) hz.le
  have k2 : lookTerm F (z + r) < lookTerm F z := by
    unfold lookTerm; exact quarter_fall hz.ge (mono (by linarith)) (law_inside h _).2
  refine ⟨min (lookTerm F z - lookTerm F (z - r)) (lookTerm F z - lookTerm F (z + r)), lt_min (sub_pos.2 k1) (sub_pos.2 k2), fun m hm => ?_⟩
  rcases le_abs.1 hm with h1 | h1
  · have : lookTerm F m ≤ lookTerm F (z + r) := by
      rcases eq_or_lt_of_le (show z + r ≤ m by linarith) with e | e
      · rw [e]
      · unfold lookTerm; exact (quarter_fall (by rw [← hz]; exact (mono (by linarith)).le) (mono e) (law_inside h _).2).le
    linarith [min_le_right (lookTerm F z - lookTerm F (z - r)) (lookTerm F z - lookTerm F (z + r))]
  · have : lookTerm F m ≤ lookTerm F (z - r) := by
      rcases eq_or_lt_of_le (show m ≤ z - r by linarith) with e | e
      · rw [e]
      · unfold lookTerm; exact (quarter_rise (law_inside h _).1 (mono e) (by rw [← hz]; exact (mono (by linarith)).le)).le
    linarith [min_le_left (lookTerm F z - lookTerm F (z - r)) (lookTerm F z - lookTerm F (z + r))]

/-- And it falls below every number far out. -/
lemma look_far (h : LogConcaveLaw F g ψ) (c : ℝ) : ∃ R, 0 < R ∧ ∀ m, R < |m| → lookTerm F m < c := by
  have neg : ∀ m, log (F m) ≤ 0 ∧ log (1 - F m) ≤ 0 := fun m => by
    obtain ⟨h1, h2⟩ := law_inside h m
    exact ⟨log_nonpos h1.le h2.le, log_nonpos (by linarith) (by linarith)⟩
  have low : Tendsto (fun m => log (F m)) atBot atBot := tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨h.low, Eventually.of_forall fun m => (law_inside h m).1⟩)
  have high : Tendsto (fun m => log (1 - F m)) atTop atBot := by
    refine tendsto_log_nhdsGT_zero.comp (tendsto_nhdsWithin_iff.2 ⟨?_, Eventually.of_forall fun m => sub_pos.2 (law_inside h m).2⟩)
    have := h.high.const_sub 1; rwa [sub_self] at this
  obtain ⟨a, ha⟩ := (low.eventually_lt_atBot c).exists_forall_of_atBot
  obtain ⟨b, hb⟩ := (high.eventually_lt_atBot (c / 3)).exists_forall_of_atTop
  refine ⟨|a| + |b| + 1, by positivity, fun m hm => ?_⟩
  unfold lookTerm
  rcases lt_abs.1 hm with h1 | h1
  · have := hb m (by linarith [le_abs_self b, abs_nonneg a]); linarith [(neg m).1]
  · have := ha m (by linarith [neg_abs_le a, abs_nonneg b]); linarith [(neg m).2]

/-! ## The units in a window -/

lemma window_parts (h : LogConcaveLaw F g ψ) (m : ℝ) (ht : 0 < tau) : 0 < F m - F (m - tau) ∧ 0 < F (m + tau) - F m :=
  ⟨sub_pos.2 (h.strictMono (by linarith)), sub_pos.2 (h.strictMono (by linarith))⟩

lemma window_nonpos (h : LogConcaveLaw F g ψ) (m : ℝ) (ht : 0 < tau) : windowTerm F m tau ≤ 0 := by
  obtain ⟨h1, h2⟩ := window_parts h m ht
  have k1 := log_le_log h1 (show F m - F (m - tau) ≤ F (m + tau) - F (m - tau) by linarith)
  have k2 := log_le_log h2 (show F (m + tau) - F m ≤ F (m + tau) - F (m - tau) by linarith)
  unfold windowTerm; linarith

lemma window_continuousAt (h : LogConcaveLaw F g ψ) {q : ℝ × ℝ} (hq : 0 < q.2) : ContinuousAt (fun q : ℝ × ℝ => windowTerm F q.1 q.2) q := by
  have c := law_continuous h
  obtain ⟨h1, h2⟩ := window_parts h q.1 hq
  have c1 : Continuous fun q : ℝ × ℝ => F q.1 := c.comp continuous_fst
  have c2 : Continuous fun q : ℝ × ℝ => F (q.1 - q.2) := c.comp (continuous_fst.sub continuous_snd)
  have c3 : Continuous fun q : ℝ × ℝ => F (q.1 + q.2) := c.comp (continuous_fst.add continuous_snd)
  exact ((((c1.sub c2).continuousAt).log h1.ne').add ((((c3.sub c1).continuousAt).log h2.ne').const_mul 2)).sub ((((c3.sub c2).continuousAt).log (ne_of_gt (show 0 < F (q.1 + q.2) - F (q.1 - q.2) by linarith))).const_mul 3)

lemma window_small (h : LogConcaveLaw F g ψ) (m : ℝ) : Tendsto (fun tau => windowTerm F m tau) (𝓝[>] 0) (𝓝 (log (1 / 8))) := by
  have pos : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t := self_mem_nhdsWithin
  have up : Tendsto (fun t => (F (m + t) - F m) / t) (𝓝[>] 0) (𝓝 (g m)) := by
    have := ((h.density m).tendsto_slope_zero).mono_left (nhdsWithin_mono (0 : ℝ) (fun x hx => ne_of_gt hx : Ioi (0 : ℝ) ⊆ {0}ᶜ))
    exact this.congr fun t => by rw [smul_eq_mul]; ring
  have down : Tendsto (fun t => (F m - F (m - t)) / t) (𝓝[>] 0) (𝓝 (g m)) := by
    have k := ((h.density m).tendsto_slope_zero).mono_left (nhdsWithin_mono (0 : ℝ) (fun x hx => ne_of_lt hx : Iio (0 : ℝ) ⊆ {0}ᶜ))
    have n : Tendsto (fun t : ℝ => -t) (𝓝[>] 0) (𝓝[<] 0) := by
      refine tendsto_nhdsWithin_iff.2 ⟨?_, pos.mono fun t ht => neg_lt_zero.2 ht⟩
      have := (continuous_neg (G := ℝ)).tendsto 0; rw [neg_zero] at this; exact this.mono_left nhdsWithin_le_nhds
    refine (k.comp n).congr fun t => ?_
    simp only [Function.comp, smul_eq_mul]
    rw [← sub_eq_add_neg, inv_neg]; ring
  have g0 := h.pos m
  have k := ((down.log g0.ne').add ((up.log g0.ne').const_mul 2)).sub (((down.add up).log (by linarith)).const_mul 3)
  have e : log (g m) + 2 * log (g m) - 3 * log (g m + g m) = log (1 / 8) := by
    rw [← two_mul, log_mul two_ne_zero g0.ne', one_div, log_inv, show (8 : ℝ) = 2 ^ 3 by norm_num, log_pow]; push_cast; ring
  rw [e] at k
  refine k.congr' (pos.mono fun t ht => ?_)
  have ht : 0 < t := ht
  obtain ⟨h1, h2⟩ := window_parts h m ht
  simp only [windowTerm]
  rw [← add_div, log_div h1.ne' ht.ne', log_div h2.ne' ht.ne', log_div (by linarith) ht.ne', show F m - F (m - t) + (F (m + t) - F m) = F (m + t) - F (m - t) by ring]; ring

lemma window_large (h : LogConcaveLaw F g ψ) (hz : F m = 1 / 4) : Tendsto (fun tau => windowTerm F m tau) atTop (𝓝 (log (9 / 64))) := by
  have c1 : Tendsto (fun t => F (m - t)) atTop (𝓝 0) := h.low.comp (tendsto_atBot_add_const_left atTop m tendsto_neg_atTop_atBot)
  have c2 : Tendsto (fun t => F (m + t)) atTop (𝓝 1) := h.high.comp (tendsto_atTop_add_const_left atTop m tendsto_id)
  have k := (((c1.const_sub (F m)).log (by rw [hz]; norm_num)).add (((c2.sub_const (F m)).log (by rw [hz]; norm_num)).const_mul 2)).sub (((c2.sub c1).log (by norm_num)).const_mul 3)
  have e : log (F m - 0) + 2 * log (1 - F m) - 3 * log (1 - 0) = log (9 / 64) := by
    rw [hz, sub_zero, sub_zero, log_one, show (9 / 64 : ℝ) = 1 / 4 * (3 / 4) ^ 2 by norm_num, log_mul (by norm_num) (by norm_num), log_pow]; norm_num
  rw [e] at k; exact k

lemma window_best (h : LogConcaveLaw F g ψ) (hz : F m = 1 / 4) : ∃ tau, 0 < tau ∧ windowTerm F m tau = log (4 / 27) := by
  have c := law_continuous h
  set q : ℝ → ℝ := fun t => (F (m + t) - F m) - 2 * (F m - F (m - t)) with hq
  have cq : Continuous q := by
    have c1 : Continuous fun t => F (m + t) := c.comp (continuous_const.add continuous_id)
    have c2 : Continuous fun t => F (m - t) := c.comp (continuous_const.sub continuous_id)
    exact (c1.sub continuous_const).sub (continuous_const.mul (continuous_const.sub c2))
  -- below 0 at a small size
  have small : ∃ t, 0 < t ∧ q t < 0 := by
    have d : HasDerivAt q (g m - 2 * g m) 0 := by
      have k1 : HasDerivAt (fun t => F (m + t)) (g m) 0 := by
        have := (show HasDerivAt F (g m) (m + 0) by rw [add_zero]; exact h.density m).comp (0 : ℝ) ((hasDerivAt_id (0 : ℝ)).const_add m)
        exact this.congr_deriv (by ring)
      have k2 : HasDerivAt (fun t => F (m - t)) (-g m) 0 := by
        have := (show HasDerivAt F (g m) (m - 0) by rw [sub_zero]; exact h.density m).comp (0 : ℝ) ((hasDerivAt_id (0 : ℝ)).const_sub m)
        exact this.congr_deriv (by ring)
      exact ((k1.sub_const (F m)).sub ((k2.const_sub (F m)).const_mul 2)).congr_deriv (by ring)
    have := (hasDerivAt_iff_tendsto_slope_zero.1 d).mono_left (nhdsWithin_mono (0 : ℝ) (fun x hx => ne_of_gt hx : Ioi (0 : ℝ) ⊆ {0}ᶜ))
    have g0 := h.pos m
    obtain ⟨t, h1, h2⟩ := ((this.eventually_lt_const (show g m - 2 * g m < 0 by linarith)).and self_mem_nhdsWithin).exists
    have h2 : 0 < t := h2
    have e0 : q 0 = 0 := by simp [hq]
    rw [zero_add, e0, sub_zero, smul_eq_mul] at h1
    exact ⟨t, h2, by by_contra hn; have := mul_nonneg (inv_pos.2 h2).le (not_lt.1 hn); linarith⟩
  have large : ∃ t, 0 < t ∧ 0 < q t := by
    have c1 : Tendsto (fun t => F (m - t)) atTop (𝓝 0) := h.low.comp (tendsto_atBot_add_const_left atTop m tendsto_neg_atTop_atBot)
    have c2 : Tendsto (fun t => F (m + t)) atTop (𝓝 1) := h.high.comp (tendsto_atTop_add_const_left atTop m tendsto_id)
    have k := (c2.sub_const (F m)).sub ((c1.const_sub (F m)).const_mul 2)
    obtain ⟨t, h1, h2⟩ := ((k.eventually_const_lt (show (0 : ℝ) < 1 - F m - 2 * (F m - 0) by rw [hz]; norm_num)).and (eventually_gt_atTop 0)).exists
    exact ⟨t, h2, h1⟩
  obtain ⟨a, a0, ha⟩ := small
  obtain ⟨b, b0, hb⟩ := large
  obtain ⟨t, ht, e⟩ := isPreconnected_Ioi.intermediate_value (s := Ioi (0 : ℝ)) (mem_Ioi.2 a0) (mem_Ioi.2 b0) cq.continuousOn ⟨ha.le, hb.le⟩
  have ht : 0 < t := ht
  refine ⟨t, ht, ?_⟩
  obtain ⟨h1, h2⟩ := window_parts h m ht
  have e : F (m + t) - F m = 2 * (F m - F (m - t)) := sub_eq_zero.1 e
  unfold windowTerm
  rw [show F (m + t) - F (m - t) = 3 * (F m - F (m - t)) by linarith, e, log_mul two_ne_zero h1.ne', log_mul three_ne_zero h1.ne', log_div (by norm_num) (by norm_num), show (4 : ℝ) = 2 ^ 2 by norm_num,
    show (27 : ℝ) = 3 ^ 3 by norm_num, log_pow, log_pow]
  push_cast; ring

/-! ## Many sizes -/

/-- The windows of all sizes together, at the shape `b`. -/
noncomputable def windowSum (F : ℝ → ℝ) {K : ℕ} (s : Fin K → ℝ) (m b : ℝ) : ℝ := ∑ i, windowTerm F m (b * s i)

/-- There are `K` sizes, `K` shapes, and `K + 1` shapes between them, where the sum is lower. -/
lemma scales (h : LogConcaveLaw F g ψ) (hz : F m = 1 / 4) (K : ℕ) : ∃ (s : Fin K → ℝ) (b β : ℕ → ℝ), (∀ i, 0 < s i) ∧ (∀ j, 0 < β j ∧ β j < b j ∧ b j < β (j + 1)) ∧
    ∀ j < K, windowSum F s m (β j) < windowSum F s m (b j) ∧ windowSum F s m (β (j + 1)) < windowSum F s m (b j) := by
  obtain ⟨T, T0, hT⟩ := window_best h hz
  have d0 : log (9 / 64) < log (4 / 27) := log_lt_log (by norm_num) (by norm_num)
  have d1 : log (1 / 8) < log (9 / 64) := log_lt_log (by norm_num) (by norm_num)
  set eta := (log (4 / 27) - log (9 / 64)) / (2 * K + 1) with heta
  have K0 : (0 : ℝ) ≤ K := Nat.cast_nonneg K
  have eta0 : 0 < eta := div_pos (by linarith) (by linarith)
  have eta1 : 2 * K * eta < log (4 / 27) - log (9 / 64) := by
    have : eta * (2 * K + 1) = log (4 / 27) - log (9 / 64) := by rw [heta]; field_simp
    linarith
  -- how small and how large
  obtain ⟨d, dp, hd⟩ : ∃ d, 0 < d ∧ ∀ tau, 0 < tau → tau ≤ d → |windowTerm F m tau - log (1 / 8)| < eta := by
    have := Metric.tendsto_nhds.1 (window_small h m) eta eta0
    obtain ⟨d, dp, hd⟩ := mem_nhdsGT_iff_exists_Ioc_subset.1 this
    exact ⟨d, dp, fun tau h1 h2 => hd ⟨h1, h2⟩⟩
  obtain ⟨D, hD⟩ := (Metric.tendsto_nhds.1 (window_large h hz) eta eta0).exists_forall_of_atTop
  set t := min (1 / 2) (min (d / T) (T / (|D| + 1))) with ht
  have t0 : 0 < t := lt_min (by norm_num) (lt_min (div_pos dp T0) (by positivity))
  have t1 : t < 1 := (min_le_left _ _).trans_lt (by norm_num)
  have ts : T * t ≤ d := by
    have : t ≤ d / T := (min_le_right _ _).trans (min_le_left _ _)
    rw [le_div_iff₀ T0] at this; linarith
  have tl : D ≤ T * t⁻¹ := by
    have : t ≤ T / (|D| + 1) := (min_le_right _ _).trans (min_le_right _ _)
    rw [le_div_iff₀ (by positivity)] at this
    rw [← div_eq_mul_inv, le_div_iff₀ t0]
    nlinarith [le_abs_self D]
  have pw : ∀ n : ℤ, 0 < t ^ n := fun n => zpow_pos t0 n
  -- a power of `t` that is not 0 makes the window small, or large
  have small : ∀ n : ℤ, 1 ≤ n → |windowTerm F m (T * t ^ n) - log (1 / 8)| < eta := fun n hn => by
    refine hd _ (mul_pos T0 (pw n)) (le_trans (mul_le_mul_of_nonneg_left ?_ T0.le) ts)
    have := zpow_le_zpow_right_of_le_one₀ t0 t1.le hn
    rwa [zpow_one] at this
  have large : ∀ n : ℤ, n ≤ -1 → |windowTerm F m (T * t ^ n) - log (9 / 64)| < eta := fun n hn => by
    refine hD _ (tl.trans (mul_le_mul_of_nonneg_left ?_ T0.le))
    have := zpow_le_zpow_right_of_le_one₀ t0 t1.le hn
    rwa [zpow_neg_one] at this
  have lt : ∀ a b : ℤ, a < b → T * t ^ b < T * t ^ a := fun a b hab => mul_lt_mul_of_pos_left (zpow_lt_zpow_right_of_lt_one₀ t0 t1 hab) T0
  refine ⟨fun i => t ^ (2 * (i : ℤ)), fun j => T * t ^ (-2 * (j : ℤ)), fun j => T * t ^ (-2 * (j : ℤ) + 1), fun i => pw _, fun j => ⟨mul_pos T0 (pw _), lt _ _ (by omega), lt _ _ (by push_cast; omega)⟩, fun j hj => ?_⟩
  have e : ∀ a b : ℤ, T * t ^ a * t ^ b = T * t ^ (a + b) := fun a b => by rw [mul_assoc, ← zpow_add₀ t0.ne']
  -- one size gains, the others lose little
  have total : ∀ (A B : Fin K → ℝ) (δ : ℝ), 2 * K * eta < δ → (∀ i : Fin K, (i : ℕ) = j → A i + δ ≤ B i + 2 * eta) → (∀ i : Fin K, (i : ℕ) ≠ j → A i ≤ B i + 2 * eta) → ∑ i, A i < ∑ i, B i := by
    intro A B δ hδ h1 h2
    have k : ∑ i, (A i + if (i : ℕ) = j then δ else 0) ≤ ∑ i, (B i + 2 * eta) := Finset.sum_le_sum fun i _ => by
      by_cases hi : (i : ℕ) = j
      · rw [ite_eq_left hi]; exact h1 i hi
      · rw [ite_eq_right hi, add_zero]; exact h2 i hi
    rw [Finset.sum_add_distrib, Finset.sum_add_distrib] at k
    have e1 : ∑ i : Fin K, (if (i : ℕ) = j then δ else 0) = δ := by
      rw [Finset.sum_eq_single (⟨j, hj⟩ : Fin K)]
      · simp
      · intro i _ hi; exact ite_eq_right fun h => hi (Fin.ext h)
      · intro h; exact absurd (Finset.mem_univ _) h
    rw [e1, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul] at k
    linarith
  have at_best : ∀ i : Fin K, (i : ℕ) = j → windowTerm F m (T * t ^ (-2 * (j : ℤ) + 2 * (i : ℤ))) = log (4 / 27) := fun i hi => by
    rw [hi, show -2 * (j : ℤ) + 2 * (j : ℤ) = 0 by ring, zpow_zero, mul_one]; exact hT
  constructor
  · simp only [windowSum, e]
    refine total _ _ (log (4 / 27) - log (1 / 8)) (by linarith) (fun i hi => ?_) fun i hi => ?_
    · rw [at_best i hi]
      have := (abs_lt.1 (small (-2 * (j : ℤ) + 1 + 2 * (i : ℤ)) (by omega))).2
      linarith
    · rcases lt_or_gt_of_ne hi with c | c
      · have k1 := (abs_lt.1 (large (-2 * (j : ℤ) + 1 + 2 * (i : ℤ)) (by omega))).2
        have k2 := (abs_lt.1 (large (-2 * (j : ℤ) + 2 * (i : ℤ)) (by omega))).1
        linarith
      · have k1 := (abs_lt.1 (small (-2 * (j : ℤ) + 1 + 2 * (i : ℤ)) (by omega))).2
        have k2 := (abs_lt.1 (small (-2 * (j : ℤ) + 2 * (i : ℤ)) (by omega))).1
        linarith
  · simp only [windowSum, e]
    refine total _ _ (log (4 / 27) - log (9 / 64)) eta1 (fun i hi => ?_) fun i hi => ?_
    · rw [at_best i hi]
      have := (abs_lt.1 (large (-2 * ((j + 1 : ℕ) : ℤ) + 1 + 2 * (i : ℤ)) (by push_cast; omega))).2
      linarith
    · rcases lt_or_gt_of_ne hi with c | c
      · have k1 := (abs_lt.1 (large (-2 * ((j + 1 : ℕ) : ℤ) + 1 + 2 * (i : ℤ)) (by push_cast; omega))).2
        have k2 := (abs_lt.1 (large (-2 * (j : ℤ) + 2 * (i : ℤ)) (by omega))).1
        linarith
      · have k1 := (abs_lt.1 (small (-2 * ((j + 1 : ℕ) : ℤ) + 1 + 2 * (i : ℤ)) (by push_cast; omega))).2
        have k2 := (abs_lt.1 (small (-2 * (j : ℤ) + 2 * (i : ℤ)) (by omega))).1
        linarith

/-- With many units looked at once, a term that is at most 0 and is below `v` at their best place does not lift any place to their best value and `v`. -/
lemma pinned (h : LogConcaveLaw F g ψ) (hz : F m = 1 / 4) {V : ℝ → ℝ} (hV : ContinuousAt V m) (h0 : ∀ x, V x ≤ 0) {v : ℝ} (hv : V m < v) :
    ∃ N0 : ℕ, ∀ N : ℕ, N0 ≤ N → ∀ x, N * lookTerm F x + V x < N * lookTerm F m + v := by
  obtain ⟨r, r0, hr⟩ := Metric.eventually_nhds_iff.1 (hV.eventually_lt_const hv)
  obtain ⟨eps, e0, hsep⟩ := look_sep h hz r0
  obtain ⟨N0, hN0⟩ := exists_nat_gt (-v / eps)
  refine ⟨N0, fun N hN x => ?_⟩
  have N1 : (0 : ℝ) ≤ N := Nat.cast_nonneg N
  by_cases hx : |x - m| < r
  · have k1 := hr (show dist x m < r by rw [Real.dist_eq]; exact hx)
    have k2 : lookTerm F x ≤ lookTerm F m := by
      by_cases e : x = m
      · rw [e]
      · obtain ⟨eps', e1, h'⟩ := look_sep h hz (abs_pos.2 (sub_ne_zero.2 e))
        have := h' x le_rfl; linarith
    have := mul_le_mul_of_nonneg_left k2 N1
    linarith
  · have k1 := mul_le_mul_of_nonneg_left (hsep x (not_lt.1 hx)) N1
    have k2 : -v < N * eps := by
      rw [div_lt_iff₀ e0] at hN0
      have : (N0 : ℝ) ≤ N := Nat.cast_le.2 hN
      nlinarith
    have := h0 x
    linarith

#print axioms scales
#print axioms pinned

end Surpyval.TruncatedRegressions
