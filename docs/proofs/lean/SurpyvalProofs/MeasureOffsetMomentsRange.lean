import SurpyvalProofs.MeasureOffsetMomentsLimits

/-!
# One late entry: which skewness goes with a given spread

For Theorem 4 of `docs/proofs/moments_offset_windows.rst`, "One `t`" and "The skewness" of its proof. Let `r` be a spread and `t_r` the one with `W t_r = r`.

* `gumbel_end`: the lower end of `K`, for `t → 0`, is the skewness of `log S`, a Gumbel.
* `one_gompertz`: for `r < 1` there is just one `w` for which `log (1 + w S)` has the spread `r`. `one_lomax`: for `r > 1` that of `exp (w S) - 1` is `r` just for `w = (r ^ 2 - 1) / (2 r ^ 2)`.
* `low_skew_range`: for `r < 1` the functions `bend w t` with the spread `r` have the `t < t_r`, and their skewness takes just the values between that of `log (1 + w S)` and `K t_r`.
* `high_skew_range`: for `r > 1` they have the `t > t_r`, and it takes just the values above `K t_r` and below that of `exp (w S) - 1`, or all above `K t_r` where this has no finite mean cube.
* `one_spread_range`: the spread is 1 just for `t = 1`, and then the skewness is 2.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsRange

open MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsLimits

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Two lemmas on functions of one number -/

/-- A continuous function on `(0, ∞)` takes all values between its limits. -/
lemma cross {f : ℝ → ℝ} {A B r : ℝ} (hc : ContinuousOn f (Ioi 0)) (hA : Tendsto f (𝓝[>] 0) (𝓝 A)) (hB : Tendsto f atTop (𝓝 B)) (h : A < r ∧ r < B ∨ B < r ∧ r < A) :
    ∃ w, 0 < w ∧ f w = r := by
  have pos : ∀ᶠ w : ℝ in 𝓝[>] 0, 0 < w := self_mem_nhdsWithin
  rcases h with ⟨h1, h2⟩ | ⟨h1, h2⟩
  · obtain ⟨x, x1, x0⟩ := ((hA.eventually (gt_mem_nhds h1)).and pos).exists
    obtain ⟨y, y1, y0⟩ := ((hB.eventually (lt_mem_nhds h2)).and (eventually_gt_atTop 0)).exists
    obtain ⟨w, w0, hw⟩ := isPreconnected_Ioi.intermediate_value (show x ∈ Ioi 0 from x0) (show y ∈ Ioi 0 from y0) hc ⟨x1.le, y1.le⟩
    exact ⟨w, w0, hw⟩
  · obtain ⟨x, x1, x0⟩ := ((hA.eventually (lt_mem_nhds h2)).and pos).exists
    obtain ⟨y, y1, y0⟩ := ((hB.eventually (gt_mem_nhds h1)).and (eventually_gt_atTop 0)).exists
    obtain ⟨w, w0, hw⟩ := isPreconnected_Ioi.intermediate_value (show y ∈ Ioi 0 from y0) (show x ∈ Ioi 0 from x0) hc ⟨y1.le, x1.le⟩
    exact ⟨w, w0, hw⟩

/-- A function that strictly rises is above its limit at the left end, and below that at the right. -/
lemma above_left {k : ℝ → ℝ} {S : Set ℝ} (hk : StrictMonoOn k S) {l : Filter ℝ} [l.NeBot] (hl : ∀ z ∈ S, ∀ᶠ x in l, x ∈ S ∧ x < z) {G : ℝ} (h : Tendsto k l (𝓝 G)) :
    ∀ t ∈ S, G < k t := fun t ht => by
  obtain ⟨x, x1, x2⟩ := (hl t ht).exists
  refine lt_of_le_of_lt (le_of_tendsto h ?_) (hk x1 ht x2)
  filter_upwards [hl x x1] with y hy using (hk hy.1 x1 hy.2).le

lemma below_right {k : ℝ → ℝ} {S : Set ℝ} (hk : StrictMonoOn k S) {l : Filter ℝ} [l.NeBot] (hl : ∀ z ∈ S, ∀ᶠ x in l, x ∈ S ∧ z < x) {G : ℝ} (h : Tendsto k l (𝓝 G)) :
    ∀ t ∈ S, k t < G := fun t ht => by
  obtain ⟨x, x1, x2⟩ := (hl t ht).exists
  refine lt_of_lt_of_le (hk ht x1 x2) (ge_of_tendsto h ?_)
  filter_upwards [hl x x1] with y hy using (hk x1 hy.1 hy.2).le

/-! ## The lower end of `K` -/

lemma log_growth {s : ℝ} (hs : 0 < s) : |log s| * (1 + s) ≤ 9 * s ^ (-(1 / 8) : ℝ) * (1 + s) ^ 3 := by
  have x0 := rpow_pos_of_pos hs (-(1 / 8))
  have a : |log s| ≤ 8 * s ^ (-(1 / 8) : ℝ) + s := by
    rcases le_total 1 s with h | h
    · rw [abs_of_nonneg (log_nonneg h)]; linarith [log_le_sub_one_of_pos hs]
    · rw [abs_of_nonpos (log_nonpos hs.le h)]
      have := log_le_sub_one_of_pos x0
      rw [log_rpow hs] at this; linarith
  have b : s ≤ s ^ (-(1 / 8) : ℝ) * (1 + s) ^ 2 := by
    calc s = s ^ (-(1 / 8) : ℝ) * s ^ (9 / 8 : ℝ) := by rw [← rpow_add hs]; norm_num
      _ ≤ s ^ (-(1 / 8) : ℝ) * (1 + s) ^ (2 : ℝ) := mul_le_mul_of_nonneg_left
          ((rpow_le_rpow hs.le (by linarith) (by norm_num)).trans (rpow_le_rpow_of_exponent_le (by linarith) (by norm_num))) x0.le
      _ = _ := by rw [show (2 : ℝ) = ((2 : ℕ) : ℝ) by norm_num, rpow_natCast]
  have c : 8 * s ^ (-(1 / 8) : ℝ) ≤ 8 * s ^ (-(1 / 8) : ℝ) * (1 + s) ^ 2 := le_mul_of_one_le_right (by positivity) (one_le_pow₀ (by linarith))
  calc |log s| * (1 + s) ≤ (9 * s ^ (-(1 / 8) : ℝ) * (1 + s) ^ 2) * (1 + s) := mul_le_mul_of_nonneg_right (by linarith) (by linarith)
    _ = _ := by ring

lemma log_bound_pow {k : ℕ} (hk : k ≤ 3) : Integrable (fun s : ℝ => (9 * s ^ (-(1 / 8) : ℝ) * (1 + s) ^ 3) ^ k) expo := by
  rw [exp_integrable]
  have I : IntegrableOn (fun s : ℝ => ∑ i ∈ Finset.range (3 * k + 1), 9 ^ k * ((3 * k).choose i : ℝ) * (exp (-s) * s ^ ((i : ℝ) - k / 8 + 1 - 1))) (Ioi 0) := by
    refine integrable_finsetSum _ fun i _ => (GammaIntegral_convergent ?_).const_mul _
    have : (k : ℝ) ≤ 3 := by exact_mod_cast hk
    have := Nat.cast_nonneg (α := ℝ) i
    linarith
  refine I.congr_fun (fun s hs => ?_) measurableSet_Ioi
  have hs : 0 < s := hs
  simp only
  rw [mul_pow, mul_pow, ← pow_mul, ← rpow_natCast (s ^ _) k, ← rpow_mul hs.le, add_comm 1 s, add_pow, Finset.mul_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [show (i : ℝ) - k / 8 + 1 - 1 = -(1 / 8) * k + i by ring, rpow_add hs, rpow_natCast]; simp; ring

/-- **The lower end of `K`** is the skewness of `log S`, a Gumbel: `K t` goes to it for `t → 0`, and is above it. -/
theorem gumbel_end : Tendsto K (𝓝[>] 0) (𝓝 (skewP log)) ∧ ∀ t, 0 < t → skewP log < K t := by
  have tp : ∀ᶠ t : ℝ in 𝓝[>] 0, t ∈ Ioi (0 : ℝ) := self_mem_nhdsWithin
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have e : ∀ {t s : ℝ}, 0 < s → power t s - 1 = exp (t * log s) - 1 := fun {t s} hs => by rw [power, rpow_def_of_pos hs, mul_comm]
  have M : ∀ k : ℕ, k ≤ 3 → Tendsto (fun t => mom (fun s => -(1 / t) + 1 / t * power t s) k) (𝓝[>] 0) (𝓝 (mom log k)) := fun k hk => by
    refine moment_limit k (Eventually.of_forall fun t => (show Measurable fun s => -(1 / t) + 1 / t * power t s by unfold power; fun_prop).aestronglyMeasurable) ?_ (log_bound_pow hk) fun s hs => ?_
    · filter_upwards [tp, t0.eventually (gt_mem_nhds one_pos)] with t h0 h1 s hs
      have h0 : 0 < t := h0
      refine le_trans ?_ (log_growth hs)
      obtain ⟨k1, k2⟩ := exp_squeeze (t * log s)
      rw [show -(1 / t) + 1 / t * power t s = (power t s - 1) / t by ring, e hs, abs_div, abs_of_pos h0, div_le_iff₀ h0]
      have g : exp (t * log s) ≤ 1 + s := by
        rw [mul_comm, ← rpow_def_of_pos hs]
        exact (rpow_le_rpow hs.le (by linarith) h0.le).trans ((rpow_le_rpow_of_exponent_le (by linarith) h1.le).trans_eq (rpow_one _))
      have g0 := exp_pos (t * log s)
      rcases le_total 0 (log s) with q | q
      · rw [abs_of_nonneg (by linarith [mul_nonneg h0.le q]), abs_of_nonneg q]
        nlinarith [mul_le_mul_of_nonneg_left g (mul_nonneg h0.le q)]
      · rw [abs_of_nonpos (by linarith [mul_nonneg h0.le (neg_nonneg.mpr q), mul_nonneg (mul_nonneg h0.le (neg_nonneg.mpr q)) g0.le]), abs_of_nonpos q]
        nlinarith [mul_nonneg (mul_nonneg h0.le (neg_nonneg.mpr q)) hs.le]
    · have U : Tendsto (fun t => log s * exp (t * log s)) (𝓝[>] 0) (𝓝 (log s)) := by
        have := ((continuous_exp.tendsto _).comp (t0.mul_const (log s))).const_mul (log s)
        simpa using this
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' tendsto_const_nhds U ?_ ?_
      · filter_upwards [tp] with t h0
        have h0 : 0 < t := h0
        rw [show -(1 / t) + 1 / t * power t s = (power t s - 1) / t by ring, e hs, le_div_iff₀ h0]; linarith [(exp_squeeze (t * log s)).1]
      · filter_upwards [tp] with t h0
        have h0 : 0 < t := h0
        rw [show -(1 / t) + 1 / t * power t s = (power t s - 1) / t by ring, e hs, div_le_iff₀ h0]; linarith [(exp_squeeze (t * log s)).2]
  have rl : Rising log := ⟨measurable_log, continuousOn_log.mono fun s hs => (ne_of_gt hs), strictMonoOn_log⟩
  have il : Integrable (fun s => log s ^ 2) expo := by
    refine (log_bound_pow (k := 2) (by norm_num)).mono' (measurable_log.pow_const 2).aestronglyMeasurable ?_
    filter_upwards [expo_after] with s hs
    rw [norm_pow, Real.norm_eq_abs]
    exact pow_le_pow_left₀ (abs_nonneg _) ((le_mul_of_one_le_right (abs_nonneg _) (by linarith)).trans (log_growth hs)) 2
  have L : Tendsto K (𝓝[>] 0) (𝓝 (skewP log)) := by
    refine (skew_tendsto (M 1 (by norm_num)) (M 2 (by norm_num)) (M 3 le_rfl) (rising_var rl il)).congr' ?_
    filter_upwards [tp] with t h0
    have c := power_curve h0
    obtain ⟨e1, e2, e3⟩ := mom_line c.meas (-(1 / t)) (1 / t) (power_pow h0 3)
    rw [skewP, e1, e2, e3, (line_three _ (one_div_pos.mpr h0) (rising_var c.rising (power_pow h0 2))).2]; rfl
  exact ⟨L, above_left K_mono (fun z hz => by filter_upwards [Ioo_mem_nhdsGT hz] with x hx using ⟨hx.1, hx.2⟩) L⟩

/-! ## The spread of `bend w t` in `w` -/

lemma spread_cont {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {w t : τ → ℝ} {w₀ t₀ : ℝ} (hw : Tendsto w l (𝓝 w₀)) (w0 : 0 < w₀) (ht : Tendsto t l (𝓝 t₀)) (t0 : 0 < t₀) :
    Tendsto (fun p => spread (bend (w p) (t p))) l (𝓝 (spread (bend w₀ t₀))) :=
  spread_tendsto (bend_cont hw w0 ht t0 1) (bend_cont hw w0 ht t0 2) ((bend_curve w0 t0).mean_pos (bend_pow w0 t0 2)).ne'

lemma spread_far {t : ℝ} (t0 : 0 < t) : Tendsto (fun w => spread (bend w t)) atTop (𝓝 (W t)) := by
  have h := spread_tendsto (bend_to_power (w := fun w : ℝ => w) (t := fun _ => t) tendsto_id tendsto_const_nhds t0 1)
    (bend_to_power (w := fun w : ℝ => w) (t := fun _ => t) tendsto_id tendsto_const_nhds t0 2) ((power_curve t0).mean_pos (power_pow t0 2)).ne'
  refine h.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with w hw using spread_times _ (rpow_pos_of_pos hw _)

lemma spread_held {t : ℝ} (t0 : 0 < t) : ContinuousOn (fun w => spread (bend w t)) (Ioi 0) := fun _ h0 =>
  ContinuousAt.continuousWithinAt (spread_cont tendsto_id h0 tendsto_const_nhds t0)

lemma bend_one (w : ℝ) : bend w 1 = fun s => w * power 1 s := by funext s; simp [bend, power]

lemma spread_one {w : ℝ} (hw : 0 < w) : spread (bend w 1) = 1 := by rw [bend_one, spread_times _ hw]; exact W_one

lemma skew_one {w : ℝ} (hw : 0 < w) : skewP (bend w 1) = 2 := by rw [bend_one, skew_times _ hw]; exact K_one

/-- The spread is below 1, 1 or above 1 as `t` is. -/
lemma spread_sides {w t : ℝ} (hw : 0 < w) (t0 : 0 < t) : (t < 1 → spread (bend w t) < 1) ∧ (1 < t → 1 < spread (bend w t)) :=
  ⟨fun h => by rw [← spread_one hw]; exact spread_bend_rises hw t0 h, fun h => by rw [← spread_one hw]; exact spread_bend_rises hw one_pos h⟩

/-- **The spread 1**: just the Exponential, and its skewness is 2. -/
theorem one_spread_range {w t : ℝ} (hw : 0 < w) (t0 : 0 < t) : spread (bend w t) = 1 ↔ t = 1 := by
  refine ⟨fun h => ?_, fun h => by rw [h]; exact spread_one hw⟩
  rcases lt_trichotomy t 1 with q | q | q
  · exact absurd h ((spread_sides hw t0).1 q).ne
  · exact q
  · exact absurd h ((spread_sides hw t0).2 q).ne'

/-- **The ends.** For `r < 1` there is just one `w` for which `log (1 + w S)` has the spread `r`. -/
theorem one_gompertz {r : ℝ} (r0 : 0 < r) (r1 : r < 1) : ∃! w, 0 < w ∧ spread (logRun w) = r := by
  have o : spread (power 1) = 1 := W_one
  obtain ⟨w, w0, hw⟩ := cross (fun w h0 => (logRun_cont h0).continuousWithinAt) logRun_small logRun_large (Or.inr ⟨r0, by rw [o]; exact r1⟩)
  refine ⟨w, ⟨w0, hw⟩, fun y ⟨y0, hy⟩ => ?_⟩
  rcases lt_trichotomy y w with q | q | q
  · have := spread_logRun_falls y0 q; rw [hw, hy] at this; exact absurd this (lt_irrefl r)
  · exact q
  · have := spread_logRun_falls w0 q; rw [hw, hy] at this; exact absurd this (lt_irrefl r)

/-- The `w` of the page for `r > 1`. -/
noncomputable def lomaxAt (r : ℝ) : ℝ := (r ^ 2 - 1) / (2 * r ^ 2)

lemma expRun_rises {x y : ℝ} (hx : 0 < x) (h : x < y) (hy : y < 1 / 2) : spread (expRun x) < spread (expRun y) := by
  rw [(exp_spread hx (h.trans hy)).2.2, (exp_spread (hx.trans h) hy).2.2]
  exact one_div_lt_one_div_of_lt (sqrt_pos.mpr (by linarith)) (sqrt_lt_sqrt (by linarith) (by linarith))

/-- For `r > 1` that of `exp (w S) - 1` is `r` just for `w = (r ^ 2 - 1) / (2 r ^ 2)`, among the `w < 1/2` for which it has a mean square. -/
theorem one_lomax {r : ℝ} (r1 : 1 < r) : (0 < lomaxAt r ∧ lomaxAt r < 1 / 2 ∧ spread (expRun (lomaxAt r)) = r) ∧
    ∀ w, 0 < w → w < 1 / 2 → spread (expRun w) = r → w = lomaxAt r := by
  have r0 : 0 < r := by linarith
  have a : 0 < lomaxAt r := div_pos (by nlinarith) (by positivity)
  have b : lomaxAt r < 1 / 2 := by rw [lomaxAt, div_lt_div_iff₀ (by positivity) (by norm_num)]; linarith
  have e : spread (expRun (lomaxAt r)) = r := by
    rw [(exp_spread a b).2.2, show 1 - 2 * lomaxAt r = (1 / r) ^ 2 by rw [lomaxAt]; field_simp; ring, sqrt_sq (by positivity), one_div_one_div]
  refine ⟨⟨a, b, e⟩, fun w w0 w1 hw => ?_⟩
  rcases lt_trichotomy w (lomaxAt r) with q | q | q
  · have := expRun_rises w0 q b; rw [hw, e] at this; exact absurd this (lt_irrefl r)
  · exact q
  · have := expRun_rises a q w1; rw [hw, e] at this; exact absurd this (lt_irrefl r)

/-! ## `r < 1` -/

section Low

variable {r tr : ℝ} (r1 : r < 1) (t0 : 0 < tr) (hW : W tr = r)

include r1 t0 hW

/-- Just the `t` below `t_r` have a `w`. -/
theorem low_who {t : ℝ} (ht : 0 < t) : (∃ w, 0 < w ∧ spread (bend w t) = r) ↔ t < tr := by
  have tr1 : tr < 1 := by
    by_contra q
    have := W_mono.monotoneOn (mem_Ioi.mpr (one_pos : (0 : ℝ) < 1)) t0 (not_lt.mp q)
    rw [W_one, hW] at this; linarith
  constructor
  · rintro ⟨w, w0, hw⟩
    have t1 : t < 1 := by
      by_contra q
      rcases (not_lt.mp q).eq_or_lt with q | q
      · rw [← q, spread_one w0] at hw; linarith
      · have := (spread_sides w0 ht).2 q; linarith
    have := spread_above_power ht t1 w0
    exact (W_mono.lt_iff_lt ht t0).mp (by rw [hW, ← hw]; exact this)
  · intro h
    refine cross (spread_held ht) (bend_small ht) (spread_far ht) (Or.inr ⟨?_, ?_⟩)
    · rw [← hW]; exact W_mono ht t0 h
    · exact r1.trans_eq W_one.symm

/-- **The skewness for `r < 1`** takes just the values between the two ends. -/
theorem low_skew_range {wG : ℝ} (w0 : 0 < wG) (hG : spread (logRun wG) = r) : skewP (logRun wG) < K tr ∧
    ∀ g, (∃ w t, 0 < w ∧ 0 < t ∧ spread (bend w t) = r ∧ skewP (bend w t) = g) ↔ skewP (logRun wG) < g ∧ g < K tr := by
  have tr1 : tr < 1 := by
    by_contra q
    have := W_mono.monotoneOn (mem_Ioi.mpr (one_pos : (0 : ℝ) < 1)) t0 (not_lt.mp q)
    rw [W_one, hW] at this; linarith
  have ex : ∀ t, ∃ w, t ∈ Ioo 0 tr → 0 < w ∧ spread (bend w t) = r := fun t => by
    by_cases h : t ∈ Ioo 0 tr
    · obtain ⟨w, hw⟩ := (low_who r1 t0 hW h.1).mpr h.2; exact ⟨w, fun _ => hw⟩
    · exact ⟨0, fun q => absurd q h⟩
  choose f hf using ex
  have lower : ∀ {x t : ℝ}, 0 < x → t ∈ Ioo 0 tr → r < spread (bend x t) → x < f t := fun {x t} x0 ht h => by
    by_contra q
    obtain ⟨a, b⟩ := hf t ht
    rcases (not_lt.mp q).eq_or_lt with q | q
    · rw [q] at b; linarith
    · have := spread_falls ht.1 (ht.2.trans tr1) a q; linarith
  have upper : ∀ {x t : ℝ}, 0 < x → t ∈ Ioo 0 tr → spread (bend x t) < r → f t < x := fun {x t} x0 ht h => by
    by_contra q
    obtain ⟨a, b⟩ := hf t ht
    rcases (not_lt.mp q).eq_or_lt with q | q
    · rw [← q] at b; linarith
    · have := spread_falls ht.1 (ht.2.trans tr1) x0 q; linarith
  have fc : ∀ t ∈ Ioo 0 tr, Tendsto f (𝓝 t) (𝓝 (f t)) := fun t ht => by
    obtain ⟨a, b⟩ := hf t ht
    have near : ∀ᶠ y in 𝓝 t, y ∈ Ioo 0 tr := isOpen_Ioo.mem_nhds ht
    refine tendsto_order.mpr ⟨fun x hx => ?_, fun x hx => ?_⟩
    · rcases le_or_gt x 0 with q | q
      · filter_upwards [near] with y hy using q.trans_lt (hf y hy).1
      · have := spread_falls ht.1 (ht.2.trans tr1) q hx
        rw [b] at this
        filter_upwards [near, (spread_cont tendsto_const_nhds q tendsto_id ht.1).eventually (lt_mem_nhds this)] with y hy hy' using lower q hy hy'
    · have := spread_falls ht.1 (ht.2.trans tr1) a hx
      rw [b] at this
      filter_upwards [near, (spread_cont tendsto_const_nhds (a.trans hx) tendsto_id ht.1).eventually (gt_mem_nhds this)] with y hy hy' using upper (a.trans hx) hy hy'
  have kc : ContinuousOn (fun t => skewP (bend (f t) t)) (Ioo 0 tr) := fun t ht => by
    have a := (hf t ht).1
    have c := fun k => bend_cont (fc t ht) a tendsto_id ht.1 k
    exact ContinuousAt.continuousWithinAt (skew_tendsto (c 1) (c 2) (c 3) (rising_var (bend_curve a ht.1).rising (bend_pow a ht.1 2)))
  have km : StrictMonoOn (fun t => skewP (bend (f t) t)) (Ioo 0 tr) := fun t ht t' ht' h =>
    skew_bend_lt (hf t ht).1 (hf t' ht').1 ht.1 h ((hf t ht).2.trans (hf t' ht').2.symm)
  have l0 : ∀ z ∈ Ioo 0 tr, ∀ᶠ x in 𝓝[>] (0 : ℝ), x ∈ Ioo 0 tr ∧ x < z := fun z hz => by
    filter_upwards [Ioo_mem_nhdsGT hz.1] with x hx using ⟨⟨hx.1, hx.2.trans hz.2⟩, hx.2⟩
  have lr : ∀ z ∈ Ioo 0 tr, ∀ᶠ x in 𝓝[<] tr, x ∈ Ioo 0 tr ∧ z < x := fun z hz => by
    filter_upwards [Ioo_mem_nhdsLT hz.2] with x hx using ⟨⟨hz.1.trans hx.1, hx.2⟩, hx.1⟩
  have hmid : tr / 2 ∈ Ioo 0 tr := ⟨by linarith, by linarith⟩
  have in0 : ∀ᶠ x in 𝓝[>] (0 : ℝ), x ∈ Ioo 0 tr := (l0 _ hmid).mono fun x hx => hx.1
  have inr : ∀ᶠ x in 𝓝[<] tr, x ∈ Ioo 0 tr := (lr _ hmid).mono fun x hx => hx.1
  have idt : Tendsto (fun t : ℝ => t) (𝓝[<] tr) (𝓝 tr) := nhdsWithin_le_nhds
  -- next to 0
  have small : ∀ {x : ℝ}, 0 < x → Tendsto (fun t => spread (bend x t)) (𝓝[>] 0) (𝓝 (spread (logRun x))) := fun {x} x0 => by
    have h := spread_tendsto (bend_to_log (w := fun _ : ℝ => x) (t := fun t => t) tendsto_const_nhds x0 tendsto_id 1)
      (bend_to_log (w := fun _ : ℝ => x) (t := fun t => t) tendsto_const_nhds x0 tendsto_id 2) ((logRun_curve x0).mean_pos (logRun_pow x0 2)).ne'
    refine h.congr' ?_
    filter_upwards [in0] with t ht using spread_times _ (inv_pos.mpr ht.1)
  have f0 : Tendsto f (𝓝[>] 0) (𝓝 wG) := by
    refine tendsto_order.mpr ⟨fun x hx => ?_, fun x hx => ?_⟩
    · rcases le_or_gt x 0 with q | q
      · filter_upwards [in0] with y hy using q.trans_lt (hf y hy).1
      · have := spread_logRun_falls q hx
        rw [hG] at this
        filter_upwards [in0, (small q).eventually (lt_mem_nhds this)] with y hy hy' using lower q hy hy'
    · have := spread_logRun_falls w0 hx
      rw [hG] at this
      filter_upwards [in0, (small (w0.trans hx)).eventually (gt_mem_nhds this)] with y hy hy' using upper (w0.trans hx) hy hy'
  have k0 : Tendsto (fun t => skewP (bend (f t) t)) (𝓝[>] 0) (𝓝 (skewP (logRun wG))) := by
    have c := fun k => bend_to_log (t := fun t => t) f0 w0 tendsto_id k
    refine (skew_tendsto (c 1) (c 2) (c 3) (rising_var (logRun_curve w0).rising (logRun_pow w0 2))).congr' ?_
    filter_upwards [in0] with t ht using skew_times _ (inv_pos.mpr ht.1)
  -- next to `t_r`
  have fr : Tendsto f (𝓝[<] tr) atTop := by
    refine tendsto_atTop.mpr fun M => ?_
    have M0 : 0 < max M 1 := lt_max_of_lt_right one_pos
    have := spread_above_power t0 tr1 M0
    rw [show spread (power tr) = r from hW] at this
    filter_upwards [inr, (spread_cont tendsto_const_nhds M0 idt t0).eventually (lt_mem_nhds this)] with y hy hy' using (le_max_left _ _).trans (lower M0 hy hy').le
  have kr : Tendsto (fun t => skewP (bend (f t) t)) (𝓝[<] tr) (𝓝 (K tr)) := by
    have c := fun k => bend_to_power (t := fun t => t) fr idt t0 k
    refine (skew_tendsto (c 1) (c 2) (c 3) (rising_var (power_curve t0).rising (power_pow t0 2))).congr' ?_
    filter_upwards [inr] with t ht using skew_times _ (rpow_pos_of_pos (hf t ht).1 _)
  have A := above_left km l0 k0
  have B := below_right km lr kr
  refine ⟨(A _ hmid).trans (B _ hmid), fun g => ⟨?_, ?_⟩⟩
  · rintro ⟨w, t, hw, ht, e, rfl⟩
    have ht' : t ∈ Ioo 0 tr := ⟨ht, (low_who r1 t0 hW ht).mp ⟨w, hw, e⟩⟩
    have : w = f t := by
      obtain ⟨a, b⟩ := hf t ht'
      rcases lt_trichotomy w (f t) with q | q | q
      · have := spread_falls ht (ht'.2.trans tr1) hw q; linarith
      · exact q
      · have := spread_falls ht (ht'.2.trans tr1) a q; linarith
    rw [this]; exact ⟨A t ht', B t ht'⟩
  · rintro ⟨h1, h2⟩
    obtain ⟨x, x1, x0⟩ := ((k0.eventually (gt_mem_nhds h1)).and in0).exists
    obtain ⟨y, y1, y0⟩ := ((kr.eventually (lt_mem_nhds h2)).and inr).exists
    obtain ⟨t, ht, e⟩ := isPreconnected_Ioo.intermediate_value x0 y0 kc ⟨x1.le, y1.le⟩
    exact ⟨f t, t, (hf t ht).1, ht.1, (hf t ht).2, e⟩

end Low

/-! ## `r > 1` -/

section High

variable {r tr : ℝ} (r1 : 1 < r) (t0 : 0 < tr) (hW : W tr = r)

include r1 t0 hW

/-- Just the `t` above `t_r` have a `w`. -/
theorem high_who {t : ℝ} (ht : 0 < t) : (∃ w, 0 < w ∧ spread (bend w t) = r) ↔ tr < t := by
  constructor
  · rintro ⟨w, w0, hw⟩
    have t1 : 1 < t := by
      by_contra q
      rcases (not_lt.mp q).eq_or_lt with q | q
      · rw [q, spread_one w0] at hw; linarith
      · have := (spread_sides w0 ht).1 q; linarith
    have := spread_below_power t1 w0
    exact (W_mono.lt_iff_lt t0 ht).mp (by rw [hW, ← hw]; exact this)
  · intro h
    refine cross (spread_held ht) (bend_small ht) (spread_far ht) (Or.inl ⟨?_, ?_⟩)
    · exact W_one.trans_lt r1
    · rw [← hW]; exact W_mono t0 ht h

/-- **The skewness for `r > 1`** takes just the values between the two ends, the upper of which is infinity if `exp (w S) - 1` has no finite mean cube. -/
theorem high_skew_range : (lomaxAt r < 1 / 3 → K tr < skewP (expRun (lomaxAt r))) ∧
    ∀ g, (∃ w t, 0 < w ∧ 0 < t ∧ spread (bend w t) = r ∧ skewP (bend w t) = g) ↔ K tr < g ∧ (lomaxAt r < 1 / 3 → g < skewP (expRun (lomaxAt r))) := by
  have r0 : 0 < r := by linarith
  have tr1 : 1 < tr := by
    by_contra q
    have := W_mono.monotoneOn t0 (mem_Ioi.mpr (one_pos : (0 : ℝ) < 1)) (not_lt.mp q)
    rw [W_one, hW] at this; linarith
  obtain ⟨⟨o0, o1, eo⟩, -⟩ := one_lomax r1
  set ω := lomaxAt r
  have pos : ∀ {t : ℝ}, t ∈ Ioi tr → 0 < t := fun {t} ht => t0.trans ht
  have ex : ∀ t, ∃ w, t ∈ Ioi tr → 0 < w ∧ spread (bend w t) = r := fun t => by
    by_cases h : t ∈ Ioi tr
    · obtain ⟨w, hw⟩ := (high_who r1 t0 hW (pos h)).mpr h; exact ⟨w, fun _ => hw⟩
    · exact ⟨0, fun q => absurd q h⟩
  choose f hf using ex
  have lower : ∀ {x t : ℝ}, 0 < x → t ∈ Ioi tr → spread (bend x t) < r → x < f t := fun {x t} x0 ht h => by
    by_contra q
    obtain ⟨a, b⟩ := hf t ht
    rcases (not_lt.mp q).eq_or_lt with q | q
    · rw [q] at b; linarith
    · have := spread_rises (tr1.trans ht) a q; linarith
  have upper : ∀ {x t : ℝ}, 0 < x → t ∈ Ioi tr → r < spread (bend x t) → f t < x := fun {x t} x0 ht h => by
    by_contra q
    obtain ⟨a, b⟩ := hf t ht
    rcases (not_lt.mp q).eq_or_lt with q | q
    · rw [← q] at b; linarith
    · have := spread_rises (tr1.trans ht) x0 q; linarith
  have fc : ∀ t ∈ Ioi tr, Tendsto f (𝓝 t) (𝓝 (f t)) := fun t ht => by
    obtain ⟨a, b⟩ := hf t ht
    have near : ∀ᶠ y in 𝓝 t, y ∈ Ioi tr := isOpen_Ioi.mem_nhds ht
    refine tendsto_order.mpr ⟨fun x hx => ?_, fun x hx => ?_⟩
    · rcases le_or_gt x 0 with q | q
      · filter_upwards [near] with y hy using q.trans_lt (hf y hy).1
      · have := spread_rises (tr1.trans ht) q hx
        rw [b] at this
        filter_upwards [near, (spread_cont tendsto_const_nhds q tendsto_id (pos ht)).eventually (gt_mem_nhds this)] with y hy hy' using lower q hy hy'
    · have := spread_rises (tr1.trans ht) a hx
      rw [b] at this
      filter_upwards [near, (spread_cont tendsto_const_nhds (a.trans hx) tendsto_id (pos ht)).eventually (lt_mem_nhds this)] with y hy hy' using upper (a.trans hx) hy hy'
  have kc : ContinuousOn (fun t => skewP (bend (f t) t)) (Ioi tr) := fun t ht => by
    have a := (hf t ht).1
    have c := fun k => bend_cont (fc t ht) a tendsto_id (pos ht) k
    exact ContinuousAt.continuousWithinAt (skew_tendsto (c 1) (c 2) (c 3) (rising_var (bend_curve a (pos ht)).rising (bend_pow a (pos ht) 2)))
  have km : StrictMonoOn (fun t => skewP (bend (f t) t)) (Ioi tr) := fun t ht t' ht' h =>
    skew_bend_lt (hf t ht).1 (hf t' ht').1 (pos ht) h ((hf t ht).2.trans (hf t' ht').2.symm)
  have l0 : ∀ z ∈ Ioi tr, ∀ᶠ x in 𝓝[>] tr, x ∈ Ioi tr ∧ x < z := fun z hz => by
    filter_upwards [Ioo_mem_nhdsGT hz] with x hx using ⟨hx.1, hx.2⟩
  have lr : ∀ z ∈ Ioi tr, ∀ᶠ x in atTop, x ∈ Ioi tr ∧ z < x := fun z hz => by
    filter_upwards [eventually_gt_atTop z] with x hx using ⟨lt_trans hz hx, hx⟩
  have hmid : tr + 1 ∈ Ioi tr := lt_add_one tr
  have in0 : ∀ᶠ x in 𝓝[>] tr, x ∈ Ioi tr := self_mem_nhdsWithin
  have inr : ∀ᶠ x in atTop, x ∈ Ioi tr := eventually_gt_atTop tr
  have idt : Tendsto (fun t : ℝ => t) (𝓝[>] tr) (𝓝 tr) := nhdsWithin_le_nhds
  -- next to `t_r`
  have f0 : Tendsto f (𝓝[>] tr) atTop := by
    refine tendsto_atTop.mpr fun M => ?_
    have M0 : 0 < max M 1 := lt_max_of_lt_right one_pos
    have := spread_below_power tr1 M0
    rw [show spread (power tr) = r from hW] at this
    filter_upwards [in0, (spread_cont tendsto_const_nhds M0 idt t0).eventually (gt_mem_nhds this)] with y hy hy' using (le_max_left _ _).trans (lower M0 hy hy').le
  have k0 : Tendsto (fun t => skewP (bend (f t) t)) (𝓝[>] tr) (𝓝 (K tr)) := by
    have c := fun k => bend_to_power (t := fun t => t) f0 idt t0 k
    refine (skew_tendsto (c 1) (c 2) (c 3) (rising_var (power_curve t0).rising (power_pow t0 2))).congr' ?_
    filter_upwards [in0] with t ht using skew_times _ (rpow_pos_of_pos (hf t ht).1 _)
  -- far out
  have far : ∀ {x : ℝ}, 0 < x → x < 1 / 2 → Tendsto (fun t => spread (bend (x / t) t)) atTop (𝓝 (spread (expRun x))) := fun {x} x0 x1 => by
    have c : Tendsto (fun t : ℝ => t * (x / t)) atTop (𝓝 x) := by
      refine tendsto_const_nhds.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with p hp; field_simp
    have w' : ∀ᶠ t : ℝ in atTop, 0 < x / t := by filter_upwards [eventually_gt_atTop 0] with p hp; positivity
    exact spread_tendsto (bend_to_exp (k := 1) (t := fun t : ℝ => t) tendsto_id w' c (by push_cast; linarith))
      (bend_to_exp (k := 2) (t := fun t : ℝ => t) tendsto_id w' c (by push_cast; linarith)) (exp_spread x0 x1).1.ne'
  have fr : Tendsto (fun t => t * f t) atTop (𝓝 ω) := by
    refine tendsto_order.mpr ⟨fun x hx => ?_, fun x hx => ?_⟩
    · rcases le_or_gt x 0 with q | q
      · filter_upwards [inr] with y hy using q.trans_lt (mul_pos (pos hy) (hf y hy).1)
      · have := expRun_rises q hx o1
        rw [eo] at this
        filter_upwards [inr, (far q (hx.trans o1)).eventually (gt_mem_nhds this)] with y hy hy'
        have := lower (div_pos q (pos hy)) hy hy'
        rwa [div_lt_iff₀' (pos hy)] at this
    · obtain ⟨x', x1, x2⟩ := exists_between (lt_min hx o1)
      have q := o0.trans x1
      have := expRun_rises o0 x1 (x2.trans_le (min_le_right _ _))
      rw [eo] at this
      filter_upwards [inr, (far q (x2.trans_le (min_le_right _ _))).eventually (lt_mem_nhds this)] with y hy hy'
      have := upper (div_pos q (pos hy)) hy hy'
      rw [lt_div_iff₀' (pos hy)] at this
      exact this.trans (x2.trans_le (min_le_left _ _))
  have wp : ∀ᶠ t in atTop, 0 < f t := by filter_upwards [inr] with t ht using (hf t ht).1
  have vp : 0 < mom (expRun ω) 2 - mom (expRun ω) 1 ^ 2 := by
    rw [(exp_spread o0 o1).2.1]
    have a : 0 < 1 - ω := by linarith
    have b : 0 < 1 - 2 * ω := by linarith
    positivity
  have c1 := bend_to_exp (k := 1) (t := fun t : ℝ => t) tendsto_id wp fr (by push_cast; linarith)
  have c2 := bend_to_exp (k := 2) (t := fun t : ℝ => t) tendsto_id wp fr (by push_cast; linarith)
  have kr : ω < 1 / 3 → Tendsto (fun t => skewP (bend (f t) t)) atTop (𝓝 (skewP (expRun ω))) := fun h =>
    skew_tendsto c1 c2 (bend_to_exp (k := 3) (t := fun t : ℝ => t) tendsto_id wp fr (by push_cast; linarith)) vp
  have ki : 1 / 3 ≤ ω → Tendsto (fun t => skewP (bend (f t) t)) atTop atTop := fun h => skew_infinite c1 c2 (cube_to_infinity (t := fun t : ℝ => t) tendsto_id wp fr h) vp
  have A := above_left km l0 k0
  have B := fun h => below_right km lr (kr h)
  refine ⟨fun h => (A _ hmid).trans (B h _ hmid), fun g => ⟨?_, ?_⟩⟩
  · rintro ⟨w, t, hw, ht, e, rfl⟩
    have ht' : t ∈ Ioi tr := (high_who r1 t0 hW ht).mp ⟨w, hw, e⟩
    have : w = f t := by
      obtain ⟨a, b⟩ := hf t ht'
      rcases lt_trichotomy w (f t) with q | q | q
      · have := spread_rises (tr1.trans ht') hw q; linarith
      · exact q
      · have := spread_rises (tr1.trans ht') a q; linarith
    rw [this]; exact ⟨A t ht', fun h => B h t ht'⟩
  · rintro ⟨h1, h2⟩
    obtain ⟨x, x1, x0⟩ := ((k0.eventually (gt_mem_nhds h1)).and in0).exists
    obtain ⟨y, y1, y0⟩ : ∃ y, g < skewP (bend (f y) y) ∧ y ∈ Ioi tr := by
      rcases lt_or_ge ω (1 / 3) with q | q
      · exact (((kr q).eventually (lt_mem_nhds (h2 q))).and inr).exists
      · exact (((ki q).eventually (eventually_gt_atTop g)).and inr).exists
    obtain ⟨t, ht, e⟩ := isPreconnected_Ioi.intermediate_value x0 y0 kc ⟨x1.le, y1.le⟩
    exact ⟨f t, t, (hf t ht).1, pos ht, (hf t ht).2, e⟩

end High

end Surpyval.MeasureOffsetMomentsRange

#print axioms Surpyval.MeasureOffsetMomentsRange.gumbel_end
#print axioms Surpyval.MeasureOffsetMomentsRange.one_spread_range
#print axioms Surpyval.MeasureOffsetMomentsRange.one_gompertz
#print axioms Surpyval.MeasureOffsetMomentsRange.one_lomax
#print axioms Surpyval.MeasureOffsetMomentsRange.low_skew_range
#print axioms Surpyval.MeasureOffsetMomentsRange.high_skew_range
