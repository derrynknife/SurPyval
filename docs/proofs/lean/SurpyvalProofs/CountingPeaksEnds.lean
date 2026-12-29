import SurpyvalProofs.CountingPeaksSteps

/-!
# The two ends of the count

**Theorem 4 (b)** of `docs/proofs/counting_peaks.rst`, that there are such `b₁` and `b₀`, for units on the line of ages (`onLine`): a Gompertz, and a Weibull on the log of the age whose units all entered late.

* `mean_to_top`: as the shape grows the mean of the age under `e ^ (b t)` tends to the last age;
* `line_top`: there is a `b₁`, unless each failure is at the last age at which a unit was watched, or at the end of its own window;
* `line_low`: there is always a `b₀`;
* `root_there`: the continued root `c` is there as long as `∑ n A_i > A`.
-/

open Real Set Filter Topology

namespace Surpyval.CountingPeaksEnds

open CountingPeaksWatched CountingPeaksWindows CountingPeaksSteps CountingPeaksSlopes

/-- **The mean goes to the last age.** For a size that is about `e ^ (b s)` for large `b`, but for a factor that does not grow like a power. -/
lemma mean_to_top {B : Set ℝ} {E m v : ℝ → ℝ} (z : Sized B E m v) (hB : Ici 1 ⊆ B) (cB : Convex ℝ B) (oB : IsOpen B) {s : ℝ} (low : ∀ g < s, ∃ κ > 0, ∀ b, 1 ≤ b → κ * exp (b * g) ≤ E b) (top : ∃ K > 0, ∀ b, 1 ≤ b → E b ≤ K * exp (b * s)) :
    Tendsto m atTop (𝓝 s) := by
  have mono : MonotoneOn m B := by
    refine monotoneOn_of_deriv_nonneg cB (fun b hb => (z.mean b hb).continuousAt.continuousWithinAt) (fun b hb => (z.mean b (interior_subset hb)).differentiableAt.differentiableWithinAt) fun b hb => ?_
    rw [(z.mean b (interior_subset hb)).deriv]; exact (z.vpos b (interior_subset hb)).le
  -- between `b` and `2 b`
  have step : ∀ b, 1 ≤ b → b * m b ≤ log (E (2 * b)) - log (E b) ∧ log (E (2 * b)) - log (E b) ≤ b * m (2 * b) := fun b hb => by
    have sub : ∀ y ∈ Icc b (2 * b), y ∈ B := fun y hy => hB (hb.trans hy.1)
    have d : ∀ y ∈ Icc b (2 * b), HasDerivAt (fun y => log (E y)) (m y) y := fun y hy => ((z.size y (sub y hy)).log (z.pos y (sub y hy)).ne').congr_deriv (by have := (z.pos y (sub y hy)).ne'; field_simp)
    have lt : b < 2 * b := by linarith
    obtain ⟨y, hy, e⟩ := exists_hasDerivAt_eq_slope _ _ lt (fun y hy => (d y hy).continuousAt.continuousWithinAt) fun y hy => d y ⟨hy.1.le, hy.2.le⟩
    rw [show 2 * b - b = b by ring, eq_div_iff (by linarith)] at e
    have y1 := mono (sub b ⟨le_rfl, lt.le⟩) (sub y ⟨hy.1.le, hy.2.le⟩) hy.1.le
    have y2 := mono (sub y ⟨hy.1.le, hy.2.le⟩) (sub _ ⟨lt.le, le_rfl⟩) hy.2.le
    rw [← e]; constructor <;> nlinarith
  obtain ⟨K, hK, top⟩ := top
  have small : ∀ k : ℝ, Tendsto (fun b : ℝ => k / b) atTop (𝓝 0) := fun k => tendsto_const_nhds.div_atTop tendsto_id
  have logE : ∀ g < s, ∃ κ : ℝ, ∀ b, 1 ≤ b → κ + b * g ≤ log (E b) ∧ log (E b) ≤ log K + b * s := fun g hg => by
    obtain ⟨κ, hκ, lo⟩ := low g hg
    refine ⟨log κ, fun b hb => ⟨?_, ?_⟩⟩
    · have := log_le_log (by positivity) (lo b hb); rwa [log_mul hκ.ne' (exp_pos _).ne', log_exp] at this
    · have := log_le_log (z.pos b (hB hb)) (top b hb); rwa [log_mul hK.ne' (exp_pos _).ne', log_exp] at this
  refine tendsto_order.2 ⟨fun g hg => ?_, fun g hg => ?_⟩
  · -- from below
    set g' := (g + s) / 2 with hg'
    have g1 : (g + g') / 2 < s := by rw [hg']; linarith
    obtain ⟨κ, bd⟩ := logE ((g' + s) / 2) (by rw [hg']; linarith)
    have ev : ∀ᶠ b in atTop, g < m (2 * b) := by
      filter_upwards [eventually_ge_atTop 1, (small (κ - log K)).eventually (lt_mem_nhds (show g - g' < 0 by rw [hg']; linarith))] with b hb h1
      have a := (step b hb).2
      have b1 := (bd (2 * b) (by linarith)).1
      have b2 := (bd b hb).2
      have b0 : 0 < b := by linarith
      rw [lt_div_iff₀ b0] at h1
      by_contra hc
      have := mul_le_mul_of_nonneg_left (not_lt.mp hc) b0.le
      nlinarith
    have := (tendsto_id.const_mul_atTop (show (0:ℝ) < 1 / 2 by norm_num)).eventually ev
    filter_upwards [this] with b hb
    rw [show 2 * (1 / 2 * id b) = b by simp only [id]; ring] at hb
    exact hb
  · set g' := (g + s) / 2 with hg'
    obtain ⟨κ, bd⟩ := logE (s - (g' - s)) (by rw [hg']; linarith)
    filter_upwards [eventually_ge_atTop 1, (small (log K - κ)).eventually (gt_mem_nhds (show 0 < g - g' by rw [hg']; linarith))] with b hb h1
    have a := (step b hb).1
    have b1 := (bd b hb).1
    have b2 := (bd (2 * b) (by linarith)).2
    have b0 : 0 < b := by linarith
    rw [div_lt_iff₀ b0] at h1
    by_contra hc
    have := mul_le_mul_of_nonneg_left (not_lt.mp hc) b0.le
    nlinarith

/-- The same towards minus infinity: the mean goes to the first age. -/
lemma mean_to_low {E m v : ℝ → ℝ} (z : Sized univ E m v) {s : ℝ} (low : ∀ g > s, ∃ κ > 0, ∀ b, b ≤ -1 → κ * exp (b * g) ≤ E b) (top : ∃ K > 0, ∀ b, b ≤ -1 → E b ≤ K * exp (b * s)) :
    Tendsto m atBot (𝓝 s) := by
  have z' : Sized univ (fun b => E (-b)) (fun b => -m (-b)) (fun b => v (-b)) := by
    refine ⟨fun b _ => z.pos _ (mem_univ _), fun b _ => ?_, fun b _ => ?_, fun b _ => z.vpos _ (mem_univ _), fun b _ => ?_⟩
    · exact ((z.size (-b) (mem_univ _)).comp b (hasDerivAt_neg b)).congr_deriv (by ring)
    · exact (((z.mean (-b) (mem_univ _)).comp b (hasDerivAt_neg b)).neg).congr_deriv (by ring)
    · exact (((z.cont.comp continuous_neg.continuousOn (fun _ _ => mem_univ _)) b (mem_univ _)))
  have := mean_to_top z' (subset_univ _) convex_univ isOpen_univ (s := -s) (fun g hg => ?_) ?_
  · have t := (this.comp tendsto_neg_atBot_atTop).neg
    simpa [Function.comp_def] using t
  · obtain ⟨κ, hκ, lo⟩ := low (-g) (by linarith)
    exact ⟨κ, hκ, fun b hb => by have := lo (-b) (by linarith); rwa [neg_mul_neg] at this⟩
  · obtain ⟨K, hK, t⟩ := top
    exact ⟨K, hK, fun b hb => by have := t (-b) (by linarith); rw [show b * -s = -b * s by ring]; exact this⟩

/-! ## Units on the line -/

/-- The units on a line of ages: watched from `l` to `x`, and for those of `U` a window that ends at `r`. -/
noncomputable def onLine {ι : Type*} (O U : Finset ι) (n l x r : ι → ℝ) : Watched ι where
  B := univ
  O := O
  U := U
  n := n
  x := x
  E₀ i := ageSize (l i) (x i)
  m₀ i := ageTilt (l i) (x i)
  v₀ i := ageSpread (l i) (x i)
  E₁ i := ageSize (l i) (r i)
  m₁ i := ageTilt (l i) (r i)
  v₁ i := ageSpread (l i) (r i)

lemma age_sized {p q : ℝ} (hpq : p < q) : Sized univ (ageSize p q) (ageTilt p q) (ageSpread p q) :=
  ⟨fun b _ => ageSize_pos hpq b, fun b _ => hasDeriv_ageSize hpq b, fun b _ => hasDeriv_ageTilt hpq b, fun b _ => ageSpread_pos hpq b, fun b _ => (ageSpread_continuous hpq b).continuousWithinAt⟩

lemma onLine_good {ι : Type*} {O U : Finset ι} {n l x r : ι → ℝ} (disj : Disjoint O U) (some : O.Nonempty ∨ U.Nonempty) (hn : ∀ i, 0 < n i) (hx : ∀ i, l i < x i) (hr : ∀ i ∈ U, x i ≤ r i) : Good (onLine O U n l x r) :=
  ⟨isOpen_univ, disj, some, hn, fun i => age_sized (hx i), fun i hi => age_sized ((hx i).trans_le (hr i hi))⟩

lemma size_between {p q : ℝ} (hpq : p ≤ q) {b lo hi : ℝ} (hb : ∀ t ∈ Icc p q, lo ≤ exp (b * t) ∧ exp (b * t) ≤ hi) : (q - p) * lo ≤ ageSize p q b ∧ ageSize p q b ≤ (q - p) * hi := by
  have e : ageSize p q b = ∫ t in p..q, exp (b * t) := by rw [ageSize_is, ← MeasureTheory.integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hpq]
  have c : IntervalIntegrable (fun t => exp (b * t)) MeasureTheory.volume p q := (Continuous.intervalIntegrable (by fun_prop) _ _)
  have a := intervalIntegral.integral_mono_on hpq (intervalIntegrable_const (c := lo)) c fun t ht => (hb t ht).1
  have a' := intervalIntegral.integral_mono_on hpq c (intervalIntegrable_const (c := hi)) fun t ht => (hb t ht).2
  rw [intervalIntegral.integral_const, smul_eq_mul] at a a'
  rw [e]; exact ⟨a, a'⟩

/-- How the size of a stretch grows and falls. -/
lemma size_bounds {p q : ℝ} (hpq : p < q) : (∀ g < q, ∃ κ > 0, ∀ b, 1 ≤ b → κ * exp (b * g) ≤ ageSize p q b) ∧ (∀ b, 0 ≤ b → ageSize p q b ≤ (q - p) * exp (b * q)) ∧
    (∀ g > p, ∃ κ > 0, ∀ b, b ≤ -1 → κ * exp (b * g) ≤ ageSize p q b) ∧ ∀ b, b ≤ 0 → ageSize p q b ≤ (q - p) * exp (b * p) := by
  have up : ∀ {p q b : ℝ}, p ≤ q → 0 ≤ b → (q - p) * exp (b * p) ≤ ageSize p q b ∧ ageSize p q b ≤ (q - p) * exp (b * q) := fun h hb =>
    size_between h fun t ht => ⟨exp_le_exp.mpr (mul_le_mul_of_nonneg_left ht.1 hb), exp_le_exp.mpr (mul_le_mul_of_nonneg_left ht.2 hb)⟩
  have down : ∀ {p q b : ℝ}, p ≤ q → b ≤ 0 → (q - p) * exp (b * q) ≤ ageSize p q b ∧ ageSize p q b ≤ (q - p) * exp (b * p) := fun h hb =>
    size_between h fun t ht => ⟨exp_le_exp.mpr (mul_le_mul_of_nonpos_left ht.2 hb), exp_le_exp.mpr (mul_le_mul_of_nonpos_left ht.1 hb)⟩
  refine ⟨fun g hg => ⟨q - max g p, by linarith [max_lt hg hpq], fun b hb => ?_⟩, fun b hb => (up hpq.le hb).2, fun g hg => ⟨min g q - p, by linarith [lt_min hg hpq], fun b hb => ?_⟩, fun b hb => (down hpq.le hb).2⟩
  · have h1 : p ≤ max g p := le_max_right _ _
    have h2 : max g p ≤ q := (max_lt hg hpq).le
    rw [SolvedGompertzCurve.ageSize_add h1 h2]
    have := (up h2 (show 0 ≤ b by linarith)).1
    have := SolvedGompertzCurve.ageSize_nonneg h1 b
    have : (q - max g p) * exp (b * g) ≤ (q - max g p) * exp (b * max g p) := mul_le_mul_of_nonneg_left (exp_le_exp.mpr (mul_le_mul_of_nonneg_left (le_max_left _ _) (by linarith))) (by linarith)
    linarith
  · have h1 : p ≤ min g q := (lt_min hg hpq).le
    have h2 : min g q ≤ q := min_le_right _ _
    rw [SolvedGompertzCurve.ageSize_add h1 h2]
    have := (down h1 (show b ≤ 0 by linarith)).1
    have := SolvedGompertzCurve.ageSize_nonneg h2 b
    have : (min g q - p) * exp (b * g) ≤ (min g q - p) * exp (b * min g q) := mul_le_mul_of_nonneg_left (exp_le_exp.mpr (mul_le_mul_of_nonpos_left (min_le_left _ _) (by linarith))) (by linarith)
    linarith

section OnLine

variable {ι : Type*} [Fintype ι] {O U : Finset ι} {n l x r : ι → ℝ} (disj : Disjoint O U) (some : O.Nonempty ∨ U.Nonempty) (hn : ∀ i, 0 < n i) (hx : ∀ i, l i < x i) (hr : ∀ i ∈ U, x i ≤ r i)
include disj some hn hx hr

/-- The mean of the ages watched goes to the last age at which a unit was watched. -/
lemma M_top {s : ℝ} (hs : ∀ i, x i ≤ s) (hj : ∃ j, x j = s) : Tendsto (onLine O U n l x r).M atTop (𝓝 s) := by
  have g := onLine_good disj some hn hx hr
  obtain ⟨j, hj⟩ := hj
  have : Nonempty ι := ⟨j⟩
  refine mean_to_top (A_sized g) (subset_univ _) convex_univ isOpen_univ (fun g' hg' => ?_) ⟨∑ i, n i * (x i - l i), Finset.sum_pos (fun i _ => mul_pos (hn i) (by linarith [hx i])) Finset.univ_nonempty, fun b hb => ?_⟩
  · obtain ⟨κ, hκ, lo⟩ := (size_bounds (hx j)).1 g' (by rw [hj]; exact hg')
    refine ⟨n j * κ, mul_pos (hn j) hκ, fun b hb => ?_⟩
    have a := mul_le_mul_of_nonneg_left (lo b hb) (hn j).le
    have b' : n j * ageSize (l j) (x j) b ≤ ∑ i, n i * ageSize (l i) (x i) b := Finset.single_le_sum (f := fun i => n i * ageSize (l i) (x i) b) (fun i _ => mul_nonneg (hn i).le (ageSize_pos (hx i) b).le) (Finset.mem_univ j)
    rw [mul_assoc]; exact a.trans b'
  · rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left (((size_bounds (hx i)).2.1 b (by linarith)).trans ?_) (hn i).le
    exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (mul_le_mul_of_nonneg_left (hs i) (by linarith))) (by linarith [hx i])

/-- And to the first. -/
lemma M_low {s : ℝ} (hs : ∀ i, s ≤ l i) (hj : ∃ j, l j = s) : Tendsto (onLine O U n l x r).M atBot (𝓝 s) := by
  have g := onLine_good disj some hn hx hr
  obtain ⟨j, hj⟩ := hj
  have : Nonempty ι := ⟨j⟩
  refine mean_to_low (A_sized g) (fun g' hg' => ?_) ⟨∑ i, n i * (x i - l i), Finset.sum_pos (fun i _ => mul_pos (hn i) (by linarith [hx i])) Finset.univ_nonempty, fun b hb => ?_⟩
  · obtain ⟨κ, hκ, lo⟩ := (size_bounds (hx j)).2.2.1 g' (by rw [hj]; exact hg')
    refine ⟨n j * κ, mul_pos (hn j) hκ, fun b hb => ?_⟩
    have a := mul_le_mul_of_nonneg_left (lo b hb) (hn j).le
    have b' : n j * ageSize (l j) (x j) b ≤ ∑ i, n i * ageSize (l i) (x i) b := Finset.single_le_sum (f := fun i => n i * ageSize (l i) (x i) b) (fun i _ => mul_nonneg (hn i).le (ageSize_pos (hx i) b).le) (Finset.mem_univ j)
    rw [mul_assoc]; exact a.trans b'
  · rw [Finset.sum_mul]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [mul_assoc]
    refine mul_le_mul_of_nonneg_left (((size_bounds (hx i)).2.2.2 b (by linarith)).trans ?_) (hn i).le
    exact mul_le_mul_of_nonneg_left (exp_le_exp.mpr (mul_le_mul_of_nonpos_left (hs i) (by linarith))) (by linarith [hx i])

omit disj some hn [Fintype ι] in
/-- The mean in a window goes to its two ends. -/
lemma m_ends {i : ι} (hi : i ∈ U) : Tendsto (ageTilt (l i) (r i)) atTop (𝓝 (r i)) ∧ Tendsto (ageTilt (l i) (r i)) atBot (𝓝 (l i)) := by
  have lt := (hx i).trans_le (hr i hi)
  obtain ⟨b1, b2, b3, b4⟩ := size_bounds lt
  exact ⟨mean_to_top (age_sized lt) (subset_univ _) convex_univ isOpen_univ b1 ⟨_, sub_pos.mpr lt, fun b hb => b2 b (by linarith)⟩, mean_to_low (age_sized lt) b3 ⟨_, sub_pos.mpr lt, fun b hb => b4 b (by linarith)⟩⟩

/-- **Theorem 4 (b)** of counting_peaks.rst, the upper end: with `s` the last age at which a unit was watched, there is a `b₁` with the sum below 0, unless each failure is at `s` or at the end of its own window. -/
theorem line_top {s : ℝ} (hs : ∀ i, x i ≤ s) (hj : ∃ j, x j = s) (some' : (∃ i ∈ O, x i ≠ s) ∨ ∃ i ∈ U, x i ≠ s ∧ x i ≠ r i) : ∃ b₁, 0 < b₁ ∧ (onLine O U n l x r).lowSum b₁ < 0 := by
  have lim : Tendsto (onLine O U n l x r).lowSum atTop (𝓝 (∑ i ∈ O, n i * (x i - s) + ∑ i ∈ U, n i * (x i - min s (r i)))) := by
    refine (tendsto_finsetSum _ fun i _ => ((M_top disj some hn hx hr hs hj).const_sub (x i)).const_mul (n i)).add (tendsto_finsetSum _ fun i hi => ?_)
    exact (((M_top disj some hn hx hr hs hj).min (m_ends hx hr hi).1).const_sub (x i)).const_mul (n i)
  have a : ∀ i ∈ O, n i * (x i - s) ≤ 0 := fun i _ => mul_nonpos_of_nonneg_of_nonpos (hn i).le (by linarith [hs i])
  have b : ∀ i ∈ U, n i * (x i - min s (r i)) ≤ 0 := fun i hi => mul_nonpos_of_nonneg_of_nonpos (hn i).le (by linarith [le_min (hs i) (hr i hi)])
  have neg : ∑ i ∈ O, n i * (x i - s) + ∑ i ∈ U, n i * (x i - min s (r i)) < 0 := by
    rcases some' with ⟨i, hi, ne⟩ | ⟨i, hi, ne, ne'⟩
    · exact add_neg_of_neg_of_nonpos (Finset.sum_neg' a ⟨i, hi, mul_neg_of_pos_of_neg (hn i) (by linarith [lt_of_le_of_ne (hs i) ne])⟩) (Finset.sum_nonpos b)
    · exact add_neg_of_nonpos_of_neg (Finset.sum_nonpos a) (Finset.sum_neg' b ⟨i, hi, mul_neg_of_pos_of_neg (hn i) (by linarith [lt_min (lt_of_le_of_ne (hs i) ne) (lt_of_le_of_ne (hr i hi) ne')])⟩)
  obtain ⟨b₁, h1, h2⟩ := ((lim.eventually (gt_mem_nhds neg)).and (eventually_gt_atTop 0)).exists
  exact ⟨b₁, h2, h1⟩

/-- **Theorem 4 (b)** of counting_peaks.rst, the lower end: for a Gompertz there is always a `b₀` with the other sum above 0. -/
theorem line_low : ∃ b₀, b₀ < 0 ∧ 0 < (onLine O U n l x r).highSum b₀ := by
  have : Nonempty ι := by rcases some with ⟨i, -⟩ | ⟨i, -⟩ <;> exact ⟨i⟩
  obtain ⟨j, -, hj⟩ := Finset.exists_min_image Finset.univ l Finset.univ_nonempty
  have hs : ∀ i, l j ≤ l i := fun i => hj i (Finset.mem_univ i)
  have lim : Tendsto (onLine O U n l x r).highSum atBot (𝓝 (∑ i ∈ O, n i * (x i - l j) + ∑ i ∈ U, n i * (x i - max (l j) (l i)))) := by
    refine (tendsto_finsetSum _ fun i _ => ((M_low disj some hn hx hr hs ⟨j, rfl⟩).const_sub (x i)).const_mul (n i)).add (tendsto_finsetSum _ fun i hi => ?_)
    exact (((M_low disj some hn hx hr hs ⟨j, rfl⟩).max (m_ends hx hr hi).2).const_sub (x i)).const_mul (n i)
  have a : ∀ i, 0 < n i * (x i - l j) := fun i => mul_pos (hn i) (by linarith [hs i, hx i])
  have b : ∀ i, 0 < n i * (x i - max (l j) (l i)) := fun i => mul_pos (hn i) (by rw [max_eq_right (hs i)]; linarith [hx i])
  have pos : 0 < ∑ i ∈ O, n i * (x i - l j) + ∑ i ∈ U, n i * (x i - max (l j) (l i)) := by
    rcases some with h | h
    · exact add_pos_of_pos_of_nonneg (Finset.sum_pos (fun i _ => a i) h) (Finset.sum_nonneg fun i _ => (b i).le)
    · exact add_pos_of_nonneg_of_pos (Finset.sum_nonneg fun i _ => (a i).le) (Finset.sum_pos (fun i _ => b i) h)
  obtain ⟨b₀, h1, h2⟩ := ((lim.eventually (lt_mem_nhds pos)).and (eventually_lt_atBot 0)).exists
  exact ⟨b₀, h2, h1⟩

end OnLine

lemma mm_limits : Tendsto mm atBot (𝓝 1) ∧ Tendsto mm atTop (𝓝 0) := by
  constructor
  · have h1 : Tendsto (fun w : ℝ => 1 / w - 1 / (exp w - 1)) atBot (𝓝 (0 - 1 / (0 - 1))) :=
      (tendsto_const_nhds.div_atBot tendsto_id).sub (tendsto_const_nhds.div (tendsto_exp_atBot.sub_const 1) (by norm_num))
    rw [show (0:ℝ) - 1 / (0 - 1) = 1 by norm_num] at h1
    refine h1.congr' ?_
    filter_upwards [eventually_lt_atBot 0] with w hw using (mm_eq hw.ne).symm
  · have h1 : Tendsto (fun w : ℝ => 1 / w - 1 / (exp w - 1)) atTop (𝓝 (0 - 0)) :=
      (tendsto_const_nhds.div_atTop tendsto_id).sub (tendsto_const_nhds.div_atTop (tendsto_atTop_add_const_right _ (-1) tendsto_exp_atTop))
    rw [sub_zero] at h1
    refine h1.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with w hw using (mm_eq hw.ne').symm

/-- **The continued root**: where no failure is without an end of its own there is a `c`, above 0 or not, exactly as long as `∑_U n_i A_i > A`. -/
theorem root_there {ι : Type*} [Fintype ι] {W : Watched ι} (h : Good W) (hO : W.O = ∅) {b : ℝ} (hb : b ∈ W.B) : b ∈ R W ↔ W.A b < ∑ i ∈ W.U, W.n i * W.E₁ i b := by
  have p := A_pos h hb
  have hU : W.U.Nonempty := h.some.resolve_left (by rw [hO]; exact Finset.not_nonempty_empty)
  have all : ∀ c, c ∈ W.J := fun c => Or.inl hO
  have cond : W.A b < ∑ i ∈ W.U, W.n i * W.E₁ i b ↔ 1 < ∑ i ∈ W.U, W.n i * W.e i b := by
    have : ∑ i ∈ W.U, W.n i * W.e i b = (∑ i ∈ W.U, W.n i * W.E₁ i b) / W.A b := by rw [Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by unfold Watched.e; ring
    rw [this, lt_div_iff₀ p, one_mul]
  have form : ∀ c, W.Lc b c = ∑ i ∈ W.U, W.n i * (W.e i b * mm (c * W.e i b)) - 1 := fun c => by unfold Watched.Lc; rw [nO_zero hO]; ring
  rw [cond]
  constructor
  · intro hR
    have z := (ridge_facts h hR).1
    rw [form] at z
    have : ∑ i ∈ W.U, W.n i * (W.e i b * mm (bestAt W.L W.J b * W.e i b)) < ∑ i ∈ W.U, W.n i * W.e i b := Finset.sum_lt_sum_of_nonempty hU fun i hi => by
      have := mul_lt_mul_of_pos_left (mm_mem (bestAt W.L W.J b * W.e i b)).2 (mul_pos (h.npos i) (e_pos h hi hb))
      linarith
    linarith
  · intro hyp
    have lo : Tendsto (W.Lc b) atBot (𝓝 (∑ i ∈ W.U, W.n i * (W.e i b * 1) - 1)) := by
      rw [show W.Lc b = _ from funext form]
      exact (tendsto_finsetSum _ fun i hi => ((mm_limits.1.comp (tendsto_id.atBot_mul_const (e_pos h hi hb))).const_mul (W.e i b)).const_mul (W.n i)).sub_const 1
    have hi : Tendsto (W.Lc b) atTop (𝓝 (∑ i ∈ W.U, W.n i * (W.e i b * 0) - 1)) := by
      rw [show W.Lc b = _ from funext form]
      exact (tendsto_finsetSum _ fun i hi => ((mm_limits.2.comp (tendsto_id.atTop_mul_const (e_pos h hi hb))).const_mul (W.e i b)).const_mul (W.n i)).sub_const 1
    have cont : Continuous (W.Lc b) := continuous_iff_continuousAt.mpr fun c => (deriv_c (all c)).2.continuousAt
    obtain ⟨u, hu⟩ := (lo.eventually (lt_mem_nhds (show 0 < ∑ i ∈ W.U, W.n i * (W.e i b * 1) - 1 by simp only [mul_one]; linarith))).exists
    obtain ⟨v, hv⟩ := (hi.eventually (gt_mem_nhds (show ∑ i ∈ W.U, W.n i * (W.e i b * 0) - 1 < 0 by simp))).exists
    obtain ⟨c, hc⟩ := mem_range_of_exists_le_of_exists_ge cont ⟨v, hv.le⟩ ⟨u, hu.le⟩
    exact (root_best h hb (all c) hc).1

end Surpyval.CountingPeaksEnds

#print axioms Surpyval.CountingPeaksEnds.line_top
#print axioms Surpyval.CountingPeaksEnds.line_low
#print axioms Surpyval.CountingPeaksEnds.root_there
