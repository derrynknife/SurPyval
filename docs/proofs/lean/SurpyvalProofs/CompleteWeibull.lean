import SurpyvalProofs.Rate

/-!
# A Weibull on complete data, by steps that need no check

Failures at known ages `x i > 0`, `n i` of each, nothing else. With `u i` the log of the age less its mean, the best shape is the one number above 0 at which

`shapeP b = ∑ n i * exp (b * u i) * (b * u i - 1)`

is 0 (`complete_best_iff`). There `shapeP` rises and, from its root on, it is convex. So Newton's steps from any shape that is not too small go down to the best one and never pass it
(`newton_from_above`); one formula makes a shape that is too small one that is not (`from_below`); and there are bounds to start from (`shape_bounds`). With two different ages, as often each, the best shape
is a formula with one number in it (`two_ages`).
-/

open Real Set Filter Topology Finset

namespace Surpyval

/-- `(v - 1) ^ 2 * (v + 3) + 1` is above `v * exp (-v)` for every `v`. -/
lemma cube_gt (v : ℝ) : v * exp (-v) < (v - 1) ^ 2 * (v + 3) + 1 := by
  rcases le_or_gt 0 v with hv | hv
  · have h1 := add_one_le_exp v
    have h2 : exp v * exp (-v) = 1 := by rw [← exp_add]; simp
    have h3 : v * exp (-v) < 1 := by nlinarith [exp_pos (-v)]
    nlinarith [mul_nonneg (sq_nonneg (v - 1)) (show 0 ≤ v + 3 by linarith)]
  rcases le_or_gt (-3) v with h3 | h3
  · have : v * exp (-v) < 0 := mul_neg_of_neg_of_pos hv (exp_pos _)
    nlinarith [mul_nonneg (sq_nonneg (v - 1)) (show 0 ≤ v + 3 by linarith)]
  · -- `w = -v` is above 3
    obtain ⟨w, rfl⟩ : ∃ w, v = -w := ⟨-v, by ring⟩
    have hw : 3 < w := by linarith
    have k := sum_le_exp_of_nonneg (show 0 ≤ w by linarith) 4
    simp only [sum_range_succ, range_zero, sum_empty, Nat.factorial] at k
    norm_num at k
    rw [neg_neg]
    have k2 := mul_le_mul_of_nonneg_left k (show 0 ≤ w by linarith)
    nlinarith [mul_pos (show 0 < w by linarith) (show 0 < w by linarith), sq_nonneg (w ^ 2 - 3 * w), sq_nonneg w]

variable {ι : Type*}

/-- The sums that the steps use. -/
noncomputable def expSum (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := ∑ i ∈ S, n i * exp (b * u i)
noncomputable def expSum1 (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := ∑ i ∈ S, n i * (u i * exp (b * u i))
noncomputable def expSum2 (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := ∑ i ∈ S, n i * (u i ^ 2 * exp (b * u i))

/-- The function whose root is the best shape. -/
noncomputable def shapeP (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := ∑ i ∈ S, n i * (exp (b * u i) * (b * u i - 1))
/-- Its slope. -/
noncomputable def shapeP' (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := b * expSum2 S n u b
/-- And the slope of that. -/
noncomputable def shapeP'' (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := ∑ i ∈ S, n i * (u i ^ 2 * (exp (b * u i) * (1 + b * u i)))

section Steps

variable {S : Finset ι} {n u : ι → ℝ}

lemma shapeP_eq (b : ℝ) : shapeP S n u b = b * expSum1 S n u b - expSum S n u b := by
  unfold shapeP expSum1 expSum
  rw [mul_sum, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by ring

lemma hasDeriv_expTerm (c b : ℝ) : HasDerivAt (fun b => exp (b * c)) (c * exp (b * c)) b :=
  (((hasDerivAt_id b).mul_const c).exp).congr_deriv (by simp only [id]; ring)

lemma hasDeriv_expSum (b : ℝ) : HasDerivAt (expSum S n u) (expSum1 S n u b) b :=
  HasDerivAt.fun_sum fun i _ => (hasDeriv_expTerm (u i) b).const_mul (n i)

lemma hasDeriv_expSum1 (b : ℝ) : HasDerivAt (expSum1 S n u) (expSum2 S n u b) b :=
  HasDerivAt.fun_sum fun i _ => (((hasDeriv_expTerm (u i) b).const_mul (u i)).const_mul (n i)).congr_deriv (by ring)

lemma hasDeriv_shapeP (b : ℝ) : HasDerivAt (shapeP S n u) (shapeP' S n u b) b := by
  have e : shapeP S n u = fun b => b * expSum1 S n u b - expSum S n u b := funext shapeP_eq
  rw [e]
  refine (((hasDerivAt_id b).mul (hasDeriv_expSum1 b)).sub (hasDeriv_expSum b)).congr_deriv ?_
  unfold shapeP'; simp only [id]; ring

lemma hasDeriv_shapeP' (b : ℝ) : HasDerivAt (shapeP' S n u) (shapeP'' S n u b) b := by
  have h : HasDerivAt (expSum2 S n u) (∑ i ∈ S, n i * (u i ^ 2 * (u i * exp (b * u i)))) b :=
    HasDerivAt.fun_sum fun i _ => ((hasDeriv_expTerm (u i) b).const_mul (u i ^ 2)).const_mul (n i)
  refine ((hasDerivAt_id b).mul h).congr_deriv ?_
  unfold shapeP'' expSum2
  simp only [id]
  rw [one_mul, mul_sum, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring

variable (hn : ∀ i ∈ S, 0 < n i) (h0 : ∑ i ∈ S, n i * u i = 0)

include hn h0

/-- **`shapeP` is convex where it is not below 0**, and by a margin. -/
theorem shapeP_bend (b : ℝ) : expSum S n u b + 5 * shapeP S n u b ≤ b ^ 2 * shapeP'' S n u b := by
  have key : ∀ i ∈ S, n i * (b * u i) ≤ n i * (u i ^ 2 * (exp (b * u i) * (1 + b * u i))) * b ^ 2 - n i * exp (b * u i) -
      5 * (n i * (exp (b * u i) * (b * u i - 1))) := by
    intro i hi
    have k := cube_gt (b * u i)
    have e : exp (b * u i) * exp (-(b * u i)) = 1 := by rw [← exp_add]; simp
    have k2 := mul_lt_mul_of_pos_left k (exp_pos (b * u i))
    have k3 : exp (b * u i) * (b * u i * exp (-(b * u i))) = b * u i := by
      calc _ = b * u i * (exp (b * u i) * exp (-(b * u i))) := by ring
        _ = _ := by rw [e, mul_one]
    rw [k3] at k2
    have k4 := mul_le_mul_of_nonneg_left k2.le (hn i hi).le
    refine k4.trans (le_of_eq ?_); ring
  have k := sum_le_sum key
  have z : ∑ i ∈ S, n i * (b * u i) = 0 := by
    have : ∑ i ∈ S, n i * (b * u i) = b * ∑ i ∈ S, n i * u i := by rw [mul_sum]; exact sum_congr rfl fun i _ => by ring
    rw [this, h0, mul_zero]
  rw [z, sum_sub_distrib, sum_sub_distrib, ← sum_mul, ← mul_sum] at k
  unfold expSum shapeP shapeP''; linarith

variable (hne : ∃ i ∈ S, u i ≠ 0)

include hne

omit h0 in
lemma expSum_pos (b : ℝ) : 0 < expSum S n u b := by
  obtain ⟨i, hi, -⟩ := hne
  exact sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) ⟨i, hi⟩

omit h0 in
lemma expSum2_pos (b : ℝ) : 0 < expSum2 S n u b := by
  obtain ⟨i, hi, hu⟩ := hne
  exact sum_pos' (fun i hi => mul_nonneg (hn i hi).le (by positivity)) ⟨i, hi, mul_pos (hn i hi) (by positivity)⟩

/-- Some age is above the mean. -/
lemma above_mean : ∃ i ∈ S, 0 < u i := by
  by_contra hcon
  push Not at hcon
  obtain ⟨i, hi, hu⟩ := hne
  have : ∑ i ∈ S, n i * u i < 0 := sum_neg' (fun i hi => mul_nonpos_of_nonneg_of_nonpos (hn i hi).le (hcon i hi))
    ⟨i, hi, mul_neg_of_pos_of_neg (hn i hi) (lt_of_le_of_ne (hcon i hi) hu)⟩
  linarith

lemma expSum1_pos {b : ℝ} (hb : 0 < b) : 0 < expSum1 S n u b := by
  have e : expSum1 S n u b = ∑ i ∈ S, n i * (u i * (exp (b * u i) - 1)) := by
    unfold expSum1
    rw [← sub_eq_zero, ← sum_sub_distrib, ← h0]; exact sum_congr rfl fun i _ => by ring
  have term : ∀ i, 0 ≤ u i * (exp (b * u i) - 1) ∧ (u i ≠ 0 → 0 < u i * (exp (b * u i) - 1)) := by
    intro i
    rcases lt_trichotomy (u i) 0 with h | h | h
    · have : exp (b * u i) < 1 := by rw [exp_lt_one_iff]; exact mul_neg_of_pos_of_neg hb h
      have := mul_pos_of_neg_of_neg h (show exp (b * u i) - 1 < 0 by linarith)
      exact ⟨this.le, fun _ => this⟩
    · rw [h]; simp
    · have : 1 < exp (b * u i) := by rw [one_lt_exp_iff]; exact mul_pos hb h
      have := mul_pos h (show 0 < exp (b * u i) - 1 by linarith)
      exact ⟨this.le, fun _ => this⟩
  obtain ⟨i, hi, hu⟩ := hne
  rw [e]
  exact sum_pos' (fun i hi => mul_nonneg (hn i hi).le (term i).1) ⟨i, hi, mul_pos (hn i hi) ((term i).2 hu)⟩

omit h0 in
lemma shapeP_mono : StrictMonoOn (shapeP S n u) (Ici 0) := by
  refine strictMonoOn_of_deriv_pos (convex_Ici 0) (fun b _ => (hasDeriv_shapeP b).continuousAt.continuousWithinAt) fun b hb => ?_
  rw [interior_Ici] at hb
  rw [(hasDeriv_shapeP b).deriv]
  exact mul_pos hb (expSum2_pos hn hne b)

/-- **`shapeP` has exactly one root above 0.** -/
theorem shapeP_root : ∃! b, 0 < b ∧ shapeP S n u b = 0 := by
  have mono := shapeP_mono hn hne
  obtain ⟨i, hi, hu⟩ := above_mean hn h0 hne
  have hni := hn i hi
  set N := ∑ i ∈ S, n i
  have hN : 0 < N := sum_pos hn ⟨i, hi⟩
  have p0 : shapeP S n u 0 < 0 := by
    have : shapeP S n u 0 = -N := by unfold shapeP; simp [N]
    linarith
  -- far out one term is enough
  set b := (2 + N / n i) / u i
  have hb : 0 < b := by positivity
  have hbu : b * u i = 2 + N / n i := div_mul_cancel₀ _ hu.ne'
  have low : ∀ j ∈ S, -n j ≤ n j * (exp (b * u j) * (b * u j - 1)) := fun j hj => by
    have k := add_one_le_exp (-(b * u j))
    have e : exp (b * u j) * exp (-(b * u j)) = 1 := by rw [← exp_add]; simp
    have : -1 ≤ exp (b * u j) * (b * u j - 1) := by nlinarith [exp_pos (b * u j)]
    nlinarith [hn j hj]
  have p1 : 0 < shapeP S n u b := by
    have k : ∑ j ∈ S, (n j * (exp (b * u j) * (b * u j - 1)) + n j) = shapeP S n u b + N := sum_add_distrib
    have k2 : n i * (exp (b * u i) * (b * u i - 1)) + n i ≤ ∑ j ∈ S, (n j * (exp (b * u j) * (b * u j - 1)) + n j) :=
      single_le_sum (f := fun j => n j * (exp (b * u j) * (b * u j - 1)) + n j) (fun j hj => by linarith [low j hj]) hi
    have hq : 0 < N / n i := by positivity
    have k3 : b * u i - 1 ≤ exp (b * u i) * (b * u i - 1) :=
      le_mul_of_one_le_left (by rw [hbu]; linarith) (one_le_exp (by rw [hbu]; linarith))
    have k4 := mul_le_mul_of_nonneg_left k3 hni.le
    have k5 : n i * (b * u i - 1) = n i + N := by rw [hbu]; field_simp; ring
    linarith
  obtain ⟨r, hr, hr0⟩ := intermediate_value_Icc hb.le
    (fun b _ => (hasDeriv_shapeP (S := S) (n := n) (u := u) b).continuousAt.continuousWithinAt) ⟨p0.le, p1.le⟩
  have hrpos : 0 < r := lt_of_le_of_ne hr.1 (by rintro rfl; linarith)
  exact ⟨r, ⟨hrpos, hr0⟩, fun s ⟨hs, hs0⟩ => mono.injOn (mem_Ici.mpr hs.le) (mem_Ici.mpr hrpos.le) (hs0.trans hr0.symm)⟩

/-! ## Newton's steps -/

/-- One of Newton's steps. -/
noncomputable def newtonShape (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := b - shapeP S n u b / shapeP' S n u b

variable {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)

include hbs hroot

omit h0 in
lemma shapeP_nonneg {b : ℝ} (hb : bs ≤ b) : 0 ≤ shapeP S n u b := by
  rw [← hroot]; exact (shapeP_mono hn hne).monotoneOn (mem_Ici.mpr hbs.le) (mem_Ici.mpr (hbs.le.trans hb)) hb

/-- A step from the best shape or above it does not pass the best shape, and does not rise. -/
lemma newton_step {b : ℝ} (hb : bs ≤ b) : bs ≤ newtonShape S n u b ∧ newtonShape S n u b ≤ b := by
  have hb0 := hbs.trans_le hb
  have hP := shapeP_nonneg hn hne hbs hroot hb
  have hP' : 0 < shapeP' S n u b := mul_pos hb0 (expSum2_pos hn hne b)
  refine ⟨?_, by unfold newtonShape; linarith [div_nonneg hP hP'.le]⟩
  -- the slope does not fall from `bs` to `b`, so the tangent at `b` is below the function there
  have slope : MonotoneOn (shapeP' S n u) (Ici bs) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ici bs) (fun c _ => (hasDeriv_shapeP' c).continuousAt.continuousWithinAt)
      (fun c _ => (hasDeriv_shapeP' c).differentiableAt.differentiableWithinAt) fun c hc => ?_
    rw [interior_Ici] at hc
    have hc0 : 0 < c := hbs.trans hc
    rw [(hasDeriv_shapeP' c).deriv]
    have k := shapeP_bend hn h0 c
    have k2 := shapeP_nonneg hn hne hbs hroot (le_of_lt hc)
    have k3 := expSum_pos hn hne c
    exact (mul_pos_iff_of_pos_left (pow_pos hc0 2)).mp (by linarith) |>.le
  have key : shapeP S n u b ≤ shapeP' S n u b * (b - bs) := by
    rcases hb.eq_or_lt with rfl | hlt
    · rw [hroot, sub_self, mul_zero]
    · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (shapeP S n u) (shapeP' S n u) hlt
        (fun c _ => (hasDeriv_shapeP c).continuousAt.continuousWithinAt) fun c _ => hasDeriv_shapeP c
      rw [hroot, sub_zero, eq_div_iff (sub_pos.mpr hlt).ne'] at e
      rw [← e]
      exact mul_le_mul_of_nonneg_right (slope (mem_Ici.mpr hc.1.le) (mem_Ici.mpr hb) hc.2.le) (sub_nonneg.mpr hb)
  unfold newtonShape
  have : shapeP S n u b / shapeP' S n u b ≤ b - bs := by rw [div_le_iff₀ hP']; linarith
  linarith

/-- **Newton's steps** from any shape that is not below the best one never pass it, never rise, and go to it. -/
theorem newton_from_above {b : ℝ} (hb : bs ≤ b) :
    (∀ k, bs ≤ (newtonShape S n u)^[k] b) ∧ (Antitone fun k => (newtonShape S n u)^[k] b) ∧
      Tendsto (fun k => (newtonShape S n u)^[k] b) atTop (𝓝 bs) := by
  have low : ∀ k, bs ≤ (newtonShape S n u)^[k] b := fun k => by
    induction k with
    | zero => exact hb
    | succ k ih => rw [Function.iterate_succ_apply']; exact (newton_step hn h0 hne hbs hroot ih).1
  have anti : Antitone fun k => (newtonShape S n u)^[k] b := antitone_nat_of_succ_le fun k => by
    rw [Function.iterate_succ_apply']; exact (newton_step hn h0 hne hbs hroot (low k)).2
  refine ⟨low, anti, ?_⟩
  have lim := tendsto_atTop_ciInf anti ⟨bs, by rintro _ ⟨k, rfl⟩; exact low k⟩
  set L := ⨅ k, (newtonShape S n u)^[k] b
  have hL : bs ≤ L := ge_of_tendsto lim (Eventually.of_forall low)
  have hL0 := hbs.trans_le hL
  have hP' : 0 < shapeP' S n u L := mul_pos hL0 (expSum2_pos hn hne L)
  -- the limit is a point that a step leaves where it is
  have cts : ContinuousAt (newtonShape S n u) L :=
    continuousAt_id.sub ((hasDeriv_shapeP L).continuousAt.div (hasDeriv_shapeP' L).continuousAt hP'.ne')
  have k1 : Tendsto (fun k => (newtonShape S n u)^[k + 1] b) atTop (𝓝 (newtonShape S n u L)) := by
    refine (cts.tendsto.comp lim).congr fun k => ?_
    rw [Function.iterate_succ_apply']; rfl
  have fix := tendsto_nhds_unique k1 (lim.comp (tendsto_add_atTop_nat 1))
  have zero : shapeP S n u L = 0 := by
    unfold newtonShape at fix
    have : shapeP S n u L / shapeP' S n u L = 0 := by linarith
    exact (div_eq_zero_iff.mp this).resolve_right hP'.ne'
  have : L = bs := (shapeP_root hn h0 hne).unique ⟨hL0, zero⟩ ⟨hbs, hroot⟩
  rwa [this] at lim

/-- **From below.** For a shape below the best one, `expSum / expSum1` is not below the best one. -/
theorem from_below {b : ℝ} (hb : 0 < b) (hle : b ≤ bs) : bs ≤ expSum S n u b / expSum1 S n u b := by
  -- `expSum1 / expSum`, the mean of `u` under the weights `n exp (b u)`, does not fall
  have mono : Monotone fun b => expSum1 S n u b / expSum S n u b := by
    have d : ∀ b, HasDerivAt (fun b => expSum1 S n u b / expSum S n u b)
        ((expSum2 S n u b * expSum S n u b - expSum1 S n u b * expSum1 S n u b) / expSum S n u b ^ 2) b := fun b =>
      (hasDeriv_expSum1 b).div (hasDeriv_expSum b) (expSum_pos hn hne b).ne'
    refine monotone_of_deriv_nonneg (fun b => (d b).differentiableAt) fun b => ?_
    rw [(d b).deriv]
    refine div_nonneg (sub_nonneg.mpr ?_) (sq_nonneg _)
    have k := sum_mul_sq_le_sq_mul_sq S (fun i => √(n i * exp (b * u i)) * u i) (fun i => √(n i * exp (b * u i)))
    have sq : ∀ i ∈ S, √(n i * exp (b * u i)) ^ 2 = n i * exp (b * u i) := fun i hi => sq_sqrt (mul_pos (hn i hi) (exp_pos _)).le
    have e1 : ∑ i ∈ S, √(n i * exp (b * u i)) * u i * √(n i * exp (b * u i)) = expSum1 S n u b :=
      sum_congr rfl fun i hi => by
        calc _ = √(n i * exp (b * u i)) ^ 2 * u i := by ring
          _ = _ := by rw [sq i hi]; ring
    have e2 : ∑ i ∈ S, (√(n i * exp (b * u i)) * u i) ^ 2 = expSum2 S n u b :=
      sum_congr rfl fun i hi => by rw [mul_pow, sq i hi]; ring
    have e3 : ∑ i ∈ S, √(n i * exp (b * u i)) ^ 2 = expSum S n u b := sum_congr rfl sq
    rw [e1, e2, e3] at k
    linarith [show expSum1 S n u b ^ 2 = expSum1 S n u b * expSum1 S n u b by ring]
  have k := mono hle
  simp only at k
  have p1 := expSum1_pos hn h0 hne hb
  have p2 := expSum_pos hn hne b
  have p3 := expSum_pos hn hne bs
  rw [shapeP_eq] at hroot
  have e : expSum1 S n u bs / expSum S n u bs = 1 / bs := by rw [div_eq_div_iff p3.ne' hbs.ne']; linarith
  rw [e, div_le_div_iff₀ p2 hbs] at k
  rw [le_div_iff₀ p1]; linarith

/-- **Two bounds**, with `M` the largest of the `u`, at `j`, and `N` the number of failures: `1 / M` and `(1 + log (N / n j)) / M`. -/
theorem shape_bounds {j : ι} (hj : j ∈ S) (hM : ∀ i ∈ S, u i ≤ u j) :
    1 / u j ≤ bs ∧ bs ≤ (1 + log ((∑ i ∈ S, n i) / n j)) / u j := by
  obtain ⟨i, hi, hu⟩ := above_mean hn h0 hne
  have hMpos : 0 < u j := hu.trans_le (hM i hi)
  have hnj := hn j hj
  set N := ∑ i ∈ S, n i
  have hN : 0 < N := sum_pos hn ⟨j, hj⟩
  constructor
  · rw [div_le_iff₀ hMpos]
    rw [shapeP_eq] at hroot
    have k : expSum1 S n u bs ≤ u j * expSum S n u bs := by
      unfold expSum1 expSum; rw [mul_sum]
      exact sum_le_sum fun i hi => by
        have := mul_le_mul_of_nonneg_left (hM i hi) (mul_pos (hn i hi) (exp_pos (bs * u i))).le
        linarith
    have p := expSum_pos hn hne bs
    have k2 := mul_le_mul_of_nonneg_left k hbs.le
    exact le_of_mul_le_mul_right (by linarith) p
  · rw [le_div_iff₀ hMpos]
    set w := bs * u j
    have low : ∀ i ∈ S, -n i ≤ n i * (exp (bs * u i) * (bs * u i - 1)) := fun i hi => by
      have k := add_one_le_exp (-(bs * u i))
      have e : exp (bs * u i) * exp (-(bs * u i)) = 1 := by rw [← exp_add]; simp
      have : -1 ≤ exp (bs * u i) * (bs * u i - 1) := by nlinarith [exp_pos (bs * u i)]
      nlinarith [hn i hi]
    -- the last age against all the others
    have k1 : n j * (exp w * (w - 1)) + n j ≤ N := by
      have e : ∑ i ∈ S, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) = shapeP S n u bs + N := sum_add_distrib
      rw [hroot, zero_add] at e
      rw [← e]
      exact single_le_sum (f := fun i => n i * (exp (bs * u i) * (bs * u i - 1)) + n i) (fun i hi => by linarith [low i hi]) hj
    set R := N / n j
    have k2 : exp w * (w - 1) ≤ R - 1 := by
      have : n j * R = N := mul_div_cancel₀ _ hnj.ne'
      exact le_of_mul_le_mul_left (by linarith) hnj
    have hR : 1 ≤ R := by rw [le_div_iff₀ hnj, one_mul]; exact single_le_sum (fun i hi => (hn i hi).le) hj
    have hR0 : 0 < R := by linarith
    by_contra hcon
    have hw := not_le.mp hcon
    have hl : 0 ≤ log R := log_nonneg hR
    have k3 : R < exp w := by rw [← exp_log hR0]; exact exp_lt_exp.mpr (by linarith)
    have k4 := one_sub_inv_le_log_of_pos hR0
    have k5 : R - 1 ≤ R * log R := by
      have := mul_le_mul_of_nonneg_left k4 hR0.le
      rwa [mul_sub, mul_one, mul_inv_cancel₀ hR0.ne'] at this
    have k6 : R * log R < exp w * (w - 1) := by nlinarith
    linarith

end Steps

/-- With whole numbers of failures the upper bound is at most `(1 + log N) / M`. -/
theorem shape_bound_count {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 1 ≤ n i) (h0 : ∑ i ∈ S, n i * u i = 0) (hne : ∃ i ∈ S, u i ≠ 0) {bs : ℝ}
    (hbs : 0 < bs) (hroot : shapeP S n u bs = 0) {j : ι} (hj : j ∈ S) (hM : ∀ i ∈ S, u i ≤ u j) :
    bs ≤ (1 + log (∑ i ∈ S, n i)) / u j := by
  have hn' : ∀ i ∈ S, 0 < n i := fun i hi => one_pos.trans_le (hn i hi)
  obtain ⟨i, hi, hu⟩ := above_mean hn' h0 hne
  have hMpos : 0 < u j := hu.trans_le (hM i hi)
  have hN : 0 < ∑ i ∈ S, n i := sum_pos hn' ⟨j, hj⟩
  refine (shape_bounds hn' h0 hne hbs hroot hj hM).2.trans (div_le_div_of_nonneg_right ?_ hMpos.le)
  have := log_le_log (div_pos hN (hn' j hj)) (div_le_self hN.le (hn j hj))
  linarith

/-! ## The best Weibull -/

/-- `n i` failures at the age `x i`, watched from the start, and nothing else. -/
noncomputable def completeRows (S : Finset ι) (n x : ι → ℝ) : List Row := S.toList.map fun i => ⟨.failedAt (x i), 0, ⊤, n i⟩

/-- The mean log age. -/
noncomputable def meanLogX (S : Finset ι) (n x : ι → ℝ) : ℝ := (∑ i ∈ S, n i * log (x i)) / ∑ i ∈ S, n i

/-- The log of the age, less its mean. -/
noncomputable def centred (S : Finset ι) (n x : ι → ℝ) (i : ι) : ℝ := log (x i) - meanLogX S n x

section Best

variable {S : Finset ι} {n x : ι → ℝ}

lemma centred_sum (hN : ∑ i ∈ S, n i ≠ 0) : ∑ i ∈ S, n i * centred S n x i = 0 := by
  have : ∑ i ∈ S, n i * centred S n x i = ∑ i ∈ S, n i * log (x i) - (∑ i ∈ S, n i) * meanLogX S n x := by
    rw [sum_mul, ← sum_sub_distrib]; exact sum_congr rfl fun i _ => by unfold centred; ring
  rw [this]; unfold meanLogX; field_simp; ring

/-- Two different ages are enough for a `centred` that is not 0. -/
lemma centred_ne (hx : ∀ i ∈ S, 0 < x i) (h2 : ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j) : ∃ i ∈ S, centred S n x i ≠ 0 := by
  obtain ⟨i, hi, j, hj, hne⟩ := h2
  by_contra hcon
  push Not at hcon
  have k1 := hcon i hi
  have k2 := hcon j hj
  unfold centred at k1 k2
  exact hne (log_injOn_pos (mem_Ioi.mpr (hx i hi)) (mem_Ioi.mpr (hx j hj)) (by linarith))

lemma complete_logLik (hx : ∀ i ∈ S, 0 < x i) (hN : 0 < ∑ i ∈ S, n i) {b lam : ℝ} (hb : 0 < b) (hl : 0 < lam) :
    logLik (completeRows S n x) (scaleAt b lam) b = (∑ i ∈ S, n i) * (log (lam * exp (b * meanLogX S n x)) + log b - meanLogX S n x) -
      lam * exp (b * meanLogX S n x) * expSum S n (centred S n x) b := by
  set m := meanLogX S n x with hm
  have one : ∀ i ∈ S, Row.logLik (scaleAt b lam) b ⟨.failedAt (x i), 0, ⊤, n i⟩ =
      n i * (log lam + log b) + (b - 1) * (n i * log (x i)) - lam * exp (b * m) * (n i * exp (b * centred S n x i)) := by
    intro i hi
    have hxi := hx i hi
    have w : between (scaleAt b lam) b 0 ⊤ = 1 := window_from_zero hb
    have p : x i ^ b = exp (b * m) * exp (b * centred S n x i) := by
      rw [rpow_def_of_pos hxi, ← exp_add]; congr 1; unfold centred; rw [← hm]; ring
    show n i * (log (dens (scaleAt b lam) b (x i)) - log (between (scaleAt b lam) b 0 ⊤)) = _
    rw [w, log_one, sub_zero, log_dens_scaleAt hb hl hxi, log_div (by positivity) hxi.ne', log_mul hb.ne' (by positivity), log_rpow hxi, p]
    ring
  have e : (∑ i ∈ S, n i) * m = ∑ i ∈ S, n i * log (x i) := by rw [hm]; unfold meanLogX; field_simp
  unfold logLik completeRows
  rw [List.map_map, sum_map_toList]
  show ∑ i ∈ S, Row.logLik (scaleAt b lam) b ⟨.failedAt (x i), 0, ⊤, n i⟩ = _
  rw [sum_congr rfl one, sum_sub_distrib, sum_add_distrib, ← sum_mul, ← mul_sum, ← mul_sum, ← e, log_mul hl.ne' (exp_ne_zero _), log_exp]
  unfold expSum; ring

variable (hn : ∀ i ∈ S, 0 < n i) (hx : ∀ i ∈ S, 0 < x i) (h2 : ∃ i ∈ S, ∃ j ∈ S, x i ≠ x j)

include hn hx h2

/-- **The best shape is the root.** On complete data with two different ages `(a, b)` is a best Weibull if and only if `b` is the root of `shapeP` above 0 and `a` the scale at which
the sum of `n (x / a) ^ b` is the number of failures. -/
theorem complete_best_iff (a b : ℝ) : IsBest (completeRows S n x) a b ↔
    0 < a ∧ 0 < b ∧ shapeP S n (centred S n x) b = 0 ∧ ∑ i ∈ S, n i * (x i / a) ^ b = ∑ i ∈ S, n i := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := h2; exact ⟨i, hi⟩
  set N := ∑ i ∈ S, n i with hNdef
  have hN : 0 < N := sum_pos hn hS
  set u := centred S n x with hu
  set m := meanLogX S n x with hm
  have h0 : ∑ i ∈ S, n i * u i = 0 := centred_sum hN.ne'
  have hne : ∃ i ∈ S, u i ≠ 0 := centred_ne hx h2
  obtain ⟨bs, ⟨hbs, hroot⟩, honly⟩ := shapeP_root hn h0 hne
  have E0 := fun b => expSum_pos (u := u) hn hne b
  -- the likelihood by the shape and the mean number that should have failed
  set mu : ℝ → ℝ → ℝ := fun a b => a ^ (-b) * exp (b * m) * expSum S n u b with hmu
  have mu0 : ∀ a b, 0 < a → 0 < mu a b := fun a b ha => mul_pos (mul_pos (rpow_pos_of_pos ha _) (exp_pos _)) (E0 b)
  have lik : ∀ a b, 0 < a → 0 < b → logLik (completeRows S n x) a b = N * (log (mu a b) + (log b - log (expSum S n u b)) - m) - mu a b := by
    intro a b ha hb
    have hr := rpow_pos_of_pos ha (-b)
    have k := complete_logLik (S := S) (n := n) (x := x) hx hN hb hr
    rw [scaleAt_rate ha hb] at k
    rw [k, log_mul (mul_pos hr (exp_pos _)).ne' (E0 b).ne']
    ring
  have total : ∀ a b, 0 < a → mu a b = ∑ i ∈ S, n i * (x i / a) ^ b := by
    intro a b ha
    rw [hmu]; simp only
    unfold expSum; rw [mul_sum]
    refine sum_congr rfl fun i hi => ?_
    have : x i ^ b = exp (b * m) * exp (b * u i) := by
      rw [rpow_def_of_pos (hx i hi), ← exp_add]; congr 1; rw [hu]; unfold centred; rw [← hm]; ring
    rw [div_rpow (hx i hi).le ha.le, this, rpow_neg ha.le]; field_simp
  -- in `mu` it is highest at `N`
  have inmu : ∀ t, 0 < t → N * log t - t ≤ N * log N - N ∧ (N * log t - t = N * log N - N → t = N) := by
    intro t ht
    have e : N * log t = N * log N + N * log (t / N) := by rw [log_div ht.ne' hN.ne']; ring
    have e2 : N * (t / N - 1) = t - N := by field_simp
    refine ⟨?_, fun heq => ?_⟩
    · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos ht hN)) hN.le
      linarith
    · by_contra hne'
      have k := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos ht hN) (by rw [Ne, div_eq_one_iff_eq hN.ne']; exact hne')) hN
      linarith
  -- in the shape it is highest at the root
  set G : ℝ → ℝ := fun b => log b - log (expSum S n u b) with hG
  have dG : ∀ b, 0 < b → HasDerivAt G (-(shapeP S n u b) / (b * expSum S n u b)) b := fun b hb => by
    refine ((hasDerivAt_log hb.ne').sub ((hasDeriv_expSum b).log (E0 b).ne')).congr_deriv ?_
    have := (E0 b).ne'
    rw [shapeP_eq]; field_simp; ring
  have mono := shapeP_mono (u := u) hn hne
  have up : StrictMonoOn G (Set.Ioc 0 bs) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioc 0 bs) (fun b hb => (dG b hb.1).continuousAt.continuousWithinAt) fun b hb => ?_
    rw [interior_Ioc] at hb
    rw [(dG b hb.1).deriv]
    have : shapeP S n u b < 0 := by rw [← hroot]; exact mono (mem_Ici.mpr hb.1.le) (mem_Ici.mpr hbs.le) hb.2
    exact div_pos (by linarith) (mul_pos hb.1 (E0 b))
  have down : StrictAntiOn G (Set.Ici bs) := by
    refine strictAntiOn_of_deriv_neg (convex_Ici bs) (fun b hb => (dG b (hbs.trans_le hb)).continuousAt.continuousWithinAt) fun b hb => ?_
    rw [interior_Ici] at hb
    have hb0 : 0 < b := hbs.trans hb
    rw [(dG b hb0).deriv]
    have : 0 < shapeP S n u b := by rw [← hroot]; exact mono (mem_Ici.mpr hbs.le) (mem_Ici.mpr hb0.le) hb
    exact div_neg_of_neg_of_pos (by linarith) (mul_pos hb0 (E0 b))
  have inb : ∀ b, 0 < b → b ≠ bs → G b < G bs := by
    intro b hb hne'
    rcases lt_or_gt_of_ne hne' with h | h
    · exact up ⟨hb, h.le⟩ ⟨hbs, le_rfl⟩ h
    · exact down (mem_Ici.mpr le_rfl) (mem_Ici.mpr h.le) h
  -- some scale has the sum `N` at the root
  obtain ⟨as, has, hmas⟩ : ∃ as, 0 < as ∧ mu as bs = N := by
    refine ⟨scaleAt bs (N / (exp (bs * m) * expSum S n u bs)), scaleAt_pos (div_pos hN (mul_pos (exp_pos _) (E0 bs))), ?_⟩
    have := (E0 bs).ne'
    rw [hmu]; simp only
    rw [rate_scaleAt hbs (div_pos hN (mul_pos (exp_pos _) (E0 bs)))]; field_simp
  have value : ∀ a b, 0 < a → 0 < b → logLik (completeRows S n x) a b = (N * log (mu a b) - mu a b) + N * G b - N * m := fun a b ha hb => by
    rw [lik a b ha hb]; ring
  constructor
  · rintro ⟨ha, hb, hmax⟩
    have k := hmax as bs has hbs
    rw [value as bs has hbs, value a b ha hb, hmas] at k
    have k1 := inmu _ (mu0 a b ha)
    have hbb : b = bs := by
      by_contra hne'
      have := mul_lt_mul_of_pos_left (inb b hb hne') hN
      linarith [k1.1]
    subst hbb
    refine ⟨ha, hb, hroot, ?_⟩
    rw [← total a b ha]; exact k1.2 (by linarith [k1.1])
  · rintro ⟨ha, hb, hP, hsum⟩
    have hbb : b = bs := honly b ⟨hb, hP⟩
    subst hbb
    rw [← total a b ha] at hsum
    refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
    rw [value a b ha hb, value a' b' ha' hb', hsum]
    have k1 := (inmu _ (mu0 a' b' ha')).1
    have k2 : G b' ≤ G b := by
      by_cases h : b' = b
      · rw [h]
      · exact (inb b' hb' h).le
    linarith [mul_le_mul_of_nonneg_left k2 hN.le]

/-- So there is exactly one best Weibull. -/
theorem complete_best_unique : ∃! p : ℝ × ℝ, IsBest (completeRows S n x) p.1 p.2 := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := h2; exact ⟨i, hi⟩
  have hN : 0 < ∑ i ∈ S, n i := sum_pos hn hS
  obtain ⟨bs, ⟨hbs, hroot⟩, honly⟩ := shapeP_root hn (centred_sum (x := x) hN.ne') (centred_ne (n := n) hx h2)
  -- the sum `∑ n (x / a) ^ b` is `N` at one scale
  have hX : 0 < ∑ i ∈ S, n i * x i ^ bs := sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (hx i hi) _)) hS
  have e : ∀ a, 0 < a → ∑ i ∈ S, n i * (x i / a) ^ bs = a ^ (-bs) * ∑ i ∈ S, n i * x i ^ bs := fun a ha => by
    rw [mul_sum]
    exact sum_congr rfl fun i hi => by rw [div_rpow (hx i hi).le ha.le, rpow_neg ha.le]; field_simp
  set lam := (∑ i ∈ S, n i) / ∑ i ∈ S, n i * x i ^ bs
  have hlam : 0 < lam := div_pos hN hX
  refine ⟨(scaleAt bs lam, bs), (complete_best_iff hn hx h2 _ _).mpr ⟨scaleAt_pos hlam, hbs, hroot, ?_⟩, ?_⟩
  · rw [e _ (scaleAt_pos hlam), rate_scaleAt hbs hlam]; exact div_mul_cancel₀ _ hX.ne'
  · rintro ⟨a, b⟩ hbest
    obtain ⟨ha, hb, hP, hsum⟩ := (complete_best_iff hn hx h2 a b).mp hbest
    have hbb : b = bs := honly b ⟨hb, hP⟩
    subst hbb
    rw [e a ha] at hsum
    have : a ^ (-b) = lam := by rw [eq_div_iff hX.ne']; exact hsum
    rw [← this, scaleAt_rate ha hb]

end Best

/-! ## Two ages -/

/-- **Two different ages, as often each.** The root is `2 t / log (x₂ / x₁)`, with `t` the number above 0 at which `t tanh t = 1`. -/
theorem two_ages {x₁ x₂ k : ℝ} (h1 : 0 < x₁) (h12 : x₁ < x₂) (hk : 0 < k) :
    ∃! t, 0 < t ∧ t * tanh t = 1 ∧
      shapeP Finset.univ (fun _ : Fin 2 => k) (centred Finset.univ (fun _ : Fin 2 => k) ![x₁, x₂]) (2 * t / log (x₂ / x₁)) = 0 := by
  have h2 : 0 < x₂ := h1.trans h12
  set u := centred Finset.univ (fun _ : Fin 2 => k) ![x₁, x₂] with hu
  set d := log (x₂ / x₁) with hd
  have hd0 : 0 < d := log_pos ((one_lt_div h1).mpr h12)
  have ed : d = log x₂ - log x₁ := log_div h2.ne' h1.ne'
  have m : meanLogX Finset.univ (fun _ : Fin 2 => k) ![x₁, x₂] = (log x₁ + log x₂) / 2 := by
    unfold meanLogX; simp [Fin.sum_univ_two]; field_simp
  have u0 : u 0 = -(d / 2) := by rw [hu]; unfold centred; rw [m, ed]; simp; ring
  have u1 : u 1 = d / 2 := by rw [hu]; unfold centred; rw [m, ed]; simp; ring
  -- the function at `b = 2 t / d`
  have P : ∀ t, shapeP Finset.univ (fun _ : Fin 2 => k) u (2 * t / d) = 2 * k * (t * sinh t - cosh t) := fun t => by
    have e0 : 2 * t / d * u 0 = -t := by rw [u0]; field_simp
    have e1 : 2 * t / d * u 1 = t := by rw [u1]; field_simp
    unfold shapeP
    rw [Fin.sum_univ_two, e0, e1, sinh_eq, cosh_eq]; ring
  have same : ∀ t, t * tanh t = 1 ↔ t * sinh t - cosh t = 0 := fun t => by
    have hc := (cosh_pos t).ne'
    rw [tanh_eq_sinh_div_cosh, ← mul_div_assoc, div_eq_one_iff_eq hc, sub_eq_zero]
  have hne : ∃ i ∈ (Finset.univ : Finset (Fin 2)), u i ≠ 0 := ⟨1, mem_univ _, by rw [u1]; positivity⟩
  have h0 : ∑ i ∈ (Finset.univ : Finset (Fin 2)), k * u i = 0 := by rw [Fin.sum_univ_two, u0, u1]; ring
  obtain ⟨b, ⟨hb, hroot⟩, honly⟩ := shapeP_root (n := fun _ : Fin 2 => k) (fun _ _ => hk) h0 hne
  have eb : 2 * (b * d / 2) / d = b := by field_simp
  refine ⟨b * d / 2, ⟨by positivity, ?_, by rw [eb]; exact hroot⟩, ?_⟩
  · rw [same]
    have := P (b * d / 2)
    rw [eb, hroot] at this
    exact (mul_eq_zero.mp this.symm).resolve_left (by positivity)
  · rintro t ⟨ht, -, ht0⟩
    have := honly (2 * t / d) ⟨by positivity, ht0⟩
    rw [← this]; field_simp

end Surpyval

#print axioms Surpyval.cube_gt
#print axioms Surpyval.shapeP_bend
#print axioms Surpyval.shapeP_root
#print axioms Surpyval.newton_from_above
#print axioms Surpyval.from_below
#print axioms Surpyval.shape_bounds
#print axioms Surpyval.shape_bound_count
#print axioms Surpyval.complete_best_iff
#print axioms Surpyval.complete_best_unique
#print axioms Surpyval.two_ages
