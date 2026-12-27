import SurpyvalProofs.CompleteWeibull
import SurpyvalProofs.OneWayNumbers

/-!
# A Weibull on failures and running units, by steps that need no check

Theorems 1 to 4 of `docs/proofs/weibull_one_way.rst`. `S` holds all units and `D` the failures among them; the others were still running. `n i` is a count or a weight, `x i` the age, and
`u i` the log of the age less the mean log age *of the failures*. With `shapeP b = ∑ n i * exp (b * u i) * (b * u i - 1)` over all units:

* the best shape is the one root above 0 of `shapeP` (`running_best_iff`), and there is one exactly if not all failures are at one age that no unit ran past (`running_best_exists_iff`);
* the steps that SurPyval takes (`oneWayStep`), from any shape above the best one, go down, never pass it, and go to it (`one_way`), with up to `10 * exp 16` running units to a failure. With up
  to 10 to a failure they are Newton's (`one_way_is_newton`). Other steps do it for any number of running units (`one_way_any`);
* where to start (`running_bounds`, `one_over_mean`), how far off a shape can be (`look_error`), and when to stop (`stop_bound`).
-/

open Real Set Filter Topology Finset

namespace Surpyval

variable {ι : Type*}

/-- The mean of `u` over all units, under the weights `n * exp (b * u)`: `U(b)` of the page. -/
noncomputable def meanU (S : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ := expSum1 S n u b / expSum S n u b

/-- How much shorter than Newton's the step is: half the log of a tenth of the number of running units to a failure, and 0 if that is less. (Without running units the log is that of 0, which is 0
in Lean, and this is 0 too.) -/
noncomputable def shorter [DecidableEq ι] (S D : Finset ι) (n : ι → ℝ) : ℝ := max 0 (log ((∑ i ∈ S \ D, n i) / (10 * ∑ i ∈ D, n i)) / 2)

/-- One step. -/
noncomputable def oneWayStep [DecidableEq ι] (S D : Finset ι) (n u : ι → ℝ) (b : ℝ) : ℝ :=
  b - shapeP S n u b / (shapeP' S n u b + shorter S D n * meanU S n u b * shapeP S n u b)

section Root

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i)

include hn

lemma meanU_mono (hS : S.Nonempty) : Monotone (meanU S n u) := by
  have E0 : ∀ b, 0 < expSum S n u b := fun b => sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) hS
  have d : ∀ b, HasDerivAt (meanU S n u)
      ((expSum2 S n u b * expSum S n u b - expSum1 S n u b * expSum1 S n u b) / expSum S n u b ^ 2) b := fun b =>
    (hasDeriv_expSum1 b).div (hasDeriv_expSum b) (E0 b).ne'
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

lemma term_low {i : ι} (hi : i ∈ S) (b : ℝ) : -n i ≤ n i * (exp (b * u i) * (b * u i - 1)) := by
  have k := add_one_le_exp (-(b * u i))
  have e : exp (b * u i) * exp (-(b * u i)) = 1 := by rw [← exp_add]; simp
  have : -1 ≤ exp (b * u i) * (b * u i - 1) := by nlinarith [exp_pos (b * u i)]
  nlinarith [hn i hi]

/-- With no `u` above 0 there is no root. -/
lemma shapeP_neg (hS : S.Nonempty) (hM : ∀ i ∈ S, u i ≤ 0) {b : ℝ} (hb : 0 < b) : shapeP S n u b < 0 := by
  refine sum_neg (fun i hi => mul_neg_of_pos_of_neg (hn i hi) (mul_neg_of_pos_of_neg (exp_pos _) ?_)) hS
  linarith [mul_nonpos_of_nonneg_of_nonpos hb.le (hM i hi)]

variable (hM : ∃ i ∈ S, 0 < u i)

include hM

omit hn in
lemma u_ne : ∃ i ∈ S, u i ≠ 0 := by obtain ⟨i, hi, h⟩ := hM; exact ⟨i, hi, h.ne'⟩

/-- **Theorem 1 (b)**: with some `u` above 0 `shapeP` has exactly one root above 0. -/
theorem running_root : ∃! b, 0 < b ∧ shapeP S n u b = 0 := by
  have hne := u_ne hM
  have mono := shapeP_mono hn hne
  obtain ⟨i, hi, hu⟩ := hM
  have hni := hn i hi
  set N := ∑ i ∈ S, n i
  have hN : 0 < N := sum_pos hn ⟨i, hi⟩
  have p0 : shapeP S n u 0 < 0 := by
    have : shapeP S n u 0 = -N := by unfold shapeP; simp [N]
    linarith
  set b := (2 + N / n i) / u i
  have hb : 0 < b := by positivity
  have hbu : b * u i = 2 + N / n i := div_mul_cancel₀ _ hu.ne'
  have p1 : 0 < shapeP S n u b := by
    have k : ∑ j ∈ S, (n j * (exp (b * u j) * (b * u j - 1)) + n j) = shapeP S n u b + N := sum_add_distrib
    have k2 : n i * (exp (b * u i) * (b * u i - 1)) + n i ≤ ∑ j ∈ S, (n j * (exp (b * u j) * (b * u j - 1)) + n j) :=
      single_le_sum (f := fun j => n j * (exp (b * u j) * (b * u j - 1)) + n j) (fun j hj => by linarith [term_low (u := u) hn hj b]) hi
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

variable {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)

include hbs hroot

lemma meanU_root : meanU S n u bs = 1 / bs := by
  have E0 := expSum_pos hn (u_ne hM) bs
  rw [shapeP_eq] at hroot
  unfold meanU
  rw [div_eq_div_iff E0.ne' hbs.ne']; linarith

/-- **Theorem 1 (d).** `1 / U(b)` is on the other side of the best shape. -/
theorem one_over_mean (b : ℝ) : (bs ≤ b → 1 / meanU S n u b ≤ bs) ∧ (b ≤ bs → 0 < meanU S n u b → bs ≤ 1 / meanU S n u b) := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := hM; exact ⟨i, hi⟩
  have e := meanU_root hn hM hbs hroot
  constructor
  · intro h
    have := meanU_mono hn (u := u) hS h
    rw [e] at this
    have k := one_div_le_one_div_of_le (one_div_pos.mpr hbs) this
    rwa [one_div_one_div] at k
  · intro h hU
    have := meanU_mono hn (u := u) hS h
    rw [e] at this
    rw [le_div_iff₀ hU]
    calc bs * meanU S n u b ≤ bs * (1 / bs) := mul_le_mul_of_nonneg_left this hbs.le
      _ = 1 := by field_simp

/-- **Each look proves its own error**: as a share of the best shape, a shape `b` is off by at most `|b U(b) - 1|`. -/
theorem look_error {b : ℝ} (hb : 0 < b) : |b / bs - 1| ≤ |b * meanU S n u b - 1| := by
  have hS : S.Nonempty := by obtain ⟨i, hi, -⟩ := hM; exact ⟨i, hi⟩
  have e := meanU_root hn hM hbs hroot
  have eb : b / bs = b * meanU S n u bs := by rw [e]; ring
  rcases le_total b bs with h | h
  · have k := mul_le_mul_of_nonneg_left (meanU_mono hn (u := u) hS h) hb.le
    rw [← eb] at k
    have k1 : b / bs ≤ 1 := (div_le_one hbs).mpr h
    rw [abs_of_nonpos (by linarith), abs_of_nonpos (by linarith)]; linarith
  · have k := mul_le_mul_of_nonneg_left (meanU_mono hn (u := u) hS h) hb.le
    rw [← eb] at k
    have k1 : 1 ≤ b / bs := (one_le_div hbs).mpr h
    rw [abs_of_nonneg (by linarith), abs_of_nonneg (by linarith)]; linarith

/-- **Theorem 1 (c).** With `M` the largest `u`, at `j`, and `N` the number of all units, the best shape is between `1 / M` and `(1 + log (N / n j)) / M`. (`n j` is the number
at the one index `j`. It is the page's number at the largest age if all units of that age are put under one index.) -/
theorem running_bounds {j : ι} (hj : j ∈ S) (hmax : ∀ i ∈ S, u i ≤ u j) :
    1 / u j ≤ bs ∧ bs ≤ (1 + log ((∑ i ∈ S, n i) / n j)) / u j := by
  have hMpos : 0 < u j := by obtain ⟨i, hi, hu⟩ := hM; exact hu.trans_le (hmax i hi)
  have hnj := hn j hj
  have E0 := expSum_pos hn (u_ne hM) bs
  set N := ∑ i ∈ S, n i
  have hN : 0 < N := sum_pos hn ⟨j, hj⟩
  constructor
  · have k : meanU S n u bs ≤ u j := by
      unfold meanU; rw [div_le_iff₀ E0]
      unfold expSum1 expSum; rw [mul_sum]
      exact sum_le_sum fun i hi => by
        have := mul_le_mul_of_nonneg_left (hmax i hi) (mul_pos (hn i hi) (exp_pos (bs * u i))).le
        linarith
    rw [meanU_root hn hM hbs hroot] at k
    have := one_div_le_one_div_of_le (one_div_pos.mpr hbs) k
    rwa [one_div_one_div] at this
  · rw [le_div_iff₀ hMpos]
    set w := bs * u j
    have k1 : n j * (exp w * (w - 1)) + n j ≤ N := by
      have e : ∑ i ∈ S, (n i * (exp (bs * u i) * (bs * u i - 1)) + n i) = shapeP S n u bs + N := sum_add_distrib
      rw [hroot, zero_add] at e
      rw [← e]
      exact single_le_sum (f := fun i => n i * (exp (bs * u i) * (bs * u i - 1)) + n i) (fun i hi => by linarith [term_low (u := u) hn hi bs]) hj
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

end Root

/-! ## Steps that go one way -/

/-- A step of Newton's method on `exp (A * b) * shapeP b`, where `A` may be another number for each step. -/
noncomputable def stepWith (S : Finset ι) (n u : ι → ℝ) (A : ℝ → ℝ) (b : ℝ) : ℝ :=
  b - shapeP S n u b / (shapeP' S n u b + A b * shapeP S n u b)

section General

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hM : ∃ i ∈ S, 0 < u i) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)
  {A : ℝ → ℝ} (hA0 : ∀ b, bs ≤ b → 0 ≤ A b)
  (hbend : ∀ b, bs ≤ b → ∀ c ∈ Set.Icc bs b, 0 ≤ shapeP'' S n u c + 2 * A b * shapeP' S n u c + A b ^ 2 * shapeP S n u c)

include hn hM hbs hroot hA0

lemma step_den {b : ℝ} (hb : bs ≤ b) : 0 < shapeP' S n u b + A b * shapeP S n u b :=
  add_pos_of_pos_of_nonneg (mul_pos (hbs.trans_le hb) (expSum2_pos hn (u_ne hM) b)) (mul_nonneg (hA0 b hb) (shapeP_nonneg hn (u_ne hM) hbs hroot hb))

include hbend

/-- If `exp (A c) * shapeP c` is convex from the best shape to `b`, the step from `b` does not pass the best shape. -/
lemma step_with {b : ℝ} (hb : bs ≤ b) : bs ≤ stepWith S n u A b ∧ stepWith S n u A b ≤ b ∧ (bs < b → stepWith S n u A b < b) := by
  have hne := u_ne hM
  have hb0 := hbs.trans_le hb
  have hP := shapeP_nonneg hn hne hbs hroot hb
  have hden := step_den hn hM hbs hroot hA0 hb
  have hbd := hbend b hb
  have step : stepWith S n u A b = b - shapeP S n u b / (shapeP' S n u b + A b * shapeP S n u b) := rfl
  rw [step]
  generalize A b = A at hden hbd ⊢
  refine ⟨?_, by linarith [div_nonneg hP hden.le], fun hlt => ?_⟩
  · -- `exp (A c) * shapeP c` lies above its tangent at `b`
    have dE : ∀ c, HasDerivAt (fun c => exp (A * c)) (A * exp (A * c)) c := fun c =>
      (((hasDerivAt_id c).const_mul A).exp).congr_deriv (by simp only [id]; ring)
    have d1 : ∀ c, HasDerivAt (fun c => exp (A * c) * shapeP S n u c) (exp (A * c) * (shapeP' S n u c + A * shapeP S n u c)) c := fun c =>
      ((dE c).mul (hasDeriv_shapeP c)).congr_deriv (by ring)
    have d2 : ∀ c, HasDerivAt (fun c => exp (A * c) * (shapeP' S n u c + A * shapeP S n u c))
        (exp (A * c) * (shapeP'' S n u c + 2 * A * shapeP' S n u c + A ^ 2 * shapeP S n u c)) c := fun c =>
      ((dE c).mul ((hasDeriv_shapeP' c).add ((hasDeriv_shapeP c).const_mul A))).congr_deriv (by simp only [Pi.add_apply]; ring)
    have k := above_tangent (convex_Icc bs b) d1 d2 (fun c hc => mul_nonneg (exp_pos _).le (hbd c hc)) (right_mem_Icc.mpr hb) (left_mem_Icc.mpr hb)
    simp only [hroot, mul_zero] at k
    have k2 : exp (A * b) * (shapeP S n u b + (shapeP' S n u b + A * shapeP S n u b) * (bs - b)) ≤ 0 := by linarith
    have k3 : shapeP S n u b + (shapeP' S n u b + A * shapeP S n u b) * (bs - b) ≤ 0 := by
      by_contra hcon; exact absurd k2 (not_le.mpr (mul_pos (exp_pos _) (not_le.mp hcon)))
    have k4 : shapeP S n u b / (shapeP' S n u b + A * shapeP S n u b) ≤ b - bs := by rw [div_le_iff₀ hden]; linarith
    linarith
  · have : 0 < shapeP S n u b := by
      rw [← hroot]; exact shapeP_mono hn hne (mem_Ici.mpr hbs.le) (mem_Ici.mpr hb0.le) hlt
    linarith [div_pos this hden]

/-- And then the steps go to it. -/
lemma steps_with (hAc : ∀ b, bs ≤ b → ContinuousAt A b) {b : ℝ} (hb : bs ≤ b) :
    (∀ k, bs ≤ (stepWith S n u A)^[k] b) ∧ (Antitone fun k => (stepWith S n u A)^[k] b) ∧ Tendsto (fun k => (stepWith S n u A)^[k] b) atTop (𝓝 bs) := by
  have low : ∀ k, bs ≤ (stepWith S n u A)^[k] b := fun k => by
    induction k with
    | zero => exact hb
    | succ k ih => rw [Function.iterate_succ_apply']; exact (step_with hn hM hbs hroot hA0 hbend ih).1
  have anti : Antitone fun k => (stepWith S n u A)^[k] b := antitone_nat_of_succ_le fun k => by
    rw [Function.iterate_succ_apply']; exact (step_with hn hM hbs hroot hA0 hbend (low k)).2.1
  refine ⟨low, anti, ?_⟩
  have lim := tendsto_atTop_ciInf anti ⟨bs, by rintro _ ⟨k, rfl⟩; exact low k⟩
  set L := ⨅ k, (stepWith S n u A)^[k] b
  have hL : bs ≤ L := ge_of_tendsto lim (Eventually.of_forall low)
  have cP := (hasDeriv_shapeP (S := S) (n := n) (u := u) L).continuousAt
  have cts : ContinuousAt (stepWith S n u A) L :=
    continuousAt_id.sub (cP.div ((hasDeriv_shapeP' L).continuousAt.add ((hAc L hL).mul cP)) (step_den hn hM hbs hroot hA0 hL).ne')
  have k1 : Tendsto (fun k => (stepWith S n u A)^[k + 1] b) atTop (𝓝 (stepWith S n u A L)) := by
    refine (cts.tendsto.comp lim).congr fun k => ?_
    rw [Function.iterate_succ_apply']; rfl
  have fix := tendsto_nhds_unique k1 (lim.comp (tendsto_add_atTop_nat 1))
  have : L = bs := by
    by_contra hcon
    have := (step_with hn hM hbs hroot hA0 hbend hL).2.2 (lt_of_le_of_ne hL (Ne.symm hcon))
    linarith
  rwa [this] at lim

end General

/-! ## The steps of SurPyval -/

section Way

variable [DecidableEq ι] {S D : Finset ι} {n u : ι → ℝ} (hDS : D ⊆ S) (hD : D.Nonempty) (hn : ∀ i ∈ S, 0 < n i) (h0 : ∑ i ∈ D, n i * u i = 0)

include hDS hD hn

omit hDS hD hn in
lemma shorter_nonneg : 0 ≤ shorter S D n := le_max_left _ _

lemma shorter_spec (hm : ∑ i ∈ S \ D, n i ≤ 10 * exp 16 * ∑ i ∈ D, n i) :
    shorter S D n ≤ 8 ∧ ∑ i ∈ S \ D, n i ≤ 10 * exp (2 * shorter S D n) * ∑ i ∈ D, n i := by
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hm0 : 0 ≤ ∑ i ∈ S \ D, n i := sum_nonneg fun i hi => (hn i (sdiff_subset hi)).le
  unfold shorter
  set r := ∑ i ∈ D, n i
  set m := ∑ i ∈ S \ D, n i
  rcases hm0.eq_or_lt with h | h
  · rw [← h]; simp only [zero_div, log_zero, max_self, mul_zero, exp_zero, mul_one]
    exact ⟨by norm_num, by positivity⟩
  have hq : 0 < m / (10 * r) := by positivity
  constructor
  · refine max_le (by norm_num) ?_
    have : log (m / (10 * r)) ≤ 16 := by
      rw [log_le_iff_le_exp hq, div_le_iff₀ (by positivity)]; linarith
    linarith
  · have k : m / (10 * r) ≤ exp (2 * max 0 (log (m / (10 * r)) / 2)) := by
      rw [← log_le_iff_le_exp hq]; linarith [le_max_right 0 (log (m / (10 * r)) / 2)]
    rw [div_le_iff₀ (by positivity)] at k
    linarith

include h0

/-- **The heart of Theorem 2**: `exp (A b) * shapeP b` is convex where `shapeP` is not below 0, if `A b` is not below `shorter`. -/
lemma way_bend (hm : ∑ i ∈ S \ D, n i ≤ 10 * exp 16 * ∑ i ∈ D, n i) {A b : ℝ} (hb : 0 < b) (hA : shorter S D n ≤ A * b) (hP : 0 ≤ shapeP S n u b) :
    0 ≤ shapeP'' S n u b + 2 * A * shapeP' S n u b + A ^ 2 * shapeP S n u b := by
  obtain ⟨hk8, hmk⟩ := shorter_spec hDS hD hn hm
  have hk0 := shorter_nonneg (S := S) (D := D) (n := n)
  set k := shorter S D n
  set k' := A * b with hk'
  have hk'0 : 0 ≤ k' := hk0.trans hA
  set r := ∑ i ∈ D, n i
  set m := ∑ i ∈ S \ D, n i
  have hm0 : 0 ≤ m := sum_nonneg fun i hi => (hn i (sdiff_subset hi)).le
  have hh : 0 < spareOf k' := by unfold spareOf; positivity
  -- the sum of `bendOf`
  have k1 : r * spareOf k' ≤ ∑ i ∈ D, n i * bendOf k' (b * u i) := by
    have e : ∑ i ∈ D, n i * ((1 + k') * (b * u i) + spareOf k') = r * spareOf k' := by
      have : ∑ i ∈ D, n i * ((1 + k') * (b * u i) + spareOf k') = (1 + k') * b * ∑ i ∈ D, n i * u i + r * spareOf k' := by
        rw [mul_sum, sum_mul, ← sum_add_distrib]; exact sum_congr rfl fun i _ => by ring
      rw [this, h0, mul_zero, zero_add]
    rw [← e]
    exact sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (bendOf_ge hk'0 _) (hn i (hDS hi)).le
  have k2 : -(r * spareOf k') ≤ ∑ i ∈ S \ D, n i * bendOf k' (b * u i) := by
    have a1 : ∑ i ∈ S \ D, n i * -(spareOf k' / 10 * exp (-(2 * min k' 8))) ≤ ∑ i ∈ S \ D, n i * bendOf k' (b * u i) :=
      sum_le_sum fun i hi => mul_le_mul_of_nonneg_left (bendOf_low hk'0 _) (hn i (sdiff_subset hi)).le
    rw [← sum_mul] at a1
    refine le_trans ?_ a1
    have a2 : exp (-(2 * min k' 8)) ≤ exp (-(2 * k)) := exp_le_exp.mpr (by linarith [le_min hA hk8])
    have a3 : m * exp (-(2 * k)) ≤ 10 * r := by
      have := mul_le_mul_of_nonneg_right hmk (exp_pos (-(2 * k))).le
      refine this.trans (le_of_eq ?_)
      have e : exp (2 * k) * exp (-(2 * k)) = 1 := by rw [← exp_add]; simp
      linear_combination 10 * r * e
    have a4 : m * exp (-(2 * min k' 8)) ≤ 10 * r := (mul_le_mul_of_nonneg_left a2 hm0).trans a3
    have a5 := mul_le_mul_of_nonneg_left a4 (show 0 ≤ spareOf k' / 10 by positivity)
    change -(r * spareOf k') ≤ m * -(spareOf k' / 10 * exp (-(2 * min k' 8)))
    linarith
  have k3 : 0 ≤ ∑ i ∈ S, n i * bendOf k' (b * u i) := by
    rw [← sum_sdiff hDS]; linarith
  -- what it is
  have k4 : b ^ 2 * (shapeP'' S n u b + 2 * A * shapeP' S n u b + A ^ 2 * shapeP S n u b) =
      ∑ i ∈ S, n i * bendOf k' (b * u i) + (8 + 6 * k' + k' ^ 2) * shapeP S n u b := by
    unfold shapeP'' shapeP' expSum2 shapeP bendOf
    simp only [mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by rw [hk']; ring
  have k5 : 0 ≤ b ^ 2 * (shapeP'' S n u b + 2 * A * shapeP' S n u b + A ^ 2 * shapeP S n u b) := by
    rw [k4]; exact add_nonneg k3 (mul_nonneg (by positivity) hP)
  exact (mul_nonneg_iff_of_pos_left (pow_pos hb 2)).mp k5

variable (hM : ∃ i ∈ S, 0 < u i) (hm : ∑ i ∈ S \ D, n i ≤ 10 * exp 16 * ∑ i ∈ D, n i) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0)

include hM hm hbs hroot

lemma way_of (c b : ℝ) (hc : bs ≤ c) (hcb : c ≤ b) :
    0 ≤ shapeP'' S n u c + 2 * (shorter S D n * meanU S n u b) * shapeP' S n u c + (shorter S D n * meanU S n u b) ^ 2 * shapeP S n u c := by
  have hU : 1 / bs ≤ meanU S n u b := by rw [← meanU_root hn hM hbs hroot]; exact meanU_mono hn (hD.mono hDS) (hc.trans hcb)
  refine way_bend hDS hD hn h0 hm (hbs.trans_le hc) ?_ (shapeP_nonneg hn (u_ne hM) hbs hroot hc)
  have : 1 ≤ meanU S n u b * c := by
    calc (1:ℝ) = 1 / bs * bs := by field_simp
      _ ≤ _ := mul_le_mul hU hc hbs.le ((one_div_pos.mpr hbs).le.trans hU)
  rw [mul_assoc]; exact le_mul_of_one_le_right shorter_nonneg this

omit h0 hm in
lemma way_nonneg (b : ℝ) (hb : bs ≤ b) : 0 ≤ shorter S D n * meanU S n u b :=
  mul_nonneg shorter_nonneg ((one_div_pos.mpr hbs).le.trans (by rw [← meanU_root hn hM hbs hroot]; exact meanU_mono hn (hD.mono hDS) hb))

/-- One step from the best shape or above it does not pass the best shape; it goes down, but for a step from the best shape. -/
theorem one_way_step {b : ℝ} (hb : bs ≤ b) :
    bs ≤ oneWayStep S D n u b ∧ oneWayStep S D n u b ≤ b ∧ (bs < b → oneWayStep S D n u b < b) :=
  step_with (A := fun b => shorter S D n * meanU S n u b) hn hM hbs hroot (way_nonneg hDS hD hn hM hbs hroot)
    (fun b _ c hc => way_of hDS hD hn h0 hM hm hbs hroot c b hc.1 hc.2) hb

/-- **Theorem 2.** The steps from any shape that is not below the best one never pass it, never rise, and go to it. There are any running units, up to `10 * exp 16` to a failure. -/
theorem one_way {b : ℝ} (hb : bs ≤ b) :
    (∀ k, bs ≤ (oneWayStep S D n u)^[k] b) ∧ (Antitone fun k => (oneWayStep S D n u)^[k] b) ∧
      Tendsto (fun k => (oneWayStep S D n u)^[k] b) atTop (𝓝 bs) :=
  steps_with (A := fun b => shorter S D n * meanU S n u b) hn hM hbs hroot (way_nonneg hDS hD hn hM hbs hroot)
    (fun b _ c hc => way_of hDS hD hn h0 hM hm hbs hroot c b hc.1 hc.2)
    (fun L _ => continuousAt_const.mul ((hasDeriv_expSum1 L).continuousAt.div (hasDeriv_expSum L).continuousAt (expSum_pos hn (u_ne hM) L).ne')) hb

omit h0 hM hm hbs hroot in
/-- With at most 10 running units to a failure the steps are Newton's. -/
theorem one_way_is_newton (hm' : ∑ i ∈ S \ D, n i ≤ 10 * ∑ i ∈ D, n i) : oneWayStep S D n u = newtonShape S n u := by
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hm0 : 0 ≤ ∑ i ∈ S \ D, n i := sum_nonneg fun i hi => (hn i (sdiff_subset hi)).le
  have : shorter S D n = 0 := by
    refine max_eq_left ?_
    have := log_nonpos (div_nonneg hm0 (by positivity)) ((div_le_one (show 0 < 10 * ∑ i ∈ D, n i by positivity)).mpr hm')
    linarith
  funext b
  unfold oneWayStep newtonShape
  rw [this]; simp

end Way

/-! ## Any number of running units -/

section Shift

variable {S : Finset ι} {n u : ι → ℝ} (hn : ∀ i ∈ S, 0 < n i) (hM : ∃ i ∈ S, 0 < u i)

include hn hM

/-- With `A` so large that no `u` is below `-A`, `exp (A b) * shapeP b` is convex where `shapeP` is not below 0. In the page the sums are power series; here it is the inequality of Cauchy and Schwarz,
used twice. -/
lemma shift_bend {A : ℝ} (hA : ∀ i ∈ S, -A ≤ u i) {b : ℝ} (hb : 0 < b) (hP : 0 ≤ shapeP S n u b) :
    0 ≤ shapeP'' S n u b + 2 * A * shapeP' S n u b + A ^ 2 * shapeP S n u b := by
  -- the sums of the powers of `d = u + A`
  set w : ι → ℝ := fun i => n i * exp (b * u i) with hw
  have hw0 : ∀ i ∈ S, 0 < w i := fun i hi => mul_pos (hn i hi) (exp_pos _)
  have hd : ∀ i ∈ S, 0 ≤ u i + A := fun i hi => by linarith [hA i hi]
  set m0 := ∑ i ∈ S, w i
  set m1 := ∑ i ∈ S, w i * (u i + A)
  set m2 := ∑ i ∈ S, w i * (u i + A) ^ 2
  set m3 := ∑ i ∈ S, w i * (u i + A) ^ 3
  have h0 : 0 < m0 := by obtain ⟨i, hi, -⟩ := hM; exact sum_pos hw0 ⟨i, hi⟩
  have h1 : 0 ≤ m1 := sum_nonneg fun i hi => mul_nonneg (hw0 i hi).le (hd i hi)
  have h2 : 0 ≤ m2 := sum_nonneg fun i hi => mul_nonneg (hw0 i hi).le (pow_nonneg (hd i hi) 2)
  have h3 : 0 ≤ m3 := sum_nonneg fun i hi => mul_nonneg (hw0 i hi).le (pow_nonneg (hd i hi) 3)
  have c1 : m1 ^ 2 ≤ m0 * m2 := sum_sq_le_sum_mul_sum_of_sq_le_mul S (fun i hi => (hw0 i hi).le)
    (fun i hi => mul_nonneg (hw0 i hi).le (pow_nonneg (hd i hi) 2)) fun i _ => le_of_eq (by ring)
  have c2 : m2 ^ 2 ≤ m1 * m3 := sum_sq_le_sum_mul_sum_of_sq_le_mul S (fun i hi => mul_nonneg (hw0 i hi).le (hd i hi))
    (fun i hi => mul_nonneg (hw0 i hi).le (pow_nonneg (hd i hi) 3)) fun i _ => le_of_eq (by ring)
  have c3 : m1 * m2 ≤ m0 * m3 := by
    rcases h1.eq_or_lt with e | h1
    · rw [← e, zero_mul]; exact mul_nonneg h0.le h3
    rcases h2.eq_or_lt with e | h2
    · rw [← e, mul_zero]; exact mul_nonneg h0.le h3
    have := mul_le_mul c1 c2 (sq_nonneg _) (mul_nonneg h0.le h2.le)
    exact le_of_mul_le_mul_right (by nlinarith) (mul_pos h1 h2)
  have eP : shapeP S n u b = b * m1 - A * b * m0 - m0 := by
    simp only [shapeP, m0, m1, mul_sum, ← sum_sub_distrib]
    exact sum_congr rfl fun i _ => by simp only [hw]; ring
  have eB : shapeP'' S n u b + 2 * A * shapeP' S n u b + A ^ 2 * shapeP S n u b = m2 + b * m3 - 2 * A * m1 - A * b * m2 := by
    simp only [shapeP'', shapeP', expSum2, shapeP, m1, m2, m3, mul_sum, ← sum_sub_distrib, ← sum_add_distrib]
    exact sum_congr rfl fun i _ => by simp only [hw]; ring
  rw [eB]
  rw [eP] at hP
  -- `A b m0 ≤ b m1 - m0`
  have k : 0 ≤ (b * m0) * (m2 + b * m3 - 2 * A * m1 - A * b * m2) := by
    have k1 := mul_nonneg hP (show 0 ≤ 2 * m1 + b * m2 by positivity)
    have k2 := mul_nonneg hb.le (sub_nonneg.mpr c1)
    have k3 := mul_nonneg (mul_pos hb hb).le (sub_nonneg.mpr c3)
    have k4 := mul_nonneg h0.le h1
    linarith
  exact (mul_nonneg_iff_of_pos_left (mul_pos hb h0)).mp k

/-- **Theorem 3.** Whatever the number of running units: with a number `A`, not below 0, so large that no `u` is below `-A`, Newton's steps on `exp (A b) * shapeP b` from any shape that is not below the best one never
pass it, never rise, and go to it. -/
theorem one_way_any {A : ℝ} (hA0 : 0 ≤ A) (hA : ∀ i ∈ S, -A ≤ u i) {bs : ℝ} (hbs : 0 < bs) (hroot : shapeP S n u bs = 0) {b : ℝ} (hb : bs ≤ b) :
    (∀ k, bs ≤ (stepWith S n u fun _ => A)^[k] b) ∧ (Antitone fun k => (stepWith S n u fun _ => A)^[k] b) ∧
      Tendsto (fun k => (stepWith S n u fun _ => A)^[k] b) atTop (𝓝 bs) :=
  steps_with hn hM hbs hroot (fun _ _ => hA0)
    (fun _ _ _ hc => shift_bend hn hM hA (hbs.trans_le hc.1) (shapeP_nonneg hn (u_ne hM) hbs hroot hc.1)) (fun _ _ => continuousAt_const) hb

end Shift

/-! ## The best Weibull -/

/-- `n i` units at the age `x i`: failures for `i` in `D`, and units still running for the others in `S`, watched from the start. -/
noncomputable def runningRows [DecidableEq ι] (S D : Finset ι) (n x : ι → ℝ) : List Row :=
  completeRows D n x ++ (S \ D).toList.map fun i => ⟨.running (x i), 0, ⊤, n i⟩

section Best

variable [DecidableEq ι] {S D : Finset ι} {n x : ι → ℝ} (hDS : D ⊆ S) (hD : D.Nonempty) (hn : ∀ i ∈ S, 0 < n i) (hx : ∀ i ∈ S, 0 < x i)

include hDS hD hn hx

/-- **Theorem 1 (a).** The log-likelihood by the shape and `mu`, the sum of `n (x / a) ^ b`: in `mu` it is highest at the number of failures, and what is left is `log b - log (expSum b)`. -/
lemma running_logLik {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : logLik (runningRows S D n x) a b =
    (∑ i ∈ D, n i) * (log (∑ i ∈ S, n i * (x i / a) ^ b) + (log b - log (expSum S n (centred D n x) b)) - meanLogX D n x) - ∑ i ∈ S, n i * (x i / a) ^ b := by
  set u := centred D n x with hu
  set m := meanLogX D n x with hmdef
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hrate := rpow_pos_of_pos ha (-b)
  have E0 : 0 < expSum S n u b := sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) (hD.mono hDS)
  have pow : ∀ i ∈ S, x i ^ b = exp (b * m) * exp (b * u i) := fun i hi => by
    rw [rpow_def_of_pos (hx i hi), ← exp_add]; congr 1; rw [hu]; unfold centred; rw [← hmdef]; ring
  have total : ∑ i ∈ S, n i * (x i / a) ^ b = a ^ (-b) * exp (b * m) * expSum S n u b := by
    unfold expSum; rw [mul_sum]
    refine sum_congr rfl fun i hi => ?_
    rw [div_rpow (hx i hi).le ha.le, pow i hi, rpow_neg ha.le]; field_simp
  have k := complete_logLik (S := D) (n := n) (x := x) (fun i hi => hx i (hDS hi)) hr hb hrate
  rw [scaleAt_rate ha hb, ← hu, ← hmdef] at k
  have run : logLik ((S \ D).toList.map fun i => (⟨.running (x i), 0, ⊤, n i⟩ : Row)) a b = -(a ^ (-b) * exp (b * m) * expSum (S \ D) n u b) := by
    unfold logLik expSum
    rw [List.map_map, sum_map_toList, mul_sum, ← sum_neg_distrib]
    refine sum_congr rfl fun i hi => ?_
    have hiS := sdiff_subset hi
    show n i * (log (surv a b (x i)) - log (between a b 0 ⊤)) = _
    rw [window_from_zero hb, log_one, sub_zero, surv, log_exp, div_rpow (hx i hiS).le ha.le, pow i hiS, rpow_neg ha.le]; field_simp
  have split : expSum S n u b = expSum (S \ D) n u b + expSum D n u b := (sum_sdiff hDS).symm
  have app : logLik (runningRows S D n x) a b = logLik (completeRows D n x) a b +
      logLik ((S \ D).toList.map fun i => (⟨.running (x i), 0, ⊤, n i⟩ : Row)) a b := by
    unfold logLik runningRows; rw [List.map_append, List.sum_append]
  rw [app, k, run, total, log_mul (mul_pos hrate (exp_pos _)).ne' E0.ne']
  rw [split]; ring

omit hDS hD hn hx in
lemma mu_part {r t : ℝ} (hr : 0 < r) (ht : 0 < t) : r * log t - t ≤ r * log r - r ∧ (r * log t - t = r * log r - r → t = r) := by
  have e : r * log t = r * log r + r * log (t / r) := by rw [log_div ht.ne' hr.ne']; ring
  have e2 : r * (t / r - 1) = t - r := by field_simp
  refine ⟨?_, fun heq => ?_⟩
  · have := mul_le_mul_of_nonneg_left (log_le_sub_one_of_pos (div_pos ht hr)) hr.le
    linarith
  · by_contra hne'
    have k := mul_lt_mul_of_pos_left (log_lt_sub_one_of_pos (div_pos ht hr) (by rw [Ne, div_eq_one_iff_eq hr.ne']; exact hne')) hr
    linarith

omit [DecidableEq ι] hDS hD hn in
lemma mu_scale {b r : ℝ} (hb : 0 < b) (hr : 0 < r) (hnn : 0 < ∑ i ∈ S, n i * x i ^ b) : ∃ a, 0 < a ∧ ∑ i ∈ S, n i * (x i / a) ^ b = r := by
  refine ⟨scaleAt b (r / ∑ i ∈ S, n i * x i ^ b), scaleAt_pos (div_pos hr hnn), ?_⟩
  have : ∀ i ∈ S, n i * (x i / scaleAt b (r / ∑ i ∈ S, n i * x i ^ b)) ^ b = n i * x i ^ b * (r / ∑ i ∈ S, n i * x i ^ b) := fun i hi => by
    rw [power_scaleAt hb (div_pos hr hnn) (hx i hi).le]; ring
  rw [sum_congr rfl this, ← sum_mul, mul_div_cancel₀ _ hnn.ne']

/-- **Theorem 1**: with some age above the mean log age of the failures, `(a, b)` is a best Weibull if and only if `b` is the root of `shapeP` above 0 and `a` the scale at which the sum of `n (x / a) ^ b` over all
units is the number of failures. -/
theorem running_best_iff (hM : ∃ i ∈ S, 0 < centred D n x i) (a b : ℝ) : IsBest (runningRows S D n x) a b ↔
    0 < a ∧ 0 < b ∧ shapeP S n (centred D n x) b = 0 ∧ ∑ i ∈ S, n i * (x i / a) ^ b = ∑ i ∈ D, n i := by
  set u := centred D n x with hu
  have hS : S.Nonempty := hD.mono hDS
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  set r := ∑ i ∈ D, n i
  have hne := u_ne hM
  obtain ⟨bs, ⟨hbs, hroot⟩, honly⟩ := running_root hn hM
  have E0 := fun b => expSum_pos (u := u) hn hne b
  have mu0 : ∀ a b : ℝ, 0 < a → 0 < ∑ i ∈ S, n i * (x i / a) ^ b := fun a b ha =>
    sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (div_pos (hx i hi) ha) b)) hS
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
  obtain ⟨as, has, hmas⟩ := mu_scale hx hbs hr (sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (hx i hi) bs)) hS)
  have value : ∀ a b : ℝ, 0 < a → 0 < b → logLik (runningRows S D n x) a b =
      (r * log (∑ i ∈ S, n i * (x i / a) ^ b) - ∑ i ∈ S, n i * (x i / a) ^ b) + r * G b - r * meanLogX D n x := fun a b ha hb => by
    rw [running_logLik hDS hD hn hx ha hb]; ring
  constructor
  · rintro ⟨ha, hb, hmax⟩
    have k := hmax as bs has hbs
    rw [value as bs has hbs, value a b ha hb, hmas] at k
    have k1 := mu_part hr (mu0 a b ha)
    have hbb : b = bs := by
      by_contra hne'
      have := mul_lt_mul_of_pos_left (inb b hb hne') hr
      linarith [k1.1]
    subst hbb
    exact ⟨ha, hb, hroot, k1.2 (by linarith [k1.1])⟩
  · rintro ⟨ha, hb, hP, hsum⟩
    have hbb : b = bs := honly b ⟨hb, hP⟩
    subst hbb
    refine ⟨ha, hb, fun a' b' ha' hb' => ?_⟩
    rw [value a' b' ha' hb', value a b ha hb, hsum]
    have k1 := (mu_part hr (mu0 a' b' ha')).1
    have k2 : G b' ≤ G b := by
      by_cases h : b' = b
      · rw [h]
      · exact (inb b' hb' h).le
    linarith [mul_le_mul_of_nonneg_left k2 hr.le]

/-- There is a best Weibull exactly if the failures are not all at one age that no unit ran past. -/
theorem running_best_exists_iff : (∃ a b, IsBest (runningRows S D n x) a b) ↔ ¬∃ t, (∀ i ∈ D, x i = t) ∧ ∀ i ∈ S, x i ≤ t := by
  have hS : S.Nonempty := hD.mono hDS
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have h0 := centred_sum (S := D) (n := n) (x := x) hr.ne'
  have hnD : ∀ i ∈ D, 0 < n i := fun i hi => hn i (hDS hi)
  have key : (∃ i ∈ S, 0 < centred D n x i) ↔ ¬∃ t, (∀ i ∈ D, x i = t) ∧ ∀ i ∈ S, x i ≤ t := by
    constructor
    · rintro ⟨i, hi, hu⟩ ⟨t, h1, h2⟩
      obtain ⟨j, hj⟩ := hD
      have ht : 0 < t := by rw [← h1 j hj]; exact hx j (hDS hj)
      have m : meanLogX D n x = log t := by
        unfold meanLogX
        rw [sum_congr rfl fun i hi => by rw [h1 i hi], ← sum_mul, mul_div_cancel_left₀ _ hr.ne']
      unfold centred at hu
      rw [m] at hu
      linarith [log_le_log (hx i hi) (h2 i hi)]
    · intro h
      by_contra hcon
      push Not at hcon
      -- then every failure is at the mean
      have zero : ∀ i ∈ D, centred D n x i = 0 := by
        by_contra hz
        push Not at hz
        obtain ⟨i, hi, hu⟩ := hz
        have : ∑ i ∈ D, n i * centred D n x i < 0 := sum_neg' (fun i hi => mul_nonpos_of_nonneg_of_nonpos (hnD i hi).le (hcon i (hDS hi)))
          ⟨i, hi, mul_neg_of_pos_of_neg (hnD i hi) (lt_of_le_of_ne (hcon i (hDS hi)) hu)⟩
        linarith
      refine h ⟨exp (meanLogX D n x), fun i hi => ?_, fun i hi => ?_⟩
      · have := zero i hi
        unfold centred at this
        rw [← exp_log (hx i (hDS hi))]; congr 1; linarith
      · have := hcon i hi
        unfold centred at this
        rw [← exp_log (hx i hi)]; exact exp_le_exp.mpr (by linarith)
  rw [← key]
  constructor
  · rintro ⟨a, b, ha, hb, hmax⟩
    by_contra hcon
    push Not at hcon
    -- a larger shape is better
    set u := centred D n x
    have E0 : ∀ b, 0 < expSum S n u b := fun b => sum_pos (fun i hi => mul_pos (hn i hi) (exp_pos _)) hS
    set G : ℝ → ℝ := fun b => log b - log (expSum S n u b) with hG
    have up : StrictMonoOn G (Set.Ioi 0) := by
      have dG : ∀ b, 0 < b → HasDerivAt G (-(shapeP S n u b) / (b * expSum S n u b)) b := fun b hb => by
        refine ((hasDerivAt_log hb.ne').sub ((hasDeriv_expSum b).log (E0 b).ne')).congr_deriv ?_
        have := (E0 b).ne'
        rw [shapeP_eq]; field_simp; ring
      refine strictMonoOn_of_deriv_pos (convex_Ioi 0) (fun b hb => (dG b hb).continuousAt.continuousWithinAt) fun b hb => ?_
      rw [interior_Ioi] at hb
      rw [(dG b hb).deriv]
      exact div_pos (by linarith [shapeP_neg hn hS hcon hb]) (mul_pos hb (E0 b))
    have hb1 : 0 < b + 1 := by linarith
    obtain ⟨a', ha', hsum⟩ := mu_scale hx hb1 hr (sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (hx i hi) (b + 1))) hS)
    have k := hmax a' (b + 1) ha' hb1
    rw [running_logLik hDS hD hn hx ha hb, running_logLik hDS hD hn hx ha' hb1, hsum] at k
    have k1 := (mu_part hr (sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (div_pos (hx i hi) ha) b)) hS)).1
    have k2 := mul_lt_mul_of_pos_left (up (mem_Ioi.mpr hb) (mem_Ioi.mpr hb1) (by linarith)) hr
    simp only [hG] at k2
    linarith
  · intro hM
    obtain ⟨bs, ⟨hbs, hroot⟩, -⟩ := running_root hn hM
    obtain ⟨as, has, hmas⟩ := mu_scale hx hbs hr (sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (hx i hi) bs)) hS)
    exact ⟨as, bs, (running_best_iff hDS hD hn hx hM as bs).mpr ⟨has, hbs, hroot, hmas⟩⟩

/-- **Theorem 4.** Let `q` be `shapeP b / expSum b` at some shape `b`, above -1. No Weibull has a log-likelihood higher than the best one of that shape by more than `r q ^ 2 / (1 + q)`, `r` the number of failures. -/
theorem stop_bound (hM : ∃ i ∈ S, 0 < centred D n x i) {a b q : ℝ} (ha : 0 < a) (hb : 0 < b) (hsum : ∑ i ∈ S, n i * (x i / a) ^ b = ∑ i ∈ D, n i)
    (hq : q = shapeP S n (centred D n x) b / expSum S n (centred D n x) b) (hq1 : -1 < q) {a' b' : ℝ} (ha' : 0 < a') (hb' : 0 < b') :
    logLik (runningRows S D n x) a' b' ≤ logLik (runningRows S D n x) a b + (∑ i ∈ D, n i) * (q ^ 2 / (1 + q)) := by
  set u := centred D n x with hu
  have hS : S.Nonempty := hD.mono hDS
  have hr : 0 < ∑ i ∈ D, n i := sum_pos (fun i hi => hn i (hDS hi)) hD
  have hne := u_ne hM
  obtain ⟨bs, ⟨hbs, hroot⟩, -⟩ := running_root hn hM
  obtain ⟨as, has, hmas⟩ := mu_scale hx hbs hr (sum_pos (fun i hi => mul_pos (hn i hi) (rpow_pos_of_pos (hx i hi) bs)) hS)
  have best := (running_best_iff hDS hD hn hx hM as bs).mpr ⟨has, hbs, hroot, hmas⟩
  refine (best.2.2 a' b' ha' hb').trans ?_
  rw [running_logLik hDS hD hn hx has hbs, running_logLik hDS hD hn hx ha hb, hmas, hsum, ← hu]
  have E0 := fun b => expSum_pos (u := u) hn hne b
  -- `1 + q = b U(b)`
  have hU : 1 + q = b * meanU S n u b := by
    have := (E0 b).ne'
    rw [hq, shapeP_eq]; unfold meanU; field_simp; ring
  have hU0 : 0 < meanU S n u b := by
    by_contra hcon
    have := mul_nonpos_of_nonneg_of_nonpos hb.le (not_lt.mp hcon)
    linarith
  obtain ⟨o1, o2⟩ := one_over_mean hn hM hbs hroot b
  have mono := meanU_mono hn (u := u) hS
  set G : ℝ → ℝ := fun b => log b - log (expSum S n u b) with hG
  have dG : ∀ b, 0 < b → HasDerivAt G (1 / b - meanU S n u b) b := fun b hb => by
    refine ((hasDerivAt_log hb.ne').sub ((hasDeriv_expSum b).log (E0 b).ne')).congr_deriv ?_
    unfold meanU; rw [one_div]
  have e1 : 1 / b - meanU S n u b = -q / b := by rw [eq_div_iff hb.ne', sub_mul]; field_simp; linarith
  have e2 : 1 / meanU S n u b - b = -(b * q) / (1 + q) := by
    rw [hU]; have := hU0.ne'; have := hb.ne'; field_simp; linarith
  have gap : G bs - G b ≤ q ^ 2 / (1 + q) := by
    have e3 : -q / b * (-(b * q) / (1 + q)) = q ^ 2 / (1 + q) := by field_simp
    have hq0 : 0 < 1 + q := by linarith
    rcases lt_trichotomy b bs with hlt | rfl | hlt
    · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope G (fun b => 1 / b - meanU S n u b) hlt
        (fun c hc => (dG c (hb.trans_le hc.1)).continuousAt.continuousWithinAt) fun c hc => dG c (hb.trans hc.1)
      rw [eq_div_iff (sub_pos.mpr hlt).ne'] at e
      have s1 : 1 / c - meanU S n u c ≤ -q / b := by
        rw [← e1]; linarith [one_div_le_one_div_of_le hb hc.1.le, mono hc.1.le]
      have s0 : 0 ≤ -q / b := by
        rw [← e1]
        have := mono hlt.le
        rw [meanU_root hn hM hbs hroot] at this
        linarith [one_div_le_one_div_of_le hb hlt.le]
      have s2 : bs - b ≤ -(b * q) / (1 + q) := by rw [← e2]; linarith [o2 hlt.le hU0]
      rw [← e, ← e3]
      exact mul_le_mul s1 s2 (sub_pos.mpr hlt).le s0
    · rw [sub_self]; exact div_nonneg (sq_nonneg q) hq0.le
    · obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope G (fun b => 1 / b - meanU S n u b) hlt
        (fun c hc => (dG c (hbs.trans_le hc.1)).continuousAt.continuousWithinAt) fun c hc => dG c (hbs.trans hc.1)
      rw [eq_div_iff (sub_pos.mpr hlt).ne'] at e
      have hc0 := hbs.trans hc.1
      have s1 : -(1 / c - meanU S n u c) ≤ -(-q / b) := by
        rw [← e1]; linarith [one_div_le_one_div_of_le hc0 hc.2.le, mono hc.2.le]
      have s0 : 0 ≤ -(-q / b) := by
        rw [← e1]
        have := mono hlt.le
        rw [meanU_root hn hM hbs hroot] at this
        linarith [one_div_le_one_div_of_le hbs hlt.le]
      have s2 : b - bs ≤ -(-(b * q) / (1 + q)) := by rw [← e2]; linarith [o1 hlt.le]
      have k := mul_le_mul s1 s2 (sub_pos.mpr hlt).le s0
      rw [neg_mul_neg, e3] at k
      linarith
  have := mul_le_mul_of_nonneg_left gap hr.le
  simp only [hG] at this
  linarith

end Best

end Surpyval

#print axioms Surpyval.running_root
#print axioms Surpyval.one_over_mean
#print axioms Surpyval.look_error
#print axioms Surpyval.running_bounds
#print axioms Surpyval.one_way_step
#print axioms Surpyval.one_way
#print axioms Surpyval.one_way_is_newton
#print axioms Surpyval.one_way_any
#print axioms Surpyval.running_best_iff
#print axioms Surpyval.running_best_exists_iff
#print axioms Surpyval.stop_bound
