import Mathlib

/-!
# The curve that a LogLogistic's shape is read from, given a mean and a variance

`docs/proofs/direct_moments_and_spacings.rst`, Lemma 4. With `s = (π / beta)²` the shape solves `P s = v / (m² + v)`.
-/

open Real Set Filter Topology

namespace Surpyval.DirectMomentsTangent

/-- `1 - √s cot √s`, and `0` at `0`. -/
noncomputable def P (s : ℝ) : ℝ := if s = 0 then 0 else 1 - √s * cot √s

/-- `n² π²`, from `n = 1` on. -/
noncomputable def N (n : ℕ) : ℝ := ((n : ℝ) + 1) ^ 2 * π ^ 2

/-- A term of the sum for `P`, and its slopes. -/
noncomputable def p0 (n : ℕ) (s : ℝ) : ℝ := s / (N n - s)
noncomputable def p1 (n : ℕ) (s : ℝ) : ℝ := N n / (N n - s) ^ 2
noncomputable def p2 (n : ℕ) (s : ℝ) : ℝ := 2 * N n / (N n - s) ^ 3

lemma N_ge (n : ℕ) : π ^ 2 ≤ N n := by
  have : (1 : ℝ) ≤ ((n : ℝ) + 1) ^ 2 := one_le_pow₀ (by linarith [n.cast_nonneg (α := ℝ)])
  unfold N; nlinarith [sq_nonneg π]

lemma N_pos (n : ℕ) : 0 < N n := lt_of_lt_of_le (by positivity) (N_ge n)

lemma gap {n : ℕ} {s : ℝ} (hs : s < π ^ 2) : 0 < N n - s := by linarith [N_ge n]

/-- How far a term is from its pole, up to `R`. -/
lemma gap_ge {n : ℕ} {s R : ℝ} (hs : s ≤ R) (hR0 : 0 ≤ R) : N n * (1 - R / π ^ 2) ≤ N n - s := by
  have : R ≤ N n * (R / π ^ 2) := by
    rw [mul_div_assoc', le_div_iff₀ (by positivity)]
    nlinarith [N_ge n]
  linarith

lemma summable_N : Summable fun n => 1 / N n := by
  have h := (summable_nat_add_iff 1).2 (Real.summable_one_div_nat_pow.2 (by norm_num : 1 < 2))
  refine ((by simpa using h : Summable fun m : ℕ => 1 / ((m : ℝ) + 1) ^ 2).mul_right (1 / π ^ 2)).congr fun n => ?_
  unfold N; field_simp

lemma hasDerivAt_p0 {n : ℕ} {s : ℝ} (hs : s < π ^ 2) : HasDerivAt (p0 n) (p1 n s) s := by
  have hg := (gap (n := n) hs).ne'
  refine ((hasDerivAt_id s).div ((hasDerivAt_id s).const_sub (N n)) hg).congr_deriv ?_
  simp [p1]

lemma hasDerivAt_p1 {n : ℕ} {s : ℝ} (hs : s < π ^ 2) : HasDerivAt (p1 n) (p2 n s) s := by
  have hg := (gap (n := n) hs).ne'
  have h := ((((hasDerivAt_id s).const_sub (N n)).pow 2).inv (pow_ne_zero 2 hg)).const_mul (N n)
  refine h.congr_deriv ?_
  simp only [p2, id, Pi.pow_apply]
  field_simp
  push_cast
  ring

/-- What the slopes of a term are below, up to `R`. -/
noncomputable def most (R : ℝ) (n : ℕ) : ℝ := (1 / (1 - R / π ^ 2) ^ 2 + 2 / (1 - R / π ^ 2) ^ 3) * (1 / N n)

lemma share_pos {R : ℝ} (hR : R < π ^ 2) : 0 < 1 - R / π ^ 2 := by
  rw [sub_pos, div_lt_one (by positivity)]; exact hR

lemma N_one (n : ℕ) : 1 ≤ N n := le_trans (by nlinarith [pi_gt_three]) (N_ge n)

lemma p1_le {n : ℕ} {s R : ℝ} (hs : s ≤ R) (hR0 : 0 ≤ R) (hR : R < π ^ 2) : p1 n s ≤ most R n := by
  have hd := share_pos hR
  have hN := N_pos n
  have hg := gap_ge (n := n) hs hR0
  calc p1 n s ≤ N n / (N n * (1 - R / π ^ 2)) ^ 2 := by unfold p1; gcongr
    _ = 1 / (1 - R / π ^ 2) ^ 2 * (1 / N n) := by field_simp
    _ ≤ most R n := by unfold most; gcongr; exact le_add_of_nonneg_right (by positivity)

lemma p2_le {n : ℕ} {s R : ℝ} (hs : s ≤ R) (hR0 : 0 ≤ R) (hR : R < π ^ 2) : p2 n s ≤ most R n := by
  have hd := share_pos hR
  have hN := N_pos n
  have hg := gap_ge (n := n) hs hR0
  calc p2 n s ≤ 2 * N n / (N n * (1 - R / π ^ 2)) ^ 3 := by unfold p2; gcongr
    _ = 2 / (1 - R / π ^ 2) ^ 3 * (1 / N n) * (1 / N n) := by field_simp
    _ ≤ 2 / (1 - R / π ^ 2) ^ 3 * (1 / N n) * 1 := by
        gcongr; rw [div_le_one hN]; exact N_one n
    _ ≤ most R n := by rw [mul_one]; unfold most; gcongr; exact le_add_of_nonneg_left (by positivity)

lemma p1_pos {n : ℕ} {s : ℝ} (hs : s < π ^ 2) : 0 < p1 n s := by
  have := gap (n := n) hs; have := N_pos n; unfold p1; positivity

lemma p2_pos {n : ℕ} {s : ℝ} (hs : s < π ^ 2) : 0 < p2 n s := by
  have := gap (n := n) hs; have := N_pos n; unfold p2; positivity

lemma summable_most (R : ℝ) : Summable (most R) := summable_N.mul_left _

/-- A place between `s` and `π²`. -/
lemma room {s : ℝ} (hs : s < π ^ 2) : ∃ R, 0 ≤ R ∧ s < R ∧ R < π ^ 2 :=
  ⟨(max s 0 + π ^ 2) / 2, by have := le_max_right s 0; positivity, by
    have := le_max_left s 0; linarith [max_lt hs (by positivity : (0 : ℝ) < π ^ 2)], by
    linarith [max_lt hs (by positivity : (0 : ℝ) < π ^ 2)]⟩

noncomputable def P1 (s : ℝ) : ℝ := 2 * ∑' n, p1 n s
noncomputable def P2 (s : ℝ) : ℝ := 2 * ∑' n, p2 n s

lemma summable_p1 {s : ℝ} (hs : s < π ^ 2) : Summable fun n => p1 n s := by
  obtain ⟨R, h0, h1, h2⟩ := room hs
  exact .of_nonneg_of_le (fun n => (p1_pos hs).le) (fun n => p1_le h1.le h0 h2) (summable_most R)

lemma summable_p2 {s : ℝ} (hs : s < π ^ 2) : Summable fun n => p2 n s := by
  obtain ⟨R, h0, h1, h2⟩ := room hs
  exact .of_nonneg_of_le (fun n => (p2_pos hs).le) (fun n => p2_le h1.le h0 h2) (summable_most R)

lemma p0_zero (n : ℕ) : p0 n 0 = 0 := by simp [p0]

lemma bound1 {R : ℝ} (h0 : 0 ≤ R) (h2 : R < π ^ 2) (n : ℕ) (y : ℝ) (hy : y ∈ Iio R) : ‖p1 n y‖ ≤ most R n := by
  have hy' : y < R := hy
  rw [norm_of_nonneg (p1_pos (hy'.trans h2)).le]
  exact p1_le hy'.le h0 h2

/-- With `0` inside: up to `R > 0`. -/
lemma room' {s : ℝ} (hs : s < π ^ 2) : ∃ R, 0 < R ∧ s < R ∧ R < π ^ 2 :=
  ⟨(max s 0 + π ^ 2) / 2, by have := le_max_right s 0; have := pi_pos; positivity, by
    have := le_max_left s 0; linarith [max_lt hs (by positivity : (0 : ℝ) < π ^ 2)], by
    linarith [max_lt hs (by positivity : (0 : ℝ) < π ^ 2)]⟩

lemma summable_p0 {s : ℝ} (hs : s < π ^ 2) : Summable fun n => p0 n s := by
  obtain ⟨R, h0, h1, h2⟩ := room' hs
  exact summable_of_summable_hasDerivAt_of_isPreconnected (summable_most R) isOpen_Iio isPreconnected_Iio
    (fun n y hy => hasDerivAt_p0 (lt_trans hy h2)) (bound1 h0.le h2) (mem_Iio.2 h0) (by simp [p0_zero]) h1

lemma hasDerivAt_sum {s : ℝ} (hs : s < π ^ 2) : HasDerivAt (fun s => 2 * ∑' n, p0 n s) (P1 s) s := by
  obtain ⟨R, h0, h1, h2⟩ := room' hs
  exact (hasDerivAt_tsum_of_isPreconnected (summable_most R) isOpen_Iio isPreconnected_Iio
    (fun n y hy => hasDerivAt_p0 (lt_trans hy h2)) (bound1 h0.le h2) (mem_Iio.2 h0) (by simp [p0_zero]) h1).const_mul 2

lemma hasDerivAt_P1 {s : ℝ} (hs : s < π ^ 2) : HasDerivAt P1 (P2 s) s := by
  obtain ⟨R, h0, h1, h2⟩ := room' hs
  refine (hasDerivAt_tsum_of_isPreconnected (summable_most R) isOpen_Iio isPreconnected_Iio
    (fun n y hy => hasDerivAt_p1 (lt_trans hy h2)) (fun n y hy => ?_) (mem_Iio.2 h0)
    (summable_p1 (by positivity)) h1).const_mul 2
  have hy' : y < R := hy
  rw [norm_of_nonneg (p2_pos (hy'.trans h2)).le]
  exact p2_le hy'.le h0.le h2

/-- The expansion of the cotangent. -/
lemma P_eq {s : ℝ} (h0 : 0 ≤ s) (hs : s < π ^ 2) : P s = 2 * ∑' n, p0 n s := by
  rcases h0.eq_or_lt with rfl | h
  · simp [P, p0_zero]
  have hw : 0 < √s := sqrt_pos.2 h
  have hw1 : √s < π := (sqrt_lt' pi_pos).2 hs
  set x := √s / π with hx
  have hx0 : 0 < x := by positivity
  have hx1 : x < 1 := (div_lt_one pi_pos).2 hw1
  have hc : (x : ℂ) ∈ Complex.integerComplement := by
    rintro ⟨n, hn⟩
    have hn' : (n : ℝ) = x := by exact_mod_cast hn
    have h1 : (0 : ℝ) < n := hn' ▸ hx0
    have h2 : (n : ℝ) < 1 := hn' ▸ hx1
    have h1' : 0 < n := by exact_mod_cast h1
    have h2' : n < 1 := by exact_mod_cast h2
    omega
  have key := cot_series_rep' hc
  have hr : π * cot (π * x) - 1 / x = ∑' n : ℕ, (1 / (x - (n + 1)) + 1 / (x + (n + 1))) := by
    exact_mod_cast key
  have hpx : π * x = √s := by rw [hx]; field_simp
  rw [P, ite_eq_right h.ne', ← tsum_mul_left]
  have h2 : √s * cot √s - 1 = ∑' n : ℕ, x * (1 / (x - (n + 1)) + 1 / (x + (n + 1))) := by
    rw [tsum_mul_left, ← hr, hpx, ← hpx]; field_simp
  rw [show 1 - √s * cot √s = -(√s * cot √s - 1) by ring, h2, ← tsum_neg]
  refine tsum_congr fun n => ?_
  have hn : (0 : ℝ) ≤ n := n.cast_nonneg
  have e1 : x - (n + 1) ≠ 0 := by linarith
  have e2 : x + (n + 1) ≠ 0 := by positivity
  have e3 := (gap (n := n) hs).ne'
  have hs2 : s = (π * x) ^ 2 := by rw [hpx, sq_sqrt h0]
  have e4 : N n - s = π ^ 2 * ((n + 1 - x) * (n + 1 + x)) := by rw [hs2, N]; ring
  have e5 : (n : ℝ) + 1 - x ≠ 0 := by linarith
  have e6 : (n : ℝ) + 1 + x ≠ 0 := by positivity
  rw [p0, e4, hs2]
  field_simp
  ring

lemma P_zero : P 0 = 0 := by simp [P]

/-- Above 0 the slope is on both sides. -/
lemma hasDerivAt_P {s : ℝ} (h0 : 0 < s) (hs : s < π ^ 2) : HasDerivAt P (P1 s) s :=
  (hasDerivAt_sum hs).congr_of_eventuallyEq
    (by filter_upwards [Ioo_mem_nhds h0 hs] with y hy using P_eq hy.1.le hy.2)

lemma hasDerivWithinAt_P {s : ℝ} (h0 : 0 ≤ s) (hs : s < π ^ 2) : HasDerivWithinAt P (P1 s) (Ici 0) s := by
  refine (hasDerivAt_sum hs).hasDerivWithinAt.congr_of_eventuallyEq ?_ (P_eq h0 hs)
  filter_upwards [inter_mem_nhdsWithin (Ici 0) (Iio_mem_nhds hs)] with y hy using P_eq hy.1 hy.2

lemma P1_zero : P1 0 = 1 / 3 := by
  have hz : HasSum (fun n : ℕ => 1 / ((n : ℝ) + 1) ^ 2) (π ^ 2 / 6) := by
    have h := (hasSum_nat_add_iff' (f := fun n : ℕ => 1 / (n : ℝ) ^ 2) 1).2 hasSum_zeta_two
    simpa using h
  have h := (hz.mul_right (1 / π ^ 2)).tsum_eq
  have e : ∀ n, p1 n 0 = 1 / ((n : ℝ) + 1) ^ 2 * (1 / π ^ 2) := fun n => by
    have := N_pos n
    rw [p1, sub_zero, N]; field_simp
  rw [P1, tsum_congr e, h]
  field_simp
  norm_num

lemma P_end : P (π ^ 2 / 4) = 1 := by
  have : √(π ^ 2 / 4) = π / 2 := by
    rw [show π ^ 2 / 4 = (π / 2) ^ 2 by ring, sqrt_sq (by positivity)]
  rw [P, ite_eq_right (by positivity), this, cot_eq_cos_div_sin, cos_pi_div_two]; simp

lemma P1_pos {s : ℝ} (hs : s < π ^ 2) : 0 < P1 s :=
  mul_pos two_pos ((summable_p1 hs).tsum_pos (fun n => (p1_pos hs).le) 0 (p1_pos hs))

lemma P2_pos {s : ℝ} (hs : s < π ^ 2) : 0 < P2 s :=
  mul_pos two_pos ((summable_p2 hs).tsum_pos (fun n => (p2_pos hs).le) 0 (p2_pos hs))

lemma P2_le {s : ℝ} (hs : s < π ^ 2) : P2 s ≤ 2 * P1 s / (π ^ 2 - s) := by
  have h := sub_pos.2 hs
  have : ∑' n, p2 n s ≤ ∑' n, 2 / (π ^ 2 - s) * p1 n s := by
    refine (summable_p2 hs).tsum_le_tsum (fun n => ?_) ((summable_p1 hs).mul_left _)
    have hg := gap (n := n) hs
    have hN := N_pos n
    have hN' := N_ge n
    calc p2 n s = 2 / (N n - s) * p1 n s := by unfold p2 p1; field_simp
      _ ≤ _ := by have := p1_pos (n := n) hs; gcongr
  rw [tsum_mul_left] at this
  rw [P2, P1]
  calc _ ≤ 2 * (2 / (π ^ 2 - s) * ∑' n, p1 n s) := by gcongr
    _ = _ := by ring

lemma P2_mono {s t : ℝ} (hst : s < t) (ht : t < π ^ 2) : P2 s < P2 t := by
  have hs := hst.trans ht
  have h : ∀ n, p2 n s < p2 n t := fun n => by
    have hg := gap (n := n) ht
    have hN := N_pos n
    unfold p2
    gcongr
  exact mul_lt_mul_of_pos_left
    (Summable.tsum_lt_tsum (fun n => (h n).le) (h 0) (summable_p2 hs) (summable_p2 ht)) two_pos

lemma continuousOn_P : ContinuousOn P (Ico 0 (π ^ 2)) := fun s hs =>
  (hasDerivWithinAt_P hs.1 hs.2).continuousWithinAt.mono Ico_subset_Ici_self

/-- The sum by powers. -/
lemma P_powers {s : ℝ} (h0 : 0 ≤ s) (hs : s < π ^ 2) :
    HasSum (fun k : ℕ => 2 * (riemannZeta (2 * (k + 1) : ℕ)).re * (s / π ^ 2) ^ (k + 1)) (P s) := by
  let f : ℕ × ℕ → ℝ := fun q => (s / N q.1) ^ (q.2 + 1)
  have hr : ∀ n, 0 ≤ s / N n ∧ s / N n < 1 := fun n =>
    ⟨div_nonneg h0 (N_pos n).le, (div_lt_one (N_pos n)).2 (hs.trans_le (N_ge n))⟩
  have hf0 : 0 ≤ f := fun q => pow_nonneg (hr q.1).1 _
  have hrow : ∀ n, HasSum (fun k => f (n, k)) (p0 n s) := fun n => by
    have h := (hasSum_geometric_of_lt_one (hr n).1 (hr n).2).mul_left (s / N n)
    have e : s / N n * (1 - s / N n)⁻¹ = p0 n s := by
      have := (N_pos n).ne'; have := (gap (n := n) hs).ne'
      unfold p0; field_simp
    rw [e] at h
    exact h.congr_fun fun k => by simp only [f]; ring
  have hsum : Summable f := (summable_prod_of_nonneg hf0).2
    ⟨fun n => (hrow n).summable, (summable_p0 hs).congr fun n => (hrow n).tsum_eq.symm⟩
  have hcol : ∀ k : ℕ, ∑' n, f (n, k) = (riemannZeta (2 * (k + 1) : ℕ)).re * (s / π ^ 2) ^ (k + 1) := fun k => by
    have hz : (riemannZeta (2 * (k + 1) : ℕ)).re = ∑' n : ℕ, 1 / ((n : ℝ) + 1) ^ (2 * (k + 1)) := by
      rw [zeta_nat_eq_tsum_of_gt_one (by omega)]
      have hs' : Summable fun n : ℕ => 1 / (n : ℝ) ^ (2 * (k + 1)) := Real.summable_one_div_nat_pow.2 (by omega)
      have e : (∑' n : ℕ, 1 / (n : ℂ) ^ (2 * (k + 1))) = ((∑' n : ℕ, 1 / (n : ℝ) ^ (2 * (k + 1)) : ℝ) : ℂ) := by
        push_cast; rfl
      rw [e, Complex.ofReal_re, hs'.tsum_eq_zero_add]
      simp
    rw [hz, ← tsum_mul_right]
    refine tsum_congr fun n => ?_
    have hn : (n : ℝ) + 1 ≠ 0 := by positivity
    simp only [f, N]
    rw [pow_mul, ← one_div_pow, show s / (((n : ℝ) + 1) ^ 2 * π ^ 2) = 1 / ((n : ℝ) + 1) ^ 2 * (s / π ^ 2) by
      field_simp, mul_pow]
  have hs2 := hsum.prod_symm.hasSum.prod_fiberwise fun k => (hsum.prod_symm.prod_factor k).hasSum
  have ht : ∑' q : ℕ × ℕ, f q.swap = ∑' n, p0 n s := by
    rw [show ∑' q : ℕ × ℕ, f q.swap = ∑' q, f q from (Equiv.prodComm ℕ ℕ).tsum_eq f, hsum.tsum_prod]
    exact tsum_congr fun n => (hrow n).tsum_eq
  rw [ht] at hs2
  rw [P_eq h0 hs]
  refine (hs2.mul_left 2).congr_fun fun k => ?_
  simp only [Prod.swap_prod_mk]
  rw [hcol k]; ring

/-- **Lemma 4** of direct_moments_and_spacings.rst. `P` is these two sums; it rises strictly and is strictly convex, and its second slope rises; it is 0 at 0 with
the slope 1/3 (to the right, as `P` starts at 0), and 1 at `π² / 4`; and its second slope is at most `2 / (π² - s)` times its first. -/
theorem loglogistic_moment_curve :
    (∀ s, 0 ≤ s → s < π ^ 2 →
      HasSum (fun n : ℕ => 2 * (s / (((n : ℝ) + 1) ^ 2 * π ^ 2 - s))) (P s) ∧
      HasSum (fun k : ℕ => 2 * (riemannZeta (2 * (k + 1) : ℕ)).re * (s / π ^ 2) ^ (k + 1)) (P s)) ∧
    StrictMonoOn P (Ico 0 (π ^ 2)) ∧ StrictConvexOn ℝ (Ico 0 (π ^ 2)) P ∧
    StrictMonoOn (deriv (deriv P)) (Ioo 0 (π ^ 2)) ∧
    P 0 = 0 ∧ HasDerivWithinAt P (1 / 3) (Ici 0) 0 ∧ P (π ^ 2 / 4) = 1 ∧
    ∀ s, 0 < s → s < π ^ 2 → DifferentiableAt ℝ P s ∧ DifferentiableAt ℝ (deriv P) s ∧
      deriv (deriv P) s ≤ 2 * deriv P s / (π ^ 2 - s) := by
  have e1 : ∀ s ∈ Ioo 0 (π ^ 2), deriv P s = P1 s := fun s hs => (hasDerivAt_P hs.1 hs.2).deriv
  have h2 : ∀ s ∈ Ioo 0 (π ^ 2), HasDerivAt (deriv P) (P2 s) s := fun s hs =>
    (hasDerivAt_P1 hs.2).congr_of_eventuallyEq (by filter_upwards [Ioo_mem_nhds hs.1 hs.2] using e1)
  refine ⟨fun s h0 hs => ⟨?_, P_powers h0 hs⟩, ?_, ?_, ?_, P_zero, P1_zero ▸ hasDerivWithinAt_P le_rfl (by positivity),
    P_end, fun s h0 hs => ⟨(hasDerivAt_P h0 hs).differentiableAt, (h2 s ⟨h0, hs⟩).differentiableAt, ?_⟩⟩
  · rw [P_eq h0 hs]; exact (summable_p0 hs).hasSum.mul_left 2
  · refine strictMonoOn_of_deriv_pos (convex_Ico 0 _) continuousOn_P fun s hs => ?_
    rw [interior_Ico] at hs
    rw [e1 s hs]; exact P1_pos hs.2
  · refine strictConvexOn_of_deriv2_pos (convex_Ico 0 _) continuousOn_P fun s hs => ?_
    rw [interior_Ico] at hs
    rw [Function.iterate_succ, Function.iterate_one, Function.comp_apply, (h2 s hs).deriv]
    exact P2_pos hs.2
  · intro s hs t ht hst
    rw [(h2 s hs).deriv, (h2 t ht).deriv]
    exact P2_mono hst ht.2
  · rw [(h2 s ⟨h0, hs⟩).deriv, e1 s ⟨h0, hs⟩]
    exact P2_le hs

end Surpyval.DirectMomentsTangent

#print axioms Surpyval.DirectMomentsTangent.loglogistic_moment_curve
