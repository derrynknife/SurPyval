import Mathlib

/-!
# A function with one change of sign, seen through a log-convex kernel

For **Theorem 5a** of `docs/proofs/counts.rst`. `cubes x = ∑ 1 / (x + n) ^ 3`, `n = 0, 1, 2, …`.

* `cubes_ratio`: `cubes (r' + t) / cubes (r + t)`, with `r < r'`, rises strictly with `t`: `cubes` is strictly log-convex, as a sum of such functions (Hölder).
* `one_change`: so if `K` is nowhere above 0 before `t₀` and nowhere below 0 after it, and not 0 throughout, then `∫ K t * cubes (r + t) dt` over `cubes (r + t₀)` rises strictly with `r`, and is 0 at one `r` at most.

The page takes two steps here, with the integrals of `exp (- r u)`; this is one, with a sum for the kernel.
-/

open Real Set Filter Topology MeasureTheory Interval

namespace Surpyval.CountsKernel

/-- The sum of `1 / (x + n) ^ 3`. -/
noncomputable def cubes (x : ℝ) : ℝ := ∑' n : ℕ, 1 / (x + n) ^ 3

lemma cubes_summable {x : ℝ} (hx : 0 < x) : Summable fun n : ℕ => 1 / (x + n) ^ 3 := by
  have h := (Real.summable_one_div_nat_add_rpow x 3).2 (by norm_num)
  refine h.congr fun n => ?_
  have : 0 < x + n := by positivity
  rw [add_comm, abs_of_pos this]; norm_cast

lemma cubes_pos {x : ℝ} (hx : 0 < x) : 0 < cubes x :=
  (cubes_summable hx).tsum_pos (fun n => by positivity) 0 (by positivity)

lemma cubes_continuous {a : ℝ} (ha : 0 < a) : ContinuousOn cubes (Ici a) := by
  refine continuousOn_tsum (u := fun n : ℕ => 1 / (a + n) ^ 3) (fun n => ?_) (cubes_summable ha) fun n x hx => ?_
  · refine continuousOn_const.div ((continuousOn_id.add continuousOn_const).pow 3) fun x hx => ?_
    have : 0 < x := ha.trans_le hx
    show (x + (n:ℝ)) ^ 3 ≠ 0; positivity
  · have h0 : 0 < x := ha.trans_le hx
    have : a ≤ x := hx
    rw [norm_of_nonneg (by positivity)]
    gcongr

/-- One term is strictly log-convex. -/
lemma cube_between {x y l : ℝ} (hx : 0 < x) (hxy : x < y) (h0 : 0 < l) (h1 : l < 1) :
    1 / ((1 - l) * x + l * y) ^ 3 < (1 / x ^ 3) ^ (1 - l) * (1 / y ^ 3) ^ l := by
  have hy : 0 < y := hx.trans hxy
  have l' : 0 < 1 - l := by linarith
  have h := strictConcaveOn_log_Ioi.2 (mem_Ioi.2 hx) (mem_Ioi.2 hy) hxy.ne l' h0 (by ring)
  simp only [smul_eq_mul] at h
  have hm : 0 < (1 - l) * x + l * y := by positivity
  rw [← log_lt_log_iff (by positivity) (by positivity), log_mul (by positivity) (by positivity), log_rpow (by positivity), log_rpow (by positivity)]
  simp only [one_div, log_inv, log_pow]
  push_cast; linarith

/-- `cubes` is strictly log-convex. -/
lemma cubes_between {x y l : ℝ} (hx : 0 < x) (hxy : x < y) (h0 : 0 < l) (h1 : l < 1) : cubes ((1 - l) * x + l * y) < cubes x ^ (1 - l) * cubes y ^ l := by
  have hy : 0 < y := hx.trans hxy
  have l' : 0 < 1 - l := by linarith
  have hc : Real.HolderConjugate (1 / (1 - l)) (1 / l) := by
    rw [Real.holderConjugate_iff]
    exact ⟨by rw [lt_div_iff₀ l']; linarith, by simp⟩
  have p1 : ∀ n : ℕ, ((1 / (x + n) ^ 3) ^ (1 - l)) ^ (1 / (1 - l)) = 1 / (x + n) ^ 3 := fun n => by rw [← rpow_mul (by positivity), mul_one_div_cancel l'.ne', rpow_one]
  have p2 : ∀ n : ℕ, ((1 / (y + n) ^ 3) ^ l) ^ (1 / l) = 1 / (y + n) ^ 3 := fun n => by rw [← rpow_mul (by positivity), mul_one_div_cancel h0.ne', rpow_one]
  have s1 : Summable fun n : ℕ => (1 / (x + n) ^ 3) ^ (1 - l) * (1 / (y + n) ^ 3) ^ l :=
    Real.summable_mul_of_Lp_Lq_of_nonneg hc (fun n => by positivity) (fun n => by positivity) ((cubes_summable hx).congr fun n => (p1 n).symm) ((cubes_summable hy).congr fun n => (p2 n).symm)
  have s2 := Real.inner_le_Lp_mul_Lq_tsum_of_nonneg hc (f := fun n : ℕ => (1 / (x + n) ^ 3) ^ (1 - l)) (g := fun n : ℕ => (1 / (y + n) ^ 3) ^ l) (fun n => by positivity) (fun n => by positivity)
    ((cubes_summable hx).congr fun n => (p1 n).symm) ((cubes_summable hy).congr fun n => (p2 n).symm)
  simp only [p1, p2, one_div_one_div] at s2
  refine lt_of_lt_of_le ?_ s2
  have hm : 0 < (1 - l) * x + l * y := by positivity
  have each : ∀ n : ℕ, 1 / ((1 - l) * x + l * y + n) ^ 3 < (1 / (x + n) ^ 3) ^ (1 - l) * (1 / (y + n) ^ 3) ^ l := fun n => by
    have := cube_between (x := x + n) (y := y + n) (by positivity) (by linarith) h0 h1
    rwa [show (1 - l) * (x + n) + l * (y + n) = (1 - l) * x + l * y + n by ring] at this
  exact (cubes_summable hm).tsum_lt_tsum (fun n => (each n).le) (each 0) s1

/-- The ratio of `cubes` at two places a given way apart rises strictly. -/
lemma cubes_ratio {x a b : ℝ} (hx : 0 < x) (ha : 0 < a) (hb : 0 < b) : cubes (x + a) * cubes (x + b) < cubes x * cubes (x + a + b) := by
  have hab : 0 < a + b := by positivity
  have k1 := cubes_between (x := x) (y := x + a + b) (l := a / (a + b)) hx (by linarith) (by positivity) (by rw [div_lt_one hab]; linarith)
  have k2 := cubes_between (x := x) (y := x + a + b) (l := b / (a + b)) hx (by linarith) (by positivity) (by rw [div_lt_one hab]; linarith)
  have e1 : (1 - a / (a + b)) * x + a / (a + b) * (x + a + b) = x + a := by field_simp; ring
  have e2 : (1 - b / (a + b)) * x + b / (a + b) * (x + a + b) = x + b := by field_simp; ring
  rw [e1] at k1; rw [e2] at k2
  have c0 := cubes_pos hx
  have c1 := cubes_pos (show 0 < x + a + b by positivity)
  refine (mul_lt_mul'' k1 k2 (cubes_pos (by positivity)).le (cubes_pos (by positivity)).le).trans_eq ?_
  rw [mul_mul_mul_comm, ← rpow_add c0, ← rpow_add c1]
  have e3 : 1 - a / (a + b) + (1 - b / (a + b)) = 1 := by field_simp; ring
  have e4 : a / (a + b) + b / (a + b) = 1 := by field_simp
  rw [e3, e4, rpow_one, rpow_one]

/-- One change of sign, at `t₀`, from below to above. -/
structure OneChange (K : ℝ → ℝ) (L t₀ : ℝ) : Prop where
  cont : ContinuousOn K (Icc 0 L)
  mem : t₀ ∈ Icc 0 L
  low : ∀ t ∈ Icc 0 L, t < t₀ → K t ≤ 0
  high : ∀ t ∈ Icc 0 L, t₀ < t → 0 ≤ K t
  some : ∃ t ∈ Icc 0 L, t ≠ t₀ ∧ K t ≠ 0

lemma cubes_shift {r L : ℝ} (hr : 0 < r) : ContinuousOn (fun t => cubes (r + t)) (Icc 0 L) :=
  (cubes_continuous hr).comp (by fun_prop) fun t ht => by have := ht.1; show r ≤ r + t; linarith

/-- With one change of sign, the integral over `cubes (r + t₀)` rises strictly with `r`. -/
theorem one_change {K : ℝ → ℝ} {L t₀ : ℝ} (h : OneChange K L t₀) {r r' : ℝ} (hr : 0 < r) (hrr : r < r') :
    (∫ t in (0:ℝ)..L, K t * cubes (r + t)) * cubes (r' + t₀) < (∫ t in (0:ℝ)..L, K t * cubes (r' + t)) * cubes (r + t₀) := by
  have hr' : 0 < r' := hr.trans hrr
  obtain ⟨t0, tL⟩ := h.mem
  obtain ⟨c, hc, hct, hKc⟩ := h.some
  have hL : 0 < L := by
    rcases (hc.1.trans hc.2).eq_or_lt with h0 | h0
    · exact absurd (le_antisymm (hc.2.trans (h0 ▸ t0)) (tL.trans (h0 ▸ hc.1))) hct
    · exact h0
  have i1 : IntervalIntegrable (fun t => K t * cubes (r + t)) volume 0 L := (h.cont.mul (cubes_shift hr)).intervalIntegrable_of_Icc hL.le
  have i2 : IntervalIntegrable (fun t => K t * cubes (r' + t)) volume 0 L := (h.cont.mul (cubes_shift hr')).intervalIntegrable_of_Icc hL.le
  rw [← sub_pos, ← intervalIntegral.integral_mul_const, ← intervalIntegral.integral_mul_const, ← intervalIntegral.integral_sub (i2.mul_const _) (i1.mul_const _)]
  -- the bracket has the sign of `t - t₀`
  have after : ∀ t, t₀ < t → cubes (r + t) * cubes (r' + t₀) < cubes (r' + t) * cubes (r + t₀) := fun t ht => by
    have := cubes_ratio (x := r + t₀) (a := t - t₀) (b := r' - r) (by positivity) (by linarith) (by linarith)
    rw [show r + t₀ + (t - t₀) = r + t by ring, show r + t₀ + (r' - r) = r' + t₀ by ring, show r + t + (r' - r) = r' + t by ring] at this
    linarith
  have before : ∀ t, 0 ≤ t → t < t₀ → cubes (r' + t) * cubes (r + t₀) < cubes (r + t) * cubes (r' + t₀) := fun t h0 ht => by
    have := cubes_ratio (x := r + t) (a := t₀ - t) (b := r' - r) (by positivity) (by linarith) (by linarith)
    rw [show r + t + (t₀ - t) = r + t₀ by ring, show r + t + (r' - r) = r' + t by ring, show r + t₀ + (r' - r) = r' + t₀ by ring] at this
    linarith
  have e : ∀ t, K t * cubes (r' + t) * cubes (r + t₀) - K t * cubes (r + t) * cubes (r' + t₀) = K t * (cubes (r' + t) * cubes (r + t₀) - cubes (r + t) * cubes (r' + t₀)) := fun t => by ring
  simp only [e]
  refine intervalIntegral.integral_pos hL (h.cont.mul (((cubes_shift hr').mul continuousOn_const).sub ((cubes_shift hr).mul continuousOn_const))) (fun t ht => ?_) ⟨c, hc, ?_⟩
  · have ht' : t ∈ Icc 0 L := ⟨ht.1.le, ht.2⟩
    rcases lt_trichotomy t t₀ with h1 | rfl | h1
    · exact mul_nonneg_of_nonpos_of_nonpos (h.low t ht' h1) (sub_nonpos.2 (before t ht'.1 h1).le)
    · rw [mul_comm (cubes (r' + t)), sub_self, mul_zero]
    · exact mul_nonneg (h.high t ht' h1) (sub_nonneg.2 (after t h1).le)
  · rcases lt_or_gt_of_ne hct with h1 | h1
    · exact mul_pos_of_neg_of_neg (lt_of_le_of_ne (h.low c hc h1) hKc) (sub_neg.2 (before c hc.1 h1))
    · exact mul_pos (lt_of_le_of_ne (h.high c hc h1) (Ne.symm hKc)) (sub_pos.2 (after c h1))

/-- The integral with `cubes` is the sum of those with `1 / (r + n + t) ^ 3`. -/
lemma sum_of_steps {K : ℝ → ℝ} {L r : ℝ} (hL : 0 ≤ L) (hK : ContinuousOn K (Icc 0 L)) (hr : 0 < r) :
    HasSum (fun n : ℕ => ∫ t in (0:ℝ)..L, K t / (r + n + t) ^ 3) (∫ t in (0:ℝ)..L, K t * cubes (r + t)) := by
  obtain ⟨B, hB⟩ := isCompact_Icc.exists_bound_of_continuousOn hK
  have hB0 : 0 ≤ B := (norm_nonneg _).trans (hB 0 ⟨le_rfl, hL⟩)
  have memI : ∀ {t}, t ∈ Ι (0:ℝ) L → t ∈ Icc 0 L := fun {t} ht => by rw [uIoc_of_le hL] at ht; exact ⟨ht.1.le, ht.2⟩
  refine intervalIntegral.hasSum_integral_of_dominated_convergence (fun n _ => B * (1 / (r + n) ^ 3)) (fun n => ?_) (fun n => ae_of_all _ fun t ht => ?_)
    (ae_of_all _ fun t _ => (cubes_summable hr).mul_left B) (by simp) (ae_of_all _ fun t ht => ?_)
  · have : ContinuousOn (fun t => K t / (r + n + t) ^ 3) (Icc 0 L) := hK.div (by fun_prop) fun t ht => by have := ht.1; positivity
    exact (this.mono fun t ht => memI ht).aestronglyMeasurable measurableSet_uIoc
  · have ht' := memI ht
    have h0 := ht'.1
    rw [norm_div, norm_of_nonneg (show 0 ≤ (r + n + t) ^ 3 by positivity), div_eq_mul_one_div]
    exact mul_le_mul (hB t ht') (one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 3)) (by positivity) hB0
  · have h0 := (memI ht).1
    have := (cubes_summable (show 0 < r + t by positivity)).hasSum.mul_left (K t)
    refine this.congr_fun fun n => ?_
    rw [div_eq_mul_one_div]; congr 3; ring

end Surpyval.CountsKernel
