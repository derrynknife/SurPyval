import SurpyvalProofs.MeasureOffsetMomentsCurves

/-!
# Limits of the moments of the time since a late entry

For Theorem 4 of `docs/proofs/moments_offset_windows.rst`. By dominated convergence the moments of `bend w t S` go to those of the function at the end, after a division by a number:

* `bend_cont`: at `(w₀, t₀)` with both above 0; `bend_to_power`: for `w → ∞` and `t → t₀ > 0`, divided by `w ^ t`; `bend_to_log`: for `t → 0` and `w → w₀`, divided by `t`; `bend_to_exp`: for `t → ∞`
  and `t w → ω`, if the moment of the limit is finite; `cube_to_infinity`: with `ω ≥ 1/3` the mean cube goes to infinity; `bend_small`: for `w → 0` the spread goes to 1.
* `logRun_cont`, `logRun_small`, `logRun_large`: the spread of `log (1 + w S)` is continuous, and goes to 1 for `w → 0` and to 0 for `w → ∞`.
* `exp_three`: the first three moments of `exp (w S) - 1`. `exp_spread`, `exp_skew`, `exp_cube_infinite`: its spread is `(1 - 2 w) ^ (-1/2)` and its skewness that of the page, and for `w ≥ 1/3` it
  has no finite mean cube.
* `W` and `K`: the spread and the skewness of `S ^ t`. `one_ratio`: `W` takes each value above 0 once. `K_cont`, `K_reaches`: `K` is continuous and takes all values from any of its values on.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.MeasureOffsetMomentsLimits

open MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## From the moments to the spread and the skewness -/

section General

variable {τ : Type*} {l : Filter τ} {R : τ → ℝ → ℝ} {R₀ : ℝ → ℝ}

lemma spread_tendsto (h1 : Tendsto (fun p => mom (R p) 1) l (𝓝 (mom R₀ 1))) (h2 : Tendsto (fun p => mom (R p) 2) l (𝓝 (mom R₀ 2))) (m0 : mom R₀ 1 ≠ 0) :
    Tendsto (fun p => spread (R p)) l (𝓝 (spread R₀)) := ((h2.sub (h1.pow 2)).sqrt).div h1 m0

lemma skew_tendsto (h1 : Tendsto (fun p => mom (R p) 1) l (𝓝 (mom R₀ 1))) (h2 : Tendsto (fun p => mom (R p) 2) l (𝓝 (mom R₀ 2)))
    (h3 : Tendsto (fun p => mom (R p) 3) l (𝓝 (mom R₀ 3))) (v0 : 0 < mom R₀ 2 - mom R₀ 1 ^ 2) : Tendsto (fun p => skewP (R p)) l (𝓝 (skewP R₀)) :=
  ((h3.sub ((h1.const_mul 3).mul h2)).add ((h1.pow 3).const_mul 2)).div (((h2.sub (h1.pow 2)).sqrt).pow 3) (pow_pos (sqrt_pos.mpr v0) 3).ne'

/-- With a mean cube that goes to infinity the skewness does. -/
lemma skew_infinite (h1 : Tendsto (fun p => mom (R p) 1) l (𝓝 (mom R₀ 1))) (h2 : Tendsto (fun p => mom (R p) 2) l (𝓝 (mom R₀ 2))) (h3 : Tendsto (fun p => mom (R p) 3) l atTop)
    (v0 : 0 < mom R₀ 2 - mom R₀ 1 ^ 2) : Tendsto (fun p => skewP (R p)) l atTop := by
  have n : Tendsto (fun p => mom (R p) 3 - 3 * mom (R p) 1 * mom (R p) 2 + 2 * mom (R p) 1 ^ 3) l atTop :=
    (h3.atTop_add ((h1.const_mul 3).mul h2).neg).atTop_add ((h1.pow 3).const_mul 2)
  have s0 := pow_pos (sqrt_pos.mpr v0) 3
  exact n.atTop_mul_pos (inv_pos.mpr s0) ((((h2.sub (h1.pow 2)).sqrt).pow 3).inv₀ s0.ne')

end General

/-- `exp (c s)` has the mean `1 / (1 - c)` for `c < 1`. -/
lemma exp_power_mean {c : ℝ} (hc : c < 1) : Integrable (fun s => exp (c * s)) expo ∧ ∫ s, exp (c * s) ∂expo = 1 / (1 - c) := by
  have e : ∀ s : ℝ, exp (c * s) * exp (-s) = exp ((c - 1) * s) := fun s => by rw [← exp_add]; congr 1; ring
  rw [exp_integrable, exp_integral]
  simp only [e]
  refine ⟨integrableOn_exp_mul_Ioi (by linarith) 0, ?_⟩
  rw [integral_exp_mul_Ioi (by linarith) 0, mul_zero, exp_zero, neg_div, ← div_neg, neg_sub]

/-! ## The functions at a place and far out -/

section Limits

variable {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {w t : τ → ℝ} {w₀ t₀ ω : ℝ}

lemma bend_meas (w t : ℝ) : AEStronglyMeasurable (bend w t) expo := (show Measurable (bend w t) by unfold bend; fun_prop).aestronglyMeasurable

/-- **The moments are continuous in `w` and `t`.** -/
theorem bend_cont (hw : Tendsto w l (𝓝 w₀)) (w0 : 0 < w₀) (ht : Tendsto t l (𝓝 t₀)) (t0 : 0 < t₀) (k : ℕ) :
    Tendsto (fun p => mom (bend (w p) (t p)) k) l (𝓝 (mom (bend w₀ t₀) k)) := by
  refine moment_limit (B := fun s => (1 + (w₀ + 1)) ^ (t₀ + 1) * (1 + s) ^ (t₀ + 1)) k (Eventually.of_forall fun p => bend_meas _ _) ?_ (growth_pow k) fun s hs => ?_
  · filter_upwards [hw.eventually (lt_mem_nhds w0), hw.eventually (gt_mem_nhds (lt_add_one w₀)), ht.eventually (lt_mem_nhds t0), ht.eventually (gt_mem_nhds (lt_add_one t₀))]
      with p a b c d s hs using bend_bound a c hs b.le d.le
  · exact (((hw.mul_const s).const_add 1).rpow ht (Or.inl (inner_pos w0.le hs).ne')).sub_const 1

/-- **For `w → ∞`** they go to those of the Weibull with its offset at the entry, divided by `w ^ t`. -/
theorem bend_to_power (hw : Tendsto w l atTop) (ht : Tendsto t l (𝓝 t₀)) (t0 : 0 < t₀) (k : ℕ) :
    Tendsto (fun p => mom (fun s => w p ^ (-t p) * bend (w p) (t p) s) k) l (𝓝 (mom (power t₀) k)) := by
  have e : ∀ {x y s : ℝ}, 0 < x → 0 < s → x ^ (-y) * bend x y s = (x⁻¹ + s) ^ y - x ^ (-y) := fun {x y s} hx hs => by
    rw [bend, show 1 + x * s = x * (x⁻¹ + s) by field_simp, mul_rpow hx.le (by positivity), mul_sub, ← mul_assoc, ← rpow_add hx]; simp
  refine moment_limit (B := fun s => 1 * (1 + s) ^ (t₀ + 1)) k (Eventually.of_forall fun p => (bend_meas _ _).const_mul _) ?_ (growth_pow k) fun s hs => ?_
  · filter_upwards [hw.eventually (eventually_ge_atTop 1), ht.eventually (lt_mem_nhds t0), ht.eventually (gt_mem_nhds (lt_add_one t₀))] with p a c d s hs
    have x0 : 0 < w p := by linarith
    have b0 := (bend_curve x0 c).pos hs
    have q0 := rpow_pos_of_pos x0 (-t p)
    rw [abs_of_pos (mul_pos q0 b0), e x0 hs, one_mul]
    have i1 : (w p)⁻¹ ≤ 1 := inv_le_one_of_one_le₀ a
    have i0 := inv_pos.mpr x0
    calc ((w p)⁻¹ + s) ^ t p - w p ^ (-t p) ≤ ((w p)⁻¹ + s) ^ t p := by linarith
      _ ≤ (1 + s) ^ t p := rpow_le_rpow (by positivity) (by linarith) c.le
      _ ≤ _ := rpow_le_rpow_of_exponent_le (by linarith) d.le
  · have a : Tendsto (fun p => (w p)⁻¹ + s) l (𝓝 s) := by simpa using (tendsto_inv_atTop_zero.comp hw).add_const s
    have b : Tendsto (fun p => w p ^ (-t p)) l (𝓝 0) := by
      have : Tendsto (fun p => exp (-(log (w p) * t p))) l (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_log_atTop.comp hw).atTop_mul_pos t0 ht)
      refine this.congr' ?_
      filter_upwards [hw.eventually (eventually_gt_atTop 0)] with p hp
      rw [rpow_def_of_pos hp]; congr 1; ring
    have := (a.rpow ht (Or.inl hs.ne')).sub b
    rw [sub_zero] at this
    refine this.congr' ?_
    filter_upwards [hw.eventually (eventually_gt_atTop 0)] with p hp using (e hp hs).symm

lemma exp_squeeze (u : ℝ) : u ≤ exp u - 1 ∧ exp u - 1 ≤ u * exp u := by
  refine ⟨by linarith [add_one_le_exp u], ?_⟩
  have := mul_le_mul_of_nonneg_right (add_one_le_exp (-u)) (exp_pos u).le
  rw [← exp_add, neg_add_cancel, exp_zero] at this
  linarith

lemma bend_exp {x y s : ℝ} (hx : 0 < x) (hs : 0 < s) : bend x y s = exp (y * log (1 + x * s)) - 1 := by rw [bend, rpow_def_of_pos (inner_pos hx.le hs), mul_comm]

/-- **For `t → 0`** they go to those of `log (1 + w₀ S)`, divided by `t`. -/
theorem bend_to_log (hw : Tendsto w l (𝓝 w₀)) (w0 : 0 < w₀) (ht : Tendsto t l (𝓝[>] 0)) (k : ℕ) :
    Tendsto (fun p => mom (fun s => (t p)⁻¹ * bend (w p) (t p) s) k) l (𝓝 (mom (logRun w₀) k)) := by
  have tp : ∀ᶠ p in l, 0 < t p := ht.eventually self_mem_nhdsWithin
  have t0 : Tendsto t l (𝓝 0) := ht.mono_right nhdsWithin_le_nhds
  refine moment_limit (B := fun s => (w₀ + 1) * (1 + s) ^ (1 : ℝ)) k (Eventually.of_forall fun p => (bend_meas _ _).const_mul _) ?_ (growth_pow k) fun s hs => ?_
  · filter_upwards [hw.eventually (lt_mem_nhds w0), hw.eventually (gt_mem_nhds (lt_add_one w₀)), tp, t0.eventually (gt_mem_nhds one_pos)] with p a b c d s hs
    have b0 := (bend_curve a c).pos hs
    rw [abs_of_pos (mul_pos (inv_pos.mpr c) b0), rpow_one, inv_mul_le_iff₀ c]
    have := rpow_one_add_le_one_add_mul_self (s := w p * s) (p := t p) (by nlinarith [mul_pos a hs]) c.le d.le
    have h2 : w p * s ≤ (w₀ + 1) * (1 + s) := by nlinarith
    have := mul_le_mul_of_nonneg_left h2 c.le
    rw [bend]; linarith
  · have L : Tendsto (fun p => log (1 + w p * s)) l (𝓝 (log (1 + w₀ * s))) := ((hw.mul_const s).const_add 1).log (inner_pos w0.le hs).ne'
    have U : Tendsto (fun p => log (1 + w p * s) * exp (t p * log (1 + w p * s))) l (𝓝 (log (1 + w₀ * s))) := by
      have := L.mul ((continuous_exp.tendsto _).comp (t0.mul L))
      simpa using this
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le' L U ?_ ?_
    · filter_upwards [tp, hw.eventually (lt_mem_nhds w0)] with p c a
      rw [bend_exp a hs, le_inv_mul_iff₀ c]; exact (exp_squeeze _).1
    · filter_upwards [tp, hw.eventually (lt_mem_nhds w0)] with p c a
      rw [bend_exp a hs, inv_mul_le_iff₀ c, ← mul_assoc]; exact (exp_squeeze _).2

lemma log_squeeze {x : ℝ} (hx : 0 < x) : x / (1 + x) ≤ log (1 + x) ∧ log (1 + x) ≤ x := by
  have h : (0 : ℝ) < 1 + x := by linarith
  refine ⟨?_, by linarith [log_le_sub_one_of_pos h]⟩
  have := one_sub_inv_le_log_of_pos h
  have e : 1 - (1 + x)⁻¹ = x / (1 + x) := by field_simp; ring
  rwa [e] at this

lemma bend_le_exp {x y s : ℝ} (hx : 0 < x) (hy : 0 < y) (hs : 0 < s) : bend x y s ≤ exp (y * x * s) - 1 := by
  rw [bend_exp hx hs]
  have := mul_le_mul_of_nonneg_left (log_squeeze (mul_pos hx hs)).2 hy.le
  linarith [exp_le_exp.mpr (show y * log (1 + x * s) ≤ y * x * s by linarith)]

/-- **For `t → ∞` with `t w → ω`** they go to those of `exp (ω S) - 1`, where these are finite. -/
theorem bend_to_exp (ht : Tendsto t l atTop) (w0 : ∀ᶠ p in l, 0 < w p) (hw : Tendsto (fun p => t p * w p) l (𝓝 ω)) {k : ℕ} (hk : k * ω < 1) :
    Tendsto (fun p => mom (bend (w p) (t p)) k) l (𝓝 (mom (expRun ω) k)) := by
  have tp : ∀ᶠ p in l, 0 < t p := ht.eventually (eventually_gt_atTop 0)
  obtain ⟨ω', h1, h2⟩ : ∃ ω', ω < ω' ∧ k * ω' < 1 := by
    rcases Nat.eq_zero_or_pos k with rfl | k0
    · exact ⟨ω + 1, by linarith, by simp⟩
    · have k0 : (0 : ℝ) < k := by exact_mod_cast k0
      have : ω < 1 / k := by rw [lt_div_iff₀' k0]; exact hk
      obtain ⟨x, x1, x2⟩ := exists_between this
      exact ⟨x, x1, by rwa [lt_div_iff₀' k0] at x2⟩
  have wz : Tendsto w l (𝓝 0) := by
    have := hw.mul (tendsto_inv_atTop_zero.comp ht)
    rw [mul_zero] at this
    refine this.congr' ?_
    filter_upwards [tp] with p hp
    simp only [Function.comp]; field_simp
  refine moment_limit (B := fun s => exp (ω' * s)) k (Eventually.of_forall fun p => bend_meas _ _) ?_ ?_ fun s hs => ?_
  · filter_upwards [tp, w0, hw.eventually (gt_mem_nhds h1)] with p a b c s hs
    rw [abs_of_pos ((bend_curve b a).pos hs)]
    have := bend_le_exp b a hs
    have := exp_le_exp.mpr (mul_le_mul_of_nonneg_right c.le hs.le)
    linarith
  · have e : ∀ s, exp (ω' * s) ^ k = exp (k * ω' * s) := fun s => by rw [← exp_natCast_mul]; congr 1; ring
    simp only [e]; exact (exp_power_mean h2).1
  · have U : Tendsto (fun p => t p * w p * s) l (𝓝 (ω * s)) := hw.mul_const s
    have D : Tendsto (fun p => t p * w p * s / (1 + w p * s)) l (𝓝 (ω * s)) := by
      have q := U.div ((wz.mul_const s).const_add 1) (by simp)
      rw [zero_mul, add_zero, div_one] at q; exact q
    have M : Tendsto (fun p => t p * log (1 + w p * s)) l (𝓝 (ω * s)) := by
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' D U ?_ ?_
      · filter_upwards [tp, w0] with p a b
        have := mul_le_mul_of_nonneg_left (log_squeeze (mul_pos b hs)).1 a.le
        rw [← mul_div_assoc, ← mul_assoc] at this; exact this
      · filter_upwards [tp, w0] with p a b
        have := mul_le_mul_of_nonneg_left (log_squeeze (mul_pos b hs)).2 a.le
        rw [← mul_assoc] at this; exact this
    refine (((continuous_exp.tendsto _).comp M).sub_const 1).congr' ?_
    filter_upwards [w0] with p b using (bend_exp b hs).symm

/-- **For `w → 0`** and a `t` that is held the spread goes to 1. -/
theorem bend_small {t : ℝ} (t0 : 0 < t) : Tendsto (fun w => spread (bend w t)) (𝓝[>] 0) (𝓝 (spread (power 1))) := by
  have wp : ∀ᶠ w : ℝ in 𝓝[>] 0, 0 < w := self_mem_nhdsWithin
  have w1 : ∀ᶠ w : ℝ in 𝓝[>] 0, w < 1 / (8 * t) := by filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 / (8 * t) by positivity)] with w hw using hw.2
  have id : Tendsto (fun w : ℝ => w) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have lo : ∀ {w s : ℝ}, 0 < w → 0 < s → t * (s / (1 + w * s)) ≤ w⁻¹ * bend w t s := fun {w s} hw hs => by
    rw [bend_exp hw hs, le_inv_mul_iff₀ hw]
    have := mul_le_mul_of_nonneg_left (log_squeeze (mul_pos hw hs)).1 t0.le
    have := (exp_squeeze (t * log (1 + w * s))).1
    rw [show w * (t * (s / (1 + w * s))) = t * (w * s / (1 + w * s)) by ring]; linarith
  have hi : ∀ {w s : ℝ}, 0 < w → 0 < s → w⁻¹ * bend w t s ≤ t * s * exp (t * w * s) := fun {w s} hw hs => by
    rw [inv_mul_le_iff₀ hw]
    have := bend_le_exp hw t0 hs
    have := (exp_squeeze (t * w * s)).2
    linarith
  have M : ∀ k : ℕ, k ≤ 2 → Tendsto (fun w => mom (fun s => w⁻¹ * bend w t s) k) (𝓝[>] 0) (𝓝 (mom (fun s => t * power 1 s) k)) := fun k hk => by
    refine moment_limit (B := fun s => 8 * t * exp (s / 4)) k (Eventually.of_forall fun p => (bend_meas _ _).const_mul _) ?_ ?_ fun s hs => ?_
    · filter_upwards [wp, w1] with w a b s hs
      rw [abs_of_pos (mul_pos (inv_pos.mpr a) ((bend_curve a t0).pos hs))]
      refine (hi a hs).trans ?_
      have c : t * w * s ≤ s / 8 := by
        rw [lt_div_iff₀ (by positivity)] at b
        nlinarith
      have d : s ≤ 8 * exp (s / 8) := by linarith [add_one_le_exp (s / 8)]
      calc t * s * exp (t * w * s) ≤ t * (8 * exp (s / 8)) * exp (s / 8) :=
            mul_le_mul (mul_le_mul_of_nonneg_left d t0.le) (exp_le_exp.mpr c) (exp_pos _).le (by positivity)
        _ = 8 * t * (exp (s / 8) * exp (s / 8)) := by ring
        _ = _ := by rw [← exp_add]; congr 2; ring
    · have e : ∀ s : ℝ, (8 * t * exp (s / 4)) ^ k = (8 * t) ^ k * exp (k / 4 * s) := fun s => by rw [mul_pow, ← exp_natCast_mul]; congr 2; ring
      simp only [e]
      refine ((exp_power_mean ?_).1).const_mul _
      have : (k : ℝ) ≤ 2 := by exact_mod_cast hk
      linarith
    · have A : Tendsto (fun w => t * (s / (1 + w * s))) (𝓝[>] 0) (𝓝 (t * power 1 s)) := by
        have := ((tendsto_const_nhds (x := s)).div ((id.mul_const s).const_add 1) (by simp)).const_mul t
        simpa [power] using this
      have B : Tendsto (fun w => t * s * exp (t * w * s)) (𝓝[>] 0) (𝓝 (t * power 1 s)) := by
        have := ((continuous_exp.tendsto _).comp ((id.const_mul t).mul_const s)).const_mul (t * s)
        simpa [power] using this
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' A B ?_ ?_
      · filter_upwards [wp] with w a using lo a hs
      · filter_upwards [wp] with w a using hi a hs
  have c := (power_curve one_pos).times t0
  have i : Integrable (fun s => (t * power 1 s) ^ 2) expo := by simp only [mul_pow]; exact (power_pow one_pos 2).const_mul _
  have := spread_tendsto (M 1 (by norm_num)) (M 2 le_rfl) (c.mean_pos i).ne'
  rw [spread_times _ t0] at this
  refine this.congr' ?_
  filter_upwards [wp] with w a using spread_times _ (inv_pos.mpr a)

end Limits

/-! ## `log (1 + w S)` -/

lemma logRun_meas (w : ℝ) : AEStronglyMeasurable (logRun w) expo := (show Measurable (logRun w) by unfold logRun; fun_prop).aestronglyMeasurable

theorem logRun_cont {w₀ : ℝ} (w0 : 0 < w₀) : ContinuousAt (fun w => spread (logRun w)) w₀ := by
  have M : ∀ k : ℕ, Tendsto (fun w => mom (logRun w) k) (𝓝 w₀) (𝓝 (mom (logRun w₀) k)) := fun k => by
    refine moment_limit (B := fun s => (w₀ + 1) * s) k (Eventually.of_forall fun p => logRun_meas _) ?_ (by simp only [mul_pow]; exact (expo_pow k).const_mul _) fun s hs => ?_
    · filter_upwards [lt_mem_nhds w0, gt_mem_nhds (lt_add_one w₀)] with w a b s hs
      obtain ⟨c, d⟩ := logRun_bound a hs
      rw [abs_of_pos c]; nlinarith
    · exact ((tendsto_id.mul_const s).const_add 1).log (inner_pos w0.le hs).ne'
  exact spread_tendsto (M 1) (M 2) ((logRun_curve w0).mean_pos (logRun_pow w0 2)).ne'

theorem logRun_small : Tendsto (fun w => spread (logRun w)) (𝓝[>] 0) (𝓝 (spread (power 1))) := by
  have wp : ∀ᶠ w : ℝ in 𝓝[>] 0, 0 < w := self_mem_nhdsWithin
  have id : Tendsto (fun w : ℝ => w) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have M : ∀ k : ℕ, Tendsto (fun w => mom (fun s => w⁻¹ * logRun w s) k) (𝓝[>] 0) (𝓝 (mom (power 1) k)) := fun k => by
    refine moment_limit (B := fun s => s) k (Eventually.of_forall fun p => (logRun_meas _).const_mul _) ?_ (expo_pow k) fun s hs => ?_
    · filter_upwards [wp] with w a s hs
      obtain ⟨c, d⟩ := logRun_bound a hs
      rw [abs_of_pos (mul_pos (inv_pos.mpr a) c), inv_mul_le_iff₀ a]; exact d
    · have A : Tendsto (fun w => s / (1 + w * s)) (𝓝[>] 0) (𝓝 (power 1 s)) := by
        have q := (tendsto_const_nhds (x := s)).div ((id.mul_const s).const_add 1) (by simp)
        rw [zero_mul, add_zero, div_one] at q; rw [power, rpow_one]; exact q
      have B : Tendsto (fun _ : ℝ => s) (𝓝[>] 0) (𝓝 (power 1 s)) := by simp [power]
      refine tendsto_of_tendsto_of_tendsto_of_le_of_le' A B ?_ ?_
      · filter_upwards [wp] with w a
        rw [le_inv_mul_iff₀ a, ← mul_div_assoc]; exact (log_squeeze (mul_pos a hs)).1
      · filter_upwards [wp] with w a
        rw [inv_mul_le_iff₀ a]; exact (logRun_bound a hs).2
  have := spread_tendsto (M 1) (M 2) ((power_curve one_pos).mean_pos (power_pow one_pos 2)).ne'
  refine this.congr' ?_
  filter_upwards [wp] with w a using spread_times _ (inv_pos.mpr a)

theorem logRun_large : Tendsto (fun w => spread (logRun w)) atTop (𝓝 0) := by
  have L : Tendsto (fun w : ℝ => log (1 + w)) atTop atTop := tendsto_log_atTop.comp (tendsto_atTop_add_const_left _ 1 tendsto_id)
  have half : ∀ {w : ℝ}, 1 ≤ w → 1 / 2 ≤ log (1 + w) := fun {w} hw => by
    have := (log_squeeze (x := w) (by linarith)).1
    have : (1 : ℝ) / 2 ≤ w / (1 + w) := by rw [div_le_div_iff₀ (by norm_num) (by linarith)]; linarith
    linarith
  have M : ∀ k : ℕ, Tendsto (fun w => mom (fun s => (log (1 + w))⁻¹ * logRun w s) k) atTop (𝓝 (mom (fun _ => 1) k)) := fun k => by
    refine moment_limit (B := fun s => 2 * (1 + s) ^ (1 : ℝ)) k (Eventually.of_forall fun p => (logRun_meas _).const_mul _) ?_ (growth_pow k) fun s hs => ?_
    · filter_upwards [eventually_ge_atTop 1] with w a s hs
      have w0 : 0 < w := by linarith
      have h := half a
      have l0 : 0 < log (1 + w) := by linarith
      rw [abs_of_pos (mul_pos (inv_pos.mpr l0) (logRun_bound w0 hs).1), rpow_one, inv_mul_le_iff₀ l0]
      have b1 : logRun w s ≤ log ((1 + w) * (1 + s)) := log_le_log (inner_pos w0.le hs) (by nlinarith)
      rw [log_mul (by positivity) (by positivity)] at b1
      have b2 := (log_squeeze hs).2
      nlinarith
    · have A : Tendsto (fun w : ℝ => w⁻¹ + s) atTop (𝓝 s) := by simpa using tendsto_inv_atTop_zero.add_const s
      have B : Tendsto (fun w : ℝ => w⁻¹ + 1) atTop (𝓝 1) := by simpa using tendsto_inv_atTop_zero.add_const (1 : ℝ)
      have N := ((A.log hs.ne').sub (B.log one_ne_zero)).mul (tendsto_inv_atTop_zero.comp L)
      have := N.const_add 1
      rw [mul_zero, add_zero] at this
      refine this.congr' ?_
      filter_upwards [eventually_ge_atTop 1] with w a
      have w0 : 0 < w := by linarith
      have l0 : log (1 + w) ≠ 0 := by linarith [half a]
      have e1 : logRun w s = log w + log (w⁻¹ + s) := by rw [← log_mul w0.ne' (by positivity), logRun]; congr 1; field_simp
      have e2 : log (1 + w) = log w + log (w⁻¹ + 1) := by rw [← log_mul w0.ne' (by positivity)]; congr 1; field_simp
      simp only [Function.comp]
      rw [e1, show log (w⁻¹ + s) - log (w⁻¹ + 1) = log w + log (w⁻¹ + s) - log (1 + w) by rw [e2]; ring]
      field_simp
      ring
  have o : ∀ k : ℕ, mom (fun _ => 1) k = 1 := fun k => by simp [mom]
  have := spread_tendsto (M 1) (M 2) (by rw [o]; exact one_ne_zero)
  rw [show spread (fun _ => 1) = 0 by rw [spread, o, o]; simp] at this
  refine this.congr' ?_
  filter_upwards [eventually_ge_atTop 1] with w a
  exact spread_times _ (inv_pos.mpr (by linarith [half a]))

/-! ## `exp (w S) - 1` -/

/-- Its first three moments. -/
theorem exp_three (w : ℝ) : (w < 1 → mom (expRun w) 1 = 1 / (1 - w) - 1) ∧ (2 * w < 1 → w < 1 → mom (expRun w) 2 = 1 / (1 - 2 * w) - 2 / (1 - w) + 1) ∧
    (3 * w < 1 → 2 * w < 1 → w < 1 → mom (expRun w) 3 = 1 / (1 - 3 * w) - 3 / (1 - 2 * w) + 3 / (1 - w) - 1) := by
  have c0 : ∀ y : ℝ, ∫ _, y ∂expo = y := fun y => by rw [integral_const]; simp
  refine ⟨fun h1 => ?_, fun h2 h1 => ?_, fun h3 h2 h1 => ?_⟩
  · obtain ⟨i1, e1⟩ := exp_power_mean h1
    simp only [mom, expRun, pow_one]
    rw [integral_sub i1 (integrable_const _), e1, c0]
  · obtain ⟨i1, e1⟩ := exp_power_mean h1
    obtain ⟨i2, e2⟩ := exp_power_mean h2
    have e : ∀ s : ℝ, expRun w s ^ 2 = 1 + -2 * exp (w * s) + 1 * exp (2 * w * s) + 0 * exp (w * s) := fun s => by
      rw [expRun, show 2 * w * s = w * s + w * s by ring, exp_add]; ring
    rw [mom, integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 i1, e1, e2]; ring
  · obtain ⟨i1, e1⟩ := exp_power_mean h1
    obtain ⟨i2, e2⟩ := exp_power_mean h2
    obtain ⟨i3, e3⟩ := exp_power_mean h3
    have e : ∀ s : ℝ, expRun w s ^ 3 = -1 + 3 * exp (w * s) + -3 * exp (2 * w * s) + 1 * exp (3 * w * s) := fun s => by
      rw [expRun, show 2 * w * s = w * s + w * s by ring, show 3 * w * s = w * s + w * s + w * s by ring, exp_add, exp_add, exp_add]; ring
    rw [mom, integral_congr_ae (Eventually.of_forall e), four_terms i1 i2 i3, e1, e2, e3]; ring

/-- The variance, and the spread: `(1 - 2 w) ^ (-1/2)`. -/
theorem exp_spread {w : ℝ} (h0 : 0 < w) (h : w < 1 / 2) : 0 < mom (expRun w) 1 ∧ mom (expRun w) 2 - mom (expRun w) 1 ^ 2 = w ^ 2 / ((1 - 2 * w) * (1 - w) ^ 2) ∧
    spread (expRun w) = 1 / √(1 - 2 * w) := by
  have a : 0 < 1 - w := by linarith
  have b : 0 < 1 - 2 * w := by linarith
  have e1 : mom (expRun w) 1 = w / (1 - w) := by rw [(exp_three w).1 (by linarith)]; field_simp; ring
  have e2 : mom (expRun w) 2 - mom (expRun w) 1 ^ 2 = w ^ 2 / ((1 - 2 * w) * (1 - w) ^ 2) := by
    rw [e1, (exp_three w).2.1 (by linarith) (by linarith)]; field_simp; ring
  refine ⟨by rw [e1]; positivity, e2, ?_⟩
  rw [spread, e2, e1, sqrt_div' _ (by positivity), sqrt_sq h0.le, sqrt_mul b.le, sqrt_sq a.le]
  have := (sqrt_pos.mpr b).ne'
  field_simp

/-- The skewness of a Lomax law with the shape `λ = 1 / w > 3`. -/
theorem exp_skew {w : ℝ} (h0 : 0 < w) (h : w < 1 / 3) : skewP (expRun w) = 2 * (1 + 1 / w) / (1 / w - 3) * √((1 / w - 2) / (1 / w)) := by
  have a : 0 < 1 - w := by linarith
  have b : 0 < 1 - 2 * w := by linarith
  have c : 0 < 1 - 3 * w := by linarith
  have e1 : mom (expRun w) 1 = w / (1 - w) := by rw [(exp_three w).1 (by linarith)]; field_simp; ring
  have s0 := sqrt_pos.mpr b
  have s2 := sq_sqrt b.le
  have a' := a.ne'
  have b' := b.ne'
  have c' := c.ne'
  have n : mom (expRun w) 3 - 3 * mom (expRun w) 1 * mom (expRun w) 2 + 2 * mom (expRun w) 1 ^ 3 = 2 * w ^ 3 * (1 + w) / ((1 - w) ^ 3 * (1 - 2 * w) * (1 - 3 * w)) := by
    rw [(exp_three w).2.2 (by linarith) (by linarith) (by linarith), e1, (exp_three w).2.1 (by linarith) (by linarith)]
    have q : 1 / (1 - 2 * w) * (1 - 2 * w) = 1 := one_div_mul_cancel b'
    rw [show 3 / (1 - 2 * w) = 3 * (1 / (1 - 2 * w)) by ring, show 2 * w ^ 3 * (1 + w) / ((1 - w) ^ 3 * (1 - 2 * w) * (1 - 3 * w)) =
      1 / (1 - 2 * w) * (2 * w ^ 3 * (1 + w) / ((1 - w) ^ 3 * (1 - 3 * w))) by field_simp]
    generalize 1 / (1 - 2 * w) = i at q ⊢
    field_simp
    linear_combination (w ^ 3 - 3 * w ^ 2 + 9 * w - 3) * q
  rw [skewP, skewBy, n, (exp_spread h0 (by linarith)).2.1, sqrt_div' _ (by positivity), sqrt_sq h0.le, sqrt_mul b.le, sqrt_sq a.le,
    show (1 / w - 2) / (1 / w) = 1 - 2 * w by field_simp, show 2 * (1 + 1 / w) / (1 / w - 3) = 2 * (1 + w) / (1 - 3 * w) by
      have : 1 / w - 3 ≠ 0 := by rw [show 1 / w - 3 = (1 - 3 * w) / w by field_simp]; positivity
      field_simp
      ring]
  set x := √(1 - 2 * w)
  rw [← s2]
  field_simp

lemma expRun_mono {w w' s : ℝ} (h0 : 0 < w) (h : w ≤ w') (hs : 0 < s) : 0 < expRun w s ∧ expRun w s ≤ expRun w' s := by
  refine ⟨(expRun_curve h0).pos hs, ?_⟩
  have := exp_le_exp.mpr (mul_le_mul_of_nonneg_right h hs.le)
  unfold expRun; linarith

/-- Near `w = 1/3` the mean cube is as large as one likes. -/
lemma cube_large (M : ℝ) : ∃ w, 0 < w ∧ w < 1 / 3 ∧ M < mom (expRun w) 3 ∧ Integrable (fun s => expRun w s ^ 3) expo := by
  have q : 0 < |M| + 8 := by positivity
  refine ⟨1 / 3 * (1 - 1 / (|M| + 8)), ?_, ?_, ?_, ?_⟩
  · have : 1 / (|M| + 8) < 1 := by rw [div_lt_one q]; linarith [abs_nonneg M]
    linarith
  · have : 0 < 1 / (|M| + 8) := by positivity
    linarith
  · set w := 1 / 3 * (1 - 1 / (|M| + 8)) with hw
    have u0 : 0 < 1 / (|M| + 8) := by positivity
    have u1 : 1 / (|M| + 8) < 1 := by rw [div_lt_one q]; linarith [abs_nonneg M]
    have e : 1 - 3 * w = 1 / (|M| + 8) := by rw [hw]; ring
    have w3 : w < 1 / 3 := by linarith
    have w0 : 0 < w := by linarith
    rw [(exp_three w).2.2 (by linarith) (by linarith) (by linarith), e, one_div_one_div]
    have a : 3 / (1 - 2 * w) ≤ 9 := by rw [div_le_iff₀ (by linarith)]; linarith
    have b : 3 ≤ 3 / (1 - w) := by rw [le_div_iff₀ (by linarith)]; linarith
    linarith [le_abs_self M]
  · have u0 : 0 < 1 / (|M| + 8) := by positivity
    have e : ∀ w s : ℝ, expRun w s ^ 3 = -1 + 3 * exp (w * s) + -3 * exp (2 * w * s) + 1 * exp (3 * w * s) := fun w s => by
      rw [expRun, show 2 * w * s = w * s + w * s by ring, show 3 * w * s = w * s + w * s + w * s by ring, exp_add, exp_add, exp_add]; ring
    simp only [e]
    exact (((integrable_const _).add ((exp_power_mean (by linarith)).1.const_mul _)).add ((exp_power_mean (by linarith)).1.const_mul _)).add ((exp_power_mean (by linarith)).1.const_mul _)

/-- For `w ≥ 1/3` it has no finite mean cube. -/
theorem exp_cube_infinite {w : ℝ} (h : 1 / 3 ≤ w) : ¬Integrable (fun s => expRun w s ^ 3) expo := fun i => by
  obtain ⟨w', h0, h1, h2, i'⟩ := cube_large (mom (expRun w) 3)
  refine absurd h2 (not_lt.mpr (integral_mono_ae i' i ?_))
  filter_upwards [expo_after] with s hs
  obtain ⟨a, b⟩ := expRun_mono h0 (h1.le.trans h) hs
  exact pow_le_pow_left₀ a.le b 3

/-- **For `t → ∞` with `t w → ω ≥ 1/3`** the mean cube goes to infinity. -/
theorem cube_to_infinity {τ : Type*} {l : Filter τ} [l.IsCountablyGenerated] {w t : τ → ℝ} {ω : ℝ} (ht : Tendsto t l atTop) (w0 : ∀ᶠ p in l, 0 < w p)
    (hw : Tendsto (fun p => t p * w p) l (𝓝 ω)) (h : 1 / 3 ≤ ω) : Tendsto (fun p => mom (bend (w p) (t p)) 3) l atTop := by
  refine tendsto_atTop.mpr fun M => ?_
  obtain ⟨w', h0, h1, h2, -⟩ := cube_large M
  have tp : ∀ᶠ p in l, 0 < t p := ht.eventually (eventually_gt_atTop 0)
  have c : Tendsto (fun p => t p * (w' / t p)) l (𝓝 w') := by
    refine tendsto_const_nhds.congr' ?_
    filter_upwards [tp] with p hp; field_simp
  have L := bend_to_exp (k := 3) ht (w := fun p => w' / t p) (by filter_upwards [tp] with p hp; positivity) c (by push_cast; linarith)
  filter_upwards [L.eventually (lt_mem_nhds h2), tp, w0, hw.eventually (lt_mem_nhds (h1.trans_le h))] with p a b d e
  refine a.le.trans (integral_mono_ae (bend_pow (by positivity) b 3) (bend_pow d b 3) ?_)
  filter_upwards [expo_after] with s hs
  have q : 0 < w' / t p := by positivity
  refine pow_le_pow_left₀ ((bend_curve q b).pos hs).le ?_ 3
  have : w' / t p ≤ w p := by rw [div_le_iff₀ b]; linarith
  exact sub_le_sub_right (rpow_le_rpow (inner_pos q.le hs).le (by nlinarith) b.le) 1

/-! ## The Weibull with its offset at the entry -/

/-- `W` of the page: the standard deviation of `S ^ t` over its mean. -/
noncomputable def W (t : ℝ) : ℝ := spread (power t)

/-- `K` of the page: the skewness of `S ^ t`. -/
noncomputable def K (t : ℝ) : ℝ := skewP (power t)

lemma power_gamma {t : ℝ} (ht : 0 < t) (k : ℕ) : mom (power t) k = Gamma (1 + k * t) := by
  rw [mom, exp_integral, Gamma_eq_integral (by positivity)]
  refine setIntegral_congr_fun measurableSet_Ioi fun s hs => ?_
  simp only [power]
  rw [← rpow_natCast, ← rpow_mul (le_of_lt hs), mul_comm]
  congr 2; ring

lemma W_by_ratio {t : ℝ} (ht : 0 < t) : W t = √(exp (MeasureMoments.logRatio t) - 1) := by
  have g1 : 0 < Gamma (1 + t) := Gamma_pos_of_pos (by linarith)
  have g2 : 0 < Gamma (1 + 2 * t) := Gamma_pos_of_pos (by linarith)
  have e : exp (MeasureMoments.logRatio t) = Gamma (1 + 2 * t) / Gamma (1 + t) ^ 2 := by
    rw [MeasureMoments.logRatio, exp_sub, exp_log g2, show 2 * log (Gamma (1 + t)) = log (Gamma (1 + t) ^ 2) by rw [log_pow]; push_cast; ring, exp_log (by positivity)]
  rw [W, spread, power_gamma ht, power_gamma ht, e]
  push_cast
  rw [one_mul, show Gamma (1 + 2 * t) / Gamma (1 + t) ^ 2 - 1 = (Gamma (1 + 2 * t) - Gamma (1 + t) ^ 2) / Gamma (1 + t) ^ 2 by field_simp, sqrt_div' _ (by positivity), sqrt_sq g1.le]

/-- **`W` takes each value above 0 just once.** -/
theorem one_ratio {r : ℝ} (hr : 0 < r) : ∃! t, 0 < t ∧ W t = r := by
  obtain ⟨t, ⟨t0, e⟩, -⟩ := MeasureMoments.one_shape (c := log (1 + r ^ 2)) (log_pos (by nlinarith))
  refine ⟨t, ⟨t0, ?_⟩, fun t' ⟨h0, h'⟩ => ?_⟩
  · rw [W_by_ratio t0, e, exp_log (by positivity), add_sub_cancel_left, sqrt_sq hr.le]
  · have w : W t = r := by rw [W_by_ratio t0, e, exp_log (by positivity), add_sub_cancel_left, sqrt_sq hr.le]
    rcases lt_trichotomy t' t with q | q | q
    · exact absurd (spread_power_rises h0 q) (by change ¬W t' < W t; rw [h', w]; exact lt_irrefl r)
    · exact q
    · exact absurd (spread_power_rises t0 q) (by change ¬W t < W t'; rw [h', w]; exact lt_irrefl r)

lemma W_above {t : ℝ} (ht : 0 < t) : 0 < W t := div_pos (sqrt_pos.mpr (rising_var (power_curve ht).rising (power_pow ht 2))) ((power_curve ht).mean_pos (power_pow ht 2))

lemma W_one : W 1 = 1 := by
  rw [W, spread, power_gamma one_pos, power_gamma one_pos]
  have a : Gamma (1 + ((1 : ℕ) : ℝ) * 1) = 1 := by norm_num
  have b : Gamma (1 + ((2 : ℕ) : ℝ) * 1) = 2 := by
    rw [show (1 : ℝ) + ((2 : ℕ) : ℝ) * 1 = ((2 : ℕ) : ℝ) + 1 by push_cast; ring, Gamma_nat_eq_factorial]; norm_num
  rw [a, b]; norm_num

lemma K_one : K 1 = 2 := by
  have a : Gamma (1 + ((1 : ℕ) : ℝ) * 1) = 1 := by norm_num
  have b : Gamma (1 + ((2 : ℕ) : ℝ) * 1) = 2 := by
    rw [show (1 : ℝ) + ((2 : ℕ) : ℝ) * 1 = ((2 : ℕ) : ℝ) + 1 by push_cast; ring, Gamma_nat_eq_factorial]; norm_num
  have c : Gamma (1 + ((3 : ℕ) : ℝ) * 1) = 6 := by
    rw [show (1 : ℝ) + ((3 : ℕ) : ℝ) * 1 = ((3 : ℕ) : ℝ) + 1 by push_cast; ring, Gamma_nat_eq_factorial]; norm_num [Nat.factorial]
  rw [K, skewP, skewBy, power_gamma one_pos, power_gamma one_pos, power_gamma one_pos, a, b, c]; norm_num

lemma K_mono : StrictMonoOn K (Ioi 0) := fun _ h1 _ _ h => skew_power_lt h1 h

lemma W_mono : StrictMonoOn W (Ioi 0) := fun _ h1 _ _ h => spread_power_rises h1 h

theorem K_cont : ContinuousOn K (Ioi 0) := fun t₀ h0 => by
  have h0 : 0 < t₀ := h0
  have M : ∀ k : ℕ, Tendsto (fun t => mom (power t) k) (𝓝 t₀) (𝓝 (mom (power t₀) k)) := fun k => by
    refine moment_limit (B := fun s => 1 * (1 + s) ^ (t₀ + 1)) k (Eventually.of_forall fun t => (show Measurable (power t) by unfold power; fun_prop).aestronglyMeasurable) ?_ (growth_pow k)
      fun s hs => ?_
    · filter_upwards [lt_mem_nhds h0, gt_mem_nhds (lt_add_one t₀)] with t a b s hs using power_bound a hs b.le
    · exact tendsto_const_nhds.rpow tendsto_id (Or.inl hs.ne')
  exact ContinuousAt.continuousWithinAt (skew_tendsto (M 1) (M 2) (M 3) (rising_var (power_curve h0).rising (power_pow h0 2)))

/-- The mean square squared is no more than the mean times the mean cube. -/
lemma three_means {t : ℝ} (ht : 0 < t) : mom (power t) 2 ^ 2 ≤ mom (power t) 1 * mom (power t) 3 := by
  have c := power_curve ht
  have m1 := c.mean_pos (power_pow ht 2)
  set z := mom (power t) 2 / mom (power t) 1 with hz
  have i : Integrable (fun s => 0 + z ^ 2 * power t s ^ 1 + -(2 * z) * power t s ^ 2 + 1 * power t s ^ 3) expo :=
    (((integrable_const _).add ((power_pow ht 1).const_mul _)).add ((power_pow ht 2).const_mul _)).add ((power_pow ht 3).const_mul _)
  have n : 0 ≤ ∫ s, (0 + z ^ 2 * power t s ^ 1 + -(2 * z) * power t s ^ 2 + 1 * power t s ^ 3) ∂expo := by
    refine integral_nonneg_of_ae ?_
    filter_upwards [expo_after] with s hs
    rw [Pi.zero_apply, show 0 + z ^ 2 * power t s ^ 1 + -(2 * z) * power t s ^ 2 + 1 * power t s ^ 3 = power t s * (power t s - z) ^ 2 by ring]
    exact mul_nonneg (c.pos hs).le (sq_nonneg _)
  rw [four_terms (power_pow ht 1) (power_pow ht 2) (power_pow ht 3)] at n
  change 0 ≤ 0 + z ^ 2 * mom (power t) 1 + -(2 * z) * mom (power t) 2 + 1 * mom (power t) 3 at n
  have e : z * mom (power t) 1 = mom (power t) 2 := by rw [hz]; field_simp
  have := mul_nonneg m1.le n
  nlinarith [congrArg (fun x => x ^ 2) e, congrArg (fun x => x * mom (power t) 2) e]

/-- The skewness is at least the spread less one over it. -/
lemma K_ge {t : ℝ} (ht : 0 < t) : W t - 1 / W t ≤ K t := by
  have c := power_curve ht
  have m1 := c.mean_pos (power_pow ht 2)
  have v := rising_var c.rising (power_pow ht 2)
  have q := three_means ht
  rw [W, K, skewP, skewBy, spread]
  set M := mom (power t) 1
  set A := mom (power t) 2
  set B := mom (power t) 3
  set σ := √(A - M ^ 2) with hσ
  have s0 : 0 < σ := sqrt_pos.mpr v
  have e : A = σ ^ 2 + M ^ 2 := by rw [hσ, sq_sqrt v.le]; ring
  rw [one_div_div, le_div_iff₀ (by positivity), show (σ / M - M / σ) * σ ^ 3 = (σ ^ 4 - M ^ 2 * σ ^ 2) / M by field_simp, div_le_iff₀ m1]
  rw [e] at q ⊢
  nlinarith

/-- **`K` takes all values from any of its values on.** -/
theorem K_reaches {t g : ℝ} (ht : 0 < t) (hg : K t ≤ g) : ∃ t', t ≤ t' ∧ K t' = g := by
  obtain ⟨u, ⟨u0, eu⟩, -⟩ := one_ratio (r := max (W t) (|g| + 1)) (lt_max_of_lt_left (W_above ht))
  have tu : t ≤ u := by
    by_contra q
    have := W_mono u0 ht (not_le.mp q)
    rw [eu] at this; exact absurd (le_max_left _ _) (not_le.mpr this)
  have big : g ≤ K u := by
    refine le_trans ?_ (K_ge u0)
    have a : |g| + 1 ≤ W u := eu ▸ le_max_right _ _
    have b : 1 / W u ≤ 1 := by rw [div_le_one (W_above u0)]; linarith [abs_nonneg g]
    linarith [le_abs_self g]
  obtain ⟨t', h1, h2⟩ := intermediate_value_Icc tu (K_cont.mono fun x hx => lt_of_lt_of_le ht hx.1) ⟨hg, big⟩
  exact ⟨t', h1.1, h2⟩

end Surpyval.MeasureOffsetMomentsLimits

#print axioms Surpyval.MeasureOffsetMomentsLimits.bend_cont
#print axioms Surpyval.MeasureOffsetMomentsLimits.bend_to_power
#print axioms Surpyval.MeasureOffsetMomentsLimits.bend_to_log
#print axioms Surpyval.MeasureOffsetMomentsLimits.bend_to_exp
#print axioms Surpyval.MeasureOffsetMomentsLimits.cube_to_infinity
#print axioms Surpyval.MeasureOffsetMomentsLimits.logRun_large
#print axioms Surpyval.MeasureOffsetMomentsLimits.exp_skew
#print axioms Surpyval.MeasureOffsetMomentsLimits.K_reaches
