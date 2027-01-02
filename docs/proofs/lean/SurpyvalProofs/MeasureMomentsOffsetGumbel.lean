import SurpyvalProofs.MeasureMomentsOffset
import Mathlib.NumberTheory.LSeries.HurwitzZetaValues
import Mathlib.Analysis.Real.Pi.Bounds

/-!
# The number `g_0`: the skewness of a Gumbel of smallest values

Theorem 5 of `docs/proofs/other_measures.rst`: the skewness of the log of a unit Exponential is `-12 √6 ζ(3) / π ^ 3`, which is -1.1395 to four places (`logSkew_number`, `logSkew_near`).

It is the limit of the skewness of the Weibulls as the shape rises without limit (`gumbel_end`), and that is worked out from `log Γ (1 + t)` near 0. By Euler's product
`log Γ (1 + c t) - c log Γ (1 + t)` is the sum over `k ≥ 1` of `c log (1 + t / k) - log (1 + c t / k)`, so it is `(c ^ 2 - c) / 2 ζ(2) t ^ 2 + (c - c ^ 3) / 3 ζ(3) t ^ 3` but for a number times `t ^ 4`
(`join_near`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory Asymptotics

namespace Surpyval.MeasureMomentsOffset

open MeasureOffsetMomentsPlace MeasureOffsetMomentsSkew MeasureOffsetMomentsCurves MeasureOffsetMomentsLimits MeasureOffsetMomentsRange

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The sums -/

/-- The sum of `1 / k ^ j` over `k = 1, 2, ...`. -/
noncomputable def zetaSum (j : ℕ) : ℝ := ∑' m : ℕ, 1 / ((m : ℝ) + 1) ^ j

lemma zetaSum_has {j : ℕ} (h : 1 < j) : HasSum (fun m : ℕ => 1 / ((m : ℝ) + 1) ^ j) (zetaSum j) := by
  have := (summable_nat_add_iff 1).mpr (Real.summable_one_div_nat_pow.mpr h)
  refine Summable.hasSum (this.congr fun m => ?_)
  push_cast; rfl

lemma zetaSum_two : zetaSum 2 = π ^ 2 / 6 := by
  have h := hasSum_zeta_two
  rw [← hasSum_nat_add_iff' 1] at h
  simp only [Finset.range_one, Finset.sum_singleton, Nat.cast_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, div_zero, sub_zero, Nat.cast_add, Nat.cast_one] at h
  exact (zetaSum_has one_lt_two).unique h

/-- It is Riemann's zeta at 3. -/
lemma zetaSum_three : zetaSum 3 = (riemannZeta 3).re := by
  have e := zeta_nat_eq_tsum_of_gt_one (show 1 < 3 by norm_num)
  have h := (Real.summable_one_div_nat_pow.mpr (show 1 < 3 by norm_num)).hasSum
  have k := h
  rw [← hasSum_nat_add_iff' 1] at k
  simp only [Finset.range_one, Finset.sum_singleton, Nat.cast_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, div_zero, sub_zero, Nat.cast_add, Nat.cast_one] at k
  rw [(zetaSum_has (by norm_num)).unique k]
  have c : ((∑' n : ℕ, 1 / (n : ℝ) ^ 3 : ℝ) : ℂ) = riemannZeta 3 := by
    rw [show (3 : ℂ) = ((3 : ℕ) : ℂ) by norm_num, e, Complex.ofReal_tsum]; push_cast; rfl
  rw [← c, Complex.ofReal_re]

/-! ## `log Γ` near 1 -/

lemma near_log {z : ℝ} (h : |z| ≤ 1 / 2) : |log (1 + z) - (z - z ^ 2 / 2 + z ^ 3 / 3)| ≤ 2 * z ^ 4 := by
  have k := abs_log_sub_add_sum_range_le (x := -z) (by rw [abs_neg]; linarith) 3
  have e : (∑ i ∈ Finset.range 3, (-z) ^ (i + 1) / ((i : ℝ) + 1)) + log (1 - -z) = log (1 + z) - (z - z ^ 2 / 2 + z ^ 3 / 3) := by
    simp only [Finset.sum_range_succ, Finset.sum_range_zero, sub_neg_eq_add]; push_cast; ring
  rw [e, abs_neg] at k
  refine k.trans ?_
  have a : |z| ^ (3 + 1) = z ^ 4 := by rw [show 3 + 1 = 4 by norm_num]; exact (show Even 4 by decide).pow_abs z
  rw [a, div_le_iff₀ (by linarith)]
  nlinarith [show 0 ≤ z ^ 4 by positivity]

/-- `log Γ (1 + c t) - c log Γ (1 + t)`. -/
noncomputable def join (c t : ℝ) : ℝ := log (Gamma (1 + c * t)) - c * log (Gamma (1 + t))

/-- **By Euler's product**: near 0 it is a square and a cube, but for a number times `t ^ 4`. -/
theorem join_near {c t : ℝ} (ht : |t| ≤ 1 / 2) (hc : |c * t| ≤ 1 / 2) :
    |join c t - ((c ^ 2 - c) / 2 * zetaSum 2 * t ^ 2 + (c - c ^ 3) / 3 * zetaSum 3 * t ^ 3)| ≤ 2 * (|c| + c ^ 4) * zetaSum 4 * t ^ 4 := by
  have a1 : 0 < 1 + t := by linarith [(abs_le.mp ht).1]
  have a2 : 0 < 1 + c * t := by linarith [(abs_le.mp hc).1]
  have L : Tendsto (fun n : ℕ => ∑ m ∈ Finset.range (n + 1), (c * log (1 + t / ((m : ℝ) + 1)) - log (1 + c * t / ((m : ℝ) + 1)))) atTop (𝓝 (join c t)) := by
    have l := ((BohrMollerup.tendsto_log_gamma a2).sub ((BohrMollerup.tendsto_log_gamma a1).const_mul c)).add ((BohrMollerup.tendsto_log_gamma one_pos).const_mul (c - 1))
    rw [Gamma_one, log_one, mul_zero, add_zero] at l
    refine l.congr fun n => ?_
    have s : ∀ m : ℕ, c * log (1 + t / ((m : ℝ) + 1)) - log (1 + c * t / ((m : ℝ) + 1)) = c * log (1 + t + m) - log (1 + c * t + m) - (c - 1) * log (1 + m) := fun m => by
      have m0 : (0 : ℝ) < 1 + m := by positivity
      have m1 : (0 : ℝ) ≤ m := Nat.cast_nonneg m
      rw [show 1 + t / ((m : ℝ) + 1) = (1 + t + m) / (1 + m) by field_simp; ring, show 1 + c * t / ((m : ℝ) + 1) = (1 + c * t + m) / (1 + m) by field_simp; ring,
        log_div (by linarith) m0.ne', log_div (by linarith) m0.ne']; ring
    simp only [s, BohrMollerup.logGammaSeq, Finset.sum_sub_distrib, ← Finset.mul_sum]
    ring
  have S : ∀ j : ℕ, 1 < j → Tendsto (fun n : ℕ => ∑ m ∈ Finset.range (n + 1), 1 / ((m : ℝ) + 1) ^ j) atTop (𝓝 (zetaSum j)) := fun j hj =>
    (zetaSum_has hj).tendsto_sum_nat.comp (tendsto_add_atTop_nat 1)
  have l1 := (L.sub (((S 2 (by norm_num)).const_mul ((c ^ 2 - c) / 2 * t ^ 2)).add ((S 3 (by norm_num)).const_mul ((c - c ^ 3) / 3 * t ^ 3)))).abs
  have l2 := (S 4 (by norm_num)).const_mul (2 * (|c| + c ^ 4) * t ^ 4)
  have g := le_of_tendsto_of_tendsto l1 l2 (Eventually.of_forall fun n => ?_)
  · rw [show (c ^ 2 - c) / 2 * zetaSum 2 * t ^ 2 + (c - c ^ 3) / 3 * zetaSum 3 * t ^ 3 = (c ^ 2 - c) / 2 * t ^ 2 * zetaSum 2 + (c - c ^ 3) / 3 * t ^ 3 * zetaSum 3 by ring,
      show 2 * (|c| + c ^ 4) * zetaSum 4 * t ^ 4 = 2 * (|c| + c ^ 4) * t ^ 4 * zetaSum 4 by ring]
    exact g
  · simp only
    rw [Finset.mul_sum, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib, ← Finset.sum_sub_distrib]
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun m _ => ?_)
    have m0 : (1 : ℝ) ≤ (m : ℝ) + 1 := by linarith [Nat.cast_nonneg (α := ℝ) m]
    have small : ∀ y : ℝ, |y| ≤ 1 / 2 → |y / ((m : ℝ) + 1)| ≤ 1 / 2 := fun y hy => by
      rw [abs_div, abs_of_pos (by linarith : (0 : ℝ) < (m : ℝ) + 1), div_le_iff₀ (by linarith)]; linarith
    have b1 := near_log (small t ht)
    have b2 := near_log (small (c * t) hc)
    have e : c * log (1 + t / ((m : ℝ) + 1)) - log (1 + c * t / ((m : ℝ) + 1)) - ((c ^ 2 - c) / 2 * t ^ 2 * (1 / ((m : ℝ) + 1) ^ 2) + (c - c ^ 3) / 3 * t ^ 3 * (1 / ((m : ℝ) + 1) ^ 3)) =
        c * (log (1 + t / ((m : ℝ) + 1)) - (t / ((m : ℝ) + 1) - (t / ((m : ℝ) + 1)) ^ 2 / 2 + (t / ((m : ℝ) + 1)) ^ 3 / 3)) -
          (log (1 + c * t / ((m : ℝ) + 1)) - (c * t / ((m : ℝ) + 1) - (c * t / ((m : ℝ) + 1)) ^ 2 / 2 + (c * t / ((m : ℝ) + 1)) ^ 3 / 3)) := by
      field_simp; ring
    rw [e]
    refine (abs_sub _ _).trans ?_
    rw [abs_mul]
    refine (add_le_add (mul_le_mul_of_nonneg_left b1 (abs_nonneg c)) b2).trans (le_of_eq ?_)
    field_simp

/-! ## The skewness near 0 -/

lemma exp_of_near {f : ℝ → ℝ} {a b : ℝ} (h : (fun t => f t - (a * t ^ 2 + b * t ^ 3)) =O[𝓝[>] 0] fun t => t ^ 4) :
    (fun t => exp (f t) - 1 - (a * t ^ 2 + b * t ^ 3)) =O[𝓝[>] 0] fun t => t ^ 4 := by
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have pw : ∀ i : ℕ, (fun t : ℝ => t ^ (2 + i)) =O[𝓝[>] 0] fun t : ℝ => t ^ 2 := fun i => by
    have := (isBigO_refl (fun t : ℝ => t ^ 2) (𝓝[>] 0)).mul ((t0.pow i).isBigO_one ℝ)
    simpa [pow_add] using this
  have f2 : f =O[𝓝[>] 0] fun t => t ^ 2 := by
    have := (h.trans (pw 2)).add (((pw 0).const_mul_left a).add ((pw 1).const_mul_left b))
    simpa using this
  have f0 : Tendsto f (𝓝[>] 0) (𝓝 0) := f2.trans_tendsto (by simpa using t0.pow 2)
  have E := (Real.exp_sub_sum_range_isBigO_pow 2).comp_tendsto f0
  have E' : (fun t => exp (f t) - 1 - f t) =O[𝓝[>] 0] fun t => t ^ 4 := by
    have := E.trans (f2.pow 2)
    refine (this.congr (fun t => ?_) fun t => by ring)
    simp [Finset.sum_range_succ]; ring
  exact (E'.add h).congr_left fun t => by ring

lemma rest_gone {F : ℝ → ℝ} {k : ℕ} (hk : k < 4) (h : F =O[𝓝[>] 0] fun t => t ^ 4) : Tendsto (fun t => F t / t ^ k) (𝓝[>] 0) (𝓝 0) := by
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have a : (fun t => F t / t ^ k) =O[𝓝[>] 0] fun t : ℝ => t ^ (4 - k) := by
    have := h.mul (isBigO_refl (fun t : ℝ => (t ^ k)⁻¹) (𝓝[>] 0))
    refine this.congr' (Eventually.of_forall fun t => by simp [div_eq_mul_inv]) ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht : 0 < t := ht
    rw [← div_eq_mul_inv, div_eq_iff (by positivity), ← pow_add]; congr 1; omega
  refine a.trans_tendsto ?_
  have := t0.pow (4 - k)
  rwa [zero_pow (by omega)] at this

/-- The skewness by the logs of the moments, if near 0 these are squares and cubes but for a number times `t ^ 4`. -/
theorem skew_near {M₁ M₂ M₃ : ℝ → ℝ} {a b d : ℝ} (ha : 0 < a) (h1 : ∀ᶠ t in 𝓝[>] 0, 0 < M₁ t ∧ 0 < M₂ t ∧ 0 < M₃ t)
    (h2 : (fun t => log (M₂ t) - 2 * log (M₁ t) - (a * t ^ 2 + b * t ^ 3)) =O[𝓝[>] 0] fun t => t ^ 4)
    (h3 : (fun t => log (M₃ t) - 3 * log (M₁ t) - (3 * a * t ^ 2 + d * t ^ 3)) =O[𝓝[>] 0] fun t => t ^ 4) :
    Tendsto (fun t => skewBy (M₁ t) (M₂ t) (M₃ t)) (𝓝[>] 0) (𝓝 ((d - 3 * b) / √a ^ 3)) := by
  have t0 : Tendsto (fun t : ℝ => t) (𝓝[>] 0) (𝓝 0) := nhdsWithin_le_nhds
  have E2 := exp_of_near h2
  have E3 := exp_of_near h3
  have V : Tendsto (fun t => (exp (log (M₂ t) - 2 * log (M₁ t)) - 1) / t ^ 2) (𝓝[>] 0) (𝓝 a) := by
    have := ((rest_gone (k := 2) (by norm_num) E2).add (t0.const_mul b)).add_const a
    rw [mul_zero, add_zero, zero_add] at this
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht : t ≠ 0 := ne_of_gt ht
    field_simp; ring
  have C : Tendsto (fun t => (exp (log (M₃ t) - 3 * log (M₁ t)) - 3 * exp (log (M₂ t) - 2 * log (M₁ t)) + 2) / t ^ 3) (𝓝[>] 0) (𝓝 (d - 3 * b)) := by
    have := (rest_gone (k := 3) (by norm_num) (E3.sub (E2.const_mul_left 3))).add_const (d - 3 * b)
    rw [zero_add] at this
    refine this.congr' ?_
    filter_upwards [self_mem_nhdsWithin] with t ht
    have ht : t ≠ 0 := ne_of_gt ht
    field_simp; ring
  refine (C.div (V.sqrt.pow 3) (pow_pos (sqrt_pos.mpr ha) 3).ne').congr' ?_
  filter_upwards [self_mem_nhdsWithin, h1] with t ht ⟨p1, p2, p3⟩
  have ht : 0 < t := ht
  have e2 : exp (log (M₂ t) - 2 * log (M₁ t)) = M₂ t / M₁ t ^ 2 := by
    rw [exp_sub, exp_log p2, show 2 * log (M₁ t) = log (M₁ t ^ 2) by rw [log_pow]; push_cast; ring, exp_log (by positivity)]
  have e3 : exp (log (M₃ t) - 3 * log (M₁ t)) = M₃ t / M₁ t ^ 3 := by
    rw [exp_sub, exp_log p3, show 3 * log (M₁ t) = log (M₁ t ^ 3) by rw [log_pow]; push_cast; ring, exp_log (by positivity)]
  change (exp _ - 3 * exp _ + 2) / t ^ 3 / √((exp _ - 1) / t ^ 2) ^ 3 = _
  rw [e2, e3]
  have q : √((M₂ t / M₁ t ^ 2 - 1) / t ^ 2) = √(M₂ t - M₁ t ^ 2) / (M₁ t * t) := by
    rw [show (M₂ t / M₁ t ^ 2 - 1) / t ^ 2 = (M₂ t - M₁ t ^ 2) / (M₁ t * t) ^ 2 by field_simp, sqrt_div' _ (by positivity), sqrt_sq (by positivity)]
  rw [q, skewBy, div_pow, mul_pow]
  rw [show (M₃ t / M₁ t ^ 3 - 3 * (M₂ t / M₁ t ^ 2) + 2) / t ^ 3 = (M₃ t - 3 * M₁ t * M₂ t + 2 * M₁ t ^ 3) / (M₁ t ^ 3 * t ^ 3) by field_simp]
  exact div_div_div_cancel_right₀ (by positivity) _ _

lemma join_big (c : ℝ) : (fun t => join c t - ((c ^ 2 - c) / 2 * zetaSum 2 * t ^ 2 + (c - c ^ 3) / 3 * zetaSum 3 * t ^ 3)) =O[𝓝 0] fun t => t ^ 4 := by
  have n1 : ∀ᶠ t : ℝ in 𝓝 0, |t| ≤ 1 / 2 := by
    have : Tendsto (fun t : ℝ => |t|) (𝓝 0) (𝓝 0) := by simpa using (continuous_abs.tendsto (0 : ℝ))
    exact this.eventually (ge_mem_nhds (by norm_num))
  have n2 : ∀ᶠ t : ℝ in 𝓝 0, |c * t| ≤ 1 / 2 := by
    have : Tendsto (fun t : ℝ => |c * t|) (𝓝 0) (𝓝 0) := by simpa using ((continuous_const.mul continuous_id).abs.tendsto (0 : ℝ) : Tendsto (fun t : ℝ => |c * t|) _ _)
    exact this.eventually (ge_mem_nhds (by norm_num))
  refine IsBigO.of_bound (2 * (|c| + c ^ 4) * zetaSum 4) ?_
  filter_upwards [n1, n2] with t h1 h2
  rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_of_nonneg (show (0 : ℝ) ≤ t ^ 4 by positivity)]
  exact join_near h1 h2

/-- **`g_0 = -2 ζ(3) / ζ(2) ^ (3 / 2)`.** -/
theorem logSkew_by_sums : logSkew = -2 * zetaSum 3 / √(zetaSum 2) ^ 3 := by
  have z2 : 0 < zetaSum 2 := by rw [zetaSum_two]; positivity
  have tp : ∀ᶠ t : ℝ in 𝓝[>] 0, 0 < t := self_mem_nhdsWithin
  have L := skew_near (M₁ := fun t => mom (power t) 1) (M₂ := fun t => mom (power t) 2) (M₃ := fun t => mom (power t) 3) (a := zetaSum 2) (b := -2 * zetaSum 3) (d := -8 * zetaSum 3) z2 ?_ ?_ ?_
  · rw [logSkew_eq]
    refine (tendsto_nhds_unique gumbel_end.1 L).trans ?_
    congr 1; ring
  · filter_upwards [tp] with t ht
    rw [power_gamma ht, power_gamma ht, power_gamma ht]
    exact ⟨Gamma_pos_of_pos (by positivity), Gamma_pos_of_pos (by positivity), Gamma_pos_of_pos (by positivity)⟩
  · refine ((join_big 2).mono nhdsWithin_le_nhds).congr' ?_ EventuallyEq.rfl
    filter_upwards [tp] with t ht
    rw [power_gamma ht, power_gamma ht, join]; push_cast; rw [one_mul]; ring
  · refine ((join_big 3).mono nhdsWithin_le_nhds).congr' ?_ EventuallyEq.rfl
    filter_upwards [tp] with t ht
    rw [power_gamma ht, power_gamma ht, join]; push_cast; rw [one_mul]; ring

/-- **`g_0 = -12 √6 ζ(3) / π ^ 3`**, as on the page. -/
theorem logSkew_number : logSkew = -12 * √6 * (riemannZeta 3).re / π ^ 3 := by
  have p := pi_pos
  have r : √6 ^ 2 = (6 : ℝ) := sq_sqrt (by norm_num)
  have r0 : 0 < √(6 : ℝ) := by positivity
  rw [logSkew_by_sums, zetaSum_two, zetaSum_three, sqrt_div' _ (by norm_num), sqrt_sq p.le, div_pow, div_div_eq_mul_div, show √(6 : ℝ) ^ 3 = 6 * √6 by rw [pow_succ, r]]
  congr 1; ring

/-! ## Its size -/

/-- `ζ(3)` between its first terms and a number on each side. -/
lemma zeta_three_between (N : ℕ) (hN : 0 < N) : (∑ m ∈ Finset.range N, 1 / ((m : ℝ) + 1) ^ 3) + 1 / (2 * (N : ℝ) ^ 2 + 2 * N + 1) ≤ zetaSum 3 ∧
    zetaSum 3 ≤ (∑ m ∈ Finset.range N, 1 / ((m : ℝ) + 1) ^ 3) + 1 / (2 * (N : ℝ) * (N + 1)) := by
  have S := (zetaSum_has (show 1 < 3 by norm_num)).tendsto_sum_nat
  have big : Tendsto (fun n : ℕ => (n : ℝ)) atTop atTop := tendsto_natCast_atTop_atTop
  have up : ∀ n : ℕ, (∑ m ∈ Finset.range N, 1 / ((m : ℝ) + 1) ^ 3) + 1 / (2 * (N : ℝ) ^ 2 + 2 * N + 1) ≤
      (∑ m ∈ Finset.range (N + n), 1 / ((m : ℝ) + 1) ^ 3) + 1 / (2 * ((N + n : ℕ) : ℝ) ^ 2 + 2 * ((N + n : ℕ) : ℝ) + 1) := fun n => by
    induction n with
    | zero => exact le_rfl
    | succ n ih =>
      refine ih.trans ?_
      rw [← add_assoc, Finset.sum_range_succ]
      generalize N + n = M
      have m0 : (0 : ℝ) ≤ M := Nat.cast_nonneg M
      have : 1 / (2 * (M : ℝ) ^ 2 + 2 * M + 1) - 1 / (2 * ((M + 1 : ℕ) : ℝ) ^ 2 + 2 * ((M + 1 : ℕ) : ℝ) + 1) ≤ 1 / ((M : ℝ) + 1) ^ 3 := by
        push_cast
        rw [div_sub_div _ _ (by positivity) (by positivity), div_le_div_iff₀ (by positivity) (by positivity)]
        nlinarith [mul_nonneg m0 m0, mul_nonneg (mul_nonneg m0 m0) m0]
      linarith
  have down : ∀ n : ℕ, (∑ m ∈ Finset.range (N + n), 1 / ((m : ℝ) + 1) ^ 3) + 1 / (2 * ((N + n : ℕ) : ℝ) * (((N + n : ℕ) : ℝ) + 1)) ≤
      (∑ m ∈ Finset.range N, 1 / ((m : ℝ) + 1) ^ 3) + 1 / (2 * (N : ℝ) * (N + 1)) := fun n => by
    induction n with
    | zero => exact le_rfl
    | succ n ih =>
      refine le_trans ?_ ih
      rw [← add_assoc, Finset.sum_range_succ]
      have h1 : 0 < N + n := by omega
      generalize N + n = M at h1
      have m0 : (0 : ℝ) < M := Nat.cast_pos.mpr h1
      have : 1 / ((M : ℝ) + 1) ^ 3 ≤ 1 / (2 * (M : ℝ) * (M + 1)) - 1 / (2 * ((M + 1 : ℕ) : ℝ) * (((M + 1 : ℕ) : ℝ) + 1)) := by
        push_cast
        rw [show 1 / (2 * (M : ℝ) * (M + 1)) - 1 / (2 * ((M : ℝ) + 1) * ((M : ℝ) + 1 + 1)) = 1 / ((M : ℝ) * (M + 1) * (M + 2)) by field_simp; ring]
        exact one_div_le_one_div_of_le (by positivity) (by nlinarith)
      linarith
  have S' : Tendsto (fun n => ∑ m ∈ Finset.range (N + n), 1 / ((m : ℝ) + 1) ^ 3) atTop (𝓝 (zetaSum 3)) := by
    simpa [Function.comp_def, add_comm] using S.comp (tendsto_add_atTop_nat N)
  have far : Tendsto (fun n : ℕ => ((N + n : ℕ) : ℝ)) atTop atTop := by
    simpa [Function.comp_def, add_comm] using big.comp (tendsto_add_atTop_nat N)
  have z1 : Tendsto (fun n : ℕ => 1 / (2 * ((N + n : ℕ) : ℝ) ^ 2 + 2 * ((N + n : ℕ) : ℝ) + 1)) atTop (𝓝 0) := by
    refine squeeze_zero' (Eventually.of_forall fun n => by positivity) (Eventually.of_forall fun n => ?_) (tendsto_inv_atTop_zero.comp (tendsto_atTop_add_const_right _ 1 far))
    rw [Function.comp, ← one_div]
    have : (0 : ℝ) ≤ ((N + n : ℕ) : ℝ) := Nat.cast_nonneg _
    exact one_div_le_one_div_of_le (by positivity) (by nlinarith)
  have l1 := S'.add z1
  rw [add_zero] at l1
  refine ⟨ge_of_tendsto l1 (Eventually.of_forall up), le_of_tendsto S' (Eventually.of_forall fun n => le_trans ?_ (down n))⟩
  exact le_add_of_nonneg_right (by positivity)

/-- **`g_0` is -1.1395 to four places.** -/
theorem logSkew_near : |logSkew + 1.1395| < 0.00005 := by
  obtain ⟨a, b⟩ := zeta_three_between 20 (by norm_num)
  norm_num [Finset.sum_range_succ] at a b
  have p0 := pi_pos
  have p1 : (3.141592 : ℝ) ^ 3 < π ^ 3 := pow_lt_pow_left₀ pi_gt_d6 (by norm_num) (by norm_num)
  have p2 : π ^ 3 < (3.141593 : ℝ) ^ 3 := pow_lt_pow_left₀ pi_lt_d6 p0.le (by norm_num)
  have r1 : (2.4494897 : ℝ) < √6 := lt_sqrt_of_sq_lt (by norm_num)
  have r2 : √6 < (2.4494898 : ℝ) := by rw [sqrt_lt' (by norm_num)]; norm_num
  have e : logSkew = -(12 * √6 * zetaSum 3 / π ^ 3) := by rw [logSkew_number, zetaSum_three]; ring
  have z0 : 0 < zetaSum 3 := by linarith
  rw [e, abs_lt]
  constructor
  · have : 12 * √6 * zetaSum 3 / π ^ 3 < 1.13955 := by
      rw [div_lt_iff₀ (by positivity)]
      have : 12 * √6 * zetaSum 3 ≤ 12 * 2.4494898 * 1.2020585 := by
        have := mul_le_mul r2.le (show zetaSum 3 ≤ 1.2020585 by linarith) z0.le (by norm_num)
        linarith
      norm_num at p1 this ⊢; linarith
    linarith
  · have : 1.13945 < 12 * √6 * zetaSum 3 / π ^ 3 := by
      rw [lt_div_iff₀ (by positivity)]
      have : 12 * 2.4494897 * 1.2020550 ≤ 12 * √6 * zetaSum 3 := by
        have := mul_le_mul r1.le (show 1.2020550 ≤ zetaSum 3 by linarith) (by norm_num) (sqrt_nonneg 6)
        linarith
      norm_num at p2 this ⊢; linarith
    linarith

end Surpyval.MeasureMomentsOffset

#print axioms Surpyval.MeasureMomentsOffset.logSkew_number
#print axioms Surpyval.MeasureMomentsOffset.logSkew_near
