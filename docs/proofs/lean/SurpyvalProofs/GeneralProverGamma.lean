import SurpyvalProofs.GeneralProverFunctions
import SurpyvalProofs.DirectMomentsCurve

/-!
# The log of the gamma function

Lemma 3 of `docs/proofs/general_prover.rst` for `log Γ` above 0. `psi` is its slope (`DirectMomentsCurve.lean`), `tri` its second derivative, the sum of `1 / (x + k) ^ 2`.

* `gamma_moves`: the slope rises, the second derivative falls and is above 0.
* `gamma_steps`: how the code comes to an argument of at least 12.
* `stirling_between`: from there on Stirling's series. The function, its slope and its second derivative are each between the sum of the first 7 terms and that of the first 8, which is what the code takes. Shown without the integral of Binet: what is left out of the second derivative at `y` less that at `y + 1` is a quotient of two polynomials whose coefficients have one sign, and it is 0 far out; and what is left out of the other two is monotone, as its slope has one sign, and is 0 far out.
* `logGamma_known`: the ranges of the derivatives hold what the prover's rules ask of a function.
-/

open Set Filter Topology Real

namespace Surpyval.GeneralProver

open Surpyval.DirectMomentsCurve (psi hasDerivAt_logGamma)

/-! ## The second derivative -/

/-- `log Γ` -/
noncomputable def logGam (x : ℝ) : ℝ := log (Gamma x)

/-- The sum of `1 / (x + k) ^ 2` -/
noncomputable def tri (x : ℝ) : ℝ := ∑' k : ℕ, 1 / (x + k) ^ 2

lemma tri_sum {x : ℝ} (hx : 0 < x) : Summable fun k : ℕ => 1 / (x + k) ^ 2 := by
  have h : Summable fun k : ℕ => (1 / x ^ 2 + 1) * (1 / ((k : ℝ) + 1) ^ 2) * 4 := by
    have := (summable_nat_add_iff 1).mpr (Real.summable_one_div_nat_pow.mpr (one_lt_two))
    exact ((this.congr fun k => by push_cast; rfl).mul_left _).mul_right _
  refine h.of_nonneg_of_le (fun k => by positivity) fun k => ?_
  have k0 : (0 : ℝ) ≤ k := k.cast_nonneg
  rcases Nat.eq_zero_or_pos k with rfl | hk
  · simp; nlinarith [inv_pos.mpr (pow_pos hx 2)]
  · have k1 : (1 : ℝ) ≤ k := by exact_mod_cast hk
    have a : 1 / (x + k) ^ 2 ≤ 1 / ((k : ℝ) + 1) ^ 2 * 4 := by
      rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by positivity)]
      nlinarith
    have b : 0 ≤ 1 / x ^ 2 * (1 / ((k : ℝ) + 1) ^ 2) * 4 := by positivity
    linarith

lemma tri_step {x : ℝ} (hx : 0 < x) : tri x = 1 / x ^ 2 + tri (x + 1) := by
  rw [tri, (tri_sum hx).tsum_eq_zero_add, tri]
  congr 1
  · simp
  · exact tsum_congr fun k => by push_cast; ring_nf

lemma tri_pos {x : ℝ} (hx : 0 < x) : 0 < tri x := (tri_sum hx).tsum_pos (fun k => by positivity) 0 (by positivity)

lemma tri_anti : AntitoneOn tri (Ioi 0) := fun a ha b hb hab => (tri_sum hb).tsum_le_tsum (fun k => by
  have a0 : 0 < a := ha
  exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 2)) (tri_sum ha)

lemma tri_shift {x : ℝ} (hx : 0 < x) (n : ℕ) : tri (x + n) = tri x - ∑ k ∈ Finset.range n, 1 / (x + k) ^ 2 := by
  induction n with
  | zero => simp
  | succ n ih =>
    have := tri_step (show 0 < x + n by positivity)
    rw [Finset.sum_range_succ, ← sub_sub, ← ih, this]; push_cast; rw [← add_assoc]; ring

lemma tri_far {x : ℝ} (hx : 0 < x) : Tendsto (fun n : ℕ => tri (x + n)) atTop (𝓝 0) := by
  have := (tri_sum hx).hasSum.tendsto_sum_nat.const_sub (tri x)
  rw [← tri, sub_self] at this
  exact this.congr fun n => (tri_shift hx n).symm

/-! ## The slope -/

lemma logGam_step {x : ℝ} (hx : 0 < x) : logGam (x + 1) = logGam x + log x := by
  rw [logGam, Gamma_add_one hx.ne', log_mul hx.ne' (Gamma_pos_of_pos hx).ne', logGam, add_comm]

lemma psi_step {x : ℝ} (hx : 0 < x) : psi (x + 1) = psi x + 1 / x := by
  have a := (hasDerivAt_logGamma (show 0 < x + 1 by linarith)).comp x ((hasDerivAt_id x).add_const 1)
  have b := (hasDerivAt_logGamma hx).add (hasDerivAt_log hx.ne')
  have c : (fun x => log (Gamma x)) ∘ (fun x => id x + 1) =ᶠ[𝓝 x] fun x => log (Gamma x) + log x := by
    filter_upwards [lt_mem_nhds hx] with y hy using logGam_step hy
  have := (a.congr_of_eventuallyEq c.symm).unique b
  simpa using this

lemma psi_mono : MonotoneOn psi (Ioi 0) := fun a ha b hb hab => by
  have h := convexOn_log_Gamma.monotoneOn_derivWithin (fun x hx => (hasDerivAt_logGamma hx).differentiableAt.differentiableWithinAt) ha hb hab
  have e : ∀ x ∈ Ioi (0:ℝ), derivWithin (log ∘ Gamma) (Ioi 0) x = psi x := fun x hx => ((hasDerivAt_logGamma hx).hasDerivWithinAt).derivWithin (isOpen_Ioi.uniqueDiffWithinAt hx)
  rwa [e a ha, e b hb] at h

/-- Between two steps. -/
lemma psi_between {x : ℝ} (hx : 0 < x) : psi x ≤ log x ∧ log x ≤ psi x + 1 / x := by
  obtain ⟨c, hc, e⟩ := exists_hasDerivAt_eq_slope (fun x => log (Gamma x)) psi (show x < x + 1 by linarith) (fun y hy => (hasDerivAt_logGamma (hx.trans_le hy.1)).continuousAt.continuousWithinAt) fun y hy => hasDerivAt_logGamma (hx.trans hy.1)
  have s : psi c = log x := by
    have := logGam_step hx
    simp only [logGam] at this
    rw [e, this]; simp
  rw [← s, ← psi_step hx]
  exact ⟨psi_mono hx (hx.trans hc.1) hc.1.le, psi_mono (hx.trans hc.1) (show 0 < x + 1 by linarith) hc.2.le⟩

/-- **`psi` has the slope `tri`.** -/
lemma psi_slope {x : ℝ} (hx : 0 < x) : HasDerivAt psi (tri x) x := by
  -- `psi y - psi x` is the sum of `1 / (x + k) - 1 / (y + k)`
  have shift : ∀ y, 0 < y → ∀ n : ℕ, psi (y + n) = psi y + ∑ k ∈ Finset.range n, 1 / (y + k) := fun y hy n => by
    induction n with
    | zero => simp
    | succ n ih =>
      have := psi_step (show 0 < y + n by positivity)
      rw [Finset.sum_range_succ, ← add_assoc, ← ih, ← this]; push_cast; rw [← add_assoc]
  have lim : ∀ y, 0 < y → Tendsto (fun n : ℕ => psi (y + n) - log n) atTop (𝓝 0) := fun y hy => by
    have l1 : Tendsto (fun n : ℕ => log (y + n) - log n) atTop (𝓝 0) := by
      have k : Tendsto (fun n : ℕ => log (y / n + 1)) atTop (𝓝 0) := by
        have := ((tendsto_const_div_atTop_nhds_zero_nat y).add_const 1).log (by norm_num)
        simpa using this
      refine k.congr' ?_
      filter_upwards [eventually_gt_atTop 0] with n hn
      have n0 : (0 : ℝ) < n := by exact_mod_cast hn
      rw [← log_div (by positivity) n0.ne']; congr 1; field_simp
    have l2 : Tendsto (fun n : ℕ => 1 / (y + n)) atTop (𝓝 0) := by
      refine tendsto_const_nhds.div_atTop ?_
      exact tendsto_atTop_add_const_left _ _ tendsto_natCast_atTop_atTop
    have low := l1.sub l2
    rw [sub_zero] at low
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le low l1 (fun n => ?_) fun n => ?_
    · have := (psi_between (show 0 < y + n by positivity)).2; simp only; linarith
    · have := (psi_between (show 0 < y + n by positivity)).1; simp only; linarith
  set c := psi x
  have sum : ∀ y, 0 < y → HasSum (fun k : ℕ => 1 / (x + k) - 1 / (y + k)) (psi y - psi x) := fun y hy => by
    have s : Summable fun k : ℕ => 1 / (x + k) - 1 / (y + k) := by
      have h : Summable fun k : ℕ => |y - x| * (1 / (x + k) ^ 2 + 1 / (y + k) ^ 2) := ((tri_sum hx).add (tri_sum hy)).mul_left _
      refine h.of_norm_bounded fun k => ?_
      have a : 0 < x + k := by positivity
      have b : 0 < y + k := by positivity
      have e : 1 / (x + k) - 1 / (y + k) = (y - x) * (1 / (x + k) * (1 / (y + k))) := by field_simp; ring
      rw [e, Real.norm_eq_abs, abs_mul]
      refine mul_le_mul_of_nonneg_left ?_ (abs_nonneg _)
      rw [abs_of_pos (by positivity)]
      have := two_mul_le_add_sq (1 / (x + k)) (1 / (y + k))
      have p : 0 < 1 / (x + k) * (1 / (y + k)) := by positivity
      rw [← one_div_pow, ← one_div_pow]; nlinarith
    have t := ((lim y hy).sub (lim x hx)).const_sub (psi y - psi x)
    simp only [sub_zero] at t
    refine (s.hasSum_iff_tendsto_nat).mpr (t.congr fun n => ?_)
    rw [shift x hx, shift y hy, Finset.sum_sub_distrib]; ring
  have d := hasDerivAt_tsum_of_isPreconnected (g := fun k : ℕ => fun y : ℝ => 1 / (x + k) - 1 / (y + k)) (g' := fun k y => 1 / (y + k) ^ 2) (u := fun k : ℕ => 1 / (x / 2 + k) ^ 2) (t := Ioi (x / 2)) (tri_sum (half_pos hx)) isOpen_Ioi isPreconnected_Ioi
    (fun k y hy => by
      have p : y + k ≠ 0 := by have a : 0 < y := (half_pos hx).trans hy; positivity
      have := (((hasDerivAt_id y).add_const (k : ℝ)).inv p).const_sub (1 / (x + k))
      refine (this.congr_of_eventuallyEq (Eventually.of_forall fun z => by simp)).congr_deriv ?_
      simp [neg_div])
    (fun k y hy => by
      have : x / 2 < y := hy
      rw [Real.norm_of_nonneg (by positivity)]
      exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 2))
    (show x ∈ Ioi (x / 2) from half_lt_self hx) (by simp) (show x ∈ Ioi (x / 2) from half_lt_self hx)
  have e : (fun y => psi y) =ᶠ[𝓝 x] fun y => (∑' k : ℕ, (1 / (x + k) - 1 / (y + k))) + psi x := by
    filter_upwards [lt_mem_nhds hx] with y hy
    rw [(sum y hy).tsum_eq]; ring
  exact (d.add_const (psi x)).congr_of_eventuallyEq e

/-- **Lemma 3 of general_prover.rst for** `log Γ`, where its derivatives rise and fall: with the slope rising, `log Γ` falls and then rises. -/
theorem gamma_moves : MonotoneOn psi (Ioi 0) ∧ AntitoneOn tri (Ioi 0) ∧ ∀ x : ℝ, 0 < x → HasDerivAt logGam (psi x) x ∧ HasDerivAt psi (tri x) x ∧ 0 < tri x :=
  ⟨psi_mono, tri_anti, fun _ hx => ⟨hasDerivAt_logGamma hx, psi_slope hx, tri_pos hx⟩⟩

/-- **Up to a larger argument**, by `Γ (x + 1) = x Γ x`. -/
theorem gamma_steps {x : ℝ} (hx : 0 < x) (n : ℕ) : logGam x = logGam (x + n) - log (∏ k ∈ Finset.range n, (x + k)) ∧ psi x = psi (x + n) - ∑ k ∈ Finset.range n, 1 / (x + k) ∧ tri x = tri (x + n) + ∑ k ∈ Finset.range n, 1 / (x + k) ^ 2 := by
  refine ⟨?_, ?_, by rw [tri_shift hx]; ring⟩
  · induction n with
    | zero => simp
    | succ n ih =>
      have p : 0 < x + n := by positivity
      have q : 0 < ∏ k ∈ Finset.range n, (x + k) := Finset.prod_pos fun k _ => by positivity
      have := logGam_step p
      rw [ih, Finset.prod_range_succ, log_mul q.ne' p.ne']; push_cast; rw [← add_assoc, this]; ring
  · induction n with
    | zero => simp
    | succ n ih =>
      have := psi_step (show 0 < x + n by positivity)
      rw [ih, Finset.sum_range_succ]; push_cast; rw [← add_assoc, this]; ring

/-! ## Stirling's series -/

/-- The numbers of Bernoulli `B_2, B_4, …, B_16`. -/
noncomputable def bern : ℕ → ℝ
  | 0 => 1 / 6
  | 1 => -1 / 30
  | 2 => 1 / 42
  | 3 => -1 / 30
  | 4 => 5 / 66
  | 5 => -691 / 2730
  | 6 => 7 / 6
  | 7 => -3617 / 510
  | _ => 0

/-- The code's formula for the second derivative with `K` terms, -/
noncomputable def stirling₂ (K : ℕ) (y : ℝ) : ℝ := 1 / y + 1 / 2 * (1 / y ^ 2) + ∑ k ∈ Finset.range K, bern k * (1 / y ^ (2 * k + 3))

/-- for the slope, -/
noncomputable def stirling₁ (K : ℕ) (y : ℝ) : ℝ := log y - 1 / 2 * (1 / y) - ∑ k ∈ Finset.range K, bern k / (2 * k + 2) * (1 / y ^ (2 * k + 2))

/-- and for the function. -/
noncomputable def stirling₀ (K : ℕ) (y : ℝ) : ℝ := (y - 1 / 2) * log y - y + log (2 * π) / 2 + ∑ k ∈ Finset.range K, bern k / ((2 * k + 2) * (2 * k + 1)) * (1 / y ^ (2 * k + 1))

lemma power_slope (n : ℕ) {y : ℝ} (hy : 0 < y) : HasDerivAt (fun y : ℝ => 1 / y ^ (n + 1)) (-((n + 1 : ℕ) * (1 / y ^ (n + 2)))) y := by
  refine (((hasDerivAt_pow (n + 1) y).inv (pow_ne_zero _ hy.ne')).congr_of_eventuallyEq (Eventually.of_forall fun z => by simp)).congr_deriv ?_
  have a := (pow_pos hy n).ne'
  simp only [Nat.add_sub_cancel]; field_simp; ring

lemma stirling₁_slope (K : ℕ) {y : ℝ} (hy : 0 < y) : HasDerivAt (stirling₁ K) (stirling₂ K y) y := by
  have s := HasDerivAt.fun_sum (u := Finset.range K) fun k _ => (power_slope (2 * k + 1) hy).const_mul (bern k / (2 * k + 2))
  have o := (power_slope 0 hy).const_mul (1 / 2)
  simp only [zero_add, pow_one] at o
  refine (((hasDerivAt_log hy.ne').sub o).sub s).congr_deriv ?_
  rw [stirling₂, sub_eq_add_neg _ (∑ k ∈ Finset.range K, _), ← Finset.sum_neg_distrib]
  congr 1
  · push_cast; ring
  · refine Finset.sum_congr rfl fun k _ => ?_
    have : (2 * (k : ℝ) + 2) ≠ 0 := by positivity
    push_cast; field_simp; ring

lemma stirling₀_slope (K : ℕ) {y : ℝ} (hy : 0 < y) : HasDerivAt (stirling₀ K) (stirling₁ K y) y := by
  have s := HasDerivAt.fun_sum (u := Finset.range K) fun k _ => (power_slope (2 * k) hy).const_mul (bern k / ((2 * k + 2) * (2 * k + 1)))
  have l := ((((hasDerivAt_id y).sub_const (1 / 2)).mul (hasDerivAt_log hy.ne')).sub (hasDerivAt_id y)).add_const (log (2 * π) / 2)
  refine (l.add s).congr_deriv ?_
  rw [stirling₁, sub_eq_add_neg _ (∑ k ∈ Finset.range K, _), ← Finset.sum_neg_distrib]
  congr 1
  · simp only [id]; field_simp; ring
  · refine Finset.sum_congr rfl fun k _ => ?_
    have : (2 * (k : ℝ) + 2) ≠ 0 := by positivity
    have : (2 * (k : ℝ) + 1) ≠ 0 := by positivity
    push_cast; field_simp

lemma power_far (n : ℕ) : Tendsto (fun y : ℝ => 1 / y ^ (n + 1)) atTop (𝓝 0) := tendsto_const_nhds.div_atTop (tendsto_pow_atTop (Nat.succ_ne_zero n))

lemma stirling₂_far (K : ℕ) : Tendsto (stirling₂ K) atTop (𝓝 0) := by
  have s := tendsto_finsetSum (Finset.range K) fun k _ => (power_far (2 * k + 2)).const_mul (bern k)
  have := ((power_far 0).add ((power_far 1).const_mul (1 / 2))).add s
  simp only [mul_zero, Finset.sum_const_zero, add_zero, zero_add, pow_one] at this
  exact this.congr fun y => by simp only [stirling₂]

lemma left_step (K : ℕ) {y : ℝ} (hy : 0 < y) : (tri y - stirling₂ K y) - (tri (y + 1) - stirling₂ K (y + 1)) = 1 / y ^ 2 - stirling₂ K y + stirling₂ K (y + 1) := by
  rw [tri_step hy]; ring

/-- What is left out after 7 terms falls over a step of 1 towards 0 from below, -/
lemma seven_step {y : ℝ} (hy : 0 < y) : 1 / y ^ 2 - stirling₂ 7 y + stirling₂ 7 (y + 1) ≤ 0 := by
  have h1 : 0 < y + 1 := by linarith
  have e : 1 / y ^ 2 - stirling₂ 7 y + stirling₂ 7 (y + 1) = -((7/6 + 35/2*y + 166867/1365*y^2 + 143881/273*y^3 + 1343627/858*y^4 + 223705/66*y^5 + 907762/165*y^6 + 1118926/165*y^7 + 2929357/462*y^8 + 61923/14*y^9 + 232139/105*y^10 + 3617/5*y^11 + 3617/30*y^12) / (y^15 * (y + 1)^15)) := by
    simp only [stirling₂, bern, Finset.sum_range_succ, Finset.sum_range_zero]; field_simp; ring
  rw [e]; exact neg_nonpos.mpr (by positivity)

/-- and after 8 from above. -/
lemma eight_step {y : ℝ} (hy : 0 < y) : 0 ≤ 1 / y ^ 2 - stirling₂ 8 y + stirling₂ 8 (y + 1) := by
  have h1 : 0 < y + 1 := by linarith
  have e : 1 / y ^ 2 - stirling₂ 8 y + stirling₂ 8 (y + 1) = (3617/510 + 3617/30*y + 28901/30*y^2 + 28817/6*y^3 + 15216037/910*y^4 + 7843697/182*y^5 + 2553457337/30030*y^6 + 3930319273/30030*y^7 + 680238733/4290*y^8 + 3327199/22*y^9 + 51985783/462*y^10 + 147578723/2310*y^11 + 20396281/770*y^12 + 43867/6*y^13 + 43867/42*y^14) / (y^17 * (y + 1)^17) := by
    simp only [stirling₂, bern, Finset.sum_range_succ, Finset.sum_range_zero]; field_simp; ring
  rw [e]; positivity

lemma left_far (K : ℕ) {y : ℝ} (hy : 0 < y) : Tendsto (fun n : ℕ => tri (y + n) - stirling₂ K (y + n)) atTop (𝓝 0) := by
  have := (tri_far hy).sub ((stirling₂_far K).comp (tendsto_atTop_add_const_left atTop y tendsto_natCast_atTop_atTop))
  rw [sub_zero] at this; exact this

lemma tri_between {y : ℝ} (hy : 0 < y) : stirling₂ 8 y ≤ tri y ∧ tri y ≤ stirling₂ 7 y := by
  constructor
  · have a : Antitone fun n : ℕ => tri (y + n) - stirling₂ 8 (y + n) := antitone_nat_of_succ_le fun n => by
      have p : 0 < y + n := by positivity
      have := left_step 8 p; have := eight_step p
      push_cast; rw [← add_assoc]; linarith
    have := a.le_of_tendsto (left_far 8 hy) 0
    simp at this; linarith
  · have a : Monotone fun n : ℕ => tri (y + n) - stirling₂ 7 (y + n) := monotone_nat_of_le_succ fun n => by
      have p : 0 < y + n := by positivity
      have := left_step 7 p; have := seven_step p
      push_cast; rw [← add_assoc]; linarith
    have := a.ge_of_tendsto (left_far 7 hy) 0
    simp at this; linarith

lemma psi_left_far (K : ℕ) {y : ℝ} (hy : 0 < y) : Tendsto (fun n : ℕ => psi (y + n) - stirling₁ K (y + n)) atTop (𝓝 0) := by
  have far : Tendsto (fun n : ℕ => y + (n : ℝ)) atTop atTop := tendsto_atTop_add_const_left atTop y tendsto_natCast_atTop_atTop
  have s := tendsto_finsetSum (Finset.range K) fun k _ => (power_far (2 * k + 1)).const_mul (bern k / (2 * k + 2))
  have t : Tendsto (fun y : ℝ => 1 / 2 * (1 / y ^ (0 + 1)) + ∑ k ∈ Finset.range K, bern k / (2 * k + 2) * (1 / y ^ (2 * k + 1 + 1))) atTop (𝓝 0) := by
    have := ((power_far 0).const_mul (1 / 2)).add s
    simpa using this
  have t' := t.comp far
  have d : Tendsto (fun n : ℕ => psi (y + n) - log (y + n)) atTop (𝓝 0) := by
    have l := ((power_far 0).comp far).neg
    rw [neg_zero] at l
    refine tendsto_of_tendsto_of_tendsto_of_le_of_le l tendsto_const_nhds (fun n => ?_) fun n => ?_
    · have := (psi_between (show 0 < y + n by positivity)).2; simp only [Function.comp, zero_add, pow_one]; linarith
    · have := (psi_between (show 0 < y + n by positivity)).1; simp only; linarith
  have := d.add t'
  rw [add_zero] at this
  refine this.congr fun n => ?_
  simp only [Function.comp, stirling₁, zero_add, pow_one]
  ring

/-- With a slope of one sign and 0 far out. -/
lemma sign_from_slope {F F' : ℝ → ℝ} {y : ℝ} (hy : 0 < y) (d : ∀ x, 0 < x → HasDerivAt F (F' x) x) (far : Tendsto (fun n : ℕ => F (y + n)) atTop (𝓝 0)) : ((∀ x, 0 < x → 0 ≤ F' x) → F y ≤ 0) ∧ ((∀ x, 0 < x → F' x ≤ 0) → 0 ≤ F y) := by
  have p : ∀ n : ℕ, 0 < y + n := fun n => by positivity
  have c : ContinuousOn F (Ioi 0) := fun x hx => (d x hx).continuousAt.continuousWithinAt
  constructor <;> intro s
  · have m := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi 0) c (fun x hx => (d x (interior_subset hx)).hasDerivWithinAt) fun x hx => s x (interior_subset hx)
    exact ge_of_tendsto' far fun n => m hy (p n) (by linarith [(n.cast_nonneg : (0:ℝ) ≤ n)])
  · have m := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0) c (fun x hx => (d x (interior_subset hx)).hasDerivWithinAt) fun x hx => s x (interior_subset hx)
    exact le_of_tendsto' far fun n => m hy (p n) (by linarith [(n.cast_nonneg : (0:ℝ) ≤ n)])

lemma psi_stirling {y : ℝ} (hy : 0 < y) : stirling₁ 7 y ≤ psi y ∧ psi y ≤ stirling₁ 8 y := by
  have d := fun K => fun (x : ℝ) (hx : 0 < x) => (psi_slope hx).sub (stirling₁_slope K hx)
  constructor
  · have := (sign_from_slope hy (d 7) (psi_left_far 7 hy)).2 fun x hx => sub_nonpos.mpr (tri_between hx).2
    simp only [Pi.sub_apply] at this; linarith
  · have := (sign_from_slope hy (d 8) (psi_left_far 8 hy)).1 fun x hx => sub_nonneg.mpr (tri_between hx).1
    simp only [Pi.sub_apply] at this; linarith

/-- At the whole numbers what is left out of `log Γ` goes to 0: Stirling's formula for the factorials. -/
lemma logGam_left_far (K : ℕ) : Tendsto (fun n : ℕ => logGam (1 + n) - stirling₀ K (1 + n)) atTop (𝓝 0) := by
  have far : Tendsto (fun n : ℕ => 1 + (n : ℝ)) atTop atTop := tendsto_atTop_add_const_left atTop 1 tendsto_natCast_atTop_atTop
  have s := (tendsto_finsetSum (Finset.range K) fun k _ => (power_far (2 * k)).const_mul (bern k / ((2 * k + 2) * (2 * k + 1)))).comp far
  have st := (Stirling.tendsto_stirlingSeq_sqrt_pi.comp (tendsto_add_atTop_nat 1)).log (by positivity)
  have key : ∀ n : ℕ, log (Stirling.stirlingSeq (n + 1)) - log √π = logGam (1 + n) - ((1 + n - 1 / 2) * log (1 + n) - (1 + n) + log (2 * π) / 2) := fun n => by
    have p : (0:ℝ) < 1 + n := by positivity
    have f : logGam (1 + n) = log ((n + 1).factorial : ℝ) - log (1 + n) := by
      rw [logGam, add_comm (1:ℝ), Gamma_nat_eq_factorial, Nat.factorial_succ]; push_cast
      rw [log_mul (by positivity) (by positivity)]; ring
    rw [Stirling.log_stirlingSeq_formula, f, log_sqrt pi_pos.le]; push_cast
    rw [add_comm (n:ℝ) 1, log_mul two_ne_zero p.ne', log_mul two_ne_zero pi_ne_zero, log_div p.ne' (exp_pos 1).ne', log_exp]; ring
  have a := (st.sub_const (log √π)).congr fun n => key n
  rw [sub_self] at a
  have := a.sub s
  simp only [mul_zero, Finset.sum_const_zero, sub_zero] at this
  refine this.congr fun n => ?_
  simp only [Function.comp, stirling₀]; ring

/-- With a slope of one sign it is enough to know that 0 is reached along the whole numbers. -/
lemma sign_from_slope' {F F' : ℝ → ℝ} (d : ∀ x, 0 < x → HasDerivAt F (F' x) x) (far : Tendsto (fun n : ℕ => F (1 + n)) atTop (𝓝 0)) {y : ℝ} (hy : 0 < y) : ((∀ x, 0 < x → 0 ≤ F' x) → F y ≤ 0) ∧ ((∀ x, 0 < x → F' x ≤ 0) → 0 ≤ F y) := by
  have p : ∀ n : ℕ, 0 < (1:ℝ) + n := fun n => by positivity
  have c : ContinuousOn F (Ioi 0) := fun x hx => (d x hx).continuousAt.continuousWithinAt
  have big : ∀ᶠ n : ℕ in atTop, y ≤ 1 + (n : ℝ) := (tendsto_atTop_add_const_left atTop 1 tendsto_natCast_atTop_atTop).eventually_ge_atTop y
  constructor <;> intro s
  · have m := monotoneOn_of_hasDerivWithinAt_nonneg (convex_Ioi 0) c (fun x hx => (d x (interior_subset hx)).hasDerivWithinAt) fun x hx => s x (interior_subset hx)
    exact ge_of_tendsto far (big.mono fun n hn => m hy (p n) hn)
  · have m := antitoneOn_of_hasDerivWithinAt_nonpos (convex_Ioi 0) c (fun x hx => (d x (interior_subset hx)).hasDerivWithinAt) fun x hx => s x (interior_subset hx)
    exact le_of_tendsto far (big.mono fun n hn => m hy (p n) hn)

/-- **Stirling's series with 7 and with 8 terms**: `log Γ`, its slope and its second derivative are between the two, for every `y > 0`. (The code uses them from 12 on, or from what is close below it.) -/
theorem stirling_between {y : ℝ} (hy : 0 < y) : (stirling₀ 8 y ≤ logGam y ∧ logGam y ≤ stirling₀ 7 y) ∧ (stirling₁ 7 y ≤ psi y ∧ psi y ≤ stirling₁ 8 y) ∧ (stirling₂ 8 y ≤ tri y ∧ tri y ≤ stirling₂ 7 y) := by
  have d := fun K => fun (x : ℝ) (hx : 0 < x) => (hasDerivAt_logGamma hx).sub (stirling₀_slope K hx)
  refine ⟨⟨?_, ?_⟩, psi_stirling hy, tri_between hy⟩
  · have := (sign_from_slope' (d 8) (logGam_left_far 8) hy).2 fun x hx => sub_nonpos.mpr (psi_stirling hx).2
    simp only [Pi.sub_apply] at this; rw [logGam]; linarith
  · have := (sign_from_slope' (d 7) (logGam_left_far 7) hy).1 fun x hx => sub_nonneg.mpr (psi_stirling hx).1
    simp only [Pi.sub_apply] at this; rw [logGam]; linarith

/-! ## For the prover -/

/-- `log Γ` on numbers. -/
noncomputable def logGamX (t : EReal) : EReal := (logGam t.toReal : ℝ)

lemma tri_cont : ContinuousOn tri (Ioi 0) := fun x hx => by
  have hx : 0 < x := hx
  have c : ContinuousOn tri (Ioi (x / 2)) := continuousOn_tsum (fun k => fun y hy => by
      have a : 0 < y := (half_pos hx).trans hy
      have p : (y + k) ^ 2 ≠ 0 := by positivity
      have c : ContinuousAt (fun y : ℝ => (y + k) ^ 2) y := by fun_prop
      exact (ContinuousAt.div (continuousAt_const (y := (1:ℝ))) c p).continuousWithinAt) (tri_sum (half_pos hx)) fun k y hy => by
    have : x / 2 < y := hy
    have a : 0 < y := (half_pos hx).trans hy
    rw [Real.norm_of_nonneg (by positivity)]
    exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ (by positivity) (by linarith) 2)
  exact (c.continuousAt (Ioi_mem_nhds (half_lt_self hx))).continuousWithinAt

/-- **For** `log Γ`, on a range above 0 with two ends. (On one that reaches below 0 the code says nothing, and on one that reaches 0 the slope has no lower end; no fit's search has such a range.) -/
theorem logGamma_known {V P P₂ : Span} {turn : Prop} (above : 0 < V.lo) (below : V.hi < ⊤) (hP : ∀ t : ℝ, V.has t → P.has (psi t : EReal)) (hP₂ : ∀ t : ℝ, V.has t → P₂.has (tri t : EReal)) (l : Live P) (l₂ : Live P₂) : Known turn logGamX V P P₂ := by
  have fin : ∀ c, V.has c → c ≠ ⊤ ∧ c ≠ ⊥ := fun c hc => ⟨(hc.2.trans_lt below).ne, ((bot_le.trans_lt above).trans_le hc.1).ne'⟩
  have inI : ∀ t : ℝ, V.has t → 0 < t := fun t ht => by have := above.trans_le ht.1; exact_mod_cast this
  refine known_inside (h := logGam) (d := psi) (e := tri) ?_ (fun t _ => Eventually.of_forall fun s => by simp [logGamX]) (fun t ht => ⟨hasDerivAt_logGamma (inI t ht), hP t ht⟩) (fun t ht => ⟨psi_slope (inI t ht), hP₂ t ht⟩) (tri_cont.mono fun t ht => inI t ht) l l₂ fun c hc hi _ _ => ?_
  · intro c hc
    have a := fin c hc
    lift c to ℝ using a
    refine ContinuousAt.continuousWithinAt ?_
    refine EReal.isOpenEmbedding_coe.continuousAt_iff.mp ?_
    refine ContinuousAt.congr (f := fun s : ℝ => (logGam s : EReal)) ?_ (Eventually.of_forall fun s => by simp [logGamX])
    exact continuous_coe_real_ereal.continuousAt.comp (hasDerivAt_logGamma (inI c hc)).continuousAt
  · rcases hi with rfl | rfl
    · exact absurd rfl (fin _ hc).1
    · exact absurd rfl (fin _ hc).2

end Surpyval.GeneralProver

#print axioms Surpyval.GeneralProver.gamma_moves
#print axioms Surpyval.GeneralProver.gamma_steps
#print axioms Surpyval.GeneralProver.stirling_between
#print axioms Surpyval.GeneralProver.logGamma_known
