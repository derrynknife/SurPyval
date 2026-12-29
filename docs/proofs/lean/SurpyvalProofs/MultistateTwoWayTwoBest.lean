import SurpyvalProofs.MultistateTwoWayPeaks

/-!
# Two states, each left for the other: two different best answers

Theorem 11 of `docs/proofs/multistate.rst`, the second statement.
-/

open Real Set Filter Topology

namespace Surpyval.MultistateTwoWay

/-- Over a gap of 1 four units stay in each state and one moves each way; over a gap of `τ` 25 stay in each. -/
noncomputable def twoLengths (τ : ℝ) : Fin 2 → Gaps := ![⟨1, 4, 1, 1, 4⟩, ⟨τ, 25, 0, 0, 25⟩]

lemma twoLengths_legal {τ : ℝ} (hτ : 0 < τ) (j : Fin 2) : (twoLengths τ j).Legal := by
  fin_cases j
  · simp [twoLengths, Gaps.Legal]
  · simp [twoLengths, Gaps.Legal, hτ]

/-- The likelihood along equal rates, in `y = e^{-s}`. -/
noncomputable def W (τ y : ℝ) : ℝ := ((1 - y) / 2) ^ 2 * ((1 + y) / 2) ^ 8 * ((1 + y ^ τ) / 2) ^ 50

lemma W_eq (τ : ℝ) {y : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) : likAt (twoLengths τ) y (1 / 2) = W τ y := by
  have h1 : 0 ≤ (1 + y) / 2 := by linarith [hy.1]
  have h2 : 0 ≤ (1 + y ^ τ) / 2 := by linarith [rpow_nonneg hy.1 τ]
  rw [likAt, Fin.prod_univ_two]
  simp only [twoLengths, Matrix.cons_val_zero, Matrix.cons_val_one, Gaps.chance, rpow_one, rpow_zero, mul_one, W]
  have a : 1 - 1 / 2 * (1 - y) = (1 + y) / 2 := by ring
  have b : 1 - (1 - 1 / 2) * (1 - y) = (1 + y) / 2 := by ring
  have c : 1 - 1 / 2 * (1 - y ^ τ) = (1 + y ^ τ) / 2 := by ring
  have d : 1 - (1 - 1 / 2) * (1 - y ^ τ) = (1 + y ^ τ) / 2 := by ring
  have e4 : ((1 + y) / 2) ^ (4 : ℝ) = ((1 + y) / 2) ^ 4 := by exact_mod_cast rpow_natCast ((1 + y) / 2) 4
  have e25 : ((1 + y ^ τ) / 2) ^ (25 : ℝ) = ((1 + y ^ τ) / 2) ^ 25 := by exact_mod_cast rpow_natCast ((1 + y ^ τ) / 2) 25
  rw [a, b, c, d, e4, e25]
  ring

/-- The place `s* = 0.01` that parts the two best. -/
noncomputable def part : ℝ := exp (-0.01)

lemma part_mem : 0.99 ≤ part ∧ part < 1 := by
  refine ⟨by have := add_one_le_exp (-0.01 : ℝ); unfold part; linarith, by unfold part; rw [exp_lt_one_iff]; norm_num⟩

/-- The likelihood for a gap of `τ`, or of 1 if that is longer. -/
noncomputable def V (τ y : ℝ) : ℝ := W (max τ 1) y

lemma V_continuous : Continuous (Function.uncurry V) := by
  have h : Continuous fun p : ℝ × ℝ => p.2 ^ max p.1 1 := continuous_iff_continuousAt.mpr fun p => by
    have h1 : ContinuousAt (fun q : ℝ × ℝ => q.1 ^ q.2) (p.2, max p.1 1) :=
      continuousAt_rpow (p.2, max p.1 1) (Or.inr (lt_max_of_lt_right one_pos))
    have h2 : ContinuousAt (fun p : ℝ × ℝ => (p.2, max p.1 1)) p := by fun_prop
    exact ContinuousAt.comp (f := fun p : ℝ × ℝ => (p.2, max p.1 1)) (g := fun q : ℝ × ℝ => q.1 ^ q.2) h1 h2
  have a : Continuous fun p : ℝ × ℝ => ((1 - p.2) / 2) ^ 2 := by fun_prop
  have b : Continuous fun p : ℝ × ℝ => ((1 + p.2) / 2) ^ 8 := by fun_prop
  have c1 : Continuous fun p : ℝ × ℝ => (1 + p.2 ^ max p.1 1) / 2 := (continuous_const.add h).div_const 2
  have c := c1.pow 50
  exact ((a.mul b).mul c).congr fun p => by simp only [Function.uncurry, V, W, Pi.mul_apply, Pi.pow_apply]

lemma V_continuous_right (τ : ℝ) : Continuous (V τ) := V_continuous.uncurry_left τ

/-- The highest over `y ≥ e^{-s*}` and over `y ≤ e^{-s*}`. -/
noncomputable def top1 (τ : ℝ) : ℝ := sSup (V τ '' Icc part 1)
noncomputable def top2 (τ : ℝ) : ℝ := sSup (V τ '' Icc 0 part)

lemma top_continuous : Continuous top1 ∧ Continuous top2 :=
  ⟨isCompact_Icc.continuous_sSup V_continuous, isCompact_Icc.continuous_sSup V_continuous⟩

lemma top1_at (τ : ℝ) : ∃ y ∈ Icc part 1, top1 τ = V τ y ∧ ∀ z ∈ Icc part 1, V τ z ≤ V τ y :=
  isCompact_Icc.exists_sSup_image_eq_and_ge (nonempty_Icc.mpr part_mem.2.le) (V_continuous_right τ).continuousOn

lemma top2_at (τ : ℝ) : ∃ y ∈ Icc 0 part, top2 τ = V τ y ∧ ∀ z ∈ Icc 0 part, V τ z ≤ V τ y :=
  isCompact_Icc.exists_sSup_image_eq_and_ge (nonempty_Icc.mpr (exp_pos _).le) (V_continuous_right τ).continuousOn

/-- `W` rises at `s*` with `s`. -/
lemma W_rises {τ : ℝ} (hτ : 10000 ≤ τ) : ∃ y ∈ Ioo (0 : ℝ) part, W τ part < W τ y := by
  -- the log of the likelihood in `s`
  set f : ℝ → ℝ := fun s => 2 * log ((1 - exp (-(s * 1))) / 2) + 8 * log ((1 + exp (-(s * 1))) / 2) + 50 * log ((1 + exp (-(s * τ))) / 2)
  have hf : ∀ s, 0 < s → W τ (exp (-s)) = exp (f s) := fun s hs => by
    have h1 : 0 < (1 - exp (-(s * 1))) / 2 := by
      have : exp (-(s * 1)) < 1 := exp_lt_one_iff.mpr (by linarith)
      linarith
    have h2 : 0 < (1 + exp (-(s * 1))) / 2 := by positivity
    have h3 : 0 < (1 + exp (-(s * τ))) / 2 := by positivity
    have e : exp (f s) = ((1 - exp (-(s * 1))) / 2) ^ 2 * ((1 + exp (-(s * 1))) / 2) ^ 8 * ((1 + exp (-(s * τ))) / 2) ^ 50 := by
      simp only [f]
      rw [exp_add, exp_add]
      have k : ∀ (n : ℕ) (x : ℝ), 0 < x → exp ((n : ℝ) * log x) = x ^ n := fun n x hx => by
        rw [exp_natCast_mul, exp_log hx]
      have k2 := k 2 _ h1
      have k8 := k 8 _ h2
      have k50 := k 50 _ h3
      push_cast at k2 k8 k50
      rw [k2, k8, k50]
    rw [e, W, power_of_exp, mul_one]
  have hexp : ∀ c s : ℝ, HasDerivAt (fun s : ℝ => exp (-(s * c))) (-(c * exp (-(s * c)))) s := fun c s => by
    have h : HasDerivAt (fun s : ℝ => -(s * c)) (-c) s := by simpa using ((hasDerivAt_id s).mul_const c).fun_neg
    exact h.exp.congr_deriv (by ring)
  have s0 : (0 : ℝ) < 0.01 := by norm_num
  have hE : 0 < 1 - exp (-(0.01 * 1 : ℝ)) := by
    have : exp (-(0.01 * 1 : ℝ)) < 1 := exp_lt_one_iff.mpr (by norm_num)
    linarith
  have plus : ∀ c, HasDerivAt (fun s : ℝ => log ((1 + exp (-(s * c))) / 2)) (-(c / (1 + exp (0.01 * c)))) 0.01 := fun c => by
    have h3 : HasDerivAt (fun s : ℝ => (1 + exp (-(s * c))) / 2) (-(c * exp (-(0.01 * c))) / 2) 0.01 :=
      ((hexp c 0.01).const_add 1).div_const 2
    refine (h3.log (by positivity)).congr_deriv ?_
    rw [exp_neg]
    have h5 := (exp_pos (0.01 * c)).ne'
    field_simp
    ring
  have minus : HasDerivAt (fun s : ℝ => log ((1 - exp (-(s * 1))) / 2)) (1 / (exp (0.01 * 1) - 1)) 0.01 := by
    have h3 : HasDerivAt (fun s : ℝ => (1 - exp (-(s * 1))) / 2) (1 * exp (-(0.01 * 1)) / 2) 0.01 := by
      simpa using ((hexp 1 0.01).const_sub 1).div_const 2
    refine (h3.log (by linarith)).congr_deriv ?_
    have h6 : 1 < exp (0.01 * 1 : ℝ) := one_lt_exp_iff.mpr (by norm_num)
    rw [exp_neg]
    have h5 := (exp_pos (0.01 * 1 : ℝ)).ne'
    have h7 : exp (0.01 * 1 : ℝ) - 1 ≠ 0 := by linarith
    field_simp
  have hd : HasDerivAt f (2 * (1 / (exp (0.01 * 1) - 1)) + 8 * -(1 / (1 + exp (0.01 * 1))) + 50 * -(τ / (1 + exp (0.01 * τ)))) 0.01 :=
    ((minus.const_mul 2).add ((plus 1).const_mul 8)).add ((plus τ).const_mul 50)
  have hpos : 0 < 2 * (1 / (exp (0.01 * 1) - 1)) + 8 * -(1 / (1 + exp (0.01 * 1))) + 50 * -(τ / (1 + exp (0.01 * τ))) := by
    have a1 : 99 ≤ 1 / (exp (0.01 * 1 : ℝ) - 1) := by
      have h2 : exp (0.01 * 1 : ℝ) * 0.99 ≤ 1 := by
        have h4 := add_one_le_exp (-(0.01 * 1) : ℝ)
        have h3 : exp (0.01 * 1 : ℝ) * exp (-(0.01 * 1)) = 1 := by rw [← exp_add]; simp
        nlinarith [exp_pos (0.01 * 1 : ℝ)]
      have h4 := add_one_lt_exp (by norm_num : (0.01 * 1 : ℝ) ≠ 0)
      rw [le_div_iff₀ (by linarith)]; linarith
    have a2 : 1 / (1 + exp (0.01 * 1 : ℝ)) ≤ 1 := by
      rw [div_le_one (by positivity)]; linarith [exp_pos (0.01 * 1 : ℝ)]
    have a3 : τ / (1 + exp (0.01 * τ)) ≤ 2 := by
      have h1 : 0 ≤ 0.01 * τ := by linarith
      have := quadratic_le_exp_of_nonneg h1
      rw [div_le_iff₀ (by positivity)]
      nlinarith
    linarith
  have hr := hd.tendsto_slope_zero_right.eventually (lt_mem_nhds hpos)
  obtain ⟨t, ht0, ht⟩ := (eventually_mem_nhdsWithin.and hr).exists
  have ht0 : 0 < t := ht0
  rw [smul_eq_mul] at ht
  have h1 := (mul_pos_iff_of_pos_left (inv_pos.mpr ht0)).mp ht
  refine ⟨exp (-(0.01 + t)), ⟨exp_pos _, exp_lt_exp.mpr (by linarith)⟩, ?_⟩
  rw [part, hf _ s0, hf _ (by linarith)]
  exact exp_lt_exp.mpr (by linarith)

lemma W_facts (τ : ℝ) {y : ℝ} (hy : y ∈ Icc (0 : ℝ) 1) (hτ : 0 ≤ τ) : 0 ≤ y ^ τ ∧ y ^ τ ≤ 1 :=
  ⟨rpow_nonneg hy.1 _, rpow_le_one hy.1 hy.2 hτ⟩

/-- At `y = e^{-1}`. -/
lemma W_one (τ : ℝ) : 4e-18 < W τ (exp (-1)) := by
  have h1 : exp (-1 : ℝ) < 0.368 := lt_of_lt_of_le exp_neg_one_lt_d9 (by norm_num)
  have h2 : 0.3678 < exp (-1 : ℝ) := lt_of_lt_of_le (by norm_num) exp_neg_one_gt_d9.le
  have h3 : 0 ≤ exp (-1 : ℝ) ^ τ := rpow_nonneg (exp_pos _).le _
  have a : (0.316 : ℝ) ^ 2 ≤ ((1 - exp (-1)) / 2) ^ 2 := pow_le_pow_left₀ (by norm_num) (by linarith) 2
  have b : (0.6839 : ℝ) ^ 8 ≤ ((1 + exp (-1)) / 2) ^ 8 := pow_le_pow_left₀ (by norm_num) (by linarith) 8
  have c : (0.5 : ℝ) ^ 50 ≤ ((1 + exp (-1) ^ τ) / 2) ^ 50 := pow_le_pow_left₀ (by norm_num) (by linarith) 50
  refine lt_of_lt_of_le ?_ (mul_le_mul (mul_le_mul a b (by positivity) (by positivity)) c (by positivity) (by positivity))
  norm_num

/-- For a long gap of `10^4` no `s ≥ s*` is as good as `s = 10^{-6}`. -/
lemma W_short {y : ℝ} (hy : y ∈ Icc 0 part) : W 10000 y ≤ 1e-14 := by
  obtain ⟨p1, p2⟩ := part_mem
  have hy1 : y ≤ 1 := hy.2.trans p2.le
  have h1 : y ^ (10000 : ℝ) ≤ 1 / 101 := by
    refine (rpow_le_rpow hy.1 hy.2 (by norm_num)).trans ?_
    rw [part, power_of_exp, exp_neg, one_div]
    refine inv_anti₀ (by norm_num) ?_
    have := add_one_le_exp (0.01 * 10000 : ℝ)
    linarith
  have h2 := rpow_nonneg hy.1 (10000 : ℝ)
  unfold W
  generalize y ^ (10000 : ℝ) = x at *
  have h0 := hy.1
  have a1 : ((1 - y) / 2) ^ 2 ≤ (1 / 2 : ℝ) ^ 2 := pow_le_pow_left₀ (by linarith) (by linarith) 2
  have a2 : ((1 + y) / 2) ^ 8 ≤ (1 : ℝ) ^ 8 := pow_le_pow_left₀ (by linarith) (by linarith) 8
  have a3 : ((1 + x) / 2) ^ 50 ≤ (51 / 101 : ℝ) ^ 50 := pow_le_pow_left₀ (by linarith) (by linarith) 50
  have b2 : 0 ≤ ((1 + y) / 2) ^ 8 := by positivity
  have b3 : 0 ≤ ((1 + x) / 2) ^ 50 := by positivity
  refine (mul_le_mul (mul_le_mul a1 a2 b2 (by positivity)) a3 b3 (by positivity)).trans ?_
  norm_num

lemma W_few : exp (-1e-6 : ℝ) ∈ Icc part 1 ∧ 1e-13 ≤ W 10000 (exp (-1e-6)) := by
  refine ⟨⟨exp_le_exp.mpr (by norm_num), exp_le_one_iff.mpr (by norm_num)⟩, ?_⟩
  have h1 : 1 - 1e-6 ≤ exp (-1e-6 : ℝ) := by have := add_one_le_exp (-1e-6 : ℝ); linarith
  have h2 : exp (-1e-6 : ℝ) ≤ 1 - 0.9e-6 := by
    have h3 := add_one_le_exp (1e-6 : ℝ)
    have h4 : exp (-1e-6 : ℝ) * exp 1e-6 = 1 := by rw [← exp_add]; norm_num
    nlinarith [exp_pos (-1e-6 : ℝ)]
  have h5 : 0.99 ≤ exp (-1e-6 : ℝ) ^ (10000 : ℝ) := by
    rw [power_of_exp]
    have := add_one_le_exp (-(1e-6 * 10000) : ℝ)
    have e2 : (-(1e-6 * 10000) : ℝ) = -0.01 := by norm_num
    rw [e2] at this ⊢
    linarith
  unfold W
  generalize exp (-1e-6 : ℝ) ^ (10000 : ℝ) = x at *
  generalize exp (-1e-6 : ℝ) = y at *
  have a1 : (0.45e-6 : ℝ) ^ 2 ≤ ((1 - y) / 2) ^ 2 := pow_le_pow_left₀ (by norm_num) (by linarith) 2
  have a2 : (0.999 : ℝ) ^ 8 ≤ ((1 + y) / 2) ^ 8 := pow_le_pow_left₀ (by norm_num) (by linarith) 8
  have a3 : (0.995 : ℝ) ^ 50 ≤ ((1 + x) / 2) ^ 50 := pow_le_pow_left₀ (by norm_num) (by linarith) 50
  refine le_trans ?_ (mul_le_mul (mul_le_mul a1 a2 (by positivity) (by positivity)) a3 (by positivity) (by positivity))
  norm_num

/-- The other length, `10^20`. -/
noncomputable def far : ℝ := 10 ^ 20

lemma far_facts : (10000 : ℝ) ≤ far ∧ 1e-10 * far = 10 ^ 10 := by unfold far; constructor <;> norm_num

/-- For a long gap of `10^20` no `s ≤ s*` is as good as `s = 1`. -/
lemma W_long {y : ℝ} (hy : y ∈ Icc part 1) : W far y ≤ 3e-18 := by
  obtain ⟨p1, p2⟩ := part_mem
  obtain ⟨t1, t2⟩ := far_facts
  have hy0 : 0 ≤ y := by linarith [hy.1]
  obtain ⟨f1, f2⟩ := W_facts far ⟨hy0, hy.2⟩ (by linarith)
  have hsmall : y < exp (-1e-10) → y ^ far ≤ 1e-9 := fun h => by
    refine (rpow_le_rpow hy0 h.le (by linarith)).trans ?_
    rw [power_of_exp, t2, exp_neg]
    refine inv_le_of_inv_le₀ (by norm_num) ?_
    have := add_one_le_exp ((10 : ℝ) ^ 10)
    refine le_trans ?_ this
    norm_num
  have hl := add_one_le_exp (-1e-10 : ℝ)
  unfold W
  generalize y ^ far = x at *
  have a2 : ((1 + y) / 2) ^ 8 ≤ (1 : ℝ) ^ 8 := pow_le_pow_left₀ (by linarith) (by linarith [hy.2]) 8
  have b2 : 0 ≤ ((1 + y) / 2) ^ 8 := by positivity
  have b3 : 0 ≤ ((1 + x) / 2) ^ 50 := by positivity
  by_cases h : exp (-1e-10) ≤ y
  · have a1 : ((1 - y) / 2) ^ 2 ≤ (0.5e-10 : ℝ) ^ 2 := pow_le_pow_left₀ (by linarith [hy.2]) (by linarith) 2
    have a3 : ((1 + x) / 2) ^ 50 ≤ (1 : ℝ) ^ 50 := pow_le_pow_left₀ (by linarith) (by linarith) 50
    refine (mul_le_mul (mul_le_mul a1 a2 b2 (by positivity)) a3 b3 (by positivity)).trans ?_
    norm_num
  · have h1 := hsmall (not_le.mp h)
    have a1 : ((1 - y) / 2) ^ 2 ≤ (0.005 : ℝ) ^ 2 := pow_le_pow_left₀ (by linarith [hy.2]) (by linarith [hy.1]) 2
    have a3 : ((1 + x) / 2) ^ 50 ≤ (0.501 : ℝ) ^ 50 := pow_le_pow_left₀ (by linarith) (by linarith) 50
    refine (mul_le_mul (mul_le_mul a1 a2 b2 (by positivity)) a3 b3 (by positivity)).trans ?_
    norm_num

/-- **Theorem 11** of multistate.rst, the second statement: there are visits of two states, of two lengths of gap, with two different best answers. -/
theorem two_way_two_best : ∃ g : Fin 2 → Gaps, (∀ j, (g j).Legal) ∧ (g 0).t ≠ (g 1).t ∧
    ∃ l l' : ℝ, l ≠ l' ∧ IsBest g l l ∧ IsBest g l' l' := by
  obtain ⟨p1, p2⟩ := part_mem
  have p0 : 0 < part := by linarith
  obtain ⟨ha, hc⟩ := top_continuous
  have max1 := top1_at
  have max2 := top2_at
  have in1 : ∀ {y}, y ∈ Icc part 1 → y ∈ Icc (0 : ℝ) 1 := fun hy => ⟨p0.le.trans hy.1, hy.2⟩
  have in2 : ∀ {y}, y ∈ Icc 0 part → y ∈ Icc (0 : ℝ) 1 := fun hy => ⟨hy.1, hy.2.trans p2.le⟩
  obtain ⟨t1, -⟩ := far_facts
  -- for a long gap of `10^4` the best is where few move
  have first : top2 10000 < top1 10000 := by
    obtain ⟨y, hy, hy1, -⟩ := max2 10000
    obtain ⟨z, -, hz1, hz⟩ := max1 10000
    have e : max (10000 : ℝ) 1 = 10000 := max_eq_left (by norm_num)
    have up : top2 10000 ≤ 1e-14 := by
      refine hy1.le.trans ?_
      simp only [V, e]; exact W_short hy
    have low : 1e-13 ≤ top1 10000 := by
      refine le_trans ?_ hz1.ge
      refine le_trans ?_ (hz _ W_few.1)
      simp only [V, e]; exact W_few.2
    linarith
  -- for one of `10^20` it is where the visits say next to nothing of each other
  have second : top1 far < top2 far := by
    obtain ⟨y, hy, hy1, -⟩ := max1 far
    obtain ⟨z, -, hz1, hz⟩ := max2 far
    have e : max far 1 = far := max_eq_left (by linarith)
    have low : 4e-18 < top2 far := by
      refine lt_of_lt_of_le ?_ hz1.ge
      exact lt_of_lt_of_le (W_one _) (hz (exp (-1)) ⟨(exp_pos _).le, exp_le_exp.mpr (by norm_num)⟩)
    have up : top1 far ≤ 3e-18 := by
      refine hy1.le.trans ?_
      simp only [V, e]; exact W_long hy
    linarith
  -- for some length between the two are as good
  obtain ⟨τ, hτ, hτ0⟩ : ∃ τ ∈ Icc (10000 : ℝ) far, top1 τ - top2 τ = 0 := by
    have hcont : ContinuousOn (fun τ => top1 τ - top2 τ) (Icc 10000 far) := (ha.sub hc).continuousOn
    have h := intermediate_value_Icc' t1 hcont
    exact h ⟨by linarith, by linarith⟩
  have hτ1 : max τ 1 = τ := max_eq_left (by linarith [hτ.1])
  have hτpos : 0 < τ := by linarith [hτ.1]
  obtain ⟨y₁, hy₁, e₁, m₁⟩ := max1 τ
  obtain ⟨y₂, hy₂, e₂, m₂⟩ := max2 τ
  have heq : V τ y₁ = V τ y₂ := by
    have h1 : top1 τ = V τ y₁ := e₁
    have h2 : top2 τ = V τ y₂ := e₂
    linarith
  -- neither is at `s*`
  obtain ⟨y₃, hy₃, h₃⟩ := W_rises hτ.1
  have hmore : V τ part < V τ y₂ := by
    simp only [V, hτ1] at m₂ ⊢
    exact lt_of_lt_of_le h₃ (m₂ y₃ ⟨hy₃.1.le, hy₃.2.le⟩)
  have g₁ : part < y₁ := lt_of_le_of_ne hy₁.1 fun h => by rw [← h] at heq; linarith
  have g₂ : y₂ < part := lt_of_le_of_ne hy₂.2 fun h => by rw [h] at hmore; exact lt_irrefl _ hmore
  -- and neither at an end
  have hbig : 4e-18 < V τ y₂ := by
    simp only [V, hτ1] at m₂ ⊢
    exact lt_of_lt_of_le (W_one τ) (m₂ (exp (-1)) ⟨(exp_pos _).le, exp_le_exp.mpr (by norm_num)⟩)
  have g₃ : 0 < y₂ := lt_of_le_of_ne hy₂.1 fun h => by
    rw [← h] at hbig
    simp only [V, hτ1, W, zero_rpow hτpos.ne'] at hbig
    norm_num at hbig
  have g₄ : y₁ < 1 := lt_of_le_of_ne hy₁.2 fun h => by
    rw [← heq, h] at hbig
    simp [V, W] at hbig
    linarith
  have hleg := twoLengths_legal hτpos
  have hsame : Same (twoLengths τ) := fun j => by fin_cases j <;> simp [twoLengths]
  -- no rates are more likely than either
  have hall : ∀ l m, 0 ≤ l → 0 ≤ m → lik (twoLengths τ) l m ≤ V τ y₂ := fun l m hl hm => by
    obtain ⟨he, hy, hp⟩ := likAt_of_rates (twoLengths τ) hl hm
    rw [he]
    rcases eq_or_lt_of_le hy.2 with h | h
    · rw [h]
      have : likAt (twoLengths τ) 1 (l / (l + m)) = 0 := by
        rw [likAt, Fin.prod_univ_two]
        simp [twoLengths, Gaps.chance]
      rw [this]; linarith
    · have h1 := (same_half hleg hsame (j₀ := 0) (by simp [twoLengths]) ⟨hy.1.le, h⟩ hp).1
      rw [W_eq τ ⟨hy.1.le, hy.2⟩] at h1
      refine h1.trans ?_
      simp only [V, hτ1] at m₁ m₂ heq ⊢
      rcases le_total part (exp (-(l + m))) with h2 | h2
      · rw [← heq]; exact m₁ _ ⟨h2, hy.2⟩
      · exact m₂ _ ⟨hy.1.le, h2⟩
  have best : ∀ y, 0 < y → y < 1 → V τ y = V τ y₂ → IsBest (twoLengths τ) (-log y / 2) (-log y / 2) := fun y h0 h1 h => by
    have hs : 0 < -log y := by linarith [log_neg h0 h1]
    refine ⟨by linarith, by linarith, fun l m hl hm => (hall l m hl hm).trans (le_of_eq ?_)⟩
    have e1 : lik (twoLengths τ) (-log y / 2) (-log y / 2) = likAt (twoLengths τ) y (1 / 2) := by
      rw [lik, add_halves, neg_neg, exp_log h0]; congr 1
      have hne : log y ≠ 0 := by linarith
      field_simp
    rw [e1, W_eq τ ⟨h0.le, h1.le⟩, ← h]
    simp only [V, hτ1]
  refine ⟨twoLengths τ, hleg, ?_, -log y₁ / 2, -log y₂ / 2, ?_, best y₁ (by linarith) g₄ heq, best y₂ g₃ (by linarith) rfl⟩
  · simp only [twoLengths, Matrix.cons_val_zero, Matrix.cons_val_one]
    linarith [hτ.1]
  · intro h
    have h1 : log y₁ = log y₂ := by linarith
    have := log_injOn_pos (mem_Ioi.mpr (by linarith : 0 < y₁)) (mem_Ioi.mpr g₃) h1
    linarith

end Surpyval.MultistateTwoWay

#print axioms Surpyval.MultistateTwoWay.two_way_two_best
