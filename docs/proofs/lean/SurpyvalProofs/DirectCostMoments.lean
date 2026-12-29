import SurpyvalProofs.DirectCostModel
import SurpyvalProofs.DirectMomentsOne

/-!
# The cost of the moments

Theorem 5 of `docs/proofs/direct_method_its_cost.rst`: the Weibull and the LogLogistic with the mean and the variance of the ages, as programs with their price: two passes over the rows, and then steps that use two
numbers and no age. The steps are those of `DirectMomentsWeibull.lean` and `DirectMomentsLogLogistic.lean`. Beside the operations of `DirectCostModel.lean` the log of the gamma function, its slope, the sine and the cotangent
cost one each.
-/

open Real Set

namespace Surpyval.DirectCost

open Surpyval.DirectMomentsCurve Surpyval.DirectMomentsTangent

noncomputable def logGammaOf (a : ℝ) : Paid ℝ := one (log (Gamma a))
noncomputable def digammaOf (a : ℝ) : Paid ℝ := one (psi a)
noncomputable def sinOf (a : ℝ) : Paid ℝ := one (sin a)
noncomputable def cotOf (a : ℝ) : Paid ℝ := one (cot a)

section Moments

variable {m : ℕ} (x n : Fin m → ℝ)

/-- The mean of the ages, with their counts, and their variance, with their number below it. -/
noncomputable def meanOf : ℝ := (∑ i, n i * x i) / ∑ i, n i
noncomputable def varOf : ℝ := (∑ i, n i * (x i - meanOf x n) ^ 2) / ∑ i, n i

/-- Two passes. -/
noncomputable def moments : Paid (ℝ × ℝ) := do
  let N ← asLook (addUp m fun i => pure (n i))
  let mu ← divide (← addUp m fun i => times (n i) (x i)) N
  let s ← asLook (addUp m fun i => do
    let d ← minus (x i) mu
    times (n i) (← times d d))
  pure (mu, ← divide s N)

lemma moments_spec : (moments x n).val = (meanOf x n, varOf x n) ∧ (moments x n).ops = 7 * m + 2 ∧ (moments x n).looks = 2 := by
  refine ⟨?_, ?_, ?_⟩
  · simp [moments, addUp_val, divide, times, minus, meanOf, varOf, sq]
  · simp [moments, addUp_ops, divide, times, minus]; ring
  · simp [moments, addUp_looks, divide, times, minus]

/-! ## The Weibull -/

/-- One step to the root of `G t = c`, `rc` the root of `c`. -/
noncomputable def weibullStep (rc t : ℝ) : Paid ℝ := do
  let one' ← plus t 1
  let g ← minus (← logGammaOf (← plus 1 (← times 2 t))) (← times 2 (← logGammaOf (← plus 1 t)))
  let r ← rootOf g
  let g1 ← plus (← minus (← digammaOf (← plus t (1 / 2))) (← digammaOf one')) (← times 2 (← logOf 2))
  plus t (← divide (← times (← times 2 r) (← minus rc r)) g1)

noncomputable def weibullSteps (rc : ℝ) : ℕ → ℝ → Paid ℝ
  | 0, t => pure t
  | k + 1, t => do weibullSteps rc k (← weibullStep rc t)

/-- The scale and the shape of a Weibull, from the ages, with `k` steps. -/
noncomputable def weibullFit (k : ℕ) : Paid (ℝ × ℝ) := do
  let mv ← moments x n
  let c ← logOf (← plus 1 (← divide mv.2 (← times mv.1 mv.1)))
  let t0 ← larger (← divide (← rootOf (← times 6 c)) π) (← divide c (← times 2 (← logOf 2)))
  let t ← weibullSteps (← rootOf c) k t0
  pure (← divide mv.1 (← expOf (← logGammaOf (← plus 1 t))), ← divide 1 t)

lemma weibullStep_price (rc t : ℝ) : (weibullStep rc t).ops = 21 ∧ (weibullStep rc t).looks = 0 := by
  constructor <;> simp [weibullStep, plus, times, minus, divide, logGammaOf, digammaOf, rootOf, logOf]

lemma weibullStep_val {c t : ℝ} (ht : 0 < t) : (weibullStep √c t).val = DirectMomentsWeibull.step c t := by
  have d := (weibull_moment_curve.1 t ht).1.deriv
  unfold DirectMomentsWeibull.step
  rw [d]
  simp [weibullStep, plus, times, minus, divide, logGammaOf, digammaOf, rootOf, logOf, G]

lemma weibullSteps_price (rc : ℝ) : ∀ (k : ℕ) (t : ℝ), (weibullSteps rc k t).ops = 21 * k ∧ (weibullSteps rc k t).looks = 0
  | 0, _ => ⟨rfl, rfl⟩
  | k + 1, t => by
    have e : weibullSteps rc (k + 1) t = (weibullStep rc t >>= weibullSteps rc k) := rfl
    rw [e, Paid.bind_ops, Paid.bind_looks, (weibullStep_price rc t).1, (weibullStep_price rc t).2, (weibullSteps_price rc k _).1, (weibullSteps_price rc k _).2]
    exact ⟨by ring, rfl⟩

lemma weibullFit_price (k : ℕ) : (weibullFit x n k).ops = 7 * m + 21 * k + 20 ∧ (weibullFit x n k).looks = 2 := by
  constructor
  · simp [weibullFit, (moments_spec x n).2.1, (weibullSteps_price _ _ _).1, larger, choose, atMost, plus, times, divide, logGammaOf, rootOf, logOf, expOf]; ring
  · simp [weibullFit, (moments_spec x n).2.2, (weibullSteps_price _ _ _).2, larger, choose, atMost, plus, times, divide, logGammaOf, rootOf, logOf, expOf]

/-! ## The LogLogistic -/

/-- One step to the root of `P s = p`. -/
noncomputable def loglogisticStep (p s : ℝ) : Paid ℝ := do
  let r ← rootOf s
  let q ← cotOf r
  let rq ← times r q
  let g ← minus (← minus 1 rq) p
  let g1 ← divide (← minus (← times r (← plus 1 (← times q q))) q) (← times 2 r)
  minus s (← divide g g1)

lemma loglogisticStep_price (p s : ℝ) : (loglogisticStep p s).ops = 13 ∧ (loglogisticStep p s).looks = 0 := by
  constructor <;> simp [loglogisticStep, plus, times, minus, divide, rootOf, cotOf]

/-- The slope of `P` with the cotangent. -/
lemma deriv_P {s : ℝ} (h0 : 0 < s) (h1 : s < π ^ 2) : deriv P s = (√s * (1 + cot √s * cot √s) - cot √s) / (2 * √s) := by
  have r0 : 0 < √s := sqrt_pos.mpr h0
  have rp : √s < π := by rw [sqrt_lt' pi_pos]; exact h1
  have s0 : sin √s ≠ 0 := (sin_pos_of_pos_of_lt_pi r0 rp).ne'
  have dc : HasDerivAt cot (-(1 + cot √s * cot √s)) √s := by
    have : HasDerivAt (fun x => cos x / sin x) ((-sin √s * sin √s - cos √s * cos √s) / sin √s ^ 2) √s := (hasDerivAt_cos _).div (hasDerivAt_sin _) s0
    refine (this.congr_of_eventuallyEq (Filter.Eventually.of_forall fun x => cot_eq_cos_div_sin x)).congr_deriv ?_
    rw [cot_eq_cos_div_sin]; field_simp; ring
  have dr := hasDerivAt_sqrt h0.ne'
  have d : HasDerivAt (fun s => 1 - √s * cot √s) (0 - (1 / (2 * √s) * cot √s + √s * (-(1 + cot √s * cot √s) * (1 / (2 * √s))))) s :=
    (hasDerivAt_const s (1:ℝ)).sub (dr.mul (HasDerivAt.comp s dc dr))
  have e : P =ᶠ[nhds s] fun s => 1 - √s * cot √s := by
    filter_upwards [eventually_gt_nhds h0] with y hy
    unfold P; rw [ite_eq_right hy.ne']
  rw [(d.congr_of_eventuallyEq e).deriv]; field_simp; ring

lemma loglogisticStep_val {p s : ℝ} (h0 : 0 < s) (h1 : s < π ^ 2) : (loglogisticStep p s).val = DirectMomentsLogLogistic.step p s := by
  unfold DirectMomentsLogLogistic.step
  rw [deriv_P h0 h1]
  simp [loglogisticStep, plus, times, minus, divide, rootOf, cotOf, P, h0.ne']

noncomputable def loglogisticSteps (p : ℝ) : ℕ → ℝ → Paid ℝ
  | 0, s => pure s
  | k + 1, s => do loglogisticSteps p k (← loglogisticStep p s)

lemma loglogisticSteps_price (p : ℝ) : ∀ (k : ℕ) (s : ℝ), (loglogisticSteps p k s).ops = 13 * k ∧ (loglogisticSteps p k s).looks = 0
  | 0, _ => ⟨rfl, rfl⟩
  | k + 1, s => by
    have e : loglogisticSteps p (k + 1) s = (loglogisticStep p s >>= loglogisticSteps p k) := rfl
    rw [e, Paid.bind_ops, Paid.bind_looks, (loglogisticStep_price p s).1, (loglogisticStep_price p s).2, (loglogisticSteps_price p k _).1, (loglogisticSteps_price p k _).2]
    exact ⟨by ring, rfl⟩

/-- The scale and the shape of a LogLogistic. -/
noncomputable def loglogisticFit (k : ℕ) : Paid (ℝ × ℝ) := do
  let mv ← moments x n
  let p ← divide mv.2 (← plus (← times mv.1 mv.1) mv.2)
  let a ← times 3 p
  let b ← divide (← times π π) 4
  let s ← loglogisticSteps p k (← choose (← atMost a b) a b)
  let r ← rootOf s
  pure (← divide (← times mv.1 (← sinOf r)) r, ← divide π r)

lemma loglogisticFit_price (k : ℕ) : (loglogisticFit x n k).ops = 7 * m + 13 * k + 15 ∧ (loglogisticFit x n k).looks = 2 := by
  constructor
  · simp [loglogisticFit, (moments_spec x n).2.1, (loglogisticSteps_price _ _ _).1, choose, atMost, plus, times, divide, rootOf, sinOf]; ring
  · simp [loglogisticFit, (moments_spec x n).2.2, (loglogisticSteps_price _ _ _).2, choose, atMost, plus, times, divide, rootOf, sinOf]

/-! ## Theorem 5 -/

variable {x n}

/-- Two different ages above 0 have a mean and a variance above 0. -/
lemma moments_pos (hx : ∀ i, 0 < x i) (hn : ∀ i, 0 < n i) (hdiff : ∃ i j, x i ≠ x j) : 0 < meanOf x n ∧ 0 < varOf x n := by
  obtain ⟨i, j, hij⟩ := hdiff
  have hN : 0 < ∑ i, n i := Finset.sum_pos (fun i _ => hn i) ⟨i, Finset.mem_univ i⟩
  refine ⟨div_pos (Finset.sum_pos (fun i _ => mul_pos (hn i) (hx i)) ⟨i, Finset.mem_univ i⟩) hN, div_pos ?_ hN⟩
  have : ∃ k, x k ≠ meanOf x n := by
    by_contra hcon
    push Not at hcon
    exact hij ((hcon i).trans (hcon j).symm)
  obtain ⟨k, hk⟩ := this
  exact Finset.sum_pos' (fun i _ => mul_nonneg (hn i).le (sq_nonneg _)) ⟨k, Finset.mem_univ k, mul_pos (hn k) (by have := sub_ne_zero.mpr hk; positivity)⟩

/-- How many steps are enough for `ε`. -/
noncomputable def stepsFor (ε : ℝ) : ℕ := ⌈logb 2 (max 1 (log (1 / ε) / log 2))⌉₊

lemma stepsFor_enough {ε : ℝ} (hε : 0 < ε) : (1 / 2 : ℝ) ^ 2 ^ stepsFor ε ≤ ε := by
  have l2 : 0 < log 2 := log_pos (by norm_num)
  have k1 : log (1 / ε) / log 2 ≤ 2 ^ stepsFor ε := by
    have a1 : logb 2 (max 1 (log (1 / ε) / log 2)) ≤ stepsFor ε := Nat.le_ceil _
    rw [logb_le_iff_le_rpow (by norm_num) (by positivity), rpow_natCast] at a1
    exact (le_max_right _ _).trans a1
  rw [div_le_iff₀ l2, one_div, log_inv] at k1
  have a2 : (1 / 2 : ℝ) ^ 2 ^ stepsFor ε = exp (-((2:ℝ) ^ stepsFor ε * log 2)) := by
    rw [← exp_log (show (0:ℝ) < 1 / 2 by norm_num), ← exp_natCast_mul, one_div, log_inv]; push_cast; ring_nf
  rw [a2, ← le_log_iff_exp_le hε]; linarith

lemma square_down {e : ℕ → ℝ} (h0 : ∀ k, 0 ≤ e k) (h1 : e 0 ≤ 1 / 2) (h : ∀ k, e (k + 1) ≤ e k ^ 2) (k : ℕ) : e k ≤ (1 / 2) ^ 2 ^ k := by
  induction k with
  | zero => simpa using h1
  | succ k ih =>
    refine (h k).trans ((pow_le_pow_left₀ (h0 k) ih 2).trans (le_of_eq ?_))
    rw [← pow_mul, pow_succ]

/-- `O(log log (1/ε))`: at most `2 + 1.5 log log (1/ε)` steps for `ε ≤ 1/16`. -/
theorem stepsFor_le {ε : ℝ} (hε : 0 < ε) (hε' : ε ≤ 1 / 16) : (stepsFor ε : ℝ) ≤ 2 + 1.5 * log (log (1 / ε)) := by
  have l2 : (0.6931:ℝ) < log 2 := by linarith [log_two_gt_d9]
  have E0 : 2.7 ≤ log (1 / ε) := by
    have a1 : log 16 ≤ log (1 / ε) := log_le_log (by norm_num) (by rw [le_div_iff₀ hε]; linarith)
    have a2 : log 16 = 4 * log 2 := by rw [show (16:ℝ) = 2 ^ 4 by norm_num, log_pow]; norm_num
    linarith
  have E1 : 0 ≤ log (log (1 / ε)) := log_nonneg (by linarith)
  refine (Nat.ceil_lt_add_one (logb_nonneg (by norm_num) (le_max_left _ _))).le.trans ?_
  have : logb 2 (max 1 (log (1 / ε) / log 2)) ≤ logb 2 (2 * log (1 / ε)) := by
    refine logb_le_logb_of_le (by norm_num) (by positivity) (max_le (by linarith) ?_)
    rw [div_le_iff₀ (by linarith)]; nlinarith
  rw [logb_mul (by norm_num) (by linarith), logb_self_eq_one (by norm_num)] at this
  have k : logb 2 (log (1 / ε)) ≤ 1.5 * log (log (1 / ε)) := by unfold logb; rw [div_le_iff₀ (by linarith)]; nlinarith
  linarith

lemma weibullSteps_val {c : ℝ} (hc : 0 < c) : ∀ (k j : ℕ), (weibullSteps √c k (DirectMomentsWeibull.after c j)).val = DirectMomentsWeibull.after c (j + k)
  | 0, j => rfl
  | k + 1, j => by
    obtain ⟨ts, ⟨t0, -⟩, h0, up, -⟩ := DirectMomentsWeibull.weibull_moment_steps hc
    have pos : 0 < DirectMomentsWeibull.after c j := by
      have : DirectMomentsWeibull.after c 0 ≤ DirectMomentsWeibull.after c j := monotone_nat_of_le_succ up (Nat.zero_le j)
      linarith
    have e : (weibullSteps √c (k + 1) (DirectMomentsWeibull.after c j)).val = (weibullSteps √c k (weibullStep √c (DirectMomentsWeibull.after c j)).val).val := rfl
    rw [e, weibullStep_val pos, show DirectMomentsWeibull.step c (DirectMomentsWeibull.after c j) = DirectMomentsWeibull.after c (j + 1) from
      (Function.iterate_succ_apply' _ _ _).symm, weibullSteps_val hc k (j + 1)]
    congr 1; ring

/-- **Theorem 5, the Weibull.** For ages above 0, not all the same, there is one Weibull with their mean and variance. With `k` steps the program gives a scale and a shape in `7 n + 21 k + 20` operations, two passes over
the rows with them. The shape is not below that of this Weibull, and off by at most `(1/2)^(2^k)` as a share of itself, whatever the ages are: by at most `2.3e-17` with five steps, and by at most `ε` with
`⌈log2 max(1, log(1/ε) / log 2)⌉`. -/
theorem weibull_cost (hx : ∀ i, 0 < x i) (hn : ∀ i, 0 < n i) (hdiff : ∃ i j, x i ≠ x j) :
    ∃ alpha beta, (0 < alpha ∧ 0 < beta ∧ DirectMomentsLaws.Moments (DirectMomentsLaws.law DirectSpacingsFit.Weibull (log alpha) (1 / beta)) (meanOf x n) (varOf x n)) ∧
      (∀ a b, 0 < a → 0 < b → DirectMomentsLaws.Moments (DirectMomentsLaws.law DirectSpacingsFit.Weibull (log a) (1 / b)) (meanOf x n) (varOf x n) → (a, b) = (alpha, beta)) ∧
      (∀ k, (weibullFit x n k).ops = 7 * m + 21 * k + 20 ∧ (weibullFit x n k).looks = 2 ∧ 0 ≤ 1 - beta / (weibullFit x n k).val.2 ∧
        1 - beta / (weibullFit x n k).val.2 ≤ (1 / 2) ^ 2 ^ k ∧ (weibullFit x n k).val.1 = meanOf x n / Gamma (1 + 1 / (weibullFit x n k).val.2)) ∧
      1 - beta / (weibullFit x n 5).val.2 ≤ 2.3e-17 ∧ ∀ ε, 0 < ε → 1 - beta / (weibullFit x n (stepsFor ε)).val.2 ≤ ε := by
  obtain ⟨hm, hv⟩ := moments_pos hx hn hdiff
  obtain ⟨o1, o2, o3⟩ := (DirectMomentsOne.weibull_one_member (meanOf x n) (varOf x n) hv).2 hm
  dsimp only at o1 o2 o3
  set c := log (1 + varOf x n / meanOf x n ^ 2) with hcd
  have hc : 0 < c := log_pos (by linarith [div_pos hv (pow_pos hm 2)])
  obtain ⟨r0, r1, -⟩ := DirectMomentsOne.rootG_spec hc
  obtain ⟨ts, ⟨t0, t1, t2⟩, s0, up, most, sq, e0, -, -, -, -, e5⟩ := DirectMomentsWeibull.weibull_moment_steps hc
  have ets : DirectMomentsOne.rootG c = ts := t2 _ r0 r1
  rw [ets] at o1 o2 o3
  have pos : ∀ k, 0 < DirectMomentsWeibull.after c k := fun k => by
    have : DirectMomentsWeibull.after c 0 ≤ DirectMomentsWeibull.after c k := monotone_nat_of_le_succ up (Nat.zero_le k)
    linarith
  have val : ∀ k, (weibullFit x n k).val = (meanOf x n / Gamma (1 + DirectMomentsWeibull.after c k), 1 / DirectMomentsWeibull.after c k) := fun k => by
    have start : (weibullFit x n k).val = (meanOf x n / exp (log (Gamma (1 + (weibullSteps √c k (DirectMomentsWeibull.after c 0)).val))),
        1 / (weibullSteps √c k (DirectMomentsWeibull.after c 0)).val) := by
      simp only [weibullFit, Paid.bind_val, Paid.pure_val, (moments_spec x n).1, divide, times, plus, logOf, rootOf, expOf, logGammaOf, one_val, larger_val, hcd, pow_two, DirectMomentsWeibull.after,
        Function.iterate_zero, id, DirectMomentsWeibull.start]
      try rfl
    rw [start, weibullSteps_val hc k 0, zero_add, exp_log (Gamma_pos_of_pos (by linarith [pos k]))]
  have share : ∀ k, 1 - (1 / ts) / (weibullFit x n k).val.2 = 1 - DirectMomentsWeibull.after c k / ts := fun k => by
    rw [val]; have := (pos k).ne'; field_simp
  have nn : ∀ k, 0 ≤ 1 - DirectMomentsWeibull.after c k / ts := fun k => by rw [sub_nonneg, div_le_one t0]; exact most k
  have down : ∀ k, 1 - DirectMomentsWeibull.after c k / ts ≤ (1 / 2) ^ 2 ^ k := square_down nn e0 fun k => by
    refine (sq k).trans (div_le_self (sq_nonneg _) ?_)
    have : 0 < DirectMomentsWeibull.after c k / ts := div_pos (pos k) t0
    linarith
  refine ⟨_, _, ⟨o1.1, o1.2, o2⟩, fun a b ha hb h => o3 (a, b) ⟨ha, hb⟩ h, fun k => ⟨(weibullFit_price x n k).1, (weibullFit_price x n k).2, ?_, ?_, ?_⟩, ?_, fun ε hε => ?_⟩
  · rw [share]; exact nn k
  · rw [share]; exact down k
  · rw [val]; simp
  · rw [share]; exact e5
  · rw [share]; exact (down _).trans (stepsFor_enough hε)

lemma loglogisticSteps_val {p : ℝ} (h0 : 0 < p) (h1 : p < 1) : ∀ (k j : ℕ), (loglogisticSteps p k (DirectMomentsLogLogistic.after p j)).val = DirectMomentsLogLogistic.after p (j + k)
  | 0, j => rfl
  | k + 1, j => by
    obtain ⟨ss, ⟨s0, -⟩, down, above, -⟩ := DirectMomentsLogLogistic.loglogistic_moment_steps h0 h1
    have pos : 0 < DirectMomentsLogLogistic.after p j := s0.trans_le (above j)
    have top : DirectMomentsLogLogistic.after p j < π ^ 2 := by
      have a1 : DirectMomentsLogLogistic.after p j ≤ DirectMomentsLogLogistic.after p 0 := antitone_nat_of_succ_le down (Nat.zero_le j)
      have a2 : DirectMomentsLogLogistic.after p 0 ≤ π ^ 2 / 4 := min_le_right _ _
      have := pow_pos pi_pos 2
      linarith
    have e : (loglogisticSteps p (k + 1) (DirectMomentsLogLogistic.after p j)).val = (loglogisticSteps p k (loglogisticStep p (DirectMomentsLogLogistic.after p j)).val).val := rfl
    rw [e, loglogisticStep_val pos top, show DirectMomentsLogLogistic.step p (DirectMomentsLogLogistic.after p j) = DirectMomentsLogLogistic.after p (j + 1) from
      (Function.iterate_succ_apply' _ _ _).symm, loglogisticSteps_val h0 h1 k (j + 1)]
    congr 1; ring

/-- **Theorem 5, the LogLogistic**, by the same words: `7 n + 13 k + 15` operations; the shape is not above that of the one LogLogistic with the mean and the variance of the ages, which is above it by at most a share
`(1/2)^(2^k)`, `1.7e-18` with four steps, and `ε` with as many steps as before. -/
theorem loglogistic_cost (hx : ∀ i, 0 < x i) (hn : ∀ i, 0 < n i) (hdiff : ∃ i j, x i ≠ x j) :
    ∃ alpha beta, (0 < alpha ∧ 0 < beta ∧ DirectMomentsLaws.Moments (DirectMomentsLaws.law DirectSpacingsFit.LogLogistic (log alpha) (1 / beta)) (meanOf x n) (varOf x n)) ∧
      (∀ a b, 0 < a → 0 < b → DirectMomentsLaws.Moments (DirectMomentsLaws.law DirectSpacingsFit.LogLogistic (log a) (1 / b)) (meanOf x n) (varOf x n) → (a, b) = (alpha, beta)) ∧
      (∀ k, (loglogisticFit x n k).ops = 7 * m + 13 * k + 15 ∧ (loglogisticFit x n k).looks = 2 ∧ 0 ≤ beta / (loglogisticFit x n k).val.2 - 1 ∧
        beta / (loglogisticFit x n k).val.2 - 1 ≤ (1 / 2) ^ 2 ^ k ∧
        (loglogisticFit x n k).val.1 = meanOf x n * sin (π / (loglogisticFit x n k).val.2) / (π / (loglogisticFit x n k).val.2)) ∧
      beta / (loglogisticFit x n 4).val.2 - 1 ≤ 1.7e-18 ∧ ∀ ε, 0 < ε → beta / (loglogisticFit x n (stepsFor ε)).val.2 - 1 ≤ ε := by
  obtain ⟨hm, hv⟩ := moments_pos hx hn hdiff
  obtain ⟨o1, o2, o3⟩ := (DirectMomentsOne.loglogistic_one_member (meanOf x n) (varOf x n) hv).2 hm
  dsimp only at o1 o2 o3
  set p := varOf x n / (meanOf x n ^ 2 + varOf x n) with hpd
  have hp0 : 0 < p := by positivity
  have hp1 : p < 1 := by rw [hpd, div_lt_one (by positivity)]; linarith [pow_pos hm 2]
  obtain ⟨r0, r1, r2, -⟩ := DirectMomentsOne.rootP_spec hp0 hp1
  obtain ⟨ss, ⟨t0, t1, t2, t3⟩, down', above, sq, e0, -, -, -, e4⟩ := DirectMomentsLogLogistic.loglogistic_moment_steps hp0 hp1
  have ess : DirectMomentsOne.rootP p = ss := t3 _ r0 r1 r2
  rw [ess] at o1 o2 o3
  have pos : ∀ k, 0 < DirectMomentsLogLogistic.after p k := fun k => t0.trans_le (above k)
  have val : ∀ k, (loglogisticFit x n k).val = (meanOf x n * sin √(DirectMomentsLogLogistic.after p k) / √(DirectMomentsLogLogistic.after p k), π / √(DirectMomentsLogLogistic.after p k)) := fun k => by
    have start : (loglogisticFit x n k).val = (meanOf x n * sin √(loglogisticSteps p k (DirectMomentsLogLogistic.after p 0)).val / √(loglogisticSteps p k (DirectMomentsLogLogistic.after p 0)).val,
        π / √(loglogisticSteps p k (DirectMomentsLogLogistic.after p 0)).val) := by
      have lower : ∀ a b : ℝ, (do choose (← atMost a b) a b : Paid ℝ).val = min a b := fun a b => by
        by_cases h : a ≤ b
        · simp [atMost, choose, h]
        · simp [atMost, choose, h, le_of_not_ge h]
      have e1 : (loglogisticFit x n k).val = (meanOf x n * sin √(loglogisticSteps (varOf x n / (meanOf x n * meanOf x n + varOf x n)) k
          (do choose (← atMost (3 * (varOf x n / (meanOf x n * meanOf x n + varOf x n))) (π * π / 4)) (3 * (varOf x n / (meanOf x n * meanOf x n + varOf x n))) (π * π / 4) : Paid ℝ).val).val /
          √(loglogisticSteps (varOf x n / (meanOf x n * meanOf x n + varOf x n)) k
          (do choose (← atMost (3 * (varOf x n / (meanOf x n * meanOf x n + varOf x n))) (π * π / 4)) (3 * (varOf x n / (meanOf x n * meanOf x n + varOf x n))) (π * π / 4) : Paid ℝ).val).val,
          π / √(loglogisticSteps (varOf x n / (meanOf x n * meanOf x n + varOf x n)) k
          (do choose (← atMost (3 * (varOf x n / (meanOf x n * meanOf x n + varOf x n))) (π * π / 4)) (3 * (varOf x n / (meanOf x n * meanOf x n + varOf x n))) (π * π / 4) : Paid ℝ).val).val) := by
        simp only [loglogisticFit, Paid.bind_val, Paid.pure_val, (moments_spec x n).1, divide, times, plus, rootOf, sinOf, one_val]
      rw [e1, lower, ← pow_two, ← pow_two, ← hpd]; rfl
    rw [start, loglogisticSteps_val hp0 hp1 k 0, zero_add]
  have share : ∀ k, π / √ss / (loglogisticFit x n k).val.2 - 1 = √(DirectMomentsLogLogistic.after p k / ss) - 1 := fun k => by
    rw [val, Real.sqrt_div (pos k).le]
    have a1 := (sqrt_pos.mpr (pos k)).ne'
    have a2 := (sqrt_pos.mpr t0).ne'
    have := pi_pos.ne'
    field_simp
  have ge1 : ∀ k, 1 ≤ DirectMomentsLogLogistic.after p k / ss := fun k => (one_le_div t0).mpr (above k)
  have less : ∀ k, √(DirectMomentsLogLogistic.after p k / ss) - 1 ≤ DirectMomentsLogLogistic.after p k / ss - 1 := fun k => by
    have : √(DirectMomentsLogLogistic.after p k / ss) ≤ DirectMomentsLogLogistic.after p k / ss := by
      rw [Real.sqrt_le_left (by linarith [ge1 k])]; nlinarith [ge1 k]
    linarith
  have down : ∀ k, DirectMomentsLogLogistic.after p k / ss - 1 ≤ (1 / 2) ^ 2 ^ k := square_down (fun k => by linarith [ge1 k]) (by linarith) fun k =>
    (sq k).trans (div_le_self (sq_nonneg _) (by norm_num))
  refine ⟨_, _, ⟨o1.1, o1.2, o2⟩, fun a b ha hb h => o3 (a, b) ⟨ha, hb⟩ h, fun k => ⟨(loglogisticFit_price x n k).1, (loglogisticFit_price x n k).2, ?_, ?_, ?_⟩, ?_, fun ε hε => ?_⟩
  · rw [share, sub_nonneg, Real.one_le_sqrt]; exact ge1 k
  · rw [share]; exact (less k).trans (down k)
  · rw [val]; dsimp only
    have := pi_pos.ne'
    have a1 := (sqrt_pos.mpr (pos k)).ne'
    rw [show π / (π / √(DirectMomentsLogLogistic.after p k)) = √(DirectMomentsLogLogistic.after p k) by field_simp]
  · rw [share]; exact (less 4).trans e4
  · rw [share]; exact (less _).trans ((down _).trans (stepsFor_enough hε))

end Moments

end Surpyval.DirectCost

#print axioms Surpyval.DirectCost.weibull_cost
#print axioms Surpyval.DirectCost.loglogistic_cost
#print axioms Surpyval.DirectCost.stepsFor_le
