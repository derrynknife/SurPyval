import SurpyvalProofs.TruncatedLimitsReached
import SurpyvalProofs.GeneralBest

/-!
# Data with many peaks

**Theorem 10** of `docs/proofs/truncated.rst`: `logistic_many_peaks`, `logistic_two_highest`. For the Logistic what a failure in the middle of a window of the length 2 adds, and one a quarter after the start of a window without an end, can be written out
(`middle_add`, `after_add`); the page's limits for windows far apart are bounds here.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedManyPeaks

open TruncatedDefinitions TruncatedFour

/-- `E a`: what a failure in the middle of a window adds with the mode far away. -/
noncomputable def away (a : ℝ) : ℝ := log (a / (2 * sinh a))

/-- `2 (cosh a - 1)`. -/
noncomputable def lift (a : ℝ) : ℝ := 2 * (cosh a - 1)

lemma lift_pos {a : ℝ} (ha : 0 < a) : 0 < lift a := by have := one_lt_cosh.mpr ha.ne'; unfold lift; linarith

lemma logistic_f (z : ℝ) : logistic.f z = exp (-z) / (1 + exp (-z)) ^ 2 := rfl
lemma logistic_F (z : ℝ) : logistic.F z = 1 / (1 + exp (-z)) := rfl

lemma f_le (z : ℝ) : logistic.f z ≤ 1 / 4 ∧ logistic.f z ≤ exp (-z) ∧ logistic.f z ≤ exp z := by
  have e := exp_pos (-z)
  rw [logistic_f]
  refine ⟨?_, ?_, ?_⟩
  · rw [div_le_div_iff₀ (by positivity) (by norm_num)]; nlinarith [sq_nonneg (exp (-z) - 1)]
  · rw [div_le_iff₀ (by positivity)]; nlinarith [mul_pos e e]
  · rw [div_le_iff₀ (by positivity)]
    have : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
    nlinarith [exp_pos z, mul_pos e e]

/-- **In the middle of a window of the length 2.** -/
lemma middle_add {a : ℝ} (ha : 0 < a) (b c n : ℝ) : logistic.add a b ⟨.at c, ((c - 1 : ℝ) : EReal), ((c + 1 : ℝ) : EReal), n⟩ = n * (away a + log (1 + lift a * logistic.f (a * c + b))) := by
  set z := a * c + b with hz
  set w := exp (-z) with hw
  have w0 : 0 < w := exp_pos _
  have s0 : 0 < sinh a := sinh_pos_iff.mpr ha
  have e1 : exp (-(a * (c + 1) + b)) = w * exp (-a) := by rw [hw, hz, ← exp_add]; congr 1; ring
  have e2 : exp (-(a * (c - 1) + b)) = w * exp a := by rw [hw, hz, ← exp_add]; congr 1; ring
  have aa : exp a * exp (-a) = 1 := by rw [← exp_add]; simp
  have p1 : 0 < 1 + w * exp (-a) := by positivity
  have p2 : 0 < 1 + w * exp a := by positivity
  have win : logistic.chance a b ((c - 1 : ℝ) : EReal) ((c + 1 : ℝ) : EReal) = w * (2 * sinh a) / ((1 + w * exp (-a)) * (1 + w * exp a)) := by
    unfold Law.chance
    rw [Law.upTo_coe, Law.upTo_coe, logistic_F, logistic_F, e1, e2, sinh_eq]; field_simp; ring
  have num : (1 + w * exp (-a)) * (1 + w * exp a) = (1 + w) ^ 2 * (1 + lift a * logistic.f z) := by
    rw [logistic_f, ← hw, lift, cosh_eq]; field_simp; linear_combination (w ^ 2) * aa
  have f0 := logistic.pos z
  have l0 : 0 < 1 + lift a * logistic.f z := by have := mul_pos (lift_pos ha) f0; linarith
  unfold Law.add
  simp only [Law.seen, Law.dens]
  rw [← hz, win, num]
  generalize 1 + lift a * logistic.f z = G at l0 ⊢
  rw [logistic_f, ← hw]
  congr 1
  rw [← log_div (by positivity) (by positivity), away, ← log_mul (by positivity) l0.ne']
  congr 1
  field_simp

/-- **A quarter after the start `P` of a window without an end.** -/
lemma after_add {a : ℝ} (ha : 0 < a) (b P n : ℝ) :
    logistic.add a b ⟨.at (P + 1 / 4), (P : EReal), ⊤, n⟩ = n * (log a - a / 4 + log ((1 + exp (-(a * P + b))) / (1 + exp (-(a * P + b)) * exp (-(a / 4))) ^ 2)) := by
  set w := exp (-(a * P + b)) with hw
  have w0 : 0 < w := exp_pos _
  have e1 : exp (-(a * (P + 1 / 4) + b)) = w * exp (-(a / 4)) := by rw [hw, ← exp_add]; congr 1; ring
  have q := exp_pos (-(a / 4))
  have win : logistic.chance a b (P : EReal) ⊤ = w / (1 + w) := by
    unfold Law.chance
    rw [Law.upTo_coe, logistic_F, ← hw, show logistic.upTo a b ⊤ = 1 from rfl]; field_simp; ring
  unfold Law.add
  simp only [Law.seen, Law.dens]
  rw [win, logistic_f, e1]
  congr 1
  have e2 : -(a / 4) = log (exp (-(a / 4))) := (log_exp _).symm
  rw [sub_eq_add_neg (log a), e2, ← log_mul ha.ne' q.ne', ← log_div (by positivity) (by positivity), ← log_mul (by positivity) (by positivity), log_exp]
  congr 1
  field_simp

/-- What the second does with the mode `m`: next to nothing. -/
lemma after_small {a w : ℝ} (ha : 0 < a) (hw : 0 < w) : -w ≤ log ((1 + w) / (1 + w * exp (-(a / 4))) ^ 2) ∧ log ((1 + w) / (1 + w * exp (-(a / 4))) ^ 2) ≤ w := by
  have q := exp_pos (-(a / 4))
  have q1 : exp (-(a / 4)) ≤ 1 := exp_le_one_iff.mpr (by linarith)
  have s : 1 + w * exp (-(a / 4)) ≤ 1 + w := by nlinarith
  constructor
  · rw [← log_exp (-w)]
    refine log_le_log (exp_pos _) ?_
    have h1 : (1 + w)⁻¹ ≤ (1 + w) / (1 + w * exp (-(a / 4))) ^ 2 := by
      rw [inv_eq_one_div, div_le_div_iff₀ (by positivity) (by positivity)]
      have : (1 + w * exp (-(a / 4))) ^ 2 ≤ (1 + w) ^ 2 := by gcongr
      nlinarith
    refine le_trans ?_ h1
    rw [exp_neg]; exact inv_anti₀ (by positivity) (by linarith [add_one_le_exp w])
  · have h1 : (1 + w) / (1 + w * exp (-(a / 4))) ^ 2 ≤ 1 + w := by
      refine div_le_self (by positivity) (one_le_pow₀ (by nlinarith [mul_pos hw q]))
    have := log_le_sub_one_of_pos (show 0 < (1 + w) / (1 + w * exp (-(a / 4))) ^ 2 by positivity)
    linarith

/-- `log a - a / 4`, highest at 4. -/
noncomputable def keen (a : ℝ) : ℝ := log a - a / 4

lemma keen_lt {a : ℝ} (ha : 0 < a) (h : a ≠ 4) : keen a < keen 4 := by
  have := log_lt_sub_one_of_pos (show 0 < a / 4 by positivity) (fun e => h (by linarith))
  rw [log_div ha.ne' (by norm_num)] at this
  unfold keen; linarith

lemma away_cont {a : ℝ} (ha : 0 < a) : ContinuousAt away a := by
  have s : sinh a ≠ 0 := (sinh_pos_iff.mpr ha).ne'
  have p := sinh_pos_iff.mpr ha
  unfold away
  exact ContinuousAt.log (ContinuousAt.div continuousAt_id (continuous_const.mul continuous_sinh).continuousAt (mul_pos two_pos p).ne') (div_pos ha (mul_pos two_pos p)).ne'

lemma lift_mono {a b : ℝ} (ha : 0 ≤ a) (h : a ≤ b) : lift a ≤ lift b := by
  have := cosh_le_cosh.mpr (show |a| ≤ |b| by rwa [abs_of_nonneg ha, abs_of_nonneg (ha.trans h)]); unfold lift; linarith

/-! ## Many peaks -/

/-- `K` failures, each in the middle of a window of the length 2, `Δ` apart, and a weight `N` of failures in a window without an end. -/
noncomputable def farRows (K : ℕ) (Δ N : ℝ) : Fin K ⊕ Unit → LineRow
  | .inl j => ⟨.at (((j : ℕ) + 1) * Δ), ((((j : ℕ) + 1) * Δ - 1 : ℝ) : EReal), ((((j : ℕ) + 1) * Δ + 1 : ℝ) : EReal), 1⟩
  | .inr _ => ⟨.at ((K + 1) * Δ + 1 / 4), (((K + 1) * Δ : ℝ) : EReal), ⊤, N⟩

lemma farRows_legal (K : ℕ) (Δ : ℝ) {N : ℝ} (hN : 0 < N) (i) : (farRows K Δ N i).Legal := by
  rcases i with j | j
  · exact ⟨one_pos, EReal.coe_lt_coe_iff.mpr (by linarith), EReal.coe_le_coe_iff.mpr (by linarith)⟩
  · exact ⟨hN, EReal.coe_lt_coe_iff.mpr (by linarith), le_top⟩

/-- The whole, with the mode `m`. -/
lemma farRows_lik (K : ℕ) (Δ N : ℝ) {a : ℝ} (ha : 0 < a) (m : ℝ) : logistic.lik (farRows K Δ N) a (-(a * m)) =
    K * away a + ∑ j : Fin K, log (1 + lift a * logistic.f (a * (((j : ℕ) + 1) * Δ - m))) +
      N * (keen a + log ((1 + exp (-(a * ((K + 1) * Δ - m)))) / (1 + exp (-(a * ((K + 1) * Δ - m))) * exp (-(a / 4))) ^ 2)) := by
  unfold Law.lik
  rw [Fintype.sum_sum_type]
  simp only [farRows, middle_add ha, after_add ha, one_mul, Finset.univ_unique, Finset.sum_singleton]
  rw [Finset.sum_add_distrib, Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
  have e : ∀ c : ℝ, a * c + -(a * m) = a * (c - m) := fun c => by ring
  simp only [e, keen]

/-- **Theorem 10** of truncated.rst, its first half. For every `K` there are data, exact failures seen through windows, on which the Logistic's likelihood has `K` peaks, as the page finds them: there are `K` rectangles of `a` and the mode `m`, no two of which meet, and in each
a point `(a, m)` inside that is the highest of the rectangle, the whole border being lower. So it is a highest point of all near it. -/
theorem logistic_many_peaks (K : ℕ) : ∃ (ι : Type) (_ : Fintype ι) (D : ι → LineRow), (∀ i, (D i).Legal) ∧ (∀ i, ∃ y, (D i).seen = .at y) ∧
    ∃ (ε S : ℝ) (c a m : Fin K → ℝ), (∀ i j, i ≠ j → 2 * S < |c i - c j|) ∧ ∀ j, 0 < a j ∧ |a j - 4| < ε ∧ |m j - c j| < S ∧
      (∀ a' m', |a' - 4| ≤ ε → |m' - c j| ≤ S → logistic.lik D a' (-(a' * m')) ≤ logistic.lik D (a j) (-(a j * m j)) ∧
        (|a' - 4| = ε ∨ |m' - c j| = S → logistic.lik D a' (-(a' * m')) < logistic.lik D (a j) (-(a j * m j)))) ∧
      IsLocalMax (fun q : ℝ × ℝ => logistic.lik D q.1 q.2) (a j, -(a j * m j)) := by
  rcases K.eq_zero_or_pos with rfl | hK
  · exact ⟨Fin 0, inferInstance, Fin.elim0, fun i => i.elim0, fun i => i.elim0, 1, 1, Fin.elim0, Fin.elim0, Fin.elim0, fun i => i.elim0, fun i => i.elim0⟩
  have K0 : (0 : ℝ) < K := Nat.cast_pos.mpr hK
  -- what the window at the mode adds
  set L := log (1 + lift 4 / 4) with hL
  have L0 : 0 < L := log_pos (by have := lift_pos (show (0 : ℝ) < 4 by norm_num); linarith)
  have C0 : 0 < lift 5 := lift_pos (by norm_num)
  set L1 := log (1 + lift 5 / 4) with hL1
  have L10 : 0 < L1 := log_pos (by linarith)
  -- a width in `a`, in which `E` changes little
  obtain ⟨ε, ε0, ε1, hE⟩ : ∃ ε, 0 < ε ∧ ε ≤ 1 ∧ ∀ a, |a - 4| ≤ ε → away a ≤ away 4 + L / (4 * K) := by
    obtain ⟨ε, ε0, h⟩ := Metric.continuousAt_iff.mp (away_cont (show (0 : ℝ) < 4 by norm_num)) (L / (4 * K)) (by positivity)
    refine ⟨min (ε / 2) 1, by positivity, min_le_right _ _, fun a ha => ?_⟩
    have := h (show dist a 4 < ε by rw [Real.dist_eq]; exact ha.trans_lt ((min_le_left _ _).trans_lt (by linarith)))
    rw [Real.dist_eq] at this; linarith [(abs_lt.mp this).2]
  -- a width in the mode, at which the window adds little
  obtain ⟨S, S0, hS⟩ : ∃ S, 0 < S ∧ lift 5 * exp (-(3 * S)) ≤ L / 4 := by
    have := (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop (show (0 : ℝ) < 3 by norm_num))).const_mul (lift 5)
    rw [mul_zero] at this
    obtain ⟨S, h1, h2⟩ := ((this.eventually (ge_mem_nhds (show 0 < L / 4 by positivity))).and (eventually_gt_atTop 0)).exists
    exact ⟨S, h2, h1⟩
  -- enough failures after the last window
  obtain ⟨N, N0, hN1, hN2⟩ : ∃ N : ℝ, 0 < N ∧ L1 + L ≤ N * (keen 4 - keen (4 - ε)) ∧ L1 + L ≤ N * (keen 4 - keen (4 + ε)) := by
    have g1 := sub_pos.mpr (keen_lt (show 0 < 4 - ε by linarith) (by linarith))
    have g2 := sub_pos.mpr (keen_lt (show 0 < 4 + ε by linarith) (by linarith))
    refine ⟨max ((L1 + L) / (keen 4 - keen (4 - ε))) ((L1 + L) / (keen 4 - keen (4 + ε))), lt_max_of_lt_left (by positivity), ?_, ?_⟩
    · rw [← div_le_iff₀ g1]; exact le_max_left _ _
    · rw [← div_le_iff₀ g2]; exact le_max_right _ _
  -- windows far apart
  obtain ⟨Δ, hΔS, hΔ1, hΔ2⟩ : ∃ Δ, 2 * S < Δ ∧ K * (lift 5 * exp (-(3 * (Δ - S)))) ≤ L / 8 ∧ N * exp (-(3 * (Δ - S))) ≤ L / 16 := by
    have l : Tendsto (fun Δ : ℝ => exp (-(3 * (Δ - S)))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_atTop_add_const_right _ (-S) tendsto_id).const_mul_atTop (show (0 : ℝ) < 3 by norm_num))
    have l1 := (l.const_mul (lift 5)).const_mul (K : ℝ)
    have l2 := l.const_mul N
    rw [mul_zero, mul_zero] at l1; rw [mul_zero] at l2
    obtain ⟨Δ, h1, h2, h3⟩ := ((eventually_gt_atTop (2 * S)).and ((l1.eventually (ge_mem_nhds (show 0 < L / 8 by positivity))).and (l2.eventually (ge_mem_nhds (show 0 < L / 16 by positivity))))).exists
    exact ⟨Δ, h1, h2, h3⟩
  have Δ0 : 0 < Δ := by linarith
  let D := farRows K Δ N
  let mid : Fin K → ℝ := fun j => ((j : ℕ) + 1) * Δ
  let f : ℝ → ℝ → ℝ := fun a m => logistic.lik D a (-(a * m))
  -- windows other than the one at the mode, and the last one, are far off
  have far : ∀ (j i : Fin K) (m : ℝ), i ≠ j → |m - mid j| ≤ S → Δ - S ≤ |mid i - m| := fun j i m hij hm => by
    have h1 : Δ ≤ |mid i - mid j| := by
      have e : mid i - mid j = ((i : ℕ) - (j : ℕ) : ℝ) * Δ := by simp only [mid]; ring
      rw [e, abs_mul, abs_of_pos Δ0]
      have : (1 : ℝ) ≤ |((i : ℕ) : ℝ) - ((j : ℕ) : ℝ)| := by
        have h : ((i : ℕ) : ℤ) - ((j : ℕ) : ℤ) ≠ 0 := by intro h; exact hij (Fin.ext (by omega))
        have := Int.one_le_abs h
        exact_mod_cast this
      nlinarith
    have h2 := abs_sub_abs_le_abs_sub (mid i - mid j) (m - mid j)
    rw [sub_sub_sub_cancel_right] at h2; linarith
  have last : ∀ (j : Fin K) (m : ℝ), |m - mid j| ≤ S → Δ - S ≤ (K + 1) * Δ - m := fun j m hm => by
    have h1 := (abs_le.mp hm).2
    have h2 : mid j ≤ K * Δ := by
      have : ((j : ℕ) : ℝ) + 1 ≤ K := by exact_mod_cast j.2
      simp only [mid]; gcongr
    linarith
  have fsmall : ∀ a z : ℝ, 3 ≤ a → 0 ≤ |z| → ∀ R, 0 ≤ R → R ≤ |z| → logistic.f (a * z) ≤ exp (-(3 * R)) := fun a z ha _ R R0 hR => by
    have h1 : 3 * R ≤ |a * z| := by rw [abs_mul, abs_of_pos (by linarith)]; nlinarith
    rcases le_total 0 (a * z) with h | h
    · rw [abs_of_nonneg h] at h1; exact (f_le _).2.1.trans (exp_le_exp.mpr (by linarith))
    · rw [abs_of_nonpos h] at h1; exact (f_le _).2.2.trans (exp_le_exp.mpr (by linarith))
  have log_small : ∀ a z, 3 ≤ a → a ≤ 5 → log (1 + lift a * logistic.f z) ≤ lift 5 * logistic.f z := fun a z h3 h5 => by
    have p := mul_pos (lift_pos (show 0 < a by linarith)) (logistic.pos z)
    have := log_le_sub_one_of_pos (show 0 < 1 + lift a * logistic.f z by linarith)
    have := mul_le_mul_of_nonneg_right (lift_mono (by linarith) h5) (logistic.pos z).le
    linarith
  have log_pos' : ∀ a z, 3 ≤ a → 0 ≤ log (1 + lift a * logistic.f z) := fun a z h3 => log_nonneg (by have := mul_pos (lift_pos (show 0 < a by linarith)) (logistic.pos z); linarith)
  -- a ceiling with the mode at most `S` from the window `j`
  have ceil : ∀ (j : Fin K) (a m : ℝ), |a - 4| ≤ ε → |m - mid j| ≤ S → f a m ≤ K * away 4 + L / 4 + log (1 + lift a * logistic.f (a * (mid j - m))) + L / 8 + N * keen a + L / 16 := fun j a m ha hm => by
    have a3 : 3 ≤ a := by have := (abs_le.mp ha).1; linarith
    have a5 : a ≤ 5 := by have := (abs_le.mp ha).2; linarith
    simp only [f, D]
    rw [farRows_lik K Δ N (by linarith) m]
    have w0 := exp_pos (-(a * ((K + 1) * Δ - m)))
    have w1 : exp (-(a * ((K + 1) * Δ - m))) ≤ exp (-(3 * (Δ - S))) := exp_le_exp.mpr (by have := last j m hm; nlinarith)
    have up := (after_small (a := a) (by linarith) w0).2
    have s : ∑ i : Fin K, log (1 + lift a * logistic.f (a * (((i : ℕ) + 1) * Δ - m))) ≤ log (1 + lift a * logistic.f (a * (mid j - m))) + L / 8 := by
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
      refine add_le_add le_rfl ((Finset.sum_le_sum (g := fun _ => lift 5 * exp (-(3 * (Δ - S)))) fun i hi => ?_).trans ?_)
      · exact (log_small a _ a3 a5).trans (mul_le_mul_of_nonneg_left (fsmall a _ a3 (abs_nonneg _) _ (by linarith) (far j i m (Finset.ne_of_mem_erase hi) hm)) C0.le)
      · rw [Finset.sum_const, nsmul_eq_mul]
        refine le_trans (mul_le_mul_of_nonneg_right ?_ (by positivity)) hΔ1
        have := Finset.card_le_univ (Finset.univ.erase j); rw [Fintype.card_fin] at this; exact_mod_cast this
    have e1 : (K : ℝ) * away a ≤ K * away 4 + L / 4 := by
      have := mul_le_mul_of_nonneg_left (hE a ha) K0.le
      have e : (K : ℝ) * (away 4 + L / (4 * K)) = K * away 4 + L / 4 := by field_simp
      linarith
    have e2 : N * (keen a + log ((1 + exp (-(a * ((K + 1) * Δ - m)))) / (1 + exp (-(a * ((K + 1) * Δ - m))) * exp (-(a / 4))) ^ 2)) ≤ N * keen a + L / 16 := by
      have := mul_le_mul_of_nonneg_left (up.trans w1) N0.le; linarith
    linarith
  -- and a floor in the middle
  have floor : ∀ j : Fin K, K * away 4 + L + N * keen 4 - L / 16 ≤ f 4 (mid j) := fun j => by
    simp only [f, D]
    rw [farRows_lik K Δ N (by norm_num) (mid j)]
    have w0 := exp_pos (-(4 * ((K + 1) * Δ - mid j)))
    have w1 : exp (-(4 * ((K + 1) * Δ - mid j))) ≤ exp (-(3 * (Δ - S))) := exp_le_exp.mpr (by have := last j (mid j) (by simpa using S0.le); nlinarith)
    have low := (after_small (a := 4) (by norm_num) w0).1
    have s : L ≤ ∑ i : Fin K, log (1 + lift 4 * logistic.f (4 * (((i : ℕ) + 1) * Δ - mid j))) := by
      have one := Finset.single_le_sum (f := fun i : Fin K => log (1 + lift 4 * logistic.f (4 * (((i : ℕ) + 1) * Δ - mid j)))) (fun i _ => log_pos' 4 _ (by norm_num)) (Finset.mem_univ j)
      refine le_trans (le_of_eq ?_) one
      have : logistic.f 0 = 1 / 4 := by rw [logistic_f]; norm_num
      simp only [mid, sub_self, mul_zero, this]; rw [hL]; congr 1; ring
    have := mul_le_mul_of_nonneg_left ((neg_le_neg w1).trans low) N0.le
    linarith
  -- the border is lower than that
  have border : ∀ (j : Fin K) (a m : ℝ), |a - 4| ≤ ε → |m - mid j| ≤ S → (|a - 4| = ε ∨ |m - mid j| = S) → f a m < f 4 (mid j) := fun j a m ha hm hb => by
    have best := floor j
    have cl := ceil j a m ha hm
    have a3 : 3 ≤ a := by have := (abs_le.mp ha).1; linarith
    have a5 : a ≤ 5 := by have := (abs_le.mp ha).2; linarith
    rcases hb with e | e
    · -- on the sides `a = 4 ± ε`
      have g : log (1 + lift a * logistic.f (a * (mid j - m))) ≤ L1 := by
        refine log_le_log (by have := mul_pos (lift_pos (show 0 < a by linarith)) (logistic.pos (a * (mid j - m))); linarith) ?_
        have := mul_le_mul (lift_mono (by linarith) a5) (f_le (a * (mid j - m))).1 (logistic.pos _).le C0.le
        linarith
      have k : L1 + L ≤ N * (keen 4 - keen a) := by
        rcases abs_eq ε0.le |>.mp e with e | e
        · rw [show a = 4 + ε by linarith]; exact hN2
        · rw [show a = 4 - ε by linarith]; exact hN1
      linarith
    · -- on the sides at `S` from the middle
      have g : log (1 + lift a * logistic.f (a * (mid j - m))) ≤ L / 4 :=
        (log_small a _ a3 a5).trans ((mul_le_mul_of_nonneg_left (fsmall a _ a3 (abs_nonneg _) S S0.le (by rw [abs_sub_comm]; exact e.ge)) C0.le).trans hS)
      have k : keen a ≤ keen 4 := by
        by_cases h : a = 4
        · rw [h]
        · exact (keen_lt (by linarith) h).le
      have := mul_le_mul_of_nonneg_left k N0.le
      linarith
  -- the highest point of each rectangle is inside it
  have top : ∀ j : Fin K, ∃ a m, |a - 4| < ε ∧ |m - mid j| < S ∧ ∀ a' m', |a' - 4| ≤ ε → |m' - mid j| ≤ S → f a' m' ≤ f a m := fun j => by
    have cont : ContinuousOn (fun q : ℝ × ℝ => f q.1 q.2) (Icc (4 - ε) (4 + ε) ×ˢ Icc (mid j - S) (mid j + S)) := by
      have c := continuousOn_lik logistic (D := D) (farRows_legal K Δ N0)
      refine c.comp (f := fun q : ℝ × ℝ => (q.1, -(q.1 * q.2))) (by fun_prop) fun q hq => ?_
      have := hq.1.1; exact (show 0 < q.1 by linarith)
    have hne : (Icc (4 - ε) (4 + ε) ×ˢ Icc (mid j - S) (mid j + S)).Nonempty := ⟨(4, mid j), ⟨by linarith, by linarith⟩, by linarith, by linarith⟩
    obtain ⟨⟨a, m⟩, ⟨h1, h2⟩, hmax⟩ := (isCompact_Icc.prod isCompact_Icc).exists_isMaxOn hne cont
    rw [isMaxOn_iff] at hmax
    have ha : |a - 4| ≤ ε := abs_le.mpr ⟨by linarith [h1.1], by linarith [h1.2]⟩
    have hm : |m - mid j| ≤ S := abs_le.mpr ⟨by linarith [h2.1], by linarith [h2.2]⟩
    have best : f 4 (mid j) ≤ f a m := hmax (4, mid j) ⟨⟨by linarith, by linarith⟩, by linarith, by linarith⟩
    exact ⟨a, m, lt_of_le_of_ne ha fun e => absurd (border j a m ha hm (.inl e)) (not_lt.mpr best), lt_of_le_of_ne hm fun e => absurd (border j a m ha hm (.inr e)) (not_lt.mpr best),
      fun a' m' h1' h2' => hmax (a', m') ⟨⟨by linarith [(abs_le.mp h1').1], by linarith [(abs_le.mp h1').2]⟩, by linarith [(abs_le.mp h2').1], by linarith [(abs_le.mp h2').2]⟩⟩
  choose a m ha hm hmax using top
  have a0 : ∀ j, 0 < a j := fun j => by have := (abs_lt.mp (ha j)).1; linarith
  refine ⟨Fin K ⊕ Unit, inferInstance, D, farRows_legal K Δ N0, ?_, ε, S, mid, a, m, fun i j hij => ?_, fun j => ⟨a0 j, ha j, hm j, fun a' m' h1 h2 => ⟨hmax j a' m' h1 h2, fun h3 => ?_⟩, ?_⟩⟩
  · rintro (j | j)
    exacts [⟨_, rfl⟩, ⟨_, rfl⟩]
  · have h1 := far j i (mid j + S) hij (by rw [add_sub_cancel_left, abs_of_pos S0])
    have h2 := far j i (mid j) hij (by simpa using S0.le)
    have h3 : Δ ≤ |mid i - mid j| := by
      have := far j i (mid j - S) hij (by rw [sub_sub_cancel_left, abs_neg, abs_of_pos S0])
      rcases abs_cases (mid i - mid j) with h | h <;> rcases abs_cases (mid i - (mid j + S)) with h' | h' <;> rcases abs_cases (mid i - (mid j - S)) with h'' | h'' <;> linarith [h.1, h'.1, h''.1, h.2, h'.2, h''.2]
    linarith
  · exact (border j a' m' h1 h2 h3).trans_le (hmax j 4 (mid j) (by simpa using ε0.le) (by simpa using S0.le))
  · have near : ∀ᶠ q : ℝ × ℝ in 𝓝 (a j, -(a j * m j)), 0 < q.1 ∧ |q.1 - 4| < ε ∧ |-(q.2 / q.1) - mid j| < S := by
      have c1 : ContinuousAt (fun q : ℝ × ℝ => q.1) (a j, -(a j * m j)) := continuousAt_fst
      have c2 : ContinuousAt (fun q : ℝ × ℝ => |q.1 - 4|) (a j, -(a j * m j)) := by fun_prop
      have c3 : ContinuousAt (fun q : ℝ × ℝ => |-(q.2 / q.1) - mid j|) (a j, -(a j * m j)) := by
        have := (a0 j).ne'
        exact (((continuousAt_snd.div continuousAt_fst this).neg).sub continuousAt_const).abs
      refine (c1.eventually (lt_mem_nhds (a0 j))).and ((c2.eventually (gt_mem_nhds (ha j))).and (c3.eventually (gt_mem_nhds ?_)))
      have : -(-(a j * m j) / a j) = m j := by have := (a0 j).ne'; field_simp
      simp only [this]; exact hm j
    filter_upwards [near] with q ⟨q0, q1, q2⟩
    have := hmax j q.1 (-(q.2 / q.1)) q1.le q2.le
    simp only [f] at this
    have e : -(q.1 * -(q.2 / q.1)) = q.2 := by field_simp
    rwa [e] at this

end Surpyval.TruncatedManyPeaks

#print axioms Surpyval.TruncatedManyPeaks.logistic_many_peaks
