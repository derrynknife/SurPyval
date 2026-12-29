import SurpyvalProofs.TruncatedManyPeaks

/-!
# Two highest points

**Theorem 10** of `docs/proofs/truncated.rst`, its second half: `logistic_two_highest`. The data are their own mirror image, and no member with its mode in the middle is a highest one.
-/

open Real Set Filter Topology

namespace Surpyval.TruncatedTwoHighest

open TruncatedDefinitions TruncatedManyPeaks TruncatedFour

lemma f_even (z : ℝ) : logistic.f (-z) = logistic.f z := by
  have e : exp z * exp (-z) = 1 := by rw [← exp_add]; simp
  have a := exp_pos z; have b := exp_pos (-z)
  rw [logistic_f, logistic_f, neg_neg, div_eq_div_iff (by positivity) (by positivity)]
  have h : exp z = (exp (-z))⁻¹ := by rw [exp_neg, inv_inv]
  rw [h]; field_simp; ring

/-- `E a` and what the window at the mode adds are at most `a / 4` together. -/
lemma both_small {a : ℝ} (ha : 0 < a) : away a + log (1 + lift a / 4) ≤ a / 4 := by
  have s := sinh_pos_iff.mpr ha
  have l := lift_pos ha
  have key : a / (2 * sinh a) * (1 + lift a / 4) ≤ (a + 2) / 4 := by
    have e1 := add_one_le_exp a
    have e2 : exp a * exp (-a) = 1 := by rw [← exp_add]; simp
    have e3 := exp_pos (-a)
    rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) (by norm_num), lift, cosh_eq, sinh_eq]
    -- `a (1 + cosh a) ≤ (a + 2) sinh a`, times `exp (-a)`
    have : a * (1 + exp (-a)) ≤ (a + 2) * (1 - exp (-a)) := by nlinarith [mul_le_mul_of_nonneg_right e1 e3.le]
    have h := mul_le_mul_of_nonneg_right this (show 0 ≤ exp a + 1 by positivity)
    nlinarith
  have := log_le_log (by positivity) key
  rw [log_mul (by positivity) (by positivity)] at this
  have := log_le_sub_one_of_pos (show 0 < (a + 2) / 4 by linarith)
  unfold away; linarith

/-- What the last windows add with the mode in the middle, for any `a`. -/
lemma after_tiny {a Δ : ℝ} (ha : 0 < a) (hΔ : 0 < Δ) : log ((1 + exp (-(a * (3 * Δ)))) / (1 + exp (-(a * (3 * Δ))) * exp (-(a / 4))) ^ 2) ≤ exp (-(3 * Δ)) := by
  set w := exp (-(a * (3 * Δ))) with hw
  have w0 : 0 < w := exp_pos _
  have q := exp_pos (-(a / 4))
  rcases le_or_gt (1 / 2) (exp (-(a / 4))) with h | h
  · have : (1 + w) / (1 + w * exp (-(a / 4))) ^ 2 ≤ 1 := by
      rw [div_le_one (by positivity)]
      have h1 : 1 + w * (1 / 2) ≤ 1 + w * exp (-(a / 4)) := by gcongr
      calc 1 + w ≤ (1 + w * (1 / 2)) ^ 2 := by nlinarith [sq_nonneg w]
        _ ≤ _ := by gcongr
    exact (log_nonpos (by positivity) this).trans (exp_pos _).le
  · refine (after_small ha w0).2.trans (exp_le_exp.mpr ?_)
    have : 1 ≤ a := by
      by_contra hc
      have : exp (-(1 / 4 : ℝ)) ≤ exp (-(a / 4)) := exp_le_exp.mpr (by linarith)
      have := add_one_le_exp (-(1 / 4 : ℝ)); linarith
    nlinarith

/-- With enough failures far out a member with `a` away from 4 is as much worse as one likes. -/
lemma keen_gap {ε : ℝ} (h0 : 0 < ε) (h1 : ε ≤ 1) {B : ℝ} (hB : 0 ≤ B) : ∃ N, 0 < N ∧ ∀ a, 0 < a → ε ≤ |a - 4| → a / 4 + B ≤ N * (keen 4 - keen a) := by
  have g1 := sub_pos.mpr (keen_lt (show 0 < 4 - ε by linarith) (by linarith))
  have g2 := sub_pos.mpr (keen_lt (show 0 < 4 + ε by linarith) (by linarith))
  have cc : ConcaveOn ℝ (Ioi 0) keen := by
    have : ConcaveOn ℝ (Ioi 0) fun a : ℝ => log a + -(a / 4) := strictConcaveOn_log_Ioi.concaveOn.add ⟨convex_Ioi 0, fun x _ y _ s t _ _ _ => by simp only [smul_eq_mul]; linarith⟩
    exact this
  set N := max ((1 + B) / (keen 4 - keen (4 - ε))) ((ε + 1 + B) / (keen 4 - keen (4 + ε))) with hN
  have n1 : 1 + B ≤ N * (keen 4 - keen (4 - ε)) := by rw [← div_le_iff₀ g1]; exact le_max_left _ _
  have n2 : ε + 1 + B ≤ N * (keen 4 - keen (4 + ε)) := by rw [← div_le_iff₀ g2]; exact le_max_right _ _
  have N0 : 0 < N := lt_max_of_lt_left (by positivity)
  refine ⟨N, N0, fun a ha hd => ?_⟩
  rcases le_total a 4 with h | h
  · rw [abs_of_nonpos (by linarith)] at hd
    -- `keen` rises up to 4
    have : keen a ≤ keen (4 - ε) := by
      rcases eq_or_lt_of_le (show a ≤ 4 - ε by linarith) with rfl | hlt
      · exact le_rfl
      · have hs : 0 < 4 - a := by linarith
        have c := cc.2 (mem_Ioi.mpr ha) (mem_Ioi.mpr (show (0 : ℝ) < 4 by norm_num)) (show 0 ≤ ε / (4 - a) by positivity) (show 0 ≤ 1 - ε / (4 - a) by rw [sub_nonneg, div_le_one hs]; linarith) (by ring)
        simp only [smul_eq_mul] at c
        have e : ε / (4 - a) * a + (1 - ε / (4 - a)) * 4 = 4 - ε := by field_simp; ring
        rw [e] at c
        have k := (keen_lt ha (by linarith)).le
        have : ε / (4 - a) ≤ 1 := by rw [div_le_one hs]; linarith
        nlinarith
    have := mul_le_mul_of_nonneg_left (sub_le_sub_left this (keen 4)) N0.le
    linarith
  · rw [abs_of_nonneg (by linarith)] at hd
    have hs : 0 < a - 4 := by linarith
    have c := cc.2 (mem_Ioi.mpr ha) (mem_Ioi.mpr (show (0 : ℝ) < 4 by norm_num)) (show 0 ≤ ε / (a - 4) by positivity) (show 0 ≤ 1 - ε / (a - 4) by rw [sub_nonneg, div_le_one hs]; linarith) (by ring)
    simp only [smul_eq_mul] at c
    have e : ε / (a - 4) * a + (1 - ε / (a - 4)) * 4 = 4 + ε := by field_simp; ring
    rw [e] at c
    have k : keen 4 - keen (4 + ε) ≤ ε / (a - 4) * (keen 4 - keen a) := by linarith
    have k2 := n2.trans (mul_le_mul_of_nonneg_left k N0.le)
    have k3 : (ε + 1 + B) * ((a - 4) / ε) ≤ N * (keen 4 - keen a) := by
      have := mul_le_mul_of_nonneg_right k2 (show 0 ≤ (a - 4) / ε by positivity)
      refine this.trans (le_of_eq ?_); field_simp
    refine le_trans ?_ k3
    rw [mul_div_assoc', le_div_iff₀ h0]
    nlinarith [mul_nonneg hB (sub_nonneg.mpr hd), mul_pos h0 hs]

/-- The page's data: a failure at `-Δ` and one at `Δ`, each in the middle of a window of the length 2, and a weight `N` on both sides far out. -/
noncomputable def mirrorRows (Δ N : ℝ) : Fin 4 → LineRow
  | 0 => ⟨.at (-Δ), ((-Δ - 1 : ℝ) : EReal), ((-Δ + 1 : ℝ) : EReal), 1⟩
  | 1 => ⟨.at Δ, ((Δ - 1 : ℝ) : EReal), ((Δ + 1 : ℝ) : EReal), 1⟩
  | 2 => ⟨.at (3 * Δ + 1 / 4), ((3 * Δ : ℝ) : EReal), ⊤, N⟩
  | 3 => ⟨.at (-(3 * Δ + 1 / 4)), ⊥, ((-(3 * Δ) : ℝ) : EReal), N⟩

lemma mirrorRows_legal {Δ N : ℝ} (hN : 0 < N) (i) : (mirrorRows Δ N i).Legal := by
  fin_cases i
  · exact ⟨one_pos, EReal.coe_lt_coe_iff.mpr (by linarith), EReal.coe_le_coe_iff.mpr (by linarith)⟩
  · exact ⟨one_pos, EReal.coe_lt_coe_iff.mpr (by linarith), EReal.coe_le_coe_iff.mpr (by linarith)⟩
  · exact ⟨hN, EReal.coe_lt_coe_iff.mpr (by linarith), le_top⟩
  · exact ⟨hN, EReal.bot_lt_coe _, EReal.coe_le_coe_iff.mpr (by linarith)⟩

/-- What a failure far out adds but for `keen a`. -/
noncomputable def rest (a d : ℝ) : ℝ := log ((1 + exp (-(a * d))) / (1 + exp (-(a * d)) * exp (-(a / 4))) ^ 2)

lemma mirrorRows_lik (Δ N : ℝ) {a : ℝ} (ha : 0 < a) (m : ℝ) : logistic.lik (mirrorRows Δ N) a (-(a * m)) =
    2 * away a + log (1 + lift a * logistic.f (a * (Δ + m))) + log (1 + lift a * logistic.f (a * (Δ - m))) + N * (2 * keen a + rest a (3 * Δ - m) + rest a (3 * Δ + m)) := by
  have last : logistic.add a (-(a * m)) (mirrorRows Δ N 3) = N * (keen a + rest a (3 * Δ + m)) := by
    have h := TruncatedLosses.add_flip (L := logistic) a (-(a * m)) (mirrorRows Δ N 3)
    rw [TruncatedLimits.logistic_flip, neg_neg] at h
    have e : (mirrorRows Δ N 3).flip = ⟨.at (3 * Δ + 1 / 4), ((3 * Δ : ℝ) : EReal), ⊤, N⟩ := by simp [mirrorRows, LineRow.flip]
    rw [← h, e, after_add ha, rest, keen]
    have : a * (3 * Δ) + a * m = a * (3 * Δ + m) := by ring
    rw [this]
  unfold Law.lik
  rw [Fin.sum_univ_four, last]
  simp only [mirrorRows, middle_add ha, after_add ha, one_mul]
  have e1 : a * -Δ + -(a * m) = -(a * (Δ + m)) := by ring
  have e2 : a * Δ + -(a * m) = a * (Δ - m) := by ring
  have e3 : a * (3 * Δ) + -(a * m) = a * (3 * Δ - m) := by ring
  rw [e1, e2, e3, f_even, rest, rest, keen]; ring

/-- **Theorem 10** of truncated.rst, its second half. There are data, exact failures seen through windows, on which the Logistic's likelihood has two highest points. -/
theorem logistic_two_highest : ∃ (ι : Type) (_ : Fintype ι) (D : ι → LineRow), (∀ i, (D i).Legal) ∧ (∀ i, ∃ y, (D i).seen = .at y) ∧
    ∃ p q : ℝ × ℝ, p ≠ q ∧ logistic.IsBest D p.1 p.2 ∧ logistic.IsBest D q.1 q.2 := by
  set L := log (1 + lift 4 / 4) with hL
  have L0 : 0 < L := log_pos (by have := lift_pos (show (0 : ℝ) < 4 by norm_num); linarith)
  have C0 : 0 < lift 5 := lift_pos (by norm_num)
  obtain ⟨ε, ε0, ε1, hE⟩ : ∃ ε, 0 < ε ∧ ε ≤ 1 ∧ ∀ a, |a - 4| ≤ ε → away a ≤ away 4 + L / 8 := by
    obtain ⟨ε, ε0, h⟩ := Metric.continuousAt_iff.mp (away_cont (show (0 : ℝ) < 4 by norm_num)) (L / 8) (by positivity)
    refine ⟨min (ε / 2) 1, by positivity, min_le_right _ _, fun a ha => ?_⟩
    have := h (show dist a 4 < ε by rw [Real.dist_eq]; exact ha.trans_lt ((min_le_left _ _).trans_lt (by linarith)))
    rw [Real.dist_eq] at this; linarith [(abs_lt.mp this).2]
  obtain ⟨N, N0, hN⟩ := keen_gap ε0 ε1 (show 0 ≤ 1 + |away 4| by positivity)
  obtain ⟨Δ, Δ0, hΔ1, hΔ2⟩ : ∃ Δ, 0 < Δ ∧ lift 5 * exp (-(3 * Δ)) ≤ L / 16 ∧ N * exp (-(3 * Δ)) ≤ L / 16 := by
    have l : Tendsto (fun Δ : ℝ => exp (-(3 * Δ))) atTop (𝓝 0) := tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.const_mul_atTop (show (0 : ℝ) < 3 by norm_num))
    have l1 := l.const_mul (lift 5)
    have l2 := l.const_mul N
    rw [mul_zero] at l1 l2
    obtain ⟨Δ, h1, h2, h3⟩ := ((eventually_gt_atTop 0).and ((l1.eventually (ge_mem_nhds (show 0 < L / 16 by positivity))).and (l2.eventually (ge_mem_nhds (show 0 < L / 16 by positivity))))).exists
    exact ⟨Δ, h1, h2, h3⟩
  set D := mirrorRows Δ N with hD
  have legal := mirrorRows_legal (Δ := Δ) N0
  -- there is a highest point
  have four : FourThings D := by
    refine ⟨⟨3, _, rfl, rfl⟩, ⟨2, _, rfl, rfl⟩, ⟨2, _, _, rfl, rfl, .inr rfl⟩, ?_⟩
    have a : firstEnd D ≤ ((-Δ : ℝ) : EReal) := by
      refine (iInf_le (fun i => insideEnd (D i)) 0).trans (le_of_eq ?_)
      have : (D 0).stops < (D 0).r := EReal.coe_lt_coe_iff.mpr (by linarith)
      rw [insideEnd, if_pos this]; rfl
    have b : ((Δ : ℝ) : EReal) ≤ lastStart D := by
      refine le_trans (le_of_eq ?_) (le_iSup (fun i => insideStart (D i)) 1)
      have : (D 1).l < (D 1).starts := EReal.coe_lt_coe_iff.mpr (by linarith)
      rw [insideStart, if_pos this]; rfl
    exact (a.trans_lt (EReal.coe_lt_coe_iff.mpr (by linarith))).trans_le b
  obtain ⟨a, b, ha, hb⟩ := families_four_things .logistic (fun h => by simp at h) legal four
  change ∀ a' b', 0 < a' → logistic.lik D a' b' ≤ logistic.lik D a b at hb
  have em : -(a * (-(b / a))) = b := by field_simp
  -- the mirror image is as good
  have same : logistic.lik D a (-b) = logistic.lik D a b := by
    have e1 : -(a * (b / a)) = -b := by field_simp
    calc logistic.lik D a (-b) = logistic.lik D a (-(a * (b / a))) := by rw [e1]
      _ = logistic.lik D a (-(a * (-(b / a)))) := ?_
      _ = _ := by rw [em]
    rw [mirrorRows_lik Δ N ha, mirrorRows_lik Δ N ha]
    simp only [sub_neg_eq_add, ← sub_eq_add_neg]; ring
  -- with the mode at `Δ` it is high
  have floor : 2 * away 4 + L + N * (2 * keen 4) - L / 8 ≤ logistic.lik D 4 (-(4 * Δ)) := by
    rw [mirrorRows_lik Δ N (by norm_num)]
    have f0 : logistic.f 0 = 1 / 4 := by rw [logistic_f]; norm_num
    have g : L = log (1 + lift 4 * logistic.f (4 * (Δ - Δ))) := by rw [sub_self, mul_zero, f0, hL]; congr 1; ring
    have g' : 0 ≤ log (1 + lift 4 * logistic.f (4 * (Δ + Δ))) := log_nonneg (by have := mul_pos (lift_pos (show (0 : ℝ) < 4 by norm_num)) (logistic.pos (4 * (Δ + Δ))); linarith)
    have r : ∀ d, 2 * Δ ≤ d → -exp (-(3 * Δ)) ≤ rest 4 d := fun d hd => by
      refine le_trans (neg_le_neg (exp_le_exp.mpr ?_)) (after_small (by norm_num) (exp_pos _)).1
      nlinarith
    have r1 := mul_le_mul_of_nonneg_left (r (3 * Δ - Δ) (by linarith)) N0.le
    have r2 := mul_le_mul_of_nonneg_left (r (3 * Δ + Δ) (by linarith)) N0.le
    rw [← g]; linarith
  -- and with the mode in the middle lower
  have middle : ∀ a, 0 < a → logistic.lik D a 0 < 2 * away 4 + L + N * (2 * keen 4) - L / 8 := fun a ha => by
    have e : logistic.lik D a 0 = logistic.lik D a (-(a * 0)) := by simp
    rw [e, mirrorRows_lik Δ N ha, add_zero, sub_zero, add_zero, sub_zero]
    have w := mul_le_mul_of_nonneg_left (after_tiny ha Δ0) N0.le
    change N * rest a (3 * Δ) ≤ _ at w
    have p := mul_pos (lift_pos ha) (logistic.pos (a * Δ))
    rcases le_or_gt (|a - 4|) ε with h | h
    · have a3 : 3 ≤ a := by have := (abs_le.mp h).1; linarith
      have a5 : a ≤ 5 := by have := (abs_le.mp h).2; linarith
      have g : log (1 + lift a * logistic.f (a * Δ)) ≤ L / 16 := by
        have h1 := log_le_sub_one_of_pos (show 0 < 1 + lift a * logistic.f (a * Δ) by linarith)
        have h2 : logistic.f (a * Δ) ≤ exp (-(3 * Δ)) := (f_le _).2.1.trans (exp_le_exp.mpr (by nlinarith))
        have h3 := mul_le_mul (lift_mono (by linarith) a5) h2 (logistic.pos _).le C0.le
        linarith
      have k : keen a ≤ keen 4 := by
        by_cases h : a = 4
        · rw [h]
        · exact (keen_lt ha h).le
      have := mul_le_mul_of_nonneg_left k N0.le
      have := hE a h
      linarith
    · have g : log (1 + lift a * logistic.f (a * Δ)) ≤ log (1 + lift a / 4) := by
        refine log_le_log (by linarith) ?_
        have := mul_le_mul_of_nonneg_left (f_le (a * Δ)).1 (lift_pos ha).le; linarith
      have := both_small ha
      have := hN a ha h.le
      have := neg_abs_le (away 4)
      linarith
  have b0 : b ≠ 0 := fun h => by
    have h1 := hb 4 (-(4 * Δ)) (by norm_num)
    rw [h] at h1
    exact absurd (floor.trans h1) (not_le.mpr (middle a ha))
  refine ⟨Fin 4, inferInstance, D, legal, fun i => ?_, (a, b), (a, -b), fun h => b0 ?_, ⟨ha, hb⟩, ha, fun a' b' h => ?_⟩
  · fin_cases i <;> exact ⟨_, rfl⟩
  · have : b = -b := congrArg Prod.snd h
    linarith
  · change _ ≤ logistic.lik D a (-b); rw [same]; exact hb a' b' h

end Surpyval.TruncatedTwoHighest

#print axioms Surpyval.TruncatedTwoHighest.logistic_two_highest
