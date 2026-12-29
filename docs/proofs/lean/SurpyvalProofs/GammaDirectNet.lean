import SurpyvalProofs.GammaDirectPieces
import SurpyvalProofs.GammaDirectSums
import SurpyvalProofs.GammaDirectLook

/-!
# The sums over a net of pieces, and what is beyond it

The first part of Lemma 3 (ii) of `docs/proofs/gamma_direct.rst`: the sums over the pieces of a net, each with a share of at most `ε` (`Covered`), together with what is not summed beyond the ends of the net.
`tail_le`: from a place on either side of 0 on, what is beyond a rise of `P` by 60.5 has next to nothing of the integrals. `near_beyond` and `near_before`: so the sums over a net are the numbers that `GammaDirectSums` asks for, with `ε' = ε + 10⁻²⁰`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GammaDirectNet

open GammaDirectLaw GammaDirectDigamma GammaDirectScale GammaDirectSlopes GammaDirectRunning GammaDirectThird GammaDirectUnit GammaDirectOff GammaDirectSums GammaDirectGauss GammaDirectPieces GammaDirectLook

/-! ## What is beyond the ends -/

lemma rise_small {t : ℝ} (ht : 60.5 ≤ t) : 1.1 * ((1 + t) ^ 2 * exp (-t)) ≤ 1 / 10 ^ 22 * (1 - exp (-t)) ∧ 1.1 * ((1 + t) ^ 3 * exp (t / 100 - t)) ≤ 5 / 10 ^ 21 * (1 - exp (-t)) := by
  obtain ⟨r, hr⟩ : ∃ r : ℝ, t = 60.5 + 61.5 * r := ⟨(t - 60.5) / 61.5, by field_simp; ring⟩
  have s0 : 0 ≤ r := by linarith
  have a : 1 + t ≤ 61.5 * exp r := by have := add_one_le_exp r; linarith
  have big : (5.3 * 10 ^ 25 : ℝ) ≤ exp 59.895 := by
    have e : exp (59.895 : ℝ) = exp 1 ^ 59 * exp 0.895 := by rw [← exp_nat_mul, ← exp_add]; congr 1; norm_num
    have h1 := exp_one_gt_d9
    have h2 : (1.895 : ℝ) ≤ exp 0.895 := by have := add_one_le_exp (0.895 : ℝ); linarith
    rw [e]
    calc (5.3 * 10 ^ 25 : ℝ) ≤ 2.7182818283 ^ 59 * 1.895 := by norm_num
      _ ≤ _ := mul_le_mul (pow_le_pow_left₀ (by norm_num) h1.le _) h2 (by norm_num) (by positivity)
  have big' : exp (-59.895 : ℝ) ≤ 1 / (5.3 * 10 ^ 25) := by rw [exp_neg, ← one_div]; exact one_div_le_one_div_of_le (by norm_num) big
  have half : exp (-t) ≤ 1 / 1000 := by
    refine (exp_le_exp.2 (by linarith : -t ≤ -59.895)).trans (big'.trans (by norm_num))
  constructor
  · have b : (1 + t) ^ 2 * exp (-t) ≤ 61.5 ^ 2 * exp (-60.5) := by
      calc _ ≤ (61.5 * exp r) ^ 2 * exp (-t) := by gcongr
        _ = 61.5 ^ 2 * exp (2 * r - t) := by rw [mul_pow, ← exp_nat_mul, mul_assoc, ← exp_add]; push_cast; ring_nf
        _ ≤ _ := by gcongr; linarith
    have c : exp (-60.5 : ℝ) ≤ 1 / (5.3 * 10 ^ 25) := (exp_le_exp.2 (by norm_num)).trans big'
    have : (61.5 : ℝ) ^ 2 * exp (-60.5) ≤ 61.5 ^ 2 * (1 / (5.3 * 10 ^ 25)) := by gcongr
    have n : 1.1 * ((61.5 : ℝ) ^ 2 * (1 / (5.3 * 10 ^ 25))) ≤ 1 / 10 ^ 22 * (1 - 1 / 1000) := by norm_num
    linarith
  · have b : (1 + t) ^ 3 * exp (t / 100 - t) ≤ 61.5 ^ 3 * exp (-59.895) := by
      calc _ ≤ (61.5 * exp r) ^ 3 * exp (t / 100 - t) := by gcongr
        _ = 61.5 ^ 3 * exp (3 * r + (t / 100 - t)) := by rw [mul_pow, ← exp_nat_mul, mul_assoc, ← exp_add]; push_cast; ring_nf
        _ ≤ _ := by gcongr; linarith
    have : (61.5 : ℝ) ^ 3 * exp (-59.895) ≤ 61.5 ^ 3 * (1 / (5.3 * 10 ^ 25)) := by gcongr
    have n : 1.1 * ((61.5 : ℝ) ^ 3 * (1 / (5.3 * 10 ^ 25))) ≤ 5 / 10 ^ 21 * (1 - 1 / 1000) := by norm_num
    linarith

/-- `P` rises from `w₁` on, faster and faster. What is beyond a rise of 60.5 has next to nothing of the integral of a power of `1 + P`, times `e^{c (1 + P)}`. -/
lemma tail_gen {P P' : ℝ → ℝ} {w₁ W c δ : ℝ} {m : ℕ} (d : ∀ τ, HasDerivAt P (P' τ) τ) (hc : Continuous P') (h1 : w₁ ≤ W) (m1 : ∀ τ, w₁ ≤ τ → τ ≤ W → P' τ ≤ P' W) (m2 : ∀ τ, W ≤ τ → P' W ≤ P' τ) (pos : 0 < P' W) (p0 : 0 ≤ P w₁)
    (rise : P w₁ + 60.5 ≤ P W) (hm : m ≤ 3) (c0 : 0 ≤ c) (c1 : c ≤ 1 / 100) (int : IntegrableOn (fun τ => (1 + P τ) ^ m * exp (c * (1 + P τ)) * exp (-P τ)) (Ioi W))
    (small : ∀ t, 60.5 ≤ t → 1.1 * ((1 + t) ^ m * exp (c * t - t)) ≤ δ * (1 - exp (-t))) :
    ∫ τ in Ioi W, (1 + P τ) ^ m * exp (c * (1 + P τ)) * exp (-P τ) ≤ δ * ((1 + P w₁) ^ m * exp (c * (1 + P w₁)) * ∫ τ in w₁..W, exp (-P τ)) := by
  set D := P' W with hD
  have cP : Continuous P := continuous_iff_continuousAt.2 fun τ => (d τ).continuousAt
  set G : ℝ → ℝ := fun p => (1 + p) ^ m * exp (c * (1 + p)) * exp (-p) with hG
  have up : ∀ τ, W ≤ τ → P W ≤ P τ := fun τ h => by
    refine monotoneOn_of_deriv_nonneg (convex_Ici W) cP.continuousOn (fun x _ => (d x).differentiableAt.differentiableWithinAt) (fun x hx => ?_) self_mem_Ici h h
    rw [interior_Ici] at hx
    rw [(d x).deriv]; exact pos.le.trans (m2 x (mem_Ioi.1 hx).le)
  have big : ∀ τ, W ≤ τ → 60.5 ≤ P τ := fun τ h => by linarith [up τ h]
  have cG : Continuous fun τ => G (P τ) := by rw [hG]; fun_prop
  -- above `W`
  have upper : D * ∫ τ in Ioi W, G (P τ) ≤ 1.1 * G (P W) := by
    have dG : ∀ τ, HasDerivAt (fun τ => -(1.1 * G (P τ))) (-(1.1 * (((m : ℝ) * (1 + P τ) ^ (m - 1) * exp (c * (1 + P τ)) + (1 + P τ) ^ m * (exp (c * (1 + P τ)) * c)) * exp (-P τ) + (1 + P τ) ^ m * exp (c * (1 + P τ)) * (exp (-P τ) * -1)) * P' τ)) τ := fun τ => by
      have q : HasDerivAt (fun p : ℝ => 1 + p) 1 (P τ) := (hasDerivAt_id _).const_add 1
      have q1 := q.fun_pow m
      have q2 := (q.const_mul c).exp
      have q3 := (hasDerivAt_neg (P τ)).exp
      have := (((q1.mul q2).mul q3).comp τ (d τ)).const_mul 1.1 |>.neg
      refine this.congr_deriv ?_
      simp only [Pi.mul_apply]; ring
    have bound : ∀ τ, W ≤ τ → D * G (P τ) ≤ -(1.1 * (((m : ℝ) * (1 + P τ) ^ (m - 1) * exp (c * (1 + P τ)) + (1 + P τ) ^ m * (exp (c * (1 + P τ)) * c)) * exp (-P τ) + (1 + P τ) ^ m * exp (c * (1 + P τ)) * (exp (-P τ) * -1)) * P' τ) := fun τ h => by
      have b := big τ h
      have e1 := exp_pos (c * (1 + P τ))
      have e2 := exp_pos (-P τ)
      have pw : (m : ℝ) * (1 + P τ) ^ (m - 1) ≤ 0.05 * (1 + P τ) ^ m := by
        rcases Nat.eq_zero_or_pos m with z | z
        · subst z; norm_num
        · have : (1 + P τ) ^ m = (1 + P τ) ^ (m - 1) * (1 + P τ) := by rw [← pow_succ]; congr 1; omega
          have mm : (m : ℝ) ≤ 3 := by exact_mod_cast hm
          have pp : 0 ≤ (1 + P τ) ^ (m - 1) := pow_nonneg (by linarith) _
          rw [this]; nlinarith
      have G0 : 0 ≤ G (P τ) := by have : 0 ≤ 1 + P τ := by linarith
                                  simp only [hG]; positivity
      have key : G (P τ) ≤ -(1.1 * (((m : ℝ) * (1 + P τ) ^ (m - 1) * exp (c * (1 + P τ)) + (1 + P τ) ^ m * (exp (c * (1 + P τ)) * c)) * exp (-P τ) + (1 + P τ) ^ m * exp (c * (1 + P τ)) * (exp (-P τ) * -1))) := by
        have t1 := mul_le_mul_of_nonneg_right pw (mul_pos e1 e2).le
        have t2 := mul_le_mul_of_nonneg_right c1 G0
        simp only [hG] at t2 G0 ⊢
        linarith
      have := mul_le_mul key (m2 τ h) pos.le (G0.trans key)
      linarith
    have fin : ∀ b, W ≤ b → ∫ τ in W..b, D * G (P τ) ≤ 1.1 * G (P W) := fun b h => by
      have i1 : IntervalIntegrable (fun τ => D * G (P τ)) volume W b := (continuous_const.mul cG).intervalIntegrable _ _
      have i2 : IntervalIntegrable (fun τ => -(1.1 * (((m : ℝ) * (1 + P τ) ^ (m - 1) * exp (c * (1 + P τ)) + (1 + P τ) ^ m * (exp (c * (1 + P τ)) * c)) * exp (-P τ) + (1 + P τ) ^ m * exp (c * (1 + P τ)) * (exp (-P τ) * -1)) * P' τ)) volume W b :=
        Continuous.intervalIntegrable (by fun_prop) _ _
      have := intervalIntegral.integral_mono_on h i1 i2 fun τ hτ => bound τ hτ.1
      rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun τ _ => dG τ) i2] at this
      have G0 : 0 ≤ G (P b) := by have : 0 ≤ 1 + P b := by linarith [big b h]
                                  simp only [hG]; positivity
      linarith
    have lim := intervalIntegral_tendsto_integral_Ioi W (int.const_mul D) tendsto_id
    rw [integral_const_mul] at lim
    exact le_of_tendsto lim ((eventually_ge_atTop W).mono fun b hb => fin b hb)
  -- below it
  have lower : exp (-P w₁) - exp (-P W) ≤ D * ∫ τ in w₁..W, exp (-P τ) := by
    have dE : ∀ τ, HasDerivAt (fun τ => -exp (-P τ)) (exp (-P τ) * P' τ) τ := fun τ => ((d τ).neg.exp).neg.congr_deriv (by simp only [Pi.neg_apply]; ring)
    have i2 : IntervalIntegrable (fun τ => exp (-P τ) * P' τ) volume w₁ W := Continuous.intervalIntegrable (by fun_prop) _ _
    have i1 : IntervalIntegrable (fun τ => D * exp (-P τ)) volume w₁ W := Continuous.intervalIntegrable (by fun_prop) _ _
    have := intervalIntegral.integral_mono_on h1 i2 i1 fun τ hτ => by
      have := mul_le_mul_of_nonneg_left (m1 τ hτ.1 hτ.2) (exp_pos (-P τ)).le
      linarith
    rw [intervalIntegral.integral_eq_sub_of_hasDerivAt (fun τ _ => dE τ) i2, intervalIntegral.integral_const_mul] at this
    linarith
  -- and the two together
  set t := P W - P w₁ with ht
  have t1 : 60.5 ≤ t := by linarith
  have sm := small t t1
  set F := (1 + P w₁) ^ m * exp (c * (1 + P w₁)) with hF
  have F0 : 0 ≤ F := by have : 0 ≤ 1 + P w₁ := by linarith
                        positivity
  have top : G (P W) ≤ F * exp (-P w₁) * ((1 + t) ^ m * exp (c * t - t)) := by
    have e : 1 + P W ≤ (1 + P w₁) * (1 + t) := by
      have : 0 ≤ P w₁ * t := mul_nonneg p0 (by linarith)
      have : 1 + P W = 1 + P w₁ + t := by rw [ht]; ring
      linarith
    have e2 : exp (c * (1 + P W)) * exp (-P W) = exp (c * (1 + P w₁)) * exp (-P w₁) * exp (c * t - t) := by rw [← exp_add, ← exp_add, ← exp_add]; congr 1; rw [ht]; ring
    calc G (P W) = (1 + P W) ^ m * (exp (c * (1 + P W)) * exp (-P W)) := by simp only [hG]; ring
      _ ≤ ((1 + P w₁) * (1 + t)) ^ m * (exp (c * (1 + P W)) * exp (-P W)) := mul_le_mul_of_nonneg_right (pow_le_pow_left₀ (by linarith) e m) (by positivity)
      _ = _ := by rw [e2, mul_pow, hF]; ring
  have e3 : exp (-P W) = exp (-P w₁) * exp (-t) := by rw [← exp_add]; congr 1; rw [ht]; ring
  have δ0 : 0 ≤ δ := by
    have a : 0 < 1.1 * ((1 + t) ^ m * exp (c * t - t)) := by have : 0 < 1 + t := by linarith
                                                             positivity
    have b : 0 < 1 - exp (-t) := by have := exp_lt_one_iff.2 (by linarith : -t < 0); linarith
    by_contra h
    have := mul_neg_of_neg_of_pos (not_le.1 h) b
    linarith
  have fin : D * ∫ τ in Ioi W, G (P τ) ≤ D * (δ * (F * ∫ τ in w₁..W, exp (-P τ))) := by
    have s1 := mul_le_mul_of_nonneg_left sm (mul_nonneg F0 (exp_pos (-P w₁)).le)
    have s2 := mul_le_mul_of_nonneg_left lower (mul_nonneg δ0 F0)
    rw [e3] at s2
    linarith
  exact le_of_mul_le_mul_left fin pos

/-! ## For the law of the log of the age -/

lemma hasDerivAt_pOf (κ θ τ : ℝ) : HasDerivAt (pOf κ θ) (eOf κ θ τ) τ := by
  have := ((hasDerivAt_phi (τ - θ)).comp τ ((hasDerivAt_id τ).sub_const θ)).const_mul (exp κ)
  exact this.congr_deriv (by unfold eOf; ring)

lemma eOf_mono (κ θ : ℝ) : Monotone (eOf κ θ) := fun a b h => by
  unfold eOf
  exact mul_le_mul_of_nonneg_left (sub_le_sub_right (exp_le_exp.2 (by linarith)) _) (exp_pos κ).le

/-- `Π^m e^{c Π}`: the powers of `Π` and, for `m = 3` and `c = 1 / 100`, `h`. -/
noncomputable def weight (m : ℕ) (c κ θ τ : ℝ) : ℝ := size κ θ τ ^ m * exp (c * size κ θ τ)

lemma weight_pos (m : ℕ) (c κ θ τ : ℝ) : 0 < weight m c κ θ τ := by have := size_one κ θ τ; unfold weight; positivity

lemma exp_gOf (κ θ τ : ℝ) : exp (gOf κ θ τ) = 1 / bigN (exp κ) * exp (-pOf κ θ τ) := by
  unfold gOf; rw [sub_eq_add_neg, exp_add, exp_neg, exp_log (bigN_pos (exp_pos κ)), one_div]

variable {κ θ q W c δ : ℝ} {m : ℕ}

/-- What is far to the right. -/
lemma right_tail (hm : m ≤ 3) (c0 : 0 ≤ c) (c1 : c ≤ 1 / 100) (int : Integrable fun τ => weight m c κ θ τ * exp (gOf κ θ τ)) (small : ∀ t, 60.5 ≤ t → 1.1 * ((1 + t) ^ m * exp (c * t - t)) ≤ δ * (1 - exp (-t)))
    (hW : max q θ ≤ W) (rise : pOf κ θ (max q θ) + 60.5 ≤ pOf κ θ W) (δ0 : 0 ≤ δ) : cutOn (Ioi W) (weight m c κ θ) κ θ ≤ δ * cutOn (Ioi q) (weight m c κ θ) κ θ := by
  have hN := bigN_pos (exp_pos κ)
  have hq : θ ≤ max q θ := le_max_right _ _
  have lt : θ < W := by
    rcases hW.eq_or_lt with e | e
    · rw [e] at rise; linarith
    · exact hq.trans_lt e
  have form : ∀ τ, weight m c κ θ τ * exp (gOf κ θ τ) = 1 / bigN (exp κ) * ((1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ)) := fun τ => by rw [exp_gOf]; unfold weight size; ring
  have ii : Integrable fun τ => (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ) := by
    refine (int.const_mul (bigN (exp κ))).congr (Eventually.of_forall fun τ => ?_)
    simp only; rw [form]; field_simp
  have pos : 0 < eOf κ θ W := by unfold eOf; have := one_lt_exp_iff.2 (sub_pos.2 lt); have := exp_pos κ; nlinarith
  have t := tail_gen (δ := δ) (hasDerivAt_pOf κ θ) (continuous_eOf κ θ) hW (fun τ _ h => eOf_mono κ θ h) (fun τ h => eOf_mono κ θ h) pos (pOf_nonneg κ θ _) rise hm c0 c1 ii.integrableOn small
  have cp := continuous_pOf κ θ
  -- `Π` rises from `max q θ` on
  have low : ((1 + pOf κ θ (max q θ)) ^ m * exp (c * (1 + pOf κ θ (max q θ))) * ∫ τ in (max q θ)..W, exp (-pOf κ θ τ)) ≤ ∫ τ in (max q θ)..W, (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ) := by
    rw [← intervalIntegral.integral_const_mul]
    refine intervalIntegral.integral_mono_on hW (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _) fun τ hτ => ?_
    have s := size_mono κ hq hτ.1
    have p := pOf_nonneg κ θ (max q θ)
    have p2 := pOf_nonneg κ θ τ
    unfold size at s
    gcongr
  have sub : ∫ τ in (max q θ)..W, (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ) ≤ ∫ τ in Ioi q, (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ) := by
    rw [intervalIntegral.integral_of_le hW]
    refine setIntegral_mono_set ii.integrableOn (Eventually.of_forall fun τ => ?_) (Eventually.of_forall fun τ hτ => (le_max_left q θ).trans_lt hτ.1)
    have := pOf_nonneg κ θ τ
    simp only [Pi.zero_apply]; positivity
  unfold cutOn
  simp only [form]
  rw [integral_const_mul, integral_const_mul]
  have := t.trans (mul_le_mul_of_nonneg_left (low.trans sub) δ0)
  calc _ ≤ 1 / bigN (exp κ) * (δ * ∫ τ in Ioi q, (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ)) := mul_le_mul_of_nonneg_left this (by positivity)
    _ = _ := by ring

/-- What is far to the left. -/
lemma left_tail (hm : m ≤ 3) (c0 : 0 ≤ c) (c1 : c ≤ 1 / 100) (int : Integrable fun τ => weight m c κ θ τ * exp (gOf κ θ τ)) (small : ∀ t, 60.5 ≤ t → 1.1 * ((1 + t) ^ m * exp (c * t - t)) ≤ δ * (1 - exp (-t)))
    (hW : W ≤ θ) (rise : 60.5 ≤ pOf κ θ W) (δ0 : 0 ≤ δ) : cutOn (Iic W) (weight m c κ θ) κ θ ≤ δ * exp c := by
  have hN := bigN_pos (exp_pos κ)
  have p0 : pOf κ θ θ = 0 := by unfold pOf; rw [sub_self, phi_zero, mul_zero]
  have lt : W < θ := by
    rcases hW.eq_or_lt with e | e
    · rw [e, p0] at rise; linarith
    · exact e
  have form : ∀ τ, weight m c κ θ τ * exp (gOf κ θ τ) = 1 / bigN (exp κ) * ((1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ)) := fun τ => by rw [exp_gOf]; unfold weight size; ring
  have ii : Integrable fun τ => (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ) := by
    refine (int.const_mul (bigN (exp κ))).congr (Eventually.of_forall fun τ => ?_)
    simp only; rw [form]; field_simp
  have pos : 0 < -eOf κ θ (- -W) := by rw [neg_neg]; unfold eOf; have := exp_lt_one_iff.2 (sub_neg.2 lt); have := exp_pos κ; nlinarith
  have d : ∀ τ, HasDerivAt (fun τ => pOf κ θ (-τ)) (-eOf κ θ (-τ)) τ := fun τ => ((hasDerivAt_pOf κ θ (-τ)).comp τ (hasDerivAt_neg τ)).congr_deriv (by ring)
  have ce := continuous_eOf κ θ
  have cp := continuous_pOf κ θ
  have t := tail_gen (P := fun τ => pOf κ θ (-τ)) (P' := fun τ => -eOf κ θ (-τ)) (w₁ := -θ) (W := -W) (δ := δ) (c := c) (m := m) d (by fun_prop) (by linarith) (fun τ _ h => neg_le_neg (eOf_mono κ θ (by linarith)))
    (fun τ h => neg_le_neg (eOf_mono κ θ (by linarith))) pos (pOf_nonneg κ θ _) (by simp only [neg_neg]; rw [p0]; linarith) hm c0 c1 (ii.comp_neg).integrableOn small
  rw [integral_comp_neg_Ioi (-W) fun τ => (1 + pOf κ θ τ) ^ m * exp (c * (1 + pOf κ θ τ)) * exp (-pOf κ θ τ), intervalIntegral.integral_comp_neg fun τ => exp (-pOf κ θ τ)] at t
  simp only [neg_neg, p0, add_zero, one_pow, one_mul, mul_one] at t
  have one : 1 / bigN (exp κ) * ∫ τ in W..θ, exp (-pOf κ θ τ) ≤ 1 := by
    have w := whole_one κ θ
    have i0 := integrable_exp_g κ θ
    refine le_trans ?_ w.le
    rw [← intervalIntegral.integral_const_mul, intervalIntegral.integral_of_le hW]
    unfold cutOn
    simp only [exp_gOf, one_mul] at i0 ⊢
    exact setIntegral_mono_set i0.integrableOn (Eventually.of_forall fun τ => by simp only [Pi.zero_apply]; positivity) (Eventually.of_forall fun τ _ => mem_univ τ)
  unfold cutOn
  simp only [form]
  rw [integral_const_mul]
  have e := exp_pos c
  calc _ ≤ 1 / bigN (exp κ) * (δ * (exp c * ∫ τ in W..θ, exp (-pOf κ θ τ))) := mul_le_mul_of_nonneg_left t (by positivity)
    _ = δ * exp c * (1 / bigN (exp κ) * ∫ τ in W..θ, exp (-pOf κ θ τ)) := by ring
    _ ≤ _ := mul_le_of_le_one_right (by positivity) one

/-! ## The sums over a net -/

/-- A stretch from `a` to `b` is a piece, or a shorter one inside it, for which `ε(ϱ)` of the page is at most `ε`. -/
def Covered (k ε a b : ℝ) : Prop :=
  ∃ (p : Piece) (P₀ P₁ P₂ : ℝ), (∀ x, |x - p.v| ≤ p.X → P₀ ≤ k * phi x) ∧ (∀ w ∈ Icc p.a p.b, P₁ ≤ k * phi w) ∧ (∀ w ∈ Icc p.a p.b, k * phi w ≤ P₂) ∧ 0 ≤ P₁ ∧ p.share k P₀ P₁ P₂ ≤ ε ∧ p.a ≤ a ∧ b ≤ p.b

/-- The places `x 0, …, x n` of `w`, each stretch between two of them covered. (Two of them may be the same.) -/
structure Net (k ε : ℝ) (x : ℕ → ℝ) (n : ℕ) : Prop where
  up : ∀ i < n, x i ≤ x (i + 1)
  cov : ∀ i < n, Covered k ε (x i) (x (i + 1))

/-- The sum over the net for `f`. -/
noncomputable def netSum (G : Rule) (x : ℕ → ℝ) (n : ℕ) (f : ℝ → ℝ) : ℝ := ∑ i ∈ Finset.range n, sum12 G (x i) (x (i + 1)) f

variable {G : Rule} {k ε : ℝ} {x : ℕ → ℝ} {n : ℕ}

lemma Net.le (h : Net k ε x n) : x 0 ≤ x n := by
  induction n with
  | zero => exact le_rfl
  | succ n ih => exact (ih ⟨fun i hi => h.up i (by omega), fun i hi => h.cov i (by omega)⟩).trans (h.up n (by omega))

/-- What is so for each stretch is so for the net. -/
lemma net_off (h : Net k ε x n) {f g : ℝ → ℝ} (cf : Continuous f) (cg : Continuous g) (one : ∀ a b, a < b → Covered k ε a b → |sum12 G a b f - ∫ w in a..b, f w| ≤ ε * ∫ w in a..b, g w) :
    |netSum G x n f - ∫ w in (x 0)..(x n), f w| ≤ ε * ∫ w in (x 0)..(x n), g w := by
  unfold netSum
  rw [← intervalIntegral.sum_integral_adjacent_intervals (f := f) fun i _ => cf.intervalIntegrable _ _, ← intervalIntegral.sum_integral_adjacent_intervals (f := g) fun i _ => cg.intervalIntegrable _ _, ← Finset.sum_sub_distrib, Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun i hi => ?_)
  have hi := Finset.mem_range.1 hi
  rcases (h.up i hi).eq_or_lt with e | e
  · rw [← e]; simp [sum12]
  · exact one _ _ e (h.cov i hi)

/-- The function of `w` that is summed for `σ^i ρ^j`. -/
noncomputable def facW (k : ℝ) (i j : ℕ) (w : ℝ) : ℝ := sigma k w ^ i * rise k w ^ j * exp (-(k * phi w))
/-- And for `h`. -/
noncomputable def heavyW (k w : ℝ) : ℝ := big k w ^ 3 * exp (big k w / 100) * exp (-(k * phi w))
/-- And for `Π`. -/
noncomputable def sizeW (k w : ℝ) : ℝ := big k w * exp (-(k * phi w))

lemma covered_fac (hk : 0 < k) {i j : ℕ} (hij : i + j ≤ 2) (a b : ℝ) (hab : a < b) (h : Covered k ε a b) : |sum12 G a b (facW k i j) - ∫ w in a..b, facW k i j w| ≤ ε * ∫ w in a..b, big k w ^ (i + j) * exp (-(k * phi w)) := by
  obtain ⟨p, P₀, P₁, P₂, h0, h1, h2, hP, hs, ha, hb⟩ := h
  refine (piece_products (G := G) hk h0 h1 h2 hP ha hab hb hij).trans (mul_le_mul_of_nonneg_right hs ?_)
  refine intervalIntegral.integral_nonneg hab.le fun w _ => ?_
  have := phi_nonneg w
  unfold big; positivity

lemma covered_heavy (hk : 0 < k) (a b : ℝ) (hab : a < b) (h : Covered k ε a b) : |sum12 G a b (heavyW k) - ∫ w in a..b, heavyW k w| ≤ ε * ∫ w in a..b, heavyW k w := by
  obtain ⟨p, P₀, P₁, P₂, h0, h1, h2, hP, hs, ha, hb⟩ := h
  refine (piece_heavy (G := G) hk h0 h1 h2 hP ha hab hb).trans (mul_le_mul_of_nonneg_right hs ?_)
  refine intervalIntegral.integral_nonneg hab.le fun w _ => ?_
  have := phi_nonneg w
  simp only [heavyW, big]; positivity

/-- From `w` to the log of the age. -/
lemma shift_net {F : ℝ → ℝ} {f : ℝ → ℝ} (hf : ∀ τ, F τ * exp (gOf κ θ τ) = f (τ - θ) / bigN (exp κ)) {a b : ℝ} (hab : a ≤ b) : (∫ w in a..b, f w) / bigN (exp κ) = ∫ τ in Ioc (a + θ) (b + θ), F τ * exp (gOf κ θ τ) := by
  rw [← intervalIntegral.integral_of_le (by linarith), ← intervalIntegral.integral_div]
  simp only [hf]
  rw [intervalIntegral.integral_comp_sub_right (fun w => f w / bigN (exp κ)) θ]
  simp

lemma fac_shift (κ θ : ℝ) (i j : ℕ) (τ : ℝ) : fac κ θ i j τ * exp (gOf κ θ τ) = facW (exp κ) i j (τ - θ) / bigN (exp κ) := by
  have e : ris κ θ τ = rise (exp κ) (τ - θ) := by
    have hk := exp_pos κ
    have r : 0 < √(exp κ) := sqrt_pos.2 hk
    have q := reach_one κ
    unfold ris rise eOf
    change _ = √(exp κ) / reach κ * _
    nth_rewrite 1 [← mul_self_sqrt hk.le]
    field_simp
  rw [exp_gOf]; unfold fac facW; rw [e]; unfold sig sigma pOf; ring

lemma weight_shift (κ θ : ℝ) (m : ℕ) (c τ : ℝ) : weight m c κ θ τ * exp (gOf κ θ τ) = (big (exp κ) (τ - θ) ^ m * exp (c * big (exp κ) (τ - θ)) * exp (-(exp κ * phi (τ - θ)))) / bigN (exp κ) := by
  rw [exp_gOf]; unfold weight size big pOf; ring

/-- The sum over the net from the age on, against the whole integral beyond it. -/
lemma net_beyond {F f : ℝ → ℝ} {K : ℝ} (hf : ∀ τ, F τ * exp (gOf κ θ τ) = f (τ - θ) / bigN (exp κ)) (cf : Continuous f) (iF : Integrable fun τ => F τ * exp (gOf κ θ τ)) (iw : Integrable fun τ => weight m c κ θ τ * exp (gOf κ θ τ))
    (bound : ∀ τ, |F τ| ≤ K * weight m c κ θ τ) (h : Net (exp κ) ε x n) (hε : 0 ≤ ε) (h0 : x 0 = q - θ)
    (one : ∀ a b, a < b → Covered (exp κ) ε a b → |sum12 G a b f - ∫ w in a..b, f w| ≤ ε * ∫ w in a..b, big (exp κ) w ^ m * exp (c * big (exp κ) w) * exp (-(exp κ * phi w)))
    (tail : cutOn (Ioi (x n + θ)) (weight m c κ θ) κ θ ≤ δ * cutOn (Ioi q) (weight m c κ θ) κ θ) (hK : 0 ≤ K) :
    |netSum G x n f / bigN (exp κ) - cutOn (Ioi q) F κ θ| ≤ (ε + K * δ) * cutOn (Ioi q) (weight m c κ θ) κ θ := by
  have hN := bigN_pos (exp_pos κ)
  have cp := continuous_phi
  have le := h.le
  have o := net_off h cf (g := fun w => big (exp κ) w ^ m * exp (c * big (exp κ) w) * exp (-(exp κ * phi w))) (by unfold big; fun_prop) one
  have s1 := shift_net (κ := κ) (θ := θ) hf le
  have s2 := shift_net (κ := κ) (θ := θ) (F := weight m c κ θ) (f := fun w => big (exp κ) w ^ m * exp (c * big (exp κ) w) * exp (-(exp κ * phi w))) (weight_shift κ θ m c) le
  have e0 : x 0 + θ = q := by rw [h0]; ring
  rw [e0] at s1 s2
  have hq : q ≤ x n + θ := by linarith
  have sp : ∀ {W : ℝ → ℝ}, Integrable (fun τ => W τ * exp (gOf κ θ τ)) → cutOn (Ioi q) W κ θ = (∫ τ in Ioc q (x n + θ), W τ * exp (gOf κ θ τ)) + cutOn (Ioi (x n + θ)) W κ θ := fun i => by
    unfold cutOn
    rw [← setIntegral_union (Ioc_disjoint_Ioi le_rfl) measurableSet_Ioi i.integrableOn i.integrableOn, Ioc_union_Ioi_eq_Ioi hq]
  have t1 : |cutOn (Ioi (x n + θ)) F κ θ| ≤ K * cutOn (Ioi (x n + θ)) (weight m c κ θ) κ θ := by
    have := norm_integral_le_of_norm_le (μ := volume.restrict (Ioi (x n + θ))) (iw.integrableOn.const_mul K) (f := fun τ => F τ * exp (gOf κ θ τ)) (Eventually.of_forall fun τ => by
      rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le, ← mul_assoc]; exact mul_le_mul_of_nonneg_right (bound τ) (exp_pos _).le)
    rw [integral_const_mul] at this; exact this
  have t2 : |netSum G x n f / bigN (exp κ) - ∫ τ in Ioc q (x n + θ), F τ * exp (gOf κ θ τ)| ≤ ε * ∫ τ in Ioc q (x n + θ), weight m c κ θ τ * exp (gOf κ θ τ) := by
    rw [← s1, ← s2, ← sub_div, abs_div, abs_of_pos hN, mul_div_assoc']
    exact div_le_div_of_nonneg_right o hN.le
  have w0 : 0 ≤ cutOn (Ioi (x n + θ)) (weight m c κ θ) κ θ := integral_nonneg fun τ => (mul_pos (weight_pos _ _ _ _ _) (exp_pos _)).le
  have sw := sp iw
  have t3 := mul_le_mul_of_nonneg_left tail hK
  have t4 := mul_nonneg hε w0
  rw [sp iF, sub_add_eq_sub_sub]
  refine (abs_sub _ _).trans ?_
  rw [add_mul]
  have t5 : ε * cutOn (Ioi q) (weight m c κ θ) κ θ = ε * (∫ τ in Ioc q (x n + θ), weight m c κ θ τ * exp (gOf κ θ τ)) + ε * cutOn (Ioi (x n + θ)) (weight m c κ θ) κ θ := by rw [sw]; ring
  linarith

/-- The sum over the net up to the age, against the whole integral up to it. An age before the net has no sum. -/
lemma net_before {F f : ℝ → ℝ} {K W : ℝ} (hf : ∀ τ, F τ * exp (gOf κ θ τ) = f (τ - θ) / bigN (exp κ)) (cf : Continuous f) (iF : Integrable fun τ => F τ * exp (gOf κ θ τ)) (iw : Integrable fun τ => weight m c κ θ τ * exp (gOf κ θ τ))
    (bound : ∀ τ, |F τ| ≤ K * weight m c κ θ τ) (h : Net (exp κ) ε x n) (hε : 0 ≤ ε) (h0 : x 0 = W) (hn : x n = max (q - θ) W)
    (one : ∀ a b, a < b → Covered (exp κ) ε a b → |sum12 G a b f - ∫ w in a..b, f w| ≤ ε * ∫ w in a..b, big (exp κ) w ^ m * exp (c * big (exp κ) w) * exp (-(exp κ * phi w)))
    (tail : cutOn (Iic (W + θ)) (weight m c κ θ) κ θ ≤ δ) (hK : 0 ≤ K) :
    |netSum G x n f / bigN (exp κ) - cutOn (Iic q) F κ θ| ≤ ε * cutOn (Iic q) (weight m c κ θ) κ θ + K * δ := by
  have hN := bigN_pos (exp_pos κ)
  have cp := continuous_phi
  have le := h.le
  have o := net_off h cf (g := fun w => big (exp κ) w ^ m * exp (c * big (exp κ) w) * exp (-(exp κ * phi w))) (by unfold big; fun_prop) one
  have s1 := shift_net (κ := κ) (θ := θ) hf le
  have s2 := shift_net (κ := κ) (θ := θ) (F := weight m c κ θ) (f := fun w => big (exp κ) w ^ m * exp (c * big (exp κ) w) * exp (-(exp κ * phi w))) (weight_shift κ θ m c) le
  set L := min q (W + θ) with hL
  -- up to the age is the net and what is before it
  have ends : Ioc (x 0 + θ) (x n + θ) = Ioc L q := by
    rw [h0, hn, hL]
    rcases le_total q (W + θ) with a | a
    · rw [min_eq_left a, max_eq_right (by linarith), Ioc_self, Ioc_self]
    · rw [min_eq_right a, max_eq_left (by linarith)]; congr 1; ring
  rw [ends] at s1 s2
  have Lq : L ≤ q := min_le_left _ _
  have sp : ∀ {W : ℝ → ℝ}, Integrable (fun τ => W τ * exp (gOf κ θ τ)) → cutOn (Iic q) W κ θ = cutOn (Iic L) W κ θ + ∫ τ in Ioc L q, W τ * exp (gOf κ θ τ) := fun i => by
    unfold cutOn
    rw [← setIntegral_union (Iic_disjoint_Ioc le_rfl) measurableSet_Ioc i.integrableOn i.integrableOn, Iic_union_Ioc_eq_Iic Lq]
  have t1 : |cutOn (Iic L) F κ θ| ≤ K * cutOn (Iic L) (weight m c κ θ) κ θ := by
    have := norm_integral_le_of_norm_le (μ := volume.restrict (Iic L)) (iw.integrableOn.const_mul K) (f := fun τ => F τ * exp (gOf κ θ τ)) (Eventually.of_forall fun τ => by
      rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le, ← mul_assoc]; exact mul_le_mul_of_nonneg_right (bound τ) (exp_pos _).le)
    rw [integral_const_mul] at this; exact this
  have tail' : cutOn (Iic L) (weight m c κ θ) κ θ ≤ δ := le_trans (setIntegral_mono_set iw.integrableOn (Eventually.of_forall fun τ => (mul_pos (weight_pos _ _ _ _ _) (exp_pos _)).le) (Eventually.of_forall fun τ hτ => Iic_subset_Iic.2 (min_le_right _ _) hτ)) tail
  have t2 : |netSum G x n f / bigN (exp κ) - ∫ τ in Ioc L q, F τ * exp (gOf κ θ τ)| ≤ ε * ∫ τ in Ioc L q, weight m c κ θ τ * exp (gOf κ θ τ) := by
    rw [← s1, ← s2, ← sub_div, abs_div, abs_of_pos hN, mul_div_assoc']
    exact div_le_div_of_nonneg_right o hN.le
  have w0 : 0 ≤ cutOn (Iic L) (weight m c κ θ) κ θ := integral_nonneg fun τ => (mul_pos (weight_pos _ _ _ _ _) (exp_pos _)).le
  have t3 := mul_le_mul_of_nonneg_left tail' hK
  have t4 := mul_nonneg hε w0
  rw [sp iF, sp iw, show netSum G x n f / bigN (exp κ) - (cutOn (Iic L) F κ θ + ∫ τ in Ioc L q, F τ * exp (gOf κ θ τ)) = (netSum G x n f / bigN (exp κ) - ∫ τ in Ioc L q, F τ * exp (gOf κ θ τ)) - cutOn (Iic L) F κ θ by ring]
  refine (abs_sub _ _).trans ?_
  linarith

/-! ## So the sums are as near as is asked -/

/-- The sums for `σ^i ρ^j e^{-P} / N` over a net. -/
noncomputable def sums (G : Rule) (κ : ℝ) (x : ℕ → ℝ) (n i j : ℕ) : ℝ := netSum G x n (facW (exp κ) i j) / bigN (exp κ)

/-- The sum for `h e^{-P} / N`. -/
noncomputable def heavySum (G : Rule) (κ : ℝ) (x : ℕ → ℝ) (n : ℕ) : ℝ := netSum G x n (heavyW (exp κ)) / bigN (exp κ)

/-- The sum for `Π e^{-P} / N`. -/
noncomputable def sizeSum (G : Rule) (κ : ℝ) (x : ℕ → ℝ) (n : ℕ) : ℝ := (1 + beta (exp κ)) * sums G κ x n 0 0 - sums G κ x n 1 0

lemma continuous_facW (k : ℝ) (i j : ℕ) : Continuous (facW k i j) := by have := continuous_phi; unfold facW sigma rise; fun_prop
lemma continuous_heavyW (k : ℝ) : Continuous (heavyW k) := by have := continuous_phi; unfold heavyW big; fun_prop

lemma weight_zero (κ θ : ℝ) (m : ℕ) : weight m 0 κ θ = fun τ => size κ θ τ ^ m := by funext τ; simp [weight]
lemma weight_heavy (κ θ : ℝ) : weight 3 (1 / 100) κ θ = heavy κ θ := by funext τ; unfold weight heavy; congr 2; ring

lemma small_powers {m : ℕ} (hm : m ≤ 2) {t : ℝ} (ht : 60.5 ≤ t) : 1.1 * ((1 + t) ^ m * exp (0 * t - t)) ≤ 1 / 10 ^ 22 * (1 - exp (-t)) := by
  refine le_trans ?_ (rise_small ht).1
  rw [zero_mul, zero_sub]
  have : (1 + t) ^ m ≤ (1 + t) ^ 2 := pow_le_pow_right₀ (by linarith) hm
  gcongr

lemma small_heavy {t : ℝ} (ht : 60.5 ≤ t) : 1.1 * ((1 + t) ^ 3 * exp (1 / 100 * t - t)) ≤ 5 / 10 ^ 21 * (1 - exp (-t)) := by
  have := (rise_small ht).2
  rwa [show 1 / 100 * t - t = t / 100 - t by ring]

lemma fac_weight (κ θ : ℝ) {i j : ℕ} (h : i + j ≤ 2) (τ : ℝ) : |fac κ θ i j τ| ≤ 10 * weight (i + j) 0 κ θ τ := by
  rw [weight_zero]
  refine (fac_le κ θ i j τ).trans (mul_le_mul_of_nonneg_right ?_ (by have := size_one κ θ τ; positivity))
  calc (2.71 : ℝ) ^ j ≤ 2.71 ^ 2 := pow_le_pow_right₀ (by norm_num) (by omega)
    _ ≤ 10 := by norm_num

lemma covered_fac' (hk : 0 < k) {i j : ℕ} (hij : i + j ≤ 2) (a b : ℝ) (hab : a < b) (h : Covered k ε a b) :
    |sum12 G a b (facW k i j) - ∫ w in a..b, facW k i j w| ≤ ε * ∫ w in a..b, big k w ^ (i + j) * exp (0 * big k w) * exp (-(k * phi w)) := by
  have := covered_fac (G := G) hk hij a b hab h
  simpa only [zero_mul, exp_zero, mul_one] using this

lemma covered_heavy' (hk : 0 < k) (a b : ℝ) (hab : a < b) (h : Covered k ε a b) : |sum12 G a b (heavyW k) - ∫ w in a..b, heavyW k w| ≤ ε * ∫ w in a..b, big k w ^ 3 * exp (1 / 100 * big k w) * exp (-(k * phi w)) := by
  have e : (fun w => big k w ^ 3 * exp (1 / 100 * big k w) * exp (-(k * phi w))) = heavyW k := funext fun w => by
    have : 1 / 100 * big k w = big k w / 100 := by ring
    rw [this]; rfl
  rw [e]; exact covered_heavy hk a b hab h

lemma heavy_shift (κ θ τ : ℝ) : heavy κ θ τ * exp (gOf κ θ τ) = heavyW (exp κ) (τ - θ) / bigN (exp κ) := by rw [exp_gOf]; unfold heavy heavyW size big pOf; ring

lemma integrable_weight (κ θ : ℝ) {m : ℕ} (hm : m ≤ 3) : Integrable fun τ => weight m 0 κ θ τ * exp (gOf κ θ τ) := by rw [weight_zero]; exact integrable_pow κ θ hm

/-- **Lemma 3 (ii)** of gamma_direct.rst, what is not summed: a net from a unit's place `w_c` on, up to where `P` is above that at `max(w_c, 0)` by 60.5, gives the integrals beyond the age, to `ε + 10⁻²⁰` of those of `Π^{i+j}`, and that of `h` to the same share of itself. -/
theorem sums_beyond (h : Net (exp κ) ε x n) (hε : 0 ≤ ε) (h0 : x 0 = q - θ) (h1 : 0 ≤ x n) (rise : exp κ * phi (max (q - θ) 0) + 60.5 ≤ exp κ * phi (x n)) :
    Near (Ioi q) (ε + 1 / 10 ^ 20) 0 κ θ (sums G κ x n) ∧ |heavySum G κ x n - cutOn (Ioi q) (heavy κ θ) κ θ| ≤ (ε + 1 / 10 ^ 20) * cutOn (Ioi q) (heavy κ θ) κ θ := by
  have hk := exp_pos κ
  have hW : max q θ ≤ x n + θ := max_le (by linarith [h.le]) (by linarith)
  have rise' : pOf κ θ (max q θ) + 60.5 ≤ pOf κ θ (x n + θ) := by
    unfold pOf
    have e : max q θ - θ = max (q - θ) 0 := by rw [← max_sub_sub_right, sub_self]
    rw [e, add_sub_cancel_right]; exact rise
  constructor
  · intro i j hij
    have t := right_tail (κ := κ) (θ := θ) (q := q) (m := i + j) (c := 0) (δ := 1 / 10 ^ 22) (by omega) le_rfl (by norm_num) (integrable_weight κ θ (by omega)) (fun t ht => small_powers hij ht) hW rise' (by norm_num)
    have b := net_beyond (G := G) (δ := 1 / 10 ^ 22) (fac_shift κ θ i j) (continuous_facW _ i j) (good_fac κ θ (by omega)).int (integrable_weight κ θ (m := i + j) (by omega)) (fac_weight κ θ hij) h hε h0 (covered_fac' hk hij) t (by norm_num)
    rw [weight_zero] at b
    refine b.trans ?_
    rw [add_zero]
    refine mul_le_mul_of_nonneg_right ?_ (power_nonneg _ _ _ _)
    linarith
  · have iw : Integrable fun τ => weight 3 (1 / 100) κ θ τ * exp (gOf κ θ τ) := by rw [weight_heavy]; exact integrable_heavy κ θ
    have t := right_tail (κ := κ) (θ := θ) (q := q) (m := 3) (c := 1 / 100) (δ := 5 / 10 ^ 21) le_rfl (by norm_num) le_rfl iw (fun t ht => small_heavy ht) hW rise' (by norm_num)
    have b := net_beyond (G := G) (K := 1) (δ := 5 / 10 ^ 21) (heavy_shift κ θ) (continuous_heavyW _) (integrable_heavy κ θ) iw (fun τ => by rw [weight_heavy, one_mul, abs_of_pos (heavy_pos κ θ τ)]) h hε h0 (covered_heavy' hk) t (by norm_num)
    rw [weight_heavy] at b
    refine b.trans (mul_le_mul_of_nonneg_right ?_ ?_)
    · linarith
    · exact integral_nonneg fun τ => (mul_pos (heavy_pos _ _ _) (exp_pos _)).le

/-- **Lemma 3 (ii)** of gamma_direct.rst, what is not summed on the other side: a net from its left end `W`, where `P` is at least 60.5, up to a unit's place `w_c` (nothing if that is before the net) gives the integrals up to the age, to `ε` of those of `Π^{i+j}` and `10⁻²⁰ / 2`, and that of `h` to `ε` of itself and `10⁻²⁰`. -/
theorem sums_before {W : ℝ} (h : Net (exp κ) ε x n) (hε : 0 ≤ ε) (h0 : x 0 = W) (hn : x n = max (q - θ) W) (hW : W ≤ 0) (rise : 60.5 ≤ exp κ * phi W) :
    Near (Iic q) ε (1 / 10 ^ 20 / 2) κ θ (sums G κ x n) ∧ |heavySum G κ x n - cutOn (Iic q) (heavy κ θ) κ θ| ≤ ε * cutOn (Iic q) (heavy κ θ) κ θ + 1 / 10 ^ 20 := by
  have hk := exp_pos κ
  have rise' : 60.5 ≤ pOf κ θ (W + θ) := by unfold pOf; rwa [add_sub_cancel_right]
  constructor
  · intro i j hij
    have t := left_tail (κ := κ) (θ := θ) (m := i + j) (c := 0) (δ := 1 / 10 ^ 22) (by omega) le_rfl (by norm_num) (integrable_weight κ θ (by omega)) (fun t ht => small_powers hij ht) (by linarith : W + θ ≤ θ) rise' (by norm_num)
    have b := net_before (G := G) (fac_shift κ θ i j) (continuous_facW _ i j) (good_fac κ θ (by omega)).int (integrable_weight κ θ (m := i + j) (by omega)) (fac_weight κ θ hij) h hε h0 hn (covered_fac' hk hij) t (by norm_num)
    rw [weight_zero, exp_zero] at b
    refine b.trans (add_le_add le_rfl (by norm_num))
  · have iw : Integrable fun τ => weight 3 (1 / 100) κ θ τ * exp (gOf κ θ τ) := by rw [weight_heavy]; exact integrable_heavy κ θ
    have t := left_tail (κ := κ) (θ := θ) (m := 3) (c := 1 / 100) (δ := 5 / 10 ^ 21) le_rfl (by norm_num) le_rfl iw (fun t ht => small_heavy ht) (by linarith : W + θ ≤ θ) rise' (by norm_num)
    have b := net_before (G := G) (K := 1) (heavy_shift κ θ) (continuous_heavyW _) (integrable_heavy κ θ) iw (fun τ => by rw [weight_heavy, one_mul, abs_of_pos (heavy_pos κ θ τ)]) h hε h0 hn (covered_heavy' hk) t (by norm_num)
    rw [weight_heavy] at b
    refine b.trans (add_le_add le_rfl ?_)
    have : exp (1 / 100 : ℝ) ≤ 2 := by
      have := exp_one_lt_d9
      have h2 : exp (1 / 100 : ℝ) ^ 100 = exp 1 := by rw [← exp_nat_mul]; norm_num
      by_contra hc
      have h3 : (2 : ℝ) ^ 100 ≤ exp (1 / 100 : ℝ) ^ 100 := pow_le_pow_left₀ (by norm_num) (not_le.1 hc).le _
      rw [h2] at h3
      have : (3 : ℝ) < 2 ^ 100 := by norm_num
      linarith
    linarith

end Surpyval.GammaDirectNet

#print axioms Surpyval.GammaDirectNet.sums_beyond
#print axioms Surpyval.GammaDirectNet.sums_before
