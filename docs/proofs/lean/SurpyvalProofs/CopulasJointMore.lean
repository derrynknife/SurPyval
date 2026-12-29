import SurpyvalProofs.CopulasJointRows

/-!
# Step 3 of Theorem 14: the Gumbel and the Gaussian

`docs/proofs/copulas.rst`, Theorem 14, step 3.
-/

open Real Set Filter Topology

namespace Surpyval.CopulasJoint

open FirstPageLaw FirstPageMembers

/-! ## The Gumbel -/

noncomputable def gumbelD (L : Law) (z₁ z₂ : ℝ) : ℝ := |log (-log (L.F z₁)) - log (-log (L.F z₂))|
noncomputable def gumbelE (L : Law) (z₁ z₂ : ℝ) : ℝ :=
  log (max 1 (1 / -log (min (L.F z₁) (L.F z₂)))) - log (max (L.F z₁) (L.F z₂))

lemma neg_log_pos (L : Law) (z : ℝ) : 0 < -log (L.F z) := neg_pos.mpr (log_neg (L.F_pos z) (L.F_lt_one z))

/-- `-log x ≤ 32 x^(-1/32)`. -/
lemma log_power {x : ℝ} (hx : 0 < x) : -log x ≤ 32 * x ^ (-(1 / 32) : ℝ) := by
  have := log_le_sub_one_of_pos (rpow_pos_of_pos hx (-(1 / 32) : ℝ))
  rw [log_rpow hx] at this
  linarith

theorem gumbel_raw {L : Law} (h : Tame L) : Raw L (gumbelD L) (gumbelE L) := by
  refine ⟨fun z₁ z₂ => ⟨abs_sub_comm _ _, by unfold gumbelE; rw [max_comm (L.F z₁), min_comm (L.F z₁)]⟩,
    fun e he => ?_⟩
  obtain ⟨m, hm⟩ := median L
  obtain ⟨C, C0, hC⟩ := dens_pair h he
  obtain ⟨D, D0, hD⟩ := over_larger h he
  obtain ⟨j, j0, hj⟩ := low_ratio L (m + 1)
  obtain ⟨k, k0, hk⟩ := high_ratio L m
  refine ⟨min (k / 2) (j / 32), by positivity, 2 * C + 2 * D, by positivity, fun z₁ z₂ h12 => ?_⟩
  have q0 := pairSide_pos L z₁ z₂
  have q1 := pairSide_le L z₁ z₂
  have f1 := L.F_pos z₁
  have f2 := L.F_pos z₂
  have g1 := L.F_lt_one z₁
  have g2 := L.F_lt_one z₂
  have mo := L.F_mono.monotone h12
  have P := rpow_pos_of_pos q0 (1 / 4)
  have x0 := neg_log_pos L z₁
  have we : weightOf L (gumbelE L) z₁ z₂ = L.φ z₁ * L.φ z₂ / L.F z₂ * max 1 (1 / -log (L.F z₁)) := by
    rw [weightOf, gumbelE, max_eq_right mo, min_eq_left mo, exp_sub, exp_log f2,
      exp_log (lt_max_of_lt_left one_pos)]; ring
  have φφ := mul_pos (L.φ_pos z₁) (L.φ_pos z₂)
  constructor
  · rw [we]
    rcases le_total m z₁ with a | a
    · have m1 := L.F_mono.monotone a
      rw [hm] at m1
      have s1 : side L z₁ = 1 - L.F z₁ := min_eq_right (by linarith)
      have s2 : side L z₂ = 1 - L.F z₂ := min_eq_right (by linarith)
      have r := root_le (side_pos L z₁) (side_pos L z₂) (by rw [s1, s2]; linarith)
      rw [← pairSide] at r
      have r0 := rpow_pos_of_pos q0 (1 / 2)
      -- `max (1, 1/x) ≤ q^(-1/2)`
      have mx : max 1 (1 / -log (L.F z₁)) ≤ 1 / pairSide L z₁ z₂ ^ (1 / 2 : ℝ) := by
        refine max_le ?_ ?_
        · rw [le_div_iff₀ r0, one_mul]; exact rpow_le_one q0.le q1 (by norm_num)
        · refine one_div_le_one_div_of_le r0 (r.trans ?_)
          rw [s1]; linarith [log_le_sub_one_of_pos f1]
      have b : L.φ z₁ * L.φ z₂ / L.F z₂ ≤ 2 * (C * pairSide L z₁ z₂ ^ (1 - e)) := by
        rw [div_le_iff₀ f2]; nlinarith [hC z₁ z₂]
      have pe := rpow_pos_of_pos q0 (1 - e)
      calc _ ≤ 2 * (C * pairSide L z₁ z₂ ^ (1 - e)) * (1 / pairSide L z₁ z₂ ^ (1 / 2 : ℝ)) :=
            mul_le_mul b mx (by positivity) (by positivity)
        _ = 2 * C * pairSide L z₁ z₂ ^ (1 - e - 1 / 2) := by rw [rpow_sub q0 (1 - e)]; ring
        _ ≤ 2 * C * pairSide L z₁ z₂ ^ (1 / 4 : ℝ) := mul_le_mul_of_nonneg_left
            (rpow_le_rpow_of_exponent_ge q0 q1 (by linarith [he.2])) (by positivity)
        _ ≤ _ := mul_le_mul_of_nonneg_right (by linarith) P.le
    · have m1 := L.F_mono.monotone a
      rw [hm] at m1
      have hx : 1 / 2 ≤ -log (L.F z₁) := by linarith [log_le_sub_one_of_pos f1]
      have mx : max 1 (1 / -log (L.F z₁)) ≤ 2 := max_le (by norm_num) (by rw [div_le_iff₀ x0]; linarith)
      calc _ ≤ D * pairSide L z₁ z₂ ^ (1 / 4 : ℝ) * 2 := mul_le_mul (hD z₁ z₂ h12) mx (by positivity) (by positivity)
        _ ≤ _ := by nlinarith [mul_pos C0 P]
  · intro lt
    right
    have M0 : 0 < min (z₂ - z₁) 1 := lt_min (by linarith) one_pos
    have r0 := rpow_pos_of_pos q0 (1 / 32)
    have r1 : pairSide L z₁ z₂ ^ (1 / 32 : ℝ) ≤ 1 := rpow_le_one q0.le q1 (by norm_num)
    have lm : log (L.F z₁) ≤ log (L.F z₂) := log_le_log f1 mo
    have dd : gumbelD L z₁ z₂ = -log (-log (L.F z₂)) - -log (-log (L.F z₁)) := by
      have := log_le_log (neg_log_pos L z₂) (neg_le_neg lm)
      rw [gumbelD, abs_of_nonneg (by linarith)]; ring
    have d : ∀ z, HasDerivAt (fun z => -log (-log (L.F z))) (L.φ z / L.F z / -log (L.F z)) z := fun z => by
      have := (((L.hasDeriv_F z).log (L.F_pos z).ne').fun_neg.log (neg_log_pos L z).ne').fun_neg
      refine this.congr_deriv ?_
      ring
    have mon : Monotone fun z => -log (-log (L.F z)) := fun x y hxy =>
      neg_le_neg (log_le_log (neg_log_pos L y) (neg_le_neg (log_le_log (L.F_pos x) (L.F_mono.monotone hxy))))
    rw [dd]
    rcases le_total m z₁ with a | a
    · have := rise_from (k := k / 2) d mon lt fun z hz => by
        have hz' : m ≤ z := a.trans hz.1
        have m1 := L.F_mono.monotone hz'
        rw [hm] at m1
        have fz := L.F_pos z
        have l0 := neg_log_pos L z
        -- `-log F ≤ 2 (1 - F)` for `F ≥ 1/2`
        have l1 : -log (L.F z) ≤ 2 * (1 - L.F z) := by
          have := log_le_sub_one_of_pos (inv_pos.mpr fz)
          rw [log_inv] at this
          have t : (L.F z)⁻¹ - 1 ≤ 2 * (1 - L.F z) := by
            have : (L.F z)⁻¹ - 1 = (1 - L.F z) / L.F z := by field_simp
            rw [this, div_le_iff₀ fz]; nlinarith [L.F_lt_one z]
          linarith
        have p := hk z hz'
        rw [div_div, le_div_iff₀ (by positivity)]
        have : L.F z * -log (L.F z) ≤ 2 * (1 - L.F z) :=
          (mul_le_of_le_one_left l0.le (L.F_lt_one z).le).trans l1
        nlinarith
      refine le_trans ?_ this
      calc _ ≤ k / 2 * min (z₂ - z₁) 1 * 1 := mul_le_mul (mul_le_mul_of_nonneg_right (min_le_left _ _) M0.le) r1
            r0.le (by positivity)
        _ = _ := mul_one _
    · have m1 := L.F_mono.monotone a
      rw [hm] at m1
      have s1 : side L z₁ = L.F z₁ := min_eq_left (by linarith)
      have := rise_from (k := j / 32 * pairSide L z₁ z₂ ^ (1 / 32 : ℝ)) d mon lt fun z hz => by
        have fz := L.F_pos z
        have l0 := neg_log_pos L z
        have p := hj z (by linarith [hz.2.trans (min_le_right z₂ (z₁ + 1))])
        have l2 : -log (L.F z) ≤ 32 * L.F z₁ ^ (-(1 / 32) : ℝ) :=
          (neg_le_neg (log_le_log f1 (L.F_mono.monotone hz.1))).trans (log_power f1)
        have b := rpow_pos_of_pos f1 (1 / 32)
        have qf : pairSide L z₁ z₂ ^ (1 / 32 : ℝ) ≤ L.F z₁ ^ (1 / 32 : ℝ) := by
          refine rpow_le_rpow q0.le ?_ (by norm_num)
          rw [pairSide, s1]
          exact mul_le_of_le_one_right f1.le ((side_half L z₂).trans (by norm_num))
        rw [rpow_neg f1.le, ← div_eq_mul_inv, le_div_iff₀ b] at l2
        rw [le_div_iff₀ l0]
        have ratio : j ≤ L.φ z / L.F z := (le_div_iff₀ fz).mpr p
        calc j / 32 * pairSide L z₁ z₂ ^ (1 / 32 : ℝ) * -log (L.F z)
            ≤ j / 32 * L.F z₁ ^ (1 / 32 : ℝ) * -log (L.F z) :=
              mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left qf (by positivity)) l0.le
          _ = j / 32 * (-log (L.F z) * L.F z₁ ^ (1 / 32 : ℝ)) := by ring
          _ ≤ j / 32 * 32 := mul_le_mul_of_nonneg_left l2 (by positivity)
          _ = j := by ring
          _ ≤ _ := ratio
      refine le_trans ?_ this
      calc _ ≤ j / 32 * min (z₂ - z₁) 1 * pairSide L z₁ z₂ ^ (1 / 32 : ℝ) :=
            mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_right (min_le_right _ _) M0.le) r0.le
        _ = _ := by ring

/-! ## The Gaussian -/

/-- The normal score of a place. -/
noncomputable def nscore (L : Law) (z : ℝ) : ℝ := Function.invFun normal.F (L.F z)

lemma nscore_spec (L : Law) (z : ℝ) : normal.F (nscore L z) = L.F z := by
  refine Function.invFun_eq ?_
  obtain ⟨a, ha⟩ := (normal.bot.eventually_lt_const (L.F_pos z)).exists
  obtain ⟨b, hb⟩ := (normal.top.eventually_const_lt (L.F_lt_one z)).exists
  have hab : a ≤ b := (normal.F_mono.lt_iff_lt.mp (ha.trans hb)).le
  obtain ⟨m, -, hm⟩ := intermediate_value_Icc hab normal.continuous_F.continuousOn ⟨ha.le, hb.le⟩
  exact ⟨m, hm⟩

lemma nscore_mono (L : Law) : StrictMono (nscore L) := fun a b hab => by
  rw [← normal.F_mono.lt_iff_lt, nscore_spec, nscore_spec]; exact L.F_mono hab

lemma nscore_cont (L : Law) : Continuous (nscore L) := continuous_iff_continuousAt.mpr fun z => by
  refine Metric.tendsto_nhds.mpr fun ε hε => ?_
  have h1 : normal.F (nscore L z - ε) < L.F z := by
    rw [← nscore_spec L z]; exact normal.F_mono (by linarith)
  have h2 : L.F z < normal.F (nscore L z + ε) := by
    nth_rewrite 1 [← nscore_spec L z]; exact normal.F_mono (by linarith)
  have c := L.continuous_F.tendsto z
  filter_upwards [c.eventually_const_lt h1, c.eventually_lt_const h2] with y y1 y2
  rw [← nscore_spec L y] at y1 y2
  have k1 := normal.F_mono.lt_iff_lt.mp y1
  have k2 := normal.F_mono.lt_iff_lt.mp y2
  rw [Real.dist_eq, abs_lt]; constructor <;> linarith

lemma nscore_slope (L : Law) (z : ℝ) : HasDerivAt (nscore L) (L.φ z / normal.φ (nscore L z)) z := by
  -- the derivative of an inverse, through the slope of `normal.F`
  have c : Tendsto (nscore L) (𝓝[≠] z) (𝓝[≠] (nscore L z)) :=
    tendsto_nhdsWithin_iff.mpr ⟨((nscore_cont L).tendsto z).mono_left nhdsWithin_le_nhds,
      eventually_mem_nhdsWithin.mono fun y hy => (nscore_mono L).injective.ne hy⟩
  have s1 := (hasDerivAt_iff_tendsto_slope.mp (normal.hasDeriv_F (nscore L z))).comp c
  have s2 := hasDerivAt_iff_tendsto_slope.mp (L.hasDeriv_F z)
  refine hasDerivAt_iff_tendsto_slope.mpr ((s2.div s1 (normal.φ_pos _).ne').congr' ?_)
  filter_upwards [self_mem_nhdsWithin] with y hy
  have ne : nscore L y - nscore L z ≠ 0 := sub_ne_zero.mpr ((nscore_mono L).injective.ne hy)
  have nf : L.F y - L.F z ≠ 0 := sub_ne_zero.mpr (L.F_mono.injective.ne hy)
  have ny : y - z ≠ 0 := sub_ne_zero.mpr hy
  simp only [Pi.div_apply, Function.comp, slope_def_field, nscore_spec]
  field_simp

noncomputable def gaussD (L : Law) (z₁ z₂ : ℝ) : ℝ := |nscore L z₁ - nscore L z₂|
noncomputable def gaussE (L : Law) (z₁ z₂ : ℝ) : ℝ := (nscore L z₁ ^ 2 + nscore L z₂ ^ 2) / 4

lemma side_nscore (L : Law) (z : ℝ) : side normal (nscore L z) = side L z := by simp only [side, nscore_spec]

/-- `e^(a² / 4) ≤ C p^(-1/2)`. -/
lemma score_exp (L : Law) : ∃ C > 0, ∀ z, exp (nscore L z ^ 2 / 4) ≤ C * side L z ^ (-(1 / 2) : ℝ) := by
  obtain ⟨k, k0, hk⟩ := side_le_dens normal
  have s : 0 < √(2 * π) := sqrt_pos.mpr (by positivity)
  refine ⟨(k * √(2 * π)) ^ (-(1 / 2) : ℝ), rpow_pos_of_pos (by positivity) _, fun z => ?_⟩
  have p := side_pos L z
  have a := hk (nscore L z)
  rw [side_nscore] at a
  have φe : normal.φ (nscore L z) = exp (-nscore L z ^ 2 / 2) / √(2 * π) := by
    change exp (-nscore L z ^ 2 / 2 - log (√(2 * π))) = _
    rw [exp_sub, exp_log s]
  rw [φe, le_div_iff₀ s] at a
  have b : 0 < k * √(2 * π) * side L z := by positivity
  have c := rpow_le_rpow_of_nonpos b (show k * √(2 * π) * side L z ≤ exp (-nscore L z ^ 2 / 2) by linarith)
    (show (-(1 / 2) : ℝ) ≤ 0 by norm_num)
  rw [← exp_mul, mul_rpow (by positivity) p.le] at c
  refine le_trans (le_of_eq ?_) c
  congr 1; ring

theorem gauss_raw {L : Law} (h : Tame L) : Raw L (gaussD L) (gaussE L) := by
  refine ⟨fun z₁ z₂ => ⟨abs_sub_comm _ _, by unfold gaussE; ring⟩, fun e he => ?_⟩
  obtain ⟨C, C0, hC⟩ := dens_pair h he
  obtain ⟨K, K0, hK⟩ := score_exp L
  obtain ⟨k, k0, hk⟩ := side_le_dens L
  obtain ⟨N, N0, hN⟩ := normal_tame.side (e := 1 / 32) ⟨by norm_num, by norm_num⟩
  refine ⟨k / N, by positivity, C * (K * K), by positivity, fun z₁ z₂ h12 => ?_⟩
  have q0 := pairSide_pos L z₁ z₂
  have q1 := pairSide_le L z₁ z₂
  constructor
  · have a : exp (gaussE L z₁ z₂) ≤ K * K * pairSide L z₁ z₂ ^ (-(1 / 2) : ℝ) := by
      have s1 := rpow_pos_of_pos (side_pos L z₁) (-(1 / 2) : ℝ)
      calc exp (gaussE L z₁ z₂) = exp (nscore L z₁ ^ 2 / 4) * exp (nscore L z₂ ^ 2 / 4) := by
            rw [← exp_add, gaussE]; congr 1; ring
        _ ≤ K * side L z₁ ^ (-(1 / 2) : ℝ) * (K * side L z₂ ^ (-(1 / 2) : ℝ)) :=
            mul_le_mul (hK z₁) (hK z₂) (exp_pos _).le (by positivity)
        _ = _ := by rw [pairSide, mul_rpow (side_pos L z₁).le (side_pos L z₂).le]; ring
    have pe := rpow_pos_of_pos q0 (1 - e)
    calc weightOf L (gaussE L) z₁ z₂ ≤ C * pairSide L z₁ z₂ ^ (1 - e)
          * (K * K * pairSide L z₁ z₂ ^ (-(1 / 2) : ℝ)) :=
          mul_le_mul (hC z₁ z₂) a (exp_pos _).le (by positivity)
      _ = C * (K * K) * pairSide L z₁ z₂ ^ (1 - e + -(1 / 2)) := by rw [rpow_add q0]; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left
          (rpow_le_rpow_of_exponent_ge q0 q1 (by linarith [he.2])) (by positivity)
  · intro lt
    right
    have dd : gaussD L z₁ z₂ = nscore L z₂ - nscore L z₁ := by
      rw [gaussD, abs_sub_comm, abs_of_pos (sub_pos.mpr (nscore_mono L lt))]
    rw [dd]
    have := rise_from (k := k / N * pairSide L z₁ z₂ ^ (1 / 32 : ℝ)) (nscore_slope L)
      (nscore_mono L).monotone lt fun z hz => by
        have hz2 : z ≤ z₂ := hz.2.trans (min_le_left _ _)
        have pz := side_pos L z
        -- between the two places the smaller chance is at least that at one end
        have ps : pairSide L z₁ z₂ ≤ side L z := by
          have h1 := side_half L z₁; have h2 := side_half L z₂
          have p1 := side_pos L z₁; have p2 := side_pos L z₂
          have a1 : side L z₁ ≤ L.F z := (min_le_left _ _).trans (L.F_mono.monotone hz.1)
          have a2 : side L z₂ ≤ 1 - L.F z := (min_le_right _ _).trans (by linarith [L.F_mono.monotone hz2])
          refine le_min ?_ ?_ <;> unfold pairSide <;> nlinarith
        have n := hN (nscore L z)
        rw [side_nscore] at n
        rw [le_div_iff₀ (normal.φ_pos _)]
        have b := rpow_pos_of_pos pz (1 - 1 / 32)
        have c := rpow_le_rpow q0.le ps (show (0 : ℝ) ≤ 1 / 32 by norm_num)
        have r0 := rpow_pos_of_pos q0 (1 / 32)
        calc k / N * pairSide L z₁ z₂ ^ (1 / 32 : ℝ) * normal.φ (nscore L z)
            ≤ k / N * side L z ^ (1 / 32 : ℝ) * (N * side L z ^ (1 - 1 / 32 : ℝ)) :=
              mul_le_mul (mul_le_mul_of_nonneg_left c (by positivity)) n (normal.φ_pos _).le (by positivity)
          _ = k * (side L z ^ (1 / 32 : ℝ) * side L z ^ (1 - 1 / 32 : ℝ)) := by field_simp
          _ = k * side L z := by rw [← rpow_add pz]; norm_num
          _ ≤ _ := hk z
    refine le_trans (le_of_eq ?_) this
    ring

end Surpyval.CopulasJoint
