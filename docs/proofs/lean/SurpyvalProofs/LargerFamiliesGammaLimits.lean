import SurpyvalProofs.LargerFamiliesTypes

/-!
The limit laws of the GeneralizedGamma, of larger_families.rst: the power law that stops at an age, and the Pareto law that begins at one.
-/

open Real Set MeasureTheory Filter Topology
open Surpyval.LargerFamiliesRows Surpyval.LargerFamiliesOneAge Surpyval.LargerFamiliesLaws Surpyval.LargerFamiliesGamma
open Surpyval.LargerFamiliesDensity Surpyval.LargerFamiliesBounded Surpyval.LargerFamiliesLimits Surpyval.LargerFamiliesTypes

namespace Surpyval.LargerFamiliesGammaLimits

/-! ## The density is continuous in `Q` too, through 0 -/

/-- The log density of `w` less that at 0. -/
noncomputable def hump (Q w : ℝ) : ℝ := if Q = 0 then -w ^ 2 / 2 else 1 / Q ^ 2 * (Q * w + 1 - exp (Q * w))

/-- `e^t` to its third term. -/
lemma exp_third {t : ℝ} (ht : |t| ≤ 1) : |exp t - 1 - t - t ^ 2 / 2| ≤ |t| ^ 3 := by
  have h := Real.exp_bound ht (n := 3) (by norm_num)
  have e : ∑ m ∈ Finset.range 3, t ^ m / (m.factorial : ℝ) = 1 + t + t ^ 2 / 2 := by
    simp [Finset.sum_range_succ, Nat.factorial]
  rw [e] at h
  have h2 : |t| ^ 3 * (((3 : ℕ).succ : ℝ) / ((Nat.factorial 3 : ℝ) * (3 : ℕ))) ≤ |t| ^ 3 := by
    refine mul_le_of_le_one_right (by positivity) ?_
    norm_num [Nat.factorial]
  rw [show exp t - 1 - t - t ^ 2 / 2 = exp t - (1 + t + t ^ 2 / 2) by ring]
  exact h.trans h2

lemma hump_near {Q w : ℝ} (h : |Q * w| ≤ 1) : |hump Q w + w ^ 2 / 2| ≤ |Q| * |w| ^ 3 := by
  unfold hump
  split_ifs with hQ
  · rw [show -w ^ 2 / 2 + w ^ 2 / 2 = 0 by ring, abs_zero]; positivity
  · have h1 := exp_third h
    have hQ2 : 0 < Q ^ 2 := by positivity
    have e : 1 / Q ^ 2 * (Q * w + 1 - exp (Q * w)) + w ^ 2 / 2 = -(exp (Q * w) - 1 - Q * w - (Q * w) ^ 2 / 2) / Q ^ 2 := by
      field_simp; ring
    rw [e, abs_div, abs_neg, abs_of_pos hQ2, div_le_iff₀ hQ2]
    refine h1.trans (le_of_eq ?_)
    rw [abs_mul, mul_pow, ← sq_abs Q]; ring

lemma hump_nonpos (Q w : ℝ) : hump Q w ≤ 0 := by
  unfold hump
  split_ifs
  · nlinarith [sq_nonneg w]
  · exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (by linarith [add_one_le_exp (Q * w)])

/-- It is jointly continuous. -/
lemma hump_tendsto {Qs ws : ℕ → ℝ} {Q w : ℝ} (hQ : Tendsto Qs atTop (𝓝 Q)) (hw : Tendsto ws atTop (𝓝 w)) :
    Tendsto (fun n => hump (Qs n) (ws n)) atTop (𝓝 (hump Q w)) := by
  rcases eq_or_ne Q 0 with rfl | h0
  · have e : hump 0 w = -w ^ 2 / 2 := ite_eq_left rfl
    have h1 : Tendsto (fun n => |Qs n * ws n|) atTop (𝓝 0) := by simpa using (hQ.mul hw).abs
    have h2 : Tendsto (fun n => |Qs n| * |ws n| ^ 3) atTop (𝓝 0) := by simpa using hQ.abs.mul (hw.abs.pow 3)
    have h3 : Tendsto (fun n => hump (Qs n) (ws n) + ws n ^ 2 / 2) atTop (𝓝 0) :=
      squeeze_zero_norm' ((h1.eventually_lt_const one_pos).mono fun n hn => hump_near hn.le) h2
    have h4 := h3.sub ((hw.pow 2).div_const 2)
    rw [e]
    refine (h4.congr fun n => by ring).trans (le_of_eq (by congr 1; ring))
  · have e : hump Q w = 1 / Q ^ 2 * (Q * w + 1 - exp (Q * w)) := ite_eq_right h0
    have h1 := hQ.mul hw
    have h2 : Tendsto (fun n => 1 / Qs n ^ 2 * (Qs n * ws n + 1 - exp (Qs n * ws n))) atTop (𝓝 (hump Q w)) := by
      rw [e]
      exact (tendsto_const_nhds.div (hQ.pow 2) (pow_ne_zero 2 h0)).mul
        ((h1.add_const 1).sub ((continuous_exp.tendsto _).comp h1))
    refine h2.congr' ((hQ.eventually_ne h0).mono fun n hn => ?_)
    exact (ite_eq_right hn).symm

lemma hump_concave (Q : ℝ) : ConcaveOn ℝ univ (hump Q) := by
  rcases eq_or_ne Q 0 with rfl | h0
  · have e : hump 0 = fun w => -(1 / 2 * w ^ 2) := by ext w; rw [hump, ite_eq_left rfl]; ring
    rw [e]
    exact ((Even.convexOn_pow (by norm_num : Even 2)).smul (by norm_num : (0 : ℝ) ≤ 1 / 2)).neg
  · have e : hump Q = fun w => 1 / Q ^ 2 * (Q * w + 1 - exp (Q * w)) := by ext w; rw [hump, ite_eq_right h0]
    have h1 : ConvexOn ℝ univ fun w : ℝ => exp (Q * w) := by
      have := convexOn_exp.comp_linearMap (LinearMap.lsmul ℝ ℝ Q)
      simpa [Function.comp_def] using this
    have h2 : ConcaveOn ℝ univ fun w : ℝ => Q * w + 1 := by
      refine ⟨convex_univ, fun x _ y _ a b _ _ hab => le_of_eq ?_⟩
      simp only [smul_eq_mul]
      obtain rfl : a = 1 - b := by linarith
      ring
    rw [e]
    exact ((h2.sub h1).smul (by positivity : (0 : ℝ) ≤ 1 / Q ^ 2))

/-- `ggLaw 0 1 Q` is its value at 0 times `e^hump`. -/
lemma ggLaw_hump (Q w : ℝ) : ggLaw 0 1 Q w = ggLaw 0 1 Q 0 * exp (hump Q w) := by
  rcases eq_or_ne Q 0 with rfl | h0
  · have e : ∀ w, ggLaw 0 1 0 w = 1 / (1 * √(2 * π)) * exp (-w ^ 2 / 2) := fun w => by
      rw [ggLaw, ite_eq_left rfl, sub_zero, div_one]
    have e0 : exp (-(0 : ℝ) ^ 2 / 2) = 1 := by norm_num
    rw [e, e, e0, mul_one, hump, ite_eq_left rfl]
  · have e : ∀ w, ggLaw 0 1 Q w = ggamma 0 1 Q w := fun w => by rw [ggLaw, ite_eq_right h0]
    have e2 : ∀ w, ggamma 0 1 Q w = |Q| * (1 / Q ^ 2) ^ (1 / Q ^ 2) / (1 * Gamma (1 / Q ^ 2)) *
        exp (1 / Q ^ 2 * (Q * w - exp (Q * w))) := fun w => by
      rw [ggamma, show (w - 0) / 1 = w by ring]
    rw [e, e, e2, e2, hump, ite_eq_right h0, mul_assoc, ← exp_add]
    congr 2
    rw [mul_zero, exp_zero]; ring

lemma ggLaw_zero (Q : ℝ) : ggLaw 0 1 Q 0 = (∫ w, exp (hump Q w))⁻¹ := by
  have h1 := (ggLaw_law (mu := 0) Q one_pos).2.2
  rw [integral_congr_ae (.of_forall (ggLaw_hump Q))] at h1
  rw [integral_const_mul] at h1
  exact eq_inv_of_mul_eq_one_left h1

lemma hump_integrable (Q : ℝ) : Integrable fun w => exp (hump Q w) := by
  have h := (ggLaw_law (mu := 0) Q one_pos)
  have h0 := h.1 0
  refine (h.2.1.const_mul (ggLaw 0 1 Q 0)⁻¹).congr (.of_forall fun w => ?_)
  simp only; rw [ggLaw_hump Q w, inv_mul_cancel_left₀ h0.ne']

lemma fall_integrable {e : ℝ} (he : 0 < e) : Integrable fun w : ℝ => exp (-e * |w|) := by
  rw [← integrableOn_univ, ← Iic_union_Ioi (a := (0 : ℝ)), integrableOn_union]
  constructor
  · refine (integrableOn_exp_mul_Iic he 0).congr_fun (fun w hw => ?_) measurableSet_Iic
    simp only; rw [abs_of_nonpos hw]; congr 1; ring
  · refine (integrableOn_exp_mul_Ioi (show -e < 0 by linarith) 0).congr_fun (fun w hw => ?_) measurableSet_Ioi
    simp only; rw [abs_of_pos hw]

/-- The density of `w` is jointly continuous in `Q` and `w`, the Normal's at `Q = 0`. -/
theorem ggLaw_tendsto {Qs ws : ℕ → ℝ} {Q w : ℝ} (hQ : Tendsto Qs atTop (𝓝 Q)) (hw : Tendsto ws atTop (𝓝 w)) :
    Tendsto (fun n => ggLaw 0 1 (Qs n) (ws n)) atTop (𝓝 (ggLaw 0 1 Q w)) := by
  -- the integrals converge, under a bound that falls on both sides
  have neg : ∀ w, w ≠ 0 → hump Q w < 0 := by
    intro w hw0
    unfold hump
    split_ifs with h0
    · have := pow_pos (abs_pos.2 hw0) 2; rw [sq_abs] at this; linarith
    · exact mul_neg_of_pos_of_neg (by positivity) (by linarith [add_one_lt_exp (mul_ne_zero h0 hw0)])
  set e := min (-hump Q 1) (-hump Q (-1)) / 2 with he
  have he0 : 0 < e := by
    have := lt_min (neg_pos.2 (neg 1 one_ne_zero)) (neg_pos.2 (neg (-1) (by norm_num))); rw [he]; linarith
  have e1 : ∀ᶠ n in atTop, hump (Qs n) 1 < -e := (hump_tendsto hQ tendsto_const_nhds).eventually_lt_const (by
    have := min_le_left (-hump Q 1) (-hump Q (-1)); linarith)
  have e2 : ∀ᶠ n in atTop, hump (Qs n) (-1) < -e := (hump_tendsto hQ tendsto_const_nhds).eventually_lt_const (by
    have := min_le_right (-hump Q 1) (-hump Q (-1)); linarith)
  have zero : ∀ Q, hump Q 0 = 0 := fun Q => by unfold hump; split_ifs <;> simp
  have bound : ∀ᶠ n in atTop, ∀ w, exp (hump (Qs n) w) ≤ exp e * exp (-e * |w|) := by
    filter_upwards [e1, e2] with n h1 h2 w
    rw [← exp_add, exp_le_exp]
    rcases le_or_gt |w| 1 with hw1 | hw1
    · have := hump_nonpos (Qs n) w; nlinarith
    · rcases lt_or_ge w 0 with h | h
      · rw [abs_of_neg h] at hw1 ⊢
        have hs := (hump_concave (Qs n)).2 (mem_univ w) (mem_univ 0) (show 0 ≤ 1 / -w by positivity)
          (show 0 ≤ 1 - 1 / -w by rw [sub_nonneg, div_le_one (by linarith)]; linarith) (by ring)
        rw [zero, smul_zero, add_zero, add_zero, smul_eq_mul, smul_eq_mul, show 1 / -w * w = -1 by rw [div_mul_eq_mul_div, one_mul, div_neg, div_self h.ne]] at hs
        have hw' : 0 < -w := by linarith
        have := hs.trans_lt h2
        rw [div_mul_eq_mul_div, one_mul, div_lt_iff₀ hw'] at this
        linarith
      · rw [abs_of_nonneg h] at hw1 ⊢
        have hw' : 0 < w := by linarith
        have hs := (hump_concave (Qs n)).2 (mem_univ w) (mem_univ 0) (show 0 ≤ 1 / w by positivity)
          (show 0 ≤ 1 - 1 / w by rw [sub_nonneg, div_le_one hw']; linarith) (by ring)
        rw [zero, smul_zero, add_zero, add_zero, smul_eq_mul, smul_eq_mul, show 1 / w * w = 1 by field_simp] at hs
        have := hs.trans_lt h1
        rw [div_mul_eq_mul_div, one_mul, div_lt_iff₀ hw'] at this
        linarith
  have dom : Integrable fun w : ℝ => exp e * exp (-e * |w|) := (fall_integrable he0).const_mul _
  have ints : Tendsto (fun n => ∫ w, exp (hump (Qs n) w)) atTop (𝓝 (∫ w, exp (hump Q w))) := by
    refine tendsto_integral_filter_of_dominated_convergence _ (.of_forall fun n => (hump_integrable _).aestronglyMeasurable) ?_ dom ?_
    · filter_upwards [bound] with n hn
      exact .of_forall fun w => by rw [Real.norm_of_nonneg (exp_pos _).le]; exact hn w
    · exact .of_forall fun w => (continuous_exp.tendsto _).comp (hump_tendsto hQ tendsto_const_nhds)
  have hpos : 0 < ∫ w, exp (hump Q w) := by
    have := (ggLaw_law (mu := 0) Q one_pos).1 0
    rw [ggLaw_zero] at this; exact inv_pos.1 this
  refine Tendsto.congr (fun n => (ggLaw_hump (Qs n) (ws n)).symm) ?_
  rw [ggLaw_hump Q w]
  refine Tendsto.mul ?_ ((continuous_exp.tendsto _).comp (hump_tendsto hQ hw))
  simp_rw [ggLaw_zero]
  exact ints.inv₀ hpos.ne'

/-! ## The power law -/

/-- The density of `u = r (y - m)` under the power law that stops at `m`, `F = e^{r (y - m)}`. -/
noncomputable def powerD (u : ℝ) : ℝ := if u ≤ 0 then exp u else 0

lemma powerD_eq : powerD = indicator (Iic 0) exp := by
  ext u; simp only [powerD, indicator, mem_Iic]

lemma powerD_density : IsDensity powerD where
  nonneg := fun u => by unfold powerD; split_ifs <;> positivity
  integrable := by rw [powerD_eq]; exact (integrableOn_exp_Iic 0).integrable_indicator measurableSet_Iic
  one := by rw [powerD_eq, integral_indicator measurableSet_Iic, integral_exp_Iic_zero]

/-- As the shape `k` falls to 0 the density of `u` tends to it, away from 0; and at 0 from below, where `k` falls faster than the square. -/
lemma gc_tendsto : Tendsto gc (𝓝[>] 0) (𝓝 0) := by
  have h1 : Tendsto (fun k : ℝ => k * log k) (𝓝[>] 0) (𝓝 0) := by
    have := (continuous_mul_log.tendsto 0).mono_left (nhdsWithin_le_nhds (s := Ioi 0)); simpa using this
  have h2 : Tendsto (fun k : ℝ => k) (𝓝[>] 0) (𝓝 0) := tendsto_id.mono_left nhdsWithin_le_nhds
  have h3 : Tendsto (fun k : ℝ => log (Gamma (k + 1))) (𝓝[>] 0) (𝓝 0) := by
    have hG : ContinuousAt Gamma 1 := (differentiableAt_Gamma fun m => by
      have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
      intro h; linarith).continuousAt
    have h4 : Tendsto (fun k : ℝ => k + 1) (𝓝[>] 0) (𝓝 1) := by simpa using h2.add_const 1
    have := (hG.tendsto.comp h4).log (by rw [Gamma_one]; exact one_ne_zero)
    simpa [Gamma_one] using this
  have := (h1.sub h2).sub h3
  have e : gc = fun k => k * log k - k - log (Gamma (k + 1)) := rfl
  rw [e]; simpa using this

lemma gamma_to_power {ks us : ℕ → ℝ} {u : ℝ} (hk : ∀ n, 0 < ks n) (hk0 : Tendsto ks atTop (𝓝 0)) (hus : Tendsto us atTop (𝓝 u))
    (hu : u ≠ 0) : Tendsto (fun n => gfamily.dens (ks n) (us n)) atTop (𝓝 (powerD u)) := by
  have hkw : Tendsto ks atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hk0, .of_forall hk⟩
  have hc := gc_tendsto.comp hkw
  have hinv : Tendsto (fun n => (ks n)⁻¹) atTop atTop := tendsto_inv_nhdsGT_zero.comp hkw
  rcases lt_or_gt_of_ne hu with h | h
  · have e : powerD u = exp (0 + (u - (0 * 0 - 0))) := by rw [powerD, ite_eq_left h.le]; congr 1; ring
    rw [e]
    refine (continuous_exp.tendsto _).comp (hc.add (hus.sub ?_))
    have h1 : Tendsto (fun n => us n / ks n) atTop atBot := by
      simp_rw [div_eq_mul_inv]; exact hus.neg_mul_atTop h hinv
    have h2 := hk0.mul (tendsto_exp_atBot.comp h1)
    refine (h2.sub hk0).congr fun n => ?_
    simp only [Function.comp]; ring
  · have e : powerD u = 0 := ite_eq_right (not_le.2 h)
    rw [e]
    refine tendsto_exp_atBot.comp (hc.add_atBot ?_)
    -- `k (e^{u / k} - 1) ≥ u + u² / (2 k)`
    have h1 : Tendsto (fun n => -(us n ^ 2 / 2 * (ks n)⁻¹)) atTop atBot :=
      tendsto_neg_atTop_atBot.comp (((hus.pow 2).div_const 2).pos_mul_atTop (by positivity) hinv)
    refine tendsto_atBot_mono' _ ((hus.eventually_const_lt h).mono fun n hn => ?_) h1
    have hq := quadratic_le_exp_of_nonneg (show 0 ≤ us n / ks n from div_nonneg hn.le (hk n).le)
    have h2 := mul_le_mul_of_nonneg_left hq (hk n).le
    have e2 : ks n * (1 + us n / ks n + (us n / ks n) ^ 2 / 2) = ks n + us n + us n ^ 2 / 2 * (ks n)⁻¹ := by
      have := (hk n).ne'; field_simp
    rw [e2] at h2
    show gpsi (ks n, us n) ≤ _
    simp only [gpsi]; linarith

/-- The power law that stops at `m`, `F = e^{r (y - m)}`, and the Pareto law that begins at `m`, `1 - F = e^{-r (y - m)}`, on the log of the
age: their densities. -/
noncomputable def powerLaw (m r y : ℝ) : ℝ := if y ≤ m then r * exp (r * (y - m)) else 0
noncomputable def paretoLaw (m r y : ℝ) : ℝ := if m ≤ y then r * exp (-(r * (y - m))) else 0

lemma powerLaw_placed (m : ℝ) {r : ℝ} (hr : 0 < r) : powerLaw m r = placed powerD r (r * m) := by
  ext y
  have h : r * y - r * m ≤ 0 ↔ y ≤ m := by rw [← mul_sub]; constructor <;> intro h <;> nlinarith
  simp only [powerLaw, placed, powerD, h]
  split_ifs
  · rw [mul_sub]
  · rw [mul_zero]

lemma paretoLaw_reversed (m r y : ℝ) : paretoLaw m r y = powerLaw (-m) r (-y) := by
  have h : -y ≤ -m ↔ m ≤ y := neg_le_neg_iff
  simp only [paretoLaw, powerLaw, h]
  split_ifs
  · congr 2; ring
  · rfl

lemma powerLaw_density (m : ℝ) {r : ℝ} (hr : 0 < r) : IsDensity (powerLaw m r) := by
  rw [powerLaw_placed m hr]; exact density_placed powerD_density hr _

lemma density_reversed {g : ℝ → ℝ} (h : IsDensity g) : IsDensity fun y => g (-y) :=
  ⟨fun y => h.nonneg _, h.integrable.comp_neg, by rw [integral_neg_eq_self g]; exact h.one⟩

lemma paretoLaw_density (m : ℝ) {r : ℝ} (hr : 0 < r) : IsDensity (paretoLaw m r) := by
  have e : paretoLaw m r = fun y => powerLaw (-m) r (-y) := funext fun y => paretoLaw_reversed m r y
  rw [e]; exact density_reversed (powerLaw_density _ hr)

lemma sideAt_reversed {g : ℝ → ℝ} {y : ℝ} (h : SideAt g (-y)) : SideAt (fun z => g (-z)) y := by
  intro e he
  obtain ⟨δ, hδ, h1, h2⟩ := h e he
  refine ⟨δ, hδ, fun z hz => h1 _ ⟨by linarith [hz.2], by linarith [hz.1]⟩, ?_⟩
  rcases h2 with h2 | h2
  · exact Or.inr fun z hz => h2 _ ⟨by linarith [hz.2], by linarith [hz.1]⟩
  · exact Or.inl fun z hz => h2 _ ⟨by linarith [hz.2], by linarith [hz.1]⟩

lemma powerLaw_side (m : ℝ) {r : ℝ} (hr : 0 < r) (y : ℝ) : SideAt (powerLaw m r) y := by
  have hc : Continuous fun y => r * exp (r * (y - m)) := by fun_prop
  rcases lt_trichotomy y m with h | rfl | h
  · refine sideAt_of_continuousAt ((hc.continuousAt (x := y)).congr ?_)
    filter_upwards [Iio_mem_nhds h] with z hz
    exact (ite_eq_left (le_of_lt hz)).symm
  · intro e he
    obtain ⟨δ, hδ, h1, h2⟩ := sideAt_of_continuousAt (hc.continuousAt (x := y)) e he
    obtain ⟨δ', hδ', hb⟩ := Metric.continuousAt_iff.1 (hc.continuousAt (x := y)) e he
    have ey : powerLaw y r y = r * exp (r * (y - y)) := ite_eq_left le_rfl
    refine ⟨min δ δ', lt_min hδ hδ', fun z hz => ?_, Or.inl fun z hz => ?_⟩
    · rw [ey]
      simp only [powerLaw]
      split_ifs
      · exact h1 z ⟨by linarith [hz.1, min_le_left δ δ'], by linarith [hz.2, min_le_left δ δ']⟩
      · have := mul_pos hr (exp_pos (r * (y - y))); linarith
    · rw [ey, powerLaw, ite_eq_left hz.2.le]
      have := hb (show dist z y < δ' by
        rw [Real.dist_eq, abs_lt]; exact ⟨by linarith [hz.1, min_le_right δ δ'], by linarith [hz.2]⟩)
      rw [Real.dist_eq, abs_lt] at this; linarith [this.1]
  · refine sideAt_of_continuousAt ((continuousAt_const (y := (0 : ℝ))).congr ?_)
    filter_upwards [Ioi_mem_nhds h] with z hz
    exact (ite_eq_right (not_le.2 hz)).symm

lemma paretoLaw_side (m : ℝ) {r : ℝ} (hr : 0 < r) (y : ℝ) : SideAt (paretoLaw m r) y := by
  have e : paretoLaw m r = fun y => powerLaw (-m) r (-y) := funext fun y => paretoLaw_reversed m r y
  rw [e]; exact sideAt_reversed (powerLaw_side _ hr _)

/-! ## Members near them -/

/-- `GeneralizedGamma`s whose densities tend at every age to that of the power law, the age at which it stops included. -/
lemma powerLaw_near (m : ℝ) {r : ℝ} (hr : 0 < r) : ∃ s : ℕ → ℝ → ℝ, (∀ n, s n ∈ GG) ∧ (∀ n, (fun y => s n (-y)) ∈ GG) ∧
    ∀ y, Tendsto (fun n => s n y) atTop (𝓝 (powerLaw m r y)) := by
  let ks : ℕ → ℝ := fun n => 1 / ((n : ℝ) + 1)
  have hk : ∀ n, 0 < ks n := fun n => by positivity
  have hk0 : Tendsto ks atTop (𝓝 0) := tendsto_one_div_add_atTop_nhds_zero_nat
  have hs0 : Tendsto (fun n => √(ks n)) atTop (𝓝 0) := by simpa using hk0.sqrt
  let s : ℕ → ℝ → ℝ := fun n => placed (gfamily.dens (ks n)) r (r * m + √(ks n))
  have mem : ∀ n, s n = ggLaw ((r * m + √(ks n)) / r) (√(ks n) / r) (1 / √(ks n)) := fun n => by
    have h1 : 1 / √(ks n) ≠ 0 := by have := sqrt_pos.2 (hk n); positivity
    ext y
    show placed (gfamily.dens (ks n)) r (r * m + √(ks n)) y = _
    rw [← ggamma_eq_placed (hk n) hr, ggLaw, ite_eq_right h1]
  have hsd : ∀ n, 0 < √(ks n) / r := fun n => div_pos (sqrt_pos.2 (hk n)) hr
  refine ⟨s, fun n => ⟨_, _, _, hsd n, mem n⟩, fun n => ⟨-((r * m + √(ks n)) / r), √(ks n) / r, -(1 / √(ks n)), hsd n, ?_⟩, fun y => ?_⟩
  · have h1 : 1 / √(ks n) ≠ 0 := by have := sqrt_pos.2 (hk n); positivity
    ext y
    rw [mem n, ggLaw, ite_eq_right h1, ggLaw, ite_eq_right (neg_ne_zero.2 h1), ggamma_reversed, neg_neg]
  · have hu : Tendsto (fun n => r * y - (r * m + √(ks n))) atTop (𝓝 (r * y - r * m)) := by
      simpa using (hs0.const_add (r * m)).const_sub (r * y)
    rw [powerLaw_placed m hr]
    refine Tendsto.const_mul r ?_
    rcases eq_or_ne (r * y - r * m) 0 with h0 | h0
    · -- the corner, come to from below
      rw [h0]
      have e : ∀ n, r * y - (r * m + √(ks n)) = -√(ks n) := fun n => by linarith
      simp only [e]
      have hkw : Tendsto ks atTop (𝓝[>] 0) := tendsto_nhdsWithin_iff.2 ⟨hk0, .of_forall hk⟩
      have h1 : Tendsto (fun n => ks n * exp (-√(ks n) / ks n)) atTop (𝓝 0) := by
        refine squeeze_zero (fun n => mul_nonneg (hk n).le (exp_pos _).le) (fun n => ?_) hk0
        refine mul_le_of_le_one_right (hk n).le (exp_le_one_iff.2 ?_)
        exact div_nonpos_of_nonpos_of_nonneg (neg_nonpos.2 (sqrt_nonneg _)) (hk n).le
      have h2 : Tendsto (fun n => gc (ks n) + (-√(ks n) - (ks n * exp (-√(ks n) / ks n) - ks n))) atTop (𝓝 (0 + (-0 - (0 - 0)))) :=
        (gc_tendsto.comp hkw).add (hs0.neg.sub (h1.sub hk0))
      have h3 := (continuous_exp.tendsto _).comp h2
      have e4 : powerD 0 = exp (0 + (-0 - (0 - 0))) := by rw [powerD, ite_eq_left le_rfl]; norm_num
      rw [e4]
      refine h3.congr fun n => ?_
      show _ = exp (gc (ks n) + gpsi (ks n, -√(ks n)))
      simp only [Function.comp, gpsi]; congr 1; ring
    · exact gamma_to_power hk hk0 hu h0

/-! ## There are no others -/

lemma gg_continuous {g : ℝ → ℝ} (hg : g ∈ GG) : ∃ t, Peaked g t := by
  obtain ⟨ψ, law, -⟩ := Surpyval.LargerFamiliesOneSided.gg_logConcave g hg
  exact exists_peak law (gg_laws.integrable g hg) (gg_laws.one g hg)

lemma lawOf_reversed (g : ℝ → ℝ) : (lawOf g).map (fun y => -y) = lawOf fun y => g (-y) := by
  ext S hS
  rw [Measure.map_apply measurable_neg hS, lawOf, lawOf, withDensity_apply _ (measurable_neg hS), withDensity_apply _ hS,
    ← lintegral_indicator (measurable_neg hS), ← lintegral_indicator hS, ← lintegral_neg_eq_self]
  refine lintegral_congr fun y => ?_
  have hm : -y ∈ (fun y : ℝ => -y) ⁻¹' S ↔ y ∈ S := by
    show - -y ∈ S ↔ y ∈ S
    rw [neg_neg]
  by_cases hy : y ∈ S
  · rw [indicator_of_mem hy, indicator_of_mem (hm.2 hy)]
  · rw [indicator_of_notMem hy, indicator_of_notMem (mt hm.1 hy)]

/-- Members with `Q` above 0 that runs off tend to a power law that stops. -/
lemma to_power {ms ss Qs : ℕ → ℝ} (hs : ∀ n, 0 < ss n) (hQ : ∀ n, 0 < Qs n) (hQt : Tendsto Qs atTop atTop) {μ : ProbabilityMeasure ℝ}
    (hd : ∀ n, IsDensity (ggLaw (ms n) (ss n) (Qs n))) (hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ))
    (hμ : ∀ y, (μ : Measure ℝ) ≠ Measure.dirac y) : ∃ m r, 0 < r ∧ (μ : Measure ℝ) = lawOf (powerLaw m r) := by
  set ks : ℕ → ℝ := fun n => 1 / Qs n ^ 2 with hks
  have hk : ∀ n, 0 < ks n := fun n => by have := hQ n; positivity
  have hk0 : Tendsto ks atTop (𝓝 0) := by
    have := (tendsto_pow_atTop (two_ne_zero)).comp hQt
    simpa [hks, Function.comp_def] using tendsto_inv_atTop_zero.comp this
  have peak : ∀ k, 0 < k → ∃ u, Peaked (gfamily.dens k) u := fun k hk => by
    have e := ggamma_eq_placed hk one_pos 0
    have e2 : gfamily.dens k = ggLaw 0 (√k) (1 / √k) := by
      have h1 : 1 / √k ≠ 0 := by have := sqrt_pos.2 hk; positivity
      ext y
      rw [ggLaw, ite_eq_right h1]
      have := congrFun e y
      simp only [placed, one_mul, sub_zero, div_one] at this
      exact this.symm
    rw [e2]; exact gg_continuous ⟨_, _, _, sqrt_pos.2 hk, rfl⟩
  choose u hu using fun n => peak (ks n) (hk n)
  have hr : ∀ n, 0 < 1 / (ss n * Qs n) := fun n => by have := hs n; have := hQ n; positivity
  have same : ∀ n, ggLaw (ms n) (ss n) (Qs n) = placed (gfamily.dens (ks n)) (1 / (ss n * Qs n)) (ms n / (ss n * Qs n)) := by
    intro n
    have h1 := hs n
    have h2 := hQ n
    rw [← ggamma_eq_placed (hk n) (hr n)]
    have e1 : √(ks n) = 1 / Qs n := by rw [hks]; simp only; rw [sqrt_div zero_le_one, sqrt_one, sqrt_sq h2.le]
    have a1 : ms n / (ss n * Qs n) / (1 / (ss n * Qs n)) = ms n := by field_simp
    have a2 : 1 / Qs n / (1 / (ss n * Qs n)) = ss n := by field_simp
    rw [e1, one_div_one_div, a1, a2]
    ext y; rw [ggLaw, ite_eq_right h2.ne']
  have hP' : Tendsto (fun n => lawD (peaked_placed (hu n) (hr n) (ms n / (ss n * Qs n))).isDensity) atTop (𝓝 μ) := by
    refine hP.congr fun n => ?_
    exact Subtype.ext (congrArg lawOf (same n))
  obtain ⟨r, a, hr0, e⟩ := families_types hu powerD_density (countable_singleton (0 : ℝ))
    (fun x hx xs hxs => gamma_to_power hk hk0 hxs hx) hr hP' hμ
  refine ⟨a / r, r, hr0, ?_⟩
  rw [e, powerLaw_placed _ hr0, mul_div_cancel₀ _ hr0.ne']

/-- The limit laws of the GeneralizedGamma, of larger_families.rst: each is a power law that stops at an age or a Pareto law that begins at
one. -/
theorem gg_limit_laws {μ : ProbabilityMeasure ℝ} (h : IsLimitLaw gg_laws μ) :
    ∃ m r, 0 < r ∧ ((μ : Measure ℝ) = lawOf (powerLaw m r) ∨ (μ : Measure ℝ) = lawOf (paretoLaw m r)) := by
  obtain ⟨⟨s, hs⟩, hmem, hdir⟩ := h
  choose ms ss Qs hs0 hsg using fun n => (s n).2
  have hd : ∀ n, IsDensity (ggLaw (ms n) (ss n) (Qs n)) := fun n =>
    ⟨fun y => ((ggLaw_law (Qs n) (hs0 n)).1 y).le, (ggLaw_law (Qs n) (hs0 n)).2.1, (ggLaw_law (Qs n) (hs0 n)).2.2⟩
  have hP : Tendsto (fun n => lawD (hd n)) atTop (𝓝 μ) := hs.congr fun n => Subtype.ext (congrArg lawOf (hsg n))
  by_cases hb : ∃ R : ℝ, ∃ᶠ n in atTop, Qs n ∈ Icc (-R) R
  · -- `Q` converges, some of it: then the limit is a member
    exfalso
    obtain ⟨R, hR⟩ := hb
    obtain ⟨φ, hφ, hφ2⟩ := extraction_of_frequently_atTop hR
    obtain ⟨Q, -, χ, hχ, hQ⟩ := isCompact_Icc.tendsto_subseq hφ2
    set ix := fun n => φ (χ n)
    have hix : Tendsto ix atTop atTop := hφ.tendsto_atTop.comp hχ.tendsto_atTop
    choose u hu using fun n => gg_continuous ⟨0, 1, Qs (ix n), one_pos, rfl⟩
    have hr : ∀ n, 0 < 1 / ss (ix n) := fun n => one_div_pos.2 (hs0 _)
    have same : ∀ n, ggLaw (ms (ix n)) (ss (ix n)) (Qs (ix n)) =
        placed (ggLaw 0 1 (Qs (ix n))) (1 / ss (ix n)) (ms (ix n) / ss (ix n)) := by
      intro n
      have h1 := (hs0 (ix n)).ne'
      rw [ggLaw_placed 0 _ one_pos (hr n)]
      congr 1 <;> field_simp; ring
    have hP' : Tendsto (fun n => lawD (peaked_placed (hu n) (hr n) (ms (ix n) / ss (ix n))).isDensity) atTop (𝓝 μ) :=
      (hP.comp hix).congr fun n => Subtype.ext (congrArg lawOf (same n))
    have hd0 : IsDensity (ggLaw 0 1 Q) := ⟨fun y => ((ggLaw_law Q one_pos).1 y).le, (ggLaw_law Q one_pos).2.1, (ggLaw_law Q one_pos).2.2⟩
    obtain ⟨r, a, hr0, e⟩ := families_types hu hd0 countable_empty (fun x _ xs hxs => ggLaw_tendsto hQ hxs) hr hP' hdir
    exact hmem _ ⟨_, _, _, div_pos one_pos hr0, ggLaw_placed 0 Q one_pos hr0 a⟩ e
  · -- it runs off, on one side or the other
    push Not at hb
    have far : ∀ R : ℝ, ∀ᶠ n in atTop, Qs n ∉ Icc (-R) R := fun R => by simpa [Filter.Frequently] using hb R
    by_cases hpos : ∃ᶠ n in atTop, 0 < Qs n
    · obtain ⟨φ, hφ, hφ2⟩ := extraction_of_frequently_atTop hpos
      have hQt : Tendsto (fun n => Qs (φ n)) atTop atTop := by
        refine tendsto_atTop.2 fun R => ?_
        filter_upwards [hφ.tendsto_atTop.eventually (far |R|)] with n hn
        by_contra! hlt
        exact hn ⟨by have := hφ2 n; have := abs_nonneg R; linarith, hlt.le.trans (le_abs_self R)⟩
      obtain ⟨m, r, hr, e⟩ := to_power (fun n => hs0 (φ n)) hφ2 hQt (fun n => hd (φ n)) (hP.comp hφ.tendsto_atTop) hdir
      exact ⟨m, r, hr, Or.inl e⟩
    · have hneg : ∀ᶠ n in atTop, Qs n < 0 := by
        have h1 : ∀ᶠ n in atTop, ¬0 < Qs n := by simpa [Filter.Frequently] using hpos
        filter_upwards [h1, far 0] with n a b
        refine lt_of_le_of_ne (not_lt.1 a) fun h0 => b ?_
        rw [h0]; simp
      obtain ⟨φ, hφ, hφ2⟩ := extraction_of_eventually_atTop hneg
      -- the ages reversed
      have rev : ∀ n, (fun y => ggLaw (ms (φ n)) (ss (φ n)) (Qs (φ n)) (-y)) = ggLaw (-ms (φ n)) (ss (φ n)) (-Qs (φ n)) := by
        intro n
        ext y
        have h1 := (hφ2 n).ne
        rw [ggLaw, ite_eq_right h1, ggLaw, ite_eq_right (neg_ne_zero.2 h1), ggamma_reversed, neg_neg]
      have hd' : ∀ n, IsDensity (ggLaw (-ms (φ n)) (ss (φ n)) (-Qs (φ n))) := fun n => by
        rw [← rev n]; exact density_reversed (hd (φ n))
      have hmap := ProbabilityMeasure.tendsto_map_of_tendsto_of_continuous _ _ (hP.comp hφ.tendsto_atTop) continuous_neg
      have hP2 : Tendsto (fun n => lawD (hd' n)) atTop (𝓝 (μ.map fun y => -y)) := by
        refine hmap.congr fun n => Subtype.ext ?_
        show (lawOf _).map (fun y => -y) = lawOf _
        rw [lawOf_reversed, rev n]
      have back : ∀ ν : Measure ℝ, (ν.map fun y => -y).map (fun y => -y) = ν := fun ν => by
        rw [Measure.map_map measurable_neg measurable_neg]
        have : (fun y : ℝ => -y) ∘ (fun y => -y) = id := by ext y; simp
        rw [this, Measure.map_id]
      have hdir' : ∀ y, ((μ.map fun y => -y : ProbabilityMeasure ℝ) : Measure ℝ) ≠ Measure.dirac y := by
        intro y e
        refine hdir (-y) ?_
        have e : (μ : Measure ℝ).map (fun y => -y) = Measure.dirac y := e
        rw [← back μ, e]
        exact Measure.map_dirac' measurable_neg y
      have hQt : Tendsto (fun n => -Qs (φ n)) atTop atTop := by
        refine tendsto_atTop.2 fun R => ?_
        filter_upwards [hφ.tendsto_atTop.eventually (far |R|)] with n hn
        by_contra! hlt
        exact hn ⟨by have := le_abs_self R; linarith, by have := hφ2 n; have := abs_nonneg R; linarith⟩
      obtain ⟨m, r, hr, e⟩ := to_power (fun n => hs0 (φ n)) (fun n => neg_pos.2 (hφ2 n)) hQt hd' hP2 hdir'
      refine ⟨-m, r, hr, Or.inr ?_⟩
      have e : (μ : Measure ℝ).map (fun y => -y) = lawOf (powerLaw m r) := e
      rw [← back μ, e, lawOf_reversed]
      congr 1; ext y; rw [paretoLaw_reversed, neg_neg]

/-! ## Theorem 1 for the GeneralizedGamma -/

/-- **Theorem 1** of larger_families.rst for the `GeneralizedGamma`, whole. Let no age explain every row, and let some row be a failure at a known
age or an interval. There is a best answer if and only if some member is at least as likely as every power law that stops at an age
and every Pareto law that begins at one, among those under which the data are possible. (The density of such a law at the age where
it jumps is its higher side.) -/
theorem gg_best_iff {rows : List Row} (h : ∀ row ∈ rows, row.Legal) (hno : ¬∃ t, ∀ row ∈ rows, t ∈ row.known.range)
    (hnear : ∃ row ∈ rows, Near row.known) :
    (∃ g, IsBest GG rows g) ↔ ∃ g ∈ GG, ∀ m r, 0 < r → (PossibleD rows (powerLaw m r) → logLik rows (powerLaw m r) ≤ logLik rows g) ∧
      (PossibleD rows (paretoLaw m r) → logLik rows (paretoLaw m r) ≤ logLik rows g) := by
  have dens : ∀ g ∈ GG, IsDensity g := fun g hg => ⟨fun y => (gg_laws.pos g hg y).le, gg_laws.integrable g hg, gg_laws.one g hg⟩
  constructor
  · rintro ⟨g, hg, hb⟩
    refine ⟨g, hg, fun m r hr => ⟨fun hp => ?_, fun hp => ?_⟩⟩
    · obtain ⟨s, hs, -, hlim⟩ := powerLaw_near m hr
      exact le_of_tendsto' (logLik_tendsto (fun n => dens _ (hs n)) (powerLaw_density m hr) hlim hp) fun n => hb _ (hs n)
    · obtain ⟨s, -, hs, hlim⟩ := powerLaw_near (-m) hr
      refine le_of_tendsto' (logLik_tendsto (fun n => dens _ (hs n)) (paretoLaw_density m hr) (fun y => ?_) hp) fun n => hb _ (hs n)
      rw [paretoLaw_reversed]; exact hlim (-y)
  · rintro ⟨g, hg, hle⟩
    obtain ⟨μ, hμ, hpos, hall⟩ := exists_limit Surpyval.LargerFamiliesOneSided.gg_logConcave gg_laws ⟨g, hg⟩ h hno hnear
    rcases hμ with ⟨f, hf, e⟩ | hlim
    · obtain ⟨ψ, law, -⟩ := Surpyval.LargerFamiliesOneSided.gg_logConcave f hf
      have hcont : Continuous f := continuous_iff_continuousAt.2 fun z => (law.slope z).continuousAt
      refine ⟨f, hf, fun k hk => (hall k hk).trans (le_of_eq ?_)⟩
      rw [e, limLogLik_member (gg_laws.pos f hf) (gg_laws.integrable f hf) hcont]
    · obtain ⟨m, r, hr, e | e⟩ := gg_limit_laws hlim
      · refine ⟨g, hg, fun k hk => (hall k hk).trans ?_⟩
        rw [e, limLogLik_density (powerLaw_density m hr) (powerLaw_side m hr)]
        refine (hle m r hr).1 fun row hr' => ?_
        have := hpos row hr'
        rwa [e, limLik_density (powerLaw_density m hr) (powerLaw_side m hr)] at this
      · refine ⟨g, hg, fun k hk => (hall k hk).trans ?_⟩
        rw [e, limLogLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)]
        refine (hle m r hr).2 fun row hr' => ?_
        have := hpos row hr'
        rwa [e, limLik_density (paretoLaw_density m hr) (paretoLaw_side m hr)] at this

end Surpyval.LargerFamiliesGammaLimits

#print axioms Surpyval.LargerFamiliesGammaLimits.ggLaw_tendsto
#print axioms Surpyval.LargerFamiliesGammaLimits.gg_limit_laws
#print axioms Surpyval.LargerFamiliesGammaLimits.gg_best_iff
