import SurpyvalProofs.TruncatedRegressionsSmallest

/-!
# The smallest value's law: a window with an end, and an exact failure with the shape bounded

Lemmas 8 and 9 of `docs/proofs/truncated_regressions.rst`, in the terms of `TruncatedRegressionsSmallest.lean`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedRegressions

open WeibullRegressions (q eps qBend eps_pos eps_lt_one eps_gt qBend_pos hasDeriv_q hasDeriv_eps q_nonneg q_ge seen_pos)

variable {b : ℝ}

/-! ## Lemma 8 -/

/-- `-g` is convex and falls. -/
lemma q_convex : ConvexOn ℝ univ q := by
  exact smallest_lemma5.1.2.1.concaveOn.neg.congr fun t _ => neg_neg (q t)

lemma q_continuous : Continuous q := continuous_iff_continuousAt.2 fun t => (hasDeriv_q t).continuousAt

lemma q_anti : StrictAnti q := fun x y hxy => by have := smallest_lemma5.1.1 hxy; simp only at this; linarith

/-- The steepest slope of `-g` along a direction in which its number grows at the speed `y` is `max(-y, 0)`. -/
theorem q_steepest (y u : ℝ) : Tendsto (fun t : ℝ => q (u + t * y) / t) atTop (𝓝 (max (-y) 0)) := by
  have lo : ∀ z, max (-z) 0 ≤ q z := fun z => max_le (q_ge z) (q_nonneg z)
  have hi : ∀ z, q z ≤ max (-z) 0 + q 0 := fun z => by
    rcases le_total 0 z with h | h
    · have := q_anti.antitone h
      linarith [le_max_right (-z) 0]
    · -- `q(z) + z` rises
      have m : Monotone fun z => q z + z := monotone_of_hasDerivAt_nonneg (fun z => (hasDeriv_q z).add (hasDerivAt_id z)) fun z => by
        show 0 ≤ -eps z + 1
        linarith [eps_lt_one z]
      have := m h
      simp only [add_zero] at this
      linarith [le_max_left (-z) 0]
  have base : Tendsto (fun t : ℝ => max (-(u + t * y)) 0 / t) atTop (𝓝 (max (-y) 0)) := by
    have a : Tendsto (fun t : ℝ => max (-(u / t + y)) 0) atTop (𝓝 (max (-(0 + y)) 0)) :=
      (((tendsto_const_nhds.div_atTop tendsto_id).add_const y).neg).max tendsto_const_nhds
    rw [zero_add] at a
    refine a.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with t ht
    have e : -(u + t * y) / t = -(u / t + y) := by field_simp
    rw [← e, show (0 : ℝ) = 0 / t by simp, max_div_div_right ht.le]; simp
  have up : Tendsto (fun t : ℝ => max (-(u + t * y)) 0 / t + q 0 / t) atTop (𝓝 (max (-y) 0 + 0)) := base.add (tendsto_const_nhds.div_atTop tendsto_id)
  rw [add_zero] at up
  refine tendsto_of_tendsto_of_tendsto_of_le_of_le' base up ?_ ?_
  · filter_upwards [eventually_gt_atTop 0] with t ht using div_le_div_of_nonneg_right (lo _) ht.le
  · filter_upwards [eventually_gt_atTop 0] with t ht
    rw [← add_div]; exact div_le_div_of_nonneg_right (hi _) ht.le

/-- The tangent `τ` of `t_lr` at `(μ0, b0)`. -/
noncomputable def windowTangent (l : EReal) (r μ0 b0 μ b : ℝ) : ℝ := μ0 + JE l r b0 + (μ - μ0) + meanE l r b0 * (b - b0)

/-- **Lemma 8 (a)** of truncated_regressions.rst. `-g(t_lr) ≤ -g(τ)`. -/
theorem window_tangent {l : EReal} {r : ℝ} (hlr : l < r) (hb : 0 < b) {b0 : ℝ} (h0 : 0 < b0) (μ μ0 : ℝ) : q (μ + JE l r b) ≤ q (windowTangent l r μ0 b0 μ b) :=
  q_anti.antitone (by have := JE_tangent hlr hb h0; unfold windowTangent; linarith)

section ceilings
variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {c : Cell E}

/-- **Lemma 8 (a)** as a ceiling over a cell: `-g(τ)` at the points, and `max(-(μ + J' β), 0)` along a direction `(μ, β)`. -/
theorem window_ceiling {l : EReal} {r : ℝ} (hlr : l < r) (m b : E →L[ℝ] ℝ) {b0 : ℝ} (h0 : 0 < b0) (μ0 : ℝ) :
    IsCeiling c (Members b) (fun θ => q (m θ + JE l r (b θ))) (fun j => q (windowTangent l r μ0 b0 (m (c.P j)) (b (c.P j))))
      fun k => max (-(m (c.D k) + meanE l r b0 * b (c.D k))) 0 := by
  let L : E →L[ℝ] ℝ := m + meanE l r b0 • b
  let a := JE l r b0 - meanE l r b0 * b0
  have e : ∀ θ, windowTangent l r μ0 b0 (m θ) (b θ) = a + L θ := fun θ => by
    simp only [windowTangent, a, L, _root_.add_apply, _root_.smul_apply, smul_eq_mul]; ring
  have cv : ConvexOn ℝ univ fun x => q (a + x) := by
    refine ⟨convex_univ, fun x _ y _ s t hs ht hst => ?_⟩
    have := q_convex.2 (mem_univ (a + x)) (mem_univ (a + y)) hs ht hst
    have e1 : s • (a + x) + t • (a + y) = a + (s • x + t • y) := by
      simp only [smul_eq_mul]; linear_combination a * hst
    rw [e1] at this; exact this
  have ct : Continuous fun x => q (a + x) := q_continuous.comp (continuous_const.add continuous_id)
  have st : ∀ k, ∀ u, Tendsto (fun t : ℝ => q (a + (u + t * L (c.D k))) / t) atTop (𝓝 (max (-L (c.D k)) 0)) := fun k u =>
    (q_steepest (L (c.D k)) (a + u)).congr fun t => by rw [add_assoc]
  have k := corner_ceiling (c := c) (M := Members b) cv ct L (s := fun y => max (-y) 0) st
  intro w w' hw hM
  have h1 := window_tangent (b := b (c.at w w')) hlr hM h0 (m (c.at w w')) μ0
  rw [e] at h1
  have h2 := k w w' hw hM
  have e1 : ∑ j, w j * q (windowTangent l r μ0 b0 (m (c.P j)) (b (c.P j))) = ∑ j, w j * q (a + L (c.P j)) := Finset.sum_congr rfl fun j _ => by rw [e]
  have e2 : ∑ k, w' k * max (-(m (c.D k) + meanE l r b0 * b (c.D k))) 0 = ∑ k, w' k * max (-L (c.D k)) 0 := Finset.sum_congr rfl fun k _ => by
    simp only [L, _root_.add_apply, _root_.smul_apply, smul_eq_mul]
  rw [e1, e2]
  exact h1.trans h2

/-- The hazard from a finite `s` to `r` is convex, and its steepest slope along a direction `(μ, β)`, `β ≥ 0`, with `μ + β r ≤ 0` is 0. -/
theorem hazard_corner_ceiling {M : Set E} {s r : ℝ} (hsr : s < r) (m b : E →L[ℝ] ℝ) (hp : ∀ j, 0 ≤ b (c.P j)) (hd : ∀ k, 0 ≤ b (c.D k) ∧ m (c.D k) + b (c.D k) * r ≤ 0) :
    IsCeiling c M (fun θ => hazIn (m θ) (b θ) s r) (fun j => hazIn (m (c.P j)) (b (c.P j)) s r) fun _ => 0 := by
  have cJ : ConvexOn ℝ c.set fun θ => m θ + J s r (b θ) :=
    ((m.toLinearMap.convexOn convex_univ).add ((J_convex hsr).convexOn.comp_linearMap b.toLinearMap)).subset (subset_univ _) c.convex
  have cv : ConvexOn ℝ c.set fun θ => hazIn (m θ) (b θ) s r := by
    refine ⟨c.convex, fun x hx y hy p q' h1 h2 h3 => ?_⟩
    have a := cJ.2 hx hy h1 h2 h3
    have d := convexOn_exp.2 (mem_univ (m x + J s r (b x))) (mem_univ (m y + J s r (b y))) h1 h2 h3
    exact (exp_le_exp.2 a).trans d
  have ct : Continuous fun θ => hazIn (m θ) (b θ) s r := continuous_exp.comp (m.continuous.add ((J_continuous hsr).comp b.continuous))
  have nn : c.set ⊆ {θ | 0 ≤ b θ} := by
    rintro _ ⟨w, w', hw, rfl⟩
    have e1 : b (c.at w w') = ∑ j, w j * b (c.P j) + ∑ k, w' k * b (c.D k) := by simp [Cell.at]
    show 0 ≤ b (c.at w w')
    rw [e1]
    exact add_nonneg (Finset.sum_nonneg fun j _ => mul_nonneg (hw.pos j) (hp j)) (Finset.sum_nonneg fun k _ => mul_nonneg (hw.pos' k) (hd k).1)
  intro w w' hw _
  refine corners_are_ceiling cv (ct.lowerSemicontinuous.lowerSemicontinuousOn _) (s := fun _ => 0) (fun k => ⟨c.at w w', ⟨w, w', hw, rfl⟩, ?_⟩) w w' hw (mem_univ _)
  set θ := c.at w w'
  have hθ : 0 ≤ b θ := nn ⟨w, w', hw, rfl⟩
  -- it stays below a number
  let C := exp (m θ + b θ * r) * (r - s)
  refine squeeze_zero' (g := fun t => C / t) ?_ ?_ (tendsto_const_nhds.div_atTop tendsto_id)
  · filter_upwards [eventually_gt_atTop 0] with t ht using div_nonneg (exp_pos _).le ht.le
  · filter_upwards [eventually_gt_atTop 0] with t ht
    refine div_le_div_of_nonneg_right ?_ ht.le
    have hb' : 0 ≤ b θ + t * b (c.D k) := add_nonneg hθ (mul_nonneg ht.le (hd k).1)
    have j := (J_between hsr hb').1
    have e : hazIn (m (θ + t • c.D k)) (b (θ + t • c.D k)) s r = exp (m θ + t * m (c.D k) + J s r (b θ + t * b (c.D k))) := by simp [hazIn]
    rw [e]
    have : C = exp (m θ + b θ * r + log (r - s)) := by rw [exp_add, exp_log (sub_pos.2 hsr)]
    rw [this]
    refine exp_le_exp.2 ?_
    have := mul_nonpos_of_nonneg_of_nonpos ht.le (hd k).2
    nlinarith

end ceilings

/-- **Lemma 8 (b)** of truncated_regressions.rst. With `H0 = e^t0`, `t0 = μ0 + J_lr(b0)`, and `c = χ'(H0)`, which is between 0 and `1/2`:
`-H_ls - g(t_lr) ≤ -τ + χ(H0) - c H0 + c H_sr - (1 - c) H_ls`. The unit is alive at `s`, `l ≤ s ≤ r`; where `s` is an end of the window the hazard on that side is 0. -/
theorem window_split {l : EReal} {s : EReal} {r : ℝ} (hlr : l < r) (hb : 0 < b) {b0 : ℝ} (h0 : 0 < b0) (μ μ0 : ℝ) :
    let H0 := hazIn μ0 b0 l r
    q (μ + JE l r b) - (cumE μ b s - cumE μ b l) ≤
        -windowTangent l r μ0 b0 μ b + chi H0 - chiSlope H0 * H0 + chiSlope H0 * (cumE μ b r - cumE μ b s) - (1 - chiSlope H0) * (cumE μ b s - cumE μ b l) ∧
      0 < chiSlope H0 ∧ chiSlope H0 < 1 / 2 := by
  intro H0
  have p0 : 0 < H0 := exp_pos _
  obtain ⟨-, -, cc, sl⟩ := smallest_lemma5
  obtain ⟨d, c0, c1, -⟩ := sl H0 p0
  refine ⟨?_, c0, c1⟩
  have p : 0 < hazIn μ b l r := exp_pos _
  have a := concave_le_tangent cc.concaveOn (mem_Ioi.2 p0) (mem_Ioi.2 p) d.hasFDerivAt
  simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at a
  have e : chi (hazIn μ b l r) = μ + JE l r b + q (μ + JE l r b) := chi_exp _
  have t := JE_tangent hlr hb h0
  have h := hazIn_eq hlr hb μ
  rw [e, h] at a
  unfold windowTangent
  nlinarith

/-- **Lemma 8 (c)** of truncated_regressions.rst. For a unit watched from the start, not known to be alive at any age (`l = s = -∞`), the terms in `log b` of `-t_lr` and of `f(H0) t_se` are `(1 - f(H0)) log b` together, with a number `1 - f(H0)`
above 0: so what they are together is linear and concave. -/
theorem window_logs (μ e r t0 : ℝ) (b : ℝ) :
    -(μ + JE ⊥ r b) + eps t0 * (μ + JE ⊥ e b) = -(1 - eps t0) * μ + (eps t0 * e - r) * b + (1 - eps t0) * log b ∧ 0 < 1 - eps t0 := by
  refine ⟨?_, by linarith [eps_lt_one t0]⟩
  simp only [JE_bot]; ring

/-! ## Lemma 9 -/

/-- `ρ_b = H_lr / H_ls = e^(J_lr(b) - J_ls(b))`. -/
noncomputable def ratioTo (l : EReal) (s r b : ℝ) : ℝ := exp (JE l r b - JE l s b)

/-- The number `χ(ρ) - ρ χ'(ρ)`. -/
noncomputable def topAt (ρ : ℝ) : ℝ := chi ρ - ρ * chiSlope ρ

/-- The ratio of the hazards is at least 1 and rises with `b`. -/
lemma ratioTo_mono {l : EReal} {s r : ℝ} (hls : l < s) (hsr : s ≤ r) {b b1 : ℝ} (hb : 0 < b) (hbb : b ≤ b1) : 1 ≤ ratioTo l s r b ∧ ratioTo l s r b ≤ ratioTo l s r b1 := by
  have b1p := hb.trans_le hbb
  rcases hsr.eq_or_lt with rfl | hsr
  · simp [ratioTo]
  induction l with
  | bot =>
    have e : ∀ b, ratioTo ⊥ s r b = exp (b * (r - s)) := fun b => by rw [ratioTo, JE_bot, JE_bot]; congr 1; ring
    rw [e, e]
    exact ⟨one_le_exp (mul_nonneg hb.le (sub_pos.2 hsr).le), exp_le_exp.2 (mul_le_mul_of_nonneg_right hbb (sub_pos.2 hsr).le)⟩
  | top => exact absurd hls (not_lt.2 le_top)
  | coe l =>
    have hl := EReal.coe_lt_coe_iff.1 hls
    have int : ∀ b x y, IntervalIntegrable (fun v => exp (b * v)) volume x y := fun b x y => (by fun_prop : Continuous fun v => exp (b * v)).intervalIntegrable _ _
    let I : ℝ → ℝ → ℝ → ℝ := fun b x y => ∫ v in x..y, exp (b * v)
    have pos : ∀ b x y, x < y → 0 < I b x y := fun b x y h => by have := whole_pos h b; rwa [tiltInt_stretch h] at this
    have e : ∀ b, ratioTo l s r b = 1 + I b s r / I b l s := fun b => by
      have h1 := pos b l s hl; have h2 := pos b l r (hl.trans hsr)
      have h3 : I b l r = I b l s + I b s r := (intervalIntegral.integral_add_adjacent_intervals (int b l s) (int b s r)).symm
      rw [ratioTo, JE_coe, JE_coe, J_eq hl, J_eq (hl.trans hsr), exp_sub, exp_log h1, exp_log h2]
      show I b l r / I b l s = _
      rw [h3, add_div, div_self h1.ne']
    rw [e, e]
    refine ⟨by have := div_pos (pos b s r hsr) (pos b l s hl); linarith, ?_⟩
    rw [add_le_add_iff_left, div_le_div_iff₀ (pos b l s hl) (pos b1 l s hl)]
    -- `e^((b1 - b) v)` is on one side of `e^((b1 - b) s)` before `s` and on the other after it
    have k := sub_nonneg.2 hbb
    have up : exp ((b1 - b) * s) * I b s r ≤ I b1 s r := by
      show _ * ∫ v in s..r, _ ≤ _
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_mono_on hsr.le ((int b s r).const_mul _) (int b1 s r) fun v hv => ?_
      rw [← exp_add]; exact exp_le_exp.2 (by nlinarith [hv.1, mul_le_mul_of_nonneg_left hv.1 k])
    have dn : I b1 l s ≤ exp ((b1 - b) * s) * I b l s := by
      show _ ≤ _ * ∫ v in l..s, _
      rw [← intervalIntegral.integral_const_mul]
      refine intervalIntegral.integral_mono_on hl.le (int b1 l s) ((int b l s).const_mul _) fun v hv => ?_
      rw [← exp_add]; exact exp_le_exp.2 (by nlinarith [hv.2, mul_le_mul_of_nonneg_left hv.2 k])
    have p1 := pos b s r hsr; have p2 := pos b l s hl; have p3 := exp_pos ((b1 - b) * s)
    calc I b s r * I b1 l s ≤ I b s r * (exp ((b1 - b) * s) * I b l s) := mul_le_mul_of_nonneg_left dn p1.le
      _ = exp ((b1 - b) * s) * I b s r * I b l s := by ring
      _ ≤ I b1 s r * I b l s := mul_le_mul_of_nonneg_right up p2.le

/-- `χ(ρ) - ρ χ'(ρ)` rises. -/
lemma topAt_mono {ρ ρ' : ℝ} (h0 : 0 < ρ) (h : ρ ≤ ρ') : topAt ρ ≤ topAt ρ' := by
  obtain ⟨-, -, cc, sl⟩ := smallest_lemma5
  have h1 := h0.trans_le h
  -- `χ(ρ) ≤ χ(ρ') + χ'(ρ') (ρ - ρ')`, and the slope at `ρ'` is no larger
  have a := concave_le_tangent cc.concaveOn (mem_Ioi.2 h1) (mem_Ioi.2 h0) (sl ρ' h1).1.hasFDerivAt
  have b := concave_le_tangent cc.concaveOn (mem_Ioi.2 h0) (mem_Ioi.2 h1) (sl ρ h0).1.hasFDerivAt
  simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at a b
  have s : chiSlope ρ' ≤ chiSlope ρ := by
    rcases h.eq_or_lt with e | e
    · rw [e]
    · by_contra hc
      have := mul_lt_mul_of_pos_left (not_le.1 hc) (sub_pos.2 e)
      linarith
  unfold topAt
  nlinarith [mul_le_mul_of_nonneg_left s h0.le]

/-- `χ(u) ≤ u / 2`. -/
lemma chi_half {u : ℝ} (hu : 0 < u) : chi u ≤ u / 2 := by
  obtain ⟨-, -, -, sl⟩ := smallest_lemma5
  -- `u / 2 - χ(u)` rises from 0
  have lim : Tendsto chi (𝓝[>] 0) (𝓝 0) := by
    -- `0 ≤ χ(H) = t + q(t)`, and `(1 - e^(-H)) / H` tends to 1
    have a : Tendsto (fun H : ℝ => (1 - exp (-H)) / H) (𝓝[>] 0) (𝓝 1) := by
      have d : HasDerivAt (fun H : ℝ => 1 - exp (-H)) 1 0 := by
        have := ((hasDerivAt_neg (0 : ℝ)).exp).const_sub 1
        simpa using this
      have := (hasDerivAt_iff_tendsto_slope_zero.1 d).mono_left (nhdsGT_le_nhdsNE 0)
      refine this.congr fun t => ?_
      simp [div_eq_inv_mul]
    have b := (a.log one_ne_zero).neg
    rw [log_one, neg_zero] at b
    exact b
  have m : MonotoneOn (fun u => u / 2 - chi u) (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun t ht => ((continuous_id.div_const 2).continuousAt.sub (hasDeriv_chi ht).continuousAt).continuousWithinAt) (fun t ht => ?_) fun t ht => ?_
    · rw [interior_Ioi] at ht
      exact (((hasDerivAt_id t).div_const 2).sub (hasDeriv_chi ht)).differentiableAt.differentiableWithinAt
    · rw [interior_Ioi] at ht
      have : HasDerivAt (fun u => u / 2 - chi u) (1 / 2 - chiSlope t) t := ((hasDerivAt_id t).div_const 2).sub (hasDeriv_chi ht)
      rw [this.deriv]; linarith [(sl t ht).2.2.1]
  have l2 : Tendsto (fun u => u / 2 - chi u) (𝓝[>] 0) (𝓝 (0 / 2 - 0)) := (((continuous_id.div_const 2).tendsto (0 : ℝ)).mono_left nhdsWithin_le_nhds).sub lim
  have : 0 / 2 - 0 ≤ u / 2 - chi u := le_of_tendsto l2 (by
    filter_upwards [Ioo_mem_nhdsGT hu] with x hx using m hx.1 hu hx.2.le)
  linarith

/-- **Lemma 9** of truncated_regressions.rst. An exact failure at `s`, with a shape `b ≤ b1`. In a window that ends at `r`, whatever `μ` is, the row adds at most `b s - J_lr(b) + χ(ρ) - ρ χ'(ρ)` with `ρ = e^(J_lr(b1) - J_ls(b1))`, and if `ρ ≤ 2`
at most `b s - J_lr(b)`. In a window without an end it adds at most `b s - J_ls(b) - 1`. -/
theorem exact_failure_held {l : EReal} {s r b1 : ℝ} (hls : l < s) (hsr : s ≤ r) (hb : 0 < b) (hbb : b ≤ b1) (μ n : ℝ) :
    smallRow ⟨.at s, l, r, n⟩ μ b ≤ b * s - JE l r b + topAt (ratioTo l s r b1) ∧
      (ratioTo l s r b1 ≤ 2 → smallRow ⟨.at s, l, r, n⟩ μ b ≤ b * s - JE l r b) ∧
      smallRow ⟨.at s, l, ⊤, n⟩ μ b ≤ b * s - JE l s b - 1 := by
  obtain ⟨r1, rm⟩ := ratioTo_mono hls hsr hb hbb
  set ρ := ratioTo l s r b with hρ
  have ρ0 : 0 < ρ := one_pos.trans_le r1
  set u := hazIn μ b l r with hu
  have u0 : 0 < u := exp_pos _
  have low : hazIn μ b l s = u / ρ := by
    rw [hu, hρ, hazIn, hazIn, ratioTo, ← exp_sub]; congr 1; ring
  -- the row in `u`
  have row : smallRow ⟨.at s, l, r, n⟩ μ b = b * s - JE l r b + (chi u - u / ρ) := by
    have e : chi u = μ + JE l r b + q (μ + JE l r b) := chi_exp _
    simp only [smallRow, atEnd_coe]
    rw [low, e]; ring
  obtain ⟨-, -, cc, sl⟩ := smallest_lemma5
  refine ⟨?_, fun h2 => ?_, ?_⟩
  · have a := concave_le_tangent cc.concaveOn (mem_Ioi.2 ρ0) (mem_Ioi.2 u0) (sl ρ ρ0).1.hasFDerivAt
    simp only [ContinuousLinearMap.toSpanSingleton_apply, smul_eq_mul] at a
    have k : (chiSlope ρ - 1 / ρ) * u ≤ 0 := mul_nonpos_of_nonpos_of_nonneg (by linarith [(sl ρ ρ0).2.2.2]) u0.le
    have t := topAt_mono ρ0 rm
    have e : u / ρ = 1 / ρ * u := by ring
    rw [row, e]
    have : chi u - 1 / ρ * u ≤ topAt ρ := by unfold topAt; nlinarith
    linarith
  · have a := chi_half u0
    have : u / 2 ≤ u / ρ := div_le_div_of_nonneg_left u0.le ρ0 (rm.trans h2)
    rw [row]; linarith
  · have e : hazIn μ b l s = exp (μ + JE l s b) := rfl
    have := add_one_le_exp (μ + JE l s b)
    simp only [smallRow, atEnd_top]
    rw [e]; linarith

/-- **Lemma 9**, that these are concave in the shape. (Along a direction with `b` still they do not change, as `μ` is not in them.) -/
theorem exact_failure_held_concave {l : EReal} {r : ℝ} (hlr : l < r) (s a : ℝ) : ConcaveOn ℝ (Ioi 0) fun b => b * s - JE l r b + a := by
  have lin : ConcaveOn ℝ (Ioi (0 : ℝ)) fun b => b * s + a := by
    refine ⟨convex_Ioi 0, fun x _ y _ p q' _ _ h => le_of_eq ?_⟩
    simp only [smul_eq_mul]; linear_combination a * h
  have := lin.sub (JE_convex hlr)
  refine this.congr fun b _ => ?_
  simp only [Pi.sub_apply]; ring

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.window_ceiling
#print axioms Surpyval.TruncatedRegressions.hazard_corner_ceiling
#print axioms Surpyval.TruncatedRegressions.window_split
#print axioms Surpyval.TruncatedRegressions.window_logs
#print axioms Surpyval.TruncatedRegressions.exact_failure_held
#print axioms Surpyval.TruncatedRegressions.exact_failure_held_concave
