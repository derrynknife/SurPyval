import SurpyvalProofs.NormalDirectAnyLaw

/-!
# The third moment of a polynomial of degree 2, from its second

Lemma 1 of `docs/proofs/normal_direct_any.rst`: for a law with a log-concave density on an interval and a polynomial `T` of degree 2 at most, `E |T|³ ≤ 1620 v³` with `v² = E T²`.
-/

open Real Set Filter Topology MeasureTheory
open scoped Pointwise

namespace Surpyval.NormalDirectAnyMoment

open NormalDirectAnyLaw

/-! ## The tails -/

/-- `(1 + ρ x)^6` and all its slopes in `x`, added up. -/
noncomputable def six (ρ x : ℝ) : ℝ :=
  (1 + ρ * x) ^ 6 + 6 * ρ * (1 + ρ * x) ^ 5 + 30 * ρ ^ 2 * (1 + ρ * x) ^ 4 + 120 * ρ ^ 3 * (1 + ρ * x) ^ 3 + 360 * ρ ^ 4 * (1 + ρ * x) ^ 2 + 720 * ρ ^ 5 * (1 + ρ * x) + 720 * ρ ^ 6

variable {J : Set ℝ} {φ : ℝ → ℝ}

/-- (4) of the proof, beyond `b`: `E (1 + 2 (y - b) / L)^6` over the tail is at most the share `α` times that for an exponential variable with the mean `L / ℓ`. -/
lemma tail_six (h : Law J φ) {b α μ ρ : ℝ} (hb : b ∈ J) (hα : 0 < α) (hμ : 0 < μ) (hρ : 0 < ρ) (ub : up J φ b = α) (fall : ∀ c ∈ J, b ≤ c → up J φ c ≤ α * exp (-(μ * (c - b)))) :
    IntegrableOn (fun y => (1 + ρ * (μ * (y - b))) ^ 6 * exp (φ y)) (J ∩ Ioi b) ∧ ∫ y in J ∩ Ioi b, (1 + ρ * (μ * (y - b))) ^ 6 * exp (φ y) ≤ α * six ρ 0 := by
  set f : ℝ → ℝ := fun y => (1 + ρ * (μ * (y - b))) ^ 6 * exp (φ y) with hf
  have c6 : Continuous fun y : ℝ => (1 + ρ * (μ * (y - b))) ^ 6 := by fun_prop
  have cf : ContinuousOn f J := c6.continuousOn.mul h.cont.rexp
  -- up to any `c` in `J`
  have part : ∀ c ∈ J, b ≤ c → IntegrableOn f (Ioc b c) ∧ ∫ y in Ioc b c, f y ≤ α * six ρ 0 := by
    intro c hc hbc
    have sub : Icc b c ⊆ J := h.oc.out hb hc
    have ci : ContinuousOn f (Icc b c) := cf.mono sub
    have ii : IntervalIntegrable f volume b c := ci.intervalIntegrable_of_Icc hbc
    refine ⟨(intervalIntegrable_iff_integrableOn_Ioc_of_le hbc).1 ii, ?_⟩
    rw [← intervalIntegral.integral_of_le hbc]
    let w : ℝ → ℝ := fun y => 1 + ρ * (μ * (y - b))
    let Φ : ℝ → ℝ := fun t => (∫ y in b..t, f y) + up J φ t * w t ^ 6 + α * exp (-(μ * (t - b))) * (six ρ (μ * (t - b)) - w t ^ 6)
    have dw : ∀ t, HasDerivAt w (ρ * μ) t := fun t => by
      refine ((((hasDerivAt_id t).sub_const b).const_mul μ).const_mul ρ |>.const_add 1).congr_deriv ?_
      ring
    have de : ∀ t, HasDerivAt (fun t => exp (-(μ * (t - b)))) (-(μ * exp (-(μ * (t - b))))) t := fun t => by
      refine ((((hasDerivAt_id t).sub_const b).const_mul μ).neg.exp).congr_deriv ?_
      simp only [id, Pi.neg_apply]; ring
    have dd : ∀ t ∈ Icc b c, HasDerivAt (fun t => up J φ t * w t ^ 6 + α * exp (-(μ * (t - b))) * (six ρ (μ * (t - b)) - w t ^ 6))
        (-f t + (up J φ t - α * exp (-(μ * (t - b)))) * (6 * w t ^ 5 * (ρ * μ))) t := fun t ht => by
      have w6 := (dw t).pow 6
      have R : HasDerivAt (fun t => six ρ (μ * (t - b)) - w t ^ 6)
          (6 * ρ * (5 * w t ^ 4 * (ρ * μ)) + 30 * ρ ^ 2 * (4 * w t ^ 3 * (ρ * μ)) + 120 * ρ ^ 3 * (3 * w t ^ 2 * (ρ * μ)) + 360 * ρ ^ 4 * (2 * w t * (ρ * μ)) + 720 * ρ ^ 5 * (ρ * μ)) t := by
        have a := (((((((dw t).pow 5).const_mul (6 * ρ)).add (((dw t).pow 4).const_mul (30 * ρ ^ 2))).add (((dw t).pow 3).const_mul (120 * ρ ^ 3))).add
          (((dw t).pow 2).const_mul (360 * ρ ^ 4))).add ((dw t).const_mul (720 * ρ ^ 5))).add_const (720 * ρ ^ 6)
        refine (a.congr_of_eventuallyEq (Eventually.of_forall fun t => ?_)).congr_deriv ?_
        · simp only [six, w, Pi.add_apply, Pi.pow_apply]; ring
        · push_cast; ring
      refine (((h.hasDeriv_up (sub ht)).mul w6).add (((de t).const_mul α).mul R)).congr_deriv ?_
      simp only [hf, six, w, Pi.pow_apply]; push_cast; ring
    have dI : ∀ t ∈ Ioo b c, HasDerivAt (fun t => ∫ y in b..t, f y) (f t) t := fun t ht => by
      have sm : StronglyMeasurableAtFilter f (𝓝 t) volume := ContinuousOn.stronglyMeasurableAtFilter h.op cf t (sub ⟨ht.1.le, ht.2.le⟩)
      refine intervalIntegral.integral_hasDerivAt_right ((ci.mono (Icc_subset_Icc le_rfl ht.2.le)).intervalIntegrable_of_Icc ht.1.le) sm ?_
      exact (cf t (sub ⟨ht.1.le, ht.2.le⟩)).continuousAt (h.op.mem_nhds (sub ⟨ht.1.le, ht.2.le⟩))
    have w1 : ∀ t ∈ Icc b c, 1 ≤ w t := fun t ht => by
      have : 0 ≤ ρ * (μ * (t - b)) := mul_nonneg hρ.le (mul_nonneg hμ.le (sub_nonneg.2 ht.1))
      simp only [w]; linarith
    have anti : AntitoneOn Φ (Icc b c) := by
      have cI : ContinuousOn (fun t => ∫ y in b..t, f y) (Icc b c) := by
        have := intervalIntegral.continuousOn_primitive_interval (μ := volume) (f := f) (a := b) (b := c) (by rw [uIcc_of_le hbc]; exact ci.integrableOn_Icc)
        rwa [uIcc_of_le hbc] at this
      have e : Φ = fun t => (∫ y in b..t, f y) + (up J φ t * w t ^ 6 + α * exp (-(μ * (t - b))) * (six ρ (μ * (t - b)) - w t ^ 6)) := by funext t; simp only [Φ]; ring
      rw [e]
      have dT : ∀ t ∈ interior (Icc b c), HasDerivAt (fun t => (∫ y in b..t, f y) + (up J φ t * w t ^ 6 + α * exp (-(μ * (t - b))) * (six ρ (μ * (t - b)) - w t ^ 6)))
          (f t + (-f t + (up J φ t - α * exp (-(μ * (t - b)))) * (6 * w t ^ 5 * (ρ * μ)))) t := fun t ht => (dI t (by rwa [interior_Icc] at ht)).add (dd t (interior_subset ht))
      refine antitoneOn_of_deriv_nonpos (convex_Icc b c) (cI.add fun t ht => (dd t ht).continuousAt.continuousWithinAt) (fun t ht => (dT t ht).differentiableAt.differentiableWithinAt) fun t ht => ?_
      rw [(dT t ht).deriv]
      have ht := interior_subset ht
      have a := fall t (sub ht) ht.1
      have b' : 0 ≤ 6 * w t ^ 5 * (ρ * μ) := by have := w1 t ht; positivity
      have := mul_nonneg (sub_nonneg.2 a) b'
      linarith
    have k := anti (left_mem_Icc.2 hbc) (right_mem_Icc.2 hbc) hbc
    have start : Φ b = α * six ρ 0 := by simp [Φ, w, ub]; ring
    rw [start] at k
    have n1 : 0 ≤ up J φ c * w c ^ 6 := mul_nonneg (h.up_pos hc).le (by positivity)
    have n2 : 0 ≤ α * exp (-(μ * (c - b))) * (six ρ (μ * (c - b)) - w c ^ 6) := by
      have wc : 0 ≤ 1 + ρ * (μ * (c - b)) := zero_le_one.trans (w1 c (right_mem_Icc.2 hbc))
      refine mul_nonneg (by positivity) ?_
      have : six ρ (μ * (c - b)) - w c ^ 6 = 6 * ρ * (1 + ρ * (μ * (c - b))) ^ 5 + 30 * ρ ^ 2 * (1 + ρ * (μ * (c - b))) ^ 4 + 120 * ρ ^ 3 * (1 + ρ * (μ * (c - b))) ^ 3 + 360 * ρ ^ 4 * (1 + ρ * (μ * (c - b))) ^ 2 + 720 * ρ ^ 5 * (1 + ρ * (μ * (c - b))) + 720 * ρ ^ 6 := by
        simp only [six, w]; ring
      rw [this]; positivity
    simp only [Φ] at k; linarith
  -- and all of it, through the rational numbers of `J`
  let Q := {q : ℚ // (q : ℝ) ∈ J ∧ b ≤ q}
  have hJb : ∀ x ∈ J, b < x → ∃ q : Q, x ≤ (q.1 : ℝ) := fun x hx hbx => by
    obtain ⟨ε, hε, hB⟩ := Metric.isOpen_iff.1 h.op x hx
    obtain ⟨q, h1, h2⟩ := exists_rat_btwn (show x < x + ε by linarith)
    exact ⟨⟨q, hB (by rw [Metric.mem_ball, Real.dist_eq, abs_of_pos (by linarith)]; linarith), by linarith⟩, h1.le⟩
  have hne : Nonempty Q := by
    obtain ⟨ε, hε, hB⟩ := Metric.isOpen_iff.1 h.op b hb
    have : b + ε / 2 ∈ J := hB (by rw [Metric.mem_ball, Real.dist_eq, add_sub_cancel_left, abs_of_pos (by linarith)]; linarith)
    exact ⟨(hJb _ this (by linarith)).choose⟩
  have mS : MeasurableSet (J ∩ Ioi b) := h.op.measurableSet.inter measurableSet_Ioi
  have cover : AECover (volume.restrict (J ∩ Ioi b)) (atTop : Filter Q) fun q => Ioc b (q.1 : ℝ) := by
    refine ⟨?_, fun q => measurableSet_Ioc⟩
    refine (ae_restrict_iff' mS).2 (Eventually.of_forall fun x hx => ?_)
    obtain ⟨q, hq⟩ := hJb x hx.1 hx.2
    filter_upwards [eventually_ge_atTop q] with q' hq'
    exact ⟨hx.2, hq.trans (by exact_mod_cast hq')⟩
  have same : ∀ q : Q, (volume.restrict (J ∩ Ioi b)).restrict (Ioc b (q.1 : ℝ)) = volume.restrict (Ioc b (q.1 : ℝ)) := fun q => by
    rw [Measure.restrict_restrict measurableSet_Ioc]
    congr 1
    exact inter_eq_left.2 fun x hx => ⟨h.oc.out hb q.2.1 ⟨hx.1.le, hx.2⟩, hx.1⟩
  have i1 : ∀ q : Q, IntegrableOn f (Ioc b (q.1 : ℝ)) (volume.restrict (J ∩ Ioi b)) := fun q => by rw [IntegrableOn, same]; exact (part _ q.2.1 q.2.2).1
  have i2 : ∀ q : Q, ∫ x in Ioc b (q.1 : ℝ), f x ∂(volume.restrict (J ∩ Ioi b)) ≤ α * six ρ 0 := fun q => by rw [same]; exact (part _ q.2.1 q.2.2).2
  have nn : ∀ x, 0 ≤ f x := fun x => mul_nonneg (Even.pow_nonneg (by decide) _) (exp_pos _).le
  have int := cover.integrable_of_integral_bounded_of_nonneg_ae (α * six ρ 0) i1 (Eventually.of_forall nn) (Eventually.of_forall i2)
  exact ⟨int, le_of_tendsto (cover.integral_tendsto_of_countably_generated int) (Eventually.of_forall i2)⟩

/-! ## The polynomial -/

/-- (3) of the proof: with `u = (y - m) / H` a polynomial of degree 2 at most is, squared, at most its mean square between `m - H` and `m + H` times `1 + 3 u² + 5/4 (3 u² - 1)²`. -/
lemma quad_bound (c0 c1 c2 m : ℝ) {H : ℝ} (hH : 0 < H) (y : ℝ) :
    (c0 + c1 * y + c2 * y ^ 2) ^ 2 ≤ (∫ y in (m - H)..(m + H), (c0 + c1 * y + c2 * y ^ 2) ^ 2) / (2 * H) * (1 + 3 * ((y - m) / H) ^ 2 + 5 / 4 * (3 * ((y - m) / H) ^ 2 - 1) ^ 2) := by
  set A := c0 + c1 * m + c2 * (m ^ 2 + H ^ 2 / 3) with hA
  set B := c1 * H + 2 * c2 * m * H with hB
  set C := 2 * c2 * H ^ 2 / 3 with hC
  have e1 : ∫ y in (m - H)..(m + H), (c0 + c1 * y + c2 * y ^ 2) ^ 2 = 2 * H * (A ^ 2 + B ^ 2 / 3 + C ^ 2 / 5) := by
    have := intervalIntegral.integral_eq_sub_of_hasDerivAt (a := m - H) (b := m + H)
      (f := fun y => c0 ^ 2 * y + c0 * c1 * y ^ 2 + (c1 ^ 2 + 2 * c0 * c2) * y ^ 3 / 3 + c1 * c2 * y ^ 4 / 2 + c2 ^ 2 * y ^ 5 / 5) (f' := fun y => (c0 + c1 * y + c2 * y ^ 2) ^ 2)
      (fun y _ => by
        have a := (((((hasDerivAt_id y).const_mul (c0 ^ 2)).add ((hasDerivAt_pow 2 y).const_mul (c0 * c1))).add (((hasDerivAt_pow 3 y).const_mul (c1 ^ 2 + 2 * c0 * c2)).div_const 3)).add
          (((hasDerivAt_pow 4 y).const_mul (c1 * c2)).div_const 2)).add (((hasDerivAt_pow 5 y).const_mul (c2 ^ 2)).div_const 5)
        refine a.congr_deriv ?_
        push_cast; ring)
      ((Continuous.intervalIntegrable (by fun_prop) _ _))
    rw [this, hA, hB, hC]; ring
  set u := (y - m) / H with hu
  have ey : y = m + H * u := by rw [hu]; field_simp; ring
  have e2 : c0 + c1 * y + c2 * y ^ 2 = A + B * u + C * ((3 * u ^ 2 - 1) / 2) := by rw [hA, hB, hC, ey]; ring
  rw [e1, e2, mul_div_cancel_left₀ _ (by positivity : (2 * H) ≠ 0)]
  set P := (3 * u ^ 2 - 1) / 2 with hP
  have e3 : 1 + 3 * u ^ 2 + 5 / 4 * (3 * u ^ 2 - 1) ^ 2 = 1 + 3 * u ^ 2 + 5 * P ^ 2 := by rw [hP]; ring
  rw [e3]
  nlinarith [sq_nonneg (B - 3 * A * u), sq_nonneg (C - 5 * A * P), sq_nonneg (5 * B * P - 3 * C * u)]

lemma root_num : (√(45 / 4 : ℝ)) ≤ 3.3542 := by
  rw [show (3.3542 : ℝ) = √(3.3542 ^ 2) by rw [sqrt_sq (by norm_num)]]
  exact sqrt_le_sqrt (by norm_num)

lemma log_num : (7.595 : ℝ) ≤ log ((1 - 1 / 2000) / (1 / 2000)) := by
  rw [show ((1 : ℝ) - 1 / 2000) / (1 / 2000) = 1999 by norm_num, le_log_iff_exp_le (by norm_num)]
  have e1 : exp 7 ≤ 1096.64 := by
    have : exp (7 : ℝ) = exp 1 ^ 7 := by rw [← Real.exp_natCast_mul]; norm_num
    rw [this]
    calc exp 1 ^ 7 ≤ 2.7182818286 ^ 7 := pow_le_pow_left₀ (exp_pos _).le Real.exp_one_lt_d9.le 7
      _ ≤ _ := by norm_num
  have e2 : exp 0.595 ≤ 1.8135 := by
    have := Real.exp_bound' (show (0 : ℝ) ≤ 0.595 by norm_num) (by norm_num) (n := 6) (by norm_num)
    simp only [Finset.sum_range_succ, Finset.range_zero, Finset.sum_empty, Nat.factorial] at this
    refine this.trans ?_
    norm_num
  rw [show (7.595 : ℝ) = 7 + 0.595 by norm_num, exp_add]
  calc _ ≤ 1096.64 * 1.8135 := mul_le_mul e1 e2 (exp_pos _).le (by norm_num)
    _ ≤ 1999 := by norm_num

/-- The numbers of (4), put together. -/
lemma last_numbers {V S : ℝ} (V0 : 0 ≤ V) (S0 : 0 ≤ S) (S1 : S ≤ 9.735) :
    2 * ((√(45 / 4) * √(V / (1 / 2000 * 7.595))) ^ 3 * (1 / 2000 * S)) + 3 * √(V / (1 / 2000 * 7.595)) * V ≤ 1620 * √V ^ 3 := by
  set v := √V with hv
  have v0 : 0 ≤ v := sqrt_nonneg _
  have ev : V = v ^ 2 := (sq_sqrt V0).symm
  have w1 : √(1 / (1 / 2000 * 7.595)) ≤ 16.2278 := by
    rw [show (16.2278 : ℝ) = √(16.2278 ^ 2) by rw [sqrt_sq (by norm_num)]]
    exact sqrt_le_sqrt (by norm_num)
  have eM : √(V / (1 / 2000 * 7.595)) ≤ 16.2278 * v := by
    rw [div_eq_mul_one_div, sqrt_mul V0, mul_comm]; exact mul_le_mul_of_nonneg_right w1 v0
  have m0 : 0 ≤ √(V / (1 / 2000 * 7.595)) := sqrt_nonneg _
  set q := √(V / (1 / 2000 * 7.595))
  have B0 : 0 ≤ √(45 / 4) * q := mul_nonneg (sqrt_nonneg _) m0
  have eB : √(45 / 4) * q ≤ 3.3542 * 16.2278 * v := by
    calc √(45 / 4) * q ≤ 3.3542 * (16.2278 * v) := mul_le_mul root_num eM m0 (by norm_num)
      _ = _ := by ring
  have v3 := pow_nonneg v0 3
  have B3 : (√(45 / 4) * q) ^ 3 ≤ 161300 * v ^ 3 := (pow_le_pow_left₀ B0 eB 3).trans (by
    rw [mul_pow]; exact mul_le_mul_of_nonneg_right (by norm_num) v3)
  have t : (√(45 / 4) * q) ^ 3 * (1 / 2000 * S) ≤ 161300 * v ^ 3 * (1 / 2000 * 9.735) :=
    mul_le_mul B3 (mul_le_mul_of_nonneg_left S1 (by norm_num)) (by positivity) (by positivity)
  have n : 3 * q * V ≤ 48.7 * v ^ 3 := by
    have := mul_le_mul_of_nonneg_right eM V0
    have e : v * V = v ^ 3 := by rw [ev]; ring
    calc 3 * q * V = 3 * (q * V) := by ring
      _ ≤ 3 * (16.2278 * v * V) := by linarith
      _ = 48.6834 * v ^ 3 := by rw [mul_assoc, e]; ring
      _ ≤ _ := by linarith
  linarith

/-- On an open interval. -/
lemma third_open (h : Law J φ) (c0 c1 c2 : ℝ) (h2 : IntegrableOn (fun y => (c0 + c1 * y + c2 * y ^ 2) ^ 2 * exp (φ y)) J) :
    IntegrableOn (fun y => |c0 + c1 * y + c2 * y ^ 2| ^ 3 * exp (φ y)) J ∧
      ∫ y in J, |c0 + c1 * y + c2 * y ^ 2| ^ 3 * exp (φ y) ≤ 1620 * √(∫ y in J, (c0 + c1 * y + c2 * y ^ 2) ^ 2 * exp (φ y)) ^ 3 := by
  set T : ℝ → ℝ := fun y => c0 + c1 * y + c2 * y ^ 2 with hT
  set V := ∫ y in J, T y ^ 2 * exp (φ y) with hV
  have cT : Continuous T := by simp only [hT]; fun_prop
  have V0 : 0 ≤ V := integral_nonneg fun y => mul_nonneg (sq_nonneg _) (exp_pos _).le
  -- the two places
  obtain ⟨a, ha, ua⟩ := h.quantile (p := 1 - 1 / 2000) (by norm_num) (by norm_num)
  obtain ⟨b, hb, ub⟩ := h.quantile (p := 1 / 2000) (by norm_num) (by norm_num)
  have hab : a < b := by
    by_contra hle
    have := h.up_anti (not_lt.1 hle)
    rw [ua, ub] at this; norm_num at this
  have L0 := sub_pos.2 hab
  set L := b - a with hL
  obtain ⟨f1, t1⟩ := h.upper ha hb hab (by norm_num) ua ub log_num
  have h' := h.mirror
  have ha' : -a ∈ -J := by simpa using ha
  have hb' : -b ∈ -J := by simpa using hb
  obtain ⟨f2, t2⟩ := h'.upper hb' ha' (neg_lt_neg hab) (α := 1 / 2000) (by norm_num) (by rw [h.up_mirror, ub]) (by rw [h.up_mirror, ua]; norm_num) log_num
  rw [show -a - -b = L by rw [hL]; ring] at f2 t2
  simp only [neg_neg] at f2
  rw [← hL] at f1 t1
  -- the density between them
  have sub : Icc a b ⊆ J := h.oc.out ha hb
  have dens : ∀ y ∈ Icc a b, 1 / 2000 * 7.595 / L ≤ exp (φ y) := fun y hy => by
    have := h.conc.min_le_of_mem_Icc ha hb hy
    refine le_trans ?_ (exp_le_exp.2 this)
    rcases min_choice (φ a) (φ b) with e | e <;> rw [e]
    · exact f2
    · exact f1
  set κ : ℝ := 1 / 2000 * 7.595 with hκ
  have κ0 : 0 < κ := by rw [hκ]; norm_num
  set M := V / κ with hM
  have M0 : 0 ≤ M := div_nonneg V0 κ0.le
  -- `(i)`: the mean square between them, without the density
  have mean : (∫ y in a..b, T y ^ 2) / L ≤ M := by
    have i1 : IntegrableOn (fun y => κ / L * T y ^ 2) (Ioc a b) := (Continuous.integrableOn_Icc (by fun_prop)).mono_set Ioc_subset_Icc_self
    have sub' : Ioc a b ⊆ J := Ioc_subset_Icc_self.trans sub
    have k := setIntegral_mono_on i1 (h2.mono_set sub') measurableSet_Ioc fun y hy => by
      rw [mul_comm]; exact mul_le_mul_of_nonneg_left (dens y (Ioc_subset_Icc_self hy)) (sq_nonneg (T y))
    have k2 : ∫ y in Ioc a b, T y ^ 2 * exp (φ y) ≤ V :=
      setIntegral_mono_set h2 (Eventually.of_forall fun y => mul_nonneg (sq_nonneg _) (exp_pos _).le) (Eventually.of_forall fun _ hy => sub' hy)
    rw [integral_const_mul, ← intervalIntegral.integral_of_le hab.le] at k
    have := k.trans k2
    rw [hM, le_div_iff₀ κ0]
    calc _ = κ / L * ∫ y in a..b, T y ^ 2 := by ring
      _ ≤ V := this
  set m := (a + b) / 2 with hm
  have sq : ∀ y, T y ^ 2 ≤ M * (1 + 3 * ((y - m) / (L / 2)) ^ 2 + 5 / 4 * (3 * ((y - m) / (L / 2)) ^ 2 - 1) ^ 2) := fun y => by
    have q := quad_bound c0 c1 c2 m (H := L / 2) (by positivity) y
    rw [show m - L / 2 = a by rw [hm, hL]; ring, show m + L / 2 = b by rw [hm, hL]; ring, show 2 * (L / 2) = L by ring] at q
    exact q.trans (mul_le_mul_of_nonneg_right mean (by positivity))
  -- between them
  have near : ∀ y ∈ Icc a b, |T y| ≤ 3 * √M := fun y hy => by
    have u1 : |(y - m) / (L / 2)| ≤ 1 := by
      rw [abs_div, abs_of_pos (show 0 < L / 2 by positivity), div_le_one (by positivity), abs_le, hm, hL]
      constructor <;> linarith [hy.1, hy.2]
    set u := (y - m) / (L / 2)
    have u2 : u ^ 2 ≤ 1 := by rw [← sq_abs]; exact pow_le_one₀ (abs_nonneg _) u1
    have k : T y ^ 2 ≤ M * (1 + 3 * u ^ 2 + 5 / 4 * (3 * u ^ 2 - 1) ^ 2) := sq y
    have : T y ^ 2 ≤ M * 9 := k.trans (mul_le_mul_of_nonneg_left (by nlinarith [mul_nonneg (sub_nonneg.2 u2) (sq_nonneg u)]) M0)
    have := abs_le_sqrt this
    rwa [sqrt_mul M0, show (9 : ℝ) = 3 ^ 2 by norm_num, sqrt_sq (by norm_num), mul_comm] at this
  -- beyond them
  set B := √(45 / 4) * √M with hBd
  have B0 : 0 ≤ B := mul_nonneg (sqrt_nonneg _) (sqrt_nonneg _)
  have outside : ∀ y u : ℝ, 1 ≤ u → (y = m + L / 2 * u ∨ y = m - L / 2 * u) → |T y| ^ 3 ≤ B ^ 3 * u ^ 6 := fun y u hu hy => by
    have e : ((y - m) / (L / 2)) ^ 2 = u ^ 2 := by
      rcases hy with rfl | rfl
      · rw [add_sub_cancel_left, mul_div_cancel_left₀ _ (by positivity : L / 2 ≠ 0)]
      · rw [show m - L / 2 * u - m = L / 2 * -u by ring, mul_div_cancel_left₀ _ (by positivity : L / 2 ≠ 0), neg_sq]
    have k := sq y
    rw [e] at k
    have u2 : 1 ≤ u ^ 2 := one_le_pow₀ hu
    have : T y ^ 2 ≤ 45 / 4 * M * (u ^ 2) ^ 2 := k.trans (by
      have : 1 + 3 * u ^ 2 + 5 / 4 * (3 * u ^ 2 - 1) ^ 2 ≤ 45 / 4 * (u ^ 2) ^ 2 := by nlinarith
      nlinarith [mul_le_mul_of_nonneg_left this M0])
    have k2 := abs_le_sqrt this
    rw [sqrt_mul (by positivity), sqrt_sq (by positivity), sqrt_mul (by norm_num), ← hBd] at k2
    calc |T y| ^ 3 ≤ (B * u ^ 2) ^ 3 := pow_le_pow_left₀ (abs_nonneg _) k2 3
      _ = _ := by ring
  set S := six (2 / 7.595) 0 with hS
  have S1 : S ≤ 9.735 := by rw [hS, six]; norm_num
  have ℓ0 : 0 < 7.595 / L := by positivity
  -- above `b`
  have uE : ∀ y, 1 + 2 / 7.595 * (7.595 / L * (y - b)) = 1 + 2 * (y - b) / L := fun y => by field_simp
  have c3 : Continuous fun y => |T y| ^ 3 := cT.abs.pow 3
  have cφ : ContinuousOn (fun y => |T y| ^ 3 * exp (φ y)) J := c3.continuousOn.mul h.cont.rexp
  obtain ⟨g1, g2⟩ := tail_six h (b := b) (α := 1 / 2000) (μ := 7.595 / L) (ρ := 2 / 7.595) hb (by norm_num) ℓ0 (by norm_num) ub t1
  have ovr : ∀ y ∈ J ∩ Ioi b, |T y| ^ 3 * exp (φ y) ≤ B ^ 3 * ((1 + 2 / 7.595 * (7.595 / L * (y - b))) ^ 6 * exp (φ y)) := fun y hy => by
    rw [← mul_assoc]
    refine mul_le_mul_of_nonneg_right (outside y _ ?_ (.inl ?_)) (exp_pos _).le
    · rw [uE]; have : 0 ≤ 2 * (y - b) / L := div_nonneg (by linarith [show b < y from hy.2]) L0.le
      linarith
    · rw [uE, hm]; field_simp; rw [hL]; ring
  have mS : MeasurableSet (J ∩ Ioi b) := h.op.measurableSet.inter measurableSet_Ioi
  have j1 : IntegrableOn (fun y => |T y| ^ 3 * exp (φ y)) (J ∩ Ioi b) := by
    refine Integrable.mono' (g1.const_mul (B ^ 3)) ((cφ.mono inter_subset_left).aestronglyMeasurable mS) ((ae_restrict_iff' mS).2 (Eventually.of_forall fun y hy => ?_))
    rw [norm_of_nonneg (mul_nonneg (by positivity) (exp_pos _).le)]; exact ovr y hy
  have k1 : ∫ y in J ∩ Ioi b, |T y| ^ 3 * exp (φ y) ≤ B ^ 3 * (1 / 2000 * S) := by
    refine (setIntegral_mono_on j1 (g1.const_mul (B ^ 3)) mS ovr).trans ?_
    rw [integral_const_mul]; exact mul_le_mul_of_nonneg_left g2 (by positivity)
  -- below `a`, in the mirror
  obtain ⟨g1', g2'⟩ := tail_six h' (b := -a) (α := 1 / 2000) (μ := 7.595 / L) (ρ := 2 / 7.595) ha' (by norm_num) ℓ0 (by norm_num) (by rw [h.up_mirror, ua]; norm_num) t2
  have mS' : MeasurableSet (-J ∩ Ioi (-a)) := h'.op.measurableSet.inter measurableSet_Ioi
  have ovr' : ∀ y ∈ -J ∩ Ioi (-a), |T (-y)| ^ 3 * exp (φ (-y)) ≤ B ^ 3 * ((1 + 2 / 7.595 * (7.595 / L * (y - -a))) ^ 6 * exp (φ (-y))) := fun y hy => by
    rw [← mul_assoc]
    refine mul_le_mul_of_nonneg_right (outside (-y) _ ?_ (.inr ?_)) (exp_pos _).le
    · have e : 1 + 2 / 7.595 * (7.595 / L * (y - -a)) = 1 + 2 * (y - -a) / L := by field_simp
      rw [e]; have : 0 ≤ 2 * (y - -a) / L := div_nonneg (by linarith [show -a < y from hy.2]) L0.le
      linarith
    · have e : 1 + 2 / 7.595 * (7.595 / L * (y - -a)) = 1 + 2 * (y - -a) / L := by field_simp
      rw [e, hm]; field_simp; rw [hL]; ring
  have cφ' : ContinuousOn (fun y => |T (-y)| ^ 3 * exp (φ (-y))) (-J) := cφ.comp continuousOn_neg fun y hy => hy
  have j2' : IntegrableOn (fun y => |T (-y)| ^ 3 * exp (φ (-y))) (-J ∩ Ioi (-a)) := by
    refine Integrable.mono' (g1'.const_mul (B ^ 3)) ((cφ'.mono inter_subset_left).aestronglyMeasurable mS') ((ae_restrict_iff' mS').2 (Eventually.of_forall fun y hy => ?_))
    rw [norm_of_nonneg (mul_nonneg (by positivity) (exp_pos _).le)]; exact ovr' y hy
  have k2' : ∫ y in -J ∩ Ioi (-a), |T (-y)| ^ 3 * exp (φ (-y)) ≤ B ^ 3 * (1 / 2000 * S) := by
    refine (setIntegral_mono_on j2' (g1'.const_mul (B ^ 3)) mS' ovr').trans ?_
    rw [integral_const_mul]; exact mul_le_mul_of_nonneg_left g2' (by positivity)
  have mA : MeasurableSet (J ∩ Iio a) := h.op.measurableSet.inter measurableSet_Iio
  have ind : (-J ∩ Ioi (-a)).indicator (fun y => |T (-y)| ^ 3 * exp (φ (-y))) = fun y => (J ∩ Iio a).indicator (fun y => |T y| ^ 3 * exp (φ y)) (-y) := by
    funext y
    have : y ∈ -J ∩ Ioi (-a) ↔ -y ∈ J ∩ Iio a := by simp only [mem_inter_iff, Set.mem_neg, mem_Ioi, mem_Iio]; constructor <;> rintro ⟨h1, h2⟩ <;> exact ⟨h1, by linarith⟩
    by_cases hy : y ∈ -J ∩ Ioi (-a)
    · rw [indicator_of_mem hy, indicator_of_mem (this.1 hy)]
    · rw [indicator_of_notMem hy, indicator_of_notMem fun h => hy (this.2 h)]
  have j2 : IntegrableOn (fun y => |T y| ^ 3 * exp (φ y)) (J ∩ Iio a) := by
    rw [← integrable_indicator_iff mS', ind] at j2'
    rw [← integrable_indicator_iff mA]
    have := j2'.comp_neg
    simpa using this
  have k2 : ∫ y in J ∩ Iio a, |T y| ^ 3 * exp (φ y) ≤ B ^ 3 * (1 / 2000 * S) := by
    rw [← integral_indicator mS', ind, integral_neg_eq_self (fun y => (J ∩ Iio a).indicator (fun y => |T y| ^ 3 * exp (φ y)) y) volume, integral_indicator mA] at k2'
    exact k2'
  -- between
  have j3 : IntegrableOn (fun y => |T y| ^ 3 * exp (φ y)) (Icc a b) := (cφ.mono sub).integrableOn_Icc
  have k3 : ∫ y in Icc a b, |T y| ^ 3 * exp (φ y) ≤ 3 * √M * V := by
    have i := (h2.mono_set sub).const_mul (3 * √M)
    refine (setIntegral_mono_on j3 i measurableSet_Icc fun y hy => ?_).trans ?_
    · have e : |T y| ^ 3 = |T y| * T y ^ 2 := by rw [← sq_abs (T y)]; ring
      rw [e, mul_assoc]
      exact mul_le_mul_of_nonneg_right (near y hy) (mul_nonneg (sq_nonneg _) (exp_pos _).le)
    · rw [integral_const_mul]
      refine mul_le_mul_of_nonneg_left ?_ (by positivity)
      exact setIntegral_mono_set h2 (Eventually.of_forall fun y => mul_nonneg (sq_nonneg _) (exp_pos _).le) (Eventually.of_forall fun _ hy => sub hy)
  -- together
  have cut : J = (J ∩ Iio a) ∪ (Icc a b ∪ (J ∩ Ioi b)) := by
    ext y
    constructor
    · intro hy
      rcases lt_or_ge y a with h1 | h1
      · exact .inl ⟨hy, h1⟩
      · rcases le_or_gt y b with h2 | h2
        · exact .inr (.inl ⟨h1, h2⟩)
        · exact .inr (.inr ⟨hy, h2⟩)
    · rintro (h1 | h1 | h1)
      · exact h1.1
      · exact sub h1
      · exact h1.1
  have dis1 : Disjoint (Icc a b) (J ∩ Ioi b) := Set.disjoint_left.2 fun y h1 h2 => absurd h1.2 (not_le.2 h2.2)
  have dis2 : Disjoint (J ∩ Iio a) (Icc a b ∪ (J ∩ Ioi b)) := Set.disjoint_left.2 fun y h1 h2 => by
    have h1 : y < a := h1.2
    rcases h2 with h2 | h2
    · linarith [h2.1]
    · linarith [show b < y from h2.2]
  have all := j2.union (j3.union j1)
  rw [← cut] at all
  refine ⟨all, ?_⟩
  have e : ∫ y in J, |T y| ^ 3 * exp (φ y) = (∫ y in J ∩ Iio a, |T y| ^ 3 * exp (φ y)) + ((∫ y in Icc a b, |T y| ^ 3 * exp (φ y)) + ∫ y in J ∩ Ioi b, |T y| ^ 3 * exp (φ y)) := by
    conv_lhs => rw [cut]
    rw [setIntegral_union dis2 (measurableSet_Icc.union mS) j2 (j3.union j1), setIntegral_union dis1 mS j3 j1]
  rw [e]
  have := last_numbers V0 (S := S) (by rw [hS, six]; norm_num) S1
  rw [← hκ, ← hM, ← hBd] at this
  linarith

/-- **Lemma 1** of normal_direct_any.rst. Let `y` have the density `exp (φ y)` on an interval `J`, `φ` concave, and let `T y = c0 + c1 y + c2 y²`. Then the third absolute moment of `T` is at most 1620 times the 3/2 power of its second moment, which is its variance where its mean is 0. -/
theorem third_from_second {J : Set ℝ} {φ : ℝ → ℝ} (hφ : ConcaveOn ℝ J φ) (one : ∫ y in J, exp (φ y) = 1) (c0 c1 c2 : ℝ) (h2 : IntegrableOn (fun y => (c0 + c1 * y + c2 * y ^ 2) ^ 2 * exp (φ y)) J) :
    IntegrableOn (fun y => |c0 + c1 * y + c2 * y ^ 2| ^ 3 * exp (φ y)) J ∧
      ∫ y in J, |c0 + c1 * y + c2 * y ^ 2| ^ 3 * exp (φ y) ≤ 1620 * √(∫ y in J, (c0 + c1 * y + c2 * y ^ 2) ^ 2 * exp (φ y)) ^ 3 := by
  -- the ends of the interval have no share
  have e : (interior J : Set ℝ) =ᵐ[volume] J := interior_ae_eq_of_null_frontier (hφ.1.addHaar_frontier volume)
  have r : volume.restrict (interior J) = volume.restrict J := Measure.restrict_congr_set e
  have h : Law (interior J) φ := ⟨isOpen_interior, hφ.subset interior_subset hφ.1.interior, by rw [r]; exact one⟩
  have := third_open h c0 c1 c2 (by rw [IntegrableOn, r]; exact h2)
  rw [IntegrableOn, r] at this
  exact this

end Surpyval.NormalDirectAnyMoment

#print axioms Surpyval.NormalDirectAnyMoment.third_from_second
