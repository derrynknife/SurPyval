import SurpyvalProofs.MeasureWindowMomentsLimits

/-!
# Power laws in a window, and a Weibull with a rate that goes to 0

For Theorems 37 to 39 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`). The power law with the exponent `k` has the density `x ^ (k - 1)` in
the window `(a, b]`, up to a factor.

* `fits_power`, `fits_tail`: it is a law in a window with an end if `a > 0` or `k > 0`. Without an end and with `a > 0` its mean of `X ^ j` is finite if `k + j < 0`.
* `mean_tilt`: in any window, multiplying a density by a function that strictly rises moves the means of the powers up. `power_mean_rises`: so they rise with the exponent.
* `mean_slow`: in a window with an end the Weibull with the cumulative hazard `c x ^ β` has in the limit `c → 0` the means of the power law with `k = β`.
* `mean_slow_top`: in a window without an end its means go to infinity.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowPowerLaws

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## Power laws -/

/-- `∫ x ^ (k - 1) dx` up to an age, up to a number that is added; for `k < 0` also up to infinity. -/
noncomputable def cum (k : ℝ) : WithTop ℝ → ℝ
  | ⊤ => -1 / k
  | (x : ℝ) => if k = 0 then log x else (x ^ k - 1) / k

variable {k : ℝ}

lemma cum_top : cum k ⊤ = -1 / k := rfl
lemma cum_coe (x : ℝ) : cum k x = if k = 0 then log x else (x ^ k - 1) / k := rfl
lemma cum_ne (h : k ≠ 0) (x : ℝ) : cum k x = (x ^ k - 1) / k := by rw [cum_coe, ite_eq_right h]

lemma cum_deriv {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x : ℝ => cum k x) (x ^ (k - 1)) x := by
  by_cases h : k = 0
  · simp only [cum_coe, ite_eq_left h]
    rw [h, zero_sub, rpow_neg_one]; exact hasDerivAt_log hx.ne'
  · simp only [cum_coe, ite_eq_right h]
    refine (((hasDerivAt_rpow_const (p := k) (Or.inl hx.ne')).sub_const 1).div_const k).congr_deriv ?_
    field_simp

/-- The power law has a place in the window: it starts after 0, or the exponent is above 0. -/
lemma cum_cont {a : ℝ} (h : 0 < a ∨ 0 < k) : ContinuousOn (fun x : ℝ => cum k x) (Ici a) := by
  rcases h with h | h
  · exact fun x hx => (cum_deriv (h.trans_le hx)).continuousAt.continuousWithinAt
  · simp only [cum_ne h.ne']
    exact (((continuous_id.rpow_const fun _ => Or.inr h.le).sub continuous_const).div_const k).continuousOn

lemma cum_strict {a : ℝ} (h0 : 0 ≤ a) (h : 0 < a ∨ 0 < k) : StrictMonoOn (fun x : ℝ => cum k x) (Ici a) := by
  refine strictMonoOn_of_deriv_pos (convex_Ici a) (cum_cont h) fun x hx => ?_
  rw [interior_Ici] at hx
  have x0 := h0.trans_lt hx
  rw [(cum_deriv x0).deriv]; exact rpow_pos_of_pos x0 _

lemma cum_lt {a : ℝ} {b : WithTop ℝ} (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (h : 0 < a ∨ 0 < k) (ht : b = ⊤ → k < 0) : cum k a < cum k b := by
  induction b using WithTop.recTopCoe with
  | top =>
    have hk := ht rfl
    have ha := h.resolve_right (not_lt.mpr hk.le)
    rw [cum_top, cum_ne hk.ne, div_lt_div_right_of_neg hk]
    linarith [rpow_pos_of_pos ha k]
  | coe b => exact cum_strict h0 h self_mem_Ici (WithTop.coe_lt_coe.mp hl).le (WithTop.coe_lt_coe.mp hl)

lemma cum_between {a : ℝ} {b : WithTop ℝ} (h0 : 0 ≤ a) (h : 0 < a ∨ 0 < k) (ht : b = ⊤ → k < 0) {u : ℝ} (h1 : a < u) (h2 : (u : WithTop ℝ) < b) :
    cum k a ≤ cum k u ∧ cum k u ≤ cum k b :=
  ⟨(cum_lt h0 (WithTop.coe_lt_coe.mpr h1) h fun q => absurd q WithTop.coe_ne_top).le, (cum_lt (h0.trans h1.le) h2 (Or.inl (h0.trans_lt h1)) ht).le⟩

/-- Everything the formula for the means asks for holds for a power law in a window with an end, if it starts after 0 or the exponent is above 0. -/
theorem fits_power {a b : ℝ} (h0 : 0 ≤ a) (hl : a < b) (h : 0 < a ∨ 0 < k) (j : ℕ) : Fits (cum k) (fun x => x ^ (k - 1)) j a b where
  start := h0
  lt := WithTop.coe_lt_coe.mpr hl
  cont := (cum_cont h).mono fun x hx => hx.1
  deriv := fun x hx _ => cum_deriv (h0.trans_lt hx)
  dens := by
    rw [window_coe]
    have i : IntegrableOn (fun x : ℝ => x ^ (k - 1)) (Ioc a b) := by
      rcases h with h | h
      · exact (ContinuousOn.integrableOn_Icc fun x hx => (continuousAt_rpow_const _ _ (Or.inl (h.trans_le hx.1).ne')).continuousWithinAt).mono_set Ioc_subset_Icc_self
      · exact (intervalIntegrable_iff_integrableOn_Ioc_of_le hl.le).mp (intervalIntegral.intervalIntegrable_rpow' (by linarith))
    refine Integrable.mono' (i.const_mul (b ^ j)) ?_ ?_
    · exact ((continuous_pow j).aestronglyMeasurable).mul i.aestronglyMeasurable
    · refine (ae_restrict_iff' measurableSet_Ioc).mpr (Eventually.of_forall fun x hx => ?_)
      have x0 := h0.trans_lt hx.1
      have := rpow_pos_of_pos x0 (k - 1)
      rw [Real.norm_of_nonneg (by positivity)]
      exact mul_le_mul_of_nonneg_right (pow_le_pow_left₀ x0.le hx.2 j) this.le
  rest := by
    rw [window_coe]
    refine (ContinuousOn.integrableOn_Icc ?_).mono_set Ioc_subset_Icc_self
    exact (continuous_const.mul (continuous_pow (j - 1))).continuousOn.mul (continuousOn_const.sub ((cum_cont h).mono fun x hx => hx.1))
  far := fun q => absurd q WithTop.coe_ne_top

/-- The same without an end, if the window starts after 0 and `k + j < 0`. -/
theorem fits_tail {a : ℝ} (ha : 0 < a) (j : ℕ) (h : k + j < 0) : Fits (cum k) (fun x => x ^ (k - 1)) j a ⊤ := by
  have hj := Nat.cast_nonneg (α := ℝ) j
  have hk : k < 0 := by linarith
  have pow : ∀ i : ℕ, ∀ q : ℝ, ∀ x : ℝ, 0 < x → x ^ i * x ^ q = x ^ (q + i) := fun i q x hx => by rw [rpow_add hx, rpow_natCast, mul_comm]
  have tail : ∀ x : ℝ, cum k ⊤ - cum k x = -(1 / k) * x ^ k := fun x => by rw [cum_top, cum_ne hk.ne]; ring
  refine ⟨ha.le, WithTop.coe_lt_top a, (cum_cont (Or.inl ha)).mono fun x hx => hx.1, fun x hx _ => cum_deriv (ha.trans hx), ?_, ?_, fun _ => ?_⟩
  · rw [window_top]
    refine (integrableOn_Ioi_rpow_of_lt (a := k - 1 + j) (by linarith) ha).congr_fun (fun x hx => ?_) measurableSet_Ioi
    exact (pow j _ x (ha.trans hx)).symm
  · rw [window_top]
    rcases Nat.eq_zero_or_pos j with rfl | hj0
    · simp
    have i : IntegrableOn (fun x : ℝ => j * -(1 / k) * x ^ (k + ((j - 1 : ℕ) : ℝ))) (Ioi a) :=
      (integrableOn_Ioi_rpow_of_lt (by rw [Nat.cast_sub hj0]; push_cast; linarith) ha).const_mul _
    refine i.congr_fun (fun x hx => ?_) measurableSet_Ioi
    simp only
    rw [tail, ← pow _ _ x (ha.trans hx)]; ring
  · have t := (tendsto_rpow_neg_atTop (y := -(k + j)) (by linarith)).const_mul (-(1 / k))
    rw [mul_zero] at t
    refine t.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with x hx
    rw [tail, neg_neg, ← pow j k x hx]; ring

/-! ## A weight that rises moves the mean up -/

/-- If the density of a law in a window is multiplied by a function that rises, the means of the powers rise. -/
theorem mean_tilt {h p : ℝ → ℝ} {a : ℝ} {b : WithTop ℝ} {j : ℕ} (hj : 1 ≤ j) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (hh : ∀ x, 0 < x → 0 < h x)
    (hp : ∀ x, 0 < x → 0 < p x) (hm : ∀ x y, 0 < x → x < y → p x < p y) (i1 : IntegrableOn h (window a b)) (i2 : IntegrableOn (fun x => x ^ j * h x) (window a b))
    (i3 : IntegrableOn (fun x => p x * h x) (window a b)) (i4 : IntegrableOn (fun x => x ^ j * (p x * h x)) (window a b)) :
    meanPower h j a b < meanPower (fun x => p x * h x) j a b := by
  obtain ⟨d, hd, hd'⟩ : ∃ d : ℝ, a < d ∧ (d : WithTop ℝ) < b := by
    obtain ⟨d, h1, h2⟩ := exists_between hl
    lift d to ℝ using (h2.trans_le le_top).ne
    exact ⟨d, WithTop.coe_lt_coe.mp h1, h2⟩
  have hsub : Ioo a d ⊆ window a b := fun x hx => ⟨hx.1, ((WithTop.coe_lt_coe.mpr hx.2).trans hd').le⟩
  have pos : ∀ {f : ℝ → ℝ} {t : ℝ}, IntegrableOn f (window a b) → (∀ x, a < x → 0 ≤ f x) → (∀ x, a < x → x ≠ t → f x ≠ 0) → 0 < ∫ x in window a b, f x := fun {f t} hi h1 h2 => by
    rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' (window_meas a b)).mpr (Eventually.of_forall fun x hx => h1 x hx.1)) hi]
    refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo a d \ {t}) fun x hx => ⟨h2 x hx.1.1 hx.2, hsub hx.1⟩)
    rw [measure_sdiff_null (measure_singleton t), Real.volume_Ioo]
    exact ENNReal.ofReal_pos.mpr (sub_pos.mpr hd)
  have p1 : 0 < ∫ x in window a b, h x := pos (t := a) i1 (fun x hx => (hh x (h0.trans_lt hx)).le) fun x hx _ => (hh x (h0.trans_lt hx)).ne'
  have p3 : 0 < ∫ x in window a b, p x * h x := pos (t := a) i3 (fun x hx => (mul_pos (hp x (h0.trans_lt hx)) (hh x (h0.trans_lt hx))).le)
    fun x hx _ => (mul_pos (hp x (h0.trans_lt hx)) (hh x (h0.trans_lt hx))).ne'
  have p2 : 0 < ∫ x in window a b, x ^ j * h x := pos (t := a) i2 (fun x hx => (mul_pos (pow_pos (h0.trans_lt hx) j) (hh x (h0.trans_lt hx))).le)
    fun x hx _ => (mul_pos (pow_pos (h0.trans_lt hx) j) (hh x (h0.trans_lt hx))).ne'
  set μ := meanPower h j a b with hμ
  have μ0 : 0 < μ := div_pos p2 p1
  have eμ : ∫ x in window a b, x ^ j * h x = μ * ∫ x in window a b, h x := (div_mul_cancel₀ _ p1.ne').symm
  have hj' : (0 : ℝ) < j := by exact_mod_cast hj
  set t := μ ^ (1 / (j : ℝ)) with ht
  have t0 : 0 < t := rpow_pos_of_pos μ0 _
  have tj : t ^ j = μ := by rw [ht, ← rpow_natCast, ← rpow_mul μ0.le, one_div_mul_cancel hj'.ne', rpow_one]
  have sgn : ∀ x, a < x → 0 ≤ (x ^ j - μ) * (p x - p t) * h x ∧ (x ≠ t → (x ^ j - μ) * (p x - p t) * h x ≠ 0) := fun x hx => by
    have x0 := h0.trans_lt hx
    rcases lt_trichotomy x t with l | l | l
    · have q1 : x ^ j - μ < 0 := by rw [← tj]; exact sub_neg.mpr (pow_lt_pow_left₀ l x0.le (by omega))
      have := mul_pos (mul_pos_of_neg_of_neg q1 (sub_neg.mpr (hm x t x0 l))) (hh x x0)
      exact ⟨this.le, fun _ => this.ne'⟩
    · exact ⟨by rw [l]; simp, fun k => absurd l k⟩
    · have q1 : 0 < x ^ j - μ := by rw [← tj]; exact sub_pos.mpr (pow_lt_pow_left₀ l t0.le (by omega))
      have := mul_pos (mul_pos q1 (sub_pos.mpr (hm t x t0 l))) (hh x x0)
      exact ⟨this.le, fun _ => this.ne'⟩
  have e : ∀ x, (x ^ j - μ) * (p x - p t) * h x = x ^ j * (p x * h x) - μ * (p x * h x) - (p t * (x ^ j * h x) - p t * μ * h x) := fun x => by ring
  have ii : IntegrableOn (fun x => (x ^ j - μ) * (p x - p t) * h x) (window a b) := by
    simp only [e]; exact (i4.sub (i3.const_mul μ)).sub ((i2.const_mul (p t)).sub (i1.const_mul (p t * μ)))
  have q := pos (t := t) ii (fun x hx => (sgn x hx).1) fun x hx => (sgn x hx).2
  simp only [e] at q
  have s1 : IntegrableOn (fun x => x ^ j * (p x * h x) - μ * (p x * h x)) (window a b) := i4.sub (i3.const_mul μ)
  have s2 : IntegrableOn (fun x => p t * (x ^ j * h x) - p t * μ * h x) (window a b) := (i2.const_mul (p t)).sub (i1.const_mul (p t * μ))
  rw [integral_sub s1 s2, integral_sub i4 (i3.const_mul μ),
    integral_sub (i2.const_mul (p t)) (i1.const_mul (p t * μ)), integral_const_mul, integral_const_mul, integral_const_mul, eμ] at q
  rw [meanPower, lt_div_iff₀ p3]
  linarith

/-- The mean of a power law in a window rises with its exponent. -/
theorem power_mean_rises {k' : ℝ} {a : ℝ} {b : WithTop ℝ} {j : ℕ} (hj : 1 ≤ j) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (h : 0 < a ∨ 0 < k) (hk : k < k')
    (ht : b = ⊤ → k' + j < 0) : meanPower (fun x => x ^ (k - 1)) j a b < meanPower (fun x => x ^ (k' - 1)) j a b := by
  have hjr := Nat.cast_nonneg (α := ℝ) j
  have F : ∀ q : ℝ, q = k ∨ q = k' → ∀ i ≤ j, Fits (cum q) (fun x => x ^ (q - 1)) i a b := fun q hq i hi => by
    have hqa : 0 < a ∨ 0 < q := h.imp id fun h => by rcases hq with rfl | rfl <;> linarith
    induction b using WithTop.recTopCoe with
    | top =>
      have hir : (i : ℝ) ≤ j := by exact_mod_cast hi
      have := ht rfl
      have hq' : q < 0 := by rcases hq with rfl | rfl <;> linarith
      exact fits_tail (hqa.resolve_right (by linarith)) i (by rcases hq with rfl | rfl <;> linarith)
    | coe b => exact fits_power h0 (WithTop.coe_lt_coe.mp hl) hqa i
  have e : EqOn (fun x : ℝ => x ^ (k' - 1)) (fun x => x ^ (k' - k) * x ^ (k - 1)) (window a b) := fun x hx => by
    simp only; rw [← rpow_add (h0.trans_lt hx.1)]; congr 1; ring
  have e' : EqOn (fun x : ℝ => x ^ j * x ^ (k' - 1)) (fun x => x ^ j * (x ^ (k' - k) * x ^ (k - 1))) (window a b) := fun x hx => by
    simp only; rw [← rpow_add (h0.trans_lt hx.1)]; congr 2; ring
  have i1 : IntegrableOn (fun x : ℝ => x ^ (k - 1)) (window a b) := by simpa using (F k (Or.inl rfl) 0 (Nat.zero_le j)).dens
  have i3 : IntegrableOn (fun x : ℝ => x ^ (k' - 1)) (window a b) := by simpa using (F k' (Or.inr rfl) 0 (Nat.zero_le j)).dens
  have := mean_tilt (p := fun x => x ^ (k' - k)) hj h0 hl (fun x hx => rpow_pos_of_pos hx (k - 1)) (fun x hx => rpow_pos_of_pos hx _)
    (fun x y hx hxy => rpow_lt_rpow hx.le hxy (sub_pos.mpr hk)) i1 (F k (Or.inl rfl) j le_rfl).dens (i3.congr_fun e (window_meas a b))
    ((F k' (Or.inr rfl) j le_rfl).dens.congr_fun e' (window_meas a b))
  refine this.trans_eq ?_
  rw [meanPower, meanPower, setIntegral_congr_fun (window_meas a b) e, setIntegral_congr_fun (window_meas a b) e']

/-! ## Low rates -/

section Low

variable {β : ℝ}

/-- **A low rate**, in a window with an end: the Weibull of the shape `β` tends to the power law with `k = β`. -/
theorem mean_slow (hβ : 0 < β) {a b : ℝ} (h0 : 0 ≤ a) (hl : a < b) {j : ℕ} (hj : 1 ≤ j) :
    Tendsto (fun c => meanPower (rate c β) j a b) (𝓝[>] 0) (𝓝 (meanPower (fun x => x ^ (β - 1)) j a b)) := by
  have hl' : (a : WithTop ℝ) < b := WithTop.coe_lt_coe.mpr hl
  have hlt := cum_lt (k := β) h0 hl' (Or.inr hβ) fun q => absurd q WithTop.coe_ne_top
  rw [(meanPower_eq hj (fits_power h0 hl (Or.inr hβ) j) (fits_power h0 hl (Or.inr hβ) 0) hlt).1]
  refine mean_lim (t := 0) (F := fun c => fail c β) (B := fun u => if u ≤ b then 1 else 0) hj ?_ ?_ (mean_step (h0.trans hl.le) hj).2 fun u hu _ => ?_
  · filter_upwards [self_mem_nhdsWithin] with c hc
    exact ⟨fun i _ => fits hc hβ h0 hl' i, fail_lt hc hβ h0 hl'⟩
  · filter_upwards [self_mem_nhdsWithin] with c hc u _
    exact alive_le_step (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl') hl u
  · simp only [alive_coe]
    rw [alive]
    simp only [WithTop.coe_le_coe]
    split_ifs with h1 h2
    · exact tendsto_const_nhds
    · exact tendsto_const_nhds
    · have quot : ∀ y z : ℝ, Tendsto (fun c : ℝ => c⁻¹ * (exp (-(c * y)) - exp (-(c * z)))) (𝓝[>] 0) (𝓝 (z - y)) := fun y z => by
        have d : HasDerivAt (fun c : ℝ => exp (-(c * y)) - exp (-(c * z))) (z - y) 0 := by
          have e : ∀ y : ℝ, HasDerivAt (fun c : ℝ => exp (-(c * y))) (-y) 0 := fun y => by
            simpa using (((hasDerivAt_id (0 : ℝ)).mul_const y).fun_neg).exp
          exact ((e y).sub (e z)).congr_deriv (by ring)
        have := d.tendsto_slope_zero.mono_left (nhdsWithin_mono (0 : ℝ) (show Ioi (0 : ℝ) ⊆ {0}ᶜ from fun x hx => (show (0 : ℝ) < x from hx).ne'))
        simpa using this
      have p := rpow_lt_rpow h0 hl hβ
      have t := (quot (u ^ β) (b ^ β)).div (quot (a ^ β) (b ^ β)) (by linarith)
      rw [cum_ne hβ.ne', cum_ne hβ.ne', cum_ne hβ.ne', show ((b ^ β - 1) / β - (u ^ β - 1) / β) / ((b ^ β - 1) / β - (a ^ β - 1) / β) = (b ^ β - u ^ β) / (b ^ β - a ^ β) by
        rw [← sub_div, ← sub_div, div_div_div_cancel_right₀ hβ.ne']; congr 1 <;> ring]
      refine t.congr' ?_
      filter_upwards [self_mem_nhdsWithin] with c hc
      have hc : c ≠ 0 := (show (0 : ℝ) < c from hc).ne'
      simp only [Pi.div_apply]
      exact mul_div_mul_left _ _ (inv_ne_zero hc)

/-- **A low rate** without an end: the means have no limit. -/
theorem mean_slow_top (hβ : 0 < β) {a : ℝ} (h0 : 0 ≤ a) {j : ℕ} (hj : 1 ≤ j) (K : ℝ) : ∀ᶠ c in 𝓝[>] (0 : ℝ), K < meanPower (rate c β) j a ⊤ := by
  set L := 2 * |K| + 2
  have L1 : 1 ≤ L := by have := abs_nonneg K; simp only [L]; linarith
  have t : Tendsto (fun c : ℝ => exp (-(c * L ^ β))) (𝓝[>] 0) (𝓝 1) := by
    have : ContinuousAt (fun c : ℝ => exp (-(c * L ^ β))) 0 := by fun_prop
    have := this.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
    simpa using this
  filter_upwards [self_mem_nhdsWithin, t.eventually (lt_mem_nhds (show (1 / 2 : ℝ) < 1 by norm_num))] with c hc h2
  have hc : 0 < c := hc
  have hl := WithTop.coe_lt_top a
  obtain ⟨e, i⟩ := meanPower_eq hj (fits hc hβ h0 hl j) (fits hc hβ h0 hl 0) (fail_lt hc hβ h0 hl)
  obtain ⟨e', i'⟩ := mean_step (show 0 ≤ L by linarith) hj
  have low : (1 / 2 : ℝ) * L ^ j ≤ meanPower (rate c β) j a ⊤ := by
    rw [e, ← e', ← integral_const_mul]
    refine setIntegral_mono_on (i'.const_mul _) i measurableSet_Ioi fun u hu => ?_
    have hu : 0 < u := hu
    have m := alive_mem (F := fail c β) (b := ⊤) (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl) u
    rw [mul_left_comm]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    split_ifs with q
    · rw [mul_one, alive_top]
      split_ifs
      · norm_num
      · refine h2.le.trans (exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left ?_ hc.le)))
        have := rpow_nonneg h0 β
        linarith [rpow_le_rpow hu.le q hβ.le]
    · rw [mul_zero]; exact m.1
  have : L ≤ L ^ j := le_self_pow₀ L1 (by omega)
  have := le_abs_self K
  simp only [L] at *; linarith

end Low

end Surpyval.MeasureWindowPowerLaws

#print axioms Surpyval.MeasureWindowPowerLaws.mean_tilt
#print axioms Surpyval.MeasureWindowPowerLaws.power_mean_rises
#print axioms Surpyval.MeasureWindowPowerLaws.mean_slow
#print axioms Surpyval.MeasureWindowPowerLaws.mean_slow_top
