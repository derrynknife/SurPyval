import SurpyvalProofs.MeasureWindowMomentsExist
import SurpyvalProofs.MeasureWindowMomentsEnds

/-!
# Fitting a Weibull by its moments to ages seen through windows: the exponent `-2 / e`

The one case of Theorem 38 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`) that the limits alone do not decide: some window is `(0, ∞)`, and the
power law with the mean of the ages has the exponent `k = -2 / e`.

* `margin`: in a window `(a, b]` with `0 < a < b < ∞`, and for a `C` that is large enough, the Weibulls with the cumulative hazard `(1 + C - k / β) x ^ β` have for small `β` a mean
  below that of the power law with the exponent `k < 0` by at least a multiple of `β`.
* `whole_edge`, `whole_edge_square`: at `k = -2 / e` their mean in the window `(0, ∞)` is in the end below any multiple of `β`, along `β = 1 / (n + 1)`, while their mean square goes
  to infinity.
* `solves_edge`: so some Weibull solves both equations, if not every unit failed at the last age or at the end of its window.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsEdge

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowPowerLaws MeasureWindowMoments MeasureWindowMomentsSteep MeasureWindowMomentsFlat
  MeasureWindowMomentsExist
open MeasureWindowSquares (gone gone_pos gone_le le_gone gone_nonneg)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## By how much a mean falls -/

section Margin

variable {a b k C : ℝ}

/-- The density of a Weibull over that of a power law, with the log of the age for the age. -/
noncomputable def tiltLog (k C β L : ℝ) : ℝ := (β - k) * L - (1 + C - k / β) * (exp (β * L) - 1)

lemma tilt_falls {β Λ x y : ℝ} (hk : k < 0) (hβ : 0 < β) (hΛ : 0 ≤ Λ) (hC : C = 2 - k * Λ) (hs : β * Λ * (1 + C) ≤ 1) (hx : -Λ ≤ x) (hxy : x ≤ y) :
    tiltLog k C β y ≤ tiltLog k C β x - β * (y - x) := by
  have kΛ : 0 ≤ -k * Λ := mul_nonneg (by linarith) hΛ
  have c0 : 0 < 1 + C := by rw [hC]; linarith
  have e1 : 1 - β * Λ ≤ exp (β * x) := by
    have := add_one_le_exp (β * x)
    nlinarith
  have e2 : exp (β * x) * (β * (y - x)) ≤ exp (β * y) - exp (β * x) := by
    have := add_one_le_exp (β * (y - x))
    have q : exp (β * y) = exp (β * x) * exp (β * (y - x)) := by rw [← exp_add]; congr 1; ring
    rw [q]; nlinarith [exp_pos (β * x)]
  have c1 : 0 < 1 + C - k / β := by have := div_neg_of_neg_of_pos hk hβ; linarith
  have cβ : (1 + C - k / β) * β = (1 + C) * β - k := by field_simp
  have d0 : 0 ≤ y - x := sub_nonneg.mpr hxy
  have s1 : (1 + C - k / β) * ((1 - β * Λ) * (β * (y - x))) ≤ (1 + C - k / β) * (exp (β * y) - exp (β * x)) :=
    mul_le_mul_of_nonneg_left ((mul_le_mul_of_nonneg_right e1 (by positivity)).trans e2) c1.le
  have s2 : (1 + C - k / β) * ((1 - β * Λ) * (β * (y - x))) = ((1 + C) * β - k) * (1 - β * Λ) * (y - x) := by rw [← cβ]; ring
  have s3 : 2 * β - k ≤ ((1 + C) * β - k) * (1 - β * Λ) := by
    have : ((1 + C) * β - k) * (1 - β * Λ) - (2 * β - k) = β * (1 + C + k * Λ - 2 - β * Λ * (1 + C)) := by ring
    have h : 0 ≤ β * (1 + C + k * Λ - 2 - β * Λ * (1 + C)) := mul_nonneg hβ.le (by rw [hC] at hs ⊢; linarith)
    linarith
  have s4 := mul_le_mul_of_nonneg_right s3 d0
  unfold tiltLog
  nlinarith

lemma tilt_lim (L : ℝ) : Tendsto (fun β => exp (tiltLog k C β L)) (𝓝[>] 0) (𝓝 1) := by
  have c : ContinuousAt (fun β : ℝ => (β - k) * L - (β * (1 + C) - k) * cum β (exp L)) 0 :=
    ((continuousAt_id.sub continuousAt_const).mul continuousAt_const).sub (((continuousAt_id.mul continuousAt_const).sub continuousAt_const).mul (cum_moves (exp_pos L)))
  have v : (0 - k) * L - (0 * (1 + C) - k) * cum 0 (exp L) = 0 := by rw [cum_coe, ite_eq_left rfl, log_exp]; ring
  have t := c.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
  simp only [v] at t
  have := (continuous_exp.tendsto 0).comp t
  rw [exp_zero] at this
  refine this.congr' ?_
  filter_upwards [self_mem_nhdsWithin] with β hβ
  have hβ : 0 < β := hβ
  simp only [Function.comp, tiltLog]
  rw [cum_ne hβ.ne', ← exp_mul, mul_comm L β]
  congr 1; field_simp

/-- In a window `(a, b]` with `0 < a` the mean of the Weibulls with the rate `1 + C - k / β`, for a large enough `C`, is below that of the power law with the exponent `k` by at
least a multiple of `β`, for small `β`. -/
lemma margin (ha : 0 < a) (hb : a < b) (hk : k < 0) {Λ : ℝ} (hΛ : 0 ≤ Λ) (hΛ' : -Λ ≤ log a) (hC : C = 2 - k * Λ) :
    ∃ δ, 0 < δ ∧ ∀ᶠ β in 𝓝[>] (0 : ℝ), meanPower (rate (1 + C - k / β) β) 1 a b ≤ powerMean k 1 a b - δ * β := by
  have hl : (a : WithTop ℝ) < b := WithTop.coe_lt_coe.mpr hb
  set h : ℝ → ℝ := fun x => x ^ (k - 1) with hh
  have hpos : ∀ x, a < x → 0 < h x := fun x hx => rpow_pos_of_pos (ha.trans hx) _
  have i0 : IntegrableOn h (Ioc a b) := by have := (fits_power ha.le hb (Or.inl ha) 0 (k := k)).dens; rw [window_coe] at this; simpa using this
  have hcont : ContinuousOn h (Icc a b) := fun x hx => (continuousAt_rpow_const _ _ (Or.inl (ha.trans_le hx.1).ne')).continuousWithinAt
  have pos : ∀ {f : ℝ → ℝ} {l r : ℝ}, l < r → IntegrableOn f (Ioc l r) → (∀ x ∈ Ioo l r, 0 < f x) → (∀ x ∈ Ioc l r, 0 ≤ f x) → 0 < ∫ x in Ioc l r, f x := fun {f l r} hlr hi h1 h2 => by
    rw [setIntegral_pos_iff_support_of_nonneg_ae ((ae_restrict_iff' measurableSet_Ioc).mpr (Eventually.of_forall h2)) hi]
    refine lt_of_lt_of_le ?_ (measure_mono (s := Ioo l r) fun x hx => ⟨(h1 x hx).ne', hx.1, hx.2.le⟩)
    rw [Real.volume_Ioo]; exact ENNReal.ofReal_pos.mpr (sub_pos.mpr hlr)
  have cts : ∀ {f : ℝ → ℝ}, ContinuousOn f (Icc a b) → IntegrableOn f (Ioc a b) := fun hf => hf.integrableOn_Icc.mono_set Ioc_subset_Icc_self
  have H0 : 0 < ∫ x in Ioc a b, h x := pos hb i0 (fun x hx => hpos x hx.1) fun x hx => (hpos x hx.1).le
  set μ := powerMean k 1 a b with hμ
  have eμ : ∫ x in Ioc a b, x * h x = μ * ∫ x in Ioc a b, h x := by
    rw [hμ, powerMean_of (Or.inl ha), meanPower, window_coe, div_mul_cancel₀ _ H0.ne']; simp only [pow_one, hh]
  have i1 : IntegrableOn (fun x => x * h x) (Ioc a b) := cts (continuousOn_id.mul hcont)
  have μa : a < μ := by
    have := pos (f := fun x => (x - a) * h x) hb (cts ((continuousOn_id.sub continuousOn_const).mul hcont)) (fun x hx => mul_pos (sub_pos.mpr hx.1) (hpos x hx.1))
      fun x hx => mul_nonneg (sub_nonneg.mpr hx.1.le) (hpos x hx.1).le
    simp only [sub_mul] at this
    rw [integral_sub i1 (i0.const_mul a), integral_const_mul, eμ, ← sub_mul] at this
    exact sub_pos.mp (pos_of_mul_pos_left this H0.le)
  have μb : μ < b := by
    have := pos (f := fun x => (b - x) * h x) hb (cts ((continuousOn_const.sub continuousOn_id).mul hcont)) (fun x hx => mul_pos (sub_pos.mpr hx.2) (hpos x hx.1))
      fun x hx => mul_nonneg (sub_nonneg.mpr hx.2) (hpos x hx.1).le
    simp only [sub_mul] at this
    rw [integral_sub (i0.const_mul b) i1, integral_const_mul, eμ, ← sub_mul] at this
    exact sub_pos.mp (pos_of_mul_pos_left this H0.le)
  have μ0 := ha.trans μa
  obtain ⟨x₁, hx1, hx2⟩ := exists_between μb
  have H1 : 0 < ∫ x in Ioc x₁ b, h x := pos hx2 (i0.mono_set (Ioc_subset_Ioc_left (μa.trans hx1).le)) (fun x hx => hpos x ((μa.trans hx1).trans hx.1))
    fun x hx => (hpos x ((μa.trans hx1).trans hx.1)).le
  set l := log x₁ - log μ with hldef
  have l0 : 0 < l := sub_pos.mpr (log_lt_log μ0 hx1)
  have gap0 := sub_pos.mpr hx1
  set δ := 1 / 2 * (x₁ - μ) * (l / 2) * (∫ x in Ioc x₁ b, h x) / ∫ x in Ioc a b, h x with hδ
  refine ⟨δ, by positivity, ?_⟩
  have ratio : ∀ᶠ β in 𝓝[>] (0 : ℝ), 1 / 2 < exp (tiltLog k C β (log μ)) / exp (tiltLog k C β (log a)) := by
    have := (tilt_lim (k := k) (C := C) (log μ)).div (tilt_lim (k := k) (C := C) (log a)) one_ne_zero
    rw [div_one] at this
    exact this.eventually (lt_mem_nhds (by norm_num))
  have small : ∀ᶠ β in 𝓝[>] (0 : ℝ), β * Λ * (1 + C) ≤ 1 ∧ β * l ≤ 1 := by
    have c1 : ContinuousAt (fun β : ℝ => β * Λ * (1 + C)) 0 := by fun_prop
    have c2 : ContinuousAt (fun β : ℝ => β * l) 0 := by fun_prop
    exact (((c1.tendsto.mono_left nhdsWithin_le_nhds).eventually (gt_mem_nhds (by simp))).and ((c2.tendsto.mono_left nhdsWithin_le_nhds).eventually (gt_mem_nhds (by simp)))).mono
      fun β hβ => ⟨hβ.1.le, hβ.2.le⟩
  filter_upwards [ratio, small, self_mem_nhdsWithin] with β hr hs hβ
  have hβ : 0 < β := hβ
  set p : ℝ → ℝ := fun x => exp (tiltLog k C β (log x)) with hp
  have p0 : ∀ x, 0 < p x := fun x => exp_pos _
  have pcont : ContinuousOn p (Icc a b) := fun x hx => by
    have : x ≠ 0 := (ha.trans_le hx.1).ne'
    have : ContinuousAt p x := by simp only [hp, tiltLog]; fun_prop (disch := assumption)
    exact this.continuousWithinAt
  have fallp : ∀ x y, a ≤ x → x ≤ y → p y ≤ p x * exp (-(β * (log y - log x))) := fun x y hx hxy => by
    have x0 := ha.trans_le hx
    rw [hp, ← exp_add]
    refine exp_le_exp.mpr ?_
    have := tilt_falls hk hβ hΛ hC hs.1 (hΛ'.trans (log_le_log ha hx)) (log_le_log x0 hxy)
    linarith
  have fallp' : ∀ x y, a ≤ x → x ≤ y → p y ≤ p x := fun x y hx hxy => (fallp x y hx hxy).trans
    (mul_le_of_le_one_right (p0 x).le (exp_le_one_iff.mpr (neg_nonpos.mpr (mul_nonneg hβ.le (sub_nonneg.mpr (log_le_log (ha.trans_le hx) hxy))))))
  set c := 1 + C - k / β with hc
  have c0 : 0 < c := by
    have := div_neg_of_neg_of_pos hk hβ
    have := mul_nonneg (neg_nonneg.mpr hk.le) hΛ
    rw [hc, hC]; linarith
  have dens : ∀ x, a < x → rate c β x = c * β * exp (-c) * (p x * h x) := fun x hx => by
    have x0 := ha.trans hx
    simp only [rate, hp, hh, tiltLog, ← hc]
    rw [rpow_def_of_pos x0, rpow_def_of_pos x0, rpow_def_of_pos x0, ← exp_add, mul_assoc, ← exp_add, mul_assoc (c * β), ← exp_add]
    congr 2; ring_nf
  have K0 : 0 < c * β * exp (-c) := by positivity
  have ip : IntegrableOn (fun x => p x * h x) (Ioc a b) := cts (pcont.mul hcont)
  have ixp : IntegrableOn (fun x => x * (p x * h x)) (Ioc a b) := cts (continuousOn_id.mul (pcont.mul hcont))
  have P0 : 0 < ∫ x in Ioc a b, p x * h x := pos hb ip (fun x hx => mul_pos (p0 x) (hpos x hx.1)) fun x hx => (mul_pos (p0 x) (hpos x hx.1)).le
  set E := meanPower (rate c β) 1 a b with hE
  have eE : ∫ x in Ioc a b, x * (p x * h x) = E * ∫ x in Ioc a b, p x * h x := by
    have e1 : ∫ x in Ioc a b, rate c β x = c * β * exp (-c) * ∫ x in Ioc a b, p x * h x := by
      rw [← integral_const_mul]; exact setIntegral_congr_fun measurableSet_Ioc fun x hx => dens x hx.1
    have e2 : ∫ x in Ioc a b, x ^ 1 * rate c β x = c * β * exp (-c) * ∫ x in Ioc a b, x * (p x * h x) := by
      rw [← integral_const_mul]; exact setIntegral_congr_fun measurableSet_Ioc fun x hx => by
        have := dens x hx.1
        rw [this]; ring
    rw [hE, meanPower, window_coe, e1, e2, mul_div_mul_left _ _ K0.ne', div_mul_cancel₀ _ P0.ne']
  set g : ℝ → ℝ := fun x => (x - μ) * (p μ - p x) * h x with hg
  have gi : IntegrableOn g (Ioc a b) := cts (((continuousOn_id.sub continuousOn_const).mul (continuousOn_const.sub pcont)).mul hcont)
  have g0 : ∀ x, a < x → 0 ≤ g x := fun x hx => by
    refine mul_nonneg ?_ (hpos x hx).le
    rcases le_total x μ with q | q
    · exact mul_nonneg_of_nonpos_of_nonpos (by linarith) (by linarith [fallp' x μ hx.le q])
    · exact mul_nonneg (by linarith) (by linarith [fallp' μ x μa.le q])
  have gtot : ∫ x in Ioc a b, g x = (μ - E) * ∫ x in Ioc a b, p x * h x := by
    have e : ∀ x, g x = p μ * (x * h x) - p μ * μ * h x - (x * (p x * h x) - μ * (p x * h x)) := fun x => by simp only [hg]; ring
    have s1 : IntegrableOn (fun x => p μ * (x * h x) - p μ * μ * h x) (Ioc a b) := (i1.const_mul _).sub (i0.const_mul _)
    have s2 : IntegrableOn (fun x => x * (p x * h x) - μ * (p x * h x)) (Ioc a b) := ixp.sub (ip.const_mul _)
    simp only [e]
    rw [integral_sub s1 s2, integral_sub (i1.const_mul _) (i0.const_mul _), integral_sub ixp (ip.const_mul _), integral_const_mul, integral_const_mul, integral_const_mul, eμ, eE]
    ring
  have glow : p μ * (x₁ - μ) * (β * l / 2) * (∫ x in Ioc x₁ b, h x) ≤ ∫ x in Ioc a b, g x := by
    have sub : Ioc x₁ b ⊆ Ioc a b := Ioc_subset_Ioc_left (μa.trans hx1).le
    refine le_trans ?_ (setIntegral_mono_set gi ((ae_restrict_iff' measurableSet_Ioc).mpr (Eventually.of_forall fun x hx => g0 x hx.1)) (Eventually.of_forall sub))
    rw [← integral_const_mul]
    refine setIntegral_mono_on ((i0.mono_set sub).const_mul _) (gi.mono_set sub) measurableSet_Ioc fun x hx => ?_
    have hxa := (μa.trans hx1).trans hx.1
    refine mul_le_mul_of_nonneg_right ?_ (hpos x hxa).le
    have q1 := fallp μ x μa.le (hx1.trans hx.1).le
    have q2 : exp (-(β * (log x - log μ))) ≤ exp (-(β * l)) := exp_le_exp.mpr (neg_le_neg (mul_le_mul_of_nonneg_left (by rw [hldef]; linarith [log_le_log (μ0.trans hx1) hx.1.le]) hβ.le))
    have bl : 0 < β * l := mul_pos hβ l0
    have q3 : β * l / 2 ≤ 1 - exp (-(β * l)) := by
      refine le_trans ?_ (le_gone bl.le)
      exact div_le_div_of_nonneg_left bl.le (by linarith) (by linarith [hs.2])
    have q4 : p μ * (β * l / 2) ≤ p μ - p x := by
      have := mul_le_mul_of_nonneg_left q2 (p0 μ).le
      have := mul_le_mul_of_nonneg_left q3 (p0 μ).le
      linarith
    calc p μ * (x₁ - μ) * (β * l / 2) = (x₁ - μ) * (p μ * (β * l / 2)) := by ring
      _ ≤ _ := mul_le_mul (by linarith [hx.1]) q4 (by have := p0 μ; positivity) (by linarith [hx.1, hx1])
  have Pup : ∫ x in Ioc a b, p x * h x ≤ p a * ∫ x in Ioc a b, h x := by
    rw [← integral_const_mul]
    exact setIntegral_mono_on ip (i0.const_mul _) measurableSet_Ioc fun x hx => mul_le_mul_of_nonneg_right (fallp' a x le_rfl hx.1.le) (hpos x hx.1).le
  have Eμ : 0 ≤ μ - E := by
    have : 0 ≤ ∫ x in Ioc a b, g x := setIntegral_nonneg measurableSet_Ioc fun x hx => g0 x hx.1
    rw [gtot] at this
    exact nonneg_of_mul_nonneg_left this P0
  have fin : p μ * (x₁ - μ) * (β * l / 2) * (∫ x in Ioc x₁ b, h x) ≤ (μ - E) * (p a * ∫ x in Ioc a b, h x) := by
    rw [gtot] at glow; exact glow.trans (mul_le_mul_of_nonneg_left Pup Eμ)
  have hr : 1 / 2 * p a ≤ p μ := ((lt_div_iff₀ (p0 a)).mp hr).le
  have : δ * β ≤ μ - E := by
    rw [hδ, div_mul_eq_mul_div, div_le_iff₀ H0]
    have k1 : 1 / 2 * p a * ((x₁ - μ) * (β * l / 2) * ∫ x in Ioc x₁ b, h x) ≤ p μ * ((x₁ - μ) * (β * l / 2) * ∫ x in Ioc x₁ b, h x) := mul_le_mul_of_nonneg_right hr (by positivity)
    refine le_of_mul_le_mul_left ?_ (p0 a)
    calc _ = 1 / 2 * p a * ((x₁ - μ) * (β * l / 2) * ∫ x in Ioc x₁ b, h x) := by ring
      _ ≤ p μ * ((x₁ - μ) * (β * l / 2) * ∫ x in Ioc x₁ b, h x) := k1
      _ = p μ * (x₁ - μ) * (β * l / 2) * ∫ x in Ioc x₁ b, h x := by ring
      _ ≤ _ := fin
      _ = _ := by ring
  linarith

end Margin

/-! ## Windows that start at 0 -/

section Start

variable {C : ℝ}

lemma edge_rate (hC : 0 ≤ C) (n : ℕ) : 2 * ((n : ℝ) + 1) / exp 1 ≤ 1 + C - -(2 / exp 1) * (n + 1) ∧ 0 < 2 * ((n : ℝ) + 1) / exp 1 := by
  constructor
  · have : 2 * ((n : ℝ) + 1) / exp 1 = 2 / exp 1 * (n + 1) := by ring
    rw [this]; linarith
  · positivity

lemma quad_half : Tendsto (fun n : ℕ => exp 1 * ((((n + 1 : ℕ) : ℝ)) ^ 2 * (1 / 2) ^ (n + 1))) atTop (𝓝 0) := by
  have t := (tendsto_pow_const_mul_const_pow_of_abs_lt_one 2 (show |(1 / 2 : ℝ)| < 1 by rw [abs_of_pos] <;> norm_num)).const_mul (exp 1)
  rw [mul_zero] at t
  exact t.comp (tendsto_add_atTop_nat 1)

/-- At the edge the mean in the window `(0, ∞)` goes to 0 faster than the shape. -/
lemma whole_edge (hC : 0 ≤ C) {ε : ℝ} (hε : 0 < ε) :
    ∀ᶠ n : ℕ in atTop, meanPower (rate (1 + C - -(2 / exp 1) * (n + 1)) (1 / (n + 1))) 1 0 ⊤ ≤ ε * (1 / (n + 1)) := by
  filter_upwards [quad_half.eventually (gt_mem_nhds hε)] with n hn
  obtain ⟨q1, q2⟩ := edge_rate hC n
  set c := 1 + C - -(2 / exp 1) * ((n : ℝ) + 1)
  have c0 := q2.trans_le q1
  have n0 : (0 : ℝ) < n + 1 := by positivity
  rw [whole_mean c0, one_mul]
  have f := factorial_le (N := n + 1) (by omega)
  have g := pow_le_pow_left₀ q2.le q1 (n + 1)
  rw [div_le_iff₀ (pow_pos c0 _)]
  have e : (((n + 1 : ℕ) : ℝ) / exp 1) ^ (n + 1) = (1 / 2) ^ (n + 1) * (2 * ((n : ℝ) + 1) / exp 1) ^ (n + 1) := by rw [← mul_pow]; congr 1; push_cast; ring
  rw [e] at f
  have h : exp 1 * ((n + 1 : ℕ) : ℝ) * (1 / 2) ^ (n + 1) ≤ ε * (1 / (n + 1)) := by
    rw [mul_one_div, le_div_iff₀ n0]
    refine le_trans (le_of_eq ?_) hn.le
    push_cast; ring
  calc _ ≤ _ := f
    _ = exp 1 * ((n + 1 : ℕ) : ℝ) * (1 / 2) ^ (n + 1) * (2 * ((n : ℝ) + 1) / exp 1) ^ (n + 1) := by ring
    _ ≤ _ := mul_le_mul h g (by positivity) (by positivity)

/-- At the edge the mean square in the window `(0, ∞)` grows without limit. -/
lemma whole_edge_square (hC : 0 ≤ C) :
    Tendsto (fun n : ℕ => meanPower (rate (1 + C - -(2 / exp 1) * (n + 1)) (1 / (n + 1))) 2 0 ⊤) atTop atTop := by
  have t : Tendsto (fun n : ℕ => exp (-((1 + C) * exp 1)) * √((n : ℝ) + 1)) atTop atTop :=
    (tendsto_sqrt_atTop.comp (tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds)).const_mul_atTop (exp_pos _)
  refine tendsto_atTop_mono (fun n => ?_) t
  obtain ⟨q1, q2⟩ := edge_rate hC n
  have n0 : (0 : ℝ) < n + 1 := by positivity
  have e0 := exp_pos 1
  set c := 1 + C - -(2 / exp 1) * ((n : ℝ) + 1) with hc
  have c0 := q2.trans_le q1
  rw [whole_mean c0, le_div_iff₀ (pow_pos c0 _)]
  have s := Stirling.le_factorial_stirling (2 * (n + 1))
  have up : c ^ (2 * (n + 1)) ≤ (2 * ((n : ℝ) + 1) / exp 1) ^ (2 * (n + 1)) * exp ((1 + C) * exp 1) := by
    have e : c = 2 * ((n : ℝ) + 1) / exp 1 * (1 + (1 + C) * exp 1 / (2 * (n + 1))) := by rw [hc]; field_simp; ring
    have p : 0 ≤ (1 + C) * exp 1 / (2 * ((n : ℝ) + 1)) := by positivity
    rw [e, mul_pow]
    refine mul_le_mul_of_nonneg_left ?_ (by positivity)
    have q : 1 + (1 + C) * exp 1 / (2 * ((n : ℝ) + 1)) ≤ exp ((1 + C) * exp 1 / (2 * ((n : ℝ) + 1))) := by rw [add_comm]; exact add_one_le_exp _
    refine (pow_le_pow_left₀ (by linarith) q _).trans (le_of_eq ?_)
    rw [← exp_natCast_mul]; congr 1; push_cast; field_simp
  have root : √((n : ℝ) + 1) ≤ √(2 * π * ((2 * (n + 1) : ℕ) : ℝ)) := by
    refine sqrt_le_sqrt ?_
    push_cast; nlinarith [pi_gt_three]
  calc exp (-((1 + C) * exp 1)) * √((n : ℝ) + 1) * c ^ (2 * (n + 1))
      ≤ exp (-((1 + C) * exp 1)) * √((n : ℝ) + 1) * ((2 * ((n : ℝ) + 1) / exp 1) ^ (2 * (n + 1)) * exp ((1 + C) * exp 1)) := mul_le_mul_of_nonneg_left up (by positivity)
    _ = (exp (-((1 + C) * exp 1)) * exp ((1 + C) * exp 1)) * (√((n : ℝ) + 1) * (2 * ((n : ℝ) + 1) / exp 1) ^ (2 * (n + 1))) := by ring
    _ = √((n : ℝ) + 1) * (2 * ((n : ℝ) + 1) / exp 1) ^ (2 * (n + 1)) := by rw [← exp_add, neg_add_cancel, exp_zero, one_mul]
    _ ≤ √(2 * π * ((2 * (n + 1) : ℕ) : ℝ)) * (((2 * (n + 1) : ℕ) : ℝ) / exp 1) ^ (2 * (n + 1)) := by
        refine mul_le_mul root (le_of_eq ?_) (by positivity) (by positivity)
        push_cast; rfl
    _ ≤ _ := s

/-- An end at most doubles the mean, if the window has at least half of the chance. -/
lemma cut_mean {c β b : ℝ} (hc : 0 < c) (hβ : 0 < β) (hb : 0 < b) (h : 1 ≤ c * b ^ β) : meanPower (rate c β) 1 0 b ≤ 2 * meanPower (rate c β) 1 0 ⊤ := by
  have t := (fits hc hβ le_rfl (WithTop.coe_lt_top 0) 0).parts
  have s := (fits hc hβ le_rfl (WithTop.coe_lt_coe.mpr hb) 0).parts
  simp only [pow_zero, one_mul, Nat.cast_zero, zero_mul, integral_zero, add_zero] at t s
  have i := (fits hc hβ le_rfl (WithTop.coe_lt_top 0) 1).dens
  have p : ∀ x ∈ window 0 ⊤, 0 ≤ x ^ 1 * rate c β x := fun x hx => mul_nonneg (by rw [pow_one]; exact hx.1.le) (rate_pos hc hβ hx.1).le
  have le : ∫ x in window 0 (b : WithTop ℝ), x ^ 1 * rate c β x ≤ ∫ x in window 0 ⊤, x ^ 1 * rate c β x :=
    setIntegral_mono_set i ((ae_restrict_iff' (window_meas _ _)).mpr (Eventually.of_forall p)) (Eventually.of_forall fun x hx => ⟨hx.1, le_top⟩)
  have nn : 0 ≤ ∫ x in window 0 ⊤, x ^ 1 * rate c β x := setIntegral_nonneg (window_meas _ _) p
  have half : 1 / 2 ≤ ∫ x in window 0 (b : WithTop ℝ), rate c β x := by
    rw [s, fail_coe, fail_coe, zero_rpow hβ.ne', mul_zero, neg_zero, exp_zero]
    have : exp (-(c * b ^ β)) ≤ 1 / 2 := by
      refine (exp_le_exp.mpr (neg_le_neg h)).trans ?_
      rw [exp_neg, one_div]
      exact inv_anti₀ (by norm_num) (by linarith [add_one_le_exp (1 : ℝ)])
    linarith
  have one : ∫ x in window 0 ⊤, rate c β x = 1 := by
    rw [t, fail_top, fail_coe, zero_rpow hβ.ne', mul_zero, neg_zero, exp_zero]; norm_num
  rw [meanPower, meanPower, one, div_one, div_le_iff₀ (by linarith)]
  nlinarith

end Start

/-! ## The edge -/

variable {ι : Type*} [Fintype ι] [Nonempty ι] (D : AgesInWindows ι) {k : ℝ}

/-- **Theorem 38, part 1, at the edge**: the exponent of the power law is `-2 / e` and some window is `(0, ∞)`. -/
theorem solves_edge (hg : ¬D.Gathered) (h : D.IsPower (-(2 / exp 1))) (h0 : ∃ i, D.a i = 0 ∧ D.b i = ⊤) : ∃ α β, 0 < α ∧ 0 < β ∧ D.Solves α β := by
  classical
  have e0 := exp_pos 1
  have e2 : 2 < exp 1 := by linarith [add_one_lt_exp (x := (1 : ℝ)) one_ne_zero]
  set k := -(2 / exp 1) with hk
  have k0 : k < 0 := by rw [hk]; have : 0 < 2 / exp 1 := by positivity
                        linarith
  have k1 : -1 < k := by rw [hk]; have := (div_lt_one e0).mpr e2; linarith
  obtain ⟨t, ta, tb⟩ := h0
  have fin : ∀ i, 0 < D.a i → D.b i ≠ ⊤ := fun i ha q => by
    have := ((h.1 i) q).1 ha; push_cast at this; linarith
  obtain ⟨j, hj⟩ : ∃ i, 0 < D.a i := by
    by_contra q
    have := h.2
    rw [powered_zero D q k0.le] at this
    exact (total_pos D).ne this
  set Λ := ∑ i, |log (D.a i)| with hΛ
  have Λ0 : 0 ≤ Λ := Finset.sum_nonneg fun i _ => abs_nonneg _
  have Λi : ∀ i, -Λ ≤ log (D.a i) := fun i =>
    (neg_le_neg (Finset.single_le_sum (f := fun i => |log (D.a i)|) (fun i _ => abs_nonneg _) (Finset.mem_univ i))).trans (neg_abs_le _)
  set C := 2 - k * Λ with hC
  have C0 : 0 ≤ C := by have := mul_nonneg (neg_nonneg.mpr k0.le) Λ0; rw [hC]; linarith
  have rew : ∀ n : ℕ, 1 + C - k / (1 / ((n : ℝ) + 1)) = 1 + C - k * (n + 1) := fun n => by rw [div_div_eq_mul_div, div_one]
  have marg : ∀ i, 0 < D.a i → ∃ δ, 0 < δ ∧ ∀ᶠ n : ℕ in atTop, meanPower (rate (1 + C - k * (n + 1)) (1 / (n + 1))) 1 (D.a i) (D.b i) ≤ powerMean k 1 (D.a i) (D.b i) - δ * (1 / (n + 1)) := fun i ha => by
    have hl := D.lt i
    obtain ⟨b, hb⟩ := WithTop.ne_top_iff_exists.mp (fin i ha)
    rw [← hb] at hl ⊢
    obtain ⟨δ, hδ, ev⟩ := margin ha (WithTop.coe_lt_coe.mp hl) k0 Λ0 (Λi i) hC
    refine ⟨δ, hδ, (one_over.eventually ev).mono fun n hn => ?_⟩
    rw [rew] at hn; exact hn
  obtain ⟨δ, hδ, evj⟩ := marg j hj
  have S0 : 0 < ∑ i, D.n i := Finset.sum_pos (fun i _ => D.weight i) Finset.univ_nonempty
  set ε := D.n j * δ / (2 * ∑ i, D.n i) with hε
  have ε0 : 0 < ε := by have := D.weight j; positivity
  have others : ∀ i, ∀ᶠ n : ℕ in atTop, meanPower (rate (1 + C - k * (n + 1)) (1 / (n + 1))) 1 (D.a i) (D.b i) ≤ powerMean k 1 (D.a i) (D.b i) + ε * (1 / (n + 1)) := fun i => by
    rcases (D.start i).eq_or_lt with ha | ha
    · rw [← ha, powerMean_zero k0.le]
      have hl := D.lt i
      rw [← ha] at hl
      generalize D.b i = b at hl
      induction b using WithTop.recTopCoe with
      | top => filter_upwards [whole_edge C0 ε0] with n hn; rw [zero_add]; exact hn
      | coe b =>
        have hl : 0 < b := WithTop.coe_lt_coe.mp hl
        have big : ∀ᶠ n : ℕ in atTop, 1 ≤ (1 + C - k * ((n : ℝ) + 1)) * b ^ (1 / ((n : ℝ) + 1)) := by
          have t1 : Tendsto (fun n : ℕ => b ^ (1 / ((n : ℝ) + 1))) atTop (𝓝 1) := by
            have := ((continuousAt_const_rpow hl.ne' (b := 0)).tendsto.mono_left nhdsWithin_le_nhds).comp one_over
            rwa [rpow_zero] at this
          have t2 : Tendsto (fun n : ℕ => 1 + C - k * ((n : ℝ) + 1)) atTop atTop := by
            have : Tendsto (fun n : ℕ => (1 + C) + -k * ((n : ℝ) + 1)) atTop atTop :=
              tendsto_const_nhds.add_atTop ((tendsto_natCast_atTop_atTop.atTop_add tendsto_const_nhds).const_mul_atTop (by linarith))
            exact this.congr fun n => by ring
          exact (t2.atTop_mul_pos one_pos t1).eventually_ge_atTop 1
        filter_upwards [whole_edge C0 (half_pos ε0), big] with n hn hn'
        have c0 : 0 < 1 + C - k * ((n : ℝ) + 1) := by have := flat_rate k0 n; linarith
        rw [zero_add]
        refine (cut_mean c0 (by positivity) hl hn').trans ?_
        linarith
    · obtain ⟨δ', hδ', ev⟩ := marg i ha
      filter_upwards [ev] with n hn
      have n0 : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
      have := mul_pos hδ' n0; have := mul_pos ε0 n0
      linarith
  have big : ∀ᶠ n : ℕ in atTop, D.total 2 / D.n t < meanPower (rate (1 + C - k * (n + 1)) (1 / (n + 1))) 2 (D.a t) (D.b t) := by
    rw [ta, tb]; exact (whole_edge_square C0).eventually_gt_atTop _
  obtain ⟨n, ⟨q1, q2⟩, q3⟩ := ((evj.and (eventually_all.mpr others)).and big).exists
  have hβ : (0 : ℝ) < 1 / ((n : ℝ) + 1) := by positivity
  have c0 : 0 < 1 + C - k * ((n : ℝ) + 1) := by have := flat_rate k0 n; linarith
  set β := 1 / ((n : ℝ) + 1)
  set c₀ := 1 + C - k * ((n : ℝ) + 1)
  have low : D.under (rate c₀ β) 1 < D.total 1 := by
    have each : ∀ i, D.n i * meanPower (rate c₀ β) 1 (D.a i) (D.b i) ≤ D.n i * powerMean k 1 (D.a i) (D.b i) + D.n i * (ε * β) - if i = j then D.n j * δ * β else 0 := fun i => by
      by_cases q : i = j
      · subst q
        rw [ite_eq_left rfl]
        have := mul_le_mul_of_nonneg_left q1 (D.weight i).le
        have := mul_pos (D.weight i) (mul_pos ε0 hβ)
        linarith
      · rw [ite_eq_right q, sub_zero, ← mul_add]; exact mul_le_mul_of_nonneg_left (q2 i) (D.weight i).le
    have s := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => each i
    rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, ← Finset.sum_mul, Finset.sum_ite_eq' Finset.univ j] at s
    simp only [Finset.mem_univ, ite_true] at s
    have e : (∑ i, D.n i) * (ε * β) = D.n j * δ * β / 2 := by rw [hε]; field_simp
    rw [e] at s
    have p : 0 < D.n j * δ * β := mul_pos (mul_pos (D.weight j) hδ) hβ
    have := h.2
    rw [AgesInWindows.powered] at this
    rw [AgesInWindows.under]
    linarith
  have high : D.total 2 < D.under (rate c₀ β) 2 := by
    rw [div_lt_iff₀' (D.weight t)] at q3
    exact q3.trans_le (unit_le D c0 hβ 2 t)
  obtain ⟨c, hc', e⟩ := (rate_iff D hβ).mpr (Or.inl ⟨t, tb⟩)
  have l : c < c₀ := by
    by_contra q
    rcases (not_lt.mp q).eq_or_lt with e' | l
    · rw [e', e] at low; exact lt_irrefl _ low
    · have := under_falls D c0 l hβ le_rfl (k := 1); rw [e] at this; exact lt_asymm this low
  obtain ⟨c₁, β₁, hc₁, hβ₁, e₁, s₁⟩ := some_steep D hg
  exact some_between D hc' hβ hc₁ hβ₁ e e₁ (high.trans (under_falls D hc' l hβ (by norm_num))).le s₁.le

end Surpyval.MeasureWindowMomentsEdge

#print axioms Surpyval.MeasureWindowMomentsEdge.margin
#print axioms Surpyval.MeasureWindowMomentsEdge.solves_edge
