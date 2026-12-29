import SurpyvalProofs.TruncatedRegressionsNear

/-!
# Next to the fit: the smallest value's law and the normal law

Lemmas 15 and 16 of `docs/proofs/truncated_regressions.rst`. A direction moves a unit's predictor `μ` by `a` and the shape `b` by `β`, so its number at the age `v` by `a + β v`.
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.TruncatedRegressions

open WeibullRegressions (q eps qBend eps_pos eps_lt_one eps_gt qBend_pos hasDeriv_q hasDeriv_eps)

/-! ## The hazard as an integral -/

/-- The integral of three functions together. -/
lemma integral_three {ν : Measure ℝ} {f g h : ℝ → ℝ} (hf : Integrable f ν) (hg : Integrable g ν) (hh : Integrable h ν) :
    ∫ v, (f v + g v + h v) ∂ν = ∫ v, f v ∂ν + ∫ v, g v ∂ν + ∫ v, h v ∂ν := by
  have a := integral_add (hf.add hg) hh
  simp only [Pi.add_apply] at a
  rw [a, integral_add hf hg]

section hazard
variable {l : EReal} {s : ℝ}

lemma exp_there {b : ℝ} (hb : 0 < b) : b ∈ interior (integrableExpSet (id : ℝ → ℝ) (volume.restrict (ages l s))) := by
  refine mem_interior.2 ⟨Ioi 0, fun x hx => ?_, isOpen_Ioi, hb⟩
  have hx : 0 < x := hx
  have i : IntegrableOn (fun v : ℝ => exp (x * v)) (Iic s) := integrableOn_exp_mul_Iic hx s
  exact i.mono_set fun v hv => (EReal.coe_lt_coe_iff.1 hv.2).le

lemma ages_ne (hls : l < s) : volume.restrict (ages l s) ≠ 0 := by
  rw [Ne, Measure.restrict_eq_zero]
  exact ((isOpen_ages l s).measure_pos volume (ages_nonempty hls)).ne'

/-- The hazard run through is the integral of the hazard. -/
lemma hazIn_integral (hls : l < s) {b : ℝ} (hb : 0 < b) (μ : ℝ) : hazIn μ b l s = exp μ * tiltInt (volume.restrict (ages l s)) id 0 b := by
  induction l with
  | top => exact absurd hls (not_lt.2 le_top)
  | bot =>
    have a : ages ⊥ s = Iio s := by ext v; simp [ages]
    have : tiltInt (volume.restrict (ages ⊥ s)) id 0 b = exp (b * s) / b := by
      rw [tiltInt, a, ← integral_Iic_eq_integral_Iio]
      simp only [id, pow_zero, one_mul]
      exact integral_exp_mul_Iic hb s
    rw [hazIn_eq hls hb, this]; simp only [cumE_coe, cumE_bot]; rw [exp_add]; ring
  | coe l =>
    have a : ages l s = Ioo l s := by ext v; simp [ages]
    have : tiltInt (volume.restrict (ages l s)) id 0 b = tiltInt (stretch l s) id 0 b := by
      rw [tiltInt, tiltInt, stretch, a, integral_Ioc_eq_integral_Ioo]
    rw [this, hazIn, JE_coe, J, exp_add, exp_log (whole_pos (EReal.coe_lt_coe_iff.1 hls) b)]

/-- The second slope of the hazard run through: `∫ e^(μ + b v) (a + β v)² dv`. -/
noncomputable def hazBend (l : EReal) (s μ b a β : ℝ) : ℝ := ∫ v in ages l s, exp (μ + b * v) * (a + β * v) ^ 2

lemma hazBend_parts {b : ℝ} (hb : 0 < b) (μ a β : ℝ) :
    IntegrableOn (fun v => exp (μ + b * v) * (a + β * v) ^ 2) (ages l s) ∧
      hazBend l s μ b a β = exp μ * (a ^ 2 * tiltInt (volume.restrict (ages l s)) id 0 b + 2 * a * β * tiltInt (volume.restrict (ages l s)) id 1 b + β ^ 2 * tiltInt (volume.restrict (ages l s)) id 2 b) := by
  have hi := exp_there (l := l) (s := s) hb
  have i0 := (integrable_pow hi 0).const_mul (exp μ * a ^ 2)
  have i1 := (integrable_pow hi 1).const_mul (exp μ * (2 * a * β))
  have i2 := (integrable_pow hi 2).const_mul (exp μ * β ^ 2)
  have e : (fun v : ℝ => exp (μ + b * v) * (a + β * v) ^ 2) =
      fun v => exp μ * a ^ 2 * (id v ^ 0 * exp (b * id v)) + exp μ * (2 * a * β) * (id v ^ 1 * exp (b * id v)) + exp μ * β ^ 2 * (id v ^ 2 * exp (b * id v)) := by
    funext v; simp only [id]; rw [exp_add]; ring
  constructor
  · rw [IntegrableOn, e]; exact (i0.add i1).add i2
  · rw [hazBend, e, integral_three i0 i1 i2, integral_const_mul, integral_const_mul, integral_const_mul]
    simp only [tiltInt]; ring

/-- **Lemma 15 (a)** of truncated_regressions.rst, the second slope: along a direction the hazard run through has the second slope `∫ e^(μ + b v) (a + β v)² dv`. -/
theorem hazard_bend (hls : l < s) {b : ℝ} (hb : 0 < b) (μ a β : ℝ) :
    ∃ d1 : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t : ℝ => hazIn (μ + t * a) (b + t * β) l s) (d1 t) t) ∧ HasDerivAt d1 (hazBend l s μ b a β) 0 := by
  set T := tiltInt (volume.restrict (ages l s)) id
  have lb : ∀ t : ℝ, HasDerivAt (fun t : ℝ => b + t * β) β t := fun t => by simpa using ((hasDerivAt_id t).mul_const β).const_add b
  have lm : ∀ t : ℝ, HasDerivAt (fun t : ℝ => exp (μ + t * a)) (exp (μ + t * a) * a) t := fun t => by
    have : HasDerivAt (fun t : ℝ => μ + t * a) a t := by simpa using ((hasDerivAt_id t).mul_const a).const_add μ
    exact this.exp
  have pos : ∀ᶠ t : ℝ in 𝓝 0, 0 < b + t * β := (lb 0).continuousAt.eventually (lt_mem_nhds (by simpa using hb))
  have dT : ∀ (k : ℕ) (t : ℝ), 0 < b + t * β → HasDerivAt (fun t : ℝ => T k (b + t * β)) (T (k + 1) (b + t * β) * β) t := fun k t ht =>
    HasDerivAt.comp (h₂ := T k) t (hasDeriv_tiltInt (exp_there ht) k) (lb t)
  refine ⟨fun t => exp (μ + t * a) * (a * T 0 (b + t * β) + β * T 1 (b + t * β)), ?_, ?_⟩
  · filter_upwards [pos.eventually_nhds] with t ht
    have h0 := ht.self_of_nhds
    have d := (lm t).mul (dT 0 t h0)
    refine (d.congr_deriv (by ring)).congr_of_eventuallyEq ?_
    filter_upwards [ht] with u hu using hazIn_integral hls hu _
  · have h0 : 0 < b + 0 * β := by simpa using hb
    have d := (lm 0).mul (((dT 0 0 h0).const_mul a).add ((dT 1 0 h0).const_mul β))
    refine d.congr_deriv ?_
    rw [(hazBend_parts hb μ a β).2]
    simp only [Pi.add_apply, zero_mul, add_zero, T]; ring

/-- **Lemma 15 (a)**, the bound: where the log hazard is within `m` of that of the fit at each age from `A` to `s`, `l ≤ A < s`, minus the hazard bends up by at most `e^(-m)` times what it does at the fit with `A` in the place of `l`. On the
ellipsoid `m = max(Δ(A), Δ(s))` will do (`ellipsoid_moves`, `ellipsoid_ends`). -/
theorem hazard_bend_bound {A : ℝ} (hlA : l ≤ A) {μ b μh bh m a β : ℝ} (hb : 0 < b) (hbh : 0 < bh) (hm : ∀ v, A ≤ v → v ≤ s → |(μ + b * v) - (μh + bh * v)| ≤ m) :
    -hazBend l s μ b a β ≤ -(exp (-m) * hazBend A s μh bh a β) := by
  have i1 := (hazBend_parts (l := l) (s := s) hb μ a β).1
  have i2 := (hazBend_parts (l := A) (s := s) hbh μh a β).1
  have sub : ages A s ⊆ ages l s := fun v hv => ⟨hlA.trans_lt hv.1, hv.2⟩
  rw [neg_le_neg_iff, hazBend, ← integral_const_mul]
  refine (setIntegral_mono_on (i2.const_mul _) (i1.mono_set sub) (measurable_ages _ _) fun v hv => ?_).trans
    (setIntegral_mono_set i1 (Eventually.of_forall fun v => mul_nonneg (exp_pos _).le (sq_nonneg _)) (Eventually.of_forall fun _ hv => sub hv))
  rw [← mul_assoc, ← exp_add]
  refine mul_le_mul_of_nonneg_right (exp_le_exp.2 ?_) (sq_nonneg _)
  have := neg_abs_le ((μ + b * v) - (μh + bh * v))
  have := hm v (EReal.coe_lt_coe_iff.1 hv.1).le (EReal.coe_lt_coe_iff.1 hv.2).le
  linarith

end hazard

/-! ## Lemma 15 (b) -/

/-- The variance of `v`, `J''`; `1 / b²` from the start. -/
noncomputable def varE (A : EReal) (B b : ℝ) : ℝ := match A with
  | ⊥ => 1 / b ^ 2
  | ⊤ => 0
  | (a : ℝ) => varIn a B b

@[simp] lemma varE_bot (B b : ℝ) : varE ⊥ B b = 1 / b ^ 2 := rfl
@[simp] lemma varE_coe (a B b : ℝ) : varE (a : EReal) B b = varIn a B b := rfl

section range
variable {A : EReal} {B : ℝ}

lemma meanE_slope (hAB : A < B) {b : ℝ} (hb : 0 < b) : HasDerivAt (meanE A B) (varE A B b) b ∧ 0 < varE A B b := by
  induction A with
  | top => exact absurd hAB (not_lt.2 le_top)
  | bot =>
    refine ⟨((hasDerivAt_inv hb.ne').const_sub B).congr_deriv ?_, by simp only [varE_bot]; positivity⟩
    simp
  | coe a => exact ⟨(J_slopes (EReal.coe_lt_coe_iff.1 hAB) b).2.1, (J_slopes (EReal.coe_lt_coe_iff.1 hAB) b).2.2.1⟩

/-- `J'` rises with `b > 0` and `J''` falls. -/
theorem mean_var_between (hAB : A < B) {b0 b b1 : ℝ} (h0 : 0 < b0) (h : b0 ≤ b) (h' : b ≤ b1) :
    meanE A B b0 ≤ meanE A B b ∧ meanE A B b ≤ meanE A B b1 ∧ varE A B b1 ≤ varE A B b ∧ varE A B b ≤ varE A B b0 := by
  have hb := h0.trans_le h
  have h1 := hb.trans_le h'
  have m : MonotoneOn (meanE A B) (Ioi 0) := by
    refine monotoneOn_of_deriv_nonneg (convex_Ioi 0) (fun x hx => (meanE_slope hAB hx).1.continuousAt.continuousWithinAt) (fun x hx => ?_) fun x hx => ?_
    · rw [interior_Ioi] at hx; exact (meanE_slope hAB hx).1.differentiableAt.differentiableWithinAt
    · rw [interior_Ioi] at hx; rw [(meanE_slope hAB hx).1.deriv]; exact (meanE_slope hAB hx).2.le
  have v : AntitoneOn (varE A B) (Ioi 0) := by
    induction A with
    | top => exact absurd hAB (not_lt.2 le_top)
    | bot =>
      intro x hx y hy hxy
      have hx : 0 < x := hx
      simp only [varE_bot]
      exact one_div_le_one_div_of_le (by positivity) (pow_le_pow_left₀ hx.le hxy 2)
    | coe a => exact varIn_falls (EReal.coe_lt_coe_iff.1 hAB)
  exact ⟨m h0 hb h, m hb h1 h', v hb h1 h', v h0 hb h⟩

/-- `y = H + f(H) - 1`. -/
noncomputable def yOf (t : ℝ) : ℝ := exp t + eps t - 1

/-- `f` falls with the hazard, and `y` rises and is above 0. (`t` is the log of the hazard.) -/
theorem f_and_y : StrictAnti eps ∧ StrictMono yOf ∧ ∀ t, 0 < yOf t ∧ qBend t = eps t * yOf t := by
  refine ⟨strictAnti_of_deriv_neg fun t => by rw [(hasDeriv_eps t).deriv]; exact neg_neg_of_pos (qBend_pos t), ?_, fun t => ⟨by have := eps_gt t; have := exp_pos t; unfold yOf; linarith, rfl⟩⟩
  refine strictMono_of_deriv_pos fun t => ?_
  have d : HasDerivAt yOf (exp t + -qBend t) t := ((hasDerivAt_exp t).add (hasDeriv_eps t)).sub_const 1
  rw [d.deriv, qBend]
  have a := eps_pos t; have b := eps_lt_one t; have c := eps_gt t; have p := exp_pos t
  nlinarith [mul_pos (sub_pos.2 b) (show 0 < exp t + eps t - 1 by linarith)]

/-- **Lemma 15 (b)** of truncated_regressions.rst, the second slope of `g(t)`, `t = μ + J(b)`, along a direction: `-f y (a + β J')² + f J'' β²`. -/
theorem range_bend (hAB : A < B) {b : ℝ} (hb : 0 < b) (μ a β : ℝ) :
    ∃ d1 : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t : ℝ => -q (μ + t * a + JE A B (b + t * β))) (d1 t) t) ∧
      HasDerivAt d1 (-(eps (μ + JE A B b) * yOf (μ + JE A B b)) * (a + β * meanE A B b) ^ 2 + eps (μ + JE A B b) * varE A B b * β ^ 2) 0 := by
  have lb : ∀ t : ℝ, HasDerivAt (fun t : ℝ => b + t * β) β t := fun t => by simpa using ((hasDerivAt_id t).mul_const β).const_add b
  have la : ∀ t : ℝ, HasDerivAt (fun t : ℝ => μ + t * a) a t := fun t => by simpa using ((hasDerivAt_id t).mul_const a).const_add μ
  have pos : ∀ᶠ t : ℝ in 𝓝 0, 0 < b + t * β := (lb 0).continuousAt.eventually (lt_mem_nhds (by simpa using hb))
  have dt : ∀ t : ℝ, 0 < b + t * β → HasDerivAt (fun t : ℝ => μ + t * a + JE A B (b + t * β)) (a + meanE A B (b + t * β) * β) t := fun t ht =>
    (la t).add (HasDerivAt.comp (h₂ := JE A B) t (JE_slope hAB ht) (lb t))
  refine ⟨fun t => eps (μ + t * a + JE A B (b + t * β)) * (a + meanE A B (b + t * β) * β), ?_, ?_⟩
  · filter_upwards [pos] with t ht
    have dd := (HasDerivAt.comp (h₂ := q) t (hasDeriv_q (μ + t * a + JE A B (b + t * β))) (dt t ht)).neg
    refine dd.congr_deriv ?_
    ring
  · have h0 : 0 < b + 0 * β := by simpa using hb
    have g1 : HasDerivAt (fun t : ℝ => eps (μ + t * a + JE A B (b + t * β))) _ 0 := HasDerivAt.comp (h₂ := eps) 0 (hasDeriv_eps (μ + 0 * a + JE A B (b + 0 * β))) (dt 0 h0)
    have g2 : HasDerivAt (fun t : ℝ => meanE A B (b + t * β)) _ 0 := HasDerivAt.comp (h₂ := meanE A B) 0 (meanE_slope hAB h0).1 (lb 0)
    have d := g1.mul ((g2.mul_const β).const_add a)
    refine d.congr_deriv ?_
    simp only [zero_mul, add_zero, (f_and_y.2.2 _).2]; ring

/-- The hazard between two ages, plainly. -/
lemma hazIn_plain {A : ℝ} (hAB : A < B) {b : ℝ} (hb : 0 < b) (μ : ℝ) :
    hazIn μ b A B = ∫ v in ages A B, exp (μ + b * v) ∧ IntegrableOn (fun v => exp (μ + b * v)) (ages A B) := by
  have h : (A : EReal) < B := EReal.coe_lt_coe_iff.2 hAB
  have i := (integrable_pow (exp_there (l := A) (s := B) hb) 0).const_mul (exp μ)
  have e : (fun v : ℝ => exp μ * (id v ^ 0 * exp (b * id v))) = fun v => exp (μ + b * v) := by funext v; simp only [id, pow_zero, one_mul, exp_add]
  rw [e] at i
  refine ⟨?_, i⟩
  rw [hazIn_integral h hb, tiltInt, ← integral_const_mul, e]

/-- **Lemma 15 (b)**, the hazard: where the log hazard is within `m` of that of the fit at each age of the stretch, `H` is between `e^(-m) Ĥ` and `e^m Ĥ`. -/
theorem hazard_within {A : ℝ} (hAB : A < B) {μ b μh bh m : ℝ} (hb : 0 < b) (hbh : 0 < bh) (hm : ∀ v, A ≤ v → v ≤ B → |(μ + b * v) - (μh + bh * v)| ≤ m) :
    exp (-m) * hazIn μh bh A B ≤ hazIn μ b A B ∧ hazIn μ b A B ≤ exp m * hazIn μh bh A B := by
  have h : (A : EReal) < B := EReal.coe_lt_coe_iff.2 hAB
  have key : ∀ {μ b μh bh : ℝ}, 0 < b → 0 < bh → (∀ v, A ≤ v → v ≤ B → (μ + b * v) - (μh + bh * v) ≤ m) → hazIn μ b A B ≤ exp m * hazIn μh bh A B := fun {μ b μh bh} hb hbh hm => by
    rw [(hazIn_plain hAB hb _).1, (hazIn_plain hAB hbh _).1, ← integral_const_mul]
    refine setIntegral_mono_on (hazIn_plain hAB hb _).2 ((hazIn_plain hAB hbh _).2.const_mul _) (measurable_ages _ _) fun v hv => ?_
    rw [← exp_add]; exact exp_le_exp.2 (by have := hm v (EReal.coe_lt_coe_iff.1 hv.1).le (EReal.coe_lt_coe_iff.1 hv.2).le; linarith)
  refine ⟨?_, key hb hbh fun v h1 h2 => (le_abs_self _).trans (hm v h1 h2)⟩
  have := key (μ := μh) (b := bh) (μh := μ) (bh := b) hbh hb fun v h1 h2 => by have := neg_abs_le ((μ + b * v) - (μh + bh * v)); have := hm v h1 h2; linarith
  have e : exp (-m) * exp m = 1 := by rw [← exp_add]; simp
  calc _ ≤ exp (-m) * (exp m * hazIn μ b A B) := mul_le_mul_of_nonneg_left this (exp_pos _).le
    _ = _ := by rw [← mul_assoc, e, one_mul]

/-- From the start only the log hazard at the end matters, and `b̂ / b` comes in. -/
theorem hazard_within_start {μ b μh bh m : ℝ} (hb : 0 < b) (hbh : 0 < bh) (hm : |(μ + b * B) - (μh + bh * B)| ≤ m) :
    exp (-m) * hazIn μh bh ⊥ B * (bh / b) ≤ hazIn μ b ⊥ B ∧ hazIn μ b ⊥ B ≤ exp m * hazIn μh bh ⊥ B * (bh / b) := by
  have f : ∀ {μ b : ℝ}, 0 < b → hazIn μ b ⊥ B = exp (μ + b * B) / b := fun {μ b} hb => by rw [hazIn_eq (EReal.bot_lt_coe B) hb]; simp
  rw [f hb, f hbh]
  have a := abs_le.1 hm
  have e1 : exp (-m) * (exp (μh + bh * B) / bh) * (bh / b) = exp (-m + (μh + bh * B)) / b := by rw [show exp (-m + (μh + bh * B)) = exp (-m) * exp (μh + bh * B) from exp_add _ _]; field_simp
  have e2 : exp m * (exp (μh + bh * B) / bh) * (bh / b) = exp (m + (μh + bh * B)) / b := by rw [show exp (m + (μh + bh * B)) = exp m * exp (μh + bh * B) from exp_add _ _]; field_simp
  rw [e1, e2]
  exact ⟨div_le_div_of_nonneg_right (exp_le_exp.2 (by linarith [a.1])) hb.le, div_le_div_of_nonneg_right (exp_le_exp.2 (by linarith [a.2])) hb.le⟩

/-- **Lemma 15 (b)**, the bound. With the log of the hazard between `t0` and `t1`, `J''` between `w0 ≥ 0` and `w1`, and `J' = m0 + δ`, `|δ| ≤ Δ`: the most that `g(t_se)`, and the most that `-g(t_lr)`, can bend up. -/
theorem range_bend_bound {t t0 t1 w w0 w1 m0 δ Δ ε : ℝ} (h0 : t0 ≤ t) (h1 : t ≤ t1) (hw0 : 0 ≤ w0) (hw : w0 ≤ w) (hw' : w ≤ w1) (hδ : |δ| ≤ Δ) (e0 : 0 < ε) (e1 : ε < 1) (a β : ℝ) :
    -(eps t * yOf t) * (a + β * (m0 + δ)) ^ 2 + eps t * w * β ^ 2 ≤
        -(eps t1 * yOf t0) * ((1 - ε) * (a + β * m0) ^ 2 - (1 / ε - 1) * Δ ^ 2 * β ^ 2) + eps t0 * w1 * β ^ 2 ∧
      eps t * yOf t * (a + β * (m0 + δ)) ^ 2 - eps t * w * β ^ 2 ≤
        eps t0 * yOf t1 * ((1 + ε) * (a + β * m0) ^ 2 + (1 + 1 / ε) * Δ ^ 2 * β ^ 2) - eps t1 * w0 * β ^ 2 := by
  obtain ⟨fa, ym, yp⟩ := f_and_y
  have f1 := fa.antitone h1; have f0 := fa.antitone h0
  have y0 := ym.monotone h0; have y1 := ym.monotone h1
  have p0 := (yp t0).1; have pt := (yp t).1; have p1 := (yp t1).1
  have e := eps_pos t; have et0 := eps_pos t0; have et1 := eps_pos t1
  obtain ⟨lo, hi⟩ := square_between (a := a + β * m0) (u := β) hδ e0 e1
  have ea : a + β * (m0 + δ) = a + β * m0 + δ * β := by ring
  rw [ea]
  have s0 := sq_nonneg (a + β * m0 + δ * β)
  have b0 := sq_nonneg β
  have fy : eps t1 * yOf t0 ≤ eps t * yOf t := mul_le_mul f1 y0 p0.le e.le
  have fy' : eps t * yOf t ≤ eps t0 * yOf t1 := mul_le_mul f0 y1 pt.le et0.le
  constructor
  · have k1 : eps t1 * yOf t0 * ((1 - ε) * (a + β * m0) ^ 2 - (1 / ε - 1) * Δ ^ 2 * β ^ 2) ≤ eps t * yOf t * (a + β * m0 + δ * β) ^ 2 :=
      (mul_le_mul_of_nonneg_left lo (mul_pos et1 p0).le).trans (mul_le_mul_of_nonneg_right fy s0)
    have k2 : eps t * w * β ^ 2 ≤ eps t0 * w1 * β ^ 2 := mul_le_mul_of_nonneg_right (mul_le_mul f0 hw' (hw0.trans hw) et0.le) b0
    linarith
  · have k1 : eps t * yOf t * (a + β * m0 + δ * β) ^ 2 ≤ eps t0 * yOf t1 * ((1 + ε) * (a + β * m0) ^ 2 + (1 + 1 / ε) * Δ ^ 2 * β ^ 2) :=
      (mul_le_mul_of_nonneg_right fy' s0).trans (mul_le_mul_of_nonneg_left hi (mul_pos et0 p1).le)
    have k2 : eps t1 * w0 * β ^ 2 ≤ eps t * w * β ^ 2 := mul_le_mul_of_nonneg_right (mul_le_mul f1 hw hw0 e.le) b0
    linarith

end range

/-! ## Lemma 16 -/

section normal
variable {A B : EReal}

/-- `∫∫ w(v) w(v') (X(v) - X(v'))² dv dv'` over the ages. -/
noncomputable def twice (A B : EReal) (w X : ℝ → ℝ) : ℝ := ∫ v in ages A B, w v * ∫ v' in ages A B, w v' * (X v - X v') ^ 2

/-- It is made of three integrals. -/
lemma twice_eq {w X : ℝ → ℝ} (i0 : IntegrableOn w (ages A B)) (i1 : IntegrableOn (fun v => w v * X v) (ages A B)) (i2 : IntegrableOn (fun v => w v * X v ^ 2) (ages A B)) :
    (∀ v, IntegrableOn (fun v' => w v' * (X v - X v') ^ 2) (ages A B)) ∧ IntegrableOn (fun v => w v * ∫ v' in ages A B, w v' * (X v - X v') ^ 2) (ages A B) ∧
      twice A B w X = 2 * ((∫ v in ages A B, w v) * (∫ v in ages A B, w v * X v ^ 2) - (∫ v in ages A B, w v * X v) ^ 2) := by
  set I0 := ∫ v in ages A B, w v
  set I1 := ∫ v in ages A B, w v * X v
  set I2 := ∫ v in ages A B, w v * X v ^ 2
  have e : ∀ v, (fun v' => w v' * (X v - X v') ^ 2) = fun v' => X v ^ 2 * w v' + -(2 * X v) * (w v' * X v') + w v' * X v' ^ 2 := fun v => by funext v'; ring
  have inn : ∀ v, IntegrableOn (fun v' => w v' * (X v - X v') ^ 2) (ages A B) := fun v => by
    rw [e]; exact ((i0.const_mul _).add (i1.const_mul _)).add i2
  have inner : ∀ v, ∫ v' in ages A B, w v' * (X v - X v') ^ 2 = X v ^ 2 * I0 - 2 * X v * I1 + I2 := fun v => by
    rw [e, integral_three (i0.const_mul _) (i1.const_mul _) i2, integral_const_mul, integral_const_mul]; ring
  have e2 : (fun v => w v * ∫ v' in ages A B, w v' * (X v - X v') ^ 2) = fun v => I0 * (w v * X v ^ 2) + -(2 * I1) * (w v * X v) + I2 * w v := by
    funext v; rw [inner]; ring
  refine ⟨inn, by rw [e2]; exact ((i2.const_mul _).add (i1.const_mul _)).add (i0.const_mul _), ?_⟩
  rw [twice, e2, integral_three (i2.const_mul _) (i1.const_mul _) (i0.const_mul _),
    integral_const_mul, integral_const_mul, integral_const_mul]
  ring

/-- More weight at every age makes it no smaller. -/
lemma twice_mono {w w' X : ℝ → ℝ} (h0 : ∀ v ∈ ages A B, 0 ≤ w v) (h : ∀ v ∈ ages A B, w v ≤ w' v)
    (i0 : IntegrableOn w (ages A B)) (i1 : IntegrableOn (fun v => w v * X v) (ages A B)) (i2 : IntegrableOn (fun v => w v * X v ^ 2) (ages A B))
    (j0 : IntegrableOn w' (ages A B)) (j1 : IntegrableOn (fun v => w' v * X v) (ages A B)) (j2 : IntegrableOn (fun v => w' v * X v ^ 2) (ages A B)) : twice A B w X ≤ twice A B w' X := by
  obtain ⟨a1, a2, -⟩ := twice_eq i0 i1 i2
  obtain ⟨b1, b2, -⟩ := twice_eq j0 j1 j2
  refine setIntegral_mono_on a2 b2 (measurable_ages _ _) fun v hv => ?_
  have inn := setIntegral_mono_on (a1 v) (b1 v) (measurable_ages _ _) fun v' hv' => mul_le_mul_of_nonneg_right (h v' hv') (sq_nonneg (X v - X v'))
  have nn : 0 ≤ ∫ v' in ages A B, w v' * (X v - X v') ^ 2 := setIntegral_nonneg (measurable_ages _ _) fun v' hv' => mul_nonneg (h0 v' hv') (sq_nonneg _)
  exact mul_le_mul (h v hv) inn nn ((h0 v hv).trans (h v hv))

/-- The density of the ages at `θ`. -/
noncomputable def densIn (A B : EReal) (θ : ℝ × ℝ) (v : ℝ) : ℝ := exp (expo θ v) / whole A B θ

/-- All polynomials up to the fourth power have an integral at `q > 0`; here, what a linear function of `(v, v²/2)` and its square need. -/
lemma expo_moments {θ : ℝ × ℝ} (h : 0 < θ.2) (d : ℝ × ℝ) :
    IntegrableOn (fun v => exp (expo θ v) * expo d v) (ages A B) ∧ IntegrableOn (fun v => exp (expo θ v) * expo d v ^ 2) (ages A B) := by
  -- `|x| ≤ 1 + x²`, and `x² ≤ 2 (e^(k x) + e^(-k x)) / k²` for any `k`
  obtain ⟨k, k0, hk⟩ : ∃ k : ℝ, 0 < k ∧ 0 < (θ + k • d).2 ∧ 0 < (θ + (-k) • d).2 := by
    refine ⟨θ.2 / (2 * (|d.2| + 1)), by positivity, ?_, ?_⟩
    all_goals
      simp only [Prod.snd_add, Prod.smul_snd, smul_eq_mul]
      have a : θ.2 / (2 * (|d.2| + 1)) * |d.2| ≤ θ.2 / 2 := by
        rw [div_mul_eq_mul_div, div_le_div_iff₀ (by positivity) two_pos]; nlinarith [abs_nonneg d.2]
      have k0 : 0 < θ.2 / (2 * (|d.2| + 1)) := by positivity
      nlinarith [neg_abs_le d.2, le_abs_self d.2, mul_le_mul_of_nonneg_left (neg_abs_le d.2) k0.le, mul_le_mul_of_nonneg_left (le_abs_self d.2) k0.le]
  have i0 : IntegrableOn (fun v => exp (expo θ v)) (ages A B) := there_of_pos h
  have ip : IntegrableOn (fun v => exp (expo (θ + k • d) v)) (ages A B) := there_of_pos hk.1
  have im : IntegrableOn (fun v => exp (expo (θ + (-k) • d) v)) (ages A B) := there_of_pos hk.2
  have sq : ∀ v, exp (expo θ v) * expo d v ^ 2 ≤ 2 / k ^ 2 * (exp (expo (θ + k • d) v) + exp (expo (θ + (-k) • d) v)) := fun v => by
    rw [expo_line, expo_line, exp_add, exp_add]
    have x := expo d v
    have c : (k * expo d v) ^ 2 ≤ 2 * (exp (k * expo d v) + exp (-k * expo d v)) := by
      have e : -k * expo d v = -(k * expo d v) := by ring
      rw [e]
      have a := quadratic_le_exp_of_nonneg (abs_nonneg (k * expo d v))
      rw [sq_abs] at a
      have p1 := exp_pos (k * expo d v); have p2 := exp_pos (-(k * expo d v)); have p3 := abs_nonneg (k * expo d v)
      rcases abs_cases (k * expo d v) with ⟨h1, -⟩ | ⟨h1, -⟩ <;> rw [h1] at a p3 <;> linarith
    have p := exp_pos (expo θ v)
    have c2 : expo d v ^ 2 ≤ 2 / k ^ 2 * (exp (k * expo d v) + exp (-k * expo d v)) := by
      rw [div_mul_eq_mul_div, le_div_iff₀ (by positivity)]; linarith [show (k * expo d v) ^ 2 = expo d v ^ 2 * k ^ 2 by ring]
    calc _ ≤ exp (expo θ v) * (2 / k ^ 2 * (exp (k * expo d v) + exp (-k * expo d v))) := mul_le_mul_of_nonneg_left c2 p.le
      _ = _ := by ring
  have c0 : Continuous fun v => exp (expo θ v) := continuous_exp.comp (expo_continuous θ)
  have i2 : IntegrableOn (fun v => exp (expo θ v) * expo d v ^ 2) (ages A B) :=
    Integrable.mono' ((ip.add im).const_mul (2 / k ^ 2)) (c0.mul ((expo_continuous d).pow 2)).aestronglyMeasurable (Eventually.of_forall fun v => by
      rw [Real.norm_of_nonneg (mul_nonneg (exp_pos _).le (sq_nonneg _))]; exact sq v)
  refine ⟨?_, i2⟩
  refine Integrable.mono' (i0.add i2) (c0.mul (expo_continuous d)).aestronglyMeasurable (Eventually.of_forall fun v => ?_)
  rw [Real.norm_eq_abs, abs_mul, abs_of_pos (exp_pos _), Pi.add_apply]
  have : |expo d v| ≤ 1 + expo d v ^ 2 := by rw [← sq_abs]; nlinarith [sq_nonneg (|expo d v| - 1), abs_nonneg (expo d v)]
  calc _ ≤ exp (expo θ v) * (1 + expo d v ^ 2) := mul_le_mul_of_nonneg_left this (exp_pos _).le
    _ = _ := by ring

/-- **Lemma 16** of truncated_regressions.rst, the second slope: twice that of `I_AB` along a direction `d` is `∫∫ ω(v) ω(v') (d'F(v) - d'F(v'))² dv dv'`, `ω` the density of the ages; so the second derivative is the covariance matrix of `F = (v, v²/2)`.
(`expo d v` is `-d'F(v)`; the sign does not matter in the square.) -/
theorem normal_bend (hAB : A < B) {θ : ℝ × ℝ} (h : 0 < θ.2) (d : ℝ × ℝ) :
    ∃ d1 : ℝ → ℝ, (∀ᶠ t in 𝓝 0, HasDerivAt (fun t : ℝ => logWhole A B (θ + t • d)) (d1 t) t) ∧ HasDerivAt d1 (twice A B (densIn A B θ) (expo d) / 2) 0 := by
  -- the measure with the density at `θ`; along the line it is tilted by `expo d`
  let ν : Measure ℝ := (volume.restrict (ages A B)).withDensity fun v => ENNReal.ofReal (exp (expo θ v))
  have mθ : Measurable fun v => ENNReal.ofReal (exp (expo θ v)) := (continuous_exp.comp (expo_continuous θ)).measurable.ennreal_ofReal
  have toν : ∀ f : ℝ → ℝ, ∫ v, f v ∂ν = ∫ v in ages A B, exp (expo θ v) * f v := fun f => by
    rw [integral_withDensity_eq_integral_toReal_smul mθ (Eventually.of_forall fun v => ENNReal.ofReal_lt_top)]
    exact integral_congr_ae (Eventually.of_forall fun v => by simp only [ENNReal.toReal_ofReal (exp_pos _).le, smul_eq_mul])
  have iν : ∀ f : ℝ → ℝ, Integrable f ν ↔ IntegrableOn (fun v => exp (expo θ v) * f v) (ages A B) := fun f => by
    rw [integrable_withDensity_iff_integrable_smul' mθ (Eventually.of_forall fun v => ENNReal.ofReal_lt_top)]
    refine integrable_congr (Eventually.of_forall fun v => ?_)
    simp only [ENNReal.toReal_ofReal (exp_pos _).le, smul_eq_mul]
  have tilt : ∀ (k : ℕ) (t : ℝ), tiltInt ν (expo d) k t = ∫ v in ages A B, exp (expo (θ + t • d) v) * expo d v ^ k := fun k t => by
    rw [tiltInt, toν]
    exact integral_congr_ae (Eventually.of_forall fun v => by simp only [expo_line, exp_add]; ring)
  have near : ∀ᶠ t : ℝ in 𝓝 0, 0 < (θ + t • d).2 := by
    have c : Continuous fun t : ℝ => (θ + t • d).2 := by fun_prop
    exact c.continuousAt.eventually (lt_mem_nhds (by simpa using h))
  have inside : ∀ᶠ t in 𝓝 0, t ∈ interior (integrableExpSet (expo d) ν) := by
    refine near.eventually_nhds.mono fun t ht => mem_interior_iff_mem_nhds.2 (ht.mono fun u hu => ?_)
    show Integrable _ ν
    rw [iν]
    have := there_of_pos (A := A) (B := B) hu
    refine (integrable_congr (Eventually.of_forall fun v => ?_)).1 this
    simp only [expo_line, exp_add]
  have w0 : ∀ t : ℝ, 0 < (θ + t • d).2 → tiltInt ν (expo d) 0 t = whole A B (θ + t • d) := fun t _ => by rw [tilt, whole]; simp
  refine ⟨tiltMean ν (expo d), ?_, ?_⟩
  · filter_upwards [near.eventually_nhds, inside] with t ht hi
    have h0 := ht.self_of_nhds
    have p := whole_there hAB (there_of_pos (A := A) (B := B) h0)
    have := (hasDeriv_tiltInt hi 0).log (by rw [w0 t h0]; exact p.ne')
    refine this.congr_of_eventuallyEq (ht.mono fun u hu => ?_)
    show log _ = log _; rw [w0 u hu]
  · have hi := inside.self_of_nhds
    have h00 : 0 < (θ + (0 : ℝ) • d).2 := by simpa using h
    have p := whole_there hAB (there_of_pos (A := A) (B := B) h)
    have z : θ + (0 : ℝ) • d = θ := by simp
    have T0 : tiltInt ν (expo d) 0 0 = whole A B θ := by rw [w0 0 h00, z]
    have h0 : 0 < tiltInt ν (expo d) 0 0 := by rw [T0]; exact p
    refine (hasDeriv_tiltMean hi h0).congr_deriv ?_
    rw [tiltVar_eq hi h0, tiltMean, T0, tilt, tilt, z]
    obtain ⟨m1, m2⟩ := expo_moments (A := A) (B := B) h d
    set W := whole A B θ
    have c : ∀ k : ℕ, (fun v => densIn A B θ v * expo d v ^ k) = fun v => W⁻¹ * (exp (expo θ v) * expo d v ^ k) := fun k => by funext v; simp only [densIn]; ring
    have i0 : IntegrableOn (densIn A B θ) (ages A B) := (there_of_pos (A := A) (B := B) h).div_const _
    have i1 : IntegrableOn (fun v => densIn A B θ v * expo d v) (ages A B) := by have := c 1; simp only [pow_one] at this; rw [this]; exact m1.const_mul _
    have i2 : IntegrableOn (fun v => densIn A B θ v * expo d v ^ 2) (ages A B) := by rw [c 2]; exact m2.const_mul _
    rw [(twice_eq i0 i1 i2).2.2]
    have s0 : ∫ v in ages A B, densIn A B θ v = 1 := by
      show ∫ v in ages A B, exp (expo θ v) / W = 1
      rw [integral_div]; exact div_self p.ne'
    have s1 : ∫ v in ages A B, densIn A B θ v * expo d v = W⁻¹ * ∫ v in ages A B, exp (expo θ v) * expo d v := by
      have := c 1; simp only [pow_one] at this; rw [this, integral_const_mul]
    have s2 : ∫ v in ages A B, densIn A B θ v * expo d v ^ 2 = W⁻¹ * ∫ v in ages A B, exp (expo θ v) * expo d v ^ 2 := by rw [c 2, integral_const_mul]
    rw [s0, s1, s2]; simp only [pow_one]; ring

/-- **Lemma 16**, the bound. Where the exponent of the density is within `D(v)` of that of the fit at each age, twice the second slope is between that with `ω̲ = ω̂ e^(-D) / ∫ ω̂ e^D` and that with `ω̄ = ω̂ e^D / ∫ ω̂ e^(-D)`. (The fit's
own number `∫ e^expo` cancels in both.) What the upper one is made of has to have an integral; if not it says nothing. -/
theorem normal_bend_bound (hAB : A < B) {θ θh : ℝ × ℝ} (h : 0 < θ.2) (d : ℝ × ℝ) {D : ℝ → ℝ} (mD : Measurable D) (hD : ∀ v ∈ ages A B, |expo θ v - expo θh v| ≤ D v)
    (j0 : IntegrableOn (fun v => exp (expo θh v) * exp (D v)) (ages A B)) (j2 : IntegrableOn (fun v => exp (expo θh v) * exp (D v) * expo d v ^ 2) (ages A B)) :
    let up := fun v => exp (expo θh v) * exp (D v) / ∫ v in ages A B, exp (expo θh v) * exp (-D v)
    let low := fun v => exp (expo θh v) * exp (-D v) / ∫ v in ages A B, exp (expo θh v) * exp (D v)
    twice A B low (expo d) ≤ twice A B (densIn A B θ) (expo d) ∧ twice A B (densIn A B θ) (expo d) ≤ twice A B up (expo d) := by
  intro up low
  have cθ : ∀ θ, Measurable fun v => exp (expo θ v) := fun θ => (continuous_exp.comp (expo_continuous θ)).measurable
  have md : Measurable (expo d) := (expo_continuous d).measurable
  have D0 : ∀ v ∈ ages A B, 0 ≤ D v := fun v hv => (abs_nonneg _).trans (hD v hv)
  have small : ∀ v ∈ ages A B, exp (-D v) ≤ exp (D v) := fun v hv => exp_le_exp.2 (by linarith [D0 v hv])
  -- first powers from the others
  have one : ∀ {f : ℝ → ℝ}, (∀ v, 0 ≤ f v) → Measurable f → IntegrableOn f (ages A B) → IntegrableOn (fun v => f v * expo d v ^ 2) (ages A B) → IntegrableOn (fun v => f v * expo d v) (ages A B) :=
    fun {f} hf mf i0 i2 => Integrable.mono' (i0.add i2) (mf.mul md).aestronglyMeasurable (Eventually.of_forall fun v => by
      rw [Real.norm_eq_abs, abs_mul, abs_of_nonneg (hf v), Pi.add_apply]
      have : |expo d v| ≤ 1 + expo d v ^ 2 := by rw [← sq_abs]; nlinarith [sq_nonneg (|expo d v| - 1), abs_nonneg (expo d v)]
      calc _ ≤ f v * (1 + expo d v ^ 2) := mul_le_mul_of_nonneg_left this (hf v)
        _ = _ := by ring)
  -- the lower one has an integral too
  have k0 : IntegrableOn (fun v => exp (expo θh v) * exp (-D v)) (ages A B) :=
    Integrable.mono' j0 ((cθ θh).mul (measurable_exp.comp mD.neg)).aestronglyMeasurable ((ae_restrict_mem (measurable_ages _ _)).mono fun v hv => by
      rw [Real.norm_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_left (small v hv) (exp_pos _).le)
  have k2 : IntegrableOn (fun v => exp (expo θh v) * exp (-D v) * expo d v ^ 2) (ages A B) :=
    Integrable.mono' j2 (((cθ θh).mul (measurable_exp.comp mD.neg)).mul (md.pow_const 2)).aestronglyMeasurable ((ae_restrict_mem (measurable_ages _ _)).mono fun v hv => by
      rw [Real.norm_of_nonneg (by positivity)]; exact mul_le_mul_of_nonneg_right (mul_le_mul_of_nonneg_left (small v hv) (exp_pos _).le) (sq_nonneg _))
  have pU : 0 < ∫ v in ages A B, exp (expo θh v) * exp (D v) := part_pos (isOpen_ages _ _) (ages_nonempty hAB) (fun v => by positivity) j0
  have pL : 0 < ∫ v in ages A B, exp (expo θh v) * exp (-D v) := part_pos (isOpen_ages _ _) (ages_nonempty hAB) (fun v => by positivity) k0
  have iw : IntegrableOn (fun v => exp (expo θ v)) (ages A B) := there_of_pos h
  have W := whole_there hAB (there_of_pos (A := A) (B := B) h)
  -- the integrand at `θ` is between the two
  have b1 : ∀ v ∈ ages A B, exp (expo θh v) * exp (-D v) ≤ exp (expo θ v) := fun v hv => by
    rw [← exp_add]; exact exp_le_exp.2 (by linarith [(abs_le.1 (hD v hv)).1])
  have b2 : ∀ v ∈ ages A B, exp (expo θ v) ≤ exp (expo θh v) * exp (D v) := fun v hv => by
    rw [← exp_add]; exact exp_le_exp.2 (by linarith [(abs_le.1 (hD v hv)).2])
  have W1 : ∫ v in ages A B, exp (expo θh v) * exp (-D v) ≤ whole A B θ := setIntegral_mono_on k0 iw (measurable_ages _ _) b1
  have W2 : whole A B θ ≤ ∫ v in ages A B, exp (expo θh v) * exp (D v) := setIntegral_mono_on iw j0 (measurable_ages _ _) b2
  obtain ⟨m1, m2⟩ := expo_moments (A := A) (B := B) h d
  have ovr : ∀ {f : ℝ → ℝ} (g : ℝ → ℝ) (C : ℝ), IntegrableOn (fun v => f v * g v) (ages A B) → IntegrableOn (fun v => f v / C * g v) (ages A B) := fun {f} g C i => by
    have : (fun v => f v / C * g v) = fun v => C⁻¹ * (f v * g v) := by funext v; ring
    rw [this]; exact i.const_mul _
  have d0 : IntegrableOn (densIn A B θ) (ages A B) := iw.div_const _
  have d1 : IntegrableOn (fun v => densIn A B θ v * expo d v) (ages A B) := ovr _ _ m1
  have d2 : IntegrableOn (fun v => densIn A B θ v * expo d v ^ 2) (ages A B) := ovr _ _ m2
  constructor
  · refine twice_mono (fun v _ => by positivity) (fun v hv => ?_) (k0.div_const _) (ovr _ _ (one (fun v => by positivity) ((cθ θh).mul (measurable_exp.comp mD.neg)) k0 k2)) (ovr _ _ k2) d0 d1 d2
    exact div_le_div₀ (exp_pos _).le (b1 v hv) W W2
  · refine twice_mono (fun v _ => (div_pos (exp_pos _) W).le) (fun v hv => ?_) d0 d1 d2 (j0.div_const _) (ovr _ _ (one (fun v => by positivity) ((cθ θh).mul (measurable_exp.comp mD)) j0 j2)) (ovr _ _ j2)
    exact div_le_div₀ (by positivity) (b2 v hv) pL W1

end normal

end Surpyval.TruncatedRegressions

#print axioms Surpyval.TruncatedRegressions.hazard_bend
#print axioms Surpyval.TruncatedRegressions.hazard_bend_bound
#print axioms Surpyval.TruncatedRegressions.mean_var_between
#print axioms Surpyval.TruncatedRegressions.f_and_y
#print axioms Surpyval.TruncatedRegressions.range_bend
#print axioms Surpyval.TruncatedRegressions.hazard_within
#print axioms Surpyval.TruncatedRegressions.hazard_within_start
#print axioms Surpyval.TruncatedRegressions.range_bend_bound
#print axioms Surpyval.TruncatedRegressions.normal_bend
#print axioms Surpyval.TruncatedRegressions.normal_bend_bound
