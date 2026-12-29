import Mathlib

/-!
# A variance on a line, by the slope

Lemma D of `docs/proofs/cox.rst` (Brascamp and Lieb's inequality on a line), for any density `e^(-U)` with a convex `U`
and any bounded function: the variance of `f` is at most the mean of `f'² / U''`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.CoxVariance

/-- What Lemma D asks: `U` strictly convex, with a slope below 0 somewhere and above 0 somewhere, and `f` bounded. -/
structure Setting (U U1 U2 f f1 : ℝ → ℝ) (M : ℝ) : Prop where
  d1 : ∀ w, HasDerivAt U (U1 w) w
  d2 : ∀ w, HasDerivAt U1 (U2 w) w
  pos : ∀ w, 0 < U2 w
  cont2 : Continuous U2
  low : ∃ w, U1 w < 0
  high : ∃ w, 0 < U1 w
  whole : Integrable fun w => exp (-U w)
  df : ∀ w, HasDerivAt f (f1 w) w
  contf1 : Continuous f1
  bounded : ∀ w, |f w| ≤ M
  /-- the right side of the inequality is finite -/
  finite : Integrable fun w => f1 w ^ 2 / U2 w * exp (-U w)

variable {U U1 U2 f f1 : ℝ → ℝ} {M : ℝ}

namespace Setting

/-- the same seen in a mirror -/
lemma mirror (h : Setting U U1 U2 f f1 M) :
    Setting (fun w => U (-w)) (fun w => -U1 (-w)) (fun w => U2 (-w)) (fun w => f (-w)) (fun w => -f1 (-w)) M where
  d1 w := ((h.d1 (-w)).comp w (hasDerivAt_neg w)).congr_deriv (by ring)
  d2 w := (((h.d2 (-w)).comp w (hasDerivAt_neg w)).neg).congr_deriv (by ring)
  pos w := h.pos _
  cont2 := h.cont2.comp continuous_neg
  low := by obtain ⟨w, hw⟩ := h.high; exact ⟨-w, by simpa using hw⟩
  high := by obtain ⟨w, hw⟩ := h.low; exact ⟨-w, by simpa using hw⟩
  whole := h.whole.comp_neg
  df w := ((h.df (-w)).comp w (hasDerivAt_neg w)).congr_deriv (by ring)
  contf1 := (h.contf1.comp continuous_neg).neg
  bounded w := h.bounded _
  finite := by have := h.finite.comp_neg; simpa using this

lemma contU (h : Setting U U1 U2 f f1 M) : Continuous U := continuous_iff_continuousAt.mpr fun w => (h.d1 w).continuousAt
lemma contU1 (h : Setting U U1 U2 f f1 M) : Continuous U1 := continuous_iff_continuousAt.mpr fun w => (h.d2 w).continuousAt
lemma contf (h : Setting U U1 U2 f f1 M) : Continuous f := continuous_iff_continuousAt.mpr fun w => (h.df w).continuousAt
lemma monoU1 (h : Setting U U1 U2 f f1 M) : StrictMono U1 :=
  strictMono_of_deriv_pos fun w => by rw [(h.d2 w).deriv]; exact h.pos w
lemma M_nonneg (h : Setting U U1 U2 f f1 M) : 0 ≤ M := (abs_nonneg _).trans (h.bounded 0)

lemma dens_deriv (h : Setting U U1 U2 f f1 M) (w : ℝ) : HasDerivAt (fun w => exp (-U w)) (-U1 w * exp (-U w)) w :=
  ((h.d1 w).fun_neg.exp).congr_deriv (by ring)

/-- The density goes to 0 on the right. -/
lemma dens_top (h : Setting U U1 U2 f f1 M) : Tendsto (fun w => exp (-U w)) atTop (𝓝 0) := by
  obtain ⟨a, ha⟩ := h.high
  -- `U` is above a line that rises
  have h1 : ∀ w, a ≤ w → U a + U1 a * (w - a) ≤ U w := by
    intro w hw
    have h2 := (convex_Ici a).mul_sub_le_image_sub_of_le_deriv h.contU.continuousOn
      (fun x _ => (h.d1 x).differentiableAt.differentiableWithinAt) (C := U1 a) (fun x hx => by
        rw [interior_Ici] at hx; rw [(h.d1 x).deriv]; exact (h.monoU1 hx).le) a (mem_Ici.mpr le_rfl) w hw hw
    linarith
  have h3 : Tendsto (fun w => U a + U1 a * (w - a)) atTop atTop :=
    tendsto_atTop_add_const_left _ _ ((tendsto_atTop_add_const_right _ _ tendsto_id).const_mul_atTop ha)
  have h4 : Tendsto U atTop atTop :=
    tendsto_atTop_mono' _ (by filter_upwards [eventually_ge_atTop a] with w hw using h1 w hw) h3
  exact tendsto_exp_atBot.comp (tendsto_neg_atTop_atBot.comp h4)

/-- The part of the density beyond `w` is at most the density at `w` over its slope there. -/
lemma tail_le (h : Setting U U1 U2 f f1 M) {w : ℝ} (hw : 0 < U1 w) :
    ∫ x in Ioi w, exp (-U x) ≤ exp (-U w) / U1 w := by
  -- `U1 x e^(-U x)` has the integral `e^(-U w)`
  have h1 : IntegrableOn (fun x => U1 x * exp (-U x)) (Ioi w) := by
    refine integrableOn_Ioi_deriv_of_nonneg' (g := fun x => -exp (-U x)) (fun x _ => ?_) (fun x hx => ?_)
      (by simpa using h.dens_top.neg)
    · exact ((h.dens_deriv x).neg).congr_deriv (by ring)
    · exact mul_nonneg (hw.trans (h.monoU1 hx)).le (exp_pos _).le
  have h2 : ∫ x in Ioi w, U1 x * exp (-U x) = exp (-U w) := by
    have := integral_Ioi_of_hasDerivAt_of_tendsto' (f := fun x => -exp (-U x)) (a := w) (m := 0)
      (fun x _ => ((h.dens_deriv x).neg).congr_deriv (by ring : -(-U1 x * exp (-U x)) = U1 x * exp (-U x))) h1
      (by simpa using h.dens_top.neg)
    rw [this]; ring
  rw [le_div_iff₀ hw, mul_comm, ← integral_const_mul]
  rw [← h2]
  refine setIntegral_mono_on (h.whole.integrableOn.const_mul _) h1 measurableSet_Ioi fun x hx => ?_
  exact mul_le_mul_of_nonneg_right (h.monoU1 hx).le (exp_pos _).le

/-- the part of `(f - m) e^(-U)` until `w` -/
noncomputable def part (U f : ℝ → ℝ) (m w : ℝ) : ℝ := ∫ x in Iic w, (f x - m) * exp (-U x)

section centred
variable (h : Setting U U1 U2 f f1 M) {m : ℝ}
include h

lemma int_dens_mul {g : ℝ → ℝ} (hg : Continuous g) {C : ℝ} (hC : ∀ w, |g w| ≤ C) :
    Integrable fun w => g w * exp (-U w) :=
  h.whole.bdd_mul hg.aestronglyMeasurable (Eventually.of_forall hC)

lemma int_f (m : ℝ) : Integrable fun w => (f w - m) * exp (-U w) :=
  h.int_dens_mul (h.contf.sub continuous_const) (C := M + |m|) fun w =>
    (abs_sub _ _).trans (by have := h.bounded w; linarith)

lemma part_deriv (m w : ℝ) : HasDerivAt (part U f m) ((f w - m) * exp (-U w)) w := by
  have hc : Continuous fun x => (f x - m) * exp (-U x) :=
    (h.contf.sub continuous_const).mul (continuous_exp.comp h.contU.neg)
  have e : part U f m = fun w => (∫ x in Iic 0, (f x - m) * exp (-U x)) + ∫ x in (0 : ℝ)..w, (f x - m) * exp (-U x) := by
    funext w
    rw [part, ← intervalIntegral.integral_Iic_sub_Iic (h.int_f m).integrableOn (h.int_f m).integrableOn]; ring
  rw [e]
  exact (intervalIntegral.integral_hasDerivAt_right (hc.intervalIntegrable _ _)
    (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt).const_add _

variable (hm : ∫ w, (f w - m) * exp (-U w) = 0)
include hm

lemma part_eq (w : ℝ) : part U f m w = -∫ x in Ioi w, (f x - m) * exp (-U x) := by
  have := intervalIntegral.integral_Iic_add_Ioi (b := w) (h.int_f m).integrableOn (h.int_f m).integrableOn
  rw [hm] at this; rw [part]; linarith

/-- On the right the part is held by the density over its slope. -/
lemma part_le {w : ℝ} (hw : 0 < U1 w) : |part U f m w| ≤ (M + |m|) * (exp (-U w) / U1 w) := by
  rw [h.part_eq hm, abs_neg]
  have h1 : |∫ x in Ioi w, (f x - m) * exp (-U x)| ≤ ∫ x in Ioi w, (M + |m|) * exp (-U x) := by
    rw [← norm_eq_abs]
    refine norm_integral_le_of_norm_le (h.whole.integrableOn.const_mul _) (Eventually.of_forall fun x => ?_)
    rw [norm_mul, norm_eq_abs, norm_of_nonneg (exp_pos _).le]
    have := h.bounded x
    gcongr
    exact (abs_sub _ _).trans (by linarith)
  refine h1.trans ?_
  rw [integral_const_mul]
  have : 0 ≤ M + |m| := add_nonneg h.M_nonneg (abs_nonneg _)
  exact mul_le_mul_of_nonneg_left (h.tail_le hw) this

/-- what is left at the right end of the first integral by parts -/
lemma end_one : Tendsto (fun w => (f w - m) * part U f m w) atTop (𝓝 0) := by
  obtain ⟨a, ha⟩ := h.high
  have hb : Tendsto (fun w => (M + |m|) * ((M + |m|) * (exp (-U w) / U1 a))) atTop (𝓝 0) := by
    simpa using (((h.dens_top).div_const (U1 a)).const_mul (M + |m|)).const_mul (M + |m|)
  refine squeeze_zero_norm' ?_ hb
  have hC : 0 ≤ M + |m| := add_nonneg h.M_nonneg (abs_nonneg _)
  filter_upwards [eventually_ge_atTop a] with w hw
  have h1 : U1 a ≤ U1 w := h.monoU1.monotone hw
  have h2 := h.part_le hm (ha.trans_le h1)
  rw [norm_mul, norm_eq_abs, norm_eq_abs]
  have h3 : |f w - m| ≤ M + |m| := (abs_sub _ _).trans (by have := h.bounded w; linarith)
  refine mul_le_mul h3 (h2.trans ?_) (abs_nonneg _) hC
  gcongr

/-- and of the second -/
lemma end_two : Tendsto (fun w => part U f m w ^ 2 * U1 w * exp (U w)) atTop (𝓝 0) := by
  obtain ⟨a, ha⟩ := h.high
  have hb : Tendsto (fun w => (M + |m|) ^ 2 * (exp (-U w) / U1 a)) atTop (𝓝 0) := by
    simpa using ((h.dens_top).div_const (U1 a)).const_mul ((M + |m|) ^ 2)
  refine squeeze_zero' ?_ ?_ hb
  · filter_upwards [eventually_ge_atTop a] with w hw
    have := ha.trans_le (h.monoU1.monotone hw)
    positivity
  · filter_upwards [eventually_ge_atTop a] with w hw
    have h1 : U1 a ≤ U1 w := h.monoU1.monotone hw
    have h0 := ha.trans_le h1
    have h2 := h.part_le hm h0
    have h3 : part U f m w ^ 2 ≤ ((M + |m|) * (exp (-U w) / U1 w)) ^ 2 := by
      rw [← sq_abs]; exact pow_le_pow_left₀ (abs_nonneg _) h2 2
    have h4 : exp (-U w) * exp (U w) = 1 := by rw [← exp_add, neg_add_cancel, exp_zero]
    calc part U f m w ^ 2 * U1 w * exp (U w) ≤ ((M + |m|) * (exp (-U w) / U1 w)) ^ 2 * U1 w * exp (U w) := by gcongr
      _ = (M + |m|) ^ 2 * (exp (-U w) / U1 w) * (exp (-U w) * exp (U w)) := by field_simp
      _ ≤ (M + |m|) ^ 2 * (exp (-U w) / U1 a) := by rw [h4, mul_one]; gcongr

end centred

/-- The part from the other side is the same but for its sign. -/
lemma part_mirror (h : Setting U U1 U2 f f1 M) {m : ℝ} (hm : ∫ w, (f w - m) * exp (-U w) = 0) (w : ℝ) :
    part (fun w => U (-w)) (fun w => f (-w)) m w = -part U f m (-w) := by
  rw [h.part_eq hm, neg_neg, part, ← integral_comp_neg_Iic]

/-- **Lemma D** of cox.rst: the variance of `f` is at most the mean of `f'² / U''`. Both are written without the number that
makes `e^(-U)` a density; `m` is the mean of `f`. -/
theorem cox_variance (h : Setting U U1 U2 f f1 M) {m : ℝ} (hm : ∫ w, (f w - m) * exp (-U w) = 0) :
    ∫ w, (f w - m) ^ 2 * exp (-U w) ≤ ∫ w, f1 w ^ 2 / U2 w * exp (-U w) := by
  have hm' : ∫ w, (f (-w) - m) * exp (-U (-w)) = 0 := by
    rw [integral_neg_eq_self (fun w => (f w - m) * exp (-U w))]; exact hm
  set A := part U f m with hA
  have contA : Continuous A := continuous_iff_continuousAt.mpr fun w => (h.part_deriv m w).continuousAt
  have contE : Continuous fun w => exp (-U w) := continuous_exp.comp h.contU.neg
  -- the ends on the left, by the mirror
  have e1 := h.end_one hm
  have e2 := h.end_two hm
  have e1' : Tendsto (fun w => (f w - m) * A w) atBot (𝓝 0) := by
    have := ((h.mirror).end_one hm').comp tendsto_neg_atBot_atTop
    simp only [h.part_mirror hm] at this
    have h2 := this.neg
    simp only [neg_zero] at h2
    refine h2.congr fun w => ?_
    simp only [Function.comp, neg_neg, hA]; ring
  have e2' : Tendsto (fun w => A w ^ 2 * U1 w * exp (U w)) atBot (𝓝 0) := by
    have := ((h.mirror).end_two hm').comp tendsto_neg_atBot_atTop
    simp only [h.part_mirror hm] at this
    have h2 := this.neg
    simp only [neg_zero] at h2
    refine h2.congr fun w => ?_
    simp only [Function.comp, neg_neg, hA]; ring
  have iV : Integrable fun w => (f w - m) ^ 2 * exp (-U w) := by
    refine h.int_dens_mul ((h.contf.sub continuous_const).pow 2) (C := (M + |m|) ^ 2) fun w => ?_
    rw [abs_pow]
    exact pow_le_pow_left₀ (abs_nonneg _) ((abs_sub _ _).trans (by have := h.bounded w; linarith)) 2
  -- the function whose slope is compared with both sides
  let B : ℝ → ℝ := fun w => 2 * ((f w - m) * A w) + A w ^ 2 * U1 w * exp (U w)
  have hB : ∀ w, HasDerivAt B (2 * (f1 w * A w + (f w - m) * ((f w - m) * exp (-U w))) +
      ((2 * A w * ((f w - m) * exp (-U w)) * U1 w + A w ^ 2 * U2 w) * exp (U w) +
        A w ^ 2 * U1 w * (U1 w * exp (U w)))) w := by
    intro w
    have hAd := h.part_deriv m w
    have h1 := (((h.df w).sub_const m).mul hAd).const_mul 2
    have h2 := ((hAd.pow 2).mul (h.d2 w)).mul ((h.d1 w).exp)
    refine (h1.add h2).congr_deriv ?_
    simp only [Pi.pow_apply, Pi.mul_apply]; push_cast; ring
  have key : ∀ w, (f w - m) ^ 2 * exp (-U w) - f1 w ^ 2 / U2 w * exp (-U w) ≤
      2 * (f1 w * A w + (f w - m) * ((f w - m) * exp (-U w))) +
      ((2 * A w * ((f w - m) * exp (-U w)) * U1 w + A w ^ 2 * U2 w) * exp (U w) +
        A w ^ 2 * U1 w * (U1 w * exp (U w))) := by
    intro w
    have hp := h.pos w
    have h1 : exp (-U w) = (exp (U w))⁻¹ := exp_neg _
    have hs : 0 < exp (U w) := exp_pos _
    rw [h1]
    set σ := exp (U w)
    -- the difference is two squares
    have h2 : 2 * (f1 w * A w + (f w - m) * ((f w - m) * σ⁻¹)) +
        ((2 * A w * ((f w - m) * σ⁻¹) * U1 w + A w ^ 2 * U2 w) * σ + A w ^ 2 * U1 w * (U1 w * σ)) -
        ((f w - m) ^ 2 * σ⁻¹ - f1 w ^ 2 / U2 w * σ⁻¹) =
        U2 w * σ * (A w + f1 w * σ⁻¹ / U2 w) ^ 2 + σ * ((f w - m) * σ⁻¹ + A w * U1 w) ^ 2 := by
      field_simp; ring
    have h3 : 0 ≤ U2 w * σ * (A w + f1 w * σ⁻¹ / U2 w) ^ 2 + σ * ((f w - m) * σ⁻¹ + A w * U1 w) ^ 2 := by positivity
    linarith
  -- integrate from `-R` to `R`
  have iq : Integrable fun w => (f w - m) ^ 2 * exp (-U w) - f1 w ^ 2 / U2 w * exp (-U w) := iV.sub h.finite
  have cf := h.contf
  have c1 := h.contf1
  have cU := h.contU
  have cU1 := h.contU1
  have cU2 := h.cont2
  have step : ∀ R : ℝ, 0 ≤ R → ∫ w in (-R)..R, ((f w - m) ^ 2 * exp (-U w) - f1 w ^ 2 / U2 w * exp (-U w)) ≤
      B R - B (-R) := by
    intro R hR
    rw [← intervalIntegral.integral_eq_sub_of_hasDerivAt (fun w _ => hB w)
      (Continuous.intervalIntegrable (by fun_prop) _ _)]
    exact intervalIntegral.integral_mono_on (by linarith) iq.intervalIntegrable
      (Continuous.intervalIntegrable (by fun_prop) _ _) fun w _ => key w
  have lim1 := intervalIntegral_tendsto_integral iq tendsto_neg_atTop_atBot tendsto_id
  have lim2 : Tendsto (fun R => B R - B (-R)) atTop (𝓝 0) := by
    have h1 : Tendsto B atTop (𝓝 0) := by simpa using (e1.const_mul 2).add e2
    have h2 : Tendsto B atBot (𝓝 0) := by simpa using (e1'.const_mul 2).add e2'
    simpa using h1.sub (h2.comp tendsto_neg_atTop_atBot)
  have h4 := le_of_tendsto_of_tendsto lim1 lim2 (by
    filter_upwards [eventually_ge_atTop 0] with R hR using step R hR)
  rw [integral_sub iV h.finite] at h4
  linarith

end Setting

end Surpyval.CoxVariance

#print axioms Surpyval.CoxVariance.Setting.cox_variance
