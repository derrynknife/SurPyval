import SurpyvalProofs.LateMeasureSteps

/-!
# When there is a root, for any time under watch

In the setting of `LateMeasure.lean`. With units watched from the start (`Tail`) there is a shape above 0 at which the mean under the weights `exp (b t)` is `g` exactly if `g < M`, where `M` is the last moment under watch (`root_tail`).
With all of the time under watch between two ends there is one among all numbers exactly if `g` is strictly between them, and it is above 0 exactly if the plain mean is below `g` (`root_within`, `root_within_pos`).
-/

open Real Set Filter Topology MeasureTheory ProbabilityTheory

namespace Surpyval.LateMeasure

variable {μ : Measure ℝ} {c0 : ENNReal} {al M : ℝ} {I : Set ℝ}

lemma Watched.exp_int (H : Watched μ I) {b : ℝ} (hb : b ∈ I) : Integrable (fun x : ℝ => exp (b * x)) μ := by
  have := integrable_pow (X := fun x : ℝ => x) (H.int b hb) 0
  simpa using this

lemma Watched.lin_int (H : Watched μ I) (g : ℝ) {b : ℝ} (hb : b ∈ I) : Integrable (fun x : ℝ => (x - g) * exp (b * x)) μ := by
  have h1 := integrable_pow (X := fun x : ℝ => x) (H.int b hb) 1
  refine (h1.sub ((H.exp_int hb).const_mul g)).congr (Eventually.of_forall fun x => ?_)
  simp only [Pi.sub_apply, pow_one]; ring

lemma whole_off (H : Watched μ I) (g : ℝ) {b : ℝ} (hb : b ∈ I) : ∫ x, (x - g) * exp (b * x) ∂μ = whole μ b * off μ g b := by
  have h1 := integrable_pow (X := fun x : ℝ => x) (H.int b hb) 1
  have p := (whole_pos H hb).ne'
  have e : ∫ x, (x - g) * exp (b * x) ∂μ = tiltInt μ (fun x => x) 1 b - g * whole μ b := by
    unfold whole tiltInt
    rw [← integral_const_mul, ← integral_sub h1 ((integrable_pow (X := fun x : ℝ => x) (H.int b hb) 0).const_mul g)]
    refine integral_congr_ae (Eventually.of_forall fun x => ?_)
    simp only [pow_one, pow_zero]; ring
  rw [e]; unfold off tiltMean
  change _ = whole μ b * (_ / whole μ b - g)
  field_simp

section Tails

variable (h : Tail μ c0 al M) (g : ℝ)

include h

lemma Tail.aeM : ∀ᵐ x ∂μ, x ≤ M := ae_iff.mpr (by simp only [not_le]; exact h.above)

lemma Tail.mean_lt {b : ℝ} (hb : 0 < b) : off μ M b < 0 := by
  have H := h.watched
  have nn : ∀ c, 0 < c → off μ M c ≤ 0 := fun c hc => by
    have p := whole_pos H (show c ∈ Set.Ioi 0 from hc)
    have k : ∫ x, (x - M) * exp (c * x) ∂μ ≤ 0 := integral_nonpos_of_ae (h.aeM.mono fun x hx => mul_nonpos_of_nonpos_of_nonneg (by linarith) (exp_pos _).le)
    rw [whole_off H M hc] at k
    by_contra hn
    exact absurd k (not_le.mpr (mul_pos p (not_le.mp hn)))
  exact (off_mono H M hb (show b + 1 ∈ Set.Ioi 0 from by show (0:ℝ) < b + 1; linarith) (lt_add_one b)).trans_le (nn _ (by linarith))

/-- For large shapes the mean is above any `g` after which something was watched. -/
lemma Tail.far (hM : ∀ a, a < M → μ (Set.Ioi a) ≠ 0) (hg : g < M) : ∃ b, 0 < b ∧ 0 ≤ off μ g b := by
  have H := h.watched
  set M' := (g + M) / 2 with hM'
  have g1 : g < M' := by rw [hM']; linarith
  have g2 : M' < M := by rw [hM']; linarith
  -- the weight after `M'`
  have w0 := hM M' g2
  have wt : μ (Set.Ioi M') ≠ ⊤ := by
    intro ht
    have i1 := (H.exp_int (Set.mem_Ioi.mpr (one_pos (α := ℝ)))).integrableOn (s := Set.Ioi M')
    have i2 : IntegrableOn (fun _ : ℝ => exp (min (1 * M') 0)) (Set.Ioi M') μ := by
      refine Integrable.mono i1 aestronglyMeasurable_const ((ae_restrict_mem measurableSet_Ioi).mono fun x hx => ?_)
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_exp, abs_exp]
      exact exp_le_exp.mpr ((min_le_left _ _).trans (mul_le_mul_of_nonneg_left (le_of_lt hx) one_pos.le))
    rw [integrableOn_const_iff] at i2
    rcases i2 with i2 | i2
    · exact exp_ne_zero _ (enorm_eq_zero.mp i2)
    · exact i2.ne ht
  set w := (μ (Set.Ioi M')).toReal with hw
  have wpos : 0 < w := ENNReal.toReal_pos w0 wt
  set C := ∫ x in Set.Iic g, (g - x) * exp (x - M') ∂μ with hC
  have intC : IntegrableOn (fun x : ℝ => (g - x) * exp (x - M')) (Set.Iic g) μ := by
    have := ((H.lin_int g (Set.mem_Ioi.mpr (one_pos (α := ℝ)))).const_mul (-exp (-M'))).integrableOn (s := Set.Iic g)
    refine this.congr (Eventually.of_forall fun x => ?_)
    have : exp (x - M') = exp (-M') * exp (1 * x) := by rw [← exp_add]; congr 1; ring
    simp only [this]; ring
  have C0 : 0 ≤ C := setIntegral_nonneg measurableSet_Iic fun x hx => mul_nonneg (sub_nonneg.mpr hx) (exp_pos _).le
  -- a shape so large that what came before `g` counts for less
  obtain ⟨s, hs0, hs⟩ : ∃ s : ℝ, 0 ≤ s ∧ C * exp (-(s * (M' - g))) ≤ (M' - g) * w := by
    have l : Tendsto (fun s : ℝ => C * exp (-(s * (M' - g)))) atTop (𝓝 (C * 0)) := by
      refine (tendsto_exp_neg_atTop_nhds_zero.comp (tendsto_id.atTop_mul_const (sub_pos.mpr g1))).const_mul C
    rw [mul_zero] at l
    obtain ⟨s, h1, h2⟩ := ((l.eventually (gt_mem_nhds (mul_pos (sub_pos.mpr g1) wpos))).and (eventually_ge_atTop 0)).exists
    exact ⟨s, h2, h1.le⟩
  set b := s + 1 with hbd
  have hb : 0 < b := by linarith
  have mb : b ∈ Set.Ioi (0:ℝ) := hb
  refine ⟨b, hb, ?_⟩
  have p := whole_pos H mb
  have int := H.lin_int g mb
  have int' : Integrable (fun x : ℝ => exp (-(b * M')) * ((x - g) * exp (b * x))) μ := int.const_mul _
  have key : 0 ≤ ∫ x, exp (-(b * M')) * ((x - g) * exp (b * x)) ∂μ := by
    have split := integral_add_compl (measurableSet_Iic (a := g)) int'
    rw [Set.compl_Iic] at split
    have low : -(C * exp (-(s * (M' - g)))) ≤ ∫ x in Set.Iic g, exp (-(b * M')) * ((x - g) * exp (b * x)) ∂μ := by
      rw [hC, ← integral_mul_const, ← integral_neg]
      refine setIntegral_mono_on (intC.mul_const _).neg int'.integrableOn measurableSet_Iic fun x hx => ?_
      have hx : x ≤ g := hx
      have e : exp (-(b * M')) * exp (b * x) ≤ exp (x - M') * exp (-(s * (M' - g))) := by
        rw [← exp_add, ← exp_add, exp_le_exp, hbd]
        have := mul_nonneg hs0 (sub_nonneg.mpr hx)
        linarith
      have := mul_le_mul_of_nonneg_left e (sub_nonneg.mpr hx)
      linarith
    have high : (M' - g) * w ≤ ∫ x in Set.Ioi g, exp (-(b * M')) * ((x - g) * exp (b * x)) ∂μ := by
      have sub : ∫ x in Set.Ioi M', exp (-(b * M')) * ((x - g) * exp (b * x)) ∂μ ≤ ∫ x in Set.Ioi g, exp (-(b * M')) * ((x - g) * exp (b * x)) ∂μ := by
        refine setIntegral_mono_set int'.integrableOn ((ae_restrict_mem measurableSet_Ioi).mono fun x hx => ?_) (Eventually.of_forall (Set.Ioi_subset_Ioi g1.le))
        have hx : g < x := hx
        exact mul_nonneg (exp_pos _).le (mul_nonneg (by linarith) (exp_pos _).le)
      refine le_trans ?_ sub
      have c : ∫ _ in Set.Ioi M', (M' - g) ∂μ = (M' - g) * w := by
        rw [setIntegral_const, smul_eq_mul, mul_comm]; rfl
      rw [← c]
      refine setIntegral_mono_on (integrableOn_const wt) int'.integrableOn measurableSet_Ioi fun x hx => ?_
      have hx : M' < x := hx
      have e : 1 ≤ exp (-(b * M')) * exp (b * x) := by
        rw [← exp_add, ← exp_zero]; refine exp_le_exp.mpr ?_
        have := mul_le_mul_of_nonneg_left hx.le hb.le
        linarith
      have := mul_le_mul_of_nonneg_left e (show 0 ≤ x - g by linarith)
      linarith
    linarith
  rw [integral_const_mul, whole_off H g (b := b) mb] at key
  by_contra hn
  have := mul_pos (exp_pos (-(b * M'))) (mul_pos p (neg_pos.mpr (not_le.mp hn)))
  linarith

/-- For small shapes it is below any `g`. -/
lemma Tail.small : ∃ b, 0 < b ∧ off μ g b ≤ 0 := by
  have H := h.watched
  set a := min al (g - 1) with ha
  have a1 : a ≤ al := min_le_left _ _
  have a2 : a ≤ g - 1 := min_le_right _ _
  have c1 : 0 < c0.toReal := ENNReal.toReal_pos h.pos h.fin
  -- the rest is bounded
  have fin : μ (Set.Ici a) ≠ ⊤ := by
    intro ht
    have i1 := (H.exp_int (Set.mem_Ioi.mpr (one_pos (α := ℝ)))).integrableOn (s := Set.Ici a)
    have i2 : IntegrableOn (fun _ : ℝ => exp (1 * a)) (Set.Ici a) μ := by
      refine Integrable.mono i1 aestronglyMeasurable_const ((ae_restrict_mem measurableSet_Ici).mono fun x hx => ?_)
      rw [Real.norm_eq_abs, Real.norm_eq_abs, abs_exp, abs_exp]
      exact exp_le_exp.mpr (mul_le_mul_of_nonneg_left hx one_pos.le)
    rw [integrableOn_const_iff] at i2
    rcases i2 with i2 | i2
    · exact exp_ne_zero _ (enorm_eq_zero.mp i2)
    · exact i2.ne ht
  set W := (μ (Set.Ici a)).toReal with hW
  set K := |M - g| * exp |M| * W with hK
  have K0 : 0 ≤ K := by positivity
  set b := min 1 (c0.toReal * exp (-|a|) / (K + 1)) with hbd
  have q0 : 0 < c0.toReal * exp (-|a|) / (K + 1) := by positivity
  have hb : 0 < b := lt_min one_pos q0
  have b1 : b ≤ 1 := min_le_left _ _
  have mb : b ∈ Set.Ioi (0:ℝ) := hb
  refine ⟨b, hb, ?_⟩
  have p := whole_pos H mb
  have int := H.lin_int g mb
  have key : ∫ x, (x - g) * exp (b * x) ∂μ ≤ 0 := by
    have split := integral_add_compl (measurableSet_Iio (a := a)) int
    rw [Set.compl_Iio] at split
    have low : ∫ x in Set.Iio a, (x - g) * exp (b * x) ∂μ ≤ -(c0.toReal * (exp (b * a) / b)) := by
      rw [← integral_exp_mul_Iic hb a, ← tail_set h.even a1, ← integral_neg]
      refine setIntegral_mono_on int.integrableOn (H.exp_int mb).integrableOn.neg measurableSet_Iio fun x hx => ?_
      have hx : x < a := hx
      have := mul_le_mul_of_nonneg_right (show x - g ≤ -1 by linarith) (exp_pos (b * x)).le
      linarith
    have high : ∫ x in Set.Ici a, (x - g) * exp (b * x) ∂μ ≤ K := by
      have c : ∫ _ in Set.Ici a, |M - g| * exp |M| ∂μ = K := by rw [setIntegral_const, smul_eq_mul, mul_comm]; rfl
      rw [← c]
      refine integral_mono_ae int.integrableOn (integrableOn_const fin) (ae_restrict_of_ae (h.aeM.mono fun x hx => ?_))
      have e1 : exp (b * x) ≤ exp |M| := by
        refine exp_le_exp.mpr ((mul_le_mul_of_nonneg_left hx hb.le).trans ((mul_le_mul_of_nonneg_left (le_abs_self M) hb.le).trans ?_))
        exact mul_le_of_le_one_left (abs_nonneg M) b1
      have e2 : x - g ≤ |M - g| := (by linarith : x - g ≤ M - g).trans (le_abs_self _)
      exact (mul_le_mul_of_nonneg_right e2 (exp_pos _).le).trans (mul_le_mul_of_nonneg_left e1 (abs_nonneg _))
    have e3 : exp (-|a|) ≤ exp (b * a) := by
      refine exp_le_exp.mpr ?_
      have := mul_le_mul_of_nonneg_left (neg_abs_le a) hb.le
      have := mul_le_of_le_one_left (abs_nonneg a) b1
      linarith
    have e4 : K + 1 ≤ c0.toReal * (exp (b * a) / b) := by
      rw [← mul_div_assoc, le_div_iff₀ hb]
      have : b ≤ c0.toReal * exp (-|a|) / (K + 1) := min_le_right _ _
      rw [le_div_iff₀ (by linarith)] at this
      have := mul_le_mul_of_nonneg_left e3 c1.le
      linarith
    linarith
  rw [whole_off H g (b := b) mb] at key
  by_contra hn
  exact absurd key (not_le.mpr (mul_pos p (not_le.mp hn)))

/-- **There is a root above 0 exactly if** `g` is before the last moment under watch. -/
theorem root_tail (hM : ∀ a, a < M → μ (Set.Ioi a) ≠ 0) : (∃ b, 0 < b ∧ off μ g b = 0) ↔ g < M := by
  constructor
  · rintro ⟨b, hb, h0⟩
    have := h.mean_lt hb
    unfold off at this h0; linarith
  · intro hg
    obtain ⟨b2, p2, h2⟩ := h.far g hM hg
    obtain ⟨b1, p1, h1⟩ := h.small g
    have cts : ContinuousOn (off μ g) (Set.Ioi 0) := fun b hb => (off_deriv h.watched g hb).continuousAt.continuousWithinAt
    obtain ⟨b, hb, h0⟩ := (convex_Ioi (0:ℝ)).isPreconnected.intermediate_value (show b1 ∈ Set.Ioi 0 from p1) (show b2 ∈ Set.Ioi 0 from p2) cts ⟨h1, h2⟩
    exact ⟨b, hb, h0⟩

end Tails

section Insides

variable (h : Inside μ al M) (g : ℝ)

include h

/-- **There is a root exactly if** `g` is strictly between the first and the last moment under watch. -/
theorem root_within (hal : ∀ a, al < a → ¬∀ᵐ x ∂μ, a ≤ x) (hM : ∀ a, a < M → ¬∀ᵐ x ∂μ, x ≤ a) : (∃ b, off μ g b = 0) ↔ al < g ∧ g < M := by
  have := h.fin
  rw [← bounded_root_iff aemeasurable_id h.low h.high h.var hal hM g]
  exact exists_congr fun b => sub_eq_zero

/-- It is above 0 exactly if the plain mean is below `g`, and at least `4 |F 0| / R ^ 2` from 0. -/
theorem root_within_pos {b : ℝ} (h0 : off μ g b = 0) : (0 < b ↔ off μ g 0 < 0) ∧ 4 * |off μ g 0| / (M - al) ^ 2 ≤ |b| := by
  have := h.fin
  obtain ⟨k1, -, k3⟩ := bounded_root_place aemeasurable_id h.low h.high h.var (sub_eq_zero.mp h0)
  exact ⟨k1.trans sub_neg.symm, k3⟩

end Insides

end Surpyval.LateMeasure

#print axioms Surpyval.LateMeasure.root_tail
#print axioms Surpyval.LateMeasure.root_within
#print axioms Surpyval.LateMeasure.root_within_pos
