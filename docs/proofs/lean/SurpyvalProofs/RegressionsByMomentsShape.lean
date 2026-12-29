import SurpyvalProofs.Definitions
import SurpyvalProofs.RegressionsByMomentsOneAnswer

/-!
# The shape of a Weibull regression by moments

Theorem 4 of `docs/proofs/regressions_by_moments.rst`. That the equation of the shape has one root is
Theorem 1 of `docs/proofs/direct_moments_and_spacings.rst`; it is proven here by the product of the gamma
function. The five steps of that theorem are a hypothesis here (`FiveSteps`), which `RegressionsByMomentsFilled.lean` fills.
-/

open Real Set Filter Topology MeasureTheory Surpyval
open Surpyval.RegressionsByMomentsOneAnswer

namespace Surpyval.RegressionsByMomentsShape

/-- `G(t) = log Γ(1 + 2t) - 2 log Γ(1 + t)`, with `t` one over the shape. -/
noncomputable def spread (t : ℝ) : ℝ := log (Gamma (1 + 2 * t)) - 2 * log (Gamma (1 + t))

/-- The log of one factor of the product `Γ(1 + 2t) / Γ(1 + t)² = ∏ (1 + t² / (n (n + 2t)))`. -/
noncomputable def factor (m : ℕ) (t : ℝ) : ℝ :=
  log (1 + t ^ 2 / ((1 + (m : ℝ)) * (1 + m + 2 * t)))

lemma factor_mono (m : ℕ) {s t : ℝ} (hs : 0 ≤ s) (h : s < t) : factor m s < factor m t := by
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  have ht : 0 < t := hs.trans_lt h
  refine log_lt_log (by positivity) ?_
  gcongr 1 + ?_
  rw [div_lt_div_iff₀ (by positivity) (by positivity)]
  have h1 : s ^ 2 * (1 + m + 2 * t) < t ^ 2 * (1 + m + 2 * s) := by
    have h2 : 0 < (t - s) * ((1 + m) * (t + s) + 2 * s * t) :=
      mul_pos (sub_pos.mpr h) (by positivity)
    nlinarith
  have h3 : (0 : ℝ) < 1 + m := by positivity
  nlinarith

lemma factor_eq (m : ℕ) {t : ℝ} (ht : 0 ≤ t) :
    factor m t = 2 * log (1 + t + m) - log (1 + 2 * t + m) - log (1 + m) := by
  have hm : (0 : ℝ) ≤ m := Nat.cast_nonneg m
  have h1 : 1 + t ^ 2 / ((1 + (m : ℝ)) * (1 + m + 2 * t)) =
      (1 + t + m) ^ 2 / (1 + 2 * t + m) / (1 + m) := by field_simp; ring
  rw [factor, h1, log_div (by positivity) (by positivity), log_div (by positivity) (by positivity),
    log_pow]
  norm_num

lemma log_factorial_sum (n : ℕ) :
    log ((n + 1).factorial : ℝ) = ∑ m ∈ Finset.range (n + 1), log (1 + (m : ℝ)) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [Finset.sum_range_succ, ← ih, Nat.factorial_succ]
    push_cast
    rw [log_mul (by positivity) (by positivity)]
    ring_nf

lemma tendsto_factors {t : ℝ} (ht : 0 ≤ t) :
    Tendsto (fun n : ℕ => ∑ m ∈ Finset.range (n + 1), factor m t) atTop (𝓝 (spread t)) := by
  have h1 := (BohrMollerup.tendsto_log_gamma (x := 1 + 2 * t) (by positivity)).sub
    ((BohrMollerup.tendsto_log_gamma (x := 1 + t) (by positivity)).const_mul 2)
  have h2 : Tendsto (fun n : ℕ => log (1 + 1 / (n : ℝ))) atTop (𝓝 0) := by
    have h3 : Tendsto (fun n : ℕ => 1 + 1 / (n : ℝ)) atTop (𝓝 1) := by
      simpa using tendsto_one_div_atTop_nhds_zero_nat.const_add (1 : ℝ)
    have h4 := (continuousAt_log one_ne_zero).tendsto.comp h3
    rwa [log_one] at h4
  have h4 := h1.sub h2
  rw [sub_zero] at h4
  refine h4.congr' ?_
  filter_upwards [eventually_gt_atTop 0] with n hn
  have hn' : (0 : ℝ) < n := Nat.cast_pos.mpr hn
  have h5 : log (1 + 1 / (n : ℝ)) = log (n + 1) - log n := by
    rw [← log_div (by positivity) (by positivity)]; congr 1; field_simp
  have h6 := log_factorial_sum n
  rw [Nat.factorial_succ] at h6
  push_cast at h6
  rw [log_mul (by positivity) (by positivity)] at h6
  simp only [BohrMollerup.logGammaSeq]
  rw [h5, Finset.sum_congr rfl fun m _ => factor_eq m ht]
  simp only [Finset.sum_sub_distrib, ← Finset.mul_sum]
  linarith

lemma spread_gap {s t : ℝ} (hs : 0 ≤ s) (h : s < t) : factor 0 t - factor 0 s ≤ spread t - spread s := by
  refine ge_of_tendsto ((tendsto_factors (hs.trans h.le)).sub (tendsto_factors hs)) ?_
  refine Eventually.of_forall fun n => ?_
  rw [← Finset.sum_sub_distrib]
  exact Finset.single_le_sum (f := fun m => factor m t - factor m s)
    (fun m _ => (sub_pos.mpr (factor_mono m hs h)).le) (by simp)

lemma spread_strictMono : StrictMonoOn spread (Ici 0) := by
  intro s hs t _ h
  linarith [spread_gap hs h, factor_mono 0 hs h]

lemma spread_zero : spread 0 = 0 := by simp [spread]

lemma spread_continuousOn : ContinuousOn spread (Ici 0) := by
  intro t ht
  have ht' : 0 ≤ t := ht
  have h : ∀ a : ℝ, 0 < a → ContinuousAt (fun y => log (Gamma y)) a := fun a ha =>
    ((differentiableAt_Gamma fun m => by
      have : (0 : ℝ) ≤ m := Nat.cast_nonneg m
      linarith).continuousAt).log (Gamma_pos_of_pos ha).ne'
  have h1 : ContinuousAt (fun t : ℝ => log (Gamma (1 + 2 * t))) t :=
    ContinuousAt.comp (f := fun t : ℝ => 1 + 2 * t) (h _ (by positivity)) (by fun_prop)
  have h2 : ContinuousAt (fun t : ℝ => log (Gamma (1 + t))) t :=
    ContinuousAt.comp (f := fun t : ℝ => 1 + t) (h _ (by positivity)) (by fun_prop)
  exact (h1.sub (h2.const_mul 2)).continuousWithinAt

/-- The equation of the shape has exactly one root (Theorem 1 of direct_moments_and_spacings.rst, its first
sentence). -/
theorem moments_spread_root {c : ℝ} (hc : 0 < c) : ∃! t : ℝ, 0 < t ∧ spread t = c := by
  set T := 2 * exp c with hT
  have hTpos : 0 < T := by positivity
  have hbig : c ≤ spread T := by
    have h1 := spread_gap le_rfl hTpos
    have h2 : c ≤ factor 0 T := by
      rw [factor, le_log_iff_exp_le (by positivity)]
      have h3 : 1 ≤ exp c := one_le_exp hc.le
      have h4 : exp c - 1 ≤ T ^ 2 / ((1 + ((0 : ℕ) : ℝ)) * (1 + ((0 : ℕ) : ℝ) + 2 * T)) := by
        rw [le_div_iff₀ (by positivity)]; push_cast; rw [hT]; nlinarith
      linarith
    have h5 : factor 0 0 = 0 := by simp [factor]
    rw [spread_zero, h5] at h1; linarith
  obtain ⟨t, ht, htc⟩ := intermediate_value_Icc hTpos.le
    (spread_continuousOn.mono Icc_subset_Ici_self) ⟨by rw [spread_zero]; exact hc.le, hbig⟩
  have htpos : 0 < t := by
    rcases ht.1.eq_or_lt with h | h
    · rw [← h, spread_zero] at htc; linarith
    · exact h
  refine ⟨t, ⟨htpos, htc⟩, fun s hs => ?_⟩
  exact spread_strictMono.injOn (mem_Ici.mpr hs.1.le) (mem_Ici.mpr htpos.le) (hs.2.trans htc.symm)

/-! ## The mean and the variance of a Weibull -/

lemma dens_moment_form {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (k : ℕ) {x : ℝ} (hx : 0 < x) :
    x ^ k * dens alpha beta x = beta * alpha ^ (-beta) *
      (x ^ (beta - 1 + k) * exp (-alpha ^ (-beta) * x ^ beta)) := by
  rw [dens, div_rpow hx.le ha.le, div_rpow hx.le ha.le, rpow_add hx, rpow_natCast,
    rpow_sub_one ha.ne', rpow_neg ha.le]
  have := rpow_pos_of_pos ha beta
  rw [show -(x ^ beta / alpha ^ beta) = -(alpha ^ beta)⁻¹ * x ^ beta by field_simp]
  field_simp

lemma integrable_moment {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (k : ℕ) :
    IntegrableOn (fun x => x ^ k * dens alpha beta x) (Ioi 0) := by
  have h := (integrableOn_rpow_mul_exp_neg_mul_rpow (s := beta - 1 + k) (p := beta)
    (b := alpha ^ (-beta)) (by have : (0 : ℝ) ≤ k := Nat.cast_nonneg k; linarith) hb
    (rpow_pos_of_pos ha _)).const_mul (beta * alpha ^ (-beta))
  exact (integrableOn_congr_fun (fun x hx => dens_moment_form ha hb k hx) measurableSet_Ioi).mpr h

/-- The moment `k` of a Weibull is `α^k Γ(1 + k / β)`. -/
lemma weibull_moment {alpha beta : ℝ} (ha : 0 < alpha) (hb : 0 < beta) (k : ℕ) :
    ∫ x in Ioi 0, x ^ k * dens alpha beta x = alpha ^ k * Gamma (1 + k / beta) := by
  have hk : (0 : ℝ) ≤ k := Nat.cast_nonneg k
  rw [setIntegral_congr_fun measurableSet_Ioi fun x hx => dens_moment_form ha hb k hx,
    integral_const_mul, integral_rpow_mul_exp_neg_mul_rpow hb (by linarith) (rpow_pos_of_pos ha _),
    ← rpow_mul ha.le]
  have h1 : (beta - 1 + k + 1) / beta = 1 + k / beta := by field_simp; ring
  have h2 : -beta * (-(beta - 1 + k + 1) / beta) = beta + k := by field_simp; ring
  rw [h1, h2, rpow_add ha, rpow_natCast, rpow_neg ha.le]
  have := rpow_pos_of_pos ha beta
  field_simp

/-- The variance of `r` in the model: `r` is a Weibull with the shape `β` and the mean 1, so with the scale
`1 / Γ(1 + 1/β)`. -/
noncomputable def modelVariance (beta : ℝ) : ℝ :=
  ∫ r in Ioi 0, (r - 1) ^ 2 * dens (1 / Gamma (1 + 1 / beta)) beta r

/-- The law of `r` in the model has the mean 1. -/
theorem moments_model_mean {beta : ℝ} (hb : 0 < beta) :
    ∫ r in Ioi 0, r * dens (1 / Gamma (1 + 1 / beta)) beta r = 1 := by
  have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
  have h := weibull_moment (one_div_pos.mpr hG) hb 1
  simp only [pow_one, Nat.cast_one] at h
  rw [h]; field_simp

lemma modelVariance_eq {beta : ℝ} (hb : 0 < beta) :
    modelVariance beta = Gamma (1 + 2 / beta) / Gamma (1 + 1 / beta) ^ 2 - 1 := by
  have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
  have ha := one_div_pos.mpr hG
  have h0 := weibull_moment ha hb 0
  have h1 := weibull_moment ha hb 1
  have h2 := weibull_moment ha hb 2
  have i0 := integrable_moment ha hb 0
  have i1 := integrable_moment ha hb 1
  have i2 := integrable_moment ha hb 2
  have h3 : modelVariance beta = ∫ r in Ioi 0, (r ^ 2 * dens (1 / Gamma (1 + 1 / beta)) beta r -
      2 * (r ^ 1 * dens (1 / Gamma (1 + 1 / beta)) beta r)) +
      r ^ 0 * dens (1 / Gamma (1 + 1 / beta)) beta r := by
    unfold modelVariance; congr 1; funext r; ring
  have h4 := integral_add (i2.sub (i1.const_mul 2)) i0
  have h5 := integral_sub i2 (i1.const_mul 2)
  simp only [Pi.sub_apply] at h4
  rw [h3, h4, h5, integral_const_mul, h0, h1, h2]
  simp only [Nat.cast_zero, zero_div, add_zero, Gamma_one, Nat.cast_one, Nat.cast_ofNat]
  field_simp; ring

lemma modelVariance_iff {beta V : ℝ} (hb : 0 < beta) (hV : -1 < V) :
    modelVariance beta = V ↔
      log (1 + V) = log (Gamma (1 + 2 / beta)) - 2 * log (Gamma (1 + 1 / beta)) := by
  have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
  have hG2 : 0 < Gamma (1 + 2 / beta) := Gamma_pos_of_pos (by positivity)
  have h : log (Gamma (1 + 2 / beta)) - 2 * log (Gamma (1 + 1 / beta)) =
      log (Gamma (1 + 2 / beta) / Gamma (1 + 1 / beta) ^ 2) := by
    rw [log_div hG2.ne' (by positivity), log_pow]; norm_num
  rw [h, modelVariance_eq hb]
  constructor
  · rintro rfl; congr 1; ring
  · intro h1
    have := log_injOn_pos (mem_Ioi.mpr (by linarith)) (mem_Ioi.mpr (by positivity)) h1
    linarith

/-! ## Theorem 4 -/

variable {ι : Type*} [Fintype ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-- `V = Σ n (r - 1)² / N`, the variance of the ratios. -/
noncomputable def ratioVariance (n x : ι → ℝ) (z : ι → Fin p → ℝ) (theta : Fin (p + 1) → ℝ) : ℝ :=
  (∑ i, n i * (ratio x z theta i - 1) ^ 2) / ∑ i, n i

/-- The covariates explain every age: `log x = η` at every row for some coefficients. -/
def Explained (x : ι → ℝ) (z : ι → Fin p → ℝ) : Prop :=
  ∃ theta : Fin (p + 1) → ℝ, ∀ i, log (x i) = eta z theta i

lemma ratio_eq_one_iff (hx : ∀ i, 0 < x i) (theta : Fin (p + 1) → ℝ) (i : ι) :
    ratio x z theta i = 1 ↔ log (x i) = eta z theta i := by
  rw [ratio, exp_neg, ← div_eq_mul_inv, div_eq_one_iff_eq (exp_pos _).ne']
  constructor
  · intro h; rw [h, log_exp]
  · intro h; rw [← h, exp_log (hx i)]

lemma total_pos (hn : ∀ i, 0 < n i) (hR : FullRank z) : 0 < ∑ i, n i := by
  have : Nonempty ι := by
    by_contra hcon
    rw [not_nonempty_iff] at hcon
    have := hR (fun _ => 1) fun i => (hcon.false i).elim
    exact one_ne_zero (congrFun this 0)
  exact Finset.sum_pos (fun i _ => hn i) Finset.univ_nonempty

/-- **Theorem 4** of regressions_by_moments.rst: the mean of the ratios at the solution is 1. -/
theorem moments_ratio_mean (hn : ∀ i, 0 < n i) (hR : FullRank z) {best : Fin (p + 1) → ℝ}
    (hb : SolvesMoments n x z best) : (∑ i, n i * ratio x z best i) / ∑ i, n i = 1 := by
  rw [div_eq_one_iff_eq (total_pos hn hR).ne']
  have h := congrFun hb 0
  simp only [withOne, Finset.sum_apply, Pi.smul_apply, Fin.cons_zero, smul_eq_mul, mul_one, mul_sub,
    Finset.sum_sub_distrib, Pi.zero_apply] at h
  linarith

/-- **Theorem 4** of regressions_by_moments.rst: if `V > 0` there is exactly one shape for which the
variance of `r` in the model is `V`. -/
theorem moments_one_shape {V : ℝ} (hV : 0 < V) : ∃! beta : ℝ, 0 < beta ∧ modelVariance beta = V := by
  have key : ∀ beta : ℝ, 0 < beta → (modelVariance beta = V ↔ spread (1 / beta) = log (1 + V)) := by
    intro beta hb
    rw [modelVariance_iff hb (by linarith), spread, eq_comm, mul_one_div]
  obtain ⟨t, ⟨ht, htc⟩, huniq⟩ := moments_spread_root (log_pos (by linarith : (1 : ℝ) < 1 + V))
  refine ⟨1 / t, ⟨by positivity, (key _ (by positivity)).mpr (by rwa [one_div_one_div])⟩, ?_⟩
  rintro beta ⟨hb, hbV⟩
  have := huniq (1 / beta) ⟨by positivity, (key beta hb).mp hbV⟩
  rw [← this, one_div_one_div]

/-- **Theorem 4** of regressions_by_moments.rst: that shape is the one with
`log (1 + V) = log Γ(1 + 2/β) - 2 log Γ(1 + 1/β)`. -/
theorem moments_shape_equation {beta V : ℝ} (hb : 0 < beta) (hV : 0 < V) :
    modelVariance beta = V ↔
      log (1 + V) = log (Gamma (1 + 2 / beta)) - 2 * log (Gamma (1 + 1 / beta)) :=
  modelVariance_iff hb (by linarith)

/-- **Theorem 4** of regressions_by_moments.rst: `V = 0` exactly if the covariates explain every age. -/
theorem moments_no_variance_iff (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    ratioVariance n x z best = 0 ↔ Explained x z := by
  have hN := total_pos hn hR
  constructor
  · intro h
    rw [ratioVariance, div_eq_zero_iff, or_iff_left hN.ne',
      Finset.sum_eq_zero_iff_of_nonneg fun i _ => by have := hn i; positivity] at h
    refine ⟨best, fun i => (ratio_eq_one_iff hx best i).mp ?_⟩
    have h1 := h i (Finset.mem_univ i)
    rw [mul_eq_zero, or_iff_right (hn i).ne', sq_eq_zero_iff] at h1
    linarith
  · rintro ⟨theta, htheta⟩
    have h1 : ∀ i, ratio x z theta i = 1 := fun i => (ratio_eq_one_iff hx theta i).mpr (htheta i)
    have h2 : SolvesMoments n x z theta := by simp [SolvesMoments, h1]
    have h3 : best = theta := (moments_one_answer hn hx hR).unique hb h2
    simp [ratioVariance, h3, h1]

/-- **Theorem 4** of regressions_by_moments.rst: there is a shape exactly if the covariates do not explain
every age. -/
theorem moments_shape_iff (hn : ∀ i, 0 < n i) (hx : ∀ i, 0 < x i) (hR : FullRank z)
    {best : Fin (p + 1) → ℝ} (hb : SolvesMoments n x z best) :
    (∃ beta : ℝ, 0 < beta ∧ modelVariance beta = ratioVariance n x z best) ↔ ¬ Explained x z := by
  rw [← moments_no_variance_iff hn hx hR hb]
  constructor
  · rintro ⟨beta, hbeta, h⟩ h0
    rw [h0, modelVariance_iff hbeta (by norm_num), add_zero, log_one] at h
    have h1 := spread_strictMono (mem_Ici.mpr le_rfl) (mem_Ici.mpr (one_div_pos.mpr hbeta).le)
      (one_div_pos.mpr hbeta)
    rw [spread_zero, spread, mul_one_div] at h1
    linarith
  · intro h
    have h0 : 0 ≤ ratioVariance n x z best :=
      div_nonneg (Finset.sum_nonneg fun i _ => by have := hn i; positivity) (total_pos hn hR).le
    exact (moments_one_shape (lt_of_le_of_ne h0 (Ne.symm h))).exists

/-- One of Newton's steps for `√G(t) = √c`. -/
noncomputable def shapeStep (c t : ℝ) : ℝ :=
  t + 2 * √(spread t) * (√c - √(spread t)) / deriv spread t

/-- Where the steps for the shape start. -/
noncomputable def shapeStart (c : ℝ) : ℝ := max (√(6 * c) / π) (c / (2 * log 2))

/-- What Theorem 1 of direct_moments_and_spacings.rst says of its fifth step. -/
def FiveSteps : Prop :=
  ∀ c t : ℝ, 0 < c → 0 < t → spread t = c →
    0 ≤ 1 - (shapeStep c)^[5] (shapeStart c) / t ∧ 1 - (shapeStep c)^[5] (shapeStart c) / t ≤ 2.3e-17

/-- **Theorem 4** of regressions_by_moments.rst: five steps give the shape, by the page on moments and
spacings. -/
theorem moments_shape_five_steps (h : FiveSteps) {beta V : ℝ} (hb : 0 < beta) (hV : 0 < V)
    (hbV : modelVariance beta = V) :
    0 ≤ 1 - (shapeStep (log (1 + V)))^[5] (shapeStart (log (1 + V))) * beta ∧
      1 - (shapeStep (log (1 + V)))^[5] (shapeStart (log (1 + V))) * beta ≤ 2.3e-17 := by
  have h1 := h (log (1 + V)) (1 / beta) (log_pos (by linarith)) (by positivity)
    (by rw [spread, mul_one_div]; exact ((modelVariance_iff hb (by linarith)).mp hbV).symm)
  simpa [div_div_eq_mul_div] using h1

end Surpyval.RegressionsByMomentsShape

#print axioms Surpyval.RegressionsByMomentsShape.moments_ratio_mean
#print axioms Surpyval.RegressionsByMomentsShape.moments_model_mean
#print axioms Surpyval.RegressionsByMomentsShape.moments_one_shape
#print axioms Surpyval.RegressionsByMomentsShape.moments_shape_equation
#print axioms Surpyval.RegressionsByMomentsShape.moments_no_variance_iff
#print axioms Surpyval.RegressionsByMomentsShape.moments_shape_iff
#print axioms Surpyval.RegressionsByMomentsShape.moments_shape_five_steps
