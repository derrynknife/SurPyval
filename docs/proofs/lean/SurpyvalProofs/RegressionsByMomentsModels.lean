import SurpyvalProofs.RegressionsByMomentsSpacings

/-!
# Proportional hazards, and other units

Theorems 7 and 8 of `docs/proofs/regressions_by_moments.rst`. An answer is stated twice: by the parameters of
`WeibullAFT`, as SurPyval works it out, and by the law of the ages at given covariates alone, which is what it
means for `WeibullPH`. The two are shown to be the same.
-/

open Real Set Filter Topology MeasureTheory Matrix Surpyval
open Surpyval.RegressionsByMomentsOneAnswer Surpyval.RegressionsByMomentsShape
open Surpyval.RegressionsByMomentsSpacings

namespace Surpyval.RegressionsByMomentsModels

variable {ι : Type*} [Fintype ι] {p : ℕ} {n x : ι → ℝ} {z : ι → Fin p → ℝ}

/-! ## The two models and their answers -/

/-- `WeibullAFT`: `H = (e^(c z) x / alpha)^beta`. -/
noncomputable def aftSurv (alpha beta : ℝ) (c z : Fin p → ℝ) (x : ℝ) : ℝ :=
  exp (-(exp (c ⬝ᵥ z) * x / alpha) ^ beta)

/-- `WeibullPH`: `H = e^(c z) (x / alpha)^beta`. -/
noncomputable def phSurv (alpha beta : ℝ) (c z : Fin p → ℝ) (x : ℝ) : ℝ :=
  exp (-(exp (c ⬝ᵥ z) * (x / alpha) ^ beta))

/-- The answer for `WeibullAFT` by moments: the coefficients solve (1), with `c = -θ` and
`alpha = e^θ0 / Γ(1 + 1/beta)`, and the variance of the ratios is that of the model. -/
def MomentsAnswer (n x : ι → ℝ) (z : ι → Fin p → ℝ) (alpha beta : ℝ) (c : Fin p → ℝ) : Prop :=
  0 < beta ∧ ∃ theta : Fin (p + 1) → ℝ, SolvesMoments n x z theta ∧ (∀ j, c j = -theta j.succ) ∧
    alpha = exp (theta 0) / Gamma (1 + 1 / beta) ∧ modelVariance beta = ratioVariance n x z theta

/-- The answer for `WeibullAFT` by spacings: the coefficients solve (1), and the baseline has the highest
product of spacings of the ages brought to the covariates 0. -/
def SpacingsAnswer [Nonempty ι] (n x : ι → ℝ) (z : ι → Fin p → ℝ) (alpha beta : ℝ)
    (c : Fin p → ℝ) : Prop :=
  ∃ theta : Fin (p + 1) → ℝ, SolvesMoments n x z theta ∧ (∀ j, c j = -theta j.succ) ∧
    IsBestSpacings n (broughtAge x z theta) alpha beta

/-- The mean age of a law given by its share still running. -/
noncomputable def meanAge (S : ℝ → ℝ) : ℝ := ∫ x in Ioi 0, S x

/-- Its mean square. -/
noncomputable def meanSquare (S : ℝ → ℝ) : ℝ := ∫ x in Ioi 0, 2 * x * S x

/-- What "by moments" asks of the laws `S z` of the ages at the covariates `z`: each age over its mean gives
ratios that are 1 on average and have nothing to do with a covariate, and at every row the variance over the
square of the mean is the variance of these ratios. -/
def LawByMoments (n x : ι → ℝ) (z : ι → Fin p → ℝ) (S : (Fin p → ℝ) → ℝ → ℝ) : Prop :=
  (∑ i, (n i * (x i / meanAge (S (z i)) - 1)) • withOne (z i) = 0) ∧
    ∀ i, meanSquare (S (z i)) / meanAge (S (z i)) ^ 2 - 1 =
      (∑ j, n j * (x j / meanAge (S (z j)) - 1) ^ 2) / ∑ j, n j

/-- What "by spacings" asks of them: the ages over their means, but for one factor, fulfil the first of the
two, and the law at the covariates 0 is the Weibull with the highest product of spacings of the ages brought
there, by the ratio of the means. -/
def LawBySpacings [Nonempty ι] (n x : ι → ℝ) (z : ι → Fin p → ℝ) (S : (Fin p → ℝ) → ℝ → ℝ) : Prop :=
  (∃ k : ℝ, 0 < k ∧ ∑ i, (n i * (k * x i / meanAge (S (z i)) - 1)) • withOne (z i) = 0) ∧
    ∃ a b : ℝ, (∀ x, 0 ≤ x → S 0 x = surv a b x) ∧
      IsBestSpacings n (fun i => x i * (meanAge (S 0) / meanAge (S (z i)))) a b

/-- **Theorem 7** of regressions_by_moments.rst: `(alpha, beta, beta c)` of `WeibullPH` is the same law at
every `z` as `(alpha, beta, c)` of `WeibullAFT`. -/
theorem moments_ph_same_law {alpha beta : ℝ} (ha : 0 < alpha) (c z : Fin p → ℝ) {x : ℝ} (hx : 0 ≤ x) :
    phSurv alpha beta (beta • c) z x = aftSurv alpha beta c z x := by
  rw [phSurv, aftSurv, mul_div_assoc, mul_rpow (exp_pos _).le (by positivity), ← exp_mul,
    smul_dotProduct, smul_eq_mul, mul_comm beta]

lemma aft_eq_surv {alpha : ℝ} (beta : ℝ) (c z : Fin p → ℝ) (x : ℝ) :
    aftSurv alpha beta c z x = surv (alpha * exp (-(c ⬝ᵥ z))) beta x := by
  have h : exp (c ⬝ᵥ z) * x / alpha = x / (alpha * exp (-(c ⬝ᵥ z))) := by
    rw [Real.exp_neg]; field_simp
  rw [aftSurv, surv, h]

lemma meanAge_congr {S T : ℝ → ℝ} (h : ∀ x, 0 ≤ x → S x = T x) : meanAge S = meanAge T :=
  setIntegral_congr_fun measurableSet_Ioi fun x hx => h x (le_of_lt hx)

lemma meanSquare_congr {S T : ℝ → ℝ} (h : ∀ x, 0 ≤ x → S x = T x) : meanSquare S = meanSquare T :=
  setIntegral_congr_fun measurableSet_Ioi fun x hx => by
    show 2 * x * S x = 2 * x * T x
    rw [h x (le_of_lt hx)]

lemma surv_form {a b x : ℝ} (ha : 0 < a) (hx : 0 < x) :
    surv a b x = exp (-a ^ (-b) * x ^ b) := by
  rw [surv, div_rpow hx.le ha.le, rpow_neg ha.le]; congr 1; field_simp

lemma meanAge_surv {a b : ℝ} (ha : 0 < a) (hb : 0 < b) : meanAge (surv a b) = a * Gamma (1 + 1 / b) := by
  rw [meanAge, setIntegral_congr_fun measurableSet_Ioi fun x hx => surv_form ha hx,
    integral_exp_neg_mul_rpow hb (rpow_pos_of_pos ha _), ← rpow_mul ha.le]
  have : -b * (-1 / b) = 1 := by field_simp
  rw [this, rpow_one, add_comm]

lemma meanSquare_surv {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    meanSquare (surv a b) = a ^ 2 * Gamma (1 + 2 / b) := by
  have h : ∀ x ∈ Ioi (0 : ℝ), 2 * x * surv a b x = 2 * (x ^ (1 : ℝ) * exp (-a ^ (-b) * x ^ b)) :=
    fun x hx => by rw [surv_form ha hx, rpow_one]; ring
  rw [meanSquare, setIntegral_congr_fun measurableSet_Ioi h, integral_const_mul,
    integral_rpow_mul_exp_neg_mul_rpow hb (by norm_num) (rpow_pos_of_pos ha _), ← rpow_mul ha.le]
  have h1 : -b * (-(1 + 1) / b) = 2 := by field_simp; norm_num
  have h2 : ((1 : ℝ) + 1) / b = 2 / b := by norm_num
  rw [h1, h2, add_comm (1 : ℝ), Gamma_add_one (by positivity)]
  norm_num; field_simp

section laws
variable {alpha beta : ℝ} {c : Fin p → ℝ}

lemma mean_aft (ha : 0 < alpha) (hb : 0 < beta) (w : Fin p → ℝ) :
    meanAge (aftSurv alpha beta c w) = alpha * exp (-(c ⬝ᵥ w)) * Gamma (1 + 1 / beta) := by
  rw [meanAge_congr fun x _ => aft_eq_surv beta c w x, meanAge_surv (by positivity) hb]

/-- the place in the coefficients that the parameters stand for -/
noncomputable def toTheta (alpha beta : ℝ) (c : Fin p → ℝ) : Fin (p + 1) → ℝ :=
  Fin.cons (log (alpha * Gamma (1 + 1 / beta))) (-c)

lemma eta_cons (t : ℝ) (v : Fin p → ℝ) (i : ι) : eta z (Fin.cons t v) i = t + z i ⬝ᵥ v := by
  simp [eta, withOne, dotProduct, Fin.sum_univ_succ]

lemma ratio_toTheta (ha : 0 < alpha) (hb : 0 < beta) (i : ι) :
    ratio x z (toTheta alpha beta c) i = x i / meanAge (aftSurv alpha beta c (z i)) := by
  have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
  rw [ratio, toTheta, eta_cons, mean_aft ha hb, neg_add, exp_add, Real.exp_neg (log _),
    exp_log (by positivity), dotProduct_neg, dotProduct_comm (z i), neg_neg, Real.exp_neg]
  field_simp

lemma eq_toTheta (hb : 0 < beta) {theta : Fin (p + 1) → ℝ} (h1 : ∀ j, c j = -theta j.succ)
    (h2 : alpha = exp (theta 0) / Gamma (1 + 1 / beta)) : theta = toTheta alpha beta c := by
  have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
  funext j
  refine Fin.cases ?_ (fun j => ?_) j
  · rw [toTheta, Fin.cons_zero, h2, div_mul_cancel₀ _ hG.ne', log_exp]
  · rw [toTheta, Fin.cons_succ, Pi.neg_apply, h1, neg_neg]

/-- The answer by moments for `WeibullAFT`, said by the law of the ages alone. -/
theorem moments_answer_by_law [Nonempty ι] :
    MomentsAnswer n x z alpha beta c ↔
      0 < alpha ∧ 0 < beta ∧ LawByMoments n x z (aftSurv alpha beta c) := by
  constructor
  · rintro ⟨hb, theta, h1, h2, h3, h4⟩
    have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
    have ha : 0 < alpha := by rw [h3]; positivity
    have h5 := eq_toTheta hb h2 h3
    subst h5
    refine ⟨ha, hb, ?_, fun i => ?_⟩
    · simpa only [SolvesMoments, ratio_toTheta ha hb] using h1
    · simp only [ratioVariance, ratio_toTheta ha hb] at h4
      rw [← h4, modelVariance_eq hb, mean_aft ha hb,
        meanSquare_congr fun x _ => aft_eq_surv beta c (z i) x, meanSquare_surv (by positivity) hb]
      have := exp_pos (-(c ⬝ᵥ z i))
      field_simp
  · rintro ⟨ha, hb, h1, h2⟩
    have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
    refine ⟨hb, toTheta alpha beta c, ?_, fun j => by simp [toTheta], ?_, ?_⟩
    · simpa only [SolvesMoments, ratio_toTheta ha hb] using h1
    · rw [toTheta, Fin.cons_zero, exp_log (by positivity)]; field_simp
    · obtain ⟨i⟩ := ‹Nonempty ι›
      simp only [ratioVariance, ratio_toTheta ha hb]
      rw [← h2 i, modelVariance_eq hb, mean_aft ha hb,
        meanSquare_congr fun x _ => aft_eq_surv beta c (z i) x, meanSquare_surv (by positivity) hb]
      have := exp_pos (-(c ⬝ᵥ z i))
      field_simp

/-- **Theorem 7** of regressions_by_moments.rst, by moments: `(alpha, beta, c)` is the answer for
`WeibullAFT` exactly if the law of `WeibullPH` at `(alpha, beta, beta c)` has the moments asked for. -/
theorem moments_ph_by_moments [Nonempty ι] :
    MomentsAnswer n x z alpha beta c ↔
      0 < alpha ∧ 0 < beta ∧ LawByMoments n x z (phSurv alpha beta (beta • c)) := by
  rw [moments_answer_by_law]
  refine and_congr_right fun ha => and_congr_right fun hb => ?_
  have h1 : ∀ w, meanAge (phSurv alpha beta (beta • c) w) = meanAge (aftSurv alpha beta c w) := fun w =>
    meanAge_congr fun x hx => moments_ph_same_law ha c w hx
  have h2 : ∀ w, meanSquare (phSurv alpha beta (beta • c) w) = meanSquare (aftSurv alpha beta c w) :=
    fun w => meanSquare_congr fun x hx => moments_ph_same_law ha c w hx
  simp only [LawByMoments, h1, h2]

/-- Two Weibulls with the same chances have the same parameters. -/
lemma surv_same {a b a' b' : ℝ} (ha : 0 < a) (hb : 0 < b) (ha' : 0 < a') (hb' : 0 < b')
    (h : ∀ x, 0 ≤ x → surv a b x = surv a' b' x) : a = a' ∧ b = b' := by
  have key : ∀ x : ℝ, 0 < x → b * (log x - log a) = b' * (log x - log a') := by
    intro x hx
    have h1 := h x hx.le
    rw [surv, surv] at h1
    have h2 := congrArg log (neg_injective (exp_injective h1))
    rwa [log_rpow (by positivity), log_rpow (by positivity), log_div hx.ne' ha.ne',
      log_div hx.ne' ha'.ne'] at h2
  have h1 := key 1 one_pos
  have h2 := key (exp 1) (exp_pos 1)
  rw [log_exp] at h2; rw [log_one] at h1
  have hbb : b = b' := by linarith
  subst hbb
  exact ⟨log_injOn_pos ha ha' (by nlinarith [mul_left_cancel₀ hb.ne' h1]), rfl⟩

/-- The answer by spacings for `WeibullAFT`, said by the law of the ages alone. -/
theorem moments_spacings_by_law [Nonempty ι] :
    SpacingsAnswer n x z alpha beta c ↔
      0 < alpha ∧ 0 < beta ∧ LawBySpacings n x z (aftSurv alpha beta c) := by
  have hbase : ∀ x, 0 ≤ x → aftSurv alpha beta c 0 x = surv alpha beta x := fun x _ => by
    rw [aft_eq_surv]; simp
  have hage : ∀ (theta : Fin (p + 1) → ℝ), (∀ j, c j = -theta j.succ) → 0 < alpha → 0 < beta →
      (fun i => x i * (meanAge (aftSurv alpha beta c 0) / meanAge (aftSurv alpha beta c (z i)))) =
        broughtAge x z theta := by
    intro theta h ha hb
    have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
    funext i
    have h1 : c ⬝ᵥ z i = -∑ j, z i j * theta j.succ := by
      rw [dotProduct, ← Finset.sum_neg_distrib]
      exact Finset.sum_congr rfl fun j _ => by rw [h j]; ring
    rw [mean_aft ha hb, mean_aft ha hb, broughtAge, h1, dotProduct_zero, Real.exp_neg (-_), neg_zero, exp_zero]
    field_simp
  constructor
  · rintro ⟨theta, h1, h2, h3⟩
    have ha := h3.1
    have hb := h3.2.1
    have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
    refine ⟨ha, hb, ⟨alpha * Gamma (1 + 1 / beta) * exp (-theta 0), by positivity, ?_⟩,
      alpha, beta, hbase, by rwa [hage theta h2 ha hb]⟩
    rw [← h1]
    refine Finset.sum_congr rfl fun i _ => ?_
    congr 3
    have h4 : eta z theta i = theta 0 - c ⬝ᵥ z i := by
      have : theta = Fin.cons (theta 0) (-c) := by
        funext j; refine Fin.cases rfl (fun j => ?_) j
        rw [Fin.cons_succ, Pi.neg_apply, h2, neg_neg]
      rw [this, eta_cons, dotProduct_neg, dotProduct_comm]; simp [sub_eq_add_neg]
    rw [mean_aft ha hb, ratio, h4, neg_sub, sub_eq_add_neg, exp_add, Real.exp_neg (c ⬝ᵥ z i)]
    field_simp
  · rintro ⟨ha, hb, ⟨k, hk, h1⟩, a, b, h2, h3⟩
    have hG : 0 < Gamma (1 + 1 / beta) := Gamma_pos_of_pos (by positivity)
    obtain ⟨rfl, rfl⟩ := surv_same ha hb h3.1 h3.2.1 fun x hx => (hbase x hx).symm.trans (h2 x hx)
    refine ⟨Fin.cons (log (alpha * Gamma (1 + 1 / beta) / k)) (-c), ?_, fun j => by simp, ?_⟩
    · rw [SolvesMoments, ← h1]
      refine Finset.sum_congr rfl fun i _ => ?_
      congr 3
      rw [ratio, eta_cons, mean_aft ha hb, neg_add, exp_add, Real.exp_neg (log _), exp_log (by positivity),
        dotProduct_neg, dotProduct_comm (z i), neg_neg, Real.exp_neg]
      field_simp
    · rwa [← hage _ (fun j => by simp) ha hb]

/-- **Theorem 7** of regressions_by_moments.rst, by spacings: `(alpha, beta, c)` is the answer for
`WeibullAFT` exactly if the law of `WeibullPH` at `(alpha, beta, beta c)` is the one asked for. -/
theorem moments_ph_by_spacings [Nonempty ι] :
    SpacingsAnswer n x z alpha beta c ↔
      0 < alpha ∧ 0 < beta ∧ LawBySpacings n x z (phSurv alpha beta (beta • c)) := by
  rw [moments_spacings_by_law]
  refine and_congr_right fun ha => and_congr_right fun hb => ?_
  have h1 : ∀ w, meanAge (phSurv alpha beta (beta • c) w) = meanAge (aftSurv alpha beta c w) := fun w =>
    meanAge_congr fun x hx => moments_ph_same_law ha c w hx
  have h2 : ∀ a b, (∀ x, 0 ≤ x → phSurv alpha beta (beta • c) 0 x = surv a b x) ↔
      ∀ x, 0 ≤ x → aftSurv alpha beta c 0 x = surv a b x := fun a b =>
    forall₂_congr fun x hx => by rw [moments_ph_same_law ha c 0 hx]
  simp only [LawBySpacings, h1, h2]

/-- **Theorem 7** of regressions_by_moments.rst: the map between the two is one to one. -/
theorem moments_ph_one_to_one (hb : 0 < beta) (c' : Fin p → ℝ) : ∃! c : Fin p → ℝ, beta • c = c' :=
  ⟨beta⁻¹ • c', by simp [smul_smul, hb.ne'], fun c h => by simp [← h, smul_smul, hb.ne']⟩

end laws

/-! ## Other units of time -/

section time
variable {k : ℝ}

/-- a move of the constant alone -/
def lift (p : ℕ) (t : ℝ) : Fin (p + 1) → ℝ := Fin.cons t 0

lemma lift_zero (t : ℝ) : lift p t 0 = t := rfl
lemma lift_succ (t : ℝ) (j : Fin p) : lift p t j.succ = 0 := rfl

lemma eta_shift (theta : Fin (p + 1) → ℝ) (t : ℝ) (i : ι) :
    eta z (theta + lift p t) i = eta z theta i + t := by
  rw [eta_add, lift, eta_cons, dotProduct_zero, add_zero]

lemma ratio_time (hk : 0 < k) (theta : Fin (p + 1) → ℝ) (i : ι) :
    ratio (fun i => k * x i) z (theta + lift p (log k)) i = ratio x z theta i := by
  rw [ratio, ratio, eta_shift, neg_add, exp_add, Real.exp_neg (log k), exp_log hk]; field_simp

lemma solves_time (hk : 0 < k) (theta : Fin (p + 1) → ℝ) :
    SolvesMoments n (fun i => k * x i) z (theta + lift p (log k)) ↔ SolvesMoments n x z theta := by
  simp only [SolvesMoments, ratio_time hk]

lemma moments_time_one (hk : 0 < k) {alpha beta : ℝ} {c : Fin p → ℝ}
    (h : MomentsAnswer n x z alpha beta c) :
    MomentsAnswer n (fun i => k * x i) z (k * alpha) beta c := by
  obtain ⟨hb, theta, h1, h2, h3, h4⟩ := h
  refine ⟨hb, theta + lift p (log k), (solves_time hk theta).mpr h1,
    fun j => by rw [Pi.add_apply, lift_succ, add_zero, h2], ?_, ?_⟩
  · rw [Pi.add_apply, lift_zero, exp_add, exp_log hk, h3]; ring
  · simpa only [ratioVariance, ratio_time hk] using h4

/-- **Theorem 8 (a)** of regressions_by_moments.rst, by moments: with all ages multiplied by `k` the scale is
multiplied by `k`, and the shape and the coefficients stay. -/
theorem moments_time_unit (hk : 0 < k) {alpha beta : ℝ} {c : Fin p → ℝ} :
    MomentsAnswer n (fun i => k * x i) z (k * alpha) beta c ↔ MomentsAnswer n x z alpha beta c := by
  refine ⟨fun h => ?_, moments_time_one hk⟩
  have h1 := moments_time_one (inv_pos.mpr hk) h
  simpa [← mul_assoc, inv_mul_cancel₀ hk.ne'] using h1

lemma surv_time (hk : 0 < k) (a b t : ℝ) : surv (k * a) b (k * t) = surv a b t := by
  rw [surv, surv, mul_div_mul_left _ _ hk.ne']

lemma dens_time (hk : 0 < k) (a b t : ℝ) : dens (k * a) b (k * t) = dens a b t / k := by
  rw [dens, dens, mul_div_mul_left _ _ hk.ne']; field_simp

variable [Nonempty ι] {y : ι → ℝ}

lemma ages_time (y : ι → ℝ) (k : ℝ) : ages (fun i => k * y i) = (ages y).image fun t => k * t := by
  simp [ages, Finset.image_image, Function.comp_def]

lemma countAt_time (hk : 0 < k) (t : ℝ) : countAt n (fun i => k * y i) (k * t) = countAt n y t := by
  simp [countAt, hk.ne']

lemma neighbours_time (hk : 0 < k) :
    neighbours (fun i => k * y i) = (neighbours y).image fun q => (k * q.1, k * q.2) := by
  ext ⟨a, b⟩
  simp only [neighbours, ages_time, Finset.mem_filter, Finset.mem_product, Finset.mem_image,
    Prod.mk.injEq, Prod.exists]
  constructor
  · rintro ⟨⟨⟨a, ha, rfl⟩, ⟨b, hb, rfl⟩⟩, h1, h2⟩
    refine ⟨a, b, ⟨⟨ha, hb⟩, lt_of_mul_lt_mul_left h1 hk.le, fun c hc h3 => ?_⟩, rfl, rfl⟩
    exact h2 (k * c) ⟨c, hc, rfl⟩ ⟨by have := h3.1; gcongr, by have := h3.2; gcongr⟩
  · rintro ⟨a, b, ⟨⟨ha, hb⟩, h1, h2⟩, rfl, rfl⟩
    refine ⟨⟨⟨a, ha, rfl⟩, ⟨b, hb, rfl⟩⟩, by gcongr, ?_⟩
    rintro _ ⟨c, hc, rfl⟩ h3
    exact h2 c hc ⟨lt_of_mul_lt_mul_left h3.1 hk.le, lt_of_mul_lt_mul_left h3.2 hk.le⟩

/-- In another unit of time the measure differs by a number that is the same for every Weibull. -/
lemma logSpacings_time (hk : 0 < k) (hy : ∀ i, 0 < y i) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    logSpacings n (fun i => k * y i) (k * a) b =
      logSpacings n y a b - (∑ t ∈ ages y, (countAt n y t - 1)) * log k := by
  have hinj : Function.Injective fun t : ℝ => k * t := fun s t h => mul_left_cancel₀ hk.ne' h
  have hinj2 : Function.Injective fun q : ℝ × ℝ => (k * q.1, k * q.2) := fun q r h =>
    Prod.ext (hinj (Prod.mk.inj h).1) (hinj (Prod.mk.inj h).2)
  have hmin : (ages fun i => k * y i).min' (ages_nonempty _) = k * (ages y).min' (ages_nonempty y) := by
    refine le_antisymm (Finset.min'_le _ _ ?_) (Finset.le_min' _ _ _ ?_)
    · rw [ages_time]; exact Finset.mem_image_of_mem _ (min_mem y)
    · intro t ht
      rw [ages_time] at ht
      obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp ht
      have := Finset.min'_le _ _ hs
      gcongr
  have hmax : (ages fun i => k * y i).max' (ages_nonempty _) = k * (ages y).max' (ages_nonempty y) := by
    refine le_antisymm (Finset.max'_le _ _ _ ?_) (Finset.le_max' _ _ ?_)
    · intro t ht
      rw [ages_time] at ht
      obtain ⟨s, hs, rfl⟩ := Finset.mem_image.mp ht
      have := Finset.le_max' _ _ hs
      gcongr
    · rw [ages_time]; exact Finset.mem_image_of_mem _ (max_mem y)
  have hd : ∀ t ∈ ages y, (countAt n (fun i => k * y i) (k * t) - 1) * log (dens (k * a) b (k * t)) =
      (countAt n y t - 1) * log (dens a b t) - (countAt n y t - 1) * log k := by
    intro t ht
    rw [countAt_time hk, dens_time hk, log_div (dens_pos ha hb (ages_pos hy ht)).ne' hk.ne']; ring
  rw [logSpacings, logSpacings, hmin, hmax, neighbours_time hk, Finset.sum_image hinj2.injOn, ages_time,
    Finset.sum_image hinj.injOn, Finset.sum_congr rfl hd, Finset.sum_sub_distrib, ← Finset.sum_mul]
  simp only [failed, surv_time hk]
  ring

lemma bestSpacings_time (hk : 0 < k) (hy : ∀ i, 0 < y i) {a b : ℝ} (h : IsBestSpacings n y a b) :
    IsBestSpacings n (fun i => k * y i) (k * a) b := by
  obtain ⟨ha, hb, h⟩ := h
  refine ⟨by positivity, hb, fun c d hc hd => ?_⟩
  have h1 : k * (c / k) = c := by field_simp
  rw [← h1, logSpacings_time hk hy (by positivity) hd, logSpacings_time hk hy ha hb]
  linarith [h (c / k) d (by positivity) hd]

lemma spacings_time_one (hk : 0 < k) (hx : ∀ i, 0 < x i) {alpha beta : ℝ} {c : Fin p → ℝ}
    (h : SpacingsAnswer n x z alpha beta c) :
    SpacingsAnswer n (fun i => k * x i) z (k * alpha) beta c := by
  obtain ⟨theta, h1, h2, h3⟩ := h
  refine ⟨theta + lift p (log k), (solves_time hk theta).mpr h1,
    fun j => by rw [Pi.add_apply, lift_succ, add_zero, h2], ?_⟩
  have h4 : broughtAge (fun i => k * x i) z (theta + lift p (log k)) =
      fun i => k * broughtAge x z theta i := by
    funext i; simp only [broughtAge, Pi.add_apply, lift_succ, add_zero, mul_assoc]
  rw [h4]
  exact bestSpacings_time hk (broughtAge_pos hx theta) h3

/-- **Theorem 8 (a)** of regressions_by_moments.rst, by spacings. -/
theorem moments_time_unit_spacings (hk : 0 < k) (hx : ∀ i, 0 < x i) {alpha beta : ℝ}
    {c : Fin p → ℝ} : SpacingsAnswer n (fun i => k * x i) z (k * alpha) beta c ↔
      SpacingsAnswer n x z alpha beta c := by
  refine ⟨fun h => ?_, spacings_time_one hk hx⟩
  have h1 := spacings_time_one (inv_pos.mpr hk) (fun i => mul_pos hk (hx i)) h
  simpa [← mul_assoc, inv_mul_cancel₀ hk.ne'] using h1

end time

/-! ## Other units of the covariates -/

section covariates
variable {B : Matrix (Fin p) (Fin p) ℝ} {h : Fin p → ℝ}

/-- the coefficients for the covariates `B z + h`, if `Bᵀ v` are those for `z` -/
def moved (theta : Fin (p + 1) → ℝ) (v h : Fin p → ℝ) : Fin (p + 1) → ℝ :=
  Fin.cons (theta 0 - v ⬝ᵥ h) v

lemma eta_moved {theta : Fin (p + 1) → ℝ} {v : Fin p → ℝ} (hv : ∀ j, (Bᵀ *ᵥ v) j = theta j.succ)
    (i : ι) : eta (fun i => B *ᵥ z i + h) (moved theta v h) i = eta z theta i := by
  have h1 : theta = Fin.cons (theta 0) (Bᵀ *ᵥ v) := by
    funext j; refine Fin.cases rfl (fun j => ?_) j
    rw [Fin.cons_succ, hv]
  have h2 : eta z theta i = theta 0 + z i ⬝ᵥ (Bᵀ *ᵥ v) := by rw [h1, eta_cons]; simp
  have h3 : (B *ᵥ z i) ⬝ᵥ v = z i ⬝ᵥ (Bᵀ *ᵥ v) := by
    rw [dotProduct_comm, dotProduct_mulVec, mulVec_transpose, dotProduct_comm]
  rw [h2, moved, eta_cons, add_dotProduct, h3, dotProduct_comm h v]; ring

lemma ratio_moved {theta : Fin (p + 1) → ℝ} {v : Fin p → ℝ} (hv : ∀ j, (Bᵀ *ᵥ v) j = theta j.succ)
    (i : ι) : ratio x (fun i => B *ᵥ z i + h) (moved theta v h) i = ratio x z theta i := by
  rw [ratio, ratio, eta_moved hv]

lemma solves_moved {theta : Fin (p + 1) → ℝ} {v : Fin p → ℝ} (hv : ∀ j, (Bᵀ *ᵥ v) j = theta j.succ)
    (hs : SolvesMoments n x z theta) :
    SolvesMoments n x (fun i => B *ᵥ z i + h) (moved theta v h) := by
  unfold SolvesMoments at hs ⊢
  simp only [ratio_moved hv]
  set w := fun i => n i * (ratio x z theta i - 1)
  have h0 : ∑ i, w i = 0 := by simpa [withOne] using congrFun hs 0
  have h1 : ∀ k, ∑ i, w i * z i k = 0 := fun k => by simpa [withOne] using congrFun hs k.succ
  funext j
  refine Fin.cases ?_ (fun j => ?_) j
  · simpa [withOne] using h0
  · have h2 : ∑ i, w i * ((B *ᵥ z i) j + h j) = 0 := by
      simp only [mul_add, Finset.sum_add_distrib, ← Finset.sum_mul, h0, zero_mul, add_zero, mulVec,
        dotProduct, Finset.mul_sum]
      rw [Finset.sum_comm]
      refine Finset.sum_eq_zero fun k _ => ?_
      rw [← mul_zero (B j k), ← h1 k, Finset.mul_sum]
      exact Finset.sum_congr rfl fun i _ => by ring
    simpa [withOne] using h2

lemma moments_moved_one {alpha beta : ℝ} {c v : Fin p → ℝ} (hv : Bᵀ *ᵥ v = c)
    (hm : MomentsAnswer n x z alpha beta c) :
    MomentsAnswer n x (fun i => B *ᵥ z i + h) (alpha * exp (v ⬝ᵥ h)) beta v := by
  obtain ⟨hb, theta, h1, h2, h3, h4⟩ := hm
  have hv' : ∀ j, (Bᵀ *ᵥ (-v)) j = theta j.succ := fun j => by
    rw [mulVec_neg, hv, Pi.neg_apply, h2, neg_neg]
  refine ⟨hb, moved theta (-v) h, solves_moved hv' h1, fun j => by simp [moved], ?_, ?_⟩
  · rw [moved, Fin.cons_zero, neg_dotProduct, sub_neg_eq_add, exp_add, h3]; ring
  · simpa only [ratioVariance, ratio_moved hv'] using h4

lemma spacings_moved_one [Nonempty ι] (hx : ∀ i, 0 < x i) {alpha beta : ℝ} {c v : Fin p → ℝ}
    (hv : Bᵀ *ᵥ v = c) (hm : SpacingsAnswer n x z alpha beta c) :
    SpacingsAnswer n x (fun i => B *ᵥ z i + h) (alpha * exp (v ⬝ᵥ h)) beta v := by
  obtain ⟨theta, h1, h2, h3⟩ := hm
  have hv' : ∀ j, (Bᵀ *ᵥ (-v)) j = theta j.succ := fun j => by
    rw [mulVec_neg, hv, Pi.neg_apply, h2, neg_neg]
  refine ⟨moved theta (-v) h, solves_moved hv' h1, fun j => by simp [moved], ?_⟩
  have h4 : broughtAge x (fun i => B *ᵥ z i + h) (moved theta (-v) h) =
      fun i => exp (v ⬝ᵥ h) * broughtAge x z theta i := by
    funext i
    rw [broughtAge_eq, broughtAge_eq, ratio_moved hv', moved, Fin.cons_zero, neg_dotProduct,
      sub_neg_eq_add, exp_add]; ring
  rw [h4, mul_comm alpha]
  exact bestSpacings_time (exp_pos _) (broughtAge_pos hx theta) h3

lemma back (hB : IsUnit B.det) (w : Fin p → ℝ) : B⁻¹ *ᵥ (B *ᵥ w + h) + -(B⁻¹ *ᵥ h) = w := by
  rw [mulVec_add, mulVec_mulVec, nonsing_inv_mul B hB, one_mulVec]; abel

lemma forth (hB : IsUnit B.det) (c : Fin p → ℝ) : Bᵀ *ᵥ ((B⁻¹)ᵀ *ᵥ c) = c := by
  rw [mulVec_mulVec, ← transpose_mul, nonsing_inv_mul B hB, transpose_one, one_mulVec]

lemma factor_back (c : Fin p → ℝ) (a : ℝ) :
    a * exp (((B⁻¹)ᵀ *ᵥ c) ⬝ᵥ h) * exp (c ⬝ᵥ -(B⁻¹ *ᵥ h)) = a := by
  have h1 : ((B⁻¹)ᵀ *ᵥ c) ⬝ᵥ h = c ⬝ᵥ (B⁻¹ *ᵥ h) := by rw [mulVec_transpose, dotProduct_mulVec]
  rw [h1, mul_assoc, ← exp_add, dotProduct_neg, add_neg_cancel, exp_zero, mul_one]

/-- **Theorem 8 (b)** of regressions_by_moments.rst, by moments: for the covariates `B z + h`, `B` with an
inverse, the coefficients are `B⁻ᵀ c`, the shape stays, and the scale is `alpha e^(B⁻ᵀ c · h)`. -/
theorem moments_covariate_units (hB : IsUnit B.det) {alpha beta : ℝ} {c : Fin p → ℝ} :
    MomentsAnswer n x (fun i => B *ᵥ z i + h) (alpha * exp (((B⁻¹)ᵀ *ᵥ c) ⬝ᵥ h)) beta ((B⁻¹)ᵀ *ᵥ c) ↔
      MomentsAnswer n x z alpha beta c := by
  refine ⟨fun hm => ?_, moments_moved_one (forth hB c)⟩
  have h1 := moments_moved_one (B := B⁻¹) (h := -(B⁻¹ *ᵥ h)) (v := c) rfl hm
  simpa only [back hB, factor_back] using h1

/-- **Theorem 8 (b)** of regressions_by_moments.rst, by spacings. -/
theorem moments_covariate_units_spacings [Nonempty ι] (hx : ∀ i, 0 < x i) (hB : IsUnit B.det)
    {alpha beta : ℝ} {c : Fin p → ℝ} :
    SpacingsAnswer n x (fun i => B *ᵥ z i + h) (alpha * exp (((B⁻¹)ᵀ *ᵥ c) ⬝ᵥ h)) beta
        ((B⁻¹)ᵀ *ᵥ c) ↔ SpacingsAnswer n x z alpha beta c := by
  refine ⟨fun hm => ?_, spacings_moved_one hx (forth hB c)⟩
  have h1 := spacings_moved_one (B := B⁻¹) (h := -(B⁻¹ *ᵥ h)) (v := c) hx rfl hm
  simpa only [back hB, factor_back] using h1

end covariates

end Surpyval.RegressionsByMomentsModels

#print axioms Surpyval.RegressionsByMomentsModels.moments_ph_same_law
#print axioms Surpyval.RegressionsByMomentsModels.moments_answer_by_law
#print axioms Surpyval.RegressionsByMomentsModels.moments_ph_by_moments
#print axioms Surpyval.RegressionsByMomentsModels.moments_spacings_by_law
#print axioms Surpyval.RegressionsByMomentsModels.moments_ph_by_spacings
#print axioms Surpyval.RegressionsByMomentsModels.moments_ph_one_to_one
#print axioms Surpyval.RegressionsByMomentsModels.moments_time_unit
#print axioms Surpyval.RegressionsByMomentsModels.moments_time_unit_spacings
#print axioms Surpyval.RegressionsByMomentsModels.moments_covariate_units
#print axioms Surpyval.RegressionsByMomentsModels.moments_covariate_units_spacings
