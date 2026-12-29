import SurpyvalProofs.FrailtyConcave

/-!
# Shared frailty: units inspected

Theorem 15 of `docs/proofs/frailty.rst`. A unit is a failure at a known age, was still running, or was
inspected: found to have failed between two ages `L < R`, or by the first look (`L = 0`).
-/

open MeasureTheory ProbabilityTheory Real Set Filter Topology
open Surpyval.FrailtyDefinitions Surpyval.FrailtyCeiling Surpyval.FrailtyPrekopa
  Surpyval.FrailtyConcave

namespace Surpyval.FrailtyInspected

set_option linter.unusedSectionVars false

/-- What is known of a unit. An atom is a vector `y` with a number `o`: the log of the cumulative
hazard at an age, at a frailty of 1, is `y ⬝ᵥ φ + o`. -/
inductive Unit (κ : Type*) where
  | failed (y : κ → ℝ) (o : ℝ)
  | running (y : κ → ℝ) (o : ℝ)
  | between (yL : κ → ℝ) (oL : ℝ) (yR : κ → ℝ) (oR : ℝ)
  | foundFailed (yR : κ → ℝ) (oR : ℝ)

variable {κ : Type*} [Fintype κ]

/-- The log of the cumulative hazard of an atom. -/
noncomputable def level (φ : κ → ℝ) (y : κ → ℝ) (o : ℝ) : ℝ := y ⬝ᵥ φ + o

/-- The likelihood of a unit given its frailty `u`, but for the shape and a constant: `u H exp (-u H)`,
`exp (-u H)`, `exp (-u H_L) - exp (-u H_R)` or `1 - exp (-u H_R)`. -/
noncomputable def Unit.lik (φ : κ → ℝ) (u : ℝ) : Unit κ → ℝ
  | .failed y o => u * exp (level φ y o) * exp (-(u * exp (level φ y o)))
  | .running y o => exp (-(u * exp (level φ y o)))
  | .between yL oL yR oR => exp (-(u * exp (level φ yL oL))) - exp (-(u * exp (level φ yR oR)))
  | .foundFailed yR oR => 1 - exp (-(u * exp (level φ yR oR)))

/-- An inspected unit has more hazard at the later look, at all parameters in `S`. -/
def Unit.Legal (S : Set (κ → ℝ)) : Unit κ → Prop
  | .between yL oL yR oR => ∀ φ ∈ S, level φ yL oL < level φ yR oR
  | _ => True

/-- 1 for a failure at a known age, which has the shape in its likelihood, and 0 for the others. -/
def Unit.known : Unit κ → ℕ
  | .failed _ _ => 1
  | _ => 0

/-! ## The likelihood of an inspected unit is log-concave -/

lemma deriv_gumbel (t : ℝ) : HasDerivAt (fun t => -exp (-exp t)) (exp (t - exp t)) t := by
  have := ((hasDerivAt_exp t).neg.exp).neg
  refine this.congr_deriv ?_
  show -(exp (-exp t) * -exp t) = _
  rw [sub_eq_add_neg, exp_add]; ring

lemma gumbel_between {l r : ℝ} (h : l < r) :
    IntegrableOn (fun t => exp (t - exp t)) (Ioo l r) ∧
      ∫ t in Ioo l r, exp (t - exp t) = exp (-exp l) - exp (-exp r) := by
  have c : Continuous fun t : ℝ => exp (t - exp t) := by fun_prop
  refine ⟨(c.integrableOn_Icc (a := l) (b := r)).mono_set Ioo_subset_Icc_self, ?_⟩
  rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le h.le,
    intervalIntegral.integral_eq_sub_of_hasDerivAt (fun t _ => deriv_gumbel t) (c.intervalIntegrable _ _)]
  ring

lemma gumbel_below (r : ℝ) :
    IntegrableOn (fun t => exp (t - exp t)) (Iio r) ∧
      ∫ t in Iio r, exp (t - exp t) = 1 - exp (-exp r) := by
  have l : Tendsto (fun t => -exp (-exp t)) atBot (𝓝 (-1)) := by
    have := ((tendsto_exp_atBot.neg).rexp).neg
    simpa using this
  have i0 : Integrable fun t => exp (t - exp t) := by
    refine ((integrable_comp_exp fun u => exp (-u)).mpr (integrableOn_exp_neg_Ioi 0)).congr
      (ae_of_all _ fun t => ?_)
    simp only [smul_eq_mul]; rw [← exp_add, sub_eq_add_neg]
  have i : IntegrableOn (fun t => exp (t - exp t)) (Iic r) := i0.integrableOn
  refine ⟨i.mono_set Iio_subset_Iic_self, ?_⟩
  rw [← integral_Iic_eq_integral_Iio, integral_Iic_of_hasDerivAt_of_tendsto' (fun t _ => deriv_gumbel t) i l]
  ring

/-- `t - exp t` is concave. -/
lemma gumbel_concave {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (x y : ℝ) :
    exp (x - exp x) ^ a * exp (y - exp y) ^ b ≤ exp (a * x + b * y - exp (a * x + b * y)) := by
  rw [← exp_mul, ← exp_mul, ← exp_add]
  refine exp_le_exp.mpr ?_
  have := convexOn_exp.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
  simp only [smul_eq_mul] at this
  linarith

lemma log_mean_le {p q s a b : ℝ} (hp : 0 < p) (hq : 0 < q) (h : p ^ a * q ^ b ≤ s) :
    a * log p + b * log q ≤ log s := by
  have := log_le_log (by positivity) h
  rwa [log_mul (rpow_pos_of_pos hp a).ne' (rpow_pos_of_pos hq b).ne', log_rpow hp, log_rpow hq] at this

/-- `log (exp (-exp l) - exp (-exp r))` is concave in `(l, r)`, `l < r`. -/
lemma between_concave {l₁ r₁ l₂ r₂ a b : ℝ} (h₁ : l₁ < r₁) (h₂ : l₂ < r₂) (ha : 0 < a) (hb : 0 < b)
    (hab : a + b = 1) :
    a * log (exp (-exp l₁) - exp (-exp r₁)) + b * log (exp (-exp l₂) - exp (-exp r₂)) ≤
      log (exp (-exp (a * l₁ + b * l₂)) - exp (-exp (a * r₁ + b * r₂))) := by
  have h₃ : a * l₁ + b * l₂ < a * r₁ + b * r₂ := by nlinarith
  obtain ⟨i₁, e₁⟩ := gumbel_between h₁
  obtain ⟨i₂, e₂⟩ := gumbel_between h₂
  obtain ⟨i₃, e₃⟩ := gumbel_between h₃
  have c : Continuous fun t : ℝ => exp (t - exp t) := by fun_prop
  have k := (prekopa_leindler (h := (Ioo (a * l₁ + b * l₂) (a * r₁ + b * r₂)).indicator fun t => exp (t - exp t))
    ordConnected_Ioo isOpen_Ioo (nonempty_Ioo.mpr h₁) i₁ c.continuousOn (fun _ _ => exp_pos _)
    ordConnected_Ioo isOpen_Ioo (nonempty_Ioo.mpr h₂) i₂ c.continuousOn (fun _ _ => exp_pos _)
    ((integrable_indicator_iff measurableSet_Ioo).mpr i₃) (fun t => indicator_nonneg (fun _ _ => (exp_pos _).le) t)
    ha hb hab fun x hx y hy => by
      rw [indicator_of_mem (show a * x + b * y ∈ Ioo _ _ from
        ⟨by nlinarith [hx.1, hy.1], by nlinarith [hx.2, hy.2]⟩)]
      exact gumbel_concave ha hb hab x y).1
  rw [integral_indicator measurableSet_Ioo, e₁, e₂, e₃] at k
  have p {l r : ℝ} (h : l < r) : 0 < exp (-exp l) - exp (-exp r) := by
    rw [sub_pos]; exact exp_lt_exp.mpr (neg_lt_neg (exp_lt_exp.mpr h))
  exact log_mean_le (p h₁) (p h₂) k

/-- `log (1 - exp (-exp r))` is concave. -/
lemma below_concave {r₁ r₂ a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * log (1 - exp (-exp r₁)) + b * log (1 - exp (-exp r₂)) ≤ log (1 - exp (-exp (a * r₁ + b * r₂))) := by
  obtain ⟨i₁, e₁⟩ := gumbel_below r₁
  obtain ⟨i₂, e₂⟩ := gumbel_below r₂
  obtain ⟨i₃, e₃⟩ := gumbel_below (a * r₁ + b * r₂)
  have c : Continuous fun t : ℝ => exp (t - exp t) := by fun_prop
  have k := (prekopa_leindler (h := (Iio (a * r₁ + b * r₂)).indicator fun t => exp (t - exp t))
    ordConnected_Iio isOpen_Iio nonempty_Iio i₁ c.continuousOn (fun _ _ => exp_pos _)
    ordConnected_Iio isOpen_Iio nonempty_Iio i₂ c.continuousOn (fun _ _ => exp_pos _)
    ((integrable_indicator_iff measurableSet_Iio).mpr i₃) (fun t => indicator_nonneg (fun _ _ => (exp_pos _).le) t)
    ha hb hab fun x hx y hy => by
      rw [indicator_of_mem (show a * x + b * y ∈ Iio _ from by
        have h1 : x < r₁ := hx
        have h2 : y < r₂ := hy
        have h3 := mul_lt_mul_of_pos_left h1 ha
        have h4 := mul_lt_mul_of_pos_left h2 hb
        exact mem_Iio.mpr (by linarith))]
      exact gumbel_concave ha hb hab x y).1
  rw [integral_indicator measurableSet_Iio, e₁, e₂, e₃] at k
  have p (r : ℝ) : 0 < 1 - exp (-exp r) := by
    rw [sub_pos]; exact exp_lt_one_iff.mpr (neg_lt_zero.mpr (exp_pos r))
  exact log_mean_le (p _) (p _) k

/-! ## Each unit, over the log of the frailty and the parameters together -/

lemma scaled (w l : ℝ) : exp w * exp l = exp (w + l) := (exp_add w l).symm

lemma level_mean (φ₁ φ₂ y : κ → ℝ) (o : ℝ) {a b : ℝ} (hab : a + b = 1) (w v : ℝ) :
    a * w + b * v + level (a • φ₁ + b • φ₂) y o = a * (w + level φ₁ y o) + b * (v + level φ₂ y o) := by
  unfold level
  rw [dotProduct_add, dotProduct_smul, dotProduct_smul, smul_eq_mul, smul_eq_mul]
  linear_combination (-o) * hab

lemma Unit.lik_pos {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ : κ → ℝ} (hφ : φ ∈ S) {u : ℝ}
    (hu : 0 < u) : 0 < x.lik φ u := by
  cases x with
  | failed y o => simp only [Unit.lik]; positivity
  | running y o => simp only [Unit.lik]; positivity
  | between yL oL yR oR =>
    have := exp_lt_exp.mpr (hx φ hφ)
    simp only [Unit.lik]
    rw [sub_pos]; exact exp_lt_exp.mpr (by nlinarith)
  | foundFailed yR oR =>
    simp only [Unit.lik]
    rw [sub_pos]; exact exp_lt_one_iff.mpr (by have := exp_pos (level φ yR oR); nlinarith)

lemma Unit.lik_le_one {φ : κ → ℝ} (x : Unit κ) {u : ℝ} (hu : 0 < u) : x.lik φ u ≤ 1 := by
  cases x with
  | failed y o =>
    simp only [Unit.lik]
    have h := add_one_le_exp (u * exp (level φ y o))
    rw [exp_neg, ← div_eq_mul_inv, div_le_one (exp_pos _)]; linarith
  | running y o => simp only [Unit.lik]; exact exp_le_one_iff.mpr (by have := exp_pos (level φ y o); nlinarith)
  | between yL oL yR oR =>
    have h1 : exp (-(u * exp (level φ yL oL))) ≤ 1 :=
      exp_le_one_iff.mpr (by have := exp_pos (level φ yL oL); nlinarith)
    have := exp_pos (-(u * exp (level φ yR oR)))
    simp only [Unit.lik]; linarith
  | foundFailed yR oR =>
    have := exp_pos (-(u * exp (level φ yR oR)))
    simp only [Unit.lik]; linarith

lemma Unit.lik_continuous (φ : κ → ℝ) (x : Unit κ) : Continuous fun u => x.lik φ u := by
  cases x <;> simp only [Unit.lik] <;> fun_prop

/-- The log of a unit's likelihood is concave in the log of the frailty and the parameters together. -/
lemma Unit.log_lik_mean {S : Set (κ → ℝ)} {x : Unit κ} (hx : x.Legal S) {φ₁ φ₂ : κ → ℝ} (h₁ : φ₁ ∈ S)
    (h₂ : φ₂ ∈ S) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) (w v : ℝ) :
    a * log (x.lik φ₁ (exp w)) + b * log (x.lik φ₂ (exp v)) ≤
      log (x.lik (a • φ₁ + b • φ₂) (exp (a * w + b * v))) := by
  cases x with
  | failed y o =>
    have e (φ : κ → ℝ) (w : ℝ) : log (Unit.lik φ (exp w) (.failed y o)) =
        w + level φ y o - exp (w + level φ y o) := by
      simp only [Unit.lik]; rw [scaled, log_mul (exp_pos _).ne' (exp_pos _).ne', log_exp, log_exp]; ring
    rw [e, e, e, level_mean φ₁ φ₂ y o hab]
    have := convexOn_exp.2 (mem_univ (w + level φ₁ y o)) (mem_univ (v + level φ₂ y o)) ha.le hb.le hab
    simp only [smul_eq_mul] at this
    linarith
  | running y o =>
    have e (φ : κ → ℝ) (w : ℝ) : log (Unit.lik φ (exp w) (.running y o)) = - exp (w + level φ y o) := by
      simp only [Unit.lik]; rw [scaled, log_exp]
    rw [e, e, e, level_mean φ₁ φ₂ y o hab]
    have := convexOn_exp.2 (mem_univ (w + level φ₁ y o)) (mem_univ (v + level φ₂ y o)) ha.le hb.le hab
    simp only [smul_eq_mul] at this
    linarith
  | between yL oL yR oR =>
    simp only [Unit.lik]
    simp only [scaled]
    rw [level_mean φ₁ φ₂ yL oL hab, level_mean φ₁ φ₂ yR oR hab]
    exact between_concave (by linarith [hx φ₁ h₁]) (by linarith [hx φ₂ h₂]) ha hb hab
  | foundFailed yR oR =>
    simp only [Unit.lik]
    simp only [scaled]
    rw [level_mean φ₁ φ₂ yR oR hab]
    exact below_concave ha hb hab

/-! ## The whole likelihood -/

/-- The data: units in groups. `shape` is the coordinate of the shape (none for an Exponential). -/
structure Inspected (κ ι γ : Type*) where
  unit : ι → Unit κ
  group : ι → γ
  shape : Option κ

variable {ι γ : Type*} [Fintype ι] [Fintype γ] [DecidableEq γ]

/-- The range of the parameters: the shape is above 0. -/
def Inspected.range (d : Inspected κ ι γ) : Set (κ → ℝ) := {φ | ∀ k, d.shape = some k → 0 < φ k}

/-- The log of the shape, for each failure. -/
noncomputable def Inspected.shapes (d : Inspected κ ι γ) (φ : κ → ℝ) : ℝ :=
  ((∑ i, (d.unit i).known : ℕ) : ℝ) * d.shape.elim 0 fun k => log (φ k)

/-- The likelihood of a group given its frailty `u`. -/
noncomputable def Inspected.lik (d : Inspected κ ι γ) (φ : κ → ℝ) (g : γ) (u : ℝ) : ℝ :=
  ∏ i with d.group i = g, (d.unit i).lik φ u

/-- The log-likelihood at the law `μ` of the frailty. -/
noncomputable def Inspected.logLik (d : Inspected κ ι γ) (φ : κ → ℝ) (μ : Measure ℝ) : ℝ :=
  d.shapes φ + ∑ g, log (∫ u, d.lik φ g u ∂μ)

/-- Every unit inspected has more hazard at its later look. -/
def Inspected.Legal (d : Inspected κ ι γ) : Prop := ∀ i, (d.unit i).Legal d.range

lemma Inspected.likely {d : Inspected κ ι γ} (hd : d.Legal) {φ : κ → ℝ} (hφ : φ ∈ d.range) (g : γ) :
    Likely (d.lik φ g) := by
  refine ⟨?_, fun u hu => Finset.prod_pos fun i _ => Unit.lik_pos (hd i) hφ hu, 1, fun u hu => ?_⟩
  · unfold Inspected.lik
    exact (continuous_finsetProd _ fun i _ => (d.unit i).lik_continuous φ).measurable
  · unfold Inspected.lik
    exact Finset.prod_le_one₀ (fun i _ => (Unit.lik_pos (hd i) hφ hu).le) fun i _ => (d.unit i).lik_le_one hu

lemma Inspected.range_convex (d : Inspected κ ι γ) : Convex ℝ d.range := by
  intro φ₁ h₁ φ₂ h₂ a b ha hb hab k hk
  have p₁ := h₁ k hk
  have p₂ := h₂ k hk
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]
  rcases ha.eq_or_lt with rfl | ha
  · rw [show b = 1 by linarith]; linarith
  · have : 0 ≤ b * φ₂ k := by positivity
    have : 0 < a * φ₁ k := by positivity
    linarith

/-- **Theorem 15** of `frailty.rst`, for a law with the form of the three (`gamma_inspected`,
`lognormal_inspected`, `invGauss_inspected` below). With units inspected the log-likelihood at each `θ`
is concave in the parameters. -/
theorem inspected_concave {d : Inspected κ ι γ} (hd : d.Legal) {law : ℝ → Measure ℝ} {A : ℝ → ℝ}
    {r q : ℝ → ℝ} (hM : Mixes law A r q) (hB : Bends r q) (h0 : law 0 = Measure.dirac 1) {θ : ℝ}
    (hθ : 0 ≤ θ) : ConcaveOn ℝ d.range fun φ => d.logLik φ (law θ) := by
  refine ⟨d.range_convex, fun φ₁ h₁ φ₂ h₂ a b ha hb hab => ?_⟩
  rcases ha.eq_or_lt with rfl | ha
  · rw [show b = 1 by linarith]; simp
  rcases hb.eq_or_lt with rfl | hb
  · rw [show a = 1 by linarith]; simp
  have h₃ := d.range_convex h₁ h₂ ha.le hb.le hab
  -- the shape
  have s : a * d.shapes φ₁ + b * d.shapes φ₂ ≤ d.shapes (a • φ₁ + b • φ₂) := by
    unfold Inspected.shapes
    cases h : d.shape with
    | none => simp
    | some k =>
      have := strictConcaveOn_log_Ioi.concaveOn.2 (h₁ k h) (h₂ k h) ha.le hb.le hab
      simp only [smul_eq_mul, Option.elim_some, Pi.add_apply, Pi.smul_apply] at this ⊢
      have := mul_le_mul_of_nonneg_left this
        (Nat.cast_nonneg (α := ℝ) (∑ i, (d.unit i).known))
      linarith
  -- given the frailty
  have cond (g : γ) (w v : ℝ) : a * log (d.lik φ₁ g (exp w)) + b * log (d.lik φ₂ g (exp v)) ≤
      log (d.lik (a • φ₁ + b • φ₂) g (exp (a * w + b * v))) := by
    unfold Inspected.lik
    rw [log_prod fun i _ => (Unit.lik_pos (hd i) h₁ (exp_pos w)).ne',
      log_prod fun i _ => (Unit.lik_pos (hd i) h₂ (exp_pos v)).ne',
      log_prod fun i _ => (Unit.lik_pos (hd i) h₃ (exp_pos _)).ne',
      Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_le_sum fun i _ => Unit.log_lik_mean (hd i) h₁ h₂ ha hb hab w v
  have grp (g : γ) : a * log (∫ u, d.lik φ₁ g u ∂(law θ)) + b * log (∫ u, d.lik φ₂ g u ∂(law θ)) ≤
      log (∫ u, d.lik (a • φ₁ + b • φ₂) g u ∂(law θ)) := by
    rcases hθ.eq_or_lt with rfl | hθ
    · have := cond g 0 0
      simpa [h0] using this
    · set ν := 1 / θ with hν
      have hν0 : 0 < ν := by positivity
      have hθν : θ = 1 / ν := by rw [hν, one_div_one_div]
      let p : (κ → ℝ) → ℝ → ℝ := fun φ w => log (d.lik φ g (exp w)) + (r w - ν * q w)
      have pe {φ : κ → ℝ} (hφ : φ ∈ d.range) (w : ℝ) :
          d.lik φ g (exp w) * exp (r w) * exp (-(ν * q w)) = exp (p φ w) := by
        rw [exp_add, exp_log ((d.likely hd hφ g).pos _ (exp_pos w)), sub_eq_add_neg, exp_add]; ring
      have cp {φ : κ → ℝ} (hφ : φ ∈ d.range) : Continuous (p φ) := by
        have := hB.cr; have := hB.cq
        have cl : Continuous fun w => d.lik φ g (exp w) := by
          unfold Inspected.lik
          exact continuous_finsetProd _ fun i _ => ((d.unit i).lik_continuous φ).comp continuous_exp
        exact (cl.log fun w => ((d.likely hd hφ g).pos _ (exp_pos w)).ne').add (by fun_prop)
      have ip {φ : κ → ℝ} (hφ : φ ∈ d.range) : Integrable fun w => exp (p φ w) := by
        have := hM.integrable ν hν0 _ ((d.likely hd hφ g).integrable (hM.frailty _ (by positivity)))
        simpa only [pe hφ] using this
      have ps {φ : κ → ℝ} (hφ : φ ∈ d.range) :
          log (∫ u, d.lik φ g u ∂(law θ)) = A ν + log (∫ w, exp (p φ w)) := by
        have := hM.log_mean (d.likely hd hφ g) hν0
        rw [← hθν] at this
        simpa only [FrailtyCeiling.inner, pe hφ] using this
      have k := (log_integral_exp (cp h₁) (cp h₂) (ip h₁) (ip h₂) (ip h₃) ha hb hab fun x y => by
        have e1 := cond g x y
        have e2 := hB.linear x y a b hab
        have e3 : q (a * x + b * y) ≤ a * q x + b * q y := by
          simpa using hB.strict.convexOn.2 (mem_univ x) (mem_univ y) ha.le hb.le hab
        have e4 := mul_le_mul_of_nonneg_left e3 hν0.le
        simp only [p]; rw [e2]; nlinarith).1
      have hA : a * A ν + b * A ν = A ν := by rw [← add_mul, hab, one_mul]
      rw [ps h₁, ps h₂, ps h₃]; linarith
  have G := Finset.sum_le_sum fun g (_ : g ∈ Finset.univ) => grp g
  rw [Finset.sum_add_distrib, ← Finset.mul_sum, ← Finset.mul_sum] at G
  simp only [smul_eq_mul]
  unfold Inspected.logLik
  linarith

/-- **Theorem 15**, the gamma. -/
theorem gamma_inspected {d : Inspected κ ι γ} (hd : d.Legal) {θ : ℝ} (hθ : 0 ≤ θ) :
    ConcaveOn ℝ d.range fun φ => d.logLik φ (gammaLaw θ) :=
  inspected_concave hd gamma_mixes gamma_bends gammaLaw_zero hθ

/-- **Theorem 15**, the lognormal. -/
theorem lognormal_inspected {d : Inspected κ ι γ} (hd : d.Legal) {θ : ℝ} (hθ : 0 ≤ θ) :
    ConcaveOn ℝ d.range fun φ => d.logLik φ (lognormalLaw θ) :=
  inspected_concave hd lognormal_mixes lognormal_bends lognormalLaw_zero hθ

/-- **Theorem 15**, the inverse Gaussian. -/
theorem invGauss_inspected {d : Inspected κ ι γ} (hd : d.Legal) {θ : ℝ} (hθ : 0 ≤ θ) :
    ConcaveOn ℝ d.range fun φ => d.logLik φ (invGaussLaw θ) :=
  inspected_concave hd invGauss_mixes invGauss_bends invGaussLaw_zero hθ

#print axioms gamma_inspected
#print axioms lognormal_inspected
#print axioms invGauss_inspected

end Surpyval.FrailtyInspected
