/-
Bounds of a cumulative hazard whose exponent rises steeply, for Theorems 22 to 25 of
docs/proofs/degradation_joint.rst, and the last step of their proofs.
-/
import SurpyvalProofs.DegradationJointThreshold

namespace Surpyval.DegradationJointRise

open MeasureTheory ProbabilityTheory Set Filter Topology
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances
open Surpyval.DegradationJointLife

/-! ### One failure mode -/

section One

variable {ο : Type*} [Fintype ο] [Unique ο] {w : JointWay} {α β : ℝ} {E : ο → ℝ → ℝ}

/-- With one failure mode a record does not name it. -/
def Plain : JointLife ο → Prop
  | .failed _ m => m = none
  | .between _ _ m => m = none
  | .running _ => True

theorem one_surv (t : ℝ) : jointSurv w (fun _ : ο => α) (fun _ => β) E t
    = Real.exp (-jointCum w α β (E default) t) := by
  simp [jointSurv]

theorem failed_ge {t m C : ℝ} (hm : 0 ≤ m) (h1 : m ≤ jointHaz w α β (E default) t)
    (h2 : jointCum w α β (E default) t ≤ C) :
    m * Real.exp (-C) ≤ jointLifeTerm w (fun _ : ο => α) (fun _ => β) E (.failed t none) := by
  simp only [jointLifeTerm, one_surv, Fintype.sum_unique]
  exact mul_le_mul h1 (Real.exp_le_exp.2 (neg_le_neg h2)) (Real.exp_pos _).le (hm.trans h1)

theorem running_ge {t C : ℝ} (h2 : jointCum w α β (E default) t ≤ C) :
    Real.exp (-C) ≤ jointLifeTerm w (fun _ : ο => α) (fun _ => β) E (.running t) := by
  simp only [jointLifeTerm, one_surv]
  exact Real.exp_le_exp.2 (neg_le_neg h2)

theorem between_ge {l u : ℝ} (h1 : jointCum w α β (E default) l ≤ 1 / 4)
    (h2 : 2 ≤ jointCum w α β (E default) u) :
    1 / 2 ≤ jointLifeTerm w (fun _ : ο => α) (fun _ => β) E (.between l u none) := by
  simp only [jointLifeTerm, one_surv]
  have e1 : (3 : ℝ) / 4 ≤ Real.exp (-jointCum w α β (E default) l) := by
    have := Real.add_one_le_exp (-jointCum w α β (E default) l)
    linarith
  have e2 : Real.exp (-jointCum w α β (E default) u) ≤ 1 / 4 := by
    refine (Real.exp_le_exp.2 (neg_le_neg h2)).trans ?_
    have e3 := Real.add_one_le_exp 1
    have e4 : Real.exp 2 = Real.exp 1 * Real.exp 1 := by rw [← Real.exp_add]; norm_num
    rw [Real.exp_neg, one_div]
    apply inv_anti₀ (by norm_num)
    rw [e4]; nlinarith
  linarith

end One

/-! ### Integrals -/

/-- An integral over a function that rises at the rate `r` up to its end. -/
theorem integral_rise {f : ℝ → ℝ} {T M r : ℝ} (hT : 0 ≤ T) (hr : 0 < r) (hM : 0 ≤ M)
    (hf : IntervalIntegrable f volume 0 T)
    (h : ∀ x, 0 < x → x ≤ T → f x ≤ M * Real.exp (-(r * (T - x)))) :
    ∫ x in (0 : ℝ)..T, f x ≤ M / r := by
  have hd : ∀ x : ℝ, HasDerivAt (fun x => M / r * Real.exp (-(r * (T - x))))
      (M * Real.exp (-(r * (T - x)))) x := fun x => by
    have h1 : HasDerivAt (fun x : ℝ => -(r * (T - x))) r x := by
      have := (((hasDerivAt_id x).const_sub T).const_mul r).fun_neg
      exact this.congr_deriv (by ring)
    refine (h1.exp.const_mul (M / r)).congr_deriv ?_
    field_simp
  have hc : Continuous fun x : ℝ => M * Real.exp (-(r * (T - x))) := by fun_prop
  calc ∫ x in (0 : ℝ)..T, f x ≤ ∫ x in (0 : ℝ)..T, M * Real.exp (-(r * (T - x))) := by
        refine intervalIntegral.integral_mono_on_of_le_Ioo hT hf (hc.intervalIntegrable _ _)
          fun x hx => h x hx.1 hx.2.le
    _ = M / r * Real.exp (-(r * (T - T))) - M / r * Real.exp (-(r * (T - 0))) :=
        intervalIntegral.integral_eq_sub_of_hasDerivAt (fun x _ => hd x) (hc.intervalIntegrable _ _)
    _ ≤ M / r := by
        have : 0 ≤ M / r * Real.exp (-(r * (T - 0))) := by positivity
        simp only [sub_self, mul_zero, neg_zero, Real.exp_zero, mul_one]
        linarith

theorem integral_flat {f : ℝ → ℝ} {T M : ℝ} (hT : 0 ≤ T) (hf : IntervalIntegrable f volume 0 T)
    (h : ∀ x, 0 < x → x ≤ T → f x ≤ M) : ∫ x in (0 : ℝ)..T, f x ≤ T * M := by
  calc ∫ x in (0 : ℝ)..T, f x ≤ ∫ _x in (0 : ℝ)..T, M :=
        intervalIntegral.integral_mono_on_of_le_Ioo hT hf intervalIntegrable_const
          fun x hx => h x hx.1 hx.2.le
    _ = T * M := by rw [intervalIntegral.integral_const, smul_eq_mul, sub_zero]

/-- The cumulative hazard is the integral of the hazard. -/
theorem cum_eq_integral (α β : ℝ) (η : ℝ → ℝ) (t : ℝ) :
    jointCum .hazard α β η t = ∫ x in (0 : ℝ)..t, jointHaz .hazard α β η x := rfl

/-- The cumulative hazard is at least the least hazard in an interval times its length. -/
theorem cum_ge {α β : ℝ} (hα : 0 < α) (hβ : 0 < β) {η : ℝ → ℝ} (h : Tame η) {a b t m : ℝ}
    (ha : 0 ≤ a) (hab : a ≤ b) (hbt : b ≤ t)
    (hm : ∀ x, a < x → x < b → m ≤ jointHaz .hazard α β η x) :
    (b - a) * m ≤ jointCum .hazard α β η t := by
  have h1 := jointHaz_ii .hazard hα hβ h ha hab
  have h2 : ∫ x in a..b, jointHaz .hazard α β η x
      = jointCum .hazard α β η b - jointCum .hazard α β η a :=
    (intervalIntegral.integral_interval_sub_left (jointHaz_ii .hazard hα hβ h le_rfl (ha.trans hab))
      (jointHaz_ii .hazard hα hβ h le_rfl ha)).symm
  have h3 : (b - a) * m ≤ ∫ x in a..b, jointHaz .hazard α β η x := by
    rw [← smul_eq_mul, ← intervalIntegral.integral_const]
    exact intervalIntegral.integral_mono_on_of_le_Ioo hab intervalIntegrable_const h1
      fun x hx => hm x hx.1 hx.2
  have h4 := jointCum_nonneg .hazard hα hβ η ha
  have h5 := jointCum_le .hazard hα hβ h (ha.trans hab) hbt
  linarith

/-! ### The hazard with the threshold `V + log (t / T₀) + b (t - T₀)` -/

/-- `g_b(t)` of the proofs of Theorems 22 and 25. -/
noncomputable def lift (T₀ b t : ℝ) : ℝ := Real.log (t / T₀) + b * (t - T₀)

/-- `g_b` lies below its tangents. -/
theorem lift_le {T₀ b t x : ℝ} (hT : 0 < T₀) (ht : 0 < t) (hx : 0 < x) :
    lift T₀ b x ≤ lift T₀ b t - (1 / t + b) * (t - x) := by
  have h1 : Real.log (x / T₀) = Real.log (t / T₀) + Real.log (x / t) := by
    rw [← Real.log_mul (by positivity) (by positivity)]; congr 1; field_simp
  have h2 := Real.log_le_sub_one_of_pos (div_pos hx ht)
  have h3 : x / t - 1 = -(1 / t * (t - x)) := by field_simp; ring
  simp only [lift, h1]
  rw [h3] at h2
  linarith

variable {T₀ z V b K : ℝ} {η : ℝ → ℝ}

/-- The scale at which the hazard is `β e ^ (z (V + g_b(t)))`. -/
noncomputable def scaleAt (T₀ z : ℝ) : ℝ := T₀ ^ (z / (1 + z))

theorem scaleAt_pos (hT : 0 < T₀) (z : ℝ) : 0 < scaleAt T₀ z := Real.rpow_pos_of_pos hT _

theorem haz_eq (hT : 0 < T₀) (hz : 0 ≤ z) {t : ℝ} (ht : 0 < t) :
    jointHaz .hazard (scaleAt T₀ z) (1 + z) η t
      = (1 + z) * Real.exp (z * (V + lift T₀ b t) + (η t - z * (V + b * (t - T₀)))) := by
  have h1 : scaleAt T₀ z ^ (-(1 + z)) = Real.exp (-(z * Real.log T₀)) := by
    rw [scaleAt, ← Real.rpow_mul hT.le, Real.rpow_def_of_pos hT]
    congr 1
    have : (1 + z) ≠ 0 := by positivity
    field_simp
  have h2 : t ^ (1 + z - 1) = Real.exp (z * Real.log t) := by
    rw [Real.rpow_def_of_pos ht]; congr 1; ring
  simp only [jointHaz]
  rw [h1, h2, mul_assoc, mul_assoc, ← Real.exp_add, ← Real.exp_add, lift,
    Real.log_div ht.ne' hT.ne']
  congr 2
  ring

theorem haz_le (hT : 0 < T₀) (hz : 0 ≤ z) {t : ℝ} (ht : 0 < t)
    (h : |η t - z * (V + b * (t - T₀))| ≤ K) :
    jointHaz .hazard (scaleAt T₀ z) (1 + z) η t
      ≤ (1 + z) * Real.exp K * Real.exp (z * (V + lift T₀ b t)) := by
  rw [haz_eq (V := V) (b := b) hT hz ht, mul_assoc, ← Real.exp_add]
  have := (abs_le.1 h).2
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by linarith)

theorem haz_ge (hT : 0 < T₀) (hz : 0 ≤ z) {t : ℝ} (ht : 0 < t)
    (h : |η t - z * (V + b * (t - T₀))| ≤ K) :
    (1 + z) * Real.exp (-K) * Real.exp (z * (V + lift T₀ b t))
      ≤ jointHaz .hazard (scaleAt T₀ z) (1 + z) η t := by
  rw [haz_eq (V := V) (b := b) hT hz ht, mul_assoc, ← Real.exp_add]
  have := (abs_le.1 h).1
  exact mul_le_mul_of_nonneg_left (Real.exp_le_exp.2 (by linarith)) (by linarith)

/-- Where `g_b` still rises at `T`, the cumulative hazard at `T` is at most a multiple of the hazard
over its rate. -/
theorem cum_rise (hT₀ : 0 < T₀) (hz : 0 < z) (h : Tame η) {T : ℝ} (hT : 0 < T)
    (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K) (hδ : 0 < 1 / T + b) :
    jointCum .hazard (scaleAt T₀ z) (1 + z) η T
      ≤ (1 + z) * Real.exp K * Real.exp (z * (V + lift T₀ b T)) / (z * (1 / T + b)) := by
  rw [cum_eq_integral]
  refine integral_rise hT.le (by positivity) (by positivity)
    (jointHaz_ii _ (scaleAt_pos hT₀ z) (by linarith) h le_rfl hT.le) fun x hx hxT => ?_
  refine (haz_le hT₀ hz.le hx (hη x hx.le hxT)).trans ?_
  rw [mul_assoc ((1 + z) * Real.exp K), ← Real.exp_add]
  gcongr
  have := lift_le (b := b) hT₀ hT hx
  nlinarith

/-- Where `V + g_b` stays below `-a`, the cumulative hazard is small. -/
theorem cum_flat (hT₀ : 0 < T₀) (hz : 0 ≤ z) (h : Tame η) {T a : ℝ} (hT : 0 ≤ T)
    (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K)
    (ha : ∀ x, 0 < x → x ≤ T → V + lift T₀ b x ≤ -a) :
    jointCum .hazard (scaleAt T₀ z) (1 + z) η T
      ≤ T * ((1 + z) * Real.exp K * Real.exp (-(z * a))) := by
  rw [cum_eq_integral]
  refine integral_flat hT (jointHaz_ii _ (scaleAt_pos hT₀ z) (by linarith) h le_rfl hT)
    fun x hx hxT => ?_
  refine (haz_le hT₀ hz hx (hη x hx.le hxT)).trans ?_
  gcongr
  have := ha x hx hxT
  nlinarith

/-- Where `V + g_b` is above `a` over an interval, it is large. -/
theorem cum_steep (hT₀ : 0 < T₀) (hz : 0 ≤ z) (h : Tame η) {c d T a : ℝ} (hc : 0 ≤ c) (hcd : c ≤ d)
    (hdT : d ≤ T) (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K)
    (ha : ∀ x, c < x → x < d → a ≤ V + lift T₀ b x) :
    (d - c) * ((1 + z) * Real.exp (-K) * Real.exp (z * a))
      ≤ jointCum .hazard (scaleAt T₀ z) (1 + z) η T := by
  refine cum_ge (scaleAt_pos hT₀ z) (by linarith) h hc hcd hdT fun x hx hxd => ?_
  have hx0 := hc.trans_lt hx
  refine le_trans ?_ (haz_ge hT₀ hz hx0 (hη x hx0.le (hxd.le.trans hdT)))
  gcongr
  exact ha x hx hxd

/-! ### On the way -/

theorem tendsto_inv_pow (n : ℕ) (hn : n ≠ 0) : Tendsto (fun s : ℝ => s⁻¹ ^ n) (𝓝[>] 0) atTop :=
  (tendsto_pow_atTop hn).comp tendsto_inv_nhdsGT_zero

/-- `(1 + x ^ 2) e ^ (- a x)` goes to 0, with `x = s ^ (-n)`. -/
theorem tendsto_small {a : ℝ} (ha : 0 < a) (n : ℕ) (hn : n ≠ 0) :
    Tendsto (fun s : ℝ => (1 + (s⁻¹ ^ n) ^ 2) * Real.exp (-(a * s⁻¹ ^ n))) (𝓝[>] 0) (𝓝 0) := by
  have h : Tendsto (fun x : ℝ => (1 + x ^ 2) * Real.exp (-(a * x))) atTop (𝓝 0) := by
    have h1 := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 2 a ha
    have h2 := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 0 a ha
    have h3 := h2.add h1
    rw [add_zero] at h3
    refine h3.congr fun x => ?_
    rw [Real.rpow_zero, Real.rpow_ofNat, neg_mul]
    ring
  exact h.comp (tendsto_inv_pow n hn)

theorem prod_zpow_sum {I : Type*} (S : Finset I) {s : ℝ} (hs : s ≠ 0) (e : I → ℤ) :
    ∏ i ∈ S, s ^ e i = s ^ ∑ i ∈ S, e i := by
  classical
  induction S using Finset.induction_on with
  | empty => simp
  | insert a S ha ih => rw [Finset.prod_insert ha, Finset.sum_insert ha, ih, zpow_add₀ hs]

/-- If each factor stays above a multiple of a power of `s`, as `s` goes to 0, and the powers add up
to one below 0, the product has no upper limit. -/
theorem prod_runs_off {I : Type*} [Fintype I] {F : ℝ → I → ℝ≥0∞} (e : I → ℤ) (he : ∑ i, e i < 0)
    (h : ∀ i, ∃ c : ℝ, 0 < c ∧ ∀ᶠ s : ℝ in 𝓝[>] 0, ENNReal.ofReal (c * s ^ e i) ≤ F s i)
    {G : ℝ → Prop} (hG : ∀ᶠ s in 𝓝[>] 0, G s) {M : ℝ≥0∞} (hM : M < ⊤) :
    ∃ s : ℝ, 0 < s ∧ G s ∧ M < ∏ i, F s i := by
  choose c hc hF using h
  have hP : 0 < ∏ i, c i := Finset.prod_pos fun i _ => hc i
  obtain ⟨n, hn⟩ : ∃ n : ℕ, ∑ i, e i = -(n : ℤ) := ⟨(-∑ i, e i).toNat, by omega⟩
  have hn0 : n ≠ 0 := by rintro rfl; simp at hn; omega
  have h1 : Tendsto (fun s : ℝ => (∏ i, c i) * s⁻¹ ^ n) (𝓝[>] 0) atTop :=
    (tendsto_inv_pow n hn0).const_mul_atTop hP
  have h2 : ∀ᶠ s in 𝓝[>] (0 : ℝ), M.toReal < (∏ i, c i) * s⁻¹ ^ n := h1.eventually_gt_atTop _
  have h3 : ∀ᶠ s in 𝓝[>] (0 : ℝ), ∀ i, ENNReal.ofReal (c i * s ^ e i) ≤ F s i :=
    eventually_all.2 hF
  have h4 : ∀ᶠ s in 𝓝[>] (0 : ℝ), 0 < s := self_mem_nhdsWithin
  obtain ⟨s, hs1, hs2, hs3, hs4⟩ := (h2.and (h3.and (h4.and hG))).exists
  refine ⟨s, hs3, hs4, lt_of_lt_of_le ?_ (Finset.prod_le_prod fun i _ => hs2 i)⟩
  rw [← ENNReal.ofReal_prod_of_nonneg fun i _ => by have := (hc i).le; positivity,
    ← ENNReal.ofReal_toReal hM.ne, ENNReal.ofReal_lt_ofReal_iff_of_nonneg ENNReal.toReal_nonneg]
  refine hs1.trans_le (le_of_eq ?_)
  rw [Finset.prod_mul_distrib, prod_zpow_sum _ hs3.ne', hn, zpow_neg, zpow_natCast,
    inv_pow]

end Surpyval.DegradationJointRise
