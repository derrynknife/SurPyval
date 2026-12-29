/-
The life of an item in a joint model, given its paths (docs/proofs/degradation_joint.rst, "Joint
models"): facts of the Weibull hazard and the Weibull clock whose exponent changes with the age.
-/
import SurpyvalProofs.DegradationJointModel

namespace Surpyval.DegradationJointLife

open MeasureTheory Set intervalIntegral
open scoped BigOperators
open Surpyval.DegradationJointModel

/-- An exponent that is measurable, and bounded up to every age. (That of a path's value, slope or
area is, with a lag or without one, for a path that is a polynomial or a spline.) -/
structure Tame (η : ℝ → ℝ) : Prop where
  meas : Measurable η
  bdd : ∀ T : ℝ, ∃ K : ℝ, ∀ t, 0 ≤ t → t ≤ T → |η t| ≤ K

/-- The age used up. -/
noncomputable def used (η : ℝ → ℝ) (t : ℝ) : ℝ := ∫ x in (0 : ℝ)..t, Real.exp (η x)

variable {η : ℝ → ℝ}

theorem ii_of_le {f g : ℝ → ℝ} {a b : ℝ} (hab : a ≤ b) (hf : Measurable f)
    (hg : IntervalIntegrable g volume a b) (h : ∀ x, a < x → x ≤ b → |f x| ≤ g x) :
    IntervalIntegrable f volume a b := by
  rw [intervalIntegrable_iff_integrableOn_Ioc_of_le hab] at *
  refine Integrable.mono' hg hf.aestronglyMeasurable ?_
  exact (ae_restrict_mem measurableSet_Ioc).mono fun x hx => h x hx.1 hx.2

theorem Tame.exp_ii (h : Tame η) {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) :
    IntervalIntegrable (fun x => Real.exp (η x)) volume a b := by
  obtain ⟨K, hK⟩ := h.bdd b
  refine ii_of_le hab (h.meas.exp) (g := fun _ => Real.exp K) intervalIntegrable_const
    fun x h1 h2 => ?_
  rw [abs_of_pos (Real.exp_pos _)]
  exact Real.exp_le_exp.2 ((le_abs_self _).trans (hK x (ha.trans h1.le) h2))

theorem Tame.used_sub (h : Tame η) {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) :
    used η b - used η a = ∫ x in a..b, Real.exp (η x) :=
  integral_interval_sub_left (h.exp_ii le_rfl (ha.trans hab)) (h.exp_ii le_rfl ha)

/-- The age used up over an interval lies between multiples of its length. -/
theorem Tame.used_between (h : Tame η) {K a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b)
    (hK : ∀ t, a ≤ t → t ≤ b → |η t| ≤ K) :
    (b - a) * Real.exp (-K) ≤ used η b - used η a
      ∧ used η b - used η a ≤ (b - a) * Real.exp K := by
  rw [h.used_sub ha hab]
  constructor
  · rw [← smul_eq_mul, ← intervalIntegral.integral_const]
    refine integral_mono_on hab intervalIntegrable_const (h.exp_ii ha hab) fun x hx => ?_
    exact Real.exp_le_exp.2 (abs_le.1 (hK x hx.1 hx.2)).1
  · rw [← smul_eq_mul, ← intervalIntegral.integral_const]
    refine integral_mono_on hab (h.exp_ii ha hab) intervalIntegrable_const fun x hx => ?_
    exact Real.exp_le_exp.2 (abs_le.1 (hK x hx.1 hx.2)).2

theorem used_zero : used η 0 = 0 := integral_same

theorem Tame.used_lt (h : Tame η) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : used η a < used η b := by
  obtain ⟨K, hK⟩ := h.bdd b
  have := (h.used_between ha hab.le fun t h1 h2 => hK t (ha.trans h1) h2).1
  have : 0 < (b - a) * Real.exp (-K) := mul_pos (by linarith) (Real.exp_pos _)
  linarith

theorem Tame.used_pos (h : Tame η) {t : ℝ} (ht : 0 < t) : 0 < used η t := by
  simpa [used_zero] using h.used_lt le_rfl ht

theorem used_nonneg {t : ℝ} (ht : 0 ≤ t) : 0 ≤ used η t :=
  integral_nonneg ht fun _ _ => (Real.exp_pos _).le

theorem measurable_primitive {Θ : Type*} [MeasurableSpace Θ] {f : Θ → ℝ → ℝ}
    (hf : Measurable (Function.uncurry f)) :
    Measurable fun p : Θ × ℝ => ∫ x in (0 : ℝ)..p.2, f p.1 x := by
  have hA : MeasurableSet {q : (Θ × ℝ) × ℝ | 0 < q.2 ∧ q.2 ≤ q.1.2} := by
    show MeasurableSet ({q : (Θ × ℝ) × ℝ | 0 < q.2} ∩ {q | q.2 ≤ q.1.2})
    exact (measurableSet_lt measurable_const measurable_snd).inter
      (measurableSet_le measurable_snd (measurable_snd.comp measurable_fst))
  have hB : MeasurableSet {q : (Θ × ℝ) × ℝ | q.1.2 < q.2 ∧ q.2 ≤ 0} := by
    show MeasurableSet ({q : (Θ × ℝ) × ℝ | q.1.2 < q.2} ∩ {q | q.2 ≤ 0})
    exact (measurableSet_lt (measurable_snd.comp measurable_fst) measurable_snd).inter
      (measurableSet_le measurable_snd measurable_const)
  have hf' : Measurable fun q : (Θ × ℝ) × ℝ => f q.1.1 q.2 :=
    hf.comp ((measurable_fst.comp measurable_fst).prodMk measurable_snd)
  have h1 := ((hf'.indicator hA).stronglyMeasurable.integral_prod_right' (ν := volume)).measurable
  have h2 := ((hf'.indicator hB).stronglyMeasurable.integral_prod_right' (ν := volume)).measurable
  convert h1.sub h2 using 1
  funext p
  simp only [Pi.sub_apply]
  rw [intervalIntegral, ← MeasureTheory.integral_indicator measurableSet_Ioc,
    ← MeasureTheory.integral_indicator measurableSet_Ioc]
  rfl

theorem Tame.used_meas (h : Tame η) : Measurable (used η) := by
  have h1 : Measurable (Function.uncurry fun (_ : Unit) x => Real.exp (η x)) :=
    h.meas.exp.comp measurable_snd
  have h2 := measurable_primitive h1
  have h3 : Measurable fun t : ℝ => ((), t) := measurable_prodMk_left
  have h4 := h2.comp h3
  exact h4

/-! ### The hazard and the cumulative hazard -/

variable {α β : ℝ}

theorem jointCum_zero (w : JointWay) (hβ : 0 < β) : jointCum w α β η 0 = 0 := by
  cases w <;> simp [jointCum, hβ.ne']

theorem jointHaz_pos (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {t : ℝ} (ht : 0 < t) :
    0 < jointHaz w α β η t := by
  cases w
  · simp only [jointHaz]; positivity
  · have := h.used_pos ht
    simp only [used] at this
    simp only [jointHaz]; positivity

theorem jointHaz_meas (w : JointWay) (h : Tame η) : Measurable (jointHaz w α β η) := by
  have := h.meas
  cases w
  · change Measurable fun t : ℝ => β * α ^ (-β) * t ^ (β - 1) * Real.exp (η t)
    fun_prop
  · have h2 := h.used_meas
    change Measurable fun t => β * α ^ (-β) * (used η t) ^ (β - 1) * Real.exp (η t)
    fun_prop

theorem jointHaz_ii (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {a b : ℝ} (ha : 0 ≤ a)
    (hab : a ≤ b) : IntervalIntegrable (jointHaz w α β η) volume a b := by
  obtain ⟨K, hK⟩ := h.bdd b
  have hr : ∀ c, IntervalIntegrable (fun x : ℝ => c * x ^ (β - 1)) volume a b := fun c =>
    (intervalIntegrable_rpow' (by linarith)).const_mul c
  cases w
  · refine ii_of_le hab (jointHaz_meas _ h) (hr (β * α ^ (-β) * Real.exp K)) fun x h1 h2 => ?_
    have hx : 0 < x := ha.trans_lt h1
    rw [abs_of_pos (jointHaz_pos .hazard hα hβ h hx)]
    have := Real.exp_le_exp.2 ((le_abs_self _).trans (hK x hx.le h2))
    simp only [jointHaz]
    calc β * α ^ (-β) * x ^ (β - 1) * Real.exp (η x)
        ≤ β * α ^ (-β) * x ^ (β - 1) * Real.exp K := by gcongr
      _ = _ := by ring
  · refine ii_of_le hab (jointHaz_meas _ h)
      (hr (β * α ^ (-β) * Real.exp (|β - 1| * K) * Real.exp K)) fun x h1 h2 => ?_
    have hx : 0 < x := ha.trans_lt h1
    rw [abs_of_pos (jointHaz_pos .clock hα hβ h hx)]
    have h3 := Real.exp_le_exp.2 ((le_abs_self _).trans (hK x hx.le h2))
    have h4 := h.used_between le_rfl hx.le fun t h5 h6 => hK t h5 (h6.trans h2)
    rw [used_zero, sub_zero, sub_zero] at h4
    have hu : used η x ^ (β - 1) ≤ x ^ (β - 1) * Real.exp (|β - 1| * K) := by
      rcases le_total 0 (β - 1) with hb | hb
      · calc used η x ^ (β - 1) ≤ (x * Real.exp K) ^ (β - 1) :=
              Real.rpow_le_rpow (h.used_pos hx).le h4.2 hb
          _ = _ := by
            rw [Real.mul_rpow hx.le (Real.exp_pos _).le, ← Real.exp_mul, abs_of_nonneg hb,
              mul_comm K]
      · calc used η x ^ (β - 1) ≤ (x * Real.exp (-K)) ^ (β - 1) :=
              Real.rpow_le_rpow_of_nonpos (by positivity) h4.1 hb
          _ = _ := by
            rw [Real.mul_rpow hx.le (Real.exp_pos _).le, ← Real.exp_mul, abs_of_nonpos hb]
            congr 2; ring
    change β * α ^ (-β) * used η x ^ (β - 1) * Real.exp (η x) ≤ _
    have := (h.used_pos hx).le
    calc β * α ^ (-β) * used η x ^ (β - 1) * Real.exp (η x)
        ≤ β * α ^ (-β) * (x ^ (β - 1) * Real.exp (|β - 1| * K)) * Real.exp K := by gcongr
      _ = _ := by ring

theorem jointCum_lt (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {a b : ℝ} (ha : 0 ≤ a)
    (hab : a < b) : jointCum w α β η a < jointCum w α β η b := by
  cases w
  · have h1 := jointHaz_ii .hazard hα hβ h ha hab.le
    have h2 := jointHaz_ii .hazard hα hβ h le_rfl ha
    have h3 := jointHaz_ii .hazard hα hβ h le_rfl (ha.trans hab.le)
    have h4 : 0 < ∫ x in a..b, jointHaz .hazard α β η x :=
      intervalIntegral_pos_of_pos_on h1 (fun x hx => jointHaz_pos _ hα hβ h (ha.trans_lt hx.1)) hab
    rw [← integral_interval_sub_left h3 h2] at h4
    exact sub_pos.1 h4
  · have h1 := h.used_lt ha hab
    have h2 := used_nonneg (η := η) ha
    simp only [used] at h1 h2
    simp only [jointCum]
    gcongr

theorem jointCum_le (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {a b : ℝ} (ha : 0 ≤ a)
    (hab : a ≤ b) : jointCum w α β η a ≤ jointCum w α β η b := by
  rcases hab.eq_or_lt with rfl | hab
  · exact le_rfl
  · exact (jointCum_lt w hα hβ h ha hab).le

theorem jointCum_pos (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {t : ℝ} (ht : 0 < t) :
    0 < jointCum w α β η t := by
  simpa [jointCum_zero w hβ] using jointCum_lt w hα hβ h le_rfl ht

/-! ### Measurable in the paths -/

variable {Θ : Type*} [MeasurableSpace Θ] {e : Θ → ℝ → ℝ}

theorem jointCum_meas₂ (w : JointWay) (he : Measurable (Function.uncurry e)) :
    Measurable fun p : Θ × ℝ => jointCum w α β (e p.1) p.2 := by
  cases w
  · refine measurable_primitive
      (f := fun θ x => β * α ^ (-β) * x ^ (β - 1) * Real.exp (e θ x)) ?_
    have : Measurable fun p : Θ × ℝ => e p.1 p.2 := he
    change Measurable fun p : Θ × ℝ => β * α ^ (-β) * p.2 ^ (β - 1) * Real.exp (e p.1 p.2)
    fun_prop
  · have := measurable_primitive (f := fun θ x => Real.exp (e θ x)) (he.exp)
    simp only [jointCum]
    fun_prop

theorem jointHaz_meas₂ (w : JointWay) (he : Measurable (Function.uncurry e)) :
    Measurable fun p : Θ × ℝ => jointHaz w α β (e p.1) p.2 := by
  have h1 : Measurable fun p : Θ × ℝ => e p.1 p.2 := he
  cases w
  · simp only [jointHaz]
    fun_prop
  · have := measurable_primitive (f := fun θ x => Real.exp (e θ x)) (he.exp)
    simp only [jointHaz]
    fun_prop

/-! ### What a life adds -/

variable {ο : Type*} [Fintype ο] {A B : ο → ℝ} {E : ο → ℝ → ℝ}

theorem at_age {G : Θ × ℝ → ℝ} (h : Measurable G) (t : ℝ) : Measurable fun θ => G (θ, t) :=
  h.comp measurable_prodMk_right

theorem at_path {G : Θ × ℝ → ℝ} (h : Measurable G) (θ : Θ) : Measurable fun t => G (θ, t) :=
  h.comp measurable_prodMk_left

theorem jointSurv_meas₂ (w : JointWay) {F : Θ → ο → ℝ → ℝ}
    (hF : ∀ o, Measurable (Function.uncurry fun θ => F θ o)) :
    Measurable fun p : Θ × ℝ => jointSurv w A B (F p.1) p.2 := by
  simp only [jointSurv]
  exact (Finset.measurable_fun_sum _ fun o _ => jointCum_meas₂ w (hF o)).neg.exp

theorem jointLifeTerm_meas (w : JointWay) {F : Θ → ο → ℝ → ℝ}
    (hF : ∀ o, Measurable (Function.uncurry fun θ => F θ o)) (life : JointLife ο) :
    Measurable fun θ => jointLifeTerm w A B (F θ) life := by
  have hS : ∀ t, Measurable fun θ => jointSurv w A B (F θ) t := by
    intro t
    have := at_age (jointSurv_meas₂ (A := A) (B := B) w hF) t
    exact this
  have hH : ∀ o t, Measurable fun θ => jointHaz w (A o) (B o) (F θ o) t := by
    intro o t
    have := at_age (jointHaz_meas₂ (α := A o) (β := B o) w (hF o)) t
    exact this
  cases life with
  | running s => exact hS s
  | failed t o =>
    cases o with
    | some o => exact (hH o t).mul (hS t)
    | none => exact (Finset.measurable_fun_sum _ fun o _ => hH o t).mul (hS t)
  | between l u o =>
    cases o with
    | none => exact (hS l).sub (hS u)
    | some o =>
      have h1 : Measurable fun p : Θ × ℝ =>
          jointHaz w (A o) (B o) (F p.1 o) p.2 * jointSurv w A B (F p.1) p.2 :=
        (jointHaz_meas₂ w (hF o)).mul (jointSurv_meas₂ w hF)
      have h2 := (h1.stronglyMeasurable.integral_prod_right' (ν := volume.restrict (Ioc l u)))
      have h3 := (h1.stronglyMeasurable.integral_prod_right' (ν := volume.restrict (Ioc u l)))
      have h4 : (fun θ => jointLifeTerm w A B (F θ) (.between l u (some o))) = fun θ =>
          (∫ x in Ioc l u, jointHaz w (A o) (B o) (F θ o) x * jointSurv w A B (F θ) x)
            - ∫ x in Ioc u l, jointHaz w (A o) (B o) (F θ o) x * jointSurv w A B (F θ) x := rfl
      rw [h4]
      exact h2.measurable.sub h3.measurable

theorem jointSurv_meas (w : JointWay) (hE : ∀ o, Tame (E o)) : Measurable (jointSurv w A B E) := by
  have h1 := jointSurv_meas₂ (Θ := Unit) (A := A) (B := B) w (F := fun _ => E)
    fun o => (hE o).meas.comp measurable_snd
  have h2 := at_path h1 ()
  exact h2

/-- The part of the chance to fail by mode `o` next to an age is integrable. -/
theorem part_ii (w : JointWay) (hA : ∀ o, 0 < A o) (hB : ∀ o, 0 < B o) (hE : ∀ o, Tame (E o))
    (o : ο) {a b : ℝ} (ha : 0 ≤ a) (hab : a ≤ b) :
    IntervalIntegrable (fun x => jointHaz w (A o) (B o) (E o) x * jointSurv w A B E x)
      volume a b := by
  refine ii_of_le hab ((jointHaz_meas w (hE o)).mul (jointSurv_meas w hE))
    (jointHaz_ii w (hA o) (hB o) (hE o) ha hab) fun x h1 _ => ?_
  have hx := ha.trans_lt h1
  have h2 := jointHaz_pos w (hA o) (hB o) (hE o) hx
  rw [abs_of_pos (mul_pos h2 (jointSurv_pos _ _ _ _ _))]
  exact mul_le_of_le_one_right h2.le (jointSurv_le_one w hA hB _ hx.le)

theorem jointSurv_lt [Nonempty ο] (w : JointWay) (hA : ∀ o, 0 < A o) (hB : ∀ o, 0 < B o)
    (hE : ∀ o, Tame (E o)) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) :
    jointSurv w A B E b < jointSurv w A B E a := by
  rw [jointSurv, jointSurv, Real.exp_lt_exp, neg_lt_neg_iff]
  exact Finset.sum_lt_sum_of_nonempty Finset.univ_nonempty fun o _ =>
    jointCum_lt w (hA o) (hB o) (hE o) ha hab

/-- What a life adds is above 0. -/
theorem jointLifeTerm_pos [Nonempty ο] (w : JointWay) (hA : ∀ o, 0 < A o) (hB : ∀ o, 0 < B o)
    (hE : ∀ o, Tame (E o)) {life : JointLife ο} (hl : LifeSound life) :
    0 < jointLifeTerm w A B E life := by
  cases life with
  | running s => exact jointSurv_pos _ _ _ _ _
  | failed t o =>
    cases o with
    | some o => exact mul_pos (jointHaz_pos w (hA o) (hB o) (hE o) hl) (jointSurv_pos _ _ _ _ _)
    | none =>
      exact mul_pos (Finset.sum_pos (fun o _ => jointHaz_pos w (hA o) (hB o) (hE o) hl)
        Finset.univ_nonempty) (jointSurv_pos _ _ _ _ _)
  | between l u o =>
    cases o with
    | none => exact sub_pos.2 (jointSurv_lt w hA hB hE hl.1 hl.2)
    | some o =>
      exact intervalIntegral_pos_of_pos_on (part_ii w hA hB hE o hl.1 hl.2.le)
        (fun x hx => mul_pos (jointHaz_pos w (hA o) (hB o) (hE o) (hl.1.trans_lt hx.1))
          (jointSurv_pos _ _ _ _ _)) hl.2

/-! ### The exponents of an item -/

variable {ι κ μ ρ Λ ζ : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ]

/-- What the hazard follows is measurable in the age, and bounded up to every age: as a path's
value, slope and area are, weighted or with a lag, for a path that is a polynomial or a spline. -/
structure JointItem.Steady (i : JointItem ι κ μ ρ Λ ζ ο) : Prop where
  own_meas : ∀ l a, Measurable fun t => i.own l t a
  shared_meas : ∀ l a, Measurable fun t => i.shared l t a
  own_bdd : ∀ T : ℝ, ∃ K : ℝ, ∀ l t a, 0 ≤ t → t ≤ T → |i.own l t a| ≤ K
  shared_bdd : ∀ T : ℝ, ∃ K : ℝ, ∀ l t a, 0 ≤ t → t ≤ T → |i.shared l t a| ≤ K

variable {i : JointItem ι κ μ ρ Λ ζ ο}

omit [Fintype ρ] [Fintype ο] [DecidableEq ι] in
theorem Steady.exponent_meas₂ (h : JointItem.Steady i) (p : JointParameters ι κ μ ρ Λ ζ ο) (o : ο) :
    Measurable (Function.uncurry fun θ : ι → ℝ => jointExponent p i θ o) := by
  have h1 := h.own_meas
  have h2 := h.shared_meas
  change Measurable fun q : (ι → ℝ) × ℝ => jointExponent p i q.1 o q.2
  simp only [jointExponent, dotProduct]
  have h3 : ∀ l a, Measurable fun q : (ι → ℝ) × ℝ => i.own l q.2 a := fun l a =>
    (h1 l a).comp measurable_snd
  have h4 : ∀ l a, Measurable fun q : (ι → ℝ) × ℝ => i.shared l q.2 a := fun l a =>
    (h2 l a).comp measurable_snd
  fun_prop

theorem dot_le {γ : Type*} [Fintype γ] {a b : γ → ℝ} {K : ℝ} (h : ∀ j, |a j| ≤ K) :
    |dotProduct a b| ≤ K * ∑ j, |b j| := by
  rw [Finset.mul_sum]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun j _ => ?_)
  rw [abs_mul]
  exact mul_le_mul_of_nonneg_right (h j) (abs_nonneg _)

omit [Fintype ρ] [Fintype ο] [DecidableEq ι] in
theorem Steady.tame (h : JointItem.Steady i) (p : JointParameters ι κ μ ρ Λ ζ ο) (θ : ι → ℝ)
    (o : ο) : Tame (jointExponent p i θ o) where
  meas := at_path (G := fun q : (ι → ℝ) × ℝ => jointExponent p i q.1 o q.2)
    (Steady.exponent_meas₂ h p o) θ
  bdd T := by
    obtain ⟨K, hK⟩ := h.own_bdd T
    obtain ⟨K', hK'⟩ := h.shared_bdd T
    refine ⟨|dotProduct (p.effect o) i.covariate|
      + ∑ l, |p.link o l| * (K * ∑ a, |θ a| + K' * ∑ a, |p.shared a|), fun t h0 h1 => ?_⟩
    refine (abs_add_le _ _).trans (add_le_add le_rfl ?_)
    refine (Finset.abs_sum_le_sum_abs _ _).trans (Finset.sum_le_sum fun l _ => ?_)
    rw [abs_mul]
    refine mul_le_mul_of_nonneg_left ((abs_add_le _ _).trans (add_le_add ?_ ?_)) (abs_nonneg _)
    · exact dot_le fun a => hK l t a h0 h1
    · exact dot_le fun a => hK' l t a h0 h1

omit [Fintype ρ] in
theorem jointReadings_meas (p : JointParameters ι κ μ ρ Λ ζ ο) (i : JointItem ι κ μ ρ Λ ζ ο) :
    Measurable (jointReadings p i) := by
  unfold jointReadings
  refine Finset.measurable_fun_prod _ fun j _ => ?_
  simp only [ProbabilityTheory.gaussianPDFReal, dotProduct]
  fun_prop

omit [Fintype ρ] in
theorem jointReadings_pos {p : JointParameters ι κ μ ρ Λ ζ ο} (hp : ∀ l, 0 < p.noise l)
    (i : JointItem ι κ μ ρ Λ ζ ο) (θ : ι → ℝ) : 0 < jointReadings p i θ :=
  Finset.prod_pos fun j _ => ProbabilityTheory.gaussianPDFReal_pos _ _ _
    (Real.toNNReal_pos.2 (pow_pos (hp _) 2)).ne'

end Surpyval.DegradationJointLife
