/-
What a life adds in a joint model is continuous in the parameters, for the last part of Theorem 20
of docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointDensity

set_option linter.unusedSectionVars false

namespace Surpyval.DegradationJointLimits

open MeasureTheory Set Filter Topology
open scoped BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife

/-- The hazard at `y` is at most a multiple of that of the Weibull law. -/
theorem haz_le_pow (w : JointWay) {α β K T : ℝ} {η : ℝ → ℝ} (hα : 0 < α) (hβ : 0 < β) (h : Tame η)
    (hK : ∀ t, 0 ≤ t → t ≤ T → |η t| ≤ K) {y : ℝ} (hy : 0 < y) (hyT : y ≤ T) :
    jointHaz w α β η y ≤ β * α ^ (-β) * Real.exp ((|β - 1| + 1) * K) * y ^ (β - 1) := by
  have hK0 : 0 ≤ K := (abs_nonneg _).trans (hK y hy.le hyT)
  have h3 := Real.exp_le_exp.2 ((le_abs_self _).trans (hK y hy.le hyT))
  have e1 : Real.exp ((|β - 1| + 1) * K) = Real.exp (|β - 1| * K) * Real.exp K := by
    rw [← Real.exp_add]; congr 1; ring
  cases w
  · simp only [jointHaz]
    have e2 : 1 ≤ Real.exp (|β - 1| * K) := Real.one_le_exp (by positivity)
    calc β * α ^ (-β) * y ^ (β - 1) * Real.exp (η y)
        ≤ β * α ^ (-β) * y ^ (β - 1) * (Real.exp (|β - 1| * K) * Real.exp K) := by
          gcongr
          exact h3.trans (le_mul_of_one_le_left (Real.exp_pos _).le e2)
      _ = _ := by rw [e1]; ring
  · have h4 := h.used_between le_rfl hy.le fun t h5 h6 => hK t h5 (h6.trans hyT)
    rw [used_zero, sub_zero, sub_zero] at h4
    have hu : used η y ^ (β - 1) ≤ y ^ (β - 1) * Real.exp (|β - 1| * K) := by
      rcases le_total 0 (β - 1) with hb | hb
      · calc used η y ^ (β - 1) ≤ (y * Real.exp K) ^ (β - 1) :=
              Real.rpow_le_rpow (h.used_pos hy).le h4.2 hb
          _ = _ := by
            rw [Real.mul_rpow hy.le (Real.exp_pos _).le, ← Real.exp_mul, abs_of_nonneg hb,
              mul_comm K]
      · calc used η y ^ (β - 1) ≤ (y * Real.exp (-K)) ^ (β - 1) :=
              Real.rpow_le_rpow_of_nonpos (by positivity) h4.1 hb
          _ = _ := by
            rw [Real.mul_rpow hy.le (Real.exp_pos _).le, ← Real.exp_mul, abs_of_nonpos hb]
            congr 2; ring
    change β * α ^ (-β) * used η y ^ (β - 1) * Real.exp (η y) ≤ _
    have := (h.used_pos hy).le
    calc β * α ^ (-β) * used η y ^ (β - 1) * Real.exp (η y)
        ≤ β * α ^ (-β) * (y ^ (β - 1) * Real.exp (|β - 1| * K)) * Real.exp K := by gcongr
      _ = _ := by rw [e1]; ring

section One

variable {X : Type*} {l : Filter X} [l.IsCountablyGenerated] {a b : X → ℝ} {α β : ℝ}
  {e : X → ℝ → ℝ} {η : ℝ → ℝ} {T K : ℝ}

/-- Laws that go to a law: the scales, the shapes and the exponents do, and the exponents stay
bounded. -/
structure Goes (l : Filter X) (a b : X → ℝ) (α β : ℝ) (e : X → ℝ → ℝ) (η : ℝ → ℝ) (T K : ℝ) :
    Prop where
  α0 : 0 < α
  β0 : 0 < β
  ha : Tendsto a l (𝓝 α)
  hb : Tendsto b l (𝓝 β)
  he : ∀ t, 0 ≤ t → t ≤ T → Tendsto (fun x => e x t) l (𝓝 (η t))
  tame : ∀ x, Tame (e x)
  tameη : Tame η
  bdd : ∀ᶠ x in l, ∀ t, 0 ≤ t → t ≤ T → |e x t| ≤ K

/-- One bound of the hazards all along. -/
theorem Goes.dominated (h : Goes l a b α β e η T K) (w : JointWay) :
    ∃ C : ℝ, 0 ≤ C ∧ ∀ᶠ x in l, 0 < a x ∧ 0 < b x ∧ ∀ y, 0 < y → y ≤ T →
      jointHaz w (a x) (b x) (e x) y ≤ C * y ^ (β / 2 - 1) := by
  have hβ := h.β0
  let f : ℝ × ℝ → ℝ := fun q => q.2 * q.1 ^ (-q.2) * Real.exp ((|q.2 - 1| + 1) * K)
    * max 1 T ^ (q.2 - β / 2)
  have hT0 : 0 < max 1 T := lt_max_of_lt_left one_pos
  have hf : ContinuousAt f (α, β) := by
    have h1 : ContinuousAt (fun q : ℝ × ℝ => q.1 ^ (-q.2)) (α, β) :=
      ContinuousAt.rpow continuousAt_fst continuousAt_snd.neg (Or.inl h.α0.ne')
    have h2 : ContinuousAt (fun q : ℝ × ℝ => max 1 T ^ (q.2 - β / 2)) (α, β) :=
      ContinuousAt.rpow continuousAt_const (by fun_prop) (Or.inl hT0.ne')
    have h3 : ContinuousAt (fun q : ℝ × ℝ => Real.exp ((|q.2 - 1| + 1) * K)) (α, β) := by fun_prop
    exact ((continuousAt_snd.mul h1).mul h3).mul h2
  have hlim : Tendsto (fun x => f (a x, b x)) l (𝓝 (f (α, β))) :=
    hf.tendsto.comp (h.ha.prodMk_nhds h.hb)
  refine ⟨|f (α, β)| + 1, by positivity, ?_⟩
  filter_upwards [hlim.eventually (Iio_mem_nhds (lt_add_one _)), h.ha.eventually
    (Ioi_mem_nhds h.α0), h.hb.eventually (Ioi_mem_nhds (by linarith : β / 2 < β)), h.bdd]
    with x h1 h2 h3 h4
  have h2' : 0 < a x := h2
  have h3' : β / 2 < b x := h3
  have h3'' : 0 < b x := by linarith
  refine ⟨h2', h3'', fun y hy hyT => (haz_le_pow w h2' h3'' (h.tame x) h4 hy hyT).trans ?_⟩
  have h5 : y ^ (b x - 1) ≤ max 1 T ^ (b x - β / 2) * y ^ (β / 2 - 1) := by
    have : y ^ (b x - 1) = y ^ (b x - β / 2) * y ^ (β / 2 - 1) := by
      rw [← Real.rpow_add hy]; congr 1; ring
    rw [this]
    gcongr
    exact hyT.trans (le_max_right _ _)
  have h1' : f (a x, b x) ≤ |f (α, β)| + 1 := by
    have h1'' : f (a x, b x) < f (α, β) + 1 := h1
    linarith [le_abs_self (f (α, β))]
  calc _ ≤ b x * a x ^ (-b x) * Real.exp ((|b x - 1| + 1) * K)
        * (max 1 T ^ (b x - β / 2) * y ^ (β / 2 - 1)) := by gcongr
    _ = f (a x, b x) * y ^ (β / 2 - 1) := by simp only [f]; ring
    _ ≤ _ := by gcongr

theorem Goes.used_tendsto (h : Goes l a b α β e η T K) {t : ℝ} (ht : 0 ≤ t) (htT : t ≤ T) :
    Tendsto (fun x => used (e x) t) l (𝓝 (used η t)) := by
  refine intervalIntegral.tendsto_integral_filter_of_dominated_convergence (fun _ => Real.exp K)
    (Eventually.of_forall fun x => ((h.tame x).meas.exp).aestronglyMeasurable) ?_
    intervalIntegrable_const (Eventually.of_forall fun y hy => ?_)
  · filter_upwards [h.bdd] with x hx
    refine Eventually.of_forall fun y hy => ?_
    rw [uIoc_of_le ht] at hy
    rw [Real.norm_eq_abs, abs_of_pos (Real.exp_pos _)]
    exact Real.exp_le_exp.2 ((le_abs_self _).trans (hx y hy.1.le (hy.2.trans htT)))
  · rw [uIoc_of_le ht] at hy
    exact (Real.continuous_exp.tendsto _).comp (h.he y hy.1.le (hy.2.trans htT))

theorem Goes.haz_tendsto (h : Goes l a b α β e η T K) (w : JointWay) {t : ℝ} (ht : 0 < t)
    (htT : t ≤ T) :
    Tendsto (fun x => jointHaz w (a x) (b x) (e x) t) l (𝓝 (jointHaz w α β η t)) := by
  have h1 : Tendsto (fun x => a x ^ (-b x)) l (𝓝 (α ^ (-β))) := h.ha.rpow h.hb.neg (Or.inl h.α0.ne')
  have h2 : Tendsto (fun x => Real.exp (e x t)) l (𝓝 (Real.exp (η t))) :=
    (Real.continuous_exp.tendsto _).comp (h.he t ht.le htT)
  have h3 : Tendsto (fun x => b x - 1) l (𝓝 (β - 1)) := h.hb.sub_const 1
  cases w
  · exact ((h.hb.mul h1).mul (tendsto_const_nhds.rpow h3 (Or.inl ht.ne'))).mul h2
  · exact ((h.hb.mul h1).mul ((h.used_tendsto ht.le htT).rpow h3
      (Or.inl (h.tameη.used_pos ht).ne'))).mul h2

theorem Goes.cum_tendsto (h : Goes l a b α β e η T K) (w : JointWay) {t : ℝ} (ht : 0 ≤ t)
    (htT : t ≤ T) :
    Tendsto (fun x => jointCum w (a x) (b x) (e x) t) l (𝓝 (jointCum w α β η t)) := by
  cases w
  · obtain ⟨C, hC, hdom⟩ := h.dominated .hazard
    have hβ := h.β0
    refine intervalIntegral.tendsto_integral_filter_of_dominated_convergence
      (F := fun x y => jointHaz .hazard (a x) (b x) (e x) y) (f := jointHaz .hazard α β η)
      (fun y => C * y ^ (β / 2 - 1))
      (Eventually.of_forall fun x => (jointHaz_meas _ (h.tame x)).aestronglyMeasurable) ?_
      ((intervalIntegral.intervalIntegrable_rpow' (by linarith)).const_mul C)
      (Eventually.of_forall fun y hy => ?_)
    · filter_upwards [hdom] with x hx
      refine Eventually.of_forall fun y hy => ?_
      rw [uIoc_of_le ht] at hy
      rw [Real.norm_eq_abs, abs_of_pos (jointHaz_pos _ hx.1 hx.2.1 (h.tame x) hy.1)]
      exact hx.2.2 y hy.1 (hy.2.trans htT)
    · rw [uIoc_of_le ht] at hy
      exact h.haz_tendsto .hazard hy.1 (hy.2.trans htT)
  · exact ((h.used_tendsto ht htT).div h.ha h.α0.ne').rpow h.hb (Or.inr h.β0)

end One

variable {ο : Type*} [Fintype ο] {X : Type*} {l : Filter X} [l.IsCountablyGenerated]
  {a b : X → ο → ℝ} {α β : ο → ℝ} {e : X → ο → ℝ → ℝ} {η : ο → ℝ → ℝ} {T K : ℝ}

theorem surv_tendsto (w : JointWay)
    (h : ∀ o, Goes l (fun x => a x o) (fun x => b x o) (α o) (β o) (fun x => e x o) (η o) T K)
    {t : ℝ} (ht : 0 ≤ t) (htT : t ≤ T) :
    Tendsto (fun x => jointSurv w (a x) (b x) (e x) t) l (𝓝 (jointSurv w α β η t)) :=
  (Real.continuous_exp.tendsto _).comp
    (tendsto_finsetSum _ fun o _ => (h o).cum_tendsto w ht htT).neg

/-- The ages of a life are at most `T`. -/
def Within (T : ℝ) : JointLife ο → Prop
  | .failed t _ => t ≤ T
  | .between _ u _ => u ≤ T
  | .running s => s ≤ T

theorem life_tendsto (w : JointWay)
    (h : ∀ o, Goes l (fun x => a x o) (fun x => b x o) (α o) (β o) (fun x => e x o) (η o) T K)
    {life : JointLife ο} (hl : LifeSound life) (hT : Within T life) :
    Tendsto (fun x => jointLifeTerm w (a x) (b x) (e x) life) l
      (𝓝 (jointLifeTerm w α β η life)) := by
  cases life with
  | running s => exact surv_tendsto w h hl hT
  | failed t m =>
    have ht : 0 < t := hl
    cases m with
    | some o => exact ((h o).haz_tendsto w ht hT).mul (surv_tendsto w h ht.le hT)
    | none =>
      exact (tendsto_finsetSum _ fun o _ => (h o).haz_tendsto w ht hT).mul
        (surv_tendsto w h ht.le hT)
  | between c u m =>
    obtain ⟨h0, hcu⟩ := (show 0 ≤ c ∧ c < u from hl)
    have huT : u ≤ T := hT
    cases m with
    | none =>
      exact (surv_tendsto w h h0 (hcu.le.trans huT)).sub (surv_tendsto w h (h0.trans hcu.le) huT)
    | some o =>
      obtain ⟨C, hC, hdom⟩ := (h o).dominated w
      have hβ := (h o).β0
      have hall : ∀ᶠ x in l, ∀ o, 0 < a x o ∧ 0 < b x o := eventually_all.2 fun o => by
        obtain ⟨_, _, h2⟩ := (h o).dominated w
        exact h2.mono fun x hx => ⟨hx.1, hx.2.1⟩
      refine intervalIntegral.tendsto_integral_filter_of_dominated_convergence
        (F := fun x y => jointHaz w (a x o) (b x o) (e x o) y * jointSurv w (a x) (b x) (e x) y)
        (f := fun y => jointHaz w (α o) (β o) (η o) y * jointSurv w α β η y)
        (fun y => C * y ^ (β o / 2 - 1))
        (Eventually.of_forall fun x => ((jointHaz_meas _ ((h o).tame x)).mul
          (jointSurv_meas w fun o => (h o).tame x)).aestronglyMeasurable) ?_
        ((intervalIntegral.intervalIntegrable_rpow' (by linarith)).const_mul C)
        (Eventually.of_forall fun y hy => ?_)
      · filter_upwards [hdom, hall] with x hx hx2
        refine Eventually.of_forall fun y hy => ?_
        rw [uIoc_of_le hcu.le] at hy
        have hy0 := h0.trans_lt hy.1
        have h1 := jointHaz_pos w hx.1 hx.2.1 ((h o).tame x) hy0
        rw [Real.norm_eq_abs, abs_of_pos (mul_pos h1 (jointSurv_pos _ _ _ _ _))]
        refine (mul_le_of_le_one_right h1.le (jointSurv_le_one w (fun o => (hx2 o).1)
          (fun o => (hx2 o).2) _ hy0.le)).trans ?_
        exact hx.2.2 y hy0 (hy.2.trans huT)
      · rw [uIoc_of_le hcu.le] at hy
        have hy0 := h0.trans_lt hy.1
        exact ((h o).haz_tendsto w hy0 (hy.2.trans huT)).mul
          (surv_tendsto w h hy0.le (hy.2.trans huT))

end Surpyval.DegradationJointLimits
