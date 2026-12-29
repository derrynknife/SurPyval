/-
A joint model with a proportional hazard has no best answer where all known ages of failure are one:
Theorem 25 of docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointLastFailure

namespace Surpyval.DegradationJointOneAge

open MeasureTheory ProbabilityTheory Set Filter Topology
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances
open Surpyval.DegradationJointLife Surpyval.DegradationJointThreshold
open Surpyval.DegradationJointRise Surpyval.DegradationJointLastFailure

/-- The way of Theorem 25, with `v = s ^ 2`: the slopes gather about `-1 / T₀` as well. -/
noncomputable def oneAgeWay (T₀ s : ℝ) : Way where
  T := T₀
  sV := s ^ 2
  sb := s
  mb := -(1 / T₀)
  ε := s ^ 4
  z := s⁻¹ ^ 4
  α := scaleAt T₀ (s⁻¹ ^ 4)
  β := 1 + s⁻¹ ^ 4

theorem oneAgeWay_fine {T₀ s : ℝ} (hT : 0 < T₀) (hs : 0 < s) (h1 : s ≤ 1) :
    (oneAgeWay T₀ s).Fine where
  ε0 := by simp only [oneAgeWay]; positivity
  ε1 := pow_le_one₀ hs.le h1
  z0 := by simp only [oneAgeWay]; positivity
  zε := (z_mul hs 4).le
  α0 := scaleAt_pos hT _
  β0 := by simp only [oneAgeWay]; positivity

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ]
  [DecidableEq ρ] [Fintype Λ] [DecidableEq Λ] [Fintype ζ] [Fintype ο] [Unique ο]
  {ia ib : ι} {r₀ : ρ} {l₀ : Λ}

omit [Unique ο] in
theorem good_of_adds' {T₀ s : ℝ} {life : JointLife ο} {R Tm K k u v : ℝ} (hV : |s ^ 2 * u| ≤ R)
    (hb : |-(1 / T₀) + s * v| ≤ R)
    (h : Adds T₀ (s⁻¹ ^ 4) K Tm (s ^ 2 * u) (-(1 / T₀) + s * v) k life) :
    (oneAgeWay T₀ s).Good .hazard life R Tm K k u v :=
  ⟨hV, hb, fun E hE hη => h E hE hη⟩

/-- Every known age of a failure is `T₀`, and no item is known to have failed before `T₀`, or only
in an interval that starts at `T₀` or later. -/
def OneAge (T₀ : ℝ) : JointLife ο → Prop
  | .failed t m => m = none ∧ t = T₀
  | .between l u m => m = none ∧ l < T₀ ∧ T₀ ≤ u
  | .running _ => True

open Classical in
/-- The power of `s = v ^ (1/2)` of an item on the way. -/
noncomputable def ageOrder (T₀ : ℝ) (life : JointLife ο) : ℤ :=
  if life = .failed T₀ none then -1 else 0

theorem oneAge_item (h : ia ≠ ib) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : Straight i ia ib r₀ l₀)
    (hst : JointItem.Steady i) (hso : i.Sound) {T₀ : ℝ} (hT₀ : 0 < T₀) (hb : OneAge T₀ i.life) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ s : ℝ in 𝓝[>] 0, ENNReal.ofReal (c * s ^ ageOrder T₀ i.life)
      ≤ jointSeen .hazard ((oneAgeWay T₀ s).parameters ia ib r₀ l₀) i := by
  have hB2 := bell_pos 2
  have hlife := hso.life
  have hself : ∀ b, lift T₀ b T₀ = 0 := fun b => by simp [lift, div_self hT₀.ne']
  have hT1 : 0 < 1 / T₀ := by positivity
  let R := 2 + T₀ + 1 / T₀
  have hR2 : 2 ≤ R := by simp only [R]; linarith
  have hTR : |T₀| ≤ R := by rw [abs_of_pos hT₀]; simp only [R]; linarith
  have hbR : ∀ s v : ℝ, 0 < s → s ≤ 1 → |v| ≤ 2 → |-(1 / T₀) + s * v| ≤ R := fun s v hs hs1 hv => by
    have h1 : |s * v| ≤ 2 := by
      rw [abs_mul, abs_of_pos hs]; exact (mul_le_of_le_one_left (abs_nonneg _) hs1).trans hv
    refine (abs_add_le _ _).trans ?_
    rw [abs_neg, abs_of_pos hT1]; simp only [R]; linarith
  have hVR : ∀ s u : ℝ, 0 < s → s ≤ 1 → |u| ≤ 2 → |s ^ 2 * u| ≤ R := fun s u hs hs1 hu => by
    rw [abs_mul, abs_of_pos (pow_pos hs 2)]
    exact (mul_le_of_le_one_left (abs_nonneg _) (pow_le_one₀ hs.le hs1)).trans (hu.trans hR2)
  cases hl : i.life with
  | failed T m =>
    rw [hl] at hb hlife
    obtain ⟨rfl, rfl⟩ := hb
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R T (by linarith)
    let c₁ := Real.exp (-K - 1) * Real.exp (-(2 * Real.exp K))
    refine ⟨c * (c₁ * bell 2 * bell 2), by positivity, ?_⟩
    filter_upwards [ev_unit, ev_pow_le 1 one_ne_zero (a := 1 / 2) (by norm_num)] with s ⟨hs, hs1⟩ hs2
    rw [pow_one] at hs2
    have ho : ageOrder T (.failed T none : JointLife ο) = -1 := by simp [ageOrder]
    -- the log of the rate
    have hlog : ∀ v ∈ Icc (1 : ℝ) 2, -1 ≤ s ^ 2 * Real.log (s * v)
        ∧ s ^ 2 * Real.log (s * v) ≤ 0 := fun v hv => by
      have hv0 : 0 < v := by linarith [hv.1]
      have hsv : 0 < s * v := mul_pos hs hv0
      have h1 := Real.one_sub_inv_le_log_of_pos hsv
      have h2 : s ^ 2 * (1 - (s * v)⁻¹) = s ^ 2 - s / v := by field_simp
      have h3 : s / v ≤ 1 := (div_le_self hs.le hv.1).trans hs1
      have h4 := mul_le_mul_of_nonneg_left h1 (sq_nonneg s)
      exact ⟨by nlinarith [sq_nonneg s], mul_nonpos_of_nonneg_of_nonpos (sq_nonneg s)
        (Real.log_nonpos hsv.le (by nlinarith [hv.2]))⟩
    have hs21 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
    have huR : ∀ v ∈ Icc (1 : ℝ) 2, ∀ u ∈ Icc (s ^ 2 * Real.log (s * v) - s ^ 2)
        (s ^ 2 * Real.log (s * v)), |u| ≤ 2 := fun v hv u hu => by
      have := hlog v hv
      exact abs_le.2 ⟨by linarith [hu.1], by linarith [hu.2]⟩
    refine le_trans (le_of_eq ?_) (hge (oneAgeWay T s) (oneAgeWay_fine hT₀ hs hs1) hTR
      (s⁻¹ ^ 4 * s * c₁) (bell 2) (s ^ 2 * bell 2) (by positivity) hB2.le
      (Or.inr ⟨Icc 1 2, measurableSet_Icc, fun v => Icc (s ^ 2 * Real.log (s * v) - s ^ 2)
        (s ^ 2 * Real.log (s * v)), fun _ => measurableSet_Icc, ?_, fun v hv => ?_,
        fun v hv u hu => ?_⟩))
    · congr 1
      rw [ho, zpow_neg_one]
      field_simp
    · have := standard_interval (R := 2) (a := 1) (b := 2) fun x hx =>
        abs_le.2 ⟨by linarith [hx.1], hx.2⟩
      convert this using 2; ring
    · have := standard_interval (R := 2) (huR v hv)
      convert this using 2; ring
    · rw [hl]
      have hv0 : 0 < v := by linarith [hv.1]
      have hsv : 0 < s * v := mul_pos hs hv0
      have hz := one_le_z hs hs1 4
      have hz0 : 0 < s⁻¹ ^ 4 := by linarith
      refine good_of_adds' (hVR s u hs hs1 (huR v hv u hu))
        (hbR s v hs hs1 (abs_le.2 ⟨by linarith, hv.2⟩)) ?_
      have e1 : s⁻¹ ^ 4 * (s ^ 2 * (s ^ 2 * Real.log (s * v))) = Real.log (s * v) := by field_simp
      have e2 : s⁻¹ ^ 4 * (s ^ 2 * (s ^ 2 * Real.log (s * v) - s ^ 2)) = Real.log (s * v) - 1 := by
        field_simp
      have h1 : s⁻¹ ^ 4 * (s ^ 2 * u) ≤ Real.log (s * v) := by
        rw [← e1]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hu.2 (sq_nonneg s)) hz0.le
      have h2 : Real.log (s * v) - 1 ≤ s⁻¹ ^ 4 * (s ^ 2 * u) := by
        rw [← e2]
        exact mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left hu.1 (sq_nonneg s)) hz0.le
      intro E hE hη
      have hrate : 1 / T + (-(1 / T) + s * v) = s * v := by ring
      refine le_trans (le_of_eq (by simp only [c₁]; ring))
        (failed_ge (m := s⁻¹ ^ 4 * s * Real.exp (-K - 1)) (C := 2 * Real.exp K)
          (by positivity) ?_ ?_)
      · refine le_trans ?_ (haz_ge hT₀ hz0.le hT₀ (hη _ T hT₀.le le_rfl))
        rw [hself, add_zero]
        have h3 : s * Real.exp (-1) ≤ Real.exp (s⁻¹ ^ 4 * (s ^ 2 * u)) := by
          refine le_trans ?_ (Real.exp_le_exp.2 h2)
          rw [sub_eq_add_neg, Real.exp_add, Real.exp_log hsv]
          have : s ≤ s * v := le_mul_of_one_le_right hs.le hv.1
          gcongr
        calc s⁻¹ ^ 4 * s * Real.exp (-K - 1)
            = s⁻¹ ^ 4 * Real.exp (-K) * (s * Real.exp (-1)) := by
              rw [sub_eq_add_neg, Real.exp_add]; ring
          _ ≤ _ := by gcongr; linarith
      · refine (cum_rise hT₀ hz0 (hE _) hT₀ (fun t h3 h4 => hη _ t h3 h4)
          (by rw [hrate]; exact hsv)).trans ?_
        rw [hrate, hself, add_zero, div_le_iff₀ (by positivity)]
        have h3 : Real.exp (s⁻¹ ^ 4 * (s ^ 2 * u)) ≤ s * v := by
          rw [← Real.exp_log hsv]; exact Real.exp_le_exp.2 h1
        calc (1 + s⁻¹ ^ 4) * Real.exp K * Real.exp (s⁻¹ ^ 4 * (s ^ 2 * u))
            ≤ (2 * s⁻¹ ^ 4) * Real.exp K * (s * v) := by gcongr; linarith
          _ = _ := by ring
  | between l u' m =>
    rw [hl] at hb hlife
    obtain ⟨rfl, hlT, hTu⟩ := hb
    obtain ⟨hl0, hlu⟩ := (show 0 ≤ l ∧ l < u' from hlife)
    have hD : 0 < T₀ - l := sub_pos.2 hlT
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R u' (by linarith)
    refine ⟨c * (1 / 2 * bell 2 * bell 2), by positivity, ?_⟩
    filter_upwards [ev_unit, ev_pow_le 1 one_ne_zero (a := (T₀ - l) / 4) (by positivity),
      ev_pow_le 1 one_ne_zero (a := 1 / 8) (by norm_num),
      ev_pow_le 2 two_ne_zero (a := T₀ / 2) (by positivity),
      ev_pow_le 2 two_ne_zero (a := T₀ ^ 2 / 8) (by positivity),
      ev_small l K (a := (T₀ - l) / 2) (c := 1 / 4) (by positivity) (by norm_num) 2 two_ne_zero,
      ((tendsto_inv_pow 2 two_ne_zero).const_mul_atTop (Real.exp_pos (-K))).eventually_ge_atTop 2]
      with s ⟨hs, hs1⟩ hsD hs8 hsT hsTT hsmall hlarge
    rw [pow_one] at hsD hs8
    have ho : ageOrder T₀ (.between l u' none : JointLife ο) = 0 := by simp [ageOrder]
    refine le_trans (le_of_eq ?_) (hge (oneAgeWay T₀ s) (oneAgeWay_fine hT₀ hs hs1) hTR
      (1 / 2) (bell 2) (bell 2) (by positivity) hB2.le
      (Or.inl ⟨Icc 1 2, measurableSet_Icc, fun _ => Icc 1 2, fun _ => measurableSet_Icc, ?_,
        fun _ _ => ?_, fun u hu v hv => ?_⟩))
    · rw [ho, zpow_zero, mul_one]
    · have := standard_interval (R := 2) (a := 1) (b := 2) fun x hx =>
        abs_le.2 ⟨by linarith [hx.1], hx.2⟩
      convert this using 2; ring
    · have := standard_interval (R := 2) (a := 1) (b := 2) fun x hx =>
        abs_le.2 ⟨by linarith [hx.1], hx.2⟩
      convert this using 2; ring
    · rw [hl]
      have hs20 : 0 < s ^ 2 := by positivity
      have hz2 := one_le_z hs hs1 2
      have hi1 := one_le_z hs hs1 1
      rw [pow_one] at hi1
      have hzz : s⁻¹ ^ 4 = (s⁻¹ ^ 2) ^ 2 := by ring
      refine good_of_adds' (hVR s u hs hs1 (abs_le.2 ⟨by linarith [hu.1], hu.2⟩))
        (hbR s v hs hs1 (abs_le.2 ⟨by linarith [hv.1], hv.2⟩)) ?_
      have hrate : 1 / T₀ + (-(1 / T₀) + s * v) = s * v := by ring
      have hV1 : s ^ 2 ≤ s ^ 2 * u := le_mul_of_one_le_right hs20.le hu.1
      have hV2 : s ^ 2 * u ≤ s ^ 2 * 2 := mul_le_mul_of_nonneg_left hu.2 hs20.le
      refine adds_between (a := s * (T₀ - l) / 2) (a' := 0) (c := T₀ - s ^ 2) (d := T₀) hT₀
        (by positivity) hl0 (by linarith) (by linarith) hTu hlu.le le_rfl (fun x hx hxl => ?_) ?_
        (fun x hx hxd => ?_) ?_
      · have e1 := lift_le (b := -(1 / T₀) + s * v) hT₀ hT₀ hx
        rw [hself, hrate] at e1
        have e2 : s * (T₀ - l) ≤ s * v * (T₀ - x) := by
          have : s ≤ s * v := le_mul_of_one_le_right hs.le hv.1
          exact mul_le_mul this (by linarith) hD.le (hs.le.trans this)
        nlinarith
      · rw [hzz]
        refine hsmall _ ?_
        calc (T₀ - l) / 2 * s⁻¹ ^ 2 ≤ (T₀ - l) / 2 * s⁻¹ ^ 2 * s⁻¹ :=
              le_mul_of_one_le_right (by positivity) hi1
          _ = _ := by field_simp
      · -- next to `T₀` the curve is hardly below 0
        have hx0 : 0 < x := by linarith
        have hx2 : T₀ / 2 ≤ x := by linarith
        have e1 := lift_le (b := -(1 / T₀) + s * v) hT₀ hx0 hT₀
        rw [hself] at e1
        have e2 : 1 / x - 1 / T₀ ≤ 1 / 4 := by
          have e3 : 1 / x - 1 / T₀ = (T₀ - x) / (x * T₀) := by field_simp
          rw [e3, div_le_iff₀ (by positivity)]
          have : T₀ / 2 * T₀ ≤ x * T₀ := by gcongr
          nlinarith
        have e4 : s * v ≤ 1 / 4 := by nlinarith [hv.2]
        have e5 : (1 / x + (-(1 / T₀) + s * v)) * (T₀ - x) ≤ 1 / 2 * s ^ 2 := by
          have h1 : 0 ≤ T₀ - x := by linarith
          have h2 : T₀ - x ≤ s ^ 2 := by linarith
          calc _ ≤ 1 / 2 * (T₀ - x) := by gcongr; linarith
            _ ≤ _ := by gcongr
        have e6 : (1 / x + (-(1 / T₀) + s * v)) * (x - T₀)
            = -((1 / x + (-(1 / T₀) + s * v)) * (T₀ - x)) := by ring
        linarith
      · rw [mul_zero, Real.exp_zero, mul_one, sub_sub_cancel]
        refine hlarge.trans ?_
        have e1 : s ^ 2 * s⁻¹ ^ 4 = s⁻¹ ^ 2 := by field_simp
        have e2 := Real.exp_pos (-K)
        calc Real.exp (-K) * s⁻¹ ^ 2 = s ^ 2 * (s⁻¹ ^ 4 * Real.exp (-K)) := by rw [← e1]; ring
          _ ≤ _ := by gcongr; linarith
  | running y =>
    rw [hl] at hlife
    have hy : 0 ≤ y := hlife
    let y' := max y T₀
    have hy'T : T₀ ≤ y' := le_max_right _ _
    have hy'0 : 0 < y' := hT₀.trans_le hy'T
    let a := min 1 (1 / y')
    have ha : 0 < a := lt_min one_pos (by positivity)
    have ha1 : a ≤ 1 := min_le_left _ _
    have hay : a * y' ≤ 1 := (le_div_iff₀ hy'0).1 (min_le_right _ _)
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R y' (by linarith)
    refine ⟨c * (Real.exp (-1) * bell 2 * (2 * a * bell 2)), by positivity, ?_⟩
    filter_upwards [ev_unit, ev_small y K (a := 1 / 2) (c := 1) (by norm_num) one_pos 2
      two_ne_zero] with s ⟨hs, hs1⟩ hsmall
    have ho : ageOrder T₀ (.running y : JointLife ο) = 0 := by simp [ageOrder]
    refine le_trans (le_of_eq ?_) (hge (oneAgeWay T₀ s) (oneAgeWay_fine hT₀ hs hs1) hTR
      (Real.exp (-1)) (bell 2) (2 * a * bell 2) (by positivity) hB2.le
      (Or.inl ⟨Icc (-2) (-1), measurableSet_Icc, fun _ => Icc (-a) a, fun _ => measurableSet_Icc,
        ?_, fun _ _ => ?_, fun u hu v hv => ?_⟩))
    · rw [ho, zpow_zero, mul_one]
    · have := standard_interval (R := 2) (a := -2) (b := -1) fun x hx =>
        abs_le.2 ⟨hx.1, by linarith [hx.2]⟩
      convert this using 2; ring
    · have := standard_interval (R := 2) (a := -a) (b := a) fun x hx =>
        abs_le.2 ⟨by linarith [hx.1], by linarith [hx.2]⟩
      convert this using 2; ring
    · rw [hl]
      have hs20 : 0 < s ^ 2 := by positivity
      have hzz : s⁻¹ ^ 4 = (s⁻¹ ^ 2) ^ 2 := by ring
      refine good_of_adds' (hVR s u hs hs1 (abs_le.2 ⟨hu.1, by linarith [hu.2]⟩))
        (hbR s v hs hs1 (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩)) ?_
      refine adds_below (a := s ^ 2 / 2) hT₀ (by positivity) hy (le_max_left _ _)
        (fun x hx hxy => ?_) ?_
      · have e1 := lift_near (η := s * v) hT₀ hy'T hx (hxy.trans (le_max_left _ _))
        have e2 : v ^ 2 ≤ a ^ 2 := sq_le_sq' hv.1 hv.2
        have e3 : y' * T₀ * (s * v) ^ 2 / 2 ≤ s ^ 2 / 2 := by
          calc y' * T₀ * (s * v) ^ 2 / 2 ≤ y' * y' * (s ^ 2 * a ^ 2) / 2 := by
                rw [mul_pow]; gcongr
            _ = s ^ 2 * (a * y') ^ 2 / 2 := by ring
            _ ≤ s ^ 2 * 1 / 2 := by gcongr; exact pow_le_one₀ (by positivity) hay
            _ = _ := by ring
        nlinarith [hu.2]
      · rw [hzz]
        refine hsmall _ (le_of_eq ?_)
        field_simp

/-- **Theorem 25** of degradation_joint.rst. (None: one age of failure.) A joint model with one
failure mode, a Weibull law and a proportional hazard, a link on the value of a path `a + b t`
(whatever else varies, is followed, or is read beside it), and `a` and `b` correlated as they like.
If one item or more failed at a known age, all at the same `T₀`, and no item is known to have failed
before `T₀`, or only in an interval that starts at `T₀` or later, `L` has no upper limit, over
covariances that are not singular, however many items outlived `T₀`. Late entry and right truncation
are allowed. -/
theorem joint_none_one_age {I : Type*} [Fintype I] (h : ia ≠ ib)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (hp : ∀ i, Straight (d i) ia ib r₀ l₀) {T₀ : ℝ} (hb : ∀ i, OneAge T₀ (d i).life)
    (hk : ∃ i, (d i).life = .failed T₀ none) (M : ℝ≥0∞) (hM : M < ⊤) :
    ∃ p : JointParameters ι κ μ ρ Λ ζ ο, p.Inside ∧ M < jointLikelihood .hazard d p := by
  obtain ⟨j, hj⟩ := hk
  have hT₀ : 0 < T₀ := by have := (hd j).life; rwa [hj] at this
  have he : ∑ i, ageOrder T₀ (d i).life < 0 := by
    refine Finset.sum_neg' (fun i _ => ?_) ⟨j, Finset.mem_univ j, by simp [ageOrder, hj]⟩
    simp only [ageOrder]; split_ifs <;> simp
  obtain ⟨s, hs, hs1, hsM⟩ := prod_runs_off (fun i => ageOrder T₀ (d i).life) he
    (fun i => oneAge_item h (hp i) (hst i) (hd i) hT₀ (hb i)) (G := fun s => 0 < s ∧ s ≤ 1)
    ev_unit hM
  have hin : ((oneAgeWay T₀ s).parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Inside :=
    Way.inside (oneAgeWay_fine hT₀ hs hs1.2) h (by simp only [oneAgeWay]; positivity)
      (by simp only [oneAgeWay]; exact hs) (by simp only [oneAgeWay]; positivity)
  exact ⟨_, hin, hsM.trans_le (prod_jointSeen_le _ hd hin.valid)⟩

#print axioms joint_none_one_age

end Surpyval.DegradationJointOneAge
