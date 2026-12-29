/-
A joint model has no best answer where more items failed at one known age than there are others that
speak against it: Theorem 23 of docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointLastFailure

namespace Surpyval.DegradationJointTies

open MeasureTheory ProbabilityTheory Set Filter Topology
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances
open Surpyval.DegradationJointLife Surpyval.DegradationJointThreshold
open Surpyval.DegradationJointRise Surpyval.DegradationJointLastFailure

/-! ### A constant hazard: the two models are one -/

theorem haz_flat (w : JointWay) (z : ℝ) (η : ℝ → ℝ) (t : ℝ) :
    jointHaz w z⁻¹ 1 η t = z * Real.exp (η t) := by
  cases w <;> simp [jointHaz, Real.rpow_neg_one]

theorem cum_flat' (w : JointWay) (z : ℝ) (η : ℝ → ℝ) (t : ℝ) :
    jointCum w z⁻¹ 1 η t = ∫ x in (0 : ℝ)..t, z * Real.exp (η x) := by
  cases w
  · simp [jointCum, Real.rpow_neg_one]
  · simp only [jointCum, Real.rpow_one, intervalIntegral.integral_const_mul]
    rw [div_eq_mul_inv, inv_inv, mul_comm]

section Adds

variable {ο : Type*} [Fintype ο] [Unique ο] {w : JointWay} {T₀ z K Tm V b : ℝ}

/-- The life adds at least `k`, whatever moves the exponent by at most `K` up to the age `Tm`. -/
def AddsFlat (w : JointWay) (T₀ z K Tm V b k : ℝ) (life : JointLife ο) : Prop :=
  ∀ E : ο → ℝ → ℝ, (∀ o, Tame (E o)) →
    (∀ o t, 0 ≤ t → t ≤ Tm → |E o t - z * (V + b * (t - T₀))| ≤ K) →
    k ≤ jointLifeTerm w (fun _ => z⁻¹) (fun _ => 1) E life

theorem exp_between {η : ℝ → ℝ} {t : ℝ} (h : |η t - z * (V + b * (t - T₀))| ≤ K) :
    Real.exp (-K) * Real.exp (z * (V + b * (t - T₀))) ≤ Real.exp (η t) ∧
      Real.exp (η t) ≤ Real.exp K * Real.exp (z * (V + b * (t - T₀))) := by
  rw [← Real.exp_add, ← Real.exp_add]
  exact ⟨Real.exp_le_exp.2 (by linarith [(abs_le.1 h).1]),
    Real.exp_le_exp.2 (by linarith [(abs_le.1 h).2])⟩

/-- With paths that rise, the cumulative hazard is at most the hazard over the rate. -/
theorem flat_rise (hz : 0 < z) {η : ℝ → ℝ} (h : Tame η) {T : ℝ} (hT : 0 ≤ T) (hb : 0 < b)
    (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K) :
    jointCum w z⁻¹ 1 η T ≤ Real.exp K * Real.exp (z * (V + b * (T - T₀))) / b := by
  rw [cum_flat' w z]
  refine (integral_rise (M := z * Real.exp K * Real.exp (z * (V + b * (T - T₀)))) (r := z * b) hT
    (by positivity) (by positivity) ((h.exp_ii le_rfl hT).const_mul z) fun x hx hxT => ?_).trans
      (le_of_eq ?_)
  · have h1 := (exp_between (hη x hx.le hxT)).2
    have h2 : Real.exp (z * (V + b * (x - T₀)))
        = Real.exp (z * (V + b * (T - T₀))) * Real.exp (-(z * b * (T - x))) := by
      rw [← Real.exp_add]; congr 1; ring
    rw [h2] at h1
    calc z * Real.exp (η x) ≤ z * (Real.exp K *
          (Real.exp (z * (V + b * (T - T₀))) * Real.exp (-(z * b * (T - x))))) := by gcongr
      _ = _ := by ring
  · field_simp

theorem flat_below (hz : 0 < z) {η : ℝ → ℝ} (h : Tame η) {T a : ℝ} (hT : 0 ≤ T)
    (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K)
    (ha : ∀ x, 0 < x → x ≤ T → V + b * (x - T₀) ≤ -a) :
    jointCum w z⁻¹ 1 η T ≤ T * (z * Real.exp K * Real.exp (-(z * a))) := by
  rw [cum_flat' w z]
  refine integral_flat hT ((h.exp_ii le_rfl hT).const_mul z) fun x hx hxT => ?_
  refine (mul_le_mul_of_nonneg_left (exp_between (hη x hx.le hxT)).2 hz.le).trans ?_
  rw [mul_assoc]
  have := ha x hx hxT
  gcongr
  nlinarith

theorem flat_steep (hz : 0 < z) {η : ℝ → ℝ} (h : Tame η) {c T : ℝ} (hc : 0 ≤ c) (hcT : c ≤ T)
    (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K)
    (ha : ∀ x, c < x → x < T → 0 ≤ V + b * (x - T₀)) :
    (T - c) * (z * Real.exp (-K)) ≤ jointCum w z⁻¹ 1 η T := by
  have hT := hc.trans hcT
  have i1 := (h.exp_ii le_rfl hT).const_mul z
  have i2 := (h.exp_ii le_rfl hc).const_mul z
  have i3 := (h.exp_ii hc hcT).const_mul z
  rw [cum_flat' w z, ← intervalIntegral.integral_add_adjacent_intervals i2 i3]
  have h1 : 0 ≤ ∫ x in (0 : ℝ)..c, z * Real.exp (η x) :=
    intervalIntegral.integral_nonneg hc fun x _ => by positivity
  have h2 : (T - c) * (z * Real.exp (-K)) ≤ ∫ x in c..T, z * Real.exp (η x) := by
    rw [← smul_eq_mul, ← intervalIntegral.integral_const]
    refine intervalIntegral.integral_mono_on_of_le_Ioo hcT intervalIntegrable_const i3
      fun x hx => ?_
    have h3 := (exp_between (hη x (hc.trans hx.1.le) hx.2.le)).1
    have h4 : 1 ≤ Real.exp (z * (V + b * (x - T₀))) :=
      Real.one_le_exp (mul_nonneg hz.le (ha x hx.1 hx.2))
    refine mul_le_mul_of_nonneg_left (le_trans ?_ h3) hz.le
    exact le_mul_of_one_le_right (Real.exp_pos _).le h4
  linarith

theorem flat_failed (hz : 0 < z) {T e C : ℝ} (hT : 0 ≤ T) (hTm : T ≤ Tm) (hb : 0 < b)
    (h1 : e - 1 ≤ z * (V + b * (T - T₀))) (h2 : z * (V + b * (T - T₀)) ≤ e)
    (h3 : Real.exp e / b ≤ C) :
    AddsFlat w T₀ z K Tm V b (z * Real.exp e * Real.exp (-K - 1) * Real.exp (-(Real.exp K * C)))
      (.failed T none : JointLife ο) := by
  intro E hE hη
  refine failed_ge (by positivity) ?_ ?_
  · rw [haz_flat w z]
    have h4 := (exp_between (hη default T hT hTm)).1
    have h5 := Real.exp_le_exp.2 h1
    calc z * Real.exp e * Real.exp (-K - 1) = z * (Real.exp (-K) * Real.exp (e - 1)) := by
          rw [mul_assoc, ← Real.exp_add, ← Real.exp_add]; congr 2; ring
      _ ≤ _ := by gcongr; exact le_trans (by gcongr) h4
  · refine (flat_rise hz (hE _) hT hb fun t h4 h5 => hη _ t h4 (h5.trans hTm)).trans ?_
    calc Real.exp K * Real.exp (z * (V + b * (T - T₀))) / b
        ≤ Real.exp K * Real.exp e / b := by gcongr
      _ = Real.exp K * (Real.exp e / b) := by ring
      _ ≤ _ := by gcongr

end Adds

/-! ### The way -/

/-- The way of Theorem 23, with `ν = s ^ 2`. -/
noncomputable def tieWay (T₀ s : ℝ) : Way where
  T := T₀
  sV := s
  sb := 1
  mb := 0
  ε := s ^ 2
  z := s⁻¹ ^ 2
  α := (s⁻¹ ^ 2)⁻¹
  β := 1

theorem tieWay_fine {T₀ s : ℝ} (hs : 0 < s) (h1 : s ≤ 1) : (tieWay T₀ s).Fine where
  ε0 := by simp only [tieWay]; positivity
  ε1 := pow_le_one₀ hs.le h1
  z0 := by simp only [tieWay]; positivity
  zε := (z_mul hs 2).le
  α0 := by simp only [tieWay]; positivity
  β0 := one_pos

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ]
  [DecidableEq ρ] [Fintype Λ] [DecidableEq Λ] [Fintype ζ] [Fintype ο] [Unique ο]
  {ia ib : ι} {r₀ : ρ} {l₀ : Λ}

omit [Unique ο] in
theorem good_of_flat {w : JointWay} {T₀ s : ℝ} {life : JointLife ο} {R Tm K k u v : ℝ}
    (hV : |s * u| ≤ R) (hb : |v| ≤ R) (h : AddsFlat w T₀ (s⁻¹ ^ 2) K Tm (s * u) v k life) :
    (tieWay T₀ s).Good w life R Tm K k u v := by
  refine ⟨hV, by simpa [tieWay] using hb, fun E hE hη => h E hE fun o t h1 h2 => ?_⟩
  simpa [tieWay] using hη o t h1 h2

/-- The item failed at another known age than `T₀`, or in an interval or by an age, or outlived
`T₀`. -/
def Against (T₀ : ℝ) : JointLife ο → Prop
  | .failed t _ => t ≠ T₀
  | .between _ _ _ => True
  | .running y => T₀ < y

open Classical in
/-- The power of `s = ν ^ (1/2)` of an item on the way. -/
noncomputable def tieOrder (T₀ : ℝ) (life : JointLife ο) : ℤ :=
  (if life = .failed T₀ none then -1 else 0) + if Against T₀ life then 1 else 0

theorem tie_item (w : JointWay) (h : ia ≠ ib) {i : JointItem ι κ μ ρ Λ ζ ο}
    (hi : Straight i ia ib r₀ l₀) (hst : JointItem.Steady i) (hso : i.Sound) {T₀ : ℝ}
    (hT₀ : 0 < T₀) (hb : Plain i.life) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ s : ℝ in 𝓝[>] 0, ENNReal.ofReal (c * s ^ tieOrder T₀ i.life)
      ≤ jointSeen w ((tieWay T₀ s).parameters ia ib r₀ l₀) i := by
  have hB1 := bell_pos 1
  have hB2 := bell_pos 2
  have hlife := hso.life
  cases hl : i.life with
  | failed T m =>
    rw [hl] at hb hlife
    obtain rfl : m = none := hb
    have hT : 0 < T := hlife
    by_cases hTT : T = T₀
    · subst hTT
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge w h hi hst (2 + T) T (by linarith)
      let c₁ := Real.exp (-K - 1) * Real.exp (-(Real.exp K * 1))
      refine ⟨c * (c₁ * bell 2 * bell 1), by positivity, ?_⟩
      filter_upwards [ev_unit] with s ⟨hs, hs1⟩
      have ho : tieOrder T (.failed T none : JointLife ο) = -1 := by simp [tieOrder, Against]
      refine le_trans (le_of_eq ?_) (hge (tieWay T s) (tieWay_fine hs hs1)
        (by simp only [tieWay]; rw [abs_of_pos hT]; linarith) (s⁻¹ ^ 2 * c₁) (bell 2)
        (s * bell 1) (by positivity) hB2.le (Or.inr ⟨Icc 1 2, measurableSet_Icc,
          fun _ => Icc (-s) 0, fun _ => measurableSet_Icc, ?_, fun _ _ => ?_,
          fun v hv u hu => ?_⟩))
      · congr 1
        rw [ho, zpow_neg_one]
        field_simp
      · have := standard_interval (R := 2) (a := 1) (b := 2) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], hx.2⟩
        convert this using 2; ring
      · have := standard_interval (R := 1) (a := -s) (b := 0) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], by linarith [hx.2]⟩
        simpa using this
      · rw [hl]
        have hu1 : -(s ^ 2) ≤ s * u := by nlinarith [hu.1]
        have hu2 : s * u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hs.le hu.2
        have hs2 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
        have hz : 0 < s⁻¹ ^ 2 := by positivity
        have hzz := z_mul hs 2
        refine good_of_flat (abs_le.2 ⟨by linarith, by linarith⟩)
          (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) ?_
        have hb0 : 0 < v := by linarith [hv.1]
        have := flat_failed (ο := ο) (w := w) (K := K) (V := s * u) (b := v) (T₀ := T) (e := 0)
          (C := 1) hz hT.le le_rfl hb0 (by rw [sub_self, mul_zero, add_zero]; nlinarith)
          (by rw [sub_self, mul_zero, add_zero]; exact mul_nonpos_of_nonneg_of_nonpos hz.le hu2)
          (by rw [Real.exp_zero, div_le_one hb0]; exact hv.1)
        simpa only [c₁, mul_assoc, Real.exp_zero, one_mul] using this
    · let D := |T - T₀|
      have hD : 0 ≤ D := abs_nonneg _
      let R := 2 + T₀ + 2 * D
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge w h hi hst R T (by simp only [R]; linarith)
      have hBR := bell_pos R
      let c₁ := Real.exp (-K - 1) * Real.exp (-(Real.exp K * 1))
      refine ⟨c * (c₁ * bell 2 * bell R), by positivity, ?_⟩
      filter_upwards [ev_unit] with s ⟨hs, hs1⟩
      have ho : tieOrder T₀ (.failed T none : JointLife ο) = 1 := by
        simp [tieOrder, Against, hTT]
      have hlog : -1 ≤ s * Real.log s ∧ s * Real.log s ≤ 0 := by
        have h1 := Real.one_sub_inv_le_log_of_pos hs
        have h2 : s * (1 - s⁻¹) = s - 1 := by field_simp
        exact ⟨by nlinarith, mul_nonpos_of_nonneg_of_nonpos hs.le (Real.log_nonpos hs.le hs1)⟩
      have hvD : ∀ v ∈ Icc s (2 * s), |v / s * (T - T₀)| ≤ 2 * D := fun v hv => by
        have hv0 : 0 < v := hs.trans_le hv.1
        rw [abs_mul, abs_of_pos (div_pos hv0 hs)]
        exact mul_le_mul_of_nonneg_right ((div_le_iff₀ hs).2 hv.2) hD
      have huR : ∀ v ∈ Icc s (2 * s), ∀ u ∈ Icc (-(v / s * (T - T₀)) + s * Real.log s - s)
          (-(v / s * (T - T₀)) + s * Real.log s), |u| ≤ R := fun v hv u hu => by
        have h1 := abs_le.1 (hvD v hv)
        exact abs_le.2 ⟨by simp only [R]; linarith [hu.1], by simp only [R]; linarith [hu.2]⟩
      refine le_trans (le_of_eq ?_) (hge (tieWay T₀ s) (tieWay_fine hs hs1)
        (by simp only [tieWay, R]; rw [abs_of_pos hT₀]; linarith) (s⁻¹ ^ 2 * s * c₁) (s * bell 2)
        (s * bell R) (by positivity) (by positivity) (Or.inr ⟨Icc s (2 * s), measurableSet_Icc,
          fun v => Icc (-(v / s * (T - T₀)) + s * Real.log s - s)
            (-(v / s * (T - T₀)) + s * Real.log s), fun _ => measurableSet_Icc, ?_, fun v hv => ?_,
          fun v hv u hu => ?_⟩))
      · congr 1
        rw [ho, zpow_one]
        field_simp
      · have := standard_interval (R := 2) (a := s) (b := 2 * s) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], by linarith [hx.2]⟩
        convert this using 2; ring
      · have := standard_interval (R := R) (huR v hv)
        convert this using 2; ring
      · rw [hl]
        have hv0 : 0 < v := hs.trans_le hv.1
        have hz : 0 < s⁻¹ ^ 2 := by positivity
        have hzz : s⁻¹ ^ 2 * (s * s) = 1 := by have := z_mul hs 2; rwa [sq s] at this
        have e1 : s⁻¹ ^ 2 * (s * u + v * (T - T₀)) = s⁻¹ * (u + v / s * (T - T₀)) := by
          field_simp
        have e2 : s⁻¹ * (s * Real.log s) = Real.log s := by field_simp
        have e3 : s⁻¹ * s = 1 := inv_mul_cancel₀ hs.ne'
        have hi0 : 0 < s⁻¹ := inv_pos.2 hs
        refine good_of_flat ?_ ?_ ?_
        · rw [abs_mul, abs_of_pos hs]
          exact (mul_le_of_le_one_left (abs_nonneg _) hs1).trans (huR v hv u hu)
        · refine abs_le.2 ⟨by simp only [R]; linarith, by simp only [R]; linarith [hv.2]⟩
        · have := flat_failed (ο := ο) (w := w) (K := K) (V := s * u) (b := v) (T₀ := T₀)
            (e := Real.log s) (C := 1) hz hT.le le_rfl hv0 (by
              rw [e1]
              have := mul_le_mul_of_nonneg_left (show s * Real.log s - s
                ≤ u + v / s * (T - T₀) by linarith [hu.1]) hi0.le
              rw [mul_sub, e2, e3] at this
              exact this) (by
              rw [e1]
              have := mul_le_mul_of_nonneg_left (show u + v / s * (T - T₀)
                ≤ s * Real.log s by linarith [hu.2]) hi0.le
              rwa [e2] at this) (by rw [Real.exp_log hs, div_le_one hv0]; exact hv.1)
          rw [Real.exp_log hs] at this
          simpa only [c₁, mul_assoc] using this
  | between l u' m =>
    rw [hl] at hb hlife
    obtain rfl : m = none := hb
    obtain ⟨hl0, hlu⟩ := (show 0 ≤ l ∧ l < u' from hlife)
    let D := (u' - l) / 3
    have hD : 0 < D := by have := sub_pos.2 hlu; positivity
    have hu3 : u' = l + 3 * D := by simp only [D]; ring
    let R := 2 + T₀ + 2 * (u' + T₀)
    have hu0 : 0 < u' := hl0.trans_lt hlu
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge w h hi hst R u' (by simp only [R]; linarith)
    have hBR := bell_pos R
    refine ⟨c * (1 / 2 * bell 2 * (D * bell R)), by positivity, ?_⟩
    filter_upwards [ev_unit, ev_small 1 K hD (c := 1 / 4) (by norm_num) 1 one_ne_zero,
      ((tendsto_inv_pow 2 two_ne_zero).const_mul_atTop
        (mul_pos hD (Real.exp_pos (-K)))).eventually_ge_atTop 2] with s ⟨hs, hs1⟩ hsmall hlarge
    have ho : tieOrder T₀ (.between l u' none : JointLife ο) = 1 := by simp [tieOrder, Against]
    have hvs : ∀ v ∈ Icc s (2 * s), 1 ≤ v / s ∧ v / s ≤ 2 := fun v hv =>
      ⟨(one_le_div hs).2 hv.1, (div_le_iff₀ hs).2 hv.2⟩
    have huR : ∀ v ∈ Icc s (2 * s), ∀ u ∈ Icc (-(v / s * (l + 2 * D - T₀)))
        (-(v / s * (l + D - T₀))), |u| ≤ R := fun v hv u hu => by
      obtain ⟨h1, h2⟩ := hvs v hv
      have h3 : v / s * (l + 2 * D - T₀) ≤ 2 * (u' + T₀) :=
        calc v / s * (l + 2 * D - T₀) ≤ v / s * (u' + T₀) := by gcongr; linarith
          _ ≤ _ := by gcongr
      have h4 : -(2 * (u' + T₀)) ≤ v / s * (l + D - T₀) := by
        have : v / s * (-(u' + T₀)) ≤ v / s * (l + D - T₀) := by gcongr; linarith
        have : v / s * (u' + T₀) ≤ 2 * (u' + T₀) := by gcongr
        linarith
      exact abs_le.2 ⟨by simp only [R]; linarith [hu.1], by simp only [R]; linarith [hu.2]⟩
    refine le_trans (le_of_eq ?_) (hge (tieWay T₀ s) (tieWay_fine hs hs1)
      (by simp only [tieWay, R]; rw [abs_of_pos hT₀]; linarith) (1 / 2) (s * bell 2)
      (D * bell R) (by positivity) (by positivity) (Or.inr ⟨Icc s (2 * s), measurableSet_Icc,
        fun v => Icc (-(v / s * (l + 2 * D - T₀))) (-(v / s * (l + D - T₀))),
        fun _ => measurableSet_Icc, ?_, fun v hv => ?_, fun v hv u hu => ?_⟩))
    · congr 1
      rw [ho, zpow_one]; ring
    · have := standard_interval (R := 2) (a := s) (b := 2 * s) fun x hx =>
        abs_le.2 ⟨by linarith [hx.1], by linarith [hx.2]⟩
      convert this using 2; ring
    · refine le_trans (ENNReal.ofReal_le_ofReal ?_) (standard_interval (R := R) (huR v hv))
      have := (hvs v hv).1
      have : D ≤ -(v / s * (l + D - T₀)) - -(v / s * (l + 2 * D - T₀)) := by nlinarith
      gcongr
    · rw [hl]
      have hv0 : 0 < v := hs.trans_le hv.1
      have hz : 0 < s⁻¹ ^ 2 := by positivity
      refine good_of_flat ?_ ?_ ?_
      · rw [abs_mul, abs_of_pos hs]
        exact (mul_le_of_le_one_left (abs_nonneg _) hs1).trans (huR v hv u hu)
      · refine abs_le.2 ⟨by simp only [R]; linarith, by simp only [R]; linarith [hv.2]⟩
      · intro E hE hη
        have e1 : ∀ y, s * (v / s * y) = v * y := fun y => by field_simp
        have e2 : -(v * (l + 2 * D - T₀)) ≤ s * u := by
          have := mul_le_mul_of_nonneg_left hu.1 hs.le
          rwa [mul_neg, e1] at this
        have e3 : s * u ≤ -(v * (l + D - T₀)) := by
          have := mul_le_mul_of_nonneg_left hu.2 hs.le
          rwa [mul_neg, e1] at this
        refine between_ge ?_ ?_
        · refine (flat_rise hz (hE _) hl0 hv0 fun t h1 h2 => hη _ t h1 (h2.trans hlu.le)).trans ?_
          have h1 : s⁻¹ ^ 2 * (s * u + v * (l - T₀)) ≤ -(D * s⁻¹ ^ 1) := by
            have h2 : s * u + v * (l - T₀) ≤ -(s * D) := by nlinarith [hv.1]
            calc s⁻¹ ^ 2 * (s * u + v * (l - T₀)) ≤ s⁻¹ ^ 2 * -(s * D) := by gcongr
              _ = _ := by field_simp
          have h3 := hsmall (D * s⁻¹ ^ 1) le_rfl
          rw [one_mul, pow_one] at h3
          rw [pow_one] at h1
          refine le_trans ?_ h3
          have h4 : 1 / v ≤ 1 + s⁻¹ ^ 2 := by
            have h5 : 1 / v ≤ s⁻¹ := by rw [← one_div]; exact one_div_le_one_div_of_le hs hv.1
            nlinarith [sq_nonneg (s⁻¹ - 1), inv_pos.2 hs]
          calc Real.exp K * Real.exp (s⁻¹ ^ 2 * (s * u + v * (l - T₀))) / v
              = 1 / v * Real.exp K * Real.exp (s⁻¹ ^ 2 * (s * u + v * (l - T₀))) := by ring
            _ ≤ _ := by gcongr
        · have h1 := flat_steep (w := w) (c := l + 2 * D) (T := u') hz (hE default)
            (by linarith) (by linarith) (fun t h1 h2 => hη _ t h1 h2) fun x hx _ => by
              nlinarith
          refine le_trans ?_ h1
          have h3 : u' - (l + 2 * D) = D := by linarith
          rw [h3]
          exact hlarge.trans (le_of_eq (by ring))
  | running y =>
    rw [hl] at hlife
    have hy : 0 ≤ y := hlife
    rcases le_or_gt y T₀ with hyT | hyT
    · obtain ⟨K, hK, c, hc, hge⟩ := item_ge w h hi hst (2 + T₀) T₀ (by linarith)
      refine ⟨c * (Real.exp (-Real.exp K) * bell 1 * bell 2), by positivity, ?_⟩
      filter_upwards [ev_unit] with s ⟨hs, hs1⟩
      have ho : tieOrder T₀ (.running y : JointLife ο) = 0 := by
        simp [tieOrder, Against, not_lt.2 hyT]
      refine le_trans (le_of_eq ?_) (hge (tieWay T₀ s) (tieWay_fine hs hs1)
        (by simp only [tieWay]; rw [abs_of_pos hT₀]; linarith) (Real.exp (-Real.exp K)) (bell 1)
        (bell 2) (by positivity) hB1.le (Or.inl ⟨Icc (-1) 0, measurableSet_Icc,
          fun _ => Icc 1 2, fun _ => measurableSet_Icc, ?_, fun _ _ => ?_,
          fun u hu v hv => ?_⟩))
      · rw [ho, zpow_zero, mul_one]
      · have := standard_interval (R := 1) (a := -1) (b := 0) fun x hx =>
          abs_le.2 ⟨hx.1, by linarith [hx.2]⟩
        simpa using this
      · have := standard_interval (R := 2) (a := 1) (b := 2) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], hx.2⟩
        convert this using 2; ring
      · rw [hl]
        have hz : 0 < s⁻¹ ^ 2 := by positivity
        have hv0 : 0 < v := by linarith [hv.1]
        have hu2 : s * u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos hs.le hu.2
        refine good_of_flat (abs_le.2 ⟨by nlinarith [hu.1], by linarith⟩)
          (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) fun E hE hη => ?_
        refine running_ge ((jointCum_le w (by positivity) one_pos (hE _) hy hyT).trans ?_)
        refine (flat_rise hz (hE _) hT₀.le hv0 fun t h1 h2 => hη _ t h1 h2).trans ?_
        rw [sub_self, mul_zero, add_zero, div_le_iff₀ hv0]
        have : Real.exp (s⁻¹ ^ 2 * (s * u)) ≤ 1 :=
          Real.exp_le_one_iff.2 (mul_nonpos_of_nonneg_of_nonpos hz.le hu2)
        exact mul_le_mul_of_nonneg_left (this.trans hv.1) (Real.exp_pos K).le
    · have hy0 : 0 < y := hT₀.trans hyT
      let R := 2 + T₀ + y
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge w h hi hst R y (by simp only [R]; linarith)
      have hBR := bell_pos R
      refine ⟨c * (Real.exp (-1) * bell R * (2 * bell 1)), by positivity, ?_⟩
      filter_upwards [ev_unit, ev_small y K (a := 1) (c := 1) one_pos one_pos 1
        one_ne_zero] with s ⟨hs, hs1⟩ hsmall
      have ho : tieOrder T₀ (.running y : JointLife ο) = 1 := by simp [tieOrder, Against, hyT]
      have huR : ∀ u ∈ Icc (-(y + 2)) (-(y + 1)), |u| ≤ R := fun u hu =>
        abs_le.2 ⟨by simp only [R]; linarith [hu.1], by simp only [R]; linarith [hu.2]⟩
      refine le_trans (le_of_eq ?_) (hge (tieWay T₀ s) (tieWay_fine hs hs1)
        (by simp only [tieWay, R]; rw [abs_of_pos hT₀]; linarith) (Real.exp (-1)) (bell R)
        (2 * s * bell 1) (by positivity) hBR.le (Or.inl ⟨Icc (-(y + 2)) (-(y + 1)),
          measurableSet_Icc, fun _ => Icc (-s) s, fun _ => measurableSet_Icc, ?_,
          fun _ _ => ?_, fun u hu v hv => ?_⟩))
      · rw [ho, zpow_one]; congr 1; ring
      · have := standard_interval (R := R) huR
        convert this using 2; ring
      · have := standard_interval (R := 1) (a := -s) (b := s) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], by linarith [hx.2]⟩
        convert this using 2; ring
      · rw [hl]
        have hz : 0 < s⁻¹ ^ 2 := by positivity
        refine good_of_flat ?_ (abs_le.2 ⟨by simp only [R]; linarith [hv.1], by
          simp only [R]; linarith [hv.2]⟩) fun E hE hη => ?_
        · rw [abs_mul, abs_of_pos hs]
          exact (mul_le_of_le_one_left (abs_nonneg _) hs1).trans (huR u hu)
        refine running_ge ((flat_below (a := s) hz (hE _) hy (fun t h1 h2 => hη _ t h1 h2)
          fun x hx hxy => ?_).trans ?_)
        · have h1 : |v * (x - T₀)| ≤ s * y := by
            rw [abs_mul]
            exact mul_le_mul (abs_le.2 hv) (abs_le.2 ⟨by linarith, by linarith⟩) (abs_nonneg _) hs.le
          have h2 := (abs_le.1 h1).2
          nlinarith [hu.2]
        · refine le_trans ?_ (hsmall (s⁻¹ ^ 2 * s) (le_of_eq (by field_simp)))
          rw [pow_one]
          gcongr
          linarith

/-- **Theorem 23** of degradation_joint.rst. (None: ties.) A joint model with one failure mode, a
proportional hazard or a clock that runs faster, a link on the value of a path `a + b t` (whatever
else varies, is followed, or is read beside it), and `a` and `b` correlated as they like. If more
items failed at the one known age `T₀` than failed at another known age, in an interval or by an age,
or outlived `T₀`, `L` has no upper limit, over covariances that are not singular and with a constant
hazard, `β = 1`. Late entry and right truncation are allowed. -/
theorem joint_none_ties {I : Type*} [Fintype I] (w : JointWay) (h : ia ≠ ib)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (hp : ∀ i, Straight (d i) ia ib r₀ l₀) (hb : ∀ i, Plain (d i).life) {T₀ : ℝ} (hT₀ : 0 < T₀)
    (hkm : Nat.card {i // Against T₀ (d i).life} < Nat.card {i // (d i).life = .failed T₀ none})
    (M : ℝ≥0∞) (hM : M < ⊤) :
    ∃ p : JointParameters ι κ μ ρ Λ ζ ο,
      p.Inside ∧ (∀ o, p.shape o = 1) ∧ M < jointLikelihood w d p := by
  classical
  have he : ∑ i, tieOrder T₀ (d i).life < 0 := by
    simp only [tieOrder, Finset.sum_add_distrib, ← Finset.sum_filter, Finset.sum_const,
      nsmul_eq_mul]
    rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_subtype,
      Fintype.card_subtype] at hkm
    omega
  obtain ⟨s, hs, hs1, hsM⟩ := prod_runs_off (fun i => tieOrder T₀ (d i).life) he
    (fun i => tie_item w h (hp i) (hst i) (hd i) hT₀ (hb i)) (G := fun s => 0 < s ∧ s ≤ 1)
    ev_unit hM
  have hin : ((tieWay T₀ s).parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Inside :=
    Way.inside (tieWay_fine hs hs1.2) h (by simp only [tieWay]; exact hs)
      (by simp only [tieWay]; exact one_pos) (by simp only [tieWay]; positivity)
  exact ⟨_, hin, fun _ => rfl, hsM.trans_le (prod_jointSeen_le _ hd hin.valid)⟩

#print axioms joint_none_ties

end Surpyval.DegradationJointTies
