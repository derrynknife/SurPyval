/-
A joint model with a proportional hazard has no best answer where the last one seen failed:
Theorem 22 of docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointRise

namespace Surpyval.DegradationJointLastFailure

open MeasureTheory ProbabilityTheory Set Filter Topology
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances
open Surpyval.DegradationJointLife Surpyval.DegradationJointThreshold
open Surpyval.DegradationJointRise

/-! ### What a life adds, by where the threshold is -/

section Adds

variable {ο : Type*} [Fintype ο] [Unique ο] {T₀ z K Tm V b : ℝ}

/-- The life adds at least `k`, whatever moves the exponent by at most `K` up to the age `Tm`. -/
def Adds (T₀ z K Tm V b k : ℝ) (life : JointLife ο) : Prop :=
  ∀ E : ο → ℝ → ℝ, (∀ o, Tame (E o)) →
    (∀ o t, 0 ≤ t → t ≤ Tm → |E o t - z * (V + b * (t - T₀))| ≤ K) →
    k ≤ jointLifeTerm .hazard (fun _ => scaleAt T₀ z) (fun _ => 1 + z) E life

theorem cum_past (hT₀ : 0 < T₀) (hz : 1 ≤ z) {η : ℝ → ℝ} (h : Tame η) {T δ : ℝ} (hT : 0 < T)
    (hη : ∀ t, 0 ≤ t → t ≤ T → |η t - z * (V + b * (t - T₀))| ≤ K) (hδ : 0 < δ)
    (hδ' : δ ≤ 1 / T + b) (h0 : z * (V + lift T₀ b T) ≤ 0) :
    jointCum .hazard (scaleAt T₀ z) (1 + z) η T ≤ 2 * Real.exp K / δ := by
  have hz0 : 0 < z := by linarith
  refine (cum_rise hT₀ hz0 h hT hη (hδ.trans_le hδ')).trans ?_
  have h1 : Real.exp (z * (V + lift T₀ b T)) ≤ 1 := Real.exp_le_one_iff.2 h0
  calc (1 + z) * Real.exp K * Real.exp (z * (V + lift T₀ b T)) / (z * (1 / T + b))
      ≤ (2 * z) * Real.exp K * 1 / (z * δ) := by gcongr; linarith
    _ = _ := by field_simp

/-- The threshold is reached at the age of the failure. -/
theorem adds_failed (hT₀ : 0 < T₀) (hz : 1 ≤ z) {T δ : ℝ} (hT : 0 < T) (hTm : T ≤ Tm)
    (hδ : 0 < δ) (hδ' : δ ≤ 1 / T + b) (h0 : z * (V + lift T₀ b T) ≤ 0)
    (h1 : -1 ≤ z * (V + lift T₀ b T)) :
    Adds T₀ z K Tm V b (z * Real.exp (-K - 1) * Real.exp (-(2 * Real.exp K / δ)))
      (.failed T none : JointLife ο) := by
  intro E hE hη
  refine failed_ge (by positivity) ?_ (cum_past hT₀ hz (hE _) hT
    (fun t h2 h3 => hη _ t h2 (h3.trans hTm)) hδ hδ' h0)
  refine le_trans ?_ (haz_ge hT₀ (by linarith) hT (hη _ T hT.le hTm))
  have h2 : Real.exp (-1) ≤ Real.exp (z * (V + lift T₀ b T)) := Real.exp_le_exp.2 h1
  calc z * Real.exp (-K - 1) = z * Real.exp (-K) * Real.exp (-1) := by
        rw [mul_assoc, ← Real.exp_add]; rfl
    _ ≤ _ := by gcongr; linarith

/-- The threshold is reached at an age that the item has not passed. -/
theorem adds_running (hT₀ : 0 < T₀) (hz : 1 ≤ z) {y T δ : ℝ} (hy : 0 ≤ y) (hyT : y ≤ T) (hT : 0 < T)
    (hTm : T ≤ Tm) (hδ : 0 < δ) (hδ' : δ ≤ 1 / T + b) (h0 : z * (V + lift T₀ b T) ≤ 0) :
    Adds T₀ z K Tm V b (Real.exp (-(2 * Real.exp K / δ))) (.running y : JointLife ο) := by
  intro E hE hη
  refine running_ge ((jointCum_le _ (scaleAt_pos hT₀ z) (by linarith) (hE _) hy hyT).trans ?_)
  exact cum_past hT₀ hz (hE _) hT (fun t h2 h3 => hη _ t h2 (h3.trans hTm)) hδ hδ' h0

/-- The threshold is not reached. -/
theorem adds_below (hT₀ : 0 < T₀) (hz : 0 ≤ z) {y a : ℝ} (hy : 0 ≤ y) (hTm : y ≤ Tm)
    (ha : ∀ x, 0 < x → x ≤ y → V + lift T₀ b x ≤ -a)
    (hs : y * ((1 + z) * Real.exp K * Real.exp (-(z * a))) ≤ 1) :
    Adds T₀ z K Tm V b (Real.exp (-1)) (.running y : JointLife ο) := by
  intro E hE hη
  exact running_ge ((cum_flat hT₀ hz (hE _) hy (fun t h2 h3 => hη _ t h2 (h3.trans hTm)) ha).trans hs)

/-- The threshold is reached within the interval. -/
theorem adds_between (hT₀ : 0 < T₀) (hz : 0 ≤ z) {l u c d a a' : ℝ} (hl : 0 ≤ l) (hc : 0 ≤ c)
    (hcd : c ≤ d) (hdu : d ≤ u) (hlu : l ≤ u) (hTm : u ≤ Tm)
    (ha : ∀ x, 0 < x → x ≤ l → V + lift T₀ b x ≤ -a)
    (hs : l * ((1 + z) * Real.exp K * Real.exp (-(z * a))) ≤ 1 / 4)
    (ha' : ∀ x, c < x → x < d → a' ≤ V + lift T₀ b x)
    (hs' : 2 ≤ (d - c) * ((1 + z) * Real.exp (-K) * Real.exp (z * a'))) :
    Adds T₀ z K Tm V b (1 / 2) (.between l u none : JointLife ο) := by
  intro E hE hη
  exact between_ge
    ((cum_flat hT₀ hz (hE _) hl (fun t h2 h3 => hη _ t h2 (h3.trans (hlu.trans hTm))) ha).trans hs)
    (hs'.trans (cum_steep hT₀ hz (hE _) hc hcd hdu (fun t h2 h3 => hη _ t h2 (h3.trans hTm)) ha'))

end Adds

/-! ### Two facts of the log -/

/-- The slope with which `g_b` is 0 at `T < T₀`: it still rises there. -/
theorem slope_at {T T₀ : ℝ} (hT : 0 < T) (h : T < T₀) :
    ∃ m : ℝ, 0 < 1 / T + m ∧ ∀ b, lift T₀ b T = -((b - m) * (T₀ - T)) := by
  have hD : 0 < T₀ - T := sub_pos.2 h
  have hT₀ : 0 < T₀ := hT.trans h
  refine ⟨Real.log (T / T₀) / (T₀ - T), ?_, fun b => ?_⟩
  · have h1 : Real.log (T₀ / T) < T₀ / T - 1 :=
      Real.log_lt_sub_one_of_pos (by positivity) ((one_lt_div hT).2 h).ne'
    have h2 : Real.log (T / T₀) = -Real.log (T₀ / T) := by rw [← Real.log_inv, inv_div]
    have h3 : T₀ / T - 1 = 1 / T * (T₀ - T) := by field_simp
    have h4 : 1 / T + Real.log (T / T₀) / (T₀ - T)
        = (1 / T * (T₀ - T) + Real.log (T / T₀)) / (T₀ - T) := by field_simp
    rw [h4]
    exact div_pos (by linarith) hD
  · simp only [lift]
    field_simp
    ring

theorem log_le_parabola {r R : ℝ} (hr : 0 < r) (hrR : r ≤ R) (hR : 1 ≤ R) :
    Real.log r ≤ r - 1 - (r - 1) ^ 2 / (2 * R) := by
  let f : ℝ → ℝ := fun x => x - 1 - (x - 1) ^ 2 / (2 * R) - Real.log x
  have hd : ∀ x, 0 < x → HasDerivAt f ((x - 1) * (1 / x - 1 / R)) x := fun x hx => by
    have h1 := ((hasDerivAt_id x).sub_const 1).fun_sub
      ((((hasDerivAt_id x).sub_const 1).fun_pow 2).div_const (2 * R))
    refine (h1.fun_sub (Real.hasDerivAt_log hx.ne')).congr_deriv ?_
    simp only [id]
    field_simp
    ring
  have hf1 : f 1 = 0 := by simp [f]
  suffices h : 0 ≤ f r by simp only [f] at h; linarith
  rw [← hf1]
  rcases le_total r 1 with h | h
  · refine antitoneOn_of_deriv_nonpos (convex_Icc r 1)
      (fun x hx => (hd x (hr.trans_le hx.1)).continuousAt.continuousWithinAt)
      (fun x hx => (hd x ?_).differentiableAt.differentiableWithinAt) (fun x hx => ?_)
      (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
    · rw [interior_Icc] at hx; exact hr.trans hx.1
    · rw [interior_Icc] at hx
      have hx0 := hr.trans hx.1
      rw [(hd x hx0).deriv]
      refine mul_nonpos_of_nonpos_of_nonneg (by linarith [hx.2]) (sub_nonneg.2 ?_)
      exact one_div_le_one_div_of_le hx0 (hx.2.le.trans hR)
  · refine monotoneOn_of_deriv_nonneg (convex_Icc 1 r)
      (fun x hx => (hd x (one_pos.trans_le hx.1)).continuousAt.continuousWithinAt)
      (fun x hx => (hd x ?_).differentiableAt.differentiableWithinAt) (fun x hx => ?_)
      (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
    · rw [interior_Icc] at hx; exact one_pos.trans hx.1
    · rw [interior_Icc] at hx
      have hx0 := one_pos.trans hx.1
      rw [(hd x hx0).deriv]
      refine mul_nonneg (by linarith [hx.1]) (sub_nonneg.2 ?_)
      exact one_div_le_one_div_of_le hx0 (hx.2.le.trans hrR)

/-- `g_b` for a slope next to `-1 / T₀` is hardly above 0 up to the age `y`. -/
theorem lift_near {T₀ y η t : ℝ} (hT : 0 < T₀) (hy : T₀ ≤ y) (ht : 0 < t) (hty : t ≤ y) :
    lift T₀ (-(1 / T₀) + η) t ≤ y * T₀ * η ^ 2 / 2 := by
  have h1 := log_le_parabola (div_pos ht hT) (div_le_div_of_nonneg_right hty hT.le)
    ((one_le_div hT).2 hy)
  have hy0 : 0 < y := hT.trans_le hy
  set r := t / T₀ with hr
  have ht' : t = r * T₀ := by rw [hr]; field_simp
  have h2 : lift T₀ (-(1 / T₀) + η) t = Real.log r - (r - 1) + η * T₀ * (r - 1) := by
    simp only [lift, ← hr]
    rw [ht']; field_simp; ring
  have h3 : (r - 1) ^ 2 / (2 * (y / T₀)) = T₀ * (r - 1) ^ 2 / (2 * y) := by field_simp
  have h4 : y * T₀ * η ^ 2 / 2 - (η * T₀ * (r - 1) - T₀ * (r - 1) ^ 2 / (2 * y))
      = T₀ / (2 * y) * (y * η - (r - 1)) ^ 2 := by field_simp; ring
  have h5 : 0 ≤ T₀ / (2 * y) * (y * η - (r - 1)) ^ 2 := by positivity
  rw [h2]
  rw [h3] at h1
  linarith

/-! ### The way -/

/-- The way of Theorem 22, with `ν = s ^ 4`. -/
noncomputable def lastWay (T₀ s : ℝ) : Way where
  T := T₀
  sV := s ^ 2
  sb := 1
  mb := 0
  ε := s ^ 4
  z := s⁻¹ ^ 4
  α := scaleAt T₀ (s⁻¹ ^ 4)
  β := 1 + s⁻¹ ^ 4

theorem z_mul {s : ℝ} (hs : 0 < s) (n : ℕ) : s⁻¹ ^ n * s ^ n = 1 := by
  rw [← mul_pow, inv_mul_cancel₀ hs.ne', one_pow]

theorem one_le_z {s : ℝ} (hs : 0 < s) (h : s ≤ 1) (n : ℕ) : 1 ≤ s⁻¹ ^ n :=
  one_le_pow₀ ((one_le_inv₀ hs).2 h)

theorem lastWay_fine {T₀ s : ℝ} (hT : 0 < T₀) (hs : 0 < s) (h1 : s ≤ 1) : (lastWay T₀ s).Fine where
  ε0 := by simp only [lastWay]; positivity
  ε1 := pow_le_one₀ hs.le h1
  z0 := by simp only [lastWay]; positivity
  zε := (z_mul hs 4).le
  α0 := scaleAt_pos hT _
  β0 := by simp only [lastWay]; positivity

theorem ev_unit : ∀ᶠ s : ℝ in 𝓝[>] 0, 0 < s ∧ s ≤ 1 := by
  have h1 : ∀ᶠ s : ℝ in 𝓝[>] 0, 0 < s := self_mem_nhdsWithin
  have h2 : ∀ᶠ s : ℝ in 𝓝[>] 0, s ≤ 1 := mem_nhdsWithin_of_mem_nhds (Iic_mem_nhds one_pos)
  exact h1.and h2

theorem ev_pow_le (n : ℕ) (hn : n ≠ 0) {a : ℝ} (ha : 0 < a) : ∀ᶠ s : ℝ in 𝓝[>] 0, s ^ n ≤ a := by
  have h : Tendsto (fun s : ℝ => s ^ n) (𝓝[>] 0) (𝓝 0) := by
    have := (continuous_pow (M := ℝ) n).tendsto 0
    rw [zero_pow hn] at this
    exact this.mono_left nhdsWithin_le_nhds
  exact h.eventually (Iic_mem_nhds ha)

/-- A bound that goes to 0 on the way. -/
theorem ev_small (C K : ℝ) {a c : ℝ} (ha : 0 < a) (hc : 0 < c) (n : ℕ) (hn : n ≠ 0) :
    ∀ᶠ s : ℝ in 𝓝[>] 0, ∀ y, a * s⁻¹ ^ n ≤ y →
      C * ((1 + (s⁻¹ ^ n) ^ 2) * Real.exp K * Real.exp (-y)) ≤ c := by
  have h := (tendsto_small ha n hn).const_mul (|C| * Real.exp K)
  rw [mul_zero] at h
  filter_upwards [h.eventually (Iic_mem_nhds hc)] with s hs y hy
  refine le_trans ?_ hs
  calc C * ((1 + (s⁻¹ ^ n) ^ 2) * Real.exp K * Real.exp (-y))
      ≤ |C| * ((1 + (s⁻¹ ^ n) ^ 2) * Real.exp K * Real.exp (-(a * s⁻¹ ^ n))) := by
        have : Real.exp (-y) ≤ Real.exp (-(a * s⁻¹ ^ n)) := Real.exp_le_exp.2 (by linarith)
        gcongr
        exact le_abs_self C
    _ = _ := by ring

/-- One that goes to infinity. -/
theorem ev_large (K : ℝ) {D : ℝ} (hD : 0 < D) (n : ℕ) (hn : n ≠ 0) :
    ∀ᶠ s : ℝ in 𝓝[>] 0, ∀ y, 0 ≤ y → 2 ≤ D * ((1 + s⁻¹ ^ n) * Real.exp (-K) * Real.exp y) := by
  have h := (tendsto_inv_pow n hn).const_mul_atTop (mul_pos hD (Real.exp_pos (-K)))
  filter_upwards [h.eventually_ge_atTop 2, ev_unit] with s hs hs1 y hy
  have := Real.one_le_exp hy
  have hp : 0 < s⁻¹ ^ n := pow_pos (inv_pos.2 hs1.1) n
  calc (2 : ℝ) ≤ D * Real.exp (-K) * s⁻¹ ^ n := hs
    _ = D * (s⁻¹ ^ n * Real.exp (-K) * 1) := by ring
    _ ≤ _ := by gcongr; linarith

/-! ### One item -/

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ]
  [DecidableEq ρ] [Fintype Λ] [DecidableEq Λ] [Fintype ζ] [Fintype ο] [Unique ο]
  {ia ib : ι} {r₀ : ρ} {l₀ : Λ}

omit [Unique ο] in
theorem good_of_adds {T₀ s : ℝ} {life : JointLife ο} {R Tm K k u v : ℝ} (hV : |s ^ 2 * u| ≤ R)
    (hb : |v| ≤ R) (h : Adds T₀ (s⁻¹ ^ 4) K Tm (s ^ 2 * u) v k life) :
    (lastWay T₀ s).Good .hazard life R Tm K k u v := by
  refine ⟨hV, by simpa [lastWay] using hb, fun E hE hη => h E hE fun o t h1 h2 => ?_⟩
  simpa [lastWay] using hη o t h1 h2

/-- How an item stands to the last known age `T₀` of a failure. -/
def Before (T₀ : ℝ) : JointLife ο → Prop
  | .failed t m => m = none ∧ t ≤ T₀
  | .between l _ m => m = none ∧ l < T₀
  | .running _ => True

open Classical in
/-- The power of `s = ν ^ (1/4)` of an item on the way. -/
noncomputable def order (T₀ : ℝ) (life : JointLife ο) : ℤ :=
  (if life = .failed T₀ none then -2 else 0) + if ∃ y, T₀ < y ∧ life = .running y then 1 else 0

theorem last_item (h : ia ≠ ib) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : Straight i ia ib r₀ l₀)
    (hst : JointItem.Steady i) (hso : i.Sound) {T₀ : ℝ} (hT₀ : 0 < T₀) (hb : Before T₀ i.life) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ s : ℝ in 𝓝[>] 0, ENNReal.ofReal (c * s ^ order T₀ i.life)
      ≤ jointSeen .hazard ((lastWay T₀ s).parameters ia ib r₀ l₀) i := by
  have hB1 := bell_pos 1
  have hlife := hso.life
  have hself : ∀ b, lift T₀ b T₀ = 0 := fun b => by simp [lift, div_self hT₀.ne']
  cases hl : i.life with
  | failed T m =>
    rw [hl] at hb hlife
    obtain ⟨rfl, hTT⟩ := hb
    have hT : 0 < T := hlife
    rcases hTT.eq_or_lt with rfl | hTT
    · -- at the last age
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst (1 + T) T (by linarith)
      let c₁ := Real.exp (-K - 1) * Real.exp (-(2 * Real.exp K / (1 / T)))
      refine ⟨c * (c₁ * bell 1 * bell 1), by positivity, ?_⟩
      filter_upwards [ev_unit] with s ⟨hs, hs1⟩
      have ho : order T (.failed T none : JointLife ο) = -2 := by simp [order]
      have hs4 : s ^ 4 ≤ 1 := pow_le_one₀ hs.le hs1
      have hs2 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
      refine le_trans (le_of_eq ?_) (hge (lastWay T s) (lastWay_fine hT hs hs1)
        (by simp only [lastWay]; rw [abs_of_pos hT]; linarith) (s⁻¹ ^ 4 * c₁) (bell 1)
        (s ^ 2 * bell 1) (by positivity) hB1.le (Or.inr ⟨Icc 0 1, measurableSet_Icc,
          fun _ => Icc (-(s ^ 2)) 0, fun _ => measurableSet_Icc, ?_, fun _ _ => ?_,
          fun v hv u hu => ?_⟩))
      · congr 1
        rw [ho, zpow_neg]
        have : s⁻¹ ^ 4 * s ^ 2 = (s ^ (2 : ℤ))⁻¹ := by
          rw [zpow_ofNat]; field_simp
        rw [← this]; ring
      · have := standard_interval (R := 1) (a := 0) (b := 1) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], hx.2⟩
        simpa using this
      · have := standard_interval (R := 1) (a := -(s ^ 2)) (b := 0) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], by linarith [hx.2]⟩
        simpa using this
      · rw [hl]
        have hu1 : -(s ^ 4) ≤ s ^ 2 * u := by nlinarith [hu.1, sq_nonneg s]
        have hu2 : s ^ 2 * u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (sq_nonneg s) hu.2
        have hz := one_le_z hs hs1 4
        have hzz := z_mul hs 4
        refine good_of_adds (abs_le.2 ⟨by linarith, by linarith⟩)
          (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) ?_
        have := adds_failed (ο := ο) (K := K) (V := s ^ 2 * u) (b := v) hT hz hT le_rfl
          (δ := 1 / T) (by positivity) (by linarith [hv.1]) (by
            rw [hself, add_zero]; exact mul_nonpos_of_nonneg_of_nonpos (by linarith) hu2) (by
            rw [hself, add_zero]; nlinarith)
        simpa only [c₁, mul_assoc] using this
    · -- before the last age
      obtain ⟨m, hm, hlift⟩ := slope_at hT hTT
      let D := T₀ - T
      have hD : 0 < D := sub_pos.2 hTT
      let δ := (1 / T + m) / 2
      have hδ : 0 < δ := by positivity
      let R := 1 + T₀ + |m| + 2 / D
      have h2D : 0 < 2 / D := by positivity
      have hR1 : 1 ≤ R := by simp only [R]; linarith [abs_nonneg m]
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R T hR1
      let c₁ := Real.exp (-K - 1) * Real.exp (-(2 * Real.exp K / δ))
      have hBR := bell_pos R
      refine ⟨c * (c₁ * (2 * bell 1) * (1 / D * bell R)), by positivity, ?_⟩
      filter_upwards [ev_unit, ev_pow_le 2 two_ne_zero (mul_pos hδ hD)] with s ⟨hs, hs1⟩ hsδ
      have ho : order T₀ (.failed T none : JointLife ο) = 0 := by simp [order, hTT.ne]
      have hs4 : s ^ 4 ≤ 1 := pow_le_one₀ hs.le hs1
      have hs2 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
      have hs40 : 0 < s ^ 4 := by positivity
      have hs20 : 0 < s ^ 2 := by positivity
      have hzz := z_mul hs 4
      have hz := one_le_z hs hs1 4
      have hvR : ∀ u ∈ Icc (-1 : ℝ) 1, ∀ v ∈ Icc (m + s ^ 2 * u / D) (m + (s ^ 2 * u + s ^ 4) / D),
          |v| ≤ R ∧ -(s ^ 2) / D ≤ v - m := by
        intro u hu v hv
        have e1 : -(s ^ 2) / D ≤ s ^ 2 * u / D := by gcongr; nlinarith [hu.1]
        have e2 : (s ^ 2 * u + s ^ 4) / D ≤ 2 / D := by gcongr; nlinarith [hu.2]
        have e3 : -(2 / D) ≤ -(s ^ 2) / D := by
          rw [neg_div, neg_le_neg_iff]; gcongr; linarith
        refine ⟨abs_le.2 ⟨?_, ?_⟩, by linarith [hv.1]⟩
        · simp only [R]; linarith [hv.1, neg_abs_le m]
        · simp only [R]; linarith [hv.2, le_abs_self m]
      refine le_trans (le_of_eq ?_) (hge (lastWay T₀ s) (lastWay_fine hT₀ hs hs1)
        (by simp only [lastWay, R]; rw [abs_of_pos hT₀]; linarith [abs_nonneg m]) (s⁻¹ ^ 4 * c₁)
        (2 * bell 1) (s ^ 4 / D * bell R) (by positivity) (by positivity)
        (Or.inl ⟨Icc (-1) 1, measurableSet_Icc,
          fun u => Icc (m + s ^ 2 * u / D) (m + (s ^ 2 * u + s ^ 4) / D),
          fun _ => measurableSet_Icc, ?_, fun u hu => ?_, fun u hu v hv => ?_⟩))
      · congr 1
        rw [ho, zpow_zero, mul_one]
        linear_combination (-(c * c₁ * (2 * bell 1) * (1 / D) * bell R)) * hzz
      · have := standard_interval (R := 1) (a := -1) (b := 1) fun x hx => abs_le.2 hx
        convert this using 2; ring
      · have := standard_interval (R := R) fun x hx => (hvR u hu x hx).1
        convert this using 2
        ring
      · rw [hl]
        have hv' := hvR u hu v hv
        have e1 : s ^ 2 * u ≤ (v - m) * D := by
          have := (div_le_iff₀ hD).1 (show s ^ 2 * u / D ≤ v - m by linarith [hv.1])
          exact this
        have e2 : (v - m) * D ≤ s ^ 2 * u + s ^ 4 := by
          have := (le_div_iff₀ hD).1 (show v - m ≤ (s ^ 2 * u + s ^ 4) / D by linarith [hv.2])
          exact this
        have e3 : δ ≤ 1 / T + v := by
          have : -δ ≤ -(s ^ 2) / D := by
            rw [neg_div, neg_le_neg_iff, div_le_iff₀ hD]; exact hsδ
          have : δ + δ = 1 / T + m := by simp only [δ]; ring
          linarith [hv'.2]
        have hu1 : |s ^ 2 * u| ≤ 1 := by
          rw [abs_mul, abs_of_pos hs20]
          exact (mul_le_mul hs2 (abs_le.2 hu) (abs_nonneg _) zero_le_one).trans_eq (one_mul 1)
        refine good_of_adds (hu1.trans hR1) hv'.1 ?_
        have := adds_failed (ο := ο) (K := K) (V := s ^ 2 * u) (b := v) hT₀ hz hT le_rfl hδ e3 (by
          rw [hlift]
          exact mul_nonpos_of_nonneg_of_nonpos (by linarith) (by linarith)) (by
          rw [hlift]
          have : -(s ^ 4) ≤ s ^ 2 * u + -((v - m) * (T₀ - T)) := by
            change -(s ^ 4) ≤ s ^ 2 * u + -((v - m) * D); linarith
          nlinarith)
        simpa only [c₁, mul_assoc] using this
  | between l u m' =>
    rw [hl] at hb hlife
    obtain ⟨rfl, hlT⟩ := hb
    obtain ⟨hl0, hlu⟩ := (show 0 ≤ l ∧ l < u from hlife)
    -- an age within the interval and before `T₀`
    let u' := min u T₀
    have hu' : l < u' := lt_min hlu hlT
    let q := (l + u') / 2
    have hlq : l < q := by simp only [q]; linarith
    have hqu : q < u' := by simp only [q]; linarith
    have hq0 : 0 < q := hl0.trans_lt hlq
    have hqT : q < T₀ := hqu.trans_le (min_le_right _ _)
    obtain ⟨m, hm, hlift⟩ := slope_at hq0 hqT
    let D := T₀ - q
    have hD : 0 < D := sub_pos.2 hqT
    let δ := (1 / q + m) / 2
    have hδ : 0 < δ := by positivity
    have hδδ : δ + δ = 1 / q + m := by simp only [δ]; ring
    let r := min (δ / 2) (δ * (q - l) / (2 * D))
    have hql : 0 < q - l := sub_pos.2 hlq
    have hr : 0 < r := lt_min (by positivity) (by positivity)
    let d := min u' (q * (1 + δ * q))
    have hqd : q < d := lt_min hqu (by nlinarith [mul_pos hq0 (mul_pos hδ hq0)])
    let c₀ := (q + d) / 2
    have hqc : q < c₀ := by simp only [c₀]; linarith
    have hcd : c₀ < d := by simp only [c₀]; linarith
    let a := min (δ * (q - l) / 4) (δ * (d - q) / 8)
    have hdq : 0 < d - q := sub_pos.2 hqd
    have ha : 0 < a := lt_min (by positivity) (by positivity)
    let R := 1 + T₀ + |m| + r
    have hR1 : 1 ≤ R := by simp only [R]; linarith [abs_nonneg m]
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R u hR1
    have hBR := bell_pos R
    refine ⟨c * (1 / 2 * (2 * bell 1) * (r * bell R)), by positivity, ?_⟩
    filter_upwards [ev_unit, ev_pow_le 2 two_ne_zero ha, ev_small l K ha (c := 1 / 4) (by norm_num)
      2 two_ne_zero, ev_large K (sub_pos.2 hcd) 4 four_ne_zero] with s ⟨hs, hs1⟩ hsa hsmall hlarge
    have ho : order T₀ (.between l u none : JointLife ο) = 0 := by simp [order]
    have hs2 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
    have hs20 : 0 < s ^ 2 := by positivity
    have hz := one_le_z hs hs1 4
    have hz2 := one_le_z hs hs1 2
    have hzz : s⁻¹ ^ 4 = (s⁻¹ ^ 2) ^ 2 := by ring
    have hvR : ∀ v ∈ Icc (m - r) m, |v| ≤ R := fun v hv => abs_le.2
      ⟨by simp only [R]; linarith [hv.1, neg_abs_le m], by
        simp only [R]; linarith [hv.2, le_abs_self m]⟩
    refine le_trans (le_of_eq ?_) (hge (lastWay T₀ s) (lastWay_fine hT₀ hs hs1)
      (by simp only [lastWay, R]; rw [abs_of_pos hT₀]; linarith [abs_nonneg m]) (1 / 2)
      (2 * bell 1) (r * bell R) (by positivity) (by positivity)
      (Or.inl ⟨Icc (-1) 1, measurableSet_Icc, fun _ => Icc (m - r) m, fun _ => measurableSet_Icc,
        ?_, fun u hu => ?_, fun u hu v hv => ?_⟩))
    · rw [ho, zpow_zero, mul_one]
    · have := standard_interval (R := 1) (a := -1) (b := 1) fun x hx => abs_le.2 hx
      convert this using 2; ring
    · have := standard_interval (R := R) hvR
      convert this using 2; ring
    · rw [hl]
      have hu1 : |s ^ 2 * u| ≤ s ^ 2 := by
        rw [abs_mul, abs_of_pos hs20]
        exact mul_le_of_le_one_right hs20.le (abs_le.2 hu)
      have hu2 := abs_le.1 hu1
      refine good_of_adds (hu1.trans (hs2.trans hR1)) (hvR v hv) ?_
      have hra : r ≤ δ / 2 := min_le_left _ _
      have hrb : r * (2 * D) ≤ δ * (q - l) := (le_div_iff₀ (by positivity)).1 (min_le_right _ _)
      have ha1 : a ≤ δ * (q - l) / 4 := min_le_left _ _
      have ha2 : a ≤ δ * (d - q) / 8 := min_le_right _ _
      have hzm : 0 ≤ (m - v) * D := mul_nonneg (by linarith [hv.2]) hD.le
      have hlq' : lift T₀ v q = (m - v) * D := by rw [hlift]; ring
      refine adds_between (a := a) (a' := 0) hT₀ (by linarith) hl0 (hq0.trans hqc).le hcd.le
        ((min_le_left _ _).trans (min_le_left _ _)) hlu.le le_rfl (fun x hx hxl => ?_) ?_
        (fun x hx hxd => ?_) ?_
      · have e1 := lift_le (b := v) hT₀ hq0 hx
        have e2 : (m - v) * D ≤ δ * (q - l) / 2 := by nlinarith [hv.1]
        have e3 : δ * (q - l) ≤ (1 / q + v) * (q - x) := by
          have e4 : δ ≤ 1 / q + v := by linarith [hv.1]
          exact mul_le_mul e4 (by linarith) hql.le (hδ.le.trans e4)
        rw [hlq'] at e1
        linarith [hu2.2]
      · rw [hzz]
        refine hsmall _ ?_
        nlinarith [mul_pos ha (pow_pos (inv_pos.2 hs) 2)]
      · have hxq : q < x := hqc.trans hx
        have hx0 : 0 < x := hq0.trans hxq
        have e1 := lift_le (b := v) hT₀ hx0 hq0
        have e2 : 1 / q - δ ≤ 1 / x := by
          have hx1 : x ≤ q * (1 + δ * q) := hxd.le.trans (min_le_right _ _)
          rw [le_div_iff₀ hx0]
          have h1 : (1 / q - δ) * q = 1 - δ * q := by field_simp
          by_cases h2 : 1 / q - δ ≤ 0
          · exact (mul_nonpos_of_nonpos_of_nonneg h2 hx0.le).trans zero_le_one
          · calc (1 / q - δ) * x ≤ (1 / q - δ) * (q * (1 + δ * q)) := by
                  gcongr; linarith
              _ = 1 - (δ * q) ^ 2 := by rw [← mul_assoc, h1]; ring
              _ ≤ 1 := by linarith [sq_nonneg (δ * q)]
        have e3 : δ / 2 ≤ 1 / x + v := by linarith [hv.1]
        have e4 : δ / 2 * ((d - q) / 2) ≤ (1 / x + v) * (x - q) := by
          have e6 : c₀ - q = (d - q) / 2 := by simp only [c₀]; ring
          exact mul_le_mul e3 (by linarith) (by linarith) ((by positivity : 0 ≤ δ / 2).trans e3)
        have e5 : (1 / x + v) * (x - q) = -((1 / x + v) * (q - x)) := by ring
        rw [hlq'] at e1
        linarith [hu2.1]
      · have := hlarge (s⁻¹ ^ 4 * 0) (by simp)
        exact this
  | running y =>
    rw [hl] at hlife
    have hy : 0 ≤ y := hlife
    rcases le_or_gt y T₀ with hyT | hyT
    · -- up to `T₀`
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst (1 + T₀) T₀ (by linarith)
      let c₁ := Real.exp (-(2 * Real.exp K / (1 / T₀)))
      refine ⟨c * (c₁ * bell 1 * bell 1), by positivity, ?_⟩
      filter_upwards [ev_unit] with s ⟨hs, hs1⟩
      have ho : order T₀ (.running y : JointLife ο) = 0 := by
        have : ¬ ∃ y', T₀ < y' ∧ (JointLife.running y : JointLife ο) = .running y' := by
          rintro ⟨y', h1, h2⟩
          simp only [JointLife.running.injEq] at h2
          linarith
        simp only [order, this]; simp
      have hs2 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
      have hs20 : 0 < s ^ 2 := by positivity
      refine le_trans (le_of_eq ?_) (hge (lastWay T₀ s) (lastWay_fine hT₀ hs hs1)
        (by simp only [lastWay]; rw [abs_of_pos hT₀]; linarith) c₁ (bell 1)
        (bell 1) (by positivity) hB1.le (Or.inl ⟨Icc (-1) 0, measurableSet_Icc,
          fun _ => Icc 0 1, fun _ => measurableSet_Icc, ?_, fun _ _ => ?_,
          fun u hu v hv => ?_⟩))
      · rw [ho, zpow_zero, mul_one]
      · have := standard_interval (R := 1) (a := -1) (b := 0) fun x hx =>
          abs_le.2 ⟨hx.1, by linarith [hx.2]⟩
        simpa using this
      · have := standard_interval (R := 1) (a := 0) (b := 1) fun x hx =>
          abs_le.2 ⟨by linarith [hx.1], hx.2⟩
        simpa using this
      · rw [hl]
        have hz := one_le_z hs hs1 4
        have hu2 : s ^ 2 * u ≤ 0 := mul_nonpos_of_nonneg_of_nonpos (sq_nonneg s) hu.2
        refine good_of_adds (abs_le.2 ⟨by nlinarith [hu.1], by linarith⟩)
          (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) ?_
        refine adds_running hT₀ hz hy hyT hT₀ le_rfl (by positivity) (by linarith [hv.1]) ?_
        rw [hself, add_zero]; exact mul_nonpos_of_nonneg_of_nonpos (by linarith) hu2
    · -- past `T₀`
      have hy0 : 0 < y := hT₀.trans hyT
      let R := 2 + T₀ + 1 / T₀ + 1 / y
      have hR1 : 2 ≤ R := by
        have : 0 < 1 / T₀ := by positivity
        have : 0 < 1 / y := by positivity
        simp only [R]; linarith
      obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R y (by linarith)
      have hBR := bell_pos R
      have hB2 := bell_pos 2
      refine ⟨c * (Real.exp (-1) * bell 2 * (2 / y * bell R)), by positivity, ?_⟩
      filter_upwards [ev_unit, ev_small y K (a := 1 / 2) (c := 1) (by norm_num) one_pos 2
        two_ne_zero] with s ⟨hs, hs1⟩ hsmall
      have ho : order T₀ (.running y : JointLife ο) = 1 := by
        have : ∃ y', T₀ < y' ∧ (JointLife.running y : JointLife ο) = .running y' := ⟨y, hyT, rfl⟩
        simp only [order, this]; simp
      have hs2 : s ^ 2 ≤ 1 := pow_le_one₀ hs.le hs1
      have hs20 : 0 < s ^ 2 := by positivity
      have hzz : s⁻¹ ^ 4 = (s⁻¹ ^ 2) ^ 2 := by ring
      have hvR : ∀ v ∈ Icc (-(1 / T₀) - s / y) (-(1 / T₀) + s / y), |v| ≤ R := fun v hv => by
        have e1 : s / y ≤ 1 / y := by gcongr
        have e2 : 0 < 1 / T₀ := by positivity
        exact abs_le.2 ⟨by simp only [R]; linarith [hv.1], by simp only [R]; linarith [hv.2]⟩
      refine le_trans (le_of_eq ?_) (hge (lastWay T₀ s) (lastWay_fine hT₀ hs hs1)
        (by
          have : 0 < 1 / T₀ := by positivity
          have : 0 < 1 / y := by positivity
          simp only [lastWay, R]; rw [abs_of_pos hT₀]; linarith) (Real.exp (-1)) (bell 2)
        (2 * (s / y) * bell R) (by positivity) hB2.le (Or.inl ⟨Icc (-2) (-1), measurableSet_Icc,
          fun _ => Icc (-(1 / T₀) - s / y) (-(1 / T₀) + s / y), fun _ => measurableSet_Icc, ?_,
          fun _ _ => ?_, fun u hu v hv => ?_⟩))
      · rw [ho, zpow_one]; congr 1; ring
      · have := standard_interval (R := 2) (a := -2) (b := -1) fun x hx =>
          abs_le.2 ⟨hx.1, by linarith [hx.2]⟩
        convert this using 2; ring
      · have := standard_interval (R := R) hvR
        convert this using 2; ring
      · rw [hl]
        have hu2 : s ^ 2 * u ≤ -(s ^ 2) := by nlinarith [hu.2]
        have hu3 : -2 ≤ s ^ 2 * u := by nlinarith [hu.1]
        refine good_of_adds (abs_le.2 ⟨by linarith, by linarith⟩) (hvR v hv) ?_
        refine adds_below (a := s ^ 2 / 2) hT₀ (by positivity) hy le_rfl (fun x hx hxy => ?_) ?_
        · have e1 := lift_near (η := v + 1 / T₀) hT₀ hyT.le hx hxy
          have e2 : -(1 / T₀) + (v + 1 / T₀) = v := by ring
          rw [e2] at e1
          have e3 : (v + 1 / T₀) ^ 2 ≤ (s / y) ^ 2 :=
            sq_le_sq' (by linarith [hv.1]) (by linarith [hv.2])
          have e4 : y * T₀ * (v + 1 / T₀) ^ 2 / 2 ≤ y * y * (s / y) ^ 2 / 2 := by gcongr
          have e5 : y * y * (s / y) ^ 2 / 2 = s ^ 2 / 2 := by field_simp
          linarith
        · rw [hzz]
          refine hsmall _ (le_of_eq ?_)
          field_simp

/-- **Theorem 22** of degradation_joint.rst. (None: the last one failed.) A joint model with one
failure mode, a Weibull law and a proportional hazard, a link on the value of a path `a + b t`
(whatever else varies, is followed, or is read beside it), and `a` and `b` correlated as they like.
`T₀` is the last known age of a failure: no item failed at a later known age, and none is known only
to have failed in an interval that starts at `T₀` or later. If twice the number of items that failed
at `T₀` is more than the number of those that outlived it, `L` has no upper limit, over covariances
that are not singular. Late entry and right truncation are allowed. -/
theorem joint_none_last_failed {I : Type*} [Fintype I] (h : ia ≠ ib)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (hp : ∀ i, Straight (d i) ia ib r₀ l₀) {T₀ : ℝ} (hT₀ : 0 < T₀) (hb : ∀ i, Before T₀ (d i).life)
    (hkn : Nat.card {i // ∃ y, T₀ < y ∧ (d i).life = .running y}
      < 2 * Nat.card {i // (d i).life = .failed T₀ none}) (M : ℝ≥0∞) (hM : M < ⊤) :
    ∃ p : JointParameters ι κ μ ρ Λ ζ ο, p.Inside ∧ M < jointLikelihood .hazard d p := by
  classical
  have he : ∑ i, order T₀ (d i).life < 0 := by
    simp only [order, Finset.sum_add_distrib, ← Finset.sum_filter, Finset.sum_const, nsmul_eq_mul]
    rw [Nat.card_eq_fintype_card, Nat.card_eq_fintype_card, Fintype.card_subtype,
      Fintype.card_subtype] at hkn
    omega
  obtain ⟨s, hs, hs1, hsM⟩ := prod_runs_off (fun i => order T₀ (d i).life) he
    (fun i => last_item h (hp i) (hst i) (hd i) hT₀ (hb i)) (G := fun s => 0 < s ∧ s ≤ 1) ev_unit hM
  have hin : ((lastWay T₀ s).parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Inside :=
    Way.inside (lastWay_fine hT₀ hs hs1.2) h (by simp only [lastWay]; positivity)
      (by simp only [lastWay]; exact one_pos) (by simp only [lastWay]; positivity)
  exact ⟨_, hin, hsM.trans_le (prod_jointSeen_le _ hd hin.valid)⟩

#print axioms joint_none_last_failed

end Surpyval.DegradationJointLastFailure
