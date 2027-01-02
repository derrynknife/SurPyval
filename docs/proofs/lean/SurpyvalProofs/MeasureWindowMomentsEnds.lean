import SurpyvalProofs.MeasureWindowPowerLaws
import SurpyvalProofs.MeasureWindowSquares

/-!
# A Weibull with a high shape, given a window

For Theorem 38 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`).

* `stay α a b` is the number nearest to `α` between the start `a` and the end `b` of a window.
* `mean_steep`: with the scale held at `α` the mean of `X ^ j` given the window tends to `stay α a b ^ j` as the shape goes to infinity, for `0 ≤ a < b ≤ ∞` and `j ≥ 1`.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowMomentsEnds

open MeasureWindowMeans MeasureWindowWeibull MeasureWindowMomentsLimits MeasureWindowPowerLaws
open MeasureWindowSquares (gone gone_pos gone_le le_gone gone_nonneg)

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## High shapes -/

/-- The age in the window `(a, b]`, or at its start, that is nearest to `α`. -/
noncomputable def stay (α a : ℝ) : WithTop ℝ → ℝ
  | ⊤ => max α a
  | (b : ℝ) => min (max α a) b

lemma stay_top (α a : ℝ) : stay α a ⊤ = max α a := rfl
lemma stay_coe (α a b : ℝ) : stay α a (b : WithTop ℝ) = min (max α a) b := rfl

section Steep

variable {α a : ℝ} {b : WithTop ℝ} {j : ℕ}

/-- `(x - y) / (z - y) ≤ x / z` for chances `y ≤ x ≤ z`. -/
lemma alive_le_exp {c β : ℝ} (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) {u : ℝ} (hu : a < u) :
    alive (fail c β) a b u ≤ exp (-(c * (u ^ β - a ^ β))) := by
  have h1 := not_le.mpr hu
  have d := sub_pos.mpr (rpow_lt_rpow h0 hu hβ)
  induction b using WithTop.recTopCoe with
  | top => rw [alive_top, ite_eq_right h1]
  | coe b =>
    rw [alive_coe, ite_eq_right h1]
    split_ifs with h2
    · exact (exp_pos _).le
    · have p := fail_lt hc hβ h0 hl
      rw [fail_coe, fail_coe] at p
      have e : exp (-(c * u ^ β)) = exp (-(c * (u ^ β - a ^ β))) * exp (-(c * a ^ β)) := by rw [← exp_add]; congr 1; ring
      have e1 : exp (-(c * (u ^ β - a ^ β))) ≤ 1 := exp_le_one_iff.mpr (neg_nonpos.mpr (mul_pos hc d).le)
      rw [div_le_iff₀ (by linarith), e]
      nlinarith [exp_pos (-(c * b ^ β))]

/-- The chance to have failed by `u` given a window with an end at `b` is at most `U + U / B`, with the hazards `U` and `B` by these ages. -/
lemma dead_le {c β b : ℝ} (hc : 0 < c) (hβ : 0 < β) (h0 : 0 ≤ a) {u : ℝ} (hu : a < u) (hb : u < b) :
    1 - alive (fail c β) a b u ≤ c * u ^ β + u ^ β / b ^ β := by
  have hl' : (a : WithTop ℝ) < b := WithTop.coe_lt_coe.mpr (hu.trans hb)
  have p := fail_lt hc hβ h0 hl'
  rw [fail_coe, fail_coe] at p
  have d1 := sub_pos.mpr (rpow_lt_rpow h0 hu hβ)
  have d2 := sub_pos.mpr (rpow_lt_rpow (h0.trans hu.le) hb hβ)
  have a0 := rpow_nonneg h0 β
  have b0 : 0 < b ^ β := by linarith
  set s := c * (u ^ β - a ^ β)
  set t := c * (b ^ β - a ^ β)
  have hs : 0 < s := mul_pos hc d1
  have hst : s < t := mul_lt_mul_of_pos_left (by linarith) hc
  have e : 1 - alive (fail c β) a b u = gone s / gone t := by
    have e1 : ∀ x : ℝ, exp (-(c * x ^ β)) = (1 - gone (c * (x ^ β - a ^ β))) * exp (-(c * a ^ β)) := fun x => by
      rw [gone, sub_sub_cancel, ← exp_add]; congr 1; ring
    have g := (gone_pos (hs.trans hst)).ne'
    have ea := (exp_pos (-(c * a ^ β))).ne'
    rw [alive_coe, ite_eq_right (not_le.mpr hu), ite_eq_right (not_le.mpr hb), e1 u, e1 b]
    have : exp (-(c * a ^ β)) - (1 - gone t) * exp (-(c * a ^ β)) = gone t * exp (-(c * a ^ β)) := by ring
    rw [this]
    field_simp
    ring
  have g0 := gone_pos (hs.trans hst)
  have q1 : gone s / gone t ≤ s + s / t := by
    rw [div_le_iff₀ g0]
    have k := le_gone (hs.trans hst).le
    have t0 := hs.trans hst
    calc gone s ≤ s := gone_le s
      _ = (s + s / t) * (t / (1 + t)) := by field_simp; ring
      _ ≤ _ := mul_le_mul_of_nonneg_left k (by positivity)
  have q2 : s / t ≤ u ^ β / b ^ β := by
    rw [mul_div_mul_left _ _ hc.ne', div_le_div_iff₀ (by linarith) b0]
    nlinarith
  have q3 : s ≤ c * u ^ β := mul_le_mul_of_nonneg_left (by linarith) hc.le
  rw [e]; linarith

lemma scaled (hα : 0 < α) {u : ℝ} (hu : 0 ≤ u) (β : ℝ) : α ^ (-β) * u ^ β = (u / α) ^ β := by rw [div_rpow hu hα.le, rpow_neg hα.le]; ring

/-- **A high shape**, with the scale held at `α`: the age gathers at `α` if that is in the window, and else at the end of the window that is nearer to it. -/
theorem mean_steep (hα : 0 < α) (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (hj : 1 ≤ j) :
    Tendsto (fun β => meanPower (rate (α ^ (-β)) β) j a b) atTop (𝓝 (stay α a b ^ j)) := by
  have hab : ∀ u : ℝ, (b : WithTop ℝ) ≤ u → a < u := fun u hu => WithTop.coe_lt_coe.mp (hl.trans_le hu)
  have st : 0 ≤ stay α a b := by
    induction b using WithTop.recTopCoe with
    | top => exact le_max_of_le_right h0
    | coe b => exact le_min (le_max_of_le_right h0) (h0.trans (WithTop.coe_lt_coe.mp hl).le)
  rw [← (mean_step st hj).1]
  have good : ∀ᶠ β : ℝ in atTop, (∀ i ≤ j, Fits (fail (α ^ (-β)) β) (rate (α ^ (-β)) β) i a b) ∧ fail (α ^ (-β)) β a < fail (α ^ (-β)) β b := by
    filter_upwards [eventually_gt_atTop 0] with β hβ
    have hc := rpow_pos_of_pos hα (-β)
    exact ⟨fun i _ => fits hc hβ h0 hl i, fail_lt hc hβ h0 hl⟩
  have small : ∀ q : ℝ, 0 ≤ q → q < 1 → Tendsto (fun β : ℝ => q ^ β) atTop (𝓝 0) := fun q h1 h2 => tendsto_rpow_atTop_of_base_lt_one q (by linarith) h2
  have point : ∀ u, 0 < u → u ≠ stay α a b → Tendsto (fun β => alive (fail (α ^ (-β)) β) a b u) atTop (𝓝 (if u ≤ stay α a b then 1 else 0)) := fun u hu hne => by
    by_cases h1 : u ≤ a
    · have : u ≤ stay α a b := by
        induction b using WithTop.recTopCoe with
        | top => exact h1.trans (le_max_right _ _)
        | coe b => exact h1.trans (le_min (le_max_right _ _) (WithTop.coe_lt_coe.mp hl).le)
      simp only [alive, ite_eq_left h1, ite_eq_left this]; exact tendsto_const_nhds
    have ha := not_le.mp h1
    by_cases h2 : b ≤ u
    · have : ¬u ≤ stay α a b := fun k => hne (le_antisymm k (by
        induction b using WithTop.recTopCoe with
        | top => exact absurd (top_le_iff.mp h2) WithTop.coe_ne_top
        | coe b => exact (min_le_right _ _).trans (WithTop.coe_le_coe.mp h2)))
      simp only [alive, ite_eq_right h1, ite_eq_left h2, ite_eq_right this]; exact tendsto_const_nhds
    have hb := not_le.mp h2
    rcases lt_trichotomy u α with l | l | l
    · have : u ≤ stay α a b := by
        induction b using WithTop.recTopCoe with
        | top => exact l.le.trans (le_max_left _ _)
        | coe b => exact le_min (l.le.trans (le_max_left _ _)) (WithTop.coe_lt_coe.mp hb).le
      rw [ite_eq_left this]
      have t1 := small (u / α) (by positivity) ((div_lt_one hα).mpr l)
      have up : ∀ᶠ β : ℝ in atTop, alive (fail (α ^ (-β)) β) a b u ≤ 1 := by
        filter_upwards [eventually_gt_atTop 0] with β hβ
        have hc := rpow_pos_of_pos hα (-β)
        exact (alive_mem (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl) u).2
      induction b using WithTop.recTopCoe with
      | top =>
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (g := fun β => 1 - (u / α) ^ β) (by simpa using t1.const_sub 1) tendsto_const_nhds ?_ up
        filter_upwards [eventually_gt_atTop 0] with β hβ
        have hc := rpow_pos_of_pos hα (-β)
        rw [alive_top, ite_eq_right h1, ← scaled hα hu.le]
        have := add_one_le_exp (-(α ^ (-β) * (u ^ β - a ^ β)))
        have := mul_nonneg hc.le (rpow_nonneg h0 β)
        linarith
      | coe b =>
        have hb := WithTop.coe_lt_coe.mp hb
        have b0 := hu.trans hb
        have t2 := small (u / b) (by positivity) ((div_lt_one b0).mpr hb)
        refine tendsto_of_tendsto_of_tendsto_of_le_of_le' (g := fun β => 1 - ((u / α) ^ β + (u / b) ^ β)) (by simpa using (t1.add t2).const_sub 1) tendsto_const_nhds ?_ up
        filter_upwards [eventually_gt_atTop 0] with β hβ
        have := dead_le (rpow_pos_of_pos hα (-β)) hβ h0 ha hb
        rw [scaled hα hu.le, ← div_rpow hu.le b0.le] at this
        linarith
    · refine absurd ?_ hne
      rw [l] at ha hb ⊢
      induction b using WithTop.recTopCoe with
      | top => rw [stay_top, max_eq_left ha.le]
      | coe b => rw [stay_coe, max_eq_left ha.le, min_eq_left (WithTop.coe_lt_coe.mp hb).le]
    · have : ¬u ≤ stay α a b := by
        have k : stay α a b ≤ max α a := by
          induction b using WithTop.recTopCoe with
          | top => exact le_rfl
          | coe b => exact min_le_left _ _
        exact not_le.mpr (k.trans_lt (max_lt l ha))
      rw [ite_eq_right this]
      have t1 : Tendsto (fun β : ℝ => (u / α) ^ β * (1 - (a / u) ^ β)) atTop atTop :=
        Tendsto.atTop_mul_pos one_pos (tendsto_rpow_atTop_of_base_gt_one (u / α) ((one_lt_div hα).mpr l))
          (by simpa using (small (a / u) (by positivity) ((div_lt_one hu).mpr ha)).const_sub 1)
      refine squeeze_zero' (g := fun β => exp (-((u / α) ^ β * (1 - (a / u) ^ β)))) ?_ ?_ (tendsto_exp_neg_atTop_nhds_zero.comp t1)
      · filter_upwards [eventually_gt_atTop 0] with β hβ
        have hc := rpow_pos_of_pos hα (-β)
        exact (alive_mem (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl) u).1
      · filter_upwards [eventually_gt_atTop 0] with β hβ
        have hc := rpow_pos_of_pos hα (-β)
        refine (alive_le_exp hc hβ h0 hl ha).trans_eq ?_
        rw [← scaled hα hu.le, div_rpow h0 hu.le]
        have := (rpow_pos_of_pos hu β).ne'
        congr 2; field_simp
  have mem : ∀ β : ℝ, 0 < β → ∀ u, 0 ≤ alive (fail (α ^ (-β)) β) a b u ∧ alive (fail (α ^ (-β)) β) a b u ≤ 1 := fun β hβ u => by
    have hc := rpow_pos_of_pos hα (-β)
    exact alive_mem (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl) u
  induction b using WithTop.recTopCoe with
  | top =>
    set T := max α a
    have T0 : 0 < T := lt_max_of_lt_left hα
    refine mean_lim (B := fun u => exp (-((u - T) / α))) hj good ?_ ?_ point
    · filter_upwards [eventually_ge_atTop 1] with β hβ u hu
      have hβ0 : 0 < β := by linarith
      have hc := rpow_pos_of_pos hα (-β)
      rw [abs_of_nonneg (mem β hβ0 u).1]
      rcases le_or_gt u T with k | k
      · refine (mem β hβ0 u).2.trans (one_le_exp ?_)
        rw [neg_nonneg]; exact div_nonpos_of_nonpos_of_nonneg (by linarith) hα.le
      · rw [alive_top, ite_eq_right (not_le.mpr ((le_max_right _ _).trans_lt k))]
        refine exp_le_exp.mpr (neg_le_neg ?_)
        have v1 : 1 ≤ T / α := (one_le_div hα).mpr (le_max_left _ _)
        have v0 : 0 < T / α := by linarith
        have s0 : 0 ≤ (u - T) / α := div_nonneg (by linarith) hα.le
        have e : u / α = T / α * (1 + (u - T) / α / (T / α)) := by field_simp; ring
        have k1 : 1 + β * ((u - T) / α / (T / α)) ≤ (1 + (u - T) / α / (T / α)) ^ β := one_add_mul_self_le_rpow_one_add (by have := div_nonneg s0 v0.le; linarith) hβ
        have k2 : T / α ≤ (T / α) ^ β := by simpa using rpow_le_rpow_of_exponent_le v1 hβ
        have k3 : (a / α) ^ β ≤ (T / α) ^ β := rpow_le_rpow (by positivity) ((div_le_div_iff_of_pos_right hα).mpr (le_max_right _ _)) hβ0.le
        have k4 : (u / α) ^ β = (T / α) ^ β * (1 + (u - T) / α / (T / α)) ^ β := by rw [← mul_rpow v0.le (by have := div_nonneg s0 v0.le; linarith), ← e]
        have k5 : (T / α) ^ β * (1 + β * ((u - T) / α / (T / α))) ≤ (u / α) ^ β := by rw [k4]; exact mul_le_mul_of_nonneg_left k1 (by positivity)
        have k6 : (u - T) / α ≤ (T / α) ^ β * (β * ((u - T) / α / (T / α))) := by
          have q : (u - T) / α = T / α * (1 * ((u - T) / α / (T / α))) := by field_simp
          calc (u - T) / α = T / α * (1 * ((u - T) / α / (T / α))) := q
            _ ≤ _ := mul_le_mul k2 (mul_le_mul_of_nonneg_right hβ (div_nonneg s0 v0.le)) (by have := div_nonneg s0 v0.le; linarith) (by positivity)
        rw [mul_sub, scaled hα hu.le, scaled hα h0]
        rw [mul_add, mul_one] at k5
        linarith
    · have i := (power_integrable (inv_pos.mpr hα) one_pos (q := ((j - 1 : ℕ) : ℝ)) (by have := Nat.cast_nonneg (α := ℝ) (j - 1); linarith)).const_mul (j * exp (T / α))
      refine IntegrableOn.congr_fun i (fun u _ => ?_) measurableSet_Ioi
      simp only [rpow_natCast, rpow_one]
      rw [show -((u - T) / α) = T / α + -(α⁻¹ * u) by field_simp; ring, exp_add]; ring
  | coe b =>
    have hl' := WithTop.coe_lt_coe.mp hl
    refine mean_lim (B := fun u => if u ≤ b then 1 else 0) hj good ?_ (mean_step (h0.trans hl'.le) hj).2 point
    filter_upwards [eventually_gt_atTop 0] with β hβ u _
    have hc := rpow_pos_of_pos hα (-β)
    exact alive_le_step (fun u => fail_between hc hβ h0) (fail_lt hc hβ h0 hl) hl' u

end Steep

end Surpyval.MeasureWindowMomentsEnds

#print axioms Surpyval.MeasureWindowMomentsEnds.mean_steep
