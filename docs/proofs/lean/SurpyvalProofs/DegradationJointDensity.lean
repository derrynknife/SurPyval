/-
What a life adds in a joint model grows no faster than the paths: Lemma 7 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointRise
import Mathlib.MeasureTheory.Integral.IntervalIntegral.LebesgueDifferentiationThm
import Mathlib.MeasureTheory.Integral.IntervalIntegral.DerivIntegrable

namespace Surpyval.DegradationJointDensity

open MeasureTheory Set
open scoped BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointLife Surpyval.DegradationJointRise

/-! ### A chance is at most 1 -/

section Chance

variable {α β : ℝ} {η : ℝ → ℝ}

/-- Almost everywhere the hazard is the slope of the cumulative hazard. -/
theorem cum_hasDerivAt (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {u : ℝ} (hu : 0 ≤ u) :
    ∀ᵐ x, 0 < x → x < u → HasDerivAt (jointCum w α β η) (jointHaz w α β η x) x := by
  cases w
  · have h1 := (jointHaz_ii .hazard hα hβ h le_rfl hu).ae_hasDerivAt_integral
    filter_upwards [h1] with x hx h0 h2
    refine hx ?_ 0 ?_
    · rw [uIcc_of_le hu]; exact ⟨h0.le, h2.le⟩
    · rw [uIcc_of_le hu]; exact ⟨le_rfl, hu⟩
  · have h1 := (h.exp_ii le_rfl hu).ae_hasDerivAt_integral
    filter_upwards [h1] with x hx h0 h2
    have h3 : HasDerivAt (used η) (Real.exp (η x)) x := by
      refine hx ?_ 0 ?_
      · rw [uIcc_of_le hu]; exact ⟨h0.le, h2.le⟩
      · rw [uIcc_of_le hu]; exact ⟨le_rfl, hu⟩
    have h4 := h.used_pos h0
    have h5 := (h3.div_const α).rpow_const (p := β) (Or.inl (div_pos h4 hα).ne')
    refine h5.congr_deriv ?_
    change _ = β * α ^ (-β) * used η x ^ (β - 1) * Real.exp (η x)
    rw [Real.div_rpow h4.le hα.le, Real.rpow_neg hα.le, Real.rpow_sub_one hα.ne']
    field_simp

theorem part_le_one (w : JointWay) (hα : 0 < α) (hβ : 0 < β) (h : Tame η) {l u : ℝ} (hl : 0 ≤ l)
    (hlu : l ≤ u) :
    ∫ x in l..u, jointHaz w α β η x * Real.exp (-jointCum w α β η x) ≤ 1 := by
  let f : ℝ → ℝ := fun x => -Real.exp (-jointCum w α β η x)
  have hmono : MonotoneOn f (uIcc l u) := by
    rw [uIcc_of_le hlu]
    intro x hx y hy hxy
    exact neg_le_neg (Real.exp_le_exp.2 (neg_le_neg (jointCum_le w hα hβ h (hl.trans hx.1) hxy)))
  have h1 := hmono.intervalIntegral_deriv_mem_uIcc
  have h2 : ∫ x in l..u, jointHaz w α β η x * Real.exp (-jointCum w α β η x)
      = ∫ x in l..u, deriv f x := by
    refine intervalIntegral.integral_congr_ae ?_
    have hne : ∀ᵐ x : ℝ, x ≠ u := by simp [ae_iff, measure_singleton]
    filter_upwards [cum_hasDerivAt w hα hβ h (hl.trans hlu), hne] with x hx hxu hx2
    rw [uIoc_of_le hlu] at hx2
    have h3 := (hx (hl.trans_lt hx2.1) (lt_of_le_of_ne hx2.2 hxu)).fun_neg.exp.fun_neg
    rw [h3.deriv]
    ring
  rw [h2]
  have h3 : f u - f l ≤ 1 := by
    have e1 := Real.exp_pos (-jointCum w α β η u)
    have e2 : Real.exp (-jointCum w α β η l) ≤ 1 :=
      Real.exp_le_one_iff.2 (neg_nonpos.2 (jointCum_nonneg w hα hβ η hl))
    simp only [f]; linarith
  have h4 : 0 ≤ f u - f l := sub_nonneg.2 (hmono left_mem_uIcc right_mem_uIcc hlu)
  rw [uIcc_of_le h4] at h1
  exact h1.2.trans h3

end Chance

/-! ### The density of a failure -/

section Density

variable {α β : ℝ} {η : ℝ → ℝ}

theorem mul_exp_le (y : ℝ) {a : ℝ} (ha : 0 < a) : y * Real.exp (-(a * y)) ≤ 1 / a := by
  have h1 := Real.add_one_le_exp (a * y)
  rw [Real.exp_neg, le_div_iff₀ ha, mul_comm, ← mul_assoc, ← div_eq_mul_inv,
    div_le_one (Real.exp_pos _)]
  linarith

/-- If the exponent has not risen faster than at the rate `k` since the age `T₁`, the density of the
failure is at most a multiple of `1 + k`. -/
theorem density_le (w : JointWay) {T₁ T B : ℝ} (h0 : 0 ≤ T₁) (hT : T₁ < T) :
    ∃ c : ℝ, 0 < c ∧ ∀ (α β k : ℝ) (η : ℝ → ℝ), 0 < α → 0 < β → β ≤ Real.exp B → 0 ≤ k → Tame η →
      (∀ x, T₁ ≤ x → x ≤ T → η T - k * (T - x) ≤ η x) →
      jointHaz w α β η T * Real.exp (-jointCum w α β η T) ≤ c * (1 + k) := by
  have hTpos : 0 < T := h0.trans_lt hT
  let S := max T₁ (T / 2)
  have hS : S < T := max_lt hT (by linarith)
  have hS0 : 0 < S := lt_max_of_lt_right (by linarith)
  let ℓ := min (T - S) 1
  have hℓ : 0 < ℓ := lt_min (sub_pos.2 hS) one_pos
  let r : ℝ := (1 / 2) ^ Real.exp B
  have hr : 0 < r := by positivity
  let c := Real.exp 1 / (ℓ * r) + Real.exp B * Real.exp 1 / ℓ
  refine ⟨c, by positivity, fun α β k η hα hβ hβB hk hη hrise => ?_⟩
  let m := ℓ / (1 + k)
  have hk1 : 0 < 1 + k := by linarith
  have hm : 0 < m := by positivity
  have hmℓ : m ≤ T - S := (div_le_self hℓ.le (by linarith)).trans (min_le_left _ _)
  have hkm : k * m ≤ 1 := by
    have h1 : ℓ ≤ 1 := min_le_right _ _
    simp only [m]
    rw [← mul_div_assoc, div_le_one hk1]
    nlinarith
  have hexp : ∀ x, T - m ≤ x → x ≤ T → Real.exp (η T) * Real.exp (-1) ≤ Real.exp (η x) := by
    intro x hx hxT
    rw [← Real.exp_add]
    refine Real.exp_le_exp.2 ?_
    have h1 := hrise x ((le_max_left _ _).trans (by linarith)) hxT
    have h2 : k * (T - x) ≤ k * m := by gcongr; linarith
    linarith
  cases w
  · -- the hazard is multiplied
    have hy := jointHaz_pos .hazard hα hβ hη hTpos
    have hge : m * (jointHaz .hazard α β η T * (Real.exp (-1) * r)) ≤ jointCum .hazard α β η T := by
      have := cum_ge hα hβ hη (a := T - m) (b := T) (t := T)
        (m := jointHaz .hazard α β η T * (Real.exp (-1) * r)) (by linarith) (by linarith) le_rfl
        fun x hx hxT => by
          have hx2 : T / 2 ≤ x := (le_max_right T₁ _).trans (by linarith)
          have hx0 : 0 < x := by linarith
          have h1 := hexp x hx.le hxT.le
          have h2 : T ^ (β - 1) * r ≤ x ^ (β - 1) := by
            have h3 : x ^ (β - 1) = T ^ (β - 1) * (x / T) ^ (β - 1) := by
              rw [← Real.mul_rpow hTpos.le (by positivity)]; congr 1; field_simp
            rw [h3]
            have hq0 : 0 < x / T := by positivity
            have hq1 : x / T ≤ 1 := (div_le_one hTpos).2 hxT.le
            have hq2 : 1 / 2 ≤ x / T := by rw [le_div_iff₀ hTpos]; linarith
            gcongr
            rcases le_total 1 β with hb | hb
            · calc r ≤ (1 / 2 : ℝ) ^ (β - 1) :=
                    Real.rpow_le_rpow_of_exponent_ge (by norm_num) (by norm_num) (by linarith)
                _ ≤ _ := Real.rpow_le_rpow (by norm_num) hq2 (by linarith)
            · calc r ≤ 1 := Real.rpow_le_one (by norm_num) (by norm_num) (Real.exp_pos _).le
                _ ≤ _ := Real.one_le_rpow_of_pos_of_le_one_of_nonpos hq0 hq1 (by linarith)
          simp only [jointHaz]
          calc β * α ^ (-β) * T ^ (β - 1) * Real.exp (η T) * (Real.exp (-1) * r)
              = β * α ^ (-β) * (T ^ (β - 1) * r) * (Real.exp (η T) * Real.exp (-1)) := by ring
            _ ≤ _ := by gcongr
      rwa [sub_sub_cancel] at this
    have ha : 0 < m * (Real.exp (-1) * r) := by positivity
    calc jointHaz .hazard α β η T * Real.exp (-jointCum .hazard α β η T)
        ≤ jointHaz .hazard α β η T
            * Real.exp (-(m * (Real.exp (-1) * r) * jointHaz .hazard α β η T)) := by
          gcongr
          refine le_trans (le_of_eq ?_) hge; ring
      _ ≤ 1 / (m * (Real.exp (-1) * r)) := mul_exp_le _ ha
      _ = Real.exp 1 / (ℓ * r) * (1 + k) := by
          simp only [m]; rw [Real.exp_neg]; field_simp
      _ ≤ _ := by
          gcongr
          simp only [c]
          have : 0 ≤ Real.exp B * Real.exp 1 / ℓ := by positivity
          linarith
  · -- the clock is sped up
    have hA := hη.used_pos hTpos
    have hge : m * (Real.exp (η T) * Real.exp (-1)) ≤ used η T := by
      have hTm : 0 ≤ T - m := by linarith
      have h1 := hη.used_sub hTm (by linarith : T - m ≤ T)
      have h2 : (T - (T - m)) * (Real.exp (η T) * Real.exp (-1))
          ≤ ∫ x in (T - m)..T, Real.exp (η x) := by
        rw [← smul_eq_mul, ← intervalIntegral.integral_const]
        exact intervalIntegral.integral_mono_on (by linarith) intervalIntegrable_const
          (hη.exp_ii hTm (by linarith)) fun x hx => hexp x hx.1 hx.2
      rw [← h1, sub_sub_cancel] at h2
      have := used_nonneg (η := η) hTm
      linarith
    let v := (used η T / α) ^ β
    have hv : 0 < v := by positivity
    have e1 : jointHaz .clock α β η T = β * v * (Real.exp (η T) / used η T) := by
      change β * α ^ (-β) * used η T ^ (β - 1) * Real.exp (η T) = _
      simp only [v]
      rw [Real.div_rpow hA.le hα.le, Real.rpow_neg hα.le, Real.rpow_sub_one hA.ne']
      field_simp
    have e2 : jointCum .clock α β η T = v := rfl
    have e3 : Real.exp (η T) / used η T ≤ Real.exp 1 / m := by
      rw [div_le_div_iff₀ hA hm]
      have h1 : Real.exp 1 * Real.exp (-1) = 1 := by rw [← Real.exp_add]; simp
      calc Real.exp (η T) * m = Real.exp 1 * (m * (Real.exp (η T) * Real.exp (-1))) := by
            linear_combination (-(Real.exp (η T) * m)) * h1
        _ ≤ _ := by gcongr
    have e4 := mul_exp_le v one_pos
    rw [e1, e2]
    calc β * v * (Real.exp (η T) / used η T) * Real.exp (-v)
        = β * (v * Real.exp (-(1 * v))) * (Real.exp (η T) / used η T) := by rw [one_mul]; ring
      _ ≤ Real.exp B * (1 / 1) * (Real.exp 1 / m) := by gcongr
      _ = Real.exp B * Real.exp 1 / ℓ * (1 + k) := by simp only [m]; field_simp
      _ ≤ _ := by
          gcongr
          simp only [c]
          have : 0 ≤ Real.exp 1 / (ℓ * r) := by positivity
          linarith

end Density

/-! ### Lemma 7 -/

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ]
  [Fintype ζ] [Fintype ο]

/-- Before the age `T` what the hazard follows changes no faster than a multiple of the age: since
half that age, or since the lag. (So it is for the value, the slope and the area of a path that is a
polynomial, or a spline whose slope is continuous: `smooth_settles`.) -/
def Settles (i : JointItem ι κ μ ρ Λ ζ ο) (T : ℝ) : Prop :=
  ∃ T₁ K : ℝ, 0 ≤ T₁ ∧ T₁ < T ∧ 0 ≤ K ∧
    (∀ l a s, T₁ ≤ s → s ≤ T → |i.own l T a - i.own l s a| ≤ K * (T - s)) ∧
    ∀ l a s, T₁ ≤ s → s ≤ T → |i.shared l T a - i.shared l s a| ≤ K * (T - s)

/-- The lifetime's parameters are in a bounded set: `log α`, `log β` and the coefficients within
`B`. -/
structure Boxed (B : ℝ) (p : JointParameters ι κ μ ρ Λ ζ ο) : Prop where
  scale : ∀ o, |Real.log (p.scale o)| ≤ B
  shape : ∀ o, |Real.log (p.shape o)| ≤ B
  effect : ∀ o z, |p.effect o z| ≤ B
  link : ∀ o l, |p.link o l| ≤ B

omit [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] in
/-- A row that is the shift, by a lag, of a function with a continuous slope changes no faster than a
multiple of the age. -/
theorem smooth_settles {f g : ℝ → ℝ} {T₁ T lag : ℝ} (hg : ContDiff ℝ 1 g)
    (h : ∀ s, T₁ ≤ s → s ≤ T → f s = g (s - lag)) :
    ∃ K : ℝ, 0 ≤ K ∧ ∀ s, T₁ ≤ s → s ≤ T → |f T - f s| ≤ K * (T - s) := by
  obtain ⟨K, hK⟩ := (hg.locallyLipschitz.locallyLipschitzOn).exists_lipschitzOnWith_of_compact
    (isCompact_Icc (a := T₁ - lag) (b := T - lag))
  refine ⟨K, K.2, fun s h1 h2 => ?_⟩
  rw [h s h1 h2, h T (h1.trans h2) le_rfl]
  have := hK.dist_le_mul (T - lag) ⟨by linarith, le_rfl⟩ (s - lag) ⟨by linarith, by linarith⟩
  rw [Real.dist_eq, Real.dist_eq] at this
  refine this.trans (le_of_eq ?_)
  congr 1
  rw [show T - lag - (s - lag) = T - s by ring, abs_of_nonneg (by linarith)]

/-- The size of a vector: its largest entry. -/
theorem sum_abs_le {γ : Type*} [Fintype γ] (v : γ → ℝ) : ∑ a, |v a| ≤ Fintype.card γ * ‖v‖ := by
  calc ∑ a, |v a| ≤ ∑ _a : γ, ‖v‖ := Finset.sum_le_sum fun a _ => norm_le_pi_norm v a
    _ = _ := by simp

omit [DecidableEq ι] [Fintype ρ] in
/-- **Lemma 7** of degradation_joint.rst. With `log α`, `log β`, `γ` and `ζ` in a bounded set, an item
that failed at a known age adds at most a multiple of `1 + |θ| + |C|` (sizes by the largest entry),
and any other at most 1: in a proportional hazard or on a clock, with one failure mode or several,
known or not. -/
theorem joint_life_le (w : JointWay) {i : JointItem ι κ μ ρ Λ ζ ο} (hst : JointItem.Steady i)
    (hi : i.Sound) (B : ℝ) :
    (∀ T m, i.life = .failed T m → Settles i T → ∃ c : ℝ, 0 < c ∧
      ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid → Boxed B p → ∀ θ : ι → ℝ,
        jointLifeTerm w p.scale p.shape (jointExponent p i θ) i.life
          ≤ c * (1 + ‖θ‖ + ‖p.shared‖)) ∧
    ((∀ T m, i.life ≠ .failed T m) → ∀ p : JointParameters ι κ μ ρ Λ ζ ο, p.Valid →
      ∀ θ : ι → ℝ, jointLifeTerm w p.scale p.shape (jointExponent p i θ) i.life ≤ 1) := by
  classical
  -- one mode's part
  have hone : ∀ (p : JointParameters ι κ μ ρ Λ ζ ο), p.Valid → ∀ (θ : ι → ℝ) (o : ο) (x : ℝ),
      0 ≤ x → jointSurv w p.scale p.shape (jointExponent p i θ) x
        ≤ Real.exp (-jointCum w (p.scale o) (p.shape o) (jointExponent p i θ o) x) :=
    fun p hp θ o x hx => by
      refine Real.exp_le_exp.2 (neg_le_neg ?_)
      exact Finset.single_le_sum
        (f := fun o => jointCum w (p.scale o) (p.shape o) (jointExponent p i θ o) x)
        (fun o _ => jointCum_nonneg w (hp.scale o) (hp.shape o) _ hx) (Finset.mem_univ o)
  have hlife := hi.life
  constructor
  · intro T m hl hs
    rw [hl] at hlife
    have hT : 0 < T := hlife
    obtain ⟨T₁, K, h0, h1, hK, hown, hsh⟩ := hs
    obtain ⟨c, hc, hle⟩ := density_le w (B := B) h0 h1
    let k₀ := |B| * (Fintype.card Λ * (K * (Fintype.card ι + Fintype.card κ)))
    have hk₀ : 0 ≤ k₀ := by positivity
    -- one mode's density
    have hmode : ∀ (p : JointParameters ι κ μ ρ Λ ζ ο), p.Valid → Boxed B p → ∀ (θ : ι → ℝ) (o : ο),
        jointHaz w (p.scale o) (p.shape o) (jointExponent p i θ o) T
          * jointSurv w p.scale p.shape (jointExponent p i θ) T
          ≤ c * (1 + k₀) * (1 + ‖θ‖ + ‖p.shared‖) := by
      intro p hp hB θ o
      have hhaz := jointHaz_nonneg w (hp.scale o) (hp.shape o) (jointExponent p i θ o) hT.le
      refine (mul_le_mul_of_nonneg_left (hone p hp θ o T hT.le) hhaz).trans ?_
      have hq0 : 0 ≤ ‖θ‖ + ‖p.shared‖ := by positivity
      refine (hle _ _ (k₀ * (‖θ‖ + ‖p.shared‖)) _ (hp.scale o) (hp.shape o) ?_ (by positivity)
        (Steady.tame hst p θ o) fun x hx hxT => ?_).trans ?_
      · rw [← Real.exp_log (hp.shape o)]
        exact Real.exp_le_exp.2 ((le_abs_self _).trans (hB.shape o))
      · have e1 : jointExponent p i θ o T - jointExponent p i θ o x
            = ∑ l, p.link o l * (dotProduct (i.own l T - i.own l x) θ
              + dotProduct (i.shared l T - i.shared l x) p.shared) := by
          simp only [jointExponent, sub_dotProduct]
          rw [add_sub_add_left_eq_sub, ← Finset.sum_sub_distrib]
          exact Finset.sum_congr rfl fun l _ => by ring
        have hTx : 0 ≤ T - x := by linarith
        have e2 : jointExponent p i θ o T - jointExponent p i θ o x
            ≤ k₀ * (‖θ‖ + ‖p.shared‖) * (T - x) := by
          rw [e1]
          calc ∑ l, p.link o l * (dotProduct (i.own l T - i.own l x) θ
                + dotProduct (i.shared l T - i.shared l x) p.shared)
              ≤ ∑ _l : Λ, |B| * (K * (T - x) * (Fintype.card ι * ‖θ‖)
                  + K * (T - x) * (Fintype.card κ * ‖p.shared‖)) := by
                refine Finset.sum_le_sum fun l _ => (le_abs_self _).trans ?_
                rw [abs_mul]
                have e3 := (hB.link o l).trans (le_abs_self B)
                have e4 : |dotProduct (i.own l T - i.own l x) θ|
                    ≤ K * (T - x) * (Fintype.card ι * ‖θ‖) :=
                  (dot_le fun a => hown l a x hx hxT).trans (by gcongr; exact sum_abs_le θ)
                have e5 : |dotProduct (i.shared l T - i.shared l x) p.shared|
                    ≤ K * (T - x) * (Fintype.card κ * ‖p.shared‖) :=
                  (dot_le fun a => hsh l a x hx hxT).trans (by gcongr; exact sum_abs_le _)
                exact mul_le_mul e3 ((abs_add_le _ _).trans (add_le_add e4 e5)) (abs_nonneg _)
                  (abs_nonneg _)
            _ = |B| * (Fintype.card Λ * (K * (T - x))) * (Fintype.card ι * ‖θ‖
                  + Fintype.card κ * ‖p.shared‖) := by
                rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]; ring
            _ ≤ |B| * (Fintype.card Λ * (K * (T - x))) * ((Fintype.card ι + Fintype.card κ)
                  * (‖θ‖ + ‖p.shared‖)) := by
                gcongr
                have h1 : (0 : ℝ) ≤ Fintype.card ι * ‖p.shared‖ := by positivity
                have h2 : (0 : ℝ) ≤ Fintype.card κ * ‖θ‖ := by positivity
                nlinarith
            _ = _ := by simp only [k₀]; ring
        linarith
      · change c * (1 + k₀ * (‖θ‖ + ‖p.shared‖)) ≤ _
        rw [mul_assoc c]
        refine mul_le_mul_of_nonneg_left ?_ hc.le
        nlinarith
    refine ⟨(1 + Fintype.card ο) * (c * (1 + k₀)), by positivity, fun p hp hB θ => ?_⟩
    have hbig : 0 ≤ c * (1 + k₀) * (1 + ‖θ‖ + ‖p.shared‖) := by positivity
    rw [hl]
    cases m with
    | some o =>
      refine (hmode p hp hB θ o).trans ?_
      have : (0 : ℝ) ≤ Fintype.card ο := Nat.cast_nonneg _
      nlinarith
    | none =>
      simp only [jointLifeTerm, Finset.sum_mul]
      refine (Finset.sum_le_sum fun o _ => hmode p hp hB θ o).trans ?_
      rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul]
      nlinarith
  · intro hn p hp θ
    cases hl : i.life with
    | failed T m => exact absurd hl (hn T m)
    | running s =>
      rw [hl] at hlife
      exact jointSurv_le_one w hp.scale hp.shape _ hlife
    | between l u m =>
      rw [hl] at hlife
      obtain ⟨h0, hlu⟩ := (show 0 ≤ l ∧ l < u from hlife)
      cases m with
      | none =>
        have h1 := jointSurv_le_one w hp.scale hp.shape (jointExponent p i θ) h0
        have h2 := jointSurv_pos w p.scale p.shape (jointExponent p i θ) u
        simp only [jointLifeTerm]; linarith
      | some o =>
        have ht := fun o => Steady.tame hst p θ o
        refine le_trans ?_ (part_le_one w (hp.scale o) (hp.shape o) (ht o) h0 hlu.le)
        refine intervalIntegral.integral_mono_on hlu.le
          (part_ii w hp.scale hp.shape ht o h0 hlu.le) ?_ fun x hx => ?_
        · refine ii_of_le hlu.le ((jointHaz_meas w (ht o)).mul ?_)
            (jointHaz_ii w (hp.scale o) (hp.shape o) (ht o) h0 hlu.le) fun x h1 _ => ?_
          · have h1 := jointCum_meas₂ (Θ := Unit) (α := p.scale o) (β := p.shape o) w
              (e := fun _ => jointExponent p i θ o) ((ht o).meas.comp measurable_snd)
            have h2 := at_path h1 ()
            exact h2.neg.exp
          · have hx := h0.trans_lt h1
            have h2 := jointHaz_pos w (hp.scale o) (hp.shape o) (ht o) hx
            rw [abs_of_pos (mul_pos h2 (Real.exp_pos _))]
            refine mul_le_of_le_one_right h2.le (Real.exp_le_one_iff.2 (neg_nonpos.2 ?_))
            exact jointCum_nonneg w (hp.scale o) (hp.shape o) _ hx.le
        · have hx0 := h0.trans hx.1
          exact mul_le_mul_of_nonneg_left (hone p hp θ o x hx0)
            (jointHaz_nonneg w (hp.scale o) (hp.shape o) _ hx0)

#print axioms joint_life_le

end Surpyval.DegradationJointDensity
