/-
The threshold is never ruled out for a joint model with a proportional hazard: Theorem 24 of
docs/proofs/degradation_joint.rst.
-/
import SurpyvalProofs.DegradationJointLastFailure

namespace Surpyval.DegradationJointNeverOut

open MeasureTheory ProbabilityTheory Set Filter Topology
open scoped ENNReal BigOperators
open Surpyval.DegradationJointModel Surpyval.DegradationJointChances
open Surpyval.DegradationJointLife Surpyval.DegradationJointThreshold
open Surpyval.DegradationJointRise Surpyval.DegradationJointLastFailure

/-- The way of Theorem 24: `a` and `b` independent with the mean 0 and the variance 1 (anything else
that could vary does not), and the hazard `(1 + z) e ^ (z (log t + a + b t))`. -/
noncomputable def thresholdWay (z : ℝ) : Way where
  T := 0
  sV := 1
  sb := 1
  mb := 0
  ε := 0
  z := z
  α := 1
  β := 1 + z

theorem thresholdWay_fine {z : ℝ} (hz : 0 ≤ z) : (thresholdWay z).Fine where
  ε0 := le_rfl
  ε1 := zero_le_one
  z0 := hz
  zε := by simp [thresholdWay]
  α0 := one_pos
  β0 := by simp only [thresholdWay]; linarith

theorem top_small (C K : ℝ) {a c : ℝ} (ha : 0 < a) (hc : 0 < c) :
    ∀ᶠ z : ℝ in atTop, C * ((1 + z) * Real.exp K * Real.exp (-(z * a))) ≤ c := by
  have h1 := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 1 a ha
  have h2 := tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero 0 a ha
  have h3 := (h2.add h1).const_mul (C * Real.exp K)
  rw [add_zero, mul_zero] at h3
  filter_upwards [h3.eventually (Iic_mem_nhds hc)] with z hz
  refine le_trans (le_of_eq ?_) hz
  rw [Real.rpow_zero, Real.rpow_one, show -a * z = -(z * a) by ring]
  ring

variable {ι κ μ ρ Λ ζ ο : Type*} [Fintype ι] [DecidableEq ι] [Fintype κ] [Fintype ρ]
  [DecidableEq ρ] [Fintype Λ] [DecidableEq Λ] [Fintype ζ] [Fintype ο] [Unique ο]
  {ia ib : ι} {r₀ : ρ} {l₀ : Λ}

omit [Unique ο] in
theorem good_of_adds₁ {z : ℝ} {life : JointLife ο} {R Tm K k u v : ℝ} (hV : |u| ≤ R)
    (hb : |v| ≤ R) (h : Adds 1 z K Tm (u + v) v k life) :
    (thresholdWay z).Good .hazard life R Tm K k u v := by
  refine ⟨by simpa [thresholdWay] using hV, by simpa [thresholdWay] using hb, fun E hE hη => ?_⟩
  have h1 : scaleAt 1 z = 1 := by simp [scaleAt]
  have := h E hE fun o t h2 h3 => by
    have h4 := hη o t h2 h3
    simp only [thresholdWay] at h4
    convert h4 using 2
    ring
  rw [h1] at this
  exact this

theorem lift_one (u v x : ℝ) : u + v + lift 1 v x = u + v * x + Real.log x := by
  simp only [lift, div_one]; ring

theorem never_item (h : ia ≠ ib) {i : JointItem ι κ μ ρ Λ ζ ο} (hi : Straight i ia ib r₀ l₀)
    (hst : JointItem.Steady i) (hso : i.Sound) (hb : Plain i.life) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ z : ℝ in atTop,
      ENNReal.ofReal c ≤ jointSeen .hazard ((thresholdWay z).parameters ia ib r₀ l₀) i := by
  have hB1 := bell_pos 1
  have hlife := hso.life
  have hT0 : ∀ z R : ℝ, 0 ≤ R → |(thresholdWay z).T| ≤ R := fun z R hR => by
    simpa [thresholdWay] using hR
  have hI : ENNReal.ofReal (bell 1) ≤ gaussianReal 0 1 (Icc 0 1) := by
    have := standard_interval (R := 1) (a := 0) (b := 1) fun x hx =>
      abs_le.2 ⟨by linarith [hx.1], hx.2⟩
    simpa using this
  cases hl : i.life with
  | failed T m =>
    rw [hl] at hb hlife
    obtain rfl : m = none := hb
    have hT : 0 < T := hlife
    let R := 2 + |Real.log T| + T
    have hR1 : 2 ≤ R := by simp only [R]; linarith [abs_nonneg (Real.log T)]
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R T (by linarith)
    have hBR := bell_pos R
    let c₁ := Real.exp (-K - 1) * Real.exp (-(2 * Real.exp K / (1 / T)))
    refine ⟨c * (c₁ * bell 1 * bell R), by positivity, ?_⟩
    filter_upwards [eventually_ge_atTop 1] with z hz
    have hz0 : 0 < z := by linarith
    have hzi : 1 / z ≤ 1 := (div_le_one hz0).2 hz
    have hzi0 : 0 < 1 / z := by positivity
    have huR : ∀ v ∈ Icc (0 : ℝ) 1, ∀ u ∈ Icc (-(Real.log T + v * T) - 1 / z)
        (-(Real.log T + v * T)), |u| ≤ R := fun v hv u hu => by
      have h1 : 0 ≤ v * T := mul_nonneg hv.1 hT.le
      have h2 : v * T ≤ T := mul_le_of_le_one_left hT.le hv.2
      exact abs_le.2 ⟨by simp only [R]; linarith [hu.1, le_abs_self (Real.log T)], by
        simp only [R]; linarith [hu.2, neg_abs_le (Real.log T)]⟩
    refine le_trans (le_of_eq ?_) (hge (thresholdWay z) (thresholdWay_fine hz0.le)
      (hT0 z R (by linarith)) (z * c₁) (bell 1) (1 / z * bell R) (by positivity) hB1.le
      (Or.inr ⟨Icc 0 1, measurableSet_Icc, fun v => Icc (-(Real.log T + v * T) - 1 / z)
        (-(Real.log T + v * T)), fun _ => measurableSet_Icc, hI, fun v hv => ?_,
        fun v hv u hu => ?_⟩))
    · congr 1; field_simp
    · have := standard_interval (R := R) (huR v hv)
      convert this using 2; ring
    · rw [hl]
      refine good_of_adds₁ (huR v hv u hu)
        (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) ?_
      have := adds_failed (ο := ο) (K := K) (V := u + v) (b := v) one_pos hz hT le_rfl
        (δ := 1 / T) (by positivity) (by linarith [hv.1])
        (by rw [lift_one]; exact mul_nonpos_of_nonneg_of_nonpos hz0.le (by linarith [hu.2]))
        (by
          rw [lift_one]
          have h1 : z * -(1 / z) = -1 := by field_simp
          rw [← h1]
          exact mul_le_mul_of_nonneg_left (by linarith [hu.1]) hz0.le)
      simpa only [c₁, mul_assoc] using this
  | between l u' m =>
    rw [hl] at hb hlife
    obtain rfl : m = none := hb
    obtain ⟨hl0, hlu⟩ := (show 0 ≤ l ∧ l < u' from hlife)
    let D := (u' - l) / 3
    have hD : 0 < D := by have := sub_pos.2 hlu; positivity
    have hu3 : u' = l + 3 * D := by simp only [D]; ring
    let q₁ := l + D
    let q₂ := l + 2 * D
    have hq₁ : 0 < q₁ := by simp only [q₁]; linarith
    have hq₂ : 0 < q₂ := by simp only [q₂]; linarith
    have hqq : q₁ < q₂ := by simp only [q₁, q₂]; linarith
    have hlog := Real.log_lt_log hq₁ hqq
    let R := 1 + |Real.log q₁| + |Real.log q₂| + q₂
    have hR1 : 1 ≤ R := by
      simp only [R]; linarith [abs_nonneg (Real.log q₁), abs_nonneg (Real.log q₂)]
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R u' hR1
    have hBR := bell_pos R
    let W := Real.log q₂ - Real.log q₁
    have hW : 0 < W := sub_pos.2 hlog
    refine ⟨c * (1 / 2 * bell 1 * (W * bell R)), by positivity, ?_⟩
    filter_upwards [eventually_ge_atTop 1, top_small l K (a := D / q₁) (c := 1 / 4) (by positivity)
      (by norm_num), (tendsto_id.const_mul_atTop
        (mul_pos hD (Real.exp_pos (-K)))).eventually_ge_atTop 2] with z hz hsmall hlarge
    have hz0 : 0 < z := by linarith
    have huR : ∀ v ∈ Icc (0 : ℝ) 1, ∀ u ∈ Icc (-(Real.log q₂ + v * q₂))
        (-(Real.log q₁ + v * q₁)), |u| ≤ R := fun v hv u hu => by
      have h1 : 0 ≤ v * q₁ := mul_nonneg hv.1 hq₁.le
      have h2 : v * q₂ ≤ q₂ := mul_le_of_le_one_left hq₂.le hv.2
      exact abs_le.2 ⟨by
        simp only [R]; linarith [hu.1, le_abs_self (Real.log q₂), abs_nonneg (Real.log q₁)], by
        simp only [R]; linarith [hu.2, neg_abs_le (Real.log q₁), abs_nonneg (Real.log q₂)]⟩
    refine hge (thresholdWay z) (thresholdWay_fine hz0.le)
      (hT0 z R (by linarith)) (1 / 2) (bell 1) (W * bell R) (by positivity) hB1.le
      (Or.inr ⟨Icc 0 1, measurableSet_Icc, fun v => Icc (-(Real.log q₂ + v * q₂))
        (-(Real.log q₁ + v * q₁)), fun _ => measurableSet_Icc, hI, fun v hv => ?_,
        fun v hv u hu => ?_⟩)
    · refine le_trans (ENNReal.ofReal_le_ofReal ?_) (standard_interval (R := R) (huR v hv))
      have : v * q₁ ≤ v * q₂ := mul_le_mul_of_nonneg_left hqq.le hv.1
      have : W ≤ -(Real.log q₁ + v * q₁) - -(Real.log q₂ + v * q₂) := by
        simp only [W]; linarith
      gcongr
    · rw [hl]
      refine good_of_adds₁ (huR v hv u hu)
        (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) ?_
      refine adds_between (a := D / q₁) (a' := 0) (c := q₂) (d := u') one_pos hz0.le hl0 hq₂.le
        (by simp only [q₂]; linarith) le_rfl hlu.le le_rfl (fun x hx hxl => ?_) hsmall
        (fun x hx hxd => ?_) ?_
      · rw [lift_one]
        have e1 := Real.log_le_sub_one_of_pos (div_pos hx hq₁)
        rw [Real.log_div hx.ne' hq₁.ne'] at e1
        have e2 : x / q₁ - 1 ≤ -(D / q₁) := by
          have : x / q₁ - 1 = -((q₁ - x) / q₁) := by field_simp; ring
          rw [this, neg_le_neg_iff]
          have : D ≤ q₁ - x := by simp only [q₁]; linarith
          gcongr
        have e3 : v * x ≤ v * q₁ :=
          mul_le_mul_of_nonneg_left (by simp only [q₁]; linarith) hv.1
        linarith [hu.2]
      · rw [lift_one]
        have e1 := Real.log_le_log hq₂ hx.le
        have e2 : v * q₂ ≤ v * x := mul_le_mul_of_nonneg_left hx.le hv.1
        linarith [hu.1]
      · have e1 : u' - q₂ = D := by simp only [q₂]; linarith
        rw [e1, mul_zero, Real.exp_zero, mul_one]
        refine hlarge.trans ?_
        have := Real.exp_pos (-K)
        calc D * Real.exp (-K) * z = D * (z * Real.exp (-K)) := by ring
          _ ≤ _ := by gcongr; linarith
  | running y =>
    rw [hl] at hlife
    have hy : 0 ≤ y := hlife
    let R := 2 + |Real.log y| + y
    have hR1 : 2 ≤ R := by simp only [R]; linarith [abs_nonneg (Real.log y)]
    obtain ⟨K, hK, c, hc, hge⟩ := item_ge .hazard h hi hst R y (by linarith)
    have hBR := bell_pos R
    refine ⟨c * (Real.exp (-1) * bell R * bell 1), by positivity, ?_⟩
    filter_upwards [eventually_ge_atTop 1, top_small y K (a := 1) (c := 1) one_pos
      one_pos] with z hz hsmall
    have hz0 : 0 < z := by linarith
    have huR : ∀ u ∈ Icc (-Real.log y - 2 - y) (-Real.log y - 1 - y), |u| ≤ R := fun u hu =>
      abs_le.2 ⟨by simp only [R]; linarith [hu.1, le_abs_self (Real.log y)], by
        simp only [R]; linarith [hu.2, neg_abs_le (Real.log y)]⟩
    refine hge (thresholdWay z) (thresholdWay_fine hz0.le)
      (hT0 z R (by linarith)) (Real.exp (-1)) (bell R) (bell 1) (by positivity) hBR.le
      (Or.inl ⟨Icc (-Real.log y - 2 - y) (-Real.log y - 1 - y), measurableSet_Icc,
        fun _ => Icc 0 1, fun _ => measurableSet_Icc, ?_, fun _ _ => hI, fun u hu v hv => ?_⟩)
    · have := standard_interval (R := R) huR
      convert this using 2; ring
    · rw [hl]
      refine good_of_adds₁ (huR u hu)
        (abs_le.2 ⟨by linarith [hv.1], by linarith [hv.2]⟩) ?_
      refine adds_below (a := 1) one_pos hz0.le hy le_rfl (fun x hx hxy => ?_) hsmall
      rw [lift_one]
      have e1 := Real.log_le_log hx hxy
      have e2 : v * x ≤ y := (mul_le_of_le_one_left hx.le hv.2).trans hxy
      linarith [hu.2]

omit [Fintype κ] [Fintype ρ] [Fintype Λ] [Fintype ζ] [Fintype ο] [Unique ο] in
/-- Along the way only the link's coefficient `z`, the shape and the level (`α = 1`, so that the
level `β α ^ (-β)` is `1 + z`) change; `a` and `b` are not correlated. -/
theorem thresholdWay_held (hab : ia ≠ ib) (z : ℝ) :
    let p : JointParameters ι κ μ ρ Λ ζ ο := (thresholdWay z).parameters ia ib r₀ l₀
    p.mean = 0 ∧ p.shared = 0 ∧ p.noise = (fun _ => 1) ∧ p.effect = 0
      ∧ p.cov = Matrix.diagonal (fun j => if j = ia ∨ j = ib then 1 else 0)
      ∧ (∀ o l, p.link o l = if l = l₀ then z else 0)
      ∧ (∀ o, p.shape o = 1 + z) ∧ ∀ o, p.scale o = 1 := by
  refine ⟨?_, rfl, rfl, rfl, ?_, fun _ _ => rfl, fun _ => rfl, fun _ => rfl⟩
  · funext j r
    simp [Way.parameters, thresholdWay]
  · have h1 : (thresholdWay z).factor ia ib
        = Matrix.diagonal (fun j => if j = ia ∨ j = ib then 1 else 0) := by
      ext j k
      simp only [Way.factor, thresholdWay, Matrix.diagonal_apply]
      by_cases h1 : j = ia
      · subst h1
        by_cases h2 : k = j
        · subst h2; simp
        · simp [h2, Ne.symm h2]
      · by_cases h2 : j = ib
        · subst h2
          by_cases h3 : k = j
          · subst h3; simp [h1]
          · simp [h1, h3, Ne.symm h3]
        · simp [h1, h2]
    simp only [Way.parameters, h1, Matrix.diagonal_transpose, Matrix.diagonal_mul_diagonal]
    congr 1
    funext j
    split_ifs <;> simp

/-- **Theorem 24** of degradation_joint.rst. (The threshold is never ruled out.) On any data of a
joint model with one failure mode, a Weibull law, a proportional hazard and a link on the value of a
path `a + b t`, there are parameters on which the link's coefficient `z` goes to infinity, all others
but the shape and the hazard's level held (`thresholdWay_held`), and `L` stays above a number above
0. There `a` and `b` are independent, so it holds whether they may be correlated or not. -/
theorem joint_threshold_never_out {I : Type*} [Fintype I] (h : ia ≠ ib)
    (d : I → JointItem ι κ μ ρ Λ ζ ο) (hd : ∀ i, (d i).Sound) (hst : ∀ i, JointItem.Steady (d i))
    (hp : ∀ i, Straight (d i) ia ib r₀ l₀) (hb : ∀ i, Plain (d i).life) :
    ∃ c : ℝ, 0 < c ∧ ∀ᶠ z : ℝ in atTop,
      ((thresholdWay z).parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Valid ∧
        ENNReal.ofReal c ≤ jointLikelihood .hazard d ((thresholdWay z).parameters ia ib r₀ l₀) := by
  choose c hc hle using fun i => never_item h (hp i) (hst i) (hd i) (hb i)
  refine ⟨∏ i, c i, Finset.prod_pos fun i _ => hc i, ?_⟩
  filter_upwards [eventually_all.2 hle, eventually_ge_atTop 0] with z hz hz0
  have hv : ((thresholdWay z).parameters ia ib r₀ l₀ : JointParameters ι κ μ ρ Λ ζ ο).Valid :=
    Way.valid (thresholdWay_fine hz0)
  refine ⟨hv, le_trans ?_ (prod_jointSeen_le _ hd hv)⟩
  rw [ENNReal.ofReal_prod_of_nonneg fun i _ => (hc i).le]
  exact Finset.prod_le_prod fun i _ => hz i

#print axioms joint_threshold_never_out
#print axioms thresholdWay_held

end Surpyval.DegradationJointNeverOut
