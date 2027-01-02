import SurpyvalProofs.MeasureMoments
import SurpyvalProofs.MeasureWindowMeans

/-!
# Two Weibulls: how the chances of one run against those of the other

For Theorem 37 of `docs/proofs/other_measures.rst` (section "Units seen through windows", `how="MOM"`). Here a Weibull has the cumulative hazard `c x ^ β`, with `c > 0` and
`β > 0`. `fail c β` is the chance to have failed by an age, 1 at infinity, and `rate c β` the density.

* `turns_rate`: with the same shape and a higher `c`, the slopes of the second law's chances against the first's fall throughout.
* `turns_shape`: with a higher shape, and any two values of `c`, they rise up to some age above 0 and fall after it. Nothing here is a slope in `c` or `β`: two laws are compared as
  they are.
* `fits`: in any window `(a, b]`, `0 ≤ a < b ≤ ∞`, the integrals of the powers of the age exist, so that the formula for the means of `MeasureWindowMeans.lean` holds.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.MeasureWindowWeibull

open MeasureWindowCrossing (Turns)
open MeasureWindowMeans

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-! ## The Weibull by its rate -/

/-- The chance to have failed by an age under the hazard `c x ^ β`, and 1 at infinity. -/
noncomputable def fail (c β : ℝ) : WithTop ℝ → ℝ
  | ⊤ => 1
  | (b : ℝ) => 1 - exp (-(c * b ^ β))

/-- Its density. -/
noncomputable def rate (c β x : ℝ) : ℝ := c * β * x ^ (β - 1) * exp (-(c * x ^ β))

variable {c β : ℝ}

lemma fail_top : fail c β ⊤ = 1 := rfl
lemma fail_coe (b : ℝ) : fail c β b = 1 - exp (-(c * b ^ β)) := rfl
lemma fail_pt {x : ℝ} (h : 0 ≤ x) : fail c β (pt x) = 1 - exp (-(c * x ^ β)) := by rw [pt_coe h, fail_coe]

lemma rate_pos (hc : 0 < c) (hβ : 0 < β) {x : ℝ} (hx : 0 < x) : 0 < rate c β x := by
  have := rpow_pos_of_pos hx (β - 1)
  unfold rate; positivity

lemma fail_cont (hβ : 0 < β) : Continuous fun x : ℝ => fail c β x := by
  simp only [fail_coe]
  exact continuous_const.sub (continuous_exp.comp (continuous_const.mul (continuous_id.rpow_const fun _ => Or.inr hβ.le)).neg)

lemma fail_deriv {x : ℝ} (hx : 0 < x) : HasDerivAt (fun x : ℝ => fail c β x) (rate c β x) x := by
  have := ((((hasDerivAt_rpow_const (p := β) (Or.inl hx.ne')).const_mul c).neg).exp).const_sub 1
  refine this.congr_deriv ?_
  simp only [Pi.neg_apply, rate]; ring

lemma fail_lt (hc : 0 < c) (hβ : 0 < β) {u : ℝ} {v : WithTop ℝ} (hu : 0 ≤ u) (huv : (u : WithTop ℝ) < v) : fail c β u < fail c β v := by
  induction v using WithTop.recTopCoe with
  | top => rw [fail_top, fail_coe]; linarith [exp_pos (-(c * u ^ β))]
  | coe v =>
    have := rpow_lt_rpow hu (WithTop.coe_lt_coe.mp huv) hβ
    rw [fail_coe, fail_coe]
    linarith [exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left this hc))]

lemma point_cases (t : Point) : (t : WithTop ℝ) = ⊤ ∨ ∃ x : ℝ, 0 ≤ x ∧ t = pt x := by
  obtain ⟨t, ht⟩ := t
  induction t using WithTop.recTopCoe with
  | top => exact Or.inl rfl
  | coe x =>
    have hx : 0 ≤ x := WithTop.coe_le_coe.mp ht
    exact Or.inr ⟨x, hx, Subtype.ext (pt_coe hx).symm⟩

lemma point_of_lt {t s : Point} (h : t < s) : ∃ x : ℝ, 0 ≤ x ∧ t = pt x := by
  rcases point_cases t with k | k
  · exact absurd (Subtype.coe_lt_coe.mpr h) (by rw [k]; exact not_top_lt)
  · exact k

lemma pt_lt_iff {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) : pt u < pt v ↔ u < v := by
  rw [← Subtype.coe_lt_coe, pt_coe hu, pt_coe hv, WithTop.coe_lt_coe]

lemma pt_le_iff {u v : ℝ} (hu : 0 ≤ u) (hv : 0 ≤ v) : pt u ≤ pt v ↔ u ≤ v := by
  rw [← not_lt, pt_lt_iff hv hu, not_lt]

lemma fail_mono (hc : 0 < c) (hβ : 0 < β) : StrictMono fun t : Point => fail c β t := fun t s h => by
  obtain ⟨x, hx, rfl⟩ := point_of_lt h
  have := Subtype.coe_lt_coe.mpr h
  rw [pt_coe hx] at this
  simp only [pt_coe hx]
  exact fail_lt hc hβ hx this

/-! ## Two Weibulls: the slopes of their chances -/

section Two

variable {c' β' ρ : ℝ} {r : ℝ → ℝ}

lemma grow (hc : 0 < c) (hβ : 0 < β) (hβ' : 0 < β') (hr : ∀ x, 0 < x → rate c' β' x = r x * rate c β x) {u v : ℝ} (hu : 0 ≤ u) (huv : u < v)
    (h : ∀ x ∈ Ioo u v, ρ < r x) : ρ * (fail c β v - fail c β u) < fail c' β' v - fail c' β' u := by
  have m : StrictMonoOn (fun x : ℝ => fail c' β' x - ρ * fail c β x) (Icc u v) := by
    refine strictMonoOn_of_deriv_pos (convex_Icc u v) ((fail_cont hβ').sub (continuous_const.mul (fail_cont hβ))).continuousOn fun x hx => ?_
    rw [interior_Icc] at hx
    have x0 := hu.trans_lt hx.1
    have e : HasDerivAt (fun x : ℝ => fail c' β' x - ρ * fail c β x) (rate c' β' x - ρ * rate c β x) x := (fail_deriv x0).sub ((fail_deriv x0).const_mul ρ)
    rw [e.deriv, hr x x0, ← sub_mul]
    exact mul_pos (sub_pos.mpr (h x hx)) (rate_pos hc hβ x0)
  have := m (left_mem_Icc.mpr huv.le) (right_mem_Icc.mpr huv.le) huv
  simp only at this; linarith

lemma fall (hc : 0 < c) (hβ : 0 < β) (hβ' : 0 < β') (hr : ∀ x, 0 < x → rate c' β' x = r x * rate c β x) {u v : ℝ} (hu : 0 ≤ u) (huv : u < v)
    (h : ∀ x ∈ Ioo u v, r x < ρ) : fail c' β' v - fail c' β' u < ρ * (fail c β v - fail c β u) := by
  have m : StrictAntiOn (fun x : ℝ => fail c' β' x - ρ * fail c β x) (Icc u v) := by
    refine strictAntiOn_of_deriv_neg (convex_Icc u v) ((fail_cont hβ').sub (continuous_const.mul (fail_cont hβ))).continuousOn fun x hx => ?_
    rw [interior_Icc] at hx
    have x0 := hu.trans_lt hx.1
    have e : HasDerivAt (fun x : ℝ => fail c' β' x - ρ * fail c β x) (rate c' β' x - ρ * rate c β x) x := (fail_deriv x0).sub ((fail_deriv x0).const_mul ρ)
    rw [e.deriv, hr x x0, ← sub_mul]
    exact mul_neg_of_neg_of_pos (sub_neg.mpr (h x hx)) (rate_pos hc hβ x0)
  have := m (left_mem_Icc.mpr huv.le) (right_mem_Icc.mpr huv.le) huv
  simp only at this; linarith

/-- By the end of time every unit fails. -/
lemma fail_lim (hc : 0 < c) (hβ : 0 < β) : Tendsto (fun x : ℝ => fail c β x) atTop (𝓝 1) := by
  simp only [fail_coe]
  have := tendsto_exp_neg_atTop_nhds_zero.comp ((tendsto_rpow_atTop hβ).const_mul_atTop hc)
  simpa using this.const_sub 1

lemma fall_top (hc : 0 < c) (hc' : 0 < c') (hβ : 0 < β) (hβ' : 0 < β') (hr : ∀ x, 0 < x → rate c' β' x = r x * rate c β x) {v : ℝ} (hv : 0 ≤ v)
    (h : ∀ x, v < x → r x < ρ) : 1 - fail c' β' v < ρ * (1 - fail c β v) := by
  have k1 := fall hc hβ hβ' hr hv (lt_add_one v) fun x hx => h x hx.1
  have lim : Tendsto (fun x : ℝ => ρ * (fail c β x - fail c β v) - (fail c' β' x - fail c' β' v)) atTop (𝓝 (ρ * (1 - fail c β v) - (1 - fail c' β' v))) :=
    (((fail_lim hc hβ).sub_const _).const_mul ρ).sub ((fail_lim hc' hβ').sub_const _)
  have k2 := ge_of_tendsto lim (b := ρ * (fail c β ((v + 1 : ℝ) : WithTop ℝ) - fail c β v) - (fail c' β' ((v + 1 : ℝ) : WithTop ℝ) - fail c' β' v)) (by
    filter_upwards [eventually_gt_atTop (v + 1)] with x hx
    have := fall hc hβ hβ' hr (by linarith) hx fun y hy => h y (by linarith [hy.1])
    linarith)
  linarith

/-- If the ratio of the densities rises up to the age `M` and falls after it, so do the slopes. -/
theorem turns_of (hc : 0 < c) (hc' : 0 < c') (hβ : 0 < β) (hβ' : 0 < β') (hr : ∀ x, 0 < x → rate c' β' x = r x * rate c β x) {M : ℝ} (hM : 0 ≤ M)
    (h1 : ∀ x y, 0 < x → x < y → y ≤ M → r x < r y) (h2 : ∀ x y, 0 < x → M ≤ x → x < y → r y < r x) :
    Turns (fun t : Point => fail c β t) (fun t : Point => fail c' β' t) (pt M) := by
  have mono := fail_mono hc hβ
  refine ⟨mono, fun u v w hm huv hvw => ?_, fun u v w hm huv hvw => ?_⟩
  · obtain ⟨u, hu, rfl⟩ := point_of_lt huv
    obtain ⟨v, hv, rfl⟩ := point_of_lt hvw
    have p1 := sub_pos.mpr (mono huv)
    have p2 := sub_pos.mpr (mono hvw)
    have hm := (pt_le_iff hM hu).mp hm
    have huv := (pt_lt_iff hu hv).mp huv
    have v0 := hu.trans_lt huv
    have g := grow (ρ := r v) hc hβ hβ' hr hu huv fun x hx => h2 x v (hu.trans_lt hx.1) (hm.trans hx.1.le) hx.2
    have f : fail c' β' w - fail c' β' v < r v * (fail c β w - fail c β v) := by
      rcases point_cases w with k | ⟨w, hw, rfl⟩
      · rw [k, fail_top, fail_top]; exact fall_top hc hc' hβ hβ' hr hv fun x hx => h2 v x v0 (hm.trans huv.le) hx
      · rw [pt_coe hw]
        exact fall hc hβ hβ' hr hv ((pt_lt_iff hv hw).mp hvw) fun x hx => h2 v x v0 (hm.trans huv.le) hx.1
    unfold MeasureWindowCrossing.slope
    simp only [pt_coe hu, pt_coe hv] at p1 p2 ⊢
    exact ((div_lt_iff₀ p2).mpr f).trans ((lt_div_iff₀ p1).mpr g)
  · obtain ⟨u, hu, rfl⟩ := point_of_lt huv
    obtain ⟨v, hv, rfl⟩ := point_of_lt hvw
    have p1 := sub_pos.mpr (mono huv)
    have p2 := sub_pos.mpr (mono hvw)
    rcases point_cases w with k | ⟨w, hw, rfl⟩
    · have := Subtype.coe_le_coe.mpr hm
      rw [k, pt_coe hM] at this
      exact absurd (top_le_iff.mp this) (WithTop.coe_ne_top)
    have hm := (pt_le_iff hw hM).mp hm
    have huv := (pt_lt_iff hu hv).mp huv
    have hvw := (pt_lt_iff hv hw).mp hvw
    have v0 := hu.trans_lt huv
    have f := fall (ρ := r v) hc hβ hβ' hr hu huv fun x hx => h1 x v (hu.trans_lt hx.1) hx.2 (hvw.le.trans hm)
    have g := grow (ρ := r v) hc hβ hβ' hr hv hvw fun x hx => h1 v x v0 hx.1 (hx.2.le.trans hm)
    unfold MeasureWindowCrossing.slope
    simp only [pt_coe hu, pt_coe hv, pt_coe hw] at p1 p2 ⊢
    exact ((div_lt_iff₀ p1).mpr f).trans ((lt_div_iff₀ p2).mpr g)

/-- The same shape and a higher rate: the slopes fall throughout. -/
theorem turns_rate (hc : 0 < c) (hcc : c < c') (hβ : 0 < β) : Turns (fun t : Point => fail c β t) (fun t : Point => fail c' β t) (pt 0) := by
  have hc' := hc.trans hcc
  refine turns_of (r := fun x => c' / c * exp (-((c' - c) * x ^ β))) hc hc' hβ hβ (fun x hx => ?_) le_rfl (fun x y h1 h2 h3 => by linarith) fun x y hx _ hxy => ?_
  · unfold rate
    have : exp (-(c' * x ^ β)) = exp (-((c' - c) * x ^ β)) * exp (-(c * x ^ β)) := by rw [← exp_add]; congr 1; ring
    rw [this]; field_simp
  · refine mul_lt_mul_of_pos_left (exp_lt_exp.mpr (neg_lt_neg (mul_lt_mul_of_pos_left (rpow_lt_rpow hx.le hxy hβ) (sub_pos.mpr hcc)))) (div_pos hc' hc)

/-- A higher shape: the slopes rise up to some age and fall after it. -/
theorem turns_shape (hc : 0 < c) (hc' : 0 < c') (hβ : 0 < β) (hββ : β < β') : ∃ M, 0 < M ∧ Turns (fun t : Point => fail c β t) (fun t : Point => fail c' β' t) (pt M) := by
  have hβ' := hβ.trans hββ
  have hd := sub_pos.mpr hββ
  set D : ℝ → ℝ := fun x => c' * β' * x ^ (β' - β) - (β' - β) * x ^ (-β) with hD
  have Dmono : ∀ x y, 0 < x → x < y → D x < D y := fun x y hx hxy => by
    have k1 := mul_lt_mul_of_pos_left (rpow_lt_rpow hx.le hxy hd) (mul_pos hc' hβ')
    have k2 := mul_lt_mul_of_pos_left (rpow_lt_rpow_of_neg hx hxy (neg_lt_zero.mpr hβ)) hd
    simp only [hD]; linarith
  have Dcont : ContinuousOn D (Ioi 0) := fun x hx => by
    have hx : x ≠ 0 := (show (0 : ℝ) < x from hx).ne'
    exact ((continuousAt_const.mul (continuousAt_rpow_const _ _ (Or.inl hx))).sub (continuousAt_const.mul (continuousAt_rpow_const _ _ (Or.inl hx)))).continuousWithinAt
  obtain ⟨M, hM, e⟩ : ∃ M, 0 < M ∧ D M = c * β := by
    obtain ⟨y, hy1, hy⟩ : ∃ y : ℝ, 1 ≤ y ∧ c * β ≤ D y := by
      have t := (tendsto_rpow_atTop hd).const_mul_atTop (mul_pos hc' hβ')
      obtain ⟨y, h1, h2⟩ := ((tendsto_atTop.mp t (c * β + (β' - β))).and (eventually_ge_atTop 1)).exists
      refine ⟨y, h2, ?_⟩
      have := rpow_le_one_of_one_le_of_nonpos h2 (neg_nonpos.mpr hβ.le)
      simp only [hD]; nlinarith
    obtain ⟨x, hx0, hx1, hx⟩ : ∃ x : ℝ, 0 < x ∧ x ≤ 1 ∧ D x ≤ c * β := by
      have t : Tendsto (fun x : ℝ => c' * β' * x ^ (β' - β)) (𝓝[>] 0) (𝓝 0) := by
        have : ContinuousAt (fun x : ℝ => c' * β' * x ^ (β' - β)) 0 := continuousAt_const.mul (continuousAt_rpow_const _ _ (Or.inr hd.le))
        have := this.tendsto.mono_left (nhdsWithin_le_nhds (s := Ioi 0))
        rwa [zero_rpow hd.ne', mul_zero] at this
      obtain ⟨x, h1, h2, h3⟩ := ((t.eventually (gt_mem_nhds hd)).and (Ioc_mem_nhdsGT zero_lt_one)).exists
      refine ⟨x, h2, h3, ?_⟩
      have := one_le_rpow_of_pos_of_le_one_of_nonpos h2 h3 (neg_nonpos.mpr hβ.le)
      have := mul_pos hc hβ
      simp only [hD]; nlinarith
    obtain ⟨M, hM, e⟩ := intermediate_value_Icc (hx1.trans hy1) (Dcont.mono fun z hz => hx0.trans_le hz.1) ⟨hx, hy⟩
    exact ⟨M, hx0.trans_le hM.1, e⟩
  set g : ℝ → ℝ := fun x => (β' - β) * log x + c * x ^ β - c' * x ^ β' with hg
  have gder : ∀ x, 0 < x → HasDerivAt g (x ^ (β - 1) * (c * β - D x)) x := fun x hx => by
    have := (((hasDerivAt_log hx.ne').const_mul (β' - β)).add ((hasDerivAt_rpow_const (p := β) (Or.inl hx.ne')).const_mul c)).sub
      ((hasDerivAt_rpow_const (p := β') (Or.inl hx.ne')).const_mul c')
    refine this.congr_deriv ?_
    have e1 : x ^ (β - 1) * x ^ (β' - β) = x ^ (β' - 1) := by rw [← rpow_add hx]; congr 1; ring
    have e2 : x ^ (β - 1) * x ^ (-β) = x⁻¹ := by rw [← rpow_add hx, ← rpow_neg_one]; congr 1; ring
    simp only [hD]
    linear_combination (-(β' - β)) * e2 + c' * β' * e1
  have gcont : ContinuousOn g (Ioi 0) := fun x hx => (gder x hx).continuousAt.continuousWithinAt
  have up : StrictMonoOn g (Ioc 0 M) := by
    refine strictMonoOn_of_deriv_pos (convex_Ioc 0 M) (gcont.mono fun x hx => hx.1) fun x hx => ?_
    rw [interior_Ioc] at hx
    rw [(gder x hx.1).deriv, ← e]
    exact mul_pos (rpow_pos_of_pos hx.1 _) (sub_pos.mpr (Dmono x M hx.1 hx.2))
  have down : StrictAntiOn g (Ici M) := by
    refine strictAntiOn_of_deriv_neg (convex_Ici M) (gcont.mono fun x hx => hM.trans_le hx) fun x hx => ?_
    rw [interior_Ici] at hx
    rw [(gder x (hM.trans hx)).deriv, ← e]
    exact mul_neg_of_pos_of_neg (rpow_pos_of_pos (hM.trans hx) _) (sub_neg.mpr (Dmono M x hM hx))
  have hK : 0 < c' * β' / (c * β) := by positivity
  refine ⟨M, hM, turns_of (r := fun x => c' * β' / (c * β) * exp (g x)) hc hc' hβ hβ' (fun x hx => ?_) hM.le (fun x y h1 h2 h3 => ?_) fun x y h1 h2 h3 => ?_⟩
  · have e1 : exp (g x) * exp (-(c * x ^ β)) = x ^ (β' - β) * exp (-(c' * x ^ β')) := by
      have : x ^ (β' - β) = exp ((β' - β) * log x) := by rw [rpow_def_of_pos hx, mul_comm]
      rw [this, ← exp_add, ← exp_add]; congr 1; simp only [hg]; ring
    have e2 : x ^ (β' - β) * x ^ (β - 1) = x ^ (β' - 1) := by rw [← rpow_add hx]; congr 1; ring
    unfold rate
    rw [show c' * β' / (c * β) * exp (g x) * (c * β * x ^ (β - 1) * exp (-(c * x ^ β))) = c' * β' * x ^ (β - 1) * (exp (g x) * exp (-(c * x ^ β))) by
      field_simp, e1, ← e2]
    ring
  · exact mul_lt_mul_of_pos_left (exp_lt_exp.mpr (up ⟨h1, h2.le.trans h3⟩ ⟨h1.trans h2, h3⟩ h2)) hK
  · exact mul_lt_mul_of_pos_left (exp_lt_exp.mpr (down h2 (h2.trans h3.le) h3)) hK

end Two

/-! ## The integrals exist -/

lemma power_integrable (hc : 0 < c) (hβ : 0 < β) {q : ℝ} (hq : -1 < q) : IntegrableOn (fun x : ℝ => x ^ q * exp (-(c * x ^ β))) (Ioi 0) := by
  by_contra hn
  have h0 : ∫ x in Ioi 0, x ^ q * exp (-c * x ^ β) = 0 := by
    simp only [neg_mul]; exact integral_undef hn
  rw [integral_rpow_mul_exp_neg_mul_rpow hβ hq hc] at h0
  have h1 : 0 < (q + 1) / β := div_pos (by linarith) hβ
  have : 0 < c ^ (-(q + 1) / β) * (1 / β) * Gamma ((q + 1) / β) := mul_pos (mul_pos (rpow_pos_of_pos hc _) (by positivity)) (Gamma_pos_of_pos h1)
  exact this.ne' h0

/-- Everything the formula for the means asks for holds for a Weibull in a window. -/
theorem fits (hc : 0 < c) (hβ : 0 < β) {a : ℝ} {b : WithTop ℝ} (h0 : 0 ≤ a) (hl : (a : WithTop ℝ) < b) (k : ℕ) : Fits (fail c β) (rate c β) k a b where
  start := h0
  lt := hl
  cont := (fail_cont hβ).continuousOn
  deriv := fun x hx _ => fail_deriv (h0.trans_lt hx)
  dens := by
    have i := (power_integrable hc hβ (q := k + (β - 1)) (by have := Nat.cast_nonneg (α := ℝ) k; linarith)).const_mul (c * β)
    refine IntegrableOn.congr_fun (IntegrableOn.mono_set i fun x hx => h0.trans_lt hx.1) (fun x hx => ?_) (window_meas a b)
    have hx : 0 < x := h0.trans_lt hx.1
    simp only [rate]
    rw [rpow_add hx, rpow_natCast]; ring
  rest := by
    induction b using WithTop.recTopCoe with
    | top =>
      rcases Nat.eq_zero_or_pos k with rfl | hk
      · simp
      have i := (power_integrable hc hβ (q := ((k - 1 : ℕ) : ℝ)) (by have := Nat.cast_nonneg (α := ℝ) (k - 1); linarith)).const_mul (k : ℝ)
      refine IntegrableOn.congr_fun (IntegrableOn.mono_set i fun x hx => h0.trans_lt hx.1) (fun x hx => ?_) (window_meas a ⊤)
      simp only [fail_top, fail_coe, rpow_natCast]; ring
    | coe b =>
      rw [window_coe]
      exact ((((continuous_const.mul (continuous_pow (k - 1))).mul (continuous_const.sub (fail_cont hβ))).continuousOn).integrableOn_Icc).mono_set Ioc_subset_Icc_self
  far := fun _ => by
    have t := (tendsto_rpow_mul_exp_neg_mul_atTop_nhds_zero (k / β) c hc).comp (tendsto_rpow_atTop hβ)
    refine t.congr' ?_
    filter_upwards [eventually_gt_atTop 0] with x hx
    simp only [Function.comp, fail_top, fail_coe]
    rw [← rpow_mul hx.le, show β * (k / β) = k by field_simp, rpow_natCast]
    ring_nf

end Surpyval.MeasureWindowWeibull

#print axioms Surpyval.MeasureWindowWeibull.turns_rate
#print axioms Surpyval.MeasureWindowWeibull.turns_shape
#print axioms Surpyval.MeasureWindowWeibull.fits
