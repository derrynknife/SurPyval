import SurpyvalProofs.MeasureOffsetMomentsTurns

/-!
# The slopes of the logs of the densities of two Weibulls with offsets

Theorem 2 of `docs/proofs/moments_offset_windows.rst`. The density of a Weibull with the offset `γ` at an age `x > γ` is `c β (x - γ) ^ (β - 1) exp (-c (x - γ) ^ β)` (`rateAt`), and the slope of
its log is `r x = (β - 1) / (x - γ) - c β (x - γ) ^ (β - 1)` (`logSlope`, by `logSlope_is_slope`). `N` is the slope of one less that of another, whose offset is no earlier, at the ages after
both offsets.

* `N_zero_iff` and `N_on_a_stretch` (part 1): it is 0 throughout exactly if the shapes and the `c` are the same, and the offsets too or the shape is 1. Else it is not 0 on any stretch.
* `N_four_turns` (part 2): it never takes turns at four points.
* `N_three_turns` (part 3): if the offsets are not the same and it takes turns at three points, then either the shapes are above 1 and that of the earlier law is the higher, and it is below 0 at
  the first point; or they are below 1 and that of the earlier is the lower, and it is above 0 there.
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetMomentsSlopes

open MeasureOffsetMomentsTurns

set_option linter.unusedSectionVars false
set_option autoImplicit false

/-- The density of the Weibull with the offset `γ`, the shape `β` and the hazard `c (x - γ) ^ β`, at an age after the offset. -/
noncomputable def rateAt (γ c β x : ℝ) : ℝ := c * β * (x - γ) ^ (β - 1) * exp (-(c * (x - γ) ^ β))

/-- The slope of its log. -/
noncomputable def logSlope (γ c β x : ℝ) : ℝ := (β - 1) / (x - γ) - c * β * (x - γ) ^ (β - 1)

/-- `N`: the slope of the log of the first density less that of the second. -/
noncomputable def N (γ₁ c₁ β₁ γ₂ c₂ β₂ x : ℝ) : ℝ := logSlope γ₁ c₁ β₁ x - logSlope γ₂ c₂ β₂ x

lemma rateAt_above {γ c β x : ℝ} (hc : 0 < c) (hβ : 0 < β) (hx : γ < x) : 0 < rateAt γ c β x := by
  have := rpow_pos_of_pos (sub_pos.mpr hx) (β - 1)
  unfold rateAt; positivity

/-- `r` is the slope of the log of the density. -/
theorem logSlope_is_slope {γ c β x : ℝ} (hc : 0 < c) (hβ : 0 < β) (hx : γ < x) : HasDerivAt (fun x => log (rateAt γ c β x)) (logSlope γ c β x) x := by
  have near : ∀ᶠ y in 𝓝 x, γ < y := lt_mem_nhds hx
  have h0 := sub_pos.mpr hx
  have a : HasDerivAt (fun x => x - γ) 1 x := (hasDerivAt_id x).sub_const γ
  have d := (((a.log h0.ne').const_mul (β - 1)).const_add (log (c * β))).sub ((a.rpow_const (p := β) (Or.inl h0.ne')).const_mul c)
  refine (d.congr_deriv ?_).congr_of_eventuallyEq ?_
  · unfold logSlope; ring
  · filter_upwards [near] with y hy
    have hy := sub_pos.mpr hy
    have := rpow_pos_of_pos hy (β - 1)
    rw [rateAt, log_mul (by positivity) (exp_pos _).ne', log_mul (by positivity) this.ne', log_exp, log_rpow hy]
    simp only [Pi.sub_apply]; ring

/-! ## The sign of the slope of `N`, made even -/

/-- `Q`: with `t` from 0 to 1 and `e > 0` it has the sign of the slope of `N (x - γ₁) ^ (1 - β₁)`. -/
def Q (p₁ p₂ t e : ℝ) : ℝ := p₂ + p₁ * p₂ * t - p₁ * (p₁ + 1) * t ^ 2 + e * (p₂ - p₁ * t)

section Signs

variable {p₁ p₂ t t' e e' : ℝ}

lemma Q_eq : Q p₁ p₂ t e = (p₂ - p₁ * t) * (1 + p₁ * t + e) + p₁ * t * (1 - t) := by unfold Q; ring

/-- Both shapes above 1: once `Q` is not above 0 it is below from there on, and that takes `p₁ > p₂`. -/
lemma Q_above (h1 : 0 < p₁) (h2 : 0 < p₂) (ht : 0 < t) (htt : t < t') (ht' : t' < 1) (he : 0 < e) (hee : e < e') (h : Q p₁ p₂ t e ≤ 0) : Q p₁ p₂ t' e' < 0 ∧ p₂ < p₁ := by
  have k : p₂ - p₁ * t < 0 := by
    by_contra q
    have q := not_lt.mp q
    rw [Q_eq] at h
    have a : 0 ≤ (p₂ - p₁ * t) * (1 + p₁ * t + e) := mul_nonneg q (by positivity)
    have b : 0 < p₁ * t * (1 - t) := mul_pos (by positivity) (by linarith)
    linarith
  have k' : p₂ - p₁ * t' < 0 := by nlinarith
  have t0 := ht.trans htt
  refine ⟨?_, by nlinarith⟩
  have a : e' * (p₂ - p₁ * t') * t < e * (p₂ - p₁ * t') * t := by
    have := mul_pos (sub_pos.mpr hee) (mul_pos (neg_pos.mpr k') ht); nlinarith
  have c : Q p₁ p₂ t' e' * t < 0 := by
    have b1 : Q p₁ p₂ t' e' * t - Q p₁ p₂ t e * t' = p₂ * (t - t') - p₁ * (p₁ + 1) * t * t' * (t' - t) + (e' * (p₂ - p₁ * t') * t - e * (p₂ - p₁ * t) * t') := by
      unfold Q; ring
    have b2 : e * (p₂ - p₁ * t') * t - e * (p₂ - p₁ * t) * t' = e * p₂ * (t - t') := by ring
    have b3 : 0 < e * p₂ * (t' - t) := mul_pos (by positivity) (by linarith)
    have b4 : 0 < p₂ * (t' - t) := mul_pos h2 (by linarith)
    have b5 : 0 < p₁ * (p₁ + 1) * t * t' * (t' - t) := mul_pos (by positivity) (by linarith)
    have b6 : Q p₁ p₂ t e * t' ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h t0.le
    linarith
  by_contra q
  have := mul_nonneg (not_lt.mp q) ht.le
  linarith

/-- Both shapes below 1: once `Q` is not below 0 it is above from there on, and that takes `p₁ < p₂`. -/
lemma Q_below (h0 : -1 < p₁) (h1 : p₁ < 0) (h2 : p₂ < 0) (ht : 0 < t) (htt : t < t') (ht' : t' < 1) (he : 0 < e) (hee : e < e') (h : 0 ≤ Q p₁ p₂ t e) :
    0 < Q p₁ p₂ t' e' ∧ p₁ < p₂ := by
  have k : 0 < p₂ - p₁ * t := by
    by_contra q
    have q := not_lt.mp q
    rw [Q_eq] at h
    have a : (p₂ - p₁ * t) * (1 + p₁ * t + e) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg q (by nlinarith)
    have b : p₁ * t * (1 - t) < 0 := mul_neg_of_neg_of_pos (mul_neg_of_neg_of_pos h1 ht) (by linarith)
    linarith
  have k' : 0 < p₂ - p₁ * t' := by nlinarith
  have t0 := ht.trans htt
  refine ⟨?_, by nlinarith⟩
  have a : e * (p₂ - p₁ * t') * t < e' * (p₂ - p₁ * t') * t := by
    have := mul_pos (sub_pos.mpr hee) (mul_pos k' ht); nlinarith
  have c : 0 < Q p₁ p₂ t' e' * t := by
    have b1 : Q p₁ p₂ t' e' * t - Q p₁ p₂ t e * t' = p₂ * (t - t') - p₁ * (p₁ + 1) * t * t' * (t' - t) + (e' * (p₂ - p₁ * t') * t - e * (p₂ - p₁ * t) * t') := by
      unfold Q; ring
    have b2 : e * (p₂ - p₁ * t') * t - e * (p₂ - p₁ * t) * t' = e * p₂ * (t - t') := by ring
    have b3 : 0 < e * -p₂ * (t' - t) := mul_pos (mul_pos he (by linarith)) (by linarith)
    have b4 : 0 < -p₂ * (t' - t) := mul_pos (by linarith) (by linarith)
    have b5 : 0 < -p₁ * (p₁ + 1) * t * t' * (t' - t) := mul_pos (mul_pos (mul_pos (mul_pos (by linarith) (by linarith)) ht) t0) (by linarith)
    have b6 : 0 ≤ Q p₁ p₂ t e * t' := mul_nonneg h t0.le
    linarith
  exact pos_of_mul_pos_left c ht.le

/-- One shape not above 1 and the other not below: one sign. -/
lemma Q_down (h1 : 0 ≤ p₁) (h2 : p₂ ≤ 0) (h : p₁ ≠ 0 ∨ p₂ ≠ 0) (ht : 0 < t) (_ : t < 1) (he : 0 < e) : Q p₁ p₂ t e < 0 := by
  have e0 : Q p₁ p₂ t e = p₂ * (1 + p₁ * t + e) - p₁ * (p₁ + 1) * t ^ 2 - e * (p₁ * t) := by unfold Q; ring
  rw [e0]
  have a : p₂ * (1 + p₁ * t + e) ≤ 0 := mul_nonpos_of_nonpos_of_nonneg h2 (by positivity)
  have b : 0 ≤ p₁ * (p₁ + 1) * t ^ 2 := by positivity
  have c : 0 ≤ e * (p₁ * t) := by positivity
  rcases h1.eq_or_lt with q | q
  · have h2 : p₂ < 0 := lt_of_le_of_ne h2 (h.resolve_left (by rw [← q]; simp))
    have : p₂ * (1 + p₁ * t + e) < 0 := mul_neg_of_neg_of_pos h2 (by positivity)
    linarith
  · have : 0 < e * (p₁ * t) := by positivity
    linarith

lemma Q_up (h0 : -1 < p₁) (h1 : p₁ ≤ 0) (h2 : 0 ≤ p₂) (h : p₁ ≠ 0 ∨ p₂ ≠ 0) (ht : 0 < t) (ht' : t < 1) (he : 0 < e) : 0 < Q p₁ p₂ t e := by
  have e0 : Q p₁ p₂ t e = p₂ * (1 + p₁ * t + e) + -p₁ * (p₁ + 1) * t ^ 2 + e * (-p₁ * t) := by unfold Q; ring
  have g : 0 < 1 + p₁ * t := by nlinarith
  rw [e0]
  have a : 0 ≤ p₂ * (1 + p₁ * t + e) := mul_nonneg h2 (by linarith)
  have b : 0 ≤ -p₁ * (p₁ + 1) * t ^ 2 := mul_nonneg (mul_nonneg (by linarith) (by linarith)) (by positivity)
  have c : 0 ≤ e * (-p₁ * t) := mul_nonneg he.le (mul_nonneg (by linarith) ht.le)
  rcases h1.eq_or_lt with q | q
  · have h2 : 0 < p₂ := lt_of_le_of_ne h2 (Ne.symm (h.resolve_left (by rw [q]; simp)))
    have : 0 < p₂ * (1 + p₁ * t + e) := mul_pos h2 (by linarith)
    linarith
  · have : 0 < e * (-p₁ * t) := mul_pos he (mul_pos (by linarith) ht)
    linarith

end Signs

/-! ## Two offsets -/

section Two

variable {γ₁ c₁ β₁ γ₂ c₂ β₂ : ℝ}

/-- `N (x - γ₁) ^ (1 - β₁)`, which has the sign of `N`. -/
noncomputable def even (γ₁ c₁ β₁ γ₂ c₂ β₂ x : ℝ) : ℝ := N γ₁ c₁ β₁ γ₂ c₂ β₂ x * (x - γ₁) ^ (-(β₁ - 1))

/-- The share `t = (x - γ₂) / (x - γ₁)`. -/
noncomputable def share (γ₁ γ₂ x : ℝ) : ℝ := (x - γ₂) / (x - γ₁)

/-- `Q` at the age `x`. -/
noncomputable def QAt (γ₁ β₁ γ₂ c₂ β₂ x : ℝ) : ℝ := Q (β₁ - 1) (β₂ - 1) (share γ₁ γ₂ x) (c₂ * β₂ * (x - γ₂) ^ β₂)

lemma share_in (hγ : γ₁ < γ₂) {x : ℝ} (hx : γ₂ < x) : 0 < share γ₁ γ₂ x ∧ share γ₁ γ₂ x < 1 := by
  have a : 0 < x - γ₂ := by linarith
  have b : 0 < x - γ₁ := by linarith
  exact ⟨div_pos a b, (div_lt_one b).mpr (by linarith)⟩

lemma share_mounts (hγ : γ₁ < γ₂) {x y : ℝ} (hx : γ₂ < x) (hxy : x < y) : share γ₁ γ₂ x < share γ₁ γ₂ y := by
  have a : 0 < x - γ₁ := by linarith
  have b : 0 < y - γ₁ := by linarith
  rw [share, share, div_lt_div_iff₀ a b]
  have := mul_pos (sub_pos.mpr hxy) (sub_pos.mpr hγ)
  nlinarith

lemma even_eq {x : ℝ} (h1 : γ₁ < x) :
    even γ₁ c₁ β₁ γ₂ c₂ β₂ x = (x - γ₁) ^ (-(β₁ - 1)) * ((β₁ - 1) / (x - γ₁) - (β₂ - 1) / (x - γ₂) + c₂ * β₂ * (x - γ₂) ^ (β₂ - 1)) - c₁ * β₁ := by
  have u := sub_pos.mpr h1
  have e : (x - γ₁) ^ (β₁ - 1) * (x - γ₁) ^ (-(β₁ - 1)) = 1 := by rw [← rpow_add u]; simp
  unfold even N logSlope
  linear_combination (-(c₁ * β₁)) * e

/-- The slope of `even` has the sign of `Q`. -/
lemma even_slope (hγ : γ₁ < γ₂) {x : ℝ} (hx : γ₂ < x) :
    HasDerivAt (even γ₁ c₁ β₁ γ₂ c₂ β₂) ((x - γ₁) ^ (-(β₁ - 1)) / (x - γ₂) ^ 2 * QAt γ₁ β₁ γ₂ c₂ β₂ x) x := by
  have h1 := hγ.trans hx
  have u := sub_pos.mpr h1
  have y := sub_pos.mpr hx
  have a : HasDerivAt (fun x => x - γ₁) 1 x := (hasDerivAt_id x).sub_const γ₁
  have b : HasDerivAt (fun x => x - γ₂) 1 x := (hasDerivAt_id x).sub_const γ₂
  have d1 := a.rpow_const (p := -(β₁ - 1)) (Or.inl u.ne')
  have d2 := (((hasDerivAt_const x (β₁ - 1)).div a u.ne').sub ((hasDerivAt_const x (β₂ - 1)).div b y.ne')).add
    ((b.rpow_const (p := β₂ - 1) (Or.inl y.ne')).const_mul (c₂ * β₂))
  have d := (d1.mul d2).sub_const (c₁ * β₁)
  refine (d.congr_deriv ?_).congr_of_eventuallyEq ?_
  · have e1 : (x - γ₁) ^ (-(β₁ - 1) - 1) = (x - γ₁) ^ (-(β₁ - 1)) / (x - γ₁) := by rw [rpow_sub_one u.ne']
    have e2 : (x - γ₂) ^ (β₂ - 1 - 1) = (x - γ₂) ^ (β₂ - 1) / (x - γ₂) := by rw [rpow_sub_one y.ne']
    have e3 : (x - γ₂) ^ β₂ = (x - γ₂) ^ (β₂ - 1) * (x - γ₂) := by rw [rpow_sub_one y.ne']; field_simp
    simp only [Pi.add_apply, Pi.sub_apply, Pi.div_apply]
    rw [e1, e2, QAt, Q, share, e3]
    field_simp
    ring
  · filter_upwards [lt_mem_nhds h1] with z hz
    rw [even_eq hz]; rfl

lemma even_sign (hγ : γ₁ ≤ γ₂) {x : ℝ} (hx : γ₂ < x) (τ : ℝ) (h : 0 < τ * N γ₁ c₁ β₁ γ₂ c₂ β₂ x) : 0 < τ * even γ₁ c₁ β₁ γ₂ c₂ β₂ x := by
  have := rpow_pos_of_pos (sub_pos.mpr (hγ.trans_lt hx)) (-(β₁ - 1))
  rw [even, ← mul_assoc]; exact mul_pos h this

lemma QAt_cases (hγ : γ₁ < γ₂) (hc₂ : 0 < c₂) (hβ₁ : 0 < β₁) (hβ₂ : 0 < β₂) (h : β₁ ≠ 1 ∨ β₂ ≠ 1) :
    (∀ x, γ₂ < x → 0 < QAt γ₁ β₁ γ₂ c₂ β₂ x) ∨ (∀ x, γ₂ < x → QAt γ₁ β₁ γ₂ c₂ β₂ x < 0) ∨
      ((1 < β₂ ∧ β₂ < β₁) ∧ ∀ x y, γ₂ < x → x < y → QAt γ₁ β₁ γ₂ c₂ β₂ x ≤ 0 → QAt γ₁ β₁ γ₂ c₂ β₂ y < 0) ∨
      ((β₁ < β₂ ∧ β₂ < 1) ∧ ∀ x y, γ₂ < x → x < y → 0 ≤ QAt γ₁ β₁ γ₂ c₂ β₂ x → 0 < QAt γ₁ β₁ γ₂ c₂ β₂ y) := by
  have pe : ∀ x, γ₂ < x → 0 < c₂ * β₂ * (x - γ₂) ^ β₂ := fun x hx => by have := rpow_pos_of_pos (sub_pos.mpr hx) β₂; positivity
  have re : ∀ x y, γ₂ < x → x < y → c₂ * β₂ * (x - γ₂) ^ β₂ < c₂ * β₂ * (y - γ₂) ^ β₂ := fun x y hx hxy =>
    mul_lt_mul_of_pos_left (rpow_lt_rpow (sub_pos.mpr hx).le (by linarith) hβ₂) (by positivity)
  have h' : β₁ - 1 ≠ 0 ∨ β₂ - 1 ≠ 0 := h.imp sub_ne_zero.mpr sub_ne_zero.mpr
  rcases lt_or_ge 1 β₁ with a | a <;> rcases lt_or_ge 1 β₂ with b | b
  · rcases lt_or_ge β₂ β₁ with q | q
    · exact Or.inr (Or.inr (Or.inl ⟨⟨b, q⟩, fun x y hx hxy k => (Q_above (by linarith) (by linarith) (share_in hγ hx).1 (share_mounts hγ hx hxy)
        (share_in hγ (hx.trans hxy)).2 (pe x hx) (re x y hx hxy) k).1⟩))
    · refine Or.inl fun x hx => ?_
      by_contra k
      have := (Q_above (by linarith) (by linarith) (share_in hγ hx).1 (share_mounts hγ hx (lt_add_one x)) (share_in hγ (hx.trans (lt_add_one x))).2 (pe x hx)
        (re x (x + 1) hx (lt_add_one x)) (not_lt.mp k)).2
      linarith
  · exact Or.inr (Or.inl fun x hx => Q_down (by linarith) (by linarith) h' (share_in hγ hx).1 (share_in hγ hx).2 (pe x hx))
  · exact Or.inl fun x hx => Q_up (by linarith) (by linarith) (by linarith) h' (share_in hγ hx).1 (share_in hγ hx).2 (pe x hx)
  · rcases a.eq_or_lt with a | a
    · exact Or.inr (Or.inl fun x hx => Q_down (by linarith) (by linarith) h' (share_in hγ hx).1 (share_in hγ hx).2 (pe x hx))
    rcases b.eq_or_lt with b | b
    · exact Or.inl fun x hx => Q_up (by linarith) (by linarith) (by linarith) h' (share_in hγ hx).1 (share_in hγ hx).2 (pe x hx)
    rcases lt_or_ge β₁ β₂ with q | q
    · exact Or.inr (Or.inr (Or.inr ⟨⟨q, b⟩, fun x y hx hxy k => (Q_below (by linarith) (by linarith) (by linarith) (share_in hγ hx).1 (share_mounts hγ hx hxy)
        (share_in hγ (hx.trans hxy)).2 (pe x hx) (re x y hx hxy) k).1⟩))
    · refine Or.inr (Or.inl fun x hx => ?_)
      by_contra k
      have := (Q_below (by linarith) (by linarith) (by linarith) (share_in hγ hx).1 (share_mounts hγ hx (lt_add_one x)) (share_in hγ (hx.trans (lt_add_one x))).2 (pe x hx)
        (re x (x + 1) hx (lt_add_one x)) (not_lt.mp k)).2
      linarith

/-- Both shapes 1: `N` is a number. -/
lemma N_shapes_one (x : ℝ) : N γ₁ c₁ 1 γ₂ c₂ 1 x = c₂ - c₁ := by simp [N, logSlope]; ring

/-- The signs of `Q` where `N` takes turns. -/
lemma Q_turns (hγ : γ₁ < γ₂) {σ : ℝ} {k : ℕ} (h : TurnsFrom σ (k + 1) (N γ₁ c₁ β₁ γ₂ c₂ β₂) (Ioi γ₂)) : TurnsFrom (-σ) k (QAt γ₁ β₁ γ₂ c₂ β₂) (Ioi γ₂) := by
  have a := slope_turns ordConnected_Ioi (fun x hx => even_slope (c₁ := c₁) hγ hx) (h.congr_sign fun x hx τ k => even_sign hγ.le hx τ k)
  refine a.congr_sign fun x hx τ k => ?_
  have p : 0 < (x - γ₁) ^ (-(β₁ - 1)) / (x - γ₂) ^ 2 := div_pos (rpow_pos_of_pos (sub_pos.mpr (hγ.trans hx)) _) (pow_pos (sub_pos.mpr hx) 2)
  rw [← mul_assoc, mul_comm τ, mul_assoc] at k
  exact pos_of_mul_pos_right k p.le

/-- Two points of turns, by their signs. -/
lemma two_points {σ : ℝ} {k : ℕ} {f : ℝ → ℝ} {S : Set ℝ} (h : TurnsFrom σ (k + 2) f S) : ∃ x ∈ S, ∃ y ∈ S, x < y ∧ 0 < σ * f x ∧ 0 < -σ * f y := by
  obtain ⟨z, hz, h⟩ := h
  have a := h 0 (by omega)
  have b := h 1 (by omega)
  exact ⟨z 0, a.1, z 1, b.1, hz 0 1 (by omega) (by omega), by simpa using a.2, by simpa using b.2⟩

/-- **Theorem 2, part 3**. Let the second offset be the later. If `N` takes turns at three points and is below 0 at the first, then the shapes are above 1 and that of the first law is the higher; and
if it is above 0 at the first, they are below 1 and that of the first law is the lower. -/
theorem N_three_turns (hγ : γ₁ < γ₂) (hc₂ : 0 < c₂) (hβ₁ : 0 < β₁) (hβ₂ : 0 < β₂) :
    (TurnsFrom (-1) 3 (N γ₁ c₁ β₁ γ₂ c₂ β₂) (Ioi γ₂) → 1 < β₂ ∧ β₂ < β₁) ∧ (TurnsFrom 1 3 (N γ₁ c₁ β₁ γ₂ c₂ β₂) (Ioi γ₂) → β₁ < β₂ ∧ β₂ < 1) := by
  have both : ∀ σ : ℝ, TurnsFrom σ 3 (N γ₁ c₁ β₁ γ₂ c₂ β₂) (Ioi γ₂) → β₁ ≠ 1 ∨ β₂ ≠ 1 := fun σ h => by
    by_contra q
    push Not at q
    obtain ⟨x, -, y, -, -, h1, h2⟩ := two_points h
    rw [q.1, q.2, N_shapes_one] at h1 h2
    linarith
  constructor
  · intro h
    obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points (k := 0) (Q_turns hγ h)
    rcases QAt_cases hγ hc₂ hβ₁ hβ₂ (both _ h) with q | q | q | q
    · have := q y hy; linarith
    · have := q x hx; linarith
    · exact q.1
    · have := q.2 x y hx hxy (by linarith); linarith
  · intro h
    obtain ⟨x, hx, y, hy, hxy, h1, h2⟩ := two_points (k := 0) (Q_turns hγ h)
    rcases QAt_cases hγ hc₂ hβ₁ hβ₂ (both _ h) with q | q | q | q
    · have := q x hx; linarith
    · have := q y hy; linarith
    · have := q.2 x y hx hxy (by linarith); linarith
    · exact q.1

/-! ## One offset -/

/-- With one offset `(x - γ) N` is this, by `y = x - γ`. -/
noncomputable def flat (c₁ β₁ c₂ β₂ y : ℝ) : ℝ := β₁ - β₂ - c₁ * β₁ * y ^ β₁ + c₂ * β₂ * y ^ β₂

lemma flat_eq {γ x : ℝ} (hx : γ < x) : (x - γ) * N γ c₁ β₁ γ c₂ β₂ x = flat c₁ β₁ c₂ β₂ (x - γ) := by
  have y := sub_pos.mpr hx
  have e : ∀ β : ℝ, (x - γ) ^ β = (x - γ) ^ (β - 1) * (x - γ) := fun β => by rw [rpow_sub_one y.ne']; field_simp
  rw [flat, N, logSlope, logSlope, e β₁, e β₂]
  field_simp
  ring

/-- The sign of its slope. -/
noncomputable def flatSign (c₁ β₁ c₂ β₂ y : ℝ) : ℝ := c₂ * β₂ * β₂ * y ^ (β₂ - β₁) - c₁ * β₁ * β₁

lemma flat_slope {y : ℝ} (hy : 0 < y) : HasDerivAt (flat c₁ β₁ c₂ β₂) (y ^ (β₁ - 1) * flatSign c₁ β₁ c₂ β₂ y) y := by
  have d := (((hasDerivAt_rpow_const (p := β₁) (Or.inl hy.ne')).const_mul (c₁ * β₁)).const_sub (β₁ - β₂)).add
    ((hasDerivAt_rpow_const (p := β₂) (Or.inl hy.ne')).const_mul (c₂ * β₂))
  refine d.congr_deriv ?_
  have e : y ^ (β₂ - 1) = y ^ (β₁ - 1) * y ^ (β₂ - β₁) := by rw [← rpow_add hy]; congr 1; ring
  rw [e, flatSign]; ring

lemma flat_slope_at {γ x : ℝ} (hx : γ < x) :
    HasDerivAt (fun x => flat c₁ β₁ c₂ β₂ (x - γ)) ((x - γ) ^ (β₁ - 1) * flatSign c₁ β₁ c₂ β₂ (x - γ)) x := by
  have := (flat_slope (c₁ := c₁) (β₁ := β₁) (c₂ := c₂) (β₂ := β₂) (sub_pos.mpr hx)).comp x ((hasDerivAt_id x).sub_const γ)
  exact this.congr_deriv (mul_one _)

lemma flat_turns {γ σ : ℝ} {k : ℕ} (h : TurnsFrom σ (k + 1) (N γ c₁ β₁ γ c₂ β₂) (Ioi γ)) : TurnsFrom (-σ) k (fun x => flatSign c₁ β₁ c₂ β₂ (x - γ)) (Ioi γ) := by
  have a : TurnsFrom σ (k + 1) (fun x => flat c₁ β₁ c₂ β₂ (x - γ)) (Ioi γ) := h.congr_sign fun x hx τ k => by
    rw [← flat_eq hx, ← mul_assoc, mul_comm τ, mul_assoc]; exact mul_pos (sub_pos.mpr hx) k
  have b := slope_turns (f' := fun x => (x - γ) ^ (β₁ - 1) * flatSign c₁ β₁ c₂ β₂ (x - γ)) ordConnected_Ioi (fun x hx => flat_slope_at hx) a
  refine b.congr_sign fun x hx τ k => ?_
  rw [← mul_assoc, mul_comm τ, mul_assoc] at k
  exact pos_of_mul_pos_right k (rpow_pos_of_pos (sub_pos.mpr hx) _).le

lemma flat_cases (hc₂ : 0 < c₂) (hβ₂ : 0 < β₂) : (∀ x y, 0 < x → x < y → flatSign c₁ β₁ c₂ β₂ x ≤ flatSign c₁ β₁ c₂ β₂ y) ∨
    ∀ x y, 0 < x → x < y → flatSign c₁ β₁ c₂ β₂ y ≤ flatSign c₁ β₁ c₂ β₂ x := by
  rcases le_total β₁ β₂ with h | h
  · exact Or.inl fun x y hx hxy => sub_le_sub_right (mul_le_mul_of_nonneg_left (rpow_le_rpow hx.le hxy.le (by linarith)) (by positivity)) _
  · exact Or.inr fun x y hx hxy => sub_le_sub_right (mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos hx hxy.le (by linarith)) (by positivity)) _

/-- **Theorem 2, part 2**: `N` never takes turns at four points. -/
theorem N_four_turns (hγ : γ₁ ≤ γ₂) (hc₂ : 0 < c₂) (hβ₁ : 0 < β₁) (hβ₂ : 0 < β₂) : ¬TakesTurns 4 (N γ₁ c₁ β₁ γ₂ c₂ β₂) (Ioi γ₂) := by
  rw [takesTurns_iff]
  rcases hγ.eq_or_lt with rfl | hγ
  · have no : ∀ σ : ℝ, ¬TurnsFrom σ 4 (N γ₁ c₁ β₁ γ₁ c₂ β₂) (Ioi γ₁) := fun σ h => by
      refine one_way_turns ?_ (flat_turns h)
      refine (flat_cases (c₁ := c₁) (β₁ := β₁) hc₂ hβ₂).imp (fun q x hx y _ hxy => ?_) fun q x hx y _ hxy => ?_ <;>
        rcases hxy.eq_or_lt with rfl | l
      exacts [le_rfl, q _ _ (sub_pos.mpr hx) (by linarith), le_rfl, q _ _ (sub_pos.mpr hx) (by linarith)]
    rintro (h | h)
    exacts [no _ h, no _ h]
  · obtain ⟨a, b⟩ := N_three_turns (c₁ := c₁) hγ hc₂ hβ₁ hβ₂
    rintro (h | h)
    · have k1 := b (h.take (by norm_num))
      have k2 := a h.drop
      linarith
    · have k1 := a (h.take (by norm_num))
      have k2 := b (by simpa using h.drop)
      linarith

/-! ## Where `N` is 0 -/

/-- When `N` is 0 throughout. -/
def Same (γ₁ c₁ β₁ γ₂ c₂ β₂ : ℝ) : Prop := (β₁ = β₂ ∧ c₁ = c₂) ∧ (γ₁ = γ₂ ∨ β₁ = 1)

lemma N_of_same (h : Same γ₁ c₁ β₁ γ₂ c₂ β₂) (x : ℝ) : N γ₁ c₁ β₁ γ₂ c₂ β₂ x = 0 := by
  obtain ⟨⟨rfl, rfl⟩, rfl | rfl⟩ := h
  · exact sub_self _
  · rw [N_shapes_one, sub_self]

/-- **Theorem 2, part 1**, the last sentence: if the two are not the same in this way, `N` is not 0 on any stretch. -/
theorem N_on_a_stretch (hγ : γ₁ ≤ γ₂) (hc₂ : 0 < c₂) (hβ₁ : 0 < β₁) (hβ₂ : 0 < β₂) (h : ¬Same γ₁ c₁ β₁ γ₂ c₂ β₂) {u v : ℝ} (hu : γ₂ ≤ u) (huv : u < v) :
    ∃ x ∈ Ioo u v, N γ₁ c₁ β₁ γ₂ c₂ β₂ x ≠ 0 := by
  by_contra q
  push Not at q
  have flat0 : ∀ f f' : ℝ → ℝ, (∀ x ∈ Ioo u v, f x = 0) → (∀ x ∈ Ioo u v, HasDerivAt f (f' x) x) → ∀ x ∈ Ioo u v, f' x = 0 := fun f f' h0 h1 x hx =>
    (h1 x hx).unique ((hasDerivAt_const x (0 : ℝ)).congr_of_eventuallyEq (by filter_upwards [isOpen_Ioo.mem_nhds hx] with y hy using h0 y hy))
  obtain ⟨x, hx⟩ := nonempty_Ioo.mpr huv
  obtain ⟨y, hy⟩ := nonempty_Ioo.mpr hx.2
  have hy : y ∈ Ioo u v := ⟨hx.1.trans hy.1, hy.2⟩
  have hxy : x < y := ‹y ∈ Ioo x v›.1
  have x0 : γ₂ < x := hu.trans_lt hx.1
  have y0 : γ₂ < y := hu.trans_lt hy.1
  rcases hγ.eq_or_lt with rfl | hγ
  · have z := flat0 (fun x => flat c₁ β₁ c₂ β₂ (x - γ₁)) (fun x => (x - γ₁) ^ (β₁ - 1) * flatSign c₁ β₁ c₂ β₂ (x - γ₁))
      (fun x hx => by rw [← flat_eq (hu.trans_lt hx.1), q x hx, mul_zero]) fun x hx => flat_slope_at (hu.trans_lt hx.1)
    have s : ∀ x ∈ Ioo u v, flatSign c₁ β₁ c₂ β₂ (x - γ₁) = 0 := fun x hx =>
      (mul_eq_zero.mp (z x hx)).resolve_left (rpow_pos_of_pos (sub_pos.mpr (hu.trans_lt hx.1)) _).ne'
    have e := (s x hx).trans (s y hy).symm
    have p : 0 < c₂ * β₂ * β₂ := by positivity
    have e1 : (x - γ₁) ^ (β₂ - β₁) = (y - γ₁) ^ (β₂ - β₁) := by
      unfold flatSign at e; exact mul_left_cancel₀ p.ne' (by linarith)
    have hb : β₁ = β₂ := by
      by_contra k
      have : x - γ₁ = y - γ₁ := rpow_left_injOn (show β₂ - β₁ ≠ 0 from sub_ne_zero.mpr (Ne.symm k)) (sub_pos.mpr x0).le (sub_pos.mpr y0).le e1
      linarith
    subst hb
    refine h ⟨⟨rfl, ?_⟩, Or.inl rfl⟩
    have := s x hx
    rw [flatSign, sub_self, rpow_zero, mul_one] at this
    have b0 : β₁ * β₁ ≠ 0 := by positivity
    exact mul_right_cancel₀ b0 (by linarith)
  · by_cases hb : β₁ = 1 ∧ β₂ = 1
    · obtain ⟨rfl, rfl⟩ := hb
      have := q x hx
      rw [N_shapes_one] at this
      exact h ⟨⟨rfl, by linarith⟩, Or.inr rfl⟩
    have z := flat0 _ _ (fun x hx => show even γ₁ c₁ β₁ γ₂ c₂ β₂ x = 0 by rw [even, q x hx, zero_mul]) fun x hx => even_slope hγ (hu.trans_lt hx.1)
    have s : ∀ x ∈ Ioo u v, QAt γ₁ β₁ γ₂ c₂ β₂ x = 0 := fun x hx =>
      (mul_eq_zero.mp (z x hx)).resolve_left (div_pos (rpow_pos_of_pos (sub_pos.mpr (hγ.trans (hu.trans_lt hx.1))) _) (pow_pos (sub_pos.mpr (hu.trans_lt hx.1)) 2)).ne'
    have hb : β₁ ≠ 1 ∨ β₂ ≠ 1 := by by_contra k; push Not at k; exact hb k
    have k1 := s x hx
    have k2 := s y hy
    rcases QAt_cases hγ hc₂ hβ₁ hβ₂ hb with w | w | w | w
    · exact (w x x0).ne' k1
    · exact (w x x0).ne k1
    · exact (w.2 x y x0 hxy k1.le).ne k2
    · exact (w.2 x y x0 hxy k1.ge).ne' k2

/-- **Theorem 2, part 1**: `N` is 0 throughout exactly if the shapes and the `c` are the same, and the offsets too or the shape is 1. -/
theorem N_zero_iff (hγ : γ₁ ≤ γ₂) (hc₂ : 0 < c₂) (hβ₁ : 0 < β₁) (hβ₂ : 0 < β₂) :
    (∀ x, γ₂ < x → N γ₁ c₁ β₁ γ₂ c₂ β₂ x = 0) ↔ (β₁ = β₂ ∧ c₁ = c₂) ∧ (γ₁ = γ₂ ∨ β₁ = 1) := by
  refine ⟨fun h => ?_, fun h x _ => N_of_same h x⟩
  by_contra k
  obtain ⟨x, hx, hn⟩ := N_on_a_stretch hγ hc₂ hβ₁ hβ₂ k le_rfl (lt_add_one γ₂)
  exact hn (h x hx.1)

end Two

end Surpyval.MeasureOffsetMomentsSlopes

#print axioms Surpyval.MeasureOffsetMomentsSlopes.logSlope_is_slope
#print axioms Surpyval.MeasureOffsetMomentsSlopes.N_zero_iff
#print axioms Surpyval.MeasureOffsetMomentsSlopes.N_on_a_stretch
#print axioms Surpyval.MeasureOffsetMomentsSlopes.N_four_turns
#print axioms Surpyval.MeasureOffsetMomentsSlopes.N_three_turns
