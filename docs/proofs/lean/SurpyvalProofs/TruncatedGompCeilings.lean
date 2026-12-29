import SurpyvalProofs.TruncatedGompRows
import SurpyvalProofs.TruncatedFarTail
import SurpyvalProofs.TruncatedBoxSlope
import SurpyvalProofs.TruncatedCharts

/-!
# Beyond the boxes, and the boxes, of the Gompertz where its hazard falls

For **Theorem 18** of `docs/proofs/truncated.rst`, "Gompertz", the shape `a ≤ 0`. The hazard is `h exp (a y)`; `l` is the entry, `p` the failure or the start of the range, `D = p - l`.

* `gompertz_steep_known`, `gompertz_steep_range`: at most `log k - log (exp (k D) - 1)` and `-k D`, with `k = |a|`; `gompertz_large_known`, `gompertz_large_range`: the same with `k` the hazard at `p`; `gompertz_both_fall`: these fall as `k` grows;
* `gompertz_hazard_step`: `h` times the integral of `exp (a x)` over any stretch is smooth in `(h, a)`, through `a = 0`, with its first two derivatives along a step; `gompertz_shut_range`, `gompertz_shut_known`: a row in a shut window is `rowRange` or `rowKnown` of
  `TruncatedBox.lean` with `ψ = a y - h` times that from 0 to `y`, so `range_ceiling` and `known_ceiling` hold; `gompertz_open_rows`: the rows in a window without an end.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedGompCeilings

open TruncatedDefinitions TruncatedGomp TruncatedGompRows TruncatedBox TruncatedTilt

variable {shape rate : ℝ}

/-! ## Beyond the boxes -/

/-- With a falling hazard what comes after `p` is at most `exp (-|a| D)` of what comes after `l`. -/
lemma later_part (hs : shape < 0) {l p e : ℝ} (hlp : l ≤ p) : grow shape p e ≤ exp (shape * (p - l)) * grow shape l e := by
  rw [grow_eq hs.ne, grow_eq hs.ne, ← mul_div_assoc]
  refine div_le_div_of_nonpos_of_le hs.le ?_
  have e1 : exp (shape * (p - l)) * exp (shape * l) = exp (shape * p) := by rw [← exp_add]; ring_nf
  have : exp (shape * (p - l)) ≤ 1 := exp_le_one_iff.mpr (mul_nonpos_of_nonpos_of_nonneg hs.le (by linarith))
  have := mul_le_mul_of_nonneg_right this (exp_pos (shape * e)).le
  rw [mul_sub, e1]; linarith

/-- The integral of the hazard up to `p` from that at `p`. -/
lemma up_to (hs : shape < 0) (l p : ℝ) : grow shape l p = exp (shape * p) * (exp (-shape * (p - l)) - 1) / -shape := by
  rw [grow_eq hs.ne, mul_sub, ← exp_add, mul_one, show shape * p + -shape * (p - l) = shape * l by ring]
  have := hs.ne; field_simp; ring

/-- Where the hazard falls it was at least that at `p` before. -/
lemma at_least (hs : shape ≤ 0) {l p : ℝ} (hlp : l ≤ p) : exp (shape * p) * (p - l) ≤ grow shape l p := by
  unfold grow
  have i1 : IntervalIntegrable (fun _ : ℝ => exp (shape * p)) volume l p := continuous_const.intervalIntegrable _ _
  have i2 : IntervalIntegrable (fun x : ℝ => exp (shape * x)) volume l p := (by fun_prop : Continuous fun x : ℝ => exp (shape * x)).intervalIntegrable _ _
  have := intervalIntegral.integral_mono_on hlp i1 i2 fun x hx => exp_le_exp.mpr (mul_le_mul_of_nonpos_left hx.2 hs)
  rw [intervalIntegral.integral_const, smul_eq_mul] at this; linarith

/-- `(exp b - 1) / (exp (a + b) - 1) ≤ b / (a + b)`. -/
lemma share_of_parts {a b : ℝ} (ha : 0 ≤ a) (hb : 0 < b) : exp (-a) * (1 - exp (-b)) / (1 - exp (-(a + b))) ≤ b / (a + b) := by
  have k := TruncatedFarTail.share_falls (x := b) (y := a + b) (D := 1) hb (by linarith) one_pos
  simp only [mul_one] at k
  have e1 : 0 < exp b - 1 := sub_pos.mpr (one_lt_exp_iff.mpr hb)
  have e2 : 0 < exp (a + b) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr (by linarith))
  have s : exp (-a) * (1 - exp (-b)) / (1 - exp (-(a + b))) = (exp b - 1) / (exp (a + b) - 1) := by
    have d : 1 - exp (-(a + b)) = exp (-(a + b)) * (exp (a + b) - 1) := by rw [mul_sub, ← exp_add]; simp
    have n : exp (-a) * (1 - exp (-b)) = exp (-(a + b)) * (exp b - 1) := by rw [mul_sub, mul_sub, ← exp_add, ← exp_add, mul_one, mul_one]; congr 2 <;> ring
    rw [d, n, mul_div_mul_left _ _ (exp_pos _).ne']
  rw [s, div_le_div_iff₀ e2 (by linarith)]
  rw [div_le_div_iff₀ e2 e1] at k; linarith

section rows
variable (hr : 0 < rate) {row : LineRow} (hL : row.Legal) {l p : ℝ} (hl : row.l = l)
include hr hL hl

lemma live_falls {q r : EReal} (h1 : (l : EReal) < q) (hqr : q ≤ r) : live shape rate l r ≤ live shape rate l q := by
  induction q with
  | bot => exact absurd h1 not_lt_bot
  | top => rw [top_le_iff.mp hqr]
  | coe q => induction r with
    | bot => exact absurd (h1.trans_le hqr) not_lt_bot
    | top => simp only [live_top, live_coe]; positivity
    | coe r =>
      have h := EReal.coe_le_coe_iff.mp hqr
      simp only [live_coe]
      rw [exp_le_exp, ← grow_add shape l q r]; have := mul_nonneg hr.le (grow_nonneg shape h); linarith

/-- An exact failure at `p`: at most the hazard there over `exp Λ - 1`, `Λ` its integral from the entry. -/
lemma known_share (hs : row.seen = .at p) : l < p ∧ gompAdd shape rate row ≤ row.n * log (rate * exp (shape * p) / (exp (rate * grow shape l p) - 1)) := by
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : seen = .at p := hs
  obtain rfl : l' = l := hl
  have hlp := EReal.coe_lt_coe_iff.mp hL.2.1
  refine ⟨hlp, ?_⟩
  rw [gompAdd_eq hr hL rfl]
  have g := mul_pos hr (grow_pos shape hlp)
  have a : live shape rate l r ≤ live shape rate l p := live_falls hr hL rfl hL.2.1 hL.2.2
  have b : live shape rate l p < 1 := by simp only [live_coe]; exact exp_lt_one_iff.mpr (by linarith)
  have c : 0 < exp (rate * grow shape l p) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr g)
  refine mul_le_mul_of_nonneg_left ?_ hL.1.le
  simp only
  have num : 0 < rate * exp (shape * p) * live shape rate l p := by simp only [live_coe]; positivity
  rw [← log_div num.ne' (by linarith)]
  refine log_le_log (div_pos num (by linarith)) ((div_le_div_of_nonneg_left num.le (by linarith) (sub_le_sub_left a 1)).trans (le_of_eq ?_))
  simp only [live_coe]; rw [exp_neg]; field_simp

/-- **`a ≤ -A`, an exact failure**: at most `log k - log (exp (k D) - 1)`, `k = |a|`. -/
theorem gompertz_steep_known (hs : shape < 0) (hp : row.seen = .at p) : gompAdd shape rate row ≤ row.n * (log (-shape) - log (exp (-shape * (p - l)) - 1)) := by
  obtain ⟨hlp, k⟩ := known_share (shape := shape) hr hL hl hp
  have s0 : 0 < -shape := by linarith
  have g := mul_pos hr (grow_pos shape hlp)
  have e : 0 < exp (-shape * (p - l)) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos s0 (sub_pos.mpr hlp)))
  refine k.trans (mul_le_mul_of_nonneg_left ?_ hL.1.le)
  rw [← log_div s0.ne' e.ne']
  have d : 0 < exp (rate * grow shape l p) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr g)
  refine log_le_log (by positivity) ((div_le_div_of_nonneg_left (by positivity) g (by linarith [add_one_le_exp (rate * grow shape l p)])).trans (le_of_eq ?_))
  rw [up_to hs]; field_simp

/-- **`h ≥ H`, an exact failure**: the same with `k` the hazard at the failure. -/
theorem gompertz_large_known (hs : shape ≤ 0) (hp : row.seen = .at p) : gompAdd shape rate row ≤ row.n * (log (rate * exp (shape * p)) - log (exp (rate * exp (shape * p) * (p - l)) - 1)) := by
  obtain ⟨hlp, k⟩ := known_share (shape := shape) hr hL hl hp
  have k0 : 0 < rate * exp (shape * p) := by positivity
  have e : 0 < exp (rate * exp (shape * p) * (p - l)) - 1 := sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos k0 (sub_pos.mpr hlp)))
  refine k.trans (mul_le_mul_of_nonneg_left ?_ hL.1.le)
  rw [← log_div k0.ne' e.ne']
  have le : rate * exp (shape * p) * (p - l) ≤ rate * grow shape l p := by rw [mul_assoc]; exact mul_le_mul_of_nonneg_left (at_least hs hlp.le) hr.le
  have := exp_le_exp.mpr le
  exact log_le_log (div_pos k0 (by linarith)) (div_le_div_of_nonneg_left k0.le e (by linarith))

/-- **`h ≥ H`, a range that starts at `p`**: at most `-k D`, `k` the hazard at `p`. -/
theorem gompertz_large_range (hs : shape ≤ 0) {q : EReal} (hp : row.seen = .within p q) : gompAdd shape rate row ≤ row.n * -(rate * exp (shape * p) * (p - l)) := by
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : seen = .within p q := hp
  obtain rfl : l' = l := hl
  obtain ⟨n0, h1, h2, h3⟩ := id hL
  have hlp := EReal.coe_le_coe_iff.mp h1
  rw [gompAdd_eq hr hL rfl]
  have a : live shape rate l r ≤ live shape rate l q := live_falls hr hL rfl (h1.trans_lt h2) h3
  have lr : live shape rate l r < 1 := live_lt_one hr (h1.trans_lt (h2.trans_le h3))
  have g := mul_nonneg hr.le (grow_nonneg shape hlp)
  have pq : 0 < live shape rate l p - live shape rate l q := by
    induction q with
    | bot => exact absurd h2 not_lt_bot
    | top => simp only [live_top, live_coe]; linarith [exp_pos (-(rate * grow shape l p))]
    | coe q => rw [live_split]; exact mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hr (grow_pos shape (EReal.coe_lt_coe_iff.mp h2))))))
  refine mul_le_mul_of_nonneg_left ?_ n0.le
  simp only
  rw [← log_div pq.ne' (by linarith)]
  have e : (live shape rate l p - live shape rate l q) / (1 - live shape rate l r) ≤ exp (-(rate * grow shape l p)) := by
    rw [div_le_iff₀ (by linarith)]
    have : exp (-(rate * grow shape l p)) ≤ 1 := exp_le_one_iff.mpr (by linarith)
    have lr0 : 0 ≤ live shape rate l r := by
      induction r with
      | bot => exact zero_le_one
      | top => simp
      | coe r => exact (exp_pos _).le
    simp only [live_coe] at a ⊢
    nlinarith
  have := log_le_log (div_pos pq (by linarith)) e
  rw [log_exp] at this
  have k := mul_le_mul_of_nonneg_left (at_least hs hlp) hr.le
  linarith

/-- **`a ≤ -A`, a range that starts at `p` and ends, or whose window does**: at most `-k D`, `k = |a|`. -/
theorem gompertz_steep_range (hs : shape < 0) {q : EReal} (hp : row.seen = .within p q) (hend : q ≠ ⊤ ∨ row.r ≠ ⊤) : gompAdd shape rate row ≤ row.n * -(-shape * (p - l)) := by
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : seen = .within p q := hp
  obtain rfl : l' = l := hl
  obtain ⟨n0, h1, h2, h3⟩ := id hL
  have hlp := EReal.coe_le_coe_iff.mp h1
  rw [gompAdd_eq hr hL rfl]
  refine mul_le_mul_of_nonneg_left ?_ n0.le
  simp only
  have lr : live shape rate l r < 1 := live_lt_one hr (h1.trans_lt (h2.trans_le h3))
  have pq : 0 < live shape rate l p - live shape rate l q := by
    induction q with
    | bot => exact absurd h2 not_lt_bot
    | top => simp only [live_top, live_coe]; linarith [exp_pos (-(rate * grow shape l p))]
    | coe q => rw [live_split]; exact mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hr (grow_pos shape (EReal.coe_lt_coe_iff.mp h2))))))
  -- an end `e` in the place of both
  obtain ⟨e, hpe, hqe, her⟩ : ∃ e : ℝ, p < e ∧ live shape rate l e ≤ live shape rate l q ∧ live shape rate l r ≤ live shape rate l e := by
    by_cases ht : r = ⊤
    · have hq : q ≠ ⊤ := hend.resolve_right (by simpa using ht)
      lift q to ℝ using ⟨hq, (bot_le.trans_lt h2).ne'⟩
      exact ⟨q, EReal.coe_lt_coe_iff.mp h2, le_rfl, live_falls hr hL rfl (h1.trans_lt h2) h3⟩
    · lift r to ℝ using ⟨ht, (bot_le.trans_lt (h2.trans_le h3)).ne'⟩
      exact ⟨r, EReal.coe_lt_coe_iff.mp (h2.trans_le h3), live_falls hr hL rfl (h1.trans_lt h2) h3, le_rfl⟩
  have ga := mul_nonneg hr.le (grow_nonneg shape hlp)
  have gb := mul_pos hr (grow_pos shape hpe)
  have le1 : live shape rate l e < 1 := live_lt_one hr (EReal.coe_lt_coe_iff.mpr (hlp.trans_lt hpe))
  rw [← log_div pq.ne' (by linarith)]
  have num : live shape rate l p - live shape rate l q ≤ live shape rate l p - live shape rate l e := by linarith
  have k : (live shape rate l p - live shape rate l q) / (1 - live shape rate l r) ≤ exp (shape * (p - l)) := by
    refine (div_le_div₀ (pq.le.trans num) num (by linarith) (by linarith : 1 - live shape rate l e ≤ 1 - live shape rate l r)).trans ?_
    rw [live_split]
    simp only [live_coe]
    rw [← grow_add shape l p e, mul_add]
    refine (share_of_parts ga gb).trans ?_
    rw [← mul_add, mul_div_mul_left _ _ hr.ne', grow_add, div_le_iff₀ (grow_pos shape (hlp.trans_lt hpe))]
    exact later_part hs hlp
  have := log_le_log (div_pos pq (by linarith)) k
  rw [log_exp] at this; linarith

end rows

/-- **Both fall as `k` grows.** -/
theorem gompertz_both_fall {k k' D : ℝ} (hk : 0 < k) (h : k ≤ k') (hD : 0 < D) : log k' - log (exp (k' * D) - 1) ≤ log k - log (exp (k * D) - 1) ∧ -(k' * D) ≤ -(k * D) := by
  have p := fun x (hx : 0 < x) => (sub_pos.mpr (one_lt_exp_iff.mpr (mul_pos hx hD)) : 0 < exp (x * D) - 1)
  have k0 := hk.trans_le h
  refine ⟨?_, neg_le_neg (by gcongr)⟩
  rw [← log_div k0.ne' (p _ k0).ne', ← log_div hk.ne' (p _ hk).ne']
  exact log_le_log (div_pos k0 (p _ k0)) (TruncatedFarTail.share_falls hk h hD)

/-! ## The boxes -/

/-- The slope of `h` times the integral of `exp (a x)` from `s` to `t`, and its second derivative, along the step `(dh, da)`. -/
noncomputable def hazard₁ (a h da dh s t σ : ℝ) : ℝ := ∫ x in Ioo s t, (dh + (h + σ * dh) * (x * da)) * exp ((a + σ * da) * x)
noncomputable def hazard₂ (a h da dh s t σ : ℝ) : ℝ := ∫ x in Ioo s t, (2 * dh * (x * da) + (h + σ * dh) * (x * da) ^ 2) * exp ((a + σ * da) * x)

/-- **Smooth through `a = 0`**: the integral of the hazard over any stretch of ages, along a step. -/
theorem gompertz_hazard_step (a h da dh : ℝ) {s t : ℝ} (hst : s ≤ t) (σ : ℝ) :
    HasDerivAt (fun σ => (h + σ * dh) * grow (a + σ * da) s t) (hazard₁ a h da dh s t σ) σ ∧ HasDerivAt (hazard₁ a h da dh s t) (hazard₂ a h da dh s t σ) σ := by
  have ex : ∀ σ x : ℝ, HasDerivAt (fun σ : ℝ => exp ((a + σ * da) * x)) (exp ((a + σ * da) * x) * (da * x)) σ := fun σ x => ((TruncatedCharts.moves a da σ).mul_const x).exp
  have e : (fun σ => (h + σ * dh) * grow (a + σ * da) s t) = fun σ => ∫ x in Ioo s t, (h + σ * dh) * exp ((a + σ * da) * x) := by
    funext σ; unfold grow; rw [intervalIntegral.integral_of_le hst, integral_Ioc_eq_integral_Ioo, integral_const_mul]
  constructor
  · rw [e]
    refine TruncatedBoxSlope.under_integral (K := fun σ x => (h + σ * dh) * exp ((a + σ * da) * x)) (K' := fun σ x => (dh + (h + σ * dh) * (x * da)) * exp ((a + σ * da) * x)) (fun σ x => ?_) (by fun_prop) (by fun_prop) s t σ
    exact ((TruncatedCharts.moves h dh σ).mul (ex σ x)).congr_deriv (by ring)
  · refine TruncatedBoxSlope.under_integral (K := fun σ x => (dh + (h + σ * dh) * (x * da)) * exp ((a + σ * da) * x)) (K' := fun σ x => (2 * dh * (x * da) + (h + σ * dh) * (x * da) ^ 2) * exp ((a + σ * da) * x)) (fun σ x => ?_) (by fun_prop) (by fun_prop) s t σ
    exact ((((TruncatedCharts.moves h dh σ).mul_const (x * da)).const_add dh).mul (ex σ x)).congr_deriv (by ring)

/-- `ψ`, from the entry `l` on; the log of the density is `log h` more. -/
noncomputable def expo (shape rate l y : ℝ) : ℝ := shape * y - rate * grow shape l y

/-- A box's step: `f = y da - (h ∫ exp (a x))'`, and the rest by Taylor's theorem between any bounds of `-(h ∫ exp (a x))''`. -/
theorem gomp_step {a h da dh l y lo hi : ℝ} (hly : l ≤ y) (hX : ∀ σ ∈ Icc (0 : ℝ) 1, -hazard₂ a h da dh l y σ ∈ Icc lo hi) :
    2 * (expo (a + da) (h + dh) l y - expo a h l y - (da * y - hazard₁ a h da dh l y 0)) ∈ Icc lo hi := by
  have := taylor_rest (g := fun σ => (a + σ * da) * y - (h + σ * dh) * grow (a + σ * da) l y) (g' := fun σ => da * y - hazard₁ a h da dh l y σ) (g'' := fun σ => -hazard₂ a h da dh l y σ)
    (fun σ _ => ((TruncatedCharts.moves a da σ).mul_const y).fun_sub (gompertz_hazard_step a h da dh hly σ).1) (fun σ _ => (gompertz_hazard_step a h da dh hly σ).2.const_sub _) hX
  simp only [zero_mul, add_zero, one_mul] at this
  exact this

lemma grow_slope (shape l y : ℝ) : HasDerivAt (fun y => grow shape l y) (exp (shape * y)) y := ((by fun_prop : Continuous fun x => exp (shape * x)).integral_hasStrictDerivAt l y).hasDerivAt

/-- What is lived between two ages is the integral of the density. -/
lemma live_mass (hr : 0 < rate) (l : ℝ) {p q : ℝ} (hpq : p < q) : live shape rate l p - live shape rate l q = rate * mass (stretch p q) (expo shape rate l) ∧ 0 < mass (stretch p q) (expo shape rate l) := by
  have d : ∀ y, HasDerivAt (fun y => -exp (-(rate * grow shape l y))) (rate * exp (expo shape rate l y)) y := fun y =>
    (((grow_slope shape l y).const_mul rate).fun_neg.exp).fun_neg.congr_deriv (by unfold expo; rw [sub_eq_add_neg, exp_add]; ring)
  have cg : Continuous fun y => grow shape l y := continuous_iff_continuousAt.mpr fun y => (grow_slope shape l y).continuousAt
  have c : Continuous fun y => exp (expo shape rate l y) := by unfold expo; fun_prop
  have e : stretch (p : EReal) (q : EReal) = Ioo p q := by ext y; simp only [stretch, mem_ofPred_eq, EReal.coe_lt_coe_iff, mem_Ioo]
  have k : live shape rate l p - live shape rate l q = rate * mass (stretch p q) (expo shape rate l) := by
    unfold mass
    rw [e, ← integral_const_mul, ← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le hpq.le, intervalIntegral.integral_eq_sub_of_hasDerivAt (fun y _ => d y) ((c.const_mul rate).intervalIntegrable _ _)]
    simp only [live_coe]; ring
  refine ⟨k, ?_⟩
  have : 0 < live shape rate l p - live shape rate l q := by rw [live_split]; exact mul_pos (exp_pos _) (sub_pos.mpr (exp_lt_one_iff.mpr (neg_neg_of_pos (mul_pos hr (grow_pos shape hpq)))))
  rw [k] at this; exact pos_of_mul_pos_right this hr.le

lemma live_here (shape rate l : ℝ) : live shape rate l l = 1 := by simp [grow]

/-- **A range in a shut window** is `rowRange` of `ψ`. -/
theorem gompertz_shut_range (hr : 0 < rate) {l p q r n : ℝ} (hL : LineRow.Legal ⟨.within p q, l, r, n⟩) : gompAdd shape rate ⟨.within p q, l, r, n⟩ = n * rowRange (stretch p q) (stretch l r) (expo shape rate l) := by
  have hpq := EReal.coe_lt_coe_iff.mp hL.2.2.1
  have hlr : l < r := EReal.coe_lt_coe_iff.mp ((hL.2.1.trans_lt hL.2.2.1).trans_le hL.2.2.2)
  obtain ⟨a, pa⟩ := live_mass (shape := shape) hr l hpq
  obtain ⟨b, pb⟩ := live_mass (shape := shape) hr l hlr
  rw [live_here] at b
  rw [gompAdd_eq hr hL rfl]
  simp only
  rw [a, b, log_mul hr.ne' pa.ne', log_mul hr.ne' pb.ne']; unfold rowRange; ring

/-- **An exact failure in a shut window.** -/
theorem gompertz_shut_known (hr : 0 < rate) {l y r n : ℝ} (hL : LineRow.Legal ⟨.at y, l, r, n⟩) : gompAdd shape rate ⟨.at y, l, r, n⟩ = n * rowKnown y (stretch l r) (expo shape rate l) := by
  have hlr : l < r := EReal.coe_lt_coe_iff.mp (hL.2.1.trans_le hL.2.2)
  obtain ⟨b, pb⟩ := live_mass (shape := shape) hr l hlr
  rw [live_here] at b
  rw [gompAdd_eq hr hL rfl]
  simp only
  rw [b, log_mul hr.ne' pb.ne', live_coe, mul_assoc, ← exp_add, log_mul hr.ne' (exp_pos _).ne', log_exp]; unfold rowKnown expo; ring

/-- **The rows in a window without an end**: an exact failure, one still running after `p`, one that failed between `p` and `q`. -/
theorem gompertz_open_rows (hr : 0 < rate) {l n : ℝ} :
    (∀ y : ℝ, LineRow.Legal ⟨.at y, l, ⊤, n⟩ → gompAdd shape rate ⟨.at y, l, ⊤, n⟩ = n * (log rate + expo shape rate l y)) ∧
      (∀ p : ℝ, LineRow.Legal ⟨.within p ⊤, l, ⊤, n⟩ → gompAdd shape rate ⟨.within p ⊤, l, ⊤, n⟩ = n * -(rate * grow shape l p)) ∧
        ∀ p q : ℝ, LineRow.Legal ⟨.within p q, l, ⊤, n⟩ → gompAdd shape rate ⟨.within p q, l, ⊤, n⟩ = n * (log rate + log (mass (stretch p q) (expo shape rate l))) := by
  refine ⟨fun y hL => ?_, fun p hL => ?_, fun p q hL => ?_⟩ <;> rw [gompAdd_eq hr hL rfl] <;> simp only [live_top, sub_zero, log_one]
  · rw [live_coe, mul_assoc, ← exp_add, log_mul hr.ne' (exp_pos _).ne', log_exp]; unfold expo; ring
  · rw [live_coe, log_exp]
  · obtain ⟨a, pa⟩ := live_mass (shape := shape) hr l (EReal.coe_lt_coe_iff.mp hL.2.2.1)
    rw [a, log_mul hr.ne' pa.ne']

end Surpyval.TruncatedGompCeilings

#print axioms Surpyval.TruncatedGompCeilings.gompertz_steep_known
#print axioms Surpyval.TruncatedGompCeilings.gompertz_steep_range
#print axioms Surpyval.TruncatedGompCeilings.gompertz_large_known
#print axioms Surpyval.TruncatedGompCeilings.gompertz_large_range
#print axioms Surpyval.TruncatedGompCeilings.gompertz_both_fall
#print axioms Surpyval.TruncatedGompCeilings.gompertz_hazard_step
#print axioms Surpyval.TruncatedGompCeilings.gomp_step
#print axioms Surpyval.TruncatedGompCeilings.gompertz_shut_range
#print axioms Surpyval.TruncatedGompCeilings.gompertz_shut_known
#print axioms Surpyval.TruncatedGompCeilings.gompertz_open_rows
