import SurpyvalProofs.TruncatedGoesOut
import SurpyvalProofs.TruncatedMembers
import SurpyvalProofs.GompertzRows

/-!
# The Gompertz, seen through windows

For **Theorem 16** of `docs/proofs/truncated.rst`. The hazard at the age `y` is `rate * exp (shape * y)`, `gompSurv` and `gompDens` are SurPyval's `sf` and `df` (`GompertzRows.lean`). Every window starts at the age 0 or later.
A unit in a window without an end is in the data whether it fails or not, so nothing is after its end: `gompUpTo` is 1 there, also with `shape < 0`, where some units never fail.

* `gomp_member`: a member as `TruncatedMembers.lean` takes them (below the age 0, where no window is, it is given a law of its own).
* `gomp_smallest`: with `shape > 0` it is the law of the smallest value, at the place that makes the hazards the same.
* `gompAdd_eq`: what a row adds, from its unit's entry on.
-/

open Real Set Filter Topology MeasureTheory

namespace Surpyval.TruncatedGomp

open TruncatedDefinitions TruncatedMembers

/-- The chance to have failed by the end `e` of a stretch. -/
noncomputable def gompUpTo (shape rate : ℝ) : EReal → ℝ
  | ⊥ => 0
  | ⊤ => 1
  | (y : ℝ) => 1 - gompSurv shape rate y

@[simp] lemma gompUpTo_top (shape rate : ℝ) : gompUpTo shape rate ⊤ = 1 := rfl
@[simp] lemma gompUpTo_coe (shape rate y : ℝ) : gompUpTo shape rate y = 1 - gompSurv shape rate y := rfl

/-- The chance of what is known of a unit, the density for a failure at a known age. -/
noncomputable def gompSeen (shape rate : ℝ) : LineSeen → ℝ
  | .at y => gompDens shape rate y
  | .within p q => gompUpTo shape rate q - gompUpTo shape rate p

/-- What a row adds to the log-likelihood, given its window. -/
noncomputable def gompAdd (shape rate : ℝ) (row : LineRow) : ℝ := row.n * (log (gompSeen shape rate row.seen) - log (gompUpTo shape rate row.r - gompUpTo shape rate row.l))

variable {ι : Type*} [Fintype ι]

/-- The log-likelihood. -/
noncomputable def gompLine (D : ι → LineRow) (shape rate : ℝ) : ℝ := ∑ i, gompAdd shape rate (D i)

omit [Fintype ι] in
/-- Every window starts at the age 0 or later. -/
def Aged (D : ι → LineRow) : Prop := ∀ i, 0 ≤ (D i).l

/-! ## The integral of the hazard -/

/-- The integral of `exp (shape * t)` from `s` to `t`. -/
noncomputable def grow (shape s t : ℝ) : ℝ := ∫ x in s..t, exp (shape * x)

lemma grow_cont (s t : ℝ) : Continuous fun shape => grow shape s t :=
  intervalIntegral.continuous_parametric_intervalIntegral_of_continuous' (by fun_prop) s t

lemma grow_add (shape s t w : ℝ) : grow shape s t + grow shape t w = grow shape s w :=
  intervalIntegral.integral_add_adjacent_intervals (Continuous.intervalIntegrable (by fun_prop) _ _) (Continuous.intervalIntegrable (by fun_prop) _ _)

lemma grow_pos (shape : ℝ) {s t : ℝ} (h : s < t) : 0 < grow shape s t :=
  intervalIntegral.intervalIntegral_pos_of_pos (Continuous.intervalIntegrable (by fun_prop) _ _) (fun _ => exp_pos _) h

lemma haz_grow (shape rate : ℝ) {s t : ℝ} (h : s ≤ t) : gompHaz shape rate t = gompHaz shape rate s + rate * grow shape s t := by
  have := gompHaz_integral shape rate h
  rw [← integral_Ioc_eq_integral_Ioo, ← intervalIntegral.integral_of_le h] at this
  unfold grow; linarith

lemma haz_zero (shape rate : ℝ) : gompHaz shape rate 0 = 0 := by unfold gompHaz; split_ifs <;> simp

lemma grow_eq {shape : ℝ} (h : shape ≠ 0) (s t : ℝ) : grow shape s t = (exp (shape * t) - exp (shape * s)) / shape := by
  have d : ∀ x ∈ Set.uIcc s t, HasDerivAt (fun x => exp (shape * x) / shape) (exp (shape * x)) x := fun x _ =>
    ((((hasDerivAt_id x).const_mul shape).exp).div_const shape).congr_deriv (by simp only [id]; field_simp)
  rw [grow, intervalIntegral.integral_eq_sub_of_hasDerivAt d (Continuous.intervalIntegrable (by fun_prop) _ _)]; ring

lemma surv_pos (shape rate y : ℝ) : 0 < gompSurv shape rate y := exp_pos _

lemma dens_eq (shape rate y : ℝ) : gompDens shape rate y = rate * exp (shape * y) * gompSurv shape rate y := rfl

/-! ## Other laws with the same rows -/

/-- A law whose chance to live past every age from 0 on is a fixed multiple of the Gompertz's, and so its density, adds the same. -/
lemma same_add {shape rate c : ℝ} (hc : 0 < c) (hr : 0 < rate) {U : EReal → ℝ} {f : ℝ → ℝ} (h1 : ∀ y : ℝ, 0 ≤ y → 1 - U y = c * gompSurv shape rate y) (h2 : U ⊤ = 1) (h3 : ∀ y, 0 ≤ y → f y = c * gompDens shape rate y)
    {row : LineRow} (hL : row.Legal) (hl : 0 ≤ row.l) :
    row.n * (log (match row.seen with | .at y => f y | .within p q => U q - U p) - log (U row.r - U row.l)) = gompAdd shape rate row := by
  have key : ∀ e : EReal, 0 ≤ e → 1 - U e = c * (1 - gompUpTo shape rate e) := fun e he => by
    induction e with
    | bot => exact absurd he (by simp)
    | top => simp [h2]
    | coe y => rw [h1 y (EReal.coe_nonneg.mp he)]; simp
  have dif : ∀ p q : EReal, 0 ≤ p → p ≤ q → U q - U p = c * (gompUpTo shape rate q - gompUpTo shape rate p) := fun p q hp hpq => by
    have := key p hp; have := key q (hp.trans hpq); linarith
  have up : ∀ p q : EReal, 0 ≤ p → p < q → 0 < gompUpTo shape rate q - gompUpTo shape rate p := fun p q hp hpq => by
    induction p with
    | bot => exact absurd hp (by simp)
    | top => exact absurd hpq not_top_lt
    | coe p =>
      induction q with
      | bot => exact absurd hpq not_lt_bot
      | top => simp only [gompUpTo_coe, gompUpTo_top]; linarith [surv_pos shape rate p]
      | coe q =>
        have h := EReal.coe_lt_coe_iff.mp hpq
        have : gompSurv shape rate q < gompSurv shape rate p := by
          unfold gompSurv; rw [exp_lt_exp, haz_grow shape rate h.le]; have := mul_pos hr (grow_pos shape h); linarith
        simp only [gompUpTo_coe, gompUpTo_top]; linarith
  obtain ⟨seen, l, r, n⟩ := row
  have hlr : l < r := by
    cases seen with
    | «at» y => exact hL.2.1.trans_le hL.2.2
    | within p q => exact (hL.2.1.trans_lt hL.2.2.1).trans_le hL.2.2.2
  have hl : 0 ≤ l := hl
  unfold gompAdd
  simp only
  rw [dif l r hl hlr.le, log_mul hc.ne' (up l r hl hlr).ne']
  cases seen with
  | «at» y =>
    have y0 : 0 ≤ y := EReal.coe_nonneg.mp (hl.trans hL.2.1.le)
    have : 0 < gompDens shape rate y := by unfold gompDens; positivity
    simp only [gompSeen]; rw [h3 y y0, log_mul hc.ne' this.ne']; ring
  | within p q =>
    have hp : 0 ≤ p := hl.trans hL.2.1
    simp only [gompSeen]; rw [dif p q hp hL.2.2.1.le, log_mul hc.ne' (up p q hp hL.2.2.1).ne']; ring

/-! ### A member on the whole line -/

/-- The integral of the hazard, with the hazard `rate * exp y` below the age 0. -/
noncomputable def lineHaz (shape rate y : ℝ) : ℝ := if y < 0 then rate * exp y else rate + gompHaz shape rate y

lemma lineHaz_pos {shape rate : ℝ} (hr : 0 < rate) (y : ℝ) : 0 < lineHaz shape rate y := by
  unfold lineHaz; split_ifs with h
  · positivity
  · rcases (not_lt.mp h).eq_or_lt with h | h
    · rw [← h, haz_zero]; linarith
    · rw [haz_grow shape rate h.le, haz_zero]; have := mul_pos hr (grow_pos shape h); linarith

lemma lineHaz_mono {shape rate : ℝ} (hr : 0 < rate) : StrictMono (lineHaz shape rate) := fun x y hxy => by
  unfold lineHaz
  split_ifs with h1 h2 h2
  · gcongr
  · have a : rate * exp x < rate := by have := exp_lt_one_iff.mpr h1; nlinarith
    have b : 0 ≤ gompHaz shape rate y := by
      rcases (not_lt.mp h2).eq_or_lt with h | h
      · rw [← h, haz_zero]
      · rw [haz_grow shape rate h.le, haz_zero]; have := mul_pos hr (grow_pos shape h); linarith
    linarith
  · exact absurd (hxy.trans h2) h1
  · rw [haz_grow shape rate hxy.le]; have := mul_pos hr (grow_pos shape hxy); linarith

/-- The Gompertz as a member. -/
noncomputable def gomp_member (shape : ℝ) {rate : ℝ} (hr : 0 < rate) : Member where
  upTo
    | ⊥ => 0
    | ⊤ => 1
    | (y : ℝ) => 1 - exp (-lineHaz shape rate y)
  dens y := exp (-rate) * gompDens shape rate y
  bot := rfl
  top := rfl
  mono p q h := by
    have pos : ∀ y, exp (-lineHaz shape rate y) < 1 := fun y => exp_lt_one_iff.mpr (neg_neg_of_pos (lineHaz_pos hr y))
    induction p with
    | bot =>
      induction q with
      | bot => exact absurd h (lt_irrefl _)
      | top => exact zero_lt_one
      | coe q => exact sub_pos.mpr (pos q)
    | top => exact absurd h not_top_lt
    | coe p =>
      induction q with
      | bot => exact absurd h not_lt_bot
      | top => exact sub_lt_self _ (exp_pos _)
      | coe q => exact sub_lt_sub_left (exp_lt_exp.mpr (neg_lt_neg (lineHaz_mono hr (EReal.coe_lt_coe_iff.mp h)))) _
  dens_pos y := by unfold gompDens; positivity

variable {D : ι → LineRow}

lemma gomp_member_add (shape : ℝ) {rate : ℝ} (hr : 0 < rate) {row : LineRow} (hL : row.Legal) (hl : 0 ≤ row.l) : (gomp_member shape hr).add row = gompAdd shape rate row := by
  rw [← same_add (U := (gomp_member shape hr).upTo) (f := (gomp_member shape hr).dens) (exp_pos (-rate)) hr (fun y hy => ?_) rfl (fun _ _ => rfl) hL hl]
  · unfold Member.add
    cases row.seen <;> rfl
  · change 1 - (1 - exp (-lineHaz shape rate y)) = _
    rw [lineHaz, if_neg (not_lt.mpr hy), gompSurv, ← exp_add, sub_sub_cancel]; congr 1; ring

lemma gomp_member_lik (hD : ∀ i, (D i).Legal) (hA : Aged D) (shape : ℝ) {rate : ℝ} (hr : 0 < rate) : (gomp_member shape hr).lik D = gompLine D shape rate :=
  Finset.sum_congr rfl fun i _ => gomp_member_add shape hr (hD i) (hA i)

/-- A range adds 0 at most. -/
lemma gomp_range_le (shape : ℝ) {rate : ℝ} (hr : 0 < rate) {row : LineRow} (hL : row.Legal) (hl : 0 ≤ row.l) (h : ∀ y, row.seen ≠ .at y) : gompAdd shape rate row ≤ 0 := by
  rw [← gomp_member_add shape hr hL hl]
  obtain ⟨seen, l, r, n⟩ := row
  cases seen with
  | «at» y => exact absurd rfl (h y)
  | within p q =>
    obtain ⟨hn, h1, h2, h3⟩ := hL
    refine mul_nonpos_of_nonneg_of_nonpos hn.le (sub_nonpos.mpr (log_le_log ((gomp_member shape hr).chance_pos h2) ((gomp_member shape hr).chance_mono h1 h3)))

/-- With `shape > 0` it is the law of the smallest value, cut at the age 0. -/
lemma gomp_smallest (hD : ∀ i, (D i).Legal) (hA : Aged D) {shape : ℝ} (ha : 0 < shape) (b : ℝ) : smallest.lik D shape b = gompLine D shape (shape * exp b) := by
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [← same_add (U := smallest.upTo shape b) (f := smallest.dens shape b) (exp_pos (-exp b)) (rate := shape * exp b) (by positivity) (fun y _ => ?_) rfl (fun y _ => ?_) (hD i) (hA i)]
  · unfold Law.add
    cases (D i).seen <;> rfl
  · change 1 - (1 - exp (-exp (shape * y + b))) = _
    have := ha.ne'
    have e : -exp (shape * y + b) = -exp b + -(shape * exp b / shape * (exp (shape * y) - 1)) := by
      rw [exp_add]; field_simp; ring
    rw [gompSurv, gompHaz, if_neg ha.ne', sub_sub_cancel, e, exp_add]
  · change shape * (exp (shape * y + b) * exp (-exp (shape * y + b))) = _
    rw [gompDens, gompHaz, if_neg ha.ne', exp_add (shape * y)]
    have := ha.ne'
    have e : -(exp (shape * y) * exp b) = -exp b + -(shape * exp b / shape * (exp (shape * y) - 1)) := by
      field_simp; ring
    rw [e, exp_add]; ring

/-! ## From the entry on -/

/-- The chance to live from the age `l` past `e`. -/
noncomputable def live (shape rate l : ℝ) : EReal → ℝ
  | ⊥ => 1
  | ⊤ => 0
  | (y : ℝ) => exp (-(rate * grow shape l y))

@[simp] lemma live_top (shape rate l : ℝ) : live shape rate l ⊤ = 0 := rfl
@[simp] lemma live_coe (shape rate l y : ℝ) : live shape rate l y = exp (-(rate * grow shape l y)) := rfl

/-- What a row adds, in the chances from the entry on. -/
lemma gompAdd_eq {shape rate : ℝ} (hr : 0 < rate) {row : LineRow} (hL : row.Legal) {l : ℝ} (hl : row.l = l) :
    gompAdd shape rate row = row.n * (log (match row.seen with | .at y => rate * exp (shape * y) * live shape rate l y | .within p q => live shape rate l p - live shape rate l q) - log (1 - live shape rate l row.r)) := by
  have key : ∀ e : EReal, (l : EReal) ≤ e → 1 - gompUpTo shape rate e = gompSurv shape rate l * live shape rate l e := fun e he => by
    induction e with
    | bot => exact absurd he (by simp)
    | top => simp
    | coe y =>
      simp only [gompUpTo_coe, live_coe, gompSurv]
      rw [← exp_add, haz_grow shape rate (EReal.coe_le_coe_iff.mp he), sub_sub_cancel]; congr 1; ring
  have s := surv_pos shape rate l
  have less : ∀ p q : EReal, (l : EReal) ≤ p → p < q → live shape rate l q < live shape rate l p := fun p q hp hpq => by
    induction p with
    | bot => exact absurd hp (by simp)
    | top => exact absurd hpq not_top_lt
    | coe p =>
      induction q with
      | bot => exact absurd hpq not_lt_bot
      | top => exact exp_pos _
      | coe q =>
        have h := EReal.coe_lt_coe_iff.mp hpq
        simp only [live_coe]; rw [exp_lt_exp, ← grow_add shape l p q]; have := mul_pos hr (grow_pos shape h); linarith
  have dif : ∀ p q : EReal, (l : EReal) ≤ p → p ≤ q → gompUpTo shape rate q - gompUpTo shape rate p = gompSurv shape rate l * (live shape rate l p - live shape rate l q) := fun p q hp hpq => by
    have := key p hp; have := key q (hp.trans hpq); linarith
  have l1 : live shape rate l l = 1 := by simp [grow]
  obtain ⟨seen, l', r, n⟩ := row
  obtain rfl : l' = l := hl
  have hlr : (l : EReal) < r := by
    cases seen with
    | «at» y => exact hL.2.1.trans_le hL.2.2
    | within p q => exact (hL.2.1.trans_lt hL.2.2.1).trans_le hL.2.2.2
  unfold gompAdd
  simp only
  have w := less l r le_rfl hlr
  rw [l1] at w
  rw [dif l r le_rfl hlr.le, l1, log_mul s.ne' (by linarith)]
  cases seen with
  | «at» y =>
    have hy := EReal.coe_lt_coe_iff.mp hL.2.1
    have e := key y hL.2.1.le
    simp only [gompSeen]
    have e' : gompDens shape rate y = gompSurv shape rate l * (rate * exp (shape * y) * live shape rate l y) := by
      have : gompSurv shape rate y = gompSurv shape rate l * live shape rate l y := by simpa using e
      rw [dens_eq, this]; ring
    have p : 0 < rate * exp (shape * y) * live shape rate l y := by simp only [live_coe]; positivity
    rw [e', log_mul s.ne' p.ne']; ring
  | within p q =>
    have := less p q hL.2.1 hL.2.2.1
    simp only [gompSeen]; rw [dif p q hL.2.1 hL.2.2.1.le, log_mul s.ne' (by linarith)]; ring

end Surpyval.TruncatedGomp
