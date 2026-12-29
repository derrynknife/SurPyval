import SurpyvalProofs.AdditiveDefinitions

/-!
# Additive hazards with late entry: the data, the two baselines, and Lemma 2

What the theorems of `docs/proofs/additive_weibull.rst` are about.

* `WatchData`: unit `i` is watched from the age `e i` to `x i`; `e i = 0` is a unit watched from 0. `ofAdd` are the data without late entry.
* `loss`: `G i`, what the unit's time watched costs; `cumAt a`: its cumulative hazard at the age `a`. The support is that of the package: no hazard at `x i`
  below 0, and no cumulative hazard at `x i` or `e i`.
* `weib`, `gomp`: the baselines, with the shape and the cumulative hazard `t` at the last age.
* `Base.Good`, `Rises`, `Falls`: what is used of a baseline, and `lemma_two`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveWeibullData

open Surpyval.AdditiveDefinitions

set_option linter.unusedSectionVars false

/-- Units watched from `e i` to `x i`, that failed there or were still running, with weights and covariates. -/
structure WatchData (ι : Type*) (p : ℕ) where
  /-- the last ages -/
  x : ι → ℝ
  /-- the ages at entry -/
  e : ι → ℝ
  /-- the weights -/
  n : ι → ℝ
  /-- the covariates -/
  z : ι → Fin p → ℝ
  /-- the units that failed -/
  failed : Finset ι

variable {ι : Type*} {p : ℕ}

namespace WatchData

/-- The data make sense. -/
structure Legal (D : WatchData ι p) : Prop where
  e_nonneg : ∀ i, 0 ≤ D.e i
  e_lt : ∀ i, D.e i < D.x i
  n_pos : ∀ i, 0 < D.n i
  some_failed : D.failed.Nonempty

/-- No combination of the covariates, but the one of zeros, is 0 in every row. -/
def Independent (D : WatchData ι p) : Prop := ∀ β : Fin p → ℝ, (∀ i, β ⬝ᵥ D.z i = 0) → β = 0

/-- The time watched. -/
def time (D : WatchData ι p) (i : ι) : ℝ := D.x i - D.e i

/-- `h i`, the hazard at the last age. -/
def haz (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) (i : ι) : ℝ := B.haz (D.x i) + β ⬝ᵥ D.z i

/-- The cumulative hazard of unit `i` at the age `a`. -/
def cumAt (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) (i : ι) (a : ℝ) : ℝ := B.cum a + a * (β ⬝ᵥ D.z i)

/-- `G i`: the cumulative hazard over the time watched. -/
def loss (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) (i : ι) : ℝ := B.cum (D.x i) - B.cum (D.e i) + D.time i * (β ⬝ᵥ D.z i)

/-- The log-likelihood. -/
noncomputable def logLik [Fintype ι] (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) : ℝ :=
  ∑ i ∈ D.failed, D.n i * log (D.haz B β i) - ∑ i, D.n i * D.loss B β i

/-- The support, as the package has it. -/
def InSupport (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) : Prop :=
  ∀ i, 0 ≤ D.haz B β i ∧ 0 ≤ D.cumAt B β i (D.x i) ∧ 0 ≤ D.cumAt B β i (D.e i)

/-- The log-likelihood is a number: besides, each failure has a hazard above 0. (In the support it is minus infinity where that fails.) -/
def Finite (D : WatchData ι p) (B : Base) (β : Fin p → ℝ) : Prop := D.InSupport B β ∧ ∀ i ∈ D.failed, 0 < D.haz B β i

lemma Legal.x_pos {D : WatchData ι p} (hD : D.Legal) (i : ι) : 0 < D.x i := (hD.e_nonneg i).trans_lt (hD.e_lt i)

lemma Legal.time_pos {D : WatchData ι p} (hD : D.Legal) (i : ι) : 0 < D.time i := sub_pos.2 (hD.e_lt i)

lemma Legal.time_le {D : WatchData ι p} (hD : D.Legal) (i : ι) : D.time i ≤ D.x i := sub_le_self _ (hD.e_nonneg i)

/-- The data without late entry. -/
def ofAdd (D : AddData ι p) : WatchData ι p := ⟨D.x, fun _ => 0, D.n, D.z, D.failed⟩

lemma ofAdd_legal {D : AddData ι p} (hD : D.Legal) : (ofAdd D).Legal := ⟨fun _ => le_rfl, hD.x_pos, hD.n_pos, hD.some_failed⟩

/-- Without late entry the log-likelihood and the support are those of `AdditiveDefinitions.lean`. -/
lemma ofAdd_same [Fintype ι] (D : AddData ι p) {B : Base} (h0 : B.cum 0 = 0) (β : Fin p → ℝ) :
    (ofAdd D).logLik B β = D.logLik B β ∧ ((ofAdd D).Finite B β ↔ D.Finite B β) := by
  have l : ∀ i, (ofAdd D).loss B β i = D.cum B β i := fun i => by simp [loss, ofAdd, AddData.cum, time, h0]
  refine ⟨by simp only [logLik, AddData.logLik, l]; rfl, ?_⟩
  have s : (ofAdd D).InSupport B β ↔ D.InSupport B β := by
    refine forall_congr' fun i => ?_
    simp [haz, cumAt, ofAdd, AddData.haz, AddData.cum, h0]
  rw [Finite, AddData.Finite, s]; rfl

end WatchData

/-! ## The baselines -/

/-- A Weibull with the shape `s` and the cumulative hazard `t` at the age `xb`: the scale is `xb t ^ (- 1 / s)`. -/
noncomputable def weib (xb s t : ℝ) : Base where
  haz x := t * (s * (x / xb) ^ s / x)
  cum x := t * (x / xb) ^ s

/-- A Gompertz, with the hazard `b e ^ (a x)`, and the cumulative hazard `t` at the age `xb`. The shape `a` is any number; 0 is a constant hazard. -/
noncomputable def gomp (xb a t : ℝ) : Base where
  haz x := if a = 0 then t / xb else t * (a * exp (a * x) / (exp (a * xb) - 1))
  cum x := if a = 0 then t * x / xb else t * ((exp (a * x) - 1) / (exp (a * xb) - 1))

/-- What is used of a baseline: the cumulative hazard starts at 0 and has the hazard, above 0, for its slope. -/
structure Good (B : Base) : Prop where
  cum_zero : B.cum 0 = 0
  cont : ContinuousOn B.cum (Ici 0)
  slope : ∀ x, 0 < x → HasDerivAt B.cum (B.haz x) x
  haz_pos : ∀ x, 0 < x → 0 < B.haz x

/-- The hazard rises, or stays. -/
def Rises (B : Base) : Prop := MonotoneOn B.haz (Ioi 0)

/-- The hazard falls, or stays. -/
def Falls (B : Base) : Prop := AntitoneOn B.haz (Ioi 0)

namespace Good

variable {B : Base} (hB : Good B)
include hB

/-- What is gathered between two ages is the time times a hazard between them. -/
lemma mean {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : ∃ c ∈ Ioo a b, B.cum b - B.cum a = (b - a) * B.haz c := by
  obtain ⟨c, hc, h⟩ := exists_hasDerivAt_eq_slope B.cum B.haz hab (hB.cont.mono fun x hx => ha.trans hx.1) fun x hx => hB.slope x (ha.trans_lt hx.1)
  refine ⟨c, hc, ?_⟩
  rw [h]; field_simp [(sub_pos.2 hab).ne']

lemma cum_lt {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : B.cum a < B.cum b := by
  obtain ⟨c, hc, h⟩ := hB.mean ha hab
  have := mul_pos (sub_pos.2 hab) (hB.haz_pos c (ha.trans_lt hc.1))
  linarith

lemma cum_pos {b : ℝ} (hb : 0 < b) : 0 < B.cum b := by have := hB.cum_lt le_rfl hb; rwa [hB.cum_zero] at this

lemma cum_nonneg {b : ℝ} (hb : 0 ≤ b) : 0 ≤ B.cum b := by
  rcases hb.eq_or_lt with h | h
  · rw [← h, hB.cum_zero]
  · exact (hB.cum_pos h).le

lemma rise_mean (hr : Rises B) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : B.cum b - B.cum a ≤ (b - a) * B.haz b := by
  obtain ⟨c, hc, h⟩ := hB.mean ha hab
  rw [h]
  exact mul_le_mul_of_nonneg_left (hr (mem_Ioi.2 (ha.trans_lt hc.1)) (mem_Ioi.2 (ha.trans_lt hab)) hc.2.le) (sub_pos.2 hab).le

lemma fall_mean (hr : Falls B) {a b : ℝ} (ha : 0 ≤ a) (hab : a < b) : (b - a) * B.haz b ≤ B.cum b - B.cum a := by
  obtain ⟨c, hc, h⟩ := hB.mean ha hab
  rw [h]
  exact mul_le_mul_of_nonneg_left (hr (mem_Ioi.2 (ha.trans_lt hc.1)) (mem_Ioi.2 (ha.trans_lt hab)) hc.2.le) (sub_pos.2 hab).le

/-- Where the hazard rises the cumulative hazard over the age rises. -/
lemma rise_share (hr : Rises B) {a b : ℝ} (ha : 0 < a) (hab : a < b) : b * B.cum a ≤ a * B.cum b := by
  -- up to `a` it gathers at most at the hazard at `a`, and after `a` at least at that
  have h1 := hB.rise_mean hr le_rfl ha
  rw [hB.cum_zero, sub_zero, sub_zero] at h1
  obtain ⟨c, hc, h⟩ := hB.mean ha.le hab
  have h2 : B.haz a ≤ B.haz c := hr (mem_Ioi.2 ha) (mem_Ioi.2 (ha.trans hc.1)) hc.1.le
  have h3 : (b - a) * B.haz a ≤ B.cum b - B.cum a := h ▸ mul_le_mul_of_nonneg_left h2 (sub_pos.2 hab).le
  nlinarith [mul_le_mul_of_nonneg_left h1 (sub_pos.2 hab).le, mul_le_mul_of_nonneg_left h3 ha.le]

end Good

namespace WatchData

variable {D : WatchData ι p} {B : Base}

/-- `c i`: the baseline's hazard at the last age less its mean over the time watched. -/
noncomputable def shift (D : WatchData ι p) (B : Base) (i : ι) : ℝ := B.haz (D.x i) - (B.cum (D.x i) - B.cum (D.e i)) / D.time i

lemma loss_eq (hD : D.Legal) (β : Fin p → ℝ) (i : ι) : D.loss B β i = D.time i * (D.haz B β i - D.shift B i) := by
  have := (hD.time_pos i).ne'
  rw [loss, haz, shift]; field_simp; ring

lemma shift_rise (hD : D.Legal) (hB : Good B) (hr : Rises B) (i : ι) : 0 ≤ D.shift B i ∧ D.shift B i ≤ B.haz (D.x i) := by
  have t := hD.time_pos i
  have h1 := hB.rise_mean hr (hD.e_nonneg i) (hD.e_lt i)
  have h2 := hB.cum_lt (hD.e_nonneg i) (hD.e_lt i)
  constructor
  · rw [shift, sub_nonneg, div_le_iff₀ t, mul_comm]; exact h1
  · rw [shift]; exact sub_le_self _ (div_nonneg (sub_pos.2 h2).le t.le)

lemma shift_fall (hD : D.Legal) (hB : Good B) (hr : Falls B) (i : ι) : D.shift B i ≤ 0 := by
  have t := hD.time_pos i
  have h1 := hB.fall_mean hr (hD.e_nonneg i) (hD.e_lt i)
  rw [shift, sub_nonpos, le_div_iff₀ t, mul_comm]; exact h1

/-- **Lemma 2** of additive_weibull.rst. On the support what the time watched costs a unit is not below 0, for a baseline whose hazard rises or falls. It is the time times
`h - c`, where `0 ≤ c ≤ h₀(x)` if the baseline's hazard rises and `c ≤ 0` if it falls. -/
theorem additive_loss_nonneg (hD : D.Legal) (hB : Good B) {β : Fin p → ℝ} (hs : D.InSupport B β) (i : ι) :
    D.loss B β i = D.time i * (D.haz B β i - D.shift B i) ∧
      (Rises B → 0 ≤ D.loss B β i ∧ 0 ≤ D.shift B i ∧ D.shift B i ≤ B.haz (D.x i)) ∧ (Falls B → 0 ≤ D.loss B β i ∧ D.shift B i ≤ 0) := by
  refine ⟨loss_eq hD β i, fun hr => ⟨?_, shift_rise hD hB hr i⟩, fun hf => ⟨?_, shift_fall hD hB hf i⟩⟩
  · obtain ⟨-, h1, h2⟩ := hs i
    have e : D.loss B β i = D.cumAt B β i (D.x i) - D.cumAt B β i (D.e i) := by rw [loss, cumAt, cumAt, time]; ring
    rcases (hD.e_nonneg i).eq_or_lt with h0 | h0
    · rw [e, ← h0]; simpa [cumAt, hB.cum_zero] using h1
    · have r := hB.rise_share hr h0 (hD.e_lt i)
      have : D.x i * D.cumAt B β i (D.e i) ≤ D.e i * D.cumAt B β i (D.x i) := by rw [cumAt, cumAt]; nlinarith
      rw [e]
      have lt := hD.e_lt i
      -- `x K(e) ≤ e K(x)`, so that `x (K(x) - K(e)) ≥ (x - e) K(x) ≥ 0`
      have : 0 ≤ D.x i * (D.cumAt B β i (D.x i) - D.cumAt B β i (D.e i)) := by nlinarith [mul_nonneg (sub_pos.2 lt).le h1]
      exact nonneg_of_mul_nonneg_right this (hD.x_pos i)
  · rw [loss_eq hD β i]
    exact mul_nonneg (hD.time_pos i).le (by linarith [(hs i).1, shift_fall hD hB hf i])

end WatchData

/-! ## The two baselines are such -/

section weibull

variable {xb s t : ℝ}

lemma weib_good (hx : 0 < xb) (hs : 0 < s) (ht : 0 < t) : Good (weib xb s t) where
  cum_zero := by simp [weib, zero_rpow hs.ne']
  cont := by
    refine ContinuousOn.mul continuousOn_const (ContinuousOn.rpow_const (continuousOn_id.div_const xb) fun x hx' => Or.inr hs.le)
  slope x hx' := by
    have h := ((hasDerivAt_id x).div_const xb).rpow_const (p := s) (Or.inl (div_pos hx' hx).ne')
    refine (h.const_mul t).congr_deriv ?_
    simp only [weib, id]
    rw [rpow_sub_one (div_pos hx' hx).ne']
    field_simp
  haz_pos x hx' := by
    simp only [weib]
    have := rpow_pos_of_pos (div_pos hx' hx) s
    positivity

lemma weib_haz (hx : 0 < xb) {x : ℝ} (hx' : 0 < x) : (weib xb s t).haz x = t * s / xb * (x / xb) ^ (s - 1) := by
  simp only [weib]
  rw [rpow_sub_one (div_pos hx' hx).ne']
  field_simp

lemma weib_rises (hx : 0 < xb) (hs : 1 ≤ s) (ht : 0 < t) : Rises (weib xb s t) := fun a ha b hb hab => by
  rw [weib_haz hx ha, weib_haz hx hb]
  have h0 : (0 : ℝ) < a := ha
  exact mul_le_mul_of_nonneg_left (rpow_le_rpow (by positivity) (by gcongr) (by linarith)) (by positivity)

lemma weib_falls (hx : 0 < xb) (hs : 0 < s) (hs1 : s ≤ 1) (ht : 0 < t) : Falls (weib xb s t) := fun a ha b hb hab => by
  rw [weib_haz hx ha, weib_haz hx hb]
  have h0 : (0 : ℝ) < a := ha
  exact mul_le_mul_of_nonneg_left (rpow_le_rpow_of_nonpos (by positivity) (by gcongr) (by linarith)) (by positivity)

/-- It is the Weibull of `AdditiveDefinitions.lean` with the scale `exp m`, at ages above 0. -/
lemma weib_eq (hx : 0 < xb) (hs : 0 < s) {m : ℝ} {x : ℝ} (hx' : 0 < x) :
    (weib xb s (exp (s * (log xb - m)))).haz x = (Law.weibull.base m s).haz x ∧ (weib xb s (exp (s * (log xb - m)))).cum x = (Law.weibull.base m s).cum x := by
  have e : exp (s * (log xb - m)) * (x / xb) ^ s = exp (s * (log x - m)) := by
    rw [rpow_def_of_pos (div_pos hx' hx), ← exp_add, log_div hx'.ne' hx.ne']; congr 1; ring
  constructor
  · simp only [weib, Law.base, Law.g, Law.J, Law.y]
    rw [← e]; ring
  · simp only [weib, Law.base, Law.G, Law.y, e]

end weibull

section gompertz

variable {xb a t : ℝ}

lemma gomp_denom (hx : 0 < xb) (ha : a ≠ 0) : 0 < a / (exp (a * xb) - 1) := by
  rcases lt_or_gt_of_ne ha with h | h
  · have : exp (a * xb) < 1 := by rw [exp_lt_one_iff]; exact mul_neg_of_neg_of_pos h hx
    exact div_pos_of_neg_of_neg h (by linarith)
  · have : 1 < exp (a * xb) := by rw [one_lt_exp_iff]; positivity
    exact div_pos h (by linarith)

/-- The hazard of the Gompertz as `b e ^ (a x)`. -/
lemma gomp_haz (hx : 0 < xb) (ht : 0 < t) : ∃ b, 0 < b ∧ ∀ x, (gomp xb a t).haz x = b * exp (a * x) := by
  by_cases h : a = 0
  · exact ⟨t / xb, by positivity, fun x => by simp [gomp, h]⟩
  · refine ⟨t * (a / (exp (a * xb) - 1)), mul_pos ht (gomp_denom hx h), fun x => ?_⟩
    simp only [gomp, if_neg h]; ring

lemma gomp_good (hx : 0 < xb) (ht : 0 < t) : Good (gomp xb a t) where
  cum_zero := by by_cases h : a = 0 <;> simp [gomp, h]
  cont := by
    by_cases h : a = 0
    · simp only [gomp, h, if_true]; fun_prop
    · simp only [gomp, h, if_false]; fun_prop
  slope x _ := by
    by_cases h : a = 0
    · simp only [gomp, h, if_true]
      exact (((hasDerivAt_id x).const_mul t).div_const xb).congr_deriv (by simp)
    · simp only [gomp, h, if_false]
      have := ((((((hasDerivAt_id x).const_mul a).exp).sub_const 1).div_const (exp (a * xb) - 1)).const_mul t)
      exact this.congr_deriv (by simp only [id]; ring)
  haz_pos x _ := by obtain ⟨b, hb, h⟩ := gomp_haz (a := a) hx ht; rw [h]; positivity

lemma gomp_rises (hx : 0 < xb) (ha : 0 ≤ a) (ht : 0 < t) : Rises (gomp xb a t) := fun u _ v _ huv => by
  obtain ⟨b, hb, h⟩ := gomp_haz (a := a) hx ht
  rw [h, h]; gcongr

lemma gomp_falls (hx : 0 < xb) (ha : a ≤ 0) (ht : 0 < t) : Falls (gomp xb a t) := fun u _ v _ huv => by
  obtain ⟨b, hb, h⟩ := gomp_haz (a := a) hx ht
  rw [h, h]
  exact mul_le_mul_of_nonneg_left (exp_le_exp.2 (mul_le_mul_of_nonpos_left huv ha)) hb.le

lemma gomp_last (hx : 0 < xb) : (gomp xb a t).cum xb = t := by
  by_cases h : a = 0
  · simp [gomp, h, hx.ne']
  · have : exp (a * xb) - 1 ≠ 0 := sub_ne_zero.2 fun e => (mul_ne_zero h hx.ne') (exp_eq_one_iff _ |>.1 e)
    simp only [gomp, h, if_false, div_self this, mul_one]

end gompertz

end Surpyval.AdditiveWeibullData

#print axioms Surpyval.AdditiveWeibullData.WatchData.additive_loss_nonneg
