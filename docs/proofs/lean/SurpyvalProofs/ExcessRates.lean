import Mathlib

/-!
# `ExcessHazard`: the model, and the rates at given coefficients

The first theorems on `ExcessHazard` of `docs/proofs/additive_distributional.rst`: Lemma E1 (`excess_rate_best`, `excess_rate_zero_iff`, `excess_rate_one`) and Theorem E2
(`excess_settled`, `excess_settled_all`). The hazard of unit `i` in the interval `k` is the population's, `pop i`, and `lam k e ^ (β ⬝ᵥ z i)`, the excess. The time that it was
watched in `k` is `time i k`; `event i` is the interval in which it failed, if it did.

A population rate of 0 at an event is allowed. The page's `n / p` is then infinite; here `Lifts` says it in words.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.ExcessRates

/-! ## One rate -/

section One

variable {ι : Type*} (E : Finset ι) (n q a : ι → ℝ) (T : ℝ)

/-- `sum n log (q + x a) - x T`: what the log-likelihood is in one rate `x`. -/
noncomputable def oneLik (x : ℝ) : ℝ := ∑ i ∈ E, n i * log (q i + x * a i) - x * T

/-- Its slope. -/
noncomputable def oneSlope (x : ℝ) : ℝ := ∑ i ∈ E, n i * a i / (q i + x * a i) - T

/-- It is a number at `x ≥ 0` if each event has a hazard above 0. -/
def OneFinite (x : ℝ) : Prop := 0 ≤ x ∧ ∀ i ∈ E, 0 < q i + x * a i

/-- The slope at a rate of 0 is above 0. An event at which the population's rate is 0 makes it infinite. -/
def Lifts : Prop := (∃ i ∈ E, q i = 0) ∨ 0 < ∑ i ∈ E, n i * a i / q i - T

variable {E n q a T} (hn : ∀ i ∈ E, 0 < n i) (hq : ∀ i ∈ E, 0 ≤ q i) (ha : ∀ i ∈ E, 0 < a i) (hT : 0 < T)

include hq ha in
lemma oneFinite_pos {x : ℝ} (hx : 0 < x) : OneFinite E q a x := ⟨hx.le, fun i hi => add_pos_of_nonneg_of_pos (hq i hi) (mul_pos hx (ha i hi))⟩

lemma oneSlope_zero : oneSlope E n q a T 0 = ∑ i ∈ E, n i * a i / q i - T := by simp [oneSlope]

include hn ha in
/-- It lies below its tangents, and strictly so if there is an event. -/
lemma one_tangent {x y : ℝ} (hx : OneFinite E q a x) (hy : OneFinite E q a y) :
    oneLik E n q a T y ≤ oneLik E n q a T x + oneSlope E n q a T x * (y - x) ∧
      (E.Nonempty → y ≠ x → oneLik E n q a T y < oneLik E n q a T x + oneSlope E n q a T x * (y - x)) := by
  have key : ∀ i ∈ E, n i * log (q i + y * a i) ≤ n i * log (q i + x * a i) + n i * a i / (q i + x * a i) * (y - x) ∧
      (y ≠ x → n i * log (q i + y * a i) < n i * log (q i + x * a i) + n i * a i / (q i + x * a i) * (y - x)) := by
    intro i hi
    have h1 := hx.2 i hi
    have h2 := hy.2 i hi
    have e : (q i + y * a i) / (q i + x * a i) - 1 = a i / (q i + x * a i) * (y - x) := by
      rw [div_sub_one h1.ne', div_mul_eq_mul_div]; congr 1; ring
    have e2 : n i * a i / (q i + x * a i) * (y - x) = n i * (a i / (q i + x * a i) * (y - x)) := by ring
    rw [e2, ← e]
    have e3 : log (q i + y * a i) = log (q i + x * a i) + log ((q i + y * a i) / (q i + x * a i)) := by rw [log_div h2.ne' h1.ne']; ring
    rw [e3, ← mul_add]
    refine ⟨mul_le_mul_of_nonneg_left (by linarith [log_le_sub_one_of_pos (div_pos h2 h1)]) (hn i hi).le, fun hne => ?_⟩
    refine mul_lt_mul_of_pos_left ?_ (hn i hi)
    have : (q i + y * a i) / (q i + x * a i) ≠ 1 := by
      rw [Ne, div_eq_one_iff_eq h1.ne']
      intro h
      exact hne (mul_right_cancel₀ (ha i hi).ne' (by linarith))
    linarith [log_lt_sub_one_of_pos (div_pos h2 h1) this]
  have e : oneLik E n q a T x + oneSlope E n q a T x * (y - x) = ∑ i ∈ E, (n i * log (q i + x * a i) + n i * a i / (q i + x * a i) * (y - x)) - y * T := by
    rw [Finset.sum_add_distrib, ← Finset.sum_mul]; unfold oneLik oneSlope; ring
  rw [e]
  unfold oneLik
  refine ⟨sub_le_sub_right (Finset.sum_le_sum fun i hi => (key i hi).1) _, fun hE hne => sub_lt_sub_right ?_ _⟩
  obtain ⟨i, hi⟩ := hE
  exact Finset.sum_lt_sum (fun i hi => (key i hi).1) ⟨i, hi, (key i hi).2 hne⟩

lemma oneSlope_continuousAt {x : ℝ} (hx : OneFinite E q a x) : ContinuousAt (oneSlope E n q a T) x := by
  unfold oneSlope
  refine ContinuousAt.sub (tendsto_finsetSum _ fun i hi => ?_) continuousAt_const
  exact ContinuousAt.div continuousAt_const (continuous_const.add (continuous_id.mul continuous_const)).continuousAt (hx.2 i hi).ne'

include hn ha hT in
/-- If the slope at 0 is not above 0, the highest value is at 0, and only there. -/
lemma best_at_zero (h : ¬ Lifts E n q a T) (hq : ∀ i ∈ E, 0 ≤ q i) :
    OneFinite E q a 0 ∧ ∀ y, OneFinite E q a y → oneLik E n q a T y ≤ oneLik E n q a T 0 ∧ (y ≠ 0 → oneLik E n q a T y < oneLik E n q a T 0) := by
  have h1 : (∀ i ∈ E, q i ≠ 0) ∧ ∑ i ∈ E, n i * a i / q i - T ≤ 0 := by
    unfold Lifts at h; push Not at h; exact h
  have h0 : OneFinite E q a 0 := ⟨le_rfl, fun i hi => by rw [zero_mul, add_zero]; exact lt_of_le_of_ne (hq i hi) (h1.1 i hi).symm⟩
  refine ⟨h0, fun y hy => ?_⟩
  have h2 := one_tangent (T := T) hn ha h0 hy
  rw [oneSlope_zero, sub_zero] at h2
  have h3 := mul_nonpos_of_nonpos_of_nonneg h1.2 hy.1
  refine ⟨by linarith [h2.1], fun hne => ?_⟩
  rcases E.eq_empty_or_nonempty with rfl | hE
  · have : 0 < y := lt_of_le_of_ne hy.1 (Ne.symm hne)
    simp only [oneLik, Finset.sum_empty, zero_sub, zero_mul, neg_zero]
    linarith [mul_pos this hT]
  · linarith [h2.2 hE hne]

include hn hq ha hT in
/-- If the slope at 0 is above 0, the highest value is at one rate above 0, where the slope is 0, and only there. -/
lemma best_above_zero (h : Lifts E n q a T) :
    ∃ x, 0 < x ∧ oneSlope E n q a T x = 0 ∧ ∀ y, OneFinite E q a y → oneLik E n q a T y ≤ oneLik E n q a T x ∧ (y ≠ x → oneLik E n q a T y < oneLik E n q a T x) := by
  have hE : E.Nonempty := by
    rcases h with ⟨i, hi, -⟩ | h
    · exact ⟨i, hi⟩
    · by_contra hne
      rw [Finset.not_nonempty_iff_eq_empty] at hne
      subst hne
      simp at h; linarith
  -- a rate at which the slope is above 0
  have h1 : ∃ x, 0 < x ∧ 0 < oneSlope E n q a T x := by
    by_cases h0 : ∃ i ∈ E, q i = 0
    · obtain ⟨j, hj, hj0⟩ := h0
      refine ⟨n j / (2 * T), div_pos (hn j hj) (by linarith), ?_⟩
      have hx : 0 < n j / (2 * T) := div_pos (hn j hj) (by linarith)
      have h2 : n j * a j / (q j + n j / (2 * T) * a j) = 2 * T := by
        have := (hn j hj).ne'; have := (ha j hj).ne'
        rw [hj0, zero_add]; field_simp
      have h3 := Finset.single_le_sum (f := fun i => n i * a i / (q i + n j / (2 * T) * a i))
        (fun i hi => div_nonneg (mul_nonneg (hn i hi).le (ha i hi).le) ((oneFinite_pos hq ha hx).2 i hi).le) hj
      rw [h2] at h3
      unfold oneSlope; linarith
    · have h2 : 0 < ∑ i ∈ E, n i * a i / q i - T := h.resolve_left h0
      push Not at h0
      have hf : OneFinite E q a 0 := ⟨le_rfl, fun i hi => by rw [zero_mul, add_zero]; exact lt_of_le_of_ne (hq i hi) (h0 i hi).symm⟩
      have h3 := (oneSlope_continuousAt (n := n) (T := T) hf).tendsto.eventually_const_lt (by rw [oneSlope_zero]; exact h2)
      obtain ⟨x, hx, hx0⟩ := ((h3.filter_mono nhdsWithin_le_nhds).and (self_mem_nhdsWithin : Ioi (0 : ℝ) ∈ 𝓝[>] 0)).exists
      exact ⟨x, hx0, hx⟩
  obtain ⟨x1, hx1, hs1⟩ := h1
  -- one at which it is below 0
  set N := ∑ i ∈ E, n i with hN
  have hN0 : 0 < N := Finset.sum_pos hn hE
  have h2 : ∀ x, 0 < x → oneSlope E n q a T x ≤ N / x - T := by
    intro x hx
    unfold oneSlope
    rw [hN, Finset.sum_div]
    refine sub_le_sub_right (Finset.sum_le_sum fun i hi => ?_) _
    rw [div_le_div_iff₀ ((oneFinite_pos hq ha hx).2 i hi) hx]
    nlinarith [mul_nonneg (hn i hi).le (hq i hi)]
  set x2 := max x1 (2 * N / T) with hx2
  have hx20 : 0 < x2 := hx1.trans_le (le_max_left _ _)
  have hs2 : oneSlope E n q a T x2 < 0 := by
    have h3 := h2 x2 hx20
    have h4 : N / x2 ≤ T / 2 := by
      rw [div_le_iff₀ hx20]
      have := le_max_right x1 (2 * N / T)
      rw [div_le_iff₀ hT] at this; linarith
    linarith
  have hcont : ContinuousOn (oneSlope E n q a T) (Icc x1 x2) := fun x hx => (oneSlope_continuousAt (oneFinite_pos hq ha (hx1.trans_le hx.1))).continuousWithinAt
  obtain ⟨x, hx, hx0⟩ := intermediate_value_Icc' (le_max_left _ _) hcont ⟨hs2.le, hs1.le⟩
  have hxp : 0 < x := hx1.trans_le hx.1
  refine ⟨x, hxp, hx0, fun y hy => ?_⟩
  have h5 := one_tangent (T := T) hn ha (oneFinite_pos hq ha hxp) hy
  rw [hx0, zero_mul, add_zero] at h5
  exact ⟨h5.1, h5.2 hE⟩

include hn hq ha hT in
/-- There is one best rate, and only one. It is 0 exactly if the slope at 0 is not above 0. -/
lemma one_rate : ∃ x, OneFinite E q a x ∧ (∀ y, OneFinite E q a y → oneLik E n q a T y ≤ oneLik E n q a T x ∧ (y ≠ x → oneLik E n q a T y < oneLik E n q a T x)) ∧
    (x = 0 ↔ ¬ Lifts E n q a T) := by
  by_cases h : Lifts E n q a T
  · obtain ⟨x, hx, -, h1⟩ := best_above_zero hn hq ha hT h
    exact ⟨x, oneFinite_pos hq ha hx, h1, fun e => absurd e hx.ne', fun h' => absurd h h'⟩
  · obtain ⟨h0, h1⟩ := best_at_zero hn ha hT h hq
    exact ⟨0, h0, h1, fun _ => h, fun _ => rfl⟩

end One

/-! ## The data and the model -/

/-- The data of `ExcessHazard`. -/
structure ExData (ι κ : Type*) (p : ℕ) where
  /-- the weights -/
  n : ι → ℝ
  /-- the covariates -/
  z : ι → Fin p → ℝ
  /-- the time that unit `i` was watched in the interval `k` -/
  time : ι → κ → ℝ
  /-- the interval in which it failed, if it did -/
  event : ι → Option κ
  /-- the population's hazard at its event -/
  pop : ι → ℝ

variable {ι κ : Type*} [Fintype ι] {p : ℕ}

/-- The data make sense, some unit was watched in each interval, and each unit that failed was watched for a time in the interval of its failure. -/
structure ExData.Legal (D : ExData ι κ p) : Prop where
  n_pos : ∀ i, 0 < D.n i
  time_nonneg : ∀ i k, 0 ≤ D.time i k
  pop_nonneg : ∀ i, 0 ≤ D.pop i
  watched : ∀ k, ∃ i, 0 < D.time i k
  own : ∀ i k, D.event i = some k → 0 < D.time i k

open Classical in
/-- The units that failed in the interval `k`. -/
noncomputable def ExData.events (D : ExData ι κ p) (k : κ) : Finset ι := Finset.univ.filter fun i => D.event i = some k

lemma mem_events {D : ExData ι κ p} {k : κ} {i : ι} : i ∈ D.events k ↔ D.event i = some k := by classical simp [ExData.events]

/-- `r_i = e ^ (β ⬝ᵥ z_i)`. -/
noncomputable def ExData.r (D : ExData ι κ p) (β : Fin p → ℝ) (i : ι) : ℝ := exp (β ⬝ᵥ D.z i)

/-- What the interval `k` adds to the log-likelihood. -/
noncomputable def ExData.partLik (D : ExData ι κ p) (k : κ) (lam : ℝ) (β : Fin p → ℝ) : ℝ :=
  ∑ i ∈ D.events k, D.n i * log (D.pop i + lam * D.r β i) - lam * ∑ i, D.n i * D.time i k * D.r β i

/-- The log-likelihood, but for a constant (what the population's hazard takes from units while they were watched). -/
noncomputable def ExData.logLik [Fintype κ] (D : ExData ι κ p) (lam : κ → ℝ) (β : Fin p → ℝ) : ℝ := ∑ k, D.partLik k (lam k) β

/-- No rate is below 0, and each unit that failed has a hazard above 0 at its event: the log-likelihood is a number. -/
def ExData.PartFinite (D : ExData ι κ p) (k : κ) (lam : ℝ) (β : Fin p → ℝ) : Prop := 0 ≤ lam ∧ ∀ i ∈ D.events k, 0 < D.pop i + lam * D.r β i

def ExData.Finite (D : ExData ι κ p) (lam : κ → ℝ) (β : Fin p → ℝ) : Prop := ∀ k, D.PartFinite k (lam k) β

/-- A best answer. -/
def IsExBest [Fintype κ] (D : ExData ι κ p) (lam : κ → ℝ) (β : Fin p → ℝ) : Prop :=
  D.Finite lam β ∧ ∀ lam' β', D.Finite lam' β' → D.logLik lam' β' ≤ D.logLik lam β

/-- `σ_k(β) > 0`: the slope of the interval's part at a rate of 0 is above 0 (or infinite, at an event with a population rate of 0). -/
def ExData.Up (D : ExData ι κ p) (k : κ) (β : Fin p → ℝ) : Prop :=
  Lifts (D.events k) D.n D.pop (D.r β) (∑ i, D.n i * D.time i k * D.r β i)

variable {D : ExData ι κ p}

omit [Fintype ι] in
lemma r_pos (β : Fin p → ℝ) (i : ι) : 0 < D.r β i := exp_pos _

lemma partLik_one (k : κ) (lam : ℝ) (β : Fin p → ℝ) :
    D.partLik k lam β = oneLik (D.events k) D.n D.pop (D.r β) (∑ i, D.n i * D.time i k * D.r β i) lam := rfl

lemma total_pos (hD : D.Legal) (k : κ) (β : Fin p → ℝ) : 0 < ∑ i, D.n i * D.time i k * D.r β i := by
  obtain ⟨j, hj⟩ := hD.watched k
  exact Finset.sum_pos' (fun i _ => mul_nonneg (mul_nonneg (hD.n_pos i).le (hD.time_nonneg i k)) (r_pos β i).le)
    ⟨j, Finset.mem_univ j, mul_pos (mul_pos (hD.n_pos j) hj) (r_pos β j)⟩

/-- **Lemma E1** of additive_distributional.rst. At any coefficients an interval's part is concave in its rate, and there is one best rate, and only one: it is 0 exactly
if the slope at 0 is not above 0. -/
theorem excess_rate_best (hD : D.Legal) (k : κ) (β : Fin p → ℝ) :
    ConcaveOn ℝ {lam | D.PartFinite k lam β} (fun lam => D.partLik k lam β) ∧
    ∃ lam, D.PartFinite k lam β ∧ (∀ lam', D.PartFinite k lam' β → D.partLik k lam' β ≤ D.partLik k lam β ∧ (lam' ≠ lam → D.partLik k lam' β < D.partLik k lam β)) ∧
      (lam = 0 ↔ ¬ D.Up k β) := by
  constructor
  · have hc : Convex ℝ {lam | D.PartFinite k lam β} := by
      intro x hx y hy a b ha hb hab
      refine ⟨add_nonneg (mul_nonneg ha hx.1) (mul_nonneg hb hy.1), fun i hi => ?_⟩
      have := convex_Ioi (0 : ℝ) (mem_Ioi.2 (hx.2 i hi)) (mem_Ioi.2 (hy.2 i hi)) ha hb hab
      simp only [smul_eq_mul, mem_Ioi] at this ⊢
      have e : D.pop i = a * D.pop i + b * D.pop i := by rw [← add_mul, hab, one_mul]
      rw [e]; linarith
    refine ⟨hc, fun x hx y hy a b ha hb hab => ?_⟩
    have hz := hc hx hy ha hb hab
    have h1 := (one_tangent (T := ∑ i, D.n i * D.time i k * D.r β i) (fun i _ => hD.n_pos i) (fun i _ => r_pos β i) hz hx).1
    have h2 := (one_tangent (T := ∑ i, D.n i * D.time i k * D.r β i) (fun i _ => hD.n_pos i) (fun i _ => r_pos β i) hz hy).1
    simp only [partLik_one, smul_eq_mul] at h1 h2 ⊢
    have h3 := add_le_add (mul_le_mul_of_nonneg_left h1 ha) (mul_le_mul_of_nonneg_left h2 hb)
    refine h3.trans (le_of_eq ?_)
    linear_combination (oneLik (D.events k) D.n D.pop (D.r β) (∑ i, D.n i * D.time i k * D.r β i) (a * x + b * y) -
      oneSlope (D.events k) D.n D.pop (D.r β) (∑ i, D.n i * D.time i k * D.r β i) (a * x + b * y) * (a * x + b * y)) * hab
  · exact one_rate (fun i _ => hD.n_pos i) (fun i _ => hD.pop_nonneg i) (fun i _ => r_pos β i) (total_pos hD k β)

/-! ## Theorem E2 -/

/-- The slope at 0 of the units with the covariates `ζ` alone, `σ_k^ζ`. -/
noncomputable def ExData.slopeAt [DecidableEq (Fin p → ℝ)] (D : ExData ι κ p) (k : κ) (ζ : Fin p → ℝ) : ℝ :=
  ∑ i ∈ D.events k with D.z i = ζ, D.n i / D.pop i - ∑ i with D.z i = ζ, D.n i * D.time i k

/-- An interval is *settled*: no event of it has a population rate of 0, and for every distinct row of the covariates the page's sum over the events is not above that
over the time watched. -/
def ExData.Settled [DecidableEq (Fin p → ℝ)] (D : ExData ι κ p) (k : κ) : Prop := (∀ i ∈ D.events k, D.pop i ≠ 0) ∧ ∀ ζ, D.slopeAt k ζ ≤ 0

variable [DecidableEq (Fin p → ℝ)]

/-- The slope at 0 is the sum over the distinct rows of the covariates. -/
lemma slope_rows (D : ExData ι κ p) (k : κ) (β : Fin p → ℝ) :
    ∑ i ∈ D.events k, D.n i * D.r β i / D.pop i - ∑ i, D.n i * D.time i k * D.r β i = ∑ ζ ∈ Finset.univ.image D.z, exp (β ⬝ᵥ ζ) * D.slopeAt k ζ := by
  have h1 : ∑ i ∈ D.events k, D.n i * D.r β i / D.pop i = ∑ ζ ∈ Finset.univ.image D.z, ∑ i ∈ D.events k with D.z i = ζ, D.n i * D.r β i / D.pop i :=
    (Finset.sum_fiberwise_of_maps_to (fun i _ => Finset.mem_image_of_mem _ (Finset.mem_univ i)) _).symm
  have h2 : ∑ i, D.n i * D.time i k * D.r β i = ∑ ζ ∈ Finset.univ.image D.z, ∑ i with D.z i = ζ, D.n i * D.time i k * D.r β i :=
    (Finset.sum_fiberwise_of_maps_to (fun i _ => Finset.mem_image_of_mem _ (Finset.mem_univ i)) _).symm
  rw [h1, h2, ← Finset.sum_sub_distrib]
  refine Finset.sum_congr rfl fun ζ _ => ?_
  rw [ExData.slopeAt, mul_sub, Finset.mul_sum, Finset.mul_sum]
  congr 1
  · refine Finset.sum_congr rfl fun i hi => ?_
    rw [ExData.r, (Finset.mem_filter.1 hi).2]; ring
  · refine Finset.sum_congr rfl fun i hi => ?_
    rw [ExData.r, (Finset.mem_filter.1 hi).2]; ring

/-- **Theorem E2** of additive_distributional.rst. In a settled interval a rate of 0 is best at every coefficient, and no other is as good. -/
theorem excess_settled (hD : D.Legal) {k : κ} (hs : D.Settled k) (β : Fin p → ℝ) :
    D.PartFinite k 0 β ∧ ∀ lam, D.PartFinite k lam β → D.partLik k lam β ≤ D.partLik k 0 β ∧ (lam ≠ 0 → D.partLik k lam β < D.partLik k 0 β) := by
  refine best_at_zero (fun i _ => hD.n_pos i) (fun i _ => r_pos β i) (total_pos hD k β) ?_ fun i _ => hD.pop_nonneg i
  rintro (⟨i, hi, h0⟩ | h)
  · exact hs.1 i hi h0
  · rw [slope_rows] at h
    exact absurd h (not_lt.2 (Finset.sum_nonpos fun ζ _ => mul_nonpos_of_nonneg_of_nonpos (exp_pos _).le (hs.2 ζ)))

/-- **Theorem E2** of additive_distributional.rst, every interval. If all intervals are settled, no excess anywhere is best, with any coefficients, which have no effect on
the log-likelihood. -/
theorem excess_settled_all [Fintype κ] (hD : D.Legal) (hs : ∀ k, D.Settled k) :
    (∀ β, IsExBest D 0 β) ∧ (∀ β β', D.logLik 0 β = D.logLik 0 β') ∧ ∀ lam β, IsExBest D lam β → lam = 0 := by
  have hconst : ∀ β β', D.logLik 0 β = D.logLik 0 β' := fun β β' => by simp [ExData.logLik, ExData.partLik]
  have hle : ∀ lam β, D.Finite lam β → D.logLik lam β ≤ D.logLik 0 β := fun lam β hf =>
    Finset.sum_le_sum fun k _ => ((excess_settled hD (hs k) β).2 (lam k) (hf k)).1
  refine ⟨fun β => ⟨fun k => (excess_settled hD (hs k) β).1, fun lam' β' hf => (hle lam' β' hf).trans_eq (hconst β' β)⟩, hconst, fun lam β hb => ?_⟩
  by_contra hne
  obtain ⟨k, hk⟩ := Function.ne_iff.1 hne
  have h1 : D.logLik lam β < D.logLik 0 β := Finset.sum_lt_sum (fun k _ => ((excess_settled hD (hs k) β).2 (lam k) (hb.1 k)).1)
    ⟨k, Finset.mem_univ k, ((excess_settled hD (hs k) β).2 (lam k) (hb.1 k)).2 hk⟩
  exact absurd (hb.2 0 β fun k => (excess_settled hD (hs k) β).1) (not_le.2 h1)

end Surpyval.ExcessRates

#print axioms Surpyval.ExcessRates.excess_rate_best
#print axioms Surpyval.ExcessRates.excess_settled
#print axioms Surpyval.ExcessRates.excess_settled_all
