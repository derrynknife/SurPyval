import SurpyvalProofs.GrowthEnds

/-!
# Growth models: failures at known times

Theorem 2 of `docs/proofs/growth.rst`. Every event has a known time (`κ` is empty), the systems were watched over any stretches. `GoodStart` is a start better than every process that the model tends to as its shape goes to 0; for `CoxLewis`, and for a power law with a system watched from the time 0, every start is one.
-/

set_option linter.unusedSectionVars false

open Real Set Filter Topology MeasureTheory

namespace Surpyval.GrowthExact

open GrowthMeans GrowthRates GrowthOne GrowthSpans GrowthPeak GrowthEnds FirstPageClimb

variable {ι κ σ : Type*} [Fintype ι] [Fintype κ] [Fintype σ] {K : Kind} {D : History ι κ σ}

/-- What a start has to be better than: the rates `A h` that the model tends to as the shape goes to 0. For `CoxLewis`, and for a power law with a system watched from the time 0 and an event not counted from it, nothing. -/
def GoodStart (K : Kind) (D : History ι κ σ) (c : ℝ) : Prop := K = .cox ∨ (K = .power ∧ (∃ j, D.a j = 0) ∧ NotFrom0 D) ∨ (Late K D ∧ ∀ A, 0 < A → growthLik D K.h A < c)

/-- One best curve, no other place with both slopes 0, and every climb from a good start goes to it. -/
structure OnePeak (K : Kind) (D : History ι κ σ) (A s : ℝ) : Prop where
  best : BestCurve K D A s
  only : ∀ A' s', BestCurve K D A' s' → A' = A ∧ s' = s
  flat : ∀ A' s', 0 < A' → s' ∈ K.shapes → FlatCurve K D A' s' → A' = A ∧ s' = s
  climb : ∀ {lo hi : ℝ}, 0 < lo → ∀ (Q : ℕ → Pl →ₗ[ℝ] Pl) (v : ℕ → Pl), IsClimb (Places K) (lik2 K D) lo hi Q v → v 0 ∈ Places K → GoodStart K D (lik2 K D (v 0)) → Tendsto v atTop (𝓝 !₂[log A, s])

/-- Where the slope of `P` falls a best curve is the one peak. -/
lemma one_peak_of (h : D.Legal) (ht : Timed K D) (fall : StrictAntiOn (slopeP K D) K.shapes) {A s : ℝ} (hb : BestCurve K D A s) : OnePeak K D A s where
  best := hb
  only A' s' hb' := growth_one_best h fall ht hb hb'
  flat A' s' hA hs hf := growth_one_best h fall ht hb (growth_flat_is_best h fall ht hA hs hf)
  climb {lo hi} hlo Q v hv h0 good := by
    obtain ⟨hs, eA, z⟩ := (best_iff_flat h fall ht).1 hb
    rw [eA]
    refine climb_to_flat h ht fall hs z hlo hv h0 fun hK => ?_
    exact near_of_better h ht (good.resolve_left hK)

section
variable [IsEmpty κ] (h : D.Legal)
include h

/-- With failures at known times only the slope of `P` falls strictly. -/
lemma fall_exact : StrictAntiOn (slopeP K D) K.shapes := by
  refine strictAntiOn_of_deriv_neg shapes_convex (fun s hs => (prof_slopes h (Or.inl hs)).2.continuousAt.continuousWithinAt) fun s hs => ?_
  have hs := interior_subset hs
  rw [(prof_slopes h (Or.inl hs)).2.deriv]
  have := mul_pos h.N_pos (vr_pos (z := fun z : ℝ => z) (Wm_ne (K := K) h) (dm_W h (Or.inl hs)) (Wm_spread h))
  unfold bendP vW
  rw [Finset.univ_eq_empty, Finset.sum_empty]; linarith

lemma slope_zero_exact (hl : Late K D) : 0 < slopeP K D 0 ↔ muW K D < Zx K D / D.N := by
  rw [growth_slope_zero h hl, Finset.univ_eq_empty, Finset.sum_empty, add_zero, lt_div_iff₀ h.N_pos]
  constructor <;> intro <;> linarith

lemma miss_exact (ht : Timed K D) : 0 < miss K D h ↔ ∃ i, K.z (D.x i) < top K D h := by
  rw [miss_pos_iff h ht]
  exact or_iff_left fun ⟨k, _⟩ => IsEmpty.false k

end

/-- The mean of `z` over the failures: `z̄` of the page. -/
noncomputable def zbar (K : Kind) (D : History ι κ σ) : ℝ := (∑ i, D.w i * K.z (D.x i)) / ∑ i, D.w i

lemma zbar_eq [IsEmpty κ] : Zx K D / D.N = zbar K D := by
  unfold zbar Zx History.N; rw [Finset.univ_eq_empty (α := κ), Finset.sum_empty, add_zero]

/-- **Theorem 2** of growth.rst, `GoelOkumoto`, `YamadaDelayedS` and `RayleighDefects`: there is a best fit exactly if the failures' mean of `z` is above that of the limiting rate, and it is the one peak. Some failure is after an instant at which a system was first watched, as the page assumes. -/
theorem growth_exact_defects [IsEmpty κ] (h : D.Legal) (ht : Timed K D) (hK : K = .goel ∨ K = .yamada ∨ K = .rayleigh) (hx : ∃ i j, D.a j < D.x i) :
    ((∃ A s, BestCurve K D A s) ↔ muW K D < zbar K D) ∧ ∀ A s, BestCurve K D A s → OnePeak K D A s := by
  have fall := fall_exact (K := K) h
  refine ⟨?_, fun A s hb => one_peak_of h ht fall hb⟩
  have hl : Late K D := fun e => by rcases hK with g | g | g <;> rw [g] at e <;> cases e
  have hc : K ≠ .cox := by rcases hK with g | g | g <;> rw [g] <;> simp
  have m : 0 < miss K D h := by
    rw [miss_exact h ht]
    obtain ⟨i, j, hij⟩ := hx
    refine ⟨i, lt_of_lt_of_le ?_ (Finset.le_sup' (fun j => (span K (D.a j) (D.e j)).hi) (Finset.mem_univ j))⟩
    have := h.a_nonneg j
    rcases hK with g | g | g <;> subst g <;> simp only [Kind.z, span] <;> nlinarith
  rw [best_iff_turns h fall ht, above_iff h fall hc hl, below_iff h fall, slope_zero_exact h hl, zbar_eq]
  exact and_iff_left m

/-- **Theorem 2** of growth.rst, `CrowAMSAA` and `Duane`: there is a best fit exactly if the failures' mean log time is above that of the limiting rate, which is so if some system was watched from the time 0, and some failure is before the last instant watched. -/
theorem growth_exact_power [IsEmpty κ] (h : D.Legal) (ht : ∀ i, 0 < D.x i) :
    ((∃ A s, BestCurve .power D A s) ↔ ((∃ j, D.a j = 0) ∨ muW .power D < zbar .power D) ∧ ∃ i j, D.x i < D.e j) ∧ ∀ A s, BestCurve .power D A s → OnePeak .power D A s := by
  have ht' : Timed .power D := fun i => Or.inl (ht i)
  have fall := fall_exact (K := .power) h
  refine ⟨?_, fun A s hb => one_peak_of h ht' fall hb⟩
  rw [best_iff_turns h fall ht', below_iff h fall, miss_exact h ht']
  refine and_congr ?_ ?_
  · by_cases hj : ∃ j, D.a j = 0
    · obtain ⟨j, hj⟩ := hj
      have : Nonempty ι := by obtain ⟨i | k⟩ := h.some_event; exacts [⟨i⟩, isEmptyElim k]
      exact iff_of_true (above_from0 h hj (Or.inl this)) (Or.inl ⟨j, hj⟩)
    · have hl : Late .power D := fun _ j e => hj ⟨j, e⟩
      rw [above_iff h fall (by simp) hl, slope_zero_exact h hl, zbar_eq]
      exact (or_iff_right hj).symm
  · constructor
    · rintro ⟨i, hi⟩
      obtain ⟨j, -, hj⟩ := (Finset.lt_sup'_iff _).1 hi
      refine ⟨i, j, ?_⟩
      have e0 : 0 < D.e j := (h.a_nonneg j).trans_lt (h.a_lt j)
      exact (log_lt_log_iff (ht i) e0).1 hj
    · rintro ⟨i, j, hij⟩
      exact ⟨i, lt_of_lt_of_le (log_lt_log (ht i) hij) (Finset.le_sup' (fun j => (span .power (D.a j) (D.e j)).hi) (Finset.mem_univ j))⟩

/-- **Theorem 2** of growth.rst, `CoxLewis`: there is a best fit exactly if some failure is after the first instant watched and some before the last. -/
theorem growth_exact_cox [IsEmpty κ] (h : D.Legal) :
    ((∃ A s, BestCurve .cox D A s) ↔ (∃ i j, D.a j < D.x i) ∧ ∃ i j, D.x i < D.e j) ∧ ∀ A s, BestCurve .cox D A s → OnePeak .cox D A s := by
  have ht : Timed .cox D := fun i => Or.inr (Or.inr rfl)
  have fall := fall_exact (K := .cox) h
  refine ⟨?_, fun A s hb => one_peak_of h ht fall hb⟩
  rw [best_iff_turns h fall ht, below_iff h fall, miss_exact h ht, above_cox h fall]
  refine and_congr ?_ ?_
  · rw [Finset.univ_eq_empty (α := κ), Finset.sum_empty, add_zero]
    have low : ∀ i, firstSeen D h ≤ D.x i := fun i => by
      obtain ⟨j, h1, -⟩ := h.x_in i
      exact (Finset.inf'_le _ (Finset.mem_univ j)).trans h1
    have nn := fun i => mul_nonneg (h.w_pos i).le (sub_nonneg.2 (low i))
    constructor
    · intro hp
      obtain ⟨i, -, hi⟩ := Finset.exists_lt_of_sum_lt (f := fun _ => (0:ℝ)) (by simpa using hp)
      have : firstSeen D h < D.x i := by by_contra hc; push Not at hc; rw [le_antisymm hc (low i), sub_self, mul_zero] at hi; exact lt_irrefl _ hi
      obtain ⟨j, -, hj⟩ := (Finset.inf'_lt_iff _).1 this
      exact ⟨i, j, hj⟩
    · rintro ⟨i, j, hij⟩
      exact Finset.sum_pos' (fun i _ => nn i) ⟨i, Finset.mem_univ i, mul_pos (h.w_pos i) (sub_pos.2 ((Finset.inf'_le _ (Finset.mem_univ j)).trans_lt hij))⟩
  · constructor
    · rintro ⟨i, hi⟩
      obtain ⟨j, -, hj⟩ := (Finset.lt_sup'_iff _).1 hi
      exact ⟨i, j, hj⟩
    · rintro ⟨i, j, hij⟩
      exact ⟨i, lt_of_lt_of_le hij (Finset.le_sup' (fun j => (span .cox (D.a j) (D.e j)).hi) (Finset.mem_univ j))⟩

/-- **Theorem 2** of growth.rst, for one system watched from 0 to `T`: the first condition is that the mean time is below `T / 2` for `GoelOkumoto` and `2 T / 3` for `YamadaDelayedS`, and that the mean square of it is below `T² / 2` for `RayleighDefects`. -/
theorem growth_exact_one_system {D : History ι κ Unit} {T : ℝ} (hT : 0 < T) (ha : D.a () = 0) (he : D.e () = T) (hw : 0 < ∑ i, D.w i) :
    (muW .goel D < zbar .goel D ↔ (∑ i, D.w i * D.x i) / ∑ i, D.w i < T / 2) ∧
    (muW .yamada D < zbar .yamada D ↔ (∑ i, D.w i * D.x i) / ∑ i, D.w i < 2 * T / 3) ∧
    (muW .rayleigh D < zbar .rayleigh D ↔ (∑ i, D.w i * D.x i ^ 2) / ∑ i, D.w i < T ^ 2 / 2) := by
  have e1 : ∑ i, D.w i * -D.x i = -∑ i, D.w i * D.x i := by rw [← Finset.sum_neg_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  have e2 : ∑ i, D.w i * (-D.x i ^ 2 / 2) = -(∑ i, D.w i * D.x i ^ 2) / 2 := by rw [← Finset.sum_neg_distrib, Finset.sum_div]; exact Finset.sum_congr rfl fun i _ => by ring
  have hT' := hT.ne'
  unfold muW zbar
  simp only [Fintype.sum_unique, ha, he, Kind.z, Kind.h, mul_one, e1, e2]
  refine ⟨?_, ?_, ?_⟩
  · have a : ∫ t in (0:ℝ)..T, -t = -(T ^ 2 / 2) := by rw [intervalIntegral.integral_neg, integral_id]; ring
    rw [a, intervalIntegral.integral_const, smul_eq_mul, mul_one, sub_zero, neg_div, neg_div, neg_lt_neg_iff, show T ^ 2 / 2 / T = T / 2 by field_simp]
  · have a : ∫ t in (0:ℝ)..T, -t * t = -(T ^ 3 / 3) := by
      have : (fun t : ℝ => -t * t) = fun t => -t ^ 2 := by funext t; ring
      rw [this, intervalIntegral.integral_neg, integral_pow]; norm_num
    rw [a, integral_id, neg_div, neg_div, neg_lt_neg_iff, show T ^ 3 / 3 / ((T ^ 2 - 0 ^ 2) / 2) = 2 * T / 3 by field_simp; ring]
  · have a : ∫ t in (0:ℝ)..T, -t ^ 2 / 2 * t = -(T ^ 4 / 8) := by
      have : (fun t : ℝ => -t ^ 2 / 2 * t) = fun t => -(1 / 2) * t ^ 3 := by funext t; ring
      rw [this, intervalIntegral.integral_const_mul, integral_pow]; norm_num; ring
    rw [a, integral_id, neg_div, show T ^ 4 / 8 / ((T ^ 2 - 0 ^ 2) / 2) = T ^ 2 / 4 by field_simp; ring, neg_div, neg_div, neg_lt_neg_iff, div_right_comm, div_lt_iff₀ two_pos]
    constructor <;> intro <;> linarith

end Surpyval.GrowthExact

#print axioms Surpyval.GrowthExact.growth_exact_defects
#print axioms Surpyval.GrowthExact.growth_exact_power
#print axioms Surpyval.GrowthExact.growth_exact_cox
#print axioms Surpyval.GrowthExact.growth_exact_one_system
