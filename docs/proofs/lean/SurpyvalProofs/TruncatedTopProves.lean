import SurpyvalProofs.TruncatedSlopeAtTop
import SurpyvalProofs.TruncatedRegressionsEdgeBest

/-!
# What the end of a climb proves

The last steps of "The end of a climb" in `docs/proofs/truncated.rst`. `one_law_is_enough`: if the flat laws are the only way out and some law has a log-likelihood above `f k₀ + 1.39 λ²`, there is a maximum. `no_highest_point`, the end of
**Lemma E2**: where `T k₀ < -5.4 κ S`, exact failures under a normal law with covariates have no maximum. That the flat laws are the only way out needs no condition there: it is `normal_edge_best_iff`, Theorem 11 (b) of truncated_regressions.rst, whose rows
these are (`flat_row`).
-/

open Real Set Filter Topology MeasureTheory Matrix

namespace Surpyval.TruncatedTopProves

open TruncatedClimbEnd TruncatedClimbRows TruncatedSlopeAtTop TruncatedRegressions

local notation "SeenBy" => TruncatedSlopeAtTop.Seen
local notation "FlatRow" => TruncatedSlopeAtTop.Row

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- **"There is a maximum: one law is enough"** of truncated.rst. `ℓ` is the log-likelihood on the laws `X`; the flat laws, with `height T` theirs, are the only way out: whatever is above all of them is not reached outside of some closed and bounded set.
If `ℓ` is above `f k₀ + 1.39 λ²` somewhere, it has a highest point. -/
theorem one_law_is_enough {X : Type*} [TopologicalSpace X] {ℓ : X → ℝ} (hℓ : Continuous ℓ) {T : ι → Term p} (hT : ∀ i, (T i).Fair) {k₀ : Fin p → ℝ} (h0 : k₀ ∈ Range T) (hB : IsUnit (bendAt T k₀).det) {c : ι → ℝ} (hc : Holds T k₀ c)
    (hA : ∀ i, pull T k₀ * (c i * lever T k₀ i) ≤ 1 / 2) (out : ∀ m t : ℝ, (∀ k ∈ Range T, height T k ≤ m) → m < t → ∃ K : Set X, IsCompact K ∧ ∀ x ∉ K, ℓ x < t) {x₁ : X} (h1 : height T k₀ + 1.39 * pull T k₀ ^ 2 < ℓ x₁) : ∃ x, ∀ y, ℓ y ≤ ℓ x := by
  obtain ⟨-, -, top⟩ := climb_end hT hB hc hA h0
  obtain ⟨K, hK, hout⟩ := out _ _ top h1
  have m1 : x₁ ∈ K := by_contra fun h => lt_irrefl _ (hout x₁ h)
  obtain ⟨x, -, hx⟩ := hK.exists_isMaxOn ⟨x₁, m1⟩ hℓ.continuousOn
  refine ⟨x, fun y => ?_⟩
  by_cases hy : y ∈ K
  · exact hx hy
  · exact (hout y hy).le.trans (hx m1)

/-! ## The rows of Lemma E2 as those of the regressions -/

/-- The window. -/
noncomputable def fromAge : SeenBy → EReal
  | .entry l => l
  | .shut l _ => l
  | .right l => l
  | .left _ => ⊥
noncomputable def toAge : SeenBy → EReal
  | .entry _ => ⊤
  | .shut _ r => r
  | .right _ => ⊤
  | .left r => r

/-- The row of an exact failure at `s`. -/
noncomputable def lineRow (row : FlatRow p) : LineRow := ⟨.at row.s, fromAge row.seen, toAge row.seen, row.n⟩

lemma ages_right (l : ℝ) : ages (l : EReal) ⊤ = Ioi l := by ext v; simp [ages]
lemma ages_shut (l r : ℝ) : ages (l : EReal) r = Ioo l r := by ext v; simp [ages]
lemma ages_left (r : ℝ) : ages ⊥ (r : EReal) = Iio r := by ext v; simp [ages]

lemma expo_flat (η v : ℝ) : expo (η, 0) v = -(η * v) := by simp [expo]

lemma there_right (η l : ℝ) : IntegrableOn (fun v => exp (-(η * v))) (Ioi l) → 0 < η := fun h => by
  by_contra hη
  have hη := not_lt.mp hη
  have c : IntegrableOn (fun _ : ℝ => exp (-(η * l))) (Ioi l) := by
    refine Integrable.mono' h aestronglyMeasurable_const ((ae_restrict_iff' measurableSet_Ioi).mpr (Eventually.of_forall fun v hv => ?_))
    rw [Real.norm_of_nonneg (exp_pos _).le]
    have : l < v := hv
    exact exp_le_exp.mpr (by nlinarith)
  rw [integrableOn_const_iff] at c
  simp [(exp_pos _).ne'] at c

lemma whole_right {η : ℝ} (hη : 0 < η) (l : ℝ) : ∫ y in Ioi l, exp (-(η * y)) = exp (-(η * l)) / η := by
  have := integral_exp_mul_Ioi (a := -η) (by linarith) l
  rw [show (fun y : ℝ => exp (-(η * y))) = fun y => exp (-η * y) from funext fun y => by ring_nf, this, neg_div_neg_eq]; ring_nf

lemma mirror (f : ℝ → ℝ) (r : ℝ) : ∫ y in Iio r, f y = ∫ y in Ioi (-r), f (-y) := by
  rw [← integral_Iic_eq_integral_Iio]; have := integral_comp_neg_Ioi (-r) f; rw [neg_neg] at this; exact this.symm

lemma there_left (η r : ℝ) (h : IntegrableOn (fun v => exp (-(η * v))) (Iio r)) : η < 0 := by
  by_contra hη
  have hη := not_lt.mp hη
  have c : IntegrableOn (fun _ : ℝ => exp (-(η * r))) (Iio r) := by
    refine Integrable.mono' h aestronglyMeasurable_const ((ae_restrict_iff' measurableSet_Iio).mpr (Eventually.of_forall fun v hv => ?_))
    rw [Real.norm_of_nonneg (exp_pos _).le]
    have : v < r := hv
    exact exp_le_exp.mpr (by nlinarith)
  rw [integrableOn_const_iff] at c
  simp [(exp_pos _).ne'] at c

/-- The laws at the edge are those where every term is one. -/
lemma there_iff (row : FlatRow p) (η : ℝ) : (η, (0 : ℝ)) ∈ There (fromAge row.seen) (toAge row.seen) ↔ η ∈ row.term.on := by
  obtain ⟨n, s, w, x⟩ := row
  have right : ∀ l : ℝ, IntegrableOn (fun v => exp (-(η * v))) (Ioi l) ↔ 0 < η := fun l => ⟨there_right η l, fun h => by
    have := integrableOn_exp_mul_Ioi (a := -η) (by linarith) l
    exact this.congr (Eventually.of_forall fun v => by simp only; ring_nf)⟩
  rcases w with l | ⟨l, r⟩ | l | r <;> simp only [There, fromAge, toAge, mem_ofPred_eq, expo_flat, Row.term, termOf]
  · rw [ages_right]; exact right l
  · rw [ages_shut]
    refine ⟨fun _ => mem_univ _, fun _ => ?_⟩
    exact ((Continuous.continuousOn (by fun_prop)).integrableOn_compact (isCompact_Icc (a := l) (b := r))).mono_set Ioo_subset_Icc_self
  · rw [ages_right]; exact right l
  · rw [ages_left]
    refine ⟨there_left η r, fun h => ?_⟩
    have h : η < 0 := h
    have := (integrableOn_exp_mul_Iic (a := -η) (by linarith) r).mono_set Iio_subset_Iic_self
    exact this.congr (Eventually.of_forall fun v => by simp only; ring_nf)

/-- Half of `E v²`. -/
lemma meanSq_flat (w : SeenBy) (η : ℝ) : meanSq (fromAge w) (toAge w) (η, 0) = TruncatedSlopeAtTop.second η w / 2 := by
  have e : ∀ S : Set ℝ, ∫ v in S, v ^ 2 / 2 * exp (-(η * v)) = (∫ v in S, v ^ 2 * exp (-(η * v))) / 2 := fun S => by
    rw [← integral_div]; congr 1; funext v; ring
  rcases w with l | ⟨l, r⟩ | l | r <;> simp only [meanSq, whole, fromAge, toAge, expo_flat, ages_right, ages_shut, ages_left, e, TruncatedSlopeAtTop.second] <;> ring

/-- **A flat law's row is the same in both.** Where the term is one, the terms are equal, and so are the slopes inwards. -/
lemma flat_row (row : FlatRow p) (η : ℝ) (h : η ∈ row.term.on) :
    expo (η, 0) row.s - logWhole (fromAge row.seen) (toAge row.seen) (η, 0) = row.term.φ η ∧ meanSq (fromAge row.seen) (toAge row.seen) (η, 0) - row.s ^ 2 / 2 = pushOf row.s η row.seen := by
  obtain ⟨n, s, w, x⟩ := row
  rw [meanSq_flat]
  have right : ∀ l : ℝ, 0 < η → -(η * s) - log (∫ v in Ioi l, exp (-(η * v))) = log η - (s - l) * η := fun l h => by
    rw [whole_right h, log_div (exp_pos _).ne' h.ne', log_exp]; ring
  rcases w with l | ⟨l, r⟩ | l | r <;> simp only [Row.term, termOf] at h ⊢ <;> simp only [logWhole, whole, fromAge, toAge, expo_flat, ages_right, ages_shut, ages_left]
  · have h : 0 < η := h
    refine ⟨right l h, ?_⟩
    have := second_right h l
    simp only [TruncatedSlopeAtTop.second] at this
    simp only [TruncatedSlopeAtTop.second, pushOf, this]; field_simp; ring
  · refine ⟨?_, by simp only [pushOf]; ring⟩
    simp only [shutTerm, tiltInt, pow_zero, one_mul, mul_neg]
  · exact ⟨right l h, by simp only [pushOf]; ring⟩
  · have h : η < 0 := h
    refine ⟨?_, by simp only [pushOf]; ring⟩
    have e : (fun v : ℝ => exp (-(η * -v))) = fun v => exp (-(-η * v)) := by funext v; ring_nf
    rw [mirror, e, whole_right (by linarith : 0 < -η), log_div (exp_pos _).ne' (by linarith), log_exp]
    simp only [leftTerm]; ring

variable {rows : ι → FlatRow p}

lemma sum_flat {k : Fin p → ℝ} (hk : k ∈ Range fun i => (rows i).term) : normalSum (fun i => lineRow (rows i)) (fun i => (rows i).x) (k, 0) = height (fun i => (rows i).term) k := by
  rw [normalSum_exact fun i => ⟨(rows i).s, rfl⟩]
  refine Finset.sum_congr rfl fun i _ => ?_
  have h := hk i
  rw [row_x] at h
  simp only [row_x, row_n]
  rw [← (flat_row (rows i) _ h).1]; rfl

omit [Fintype ι] in
lemma edge_iff {k : Fin p → ℝ} : EdgeLaw (fun i => lineRow (rows i)) (fun i => (rows i).x) k ↔ k ∈ Range fun i => (rows i).term := by
  constructor
  · intro h i; rw [row_x]; exact (there_iff (rows i) _).mp (h.2 i)
  · intro h; exact ⟨le_rfl, fun i => (there_iff (rows i) _).mpr (by have := h i; rwa [row_x] at this)⟩

/-- **The end of Lemma E2** of truncated.rst. Every row is an exact failure, and a climb of the flat laws ended at `k₀` as `slope_at_top` asks. Where `T k₀ < -5.4 κ S`, no normal law with these covariates has the highest likelihood. -/
theorem no_highest_point [Nonempty ι] (hl : ∀ i, (lineRow (rows i)).Legal) (hn : ∀ i, 0 < (rows i).n) (hf : ∀ i, (rows i).seen.Fits (rows i).s) {n₀ : ℝ} (h0 : 0 < n₀) (h1 : n₀ ≤ 1) (hn₀ : ∀ i, n₀ ≤ (rows i).n) {k₀ : Fin p → ℝ} (hk₀ : k₀ ∈ Range fun i => (rows i).term)
    (hB : IsUnit (bendAt (fun i => (rows i).term) k₀).det) (hA : ∀ i, pull (fun i => (rows i).term) k₀ * (numberOf ((rows i).x ⬝ᵥ k₀) (rows i).seen * lever (fun i => (rows i).term) k₀ i) ≤ 1 / 2)
    {κ : ℝ} (hκ : κ = pull (fun i => (rows i).term) k₀ / √n₀) (hκ' : κ ≤ 1 / 40) (ht : pushAt rows k₀ < -(5.4 * κ * sizeAt rows k₀)) :
    ¬∃ θ, TruncatedRegressions.IsBest normF normDens (fun i => lineRow (rows i)) (fun i => (rows i).x) θ := by
  have hrank : LawFullRank fun i => (rows i).x := fun d hd => by
    have z : bendAt (fun i => (rows i).term) k₀ *ᵥ d = 0 := by
      refine dotProduct_eq_zero_iff.mp fun e => ?_
      rw [dotProduct_comm, bend_form]
      exact Finset.sum_eq_zero fun i _ => by simp only [row_x]; rw [hd i]; ring
    have := congrArg (fun v => (bendAt (fun i => (rows i).term) k₀)⁻¹ *ᵥ v) z
    simpa [mulVec_mulVec, nonsing_inv_mul _ hB] using this
  intro hb
  obtain ⟨-, -, h⟩ := (normal_edge_best_iff hl (fun i => ⟨(rows i).s, rfl⟩) hrank).mp hb
  rcases h with h | ⟨y, hy, rise⟩
  · exact h ⟨k₀, edge_iff.mpr hk₀⟩
  · have my := edge_iff.mp hy.1
    have top : ∀ z ∈ Range fun i => (rows i).term, height (fun i => (rows i).term) z ≤ height (fun i => (rows i).term) y := fun z hz => by
      rw [← sum_flat hz, ← sum_flat my]; exact hy.2 z (edge_iff.mpr hz)
    have low := (slope_at_top hn hf h0 h1 hn₀ hk₀ hB hA hκ hκ' my top).2 ht
    have e : edgeRise (fun i => lineRow (rows i)) (fun i => (rows i).x) y = pushAt rows y := by
      refine Finset.sum_congr rfl fun i _ => ?_
      have h := my i
      rw [row_x] at h
      rw [← (flat_row (rows i) _ h).2]; rfl
    linarith

end Surpyval.TruncatedTopProves

#print axioms Surpyval.TruncatedTopProves.one_law_is_enough
#print axioms Surpyval.TruncatedTopProves.no_highest_point
