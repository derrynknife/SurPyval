import SurpyvalProofs.AdditiveLinesBest

/-!
# Additive hazards with an Exponential or a Rayleigh baseline: when there is a best answer, in words

Theorems A5 and A13 of `docs/proofs/additive_distributional.rst`, both from Theorem A12 (`additive_line_best_iff`) with nothing held.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveLinesWords

open Surpyval.AdditiveLines Surpyval.AdditiveLinesBest

variable {p : ℕ} {ι : Type*} [Fintype ι] {D : ι → EveryRow p}

/-- A best answer with nothing held. -/
def IsBest (L : Line) (D : ι → EveryRow p) (v : Par p) : Prop := Finite L D v ∧ ∀ w, Finite L D w → logLik L D w ≤ logLik L D v

lemma isBest_iff (L : Line) (v : Par p) : IsBest L D v ↔ IsLineBest L D 0 ⊤ v := by simp [IsBest, IsLineBest]

/-- With nothing held: a best answer exactly if there is no free rise. -/
lemma best_iff (L : Line) (hD : ∀ i, (D i).Legal) : (∃ v, IsBest L D v) ↔ ¬ ∃ d, IsFreeRise L D ⊤ d := by
  simp only [isBest_iff]
  exact additive_line_best_iff L hD ⟨(1, 0), by simp, finite_somewhere L hD⟩

/-- The row's unit was seen alive for a time. -/
def EveryRow.Watched (r : EveryRow p) : Prop := r.e < r.a

/-- The row has a term in the log-likelihood: its unit was seen alive for a time, or was found failed. -/
def EveryRow.HasTerm (r : EveryRow p) : Prop := EveryRow.Watched r ∨ r.known ≠ .running

omit [Fintype ι] in
lemma exp_alive (r : EveryRow p) (d : Par p) : r.alive .exponential d = (r.a - r.e) * (d.1 + d.2 ⬝ᵥ r.z) := by
  simp only [EveryRow.alive, LinearMap.sub_apply, cumAt_apply, Line.G]; ring

lemma ray_alive (r : EveryRow p) (d : Par p) : r.alive .rayleigh d = (r.a - r.e) * (d.1 * (r.a + r.e) / 2 + d.2 ⬝ᵥ r.z) := by
  simp only [EveryRow.alive, LinearMap.sub_apply, cumAt_apply, Line.G]; ring

lemma mul_nonneg_iff_right {t r : ℝ} (ht : 0 < t) : 0 ≤ t * r ↔ 0 ≤ r := by
  constructor
  · intro h; by_contra hn; nlinarith [mul_neg_of_pos_of_neg ht (not_le.1 hn)]
  · exact mul_nonneg ht.le

/-- For an Exponential the limits of a row say that its hazard is not below 0. -/
lemma exp_allows {r : EveryRow p} (h : r.Legal) (d : Par p) : r.Allows .exponential d ↔ 0 ≤ d.1 + d.2 ⬝ᵥ r.z := by
  obtain ⟨-, he, ha, hk⟩ := h
  have hh : ∀ t, hazAt .exponential r.z t d = d.1 + d.2 ⬝ᵥ r.z := fun t => by simp [hazAt_apply, Line.g]
  have hc : ∀ t, cumAt .exponential r.z t d = t * (d.1 + d.2 ⬝ᵥ r.z) := fun t => by simp only [cumAt_apply, Line.G]; ring
  simp only [EveryRow.Allows, hh, hc]
  have ha' := he.trans ha
  cases hr : r.known with
  | failed => exact ⟨fun h => h.2.2, fun h => ⟨mul_nonneg he h, mul_nonneg ha' h, h⟩⟩
  | running => exact ⟨fun h => h.2.2, fun h => ⟨mul_nonneg he h, mul_nonneg ha' h, h⟩⟩
  | foundBy b =>
    rw [hr] at hk
    have hb : 0 ≤ b := ha'.trans (le_of_lt hk)
    exact ⟨fun h => h.2.2.2.1, fun h => ⟨mul_nonneg he h, mul_nonneg ha' h, fun _ => h, h, mul_nonneg hb h⟩⟩

/-- **Theorem A13 (a)** of additive_distributional.rst, exactly when. With an Exponential there is no best answer exactly if some change of `λ` and the
coefficients, `λ` not down, leaves the hazard of every unit that was seen alive for a time, takes from no other, and adds to one that was found failed at its
first look. -/
theorem additive_exponential_none_iff (hD : ∀ i, (D i).Legal) : (¬ ∃ v, IsBest .exponential D v) ↔
    ∃ d : Par p, 0 ≤ d.1 ∧ (∀ i, EveryRow.Watched (D i) → d.1 + d.2 ⬝ᵥ (D i).z = 0) ∧ (∀ i, 0 ≤ d.1 + d.2 ⬝ᵥ (D i).z) ∧
      ∃ i, (∃ b, (D i).known = .foundBy b) ∧ ¬ EveryRow.Watched (D i) ∧ 0 < d.1 + d.2 ⬝ᵥ (D i).z := by
  rw [best_iff _ hD, not_not]
  refine exists_congr fun d => ?_
  constructor
  · rintro ⟨-, ⟨h0, h1⟩, hal, j, hj⟩
    have hw : ∀ i, EveryRow.Watched (D i) → d.1 + d.2 ⬝ᵥ (D i).z = 0 := fun i hi => by
      have := hal i
      rw [exp_alive] at this
      exact (mul_eq_zero.1 this).resolve_left (sub_pos.2 hi).ne'
    have h2 : ∀ i, 0 ≤ d.1 + d.2 ⬝ᵥ (D i).z := fun i => (exp_allows (hD i) d).1 (h1 i)
    refine ⟨h0, hw, h2, j, ?_⟩
    obtain ⟨-, he, ha, hk⟩ := hD j
    unfold EveryRow.dead at hj
    cases hr : (D j).known with
    | failed =>
      rw [hr] at hj hk
      simp only [hazAt_apply, Line.g, mul_one] at hj
      exact absurd (hw j hk) hj.ne'
    | running => rw [hr] at hj; exact absurd hj (lt_irrefl _)
    | foundBy b =>
      rw [hr] at hj hk
      have hb : (D j).a < b := hk
      have h3 : 0 < d.1 + d.2 ⬝ᵥ (D j).z := by
        simp only [LinearMap.sub_apply, cumAt_apply, Line.G] at hj
        refine lt_of_le_of_ne (h2 j) fun h => ?_
        have e : d.1 * b + b * (d.2 ⬝ᵥ (D j).z) - (d.1 * (D j).a + (D j).a * (d.2 ⬝ᵥ (D j).z)) = (b - (D j).a) * (d.1 + d.2 ⬝ᵥ (D j).z) := by ring
        rw [e, ← h, mul_zero] at hj
        exact lt_irrefl _ hj
      exact ⟨⟨b, rfl⟩, fun h => h3.ne' (hw j h), h3⟩
  · rintro ⟨h0, hw, h2, j, ⟨b, hb⟩, hnw, hj⟩
    refine ⟨trivial, ⟨h0, fun i => (exp_allows (hD i) d).2 (h2 i)⟩, fun i => ?_, j, ?_⟩
    · rw [exp_alive]
      by_cases hi : EveryRow.Watched (D i)
      · rw [hw i hi, mul_zero]
      · have : (D i).a = (D i).e := le_antisymm (not_lt.1 hi) (hD i).2.2.1
        rw [this, sub_self, zero_mul]
    · obtain ⟨-, -, -, hk⟩ := hD j
      rw [hb] at hk
      have hk : (D j).a < b := hk
      unfold EveryRow.dead
      rw [hb]
      simp only [LinearMap.sub_apply, cumAt_apply, Line.G]
      have := mul_pos (sub_pos.2 hk) hj
      linarith

/-- **Theorem A13 (a)** of additive_distributional.rst, enough. With an Exponential there is a best answer if every unit found failed was seen alive for a time. -/
theorem additive_exponential_best_if_watched (hD : ∀ i, (D i).Legal) (h : ∀ i, EveryRow.HasTerm (D i) → EveryRow.Watched (D i)) : ∃ v, IsBest .exponential D v := by
  by_contra hno
  obtain ⟨d, -, -, -, i, ⟨b, hb⟩, hi, -⟩ := (additive_exponential_none_iff hD).1 hno
  exact hi (h i (Or.inr (by rw [hb]; simp)))

omit [Fintype ι] in
/-- What a free rise is for a Rayleigh in the rows watched: with `λ` moving, `-λ (a + e) / 2` in each, and every one of them from the start. -/
lemma ray_rise {d : Par p} (hd : IsFreeRise .rayleigh D ⊤ d) {i : ι} (hi : EveryRow.Watched (D i)) :
    d.2 ⬝ᵥ (D i).z = -d.1 * ((D i).a + (D i).e) / 2 ∧ 0 ≤ -(d.1 * (D i).a * (D i).e) := by
  obtain ⟨-, ⟨-, h1⟩, hal, -⟩ := hd
  have h := hal i
  rw [ray_alive] at h
  have h2 := (mul_eq_zero.1 h).resolve_left (sub_pos.2 hi).ne'
  have h3 := (h1 i).2.1
  simp only [cumAt_apply, Line.G] at h3
  have h4 : d.2 ⬝ᵥ (D i).z = -d.1 * ((D i).a + (D i).e) / 2 := by linarith
  refine ⟨h4, ?_⟩
  rw [h4] at h3; nlinarith

/-- **Theorem A13 (b)** of additive_distributional.rst. With a Rayleigh there is a best answer if every row with a term was seen alive for a time, and either one of
those units came late, or no coefficients take from each of them its age `a`. -/
theorem additive_rayleigh_best_if (hD : ∀ i, (D i).Legal) (h : ∀ i, EveryRow.HasTerm (D i) → EveryRow.Watched (D i))
    (h' : (∃ i, EveryRow.HasTerm (D i) ∧ 0 < (D i).e) ∨ ¬ ∃ β : Fin p → ℝ, ∀ i, EveryRow.HasTerm (D i) → β ⬝ᵥ (D i).z = -(D i).a) :
    ∃ v, IsBest .rayleigh D v := by
  rw [best_iff _ hD]
  rintro ⟨d, hd⟩
  have hl : d.1 = 0 := by
    by_contra hne
    have h0 : 0 < d.1 := lt_of_le_of_ne hd.2.1.1 (Ne.symm hne)
    have hstart : ∀ i, EveryRow.HasTerm (D i) → (D i).e = 0 := fun i hi => by
      have h1 := (ray_rise hd (h i hi)).2
      have h2 := (hD i).2.1
      have h3 : 0 < (D i).a := h2.trans_lt (h i hi)
      by_contra hne
      have h4 : 0 < (D i).e := lt_of_le_of_ne h2 (Ne.symm hne)
      have := mul_pos (mul_pos h0 h3) h4
      linarith
    rcases h' with ⟨i, hi, he⟩ | h'
    · exact he.ne' (hstart i hi)
    · refine h' ⟨(2 / d.1) • d.2, fun i hi => ?_⟩
      rw [smul_dotProduct, (ray_rise hd (h i hi)).1, hstart i hi, smul_eq_mul]
      field_simp; ring
  obtain ⟨j, hj⟩ := hd.2.2.2
  have hr : (D j).known ≠ .running := fun h => by rw [dead_running h] at hj; exact lt_irrefl _ hj
  have hz : d.2 ⬝ᵥ (D j).z = 0 := by rw [(ray_rise hd (h j (Or.inr hr))).1, hl]; ring
  unfold EveryRow.dead at hj
  cases hk : (D j).known with
  | failed => rw [hk] at hj; simp [hazAt_apply, hl, hz] at hj
  | running => exact hr hk
  | foundBy b => rw [hk] at hj; simp [cumAt_apply, hl, hz] at hj

/-- **Theorem A13 (c)** of additive_distributional.rst. If numbers `w` that are not below 0 balance the covariates, and that of some failure or unit found failed is
above 0, every best answer has `λ > 0`: it is a member of the model. -/
theorem line_best_is_member (L : Line) {w : ι → ℝ} (hw : ∀ i, 0 ≤ w i) (hbal : ∑ i, w i • (D i).z = 0)
    (hpos : ∃ i, 0 < w i ∧ (D i).known ≠ .running) {v : Par p} (hv : IsBest L D v) : 0 < v.1 := by
  refine lt_of_le_of_ne hv.1.1.1 fun h0 => ?_
  have hh : ∀ z t, hazAt L z t v = v.2 ⬝ᵥ z := fun z t => by simp [hazAt_apply, ← h0]
  have hr : ∀ i, 0 ≤ v.2 ⬝ᵥ (D i).z := fun i => by
    have h1 := (hv.1.1.2 i).2.2
    cases hk : (D i).known with
    | failed => rw [hk] at h1; simpa [hh] using h1
    | running => rw [hk] at h1; simpa [hh] using h1
    | foundBy b => rw [hk] at h1; simpa [hh] using h1.2.1
  have hs : ∑ i, w i * (v.2 ⬝ᵥ (D i).z) = 0 := by
    have := congrArg (fun q => v.2 ⬝ᵥ q) hbal
    simpa [dotProduct_sum, dotProduct_smul] using this
  obtain ⟨j, hj, hjr⟩ := hpos
  have h2 := (Finset.sum_eq_zero_iff_of_nonneg fun i _ => mul_nonneg (hw i) (hr i)).1 hs j (Finset.mem_univ j)
  have h3 : v.2 ⬝ᵥ (D j).z = 0 := (mul_eq_zero.1 h2).resolve_left hj.ne'
  have h4 := hv.1.2 j hjr
  unfold EveryRow.dead at h4
  cases hk : (D j).known with
  | failed => rw [hk] at h4; simp [hh, h3] at h4
  | running => exact hjr hk
  | foundBy b => rw [hk] at h4; simp [cumAt_apply, ← h0, h3] at h4

/-! ## Failures and units still running, watched from the start -/

/-- The data of the first part of the page: failures at known ages and units still running, watched from 0 to an age above 0. -/
def FromStart (D : ι → EveryRow p) : Prop := ∀ i, (D i).e = 0 ∧ 0 < (D i).a ∧ ∀ b, (D i).known ≠ .foundBy b

omit [Fintype ι] in
lemma FromStart.watched (h : FromStart D) (i : ι) : EveryRow.Watched (D i) := by unfold EveryRow.Watched; rw [(h i).1]; exact (h i).2.1

/-- **Theorem A5** of additive_distributional.rst, the Exponential. On failures and units still running, watched from the start, there always is a best answer with
`λ ≥ 0`. (That every peak is one is `line_top_is_best`.) -/
theorem additive_exponential_best_exists (hD : ∀ i, (D i).Legal) (h : FromStart D) : ∃ v, IsBest .exponential D v :=
  additive_exponential_best_if_watched hD fun i _ => h.watched i

/-- **Theorem A5** of additive_distributional.rst, the Rayleigh. On the same data, with a failure, there is a best answer with `λ ≥ 0` exactly if no coefficients take
from every unit its age. -/
theorem additive_rayleigh_best_iff (hD : ∀ i, (D i).Legal) (h : FromStart D) (hf : ∃ i, (D i).known = .failed) :
    (∃ v, IsBest .rayleigh D v) ↔ ¬ ∃ β : Fin p → ℝ, ∀ i, β ⬝ᵥ (D i).z = -(D i).a := by
  constructor
  · rw [best_iff _ hD]
    rintro hno ⟨β, hβ⟩
    refine hno ⟨(2, β), trivial, ⟨by norm_num, fun i => ?_⟩, fun i => ?_, ?_⟩
    · have ha := (h i).2.1
      simp only [EveryRow.Allows, cumAt_apply, hazAt_apply, Line.G, Line.g, hβ, (h i).1]
      refine ⟨by norm_num, by nlinarith, ?_⟩
      cases hk : (D i).known with
      | failed => simp only; linarith
      | running => simp only; linarith
      | foundBy b => exact absurd hk ((h i).2.2 b)
    · rw [ray_alive, hβ, (h i).1]; ring
    · obtain ⟨j, hj⟩ := hf
      refine ⟨j, ?_⟩
      unfold EveryRow.dead
      rw [hj]
      simp only [hazAt_apply, Line.g, hβ]
      linarith [(h j).2.1]
  · intro hno
    exact additive_rayleigh_best_if hD (fun i _ => h.watched i) (Or.inr fun ⟨β, hβ⟩ => hno ⟨β, fun i => hβ i (Or.inl (h.watched i))⟩)

end Surpyval.AdditiveLinesWords

#print axioms Surpyval.AdditiveLinesWords.additive_exponential_none_iff
#print axioms Surpyval.AdditiveLinesWords.additive_exponential_best_if_watched
#print axioms Surpyval.AdditiveLinesWords.additive_rayleigh_best_if
#print axioms Surpyval.AdditiveLinesWords.line_best_is_member
#print axioms Surpyval.AdditiveLinesWords.additive_exponential_best_exists
#print axioms Surpyval.AdditiveLinesWords.additive_rayleigh_best_iff
