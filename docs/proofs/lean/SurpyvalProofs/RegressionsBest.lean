import SurpyvalProofs.RegressionsLine

/-!
# Regressions whose law sits on a line: when there is a best answer, and one only

Theorems 1, 2, 3, 5 and 6 of `docs/proofs/regressions.rst`, for any law of `RegressionsLaw.lean`, any rows without truncation, weights and any number of covariates. The models of the page are tied to them in `RegressionsModels.lean`.
-/

open Real Set Filter Topology

namespace Surpyval.RegressionsBest

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine

variable {ι : Type*} [Fintype ι] {p : ℕ} {D : ι → SeenRow p} {L : Law}

/-- The places at which the likelihood makes sense: `b > 0`, or any `b` if all units were only looked at. -/
def Dom (D : ι → SeenRow p) : Set (Fin (p + 2) → ℝ) := {θ | (∃ i, (D i).Ended) → 0 < θ 0}

/-- `θ` is a highest point of `ℓ` on `b > 0`. -/
def IsLineBest (L : Law) (D : ι → SeenRow p) (θ : Fin (p + 2) → ℝ) : Prop := 0 < θ 0 ∧ ∀ θ', 0 < θ' 0 → lik L D θ' ≤ lik L D θ

/-! ## Concave, and strictly -/

omit [Fintype ι] in
lemma determine_of_no_way_out (hno : ¬ ∃ h, WayOut D h) {h : Fin (p + 2) → ℝ} (hs : ∀ i, Still h (D i)) : h = 0 := by
  have ag : ∀ h : Fin (p + 2) → ℝ, (∀ i, Still h (D i)) → ∀ i, (D i).AgreesWith h := fun h hs i => by
    have := hs i
    unfold Still at this; unfold SeenRow.AgreesWith
    cases hr : (D i).seen <;> simp only [hr] at this ⊢
    exacts [this.1, this.le, this.ge, ⟨this.1.le, this.2.ge⟩]
  by_contra hne
  rcases le_total 0 (h 0) with h0 | h0
  · exact hno ⟨h, hne, h0, ag h hs⟩
  · refine hno ⟨-h, neg_ne_zero.2 hne, by simpa using h0, ag (-h) fun i => ?_⟩
    have := hs i
    unfold Still at this ⊢
    cases hr : (D i).seen <;> simp only [hr, odds_neg, Pi.neg_apply, neg_eq_zero] at this ⊢ <;> exact this

lemma lik_mean (hD : ∀ i, (D i).Legal) {θ θ' : Fin (p + 2) → ℝ} (h0 : θ ∈ Dom D) (h1 : θ' ∈ Dom D) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) (hab : a + b = 1) :
    a * lik L D θ + b * lik L D θ' ≤ lik L D (a • θ + b • θ') ∧ ((¬ ∀ i, Still (θ' - θ) (D i)) → a * lik L D θ + b * lik L D θ' < lik L D (a • θ + b • θ')) := by
  have e : a * lik L D θ + b * lik L D θ' = ∑ i, (D i).n * (a * rowVal L (D i) θ + b * rowVal L (D i) θ') := by
    rw [lik, lik, Finset.mul_sum, Finset.mul_sum, ← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  have m := fun i => RegressionsLine.row_mean L (hD i) (fun h => h0 ⟨i, h⟩) (fun h => h1 ⟨i, h⟩) ha hb hab
  rw [e]
  refine ⟨Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (m i).1 (hD i).1.le, fun hne => ?_⟩
  push Not at hne
  obtain ⟨j, hj⟩ := hne
  exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (m i).1 (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ((m j).2 hj) (hD j).1⟩

omit [Fintype ι] in
lemma dom_convex : Convex ℝ (Dom D) := by
  refine convex_iff_forall_pos.2 fun θ hθ θ' hθ' a b ha hb _ hE => ?_
  have := mul_pos ha (hθ hE); have := mul_pos hb (hθ' hE)
  simp only [Pi.add_apply, Pi.smul_apply, smul_eq_mul]; linarith

/-- **Theorem 2** of regressions.rst, first sentence: the log-likelihood is concave. -/
theorem line_concave (hD : ∀ i, (D i).Legal) : ConcaveOn ℝ (Dom D) (lik L D) :=
  concaveOn_iff_forall_pos.2 ⟨dom_convex, fun _ h0 _ h1 _ _ ha hb hab => by simpa using (lik_mean hD h0 h1 ha hb hab).1⟩

/-- Strictly, on any convex set of places of which no two are the same to every row. -/
lemma strict_on (hD : ∀ i, (D i).Legal) {C : Set (Fin (p + 2) → ℝ)} (hC : Convex ℝ C) (hdom : C ⊆ Dom D) (hd : ∀ θ ∈ C, ∀ θ' ∈ C, (∀ i, Still (θ' - θ) (D i)) → θ = θ') : StrictConcaveOn ℝ C (lik L D) :=
  ⟨hC, fun θ h0 θ' h1 hne a b ha hb hab => by simpa using (lik_mean hD (hdom h0) (hdom h1) ha hb hab).2 fun hs => hne (hd θ h0 θ' h1 hs)⟩

/-- **Theorem 2**: with no way out it is strictly concave. -/
theorem line_strictConcave (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) : StrictConcaveOn ℝ (Dom D) (lik L D) :=
  strict_on hD dom_convex subset_rfl fun _ _ _ _ hs => (sub_eq_zero.1 (determine_of_no_way_out hno hs)).symm

omit [Fintype ι] in
lemma right_subset : {θ : Fin (p + 2) → ℝ | 0 < θ 0} ⊆ Dom D := fun _ h _ => h

lemma right_convex : Convex ℝ {θ : Fin (p + 2) → ℝ | 0 < θ 0} := (convex_Ioi (0 : ℝ)).linear_preimage (LinearMap.proj 0 : (Fin (p + 2) → ℝ) →ₗ[ℝ] ℝ)

/-- **Theorem 2**: the highest point is the only one. -/
theorem line_one_best (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {θ θ' : Fin (p + 2) → ℝ} (h : IsLineBest L D θ) (h' : IsLineBest L D θ') : θ = θ' :=
  ((line_strictConcave hD hno).subset right_subset right_convex).eq_of_isMaxOn (fun x hx => h.2 x hx) (fun x hx => h'.2 x hx) h.1 h'.1

/-- A strictly concave function is below its value at a place where it has the slope 0 along the way. -/
lemma below_flat {E : Type*} [AddCommGroup E] [Module ℝ E] {C : Set E} {f : E → ℝ} (hf : StrictConcaveOn ℝ C f) {x y : E} (hx : x ∈ C) (hy : y ∈ C) (hne : y ≠ x) {m : ℝ}
    (hd : HasDerivAt (fun t : ℝ => f (x + t • (y - x))) m 0) : f y < f x + m := by
  have key : ∀ t : ℝ, 0 < t → t < 1 → f x + t * (f y - f x) < f (x + t • (y - x)) := fun t h0 h1 => by
    have := hf.2 hx hy (Ne.symm hne) (show 0 < 1 - t by linarith) h0 (by ring)
    have e : (1 - t) • x + t • y = x + t • (y - x) := by module
    rw [e] at this; simp only [smul_eq_mul] at this; linarith
  -- the slope from halfway is at most that at the start, and the way from halfway to `y` is strictly below
  have half := key (1 / 2) (by norm_num) (by norm_num)
  have h2 : f (x + (1 / 2 : ℝ) • (y - x)) - f x ≤ 1 / 2 * m := by
    have mem : x + (1 / 2 : ℝ) • (y - x) ∈ C := by
      have := hf.1 hx hy (show (0 : ℝ) ≤ 1 / 2 by norm_num) (show (0 : ℝ) ≤ 1 / 2 by norm_num) (by norm_num)
      have e : (1 / 2 : ℝ) • x + (1 / 2 : ℝ) • y = x + (1 / 2 : ℝ) • (y - x) := by module
      rwa [e] at this
    have h3 : Tendsto (fun t : ℝ => t⁻¹ * (f (x + t • (y - x)) - f x)) (𝓝[>] 0) (𝓝 m) := by
      have := hd.tendsto_slope_zero_right
      simpa using this
    have h4 : ∀ᶠ t : ℝ in 𝓝[>] 0, 2 * (f (x + (1 / 2 : ℝ) • (y - x)) - f x) ≤ t⁻¹ * (f (x + t • (y - x)) - f x) := by
      filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 / 2 by norm_num)] with t ht
      have := hf.concaveOn.2 hx mem (show 0 ≤ 1 - 2 * t by linarith [ht.2]) (show 0 ≤ 2 * t by linarith [ht.1]) (by ring)
      have e : (1 - 2 * t) • x + (2 * t) • (x + (1 / 2 : ℝ) • (y - x)) = x + t • (y - x) := by module
      rw [e] at this; simp only [smul_eq_mul] at this
      rw [inv_mul_eq_div, le_div_iff₀ ht.1]; linarith
    have := ge_of_tendsto h3 h4; linarith
  linarith

/-- **Theorem 2**: and it is the only point whose slope is zero. Where the slope is 0 along every line, `ℓ` is higher than anywhere else. -/
theorem line_flat_best (hD : ∀ i, (D i).Legal) (hno : ¬ ∃ h, WayOut D h) {θ θ' : Fin (p + 2) → ℝ} (h0 : 0 < θ 0) (hs : ∀ h : Fin (p + 2) → ℝ, HasDerivAt (fun t : ℝ => lik L D (θ + t • h)) 0 0) (h1 : 0 < θ' 0) (hne : θ' ≠ θ) :
    lik L D θ' < lik L D θ := by
  have := below_flat (line_strictConcave hD hno) (right_subset h0) (right_subset h1) hne (hs (θ' - θ)); linarith

/-! ## Theorem 1 -/

/-- Along a way out no row falls. -/
lemma way_out_up (hD : ∀ i, (D i).Legal) {h θ : Fin (p + 2) → ℝ} (hw : WayOut D h) (h0 : θ ∈ Dom D) :
    lik L D θ ≤ lik L D (θ + h) ∧ ((¬ ∀ i, Still h (D i)) → lik L D θ < lik L D (θ + h)) := by
  have m := fun i => row_along L (hD i) (θ := θ) (fun hi => h0 ⟨i, hi⟩) (fun _ => hw.2.1) (hw.2.2 i)
  refine ⟨Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (m i).1 (hD i).1.le, fun hne => ?_⟩
  push Not at hne
  obtain ⟨j, hj⟩ := hne
  exact Finset.sum_lt_sum (fun i _ => mul_le_mul_of_nonneg_left (m i).1 (hD i).1.le) ⟨j, Finset.mem_univ j, mul_lt_mul_of_pos_left ((m j).2 hj) (hD j).1⟩

omit [Fintype ι] in
/-- A direction with `s = 0` that changes nothing is 0, by (R). -/
lemma zero_of_still (hR : Ranked D) [Nonempty ι] {h : Fin (p + 2) → ℝ} (h0 : h 0 = 0) (hs : ∀ i, Still h (D i)) : h = 0 := by
  have key : ∀ i, (fun j : Fin p => h j.succ.succ) ⬝ᵥ (D i).z = -h 1 := fun i => by
    have := hs i
    unfold Still at this
    cases hr : (D i).seen <;> simp only [hr, odds, h0, zero_mul, zero_add] at this
    exacts [by linarith [this.1], by linarith, by linarith, by linarith [this.1]]
  have c0 := hR _ _ key
  obtain ⟨i⟩ := ‹Nonempty ι›
  have h1 : h 1 = 0 := by have := key i; rw [c0, zero_dotProduct] at this; linarith
  funext j
  refine Fin.cases h0 (fun j => Fin.cases h1 (fun j => congrFun c0 j) j) j

/-- The places as good as a level are a closed and bounded set, inside `b > 0`. -/
theorem regression_level_compact (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) (hno : ¬ ∃ h, WayOut D h) (K : ℝ) : IsCompact {θ : Fin (p + 2) → ℝ | 0 < θ 0 ∧ K ≤ lik L D θ} := by
  obtain ⟨C, c, c0, h1⟩ := lik_bounded L hD hno
  obtain ⟨δ, d0, h2⟩ := lik_flat L hD hE K
  have e : {θ : Fin (p + 2) → ℝ | 0 < θ 0 ∧ K ≤ lik L D θ} = {θ | θ ∈ Metric.closedBall 0 ((C - K) / c) ∩ {θ | δ ≤ θ 0} ∧ K ≤ lik L D θ} := by
    ext θ
    constructor
    · rintro ⟨a, b⟩
      refine ⟨⟨?_, ?_⟩, b⟩
      · rw [mem_closedBall_zero_iff, le_div_iff₀ c0]; linarith [h1 θ a.le fun _ => a]
      · by_contra hc; exact absurd (h2 θ a (not_le.1 hc)) (not_lt.2 b)
    · rintro ⟨⟨_, a⟩, b⟩; exact ⟨d0.trans_le a, b⟩
  rw [e]
  have cl : IsClosed (Metric.closedBall (0 : Fin (p + 2) → ℝ) ((C - K) / c) ∩ {θ | δ ≤ θ 0}) := Metric.isClosed_closedBall.inter (isClosed_le continuous_const (continuous_apply 0))
  have cont : ContinuousOn (lik L D) (Metric.closedBall (0 : Fin (p + 2) → ℝ) ((C - K) / c) ∩ {θ | δ ≤ θ 0}) := fun θ hθ =>
    (lik_continuousAt L hD fun _ => d0.trans_le hθ.2).continuousWithinAt
  exact ((isCompact_closedBall _ _).inter_right (isClosed_le continuous_const (continuous_apply 0))).of_isClosed_subset (cl.isClosed_le continuousOn_const cont) fun θ h => h.1

/-- **Theorem 1** of regressions.rst. With an exact failure or a range with two finite ends, and (R), there is a highest point exactly if there is no way out. -/
theorem line_best_iff (hD : ∀ i, (D i).Legal) (hE : ∃ i, (D i).Ended) (hR : Ranked D) : (∃ θ, IsLineBest L D θ) ↔ ¬ ∃ h, WayOut D h := by
  constructor
  · rintro ⟨θ, h0, hb⟩ ⟨h, hw⟩
    have pos : 0 < (θ + h) 0 := by have := hw.2.1; simp only [Pi.add_apply]; linarith
    refine absurd (hb _ pos) (not_le.2 ((way_out_up hD hw (right_subset h0)).2 fun hs => hw.1 ?_))
    obtain ⟨i, hi⟩ := hE
    have : Nonempty ι := ⟨i⟩
    refine zero_of_still hR ?_ hs
    have h1 := hs i
    have h2 := (hD i).2
    unfold Still at h1; unfold SeenRow.Ended at hi
    cases hr : (D i).seen <;> simp only [hr] at h1 h2 hi
    · exact h1.2
    · rename_i x y
      have := odds_gap h x y (D i).z
      rw [h1.1, h1.2, sub_zero] at this
      exact (mul_eq_zero.1 this.symm).resolve_right (sub_pos.2 h2).ne'
  · intro hno
    set θ0 : Fin (p + 2) → ℝ := Pi.single 0 1
    have h0 : 0 < θ0 0 := by simp [θ0]
    obtain ⟨θ, hθ, hmax⟩ := (regression_level_compact (L := L) hD hE hno (lik L D θ0)).exists_isMaxOn ⟨θ0, h0, le_rfl⟩ fun θ hθ => (lik_continuousAt L hD fun _ => hθ.1).continuousWithinAt
    refine ⟨θ, hθ.1, fun θ' h' => ?_⟩
    rcases le_total (lik L D θ0) (lik L D θ') with h | h
    · exact hmax ⟨h', h⟩
    · exact h.trans hθ.2

/-! ## Theorem 5: the fit in hand -/

/-- **Theorem 5** of regressions.rst. If the slopes `g j` at some places with `b > 0` mix to 0, the mix of the tangents is a ceiling for all `b > 0`. (The page takes one place more than there are parameters; it is true of any number.) -/
theorem regression_ceiling (hD : ∀ i, (D i).Legal) {J : Type*} [Fintype J] {θs g : J → Fin (p + 2) → ℝ} {c : J → ℝ} (h0 : ∀ j, 0 < θs j 0) (hg : ∀ j h, HasDerivAt (fun t : ℝ => lik L D (θs j + t • h)) (g j ⬝ᵥ h) 0)
    (hc : ∀ j, 0 ≤ c j) (h1 : ∑ j, c j = 1) (hz : ∑ j, c j • g j = 0) {θ : Fin (p + 2) → ℝ} (hθ : 0 < θ 0) : lik L D θ ≤ ∑ j, c j * (lik L D (θs j) - g j ⬝ᵥ θs j) := by
  have tan : ∀ j, lik L D θ ≤ lik L D (θs j) + g j ⬝ᵥ (θ - θs j) := fun j => by
    have hd := hg j (θ - θs j)
    have h3 : Tendsto (fun t : ℝ => t⁻¹ * (lik L D (θs j + t • (θ - θs j)) - lik L D (θs j))) (𝓝[>] 0) (𝓝 (g j ⬝ᵥ (θ - θs j))) := by simpa using hd.tendsto_slope_zero_right
    have h4 : ∀ᶠ t : ℝ in 𝓝[>] 0, lik L D θ - lik L D (θs j) ≤ t⁻¹ * (lik L D (θs j + t • (θ - θs j)) - lik L D (θs j)) := by
      filter_upwards [Ioo_mem_nhdsGT (show (0 : ℝ) < 1 by norm_num)] with t ht
      have := (line_concave (L := L) hD).2 (right_subset (h0 j)) (right_subset hθ) (show 0 ≤ 1 - t by linarith [ht.2]) ht.1.le (by ring)
      have e : (1 - t) • θs j + t • θ = θs j + t • (θ - θs j) := by module
      rw [e] at this; simp only [smul_eq_mul] at this
      rw [inv_mul_eq_div, le_div_iff₀ ht.1]; linarith
    have := ge_of_tendsto h3 h4; linarith
  calc lik L D θ = ∑ j, c j * lik L D θ := by rw [← Finset.sum_mul, h1, one_mul]
    _ ≤ ∑ j, c j * (lik L D (θs j) + g j ⬝ᵥ (θ - θs j)) := Finset.sum_le_sum fun j _ => mul_le_mul_of_nonneg_left (tan j) (hc j)
    _ = ∑ j, c j * (lik L D (θs j) - g j ⬝ᵥ θs j) + (∑ j, c j • g j) ⬝ᵥ θ := by
      rw [sum_dotProduct, ← Finset.sum_add_distrib]
      refine Finset.sum_congr rfl fun j _ => ?_
      rw [dotProduct_sub, smul_dotProduct, smul_eq_mul]; ring
    _ = _ := by rw [hz, zero_dotProduct, add_zero]

/-! ## Theorem 6: the spread known -/

/-- `θ` is a highest point of `ℓ` among those with its `b`. -/
def IsBestAt (L : Law) (D : ι → SeenRow p) (b : ℝ) (θ : Fin (p + 2) → ℝ) : Prop := θ 0 = b ∧ ∀ θ', θ' 0 = b → lik L D θ' ≤ lik L D θ

lemma held_convex (b : ℝ) : Convex ℝ {θ : Fin (p + 2) → ℝ | θ 0 = b} := (convex_singleton b).linear_preimage (LinearMap.proj 0 : (Fin (p + 2) → ℝ) →ₗ[ℝ] ℝ)

/-- **Theorem 6** of regressions.rst: with `b` known and (R), `ℓ` is strictly concave in the others. -/
theorem held_strictConcave (hD : ∀ i, (D i).Legal) [Nonempty ι] (hR : Ranked D) {b : ℝ} (hb : 0 < b) : StrictConcaveOn ℝ {θ : Fin (p + 2) → ℝ | θ 0 = b} (lik L D) :=
  strict_on hD (held_convex b) (fun θ h _ => by rw [show θ 0 = b from h]; exact hb) fun θ h θ' h' hs => (sub_eq_zero.1 (zero_of_still hR (by
    rw [Pi.sub_apply, show θ 0 = b from h, show θ' 0 = b from h', sub_self]) hs)).symm

/-- The places with `b` known that are as good as a level are a closed and bounded set. -/
theorem held_compact (hD : ∀ i, (D i).Legal) {b : ℝ} (hb : 0 < b) (hno : ¬ ∃ h, WayOut D h ∧ h 0 = 0) (K : ℝ) : IsCompact {θ : Fin (p + 2) → ℝ | θ 0 = b ∧ K ≤ lik L D θ} := by
  obtain ⟨A, B, B0, h1⟩ := lik_far L hD
  obtain ⟨c, c0, h2⟩ := off_least hD (C := {θ | θ 0 = 0}) (isClosed_eq (continuous_apply 0) continuous_const)
    (fun θ hθ t _ => by simp only [mem_ofPred_eq, Pi.smul_apply, smul_eq_mul] at *; rw [hθ, mul_zero]) fun θ hθ hne ha => hno ⟨θ, ⟨hne, le_of_eq (Eq.symm hθ), ha⟩, hθ⟩
  set e0 : Fin (p + 2) → ℝ := b • Pi.single 0 1 with he
  have e00 : e0 0 = b := by simp [he]
  set O := fun θ : Fin (p + 2) → ℝ => ∑ i, (D i).n * off (D i) θ
  set C := exactWeight D * log b + A + B * O (-e0)
  have bound : ∀ θ : Fin (p + 2) → ℝ, θ 0 = b → lik L D θ ≤ C - B * c * ‖θ - e0‖ := fun θ hθ => by
    have a1 := h1 θ fun _ => by rw [hθ]; exact hb
    have a2 := h2 (θ - e0) (by simp [hθ, e00])
    have a3 : O (θ - e0) ≤ O θ + O (-e0) := by
      simp only [O, ← Finset.sum_add_distrib, ← mul_add]
      exact Finset.sum_le_sum fun i _ => mul_le_mul_of_nonneg_left (by rw [sub_eq_add_neg]; exact off_add _ _ _) (hD i).1.le
    rw [hθ] at a1
    have a4 := mul_le_mul_of_nonneg_left (a2.trans a3) B0.le
    change lik L D θ ≤ exactWeight D * log b + A + B * O (-e0) - B * c * ‖θ - e0‖
    change lik L D θ ≤ exactWeight D * log b + A - B * O θ at a1
    linarith
  have e : {θ : Fin (p + 2) → ℝ | θ 0 = b ∧ K ≤ lik L D θ} = {θ | θ ∈ Metric.closedBall e0 ((C - K) / (B * c)) ∩ {θ | θ 0 = b} ∧ K ≤ lik L D θ} := by
    ext θ
    constructor
    · rintro ⟨a, b⟩
      refine ⟨⟨?_, a⟩, b⟩
      rw [Metric.mem_closedBall, dist_eq_norm, le_div_iff₀ (by positivity)]; linarith [bound θ a]
    · rintro ⟨⟨_, a⟩, b⟩; exact ⟨a, b⟩
  rw [e]
  have c1 : IsClosed {θ : Fin (p + 2) → ℝ | θ 0 = b} := isClosed_eq (continuous_apply 0) continuous_const
  have cont : ContinuousOn (lik L D) (Metric.closedBall e0 ((C - K) / (B * c)) ∩ {θ | θ 0 = b}) := fun θ hθ =>
    (lik_continuousAt L hD fun _ => by rw [show θ 0 = b from hθ.2]; exact hb).continuousWithinAt
  exact ((isCompact_closedBall _ _).inter_right c1).of_isClosed_subset ((Metric.isClosed_closedBall.inter c1).isClosed_le continuousOn_const cont) fun θ h => h.1

/-- **Theorem 6**: there is a highest point exactly if there is no way out with `s = 0`, and it is the only one. -/
theorem held_best_iff (hD : ∀ i, (D i).Legal) [Nonempty ι] (hR : Ranked D) {b : ℝ} (hb : 0 < b) :
    ((∃ θ, IsBestAt L D b θ) ↔ ¬ ∃ h, WayOut D h ∧ h 0 = 0) ∧ ∀ θ θ', IsBestAt L D b θ → IsBestAt L D b θ' → θ = θ' := by
  refine ⟨⟨?_, fun hno => ?_⟩, fun θ θ' h h' => (held_strictConcave hD hR hb).eq_of_isMaxOn (fun x hx => h.2 x hx) (fun x hx => h'.2 x hx) h.1 h'.1⟩
  · rintro ⟨θ, h0, hbest⟩ ⟨h, hw, hh⟩
    refine absurd (hbest (θ + h) (by simp [h0, hh])) (not_le.2 ((way_out_up hD hw (right_subset (show 0 < θ 0 by rw [h0]; exact hb))).2 fun hs => hw.1 (zero_of_still hR hh hs)))
  · set θ0 : Fin (p + 2) → ℝ := b • Pi.single 0 1
    have h0 : θ0 0 = b := by simp [θ0]
    obtain ⟨θ, hθ, hmax⟩ := (held_compact (L := L) hD hb hno (lik L D θ0)).exists_isMaxOn ⟨θ0, h0, le_rfl⟩ fun θ hθ => (lik_continuousAt L hD fun _ => by rw [show θ 0 = b from hθ.1]; exact hb).continuousWithinAt
    refine ⟨θ, hθ.1, fun θ' h' => ?_⟩
    rcases le_total (lik L D θ0) (lik L D θ') with h | h
    · exact hmax ⟨h', h⟩
    · exact h.trans hθ.2

end Surpyval.RegressionsBest

#print axioms Surpyval.RegressionsBest.line_concave
#print axioms Surpyval.RegressionsBest.line_strictConcave
#print axioms Surpyval.RegressionsBest.line_one_best
#print axioms Surpyval.RegressionsBest.line_flat_best
#print axioms Surpyval.RegressionsBest.regression_level_compact
#print axioms Surpyval.RegressionsBest.line_best_iff
#print axioms Surpyval.RegressionsBest.regression_ceiling
#print axioms Surpyval.RegressionsBest.held_strictConcave
#print axioms Surpyval.RegressionsBest.held_compact
#print axioms Surpyval.RegressionsBest.held_best_iff
