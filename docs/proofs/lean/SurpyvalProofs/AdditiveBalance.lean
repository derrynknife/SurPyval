import SurpyvalProofs.AdditiveCompact

/-!
# Additive hazards: when there is a highest point

Theorem A3 of `docs/proofs/additive_distributional.rst` for the six laws with a place and a spread (`additive_best_exists`). A *balance* is a set of units with numbers `w > 0` such that `sum w z = 0`. If one holds a failure, and another
has all its ages after all those of the first, then the log-likelihood has a highest point; for a Weibull or a Gumbel a unit of the second has to have been seen at or after the last failure.

* `ceiling_in_baseline`: step 1, a ceiling in the baseline alone, for any baseline.
* `best_of_falls`: steps 4 and 5, for any family of baselines: if that ceiling goes to minus infinity wherever the parameters run off, there is a best answer.
* `law_falls`: step 2, the ceiling where the place and the spread run off.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.AdditiveBalance

open Surpyval.AdditiveDefinitions Surpyval.AdditiveNoLimit Surpyval.AdditiveCompact

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- A balance: a set of units, with numbers above 0 such that the covariates add to 0. -/
structure Balance (D : AddData ι p) (B : Finset ι) (w : ι → ℝ) : Prop where
  pos : ∀ i ∈ B, 0 < w i
  zero : ∑ i ∈ B, w i • D.z i = 0

omit [Fintype ι] in
lemma Balance.dot {D : AddData ι p} {B : Finset ι} {w : ι → ℝ} (h : Balance D B w) (β : Fin p → ℝ) : ∑ i ∈ B, w i * (β ⬝ᵥ D.z i) = 0 := by
  have := congrArg (fun v => β ⬝ᵥ v) h.zero
  simpa [dotProduct_sum, dotProduct_smul] using this

/-! ## Step 1 -/

/-- (a) of the page: what a failure adds, with half of what its cumulative hazard takes. -/
lemma failure_half {x : ℝ} (hx : 0 < x) : ∃ c, ∀ h0 H0 e : ℝ, 0 < h0 → 0 ≤ H0 → 0 < h0 + e → 0 ≤ H0 + x * e → log (h0 + e) - (H0 + x * e) / 2 ≤ c + max (log h0) 0 := by
  refine ⟨|log 2| + |log (2 / x) + 1|, fun h0 H0 e h1 h2 h3 h4 => ?_⟩
  have a1 := le_abs_self (log 2)
  have a2 := abs_nonneg (log 2)
  have a3 := le_max_left (log h0) 0
  have a4 := le_max_right (log h0) 0
  have a5 := abs_nonneg (log (2 / x) + 1)
  have a6 := le_abs_self (log (2 / x) + 1)
  rcases le_or_gt e h0 with he | he
  · have : log (h0 + e) ≤ log 2 + log h0 := by rw [← log_mul two_ne_zero h1.ne']; exact log_le_log h3 (by linarith)
    linarith
  · have he0 : 0 < e := h1.trans he
    have h5 : log (h0 + e) ≤ log (2 * e) := log_le_log h3 (by linarith)
    have h6 : log (2 * e) ≤ x * e / 2 + log (2 / x) + 1 := by
      have h7 := log_le_sub_one_of_pos (show 0 < x * e / 2 by positivity)
      have h8 : log (2 * e) = log (x * e / 2) + log (2 / x) + log 2 := by
        rw [← log_mul (by positivity) (by positivity), ← log_mul (by positivity) two_ne_zero]; congr 1; field_simp
      have h9 : log 2 ≤ 1 := (log_le_sub_one_of_pos two_pos).trans (by norm_num)
      linarith
    linarith

/-- The ceiling of the page in the baseline `B` alone: `f` is a failure of the first balance, whose hazard the balance bounds, and `l` a unit of the second. -/
noncomputable def lid (D : AddData ι p) (B1 : Finset ι) (w1 : ι → ℝ) (f l : ι) (C κ : ℝ) (B : Base) : ℝ :=
  C + D.n f * log (∑ i ∈ B1, w1 i * B.haz (D.x i)) + ∑ i ∈ D.failed, D.n i * max (log (B.haz (D.x i))) 0 - κ * B.cum (D.x l)

/-- **Step 1 of Theorem A3**. A ceiling in the baseline alone, for any baseline whose hazards are above 0 and whose cumulative hazards are not below 0. -/
lemma ceiling_in_baseline {D : AddData ι p} (hD : D.Legal) {B1 B2 : Finset ι} {w1 w2 : ι → ℝ} (h1 : Balance D B1 w1) (h2 : Balance D B2 w2) {f l : ι} (hf : f ∈ B1) (hfF : f ∈ D.failed)
    (hl : l ∈ B2) : ∃ C κ, 0 < κ ∧ ∀ (B : Base) (β : Fin p → ℝ), (∀ i, 0 < B.haz (D.x i)) → (∀ i, 0 ≤ B.cum (D.x i)) → D.Finite B β → D.logLik B β ≤ lid D B1 w1 f l C κ B := by
  classical
  choose c hc using fun i => failure_half (hD.x_pos i)
  -- the share of the second balance
  obtain ⟨j, hj, hjmin⟩ := Finset.exists_min_image B2 (fun i => D.n i * D.x i / (2 * w2 i)) ⟨l, hl⟩
  set k := D.n j * D.x j / (2 * w2 j) with hk
  have hk0 : 0 < k := by have := hD.n_pos j; have := hD.x_pos j; have := h2.pos j hj; positivity
  refine ⟨(∑ i ∈ D.failed, D.n i * |c i|) - D.n f * log (w1 f), k * (w2 l / D.x l), mul_pos hk0 (div_pos (h2.pos l hl) (hD.x_pos l)), fun B β hh hH hfin => ?_⟩
  have hwf := h1.pos f hf
  -- (b)
  have hb : log (D.haz B β f) ≤ log (∑ i ∈ B1, w1 i * B.haz (D.x i)) - log (w1 f) := by
    have e1 : ∑ i ∈ B1, w1 i * D.haz B β i = ∑ i ∈ B1, w1 i * B.haz (D.x i) := by
      simp only [AddData.haz, mul_add, Finset.sum_add_distrib, h1.dot β, add_zero]
    have e2 := Finset.single_le_sum (f := fun i => w1 i * D.haz B β i) (fun i hi => mul_nonneg (h1.pos i hi).le (hfin.1 i).1) hf
    rw [e1] at e2
    have h3 := hfin.2 f hfF
    have h4 := log_le_log (mul_pos hwf h3) e2
    rw [log_mul hwf.ne' h3.ne'] at h4
    linarith
  -- (c)
  have hcc : k * (w2 l / D.x l) * B.cum (D.x l) ≤ ∑ i, D.n i * D.cum B β i / 2 := by
    have e1 : ∑ i ∈ B2, w2 i / D.x i * D.cum B β i = ∑ i ∈ B2, w2 i / D.x i * B.cum (D.x i) := by
      have : ∀ i ∈ B2, w2 i / D.x i * D.cum B β i = w2 i / D.x i * B.cum (D.x i) + w2 i * (β ⬝ᵥ D.z i) := fun i _ => by
        have := (hD.x_pos i).ne'; unfold AddData.cum; field_simp
      rw [Finset.sum_congr rfl this, Finset.sum_add_distrib, h2.dot β, add_zero]
    have e2 := Finset.single_le_sum (f := fun i => w2 i / D.x i * B.cum (D.x i)) (fun i hi => mul_nonneg (div_nonneg (h2.pos i hi).le (hD.x_pos i).le) (hH i)) hl
    have e3 : ∑ i ∈ B2, k * (w2 i / D.x i * D.cum B β i) ≤ ∑ i ∈ B2, D.n i * D.cum B β i / 2 := by
      refine Finset.sum_le_sum fun i hi => ?_
      have hw := h2.pos i hi
      have hx := hD.x_pos i
      have h3 := mul_le_mul_of_nonneg_right (hjmin i hi) (mul_nonneg (div_nonneg hw.le hx.le) (hfin.1 i).2)
      have e : D.n i * D.x i / (2 * w2 i) * (w2 i / D.x i * D.cum B β i) = D.n i * D.cum B β i / 2 := by field_simp
      rw [e] at h3; exact h3
    have e4 : ∑ i ∈ B2, D.n i * D.cum B β i / 2 ≤ ∑ i, D.n i * D.cum B β i / 2 :=
      Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => div_nonneg (mul_nonneg (hD.n_pos i).le (hfin.1 i).2) two_pos.le
    rw [← Finset.mul_sum, e1] at e3
    have := mul_le_mul_of_nonneg_left e2 hk0.le
    linarith
  -- (a), for the other failures
  have ha : ∀ i ∈ D.failed.erase f, D.n i * (log (D.haz B β i) - D.cum B β i / 2) ≤ D.n i * |c i| + D.n i * max (log (B.haz (D.x i))) 0 := by
    intro i hi
    have hi := Finset.mem_of_mem_erase hi
    have h3 := hc i (B.haz (D.x i)) (B.cum (D.x i)) (β ⬝ᵥ D.z i) (hh i) (hH i) (hfin.2 i hi) (hfin.1 i).2
    have := mul_le_mul_of_nonneg_left (h3.trans (add_le_add (le_abs_self (c i)) le_rfl)) (hD.n_pos i).le
    unfold AddData.haz AddData.cum; linarith
  have h3 := Finset.sum_le_sum ha
  have hall : D.logLik B β = D.n f * log (D.haz B β f) - D.n f * D.cum B β f / 2 + ∑ i ∈ D.failed.erase f, D.n i * (log (D.haz B β i) - D.cum B β i / 2) -
      (∑ i, D.n i * D.cum B β i - ∑ i ∈ D.failed, D.n i * D.cum B β i / 2) := by
    have e1 : ∑ i ∈ D.failed.erase f, D.n i * (log (D.haz B β i) - D.cum B β i / 2) = ∑ i ∈ D.failed.erase f, D.n i * log (D.haz B β i) - ∑ i ∈ D.failed.erase f, D.n i * D.cum B β i / 2 := by
      rw [← Finset.sum_sub_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
    have e2 := Finset.add_sum_erase D.failed (fun i => D.n i * log (D.haz B β i)) hfF
    have e3 := Finset.add_sum_erase D.failed (fun i => D.n i * D.cum B β i / 2) hfF
    unfold AddData.logLik; rw [e1]; linarith
  have h5 : ∑ i ∈ D.failed, D.n i * D.cum B β i / 2 ≤ ∑ i, D.n i * D.cum B β i / 2 :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.subset_univ _) fun i _ _ => div_nonneg (mul_nonneg (hD.n_pos i).le (hfin.1 i).2) two_pos.le
  have h6 : ∑ i, D.n i * D.cum B β i = ∑ i, D.n i * D.cum B β i / 2 + ∑ i, D.n i * D.cum B β i / 2 := by
    rw [← Finset.sum_add_distrib]; exact Finset.sum_congr rfl fun i _ => by ring
  have h7 : 0 ≤ D.n f * D.cum B β f / 2 := div_nonneg (mul_nonneg (hD.n_pos f).le (hfin.1 f).2) two_pos.le
  have h8 := mul_le_mul_of_nonneg_left hb (hD.n_pos f).le
  rw [Finset.sum_add_distrib] at h3
  have h9 : ∑ i ∈ D.failed.erase f, D.n i * |c i| ≤ ∑ i ∈ D.failed, D.n i * |c i| :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => mul_nonneg (hD.n_pos i).le (abs_nonneg _)
  have h10 : ∑ i ∈ D.failed.erase f, D.n i * max (log (B.haz (D.x i))) 0 ≤ ∑ i ∈ D.failed, D.n i * max (log (B.haz (D.x i))) 0 :=
    Finset.sum_le_sum_of_subset_of_nonneg (Finset.erase_subset _ _) fun i _ _ => mul_nonneg (hD.n_pos i).le (le_max_right _ _)
  unfold lid
  linarith

/-! ## Steps 4 and 5 -/

/-- **Steps 4 and 5 of Theorem A3**, for any family of baselines with parameters in ℝ². If a ceiling goes to minus infinity along every sequence of parameters that leaves each closed and bounded set of the allowed ones, there is a best answer.
The allowed parameters are those with the second above 0, here given by its log. -/
lemma best_of_falls {D : AddData ι p} (hD : D.Legal) (hi : D.Independent) {F : ℝ × ℝ → Base} (hh : ∀ i, Continuous fun θ => (F θ).haz (D.x i)) (hH : ∀ i, Continuous fun θ => (F θ).cum (D.x i))
    (hpos : ∀ θ i, 0 < (F θ).haz (D.x i)) (hc : ∀ θ i, 0 ≤ (F θ).cum (D.x i)) {E : ℝ × ℝ → ℝ} (hE : ∀ θ β, D.Finite (F θ) β → D.logLik (F θ) β ≤ E θ)
    (hfall : ∀ (U : Ultrafilter ℕ) (u : ℕ → ℝ × ℝ) (x y : EReal), (U : Filter ℕ) ≤ atTop → Tendsto (fun n => ((u n).1 : EReal)) U (𝓝 x) → Tendsto (fun n => ((u n).2 : EReal)) U (𝓝 y) →
      (x = ⊤ ∨ x = ⊥ ∨ y = ⊤ ∨ y = ⊥) → Tendsto (fun n => E (u n)) U atBot) :
    ∃ θ β, D.Finite (F θ) β ∧ ∀ θ' β', D.Finite (F θ') β' → D.logLik (F θ') β' ≤ D.logLik (F θ) β := by
  have hf0 : D.Finite (F 0) 0 := by
    have e := fun i => haz_zero D (F 0) i
    exact ⟨fun i => ⟨by rw [(e i).1]; exact (hpos 0 i).le, by rw [(e i).2]; exact hc 0 i⟩, fun i _ => by rw [(e i).1]; exact hpos 0 i⟩
  set V := D.logLik (F 0) 0 with hV
  have hbd : ∃ m : ℕ, ∀ θ : ℝ × ℝ, V ≤ E θ → θ ∈ Icc (-(m : ℝ)) m ×ˢ Icc (-(m : ℝ)) m := by
    by_contra hno
    push Not at hno
    choose u hu hout using hno
    let U : Ultrafilter ℕ := hyperfilter ℕ
    have hUtop : (U : Filter ℕ) ≤ atTop := by rw [← Nat.cofinite_eq_atTop]; exact hyperfilter_le_cofinite
    have hlim : ∀ f : ℕ → ℝ, ∃ x : EReal, Tendsto (fun n => (f n : EReal)) U (𝓝 x) := fun f => by
      obtain ⟨x, -, hx⟩ := isCompact_univ.ultrafilter_le_nhds (U.map fun n => (f n : EReal)) (by simp)
      exact ⟨x, hx⟩
    obtain ⟨x, hx⟩ := hlim fun n => (u n).1
    obtain ⟨y, hy⟩ := hlim fun n => (u n).2
    by_cases hoff : x = ⊤ ∨ x = ⊥ ∨ y = ⊤ ∨ y = ⊥
    · obtain ⟨n, hn⟩ := ((hfall U u x y hUtop hx hy hoff).eventually_lt_atBot V).exists
      exact absurd (hu n) (not_le.2 hn)
    · push Not at hoff
      lift x to ℝ using ⟨hoff.1, hoff.2.1⟩
      lift y to ℝ using ⟨hoff.2.2.1, hoff.2.2.2⟩
      have key : ∀ (f : ℕ → ℝ) (x : ℝ), Tendsto (fun n => (f n : EReal)) U (𝓝 (x : EReal)) → ∀ᶠ n : ℕ in (U : Filter ℕ), f n ∈ Icc (-(n : ℝ)) (n : ℝ) := fun f x hx => by
        have h1 := EReal.tendsto_coe.1 hx
        have h2 : ∀ᶠ n : ℕ in (U : Filter ℕ), |x| + 1 ≤ n := (tendsto_natCast_atTop_atTop.eventually_ge_atTop (|x| + 1)).filter_mono hUtop
        filter_upwards [h1.eventually_const_lt (sub_one_lt x), h1.eventually_lt_const (lt_add_one x), h2] with n n1 n2 n3
        exact ⟨by linarith [neg_abs_le x], by linarith [le_abs_self x]⟩
      obtain ⟨n, n1, n2⟩ := ((key _ _ hx).and (key _ _ hy)).exists
      exact hout n ⟨n1, n2⟩
  obtain ⟨m, hm⟩ := hbd
  have h0K : (0 : ℝ × ℝ) ∈ Icc (-(m : ℝ)) m ×ˢ Icc (-(m : ℝ)) m := hm 0 (hE 0 0 hf0)
  obtain ⟨θ, -, β, hf, hmax⟩ := highest_on_compact hD hi (F := F) (isCompact_Icc.prod isCompact_Icc) (fun i => (hh i).continuousOn) (fun i => (hH i).continuousOn) (fun θ _ i => hc θ i) ⟨0, h0K, 0, hf0⟩
  refine ⟨θ, β, hf, fun θ' β' hf' => ?_⟩
  rcases le_total V (D.logLik (F θ') β') with h | h
  · exact hmax θ' (hm θ' (h.trans (hE θ' β' hf'))) β' hf'
  · exact h.trans (hmax 0 h0K 0 hf0)

end Surpyval.AdditiveBalance

#print axioms Surpyval.AdditiveBalance.ceiling_in_baseline
#print axioms Surpyval.AdditiveBalance.best_of_falls
