import Mathlib

/-!
# When a sum of concave terms has a highest point

The part of `docs/proofs/cox.rst` that does not ask what a term is. A term is told by two sets of directions: `level`, along
which it does not change, and `never`, along which it never falls. `Term.best_iff`, `Term.best_all`, `Term.best_one`,
`Term.best_none` are Theorem 2 for one term, and `Term.sum` says that a sum of terms is a term.
-/

open Set Filter Topology

namespace Surpyval.CoxHill

variable {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E]

/-- No point is higher. -/
def Best (F : E → ℝ) (b : E) : Prop := ∀ y, F y ≤ F b

/-! ## A concave function that falls along every direction but some level ones -/

/-- The value on a segment is at least the lower one of its ends. -/
lemma segment_ge {F : E → ℝ} (hF : ConcaveOn ℝ univ F) {x v : E} {s t c : ℝ} (hs : 0 ≤ s) (hst : s ≤ t)
    (h0 : c ≤ F x) (h1 : c ≤ F (x + t • v)) : c ≤ F (x + s • v) := by
  rcases hs.eq_or_lt with rfl | hs'
  · simpa using h0
  have ht : 0 < t := hs'.trans_le hst
  have h2 := hF.2 (mem_univ x) (mem_univ (x + t • v))
    (by rw [sub_nonneg, div_le_one ht]; exact hst : 0 ≤ 1 - s / t) (by positivity : 0 ≤ s / t) (by ring)
  have h3 : (1 - s / t) • x + (s / t) • (x + t • v) = x + s • v := by
    rw [smul_add, smul_smul, div_mul_cancel₀ _ ht.ne', sub_smul, one_smul]; abel
  rw [h3, smul_eq_mul, smul_eq_mul] at h2
  have h4 : 0 ≤ s / t := by positivity
  have h5 : s / t ≤ 1 := by rw [div_le_one ht]; exact hst
  nlinarith

/-- There is a highest point if the function falls without limit along every direction that is not level. -/
theorem exists_highest [FiniteDimensional ℝ E] {F : E → ℝ} (hF : ConcaveOn ℝ univ F) (hc : Continuous F)
    (L : Submodule ℝ E) (stays : ∀ d ∈ L, ∀ x, F (x + d) = F x)
    (falls : ∀ d ∉ L, Tendsto (fun t : ℝ => F (0 + t • d)) atTop atBot) : ∃ b, Best F b := by
  obtain ⟨W, hW⟩ := Submodule.exists_isCompl L
  -- the points of `W` that are as good as 0
  set K : Set W := {u | F 0 ≤ F (u : E)} with hK
  have hKc : IsClosed K := isClosed_le continuous_const (hc.comp continuous_subtypeVal)
  have hKb : Bornology.IsBounded K := by
    by_contra hun
    rw [isBounded_iff_forall_norm_le] at hun
    push Not at hun
    choose u hu hbig using fun n : ℕ => hun n
    have hpos : ∀ n, 0 < ‖u n‖ := fun n => (Nat.cast_nonneg n).trans_lt (hbig n)
    -- their directions have a limit
    have hsph : ∀ n, (‖u n‖⁻¹ • u n) ∈ Metric.sphere (0 : W) 1 := fun n => by
      rw [mem_sphere_zero_iff_norm, norm_smul, norm_inv, norm_norm, inv_mul_cancel₀ (hpos n).ne']
    obtain ⟨q, hq, φ, hφ, hlim⟩ := (isCompact_sphere (0 : W) 1).tendsto_subseq hsph
    have hq1 : ‖q‖ = 1 := by simpa using hq
    have hqL : (q : E) ∉ L := by
      intro h
      have h1 : (q : E) = 0 := (Submodule.disjoint_def.mp hW.disjoint) _ h q.2
      have h2 : q = 0 := Subtype.ext h1
      rw [h2, norm_zero] at hq1; norm_num at hq1
    -- along the limit the function stays up
    have hstay : ∀ t : ℝ, 0 ≤ t → F 0 ≤ F (0 + t • (q : E)) := by
      intro t ht
      have h1 : Tendsto (fun n => F (0 + t • ((‖u (φ n)‖⁻¹ • u (φ n) : W) : E))) atTop
          (𝓝 (F (0 + t • (q : E)))) :=
        ((hc.comp (continuous_const.add (continuous_const_smul t))).tendsto _).comp
          ((continuous_subtypeVal.tendsto q).comp hlim)
      refine ge_of_tendsto h1 ?_
      have h2 : ∀ᶠ n in atTop, t ≤ ‖u (φ n)‖ := by
        filter_upwards [eventually_ge_atTop ⌈t⌉₊] with n hn
        calc t ≤ ⌈t⌉₊ := Nat.le_ceil t
          _ ≤ n := Nat.cast_le.mpr hn
          _ ≤ φ n := Nat.cast_le.mpr (hφ.id_le n)
          _ ≤ _ := (hbig (φ n)).le
      filter_upwards [h2] with n hn
      refine segment_ge hF (t := ‖u (φ n)‖) ht hn (by simp) ?_
      have h3 : (0 : E) + ‖u (φ n)‖ • ((‖u (φ n)‖⁻¹ • u (φ n) : W) : E) = u (φ n) := by
        rw [zero_add, Submodule.coe_smul, smul_smul, mul_inv_cancel₀ (hpos _).ne', one_smul]
      rw [h3]; exact hu (φ n)
    obtain ⟨t, ht, ht0⟩ := (((falls q hqL).eventually (eventually_lt_atBot (F 0))).and
      (eventually_ge_atTop 0)).exists
    exact absurd (hstay t ht0) (not_le.mpr ht)
  have hKK : IsCompact K := Metric.isCompact_of_isClosed_isBounded hKc hKb
  obtain ⟨b, hb, hmax⟩ := hKK.exists_isMaxOn ⟨0, by simp [hK]⟩ (hc.comp continuous_subtypeVal).continuousOn
  refine ⟨b, fun y => ?_⟩
  -- any point is one of `W` and a level step
  obtain ⟨l, hl, w, hw, rfl⟩ : ∃ l ∈ L, ∃ w ∈ W, l + w = y := by
    have : y ∈ L ⊔ W := by rw [hW.sup_eq_top]; trivial
    exact Submodule.mem_sup.mp this
  rw [add_comm, stays l hl]
  rcases le_total (F 0) (F w) with h | h
  · exact hmax (show (⟨w, hw⟩ : W) ∈ K from h)
  · exact h.trans hb

/-! ## Terms -/

/-- A term of a log partial likelihood, by its two sets of directions. -/
structure Term (f : E → ℝ) (level : Submodule ℝ E) (never : Set E) : Prop where
  cont : Continuous f
  /-- along a level direction it does not change -/
  stays : ∀ d ∈ level, ∀ x, f (x + d) = f x
  /-- along any other its second derivative is below 0 everywhere -/
  bends : ∀ d ∉ level, ∀ x, ∃ f1 f2 : ℝ → ℝ, ∀ t : ℝ,
    HasDerivAt (fun t : ℝ => f (x + t • d)) (f1 t) t ∧ HasDerivAt f1 (f2 t) t ∧ f2 t < 0
  level_never : ∀ d ∈ level, d ∈ never
  /-- it does not fall along a direction that never falls -/
  rises : ∀ d ∈ never, ∀ x, Monotone fun t : ℝ => f (x + t • d)
  /-- it goes to minus infinity along any other -/
  falls : ∀ d ∉ never, ∀ x, Tendsto (fun t : ℝ => f (x + t • d)) atTop atBot
  /-- it has an upper bound -/
  above : ∃ C, ∀ x, f x ≤ C

namespace Term

variable {f : E → ℝ} {level : Submodule ℝ E} {never : Set E}

lemma stays_line (h : Term f level never) {d : E} (hd : d ∈ level) (x : E) (t : ℝ) : f (x + t • d) = f x :=
  h.stays _ (level.smul_mem t hd) x

/-- Along a direction that is not level the term is strictly concave. -/
lemma strict (h : Term f level never) {d : E} (hd : d ∉ level) (x : E) :
    StrictConcaveOn ℝ univ fun t : ℝ => f (x + t • d) := by
  obtain ⟨f1, f2, hf⟩ := h.bends d hd x
  have h1 : StrictAnti f1 := strictAnti_of_deriv_neg fun t => by rw [(hf t).2.1.deriv]; exact (hf t).2.2
  refine StrictAntiOn.strictConcaveOn_of_deriv convex_univ
    (fun t _ => (hf t).1.continuousAt.continuousWithinAt) ?_
  rw [interior_univ]
  intro s _ t _ hst
  rw [(hf s).1.deriv, (hf t).1.deriv]; exact h1 hst

/-- **Theorem 1** of cox.rst for a term: it is concave. -/
lemma concave (h : Term f level never) : ConcaveOn ℝ univ f := by
  refine ⟨convex_univ, fun x _ y _ a b ha hb hab => ?_⟩
  have h1 : a • x + b • y = x + b • (y - x) := by
    rw [← eq_sub_iff_add_eq] at hab; rw [hab, sub_smul, one_smul, smul_sub]; abel
  have hy : x + (1 : ℝ) • (y - x) = y := by rw [one_smul]; abel
  rw [h1]
  by_cases hd : y - x ∈ level
  · have h2 := h.stays_line hd x 1
    rw [hy] at h2
    rw [h.stays_line hd, h2, ← add_smul, hab, one_smul]
  · have h2 := (h.strict hd x).concaveOn.2 (mem_univ 0) (mem_univ 1) ha hb hab
    simp only [zero_smul, add_zero, smul_eq_mul, mul_zero, mul_one, zero_add, hy] at h2
    exact h2

/-- Along a direction that never falls and is not level the term rises everywhere. -/
lemma climbs (h : Term f level never) {d : E} (hd : d ∈ never) (hn : d ∉ level) (x : E) :
    StrictMono fun t : ℝ => f (x + t • d) := by
  have hm := h.rises d hd x
  refine hm.strictMono_of_injective ?_
  intro s t hst
  by_contra hne
  wlog hlt : s < t generalizing s t
  · exact this hst.symm (Ne.symm hne) (lt_of_le_of_ne (not_lt.mp hlt) (Ne.symm hne))
  -- between two equal values a strictly concave function is higher
  have h1 := (h.strict hn x).2 (mem_univ s) (mem_univ t) hne (by norm_num : (0 : ℝ) < 1 / 2)
    (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
  have h2 := hm (show (1 / 2 : ℝ) • s + (1 / 2 : ℝ) • t ≤ t by simp only [smul_eq_mul]; linarith)
  simp only [smul_eq_mul] at h1 h2 hst
  linarith

/-- **Theorem 2** of cox.rst: there is a best answer if and only if every direction that never falls is level. -/
theorem best_iff [FiniteDimensional ℝ E] (h : Term f level never) :
    (∃ b, Best f b) ↔ ∀ d ∈ never, d ∈ level := by
  constructor
  · rintro ⟨b, hb⟩ d hd
    by_contra hn
    have h1 := h.climbs hd hn b (zero_lt_one' ℝ)
    simp only [zero_smul, add_zero] at h1
    exact absurd (hb _) (not_le.mpr h1)
  · intro hN
    exact exists_highest h.concave h.cont level (fun d hd x => h.stays d hd x)
      fun d hd => h.falls d (fun hn => hd (hN d hn)) 0

/-- **Theorem 2** of cox.rst: the best answers are one of them plus all level directions. -/
theorem best_all (h : Term f level never) {b : E} (hb : Best f b) (y : E) :
    Best f y ↔ ∃ d ∈ level, y = b + d := by
  constructor
  · intro hy
    refine ⟨y - b, ?_, by abel⟩
    by_contra hn
    have he : f y = f b := le_antisymm (hb y) (hy b)
    have h1 := (h.strict hn b).2 (mem_univ 0) (mem_univ 1) zero_ne_one (by norm_num : (0 : ℝ) < 1 / 2)
      (by norm_num : (0 : ℝ) < 1 / 2) (by norm_num)
    have h2 : b + (1 : ℝ) • (y - b) = y := by rw [one_smul]; abel
    simp only [zero_smul, add_zero, h2, he, smul_eq_mul] at h1
    have h3 := hb (b + ((1 / 2 : ℝ) * 0 + 1 / 2 * 1) • (y - b))
    linarith
  · rintro ⟨d, hd, rfl⟩ x
    rw [h.stays d hd]; exact hb x

/-- **Theorem 2** of cox.rst: there is only one if and only if only 0 is level. -/
theorem best_one (h : Term f level never) (hex : ∃ b, Best f b) : (∃! b, Best f b) ↔ level = ⊥ := by
  obtain ⟨b, hb⟩ := hex
  constructor
  · rintro ⟨c, -, honly⟩
    rw [Submodule.eq_bot_iff]
    intro d hd
    have h1 := honly b hb
    have h2 := honly (b + d) ((h.best_all hb _).mpr ⟨d, hd, rfl⟩)
    rw [← h1] at h2; exact add_eq_left.mp h2
  · intro hl
    refine ⟨b, hb, fun y hy => ?_⟩
    obtain ⟨d, hd, rfl⟩ := (h.best_all hb y).mp hy
    rw [hl, Submodule.mem_bot] at hd
    rw [hd, add_zero]

/-- **Theorem 2** of cox.rst: if a direction never falls and is not level there is no best answer, and the function
rises for ever along it, from any point. -/
theorem best_none (h : Term f level never) {d : E} (hd : d ∈ never) (hn : d ∉ level) :
    (¬∃ b, Best f b) ∧ ∀ x, StrictMono fun t : ℝ => f (x + t • d) := by
  refine ⟨?_, fun x => h.climbs hd hn x⟩
  rintro ⟨b, hb⟩
  have h1 := h.climbs hd hn b (zero_lt_one' ℝ)
  simp only [zero_smul, add_zero] at h1
  exact absurd (hb _) (not_le.mpr h1)

/-- For any term the second derivative along any direction is there, and at most 0. -/
lemma bends_all (h : Term f level never) (d x : E) : ∃ f1 f2 : ℝ → ℝ, ∀ t : ℝ,
    HasDerivAt (fun t : ℝ => f (x + t • d)) (f1 t) t ∧ HasDerivAt f1 (f2 t) t ∧ f2 t ≤ 0 := by
  by_cases hd : d ∈ level
  · refine ⟨fun _ => 0, fun _ => 0, fun t => ⟨?_, hasDerivAt_const t 0, le_rfl⟩⟩
    simp only [h.stays_line hd]; exact hasDerivAt_const t _
  · obtain ⟨f1, f2, hf⟩ := h.bends d hd x
    exact ⟨f1, f2, fun t => ⟨(hf t).1, (hf t).2.1, (hf t).2.2.le⟩⟩

/-- A sum of terms is a term: a direction is level, or never falls, if it is so at each of them. -/
theorem sum {κ : Type*} [Fintype κ] {f : κ → E → ℝ} {level : κ → Submodule ℝ E} {never : κ → Set E}
    (h : ∀ k, Term (f k) (level k) (never k)) :
    Term (fun x => ∑ k, f k x) (⨅ k, level k) {d | ∀ k, d ∈ never k} where
  cont := continuous_finsetSum _ fun k _ => (h k).cont
  stays d hd x := Finset.sum_congr rfl fun k _ => (h k).stays d ((Submodule.mem_iInf _).mp hd k) x
  bends d hd x := by
    choose f1 f2 hf using fun k => (h k).bends_all d x
    rw [Submodule.mem_iInf] at hd
    push Not at hd
    obtain ⟨k, hk⟩ := hd
    refine ⟨fun t => ∑ k, f1 k t, fun t => ∑ k, f2 k t, fun t =>
      ⟨HasDerivAt.fun_sum fun k _ => (hf k t).1, HasDerivAt.fun_sum fun k _ => (hf k t).2.1, ?_⟩⟩
    refine Finset.sum_neg' (fun k _ => (hf k t).2.2) ⟨k, Finset.mem_univ k, ?_⟩
    obtain ⟨g1, g2, hg⟩ := (h k).bends d hk x
    have e1 : f1 k = g1 := funext fun s => (hf k s).1.unique (hg s).1
    have e2 : f2 k t = g2 t := by have := (hf k t).2.1; rw [e1] at this; exact this.unique (hg t).2.1
    rw [e2]; exact (hg t).2.2
  level_never d hd k := (h k).level_never d ((Submodule.mem_iInf _).mp hd k)
  rises d hd x s t hst := Finset.sum_le_sum fun k _ => (h k).rises d (hd k) x hst
  falls d hd x := by
    classical
    have : ∃ k, d ∉ never k := by by_contra hcon; push Not at hcon; exact hd hcon
    obtain ⟨k, hk⟩ := this
    choose C hC using fun k => (h k).above
    have h1 : Tendsto (fun t : ℝ => f k (x + t • d) + ∑ j ∈ Finset.univ.erase k, C j) atTop atBot :=
      tendsto_atBot_add_const_right _ _ ((h k).falls d hk x)
    refine tendsto_atBot_mono (fun t => ?_) h1
    rw [← Finset.add_sum_erase _ _ (Finset.mem_univ k)]
    gcongr with j _
    exact hC j _
  above := by
    choose C hC using fun k => (h k).above
    exact ⟨∑ k, C k, fun x => Finset.sum_le_sum fun k _ => hC k x⟩

end Term

end Surpyval.CoxHill

#print axioms Surpyval.CoxHill.Term.best_iff
#print axioms Surpyval.CoxHill.Term.best_all
#print axioms Surpyval.CoxHill.Term.best_one
#print axioms Surpyval.CoxHill.Term.best_none
#print axioms Surpyval.CoxHill.Term.sum
