import SurpyvalProofs.NumberOfPeaksPrimitive

/-!
# The functions of the models are definable

Theorem 2, 1 to 4, of `docs/proofs/number_of_peaks.rst`, and Lemma 3 for the distribution function of one Normal. Everything is definable in one structure, `Good L`, which there is by the quoted theorems (K3) and (K4) (`numberOfPeaks_structure`). A function on a part of the space is definable there if it is with 0 elsewhere
(`DefOn`).
-/

open Real Set Filter Topology FirstOrder MeasureTheory

namespace Surpyval.NumberOfPeaksFunctions

open NumberOfPeaksTame NumberOfPeaksPrimitive

variable {L : FirstOrder.Language.{0, 0}} [L.Structure ℝ] {α β : Type}

/-! ## What is made of them -/

/-- A function described on `s` by a formula is definable there. -/
lemma defOn_of_graph {s : Set (α → ℝ)} {f : (α → ℝ) → ℝ} (hs : Def L s) (h : Def L {w : Option α → ℝ | w ∘ some ∈ s ∧ f (w ∘ some) = w none}) : DefOn L s f := by
  classical
  refine ⟨hs, defF_of_graph ?_⟩
  have h2 := def_or h (def_and (def_not (hs.preimage_comp some)) (def_eq (defF_var (L := L) (none : Option α)) (defF_const 0)))
  refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h2
  change ((w ∘ some ∈ s ∧ f (w ∘ some) = w none) ∨ (¬ w ∘ some ∈ s ∧ w none = 0)) ↔ (if w ∘ some ∈ s then f (w ∘ some) else 0) = w none
  by_cases h : w ∘ some ∈ s
  · simp [h]
  · simp only [h, false_and, not_false_eq_true, true_and, false_or, ite_false]; exact eq_comm

/-- And the other way round. -/
lemma graph_of_defOn {s : Set (α → ℝ)} {f : (α → ℝ) → ℝ} (h : DefOn L s f) : Def L {w : Option α → ℝ | w ∘ some ∈ s ∧ f (w ∘ some) = w none} := by
  classical
  have h1 := def_and (h.1.preimage_comp some) (h.2 : Def L _)
  refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h1
  change (w ∘ some ∈ s ∧ (if w ∘ some ∈ s then f (w ∘ some) else 0) = w none) ↔ _
  refine and_congr_right fun h => ?_
  rw [ite_eq_left h]

lemma defOn_congr {s : Set (α → ℝ)} {f g : (α → ℝ) → ℝ} (h : DefOn L s f) (e : ∀ v ∈ s, f v = g v) : DefOn L s g := by
  classical
  refine ⟨h.1, (congrArg (DefF L) (funext fun v => ?_)).mp h.2⟩
  by_cases hv : v ∈ s
  · simp only [hv, ite_true, e v hv]
  · simp only [hv, ite_false]

lemma defOn_of_defF {s : Set (α → ℝ)} {f : (α → ℝ) → ℝ} (hs : Def L s) (hf : DefF L f) : DefOn L s f := by
  classical
  exact ⟨hs, DefinableFun.ite hs hf (defF_const 0)⟩

lemma defOn_mono {s t : Set (α → ℝ)} {f : (α → ℝ) → ℝ} (h : DefOn L s f) (ht : Def L t) (hts : t ⊆ s) : DefOn L t f := by
  classical
  refine defOn_congr (defOn_of_defF ht h.2) fun v hv => ?_
  simp only [hts hv, ite_true]

/-- **One in another.** -/
theorem numberOfPeaks_comp [Finite β] {s : Set (β → ℝ)} {f : (β → ℝ) → ℝ} (hf : DefOn L s f) {t : Set (α → ℝ)} {F : β → (α → ℝ) → ℝ} (hF : ∀ i, DefOn L t (F i)) (ht : Def L t) (hm : ∀ v ∈ t, (fun i => F i v) ∈ s) : DefOn L t fun v => f fun i => F i v := by
  classical
  have h1 := defOn_of_defF ht (defF_comp hf.2 fun i => (hF i).2)
  refine defOn_congr h1 fun v hv => ?_
  have e : (fun i => if v ∈ t then F i v else 0) = fun i => F i v := by funext i; simp only [hv, ite_true]
  simp only [e, hm v hv, ite_true]

/-- **Sums, differences, products and quotients** (the last where the lower one is not 0). -/
theorem numberOfPeaks_arith [Finite α] (hL : OMinimal L) {s : Set (α → ℝ)} {f g : (α → ℝ) → ℝ} (hf : DefOn L s f) (hg : DefOn L s g) :
    DefOn L s (fun v => f v + g v) ∧ DefOn L s (fun v => f v - g v) ∧ DefOn L s (fun v => f v * g v) ∧ ((∀ v ∈ s, g v ≠ 0) → DefOn L s fun v => f v / g v) := by
  classical
  have h1 := defF_add hL hf.2 hg.2
  have h2 := defF_add hL hf.2 (defF_mul hL (defF_const (-1)) hg.2)
  have h3 := defF_mul hL hf.2 hg.2
  refine ⟨defOn_congr (defOn_of_defF hf.1 h1) fun v hv => ?_, defOn_congr (defOn_of_defF hf.1 h2) fun v hv => ?_, defOn_congr (defOn_of_defF hf.1 h3) fun v hv => ?_, fun h0 => ?_⟩
  · simp only [hv, ite_true]
  · simp only [hv, ite_true]; ring
  · simp only [hv, ite_true]
  · -- `y = f / g` where `y g = f`
    refine defOn_of_graph hf.1 ?_
    have a1 := graph_of_defOn hf
    have p1 : DefF L fun w : Option α → ℝ => (if w ∘ some ∈ s then g (w ∘ some) else 0) := defF_comp hg.2 (F := fun i (w : Option α → ℝ) => w (some i)) (fun i => defF_var _)
    have p2 : DefF L fun w : Option α → ℝ => (if w ∘ some ∈ s then f (w ∘ some) else 0) := defF_comp hf.2 (F := fun i (w : Option α → ℝ) => w (some i)) (fun i => defF_var _)
    have h4 := def_and (hf.1.preimage_comp some) (def_eq (defF_mul hL (defF_var (none : Option α)) p1) p2)
    refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h4
    change (w ∘ some ∈ s ∧ w none * (if w ∘ some ∈ s then g (w ∘ some) else 0) = if w ∘ some ∈ s then f (w ∘ some) else 0) ↔ _
    refine and_congr_right fun h => ?_
    rw [ite_eq_left h, ite_eq_left h, div_eq_iff (h0 _ h)]
    exact eq_comm

/-- **Sums and products of a fixed number of terms.** -/
theorem numberOfPeaks_finite [Finite α] (hL : OMinimal L) {κ : Type*} (A : Finset κ) {s : Set (α → ℝ)} (hs : Def L s) {f : κ → (α → ℝ) → ℝ} (hf : ∀ k, DefOn L s (f k)) :
    DefOn L s (fun v => ∑ k ∈ A, f k v) ∧ DefOn L s fun v => ∏ k ∈ A, f k v := by
  classical
  induction A using Finset.induction_on with
  | empty => simp only [Finset.sum_empty, Finset.prod_empty]; exact ⟨defOn_of_defF hs (defF_const 0), defOn_of_defF hs (defF_const 1)⟩
  | insert k A hk ih =>
    simp only [Finset.sum_insert hk, Finset.prod_insert hk]
    exact ⟨(numberOfPeaks_arith hL (hf k) ih.1).1, (numberOfPeaks_arith hL (hf k) ih.2).2.2.1⟩

/-- **An inverse.** Let `f(v, y)` be definable for `(v, y)` in `s` and let `g(v)`, for `v` in `t`, be the only `y` with `(v, y)` in `s` and `f(v, y) = c(v)`. Then `g` is definable. -/
theorem numberOfPeaks_inverse [Finite α] {s : Set (Option α → ℝ)} {f : (Option α → ℝ) → ℝ} (hf : DefOn L s f) {t : Set (α → ℝ)} {c g : (α → ℝ) → ℝ} (hc : DefOn L t c) (h : ∀ w : Option α → ℝ, w ∘ some ∈ t → ((w ∈ s ∧ f w = c (w ∘ some)) ↔ w none = g (w ∘ some))) : DefOn L t g := by
  classical
  refine defOn_of_graph hc.1 ?_
  have p1 : DefF L fun w : Option α → ℝ => (if w ∘ some ∈ t then c (w ∘ some) else 0) := defF_comp hc.2 (F := fun i (w : Option α → ℝ) => w (some i)) (fun i => defF_var _)
  have h1 := def_and (hc.1.preimage_comp some) (def_and hf.1 (def_eq hf.2 p1))
  refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h1
  change (w ∘ some ∈ t ∧ w ∈ s ∧ (if w ∈ s then f w else 0) = if w ∘ some ∈ t then c (w ∘ some) else 0) ↔ _
  refine and_congr_right fun ht => ?_
  rw [ite_eq_left ht, eq_comm (a := g _), ← h w ht]
  refine and_congr_right fun hs => ?_
  rw [ite_eq_left hs]

/-- **A highest value over some of the variables**, or a least upper bound where there is one. -/
theorem numberOfPeaks_highest [Finite α] (hL : OMinimal L) [Finite β] {s : Set (α ⊕ β → ℝ)} {f : (α ⊕ β → ℝ) → ℝ} (hf : DefOn L s f) {t : Set (α → ℝ)} (ht : Def L t) {g : (α → ℝ) → ℝ} (h : ∀ v ∈ t, IsLUB {y | ∃ u, Sum.elim v u ∈ s ∧ y = f (Sum.elim v u)} (g v)) : DefOn L t g := by
  classical
  refine defOn_of_graph ht ?_
  -- the variables: `v`, `y`, a point `u`, and another number
  set F : (α ⊕ β → ℝ) → ℝ := fun v => if v ∈ s then f v else 0 with hF
  let at1 : α ⊕ β → Option α ⊕ β := Sum.elim (fun i => Sum.inl (some i)) Sum.inr
  let at2 : α ⊕ β → (Option α ⊕ Fin 1) ⊕ β := Sum.elim (fun i => Sum.inl (Sum.inl (some i))) Sum.inr
  -- `y` is above all
  have b1 := def_all (L := L) (α := Option α) (β := β) (p := fun w u => Sum.elim (fun i => w (some i)) u ∈ s → F (Sum.elim (fun i => w (some i)) u) ≤ w none) (by
    have e : ∀ w : Option α ⊕ β → ℝ, Sum.elim (fun i => (w ∘ Sum.inl) (some i)) (w ∘ Sum.inr) = w ∘ at1 := fun w => by funext i; cases i <;> rfl
    simp only [e]
    exact def_imp (hf.1.preimage_comp at1) (def_le hL (defF_comp hf.2 (F := fun i (w : Option α ⊕ β → ℝ) => w (at1 i)) fun i => defF_var _) (defF_var _)))
  -- and no other bound is lower
  have b2 := def_all (L := L) (α := Option α ⊕ Fin 1) (β := β) (p := fun w u => Sum.elim (fun i => w (Sum.inl (some i))) u ∈ s → F (Sum.elim (fun i => w (Sum.inl (some i))) u) ≤ w (Sum.inr 0)) (by
    have e : ∀ w : (Option α ⊕ Fin 1) ⊕ β → ℝ, Sum.elim (fun i => (w ∘ Sum.inl) (Sum.inl (some i))) (w ∘ Sum.inr) = w ∘ at2 := fun w => by funext i; cases i <;> rfl
    simp only [e]
    exact def_imp (hf.1.preimage_comp at2) (def_le hL (defF_comp hf.2 (F := fun i (w : (Option α ⊕ Fin 1) ⊕ β → ℝ) => w (at2 i)) fun i => defF_var _) (defF_var _)))
  have b3 := def_all (L := L) (α := Option α) (β := Fin 1) (p := fun w z => (∀ u : β → ℝ, Sum.elim (fun i => w (some i)) u ∈ s → F (Sum.elim (fun i => w (some i)) u) ≤ z 0) → w none ≤ z 0)
    (def_imp b2 (def_le hL (defF_var _) (defF_var _)))
  have h1 := def_and (ht.preimage_comp some) (def_and b1 b3)
  refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h1
  change (w ∘ some ∈ t ∧ (∀ u, Sum.elim (w ∘ some) u ∈ s → F (Sum.elim (w ∘ some) u) ≤ w none) ∧ ∀ z : Fin 1 → ℝ, (∀ u, Sum.elim (w ∘ some) u ∈ s → F (Sum.elim (w ∘ some) u) ≤ z 0) → w none ≤ z 0) ↔ _
  refine and_congr_right fun hv => ?_
  have hl := h _ hv
  have ub : ∀ z : ℝ, (∀ u, Sum.elim (w ∘ some) u ∈ s → F (Sum.elim (w ∘ some) u) ≤ z) ↔ z ∈ upperBounds {y | ∃ u, Sum.elim (w ∘ some) u ∈ s ∧ y = f (Sum.elim (w ∘ some) u)} := fun z => by
    constructor
    · rintro h y ⟨u, hu, rfl⟩; have := h u hu; simpa only [hF, hu, ite_true] using this
    · intro h u hu; simp only [hF, hu, ite_true]; exact h ⟨u, hu, rfl⟩
  constructor
  · rintro ⟨h2, h3⟩
    refine hl.unique ⟨(ub _).mp h2, fun z hz => h3 (fun _ => z) ((ub z).mpr hz)⟩
  · intro e
    rw [← e]
    exact ⟨(ub _).mpr hl.1, fun z hz => hl.2 ((ub _).mp hz)⟩

/-! ## The functions -/

/-- **Theorem 2, 1** of number_of_peaks.rst: `e^x`, `log x` for `x > 0`, and `x^a` for `x > 0` with `a` a variable too. -/
theorem numberOfPeaks_exp (hL : Good L) : DefF L (fun v : Fin 1 → ℝ => exp (v 0)) ∧ DefOn L {v : Fin 1 → ℝ | 0 < v 0} (fun v => log (v 0)) ∧ DefOn L {v : Fin 2 → ℝ | 0 < v 0} fun v => v 0 ^ v 1 := by
  have dpos : ∀ {n : ℕ} (i : Fin n), Def L {v : Fin n → ℝ | 0 < v i} := fun i => def_lt hL.om (defF_const 0) (defF_var i)
  have hlog : DefOn L {v : Fin 1 → ℝ | 0 < v 0} (fun v => log (v 0)) := by
    refine defOn_of_graph (dpos 0) ?_
    have h1 : DefF L fun w : Option (Fin 1) → ℝ => exp (w none) := defF_comp hL.exp (F := fun _ (w : Option (Fin 1) → ℝ) => w none) fun _ => defF_var _
    have h2 := def_and ((dpos (0 : Fin 1)).preimage_comp some) (def_eq h1 (defF_var (some (0 : Fin 1))))
    refine (congrArg (Def L) (Set.ext fun w => ?_)).mp h2
    change (0 < w (some 0) ∧ exp (w none) = w (some 0)) ↔ (0 < w (some 0) ∧ log (w (some 0)) = w none)
    refine and_congr_right fun h => ⟨fun e => by rw [← e, log_exp], fun e => by rw [← e, exp_log h]⟩
  refine ⟨hL.exp, hlog, ?_⟩
  have h1 : DefOn L {v : Fin 2 → ℝ | 0 < v 0} fun v => log (v 0) := numberOfPeaks_comp hlog (F := fun _ (v : Fin 2 → ℝ) => v 0) (fun _ => defOn_of_defF (dpos 0) (defF_var _)) (dpos 0) fun v hv => hv
  have h2 := (numberOfPeaks_arith hL.om h1 (defOn_of_defF (dpos 0) (defF_var (1 : Fin 2)))).2.2.1
  have h3 := numberOfPeaks_comp (defOn_of_defF (definable_univ : Def L (univ : Set (Fin 1 → ℝ))) hL.exp) (F := fun _ (v : Fin 2 → ℝ) => log (v 0) * v 1) (fun _ => h2) (dpos 0) fun v _ => trivial
  exact defOn_congr h3 fun v hv => (rpow_def_of_pos hv _).symm

/-- **Theorem 2, 2**: `Γ(a)` and `B(a, b)` for `a, b > 0`; `B` is the integral of `t^(a-1) (1 - t)^(b-1)` over 0 to 1, which is `Γ(a) Γ(b) / Γ(a + b)`. -/
theorem numberOfPeaks_gamma (hL : Good L) : DefOn L {v : Fin 1 → ℝ | 0 < v 0} (fun v => Gamma (v 0)) ∧ DefOn L {v : Fin 2 → ℝ | 0 < v 0 ∧ 0 < v 1} fun v => ProbabilityTheory.beta (v 0) (v 1) := by
  refine ⟨hL.gamma, ?_⟩
  have ds : Def L {v : Fin 2 → ℝ | 0 < v 0 ∧ 0 < v 1} := def_and (def_lt hL.om (defF_const 0) (defF_var _)) (def_lt hL.om (defF_const 0) (defF_var _))
  have g1 : DefOn L {v : Fin 2 → ℝ | 0 < v 0 ∧ 0 < v 1} fun v => Gamma (v 0) := numberOfPeaks_comp hL.gamma (F := fun _ (v : Fin 2 → ℝ) => v 0) (fun _ => defOn_of_defF ds (defF_var _)) ds fun v hv => hv.1
  have g2 : DefOn L {v : Fin 2 → ℝ | 0 < v 0 ∧ 0 < v 1} fun v => Gamma (v 1) := numberOfPeaks_comp hL.gamma (F := fun _ (v : Fin 2 → ℝ) => v 1) (fun _ => defOn_of_defF ds (defF_var _)) ds fun v hv => hv.2
  have g3 : DefOn L {v : Fin 2 → ℝ | 0 < v 0 ∧ 0 < v 1} fun v => Gamma (v 0 + v 1) := numberOfPeaks_comp hL.gamma (F := fun _ (v : Fin 2 → ℝ) => v 0 + v 1) (fun _ => defOn_of_defF ds (defF_add hL.om (defF_var _) (defF_var _))) ds fun v hv => add_pos hv.1 hv.2
  exact (numberOfPeaks_arith hL.om (numberOfPeaks_arith hL.om g1 g2).2.2.1 g3).2.2.2 fun v hv => (Gamma_pos_of_pos (add_pos hv.1 hv.2)).ne'

/-- Lemma 2 for a function of one number. -/
lemma primitive_one (hL : Good L) {U : Set ℝ} (hU : IsOpen U) (hc : IsConnected U) (dU : Def L {v : Fin 1 → ℝ | v 0 ∈ U}) {F G : ℝ → ℝ} (hF : ∀ x ∈ U, HasDerivAt F (G x) x) (cG : ContDiffOn ℝ 1 G U) (dG : DefOn L {v : Fin 1 → ℝ | v 0 ∈ U} fun v => G (v 0)) :
    DefOn L {v : Fin 1 → ℝ | v 0 ∈ U} fun v => F (v 0) := by
  have p : (fun v : Fin 1 → ℝ => v 0) = (ContinuousLinearMap.proj 0 : (Fin 1 → ℝ) →L[ℝ] ℝ) := rfl
  refine numberOfPeaks_primitive hL (U := {v : Fin 1 → ℝ | v 0 ∈ U}) (hU.preimage (continuous_apply 0)) ?_ dU (G := fun _ v => G (v 0)) (fun v hv => ?_) (fun _ => ?_) fun _ => dG
  · have e : {v : Fin 1 → ℝ | v 0 ∈ U} = (fun x => fun _ : Fin 1 => x) '' U := by
      ext v; constructor
      · intro h; exact ⟨v 0, h, funext fun i => by rw [Subsingleton.elim i 0]⟩
      · rintro ⟨x, hx, rfl⟩; exact hx
    rw [e]; exact hc.image _ (by fun_prop : Continuous fun x : ℝ => fun _ : Fin 1 => x).continuousOn
  · have h := (hF (v 0) hv).comp_hasFDerivAt v (ContinuousLinearMap.proj 0 : (Fin 1 → ℝ) →L[ℝ] ℝ).hasFDerivAt
    refine h.congr_fderiv ?_
    simp
  · exact cG.comp (ContinuousLinearMap.proj 0 : (Fin 1 → ℝ) →L[ℝ] ℝ).contDiff.contDiffOn fun v hv => hv

/-- The distribution function of the Normal. -/
noncomputable def normalCdf (x : ℝ) : ℝ := (√(2 * π))⁻¹ * ∫ t in Iic x, exp (-(t ^ 2 / 2))

/-- **Lemma 3** of number_of_peaks.rst **for one Normal**, and Theorem 2, 3: `Φ` and its inverse are definable. -/
theorem numberOfPeaks_normal (hL : Good L) : DefF L (fun v : Fin 1 → ℝ => normalCdf (v 0)) ∧ ∀ z : ℝ → ℝ, (∀ p, 0 < p → p < 1 → ∀ x, normalCdf x = p ↔ x = z p) → DefOn L {v : Fin 1 → ℝ | 0 < v 0 ∧ v 0 < 1} fun v => z (v 0) := by
  have hint : Integrable fun t : ℝ => exp (-(t ^ 2 / 2)) := by
    have := integrable_exp_neg_mul_sq (b := 1 / 2) (by norm_num)
    refine this.congr (Eventually.of_forall fun t => ?_)
    simp only; congr 1; ring
  have hc : Continuous fun t : ℝ => exp (-(t ^ 2 / 2)) := by fun_prop
  have hd : ∀ x, HasDerivAt normalCdf ((√(2 * π))⁻¹ * exp (-(x ^ 2 / 2))) x := fun x => by
    have h1 : HasDerivAt (fun x => ∫ t in Iic x, exp (-(t ^ 2 / 2))) (exp (-(x ^ 2 / 2))) x := by
      have e : (fun x => ∫ t in Iic x, exp (-(t ^ 2 / 2))) = fun x => (∫ t in Iic 0, exp (-(t ^ 2 / 2))) + ∫ t in (0 : ℝ)..x, exp (-(t ^ 2 / 2)) := by
        funext x; rw [intervalIntegral.integral_Iic_sub_Iic hint.integrableOn hint.integrableOn |>.symm]; ring
      rw [e]
      exact (intervalIntegral.integral_hasDerivAt_right (hint.intervalIntegrable) (hc.stronglyMeasurableAtFilter _ _) hc.continuousAt).const_add _
    exact h1.const_mul _
  have dphi : DefF L fun v : Fin 1 → ℝ => (√(2 * π))⁻¹ * exp (-(v 0 ^ 2 / 2)) := by
    have h1 : DefF L fun v : Fin 1 → ℝ => (-(1 / 2)) * (v 0 * v 0) := defF_mul hL.om (defF_const _) (defF_mul hL.om (defF_var _) (defF_var _))
    have h2 := defF_mul hL.om (defF_const (√(2 * π))⁻¹) (defF_comp hL.exp (F := fun _ (v : Fin 1 → ℝ) => (-(1 / 2)) * (v 0 * v 0)) fun _ => h1)
    refine (congrArg (DefF L) (funext fun v => ?_)).mp h2
    simp only; congr 2; ring
  have hΦ : DefOn L {v : Fin 1 → ℝ | v 0 ∈ (univ : Set ℝ)} fun v => normalCdf (v 0) :=
    primitive_one hL isOpen_univ isConnected_univ (by simp) (fun x _ => hd x) (by fun_prop) (defOn_of_defF (by simp) dphi)
  have hΦ' : DefF L (fun v : Fin 1 → ℝ => normalCdf (v 0)) := by
    have := hΦ.2; simpa using this
  refine ⟨hΦ', fun z hz => ?_⟩
  have ds : Def L {v : Fin 1 → ℝ | 0 < v 0 ∧ v 0 < 1} := def_and (def_lt hL.om (defF_const 0) (defF_var _)) (def_lt hL.om (defF_var _) (defF_const 1))
  refine numberOfPeaks_inverse (s := univ) (f := fun w : Option (Fin 1) → ℝ => normalCdf (w none)) (c := fun v => v 0) (defOn_of_defF definable_univ (defF_comp hΦ' (F := fun _ (w : Option (Fin 1) → ℝ) => w none) fun _ => defF_var _)) (defOn_of_defF ds (defF_var _)) fun w hw => ?_
  simp only [mem_univ, true_and]
  exact hz _ hw.1 hw.2 _

/-- **Theorem 2, 4**: for a fixed shape `a > 0` the incomplete Gamma function of `x > 0`, and for fixed `a, b > 0` the incomplete Beta function of `x` between 0 and 1. -/
theorem numberOfPeaks_incomplete (hL : Good L) {a b : ℝ} (ha : 0 < a) (hb : 0 < b) :
    DefOn L {v : Fin 1 → ℝ | v 0 ∈ Ioi (0 : ℝ)} (fun v => ∫ t in (0 : ℝ)..v 0, t ^ (a - 1) * exp (-t)) ∧ DefOn L {v : Fin 1 → ℝ | v 0 ∈ Ioo (0 : ℝ) 1} fun v => ∫ t in (0 : ℝ)..v 0, t ^ (a - 1) * (1 - t) ^ (b - 1) := by
  have ds : Def L {v : Fin 1 → ℝ | v 0 ∈ Ioi (0 : ℝ)} := def_lt hL.om (defF_const 0) (defF_var _)
  have ds' : Def L {v : Fin 1 → ℝ | v 0 ∈ Ioo (0 : ℝ) 1} := def_and (def_lt hL.om (defF_const 0) (defF_var _)) (def_lt hL.om (defF_var _) (defF_const 1))
  have pw : ∀ (c : ℝ) {s : Set (Fin 1 → ℝ)} {f : (Fin 1 → ℝ) → ℝ}, Def L s → DefOn L s f → (∀ v ∈ s, 0 < f v) → DefOn L s fun v => f v ^ c := fun c s f hs hf h0 => by
    have := numberOfPeaks_comp (numberOfPeaks_exp hL).2.2 (F := ![f, fun _ => c]) (t := s) (by intro i; fin_cases i; exacts [hf, defOn_of_defF hs (defF_const c)]) hs fun v hv => h0 v hv
    exact this
  constructor
  · have h1 : DefOn L {v : Fin 1 → ℝ | v 0 ∈ Ioi (0 : ℝ)} fun v => v 0 ^ (a - 1) := pw _ ds (defOn_of_defF ds (defF_var _)) fun v hv => hv
    have h2 : DefF L fun v : Fin 1 → ℝ => exp (-v 0) := by
      have := defF_comp hL.exp (F := fun _ (v : Fin 1 → ℝ) => -1 * v 0) fun _ => defF_mul hL.om (defF_const _) (defF_var _)
      simpa using this
    refine primitive_one hL isOpen_Ioi isConnected_Ioi ds (F := fun x => ∫ t in (0 : ℝ)..x, t ^ (a - 1) * exp (-t)) (G := fun x => x ^ (a - 1) * exp (-x)) (fun x hx => ?_) ?_ (numberOfPeaks_arith hL.om h1 (defOn_of_defF ds h2)).2.2.1
    · have hx : 0 < x := hx
      have cx : ContinuousAt (fun t : ℝ => t ^ (a - 1) * exp (-t)) x := (continuousAt_rpow_const _ _ (Or.inl hx.ne')).mul (by fun_prop)
      refine intervalIntegral.integral_hasDerivAt_right ?_ ?_ cx
      · exact (intervalIntegral.intervalIntegrable_rpow' (by linarith)).mul_continuousOn (by fun_prop)
      · refine ContinuousOn.stronglyMeasurableAtFilter (isOpen_Ioi (a := (0 : ℝ))) (fun t ht => ContinuousAt.continuousWithinAt ?_) x hx
        exact (continuousAt_rpow_const _ _ (Or.inl (ne_of_gt ht))).mul (by fun_prop)
    · exact ContDiffOn.mul (fun x hx => (contDiffAt_rpow_const_of_ne (ne_of_gt hx)).contDiffWithinAt) (by fun_prop)
  · have h1 : DefOn L {v : Fin 1 → ℝ | v 0 ∈ Ioo (0 : ℝ) 1} fun v => v 0 ^ (a - 1) := pw _ ds' (defOn_of_defF ds' (defF_var _)) fun v hv => hv.1
    have h2 : DefOn L {v : Fin 1 → ℝ | v 0 ∈ Ioo (0 : ℝ) 1} fun v => (1 - v 0) ^ (b - 1) := pw _ ds' ((numberOfPeaks_arith hL.om (defOn_of_defF ds' (defF_const 1)) (defOn_of_defF ds' (defF_var _))).2.1) fun v hv => by linarith [hv.2]
    refine primitive_one hL isOpen_Ioo (isConnected_Ioo one_pos) ds' (F := fun x => ∫ t in (0 : ℝ)..x, t ^ (a - 1) * (1 - t) ^ (b - 1)) (G := fun x => x ^ (a - 1) * (1 - x) ^ (b - 1)) (fun x hx => ?_) ?_ (numberOfPeaks_arith hL.om h1 h2).2.2.1
    · have cont : ∀ t, 0 < t → t < 1 → ContinuousAt (fun t : ℝ => t ^ (a - 1) * (1 - t) ^ (b - 1)) t := fun t h0 h1 =>
        (continuousAt_rpow_const _ _ (Or.inl h0.ne')).mul (ContinuousAt.rpow_const (by fun_prop) (Or.inl (by linarith)))
      refine intervalIntegral.integral_hasDerivAt_right ?_ ?_ (cont x hx.1 hx.2)
      · refine (intervalIntegral.intervalIntegrable_rpow' (by linarith)).mul_continuousOn fun t ht => ?_
        rw [uIcc_of_le hx.1.le] at ht
        exact (ContinuousAt.rpow_const (by fun_prop) (Or.inl (by linarith [ht.2, hx.2]))).continuousWithinAt
      · exact ContinuousOn.stronglyMeasurableAtFilter isOpen_Ioo (fun t ht => (cont t ht.1 ht.2).continuousWithinAt) x hx
    · refine ContDiffOn.mul (fun x hx => (contDiffAt_rpow_const_of_ne (ne_of_gt hx.1)).contDiffWithinAt) fun x hx => ?_
      exact ((contDiffAt_rpow_const_of_ne (by linarith [hx.2] : (1 : ℝ) - x ≠ 0)).comp x (by fun_prop)).contDiffWithinAt

end Surpyval.NumberOfPeaksFunctions

#print axioms Surpyval.NumberOfPeaksFunctions.numberOfPeaks_exp
#print axioms Surpyval.NumberOfPeaksFunctions.numberOfPeaks_gamma
#print axioms Surpyval.NumberOfPeaksFunctions.numberOfPeaks_normal
#print axioms Surpyval.NumberOfPeaksFunctions.numberOfPeaks_incomplete
