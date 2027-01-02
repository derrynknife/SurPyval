import SurpyvalProofs.MeasureOffsetWindowSquares

/-!
# A Weibull with an offset fitted by least squares to units seen through windows: rules for second derivatives

What Theorem 46 of `docs/proofs/other_measures.rst` (section "An offset, and units seen through windows") is worked out with.

`Bends f x g H` says that `f` is differentiable near `x` and its derivative differentiable at `x`, and that its slope at `x` along a step `u` is `g u` and its second derivative by the steps `u` and `v` is
`H u v`. So for two of the numbers that `f` is a function of, the `j` th and the `l` th, its slope is `g` at the unit step of `j`, and its second derivative `H` at those of `j` and `l`. There is a rule for sums,
products, a function of `f` (`Bends.by`), and numbers put in the place of others (`Bends.pair`, `Bends.first`, `Bends.second`).
-/

open Real Set Filter Topology

namespace Surpyval.MeasureOffsetWindowSquares

set_option linter.unusedSectionVars false
set_option autoImplicit false

variable {E F : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] [NormedAddCommGroup F] [NormedSpace ℝ F]

/-- At `x` `f` has the slope `g u` along each step `u`, and the second derivative `H u v` by each two steps. -/
def Bends (f : E → ℝ) (x : E) (g : E → ℝ) (H : E → E → ℝ) : Prop :=
  ∃ (G : E → E →L[ℝ] ℝ) (B : E →L[ℝ] E →L[ℝ] ℝ), (∀ᶠ y in 𝓝 x, HasFDerivAt f (G y) y) ∧ HasFDerivAt G B x ∧ (∀ u, G x u = g u) ∧ ∀ u v, B u v = H u v

section Rules

variable {f f' : E → ℝ} {x : E} {g g' : E → ℝ} {H H' : E → E → ℝ}

lemma Bends.congr (h : Bends f x g H) (e1 : ∀ u, g u = g' u) (e2 : ∀ u v, H u v = H' u v) : Bends f x g' H' := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  exact ⟨G, B, h1, h2, fun u => (h3 u).trans (e1 u), fun u v => (h4 u v).trans (e2 u v)⟩

lemma Bends.near (h : Bends f x g H) (e : f' =ᶠ[𝓝 x] f) : Bends f' x g H := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  refine ⟨G, B, ?_, h2, h3, h4⟩
  filter_upwards [h1, e.eventuallyEq_nhds] with y hy ey using hy.congr_of_eventuallyEq ey

/-- The slope of a curve through `x`, and that of the slopes along it. -/
lemma Bends.slope (h : Bends f x g H) : ∃ G : E →L[ℝ] ℝ, HasFDerivAt f G x ∧ ∀ u, G u = g u := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  exact ⟨G x, h1.self_of_nhds, h3⟩

lemma Bends.continuousAt (h : Bends f x g H) : ContinuousAt f x := by obtain ⟨G, h, -⟩ := h.slope; exact h.continuousAt

lemma bends_const (c : ℝ) : Bends (fun _ : E => c) x (fun _ => 0) fun _ _ => 0 :=
  ⟨fun _ => 0, 0, Eventually.of_forall fun y => hasFDerivAt_const c y, hasFDerivAt_const _ _, fun _ => rfl, fun _ _ => rfl⟩

lemma bends_linear (A : E →L[ℝ] ℝ) : Bends (fun y => A y) x (fun u => A u) fun _ _ => 0 :=
  ⟨fun _ => A, 0, Eventually.of_forall fun _ => A.hasFDerivAt, hasFDerivAt_const _ _, fun _ => rfl, fun _ _ => rfl⟩

lemma Bends.add (h : Bends f x g H) (h' : Bends f' x g' H') : Bends (fun y => f y + f' y) x (fun u => g u + g' u) fun u v => H u v + H' u v := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  obtain ⟨G', B', h1', h2', h3', h4'⟩ := h'
  refine ⟨fun y => G y + G' y, B + B', ?_, h2.add h2', fun u => by simp [h3, h3'], fun u v => by simp [h4, h4']⟩
  filter_upwards [h1, h1'] with y hy hy' using hy.add hy'

/-- The rule for a product. -/
lemma Bends.mul (h : Bends f x g H) (h' : Bends f' x g' H') :
    Bends (fun y => f y * f' y) x (fun u => f x * g' u + f' x * g u) fun u v => f x * H' u v + g u * g' v + (f' x * H u v + g' u * g v) := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  obtain ⟨G', B', h1', h2', h3', h4'⟩ := h'
  refine ⟨fun y => f y • G' y + f' y • G y, _, ?_, (h1.self_of_nhds.smul h2').add (h1'.self_of_nhds.smul h2), fun u => by simp [h3, h3'], fun u v => by simp [h3, h4, h3', h4']⟩
  filter_upwards [h1, h1'] with y hy hy' using hy.mul hy'

lemma Bends.const_mul (c : ℝ) (h : Bends f x g H) : Bends (fun y => c * f y) x (fun u => c * g u) fun u v => c * H u v :=
  ((bends_const c).mul h).congr (fun u => by ring) fun u v => by ring

lemma Bends.neg (h : Bends f x g H) : Bends (fun y => -f y) x (fun u => -g u) fun u v => -H u v := by
  have := (h.const_mul (-1)).congr (g' := fun u => -g u) (H' := fun u v => -H u v) (fun u => by ring) fun u v => by ring
  exact this.near (Eventually.of_forall fun y => by simp)

lemma Bends.sub (h : Bends f x g H) (h' : Bends f' x g' H') : Bends (fun y => f y - f' y) x (fun u => g u - g' u) fun u v => H u v - H' u v := by
  have := (h.add h'.neg).congr (g' := fun u => g u - g' u) (H' := fun u v => H u v - H' u v) (fun u => by ring) fun u v => by ring
  exact this.near (Eventually.of_forall fun y => by simp [sub_eq_add_neg])

/-- **The rule for a function of `f`**, with the slopes `φ1` and the second derivative `φ2`. -/
lemma Bends.by {φ φ1 : ℝ → ℝ} {φ2 : ℝ} (h : Bends f x g H) (d1 : ∀ᶠ t in 𝓝 (f x), HasDerivAt φ (φ1 t) t) (d2 : HasDerivAt φ1 φ2 (f x)) :
    Bends (fun y => φ (f y)) x (fun u => φ1 (f x) * g u) fun u v => φ2 * g u * g v + φ1 (f x) * H u v := by
  have c := h.continuousAt
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  refine ⟨fun y => φ1 (f y) • G y, _, ?_, (d2.comp_hasFDerivAt x h1.self_of_nhds).smul h2, fun u => by simp [h3], fun u v => by simp [h3, h4]; ring⟩
  filter_upwards [h1, c.eventually d1] with y hy hd using hd.comp_hasFDerivAt y hy

lemma Bends.sum {ι : Type*} (J : Finset ι) {f : ι → E → ℝ} {g : ι → E → ℝ} {H : ι → E → E → ℝ} (h : ∀ i ∈ J, Bends (f i) x (g i) (H i)) :
    Bends (fun y => ∑ i ∈ J, f i y) x (fun u => ∑ i ∈ J, g i u) fun u v => ∑ i ∈ J, H i u v := by
  classical
  induction J using Finset.induction_on with
  | empty => simpa using bends_const (E := E) (x := x) 0
  | insert i J hi ih =>
    have := (h i (Finset.mem_insert_self i J)).add (ih fun j hj => h j (Finset.mem_insert_of_mem hj))
    simpa only [Finset.sum_insert hi] using this

/-- **Numbers in the place of others**: a function of a `λ` and an `s` that are functions of other numbers. -/
lemma Bends.pair {φ : ℝ × ℝ → ℝ} {φ1 : ℝ × ℝ → ℝ} {φ2 : ℝ × ℝ → ℝ × ℝ → ℝ} (hφ : Bends φ (f x, f' x) φ1 φ2) (h : Bends f x g H) (h' : Bends f' x g' H') :
    Bends (fun y => φ (f y, f' y)) x (fun u => φ1 (g u, g' u)) fun u v => φ2 (g u, g' u) (g v, g' v) + φ1 (H u v, H' u v) := by
  have c := h.continuousAt.prodMk h'.continuousAt
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  obtain ⟨G', B', h1', h2', h3', h4'⟩ := h'
  obtain ⟨Φ, Q, k1, k2, k3, k4⟩ := hφ
  have m : HasFDerivAt (fun y => (f y, f' y)) ((G x).prod (G' x)) x := h1.self_of_nhds.prodMk h1'.self_of_nhds
  have d : HasFDerivAt (fun y => (G y).prod (G' y)) (((ContinuousLinearMap.prodₗᵢ ℝ : ((E →L[ℝ] ℝ) × (E →L[ℝ] ℝ)) ≃ₗᵢ[ℝ] (E →L[ℝ] ℝ × ℝ)) : ((E →L[ℝ] ℝ) × (E →L[ℝ] ℝ)) →L[ℝ]
      (E →L[ℝ] ℝ × ℝ)).comp (B.prod B')) x :=
    (((ContinuousLinearMap.prodₗᵢ ℝ : ((E →L[ℝ] ℝ) × (E →L[ℝ] ℝ)) ≃ₗᵢ[ℝ] (E →L[ℝ] ℝ × ℝ)) : ((E →L[ℝ] ℝ) × (E →L[ℝ] ℝ)) →L[ℝ] (E →L[ℝ] ℝ × ℝ)).hasFDerivAt).comp x (h2.prodMk h2')
  refine ⟨fun y => (Φ (f y, f' y)).comp ((G y).prod (G' y)), _, ?_, (HasFDerivAt.comp x k2 m).clm_comp d, fun u => by simp [h3, h3', k3], fun u v => ?_⟩
  · filter_upwards [h1, h1', c.eventually k1] with y hy hy' hk using hk.comp y (hy.prodMk hy')
  · have e : ((ContinuousLinearMap.prodₗᵢ ℝ : ((E →L[ℝ] ℝ) × (E →L[ℝ] ℝ)) ≃ₗᵢ[ℝ] (E →L[ℝ] ℝ × ℝ)) (B u, B' u)) v = (B u v, B' u v) := rfl
    simp [h3, h3', k3, k4, e, h4, h4', add_comm]

end Rules

section Parts

variable {f : E → ℝ} {x : E} {g : E → ℝ} {H : E → E → ℝ} {y : F}

/-- With more numbers, of which `f` is no function. -/
lemma Bends.linear_in (A : F →L[ℝ] E) (h : Bends f (A y) g H) : Bends (fun q => f (A q)) y (fun u => g (A u)) fun u v => H (A u) (A v) := by
  obtain ⟨G, B, h1, h2, h3, h4⟩ := h
  refine ⟨fun q => (G (A q)).comp A, ((ContinuousLinearMap.compL ℝ F E ℝ).flip A).comp (B.comp A), ?_, ?_, fun u => by simp [h3], fun u v => by simp [h4]⟩
  · filter_upwards [A.continuous.continuousAt.eventually h1] with q hq using hq.comp q A.hasFDerivAt
  · exact (((ContinuousLinearMap.compL ℝ F E ℝ).flip A).hasFDerivAt).comp y (HasFDerivAt.comp y h2 A.hasFDerivAt)

lemma Bends.first (h : Bends f x g H) : Bends (fun q : E × F => f q.1) (x, y) (fun u => g u.1) fun u v => H u.1 v.1 := h.linear_in (ContinuousLinearMap.fst ℝ E F)
lemma Bends.second (h : Bends f x g H) : Bends (fun q : F × E => f q.2) (y, x) (fun u => g u.2) fun u v => H u.2 v.2 := h.linear_in (ContinuousLinearMap.snd ℝ F E)

lemma bends_of_real {φ φ1 : ℝ → ℝ} {φ2 t : ℝ} (d1 : ∀ᶠ r in 𝓝 t, HasDerivAt φ (φ1 r) r) (d2 : HasDerivAt φ1 φ2 t) : Bends φ t (fun u => φ1 t * u) fun u v => φ2 * u * v := by
  have := Bends.by (φ := φ) (φ1 := φ1) (bends_linear (x := t) (ContinuousLinearMap.id ℝ ℝ)) d1 d2
  exact (this.congr (fun u => by simp) fun u v => by simp)

end Parts

end Surpyval.MeasureOffsetWindowSquares
