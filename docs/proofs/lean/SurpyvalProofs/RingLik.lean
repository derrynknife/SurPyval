import SurpyvalProofs.RingCount

/-!
# The log-likelihood on a ring

For Theorem 3 of `docs/proofs/turning_count.rst`. The slopes at complex shapes (`cAlong`) are written down as formulas in `RingRows.lean`. Here is why they are slopes of the log-likelihood: along any log rate `f` that is analytic on the ring and real on the axis there is an analytic function
that is the log-likelihood of the rows on the axis, and its slope is `cAlong` (`lik_along`).
-/

open Set Filter Topology Complex
open scoped Real ComplexConjugate

namespace Surpyval.RingTurns

section real

variable {rows : List Row} (h : ∀ row ∈ rows, row.Legal)
include h

/-- The slope of the log-likelihood along a path of shapes and log rates. (`rateLik rows b (k / b)` is the log-likelihood at the shape `b` and the scale with `k = b / α ^ b`.) -/
lemma lik_moves {b c : ℝ → ℝ} {b' c' x : ℝ} (hb : HasDerivAt b b' x) (hc : HasDerivAt c c' x) (b0 : 0 < b x) :
    HasDerivAt (fun x => rateLik rows (b x) (Real.exp (c x) / b x)) (b' * lineSum rows 0 (b x) (Real.exp (c x)) + c' * rateSum rows (b x) (Real.exp (c x))) x := by
  set G : ℝ × ℝ → ℝ := fun q => rateLik rows q.1 (Real.exp q.2 / q.1) with hG
  have dG : DifferentiableAt ℝ G (b x, c x) := by
    have a := (analyticAt_rateLik (q := (b x, Real.exp (c x) / b x)) h b0 (div_pos (Real.exp_pos _) b0)).differentiableAt
    have p : DifferentiableAt ℝ (fun q : ℝ × ℝ => (q.1, Real.exp q.2 / q.1)) (b x, c x) :=
      differentiableAt_fst.prodMk (by simp only [div_eq_mul_inv]; exact DifferentiableAt.mul (by fun_prop) (DifferentiableAt.inv differentiableAt_fst b0.ne'))
    exact DifferentiableAt.comp (b x, c x) (f := fun q : ℝ × ℝ => (q.1, Real.exp q.2 / q.1)) (g := fun p : ℝ × ℝ => rateLik rows p.1 p.2) a p
  have F := dG.hasFDerivAt
  -- in the shape
  have d1 : HasDerivAt (fun y => G (y, c x)) (lineSum rows 0 (b x) (Real.exp (c x))) (b x) := by
    have : HasDerivAt (fun y => sumRows rows fun row => row.valueAt y (Real.exp (c x))) (sumRows rows fun row => row.alongLine 0 (b x) (Real.exp (c x))) (b x) :=
      hasDeriv_sumRows (F := fun row y => row.valueAt y (Real.exp (c x))) (F' := fun row y => row.alongLine 0 y (Real.exp (c x))) fun row hr =>
        Row.hasDeriv_valueAt (k := fun _ => Real.exp (c x)) (h row hr) ((hasDerivAt_const _ _).congr_deriv (by ring)) (Real.exp_pos _) b0
    refine this.congr_of_eventuallyEq ((lt_mem_nhds b0).mono fun y hy => ?_)
    exact logLik_sumRows h hy (Real.exp_pos _)
  -- in the log rate
  have d2 : HasDerivAt (fun y => G (b x, y)) (rateSum rows (b x) (Real.exp (c x))) (c x) := by
    have a := hasDeriv_rateSum h b0 (div_pos (Real.exp_pos (c x)) b0)
    have p := (Real.hasDerivAt_exp (c x)).div_const (b x)
    refine (HasDerivAt.comp (c x) a p).congr_deriv ?_
    rw [div_mul_cancel₀ _ b0.ne']
    have e : (sumRows rows fun row => row.inRate (b x) (Real.exp (c x)) / (Real.exp (c x) / b x)) = rateSum rows (b x) (Real.exp (c x)) / (Real.exp (c x) / b x) := by
      unfold rateSum sumRows; simp only [div_eq_mul_inv _ (Real.exp (c x) / b x)]; rw [List.sum_map_mul_right]
    rw [e, div_mul_cancel₀ _ (div_pos (Real.exp_pos (c x)) b0).ne']
  have e1 : fderiv ℝ G (b x, c x) (1, 0) = lineSum rows 0 (b x) (Real.exp (c x)) :=
    (HasFDerivAt.comp_hasDerivAt (b x) (f := fun y => (y, c x)) F ((hasDerivAt_id (b x)).prodMk (hasDerivAt_const (b x) (c x)))).unique d1
  have e2 : fderiv ℝ G (b x, c x) (0, 1) = rateSum rows (b x) (Real.exp (c x)) :=
    (HasFDerivAt.comp_hasDerivAt (c x) (f := fun y => (b x, y)) F ((hasDerivAt_const (c x) (b x)).prodMk (hasDerivAt_id (c x)))).unique d2
  refine (HasFDerivAt.comp_hasDerivAt x (f := fun x => (b x, c x)) F (hb.prodMk hc)).congr_deriv ?_
  have : ((b', c') : ℝ × ℝ) = b' • (1, 0) + c' • (0, 1) := by simp
  rw [this, map_add, map_smul, map_smul, e1, e2, smul_eq_mul, smul_eq_mul]

end real

/-- A function that is real on a stretch of the axis has a real slope there. -/
lemma slope_real {f : ℂ → ℂ} {a b x : ℝ} (hab : a < b) (hx : x ∈ Icc a b) (hf : DifferentiableAt ℂ f x) (real : ∀ y ∈ Icc a b, (f y).im = 0) : (deriv f x).im = 0 := by
  have d : HasDerivAt (fun y : ℝ => (f y).im) (deriv f x).im x := by
    have := hf.hasDerivAt.comp_ofReal
    exact (imCLM.hasFDerivAt.comp_hasDerivAt x this)
  exact (uniqueDiffOn_Icc hab x hx).eq_deriv _ d.hasDerivWithinAt ((hasDerivWithinAt_const x (Icc a b) (0:ℝ)).congr (fun y hy => real y hy) (real x hx))

/-- **The slopes on a ring are those of the log-likelihood.** For a log rate `f` that is analytic, real on the axis, and at which the rows can be worked out (`Safe`), there is an analytic `L` on the ring that is the log-likelihood at the shape `β x` and the log rate `f x` for each real `x` in it. Its slope is `cAlong`, with the slopes of `f` and `β`. -/
theorem lik_along {rows : List Row} (h : ∀ row ∈ rows, row.Legal) {D : Set ℂ} {γ : ℝ → ℂ} {β κ : ℂ → ℂ} (C : Chart D γ β κ) {f : ℂ → ℂ} (af : AnalyticOnNhd ℂ f D)
    (safe : ∀ v ∈ D, Safe rows (β v) (exp (f v))) (real : ∀ x : ℝ, (x : ℂ) ∈ D → β x = ((β x).re : ℂ) ∧ f x = ((f x).re : ℂ)) :
    ∃ L : ℂ → ℂ, AnalyticOnNhd ℂ L D ∧ (∀ x : ℝ, (x : ℂ) ∈ D → L x = (rateLik rows (β x).re (Real.exp (f x).re / (β x).re) : ℝ)) ∧
      ∀ v ∈ D, HasDerivAt L (cAlong rows (deriv f v) (deriv β v) (β v) (exp (f v))) v := by
  set g : ℂ → ℂ := fun v => cAlong rows (deriv f v) (deriv β v) (β v) (exp (f v)) with hg
  have ag : AnalyticOnNhd ℂ g D := fun v hv => by
    have pt : AnalyticAt ℂ (fun v => (β v, exp (f v))) v := (C.shape v hv).prod (af v hv).cexp
    have a1 : AnalyticAt ℂ (fun v => cRate rows (β v) (exp (f v))) v := (cRate_analytic h (safe v hv)).comp_of_eq (f := fun v => (β v, exp (f v))) pt rfl
    have a2 : AnalyticAt ℂ (fun v => cAlong rows 0 1 (β v) (exp (f v))) v := (cAlong_analytic h (safe v hv) 0 1).comp_of_eq (f := fun v => (β v, exp (f v))) pt rfl
    refine (((af v hv).deriv.mul a1).add ((C.shape v hv).deriv.mul a2)).congr (Eventually.of_forall fun v => ?_)
    exact (cAlong_split rows _ _ _ _).symm
  -- a function with this slope, on a convex set about the ring
  obtain ⟨δ, δ0, sub⟩ := C.loop.compact.exists_thickening_subset_open (isOpen_analyticAt ℂ g) fun v hv => ag v hv
  have op : IsOpen (Metric.thickening δ D) := Metric.isOpen_thickening
  have cv : Convex ℝ (Metric.thickening δ D) := C.loop.convex.thickening δ
  obtain ⟨L₀, hL₀⟩ := cv.exists_forall_hasDerivWithinAt (𝕜 := ℂ) (f := g) fun v hv => (sub hv).differentiableAt.differentiableWithinAt
  have dL₀ : ∀ v ∈ Metric.thickening δ D, HasDerivAt L₀ (g v) v := fun v hv => (hL₀ v hv).hasDerivAt (op.mem_nhds hv)
  have inn : D ⊆ Metric.thickening δ D := Metric.self_subset_thickening δ0 D
  have aL₀ : AnalyticOnNhd ℂ L₀ D := fun v hv => DifferentiableOn.analyticAt (fun w hw => (dL₀ w hw).differentiableAt.differentiableWithinAt) (op.mem_nhds (inn hv))
  let F : ℝ → ℝ := fun x => rateLik rows (β x).re (Real.exp (f x).re / (β x).re)
  -- the two differ by a number on the axis
  have key : ∀ a b : ℝ, (a : ℂ) ∈ D → (b : ℂ) ∈ D → a < b → L₀ a - F a = L₀ b - F b := fun a b ha hb hab => by
    have seg : ∀ y ∈ Icc a b, (y : ℂ) ∈ D := fun y hy => by
      have cv : Convex ℝ {x : ℝ | (x : ℂ) ∈ D} := C.loop.convex.linear_preimage ofRealCLM.toLinearMap
      exact cv.ordConnected.out ha hb hy
    have d : ∀ y ∈ Icc a b, HasDerivWithinAt (fun y : ℝ => L₀ y - (F y : ℂ)) 0 (Icc a b) y := fun y hy => by
      have hyD := seg y hy
      have dβ := (C.shape y hyD).differentiableAt
      have df := (af y hyD).differentiableAt
      have rβ := slope_real hab hy dβ fun z hz => by rw [(real z (seg z hz)).1, ofReal_im]
      have rf := slope_real hab hy df fun z hz => by rw [(real z (seg z hz)).2, ofReal_im]
      have m1 : HasDerivAt (fun y : ℝ => (β y).re) (deriv β y).re y := reCLM.hasFDerivAt.comp_hasDerivAt y dβ.hasDerivAt.comp_ofReal
      have m2 : HasDerivAt (fun y : ℝ => (f y).re) (deriv f y).re y := reCLM.hasFDerivAt.comp_hasDerivAt y df.hasDerivAt.comp_ofReal
      have b0 : 0 < (β y).re := (safe y hyD).1
      have m := (lik_moves h m1 m2 b0).ofReal_comp
      refine ((dL₀ y (inn hyD)).comp_ofReal.sub m).hasDerivWithinAt.congr_deriv ?_
      have eβ : deriv β y = ((deriv β y).re : ℂ) := (Complex.ext rfl (by rw [rβ, ofReal_im]))
      have ef : deriv f y = ((deriv f y).re : ℂ) := (Complex.ext rfl (by rw [rf, ofReal_im]))
      have e1 : cRate rows (β y) (exp (f y)) = (rateSum rows (β y).re (Real.exp (f y).re) : ℝ) := by
        conv_lhs => rw [(real y hyD).1, (real y hyD).2, ← ofReal_exp, cRate_real h]
      have e2 : cAlong rows 0 1 (β y) (exp (f y)) = (lineSum rows 0 (β y).re (Real.exp (f y).re) : ℝ) := by
        conv_lhs => rw [(real y hyD).1, (real y hyD).2, ← ofReal_exp, ← ofReal_zero, cAlong_real h b0]
      show cAlong rows (deriv f y) (deriv β y) (β y) (exp (f y)) - _ = 0
      rw [cAlong_split, e1, e2]
      push_cast
      nth_rw 1 [eβ, ef]
      ring
    have := (convex_Icc a b).norm_image_sub_le_of_norm_hasDerivWithin_le (C := 0) d (fun y _ => by rw [norm_zero]) (left_mem_Icc.mpr hab.le) (right_mem_Icc.mpr hab.le)
    rw [zero_mul] at this
    exact (sub_eq_zero.mp (norm_le_zero_iff.mp this)).symm
  by_cases ex : ∃ x : ℝ, (x : ℂ) ∈ D
  · obtain ⟨x₀, hx₀⟩ := ex
    refine ⟨fun v => L₀ v - (L₀ x₀ - F x₀), fun v hv => (aL₀ v hv).sub analyticAt_const, fun x hx => ?_, fun v hv => (dL₀ v (inn hv)).sub_const _⟩
    have : L₀ x₀ - F x₀ = L₀ x - F x := by
      rcases lt_trichotomy x₀ x with k | k | k
      · exact key x₀ x hx₀ hx k
      · rw [k]
      · exact (key x x₀ hx hx₀ k).symm
    show L₀ x - (L₀ x₀ - F x₀) = F x
    rw [this]; ring
  · exact ⟨L₀, aL₀, fun x hx => absurd ⟨x, hx⟩ ex, fun v hv => dL₀ v (inn hv)⟩

end Surpyval.RingTurns

#print axioms Surpyval.RingTurns.lik_along
