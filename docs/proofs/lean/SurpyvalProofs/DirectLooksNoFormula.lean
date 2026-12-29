import SurpyvalProofs.DirectLooksPasses
import SurpyvalProofs.DirectLooksAlgebraic

/-!
# No algebraic function gives the Weibull shape for three ages or more

Theorem 2 of `docs/proofs/weibull_direct_looks.rst`. There are `n i` units at the age with the log `y i`, `r i` of them failed. `IsShape n r y b` says that `b` is the best shape: the root above 0 of the page's
equation (1). On no open set of the log ages is it an algebraic function of them (`no_algebraic_shape`), whatever the constants, complex ones too.
-/

open Set Filter Topology Finset

namespace Surpyval.DirectLooksNoFormula

open DirectLooksPasses DirectLooksAlgebraic

/-! ## From complex constants to real ones -/

/-- A polynomial with complex coefficients that is 0 at real places gives one with real coefficients. -/
lemma real_constants {σ : Type*} {A : MvPolynomial σ ℂ} (hA : A ≠ 0) :
    ∃ B : MvPolynomial σ ℝ, B ≠ 0 ∧ ∀ x : σ → ℝ, MvPolynomial.eval (fun i => (x i : ℂ)) A = 0 → MvPolynomial.eval x B = 0 := by
  classical
  obtain ⟨d0, hd0⟩ := MvPolynomial.ne_zero_iff.mp hA
  have part : ∀ φ : ℂ →ₗ[ℝ] ℝ, φ (A.coeff d0) ≠ 0 →
      ∃ B : MvPolynomial σ ℝ, B ≠ 0 ∧ ∀ x : σ → ℝ, MvPolynomial.eval (fun i => (x i : ℂ)) A = 0 → MvPolynomial.eval x B = 0 := by
    intro φ hφ
    refine ⟨∑ d ∈ A.support, MvPolynomial.monomial d (φ (A.coeff d)), MvPolynomial.ne_zero_iff.mpr ⟨d0, ?_⟩, fun x hx => ?_⟩
    · rw [MvPolynomial.coeff_sum, Finset.sum_eq_single d0]
      · rwa [MvPolynomial.coeff_monomial, ite_eq_left rfl]
      · intro d _ hd; rw [MvPolynomial.coeff_monomial, ite_eq_right hd.symm]
      · intro h; exact absurd (MvPolynomial.mem_support_iff.mpr hd0) h
    · rw [map_sum]
      rw [MvPolynomial.eval_eq] at hx
      have := congrArg φ hx
      rw [map_zero, map_sum] at this
      rw [← this]
      refine Finset.sum_congr rfl fun d _ => ?_
      rw [MvPolynomial.eval_monomial, Finsupp.prod]
      have e : A.coeff d * ∏ i ∈ d.support, (x i : ℂ) ^ d i = (∏ i ∈ d.support, x i ^ d i : ℝ) • A.coeff d := by
        rw [Complex.real_smul]; push_cast; ring
      rw [e, map_smul, smul_eq_mul, mul_comm]
  by_cases h : (A.coeff d0).re = 0
  · refine part Complex.imLm fun h' => hd0 (Complex.ext h h')
  · exact part Complex.reLm h

/-! ## The shape -/

variable {ι : Type*} [Fintype ι]

/-- `u i`: the log age less the mean log age of the failures, `r i` of them at `y i`. -/
noncomputable def offMean (r y : ι → ℝ) (i : ι) : ℝ := y i - (∑ l, r l * y l) / ∑ l, r l

/-- `b` is the best shape: the root above 0 of the page's equation (1). -/
def IsShape (n r y : ι → ℝ) (b : ℝ) : Prop := 0 < b ∧ ∑ i, n i * (b * offMean r y i - 1) * Real.exp (b * offMean r y i) = 0

lemma isShape_shapeP {n r y : ι → ℝ} {b : ℝ} (h : IsShape n r y b) : shapeP Finset.univ n (offMean r y) b = 0 := by
  rw [← h.2, shapeP]; exact Finset.sum_congr rfl fun i _ => by ring

/-- It is that of `looksG`, the page's `G`, where some age is above the mean of the failures. -/
theorem isShape_iff {n r y : ι → ℝ} (hn : ∀ i, 0 < n i) (hM : ∃ i, 0 < offMean r y i) (b : ℝ) : IsShape n r y b ↔ 0 < b ∧ looksG Finset.univ n (offMean r y) b = 0 := by
  obtain ⟨i, hi⟩ := hM
  refine and_congr_right fun hb => ?_
  rw [looksG_zero (fun i _ => hn i) ⟨i, Finset.mem_univ i, hi⟩ hb, shapeP]
  rw [Finset.sum_congr rfl fun i _ => (by ring : n i * (b * offMean r y i - 1) * Real.exp (b * offMean r y i) = n i * (Real.exp (b * offMean r y i) * (b * offMean r y i - 1)))]

lemma shape_ages {n r y : ι → ℝ} (hn : ∀ i, 0 < n i) [Nonempty ι] {b : ℝ} (h : IsShape n r y b) : ∃ i, 0 < offMean r y i := by
  by_contra hc
  push Not at hc
  have := shapeP_neg (S := Finset.univ) (u := offMean r y) (fun i _ => hn i) Finset.univ_nonempty (fun i _ => hc i) h.1
  rw [isShape_shapeP h] at this
  exact lt_irrefl _ this

lemma shape_unique {n r y : ι → ℝ} (hn : ∀ i, 0 < n i) [Nonempty ι] {b b' : ℝ} (h : IsShape n r y b) (h' : IsShape n r y b') : b = b' := by
  obtain ⟨i, hi⟩ := shape_ages hn h
  exact (running_root (S := Finset.univ) (u := offMean r y) (fun i _ => hn i) ⟨i, Finset.mem_univ i, hi⟩).unique ⟨h.1, isShape_shapeP h⟩ ⟨h'.1, isShape_shapeP h'⟩

/-! ## One age moves -/

variable [DecidableEq ι]

lemma offMean_line (r y : ι → ℝ) (m i : ι) (t : ℝ) :
    offMean r (Function.update y m t) i = (if i = m then t else y i) - (∑ l ∈ univ.erase m, r l * y l + r m * t) / ∑ l, r l := by
  unfold offMean
  rw [← Finset.add_sum_erase _ _ (Finset.mem_univ m), Function.update_self, Function.update_apply]
  rw [Finset.sum_congr rfl fun l hl => by rw [Function.update_of_ne (Finset.ne_of_mem_erase hl)]]
  rw [add_comm (r m * t)]

omit [Fintype ι] [DecidableEq ι] in
/-- The theorem on implicit functions, for one number of one, analytic. -/
lemma implicit_analytic {F : ℝ × ℝ → ℝ} (an : ContDiff ℝ ⊤ F) {t0 b0 : ℝ} (hs : fderiv ℝ F (t0, b0) (0, 1) ≠ 0) :
    ∃ ψ : ℝ → ℝ, AnalyticAt ℝ ψ t0 ∧ ψ t0 = b0 ∧ ∀ᶠ t in 𝓝 t0, F (t, ψ t) = F (t0, b0) := by
  have cdf : ContDiffAt ℝ ⊤ F (t0, b0) := an.contDiffAt
  have inv : (fderiv ℝ F (t0, b0) ∘L .inr ℝ ℝ ℝ).IsInvertible := by
    refine ⟨ContinuousLinearEquiv.unitsEquivAut ℝ (Units.mk0 _ hs), ?_⟩
    ext; simp
  have tne : (⊤ : WithTop ℕ∞) ≠ 0 := by simp
  exact ⟨cdf.implicitFunction tne inv, (cdf.contDiffAt_implicitFunction tne inv).analyticAt, cdf.implicitFunction_apply_self tne inv, cdf.eventually_apply_implicitFunction tne inv⟩

/-- The best shape is an analytic function of the one age that moves. -/
lemma shape_analytic {n r y : ι → ℝ} (hn : ∀ i, 0 < n i) [Nonempty ι] {m : ι} {I : Set ℝ} (hI : IsOpen I) {b : ℝ → ℝ} (hb : ∀ t ∈ I, IsShape n r (Function.update y m t) (b t)) :
    AnalyticOnNhd ℝ b I := by
  intro t0 ht0
  obtain ⟨F, hF⟩ : ∃ F : ℝ × ℝ → ℝ, F = fun w => ∑ i, n i * (w.2 * offMean r (Function.update y m w.1) i - 1) * Real.exp (w.2 * offMean r (Function.update y m w.1) i) := ⟨_, rfl⟩
  have an : ContDiff ℝ ⊤ F := by
    rw [hF]
    simp only [offMean_line]
    refine ContDiff.sum fun i _ => ?_
    by_cases h : i = m
    · simp only [h, ite_true]; fun_prop
    · simp only [h, ite_false]; fun_prop
  have F0 : F (t0, b t0) = 0 := by rw [hF]; exact (hb t0 ht0).2
  -- the slope in the shape
  obtain ⟨i0, hi0⟩ := shape_ages hn (hb t0 ht0)
  have eF : ∀ c, F (t0, c) = shapeP Finset.univ n (offMean r (Function.update y m t0)) c := fun c => by
    rw [hF, shapeP]; exact Finset.sum_congr rfl fun i _ => by ring
  have hs : fderiv ℝ F (t0, b t0) (0, 1) ≠ 0 := by
    have d1 := (an.differentiable (by simp)) (t0, b t0)
    have d2 : HasDerivAt (fun c => F (t0, c)) (fderiv ℝ F (t0, b t0) (0, 1)) (b t0) :=
      d1.hasFDerivAt.comp_hasDerivAt (b t0) ((hasDerivAt_const (b t0) t0).prodMk (hasDerivAt_id (b t0)))
    have d3 : HasDerivAt (fun c => F (t0, c)) (shapeP' Finset.univ n (offMean r (Function.update y m t0)) (b t0)) (b t0) := by
      simp only [eF]; exact hasDeriv_shapeP _
    rw [d2.unique d3]
    exact (mul_pos (hb t0 ht0).1 (expSum2_pos (fun i _ => hn i) ⟨i0, Finset.mem_univ i0, hi0.ne'⟩ _)).ne'
  obtain ⟨ψ, h1, h2, h3⟩ := implicit_analytic an hs
  refine h1.congr ?_
  have pos : ∀ᶠ t in 𝓝 t0, 0 < ψ t := h1.continuousAt.eventually_const_lt (by rw [h2]; exact (hb t0 ht0).1)
  filter_upwards [h3, pos, hI.mem_nhds ht0] with t k1 k2 k3
  refine shape_unique hn ⟨k2, ?_⟩ (hb t k3)
  rw [F0, hF] at k1; exact k1

/-! ## Theorem 2 -/

/-- The polynomial in the moving age and the shape that is left when the other ages are held. -/
noncomputable def held (y : ι → ℝ) (m : ι) : MvPolynomial (Option ι) ℝ →ₐ[ℝ] Polynomial (Polynomial ℝ) :=
  MvPolynomial.aeval fun o => o.elim Polynomial.X fun i => if i = m then Polynomial.C Polynomial.X else Polynomial.C (Polynomial.C (y i))

omit [Fintype ι] in
lemma held_val (y : ι → ℝ) (m : ι) (A : MvPolynomial (Option ι) ℝ) (t b : ℝ) :
    (held y m A).evalEval t b = MvPolynomial.eval (fun o => o.elim b (Function.update y m t)) A := by
  induction A using MvPolynomial.induction_on with
  | C a =>
    have : held y m (MvPolynomial.C a) = Polynomial.C (Polynomial.C a) := (held y m).commutes a
    rw [this, MvPolynomial.eval_C, Polynomial.evalEval, Polynomial.eval_C, Polynomial.eval_C]
  | add p q hp hq => rw [map_add, Polynomial.evalEval_add, hp, hq, map_add]
  | mul_X p o hp =>
    have e : (held y m (MvPolynomial.X o)).evalEval t b = o.elim b (Function.update y m t) := by
      rw [held, MvPolynomial.aeval_X]
      cases o with
      | none => simp only [Option.elim]; rw [Polynomial.evalEval, Polynomial.eval_X, Polynomial.eval_C]
      | some i =>
        simp only [Option.elim]
        by_cases h : i = m
        · rw [ite_eq_left h, h, Function.update_self, Polynomial.evalEval, Polynomial.eval_C, Polynomial.eval_X]
        · rw [ite_eq_right h, Function.update_of_ne h, Polynomial.evalEval, Polynomial.eval_C, Polynomial.eval_C]
    rw [map_mul, Polynomial.evalEval_mul, hp, e, map_mul, MvPolynomial.eval_X]

/-- In a line in `t`, `p + q t`, that is 0 on an interval, both numbers are 0. -/
lemma line_zero {I : Set ℝ} (hI : IsOpen I) (hne : I.Nonempty) {p q : ℝ} (h : ∀ t ∈ I, p + q * t = 0) : p = 0 ∧ q = 0 := by
  obtain ⟨t, ht⟩ := hne
  obtain ⟨ε, hε, hb⟩ := Metric.isOpen_iff.mp hI t ht
  have h1 := h t ht
  have h2 := h (t + ε / 2) (hb (by rw [Metric.mem_ball, Real.dist_eq]; rw [add_sub_cancel_left, abs_of_pos (by linarith)]; linarith))
  have : q = 0 := by
    have : q * (ε / 2) = 0 := by linarith
    exact (mul_eq_zero.mp this).resolve_right (by linarith)
  exact ⟨by rw [this] at h1; linarith, this⟩

/-- **The heart of Theorem 2**: along one age that moves the best shape is no algebraic function. -/
theorem no_algebraic_line {n r y : ι → ℝ} (h3 : 3 ≤ Fintype.card ι) (hn : ∀ i, 0 < n i) (hr : ∀ i, 0 ≤ r i) (hR : 0 < ∑ i, r i) {m : ι} {I : Set ℝ} (hI : IsOpen I)
    (hIc : IsPreconnected I) (hne : I.Nonempty) (hy : ∀ i l, i ≠ m → l ≠ m → i ≠ l → y i ≠ y l) {b : ℝ → ℝ} (hb : ∀ t ∈ I, IsShape n r (Function.update y m t) (b t)) :
    ¬AlgFn I b := by
  intro alg
  have : Nonempty ι := ⟨m⟩
  obtain ⟨R, hRd⟩ : ∃ R, R = ∑ i, r i := ⟨_, rfl⟩
  obtain ⟨Y, hY⟩ : ∃ Y, Y = ∑ l ∈ univ.erase m, r l * y l := ⟨_, rfl⟩
  obtain ⟨u, hu⟩ : ∃ u : ι → ℝ → ℝ, u = fun i t => offMean r (Function.update y m t) i := ⟨_, rfl⟩
  have eu : ∀ i t, u i t = (if i = m then t else y i) - (Y + r m * t) / R := fun i t => by rw [hu, hY, hRd]; exact offMean_line r y m i t
  have bpos : ∀ t ∈ I, 0 < b t := fun t ht => (hb t ht).1
  have algu : ∀ i, AlgFn I (u i) := fun i => by
    by_cases h : i = m
    · refine (AlgFn.poly (I := I) (Polynomial.X - Polynomial.C (Y / R) - Polynomial.C (r m / R) * Polynomial.X)).congr hI fun t _ => ?_
      rw [eu, ite_eq_left h]; simp; ring
    · refine (AlgFn.poly (I := I) (Polynomial.C (y i) - Polynomial.C (Y / R) - Polynomial.C (r m / R) * Polynomial.X)).congr hI fun t _ => ?_
      rw [eu, ite_eq_right h]; simp; ring
  have algf : ∀ i, AlgFn I fun t => b t * u i t := fun i => alg.mul hIc hne (algu i)
  have eq1 : ∀ t ∈ I, ∑ i, n i * (b t * u i t - 1) * Real.exp (b t * u i t) = 0 := fun t ht => by rw [hu]; exact (hb t ht).2
  -- a term that is alone has `b u = 1`
  have alone : ∀ o, (∀ l, l ≠ o → ¬∃ c, ∀ t ∈ I, b t * u o t - b t * u l t = c) → ∀ t ∈ I, b t * u o t = 1 := fun o h t ht => by
    have := exp_sum_alone hIc hne hI (f := fun i t => b t * u i t) (a := fun i t => n i * (b t * u i t - 1)) univ (fun i _ => algf i)
      (fun i _ => (AlgFn.const (n i)).mul hIc hne ((algf i).sub hIc hne (AlgFn.const 1))) eq1 (Finset.mem_univ o) (fun l _ => h l) t ht
    have := (mul_eq_zero.mp this).resolve_left (hn o).ne'
    linarith
  obtain ⟨t0, ht0⟩ := id hne
  -- two ages that stand still cannot both have `b u = 1`
  have two : ∀ i l, i ≠ m → l ≠ m → i ≠ l → (∀ t ∈ I, b t * u i t = 1) → ¬∀ t ∈ I, b t * u l t = 1 := fun i l hi hl hil h1 h2 => by
    have e1 := h1 t0 ht0
    have e2 := h2 t0 ht0
    rw [eu, ite_eq_right hi] at e1
    rw [eu, ite_eq_right hl] at e2
    have : b t0 * (y i - y l) = 0 := by linear_combination e1 - e2
    exact hy i l hi hl hil (sub_eq_zero.mp ((mul_eq_zero.mp this).resolve_left (bpos t0 ht0).ne'))
  by_cases hc : ∃ c, ∀ t ∈ I, b t = c
  · -- 1. `b` is constant
    obtain ⟨c, hc⟩ := hc
    have c0 : 0 < c := by rw [← hc t0 ht0]; exact bpos t0 ht0
    have one := alone m fun l hl ⟨c', h⟩ => by
      have := line_zero hI hne (p := -(c * y l) - c') (q := c) fun t ht => by
        have := h t ht
        rw [eu, eu, ite_eq_left rfl, ite_eq_right hl, hc t ht] at this
        linear_combination this
      linarith [this.2]
    have := line_zero hI hne (p := -(c * Y) - R) (q := c * (R - r m)) fun t ht => by
      have := one t ht
      rw [eu, ite_eq_left rfl, hc t ht] at this
      have hR' : R ≠ 0 := by rw [hRd]; exact hR.ne'
      field_simp at this
      linear_combination this
    have hrm : R = r m := by linarith [(mul_eq_zero.mp this.2).resolve_left c0.ne']
    -- so all failures are at the age that moves
    have z : ∀ l ∈ univ.erase m, r l = 0 := by
      have : ∑ l ∈ univ.erase m, r l = 0 := by
        have := Finset.add_sum_erase univ r (Finset.mem_univ m)
        linarith
      exact (Finset.sum_eq_zero_iff_of_nonneg fun l _ => hr l).mp this
    have Y0 : Y = 0 := by rw [hY]; exact Finset.sum_eq_zero fun l hl => by rw [z l hl, zero_mul]
    rw [Y0, mul_zero, neg_zero, zero_sub, neg_eq_zero] at this
    rw [hRd] at this
    exact hR.ne' this.1
  · -- a difference of two ages that stand still
    have still : ∀ i l, i ≠ m → l ≠ m → l ≠ i → ¬∃ c, ∀ t ∈ I, b t * u i t - b t * u l t = c := fun i l hi hl hil ⟨c, h⟩ => by
      refine hc ⟨c / (y i - y l), fun t ht => ?_⟩
      have d : y i - y l ≠ 0 := sub_ne_zero.mpr (hy i l hi hl hil.symm)
      have := h t ht
      rw [eu, eu, ite_eq_right hi, ite_eq_right hl] at this
      rw [eq_div_iff d]; linear_combination this
    -- three ages: the one that moves and two others
    have card : 2 ≤ (univ.erase m).card := by rw [Finset.card_erase_of_mem (Finset.mem_univ m), Finset.card_univ]; omega
    by_cases hj : ∃ j, j ≠ m ∧ ∃ c, ∀ t ∈ I, b t * (t - y j) = c
    · -- 2.
      obtain ⟨j, hjm, c, hj⟩ := hj
      have off : ∀ i, i ≠ m → i ≠ j → ∀ t ∈ I, b t * u i t = 1 := fun i hi hij => alone i fun l hl => by
        by_cases hlm : l = m
        · subst hlm
          rintro ⟨c', h⟩
          refine hc ⟨(c + c') / (y i - y j), fun t ht => ?_⟩
          have d : y i - y j ≠ 0 := sub_ne_zero.mpr (hy i j hi hjm hij)
          have h1 := h t ht
          rw [eu, eu, ite_eq_right hi, ite_eq_left rfl] at h1
          rw [eq_div_iff d]; linear_combination h1 + hj t ht
        · exact still i l hi hlm hl
      obtain ⟨i, hi, hij⟩ : ∃ i ∈ univ.erase m, i ≠ j := by
        by_contra h
        push Not at h
        have : univ.erase m ⊆ {j} := fun i hi => Finset.mem_singleton.mpr (h i hi)
        have := Finset.card_le_card this
        rw [Finset.card_singleton] at this; omega
      have him := Finset.ne_of_mem_erase hi
      have only : ∀ l, l = m ∨ l = j ∨ l = i := fun l => by
        by_contra h
        push Not at h
        exact two i l him h.1 h.2.2.symm (off i him hij) (off l h.1 h.2.1)
      have hR' : R ≠ 0 := by rw [hRd]; exact hR.ne'
      have uni : (univ : Finset ι) = {m, j, i} := by ext l; simpa using only l
      have hY' : Y = r j * y j + r i * y i := by
        rw [hY]
        have : univ.erase m = {j, i} := by
          ext l; simp only [Finset.mem_erase, Finset.mem_univ, and_true, Finset.mem_insert, Finset.mem_singleton]
          constructor
          · intro h; exact (only l).resolve_left h
          · rintro (rfl | rfl); exacts [hjm, him]
        rw [this, Finset.sum_pair hij.symm]
      have hRs : R = r m + r j + r i := by
        rw [hRd, uni, Finset.sum_insert (by simp [hjm.symm, him.symm]), Finset.sum_pair hij.symm]; ring
      -- `t - y_j = c u_i`, both linear in `t`
      have lin := line_zero hI hne (p := -(R * y j) - c * (R * y i - Y)) (q := R + c * r m) fun t ht => by
        have h1 := off i him hij t ht
        have h2 := hj t ht
        have b0 := (bpos t ht).ne'
        have h3 : t - y j = c * u i t := by
          have : b t * (t - y j) = b t * (c * u i t) := by rw [h2]; linear_combination (-c) * h1
          exact mul_left_cancel₀ b0 this
        rw [eu, ite_eq_right him] at h3
        field_simp at h3
        linear_combination h3
      -- at `t = y_j`
      have at' : c * ((r m + r j) * (y i - y j)) = 0 := by
        have h1 := lin.1
        have h2 := lin.2
        rw [hY', hRs] at h1
        rw [hRs] at h2
        linear_combination (-1 : ℝ) * h1 - y j * h2
      have dij : y i - y j ≠ 0 := sub_ne_zero.mpr (hy i j him hjm hij)
      have c0 : c ≠ 0 := fun h => by
        have h2 := lin.2
        rw [h, zero_mul, add_zero] at h2
        exact hR' h2
      have rs : r m + r j = 0 := (mul_eq_zero.mp ((mul_eq_zero.mp at').resolve_left c0)).resolve_right dij
      have rm0 : r m = 0 := by linarith [hr m, hr j]
      have rj0 : r j = 0 := by linarith [hr m, hr j]
      -- all failures are at `y_i`, whose `u` is 0
      have h1 := off i him hij t0 ht0
      rw [eu, ite_eq_right him, hY', hRs, rm0, rj0] at h1
      have ri : r i ≠ 0 := fun h => hR' (by rw [hRs, rm0, rj0, h]; ring)
      have : y i - (0 * y j + r i * y i + 0 * t0) / (0 + 0 + r i) = 0 := by
        rw [zero_mul, zero_mul, zero_add, zero_add, zero_add, add_zero, mul_div_cancel_left₀ _ ri, sub_self]
      rw [this, mul_zero] at h1
      exact zero_ne_one h1
    · -- 3.
      have off : ∀ i, i ≠ m → ∀ t ∈ I, b t * u i t = 1 := fun i hi => alone i fun l hl => by
        by_cases hlm : l = m
        · subst hlm
          rintro ⟨c, h⟩
          refine hj ⟨i, hi, -c, fun t ht => ?_⟩
          have h1 := h t ht
          rw [eu, eu, ite_eq_right hi, ite_eq_left rfl] at h1
          linear_combination (-1 : ℝ) * h1
        · exact still i l hi hlm hl
      obtain ⟨i, hi, l, hl, hil⟩ := Finset.one_lt_card.mp (by omega : 1 < (univ.erase m).card)
      exact two i l (Finset.ne_of_mem_erase hi) (Finset.ne_of_mem_erase hl) hil (off i (Finset.ne_of_mem_erase hi)) (off l (Finset.ne_of_mem_erase hl))

/-- **Theorem 2** of weibull_direct_looks.rst. With three log ages `y i` or more, `n i` units at each, `r i` of them failed: on no open set of the `y` is the best shape an algebraic function of them. That is, no
polynomial in the log ages and the shape, whatever its constants, is 0 on the whole set, but for that which is 0. -/
theorem no_algebraic_shape {n r : ι → ℝ} (h3 : 3 ≤ Fintype.card ι) (hn : ∀ i, 0 < n i) (hr : ∀ i, 0 ≤ r i) (hR : 0 < ∑ i, r i) {U : Set (ι → ℝ)} (hU : IsOpen U) (hne : U.Nonempty)
    {b : (ι → ℝ) → ℝ} (hb : ∀ y ∈ U, IsShape n r y (b y)) :
    ¬∃ A : MvPolynomial (Option ι) ℂ, A ≠ 0 ∧ ∀ y ∈ U, MvPolynomial.eval (fun o => ((o.elim (b y) y : ℝ) : ℂ)) A = 0 := by
  rintro ⟨A₀, hA₀, hz₀⟩
  obtain ⟨A, hA, hz'⟩ := real_constants hA₀
  have hz : ∀ y ∈ U, MvPolynomial.eval (fun o => o.elim (b y) y) A = 0 := fun y hy => hz' _ (hz₀ y hy)
  obtain ⟨y0, hy0⟩ := hne
  obtain ⟨ε, hε, hball⟩ := Metric.isOpen_iff.mp hU y0 hy0
  -- a place with different ages at which `A` is not 0
  obtain ⟨D, hD⟩ : ∃ D : MvPolynomial (Option ι) ℝ, D = ∏ p ∈ (univ : Finset ι).offDiag, (MvPolynomial.X (some p.1) - MvPolynomial.X (some p.2)) := ⟨_, rfl⟩
  have D0 : D ≠ 0 := by
    rw [hD]
    refine Finset.prod_ne_zero_iff.mpr fun p hp h => ?_
    have := congrArg (MvPolynomial.eval fun o : Option ι => if o = some p.1 then (1:ℝ) else 0) h
    have hpp : p.2 ≠ p.1 := (Finset.mem_offDiag.mp hp).2.2.symm
    simp [hpp] at this
  obtain ⟨x, hx, hx0⟩ : ∃ x : Option ι → ℝ, (∀ i, x (some i) ∈ Metric.ball (y0 i) ε) ∧ MvPolynomial.eval x (A * D) ≠ 0 := by
    by_contra h
    push Not at h
    refine mul_ne_zero hA D0 (MvPolynomial.funext_set (fun o : Option ι => o.elim univ fun i => Metric.ball (y0 i) ε) ?_ fun x hx => ?_)
    · rintro (_ | i)
      · exact infinite_univ
      · exact infinite_of_mem_nhds (y0 i) (Metric.ball_mem_nhds _ hε)
    · rw [map_zero]; exact h x fun i => hx (some i) (mem_univ _)
  rw [map_mul] at hx0
  have hxA := left_ne_zero_of_mul hx0
  have hxD := right_ne_zero_of_mul hx0
  obtain ⟨y, hy⟩ : ∃ y : ι → ℝ, y = fun i => x (some i) := ⟨_, rfl⟩
  have diff : ∀ i l, i ≠ l → y i ≠ y l := fun i l hil h => by
    apply hxD
    rw [hD, map_prod]
    refine Finset.prod_eq_zero (i := (i, l)) (Finset.mem_offDiag.mpr ⟨Finset.mem_univ i, Finset.mem_univ l, hil⟩) ?_
    simp only [map_sub, MvPolynomial.eval_X]
    rw [hy] at h; exact sub_eq_zero.mpr h
  have : Nonempty ι := Fintype.card_pos_iff.mp (by omega)
  let m : ι := Classical.arbitrary ι
  obtain ⟨I, hI⟩ : ∃ I, I = Metric.ball (y0 m) ε := ⟨_, rfl⟩
  have inU : ∀ t ∈ I, Function.update y m t ∈ U := fun t ht => hball (by
    rw [ball_pi y0 hε]
    intro i _
    by_cases h : i = m
    · rw [h, Function.update_self]; rw [hI] at ht; exact ht
    · rw [Function.update_of_ne h, hy]; exact hx i)
  have Io : IsOpen I := by rw [hI]; exact Metric.isOpen_ball
  have Ic : IsPreconnected I := by rw [hI]; exact (convex_ball (y0 m) ε).isPreconnected
  have In : I.Nonempty := by rw [hI]; exact ⟨y0 m, Metric.mem_ball_self hε⟩
  have hbI : ∀ t ∈ I, IsShape n r (Function.update y m t) (b (Function.update y m t)) := fun t ht => hb _ (inU t ht)
  refine no_algebraic_line h3 hn hr hR Io Ic In (fun i l _ _ => diff i l) hbI ⟨shape_analytic hn Io hbI, held y m A, fun h => hxA ?_, fun t ht => ?_⟩
  · have := held_val y m A (y m) (x none)
    rw [h, Polynomial.evalEval_zero, Function.update_eq_self] at this
    have e : (fun o : Option ι => o.elim (x none) y) = x := by
      funext o
      cases o with
      | none => rfl
      | some i => simp [hy]
    rw [e] at this
    exact this.symm
  · rw [held_val]; exact hz _ (inU t ht)

/-! ## Expressions with roots -/

/-- What is made of the log ages and constants of any kind, complex ones too, with `+`, `-`, `*`, `/` and roots, on the set `U` of the log ages. (`-x` is `(-1) * x`, and `x / z` is `x * z⁻¹`; a root of the order `k`
is any function whose power `k` is the one under the root, by whatever branches.) -/
inductive MadeOn (U : Set (ι → ℝ)) : (U → ℂ) → Prop
  | age (i : ι) : MadeOn U fun y => (y.1 i : ℂ)
  | const (c : ℂ) : MadeOn U fun _ => c
  | add {f g : U → ℂ} : MadeOn U f → MadeOn U g → MadeOn U fun y => f y + g y
  | mul {f g : U → ℂ} : MadeOn U f → MadeOn U g → MadeOn U fun y => f y * g y
  | inv {f : U → ℂ} : MadeOn U f → MadeOn U fun y => (f y)⁻¹
  | root {f : U → ℂ} {k : ℕ} (hk : 0 < k) : MadeOn U (fun y => f y ^ k) → MadeOn U f

/-- The functions on `U` as an algebra over the polynomials in the log ages. -/
noncomputable local instance ages (U : Set (ι → ℝ)) : Algebra (MvPolynomial ι ℂ) (U → ℂ) :=
  (RingHom.pi fun y : U => (MvPolynomial.eval fun i => (y.1 i : ℂ))).toAlgebra

omit [Fintype ι] [DecidableEq ι] in
lemma ages_val {U : Set (ι → ℝ)} (p : MvPolynomial ι ℂ) (y : U) : algebraMap (MvPolynomial ι ℂ) (U → ℂ) p y = MvPolynomial.eval (fun i => (y.1 i : ℂ)) p := rfl

omit [Fintype ι] [DecidableEq ι] in
lemma aeval_at {U : Set (ι → ℝ)} (f : U → ℂ) (P : Polynomial (MvPolynomial ι ℂ)) (y : U) :
    Polynomial.aeval f P y = (P.map (MvPolynomial.eval fun i => (y.1 i : ℂ))).eval (f y) := by
  induction P using Polynomial.induction_on' with
  | add p q hp hq => rw [map_add, Pi.add_apply, hp, hq, Polynomial.map_add, Polynomial.eval_add]
  | monomial n a => rw [Polynomial.aeval_monomial, Pi.mul_apply, ages_val, Polynomial.map_monomial, Polynomial.eval_monomial, Pi.pow_apply]

omit [Fintype ι] [DecidableEq ι] in
lemma madeOn_algebraic {U : Set (ι → ℝ)} {f : U → ℂ} (h : MadeOn U f) : IsAlgebraic (MvPolynomial ι ℂ) f := by
  induction h with
  | age i =>
    have : (fun y : U => (y.1 i : ℂ)) = algebraMap (MvPolynomial ι ℂ) (U → ℂ) (MvPolynomial.X i) := funext fun y => by rw [ages_val, MvPolynomial.eval_X]
    rw [this]; exact isAlgebraic_algebraMap _
  | const c =>
    have : (fun _ : U => c) = algebraMap (MvPolynomial ι ℂ) (U → ℂ) (MvPolynomial.C c) := funext fun y => by rw [ages_val, MvPolynomial.eval_C]
    rw [this]; exact isAlgebraic_algebraMap _
  | add _ _ h1 h2 => exact h1.add h2
  | mul _ _ h1 h2 => exact h1.mul h2
  | @inv f _ h1 =>
    obtain ⟨P, hP, hz⟩ := h1
    refine ⟨Polynomial.X * P.reverse, mul_ne_zero Polynomial.X_ne_zero (by rwa [Ne, Polynomial.reverse_eq_zero]), funext fun y => ?_⟩
    rw [map_mul, Pi.mul_apply, Polynomial.aeval_X, Pi.zero_apply]
    by_cases h0 : f y = 0
    · rw [h0, inv_zero, zero_mul]
    · have e : ∀ Q : Polynomial (MvPolynomial ι ℂ), Polynomial.aeval (fun y => (f y)⁻¹) Q y = Q.eval₂ (MvPolynomial.eval fun i => (y.1 i : ℂ)) (f y)⁻¹ := fun Q => by
        rw [aeval_at, Polynomial.eval_map]
      have hzy := congrFun hz y
      rw [aeval_at, Polynomial.eval_map] at hzy
      have : Invertible (f y) := invertibleOfNonzero h0
      have k := Polynomial.eval₂_reverse_eq_zero_iff (MvPolynomial.eval fun i => (y.1 i : ℂ)) (f y) P
      rw [invOf_eq_inv] at k
      rw [e, k.mpr hzy, mul_zero]
  | root hk _ h1 => exact IsAlgebraic.of_pow hk h1

/-- **Theorem 2** of weibull_direct_looks.rst, the second sentence: no expression in the log ages made with `+`, `-`, `*`, `/`, roots and constants of any kind gives the best shape for all samples of an open set. -/
theorem no_root_formula_anywhere {n r : ι → ℝ} (h3 : 3 ≤ Fintype.card ι) (hn : ∀ i, 0 < n i) (hr : ∀ i, 0 ≤ r i) (hR : 0 < ∑ i, r i) {U : Set (ι → ℝ)} (hU : IsOpen U) (hne : U.Nonempty)
    {b : (ι → ℝ) → ℝ} (hb : ∀ y ∈ U, IsShape n r y (b y)) : ¬MadeOn U fun y => (b y : ℂ) := by
  intro h
  obtain ⟨P, hP, hz⟩ := madeOn_algebraic h
  refine no_algebraic_shape h3 hn hr hR hU hne hb ⟨(MvPolynomial.optionEquivLeft ℂ ι).symm P, fun h => hP ?_, fun y hy => ?_⟩
  · simpa using congrArg (MvPolynomial.optionEquivLeft ℂ ι) h
  · have e : ∀ Q : MvPolynomial (Option ι) ℂ, MvPolynomial.eval (fun o => ((o.elim (b y) y : ℝ) : ℂ)) Q =
        ((MvPolynomial.optionEquivLeft ℂ ι Q).map (MvPolynomial.eval fun i => (y i : ℂ))).eval (b y : ℂ) := fun Q => by
      induction Q using MvPolynomial.induction_on with
      | C a => simp [MvPolynomial.optionEquivLeft_C]
      | add p q hp hq => rw [map_add, hp, hq, map_add, Polynomial.map_add, Polynomial.eval_add]
      | mul_X p o hp =>
        rw [map_mul, hp, map_mul, Polynomial.map_mul, Polynomial.eval_mul, MvPolynomial.eval_X]
        cases o with
        | none => rw [MvPolynomial.optionEquivLeft_X_none, Polynomial.map_X, Polynomial.eval_X]; rfl
        | some i => rw [MvPolynomial.optionEquivLeft_X_some, Polynomial.map_C, Polynomial.eval_C, MvPolynomial.eval_X]; rfl
    rw [e, AlgEquiv.apply_symm_apply]
    exact (aeval_at _ P ⟨y, hy⟩).symm.trans (congrFun hz ⟨y, hy⟩)

end Surpyval.DirectLooksNoFormula

#print axioms Surpyval.DirectLooksNoFormula.isShape_iff
#print axioms Surpyval.DirectLooksNoFormula.no_algebraic_line
#print axioms Surpyval.DirectLooksNoFormula.no_algebraic_shape
#print axioms Surpyval.DirectLooksNoFormula.no_root_formula_anywhere
