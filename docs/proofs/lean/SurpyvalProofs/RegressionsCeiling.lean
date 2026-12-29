import SurpyvalProofs.RegressionsBentModels

/-!
# The other baselines: a ceiling without the coefficients

Lemma 5 and Theorem 13 of `docs/proofs/regressions.rst`: `ceiling_above` and `ceiling_touches`, the two forms of a range (`range_odds`, `range_haz`), and a cell (`cell_square`, and `cell_at_zero` where it reaches `b = 0`). What the numbers that they are given have to do with SurPyval's arithmetic is not in here.

A row is taken apart into parts: an exact failure, a running unit, a unit found failed; a range is a running unit at its first age and one found failed at its second. `Part` says which, and `gOf K` is the page's `g_0`, `g_1` or `g_2`.
-/

open Real Set Filter Topology Matrix

namespace Surpyval.RegressionsCeiling

open Surpyval.LS Surpyval.RegressionsLaw Surpyval.RegressionsLine Surpyval.RegressionsConcave Surpyval.RegressionsBent Surpyval.RegressionsCurves

/-! ## The three functions of `z` -/

inductive Part where
  | exact
  | running
  | found

/-- `g_0`, `g_1` and `g_2`. -/
noncomputable def gOf (K : Law) : Part → ℝ → ℝ
  | .exact, z => K.h z
  | .running, z => log (1 - K.F z)
  | .found, z => log (K.F z)

/-- Their slopes. -/
noncomputable def gSlope (K : Law) : Part → ℝ → ℝ
  | .exact, z => K.h' z
  | .running, z => -(K.f z / (1 - K.F z))
  | .found, z => K.f z / K.F z

lemma g_hasDeriv (K : Law) (q : Part) (z : ℝ) : HasDerivAt (gOf K q) (gSlope K q z) z := by
  have q0 := one_sub K z; have p0 := K.F_pos z
  cases q with
  | exact => exact K.slope_h z
  | running => exact (((K.slope_F z).const_sub 1).log q0.ne').congr_deriv (neg_div _ _)
  | found => exact (K.slope_F z).log p0.ne'

lemma g_concave (K : Law) (q : Part) : StrictConcaveOn ℝ univ (gOf K q) := by
  cases q with
  | exact => exact K.strictConcave_h
  | running => exact K.strictConcave_logS
  | found => exact K.strictConcave_logF

/-- Each is below its tangents. -/
lemma g_tangent (K : Law) (q : Part) (z w : ℝ) : gOf K q w ≤ gOf K q z + gSlope K q z * (w - z) := by
  rcases eq_or_ne w z with rfl | hne
  · simp
  · have d1 : HasDerivAt (fun t : ℝ => z + t • (w - z)) (w - z) 0 := by simpa using ((hasDerivAt_id (0 : ℝ)).smul_const (w - z)).const_add z
    have d2 : HasDerivAt (gOf K q) (gSlope K q z) (z + (0 : ℝ) • (w - z)) := by simpa using g_hasDeriv K q z
    have d3 : HasDerivAt (fun t : ℝ => gOf K q (z + t • (w - z))) (gSlope K q z * (w - z)) 0 := by
      have := d2.comp (0 : ℝ) d1; exact this
    exact (RegressionsBest.below_flat (g_concave K q) (mem_univ z) (mem_univ w) hne d3).le

/-- `g*(s)`, the least upper limit of `g(z) - s z`. -/
noncomputable def conj (K : Law) (q : Part) (s : ℝ) : ℝ := ⨆ z, (gOf K q z - s * z)

/-- `g*(s)` is finite. -/
def Finite (K : Law) (q : Part) (s : ℝ) : Prop := BddAbove (range fun z => gOf K q z - s * z)

lemma conj_ge {K : Law} {q : Part} {s : ℝ} (h : Finite K q s) (z : ℝ) : gOf K q z ≤ conj K q s + s * z := by
  have := le_ciSup h z
  unfold conj; linarith

/-- At the slope of a place it is the value there. -/
lemma conj_at (K : Law) (q : Part) (z : ℝ) : Finite K q (gSlope K q z) ∧ conj K q (gSlope K q z) = gOf K q z - gSlope K q z * z := by
  have up : ∀ w, gOf K q w - gSlope K q z * w ≤ gOf K q z - gSlope K q z * z := fun w => by linarith [g_tangent K q z w]
  have fin : Finite K q (gSlope K q z) := ⟨_, by rintro _ ⟨w, rfl⟩; exact up w⟩
  exact ⟨fin, le_antisymm (ciSup_le up) (le_ciSup fin z)⟩

/-- A running unit or one found failed adds at most 0: with the number 0 for its slope it is left out. -/
lemma conj_zero (K : Law) {q : Part} (hq : q ≠ .exact) : Finite K q 0 ∧ conj K q 0 ≤ 0 := by
  have up : ∀ z, gOf K q z - 0 * z ≤ 0 := fun z => by
    rw [zero_mul, sub_zero]
    cases q with
    | exact => exact absurd rfl hq
    | running => exact log_nonpos (one_sub K z).le (by linarith [K.F_pos z])
    | found => exact log_nonpos (K.F_pos z).le (K.F_lt_one z).le
  exact ⟨⟨0, by rintro _ ⟨z, rfl⟩; exact up z⟩, ciSup_le up⟩

/-! ## The likelihood by parts -/

variable {ι : Type*} [Fintype ι] {p : ℕ}

/-- `n` units with the covariates `x`, of which one part is known at the age `y`. -/
structure PartRow (p : ℕ) where
  part : Part
  y : ℝ
  n : ℝ
  x : Fin p → ℝ

/-- What the row adds. -/
noncomputable def partVal (K : Law) (C : Curve) (r : PartRow p) (θ : Fin (p + 2) → ℝ) : ℝ :=
  (match r.part with | .exact => log (θ 0) + log (C.ψ' (vOf θ r.y)) | _ => 0) + gOf K r.part (C.ψ (vOf θ r.y) + gam θ ⬝ᵥ r.x)

/-- The log-likelihood of rows other than ranges; with ranges it is that of their two parts, and at least the likelihood (`range_parts`). -/
noncomputable def partLik (K : Law) (C : Curve) (D : ι → PartRow p) (θ : Fin (p + 2) → ℝ) : ℝ := ∑ i, (D i).n * partVal K C (D i) θ

/-- `B_s(a, b)` of the page. -/
noncomputable def ceil (K : Law) (C : Curve) (D : ι → PartRow p) (s : ι → ℝ) (θ : Fin (p + 2) → ℝ) : ℝ :=
  ∑ i, (D i).n * ((match (D i).part with | .exact => log (θ 0) + log (C.ψ' (vOf θ (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ (D i).y)))

/-- The numbers `s_i` cancel the covariates: the sum of the `n_i s_i x_i` is 0. -/
def Cancels (D : ι → PartRow p) (s : ι → ℝ) : Prop := ∑ i, ((D i).n * s i) • (D i).x = 0

variable {D : ι → PartRow p} {K : Law} {C : Curve}

lemma cancels_dot {s : ι → ℝ} (h : Cancels D s) (γ : Fin p → ℝ) : ∑ i, (D i).n * (s i * (γ ⬝ᵥ (D i).x)) = 0 := by
  have := congrArg (fun u => γ ⬝ᵥ u) h
  simp only [dotProduct_sum, dotProduct_smul, smul_eq_mul, dotProduct_zero] at this
  rw [← this]; exact Finset.sum_congr rfl fun i _ => by ring

/-- **Lemma 5** of regressions.rst: with numbers `s_i` for which each `g_i*` is finite, and that cancel the covariates, the likelihood is below `B_s(a, b)` at every `a`, `b` and `γ`. -/
theorem ceiling_above (hn : ∀ i, 0 ≤ (D i).n) {s : ι → ℝ} (hf : ∀ i, Finite K (D i).part (s i)) (hs : Cancels D s) (θ : Fin (p + 2) → ℝ) : partLik K C D θ ≤ ceil K C D s θ := by
  have key : partLik K C D θ ≤ ceil K C D s θ + ∑ i, (D i).n * (s i * (gam θ ⬝ᵥ (D i).x)) := by
    rw [partLik, ceil, ← Finset.sum_add_distrib]
    refine Finset.sum_le_sum fun i _ => ?_
    rw [← mul_add]
    refine mul_le_mul_of_nonneg_left ?_ (hn i)
    have := conj_ge (hf i) (C.ψ (vOf θ (D i).y) + gam θ ⬝ᵥ (D i).x)
    unfold partVal; linarith
  rwa [cancels_dot hs, add_zero] at key

/-- **Lemma 5**, second sentence: if the `s_i` are the slopes at a place whose `γ` is the best for its `a` and `b`, they cancel the covariates and the two sides are equal there. -/
theorem ceiling_touches {θ : Fin (p + 2) → ℝ} (hb : ∀ θ' : Fin (p + 2) → ℝ, θ' 0 = θ 0 → θ' 1 = θ 1 → partLik K C D θ' ≤ partLik K C D θ) :
    let s := fun i => gSlope K (D i).part (C.ψ (vOf θ (D i).y) + gam θ ⬝ᵥ (D i).x)
    (∀ i, Finite K (D i).part (s i)) ∧ Cancels D s ∧ partLik K C D θ = ceil K C D s θ := by
  intro s
  have canc : Cancels D s := by
    -- the slope along each coefficient is 0
    funext j
    set h : Fin (p + 2) → ℝ := Pi.single j.succ.succ 1 with hh
    have v : ∀ t : ℝ, ∀ y, vOf (θ + t • h) y = vOf θ y := fun t y => by
      have h0 : h 0 = 0 := Pi.single_eq_of_ne (Fin.succ_ne_zero _).symm _
      have h1 : h 1 = 0 := Pi.single_eq_of_ne (by simp [Fin.ext_iff]) _
      simp only [vOf, Pi.add_apply, Pi.smul_apply, h0, h1, smul_zero, add_zero]
    have g : ∀ t : ℝ, ∀ x : Fin p → ℝ, gam (θ + t • h) ⬝ᵥ x = gam θ ⬝ᵥ x + t * x j := fun t x => by
      have : gam (θ + t • h) = gam θ + t • Pi.single j 1 := by
        funext i
        show θ i.succ.succ + t * h i.succ.succ = θ i.succ.succ + t * (Pi.single j 1 : Fin p → ℝ) i
        congr 2
        by_cases e : i = j
        · rw [e, hh]; simp
        · rw [hh, Pi.single_eq_of_ne e, Pi.single_eq_of_ne fun e' => e (Fin.succ_injective _ (Fin.succ_injective _ e'))]
      rw [this, add_dotProduct, smul_dotProduct, single_dotProduct, one_mul, smul_eq_mul]
    have z0 : ∀ t : ℝ, (θ + t • h) 0 = θ 0 ∧ (θ + t • h) 1 = θ 1 := fun t => by
      have h0 : h 0 = 0 := Pi.single_eq_of_ne (Fin.succ_ne_zero _).symm _
      have h1 : h 1 = 0 := Pi.single_eq_of_ne (by simp [Fin.ext_iff]) _
      simp only [Pi.add_apply, Pi.smul_apply, h0, h1, smul_zero, add_zero, and_self]
    have d : HasDerivAt (fun t : ℝ => partLik K C D (θ + t • h)) (∑ i, (D i).n * (s i * (D i).x j)) 0 := by
      unfold partLik
      refine HasDerivAt.fun_sum fun i _ => HasDerivAt.const_mul _ ?_
      unfold partVal
      simp only [v, g, (z0 _).1]
      refine HasDerivAt.const_add _ ?_
      have d1 : HasDerivAt (fun t : ℝ => C.ψ (vOf θ (D i).y) + (gam θ ⬝ᵥ (D i).x + t * (D i).x j)) ((D i).x j) 0 := by
        simpa using (((hasDerivAt_id (0 : ℝ)).mul_const ((D i).x j)).const_add (gam θ ⬝ᵥ (D i).x)).const_add (C.ψ (vOf θ (D i).y))
      have d2 : HasDerivAt (gOf K (D i).part) (s i) (C.ψ (vOf θ (D i).y) + (gam θ ⬝ᵥ (D i).x + 0 * (D i).x j)) := by rw [zero_mul, add_zero]; exact g_hasDeriv _ _ _
      exact d2.comp (0 : ℝ) d1
    have lm : IsLocalMax (fun t : ℝ => partLik K C D (θ + t • h)) 0 := Eventually.of_forall fun t => by
      simp only [zero_smul, add_zero]; exact hb _ (z0 t).1 (z0 t).2
    have := lm.hasDerivAt_eq_zero d
    rw [Finset.sum_apply, Pi.zero_apply, ← this]
    exact Finset.sum_congr rfl fun i _ => by simp only [Pi.smul_apply, smul_eq_mul]; ring
  refine ⟨fun i => (conj_at K _ _).1, canc, ?_⟩
  have key : partLik K C D θ = ceil K C D s θ + ∑ i, (D i).n * (s i * (gam θ ⬝ᵥ (D i).x)) := by
    rw [partLik, ceil, ← Finset.sum_add_distrib]
    refine Finset.sum_congr rfl fun i _ => ?_
    have := (conj_at K (D i).part (C.ψ (vOf θ (D i).y) + gam θ ⬝ᵥ (D i).x)).2
    show _ * partVal K C (D i) θ = _
    simp only [partVal, s, this]; ring
  rw [key, cancels_dot canc, add_zero]

/-- **A range under the odds**, exactly: a running unit at the first number, one found failed at the second, and `ω = log (1 - e^(-d))`, `d` their distance. -/
theorem range_odds {z1 z2 : ℝ} (h : z1 < z2) : log (logisticLaw.F z2 - logisticLaw.F z1) = gOf logisticLaw .running z1 + gOf logisticLaw .found z2 + log (1 - exp (-(z2 - z1))) := by
  have q : 0 < 1 - exp (-(z2 - z1)) := by have : exp (-(z2 - z1)) < 1 := exp_lt_one_iff.2 (by linarith); linarith
  have a := one_sub logisticLaw z1; have b := logisticLaw.F_pos z2
  show _ = log (1 - logisticLaw.F z1) + log (logisticLaw.F z2) + _
  rw [← log_mul a.ne' b.ne', ← log_mul (mul_pos a b).ne' q.ne']
  congr 1
  show 1 / (1 + exp (-z2)) - 1 / (1 + exp (-z1)) = (1 - 1 / (1 + exp (-z1))) * (1 / (1 + exp (-z2))) * (1 - exp (-(z2 - z1)))
  have e : exp (-(z2 - z1)) = exp (-z2) / exp (-z1) := by rw [← exp_sub]; congr 1; ring
  rw [e]
  have := exp_pos (-z1); have := exp_pos (-z2)
  field_simp; ring

/-- **A range under the hazards**, exactly: the second number is moved by `ω`. -/
theorem range_haz {z1 z2 : ℝ} (h : z1 < z2) : log (minLaw.F z2 - minLaw.F z1) = gOf minLaw .running z1 + gOf minLaw .found (z2 + log (1 - exp (-(z2 - z1)))) := by
  have q : 0 < 1 - exp (-(z2 - z1)) := by have : exp (-(z2 - z1)) < 1 := exp_lt_one_iff.2 (by linarith); linarith
  have e : exp (z2 + log (1 - exp (-(z2 - z1)))) = exp z2 - exp z1 := by
    rw [exp_add, exp_log q, mul_sub, mul_one, ← exp_add]; congr 2; ring
  have pos : 0 < 1 - exp (-(exp z2 - exp z1)) := by have : exp (-(exp z2 - exp z1)) < 1 := exp_lt_one_iff.2 (by linarith [exp_lt_exp.2 h]); linarith
  show log (1 - exp (-exp z2) - (1 - exp (-exp z1))) = log (1 - (1 - exp (-exp z1))) + log (1 - exp (-exp (z2 + _)))
  rw [e, sub_sub_cancel, ← log_mul (exp_ne_zero _) pos.ne', mul_sub, mul_one, ← exp_add]
  congr 1; ring_nf

/-! ## Theorem 13: a cell -/

/-- One step of Taylor with the second slope bounded from above on the way. -/
lemma taylor_le {f f' f'' : ℝ → ℝ} {x w c : ℝ} (h1 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt f (f' (x + t * w)) (x + t * w)) (h2 : ∀ t ∈ Icc (0 : ℝ) 1, HasDerivAt f' (f'' (x + t * w)) (x + t * w)) (hc : ∀ t ∈ Icc (0 : ℝ) 1, f'' (x + t * w) ≤ c) :
    f (x + w) ≤ f x + f' x * w + c * w ^ 2 / 2 := by
  have line : ∀ t : ℝ, HasDerivAt (fun t : ℝ => x + t * w) w t := fun t => by simpa using ((hasDerivAt_id t).mul_const w).const_add x
  -- first the slope
  have s1 : ∀ t ∈ Icc (0 : ℝ) 1, f' (x + t * w) * w ≤ f' x * w + c * w ^ 2 * t := fun t ht => by
    have d : ∀ u ∈ Icc (0 : ℝ) 1, HasDerivAt (fun u : ℝ => f' (x + u * w) * w - c * w ^ 2 * u) (f'' (x + u * w) * w * w - c * w ^ 2) u := fun u hu => by
      have a := ((h2 u hu).comp u (line u)).mul_const w
      have b : HasDerivAt (fun u : ℝ => c * w ^ 2 * u) (c * w ^ 2) u := by simpa using (hasDerivAt_id u).const_mul (c * w ^ 2)
      exact a.sub b
    have anti := antitoneOn_of_deriv_nonpos (convex_Icc (0 : ℝ) 1) (fun u hu => (d u hu).continuousAt.continuousWithinAt) (fun u hu => (d u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => by
      rw [(d u (interior_subset hu)).deriv]
      have := mul_le_mul_of_nonneg_right (hc u (interior_subset hu)) (sq_nonneg w); nlinarith
    have := anti (left_mem_Icc.2 zero_le_one) ht ht.1
    simp only [zero_mul, mul_zero, add_zero, sub_zero] at this; linarith
  have d : ∀ u ∈ Icc (0 : ℝ) 1, HasDerivAt (fun u : ℝ => f (x + u * w) - f' x * w * u - c * w ^ 2 * u ^ 2 / 2) (f' (x + u * w) * w - f' x * w - c * w ^ 2 * u) u := fun u hu => by
    have a := (h1 u hu).comp u (line u)
    have b : HasDerivAt (fun u : ℝ => f' x * w * u) (f' x * w) u := by simpa using (hasDerivAt_id u).const_mul (f' x * w)
    have e : HasDerivAt (fun u : ℝ => c * w ^ 2 * u ^ 2 / 2) (c * w ^ 2 * u) u := by
      refine (((hasDerivAt_pow 2 u).const_mul (c * w ^ 2)).div_const 2).congr_deriv ?_; push_cast; ring
    exact (a.sub b).sub e
  have anti := antitoneOn_of_deriv_nonpos (convex_Icc (0 : ℝ) 1) (fun u hu => (d u hu).continuousAt.continuousWithinAt) (fun u hu => (d u (interior_subset hu)).differentiableAt.differentiableWithinAt) fun u hu => by
    rw [(d u (interior_subset hu)).deriv]; linarith [s1 u (interior_subset hu)]
  have := anti (left_mem_Icc.2 zero_le_one) (right_mem_Icc.2 zero_le_one) zero_le_one
  simp only [zero_mul, mul_zero, add_zero, one_mul, mul_one] at this
  norm_num at this; linarith

/-- The same for `g*`, whose slope at `g'(z)` is `-z` and whose second slope there is one over `|g''(z)|`: from the slope at `z` to that at `w`, with a number `c` at least `1 / |g''|` on the way. -/
lemma conj_taylor (K : Law) (q : Part) {g'' : ℝ → ℝ} (hg : ∀ z, HasDerivAt (gSlope K q) (g'' z) z) (neg : ∀ z, g'' z < 0) {z w c : ℝ} (hc : ∀ u ∈ uIcc z w, 1 ≤ c * -g'' u) :
    conj K q (gSlope K q w) ≤ conj K q (gSlope K q z) - z * (gSlope K q w - gSlope K q z) + c * (gSlope K q w - gSlope K q z) ^ 2 / 2 := by
  rw [(conj_at K q w).2, (conj_at K q z).2]
  set S := gSlope K q with hS
  -- the difference as a function of the place on the way
  have d : ∀ u, HasDerivAt (fun u => gOf K q u - S u * u - (gOf K q z - S z * z - z * (S u - S z) + c * (S u - S z) ^ 2 / 2)) (-g'' u * ((u - z) + c * (S u - S z))) u := fun u => by
    have a := (g_hasDeriv K q u).sub ((hg u).mul (hasDerivAt_id u))
    have b := (((hg u).sub_const (S z)).const_mul z).const_sub (gOf K q z - S z * z)
    have e := (((hg u).sub_const (S z)).pow 2).const_mul c |>.div_const 2
    refine (a.sub (b.add e)).congr_deriv ?_
    simp only [id, Nat.cast_ofNat, Nat.add_one_sub_one, pow_one]; ring
  have dS : ∀ u, HasDerivAt (fun u => (u - z) + c * (S u - S z)) (1 + c * g'' u) u := fun u =>
    ((hasDerivAt_id u).sub_const z).add (((hg u).sub_const (S z)).const_mul c)
  have key : gOf K q w - S w * w - (gOf K q z - S z * z - z * (S w - S z) + c * (S w - S z) ^ 2 / 2) ≤ gOf K q z - S z * z - (gOf K q z - S z * z - z * (S z - S z) + c * (S z - S z) ^ 2 / 2) := by
    rcases le_total z w with h | h
    · rw [uIcc_of_le h] at hc
      have low : ∀ u ∈ Icc z w, (u - z) + c * (S u - S z) ≤ 0 := fun u hu => by
        have anti := antitoneOn_of_deriv_nonpos (convex_Icc z w) (fun u _ => (dS u).continuousAt.continuousWithinAt) (fun u _ => (dS u).differentiableAt.differentiableWithinAt) fun u hu => by
          rw [(dS u).deriv]; linarith [hc u (interior_subset hu)]
        have := anti (left_mem_Icc.2 h) hu hu.1
        simp only [sub_self, mul_zero, add_zero] at this; exact this
      have anti := antitoneOn_of_deriv_nonpos (convex_Icc z w) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => by
        rw [(d u).deriv]; exact mul_nonpos_of_nonneg_of_nonpos (by linarith [neg u]) (low u (interior_subset hu))
      exact anti (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
    · rw [uIcc_of_ge h] at hc
      have high : ∀ u ∈ Icc w z, 0 ≤ (u - z) + c * (S u - S z) := fun u hu => by
        have anti := antitoneOn_of_deriv_nonpos (convex_Icc w z) (fun u _ => (dS u).continuousAt.continuousWithinAt) (fun u _ => (dS u).differentiableAt.differentiableWithinAt) fun u hu => by
          rw [(dS u).deriv]; linarith [hc u (interior_subset hu)]
        have := anti hu (right_mem_Icc.2 h) hu.2
        simp only [sub_self, mul_zero, add_zero] at this; exact this
      have mono := monotoneOn_of_deriv_nonneg (convex_Icc w z) (fun u _ => (d u).continuousAt.continuousWithinAt) (fun u _ => (d u).differentiableAt.differentiableWithinAt) fun u hu => by
        rw [(d u).deriv]; exact mul_nonneg (by linarith [neg u]) (high u (interior_subset hu))
      exact mono (left_mem_Icc.2 h) (right_mem_Icc.2 h) h
  simp only [sub_self, mul_zero, sub_zero, ne_eq, OfNat.ofNat_ne_zero, not_false_eq_true, zero_pow, zero_div, add_zero] at key
  linarith

/-- The weight of the exact failures. -/
noncomputable def exactN (D : ι → PartRow p) : ℝ := ∑ i, match (D i).part with | .exact => (D i).n | _ => 0

/-- `B_s` without the `log b`. -/
noncomputable def restCeil (K : Law) (C : Curve) (D : ι → PartRow p) (s : ι → ℝ) (θ : Fin (p + 2) → ℝ) : ℝ :=
  ∑ i, (D i).n * ((match (D i).part with | .exact => log (C.ψ' (vOf θ (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ (D i).y)))

lemma ceil_eq (s : ι → ℝ) (θ : Fin (p + 2) → ℝ) : ceil K C D s θ = exactN D * log (θ 0) + restCeil K C D s θ := by
  rw [ceil, exactN, restCeil, Finset.sum_mul, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  cases (D i).part <;> simp only <;> ring

/-- What is asked of one step from the middle `θ0` to `θ` (see `cell_step`). -/
structure Step (K : Law) (C : Curve) (D : ι → PartRow p) (g'' : Part → ℝ → ℝ) (ψ2 lam2 : ℝ → ℝ) (θ0 θ : Fin (p + 2) → ℝ) (d V w lb pb gb : ι → ℝ) : Prop where
  goes : ∀ i, V i = vOf θ (D i).y - vOf θ0 (D i).y
  slopes : Cancels D fun i => gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x)
  moves : Cancels D d
  reached : ∀ i, gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x) + d i = gSlope K (D i).part (w i)
  lam : ∀ i, (D i).part = .exact → ∀ t ∈ Icc (0 : ℝ) 1, lam2 (vOf θ0 (D i).y + t * V i) ≤ lb i
  psi : ∀ i, ∀ t ∈ Icc (0 : ℝ) 1, gSlope K (D i).part (w i) * ψ2 (vOf θ0 (D i).y + t * V i) ≤ pb i
  g : ∀ i, ∀ u ∈ uIcc (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x) (w i), 1 / |g'' (D i).part u| ≤ gb i

/-- One step `δ` from the middle, with any number `lead` that is at least `log b`.

At the middle are `θ0` with the numbers `s_i = g_i'(z_i)`, `z_i = ψ(v_i) + γ_0'x_i`, that cancel the covariates. The step takes `v_i` to `v_i + V_i` and `s_i` to `s_i + d_i` (the page's `V_i δ` and `D_i δ`), the `d_i` cancelling the covariates too, and each new number is again a slope of `g_i`, at some `w_i`.
On the way `λ'' ≤ lb_i` at each exact failure, `(s_i + d_i) ψ'' ≤ pb_i`, and `1 / |g_i''| ≤ gb_i`. -/
theorem cell_step (hn : ∀ i, 0 ≤ (D i).n) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 θ : Fin (p + 2) → ℝ} {w d V lb pb gb : ι → ℝ} (hst : Step K C D g'' ψ2 lam2 θ0 θ d V w lb pb gb) {lead : ℝ} (hlead : log (θ 0) ≤ lead) :
    let s := fun i => gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x)
    partLik K C D θ ≤ exactN D * lead + restCeil K C D s θ0 + (∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i))
      + 1 / 2 * ∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * V i * d i + gb i * d i ^ 2) := by
  obtain ⟨hV, hs, hd, hw, hlb, hpb, hgb⟩ := hst
  intro s
  have fin : ∀ i, Finite K (D i).part (s i + d i) := fun i => by rw [hw]; exact (conj_at K _ _).1
  have canc : Cancels D fun i => s i + d i := by
    unfold Cancels at hs hd ⊢
    have : ∀ i, ((D i).n * (s i + d i)) • (D i).x = ((D i).n * s i) • (D i).x + ((D i).n * d i) • (D i).x := fun i => by rw [← add_smul]; congr 1; ring
    simp only [this]; rw [Finset.sum_add_distrib, hs, hd, add_zero]
  have N0 : 0 ≤ exactN D := Finset.sum_nonneg fun i _ => by cases (D i).part <;> simp only [le_refl, hn i]
  refine (ceiling_above (C := C) hn fin canc θ).trans ?_
  rw [ceil_eq]
  have lead' := mul_le_mul_of_nonneg_left hlead N0
  suffices restCeil K C D (fun i => s i + d i) θ ≤ restCeil K C D s θ0 + (∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i))
      + 1 / 2 * ∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * V i * d i + gb i * d i ^ 2) by linarith
  have ev : ∀ i, vOf θ (D i).y = vOf θ0 (D i).y + V i := fun i => by rw [hV]; ring
  -- each row
  have key : ∀ i, (match (D i).part with | .exact => log (C.ψ' (vOf θ (D i).y)) | _ => 0) + (conj K (D i).part (s i + d i) + (s i + d i) * C.ψ (vOf θ (D i).y)) ≤
      (match (D i).part with | .exact => log (C.ψ' (vOf θ0 (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ0 (D i).y))
        + ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i)
        + 1 / 2 * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * V i * d i + gb i * d i ^ 2)
        - d i * (gam θ0 ⬝ᵥ (D i).x) := fun i => by
    -- `g*`
    have c1 := conj_taylor K (D i).part (hg _) (neg _) (z := C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x) (w := w i) (c := gb i) fun u hu => by
      have a := hgb i u hu
      have n0 := neg (D i).part u
      rw [abs_of_neg n0, div_le_iff₀ (by linarith)] at a; exact a
    rw [← hw i, add_sub_cancel_left] at c1
    change conj K (D i).part (s i + d i) ≤ conj K (D i).part (s i) - _ + _ at c1
    -- `ψ`, times the new number
    have c2 := taylor_le (f := fun v => gSlope K (D i).part (w i) * C.ψ v) (f' := fun v => gSlope K (D i).part (w i) * C.ψ' v) (f'' := fun v => gSlope K (D i).part (w i) * ψ2 v) (x := vOf θ0 (D i).y) (w := V i) (c := pb i)
      (fun t _ => (C.slope _).const_mul _) (fun t _ => (hψ2 _).const_mul _) (hpb i)
    rw [← hw i, ← ev i] at c2
    change (s i + d i) * _ ≤ (s i + d i) * _ + (s i + d i) * _ * _ + _ at c2
    cases hp : (D i).part with
    | exact =>
      have c3 := taylor_le (f := fun v => log (C.ψ' v)) (f' := lam1) (f'' := lam2) (x := vOf θ0 (D i).y) (w := V i) (c := lb i) (fun t _ => hl1 _) (fun t _ => hl2 _) (hlb i hp)
      rw [← ev i] at c3
      simp only [hp] at c1 ⊢
      linarith
    | running => simp only [hp] at c1 ⊢; linarith
    | found => simp only [hp] at c1 ⊢; linarith
  have sum := Finset.sum_le_sum fun i (_ : i ∈ Finset.univ) => mul_le_mul_of_nonneg_left (key i) (hn i)
  refine sum.trans (le_of_eq ?_)
  have c0 := cancels_dot hd (gam θ0)
  have e0 : ∀ i, (D i).n * ((match (D i).part with | .exact => log (C.ψ' (vOf θ0 (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ0 (D i).y))
        + ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i)
        + 1 / 2 * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * V i * d i + gb i * d i ^ 2)
        - d i * (gam θ0 ⬝ᵥ (D i).x)) =
      (D i).n * ((match (D i).part with | .exact => log (C.ψ' (vOf θ0 (D i).y)) | _ => 0) + (conj K (D i).part (s i) + s i * C.ψ (vOf θ0 (D i).y)))
        + (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i)
        + 1 / 2 * ((D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * V i * d i + gb i * d i ^ 2))
        - (D i).n * (d i * (gam θ0 ⬝ᵥ (D i).x)) := fun i => by ring
  simp only [e0]
  rw [Finset.sum_sub_distrib, Finset.sum_add_distrib, Finset.sum_add_distrib, c0, ← Finset.mul_sum, sub_zero]
  rfl

/-- **Theorem 13** of regressions.rst (a cell), on one step: with `b` at most `bb` on the way, the likelihood at the new `a` and `b` and at every `γ` is at most the value of `B_s` at the middle, its slope along the step, and half the page's `δ'Mδ`. `cell_square` is the page's theorem, on the parallelogram. -/
theorem cell_ceiling (hn : ∀ i, 0 ≤ (D i).n) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 θ : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) (h1 : 0 < θ 0)
    {w d V lb pb gb : ι → ℝ} (hst : Step K C D g'' ψ2 lam2 θ0 θ d V w lb pb gb) {bb : ℝ} (hbb : θ0 0 ≤ bb ∧ θ 0 ≤ bb) :
    let s := fun i => gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x)
    partLik K C D θ ≤ ceil K C D s θ0 + (exactN D * ((θ 0 - θ0 0) / θ0 0) + ∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * V i | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * V i))
      + 1 / 2 * ((∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * V i ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * V i * d i + gb i * d i ^ 2)) - exactN D / bb ^ 2 * (θ 0 - θ0 0) ^ 2) := by
  intro s
  have bb0 : 0 < bb := h0.trans_le hbb.1
  have lb1 : log (θ 0) ≤ log (θ0 0) + (θ 0 - θ0 0) / θ0 0 - (θ 0 - θ0 0) ^ 2 / (2 * bb ^ 2) := by
    have way : ∀ t ∈ Icc (0 : ℝ) 1, 0 < θ0 0 + t * (θ 0 - θ0 0) ∧ θ0 0 + t * (θ 0 - θ0 0) ≤ bb := fun t ht => by
      have e : θ0 0 + t * (θ 0 - θ0 0) = (1 - t) * θ0 0 + t * θ 0 := by ring
      rw [e]
      constructor
      · rcases ht.1.eq_or_lt with rfl | h
        · linarith
        · have := mul_pos h h1; have := mul_nonneg (sub_nonneg.2 ht.2) h0.le; linarith
      · have := mul_le_mul_of_nonneg_left hbb.1 (sub_nonneg.2 ht.2); have := mul_le_mul_of_nonneg_left hbb.2 ht.1; linarith
    have := taylor_le (f := log) (f' := fun x => x⁻¹) (f'' := fun x => -(x ^ 2)⁻¹) (x := θ0 0) (w := θ 0 - θ0 0) (c := -(bb ^ 2)⁻¹) (fun t ht => hasDerivAt_log (way t ht).1.ne') (fun t ht => hasDerivAt_inv (way t ht).1.ne')
      fun t ht => neg_le_neg (inv_anti₀ (pow_pos (way t ht).1 2) (pow_le_pow_left₀ (way t ht).1.le (way t ht).2 2))
    rw [add_sub_cancel] at this
    refine this.trans (le_of_eq ?_); field_simp; ring
  refine (cell_step hn hg neg hψ2 hl1 hl2 hst lb1).trans (le_of_eq ?_)
  rw [ceil_eq]
  field_simp; ring

/-- How `a` and `b` move in the parallelogram: `(a, b) = (a0, b0) + E δ`; the rows of `E` are `Ea` and `Eb`. The `γ` is any. -/
def inCell (θ0 : Fin (p + 2) → ℝ) (Ea Eb : Fin 2 → ℝ) (δ : Fin 2 → ℝ) (γ : Fin p → ℝ) : Fin (p + 2) → ℝ := vecCons (θ0 0 + Eb ⬝ᵥ δ) (vecCons (θ0 1 + Ea ⬝ᵥ δ) γ)

/-- The square of the `δ`. -/
def square : Set (Fin 2 → ℝ) := {δ | ∀ j, |δ j| ≤ 1}

/-- What the page asks of a cell. `V i δ = (Eb y_i + Ea) δ` is how `v_i` moves and `S i δ` how `s_i` does. -/
structure Cell (K : Law) (C : Curve) (D : ι → PartRow p) (g'' : Part → ℝ → ℝ) (ψ2 lam2 : ℝ → ℝ) (θ0 : Fin (p + 2) → ℝ) (Ea Eb : Fin 2 → ℝ) (S : ι → Fin 2 → ℝ) (lb pb gb : ι → ℝ) : Prop where
  slopes : Cancels D fun i => gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x)
  moves : ∀ j, Cancels D fun i => S i j
  /-- every `s_i(δ)` is one of the slopes of `g_i` -/
  reached : ∀ i, ∀ δ ∈ square, ∃ w, gSlope K (D i).part w = gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x) + S i ⬝ᵥ δ
  lam : ∀ i, (D i).part = .exact → ∀ δ ∈ square, lam2 (vOf θ0 (D i).y + ((D i).y • Eb + Ea) ⬝ᵥ δ) ≤ lb i
  psi : ∀ i, ∀ δ ∈ square, ∀ δ' ∈ square, (gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x) + S i ⬝ᵥ δ) * ψ2 (vOf θ0 (D i).y + ((D i).y • Eb + Ea) ⬝ᵥ δ') ≤ pb i
  g : ∀ i, ∀ δ ∈ square, ∀ u, gSlope K (D i).part u = gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x) + S i ⬝ᵥ δ → 1 / |g'' (D i).part u| ≤ gb i

lemma square_smul {δ : Fin 2 → ℝ} (h : δ ∈ square) {t : ℝ} (ht : t ∈ Icc (0 : ℝ) 1) : t • δ ∈ square := fun j => by
  rw [Pi.smul_apply, smul_eq_mul, abs_mul, abs_of_nonneg ht.1]; have := mul_le_mul ht.2 (h j) (abs_nonneg _) zero_le_one; rwa [one_mul] at this

/-- Every place of the cell is a step from the middle. -/
lemma Cell.step {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam2 : ℝ → ℝ} {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {S : ι → Fin 2 → ℝ} {lb pb gb : ι → ℝ} (hc : Cell K C D g'' ψ2 lam2 θ0 Ea Eb S lb pb gb)
    {δ : Fin 2 → ℝ} (hδ : δ ∈ square) (γ : Fin p → ℝ) : ∃ w, Step K C D g'' ψ2 lam2 θ0 (inCell θ0 Ea Eb δ γ) (fun i => S i ⬝ᵥ δ) (fun i => ((D i).y • Eb + Ea) ⬝ᵥ δ) w lb pb gb := by
  choose w hw using fun i => hc.reached i δ hδ
  have anti : ∀ q, StrictAnti (gSlope K q) := fun q => strictAnti_of_hasDerivAt_neg (hg q) (neg q)
  refine ⟨w, ⟨fun i => ?_, hc.slopes, ?_, fun i => (hw i).symm, fun i hi t ht => ?_, fun i t ht => ?_, fun i u hu => ?_⟩⟩
  · show _ = (θ0 0 + Eb ⬝ᵥ δ) * (D i).y + (θ0 1 + Ea ⬝ᵥ δ) - (θ0 0 * (D i).y + θ0 1)
    rw [add_dotProduct, smul_dotProduct, smul_eq_mul]; ring
  · have e : ∀ i, ((D i).n * (S i ⬝ᵥ δ)) • (D i).x = δ 0 • (((D i).n * S i 0) • (D i).x) + δ 1 • (((D i).n * S i 1) • (D i).x) := fun i => by
      rw [smul_smul, smul_smul, ← add_smul]; congr 1; simp only [dotProduct, Fin.sum_univ_two]; ring
    have h0 := hc.moves 0; have h1 := hc.moves 1
    unfold Cancels at h0 h1 ⊢
    simp only [e]; rw [Finset.sum_add_distrib, ← Finset.smul_sum, ← Finset.smul_sum, h0, h1, smul_zero, smul_zero, add_zero]
  · have := hc.lam i hi _ (square_smul hδ ht); rwa [dotProduct_smul, smul_eq_mul] at this
  · have := hc.psi i δ hδ _ (square_smul hδ ht); rwa [dotProduct_smul, smul_eq_mul, ← hw i] at this
  · -- a place between has a slope between
    set z := C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x with hz
    have a := (anti (D i).part).antitone.image_uIcc_subset ⟨u, hu, rfl⟩
    rw [← segment_eq_uIcc, segment_eq_image'] at a
    obtain ⟨t, ht, e⟩ := a
    refine hc.g i _ (square_smul hδ ht) u ?_
    rw [← e, dotProduct_smul]
    simp only [smul_eq_mul]
    rw [hw i, ← hz]; ring

/-- **Theorem 13** of regressions.rst (a cell): in the whole parallelogram, where `b > 0`, and at every `γ`, the likelihood of rows other than ranges is at most `ℓ_0 + G δ + δ'Mδ / 2`, with `ℓ_0` the value of `B_s` at the middle, `G` its slope there (the page's `s_i ψ'(v_i) V_i`, `λ'(v_i) V_i` and `e / b_0`; what is in `D_i δ` alone cancels) and `M` as on the page. -/
theorem cell_square (hn : ∀ i, 0 ≤ (D i).n) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 : Fin (p + 2) → ℝ} (h0 : 0 < θ0 0) {Ea Eb : Fin 2 → ℝ} {S : ι → Fin 2 → ℝ} {lb pb gb : ι → ℝ} (hc : Cell K C D g'' ψ2 lam2 θ0 Ea Eb S lb pb gb)
    {bb : ℝ} (hbb : ∀ δ ∈ square, θ0 0 + Eb ⬝ᵥ δ ≤ bb) {δ : Fin 2 → ℝ} (hδ : δ ∈ square) (hb : 0 < θ0 0 + Eb ⬝ᵥ δ) (γ : Fin p → ℝ) :
    let s := fun i => gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x)
    let V := fun i => (D i).y • Eb + Ea
    partLik K C D (inCell θ0 Ea Eb δ γ) ≤ ceil K C D s θ0 + (exactN D * (Eb ⬝ᵥ δ / θ0 0) + ∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * (V i ⬝ᵥ δ) | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * (V i ⬝ᵥ δ)))
      + 1 / 2 * ((∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * (V i ⬝ᵥ δ) ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * (V i ⬝ᵥ δ) * (S i ⬝ᵥ δ) + gb i * (S i ⬝ᵥ δ) ^ 2)) - exactN D / bb ^ 2 * (Eb ⬝ᵥ δ) ^ 2) := by
  intro s V
  obtain ⟨w, st⟩ := hc.step hg neg hδ γ
  have m0 : θ0 0 ≤ bb := by
    have := hbb 0 (fun j => by simp); simpa using this
  have := cell_ceiling hn hg neg hψ2 hl1 hl2 h0 (show 0 < inCell θ0 Ea Eb δ γ 0 from hb) st (bb := bb) ⟨m0, hbb δ hδ⟩
  simp only [show inCell θ0 Ea Eb δ γ 0 = θ0 0 + Eb ⬝ᵥ δ from rfl, add_sub_cancel_left] at this
  exact this

/-- **A cell that reaches `b = 0`**: `log b` is replaced by its tangent at another `b1 > 0`. -/
theorem cell_at_zero (hn : ∀ i, 0 ≤ (D i).n) {g'' : Part → ℝ → ℝ} (hg : ∀ q z, HasDerivAt (gSlope K q) (g'' q z) z) (neg : ∀ q z, g'' q z < 0) {ψ2 lam1 lam2 : ℝ → ℝ} (hψ2 : ∀ v, HasDerivAt C.ψ' (ψ2 v) v)
    (hl1 : ∀ v, HasDerivAt (fun v => log (C.ψ' v)) (lam1 v) v) (hl2 : ∀ v, HasDerivAt lam1 (lam2 v) v) {θ0 : Fin (p + 2) → ℝ} {Ea Eb : Fin 2 → ℝ} {S : ι → Fin 2 → ℝ} {lb pb gb : ι → ℝ} (hc : Cell K C D g'' ψ2 lam2 θ0 Ea Eb S lb pb gb)
    {b1 : ℝ} (hb1 : 0 < b1) {δ : Fin 2 → ℝ} (hδ : δ ∈ square) (hb : 0 < θ0 0 + Eb ⬝ᵥ δ) (γ : Fin p → ℝ) :
    let s := fun i => gSlope K (D i).part (C.ψ (vOf θ0 (D i).y) + gam θ0 ⬝ᵥ (D i).x)
    let V := fun i => (D i).y • Eb + Ea
    partLik K C D (inCell θ0 Ea Eb δ γ) ≤ exactN D * (log b1 + (θ0 0 + Eb ⬝ᵥ δ - b1) / b1) + restCeil K C D s θ0 + (∑ i, (D i).n * ((match (D i).part with | .exact => lam1 (vOf θ0 (D i).y) * (V i ⬝ᵥ δ) | _ => 0) + s i * C.ψ' (vOf θ0 (D i).y) * (V i ⬝ᵥ δ)))
      + 1 / 2 * ∑ i, (D i).n * (((match (D i).part with | .exact => lb i | _ => 0) + pb i) * (V i ⬝ᵥ δ) ^ 2 + 2 * C.ψ' (vOf θ0 (D i).y) * (V i ⬝ᵥ δ) * (S i ⬝ᵥ δ) + gb i * (S i ⬝ᵥ δ) ^ 2) := by
  intro s V
  obtain ⟨w, st⟩ := hc.step hg neg hδ γ
  refine cell_step hn hg neg hψ2 hl1 hl2 st ?_
  show log (θ0 0 + Eb ⬝ᵥ δ) ≤ _
  have := log_le_sub_one_of_pos (div_pos hb hb1)
  rw [log_div hb.ne' hb1.ne'] at this
  rw [sub_div, div_self hb1.ne']; linarith

end Surpyval.RegressionsCeiling

#print axioms Surpyval.RegressionsCeiling.ceiling_above
#print axioms Surpyval.RegressionsCeiling.ceiling_touches
#print axioms Surpyval.RegressionsCeiling.conj_zero
#print axioms Surpyval.RegressionsCeiling.range_odds
#print axioms Surpyval.RegressionsCeiling.range_haz
#print axioms Surpyval.RegressionsCeiling.cell_ceiling
#print axioms Surpyval.RegressionsCeiling.cell_square
#print axioms Surpyval.RegressionsCeiling.cell_at_zero
